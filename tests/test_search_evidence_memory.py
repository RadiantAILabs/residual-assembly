"""Model-free evidence round trips through the real memory router and tensor port."""

from copy import deepcopy
import importlib.util
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch


QWEN = all(importlib.util.find_spec(module) for module in ("torch", "transformers"))


class ByteTokenizer:
    """A fast-tokenizer fixture with overlapping original offsets for multibyte text."""

    is_fast = True
    shift = 0

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode("utf-8"))

    def __call__(self, text, *, add_special_tokens, truncation, return_offsets_mapping):
        assert not add_special_tokens and not truncation and return_offsets_mapping
        offsets = [(i, i + 1) for i, c in enumerate(text) for _ in c.encode("utf-8")]
        return dict(input_ids=[b + self.shift for b in text.encode("utf-8")], offset_mapping=offsets)


def native_fixture():
    import torch
    from torch import nn
    from residual_assembly.backends.qwen35.search_native import NativeSearch

    config = SimpleNamespace(model_type="qwen3_5_text", hidden_size=2560, num_attention_heads=16,
                             num_hidden_layers=32, vocab_size=128, _attn_implementation="eager",
                             layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8)
    config.get_text_config = lambda: config

    class Body(nn.Module):
        def forward(self, input_ids, *, use_cache, output_attentions, output_hidden_states):
            assert not use_cache and not output_attentions and not output_hidden_states
            # Only block 19, head 12, query 8 reports matching comparison rows.
            weights = torch.zeros(len(input_ids), 16, 10, 10, dtype=torch.bfloat16)
            weights[:, 12, 8, 1] = 0.5
            weights[:, 12, 8, 5] = input_ids[:, 0] == input_ids[:, 4]
            self.layers[19].self_attn((None, weights))
            if len(self.layers) > 20:
                self.layers[31].self_attn((None, torch.zeros_like(weights)))

    body = Body()
    body.config = config
    body.norm = nn.Identity()
    body.layers = nn.ModuleList(nn.Module() for _ in range(config.num_hidden_layers))
    for i in (19, 31):
        body.layers[i].self_attn = nn.Identity()
    model = nn.Module()
    model.config = config
    model.model = body
    model.embed = nn.Embedding(config.vocab_size, config.hidden_size, dtype=torch.bfloat16)
    model.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, dtype=torch.bfloat16)
    model.get_input_embeddings = lambda: model.embed
    model.get_output_embeddings = lambda: model.head
    model.eval().requires_grad_(False)
    engine = SimpleNamespace(model=model, tok=ByteTokenizer(), body=body, head=model.head)
    return NativeSearch(engine)


@unittest.skipUnless(QWEN, "requires Qwen extras")
class EvidenceMemoryTests(unittest.TestCase):
    def setUp(self):
        import torch
        from residual_assembly.backends.qwen35.search_evidence import collect_evidence
        from residual_assembly.backends.qwen35.search_evidence_memory import EvidenceMemory

        self.torch = torch
        self.native = native_fixture()
        self.packet = dict(id="packet", question="Where?", notes={
            "Z": "first\nline 🐚", "B": "north: Cafe\u0301 / Δ", "A": "first\nline 🐚"})
        note = self.packet["notes"]["B"]
        value = "Cafe\u0301"
        start = note.index(value)
        cue = dict(name="cue", address="B", source_text=note, value=value.lower(),
                   value_span=[start, start + len(value)])
        other = dict(name="other", address="A", source_text=self.packet["notes"]["A"])
        self.evidence = collect_evidence(self.native, self.packet, [(cue, True), (other, False), (cue, True)])
        self.memory = EvidenceMemory(self.native, self.packet)

    def test_ordered_citations_survive_tensor_only_transfer_and_overwrite(self):
        from residual_assembly.backends.qwen35.search_evidence import collect_evidence
        from residual_assembly.backends.qwen35.search_evidence_memory import EvidenceMemory

        memory = self.memory
        original = deepcopy(self.evidence)
        self.assertIsNone(memory.recall("I"))
        self.assertEqual(memory.store(self.evidence, "I"), original)
        self.evidence["sources"].clear()
        self.evidence["handoff"]["witnesses"].clear()
        # Transfer just the physical tensor into a fresh execution on the same packet.
        fresh = EvidenceMemory(self.native, deepcopy(self.packet))
        self.assertTrue(self.torch.equal(fresh._bank, fresh._memory.empty_bank()))
        fresh._bank = memory._bank.clone()
        self.assertEqual(fresh._bank.shape, (5, 2561))
        self.assertEqual(fresh._bank.dtype, self.torch.float32)
        self.assertEqual(fresh._bank[:, -1].tolist(), [0, 1, 0, 0, 0])
        frame = bytes(fresh._bank[1, :-1].to(self.torch.uint8).tolist())
        size = int.from_bytes(frame[:2], "big")
        refs = json.loads(frame[66:66 + size].decode("utf-8"))
        self.assertEqual(refs, [[s["name"], s["address"], s["note_chars"]] for s in original["sources"]])
        self.assertFalse(any(frame[66 + size:]))
        recalled = fresh.recall("I")
        self.assertEqual(recalled, original)
        witness = recalled["handoff"]["witnesses"][0]
        doc = "\n".join(self.packet["notes"].values())
        start, end = witness["chars"]
        a, b = witness["utf8_bytes"]
        self.assertEqual(doc[start:end], "Cafe\u0301")
        self.assertEqual(doc.encode()[a:b], "Cafe\u0301".encode())
        self.assertEqual(witness["token_indices"], list(range(a, b)))
        self.assertEqual(witness["token_ids"], list("Cafe\u0301".encode()))
        recalled["handoff"].clear()
        self.assertEqual(fresh.recall("I"), original)

        empty_set = collect_evidence(self.native, self.packet, [])
        fresh.store(empty_set, "I")
        self.assertEqual(fresh.recall("I"), empty_set)
        self.assertIsNone(fresh.recall("J"))
        self.assertEqual(memory.recall("I"), original)

    def test_store_validates_citations_and_exact_capacity_before_replacing_slot(self):
        from residual_assembly.backends.qwen35.search_evidence import collect_evidence

        memory = self.memory
        memory.store(self.evidence, "K")
        for field, value in (("token_ids", [99]), ("utf8_bytes", [1, 9]), ("chars", [0, 1]),
                             ("text", "Café"), ("candidate", True), ("role", "other")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "disagrees"):
                changed = deepcopy(self.evidence)
                changed["handoff"]["witnesses"][0][field] = value
                memory.store(changed, "K")
        self.assertEqual(memory.recall("K"), self.evidence)
        note = self.packet["notes"]["Z"]
        read = dict(address="Z", source_text=note, name="a")
        data = json.dumps([["a", "Z", [0, len(note)]]], separators=(",", ":")).encode()
        read["name"] += "x" * (memory._memory.width - 66 - len(data))
        at_limit = collect_evidence(self.native, self.packet, [(read, False)])
        memory.store(at_limit, "K")
        read["name"] += "x"
        with self.assertRaisesRegex(ValueError, "capacity"):
            memory.store(collect_evidence(self.native, self.packet, [(read, False)]), "K")
        self.assertEqual(memory.recall("K"), at_limit)
        for slot in ("", "L", "DI", "d", 1, ["D"]):
            with self.subTest(slot=slot):
                with self.assertRaises(ValueError):
                    memory.store(self.evidence, slot)
                with self.assertRaises(ValueError):
                    memory.recall(slot)

    def test_corrupt_frames_presence_packet_and_tokenizer_are_rejected(self):
        from residual_assembly.backends.qwen35.search_evidence_memory import EvidenceMemory

        memory = self.memory
        memory.store(self.evidence, "M")
        initial = memory._bank
        for cell, value in ((0, 255), (1, 0), (3, 0.5), (4, -1), (5, 256), (2, int(initial[4, 2]) ^ 1),
                            (34, int(initial[4, 34]) ^ 1), (66, 255), (69, ord("z")), (-2, 1),
                            (-1, 0), (-1, 2)):
            with self.subTest(cell=cell, value=value), self.assertRaises(ValueError):
                memory._bank = initial.clone()
                memory._bank[4, cell] = value
                memory.recall("M")
        memory._bank = initial
        self.native.engine.tok.shift = 1
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            memory.recall("M")
        self.native.engine.tok.shift = 0
        # The id and joined document text stay identical when two equal notes exchange labels.
        other = deepcopy(self.packet)
        other["notes"] = {label: other["notes"][label] for label in ("A", "B", "Z")}
        fresh = EvidenceMemory(self.native, other)
        fresh._bank = initial.clone()
        with self.assertRaisesRegex(ValueError, "different search packet"):
            fresh.recall("M")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            fresh.store(self.evidence, "M")
        self.packet["id"] = "changed"
        with self.assertRaisesRegex(ValueError, "packet has changed"):
            memory.recall("M")

    def test_shared_model_and_preexisting_hooks_survive_success_and_forward_failure(self):
        from residual_assembly.backends.qwen35.latent_memory import LatentMemory

        engine = self.native.engine
        body = engine.body
        layers = body.layers
        parameters = [(p, p.clone()) for p in engine.model.parameters()]
        seen = []
        module = body.layers[19].self_attn
        with module.register_forward_hook(lambda *args: seen.append(19)):
            hooks = dict(module._forward_hooks)
            with patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=AssertionError), \
                 patch("transformers.AutoTokenizer.from_pretrained", side_effect=AssertionError):
                borrowed = LatentMemory.from_engine(engine)
                self.assertIs(borrowed.model, engine.model)
                self.assertIs(borrowed.tokenizer, engine.tok)
                self.assertIs(borrowed.embedding, engine.model.embed)
                self.assertIs(borrowed.output, engine.head)
                self.memory.store(self.evidence, "D")
                self.assertEqual(self.memory.recall("D"), self.evidence)
                self.assertEqual(module._forward_hooks, hooks)

                def fail(*args):
                    raise RuntimeError("later block failed")

                with body.layers[31].self_attn.register_forward_hook(fail):
                    with self.assertRaisesRegex(RuntimeError, "later block failed"):
                        self.memory.store(self.evidence, "J")
                self.assertEqual(module._forward_hooks, hooks)
                self.assertIsNone(self.memory.recall("J"))
        self.assertEqual(seen, [19] * 4)
        self.assertIs(layers, body.layers)
        self.assertEqual(len(layers), 32)
        for actual, (original, snapshot) in zip(engine.model.parameters(), parameters, strict=True):
            self.assertIs(actual, original)
            self.assertTrue(self.torch.equal(actual, snapshot))
            self.assertFalse(actual.requires_grad)

    def test_standalone_loader_still_routes_multidigit_read_write_and_clear(self):
        from residual_assembly.backends.qwen35.latent_memory import LatentMemory

        engine = native_fixture().engine
        with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=engine.model), \
             patch("transformers.AutoTokenizer.from_pretrained", return_value=engine.tok):
            memory = LatentMemory("fixture", depth=2)
        self.assertEqual(len(engine.body.layers), 20)
        absent = memory.empty_bank()
        payload = self.torch.arange(memory.width).float() / 7
        bank, value, present = memory.advance(absent, "B", "JM", payload)
        expected = absent.clone()
        expected[2 * 5 + 4, :-1] = payload
        expected[2 * 5 + 4, -1] = 1
        self.assertTrue(present)
        self.assertTrue(self.torch.equal(value, payload))
        self.assertTrue(self.torch.equal(bank, expected))
        for key, found in (("JM", True), ("MJ", False)):
            after, value, present = memory.advance(bank, "A", key, memory.empty[:-1])
            self.assertEqual(present, found)
            self.assertTrue(self.torch.equal(after, expected))
            self.assertTrue(self.torch.equal(value, payload if found else memory.empty[:-1]))
        bank, value, present = memory.advance(bank, "C", "JM", payload)
        self.assertFalse(present)
        self.assertTrue(self.torch.equal(value, memory.empty[:-1]))
        self.assertTrue(self.torch.equal(bank, absent))


@unittest.skipUnless(QWEN, "requires Qwen extras")
class MemoryAttentionTests(unittest.TestCase):
    def test_eager_block_19_matches_historical_truncated_qwen_observation(self):
        import torch
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
        from residual_assembly.backends.qwen35.latent_memory import LatentMemory

        # Exercise the installed Transformers hook surface using small, untrained weights.
        config = Qwen3_5TextConfig(attn_implementation="eager", vocab_size=128, hidden_size=32,
                                   intermediate_size=32, head_dim=8, num_hidden_layers=24,
                                   layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 6,
                                   num_attention_heads=16, num_key_value_heads=4,
                                   linear_key_head_dim=8, linear_value_head_dim=8,
                                   linear_num_key_heads=2, linear_num_value_heads=4)
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(19)
            body = Qwen3_5TextModel(config).to(torch.bfloat16).eval()
            router = LatentMemory.__new__(LatentMemory)
            router.model = SimpleNamespace(model=body)
            router.ids = {symbol: ord(symbol) for symbol in "ABCDIJKM:01\n"}
            hooks = [dict(m._forward_hooks) for m in body.modules()]
            inputs = []
            with body.register_forward_pre_hook(lambda _, args: inputs.append(args[0])):
                _, _, actual = router._digit_routes("B", "M")
            self.assertEqual([dict(m._forward_hooks) for m in body.modules()], hooks)
            self.assertEqual(len(body.layers), 24)

            def last_margins():
                out = body(inputs[0], use_cache=False, output_attentions=True)
                query = out.attentions[-1][:, 12, 8]
                return query[:, 5].float() - query[:, 1].float()

            self.assertFalse(torch.equal(actual, last_margins()))
            body.layers = body.layers[:20]  # Replay the original owned-model read.
            self.assertTrue(torch.equal(actual, last_margins()))
