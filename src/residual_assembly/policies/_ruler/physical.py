"""Observe the unchanged decoder kernel and independently replay physical endpoints."""
import base64
import json
import math
import zlib
import time
from contextlib import ExitStack
import numpy as np

from .fwe import require, sha


def digest_tensor(t):
    import torch
    t = t.detach().contiguous()
    require(t.dtype == torch.bfloat16 and t.device.type == "cpu" and t.numel() == 2560, "BF16 CPU hidden row")
    return sha(t.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes())


def disk_row(checkpoint, token):
    key = "model.language_model.embed_tokens.weight"
    shard = json.loads((checkpoint/"model.safetensors.index.json").read_bytes())["weight_map"][key]
    with (checkpoint/shard).open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        tensor = json.loads(f.read(size))[key]
        lo, hi = tensor["data_offsets"]
        require(tensor["dtype"] == "BF16" and tensor["shape"] == [248320,2560] and
                hi-lo == 248320*5120 and 0 <= token < 248320, "on-disk embedding layout")
        f.seek(8+size+lo+token*5120)
        raw = f.read(5120)
        require(len(raw) == 5120, "short checkpoint row")
        return sha(raw)


def checked_address(speller, ids, board, ordinal, anchor="slot"):
    # This extra duplicate check is for the study staging table. Repeated anchors are legal.
    from .machine import address
    start, end, matches = address(speller, ids, anchor, ordinal)
    words = board.split(" ")
    require(words[:1] == [""] and words[2::2] == [anchor]*matches and
            len(words) == 2*matches+1, "malformed_staging_table")
    require(len(set(words[1::2])) == matches, "duplicate_payload")
    return start, end, matches


def measure(machine, spec, anchor="slot"):
    import torch
    engine = machine.engine
    board = spec["board"]
    ids = engine.encode(board)
    result = dict(input_ids=ids, board_sha256=sha(board.encode()), ordinal=spec["ordinal"],
                  anchor=anchor, source_input=None, decoder=[], norm=[], head=[], decisions=[])
    tick = time.monotonic()
    def embedding(module, args, output):
        if result["source_input"] is None:
            result["source_input"] = dict(ids=args[0][0].tolist(), rows=[digest_tensor(x) for x in output[0]])

    def decoder(module, args, kwargs):
        cache = kwargs["past_key_values"]
        result["decoder"].append(dict(input_ids=kwargs["input_ids"][0].tolist(),
                                      cache_before=None if cache is None else int(cache.get_seq_length()),
                                      use_cache=kwargs["use_cache"]))

    def norm(module, args, output):
        result["norm"].append(dict(input_sha256=digest_tensor(args[0][0,-1]),
                                   output_sha256=digest_tensor(output[0,-1])))

    def head(module, args, output):
        nonlocal tick
        result["head"].append(dict(input_sha256=digest_tensor(args[0][0]), tied=(
            module.weight is engine.body.embed_tokens.weight), shape=list(output.shape),
            dtype=str(output.dtype), module=module.__class__.__name__))
        result["decisions"].append(capture(output, time.monotonic()-tick))
        tick = time.monotonic()

    with torch.inference_mode(), ExitStack() as hooks:
        hooks.enter_context(engine.body.embed_tokens.register_forward_hook(embedding))
        hooks.enter_context(engine.body.register_forward_pre_hook(decoder, with_kwargs=True))
        hooks.enter_context(engine.body.norm.register_forward_hook(norm))
        hooks.enter_context(engine.head.register_forward_hook(head))
        try:
            start, end, matches = checked_address(machine, ids, board, spec["ordinal"], anchor)
        except ValueError as exc:
            return dict(**result, refusal=str(exc))
        trace, = machine.run([ids], [anchor], [spec["ordinal"]], ["copy_return"], cap=end-start+1)
    return dict(**result, machine=trace, bounds=[start,end], matches=matches)


def terminal(tok, ids, cap):
    for n, token in enumerate(ids, 1):
        if "\n" in tok.decode(ids[:n], skip_special_tokens=True):
            return "LF", n
        if token == tok.token_to_id("<|im_end|>"):
            return "EOS", n
        if n == cap:
            return "cap", n
    return None, len(ids)


def replay(spec, result, tok, disk_row, anchor="slot"):
    ids = tok.encode(spec["board"], add_special_tokens=False).ids
    require(ids == result["input_ids"] == spec["input"] and
            result["board_sha256"] == sha(spec["board"].encode()) and
            (result["anchor"],result["ordinal"]) == (anchor,spec["ordinal"]), "input identity")
    if "refusal" in spec:
        require(result.get("refusal") == spec["refusal"] and result["source_input"] is None and
                "machine" not in result and all(not result[k] for k in ("decisions","decoder","head","norm")),
                "negative case reached decoder or wrong guard")
        return dict(passed=True, refusal=spec["refusal"], steps=[])
    start, end = spec["span"]
    words = spec["board"].split()
    require(words[2*(spec["ordinal"]-1)] == spec["text"][1:-1] and
            result["bounds"] == [start,end] and result["matches"] == words.count(anchor) and
            ids[start:end]+[198] == spec["ids"], "bound source span")
    captured = result["source_input"]
    require(captured == dict(ids=ids, rows=[disk_row(t) for t in ids]), "staged input embedding")
    winners, steps, finite_unique = [], [], True
    for i, (d, nr, hd, dec) in enumerate(zip(result["decoder"],result["norm"],result["head"],
                                             result["decisions"],strict=True)):
        require(i < len(spec["ids"]), "extra head projection")
        require(d == dict(input_ids=ids if i==0 else [winners[-1]], use_cache=True,
                          cache_before=None if i==0 else len(ids)+i-1), "decoder feedback or cache")
        row_hash = captured["rows"][start+i] if i < end-start else disk_row(198)
        require(nr["input_sha256"] == row_hash and hd == dict(input_sha256=nr["output_sha256"],
                tied=True, shape=[1,248320],dtype="torch.bfloat16",module="Linear"), "residual or head wiring")
        logits = observation(dec)
        w = int(np.argmax(logits))
        top = float(logits[w])
        uniq = bool(np.isfinite(logits).all() and np.count_nonzero(logits==top)==1)
        second = np.partition(logits, -2)[-2]
        winners.append(w)
        finite_unique &= uniq
        steps.append(dict(input_ids=d["input_ids"], cache_before=d["cache_before"],
                          source_token=spec["ids"][i], table_token=start+i if i < end-start else None,
                          pre_norm_sha256=row_hash, head_input_sha256=hd["input_sha256"],
                          tied=hd["tied"], winner=w, unique_finite=uniq, top_hex=top.hex(),
                          runner_up_hex=float(second).hex(), seconds=dec["seconds"],
                          projection_bf16_sha256=sha((logits.view("<u4") >> 16).astype("<u2").tobytes())))
    stop, n = terminal(tok,winners,len(spec["ids"]))
    require(n == len(winners) and stop is not None, "invalid terminal or incomplete run")
    text = tok.decode(winners, skip_special_tokens=True)
    require(result["machine"] == dict(role="copy_return", start=start,end=end-1, valid=True,
            matches=result["matches"], tokens=winners,text=text,stop=stop,
            copy_piece_matches=[a==b for a,b in zip(winners,ids[start:end])],
            boundary_write=len(winners)==end-start+1), "physical trace disagrees with full head")
    return dict(passed=finite_unique and winners==spec["ids"] and text==spec["text"] and stop=="LF",
                ids=winners,text=text,stop=stop,eos_id=248046,lf_id=198,steps=steps)


VOCAB = 248320


def projection(encoded):
    compressed = base64.b64decode(encoded, validate=True)
    stream = zlib.decompressobj()
    raw = stream.decompress(compressed, VOCAB*2+1)
    require(stream.eof and not stream.unused_data and len(raw) == VOCAB*2, "vocabulary projection size")
    bits = np.frombuffer(raw, dtype="<u2").astype("<u4") << 16
    return bits.view("<f4")


def observation(value):
    require(set(value) == {"bf16_zlib_b64", "seconds"} and type(value["seconds"]) in (int, float)
            and math.isfinite(value["seconds"]) and 0 <= value["seconds"] <= 300, "physical observation")
    return projection(value["bf16_zlib_b64"])


def capture(logits, seconds):
    import torch
    logits = logits.detach().reshape(-1)
    require(logits.dtype == torch.bfloat16 and logits.numel() == VOCAB, "BF16 head projection")
    raw = logits.view(torch.uint16).cpu().numpy().astype("<u2", copy=False).tobytes()
    return dict(bf16_zlib_b64=base64.b64encode(zlib.compress(raw)).decode(), seconds=seconds)


