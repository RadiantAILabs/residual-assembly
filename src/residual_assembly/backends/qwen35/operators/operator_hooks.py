"""Fit-backed activation edits for a single Qwen generation lane."""
import hashlib
from contextlib import ExitStack, contextmanager
from importlib.resources import files

import torch
import torch.nn.functional as F

from residual_assembly.compiler import build_plan


def load_banks(manifest):
    from safetensors.torch import load
    banks = {}
    for name, entry in manifest.items():
        # Only the manifest synthesized from validated instructions reaches here.
        payload = (files("residual_assembly") / "assets" / entry["path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name} operator bank")
        banks[name] = load(payload)
    return banks


def restore(candidate, reference, measure):
    length = measure(candidate)
    target = measure(reference)
    if length == 0:
        if target == 0:
            return candidate
        raise ValueError("Cannot restore nonzero RMS to a zero residual")
    return candidate * (target / length)


def rms(x):
    return x.square().mean().sqrt()


def block12(reference, ops, banks):
    """Apply the plan's ordered edits to the last-position residual after twelve blocks."""
    x = reference
    for spec in ops:
        op = spec["op"]
        if op in ("subtract_pca", "redirect_pca"):
            if spec["fraction"] == 0:
                continue
            fit = banks["fit"]
            basis = fit["U"]
            destination = basis if op == "subtract_pca" else fit["W"]
            x = x - spec["fraction"] * (destination @ (basis.T @ (x - fit["mu"])))
        elif op == "add_task":
            if spec["shared"] == 0 and spec["specific"] == 0:
                continue
            fit, task = banks["fit"], spec["task"]
            # d is the archived, directly estimated sum s + q before subtraction rounding.
            if spec["shared"] == spec["specific"]:
                delta = spec["shared"] * fit[task + ".d"]
            else:
                delta = spec["shared"] * fit["s"] + spec["specific"] * fit[task + ".q"]
            x = x + delta
        elif op == "scale":
            x = x * spec["gain"]
        elif op in ("add_shared", "add_format"):
            if spec["gain"] != 0:
                key = "s" if op == "add_shared" else "format_shift"
                x = x + spec["gain"] * banks["fit"][key]
        elif op == "add_signal":
            if spec["gain"] != 0:
                key = spec["task"] + "." + spec["direction"]
                x = x + spec["gain"] * banks["signal"][key]
        elif op == "restore_rms":
            # L2 ratios equal RMS ratios at constant width. Match the B12 fit implementation.
            x = restore(x, reference, torch.norm)
    return x


def post_attention(natural, addressed, ops):
    """Edit the addressed residual using the native residual as the gain and RMS reference."""
    x = addressed
    for spec in ops:
        if spec["op"] == "restore_rms":
            x = restore(x, natural, rms)
        elif spec["op"] == "scale":
            x = x * spec["gain"]
        else:
            gain = spec["gain"]
            if gain == 0:
                x = natural
            elif gain != 1:
                x = natural + gain * (x - natural)
    return x


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


class ControlHooks:
    """Manage prefill edits at block index 11 and per-decision edits at index 27."""

    def __init__(self, engine, config, trace):
        self.banks = load_banks(build_plan(config)["banks"])
        self.b12, self.post27 = config["b12"], config["post27"]
        self.layer12 = engine.body.layers[11]
        self.layer27 = engine.body.layers[27]
        self.trace = trace

    def rounded(self, stage, before, ideal, dtype, addressed=None):
        applied = ideal.to(dtype)
        if not torch.isfinite(applied).all():
            raise ValueError(f"{stage} produced a nonfinite residual")
        if self.trace:
            trace = dict(
                before_sha256=digest(before),
                ideal_fp32_sha256=digest(ideal),
                after_sha256=digest(applied),
                before_rms=float(rms(before.float())),
                after_rms=float(rms(applied.float())),
            )
            if addressed is not None:
                trace["addressed_sha256"] = digest(addressed)
            self.witness[stage] = trace
        return applied

    def edit_block(self, module, args, output):
        before = output[0, -1]
        ideal = block12(before.float(), self.b12, self.banks)
        result = output.clone()
        result[0, -1] = self.rounded("b12", before, ideal, output.dtype)
        return result

    def capture_skip(self, module, args):
        self.skip = args[0][0, -1]

    def capture_gate(self, module, args, output):
        dim = self.layer27.self_attn.head_dim
        # Each head's query projection packs its query followed by its gate.
        gate = output.view(*output.shape[:-1], -1, 2 * dim).chunk(2, dim=-1)[1]
        self.gate = gate.reshape(*output.shape[:-1], -1).sigmoid()[0, -1, dim:2 * dim]

    def project_addressed(self, module, args, output):
        if self.selected is None:
            return
        dim = self.layer27.self_attn.head_dim
        alternate = args[0].clone()
        alternate[0, -1, dim:2 * dim] = self.selected * self.gate
        # Keep the native full projection shape and two BF16 roundings (projection, residual add).
        projected = F.linear(alternate, module.weight, module.bias)
        self.addressed = self.skip + projected[0, -1]

    def edit_post_attention(self, module, args):
        before = args[0][0, -1]
        addressed = before if self.addressed is None else self.addressed
        ideal = post_attention(before.float(), addressed.float(), self.post27)
        applied = self.rounded("post27", before, ideal, before.dtype, addressed)
        # DecoderLayer retains this tensor as its MLP skip before calling layernorm.
        # Update the shared storage so both the skip and MLP see exactly the same BF16 row.
        before.copy_(applied)

    @contextmanager
    def at_step(self, step, *, apply_b12=True):
        self.witness = {}
        self.selected = self.addressed = None
        with ExitStack() as hooks:
            if step == 0 and self.b12 and apply_b12:
                hooks.callback(self.layer12.register_forward_hook(self.edit_block).remove)
            if self.post27:
                layer = self.layer27
                hooks.callback(layer.input_layernorm.register_forward_pre_hook(self.capture_skip).remove)
                hooks.callback(layer.self_attn.q_proj.register_forward_hook(self.capture_gate).remove)
                hooks.callback(layer.self_attn.o_proj.register_forward_hook(self.project_addressed).remove)
                hooks.callback(layer.post_attention_layernorm.register_forward_pre_hook(self.edit_post_attention).remove)
            yield
