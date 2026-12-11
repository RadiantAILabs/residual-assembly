"""Record the live Qwen source-span executor's cache without changing its forwards."""

import hashlib
import json

import torch


def tensors(cache):
    """Expose attention KV and recurrent cache fields as contiguous CPU tensors."""
    result = {}
    for index, layer in enumerate(cache.layers):
        for name in ("keys", "values", "conv_states", "recurrent_states"):
            field = getattr(layer, name, None)
            entries = field.items() if isinstance(field, dict) else [(None, field)]
            for slot, tensor in entries:
                if tensor is None:
                    continue
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError(f"Unsupported cache field at layer {index}: {name}")
                key = f"layer.{index}.{name}"
                if slot is not None:
                    key += f".{slot}"
                result[key] = tensor.detach().cpu().contiguous()
    if not result:
        raise ValueError("No Qwen cache state was available for the trace")
    return result


def digest(tensor):
    """Hash the stored bytes, preserving the tensor's original precision."""
    return hashlib.sha256(memoryview(tensor.view(torch.uint8).numpy()).cast("B")).hexdigest()


class CacheTrace:
    """Track the cache used to choose each token and the cache retained for the next."""

    def __init__(self, directory, raw, plan, model, prompt):
        self.directory = directory
        self.raw = raw
        self.previous = {}
        self.data = dict(
            format="tardis.cache-trace/1",
            plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
            model=str(model),
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            torch=str(torch.__version__),
            decisions=[],
        )

    def snapshot(self, state, name):
        if self.raw:
            from safetensors.torch import save_file

            save_file(state, str(self.directory / (name + ".safetensors")))
        return {
            key: dict(shape=list(value.shape), dtype=str(value.dtype),
                      sha256=digest(value), l2=float(value.float().norm()))
            for key, value in state.items()
        }

    def record(self, step, inputs, token, chosen, forward_cache, clean_cache):
        name = f"{step:04d}-decision"
        state = tensors(forward_cache)
        snapshots = {name: self.snapshot(state, name)}
        retained = name
        row = dict(
            step=step,
            input_ids=inputs.copy(),
            emitted_token=token,
            source_slot=chosen,
            consumed_cache=self.previous_name if step else None,
            decision_cache=name,
            snapshots=snapshots,
        )
        if clean_cache is not None:
            retained = f"{step:04d}-clean"
            clean = tensors(clean_cache)
            if clean.keys() != state.keys():
                raise ValueError("Clean and decision prefills expose different cache fields")
            snapshots[retained] = self.snapshot(clean, retained)
            row["prefill_delta_l2"] = {
                key: float((value.float() - clean[key].float()).norm())
                for key, value in state.items()
            }
        row["retained_cache"] = retained
        if self.previous:
            row["changed_since_consumed"] = [
                key for key, value in snapshots[retained].items()
                if value["sha256"] != self.previous.get(key)
            ]
        self.previous = {key: value["sha256"] for key, value in snapshots[retained].items()}
        self.previous_name = retained
        self.data["decisions"].append(row)

    def finish(self):
        self.data["raw_tensors"] = self.raw
        manifest = json.dumps(self.data, indent=2, allow_nan=False)
        (self.directory / "manifest.json").write_text(manifest + "\n")
