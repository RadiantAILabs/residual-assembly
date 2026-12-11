#!/usr/bin/env python3
"""Run one fresh physical copy, then challenge only its recorded test projections."""
import argparse
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
from residual_assembly.compiler import compile_program
from residual_assembly.runtime.policy import execute
from residual_assembly.policies._ruler.adapters import LiveQwen, using_provider
from residual_assembly.policies._ruler.fwe import require
from residual_assembly.policies._ruler.requests import digest

HERE = Path(__file__).resolve().parent


class CopyCheck(LiveQwen):
    def __init__(self, checkpoint):
        super().__init__(checkpoint)
        self.recorded = None
        self.spec = None
        self.forwards = 0

    def observe_copy(self, ticket, spec):
        if self.recorded is None:
            self.recorded = super().observe_copy(ticket, spec)
            self.spec = deepcopy(spec)
            self.forwards += len(self.recorded["decisions"])
        require(self.spec == spec, "Different synthetic board")
        return self.recorded


def check(checkpoint):
    packet = json.loads((HERE / "fwe-live-copy.json").read_bytes())
    plan = compile_program(HERE.parent / "ruler.ra")
    provider = CopyCheck(checkpoint)
    with using_provider(provider):
        first = execute(plan, packet)
        observed = next(step["value"] for step in first["trace"] if step.get("call") == "qwen_read")
        require(first["value"] == "\n1. **plum**\n2. **pear**\n3. **mint**\n" and observed["passed"],
                "Synthetic physical splice")
        # Preserve argmax and feed-back IDs. A second equal maximum must close the release.
        first_read = provider.recorded["decisions"][0]
        values = np.frombuffer(zlib.decompress(base64.b64decode(first_read["bf16_zlib_b64"])), dtype="<u2").copy()
        winner = observed["ids"][0]
        require(winner < len(values) - 1, "Synthetic challenge needs a later vocabulary entry")
        values[winner + 1] = values[winner]
        first_read["bf16_zlib_b64"] = base64.b64encode(zlib.compress(values.tobytes())).decode()
        challenged = execute(plan, packet)
        require(challenged["value"] == "\n1. **plum**\n2. **pear**\n3. **mimt**\n"
                and any(s.get("unless") == "valid" and s["taken"] for s in challenged["trace"]),
                "Tied observed projection released a copy")
    return dict(live_synthetic_copy_runs=1, live_decoder_head_decisions=provider.forwards,
                live_generation_calls=0, raw_native_source="explicit synthetic input", endpoint=observed,
                utf8_result_sha256=digest(first["value"]), challenged_tied_projection_tests=1,
                challenged_tape_fallback_sha256=digest(challenged["value"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    print(json.dumps(check(parser.parse_args().model), indent=2, sort_keys=True))
