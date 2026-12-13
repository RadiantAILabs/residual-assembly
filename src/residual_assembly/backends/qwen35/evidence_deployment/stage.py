"""Single-stage process entry for releases with overlapping module names."""
import importlib
import json
import resource
import sys
import time

from . import intercepted
from .environment import NativeCalls, ZERO_COST, encode, numerical_threads, validate_fd


def run_stage(stage, name, operator, data, config):
    calls = NativeCalls(config, native_writer=stage == "writer" and intercepted())
    run = importlib.import_module("." + stage, __package__).run
    started = time.monotonic()
    from .provenance import Entries
    calls.entries = Entries()
    try:
        calls.entries.add(operator)
        import torch
        with torch.inference_mode():
            result, methods = run(data, operator, calls)
    finally:
        calls.entries.close()
    cost = {k: sum(c["cost"][k] for c in calls.calls) for k in ZERO_COST}
    cost.update(calls=calls.calls, seconds=time.monotonic()-started,
                maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return dict(result=result, methods=dict(core_callable=name, entries=calls.entries.records, route=methods), cost=cost)


def main():
    stage, fd = sys.argv[1:]
    validate_fd(int(fd))
    numerical_threads(stage)
    message = json.load(sys.stdin)
    module, name = message["function"].split(":")
    operator = getattr(importlib.import_module(module), name)
    sys.stdout.buffer.write(encode(run_stage(stage, message["function"], operator, message["data"], message["config"])))


if __name__ == "__main__":
    main()
