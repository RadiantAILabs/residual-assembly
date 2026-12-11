"""Single-stage process entry for releases with overlapping module names."""
import importlib
import json
import resource
import sys
import time

from .environment import NativeCalls, ZERO_COST, encode, numerical_threads, validate_fd

def main():
    stage, fd = sys.argv[1:]
    validate_fd(int(fd))
    numerical_threads(stage)
    message = json.load(sys.stdin)
    module, name = message["function"].split(":")
    operator = getattr(importlib.import_module(module), name)
    calls = NativeCalls(message["config"])
    run = importlib.import_module("." + stage, __package__).run
    started = time.monotonic()
    from .provenance import Entries
    calls.entries = Entries()
    calls.entries.add(operator)
    import torch
    with torch.inference_mode():
        result, methods = run(message["data"], operator, calls)
    cost = {k: sum(c["cost"][k] for c in calls.calls) for k in ZERO_COST}
    cost.update(calls=calls.calls, seconds=time.monotonic()-started,
                maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    calls.entries.close()
    sys.stdout.buffer.write(encode(dict(result=result, methods=dict(core_callable=message["function"],entries=calls.entries.records,route=methods), cost=cost)))
if __name__ == "__main__":
    main()
