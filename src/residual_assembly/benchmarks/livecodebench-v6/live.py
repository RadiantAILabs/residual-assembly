"""Generate LiveCodeBench frozen Qwen stages for a public publisher item."""
import argparse
import fcntl
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inspect", "capture", "run"), help="Generate checkpoint stages or continue through publisher receipts and RA")
    p.add_argument("--item", type=Path, required=True, help="Public-only AtCoder or LeetCode raw JSON")
    p.add_argument("--model", type=Path, help="Installed pinned Qwen3.5-4B checkpoint directory")
    p.add_argument("--work", type=Path, help="Dedicated private runtime directory for this item")
    p.add_argument("--receipts", type=Path, help="Trusted owner's signed public receipt directory (run)")
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu", help="Native, rank and writer device; original experiments used H100 NVL")
    a = p.parse_args(argv)
    import contextlib
    from live_support.inputs import prepare
    from live_support.store import load
    from live_support.common import digest, need
    os.umask(0o077)
    item = load(a.item)
    row, examples, abi = prepare(item)
    from live_support.store import sha_text
    if a.action == "inspect":
        print(sha_text(row["prompt"]))
        return 0
    if not a.model or not a.work:
        p.error("--model and --work are required for capture and run")
    from live_support.owner import approved
    approved(row["prompt"])
    from prepare import numeric_suite
    numeric_suite(examples,abi["fn_name"])
    root = a.work.resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root/"live.lock").open("a") as lock, contextlib.ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from live_support.engine import Engine, producer_sha
        engines = {}
        def resident(device=None):
            device = device or a.device
            if device not in engines:
                engines[device] = Engine(a.model.resolve(), device=device)
                import torch
                stack.enter_context(torch.inference_mode())
            return engines[device]
        if (root/"capture.json").exists():
            capture = load(root/"capture.json")
            need(capture["runtime"]["producer_sha256"] == producer_sha(), "work directory belongs to another producer revision")
            need(capture["runtime"]["device"] == a.device, "work directory belongs to another device")
            need(capture["public_item"] == digest([row,examples,abi]), "work directory belongs to another item")
            from live_support.engine import verify
            verify(a.model.resolve())
        else:
            from live_support.capture import capture as generate
            eng = resident()
            from live_support.sampler import predict
            from live_support.writer import writer
            from live_support.rank import rank
            capture = generate(root,row,examples,abi,eng,predict,writer,rank)
        if a.action == "capture":
            print(root/"capture.json")
            return 0
        from live_support.finish import finish
        return finish(root,row,examples,abi,capture,resident,a.receipts,a.model.resolve(),HERE)

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, ImportError) as error:
        sys.exit(str(error))
