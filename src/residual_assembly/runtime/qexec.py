"""Execute a compiled TARDIS plan on the local Qwen checkpoint."""
import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from residual_assembly.compiler import load_plan
from ..language import LANGUAGE_VERSION

from .qrun import live


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate search input key: {name!r}")
        result[name] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language-version", "--version", action="version",
                        version=f"Residual Assembly language {LANGUAGE_VERSION}",
                        help="print the supported RA language version and exit")
    parser.add_argument("plan", type=Path)
    parser.add_argument("--model", type=Path, help="Offline BF16 Qwen3.5-4B-Base checkpoint")
    parser.add_argument("--deployment", metavar="MODULE:FACTORY", help="Evidence or native composition deployment factory")
    parser.add_argument("--handoff", metavar="MODULE:FACTORY",
                        help="Observe interpreter stages or return typed projections from a trusted handler")
    parser.add_argument("--words", nargs="+", help="Source words in input order")
    parser.add_argument("--anchor", help="Word to match in an occurrence program")
    parser.add_argument("--ordinal", type=int, help="One-based requested occurrence")
    parser.add_argument("--prompt-file", type=Path, help="Input text or data for the compiled program")
    parser.add_argument("--full-policy-trace", action="store_true", help="Include large policy intermediates in the trace")
    parser.add_argument("--execution", choices=("sequential", "batched", "shared-batched"),
                        help="Composition execution mode (default: sequential)")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Composition model device (default: cpu)")
    parser.add_argument("--precision", choices=("bf16", "fp16"), help="Composition precision (FP16 requires CUDA)")
    parser.add_argument("--batch-policy", choices=("exact", "candidate"),
                        help="Composition arithmetic: preserve singleton geometry (exact, default) or permit wider "
                             "batches and shared-batched proper-prefix splits (candidate)")
    parser.add_argument("--cache-trace", type=Path, metavar="DIR", help="Save per-decision cache observations to a new directory")
    parser.add_argument("--cache-tensors", action="store_true", help="Also save exact cache tensors in the trace directory")
    parser.add_argument("--counters", nargs=2, metavar=("A", "B"), help="Two unsigned decimal counter inputs")
    parser.add_argument("--cap", type=int, help="Maximum counter-machine steps")
    parser.add_argument("--load-bank", type=Path, help="Load initial memory tensor for a memory plan")
    parser.add_argument("--save-bank", type=Path, help="Save final memory tensor after a memory plan")
    args = parser.parse_args()
    scopes = ExitStack()
    receipts = None
    try:
        config = load_plan(args.plan)
        if args.handoff:
            from .evidence import load_deployment
            from .handoffs import handoffs

            handler = load_deployment(args.handoff, option="--handoff")
            name = args.handoff.rsplit(":", 1)[1]
            receipts = scopes.enter_context(handoffs(handler, name=name))
        if args.full_policy_trace and "policy" not in config:
            parser.error("--full-policy-trace requires a policy program")
        if (args.execution or args.device or args.precision or args.batch_policy) and not (
                "generations" in config or "native_program" in config or "graph" in config):
            parser.error("--execution, --device, --precision and --batch-policy apply to generation composition")
        if "evidence_program" in config:
            if (not args.prompt_file or args.model or args.counters or args.cap is not None or args.words
                    or args.anchor is not None or args.ordinal is not None or args.cache_trace
                    or args.cache_tensors or args.load_bank or args.save_bank):
                parser.error("Evidence programs take --prompt-file JSON and the semantic writer takes --deployment")
            from .evidence import execute, load_deployment

            composed = len(config["evidence_program"]) > 1
            if composed != (args.deployment is not None):
                parser.error("Supply --deployment MODULE:FACTORY for the composed semantic writer only")
            packet = json.loads(args.prompt_file.read_text(encoding="utf-8"))
            port = load_deployment(args.deployment) if composed else None
            print(json.dumps(execute(config, packet, deployment=port), ensure_ascii=False, allow_nan=False))
            return
        if args.deployment is not None and "native_program" not in config:
            parser.error("--deployment requires a semantic evidence writer or native composition plan")
        if "policy" in config:
            if (not args.prompt_file or args.counters or args.cap is not None or args.words
                    or args.anchor is not None or args.ordinal is not None or args.cache_trace
                    or args.cache_tensors or args.load_bank or args.save_bank):
                parser.error("Policy programs take --prompt-file JSON and optional --model")
            from .policy import execute
            packet = json.loads(args.prompt_file.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
            print(json.dumps(execute(config, packet, args.model, args.full_policy_trace), ensure_ascii=False, allow_nan=False))
            return
        if "grid_tick_source" in config:
            if (not args.prompt_file or args.counters or args.cap is not None or args.words
                    or args.anchor is not None or args.ordinal is not None or args.cache_trace
                    or args.cache_tensors or args.load_bank or args.save_bank):
                parser.error("Arcade replay takes --prompt-file with an opening board and steering keys")
            from ..compiler.grid_tick_plan import build
            from ..backends.qwen35.arcade import replay

            for turn in replay(build(config)["instructions"], args.prompt_file.read_text(), args.model):
                print(json.dumps(turn), flush=True)
            return
        if not args.model:
            parser.error("--model is required for this target")
        if "memory_source" in config:
            if (not args.prompt_file or args.words or args.anchor is not None or args.ordinal is not None
                    or args.cache_trace or args.cache_tensors or args.counters or args.cap is not None):
                parser.error("Memory plans take --prompt-file JSON and optional --load-bank/--save-bank")
            from ..backends.qwen35.memory_runtime import live as run_memory

            result = run_memory(config, args.model, args.prompt_file, args.load_bank, args.save_bank)
            print(json.dumps(result))
            return
        if args.load_bank or args.save_bank:
            parser.error("--load-bank and --save-bank require a memory plan")
        if "counter_ops" in config:
            if (args.counters is None or args.words or args.prompt_file or args.anchor is not None
                    or args.ordinal is not None or args.cache_trace or args.cache_tensors):
                parser.error("Counter plans take --counters A B and an optional --cap")
            from ..backends.qwen35.counter_machine import Cell, execute

            for row in execute(Cell(args.model), config["counter_ops"], *args.counters, cap=args.cap):
                print(json.dumps(row), flush=True)
            return
        if args.counters is not None or args.cap is not None:
            parser.error("--counters and --cap require a counter plan")
        if "board_ops" in config or "record_ops" in config:
            if (not args.model or not args.prompt_file or args.words or args.cache_trace
                    or args.cache_tensors or args.anchor is not None or args.ordinal is not None):
                parser.error("Data programs require --model and literal input in --prompt-file")
            from residual_assembly.backends.qwen35.board_runtime import execute
            print(json.dumps(execute(config, args.model, args.prompt_file.read_text().removesuffix("\n"))))
            return
        if "occurrence" in config:
            if not args.model or not args.prompt_file or args.words or args.cache_trace or args.cache_tensors:
                parser.error("Occurrence programs require --model, --prompt-file, --anchor and --ordinal")
            from ..backends.qwen35.occurrence import execute
            result = execute(config, args.model, args.prompt_file.read_text().rstrip("\n"), args.anchor, args.ordinal)
            print(json.dumps(result))
            return
        if args.anchor is not None or args.ordinal is not None:
            parser.error("--anchor and --ordinal apply to occurrence programs")
        if args.cache_tensors and args.cache_trace is None:
            parser.error("--cache-tensors requires --cache-trace DIR")
        if args.cache_trace and ("binding" not in config or not args.model):
            parser.error("Cache tracing requires live execution of a source-span program")
        if "search_steps" in config:
            if not args.prompt_file or args.words:
                parser.error("Search programs require a JSON object in --prompt-file")
            packet = json.loads(args.prompt_file.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
            if not isinstance(packet, dict):
                parser.error("Search input must be a JSON object")
            from ..backends.qwen35.search import live_search
            result = live_search(config, args.model, packet)
        elif "graph" in config:
            if not args.model or not args.prompt_file or args.words or args.execution or args.batch_policy:
                parser.error("Graph programs take --model and --prompt-file JSON and run in source order")
            from ..backends.qwen35.graph import live

            request = json.loads(args.prompt_file.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
            result = live(config, args.model, request, device=args.device or "cpu",
                          precision=args.precision or "bf16")
        elif "native_program" in config:
            if not args.prompt_file or args.words:
                parser.error("Native generation composition takes --prompt-file")
            if args.execution not in (None, "sequential") or args.batch_policy is not None:
                parser.error("Native handoffs execute in source order and take no RA batch policy")
            from .evidence import load_deployment
            from .native_program import live as run_native

            result = run_native(config, args.model, args.prompt_file.read_bytes(), device=args.device or "cpu",
                                precision=args.precision or "bf16",
                                deployment=load_deployment(args.deployment) if args.deployment else None)
        elif "generations" in config:
            if not args.prompt_file or args.words:
                parser.error("Generation composition takes literal input in --prompt-file")
            from ..backends.qwen35.composition import live_composition
            result = live_composition(config, args.model, args.prompt_file.read_bytes().decode("utf-8"),
                                      execution=args.execution or "sequential", device=args.device or "cpu",
                                      precision=args.precision or "bf16", batch_policy=args.batch_policy or "exact")
        elif "residual_lookup" in config:
            if not args.prompt_file or args.words:
                parser.error("Residual lookup takes the complete original request in --prompt-file")
            from ..backends.qwen35.residual_lookup import execute
            result = execute(config, args.model, args.prompt_file.read_bytes().decode("utf-8"))
        elif "literal_order" in config:
            if not args.prompt_file or args.words:
                parser.error("Literal generation takes raw data in --prompt-file")
            from ..backends.qwen35.literal_runtime import live_literal
            result = live_literal(config, args.model, args.prompt_file.read_bytes().decode("utf-8"))
        elif "binding" in config:
            if not args.model or not args.prompt_file or args.words:
                parser.error("Source-span programs require --model and --prompt-file")
            from residual_assembly.backends.qwen35.transfer_runtime import live_prompt
            prompt = args.prompt_file.read_bytes().decode("utf-8") if "read_site" in config else args.prompt_file.read_text().rstrip("\n")
            if args.cache_trace is None:
                result = live_prompt(config, args.model, prompt)
            else:
                from residual_assembly.backends.qwen35.cache_trace import CacheTrace
                dest = args.cache_trace
                if dest.exists():
                    parser.error(f"Trace destination already exists: {dest}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=dest.parent) as tmp:
                    stage = Path(tmp) / "trace"
                    stage.mkdir()
                    trace = CacheTrace(stage, args.cache_tensors, args.plan, args.model, prompt)
                    result = live_prompt(config, args.model, prompt, cache_trace=trace)
                    trace.finish()
                    stage.rename(dest)
        else:
            if args.prompt_file or bool(args.model) != bool(args.words):
                parser.error("Reversal execution requires --model and --words together")
            result = live(config, args.model, args.words)
        print(json.dumps(result))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    finally:
        scopes.close()
        if receipts is not None:
            print(json.dumps({"handoff": args.handoff, "projections": receipts}), file=sys.stderr)


if __name__ == "__main__":
    main()
