"""Validate the released warm checkpoint before constructing either model engine."""
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
from tempfile import TemporaryDirectory

REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MANIFEST = "a53e2ca5562b40bc8d428b44b3be556d84a3078e7e65d9a51c5bb31e265df8dd"
PACKAGES = {"torch": "2.10.0", "transformers": "5.21.0", "tokenizers": "0.23.3", "safetensors": "0.8.0"}


PROGRAMS = {
    "gpqa-comparison": "7aa39f68525f78eaafa188d1f1919a2db4bc93868eea4ae0ab86c0caa9c45548",
    "gpqa-reversed": "d2465e64eaf8586f6a493c759a8dd120d4cd8475cd6f5da8003e370fdc4852b0",
    "gpqa-prediction-long": "bd3a3d98edceb4150e5713214870f694e7038485c64d7ec9cbcc0c443ca128db",
    "gpqa-match": "6de6740e422b687d5d0669d4b0ff9298f08a00d1ad9db7895f35330390b61e11",
}


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Checkpoint:
    def __init__(self, model, package):
        self.model = model.resolve(strict=True)
        self.package = package

    def __enter__(self):
        manifest = self.package / "upstream/rank/posttrained-files.sha256"
        if file_sha(manifest) != MANIFEST:
            raise ValueError("Wrong checkpoint manifest")
        revision_file = self.model / "REVISION"
        if revision_file.exists() and revision_file.read_text().strip() != REVISION:
            raise ValueError("Wrong Qwen revision")
        versions = {name: version(name) for name in PACKAGES}
        if any(versions[k].split("+")[0] != v for k, v in PACKAGES.items()):
            raise ValueError(f"Different Qwen runtime: {versions}")
        from residual_assembly.compiler import build_plan, compile_program
        self.programs = {}
        for program, expected in PROGRAMS.items():
            path = self.package / "upstream/programs" / (program + ".ra")
            if file_sha(path) != expected:
                raise ValueError(f"Frozen program differs: {program}")
            self.programs[program] = build_plan(compile_program(path))["operands"]["search_steps"]
        names = {}
        for line in manifest.read_text().splitlines():
            sha, name = line.split()
            path = (self.model / name).resolve(strict=True)
            if file_sha(path) != sha:
                raise ValueError(f"Wrong checkpoint file: {name}")
            names[name] = path
        self.temp = TemporaryDirectory(prefix="qwen-gpqa-")
        try:
            self.path = Path(self.temp.name)
            for name, path in names.items():
                (self.path / name).symlink_to(path)
        except BaseException:
            self.temp.cleanup()
            raise
        self.info = dict(revision=REVISION, model_manifest=MANIFEST, versions=versions, device="cpu",
                         programs=PROGRAMS, sampling_eos="model.config.eos_token_id")
        return self

    def __exit__(self, *exc):
        self.temp.cleanup()


class Backend:
    """Lazily use one checkpoint allocation at a time and reuse the four-call search engine."""
    def __init__(self, warm):
        self.warm = warm
        self.engine = None
        self.search = None

    def sdpa(self):
        if self.engine is None:
            import torch
            from transformers import AutoTokenizer, Qwen3_5ForCausalLM
            from types import SimpleNamespace

            self.search = None
            torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
            tok = AutoTokenizer.from_pretrained(self.warm.path, local_files_only=True)
            model, info = Qwen3_5ForCausalLM.from_pretrained(
                self.warm.path, dtype=torch.bfloat16, local_files_only=True,
                attn_implementation="sdpa", output_loading_info=True)
            if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
                raise ValueError("Incomplete Qwen language checkpoint")
            self.engine = SimpleNamespace(model=model.eval().requires_grad_(False), tok=tok, device="cpu")
        return self.engine

    def native(self, case):
        import torch
        from .native import predict
        with torch.inference_mode():
            return dict(predict(self.sdpa(), case), model_manifest=MANIFEST)

    def call(self, program, packet):
        from residual_assembly.backends.qwen35.engine import Engine
        from residual_assembly.backends.qwen35.search import _execute, validate_packet
        from residual_assembly.backends.qwen35.search_native import NativeSearch
        validate_packet(packet)
        if self.search is None:
            self.engine = None
            self.search = NativeSearch(Engine(self.warm.path))
        return _execute(self.warm.programs[program], packet, self.search)

    def rotations(self, case):
        from produce import rotation_views
        from prepare import d, parse
        engine = self.sdpa()
        import torch
        with torch.inference_mode():
            views = rotation_views(engine.model, engine.tok, parse("gpqa_diamond", case["prompt"]), "cpu")
        for view in views:
            view["display_labels"] = list("ABCD")
            view["original_labels"] = [d.LETTERS[i] for i in view["order"]]
            view["label_token_ids"] = []
            for label in d.LETTERS:
                aliases = [engine.tok.encode(s, add_special_tokens=False) for s in (label, " " + label)]
                view["label_token_ids"].append(sorted({a[0] for a in aliases if len(a) == 1}))
        return dict(views=views, id=case["id"], model_manifest=MANIFEST,
                    source_sha256=d.text_sha(case["prompt"]))
