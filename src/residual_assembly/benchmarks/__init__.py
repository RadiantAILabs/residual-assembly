"""Published benchmark programs bundled with the compiler."""

from importlib.resources import files


# LongBench has two measured policies on the same cohort.
PROGRAMS = {
    "ruler": ("ruler", "ruler.ra"),
    "longmemeval": ("longmemeval", "longmem.ra"),
    "longbench-scoped": ("longbench-v2", "scoped.ra"),
    "longbench-qwen-choice": ("longbench-v2", "qwen-choice.ra"),
    "mmlu-pro": ("mmlu-pro", "policy.ra"),
    "gpqa-diamond": ("gpqa-diamond", "policy.ra"),
    "livecodebench-v6": ("livecodebench-v6", "policy.ra"),
}


def program_source(name):
    """Return the readable .ra resource for a published policy."""
    suite, filename = PROGRAMS[name]
    return files(__package__).joinpath(suite).joinpath(filename)
