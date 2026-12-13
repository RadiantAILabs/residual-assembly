"""Small immutable records. Importing the catalog requires only the standard library."""
from dataclasses import dataclass
import re
from typing import Literal


@dataclass(frozen=True)
class Stage:
    """A reached interpreter frame or physical hook. The binding disambiguates shared names."""
    binding: str
    op: str
    original: str
    owner: str
    postcondition: str
    resumption: str
    checks: tuple[str, ...]


@dataclass(frozen=True)
class StageBinding:
    binding: str
    original: str
    owner: str
    resumption: str
    checks: tuple[str, ...]

    def at(self, operation_id, op, postcondition, *, owner=None, checks=None):
        return operation_id, Stage(self.binding, op, self.original, owner or self.owner,
                                   postcondition, self.resumption,
                                   self.checks if checks is None else checks)


@dataclass(frozen=True)
class Operation:
    id: str
    surface: str
    inputs: tuple[str, ...]
    output: str
    lowering: str
    dispatch: str
    constraints: str
    effects: str
    owner: str
    failure: str
    postcondition: str
    status: str
    checks: tuple[str, ...]
    stages: tuple[Stage, ...] = ()
    # Older catalog entries can predate an explicit admission decision.
    stability: Literal["stable", "experimental"] | None = None

    stable_since: str | None = None

    def __post_init__(self):
        if self.stability not in (None, "stable", "experimental"):
            raise ValueError(f"Unknown operation stability: {self.stability!r}")
        if self.stability == "stable":
            if not isinstance(self.stable_since, str) or not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", self.stable_since):
                raise ValueError("A stable operation requires its first MAJOR.MINOR.PATCH language version")
        elif self.stable_since is not None:
            raise ValueError("Only admitted operations have a stable_since version")

    @property
    def check_command(self):
        """Run the witnesses for this ID from a source checkout."""
        return f"python -m residual_assembly.contracts {self.id} --check"


@dataclass(frozen=True)
class Family:
    prefix: str
    lowering: str
    dispatch: str
    constraints: str
    effects: str
    owner: str
    failure: str
    status: str
    checks: tuple[str, ...]

    def op(self, name, surface, inputs, output, postcondition, **overrides):
        """Inherit the enclosing kernel's restrictions and witnesses for fused steps."""
        fields = dict(vars(self))
        del fields["prefix"]
        fields.update(overrides)
        return Operation(f"{self.prefix}.{name}", surface,
                         tuple(inputs.split(", ")) if inputs else (), output,
                         postcondition=postcondition, **fields)
