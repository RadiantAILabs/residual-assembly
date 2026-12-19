"""Synchronous handoffs on the active interpreter stack. Requires no model imports."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import count
from types import MappingProxyType


@dataclass(frozen=True)
class Projection:
    """An explicit replacement. Returning None from a handler keeps the existing value."""

    value: object


@dataclass(frozen=True)
class Frame:
    id: int
    target: str
    pc: int
    op: str
    instruction: MappingProxyType
    request: object
    artifacts: MappingProxyType
    parent: "Frame | None"
    engine: object = None


@dataclass(frozen=True)
class Handoff:
    frame: Frame
    phase: str
    value: object
    details: object
    projectable: bool


@dataclass
class _Session:
    handler: Callable
    name: str
    receipts: list = field(default_factory=list)
    ids: count = field(default_factory=count)


_SESSION = ContextVar("ra_handoffs", default=None)
_PARENT = ContextVar("ra_handoff_parent", default=None)


def handoffs_enabled():
    """Whether the current interpreter scope has a registered stage handler."""
    return _SESSION.get() is not None


@contextmanager
def handoffs(handler, *, name):
    """Bind trusted deployment code for this dynamic scope and yield its projection receipts.

    The handler runs on the interpreter stack. It can call compiled compose with a
    Handoff as input.request. Borrowed requests, artifact values and details must
    be treated as read-only. Return Projection(value) only at a typed data port.
    Neither a request nor a program supplies Python code or selects a callback.
    """
    if not callable(handler) or not isinstance(name, str) or not name.isidentifier():
        raise ValueError("Expected a callable handoff handler and its deployment identifier")
    session = _Session(handler, name)
    token = _SESSION.set(session)
    parent = _PARENT.set(None)
    try:
        yield session.receipts
    finally:
        _PARENT.reset(parent)
        _SESSION.reset(token)


class _Port:
    def __init__(self, frame=None, session=None):
        self.frame = frame
        self.session = session

    def send(self, phase, value=None, *, accepts=None, details=None):
        if self.session is None:
            return value
        frame = self.frame
        # Running a native subprogram is a normal use of a handler. Reapplying
        # this same handler there can recursively start another native subprogram.
        token = _SESSION.set(None)
        try:
            change = self.session.handler(Handoff(frame, phase, value, details, accepts is not None))
        finally:
            _SESSION.reset(token)
        if change is None:
            return value
        if not isinstance(change, Projection) or accepts is None or not accepts(change.value):
            raise ValueError(f"Invalid projection at {frame.target} {frame.op} {phase}")
        self.session.receipts.append(dict(
            id=frame.id, parent=frame.parent.id if frame.parent else None, target=frame.target,
            pc=frame.pc, op=frame.op, phase=phase, owner="host", handler=self.session.name,
        ))
        return change.value


_DEFAULT = _Port()


@contextmanager
def operation(target, pc, op, instruction, request, artifacts, *, engine=None):
    """Interpreter-side dynamic operation extent. Nested executors inherit the parent."""
    session = _SESSION.get()
    if session is None:
        yield _DEFAULT
        return
    frame = Frame(next(session.ids), target, pc, op, MappingProxyType(instruction),
                  request, MappingProxyType(artifacts), _PARENT.get(), engine)
    parent = _PARENT.set(frame)
    port = _Port(frame, session)
    try:
        yield port
    except Exception as error:
        port.send("error", error)
        raise
    finally:
        _PARENT.reset(parent)
