"""Record entry into registered Python function bodies using CPython local events."""
import inspect
from pathlib import Path
import sys
from .environment import digest

class Entries:
    def __init__(self):
        self.functions = {}
        self.records = {}
        self.tool = next(i for i in range(6) if sys.monitoring.get_tool(i) is None)
        sys.monitoring.use_tool_id(self.tool, "ra-evidence-entry")
        sys.monitoring.register_callback(self.tool,sys.monitoring.events.PY_START,self._entered)

    def add(self, *functions):
        for fn in functions:
            body=inspect.unwrap(fn)
            code=body.__code__
            if code in self.functions:
                continue
            name=fn.__module__+"."+fn.__qualname__
            self.functions[code]=name
            self.records[name]=dict(path=code.co_filename,line=code.co_firstlineno,
                                    sha256=digest(Path(code.co_filename)),calls=0)
            sys.monitoring.set_local_events(self.tool,code,sys.monitoring.events.PY_START)

    def _entered(self, code, offset):
        self.records[self.functions[code]]["calls"]+=1

    def close(self):
        for code in self.functions:
            sys.monitoring.set_local_events(self.tool,code,0)
        sys.monitoring.register_callback(self.tool,sys.monitoring.events.PY_START,None)
        sys.monitoring.free_tool_id(self.tool)
