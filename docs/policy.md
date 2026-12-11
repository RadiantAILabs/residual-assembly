# Typed benchmark policies

Use `ra-compile --policy NAME -o policy.tqc` to compile a published program from the installed package. The compiler also accepts a source file. [Program names, examples, results and reproduction](benchmarks.md)

A `qwen.policy` program declares its public input ports, passes named values to reviewed benchmark operations, and decides which answer to return. Install the core with the benchmark bindings, then compile and run from any directory.

```sh
ra-compile policy.ra -o policy.tqc
ra-run policy.tqc --prompt-file input.json
```

For a program with `input row: json`, supply one JSON object with exactly the declared keys, for example `{"row": {"question": "..."}}`. The benchmark package documents which fields its operations require and which source or model receipts reproduce an earlier draw. An optional `--model PATH` is available to operations that open a checkpoint.

```ra
target qwen.policy
policy ruler
input eligible: bool
input candidate: text
input incumbent: text
let answer = select(eligible, candidate, incumbent)
return answer
```

Each input or `let` defines a name once. Function arguments are previously declared names. A guarded `return incumbent unless eligible` exits before later operations run. Use `return candidate if accepted` for the opposite condition. A final unconditional return is mandatory. All return paths have the same declared type. `select` takes a Boolean and two already-computed values of the same type. Use a guarded return before a costly or conditional read.

The types are `text`, `bool`, `int`, `number` and `json`. Calls require exact declared signatures. Values crossing an operation boundary are validated, and operations receive their own copies of mutable JSON. The compiler records operand names and the signatures of all referenced ports in the plan. The runtime rechecks these before execution. Its JSON result contains the final `value` and the ordered `trace` of executed operations and evaluated return conditions.

The installed namespaces are `ruler`, `longmem`, `longbench`, `mmlu`, `gpqa` and `livecode`. Each trusted module in `residual_assembly.policies` publishes a `PORTS` dictionary. For example, a named eligibility test taking one JSON argument registers as `Port(("json",), "bool", eligible)`. Installation of these modules is the code trust boundary. Programs can name registered ports and the built-in selector. Public input and source cannot name a Python module, shell command or runtime plugin.

By default, each intermediate larger than 4,096 bytes of canonical UTF-8 JSON has a `value_summary` with its byte length and SHA-256. Canonical bytes use sorted keys, compact separators, and literal UTF-8. Small values, operand names, branch decisions and the final answer remain visible in full. Pass `--full-policy-trace` to inspect every intermediate value.
