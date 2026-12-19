# Measuring an operation's reliability

Name the promise the next instruction actually needs. A source selector can return a valid address and still select the wrong passage. A writer can receive the correct address and still emit a different word. If the program needs both, its end-to-end check must require both on the same input. The [operation contracts](operation-contracts.md) identify an operation's execution owner, admissible inputs and observable result.

## Define an input family

Freeze the model and tokenizer, dtype, operation implementation, allowed inputs, decoding settings, compute limit and scoring rule before collecting results. State what belongs to the caller. For example, “validate the span proposed by the caller” and “find the span in the entire input” have different success conditions.

Draw independent underlying problems, called **worlds** in the scorer. Different phrasings of one request share a world. An example address contract could require a correct address for a unique match, abstention after removing its source, and a conflict signal after adding contradictory evidence. Score that world once, requiring every declared variant to pass. Keep separate counts for false accepts and false rejects when the cost of either matters. Preserve each raw result, exception and abstention alongside the scored outcome.

## Run a fixed-panel check

Save a JSON plan with the protocol identifier and its prespecified number of worlds. World indices start at zero in each family.

```json
{
  "contract": "evidence.subject",
  "checkpoint": "host-only, implementation revision under test",
  "protocol": "designation-witnesses-v1",
  "target": 0.99,
  "alpha": 0.05,
  "families": {
    "literal_names": {"worlds": 299, "variants": ["supported", "missing"]}
  }
}
```

Write one JSONL record for each observed variant. Put the independent expected result and the actual returned value in additional fields if desired.

```json
{"family":"literal_names","world":0,"variant":"supported","passed":true}
{"family":"literal_names","world":0,"variant":"missing","passed":false}
```

```sh
python -m residual_assembly.language.reliability plan.json outcomes.jsonl
```

The scorer rejects duplicate or undeclared trials. A family with an unreported variant stays incomplete. A known error counts as a failed variant. A world can be both incomplete and known to have failed when another variant is missing. The scorer supplies the arithmetic. The experimenter is responsible for independent sampling, representative inputs, checkpoint identity and the correctness of the judgments.

## Interpret 99%

For a fixed panel with zero failures, the one-sided exact 95% lower bound is `0.05 ** (1 / worlds)`. At 298 worlds it is below 99%. At 299 it is just above. With observed failures, the scorer inverts the binomial tail. The report also gives a simultaneous lower bound for each prespecified family using a Bonferroni correction. Three families with 420/420 each have simultaneous lower bounds of 99.03%. Stopping as soon as the bound crosses 99%, choosing the easiest families after inspection, or tuning a repair on the same panel changes the statistical claim.

An exhaustive finite operation admits a different check. A detector on raw frozen embeddings can be evaluated once on every defined tokenizer ID because a token's input embedding is fixed. A detector at a later layer depends on the surrounding tokens. Enumerating token IDs alone would leave that context untested.

A ten-step program with independent 99%-reliable steps succeeds on all ten only about 90.4% of the time. With a 1% bound on the failure probability of each reached step, the union bound gives at most 10% probability of any failure without requiring independence. Measure the whole program on free-running inputs, where a bad early output can change all later inputs.
