"""Public source declarations and operands that select each executable binding."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Binding:
    source: str
    dialect: str | None
    discriminator: str | None
    example: str
    family: str
    plan_format: str
    plan_target: str


# qexec uses the validated operands. Some source declarations have two distinct
# executable plans, and the reversal is the final fallback after validation.
QWEN = "Qwen3.5-4B-Base/"
TARDIS = "tardis.qwen-plan/1"
BINDINGS = (
    Binding("qwen.reversal", "0.1", None, "examples/bindings/model-reverse.ra",
            "reversal", TARDIS, QWEN + "reversal-bf16-v1"),
    Binding("qwen.spans", "0.2", "binding", "examples/bindings/copy-source.ra",
            "spans", TARDIS, QWEN + "source-span-bf16-v1"),
    Binding("qwen.spans", "0.3", "binding", "examples/bindings/compose.ra",
            "spans", "tardis.qwen-plan/3", QWEN + "source-span-operators-bf16-v1"),
    Binding("qwen.lookup", "0.4", "occurrence", "examples/bindings/lookup-functions.ra",
            "lookup", TARDIS, QWEN + "occurrence-copy-bf16-v1"),
    Binding("qwen.grid", "0.5", "board_ops", "examples/challenges/min-path-sum.ra",
            "grid", TARDIS, QWEN + "grid-integer-bf16-v1"),
    Binding("qwen.records", "0.6", "record_ops", "examples/sum-records.ra",
            "records", TARDIS, QWEN + "ascii-records-bf16-v1"),
    Binding("qwen.memory", "0.7", "memory_source", "examples/challenges/collect-once.ra",
            "memory", "ra.memory/1", "qwen.memory"),
    Binding("qwen.grid", None, "grid_tick_source", "examples/snake/snake.ra",
            "tick", "ra.grid-tick/1", "Qwen3.5-compiled-logic/grid-tick-v1"),
    Binding("qwen.counters", None, "counter_ops", "examples/challenges/complete-pairs.ra",
            "counters", "ra.counters/1", "qwen.counters"),
    Binding("qwen.generate", None, "binding", "examples/read-backwards.ra",
            "generate", "ra.generation/1", QWEN + "token-generation-v1"),
    Binding("qwen.generate", None, "literal_order", "examples/literal/pair-swap.ra",
            "literal", "ra.generation/1", QWEN + "literal-delivery-bf16-v1"),
    Binding("qwen.residual_lookup", None, "residual_lookup", "examples/lookup/residual-predecessor-v3.ra",
            "residual_lookup", TARDIS, QWEN + "residual-lookup-bf16-v3"),
    Binding("qwen.compose", None, "generations", "examples/composition/handoff.ra",
            "compose", "ra.composition/2", QWEN + "generation-composition-v1"),
    Binding("qwen.compose", None, "native_program", "examples/native/forward-resume.ra",
            "native", "ra.composition/3", QWEN + "generation-composition-v1"),
    Binding("qwen.compose", None, "graph", "examples/graphs/depots.ra",
            "graph", "ra.composition/4", QWEN + "generation-composition-v1"),
    Binding("qwen.search", None, "search_steps", "examples/search/stage-cue.ra",
            "search", "ra.search/1", "qwen.search"),
    Binding("qwen.evidence", None, "evidence_program", "examples/evidence/selected-sentences.ra",
            "evidence", "ra.evidence/1", "qwen.evidence"),
    Binding("qwen.policy", None, "policy", "src/residual_assembly/benchmarks/mmlu-pro/policy.ra",
            "policy", "ra.policy/1", "qwen.policy"),
)
