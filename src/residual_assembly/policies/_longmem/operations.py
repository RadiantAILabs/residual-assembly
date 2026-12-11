"""Host operations shared by live execution, sparse receipt replay and public tests."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

from residual_assembly.compiler import compile_program
from residual_assembly.runtime.policy import execute, model_path

from . import channel, prior_evidence as prior, scalar, witness
from .oracle import public_source as oracle
from .source_quote import quoted_value
from .util import digest, require


_PROVIDER = ContextVar("longmem_read_provider", default=None)


@contextmanager
def supplied_reads(provider):
    """Bind lower-stage model operations for one calling context, outside policy JSON."""
    token = _PROVIDER.set(provider)
    try:
        yield
    finally:
        _PROVIDER.reset(token)


def provider():
    selected = _PROVIDER.get()
    if selected is not None:
        return selected
    if not model_path():
        raise ValueError("Reached a live Qwen call. Supply --model or QWEN_MODEL with the pinned local checkpoint.")
    from .live import local
    return local(Path(model_path()).resolve())


@lru_cache(maxsize=3)
def program(name):
    return compile_program(Path(__file__).with_name(name))


def native_binding(source):
    return digest(["Qwen3.5-4B/851bf6e8/oracle-native-v1", source["prompt"], source["seed"]])


def native_generation(row, source):
    if "native_stream" in row:
        stream = row["native_stream"]
        require(isinstance(stream, dict) and set(stream) == {"input_sha256", "decoded"}
                and stream["input_sha256"] == native_binding(source) and isinstance(stream["decoded"], str),
                "Decoded native stream does not bind this prompt and sampling seed")
        return stream["decoded"]
    return provider().generate_native(source["prompt"], source["seed"])


def native_final(decoded):
    return channel.final_text(decoded, True)[0]


def prior_evidence(source):
    return prior.packet(source["prompt"])


def historical_measure(packet):
    return packet is not None and scalar.eligible(packet["question"])


def no_field(packet):
    return None


def gated_scalar(packet):
    return execute(program("gated-scalar.ra"), {"packet": packet}, model_path())["value"]


def scalar_read(packet):
    return provider().search("historical-scalar.ra", packet)


def scalar_quote(packet, result):
    if not result or result["status"] != "returned" or result["address"] is None:
        return ""
    address = result["address"]
    field = result["fact"]
    require(field["address"] == address == result["selected"] and result["value"] == field["value"],
            "Inconsistent scalar field and selected address")
    quote = quoted_value(field, packet["notes"][address])
    return quote[0] if quote else ""


def scalar_admissible(packet, result, quote):
    if not quote:
        return False
    body = packet["notes"][result["address"]].partition(". User: ")[2]
    return result["lead"] > 0 and scalar.scalar_value(quote) and quote.casefold() in body.casefold()


def stripped_empty(native):
    return native.strip() == ""


def user_turns(source):
    return source["users"]


def present_measure(source, users):
    return witness.scope(source["question"], [witness.Turn(*t) for t in users]) is not None


def user_read(source, users):
    packet = dict(question=source["question"], notes={chr(65+i): t[3] for i, t in enumerate(users)})
    return provider().user_read(packet, users)


def sole_witness(source, users, read):
    if read["status"] != "returned" or (len(users) > 1 and (read["lead"] is None or read["lead"] <= 0)):
        return None
    turns = [witness.Turn(*t) for t in users]
    citation, _ = witness.witness(source["question"], turns, read["address"], read["value"])
    return citation


def has_citation(citation):
    return citation is not None


def source_span(users, citation):
    return witness.resolve([witness.Turn(*t) for t in users], citation).decode()


def current_value_check(source, users, read, span):
    question, address = source["question"], read["address"]
    history = [f"User {chr(65+i)}, {t[2]}: {t[3]}" for i, t in enumerate(users)]
    claim = (f"For the question {question!r}, only user turn {address} explicitly "
             f"asserts the current value {span!r} of the requested property of the user's "
             "specified subject. This value alone fully answers the question. All user turns "
             "are consistent with that reading. No other user statement repeats, disputes, "
             "negates or supersedes that fact. An earlier value, someone else's item, a "
             "hypothesis, plan, quoted suggestion or a different property cannot establish it.")
    return provider().claim_scores(claim, history)


def unique_yes(logits):
    from residual_assembly.backends.qwen35.search_claim import classify_scores
    return classify_scores(logits) == "Yes"


def run_search(name, packet, backend):
    from residual_assembly.backends.qwen35.search import _execute, validate_packet
    validate_packet(packet)
    result = _execute(program(name)["search_steps"], packet, backend)
    event = next((e for e in result["trace"] if e["op"] == "read"), {})
    return dict(status=result["status"], value=result["value"], address=result["address"],
                selected=event.get("selected_address"), fact=result["artifacts"].get("fact"),
                lead=event.get("selection", {}).get("lead_over_runner_up"))
