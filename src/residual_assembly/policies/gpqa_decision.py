"""Host assembly for pinned Qwen stage readings. No I/O, model or scorer."""
import hashlib
import math
import re

from .gpqa_markers import _answer_payloads, _extract_choice_letter

MODEL = "a53e2ca5562b40bc8d428b44b3be556d84a3078e7e65d9a51c5bb31e265df8dd"
SCHEMA = "gpqa.qwen-readings.v1"
LETTERS = ("A", "B", "C", "D")
ORDERS = ([0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1])
DIGEST = re.compile(r"[0-9a-f]{64}")
EMPTY = hashlib.sha256(b"").hexdigest()
# All single tokens decoding to A-D after str.strip() in the pinned vocabulary.
TOKEN_LETTER = dict(zip((32, 33, 34, 35, 357, 417, 351, 414, 22269, 12424, 6062, 10637), LETTERS * 3))


def require(test, message):
    if not test:
        raise ValueError(message)


def fields(value, *names):
    require(type(value) is dict and set(value) == set(names), "Unexpected object fields")


def digest(value):
    require(type(value) is str and DIGEST.fullmatch(value), "Expected a SHA-256 digest")


def vector(value, size=None):
    require(type(value) is list and (size is None or len(value) == size), "Invalid vector")


def integer(value, minimum=0):
    require(type(value) is int and value >= minimum, "Expected an integer")


def scores(value, size):
    vector(value, size)
    for number in value:
        require(type(number) in (int, float) and abs(number) <= 3.402824e38
                and math.isfinite(number), "Expected a finite model score")


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def span(value):
    vector(value, 2)
    for endpoint in value:
        integer(endpoint)


def answer_markers(text):
    return [_extract_choice_letter(p, set(LETTERS)) for p in _answer_payloads(text, None)]


def native_schema(native):
    require(type(native) is dict, "Missing native receipt")
    names = ["markers", "mentions", "thinking_closed", "sha256"]
    if "text" in native:
        names.append("text")
    fields(native, *names)
    digest(native["sha256"])
    if "text" in native:
        require(type(native["text"]) is str and text_sha(native["text"]) == native["sha256"],
                "Native literal disagrees with its receipt")
        require(answer_markers(native["text"]) == native["markers"], "Native markers disagree with literal text")
    require(type(native["thinking_closed"]) is bool, "Invalid native channel")
    for name in ("markers", "mentions"):
        vector(native[name])
        for marker in native[name]:
            require(marker in LETTERS or (name == "markers" and marker is None), "Invalid marker")


def source(value):
    fields(value, "sha256", "chars")
    digest(value["sha256"])
    integer(value["chars"], 1)


def relations(value):
    vector(value, 2)
    for yes_no in value:
        scores(yes_no, 2)


def order_schema(value):
    if value is None:  # Upstream search did not return a writer output.
        return
    fields(value, "first_yes_no", "unread_logits", "writer_sources", "ground", "writer")
    relations(value["first_yes_no"])
    scores(value["unread_logits"], 2)
    vector(value["writer_sources"], 2)
    for ref in value["writer_sources"]:
        fields(ref, "role", "source_sha256", "note_chars")
        digest(ref["source_sha256"])
        span(ref["note_chars"])
    ground = value["ground"]
    fields(ground, "op", "status", "address", "source_sha256", "span", "slice_fold_sha256", "value_fold_sha256")
    require(ground["op"] == "ground" and ground["status"] in ("ok", "deferred")
            and ground["address"] is None, "Incompatible condition read")
    for name in ("source_sha256", "value_fold_sha256"):
        digest(ground[name])
    if ground["span"] is None:
        require(ground["slice_fold_sha256"] is None, "Missing ground span")
    else:
        span(ground["span"])
        digest(ground["slice_fold_sha256"])
    writer = value["writer"]
    fields(writer, "letter_bytes", "single_token")
    vector(writer["letter_bytes"])
    require(writer["letter_bytes"] in ([], [65], [66], [67], [68])
            and all(type(c) is int for c in writer["letter_bytes"]), "Invalid writer marker")
    if writer["single_token"] is not None:
        integer(writer["single_token"])
        require(writer["single_token"] < 248320, "Invalid writer token")
        known = TOKEN_LETTER.get(writer["single_token"], "")
        require(writer["letter_bytes"] == list(known.encode()), "Writer token disagrees with decoded bytes")


def guard_schema(row):
    g = row["guard"]
    pair = candidate_pair(row, native_letter(row))
    if not pair:
        require(g is None, "Unexpected guard reads for native evidence")
        return
    fields(g, "question", "notes", "forward", "reverse", "blind", "match")
    source(g["question"])
    vector(g["notes"], 2)
    for note in g["notes"]:
        source(note)
    require(g["notes"][0]["sha256"] != g["notes"][1]["sha256"], "Note sources collide")
    for name in ("forward", "reverse"):
        order_schema(g[name])
    blind = g["blind"]
    if blind is not None:
        fields(blind, "question_sha256", "prediction_sha256", "nonblank_chars")
        require(blind["question_sha256"] == g["question"]["sha256"], "Blind question differs")
        digest(blind["prediction_sha256"])
        integer(blind["nonblank_chars"])
        if blind["nonblank_chars"]:
            require(blind["prediction_sha256"] != EMPTY, "Empty blind prediction")
    match = g["match"]
    if match is not None:
        fields(match, "prediction_sha256", "note_sha256", "yes_no")
        require(blind is not None and blind["nonblank_chars"] > 0
                and match["prediction_sha256"] == blind["prediction_sha256"],
                "Match has a different blind parent")
        require(match["note_sha256"] == [s["sha256"] for s in g["notes"]], "Match note order differs")
        relations(match["yes_no"])


def base_readings(row):
    fields(row, "schema", "model_manifest", "source_sha256", "layout", "native", "guard", "views")
    require(row["schema"] == SCHEMA and row["model_manifest"] == MODEL, "Incompatible Qwen readings")
    digest(row["source_sha256"])
    require(row["layout"] in ("four_options", "unparsed"), "Unknown option layout")
    native_schema(row["native"])
    guard_schema(row)
    return row


def prior_readings(row):
    base_readings(row)
    require(row["views"] is None, "Prior-only replay expects unmeasured views")
    return row


def readings(row):
    base_readings(row)
    views = row["views"]
    vector(views, 3 if row["layout"] == "four_options" else 0)
    for order, view in zip(ORDERS, views):
        fields(view, "order", "logits", "prompt_sha256", "input_tokens", "ranges")
        require(view["order"] == order and all(type(i) is int for i in view["order"]),
                "Expected the original cyclic display order")
        scores(view["logits"], 4)
        digest(view["prompt_sha256"])
        integer(view["input_tokens"], 1)
        vector(view["ranges"], 2)
        for interval in view["ranges"]:
            span(interval)
        (a, b), (c, d) = view["ranges"]
        require(0 <= a < b <= c < d < view["input_tokens"], "Invalid addressed token ranges")
    return row


def native_letter(row):
    return next((m for m in reversed(row["native"]["markers"]) if m is not None), "")


def candidate_pair(row, native):
    n = row["native"]
    if row["layout"] != "four_options" or not native or not n["thinking_closed"]:
        return []
    rivals = set(n["mentions"]) - {native}
    return sorted(rivals | {native}) if len(rivals) == 1 else []


def relation_index(yes_no):
    # First in B,C order wins an exact tie, even with two negative margins.
    return max(range(2), key=lambda i: yes_no[i][0] - yes_no[i][1])


def writer_vote(row, pair, reverse):
    if not pair:
        return ""
    guard = row["guard"]
    order = guard["reverse" if reverse else "forward"]
    if order is None:
        return ""
    first = relation_index(order["first_yes_no"])
    # The unread mask leaves exactly one address for the second read.
    indices = [first, 1 - first]
    roles = ["first", "rival"]
    if reverse:
        indices.reverse()
        roles.reverse()
    for ref, index, role in zip(order["writer_sources"], indices, roles, strict=True):
        note = guard["notes"][index]
        require(ref["role"] == role and ref["source_sha256"] == note["sha256"]
                and ref["note_chars"] == [0, note["chars"]], "Writer sources disagree with read scores/order")
    ground = order["ground"]
    where = ground["span"]
    question = guard["question"]
    if (ground["status"] != "ok" or ground["source_sha256"] != question["sha256"]
            or not where or not 0 <= where[0] < where[1] <= question["chars"]
            or ground["slice_fold_sha256"] != ground["value_fold_sha256"]):
        return ""
    letter = bytes(order["writer"]["letter_bytes"]).decode("ascii")
    return letter if letter in pair else ""


def forward_vote(row, pair):
    return writer_vote(row, pair, False)


def reverse_vote(row, pair):
    return writer_vote(row, pair, True)


def blind_prediction(row):
    guard = row["guard"]
    blind = guard and guard["blind"]
    return blind["prediction_sha256"] if blind and blind["nonblank_chars"] else ""


def match_prediction(row, blind, pair):
    if not blind or not pair or row["guard"]["match"] is None:
        return ""
    match = row["guard"]["match"]
    require(match["prediction_sha256"] == blind, "Blind prediction binding differs")
    return pair[relation_index(match["yes_no"])]


def guard_agreement(match, forward, reverse):
    return match in LETTERS and match == forward == reverse


def original_output(row, native, incumbent):
    if incumbent != native:
        return answer_text(incumbent)
    n = row["native"]
    return n["text"] if "text" in n else "sha256:" + n["sha256"]


def rank_rotations(row):
    return [[LETTERS[v["order"][j]] for j in sorted(range(4), key=lambda j: -v["logits"][j])]
            for v in row["views"]]


def repeats_incumbent(panel, incumbent):
    return len(panel) == 3 and all(rank[0] == incumbent for rank in panel)


def common_second(panel):
    return panel[0][1] if len(panel) == 3 and all(r[1] == panel[0][1] for r in panel) else ""


def has_letter(value):
    return value in LETTERS


def answer_text(letter):
    require(has_letter(letter), "Invalid replacement")
    return "Answer: " + letter
