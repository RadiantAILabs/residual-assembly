"""Public Oracle projection and original Gym history rendering."""
import json
from typing import Any, Dict, List

from .util import require


ANSWER_PROMPT_TEMPLATE = "I will give you several history chats between you and a user. Please answer the question based on the relevant chat history.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer:"  # noqa: E501


def _clean_session(session: Any) -> Any:
    """Mirror upstream's ``turn_entry.pop('has_answer')`` cleanup."""
    if not isinstance(session, list):
        return session
    cleaned: List[Any] = []
    for turn in session:
        if isinstance(turn, dict):
            cleaned.append({k: v for k, v in turn.items() if k != "has_answer"})
        else:
            cleaned.append(turn)
    return cleaned


def build_history_string(entry: Dict[str, Any], topk: int = 50) -> str:
    """Render the JSON-format session history for one upstream question entry."""
    pairs = list(zip(entry.get("haystack_dates") or [], entry.get("haystack_sessions") or []))
    if topk > 0:
        pairs = pairs[-topk:]
    pairs.sort(key=lambda pair: pair[0])

    parts: List[str] = []
    for idx, (date, session) in enumerate(pairs, start=1):
        sess_string = "\n" + json.dumps(_clean_session(session))
        parts.append(f"\n### Session {idx}:\nSession Date: {date}\nSession Content:\n{sess_string}\n")
    return "".join(parts)


def public_source(row):
    required = {"question", "question_date", "haystack_sessions", "haystack_dates", "seed"}
    require(isinstance(row, dict) and required <= row.keys() <= required | {"native_stream"},
            "Expected public Oracle fields, seed and optional native_stream")
    require(type(row["seed"]) is int and 0 <= row["seed"] < 2**32, "Expected uint32 native seed")
    q, date = row["question"], row["question_date"]
    require(isinstance(q, str) and q.strip() and isinstance(date, str), "Invalid question or date")
    dates, sessions = row["haystack_dates"], row["haystack_sessions"]
    require(isinstance(dates, list) and isinstance(sessions, list) and len(dates) == len(sessions),
            "Session/date lengths differ")
    users = []
    ordered_sessions = []
    for s, (stamp, session) in enumerate(zip(dates, sessions), 1):
        require(isinstance(stamp, str) and isinstance(session, list), "Invalid session")
        ordered = []
        for t, turn in enumerate(session, 1):
            require(isinstance(turn, dict) and set(turn) == {"role", "content"} and
                    turn["role"] in ("user", "assistant") and isinstance(turn["content"], str),
                    "Expected public role and content")
            ordered.append({"role": turn["role"], "content": turn["content"]})
            if turn["role"] == "user":
                users.append([s, t, stamp, turn["content"]])
        ordered_sessions.append(ordered)
    history = build_history_string({"haystack_dates": dates, "haystack_sessions": ordered_sessions})
    prompt = ANSWER_PROMPT_TEMPLATE.format(history, date, q)
    return dict(question=q, users=users, prompt=prompt, seed=row["seed"])
