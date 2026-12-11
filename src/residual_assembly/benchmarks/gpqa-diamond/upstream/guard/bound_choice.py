"""Project a returned evidence object or a two-candidate writer to the benchmark label."""
import re


def bound_choice(suite, receipt, packet, mapping, *, reverse=False):
    if receipt["status"] != "returned":
        return None
    mmlu = suite == "mmlu_pro"
    field = "choice" if mmlu else "candidates"
    evidence = receipt["artifacts"][field]
    refs = evidence["sources"]
    expected = ["conclusion"] if mmlu else ["first", "rival"]
    if reverse:
        expected.reverse()
    assert [ref["name"] for ref in refs] == expected
    addresses = []
    for ref in refs:
        address = ref["address"]
        note = packet["notes"][address]
        read = receipt["artifacts"][ref["name"]]
        assert read["address"] == address and read["source_text"] == note
        assert ref["note_chars"] == [0, len(note)] and address in mapping
        addresses.append(address)
    if mmlu:
        assert receipt["value"] == evidence
        return mapping[addresses[0]]
    if len(set(addresses)) != len(expected) or set(addresses) != set(mapping):
        return None
    answer = receipt["value"].strip()
    return answer if re.fullmatch("[A-J]", answer) and answer in mapping.values() else None
