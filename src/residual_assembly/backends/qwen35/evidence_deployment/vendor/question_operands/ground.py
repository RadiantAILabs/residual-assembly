"""Ground each proposed name in whole words within at least one original note."""
import re
from collections import defaultdict

from residual_assembly.operators.evidence_subject import resolve_subject

WORDS = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
SKIP = set("""the an a it its for of with by in at on to and has have had is was will shall would are be been from which whether or what this that your their our my its giving give tell please first second then before after as me report requested actual entry records record called named marked copy query regarding about concerned concerning am i need when last final next current""".split())
NAME_STOP = SKIP | set("""left comes goes already remains lacks awaits still owner into over across once instrument never lists states read printed issued contains requires passed meeting follows starts comes brought board permit all now""".split())


def tokenize(question, intervals):
    return [(m.group().casefold(), start+m.start(), start+m.end(), block)
            for block,(start,end) in enumerate(intervals)
            for m in WORDS.finditer(question[start:end])]


def short_anchors(question_tokens, notes):
    """Original head and local modifier evidence, including frequency and distance."""
    occurrences = defaultdict(list)
    for n, note in enumerate(notes):
        words = list(WORDS.finditer(note))
        for i, m in enumerate(words):
            head = m.group().casefold()
            if not m.group()[0].isupper() or head in NAME_STOP:
                continue
            occurrences[head,].append((n,m.start(),m.end()))
            if i + 1 < len(words):
                tail = words[i+1]
                if tail.group().casefold() not in NAME_STOP and note[m.end():tail.start()].isspace():
                    occurrences[head,tail.group().casefold()].append((n,m.start(),tail.end()))
    ranking = []
    for terms, hits in occurrences.items():
        n, lo, hi = hits[0]
        name = notes[n][lo:hi]
        frequency = min(4, len({n for n,_,_ in hits}))
        for i, (word,a,b,block) in enumerate(question_tokens):
            if word != terms[0]:
                continue
            spans = [[a,b]]
            score = 1 + .02 * frequency
            if len(terms) == 2:
                matches = [(abs(j-i),j,c,d) for j,(other,c,d,k) in enumerate(question_tokens)
                           if other == terms[1] and j != i and k == block and abs(j-i) <= 6]
                if not matches:
                    continue
                distance, _, c, d = min(matches)
                spans = sorted([spans[0], [c,d]])
                score = 2.3 - .1 * distance + .03 * frequency
            ranking.append(dict(subject=name, score=score, chars=[spans[0][0],spans[-1][1]],
                                word_spans=spans, terms=list(terms)))
    return occurrences, ranking


def select(ranking, occurrences):
    ranking.sort(key=lambda x: (-x["score"],x["chars"][0]))
    if not ranking:
        return ranking, None, [], "no grounded request mention"
    chosen = ranking[0]
    terms = tuple(chosen["terms"])
    # Two coequal names, or only a head shared by document phrases, do not
    # license choosing a modifier by note order. Keep the alternatives for audit.
    tied = {tuple(x["terms"]) for x in ranking if x["score"] == chosen["score"]}
    if len(tied) > 1:
        return ranking, None, [], "multiple equally grounded names"
    if len(terms) == 1 and "note_hits" not in chosen:
        variants = [t for t in occurrences if len(t) == 2 and t[0] == terms[0]]
        modified = {(n,a) for t in variants for n,a,b in occurrences[t]}
        if len(variants) > 1 and all((n,a) in modified for n,a,b in occurrences[terms]):
            return ranking, None, [], "shared head without a distinguishing modifier"
    hits = chosen["note_hits"] if "note_hits" in chosen else occurrences[terms]
    return ranking, chosen, hits, None


def ground(question_tokens, notes, proposals, intervals, scope, excluded=()):
    from .proposals import contains

    call = (scope, tuple(map(tuple, intervals)), tuple(excluded))
    if call in proposals.cache:
        return proposals.cache[call]
    occurrences, anchors = short_anchors(question_tokens, notes)
    original = select(anchors, occurrences)
    rejected = []
    complete = proposals.scoped(intervals, excluded, resolve_subject, rejected)
    candidates = []
    replaced = set()
    for ref in complete:
        # A candidate inherits the evidence for an anchor at its own request
        # AND source occurrence. Word count contributes nothing to its score.
        owners = []
        for i, row in enumerate(anchors):
            if not contains(ref["chars"], row["chars"]):
                continue
            if not all(any(contains(link, word) for link in ref["word_spans"])
                       for word in row["word_spans"]):
                continue
            hits = occurrences[tuple(row["terms"])]
            if any(n == m and x <= a < b <= y for n,a,b in hits for m,x,y in ref["note_hits"]):
                owners.append(i)
        if owners:
            score = max(anchors[i]["score"] for i in owners)
        else:
            score = 1 + .02 * min(4, len({h[0] for h in ref["note_hits"]}))
        replaced.update(owners)
        candidates.append(dict(ref, score=score, alignment_score=[score], anchors=[anchors[i] for i in owners]))
    ranking = []
    admissible = {}
    for i, row in enumerate(anchors):
        if i in replaced:
            continue
        hits = occurrences[tuple(row["terms"])]
        valid = [(n, a, b) for n, a, b in hits if proposals.index.complete(n, a, b)
                 and resolve_subject(proposals.question, notes[n], row["word_spans"], (a, b)) == row["subject"]]
        if not valid or proposals.fragment(row["chars"]) or proposals.clips_qualified_name(row["word_spans"]):
            rejected.append(dict(subject=row["subject"], chars=row["chars"], note_hits=hits,
                                 reason="no complete linked question and document mention"))
            continue
        admissible[(row["subject"], tuple(row["chars"]))] = valid
        ranking.append(row)
    ranking.extend(candidates)
    ranking, selected, hits, reason = select(ranking, occurrences)
    if not ranking and rejected:
        reason = "no complete grounded request mention"
    if selected:
        if "basis" not in selected:
            hits = admissible[(selected["subject"], tuple(selected["chars"]))]
        hits = [h for h in hits if notes[h[0]][h[1]:h[2]] == selected["subject"]]
    proposals.calls.append(dict(scope=scope, intervals=intervals, inherited=original[1],
                                inherited_hits=original[2], inherited_problem=original[3],
                                candidates=candidates, rejected=rejected,
                                selected=selected and selected["subject"], problem=reason))
    result = ranking, selected, hits, reason
    proposals.cache[call] = result
    return result
