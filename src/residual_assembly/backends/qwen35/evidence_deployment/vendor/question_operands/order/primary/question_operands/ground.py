"""Ground each proposed name in whole words within at least one original note."""
import re
from collections import defaultdict

WORDS = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
SKIP = set("""the an a it its for of with by in at on to and has have had is was will shall would are be been from which whether or what this that your their our my its giving give tell please first second then before after as me report requested actual entry records record called named marked copy query regarding about concerned concerning am i need when last final next current""".split())
NAME_STOP = SKIP | set("""left comes goes already remains lacks awaits still owner into over across once instrument never lists states read printed issued contains requires passed meeting follows starts comes brought board permit all now""".split())


def tokenize(question, intervals):
    return [(m.group().casefold(), start+m.start(), start+m.end(), block)
            for block,(start,end) in enumerate(intervals)
            for m in WORDS.finditer(question[start:end])]


def ground(question_tokens, notes):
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
    if len(terms) == 1:
        variants = [t for t in occurrences if len(t) == 2 and t[0] == terms[0]]
        modified = {(n,a) for t in variants for n,a,b in occurrences[t]}
        if len(variants) > 1 and all((n,a) in modified for n,a,b in occurrences[terms]):
            return ranking, None, [], "shared head without a distinguishing modifier"
    return ranking, chosen, occurrences[terms], None
