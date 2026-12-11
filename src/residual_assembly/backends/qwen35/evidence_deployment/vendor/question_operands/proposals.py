"""Complete original spellings available to one invocation of the scoped grounder."""
import re
from collections import Counter

from residual_assembly.operators.evidence_subject import designation_direction

from .request import TOPIC
from .scope import PAREN
from .surfaces import FINITE, NAMING, PREDICATE_EDGE, marked, NoteNames, QUOTE, Surface, TERM, identity_spans, key_for

WORDS_WITH_SPACE = re.compile(r"\S+")
DESCRIPTION = {"the", "a", "an", "of", "copy", "entry", "marked", "named", "called",
               "labelled", "labeled", "one", "whose", "name", "is"}


def contains(outer, inner):
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def description_orders(question, words):
    """Visit linked terms in source-name order, keeping original question offsets."""
    yield words
    splits = [i for i in range(1, len(words) - 2)
              if designation_direction(question[words[i - 1].end():words[i + 2].start()]) == "reverse"]
    for i in splits:
        yield words[i + 2:] + words[:i]
    if len(splits) > 1:
        # Nested qualifiers keep their individual order too.
        starts = [0] + [i + 2 for i in splits]
        ends = splits + [len(words)]
        groups = [words[a:b] for a, b in zip(starts, ends)]
        yield [word for group in reversed(groups) for word in group]


def is_designated_bare_note(note, question, question_terms):
    # A note consisting solely of the words of a designation has independent
    # outer edges. Use those edges even if its spelling fails the order check.
    terms = key_for(note).split()
    if not 2 <= len(terms) <= len(question_terms) or not all(TERM.fullmatch(t) for t in terms):
        return False
    counts = Counter(terms)
    linked = [(word, key) for word, key in question_terms if key in counts]
    for i in range(len(linked) - len(terms) + 1):
        group = linked[i:i + len(terms)]
        if Counter(key for _, key in group) != counts:
            continue
        gaps = [question[left.end():right.start()] for (left, _), (right, _) in zip(group, group[1:])]
        directions = {designation_direction(gap) for gap in gaps if not gap.isspace()}
        if directions in ({"forward"}, {"reverse"}):
            return True
    return False


class Proposals:
    def __init__(self, question, notes, commands):
        self.question = question
        self.notes = notes
        self.index = NoteNames(notes)
        question_terms = [(word, key_for(word[0])) for word in TERM.finditer(question)]
        for i, note in enumerate(notes):
            if is_designated_bare_note(note, question, question_terms):
                self.index.identities[i] = [(len(note) - len(note.lstrip()), len(note.rstrip()))]
        self.asides = [m.span() for m in PAREN.finditer(question)]
        self.quotes = [(m.start()+1, m.end()-1) for m in QUOTE.finditer(question)]
        self.question_names = identity_spans(question, commands=commands)
        self.note_names = {note[a:b] for note, bounds in zip(notes, self.index.identities)
                           for a,b in bounds}
        # A quoted request or a noun phrase ending at a predicate can supply
        # the missing edge in a note with an unfamiliar following verb.
        names = self.note_names | {question[a:b] for a,b in self.question_names}
        # A marked name at a clause edge may take lowercase modifiers even
        # when the note continues with an unfamiliar verb. Offer the aligned
        # noun phrase only if both original surfaces witness the entire span.
        for a,b in self.question_names:
            # A terminal mark before the topic delimiter or closing quote is
            # literal when the identical marked spelling also occurs in a note.
            mark = re.match(r"[!?…]+(?=[,;:»”’」』'\"])", question[b:])
            if mark:
                names.add(question[a:b+mark.end()])
            end = b
            for tail in re.finditer(r"\s+(\w+)", question[b:]):
                word = tail[1]
                if (b + tail.start() != end or not word.islower()
                        or word.casefold() in PREDICATE_EDGE | FINITE):
                    break
                end = b + tail.end()
            if end > b and (end == len(question) or question[end] in ".,;:!?"):
                names.add(question[a:end])
        surface = Surface(question)
        typography = Surface(question, typography=True)
        self.literals = []
        seen = set()
        for name in sorted(names):
            hits = self.index.hits(name)
            if not hits:
                continue
            preferred = {notes[i][x:y] for i,x,y in hits}
            first, start, end = hits[0]
            default_spelling = notes[first][start:end]
            sites = set(surface.find(key_for(name)))
            if name in self.note_names and any(c in name for c in ",:/'’-–—‑"):
                alternate = Surface(name, typography=True).folded
                sites.update(site for site in typography.find(alternate) if site in self.quotes)
            for a,b in sorted(sites):
                if any(contains(quote, (a,b)) and quote != (a,b) for quote in self.quotes):
                    continue
                # Keep the spelling of the actual note. Every reported hit for
                # that spelling must slice to the same original bytes.
                spelling = question[a:b] if question[a:b] in preferred else default_spelling
                if (spelling,a,b) in seen:
                    continue
                seen.add((spelling,a,b))
                exact_hits = [h for h in hits if notes[h[0]][h[1]:h[2]] == spelling]
                self.literals.append(self.proposal(spelling, a, b, exact_hits))
        self.protected = {tuple(r["chars"]) for r in self.literals}
        self.cache = {}
        self.calls = []
        self.handoffs = []
        self.discourse_ranking = []

    def proposal(self, name, a, b, hits, links=None):
        words = links or [list(m.span()) for m in WORDS_WITH_SPACE.finditer(self.question, a, b)]
        return dict(subject=name, chars=[a,b], word_spans=words, terms=key_for(name).split(),
                    basis="complete description" if links else "complete literal", note_hits=hits)

    def descriptions(self, a, b):
        delimiter = re.search(r"[,;:?!]", self.question[a:b])
        if delimiter:
            b = a + delimiter.start()
        words = list(TERM.finditer(self.question, a, b))
        if any(not self.question[m.end():n.start()].isspace() for m,n in zip(words,words[1:])):
            return
        orders = list(description_orders(self.question, words))
        for name in sorted(self.note_names):
            terms = key_for(name).split()
            if len(terms) < 2 or not all(TERM.fullmatch(t) for t in terms):
                continue
            for order in orders:
                links = []
                for word in order:
                    key = key_for(word[0])
                    if len(links) < len(terms) and key == terms[len(links)]:
                        links.append(list(word.span()))
                    elif key not in DESCRIPTION:
                        break
                else:
                    if len(links) == len(terms):
                        hits = [h for h in self.index.hits(name) if self.notes[h[0]][h[1]:h[2]] == name]
                        if hits:
                            links.sort()  # Witnesses always follow the original question.
                            yield self.proposal(name, links[0][0], links[-1][1], hits, links)

    def clips_qualified_name(self, links):
        if not any(designation_direction(self.question[end:start]) == "reverse"
                   for (_, end), (start, _) in zip(links, links[1:])):
            return False
        return any(a < links[0][0] < b or a < links[-1][1] < b for a, b in self.question_names)

    def earlier_title(self, regions):
        """Only a unique, previously offered complete quotation can be handed back."""
        offered = [r for r in self.discourse_ranking if r.get("basis") == "complete literal"
                   and tuple(r["chars"]) in self.quotes and r["subject"] in self.note_names
                   and not any(contains(aside, r["chars"]) for aside in self.asides)
                   and any(contains(region, r["chars"]) for region in regions)]
        if len({key_for(r["subject"]) for r in offered}) == 1:
            return offered[0]

    def fragment(self, site):
        # An explicitly delimited literal, or a sequence of marked name words,
        # cannot be witnessed by quoting only its interior.
        for a,b in self.question_names:
            if (a,b) == tuple(site) or not contains((a,b), site):
                continue
            if (a,b) in self.quotes:
                return True
            # Outside an explicitly introduced topic, an ungrounded sequence
            # of capitals can include the verb before a perfectly good name.
            if all(marked(w) for w in TERM.findall(self.question[a:b])) and any(
                    not self.question[m.end():a].strip() for m in TOPIC.finditer(self.question, 0, a)):
                return True
        return False

    def scoped(self, intervals, excluded, resolve_subject, rejected):
        matches = {}
        for interval in intervals:
            for row in [*self.literals, *self.descriptions(*interval)]:
                site = row["chars"]
                if not contains(interval, site) or any(contains(r, site) for r in excluded):
                    continue
                if self.fragment(site):
                    continue
                if row["basis"] == "complete description":
                    n, a, b = row["note_hits"][0]
                    if self.clips_qualified_name(row["word_spans"]) or resolve_subject(
                            self.question, self.notes[n], row["word_spans"], (a, b)) is None:
                        rejected.append(dict(subject=row["subject"], chars=site, note_hits=row["note_hits"],
                                             reason="no supported link between question words"))
                        continue
                matches.setdefault((row["subject"], tuple(site)), row)
        # Only the instance inside a larger matched reference is a fragment.
        # Distinct question sites bearing either name remain independent.
        survivors = []
        for row in matches.values():
            site = row["chars"]
            exact = key_for(self.question[slice(*site)])
            if any(other["chars"] != site and contains(other["chars"], site)
                   for other in matches.values()):
                continue
            if key_for(row["subject"]) != exact and any(
                    other["chars"] == site and key_for(other["subject"]) == exact
                    for other in matches.values()):
                continue
            survivors.append(row)
        return survivors

    def citation_hits(self, hits):
        # In unquoted naming prose a trailing ! or ? may belong to the title.
        # An independently bounded occurrence resolves the citation ambiguity.
        certain = [h for h in hits if not (
            self.notes[h[0]][h[2]:h[2]+1] in {"!", "?", "…"}
            and NAMING.search(self.notes[h[0]][:h[1]]))]
        return certain or hits

    def finalize_citations(self, selected_hits):
        """Render source witnesses only after the subject and roles are bound."""
        for call in self.calls:
            for ref in call["candidates"]:
                observed = ref["note_hits"]
                cited = self.citation_hits(observed)
                if len(cited) != len(observed):
                    ref["withheld_note_hits"] = [h for h in observed if h not in cited]
                    ref["note_hits"] = cited
        return self.citation_hits(selected_hits)

    def trace(self, scope, intervals, frames):
        # Report the actual evidence from the scoped matcher. Each local score
        # is comparable to its original lexical anchors.
        calls = self.calls
        final = next((c for c in calls if c["scope"] == scope and
                      sorted(map(tuple, c["intervals"])) == sorted(map(tuple, intervals))), None)
        if final is None:
            final = next((c for c in calls if c["scope"] == "inherited discourse participant"), {})
        matched = {}
        for call in calls:
            for row in call["candidates"]:
                key = (row["subject"], tuple(row["chars"]))
                if key not in matched or row["score"] > matched[key]["score"]:
                    matched[key] = row
        ranked = sorted(matched.values(), key=lambda r: (-r["score"], r["chars"][0], r["subject"]))
        alignment = {}
        for r in ranked:
            alignment.setdefault(r["subject"], dict(score=[r["score"]], links=r["word_spans"], hits=r["note_hits"]))
        missing = sorted({tuple(r["chars"]) for c in calls for r in c["rejected"]})
        return dict(inherited=final.get("inherited"), inherited_hits=final.get("inherited_hits", []),
                    inherited_problem=final.get("inherited_problem"), field_regions=frames,
                    raw_first=next(iter(alignment), None), raw_alignment=alignment,
                    matched_participants=ranked, unmatched_topic_chars=missing,
                    calls=calls, handoffs=self.handoffs)
