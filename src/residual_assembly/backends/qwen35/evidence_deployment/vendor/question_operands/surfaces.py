"""Complete request references and original note witnesses, in character coordinates."""
import re
import unicodedata

import regex

from .ground import NAME_STOP

QUOTE = re.compile(r'''`[^`\n]+`|«[^»\n]+»|‹[^›\n]+›|「[^」\n]+」|『[^』\n]+』|"[^"\n]*"|“[^”\n]*”|‘(?:[^’\n]|(?<=\w)’(?=\w))*’(?!\w)|(?<!\w)'(?:[^'\n]|(?<=\w)'(?=\w))+'(?!\w)''')
# Keep the period in a title or personal initial inside the same clause.
ABBREVIATION = re.compile(r"\b(?:St|Ste|Mt|Dr|Mr|Mrs|Ms|Prof|[A-Z])\.(?=\s+[^\W\d_])")


# A token can start or finish with identifier punctuation. Internal punctuation
# joins words only when attached. Free punctuation in delimited names is literal.
TERM = regex.compile(r"[#@]?[\p{L}\p{N}_][\p{L}\p{M}\p{N}_]*(?:[.'’/\p{Pd}][\p{L}\p{N}_][\p{L}\p{M}\p{N}_]*)*(?:\+\+|#)?")
NEXT_TERM = regex.compile(r"\s+(" + TERM.pattern + r")")
CONNECTOR = set("of the and for in on at to by de del la las los du des le van von der da di dos do e y et".split())
FINITE = set("am is are was were has have had will shall can could did does do may might must would should".split())
PREDICATE_EDGE = (NAME_STOP - CONNECTOR - set("copy entry board permit instrument records record meeting owner".split())) | FINITE
CLASSIFIER = set("request application file case petition proposal project permit".split())
CONTEXT_HEAD = CLASSIFIER | {"note", "notes", "record", "records", "status", "weekday", "review",
                             "decision", "authorization", "clearance", "permission", "approval"}
ATTRIBUTIVE_PREFIX = re.compile(r"\b(?:[Tt]he|[Aa]n?)\s+(?:[a-z]+\s+)+$")
NAMING = re.compile(r"\b(?:named|called|labelled|labeled|designated|known as)\s*$", re.I)
POSSESSIVE = re.compile(r"['’]s\b", re.I)
POSSESSIVE_END = re.compile(r"['’]s$", re.I)
GRAPHEME = regex.compile(r"\s+|\X")


# An internal separator may be typeset as a dash, comma, colon or slash.
# Keep terminal punctuation, leading symbols and token boundaries significant.
SEPARATORS = regex.compile(r"(?<=[\p{L}\p{M}\p{N}])\s*[,/:\p{Pd}]\s*(?=[\p{L}\p{N}])|\s+|\X")


def typographic_part(part):
    if regex.fullmatch(r"\s*[,/:\p{Pd}]\s*", part):
        return "¦"
    return part.replace("’", "'")


def marked(term):
    return term[:1].isupper() or term.startswith(("#", "@")) or any(c.isdigit() for c in term)


def identity_spans(note, *, commands=()):
    """Spans with independent document edges. A nested match is not a separate witness."""
    spans = {(m.start()+1, m.end()-1) for m in QUOTE.finditer(note) if m.end()-m.start() > 2}
    words = list(TERM.finditer(note))
    i = 0
    while i < len(words):
        head = words[i]
        i += 1
        if not marked(head[0]) or head[0].casefold() in NAME_STOP | FINITE or head.start() in commands:
            continue
        if (head[0].casefold() in CONTEXT_HEAD and i < len(words)
                and words[i][0].casefold() in {"of", "for", "about", "on"}):
            continue  # A note or field label introduces its own nominal argument.
        end = head.end()
        j = i
        while j < len(words):
            word = words[j]
            gap = note[words[j-1].end():word.start()]
            if not (gap.isspace() or gap.strip() in {"&", "/"}
                    or ABBREVIATION.match(note, words[j-1].start()) and gap.strip() == "."):
                break
            key = word[0].casefold()
            if key in CONNECTOR and not marked(word[0]):
                j += 1
                continue
            if not marked(word[0]):
                break
            end = word.end()
            j += 1
        # Extend lowercase nominal modifiers when the next word supplies an
        # independent predicate edge, or a naming expression reaches note end.
        k = i
        named = bool(NAMING.search(note[:head.start()]))
        while k < len(words):
            word = words[k]
            if not note[words[k-1].end():word.start()].isspace():
                break
            key = word[0].casefold()
            if word.start() >= end and marked(word[0]):
                # A new marked head after lowercase prose starts a separate NP.
                break
            if not named and key in CLASSIFIER and word[0].islower():
                # The terminal common noun in "the <name> proposal".
                end = max(end, words[k-1].end())
                break
            if key in FINITE:
                end = max(end, words[k-1].end())
                break
            if (not marked(word[0]) and key in PREDICATE_EDGE) or POSSESSIVE_END.search(words[k-1][0]):
                break
            k += 1
        if named and k == len(words) and not note[words[-1].end():].strip(" .!?"):
            end = max(end, words[-1].end())
        # A grammatical possessive can follow the complete name.
        possessive = POSSESSIVE_END.search(note, head.start(), end)
        if possessive:
            end = possessive.start()
        start = head.start()
        # Leading identifier punctuation belongs to the marked word when
        # separated from the preceding prose (e.g. a dot-prefixed name).
        if start and note[start-1] == "." and (start == 1 or not note[start-2].isalnum()):
            start -= 1
        spans.add((start, end))
        while i < len(words) and words[i].start() < end:
            i += 1
    quotes = [(m.start()+1, m.end()-1) for m in QUOTE.finditer(note)]
    return sorted((a,b) for a,b in spans if all((a,b) == (x,y) or b <= x or y <= a for x,y in quotes))


def fold(text):
    return unicodedata.normalize("NFC", text).casefold()


class Surface:
    """Search folded graphemes, but map both boundaries back to original strings."""
    def __init__(self, text, *, typography=False):
        self.text = text
        self.boundaries = {0: 0}
        parts = []
        length = 0
        for match in (SEPARATORS if typography else GRAPHEME).finditer(text):
            part = " " if match[0].isspace() else fold(match[0])
            if typography:
                part = typographic_part(part)
            parts.append(part)
            length += len(part)
            self.boundaries[length] = match.end()
        self.folded = "".join(parts)

    def find(self, key):
        start = 0
        while (pos := self.folded.find(key, start)) >= 0:
            start = pos + 1
            a = self.boundaries.get(pos)
            b = self.boundaries.get(pos + len(key))
            if a is not None and b is not None and lexical_edges(self.text, a, b):
                yield a, b


def lexical_edges(text, a, b):
    def joins(c):
        return c.isalnum() or c in "_#@+/" or unicodedata.category(c) in {"Pd", "Mn", "Mc"}
    if a and joins(text[a-1]) or b < len(text) and joins(text[b]):
        return False
    if a and text[a-1] == ".":
        return False
    if a >= 2 and text[a-1] in ".'’" and text[a-2].isalnum():
        return False
    if b+1 < len(text) and text[b] in ".'’" and text[b+1].isalnum():
        return bool(POSSESSIVE.match(text, b))
    return True


def key_for(name):
    return " ".join(fold(name).split())


class NoteNames:
    def __init__(self, notes):
        self.notes = notes
        self.surfaces = [Surface(n) for n in notes]
        self.identities = [identity_spans(n) for n in notes]
        self.cache = {}

    def complete(self, i, a, b):
        return not any(lo <= a and b <= hi and (lo, hi) != (a, b)
                       for lo, hi in self.identities[i])

    def hits(self, name):
        key = key_for(name)
        if not key:
            return []
        if key not in self.cache:
            found = [(i, a, b) for i, surface in enumerate(self.surfaces) for a, b in surface.find(key)]
            complete = {hit for hit in found if self.complete(*hit)}
            # Restore the parent's shared-head abstention when the document
            # offers competing lowercase completions and no independent edge.
            # Titlecase extensions and quotes were already checked by complete().
            if TERM.fullmatch(name) and self.shared_head(complete):
                complete.clear()
            if complete:
                # A grounded name can also modify an ordinary noun in a definite
                # description ("the scheduled <name> hearing"). A longer marked
                # title or quoted identity still excludes a nested citation.
                complete.update(hit for hit in found if self.attributive(*hit))
            self.cache[key] = [hit for hit in found if hit in complete]
        return self.cache[key]

    def shared_head(self, hits):
        continuations = set()
        for i, _, b in hits:
            word = NEXT_TERM.match(self.notes[i], b)
            if word is None:
                return False
            term = word[1]
            if not term.islower() or term in NAME_STOP or term in FINITE or term.endswith("ed"):
                return False
            continuations.add(term)
        return len(continuations) > 1

    def attributive(self, i, a, b):
        note = self.notes[i]
        if not ATTRIBUTIVE_PREFIX.search(note[:a]):
            return False
        enclosing = [(lo, hi) for lo, hi in self.identities[i] if lo <= a < b <= hi and (a,b) != (lo,hi)]
        return bool(enclosing) and all(lo == a and note[b:hi].startswith(" ") and
                                      note[b:hi].strip().isalpha() and note[b:hi].islower()
                                      for lo,hi in enclosing)
