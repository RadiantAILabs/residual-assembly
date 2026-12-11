# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import re
import unicodedata
from typing import Optional

CHOICE_LETTER_PATTERN = re.compile(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])")

BOXED_LETTER_ONLY_PATTERN = re.compile(r"^[^A-Za-z]*([A-Z])[^A-Za-z]*$")

BOXED_LETTER_LABEL_PATTERN = re.compile(r"^\s*([A-Z])\s*[:).\-]")

ANSWER_COLON_PAYLOAD_PATTERN = re.compile(r"(?im)[*_]{0,2}Answer[*_]{0,2}\s*:[*_\s]{0,2}(.+)")

def _parse_answer_letter_strict_boxed(text: str, allowed_letters: set[str]) -> tuple[Optional[str], str, bool]:
    """Pull the answer letter out of the last \\boxed{...}.

    Handles a bare letter, a \\text{...} wrapper (\\boxed{\\text{E}}), and a
    leading letter with option text after it (\\boxed{E: ...}). Plain option
    text with no leading letter is left for lenient_boxed to handle.
    """
    parsed_text = text
    inner = _extract_boxed_inner(text)
    if inner is None:
        return None, parsed_text, True
    inner = _strip_latex_wrappers(inner.strip())

    letter: Optional[str] = None
    m = BOXED_LETTER_ONLY_PATTERN.match(inner)
    if m:
        letter = m.group(1).upper()
    else:
        m = BOXED_LETTER_LABEL_PATTERN.match(inner)
        if m:
            letter = m.group(1).upper()

    if letter is None or letter not in allowed_letters:
        return None, parsed_text, True
    return letter, parsed_text, False

LATEX_TEXT_WRAP_PATTERN = re.compile(r"\\text\{\s*(.*?)\s*\}", re.S)

LEADING_CHOICE_LETTER_PATTERN = re.compile(r"^([a-zA-Z])(?![a-zA-Z0-9])")

LAST_STANDALONE_CHOICE_LETTER_PATTERN = re.compile(r"\b[A-Z]\b(?!.*\b[A-Z]\b)", re.S)

CHOICE_LIST_SEPARATOR_PATTERN = re.compile(r"(?:\s*[/|&,;]\s*|\s+(?:or|and)\s+|\s+)", re.I)

def _extract_boxed_inner(text: str) -> Optional[str]:
    """Return everything inside the last \\boxed{...}, or None.

    Uses the LAST \\boxed{ so CoT intermediate boxes are skipped and the
    final answer wins (matching the convention in other resources servers,
    e.g. math_with_code, abstention). Counts braces so a nested wrapper like
    \\boxed{\\text{E}} returns the full "\\text{E}" instead of stopping early at
    the first "}".
    """
    marker = "\\boxed{"
    start = text.rfind(marker)
    if start == -1:
        return None
    depth = 1
    buf: list[str] = []
    for ch in text[start + len(marker) :]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(buf)
        buf.append(ch)
    return None

def _strip_latex_wrappers(s: str) -> str:
    """Remove successive \\text{...} wrappers from a LaTeX string."""
    while True:
        m = LATEX_TEXT_WRAP_PATTERN.fullmatch(s)
        if not m:
            break
        s = m.group(1)
    return s

def _contains_ambiguous_choice_list(text: str, allowed_letters: set[str]) -> bool:
    """Return whether distinct allowed choices are presented as a list."""
    matches = [
        (match.group(1).upper(), match.span(1))
        for match in CHOICE_LETTER_PATTERN.finditer(text)
        if match.group(1).upper() in allowed_letters
    ]
    return any(
        left_letter != right_letter
        and CHOICE_LIST_SEPARATOR_PATTERN.fullmatch(text[left_span[1] : right_span[0]]) is not None
        for (left_letter, left_span), (right_letter, right_span) in zip(matches, matches[1:])
    )

def _extract_choice_letter(text: str, allowed_letters: set[str]) -> Optional[str]:
    """Extract a single valid choice letter from an answer payload."""
    candidate = _normalize_extracted_answer(text).strip().strip("*_` \t\n\r.,;:")
    if _contains_ambiguous_choice_list(candidate, allowed_letters):
        return None

    if len(candidate) == 1:
        letter = candidate
    else:
        # Prefer a leading letter for "Answer: B because..." style payloads
        m = LEADING_CHOICE_LETTER_PATTERN.match(candidate)
        if m:
            letter = m.group(1)
        else:
            m = LAST_STANDALONE_CHOICE_LETTER_PATTERN.search(candidate)
            letter = m.group(0) if m else None
    if letter:
        up = letter.upper()
        if up in allowed_letters:
            return up
    return None

def _answer_payloads(text: str, answer_prefix: Optional[str]) -> list[str]:
    """Collect final-answer payloads after Answer: or a row-provided prefix."""
    text = unicodedata.normalize("NFKC", text)
    found: list[tuple[int, str]] = []
    for match in ANSWER_COLON_PAYLOAD_PATTERN.finditer(text):
        found.append((match.start(), match.group(1)))
    if answer_prefix:
        normalized_prefix = unicodedata.normalize("NFKC", answer_prefix)
        pattern = re.compile(re.escape(normalized_prefix) + r"\s*", re.IGNORECASE)
        for match in pattern.finditer(text):
            line_end = text.find("\n", match.end())
            if line_end < 0:
                line_end = len(text)
            found.append((match.start(), text[match.end() : line_end]))
    found.sort(key=lambda item: item[0])
    return [payload for _start, payload in found]

def _extract_from_answer_payloads(
    text: str, allowed_letters: set[str], answer_prefix: Optional[str] = None
) -> Optional[str]:
    pred = None
    for candidate in reversed(_answer_payloads(text, answer_prefix)):
        if pred is None:
            pred = _extract_choice_letter(candidate, allowed_letters)
    return pred

def _normalize_extracted_answer(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return (
        text.replace("أ", " A")
        .replace("ب", " B")
        .replace("ج", " C")
        .replace("د", " D")
        .replace("অ", " A")
        .replace("ব", " B")
        .replace("ড", " C")
        .replace("ঢ", " D")
        .replace("Ａ", " A")
        .replace("Ｂ", " B")
        .replace("Ｃ", " C")
        .replace("Ｄ", " D")
        .strip()
    )
