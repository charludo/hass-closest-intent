"""
Hassil-pattern expansion + RapidFuzz scoring + slot extraction.

Optionally augmented by a :class:`Resolver` that holds Hassil expansion
rules (``<rule>`` references) and slot-list values (``{list}`` look-ups).
When passed in, patterns get richer pre-expansion (so user patterns that
reference HA built-in rules like ``<set>`` actually score correctly)
and captured slot text gets fuzz-resolved against the slot list
(e.g. ``"livg ruom"`` becomes ``"Living Room"`` before being substituted
 into the canonical sentence).
"""

from __future__ import annotations

import bisect
import functools
import logging
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

from rapidfuzz import fuzz, process

try:
    from .const import PER_INTENT_CANDIDATE_CAP, SLOT_WILDCARD
except ImportError:  # pragma: no cover
    from const import PER_INTENT_CANDIDATE_CAP, SLOT_WILDCARD  # type: ignore

_LOGGER = logging.getLogger(__name__)

_SLOT_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)(?::([a-zA-Z_][a-zA-Z0-9_]*))?\}")
_RULE_RE = re.compile(r"<([a-zA-Z_][a-zA-Z0-9_]*)>")
# Innermost groups only: splitting a group that holds another one would cut at the inner ``|``.
_ALT_RE = re.compile(r"\(([^()\[\]]+)\)")
_OPT_RE = re.compile(r"\[([^()\[\]]+)\]")


def _fold_diacritics(s: str) -> str:
    """STT writes "Dvorak" for the library's "Dvořák", which costs the right value a third
    of its score."""
    if s.isascii():
        return s
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


_RATIO_CACHE_SIZE = 4096


@dataclass
class Resolver:
    """Pre-computed pools for ``<rule>`` and ``{list}`` references."""

    expansion_rules: dict[str, list[str]] = field(default_factory=dict)
    slot_values: dict[str, list[str]] = field(default_factory=dict)
    match_threshold: int = 70
    slot_resolution_threshold: int = 70
    _unknown_rules_seen: set[str] = field(default_factory=set, repr=False)
    # Lists hold thousands of values (a music library's tracks) and every
    # candidate with that slot scores against all of them.
    _scoring_values: dict[str, list[str]] = field(default_factory=dict, repr=False)
    _resolution_values: dict[str, list[str]] = field(default_factory=dict, repr=False)
    # Each form of one pattern captures the same words, so the same text recurs.
    _ratio_cache: dict[tuple[str, str], int] = field(default_factory=dict, repr=False)

    def _cached_values(
        self, cache: dict[str, list[str]], list_name: str, normalise: Callable[[str], str]
    ) -> list[str]:
        cached = cache.get(list_name)
        if cached is None:
            cached = [_fold_diacritics(normalise(v)) for v in self.slot_values[list_name]]
            cache[list_name] = cached
        return cached

    def best_value_ratio(self, list_name: str, slot_text: str) -> int | None:
        if not self.slot_values.get(list_name):
            return None
        key = (slot_text, list_name)
        ratio = self._ratio_cache.get(key)
        if ratio is None:
            values = self._cached_values(self._scoring_values, list_name, _normalise)
            hit = process.extractOne(_fold_diacritics(slot_text), values, scorer=fuzz.ratio)
            ratio = int(hit[1])
            if len(self._ratio_cache) >= _RATIO_CACHE_SIZE:
                self._ratio_cache.clear()
            self._ratio_cache[key] = ratio
        return ratio

    def inline_rules(self, pattern: str) -> str:
        """Replace ``<rule>`` references in ``pattern`` with ``(form1|form2|...)``.

        Recursive!! Unknown rules fall back to wildcard slots with the same name.
        """
        seen_in_chain: set[str] = set()
        return self._inline_rules_inner(pattern, seen_in_chain, depth=0)

    def _inline_rules_inner(self, pattern: str, seen: set[str], depth: int) -> str:
        if depth > 10:
            return pattern  # cycle guard

        def sub(m: re.Match[str]) -> str:
            rule = m.group(1)
            if rule in seen:
                # In a recursion chain -- leave as-is to avoid infinite loop.
                return m.group(0)
            forms = self.expansion_rules.get(rule)
            if not forms:
                # Unknown rules fall back to wildcard slot instead of dropping altogether.
                if rule not in self._unknown_rules_seen:
                    self._unknown_rules_seen.add(rule)
                    _LOGGER.debug(
                        "unknown expansion rule <%s>, substituting wildcard slot {%s}",
                        rule,
                        rule,
                    )
                return "{" + rule + "}"
            inner = "(" + "|".join(forms) + ")"
            return self._inline_rules_inner(inner, seen | {rule}, depth + 1)

        return _RULE_RE.sub(sub, pattern)

    def resolve_slot(self, captured: str, list_name: str | None) -> str:
        """Fuzz-match ``captured`` against the ``list_name`` values.

        Returns the closest known value if it scores above ``self.slot_resolution_threshold``.
        Otherwise, returns ``captured`` unchanged so the canonical sentence
        carries through the user's original speech (and Hassil downstream
        either resolves it via its own rules or politely fails).
        """
        if not captured or not list_name:
            return captured
        values = self.slot_values.get(list_name)
        if not values:
            return captured

        captured_norm = _fold_diacritics(captured.strip().lower())
        lowered = self._cached_values(self._resolution_values, list_name, str.lower)
        for v, low in zip(values, lowered, strict=True):
            if low == captured_norm:
                return v

        hit = process.extractOne(
            captured_norm,
            lowered,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=self.slot_resolution_threshold,
        )
        return values[hit[2]] if hit is not None else captured


@dataclass
class Candidate:
    """One expanded sentence pattern, ready for scoring + slot extraction."""

    intent: str
    """Intent name (e.g. ``WetterStunde``)."""

    pattern_idx: int
    """Index into the intent's original pattern list (for debugging)."""

    text: str
    """Flattened text used for scoring. ``SLOT_WILDCARD`` stands in for slots.

    Lowercased and whitespace-collapsed.
    """

    display_text: str = ""
    """
    Same flattened pattern as ``text`` but with the intent author's
    original casing preserved (still whitespace-collapsed).

    Used by ``build_canonical`` so the sentence forwarded to hassil keeps
    case-sensitive tokens intact. Defaults to ``text`` when a ``Candidate``
    is built without an explicit display form.
    """

    slot_names: list[str] = field(default_factory=list)
    """
    Per Hassil's ``{LIST:CAPTURE}`` syntax, this is the *list* name in
    each slot position. Used to look up resolver values.
    HA's downstream capture-name (CAPTURE in the pattern) is its own concern.
    """

    fixed_text: str = field(init=False, repr=False, compare=False)
    """``text`` without the slot positions, for scoring."""

    parts: list[str] = field(init=False, repr=False, compare=False)
    """The fixed parts of ``text`` around the slot positions."""

    def __post_init__(self) -> None:
        self.fixed_text, self.parts = _fixed_text_and_parts(self.text)

    @property
    def has_slots(self) -> bool:
        return bool(self.slot_names)


_INNER_SLOT_RE = re.compile(r"\x00slot:([a-zA-Z_][a-zA-Z0-9_]*)\x00")


def _inner_slot_marker(slot_name: str) -> str:
    return f"\x00slot:{slot_name}\x00"


def _first_option(match: re.Match[str]) -> str:
    return match.group(1).split("|")[0]


def _collapse_groups(pattern: str) -> str:
    while True:
        collapsed = _OPT_RE.sub(_first_option, _ALT_RE.sub(_first_option, pattern))
        if collapsed == pattern:
            return pattern
        pattern = collapsed


def expand_pattern(
    pattern: str,
    cap: int,
    resolver: Resolver | None = None,
) -> list[tuple[str, str, list[str]]]:
    """
    Expand a Hassil-style pattern into ``[(text, display_text, slot_lists), ...]``.

    Handles ``[optional]``, ``(a|b|c)``, ``{slot}``/``{slot:capture}`` and,
    if a ``resolver`` is supplied, ``<rule>`` references (inlined into
    alternatives before ordinary expansion runs).
    Also handles nested slot expansion only to the relevant variants.
    """
    if resolver is not None:
        pattern = resolver.inline_rules(pattern)

    def _slot_sub(m: re.Match[str]) -> str:
        return f" {_inner_slot_marker(m.group(1))} "

    pat = _SLOT_RE.sub(_slot_sub, pattern)

    def _finalise(v: str) -> tuple[str, str, list[str]]:
        """Pull per-variant slot names, then rewrite markers to SLOT_WILDCARD."""
        variant_slot_names = _INNER_SLOT_RE.findall(v)
        v_canonical = _INNER_SLOT_RE.sub(SLOT_WILDCARD, v)
        return _normalise(v_canonical), _normalise_keepcase(v_canonical), variant_slot_names

    if cap == 0:
        return [_finalise(_collapse_groups(pat))]

    variants: list[str] = [pat]
    while True:
        new_variants: list[str] = []
        changed = False
        for v in variants:
            m_alt = _ALT_RE.search(v)
            m_opt = _OPT_RE.search(v)
            if m_alt and m_opt:
                chosen = m_alt if m_alt.start() < m_opt.start() else m_opt
            else:
                chosen = m_alt or m_opt
            if chosen is None:
                new_variants.append(v)
                continue
            changed = True
            before, after = v[: chosen.start()], v[chosen.end() :]

            # ``[a|b]`` is semantically equivalent to ``(|a|b)``
            opts = chosen.group(1).split("|")
            if chosen is m_opt:
                opts = ["", *opts]
            for o in opts:
                new_variants.append(before + o + after)
            if len(new_variants) >= cap:
                break
        variants = new_variants[:cap]
        if not changed:
            break

    out = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for v in variants:
        text, display_text, variant_slot_names = _finalise(v)
        key = (text, tuple(variant_slot_names))
        if key in seen:
            continue
        seen.add(key)
        out.append((text, display_text, variant_slot_names))
        if len(out) >= cap:
            break
    return out


def _normalise(s: str) -> str:
    """Lowercase, replace punctuation with spaces, collapse whitespace."""
    return _normalise_with_offsets(s)[0]


def _fixed_text_and_parts(text: str) -> tuple[str, list[str]]:
    return _collapse_spaces(text.replace(SLOT_WILDCARD, " ")), text.split(SLOT_WILDCARD)


def _collapse_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


_WORD_RE = re.compile(r"[\w\x00]+")


# Every candidate's score normalises the same user text again.
@functools.lru_cache(maxsize=1024)
def _normalise_with_offsets(s: str) -> tuple[str, tuple[int, ...]]:
    """``_normalise(s)``, and for each of its characters the index in ``s`` it
    comes from: slot values are cut from ``s`` itself, as matching normalises
    away what reads them downstream ("8:30", "3,5", "3.11.")."""
    out: list[str] = []
    offsets: list[int] = []
    for m in _WORD_RE.finditer(s):
        if out:
            out.append(" ")
            offsets.append(offsets[-1] + 1)
        word = m.group()
        lowered = word.lower()
        if len(lowered) == len(word):
            out.append(lowered)
            offsets.extend(range(m.start(), m.end()))
            continue
        for i, c in enumerate(word, m.start()):
            out.append(c.lower())
            offsets.extend([i] * len(c.lower()))
    return "".join(out), tuple(offsets)


def _original_span(s: str, offsets: tuple[int, ...], start: int, end: int) -> tuple[int, int]:
    """A span of the normalised text as a span of ``s``: with the combining
    marks that end its last letter ("café" decomposed) and the dot that ends
    a dotted number ("am 3.11.")."""
    if start == end:
        pos = offsets[start] if start < len(offsets) else len(s)
        return pos, pos
    first, last = offsets[start], offsets[end - 1] + 1
    while last < len(s) and unicodedata.combining(s[last]):
        last += 1
    if s[last : last + 1] == "." and _ENDS_IN_NUMBER_RE.search(s[:last]):
        last += 1
    return first, last


def _normalise_keepcase(s: str) -> str:
    """Used for the candidate's ``display_text``, passed on to hassil."""
    s = _collapse_spaces(s)
    s = s.rstrip("?.!,;:")
    return s


_MIN_ALIGNMENT_SCORE = 60
_DEST_COVERAGE_MIN_RATIO = 0.6


def score(
    user_text: str,
    candidate_text: str,
    resolver: Resolver | None = None,
    slot_names: list[str] | None = None,
) -> int:
    """
    Similarity 0..100 with the slot wildcard ignored.

    Two regimes, picked by whether the candidate contains slot positions.
    """
    fixed_text, parts = _fixed_text_and_parts(candidate_text)
    return _score(user_text, fixed_text, parts, resolver, slot_names)


def _score(
    user_text: str,
    fixed_text: str,
    parts: list[str],
    resolver: Resolver | None,
    slot_names: list[str] | None,
) -> int:
    user_norm = _normalise(user_text)

    if len(parts) > 1:
        if not fixed_text:
            return 0
        return _slotted_score(
            parts,
            user_norm,
            _words_as_said(user_text),
            slot_names=slot_names,
            resolver=resolver,
        )

    ts = int(fuzz.token_sort_ratio(user_norm, fixed_text))
    r = int(fuzz.ratio(user_norm, fixed_text))
    return max(ts, r)


# A wildcard (a slot without known values) takes whatever lies between the
# fixed parts and can't be scored by itself, so it is credited with the fixed
# parts' mean: full points would hand it half the score before any fixed word
# fits ("and that's it, a zero gutter change" -> "{wildcard} timer"), none
# would let one exact fixed word carry any sentence around it. A long sentence
# that merely contains a pattern's fixed words must not score like the command
# either: a candidate's wildcards together get that credit up to this many
# words, proportionally less beyond.
_WILDCARD_FULL_CREDIT_WORDS = 8
_UNCOVERED_WORD_PENALTY = 15


def _after_cut_word(text: str, start: int) -> str:
    """``text[start:]`` without the rest of a word ``start`` cuts: it belongs to the fixed
    part before, however badly misheard."""
    while not _is_word_boundary_start(text, start) and not _is_word_boundary_end(text, start):
        start += 1
    return text[start:]


def _whole_word_end(user: str, pos: int, next_head: str) -> int:
    """End of the slot value that the fixed word ``next_head`` cuts at ``pos``: the end of
    the cut word, unless ``next_head`` is the head of a compound whose modifier is the value."""
    if _is_word_boundary_start(user, pos) or _is_word_boundary_end(user, pos):
        return pos
    word_start = pos
    while not _is_word_boundary_start(user, word_start):
        word_start -= 1
    if _split_compound(user, word_start, next_head) == pos:
        return pos
    while not _is_word_boundary_end(user, pos):
        pos += 1
    return pos


def _uncovered_texts(
    parts: list[str], aligned: list[tuple[int, int, int, int]], user_norm: str
) -> list[str]:
    """User text before a leading fixed part and after a trailing one; a slot
    there would have taken it."""
    if not aligned:
        return []
    texts = []
    if parts[0].strip() and aligned[0][0] == 0:
        texts.append(user_norm[: aligned[0][1]])
    if parts[-1].strip() and aligned[-1][0] == len(parts) - 1:
        texts.append(_after_cut_word(user_norm, aligned[-1][2]))
    return texts


def _clipped_start_end(seg: str, user_norm: str) -> int | None:
    """End of ``seg`` in ``user_norm`` when the text starts with its words but the first, as
    when the recording began late. Only that one: with more missing, any pattern's tail
    would fire on the end of a sentence. The rest must be exact words, not look-alikes
    ("in the" is not "on the"), and more than one, or a single common word would do."""
    rest = seg.partition(" ")[2]
    if " " in rest and user_norm.startswith(rest) and _is_word_boundary_end(user_norm, len(rest)):
        return len(rest)
    return None


def _align_parts(parts: list[str], user_norm: str) -> list[tuple[int, int, int, int]]:
    """Where the fixed parts sit in the user text, left to right:
    ``(part_index, dest_start, dest_end, score)`` for each one found."""
    last_part = len(parts) - 1
    cursor = 0
    aligned: list[tuple[int, int, int, int]] = []
    for i, part in enumerate(parts):
        seg = part.strip()
        if not seg:
            continue
        sub = user_norm[cursor:]
        if not sub:
            continue
        a = fuzz.partial_ratio_alignment(seg, sub)
        if a is None or a.score < _MIN_ALIGNMENT_SCORE:
            continue
        ds = cursor + a.dest_start
        de = cursor + a.dest_end
        align_score = int(a.score)
        # reject alignments where most of the needle isn't present in user text
        if (de - ds) < _DEST_COVERAGE_MIN_RATIO * len(seg):
            clipped_end = _clipped_start_end(seg, user_norm) if i == 0 else None
            if clipped_end is None:
                continue
            ds, de = 0, clipped_end
            align_score = int(fuzz.ratio(seg, user_norm[:de]))
        need_wb_start = i < last_part
        need_wb_end = i > 0
        mid_word = (need_wb_start and not _is_word_boundary_start(user_norm, ds)) or (
            need_wb_end and not _is_word_boundary_end(user_norm, de)
        )
        if " " not in user_norm[ds:de] and mid_word:
            for s, e in _alignments_from(seg, user_norm, ds + 1, a.score):
                if (e - s) >= _DEST_COVERAGE_MIN_RATIO * len(seg) and _is_whole_word(
                    user_norm, s, e
                ):
                    ds, de = s, e
                    break
            else:
                continue
        aligned.append((i, ds, de, align_score))
        cursor = de
    return aligned


def _slot_runs(parts: list[str]) -> list[range]:
    """The candidate's slots grouped into runs with no fixed text between them."""
    runs: list[range] = []
    first = 0
    for k in range(1, len(parts)):
        if k == len(parts) - 1 or parts[k].strip():
            runs.append(range(first, k))
            first = k
    return runs


@functools.lru_cache(maxsize=1024)
def _words_as_said(s: str) -> tuple[tuple[int, int], ...]:
    """The words of ``_normalise(s)`` as whitespace in ``s`` separates them:
    "3.11" is one word, though normalised to "3 11"."""
    norm, offsets = _normalise_with_offsets(s)
    words: list[tuple[int, int]] = []
    first = 0
    for i, c in enumerate(norm):
        if c == " " and any(o.isspace() for o in s[offsets[i - 1] + 1 : offsets[i + 1]]):
            words.append((first, i))
            first = i + 1
    if norm:
        words.append((first, len(norm)))
    return tuple(words)


def _words_between(
    norm: str, words: tuple[tuple[int, int], ...], left: int, right: int
) -> list[tuple[int, int]]:
    """The (parts of) ``words`` in ``norm[left:right]``, relative to ``left``."""
    out: list[tuple[int, int]] = []
    for start, end in words:
        start, end = max(start, left), min(end, right)
        while start < end and norm[start] == " ":
            start += 1
        while end > start and norm[end - 1] == " ":
            end -= 1
        if start < end:
            out.append((start - left, end - left))
    return out


def _is_wildcard(slot_name: str | None, resolver: Resolver | None) -> bool:
    return resolver is None or not slot_name or not resolver.slot_values.get(slot_name)


def _list_ratio(slot_text: str, slot_name: str | None, resolver: Resolver | None) -> int | None:
    """``None`` for a wildcard."""
    if _is_wildcard(slot_name, resolver):
        return None
    assert resolver is not None and slot_name
    return resolver.best_value_ratio(slot_name, slot_text)


def _split_run(
    text: str,
    words: list[tuple[int, int]],
    slot_names: list[str | None],
    resolver: Resolver | None,
) -> list[tuple[int, int]]:
    """Where each slot of a run takes its ``words`` from ``text`` (normalised).

    Nothing but the list values tells adjacent slots apart: each list slot
    before the run's first wildcard takes the leading words that best match
    one of its values (the most words of equal ratio), each one after it the
    trailing words; the wildcard (else the last slot) takes the rest. Words
    that match no value (below the slot resolution threshold) stay with the
    wildcard."""
    min_ratio = max(1, resolver.slot_resolution_threshold) if resolver else 1

    def best(name: str | None, options: list[tuple[int, int]]) -> tuple[int, int] | None:
        scored = [
            (
                _list_ratio(text[words[first][0] : words[last - 1][1]], name, resolver) or 0,
                last - first,
                first,
                last,
            )
            for first, last in options
        ]
        ratio, _, first, last = max(scored, default=(0, 0, 0, 0))
        return (first, last) if ratio >= min_ratio else None

    def chars(first: int, last: int) -> tuple[int, int]:
        if first == last:
            pos = words[first][0] if first < len(words) else len(text)
            return pos, pos
        return words[first][0], words[last - 1][1]

    rest = next(
        (k for k, name in enumerate(slot_names) if _is_wildcard(name, resolver)),
        len(slot_names) - 1,
    )
    lo, hi = 0, len(words)
    taken = [(0, 0)] * len(slot_names)
    for k in range(rest):
        taken[k] = best(slot_names[k], [(lo, end) for end in range(lo + 1, hi + 1)]) or (lo, lo)
        lo = taken[k][1]
    for k in reversed(range(rest + 1, len(slot_names))):
        taken[k] = best(slot_names[k], [(start, hi) for start in range(lo, hi)]) or (hi, hi)
        hi = taken[k][0]
    taken[rest] = (lo, hi)
    return [chars(first, last) for first, last in taken]


def _slotted_score(
    parts: list[str],
    user_norm: str,
    said_words: tuple[tuple[int, int], ...],
    slot_names: list[str] | None = None,
    resolver: Resolver | None = None,
) -> int:
    user_len = len(user_norm)
    if user_len == 0:
        return 0

    aligned = _align_parts(parts, user_norm)
    aligned_idx = {a[0] for a in aligned}
    missing_segments = [
        p.strip() for i, p in enumerate(parts) if p.strip() and i not in aligned_idx
    ]
    if not aligned and missing_segments:
        return 0

    numerator = sum(sc for _, _, _, sc in aligned)
    n_segments = len(aligned) + len(missing_segments)
    fixed_mean = numerator // len(aligned) if aligned else 0

    seen: set[tuple[int, int]] = set()
    wildcards = 0
    wildcard_words = 0
    for run in _slot_runs(parts):
        left = 0
        for a in reversed(aligned):
            if a[0] <= run[0]:
                left = a[2]
                break
        right = user_len
        for a in aligned:
            if a[0] > run[-1]:
                right = a[1]
                break
        if (left, right) in seen:
            continue
        seen.add((left, right))
        run_text = user_norm[left:right]
        run_words = _words_between(user_norm, said_words, left, right)
        names = [slot_names[k] if slot_names and k < len(slot_names) else None for k in run]
        for slot_name, (start, end) in zip(
            names, _split_run(run_text, run_words, names, resolver), strict=True
        ):
            n_segments += 1
            slot_text = run_text[start:end]
            if not slot_text:
                continue
            ratio = _list_ratio(slot_text, slot_name, resolver)
            if ratio is not None:
                numerator += ratio
            else:
                wildcards += 1
                wildcard_words += len(slot_text.split())

    wildcard_credit = fixed_mean * wildcards
    if wildcard_words > _WILDCARD_FULL_CREDIT_WORDS:
        wildcard_credit = wildcard_credit * _WILDCARD_FULL_CREDIT_WORDS // wildcard_words
    numerator += wildcard_credit

    if n_segments <= 0:
        return 0

    mean = numerator // n_segments
    for text in _uncovered_texts(parts, aligned, user_norm):
        words = len(text.split())
        if words:
            # A filler word ("okay, ...") costs little, half a sentence a lot.
            # Capped at the mean so stray words never lift a weak match.
            weight = max(1, words // 2)
            n_segments += weight
            numerator += weight * min(mean, max(0, 100 - _UNCOVERED_WORD_PENALTY * words))
    return min(100, numerator // n_segments)


def _dropped_word_count(candidate: Candidate, user_norm: str) -> int:
    if not candidate.has_slots:
        return 0
    aligned = _align_parts(candidate.parts, user_norm)
    return sum(len(text.split()) for text in _uncovered_texts(candidate.parts, aligned, user_norm))


_FIND_BEST_TIEBREAK_BAND = 15
_TOKEN_PRESENCE_MIN_RATIO = 60
# A captured slot value this close to a list value is that value (a typo, not another word).
_KNOWN_VALUE_MIN_RATIO = 90


def _absent_fixed_token_count(cand_text: str, user_tokens: list[str]) -> int:
    """Number of candidate fixed tokens with no above-threshold match in user."""
    stripped = cand_text.replace(SLOT_WILDCARD, " ")
    absent = 0
    for tok in stripped.split():
        best = 0
        for ut in user_tokens:
            r = int(fuzz.ratio(tok, ut))
            if r > best:
                best = r
                if best >= 100:
                    break
        if best < _TOKEN_PRESENCE_MIN_RATIO:
            absent += 1
    return absent


def _empty_slot_count(candidate: Candidate, captured: list[str] | None) -> int:
    if captured is None:
        return len(candidate.slot_names)
    return sum(1 for value in captured if not value.strip())


def _tokens_outside_slots(user_tokens: list[str], captured: list[str] | None) -> list[str]:
    """A slot's value must not double as a fixed word it merely resembles
    ("wäsche" for "lösche")."""
    remaining = list(user_tokens)
    for value in captured or []:
        for token in _normalise(value).split():
            if token in remaining:
                remaining.remove(token)
    return remaining


def _known_words(candidate: Candidate, captured: list[str] | None, resolver: Resolver) -> str:
    """The candidate's fixed words with each slot replaced by its captured value, when every
    list slot holds a value of its list: "schalte das pflanzlicht an" is "schalte das {geraet} an",
    not "schalte das licht an". A value that merely resolves to a list value ("musik" to the
    track "Wassermusik") doesn't count, and neither does a partly filled candidate: it would
    shift the comparison unevenly between candidates. Wildcard slots add nothing and don't stop
    the list values beside them from counting ("wecker werktags um 7" is "wecker {tag} {text}"
    more than "wecker {text}")."""
    parts = candidate.parts
    values = [_normalise(value) for value in captured or []]
    ratios = [
        _list_ratio(value, name, resolver)
        for name, value in zip(candidate.slot_names, values, strict=False)
    ]
    all_known = len(values) == len(candidate.slot_names) == len(parts) - 1 and all(
        ratio is None or ratio >= _KNOWN_VALUE_MIN_RATIO for ratio in ratios
    )
    if not all_known:
        return _collapse_spaces(" ".join(parts))
    return _collapse_spaces(
        parts[0]
        + "".join(
            f" {'' if ratio is None else value} {rest}"
            for value, ratio, rest in zip(values, ratios, parts[1:], strict=True)
        )
    )


_SENTENCE_END_RE = re.compile(r"[.?!]\s+")
_ENDS_IN_NUMBER_RE = re.compile(r"(?:^|\s)\d+(?:\.\d+)*$")
# A slot that takes text from both sides of a sentence end usually swallows
# speech that followed the command ("wie lange noch? ich will dich jetzt
# wecken." as an alarm named "wie lange noch ich will dich jetzt"). Costly,
# but not ruled out.
_SENTENCE_SPANNING_SLOT_PENALTY = 20


def split_sentences(text: str) -> list[str]:
    """``text`` cut after each ``.``, ``?`` or ``!`` that a space follows,
    except a ``.`` after a number, dotted or not: an ordinal ("am 21. Juni") or
    a date ("am 3.11.", "03.11.2026.") is not an end."""
    text = text.strip()
    sentences: list[str] = []
    start = 0
    for end in _SENTENCE_END_RE.finditer(text):
        if text[end.start()] == "." and _ENDS_IN_NUMBER_RE.search(text[start : end.start()]):
            continue
        sentences.append(text[start : end.start() + 1])
        start = end.end()
    sentences.append(text[start:])
    return [s for s in sentences if s]


def leading_parts(text: str) -> list[str]:
    """The first sentences of ``text`` without the last one, the longest first."""
    sentences = split_sentences(text)
    return [" ".join(sentences[:k]) for k in range(len(sentences) - 1, 0, -1)]


def _sentence_end_offsets(user_text: str, sentences: list[str]) -> list[int]:
    """Where each sentence but the last ends in ``user_text``."""
    offsets: list[int] = []
    pos = 0
    for sentence in sentences[:-1]:
        pos = user_text.index(sentence, pos) + len(sentence)
        offsets.append(pos)
    return offsets


def _slot_spans_sentence_end(
    user_text: str, sentences: list[str], candidate: Candidate, resolver: Resolver
) -> bool:
    ends = _sentence_end_offsets(user_text, sentences)
    spans = _slot_spans(user_text, candidate, resolver) or []
    return any(start < e < end for start, end in spans for e in ends)


def candidate_score(user_text: str, candidate: Candidate, resolver: Resolver) -> int:
    """``score`` minus the penalty for a slot spanning a sentence end."""
    s = _score(user_text, candidate.fixed_text, candidate.parts, resolver, candidate.slot_names)
    if s < resolver.match_threshold or not candidate.has_slots:
        return s
    sentences = split_sentences(user_text)
    if len(sentences) > 1 and _slot_spans_sentence_end(user_text, sentences, candidate, resolver):
        return max(0, s - _SENTENCE_SPANNING_SLOT_PENALTY)
    return s


class CandidatePool:
    """The candidates of one pool, indexed for ``find_best``: those without slots sorted by
    the length of their text, so that the ones whose length allows a match are one range."""

    def __init__(self, candidates: Iterable[Candidate]) -> None:
        self.candidates = list(candidates)
        self.slotted = [c for c in self.candidates if len(c.parts) > 1]
        self.fixed = sorted(
            (c for c in self.candidates if len(c.parts) == 1), key=lambda c: len(c.fixed_text)
        )
        self.fixed_texts = [c.fixed_text for c in self.fixed]
        self.fixed_lengths = [len(text) for text in self.fixed_texts]

    def __iter__(self) -> Iterator[Candidate]:
        return iter(self.candidates)

    def __len__(self) -> int:
        return len(self.candidates)

    def fixed_length_window(self, user_len: int, threshold: int) -> slice:
        """The slot-less candidates short or long enough to reach ``threshold``: a similarity
        of at least ``t`` needs ``(200 - t) * shorter >= t * longer``."""
        if threshold <= 0:
            return slice(None)
        shortest = -(-threshold * user_len // (200 - threshold))
        longest = (200 - threshold) * user_len // threshold
        return slice(
            bisect.bisect_left(self.fixed_lengths, shortest),
            bisect.bisect_right(self.fixed_lengths, longest),
        )


def _fixed_scores(user_norm: str, texts: list[str], threshold: int) -> dict[int, int]:
    """Index to score of the slot-less ``texts`` that reach ``threshold``."""
    scores: dict[int, int] = {}
    for scorer in (fuzz.token_sort_ratio, fuzz.ratio):
        for _, similarity, i in process.extract(
            user_norm, texts, scorer=scorer, score_cutoff=threshold, limit=None
        ):
            scores[i] = max(scores.get(i, 0), int(similarity))
    return scores


def find_best(
    user_text: str, candidates: Iterable[Candidate], resolver: Resolver
) -> tuple[Candidate, int] | None:
    """Highest-scoring candidate above ``resolver.match_threshold``, or ``None``."""
    threshold = resolver.match_threshold
    pool = candidates if isinstance(candidates, CandidatePool) else CandidatePool(candidates)
    user_norm = _normalise(user_text)
    window = pool.fixed_length_window(len(user_norm), threshold)
    fixed = pool.fixed[window]
    fixed_scores = _fixed_scores(user_norm, pool.fixed_texts[window], threshold)
    scored = [(fixed[i], s) for i, s in sorted(fixed_scores.items())]
    for c in pool.slotted:
        s = candidate_score(user_text, c, resolver)
        if s >= threshold:
            scored.append((c, s))
    if not scored:
        return None

    scored.sort(key=lambda cs: -cs[1])
    band_floor = scored[0][1] - _FIND_BEST_TIEBREAK_BAND
    contenders = [cs for cs in scored if cs[1] >= band_floor]
    if len(contenders) == 1:
        return contenders[0]

    user_tokens = user_norm.split()

    def _stats(cs: tuple[Candidate, int]) -> tuple[int, int, int, int]:
        captured = extract_slots(user_text, cs[0], resolver) if cs[0].has_slots else []
        absent = _absent_fixed_token_count(cs[0].text, _tokens_outside_slots(user_tokens, captured))
        ts = int(fuzz.token_sort_ratio(user_norm, _known_words(cs[0], captured, resolver)))
        return (
            absent,
            _empty_slot_count(cs[0], captured),
            ts,
            _dropped_word_count(cs[0], user_norm),
        )

    stats = [(cs, _stats(cs)) for cs in contenders]
    best_overlap = max(overlap for _, (_, _, overlap, _) in stats)

    def overlap_rank(overlap: int) -> int:
        """Candidates within half a tie band of the best overlap share its rank: a point
        or two says nothing, and must not outweigh the words a pattern leaves unused."""
        return (
            -best_overlap if overlap >= best_overlap - _FIND_BEST_TIEBREAK_BAND // 2 else -overlap
        )

    def _key(item: tuple[tuple[Candidate, int], tuple[int, int, int, int]]) -> tuple[int, ...]:
        (candidate, score), (absent, empty, overlap, dropped) = item
        return (
            absent,
            empty,
            overlap_rank(overlap),
            dropped,
            -overlap,
            -score,
            -len(candidate.fixed_text),
        )

    return min(stats, key=_key)[0]


def _is_word_boundary_start(sub: str, pos: int) -> bool:
    return pos == 0 or not sub[pos - 1].isalnum()


def _is_word_boundary_end(sub: str, pos: int) -> bool:
    return pos == len(sub) or not sub[pos].isalnum()


def _is_whole_word(sub: str, start: int, end: int) -> bool:
    return _is_word_boundary_start(sub, start) and _is_word_boundary_end(sub, end)


def _alignments_from(
    seg: str, text: str, start: int, min_score: float
) -> Iterator[tuple[int, int]]:
    """Successive alignments of ``seg`` in ``text``, each searched from one char past the
    previous start, until one scores below ``min_score``: after a hit inside a word (the "an"
    in "pflanzlicht an"), the real one may follow."""
    while start < len(text):
        a = fuzz.partial_ratio_alignment(seg, text[start:])
        if a is None or a.score < min_score:
            return
        yield start + a.dest_start, start + a.dest_end
        start += a.dest_start + 1


class _Window(NamedTuple):
    start: int
    end: int
    score: int


_MAX_BOUNDARY_LOOKAHEAD = 8
_MID_WORD_ALIGNMENT_PENALTY = 25


def _align_fixed_part(fixed: str, user: str, start: int) -> tuple[int, int] | None:
    """Find where ``fixed`` approximately occurs in ``user[start:]``."""
    if not fixed:
        return (start, start)
    sub = user[start:]
    if not sub:
        return None
    align = fuzz.partial_ratio_alignment(fixed, sub)
    if align is None or align.score < _MIN_ALIGNMENT_SCORE:
        return None

    def score_window(s: int, e: int) -> int:
        sc = int(fuzz.ratio(fixed, sub[s:e]))
        if not (_is_word_boundary_start(sub, s) and _is_word_boundary_end(sub, e)):
            sc -= _MID_WORD_ALIGNMENT_PENALTY
        return sc

    def boundaries(pivot: int, forward: bool) -> Iterable[int]:
        """Up to ``_MAX_BOUNDARY_LOOKAHEAD`` word boundaries in one direction."""
        out: list[int] = []
        pos = pivot
        if forward:
            while pos < len(sub) and len(out) < _MAX_BOUNDARY_LOOKAHEAD:
                nxt = sub.find(" ", pos)
                if nxt == -1:
                    out.append(len(sub))
                    break
                out.append(nxt)
                pos = nxt + 1
        else:
            while pos > 0 and len(out) < _MAX_BOUNDARY_LOOKAHEAD:
                prev = sub.rfind(" ", 0, pos)
                if prev == -1:
                    out.append(0)
                    break
                out.append(prev + 1)
                pos = prev
        return out

    def widen(a_start: int, a_end: int) -> _Window:
        best = _Window(a_start, a_end, score_window(a_start, a_end))
        for e in boundaries(a_start, forward=True):
            sc = score_window(a_start, e)
            if sc > best.score:
                best = _Window(a_start, e, sc)
        for s in boundaries(a_start, forward=False):
            sc = score_window(s, best.end)
            if sc > best.score:
                best = _Window(s, best.end, sc)
        return best

    found = widen(align.dest_start, align.dest_end)
    if not _is_whole_word(sub, found.start, found.end):
        for s, e in _alignments_from(fixed, sub, align.dest_start + 1, align.score):
            window = widen(s, e)
            if _is_whole_word(sub, window.start, window.end) and window.score >= found.score:
                found = window
                break
    return (start + found.start, start + found.end)


def extract_slots(
    user_text: str, candidate: Candidate, resolver: Resolver | None = None
) -> list[str] | None:
    """
    Pull slot values out of ``user_text`` aligned to ``candidate``.

    Character-level fuzzy alignment of each fixed part. Slot value is
    whatever lies between adjacent fixed parts (or between a fixed part
    and the end of the user text). Imperfect captures (extra leading
    chars from a misaligned boundary) get cleaned up downstream by
    ``Resolver.resolve_slot`` fuzz-matching against the slot's known
    values. Adjacent slots share the text between their fixed parts as
    ``_split_run`` divides it, by the ``resolver``'s list values.

    Returns captured segments in left-to-right slot order, or ``None`` if
    alignment fails.
    """
    spans = _slot_spans(user_text, candidate, resolver)
    if spans is None:
        return None
    return [user_text[start:end] for start, end in spans]


def _slot_spans(
    user_text: str, candidate: Candidate, resolver: Resolver | None
) -> list[tuple[int, int]] | None:
    """Where ``extract_slots`` cuts each slot value from ``user_text``."""
    if not candidate.has_slots:
        return []

    parts = candidate.parts
    if len(parts) - 1 != len(candidate.slot_names):
        return None

    user, offsets = _normalise_with_offsets(user_text)
    words = _words_as_said(user_text)
    cursor = 0
    spans: list[tuple[int, int]] = []

    for run in _slot_runs(parts):
        prefix_norm = " ".join(parts[run[0]].split())
        span = _align_fixed_part(prefix_norm, user, cursor)
        if span is None:
            return None
        end_pos = span[1]

        next_norm = " ".join(parts[run[-1] + 1].split())
        if next_norm:
            next_span = _align_fixed_part(next_norm, user, end_pos)
            slot_end = next_span[0] if next_span else len(user)
        else:
            slot_end = len(user)
        next_head = next_norm.split()[0] if next_norm else ""
        if next_head and not user[end_pos:slot_end].strip():
            slot_end = _split_compound(user, slot_end, next_head)
            value_end = slot_end
        else:
            value_end = _whole_word_end(user, slot_end, next_head)

        names: list[str | None] = [candidate.slot_names[k] for k in run]
        run_words = _words_between(user, words, end_pos, value_end)
        for start, end in _split_run(user[end_pos:value_end], run_words, names, resolver):
            spans.append(_original_span(user_text, offsets, end_pos + start, end_pos + end))
        cursor = slot_end

    return spans


_COMPOUND_MIN_HEAD = 4
_COMPOUND_MIN_MODIFIER = 3


def _split_compound(user: str, pos: int, head: str) -> int:
    """End of an otherwise empty slot at ``pos``: when the word there is a
    compound ending in the next fixed word ``head``, the slot is its modifier."""
    if len(head) < _COMPOUND_MIN_HEAD:
        return pos
    word_end = user.find(" ", pos)
    word = user[pos:] if word_end == -1 else user[pos:word_end]
    modifier_len = len(word) - len(head)
    if word.endswith(head) and modifier_len >= _COMPOUND_MIN_MODIFIER:
        return pos + modifier_len
    return pos


def build_canonical(
    candidate: Candidate,
    captured: list[str],
    resolver: Resolver | None = None,
) -> str:
    """
    Reconstruct a clean, case-preserving sentence from ``candidate`` with slot values.

    If ``resolver`` is supplied, each captured slot value is fuzz-matched
    against the slot's known values (``resolver.slot_values[list_name]``)
    and replaced with the closest known value when one scores above
    ``resolver.slot_resolution_threshold``. Otherwise (or when nothing
    scores high enough) the user's raw spoken text is preserved.
    """
    template = candidate.display_text or candidate.text
    if SLOT_WILDCARD not in template:
        return template
    parts = template.split(SLOT_WILDCARD)
    out: list[str] = [parts[0]]
    for i, raw in enumerate(captured):
        list_name = candidate.slot_names[i] if i < len(candidate.slot_names) else None
        value = resolver.resolve_slot(raw, list_name) if resolver is not None else raw
        out.append(value)
        out.append(parts[i + 1])
    return _normalise_keepcase("".join(out))


def slot_captures(pattern: str, resolver: Resolver | None = None) -> list[tuple[str, str]]:
    if resolver is not None:
        pattern = resolver.inline_rules(pattern)
    return [(m.group(1), m.group(2) or m.group(1)) for m in _SLOT_RE.finditer(pattern)]


def expand_intents(
    intents: dict[str, list[str]], resolver: Resolver, expansion_cap: int
) -> list[Candidate]:
    """Expand ``intents`` into candidates, round-robin across sentence patterns."""
    candidates: list[Candidate] = []
    for intent_name, patterns in intents.items():
        per_pattern: list[tuple[int, list[tuple[str, str, list[str]]]]] = []
        for idx, pat in enumerate(patterns):
            forms = list(expand_pattern(pat, expansion_cap, resolver=resolver))
            if forms:
                per_pattern.append((idx, forms))
        if not per_pattern:
            continue

        # Dedupe across patterns within this intent. The same text with other slots
        # is another candidate ("{text} löschen", "{days} löschen").
        seen: set[tuple[str, tuple[str, ...]]] = set()
        kept = 0
        depth = 0
        while kept < PER_INTENT_CANDIDATE_CAP:
            progress = False
            for idx, forms in per_pattern:
                if depth >= len(forms):
                    continue
                text, display_text, slot_names = forms[depth]
                progress = True
                key = (text, tuple(slot_names))
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(
                    Candidate(
                        intent=intent_name,
                        pattern_idx=idx,
                        text=text,
                        display_text=display_text,
                        slot_names=slot_names,
                    )
                )
                kept += 1
                if kept >= PER_INTENT_CANDIDATE_CAP:
                    break
            if not progress:
                break
            depth += 1

        total = sum(len(forms) for _, forms in per_pattern)
        if kept < total:
            _LOGGER.debug(
                "intent %s hit cap or duplicate ceiling: kept %d of %d expansions (cap=%d)",
                intent_name,
                kept,
                total,
                PER_INTENT_CANDIDATE_CAP,
            )
    return candidates


def best_match(
    text: str, candidates: CandidatePool, resolver: Resolver, *, slot_extraction: bool = True
) -> tuple[Candidate, list[str], int, str] | None:
    """Match ``text`` against ``candidates`` and resolve slots.

    Returns ``(candidate, captured, score, canonical)`` or ``None``. When
    the top-scoring candidate is slot-bearing but its slots fail to
    extract, falls back to the highest-scoring same-intent sibling whose
    slots do extract. With ``slot_extraction=False`` slot-bearing matches
    are skipped (passthrough).
    """
    match = find_best(text, candidates, resolver)
    if match is None:
        return None
    candidate, score_value = match

    if candidate.has_slots:
        if not slot_extraction:
            return None
        captured = extract_slots(text, candidate, resolver)
        if captured is None:
            sibling = _best_extractable_sibling(text, candidate, candidates, resolver)
            if sibling is None:
                return None
            candidate, captured, score_value = sibling
    else:
        captured = []

    canonical = build_canonical(candidate, captured, resolver=resolver)
    return (candidate, captured, score_value, canonical)


def _best_extractable_sibling(
    user_text: str,
    skip: Candidate,
    candidates: CandidatePool,
    resolver: Resolver,
) -> tuple[Candidate, list[str], int] | None:
    """Highest-scoring same-intent slot-bearing sibling whose slots extract."""
    scored = sorted(
        (
            (candidate_score(user_text, c, resolver), c)
            for c in candidates
            if c is not skip and c.intent == skip.intent and c.has_slots
        ),
        key=lambda sc: -sc[0],
    )
    for s, c in scored:
        if s < resolver.match_threshold:
            break
        captured = extract_slots(user_text, c, resolver)
        if captured is not None:
            return (c, captured, s)
    return None
