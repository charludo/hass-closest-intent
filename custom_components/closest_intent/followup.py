from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import NamedTuple

try:
    from .followup_config import (
        Answer,
        FollowUpConfig,
        Kind,
        Words,
        for_language,
        language_matches,
    )
    from .matching import (
        Candidate,
        CandidatePool,
        Resolver,
        best_match,
        expand_intents,
        slot_captures,
    )
except ImportError:  # pragma: no cover
    from followup_config import (  # type: ignore
        Answer,
        FollowUpConfig,
        Kind,
        Words,
        for_language,
        language_matches,
    )
    from matching import (  # type: ignore
        Candidate,
        CandidatePool,
        Resolver,
        best_match,
        expand_intents,
        slot_captures,
    )

PLAIN = "plain"
SENTENCE = "sentence"

_CANCEL = "cancel"
_YES = "yes"
_NO = "no"
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)(\??)\}")
_LEAD_WORD_TAIL = r"(?!\w)[\s,.:;!?-]*"
_PUNCTUATION = " \t\n,.;:!?"

Match = tuple[Candidate, list[str], int, str]


class FollowUpError(Exception):
    def __init__(self, key: str, **placeholders: str) -> None:
        super().__init__(f"{key}: {placeholders}")
        self.key = key
        self.placeholders = placeholders


class MatchParams(NamedTuple):
    threshold: int
    slot_threshold: int
    slot_extraction: bool = True


class IntentSlots(NamedTuple):
    captures: frozenset[str]
    user: tuple[tuple[tuple[str, str], ...], ...]
    builtin: tuple[tuple[tuple[str, str], ...], ...]


def intent_slots_of(
    user_intents: Mapping[str, list[str]],
    builtin_intents: Mapping[str, list[str]],
    resolver: Resolver,
) -> dict[str, IntentSlots]:
    def by_pattern(patterns: list[str]) -> tuple[tuple[tuple[str, str], ...], ...]:
        return tuple(tuple(slot_captures(pattern, resolver)) for pattern in patterns)

    slots: dict[str, IntentSlots] = {}
    for intent in {**user_intents, **builtin_intents}:
        user = by_pattern(user_intents.get(intent, []))
        builtin = by_pattern(builtin_intents.get(intent, []))
        slots[intent] = IntentSlots(
            frozenset(cap for pairs in (*user, *builtin) for _, cap in pairs), user, builtin
        )
    return slots


def placeholders(template: str) -> set[str]:
    return {name for name, optional in _PLACEHOLDER_RE.findall(template) if not optional}


def fill(template: str, values: Mapping[str, str]) -> str:
    missing = sorted(placeholders(template) - values.keys())
    if missing:
        raise FollowUpError("missing_variable", placeholder=missing[0])
    filled = _PLACEHOLDER_RE.sub(
        lambda m: values.get(m.group(1), "") if m.group(2) else values[m.group(1)], template
    )
    return " ".join(filled.split()) if "?}" in template else filled


def strip_lead_word(text: str, lead_words: tuple[str, ...]) -> str | None:
    for lead in sorted(lead_words, key=len, reverse=True):
        words = r"\s+".join(re.escape(word) for word in lead.split())
        if match := re.match(rf"\s*{words}{_LEAD_WORD_TAIL}", text, re.IGNORECASE):
            return text[match.end() :]
    return None


@dataclass(frozen=True)
class Expectation:
    kind: Kind
    intent: str | None = None
    variables: Mapping[str, str] = field(default_factory=dict)
    answer_set: str | None = None
    reprompt: str | None = None
    reasked: bool = False
    timeout: float | None = None
    canonical: str | None = None
    original: str | None = None
    language: str | None = None


@dataclass
class _Entry:
    expectation: Expectation
    deadline: float
    timeout: float


class ExpectationStore:
    def __init__(self, timeout: float) -> None:
        self.timeout = timeout
        self._entries: dict[str, _Entry] = {}

    def set(
        self, key: str, expectation: Expectation, now: float, *, replying: bool = False
    ) -> None:
        timeout = expectation.timeout or self.timeout
        self._entries[key] = _Entry(
            expectation, float("inf") if replying else now + timeout, timeout
        )

    def take(self, key: str, now: float) -> Expectation | None:
        entry = self._entries.pop(key, None)
        return entry.expectation if entry is not None and now <= entry.deadline else None

    def peek(self, key: str) -> Expectation | None:
        entry = self._entries.get(key)
        return entry.expectation if entry is not None else None

    def clear(self, key: str) -> Expectation | None:
        entry = self._entries.pop(key, None)
        return entry.expectation if entry is not None else None

    def start_reply(self, key: str) -> None:
        if (entry := self._entries.get(key)) is not None:
            entry.deadline = float("inf")

    def end_reply(self, key: str, now: float) -> None:
        if (entry := self._entries.get(key)) is not None:
            entry.deadline = now + entry.timeout

    def keys(self) -> list[str]:
        return list(self._entries)

    def deadline(self, key: str) -> float | None:
        entry = self._entries.get(key)
        return entry.deadline if entry is not None else None


@dataclass(frozen=True)
class _Compiled:
    answers: tuple[Answer, ...]
    captures: tuple[tuple[list[tuple[str, str]], ...], ...]
    pool: CandidatePool
    slot_only: tuple[Candidate, ...]
    intent: str | None = None
    timeout: float | None = None


@dataclass(frozen=True)
class FollowUpIndex:
    resolver: Resolver
    answer_sets: Mapping[str, _Compiled]
    owned: Mapping[str, tuple[str, ...]]
    intent_slots: Mapping[str, IntentSlots]
    continuations: Mapping[str, _Compiled]
    words: CandidatePool | None
    confirm_phrase: str | None
    confirm_phrases: Mapping[str, str]
    lead_words: tuple[str, ...]
    errors: tuple[str, ...]

    def resolve_answer_set(self, intent: str, set_type: str) -> str:
        if set_type == PLAIN:
            owned = self.owned.get(intent, ())
            if len(owned) != 1:
                raise FollowUpError("ambiguous_answer_set", intent=intent, count=str(len(owned)))
            return owned[0]
        compiled = self.answer_sets.get(set_type)
        if compiled is None or compiled.intent not in (None, intent):
            raise FollowUpError("unknown_answer_set", name=set_type)
        return set_type


def build_index(
    config: FollowUpConfig,
    resolver: Resolver,
    language: str,
    expansion_cap: int,
    intent_slots: Mapping[str, IntentSlots],
) -> FollowUpIndex:
    errors: list[str] = []
    words = for_language(config.words, language) or Words()
    cancel = [*words.cancel, *words.no]

    def compile_set(
        label: str, answers: tuple[Answer, ...], cancel: list[str], intent: str | None
    ) -> _Compiled | None:
        try:
            return _compile(answers, cancel, resolver, expansion_cap, intent, intent_slots)
        except _InvalidConfig as error:
            errors.append(f"{label}: {error}")
            return None

    answer_sets: dict[str, _Compiled] = {}
    owned: dict[str, list[str]] = {}
    for answer_set in config.answer_sets.values():
        if language_matches(answer_set.language, language) and (
            compiled := compile_set(
                f"answer set {answer_set.name}", answer_set.answers, cancel, answer_set.intent
            )
        ):
            answer_sets[answer_set.name] = replace(compiled, timeout=answer_set.timeout)
            if answer_set.intent is not None:
                owned.setdefault(answer_set.intent, []).append(answer_set.name)

    continuations = {
        intent: compiled
        for intent, answers in config.continuations.items()
        if (compiled := compile_set(f"continuations of {intent}", answers, [], intent))
    }

    confirm_phrase = for_language(config.confirm_phrase, language)
    if confirm_phrase is not None and not placeholders(confirm_phrase) <= {SENTENCE}:
        errors.append(f"confirm.phrase: only {{{SENTENCE}}} can be used")
        confirm_phrase = None
    confirm_phrases: dict[str, str] = {}
    for intent, by_language in config.confirm_phrases.items():
        if (phrase := for_language(by_language, language)) is None:
            continue
        known = intent_slots.get(intent)
        if known is None:
            errors.append(f"confirm.phrases: unknown intent {intent}")
        elif not placeholders(phrase) <= known.captures | {SENTENCE}:
            errors.append(f"confirm.phrases.{intent}: uses a slot the intent does not have")
        else:
            confirm_phrases[intent] = phrase

    return FollowUpIndex(
        resolver=resolver,
        answer_sets=answer_sets,
        owned={intent: tuple(names) for intent, names in owned.items()},
        intent_slots=intent_slots,
        continuations=continuations,
        words=_words_pool(words, resolver, expansion_cap),
        confirm_phrase=confirm_phrase if words.yes else None,
        confirm_phrases=confirm_phrases,
        lead_words=tuple(for_language(config.lead_words, language) or ()),
        errors=tuple(errors),
    )


class _InvalidConfig(ValueError):
    pass


def _compile(
    answers: tuple[Answer, ...],
    cancel: list[str],
    resolver: Resolver,
    expansion_cap: int,
    intent: str | None,
    intent_slots: Mapping[str, IntentSlots],
) -> _Compiled:
    provided: frozenset[str] | None = None
    if intent is not None:
        if intent not in intent_slots:
            raise _InvalidConfig(f"unknown intent {intent}")
        provided = intent_slots[intent].captures
    captures = tuple(
        tuple(slot_captures(sentence, resolver) for sentence in answer.sentences)
        for answer in answers
    )
    if provided is not None:
        for answer, per_sentence in zip(answers, captures, strict=True):
            for pairs in per_sentence:
                missing = placeholders(answer.command) - {cap for _, cap in pairs} - provided
                if missing:
                    raise _InvalidConfig(
                        f"{answer.command!r} needs {sorted(missing)[0]}, which nothing provides"
                    )
    candidates = expand_intents(
        {str(i): list(answer.sentences) for i, answer in enumerate(answers)}
        | ({_CANCEL: cancel} if cancel else {}),
        resolver,
        expansion_cap,
    )
    slot_only = tuple(c for c in candidates if not c.fixed_text)
    if any(len(c.slot_names) != 1 for c in slot_only):
        raise _InvalidConfig("a sentence without a fixed word can only be a single slot")
    pool = CandidatePool(c for c in candidates if c.fixed_text)
    return _Compiled(answers, captures, pool, slot_only, intent)


def _words_pool(words: Words, resolver: Resolver, expansion_cap: int) -> CandidatePool | None:
    patterns = {_YES: list(words.yes), _NO: list(words.no), _CANCEL: list(words.cancel)}
    candidates = expand_intents(patterns, resolver, expansion_cap)
    return CandidatePool(candidates) if candidates else None


def _best(text: str, pool: CandidatePool, resolver: Resolver, params: MatchParams) -> Match | None:
    resolver.match_threshold = params.threshold
    resolver.slot_resolution_threshold = params.slot_threshold
    return best_match(text, pool, resolver, slot_extraction=params.slot_extraction)


def _best_allowed(
    text: str, compiled: _Compiled, resolver: Resolver, params: MatchParams
) -> Match | None:
    best = _best(text, compiled.pool, resolver, params)
    value = text.strip(_PUNCTUATION)
    for candidate in compiled.slot_only if params.slot_extraction else ():
        ratio = resolver.best_value_ratio(candidate.slot_names[0], value)
        slot_score = params.threshold if ratio is None else ratio
        if value and slot_score >= params.threshold and (best is None or slot_score > best[2]):
            best = (candidate, [value], slot_score, value)
    return best


def _captured_values(
    compiled: _Compiled, match: Match, resolver: Resolver
) -> tuple[Answer, dict[str, str]]:
    candidate, captured, _, _ = match
    index = int(candidate.intent)
    pairs = compiled.captures[index][candidate.pattern_idx]
    return compiled.answers[index], _by_capture(pairs, candidate, captured, resolver)


def _by_capture(
    pairs: tuple[tuple[str, str], ...] | list[tuple[str, str]],
    candidate: Candidate,
    captured: list[str],
    resolver: Resolver,
) -> dict[str, str]:
    values: dict[str, str] = {}
    position = 0
    for list_name, raw in zip(candidate.slot_names, captured, strict=True):
        while pairs[position][0] != list_name:
            position += 1
        name = pairs[position][1]
        values[name] = resolver.resolve_slot(raw.strip(), list_name)
        position += 1
    return values


class Action(StrEnum):
    RUN = "run"
    FORWARD = "forward"
    NORMAL = "normal"
    SPEAK = "speak"
    END = "end"


@dataclass(frozen=True)
class Turn:
    action: Action
    outcome: str
    text: str = ""
    require_match: bool = False
    keep: Expectation | None = None
    score: int | None = None


def plan_follow_up(
    expectation: Expectation,
    text: str,
    index: FollowUpIndex,
    config: FollowUpConfig,
    params: MatchParams,
    full_match: Callable[[str], int | None],
) -> Turn:
    if config.escape_score is not None and expectation.kind is not Kind.CONTINUATION:
        score = full_match(text)
        if score is not None and score >= config.escape_score:
            return Turn(Action.NORMAL, "escape", score=score)
    if expectation.kind is Kind.ANSWER:
        return _plan_answer(expectation, text, index, config, params)
    if expectation.kind is Kind.CONFIRM:
        return _plan_confirm(expectation, text, index, params)
    return _plan_continuation(expectation, text, index, config, params, full_match)


def _plan_answer(
    expectation: Expectation,
    text: str,
    index: FollowUpIndex,
    config: FollowUpConfig,
    params: MatchParams,
) -> Turn:
    compiled = index.answer_sets.get(expectation.answer_set or "")
    if compiled is None:
        return Turn(Action.END, "unknown_set")
    match = _best_allowed(text, compiled, index.resolver, params)
    if match is None:
        if config.answers_reask and expectation.reprompt and not expectation.reasked:
            return Turn(
                Action.SPEAK,
                "reask",
                text=expectation.reprompt,
                keep=replace(expectation, reasked=True),
            )
        return Turn(Action.END, "miss")
    if match[0].intent == _CANCEL:
        return Turn(Action.END, "cancel", score=match[2])
    answer, values = _captured_values(compiled, match, index.resolver)
    command = fill(answer.command, {**expectation.variables, **values})
    return Turn(Action.RUN, "answer", text=command, score=match[2])


def _plan_confirm(
    expectation: Expectation, text: str, index: FollowUpIndex, params: MatchParams
) -> Turn:
    match = _best(text, index.words, index.resolver, params) if index.words else None
    if match is None:
        return Turn(Action.END, "miss")
    if match[0].intent == _YES and expectation.canonical:
        return Turn(Action.FORWARD, _YES, text=expectation.canonical, score=match[2])
    return Turn(Action.END, match[0].intent, score=match[2])


def _plan_continuation(
    expectation: Expectation,
    text: str,
    index: FollowUpIndex,
    config: FollowUpConfig,
    params: MatchParams,
    full_match: Callable[[str], int | None],
) -> Turn:
    rest = strip_lead_word(text, index.lead_words)
    if rest is None:
        if config.reopen_mic(Kind.CONTINUATION):
            return Turn(Action.END, "no_lead_word")
        return Turn(Action.NORMAL, "no_lead_word")
    if not rest.strip():
        return Turn(Action.END, "miss")
    compiled = index.continuations.get(expectation.intent or "")
    match = _best_allowed(rest, compiled, index.resolver, params) if compiled else None
    if compiled is None or match is None:
        return Turn(Action.RUN, "continuation", text=rest, require_match=True)
    full = full_match(rest)
    if full is not None and full > match[2]:
        return Turn(Action.RUN, "switch", text=rest, require_match=True)
    answer, values = _captured_values(compiled, match, index.resolver)
    command = fill(answer.command, {**expectation.variables, **values})
    return Turn(Action.RUN, "continuation", text=command, score=match[2])


def expectation_after_reply(
    config: FollowUpConfig,
    index: FollowUpIndex,
    intent: str | None,
    slots: Mapping[str, str],
    reprompt: tuple[str, str] | None,
) -> Expectation | None:
    if reprompt is not None and intent is not None:
        set_type, text = reprompt
        name = index.resolve_answer_set(intent, set_type)
        return Expectation(
            Kind.ANSWER,
            intent,
            variables=slots,
            answer_set=name,
            reprompt=text or None,
            timeout=index.answer_sets[name].timeout,
        )
    if index.lead_words and config.continuation_intents.allows(intent):
        return Expectation(Kind.CONTINUATION, intent, variables=slots)
    return None


def expectation_for_call(
    index: FollowUpIndex,
    name: str,
    variables: Mapping[str, str],
    reprompt: str | None,
    language: str | None,
) -> Expectation:
    compiled = index.answer_sets.get(name)
    if compiled is None:
        raise FollowUpError("unknown_answer_set", name=name)
    for answer, per_sentence in zip(compiled.answers, compiled.captures, strict=True):
        for pairs in per_sentence:
            own = {cap for _, cap in pairs}
            missing = sorted(placeholders(answer.command) - own - variables.keys())
            if missing:
                raise FollowUpError("missing_variable", placeholder=missing[0])
    return Expectation(
        Kind.ANSWER,
        variables=variables,
        answer_set=name,
        reprompt=reprompt,
        language=language,
        timeout=index.answer_sets[name].timeout,
    )


def confirm_prompt(
    config: FollowUpConfig,
    index: FollowUpIndex,
    candidate: Candidate,
    from_user: bool,
    captured: list[str],
    score: int,
    canonical: str,
    text: str,
) -> tuple[str, Expectation] | None:
    if (
        config.confirm_below is None
        or score >= config.confirm_below
        or index.confirm_phrase is None
        or not config.confirm_intents.allows(candidate.intent)
    ):
        return None
    slots: dict[str, str] = {}
    if (known := index.intent_slots.get(candidate.intent)) is not None:
        pairs = (known.user if from_user else known.builtin)[candidate.pattern_idx]
        slots = _by_capture(pairs, candidate, captured, index.resolver)
    values = {**slots, SENTENCE: canonical}
    try:
        question = fill(index.confirm_phrases.get(candidate.intent, index.confirm_phrase), values)
    except FollowUpError:
        question = fill(index.confirm_phrase, values)
    return question, Expectation(Kind.CONFIRM, candidate.intent, canonical=canonical, original=text)
