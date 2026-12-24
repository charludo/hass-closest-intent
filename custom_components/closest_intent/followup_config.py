from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, TypeVar

import voluptuous as vol

try:
    from .const import (
        CONF_ANSWER_SETS,
        CONF_ANSWERS,
        CONF_CONFIRM,
        CONF_CONFIRM_BELOW,
        CONF_CONTINUATION,
        CONF_CONTINUATIONS,
        CONF_ESCAPE_SCORE,
        CONF_FOLLOW_UP_TIMEOUT,
        CONF_WORDS,
        DEFAULT_FOLLOW_UP_TIMEOUT,
    )
except ImportError:  # pragma: no cover
    from const import (  # type: ignore
        CONF_ANSWER_SETS,
        CONF_ANSWERS,
        CONF_CONFIRM,
        CONF_CONFIRM_BELOW,
        CONF_CONTINUATION,
        CONF_CONTINUATIONS,
        CONF_ESCAPE_SCORE,
        CONF_FOLLOW_UP_TIMEOUT,
        CONF_WORDS,
        DEFAULT_FOLLOW_UP_TIMEOUT,
    )

_REOPEN_MIC = "reopen_mic"
_REASK = "reask"

_T = TypeVar("_T")


class Kind(StrEnum):
    ANSWER = "answer"
    CONFIRM = "confirm"
    CONTINUATION = "continuation"


def _normalise_language(language: str) -> str:
    return language.lower().replace("_", "-")


def _base_language(language: str) -> str:
    return _normalise_language(language).split("-")[0]


def for_language(by_language: Mapping[str, _T], language: str) -> _T | None:
    lang = _normalise_language(language)
    return by_language.get(lang, by_language.get(_base_language(lang)))


def language_matches(declared: str | None, language: str) -> bool:
    return declared is None or _base_language(declared) == _base_language(language)


@dataclass(frozen=True)
class Words:
    yes: tuple[str, ...] = ()
    no: tuple[str, ...] = ()
    cancel: tuple[str, ...] = ()


@dataclass(frozen=True)
class Answer:
    sentences: tuple[str, ...]
    command: str


@dataclass(frozen=True)
class AnswerSet:
    name: str
    answers: tuple[Answer, ...]
    intent: str | None = None
    language: str | None = None
    timeout: float | None = None


@dataclass(frozen=True)
class IntentFilter:
    include: frozenset[str] | None = None
    exclude: frozenset[str] = frozenset()

    def allows(self, intent: str | None) -> bool:
        return (self.include is None or intent in self.include) and intent not in self.exclude


@dataclass(frozen=True)
class FollowUpConfig:
    timeout: float = DEFAULT_FOLLOW_UP_TIMEOUT
    words: Mapping[str, Words] = field(default_factory=dict)
    answer_sets: Mapping[str, AnswerSet] = field(default_factory=dict)
    answers_reopen_mic: bool = True
    answers_reask: bool = True
    confirm_below: int | None = None
    confirm_phrase: Mapping[str, str] = field(default_factory=dict)
    confirm_phrases: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    confirm_intents: IntentFilter = IntentFilter()
    confirm_reopen_mic: bool = True
    lead_words: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    continuation_intents: IntentFilter = IntentFilter()
    continuation_reopen_mic: bool = False
    continuations: Mapping[str, tuple[Answer, ...]] = field(default_factory=dict)
    escape_score: int | None = None

    @property
    def enabled(self) -> bool:
        return (
            bool(self.answer_sets)
            or self.confirm_below is not None
            or any(self.lead_words.values())
        )

    @property
    def languages(self) -> frozenset[str]:
        return frozenset(
            [*self.words, *self.confirm_phrase, *self.lead_words]
            + [lang for by_language in self.confirm_phrases.values() for lang in by_language]
            + [a.language for a in self.answer_sets.values() if a.language is not None]
        )

    def reopen_mic(self, kind: Kind) -> bool:
        return {
            Kind.ANSWER: self.answers_reopen_mic,
            Kind.CONFIRM: self.confirm_reopen_mic,
            Kind.CONTINUATION: self.continuation_reopen_mic,
        }[kind]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FollowUpConfig:
        answers = data.get(CONF_ANSWERS) or {}
        confirm = data.get(CONF_CONFIRM) or {}
        continuation = data.get(CONF_CONTINUATION) or {}
        return cls(
            timeout=float(data.get(CONF_FOLLOW_UP_TIMEOUT, DEFAULT_FOLLOW_UP_TIMEOUT)),
            words={
                lang: Words(
                    yes=tuple(words.get("yes") or ()),
                    no=tuple(words.get("no") or ()),
                    cancel=tuple(words.get("cancel") or ()),
                )
                for lang, words in (data.get(CONF_WORDS) or {}).items()
            },
            answer_sets={
                name: AnswerSet(
                    name=name,
                    answers=_answers(body["answers"]),
                    intent=body.get("intent"),
                    language=body.get("language"),
                    timeout=body.get("timeout"),
                )
                for name, body in (data.get(CONF_ANSWER_SETS) or {}).items()
            },
            answers_reopen_mic=answers.get(_REOPEN_MIC, True),
            answers_reask=answers.get(_REASK, True),
            confirm_below=data.get(CONF_CONFIRM_BELOW),
            confirm_phrase=dict(confirm.get("phrase") or {}),
            confirm_phrases={
                intent: dict(phrases) for intent, phrases in (confirm.get("phrases") or {}).items()
            },
            confirm_intents=_intent_filter(confirm.get("intents")),
            confirm_reopen_mic=confirm.get(_REOPEN_MIC, True),
            lead_words={
                lang: tuple(words) for lang, words in (continuation.get("lead_words") or {}).items()
            },
            continuation_intents=_intent_filter(continuation.get("intents")),
            continuation_reopen_mic=continuation.get(_REOPEN_MIC, False),
            continuations={
                intent: _answers(raw)
                for intent, raw in (data.get(CONF_CONTINUATIONS) or {}).items()
            },
            escape_score=data.get(CONF_ESCAPE_SCORE),
        )


def _answers(raw: list[Mapping[str, Any]]) -> tuple[Answer, ...]:
    return tuple(Answer(tuple(a["sentences"]), a["command"]) for a in raw)


def _intent_filter(raw: Mapping[str, Any] | None) -> IntentFilter:
    raw = raw or {}
    include = raw.get("include")
    return IntentFilter(
        include=frozenset(include) if include is not None else None,
        exclude=frozenset(raw.get("exclude") or ()),
    )


def _words_keys(raw: Any) -> Any:
    if not isinstance(raw, dict):
        return raw
    return {
        {True: "yes", False: "no"}.get(k, k) if isinstance(k, bool) else k: v
        for k, v in raw.items()
    }


_LANGUAGE = vol.All(str, _normalise_language)
_STRINGS = vol.All([str], vol.Length(min=1))
_TIMEOUT = vol.All(vol.Coerce(float), vol.Range(min=0, min_included=False))
_PERCENT = vol.All(vol.Coerce(int), vol.Range(min=0, max=100))

_WORDS = vol.All(
    _words_keys, {vol.Optional(word, default=list): [str] for word in ("yes", "no", "cancel")}
)

_INTENTS = {
    vol.Exclusive("include", "filter"): [str],
    vol.Exclusive("exclude", "filter"): [str],
}

_ANSWER = {vol.Required("sentences"): _STRINGS, vol.Required("command"): str}
_ANSWER_LIST = vol.All([_ANSWER], vol.Length(min=1))

FOLLOW_UP_SCHEMA: dict[Any, Any] = {
    vol.Optional(CONF_FOLLOW_UP_TIMEOUT, default=DEFAULT_FOLLOW_UP_TIMEOUT): _TIMEOUT,
    vol.Optional(CONF_WORDS, default=dict): {_LANGUAGE: _WORDS},
    vol.Optional(CONF_ANSWER_SETS, default=dict): {
        str: {
            vol.Optional("intent"): str,
            vol.Optional("language"): _LANGUAGE,
            vol.Optional("timeout"): _TIMEOUT,
            vol.Required("answers"): _ANSWER_LIST,
        }
    },
    vol.Optional(CONF_ANSWERS, default=dict): {
        vol.Optional(_REOPEN_MIC, default=True): bool,
        vol.Optional(_REASK, default=True): bool,
    },
    vol.Optional(CONF_CONFIRM_BELOW): _PERCENT,
    vol.Optional(CONF_CONFIRM, default=dict): {
        vol.Optional("phrase", default=dict): {_LANGUAGE: str},
        vol.Optional("phrases", default=dict): {str: {_LANGUAGE: str}},
        vol.Optional("intents", default=dict): _INTENTS,
        vol.Optional(_REOPEN_MIC, default=True): bool,
    },
    vol.Optional(CONF_CONTINUATION, default=dict): {
        vol.Optional("lead_words", default=dict): {_LANGUAGE: [str]},
        vol.Optional("intents", default=dict): _INTENTS,
        vol.Optional(_REOPEN_MIC, default=False): bool,
    },
    vol.Optional(CONF_CONTINUATIONS, default=dict): {str: _ANSWER_LIST},
    vol.Optional(CONF_ESCAPE_SCORE): _PERCENT,
}
