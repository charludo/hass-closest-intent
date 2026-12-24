from __future__ import annotations

import sys
from pathlib import Path

import pytest
import voluptuous as vol

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "custom_components" / "closest_intent")
)

from followup_config import (  # type: ignore  # noqa: E402
    FOLLOW_UP_SCHEMA,
    FollowUpConfig,
    IntentFilter,
    Kind,
    for_language,
    language_matches,
)

_SCHEMA = vol.Schema(FOLLOW_UP_SCHEMA)


def _parse(raw: dict) -> FollowUpConfig:
    return FollowUpConfig.from_dict(_SCHEMA(raw))


def test_everything_is_off_by_default() -> None:
    config = _parse({})
    assert config == FollowUpConfig()
    assert not config.enabled
    assert config.timeout == 12.0
    assert config.reopen_mic(Kind.ANSWER)
    assert config.reopen_mic(Kind.CONFIRM)
    assert not config.reopen_mic(Kind.CONTINUATION)


def test_a_config_entry_without_follow_up_keys_is_off() -> None:
    assert FollowUpConfig.from_dict({"threshold": 70}) == FollowUpConfig()


def test_full_config_is_parsed() -> None:
    config = _parse(
        {
            "follow_up_timeout": 8,
            "words": {"DE": {"yes": ["ja"], "no": ["nein"], "cancel": ["abbrechen"]}},
            "answer_sets": {
                "timer_choice": {
                    "intent": "TimerExtend",
                    "language": "de",
                    "timeout": 40,
                    "answers": [{"sentences": ["{timer_label:label}"], "command": "x {label}"}],
                }
            },
            "answers": {"reopen_mic": False, "reask": False},
            "confirm_below": 85,
            "confirm": {
                "phrase": {"de": "Meintest du {sentence}?"},
                "phrases": {"Light": {"de": "Licht {area}?"}},
                "intents": {"exclude": ["Delete"]},
            },
            "continuation": {
                "lead_words": {"de": ["und"]},
                "intents": {"include": ["Weather"]},
                "reopen_mic": True,
            },
            "continuations": {"Weather": [{"sentences": ["{when}"], "command": "Wetter {when}"}]},
            "escape_score": 90,
        }
    )
    assert config.enabled
    assert config.timeout == 8.0
    assert config.words["de"].yes == ("ja",)
    assert config.words["de"].cancel == ("abbrechen",)
    owned = config.answer_sets["timer_choice"]
    assert (owned.intent, owned.language) == ("TimerExtend", "de")
    assert owned.answers[0].command == "x {label}"
    assert not config.answers_reopen_mic
    assert not config.answers_reask
    assert owned.timeout == 40
    assert config.confirm_below == 85
    assert config.confirm_phrases["Light"]["de"] == "Licht {area}?"
    assert not config.confirm_intents.allows("Delete")
    assert config.confirm_intents.allows("Light")
    assert config.lead_words["de"] == ("und",)
    assert config.continuation_intents.allows("Weather")
    assert not config.continuation_intents.allows("Light")
    assert config.continuation_reopen_mic
    assert config.continuations["Weather"][0].sentences == ("{when}",)
    assert config.escape_score == 90


def test_unquoted_yes_and_no_keys_are_read_as_the_words() -> None:
    config = _parse({"words": {"de": {True: ["ja"], False: ["nein"]}}})
    assert config.words["de"].yes == ("ja",)
    assert config.words["de"].no == ("nein",)


@pytest.mark.parametrize(
    "raw",
    [
        {"follow_up_timeout": 0},
        {"answer_sets": {"s": {"timeout": 0, "answers": [{"sentences": ["a"], "command": "b"}]}}},
        {"confirm_below": 101},
        {"escape_score": -1},
        {"answer_sets": {"s": {"answers": []}}},
        {"answer_sets": {"s": {"answers": [{"sentences": ["a"]}]}}},
        {"confirm": {"intents": {"include": ["A"], "exclude": ["B"]}}},
        {"words": {"de": {"maybe": ["vielleicht"]}}},
    ],
)
def test_invalid_config_is_rejected(raw: dict) -> None:
    with pytest.raises(vol.Invalid):
        _SCHEMA(raw)


def test_language_lookup_falls_back_to_the_base_language() -> None:
    by_language = {"de": 1, "en-gb": 2}
    assert for_language(by_language, "de-DE") == 1
    assert for_language(by_language, "en_GB") == 2
    assert for_language(by_language, "fr") is None
    assert language_matches(None, "fr")
    assert language_matches("de", "de-AT")
    assert not language_matches("de", "en")


def test_intent_filter() -> None:
    assert IntentFilter().allows("Any")
    only = IntentFilter(include=frozenset({"A"}))
    assert only.allows("A") and not only.allows("B")


def test_language_keys_are_normalised_like_lookups() -> None:
    config = _parse(
        {
            "words": {"pt_BR": {"yes": ["sim"]}},
            "confirm": {"phrase": {"EN_gb": "Did you mean {sentence}?"}},
            "answer_sets": {
                "s": {"language": "de_AT", "answers": [{"sentences": ["a"], "command": "b"}]}
            },
        }
    )
    assert for_language(config.words, "pt-BR") is not None
    assert for_language(config.confirm_phrase, "en_GB") is not None
    assert config.languages == {"pt-br", "en-gb", "de-at"}
