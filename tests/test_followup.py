from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "custom_components" / "closest_intent")
)

from followup import (  # type: ignore  # noqa: E402
    Action,
    Expectation,
    ExpectationStore,
    FollowUpError,
    MatchParams,
    build_index,
    confirm_prompt,
    expectation_after_reply,
    expectation_for_call,
    fill,
    intent_slots_of,
    placeholders,
    plan_follow_up,
    strip_lead_word,
)
from followup_config import (  # type: ignore  # noqa: E402
    Answer,
    AnswerSet,
    FollowUpConfig,
    IntentFilter,
    Kind,
    Words,
)
from matching import Candidate, Resolver  # type: ignore  # noqa: E402

PARAMS = MatchParams(threshold=70, slot_threshold=70)
INTENTS = {
    "TimerExtend": ["Verlängere den {timer_label:label} Timer um {text}"],
    "Weather": ["Wie ist das Wetter {when}"],
    "Light": ["Licht an in {area}"],
}


def _resolver() -> Resolver:
    return Resolver(
        slot_values={
            "timer_label": ["Nudel", "Tee"],
            "when": ["heute", "morgen"],
            "area": ["Küche", "Bad"],
        }
    )


def _config(**overrides) -> FollowUpConfig:
    base = {
        "words": {
            "de": Words(yes=("ja", "gerne"), no=("nein",), cancel=("abbrechen", "vergiss es"))
        },
        "answer_sets": {
            "timer_choice": AnswerSet(
                "timer_choice",
                (
                    Answer(
                        ("[den|die] {timer_label:label} [Timer]",),
                        "Verlängere den {label} Timer um {text}",
                    ),
                ),
                intent="TimerExtend",
            ),
            "remind_again": AnswerSet(
                "remind_again",
                (
                    Answer(("ja",), "Erinnere mich in 10 Minuten nochmal an {label}"),
                    Answer(("in {text}",), "Erinnere mich in {text} nochmal an {label}"),
                ),
            ),
        },
        "confirm_below": 90,
        "confirm_phrase": {"de": "Meintest du {sentence}?"},
        "lead_words": {"de": ("und", "und dann")},
        "continuations": {
            "Weather": (Answer(("{when}",), "Wie ist das Wetter {when}"),),
        },
        "continuation_intents": IntentFilter(include=frozenset({"Weather", "Light"})),
    }
    return FollowUpConfig(**(base | overrides))


def _index(config: FollowUpConfig | None = None, language: str = "de"):
    resolver = _resolver()
    return build_index(
        config or _config(), resolver, language, 16, intent_slots_of(INTENTS, {}, resolver)
    )


def _plan(expectation, text, *, config=None, full_match=lambda _: None):
    config = config or _config()
    return plan_follow_up(expectation, text, _index(config), config, PARAMS, full_match)


def _asked(**overrides) -> Expectation:
    base = {
        "kind": Kind.ANSWER,
        "intent": "TimerExtend",
        "variables": {"text": "5 Minuten"},
        "answer_set": "timer_choice",
        "reprompt": "Welchen Timer?",
    }
    return Expectation(**(base | overrides))


def test_an_expectation_is_used_up_by_the_next_turn() -> None:
    store = ExpectationStore(timeout=12)
    store.set("sat", _asked(), now=100)
    assert store.take("sat", now=105) == _asked()
    assert store.take("sat", now=106) is None


def test_an_expectation_with_its_own_timeout_outlives_the_stores() -> None:
    store = ExpectationStore(timeout=12)
    store.set("sat", _asked(timeout=30), now=100)
    assert store.deadline("sat") == 130
    store.set("sat", _asked(timeout=30), now=100, replying=True)
    store.end_reply("sat", now=110)
    assert store.deadline("sat") == 140


def test_the_answer_set_timeout_reaches_the_expectation() -> None:
    answers = (Answer(("{timer_label:label}",), "x {label}"),)
    config = _config(answer_sets={"s": AnswerSet("s", answers, intent="TimerExtend", timeout=30)})
    index = _index(config)
    asked = expectation_after_reply(config, index, "TimerExtend", {}, ("plain", "?"))
    assert asked.timeout == 30
    assert expectation_for_call(index, "s", {}, None, "de").timeout == 30


def test_an_expectation_expires_after_the_timeout() -> None:
    store = ExpectationStore(timeout=12)
    store.set("sat", _asked(), now=100)
    assert store.take("sat", now=112.5) is None
    assert store.deadline("sat") is None


def test_expectations_are_per_key_and_the_newest_replaces() -> None:
    store = ExpectationStore(timeout=12)
    store.set("a", _asked(), now=0)
    store.set("b", _asked(answer_set="other"), now=0)
    store.set("a", _asked(answer_set="newer"), now=1)
    assert store.take("a", now=2).answer_set == "newer"
    assert store.take("b", now=2).answer_set == "other"


def test_the_deadline_waits_for_the_end_of_the_reply() -> None:
    store = ExpectationStore(timeout=12)
    store.set("sat", _asked(), now=100, replying=True)
    assert store.deadline("sat") == float("inf")
    store.end_reply("sat", now=130)
    assert store.deadline("sat") == 142
    store.start_reply("sat")
    assert store.deadline("sat") == float("inf")


def test_clear_drops_the_expectation() -> None:
    store = ExpectationStore(timeout=12)
    store.set("sat", _asked(), now=0)
    assert store.clear("sat") == _asked()
    assert store.clear("sat") is None
    assert store.take("sat", now=1) is None


def test_fill_requires_every_placeholder() -> None:
    assert fill("a {x} b {y}", {"x": "1", "y": "2"}) == "a 1 b 2"
    with pytest.raises(FollowUpError) as error:
        fill("a {x} {z}", {"x": "1"})
    assert error.value.key == "missing_variable"
    assert error.value.placeholders == {"placeholder": "z"}


def test_optional_placeholder_fills_empty_and_collapses_whitespace() -> None:
    assert fill("Wetter {wann?} bitte", {"wann": "morgen"}) == "Wetter morgen bitte"
    assert fill("Wetter {wann?} bitte", {}) == "Wetter bitte"
    assert fill("Wie windig {wann?}", {}) == "Wie windig"
    assert fill("a  {x} b", {"x": "1"}) == "a  1 b"
    with pytest.raises(FollowUpError):
        fill("{x?} {y}", {})
    assert placeholders("{x?} {y}") == {"y"}


def test_lead_word_is_stripped_with_its_punctuation() -> None:
    lead = ("und", "und dann")
    assert strip_lead_word("Und morgen?", lead) == "morgen?"
    assert strip_lead_word("und, dann das Licht", lead) == "dann das Licht"
    assert strip_lead_word("und dann das Licht", lead) == "das Licht"
    assert strip_lead_word("undeutlich", lead) is None
    assert strip_lead_word("morgen", lead) is None


def test_answer_fills_the_command_with_its_own_slots_and_the_asking_ones() -> None:
    turn = _plan(_asked(), "den nudl timer")
    assert turn.action is Action.RUN
    assert turn.text == "Verlängere den Nudel Timer um 5 Minuten"
    assert turn.outcome == "answer"


def test_answer_slots_win_over_the_asking_slots() -> None:
    expectation = _asked(variables={"label": "Tee", "text": "5 Minuten"})
    assert _plan(expectation, "nudel").text == "Verlängere den Nudel Timer um 5 Minuten"


def test_an_answer_is_only_matched_against_its_own_set() -> None:
    turn = _plan(_asked(), "wie ist das Wetter morgen", config=_config(escape_score=None))
    assert turn.action is Action.SPEAK


def test_cancel_word_ends_an_answer() -> None:
    turn = _plan(_asked(), "abbrechen")
    assert (turn.action, turn.outcome) == (Action.END, "cancel")


def test_a_no_word_ends_an_answer() -> None:
    turn = _plan(_asked(), "nein")
    assert (turn.action, turn.outcome) == (Action.END, "cancel")


def test_a_miss_reasks_once_then_ends() -> None:
    first = _plan(_asked(), "blablabla xyz")
    assert (first.action, first.text) == (Action.SPEAK, "Welchen Timer?")
    assert first.keep.reasked
    second = _plan(first.keep, "blablabla xyz")
    assert (second.action, second.outcome) == (Action.END, "miss")


def test_a_miss_ends_at_once_when_reasking_is_off() -> None:
    turn = _plan(_asked(), "blablabla xyz", config=_config(answers_reask=False))
    assert (turn.action, turn.outcome) == (Action.END, "miss")


def test_a_miss_without_reprompt_text_ends() -> None:
    assert _plan(_asked(reprompt=None), "blablabla xyz").action is Action.END


def test_a_set_of_another_language_ends_the_turn() -> None:
    config = _config(
        answer_sets={
            "timer_choice": AnswerSet(
                "timer_choice", (Answer(("{timer_label}",), "x"),), language="en"
            )
        }
    )
    assert _plan(_asked(), "nudel", config=config).outcome == "unknown_set"


def test_an_answer_missing_a_variable_raises() -> None:
    expectation = Expectation(Kind.ANSWER, answer_set="remind_again")
    with pytest.raises(FollowUpError, match="missing_variable"):
        _plan(expectation, "ja")


def test_standalone_set_uses_the_variables_of_the_call() -> None:
    expectation = Expectation(
        Kind.ANSWER, variables={"label": "Zahnarzt"}, answer_set="remind_again"
    )
    assert _plan(expectation, "in 20 Minuten").text == (
        "Erinnere mich in 20 Minuten nochmal an Zahnarzt"
    )
    assert _plan(expectation, "ja").text == "Erinnere mich in 10 Minuten nochmal an Zahnarzt"


def test_escape_runs_a_whole_command_normally() -> None:
    config = _config(escape_score=90)
    assert _plan(_asked(), "Licht an in Küche", config=config, full_match=lambda _: 95).action is (
        Action.NORMAL
    )
    below = _plan(_asked(), "nudel", config=config, full_match=lambda _: 80)
    assert below.action is Action.RUN


def test_a_bare_slot_answer_needs_slot_extraction() -> None:
    expectation = Expectation(Kind.CONTINUATION, "Weather")
    config = _config()
    index = _index(config)
    on = plan_follow_up(expectation, "und morgen", index, config, PARAMS, lambda _: None)
    off = plan_follow_up(
        expectation, "und morgen", index, config, MatchParams(70, 70, False), lambda _: None
    )
    assert (on.text, off.text) == ("Wie ist das Wetter morgen", "morgen")


def test_escape_is_off_by_default() -> None:
    def never(_: str) -> int:
        raise AssertionError("the full pool must not be consulted")

    assert _plan(_asked(), "nudel", full_match=never).action is Action.RUN


def test_confirm_yes_forwards_the_canonical_sentence() -> None:
    expectation = Expectation(Kind.CONFIRM, "Light", canonical="Licht an in Küche")
    turn = _plan(expectation, "jaa")
    assert (turn.action, turn.text) == (Action.FORWARD, "Licht an in Küche")


@pytest.mark.parametrize(
    ("text", "outcome"), [("nein", "no"), ("vergiss es", "cancel"), ("xyzzy plugh", "miss")]
)
def test_confirm_other_answers_end(text: str, outcome: str) -> None:
    expectation = Expectation(Kind.CONFIRM, "Light", canonical="Licht an in Küche")
    turn = _plan(expectation, text)
    assert (turn.action, turn.outcome) == (Action.END, outcome)


def test_continuation_without_lead_word_is_a_normal_turn() -> None:
    turn = _plan(Expectation(Kind.CONTINUATION, "Weather"), "Licht an in Küche")
    assert (turn.action, turn.outcome) == (Action.NORMAL, "no_lead_word")


def test_continuation_without_lead_word_ends_when_the_mic_was_reopened() -> None:
    config = _config(continuation_reopen_mic=True)
    turn = _plan(Expectation(Kind.CONTINUATION, "Weather"), "Licht an in Küche", config=config)
    assert (turn.action, turn.outcome) == (Action.END, "no_lead_word")


def test_continuation_short_form_uses_the_declared_continuations() -> None:
    turn = _plan(Expectation(Kind.CONTINUATION, "Weather"), "und morgen?")
    assert turn.action is Action.RUN
    assert turn.text == "Wie ist das Wetter morgen"
    assert not turn.require_match


def test_continuation_falls_back_to_the_full_pool() -> None:
    turn = _plan(Expectation(Kind.CONTINUATION, "Light"), "und Licht an im Bad")
    assert (turn.action, turn.text, turn.require_match) == (Action.RUN, "Licht an im Bad", True)


def test_continuation_fills_an_optional_placeholder_from_the_asking_turn_or_empty() -> None:
    config = _config(
        continuations={"Weather": (Answer(("wie windig",), "Wie windig ist es {when?}"),)}
    )
    index = _index(config)
    assert not index.errors
    for variables, text in (
        ({"when": "morgen"}, "Wie windig ist es morgen"),
        ({}, "Wie windig ist es"),
    ):
        expectation = Expectation(Kind.CONTINUATION, "Weather", variables=variables)
        assert _plan(expectation, "und wie windig", config=config).text == text


def test_a_bare_lead_word_ends() -> None:
    assert _plan(Expectation(Kind.CONTINUATION, "Weather"), "und").action is Action.END


def test_continuation_ignores_escape() -> None:
    config = _config(escape_score=50)
    turn = _plan(
        Expectation(Kind.CONTINUATION, "Weather"),
        "und morgen",
        config=config,
        full_match=lambda _: 60,
    )
    assert (turn.outcome, turn.text) == ("continuation", "Wie ist das Wetter morgen")


def test_continuation_gives_way_to_a_better_matching_sentence() -> None:
    config = _config(continuations={"Weather": (Answer(("{text}",), "Wetter {text}"),)})
    expectation = Expectation(Kind.CONTINUATION, "Weather")
    turn = _plan(expectation, "und Licht an im Bad", config=config, full_match=lambda _: 100)
    assert (turn.action, turn.outcome, turn.text) == (Action.RUN, "switch", "Licht an im Bad")
    assert turn.require_match
    turn = _plan(expectation, "und morgen", config=config, full_match=lambda _: 70)
    assert (turn.outcome, turn.text) == ("continuation", "Wetter morgen")


def test_reply_with_reprompt_expects_its_answer_set() -> None:
    config, index = _config(), _index()
    expectation = expectation_after_reply(
        config, index, "TimerExtend", {"text": "5 Minuten"}, ("plain", "Welchen Timer?")
    )
    assert expectation == _asked()
    named = expectation_after_reply(config, index, "Other", {}, ("remind_again", "Nochmal?"))
    assert named.answer_set == "remind_again"


@pytest.mark.parametrize(
    ("intent", "set_type", "key"),
    [
        ("Weather", "plain", "ambiguous_answer_set"),
        ("Weather", "nope", "unknown_answer_set"),
        ("Weather", "timer_choice", "unknown_answer_set"),
    ],
)
def test_reply_with_unusable_reprompt_raises(intent: str, set_type: str, key: str) -> None:
    with pytest.raises(FollowUpError) as error:
        expectation_after_reply(_config(), _index(), intent, {}, (set_type, "?"))
    assert error.value.key == key


def test_plain_is_ambiguous_when_an_intent_owns_two_sets() -> None:
    sets = {name: AnswerSet(name, (Answer(("ja",), "x"),), intent="Weather") for name in ("a", "b")}
    with pytest.raises(FollowUpError, match="ambiguous_answer_set"):
        expectation_after_reply(
            _config(answer_sets=sets),
            _index(_config(answer_sets=sets)),
            "Weather",
            {},
            ("plain", "?"),
        )


def test_reply_without_reprompt_expects_a_continuation_for_allowed_intents() -> None:
    config, index = _config(), _index()
    assert expectation_after_reply(config, index, "Weather", {"when": "heute"}, None) == (
        Expectation(Kind.CONTINUATION, "Weather", variables={"when": "heute"})
    )
    assert expectation_after_reply(config, index, "TimerExtend", {}, None) is None


def test_a_reply_no_intent_made_can_still_expect_a_continuation() -> None:
    config, index = _config(continuation_intents=IntentFilter()), _index()
    assert expectation_after_reply(config, index, None, {}, None) == Expectation(Kind.CONTINUATION)
    assert expectation_after_reply(config, index, None, {}, ("plain", "?")) == Expectation(
        Kind.CONTINUATION
    )
    assert expectation_after_reply(_config(), index, None, {}, None) is None


def test_no_continuation_without_lead_words() -> None:
    config = _config(lead_words={})
    assert expectation_after_reply(config, _index(config), "Weather", {}, None) is None


def test_expect_call_checks_the_set_and_its_variables() -> None:
    index = _index()
    expectation = expectation_for_call(
        index, "remind_again", {"label": "Zahnarzt"}, "Nochmal?", "de"
    )
    assert (expectation.answer_set, expectation.language) == ("remind_again", "de")
    assert expectation_for_call(index, "remind_again", {"label": "x"}, None, None).language is None
    assert expectation.reprompt == "Nochmal?"
    with pytest.raises(FollowUpError, match="unknown_answer_set"):
        expectation_for_call(index, "nope", {}, None, "de")
    with pytest.raises(FollowUpError, match="missing_variable"):
        expectation_for_call(index, "remind_again", {}, None, "de")


def test_expect_call_only_accepts_sets_that_survived_loading() -> None:
    config = _config(answer_sets={"s": AnswerSet("s", (Answer(("ja",), "x"),), intent="Nope")})
    with pytest.raises(FollowUpError, match="unknown_answer_set"):
        expectation_for_call(_index(config), "s", {}, None, "de")


def test_expect_call_sees_slots_inside_expansion_rules() -> None:
    answers = (Answer(("<wann>",), "Wie ist das Wetter {when}"),)
    config = _config(answer_sets={"s": AnswerSet("s", answers)})
    resolver = _resolver()
    resolver.expansion_rules["wann"] = ["{when}"]
    index = build_index(config, resolver, "de", 16, intent_slots_of(INTENTS, {}, resolver))
    assert expectation_for_call(index, "s", {}, None, "de").answer_set == "s"


def test_confirm_phrase_of_an_intent_falls_back_when_it_cannot_be_filled() -> None:
    config = _config(confirm_phrases={"Light": {"de": "Meintest du {sentence} in {area}?"}})
    index = _index(config)
    assert "Light" in index.confirm_phrases
    candidate = Candidate("Light", 0, "licht an", slot_names=[])
    asked = confirm_prompt(config, index, candidate, True, [], 80, "Licht an", "licht")
    assert asked is not None
    assert asked[0] == "Meintest du Licht an?"


def test_confirm_prompt_only_in_the_band() -> None:
    config, index = _config(), _index()
    candidate = Candidate("Light", 0, "licht an in x", slot_names=["area"])
    asked = confirm_prompt(
        config, index, candidate, True, ["kuche"], 80, "Licht an in Küche", "licht an kuche"
    )
    assert asked is not None
    question, expectation = asked
    assert question == "Meintest du Licht an in Küche?"
    assert expectation == Expectation(
        Kind.CONFIRM, "Light", canonical="Licht an in Küche", original="licht an kuche"
    )
    assert confirm_prompt(config, index, candidate, True, ["kuche"], 90, "x", "x") is None


def test_confirm_prompt_respects_the_intent_filter_and_per_intent_phrases() -> None:
    candidate = Candidate("Light", 0, "licht an in x", slot_names=["area"])
    excluded = _config(confirm_intents=IntentFilter(exclude=frozenset({"Light"})))
    assert (
        confirm_prompt(excluded, _index(excluded), candidate, True, ["kuche"], 80, "x", "x") is None
    )
    custom = _config(confirm_phrases={"Light": {"de": "Licht in {area}?"}})
    question, _ = confirm_prompt(custom, _index(custom), candidate, True, ["kuche"], 80, "x", "x")
    assert question == "Licht in Küche?"


def test_confirm_phrase_of_an_intent_uses_the_capture_names() -> None:
    config = _config(confirm_phrases={"TimerExtend": {"de": "Den {label} Timer um {text}?"}})
    index = _index(config)
    assert not index.errors
    candidate = Candidate("TimerExtend", 0, "x", slot_names=["timer_label", "text"])
    question, _ = confirm_prompt(
        config, index, candidate, True, ["nudl", "5 Minuten"], 80, "Verlängere den Nudel Timer", "x"
    )
    assert question == "Den Nudel Timer um 5 Minuten?"
    uses_the_list = _config(confirm_phrases={"TimerExtend": {"de": "Den {timer_label} Timer?"}})
    assert _index(uses_the_list).errors


def test_confirm_phrase_reads_the_captures_of_the_candidates_own_source() -> None:
    config = _config(confirm_phrases={"Light": {"de": "Licht in {raum}?"}})
    resolver = _resolver()
    user = {"Light": ["Mach Licht in {area:raum}"]}
    slots = intent_slots_of(user, INTENTS, resolver)
    index = build_index(config, resolver, "de", 16, slots)
    assert not index.errors
    candidate = Candidate("Light", 0, "licht", slot_names=["area"])
    question, _ = confirm_prompt(config, index, candidate, True, ["kuche"], 80, "x", "x")
    assert question == "Licht in Küche?"
    question, _ = confirm_prompt(config, index, candidate, False, ["kuche"], 80, "Licht an", "x")
    assert question == "Meintest du Licht an?"


def test_confirm_is_off_without_phrase_or_yes_words() -> None:
    candidate = Candidate("Light", 0, "licht an", slot_names=[])
    for config in (_config(confirm_phrase={}), _config(words={})):
        assert confirm_prompt(config, _index(config), candidate, True, [], 80, "x", "x") is None
    assert (
        confirm_prompt(_config(confirm_below=None), _index(), candidate, True, [], 80, "x", "x")
        is None
    )


def test_another_language_gets_its_own_words() -> None:
    index = _index(language="en")
    assert index.words is None
    assert index.confirm_phrase is None
    assert index.lead_words == ()


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            _config(
                answer_sets={
                    "s": AnswerSet("s", (Answer(("a",), "x"),), intent="Nope"),
                }
            ),
            "answer set s: unknown intent Nope",
        ),
        (
            _config(
                answer_sets={
                    "s": AnswerSet(
                        "s",
                        (Answer(("{timer_label:label}",), "{label} {nothing}"),),
                        intent="TimerExtend",
                    ),
                }
            ),
            "'{label} {nothing}' needs nothing",
        ),
        (
            _config(continuations={"Nope": (Answer(("a",), "b"),)}),
            "continuations of Nope: unknown intent Nope",
        ),
        (_config(confirm_phrase={"de": "{foo}"}), "confirm.phrase"),
        (_config(confirm_phrases={"Nope": {"de": "x"}}), "confirm.phrases: unknown intent Nope"),
        (_config(confirm_phrases={"Light": {"de": "{foo}"}}), "confirm.phrases.Light"),
    ],
)
def test_invalid_config_is_named_and_left_out(config: FollowUpConfig, message: str) -> None:
    index = _index(config)
    assert any(message in error for error in index.errors), index.errors


def test_an_invalid_set_is_not_usable() -> None:
    config = _config(answer_sets={"s": AnswerSet("s", (Answer(("a",), "x"),), intent="Nope")})
    index = _index(config)
    assert "s" not in index.answer_sets
    with pytest.raises(FollowUpError, match="unknown_answer_set"):
        index.resolve_answer_set("Weather", "s")


def test_a_valid_config_has_no_errors() -> None:
    assert _index().errors == ()


def test_a_wildcard_slot_alone_takes_whatever_no_other_sentence_matches() -> None:
    config = _config(
        answer_sets={
            "s": AnswerSet("s", (Answer(("ja",), "yes"), Answer(("{text}",), "got {text}"))),
        }
    )
    assert _plan(Expectation(Kind.ANSWER, answer_set="s"), "ja", config=config).text == "yes"
    other = _plan(Expectation(Kind.ANSWER, answer_set="s"), "irgendwas Langes", config=config)
    assert other.text == "got irgendwas Langes"


def test_a_sentence_of_several_slots_alone_is_invalid() -> None:
    config = _config(
        answer_sets={"s": AnswerSet("s", (Answer(("{when} {area}",), "x"),))},
    )
    assert any("single slot" in error for error in _index(config).errors)
