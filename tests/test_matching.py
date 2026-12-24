"""
Unit tests for the pure-Python matching logic.
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "custom_components" / "closest_intent")
)

from const import SLOT_WILDCARD  # type: ignore  # noqa: E402
from matching import (  # type: ignore  # noqa: E402
    Candidate,
    CandidatePool,
    Resolver,
    build_canonical,
    candidate_score,
    expand_pattern,
    extract_slots,
    find_best,
    leading_parts,
    score,
    slot_captures,
    split_sentences,
)


def test_expand_no_syntax() -> None:
    out = expand_pattern("Wie spät ist es", cap=16)
    assert out == [("wie spät ist es", "Wie spät ist es", [])]


def test_expand_alternatives() -> None:
    texts = [t for (t, _, _) in expand_pattern("(Hallo|Guten Tag)", cap=16)]
    assert "hallo" in texts
    assert "guten tag" in texts


def test_expand_optional() -> None:
    texts = [t for (t, _, _) in expand_pattern("Pumpe [an]", cap=16)]
    assert "pumpe" in texts
    assert "pumpe an" in texts


def test_expand_optional_with_alternation_inside() -> None:
    """``[a|b]`` is semantically equivalent to ``(|a|b)``"""
    texts = {t for (t, _, _) in expand_pattern("Spiele [Musik|die Musik]", cap=16)}
    assert "spiele" in texts
    assert "spiele musik" in texts
    assert "spiele die musik" in texts


def test_expand_optional_with_alternation_cap_zero() -> None:
    """With expansion disabled, ``[a|b]`` collapses to its first branch."""
    out = expand_pattern("Spiele [Musik|die Musik]", cap=0)
    assert len(out) == 1
    assert out[0][0] == "spiele musik"


def test_expand_optional_containing_alternation() -> None:
    pattern = "Starte die Tagesschau [in (hundert|100) Sekunden]"
    texts = {t for (t, _, _) in expand_pattern(pattern, cap=16)}
    assert texts == {
        "starte die tagesschau",
        "starte die tagesschau in hundert sekunden",
        "starte die tagesschau in 100 sekunden",
    }


def test_expand_alternation_containing_optional_with_alternation() -> None:
    texts = {t for (t, _, _) in expand_pattern("Spiele ([die] neue[sten|n]|alte) Musik", cap=16)}
    assert texts == {
        "spiele neue musik",
        "spiele neuesten musik",
        "spiele neuen musik",
        "spiele die neue musik",
        "spiele die neuesten musik",
        "spiele die neuen musik",
        "spiele alte musik",
    }


def test_expand_nested_cap_zero() -> None:
    out = expand_pattern("Spiele ([die] neue[sten|n]|alte) Musik", cap=0)
    assert [t for (t, _, _) in out] == ["spiele die neuesten musik"]


def test_expand_combined() -> None:
    texts = {t for (t, _, _) in expand_pattern("(Schalte|Mache) [die ]Pumpe an", cap=16)}
    assert "schalte pumpe an" in texts
    assert "mache die pumpe an" in texts


def test_expand_cap_zero_disables_expansion() -> None:
    out = expand_pattern("(a|b) [c] d", cap=0)
    assert len(out) == 1
    assert out[0][0] == "a c d"


def test_expand_records_slots_in_order() -> None:
    out = expand_pattern("Wetter um {stunde} Uhr am {tag}", cap=16)
    for _, _, slots in out:
        assert slots == ["stunde", "tag"]
    assert all(SLOT_WILDCARD in t for (t, _, _) in out)


def test_expand_records_slots_with_list_reference() -> None:
    # `{name:list}` syntax is also supported; only the name is captured.
    out = expand_pattern("Wetter um {stunde:time} Uhr", cap=16)
    for _, _, slots in out:
        assert slots == ["stunde"]


def test_expand_per_variant_slot_names_drop_optional_slots() -> None:
    """
    slot_names per generated variant must reflect only the slots present
    in that specific variant
    """
    out = expand_pattern("{name}[ {area}] an", cap=32)
    bare = [(t, slots) for (t, _, slots) in out if t.count(SLOT_WILDCARD) == 1 and t.endswith("an")]
    assert bare, f"expected a single-wildcard variant; got {[t for (t, _, _) in out]}"
    text, slots = bare[0]
    assert slots == ["name"], f"expected ['name'] for {text!r}, got {slots}"

    with_area = [(t, slots) for (t, _, slots) in out if t.count(SLOT_WILDCARD) == 2]
    assert with_area, "expected a two-wildcard variant"
    _, slots_two = with_area[0]
    assert slots_two == ["name", "area"]


def test_expand_keeps_same_text_with_other_slots() -> None:
    out = expand_pattern("({device}|{area}) an", cap=16)
    assert [(t, slots) for (t, _, slots) in out] == [
        (f"{SLOT_WILDCARD} an", ["device"]),
        (f"{SLOT_WILDCARD} an", ["area"]),
    ]


def test_expand_preserves_case_in_display_text() -> None:
    out = expand_pattern("(Spiele|Starte) WDR (Aktuell|aktuell)", cap=16)
    displays = {d for (_, d, _) in out}
    texts = {t for (t, _, _) in out}
    assert "Spiele WDR Aktuell" in displays
    assert "spiele wdr aktuell" in texts


def test_score_handles_typos() -> None:
    assert score("pumpr an", "pumpe an") >= 70


def test_score_handles_intra_word_truncation() -> None:
    assert score("shuffl an", "shuffle an") >= 70


def test_score_unrelated_with_shared_short_token() -> None:
    pumpe = score("schaffeln aus", "pumpe aus")
    shuffle = score("schaffeln aus", "shuffle aus")
    assert shuffle > pumpe
    assert pumpe < 70


def test_score_handles_extra_words() -> None:
    assert score("schalte mal die pumpe an", "schalte die pumpe an") >= 80


def test_score_ignores_slot_wildcard() -> None:
    cand = f"wie ist das wetter um {SLOT_WILDCARD} uhr"
    assert score("wie ist das wetter um zwölf uhr", cand) >= 80


def test_score_slot_pattern_with_multi_token_slot() -> None:
    cand = f"test zwei im {SLOT_WILDCARD}"
    assert score("test zwei im wohn zimmern", cand) >= 80


def test_score_slot_pattern_with_typo_in_fixed_parts() -> None:
    cand = f"test zwei im {SLOT_WILDCARD}"
    assert score("tst zwei im wohnzimmer", cand) >= 70


def test_score_slot_pattern_with_typo_in_slot_value() -> None:
    cand = f"test drei mit {SLOT_WILDCARD}"
    assert score("test drei mit chrlotte", cand) >= 80


def test_score_slot_pattern_rejects_unrelated() -> None:
    cand = f"test zwei im {SLOT_WILDCARD}"
    assert score("ich mag musik", cand) < 70


def test_score_slot_pattern_rejects_mid_word_anchor() -> None:
    """
    Regression: ``{geraet} an`` used to score 100 against ``"wann ist heute sonnenuntergang"``
    because the trailing ``"an"`` anchor matched as a substring inside ``"sonnenuntergang"``.
    """
    cand = f"{SLOT_WILDCARD} an"
    assert score("wann ist heute sonnenuntergang", cand) < 70


def test_score_slot_pattern_skips_anchor_inside_slot_value() -> None:
    """The first "an" in "pflanzlicht an" sits inside "pflanzlicht"; the real one comes later."""
    assert score("pflanzlicht an", f"{SLOT_WILDCARD} an") >= 90
    assert score("schalte das pflanzlicht an", f"schalte das {SLOT_WILDCARD} an") >= 90
    assert score("schalte die pumpe ein", f"schalte die {SLOT_WILDCARD} ein") >= 90
    assert score("ausgangslicht aus", f"{SLOT_WILDCARD} aus") >= 90


def test_find_best_device_name_containing_the_anchor() -> None:
    """
    "Pflanzlicht an" went to "Licht an" (all lights), "Schalte das Pflanzlicht an" to
    "Schalte das Licht aus".
    """
    r = Resolver(slot_values={"geraet": ["Pflanzlicht", "Strahler"]})
    cands = [
        Candidate(
            intent="DeviceTurnOn", pattern_idx=0, text=f"{SLOT_WILDCARD} an", slot_names=["geraet"]
        ),
        Candidate(
            intent="DeviceTurnOn",
            pattern_idx=1,
            text=f"schalte das {SLOT_WILDCARD} an",
            slot_names=["geraet"],
        ),
        Candidate(intent="LichtAn", pattern_idx=0, text="licht an"),
        Candidate(intent="LichtAus", pattern_idx=0, text="schalte das licht aus"),
    ]
    for text in ("pflanzlicht an", "schalte das pflanzlicht an"):
        best = find_best(text, cands, r)
        assert best is not None and best[0].intent == "DeviceTurnOn", text
    best = find_best("licht an", cands, r)
    assert best is not None and best[0].intent == "LichtAn"


def test_find_best_list_slot_value_counts_like_fixed_words() -> None:
    """In the tie band, a slot filled with a known list value explains its words like a fixed part
    does: "Schalte das Pflanzlicht an" is the device, not "Schalte das Licht an"."""
    r = Resolver(slot_values={"geraet": ["Pflanzlicht", "Strahler"]})
    cands = [
        Candidate(
            intent="DeviceTurnOn",
            pattern_idx=0,
            text=f"schalte das {SLOT_WILDCARD} an",
            slot_names=["geraet"],
        ),
        Candidate(intent="LichtAn", pattern_idx=0, text="schalte das licht an"),
    ]
    best = find_best("schalte das pflanzlicht an", cands, r)
    assert best is not None and best[0].intent == "DeviceTurnOn"
    best = find_best("schalte das licht an", cands, r)
    assert best is not None and best[0].intent == "LichtAn"


def test_find_best_loosely_resolved_slot_value_is_not_known() -> None:
    """ "musik" merely resolves to the track "Wassermusik", so "spiele musik von borodin" stays the
    artist intent."""
    r = Resolver(
        slot_values={"mass_artist": ["Alexander Borodin"], "mass_track": ["Wassermusik"]},
        slot_resolution_threshold=50,
    )
    cands = [
        Candidate(
            intent="Artist",
            pattern_idx=0,
            text=f"spiele musik von {SLOT_WILDCARD}",
            slot_names=["mass_artist"],
        ),
        Candidate(
            intent="SongByArtist",
            pattern_idx=0,
            text=f"spiele {SLOT_WILDCARD} von {SLOT_WILDCARD}",
            slot_names=["mass_track", "mass_artist"],
        ),
    ]
    best = find_best("spiele musik von borodin", cands, r)
    assert best is not None and best[0].intent == "Artist"


def test_extract_slots_device_name_containing_the_anchor() -> None:
    cand = Candidate(intent="On", pattern_idx=0, text=f"{SLOT_WILDCARD} an", slot_names=["geraet"])
    assert extract_slots("pflanzlicht an", cand) == ["pflanzlicht"]


def test_score_slot_proportion_penalty_for_oversized_input() -> None:
    """A tiny fixed part shouldn't anchor a slot intent against a long user sentence."""
    short_fixed = f"{SLOT_WILDCARD} an"
    long_user = "wann geht heute der sonnenuntergang über die alpen"
    assert score(long_user, short_fixed) < 70


def test_score_wildcards_do_not_credit_a_long_sentence() -> None:
    """A long sentence that merely contains the fixed words must not score
    like the command just because the wildcards take the rest of it."""
    around = f"{SLOT_WILDCARD} timer {SLOT_WILDCARD}"
    after = f"timer {SLOT_WILDCARD}"
    chatter = (
        "oh my god timer abbrechen drink it in you ready to fly like a cheetah "
        "or what do you think about that"
    )
    assert score(chatter, around) < 70
    assert (
        score("ich habe keine ahnung was der timer da eigentlich die ganze zeit macht", after) < 70
    )


def test_score_wildcards_keep_credit_for_a_command() -> None:
    cand = f"erinnere mich {SLOT_WILDCARD}"
    assert score("erinnere mich morgen um 10 uhr vormittags an den zahnarzt", cand) >= 90
    cand = f"{SLOT_WILDCARD} timer auf {SLOT_WILDCARD}"
    assert score("nudel timer auf acht minuten", cand) >= 90


def test_score_wildcards_do_not_carry_a_poorly_matched_fixed_word() -> None:
    """A wildcard is as good as the fixed words around it: TV chatter whose last
    word merely sounds a bit like "Timer" is no timer."""
    cand = f"{SLOT_WILDCARD} timer"
    assert score("and that s it a zero gutter change", cand) < 70
    assert score("ich habe zwei monate unterlieferung beratet", cand) < 70
    assert score("zehn minuten timer", cand) >= 90
    cand = f"erinnere mich {SLOT_WILDCARD}"
    assert score("wenn sie mich fragen verhalten sie sich gegen viktor", cand) < 70


def test_score_uncovered_text_costs_points() -> None:
    """User words outside a pattern that starts and ends with fixed text
    count against it; one filler word still passes."""
    cand = f"stelle einen timer auf {SLOT_WILDCARD} minuten"
    full = score("stelle einen timer auf fünf minuten", cand)
    filler = score("alexa stelle einen timer auf fünf minuten", cand)
    assert full > filler >= 80
    rambling = score(
        "und dann hat er gesagt stelle einen timer auf fünf minuten und ist gegangen", cand
    )
    assert rambling < filler


def test_find_best_keeps_the_words_a_shorter_pattern_ignores() -> None:
    """With a leading wildcard, "<name> timer auf <duration>" accounts for the
    name; "timer auf <duration>" leaves it out, so it must not win."""
    cands = [
        Candidate(
            intent="Start", pattern_idx=0, text=f"timer auf {SLOT_WILDCARD}", slot_names=["d"]
        ),
        Candidate(
            intent="Start",
            pattern_idx=1,
            text=f"{SLOT_WILDCARD} timer auf {SLOT_WILDCARD}",
            slot_names=["label", "d"],
        ),
    ]
    res = find_best("nudel timer auf acht minuten", cands, Resolver(match_threshold=70))
    assert res is not None
    assert res[0].pattern_idx == 1


def test_score_slot_pattern_allows_multi_token_slot_value() -> None:
    """Legitimate multi-word slot fills (e.g. ``"wohn zimmern"``) must still pass."""
    cand = f"test zwei im {SLOT_WILDCARD}"
    assert score("test zwei im wohn zimmern", cand) >= 80


def test_extract_slots_prefers_word_boundary_over_substring_match() -> None:
    """
    Even when an unrelated input ends up being routed to a slotted candidate,
    slot extraction must not snap fixed parts to mid-word substring matches.
    """
    cand = Candidate(
        intent="On",
        pattern_idx=0,
        text=f"[schalte ][das ]{SLOT_WILDCARD} an",
        slot_names=["geraet"],
    )
    out = extract_slots("schalte das licht an", cand)
    assert out == ["licht"]

    cand = Candidate(
        intent="On",
        pattern_idx=0,
        text=f"{SLOT_WILDCARD} an",
        slot_names=["geraet"],
    )
    out = extract_slots("licht an", cand)
    assert out == ["licht"]


def test_score_no_slot_handles_split_token() -> None:
    """
    Regression: ``token_sort_ratio`` collapses ``"zufalls wiedergabe aus"``
    against ``"zufallswiedergabe aus"`` to ~65 because the split token
    sorts to a different position than the merged token.
    """
    assert score("zufalls wiedergabe aus", "zufallswiedergabe aus") >= 90


def test_find_best_prefers_no_slot_over_catchall_when_tied() -> None:
    """
    A literal no-slot intent must win over a catch-all ``{slot} suffix``
    candidate when both score essentially the same.
    """
    cands = [
        Candidate(intent="ShuffleOff", pattern_idx=0, text="zufallswiedergabe aus"),
        Candidate(
            intent="DeviceOff",
            pattern_idx=0,
            text=f"{SLOT_WILDCARD} aus",
            slot_names=["geraet"],
        ),
    ]
    res = find_best("zufalls wiedergabe aus", cands, Resolver(match_threshold=70))
    assert res is not None
    assert res[0].intent == "ShuffleOff"


def test_find_best_keeps_slotted_intent_when_clearly_higher() -> None:
    """
    The cross-slot tiebreak must NOT demote a slotted intent that scores
    meaningfully higher than a no-slot sibling.
    """
    cands = [
        Candidate(intent="WetterMorgen", pattern_idx=0, text="wie wird das wetter morgen"),
        Candidate(
            intent="WetterStunde",
            pattern_idx=0,
            text=f"wie wird das wetter um {SLOT_WILDCARD} uhr",
            slot_names=["hours"],
        ),
    ]
    res = find_best("wie wird das wetter um 14 uhr", cands, Resolver(match_threshold=70))
    assert res is not None
    assert res[0].intent == "WetterStunde"


def test_find_best_prefers_candidate_filling_all_slots() -> None:
    # "ytimer" scores against "{x} timer löschen", but "y" is too short to split off
    leaves_empty = Candidate(
        intent="Named",
        pattern_idx=0,
        text=f"{SLOT_WILDCARD} timer löschen",
        slot_names=["label"],
    )
    fills_all = Candidate(
        intent="Named", pattern_idx=1, text=f"{SLOT_WILDCARD} löschen", slot_names=["label"]
    )
    assert extract_slots("ytimer löschen", leaves_empty) == [""]
    for cands in ([leaves_empty, fills_all], [fills_all, leaves_empty]):
        res = find_best("ytimer löschen", cands, Resolver(match_threshold=70))
        assert res is not None
        assert res[0].pattern_idx == 1


def test_find_best_does_not_count_a_slot_word_as_fixed_word() -> None:
    """A fixed word matched only by a word the candidate's own slot takes is
    absent: "wäsche" (in the slot) doesn't make "lösche erinnerung an {x}"
    complete, so the fully matching "erinnerung {x}" wins."""
    create = Candidate(
        intent="Create", pattern_idx=0, text=f"erinnerung {SLOT_WILDCARD}", slot_names=["text"]
    )
    delete = Candidate(
        intent="Delete",
        pattern_idx=0,
        text=f"lösche erinnerung an {SLOT_WILDCARD}",
        slot_names=["text"],
    )
    resolver = Resolver(match_threshold=70)
    for cands in ([create, delete], [delete, create]):
        res = find_best("erinnerung an die wäsche in 10 minuten", cands, resolver)
        assert res is not None
        assert res[0].intent == "Create"
    res = find_best("lösche die erinnerung an die wäsche", [create, delete], resolver)
    assert res is not None
    assert res[0].intent == "Delete"


def test_find_best_prefers_candidate_dropping_fewer_words() -> None:
    """In the tie band, a candidate leaving words outside its pattern loses to
    one that accounts for them, whatever the overlap of the part it keeps:
    "erinnerung an {x} löschen" anchors "löschen" on "wäsche" and drops
    "in 10 minuten"; "erinnerung {x}" takes everything."""
    create = Candidate(
        intent="Create", pattern_idx=0, text=f"erinnerung {SLOT_WILDCARD}", slot_names=["text"]
    )
    delete = Candidate(
        intent="Delete",
        pattern_idx=0,
        text=f"erinnerung an {SLOT_WILDCARD} löschen",
        slot_names=["text"],
    )
    resolver = Resolver(match_threshold=70)
    for cands in ([create, delete], [delete, create]):
        res = find_best("erinnerung an die wäsche in 10 minuten", cands, resolver)
        assert res is not None
        assert res[0].intent == "Create"
    res = find_best("erinnerung an die wäsche löschen", [create, delete], resolver)
    assert res is not None
    assert res[0].intent == "Delete"


def test_find_best_picks_highest() -> None:
    cands = [
        Candidate(intent="A", pattern_idx=0, text="schalte das licht an"),
        Candidate(intent="B", pattern_idx=0, text="pumpe an"),
    ]
    res = find_best("pumpr an", cands, Resolver(match_threshold=70))
    assert res is not None
    assert res[0].intent == "B"


def test_find_best_below_threshold() -> None:
    cands = [Candidate(intent="A", pattern_idx=0, text="hallo welt")]
    assert find_best("purple banana", cands, Resolver(match_threshold=70)) is None


def test_candidate_pool_length_bound_drops_only_candidates_that_cannot_match() -> None:
    texts = ["an", "licht an", "schalte das licht an", "schalte bitte das licht im wohnzimmer an"]
    pool = CandidatePool(Candidate(intent="A", pattern_idx=0, text=t) for t in texts)
    for user in ["licht an", "schalte das licht im wohnzimmer an", "x"]:
        for threshold in (1, 50, 70, 100):
            kept = {c.text for c in pool.fixed[pool.fixed_length_window(len(user), threshold)]}
            for text in texts:
                if text not in kept:
                    assert score(user, text) < threshold
    assert len(pool.fixed[pool.fixed_length_window(1, 70)]) < len(texts)


def test_extract_slots_returns_empty_for_no_slots() -> None:
    cand = Candidate(intent="X", pattern_idx=0, text="pumpe an")
    assert extract_slots("pumpe an", cand) == []


def test_extract_slots_returns_raw_text() -> None:
    # No coercion: whatever lies between the surrounding fixed tokens
    # is captured verbatim. HA's Hassil resolves number words / digits
    # downstream when the canonical sentence is forwarded.
    cand = Candidate(
        intent="WetterStunde",
        pattern_idx=0,
        text=f"wie ist das wetter um {SLOT_WILDCARD} uhr",
        slot_names=["stunde"],
    )
    assert extract_slots("wie ist das wetter um zwölf uhr", cand) == ["zwölf"]
    assert extract_slots("wie ist das wetter um 14 uhr", cand) == ["14"]


def test_extract_slots_tolerates_typo_in_fixed_part() -> None:
    cand = Candidate(
        intent="X",
        pattern_idx=0,
        text=f"test zwei im {SLOT_WILDCARD}",
        slot_names=["area"],
    )
    out = extract_slots("test zwei in büro", cand)
    assert out is not None and "büro" in out[0]


def test_extract_slots_tolerates_merged_tokens() -> None:
    cand = Candidate(
        intent="X",
        pattern_idx=0,
        text=f"test zwei im {SLOT_WILDCARD}",
        slot_names=["area"],
    )
    out = extract_slots("test zwein büro", cand)
    assert out is not None and "büro" in out[0]


def test_extract_slots_multi_token_slot_value() -> None:
    cand = Candidate(
        intent="X",
        pattern_idx=0,
        text=f"test zwei im {SLOT_WILDCARD}",
        slot_names=["area"],
    )
    assert extract_slots("test zwei im wohn zimmern", cand) == ["wohn zimmern"]


def test_extract_slots_preserves_user_casing() -> None:
    cand = Candidate(
        intent="Einkauf_Add",
        pattern_idx=0,
        text=f"add {SLOT_WILDCARD} to the shopping list",
        slot_names=["item"],
    )
    assert extract_slots("add Milk to the shopping list", cand) == ["Milk"]


def test_extract_slots_recovers_from_stt_split_token() -> None:
    cand = Candidate(
        intent="Einkauf_Add",
        pattern_idx=0,
        text=f"einkaufsliste {SLOT_WILDCARD}",
        slot_names=["item"],
    )
    assert extract_slots("einkaufslis ste veganes hack", cand) == ["veganes hack"]
    assert extract_slots("einkaufsli ste salami", cand) == ["salami"]
    assert extract_slots("einkaufslüsste veganes hack", cand) == ["veganes hack"]


def test_extract_slots_word_boundary_alignment() -> None:
    """
    Regression: slot boundaries land on whitespace, not mid-word.

    There's no good reason for ``"Einkaufsliste salami"`` to be split
    into ``"Einkaufslist"`` (prefix) and ``"e salami"`` (slot)
    """
    cand = Candidate(
        intent="X",
        pattern_idx=0,
        text=f"einkaufsliste {SLOT_WILDCARD}",
        slot_names=["item"],
    )
    assert extract_slots("einkaufsliste salami", cand) == ["salami"]
    assert extract_slots("einkaufsliste vollmilch", cand) == ["vollmilch"]
    cand2 = Candidate(
        intent="X",
        pattern_idx=0,
        text=f"{SLOT_WILDCARD} auf die einkaufsliste",
        slot_names=["item"],
    )
    assert extract_slots("salami auf die einkaufsliste", cand2) == ["salami"]
    assert extract_slots("vollmilch auf die einkaufsliste", cand2) == ["vollmilch"]


def test_extract_slots_splits_compound_before_fixed_head() -> None:
    """A slot right before a fixed word may be the first half of a compound
    ("nudeltimer" for "{name} timer"); without the split it captures nothing."""
    timer = Candidate(
        intent="X", pattern_idx=0, text=f"{SLOT_WILDCARD} timer löschen", slot_names=["name"]
    )
    assert extract_slots("nudeltimer löschen", timer) == ["nudel"]
    assert extract_slots("nudel timer löschen", timer) == ["nudel"]
    lamp = Candidate(
        intent="X", pattern_idx=0, text=f"{SLOT_WILDCARD} lampe an", slot_names=["room"]
    )
    assert extract_slots("küchenlampe an", lamp) == ["küchen"]


def test_extract_slots_splits_compound_after_a_fixed_part() -> None:
    """The slot after a fixed part still holds the separating space, so the
    split must apply to a whitespace-only slot too."""
    cand = Candidate(
        intent="X",
        pattern_idx=0,
        text=f"verlängere den {SLOT_WILDCARD} timer um {SLOT_WILDCARD}",
        slot_names=["name", "delta"],
    )
    assert extract_slots("verlängere den nudeltimer um 5 minuten", cand) == ["nudel", "5 minuten"]
    assert extract_slots("verlängere den timer um 5 minuten", cand) == ["", "5 minuten"]


def test_extract_slots_does_not_split_whole_words_or_short_modifiers() -> None:
    """Only real compounds: the fixed word on its own leaves the slot empty,
    and so does a modifier too short to be one."""
    cand = Candidate(
        intent="X", pattern_idx=0, text=f"{SLOT_WILDCARD} timer löschen", slot_names=["name"]
    )
    assert extract_slots("timer löschen", cand) == [""]
    assert extract_slots("ytimer löschen", cand) == [""]


def test_extract_slots_two_slots() -> None:
    cand = Candidate(
        intent="X",
        pattern_idx=0,
        text=f"wetter am {SLOT_WILDCARD} um {SLOT_WILDCARD} uhr",
        slot_names=["tag", "stunde"],
    )
    assert extract_slots("wetter am freitag um 12 uhr", cand) == ["freitag", "12"]


def test_extract_slots_keeps_the_punctuation_of_the_value() -> None:
    """Matching ignores punctuation, but the value is cut from what was said:
    "8:30" as "8 30" is no time for whatever reads it next."""
    cand = Candidate(
        intent="X", pattern_idx=0, text=f"erinnere mich {SLOT_WILDCARD}", slot_names=["text"]
    )
    assert extract_slots("Erinnere mich um 8:30 Uhr an den Tee.", cand) == [
        "um 8:30 Uhr an den Tee"
    ]
    assert extract_slots("Erinnere mich am 3.11. an die Steuer", cand) == ["am 3.11. an die Steuer"]
    assert extract_slots("Erinnere mich, am 3.11.", cand) == ["am 3.11."]
    assert extract_slots("Erinnere mich um 7.", cand) == ["um 7."]
    assert extract_slots("Erinnere mich an Milch.", cand) == ["an Milch"]
    cand = Candidate(
        intent="X", pattern_idx=0, text=f"timer auf {SLOT_WILDCARD} minuten", slot_names=["d"]
    )
    assert extract_slots("Timer auf 3,5 Minuten!", cand) == ["3,5"]


def test_extract_slots_keeps_a_combining_mark_at_the_edge() -> None:
    cand = Candidate(intent="X", pattern_idx=0, text=f"spiele {SLOT_WILDCARD}", slot_names=["t"])
    cafe = unicodedata.normalize("NFD", "Café")
    assert extract_slots(f"Spiele {cafe}", cand) == [cafe]
    assert extract_slots(f"Spiele {cafe} del Mar", cand) == [f"{cafe} del Mar"]


def test_extract_slots_maps_case_folding_that_changes_length() -> None:
    cand = Candidate(intent="X", pattern_idx=0, text=f"spiele {SLOT_WILDCARD}", slot_names=["t"])
    assert extract_slots("Spiele İstanbul, bitte", cand) == ["İstanbul, bitte"]


_DAYS = Resolver(
    slot_values={
        "days": ["weekdays", "every day", "on weekends", "mondays"],
        "music": ["with music", "gently"],
    }
)


def _adjacent_slots(pattern: str, slot_names: list[str]) -> Candidate:
    return Candidate(
        intent="X",
        pattern_idx=0,
        text=pattern.replace("{}", SLOT_WILDCARD),
        slot_names=slot_names,
    )


def test_extract_slots_splits_adjacent_slots_at_the_list_value() -> None:
    """With no fixed word between them, a list slot takes the words that are
    one of its values and the wildcard next to it the rest."""
    cand = _adjacent_slots("alarm {} {}", ["days", "when"])
    assert extract_slots("alarm weekdays at 7", cand, _DAYS) == ["weekdays", "at 7"]
    assert extract_slots("Alarm every day at 6:30.", cand, _DAYS) == ["every day", "at 6:30"]
    cand = _adjacent_slots("wake me {} {}", ["when", "music"])
    assert extract_slots("wake me at 7 with music", cand, _DAYS) == ["at 7", "with music"]


def test_extract_slots_list_slot_takes_no_words_that_are_no_value() -> None:
    cand = _adjacent_slots("alarm {} {}", ["days", "when"])
    assert extract_slots("Alarm at 7:30 am", cand, _DAYS) == ["", "at 7:30 am"]
    assert extract_slots("Alarm on 3.11.", cand, _DAYS) == ["", "on 3.11."]


def test_extract_slots_splits_adjacent_slots_only_between_words_as_said() -> None:
    """ "3.11" is one word: the list value "on 3" doesn't take half of it."""
    cand = _adjacent_slots("alarm {} {}", ["days", "when"])
    resolver = Resolver(slot_values={"days": ["on 3"]})
    assert extract_slots("alarm on 3.11. at 7", cand, resolver) == ["on 3.11.", "at 7"]
    assert extract_slots("alarm on 3 at 7", cand, resolver) == ["on 3", "at 7"]


def test_extract_slots_adjacent_slots_end_at_the_next_fixed_part() -> None:
    cand = _adjacent_slots("delete alarms {} {} now", ["days", "when"])
    assert extract_slots("delete alarms on weekends at 7 now", cand, _DAYS) == [
        "on weekends",
        "at 7",
    ]
    assert extract_slots("delete alarms mondays now", cand, _DAYS) == ["mondays", ""]


def test_score_adjacent_list_slot_and_wildcard() -> None:
    """Each slot of the run counts for itself: a list value at the front
    scores in full, other words there don't."""
    cand = f"alarm {SLOT_WILDCARD} {SLOT_WILDCARD}"
    assert score("alarm weekdays at 7", cand, _DAYS, ["days", "when"]) == 100
    plain = score("alarm at 7", f"alarm {SLOT_WILDCARD}", _DAYS, ["when"])
    assert score("alarm at 7", cand, _DAYS, ["days", "when"]) < plain - 20


def test_build_canonical_passthrough_no_slots() -> None:
    cand = Candidate(intent="X", pattern_idx=0, text="pumpe an")
    assert build_canonical(cand, []) == "pumpe an"


def test_build_canonical_substitutes_slot() -> None:
    cand = Candidate(
        intent="WetterStunde",
        pattern_idx=0,
        text=f"wie ist das wetter um {SLOT_WILDCARD} uhr",
        slot_names=["stunde"],
    )
    assert build_canonical(cand, ["zwölf"]) == "wie ist das wetter um zwölf uhr"
    assert build_canonical(cand, ["14"]) == "wie ist das wetter um 14 uhr"


def test_build_canonical_handles_multiple_slots() -> None:
    cand = Candidate(
        intent="X",
        pattern_idx=0,
        text=f"a {SLOT_WILDCARD} b {SLOT_WILDCARD} c",
        slot_names=["x", "y"],
    )
    assert build_canonical(cand, ["foo", "bar"]) == "a foo b bar c"


def test_resolver_inlines_simple_rule() -> None:
    r = Resolver(expansion_rules={"gruss": ["hallo", "moin"]})
    assert r.inline_rules("<gruss> closest_intent") == "(hallo|moin) closest_intent"


def test_resolver_inlines_recursively() -> None:
    r = Resolver(
        expansion_rules={
            "outer": ["<inner> da", "anders"],
            "inner": ["hier", "dort"],
        }
    )
    out = r.inline_rules("<outer>")
    assert out == "((hier|dort) da|anders)"


def test_resolver_inlines_unknown_rule_as_wildcard_slot() -> None:
    """Unknown rules must fall back to a {slot} wildcard."""
    r = Resolver()
    assert r.inline_rules("<unknown> rest") == "{unknown} rest"


def test_expand_pattern_rule_body_with_slot_produces_wildcard() -> None:
    """When an <expansion rule>'s body is a {slot} reference, the rule must inline as the slot."""
    from const import SLOT_WILDCARD  # type: ignore

    r = Resolver(expansion_rules={"name": ["{name}"]})
    out = expand_pattern("<name> an", cap=16, resolver=r)
    texts = [t for (t, _, _) in out]
    slot_lists = [s for (_, _, s) in out]
    assert any(SLOT_WILDCARD in t for t in texts)
    assert ["name"] in slot_lists


def test_expand_pattern_uses_resolver_rules() -> None:
    r = Resolver(expansion_rules={"gruss": ["hallo", "moin"]})
    out = expand_pattern("<gruss> closest_intent", cap=16, resolver=r)
    texts = [t for (t, _, _) in out]
    assert "hallo closest_intent" in texts
    assert "moin closest_intent" in texts


def test_resolver_resolves_exact_match() -> None:
    r = Resolver(slot_values={"area": ["Wohnzimmer", "Küche", "Büro"]})
    assert r.resolve_slot("Wohnzimmer", "area") == "Wohnzimmer"


def test_resolver_resolves_typo_to_closest() -> None:
    r = Resolver(slot_values={"area": ["Wohnzimmer", "Küche", "Büro"]})
    assert r.resolve_slot("wohnzma", "area") == "Wohnzimmer"


def test_resolver_ignores_diacritics() -> None:
    # STT writes names without their accents; the library has them.
    artists = ["Anton Bruckner", "Antonín Dvořák", "Zeke Alton"]
    r = Resolver(slot_values={"artist": artists}, slot_resolution_threshold=50)
    assert r.resolve_slot("Antonin Dvorak", "artist") == "Antonín Dvořák"
    assert r.resolve_slot("Antonin De Roaque", "artist") == "Antonín Dvořák"
    c = Candidate(
        intent="Musik",
        pattern_idx=0,
        text=f"musik von {SLOT_WILDCARD}",
        slot_names=["artist"],
    )
    assert score("Musik von Antonin Dvorak", c.text, r, c.slot_names) == 100


def test_resolver_returns_raw_when_no_close_match() -> None:
    r = Resolver(slot_values={"area": ["Wohnzimmer", "Küche", "Büro"]})
    assert r.resolve_slot("garage", "area") == "garage"


def test_resolver_returns_raw_for_unknown_list() -> None:
    r = Resolver()
    assert r.resolve_slot("anything", "no_such_list") == "anything"


def test_build_canonical_uses_resolver_for_slot_value() -> None:
    r = Resolver(slot_values={"area": ["Wohnzimmer", "Küche"]})
    cand = Candidate(
        intent="LightOn",
        pattern_idx=0,
        text=f"schalte das licht im {SLOT_WILDCARD} an",
        slot_names=["area"],
    )
    canonical = build_canonical(cand, ["wohnzma"], resolver=r)
    # Resolver returns the slot value with its registered casing,
    # so hassil sees `Wohnzimmer` rather than the user's lowercased speech.
    assert canonical == "schalte das licht im Wohnzimmer an"


def test_build_canonical_keeps_raw_when_resolver_finds_nothing() -> None:
    r = Resolver(slot_values={"area": ["Wohnzimmer"]})
    cand = Candidate(
        intent="LightOn",
        pattern_idx=0,
        text=f"licht im {SLOT_WILDCARD}",
        slot_names=["area"],
    )
    canonical = build_canonical(cand, ["garage"], resolver=r)
    assert canonical == "licht im garage"


def test_split_sentences_cuts_only_before_a_space() -> None:
    assert split_sentences("Aus. Alexa aus.") == ["Aus.", "Alexa aus."]
    assert split_sentences("Um 7.30 Uhr wecken") == ["Um 7.30 Uhr wecken"]


def test_split_sentences_keeps_ordinals() -> None:
    assert split_sentences("Wann ist am 21. Juni Sonnenaufgang?") == [
        "Wann ist am 21. Juni Sonnenaufgang?"
    ]
    assert split_sentences("Weck mich am 3. Dezember. Danke.") == [
        "Weck mich am 3. Dezember.",
        "Danke.",
    ]
    assert split_sentences("Wecker auf 7. Was läuft?") == ["Wecker auf 7. Was läuft?"]
    assert split_sentences("Spiel B2. Danke.") == ["Spiel B2.", "Danke."]


def test_split_sentences_keeps_dotted_dates() -> None:
    assert split_sentences("Erinnere mich am 3.11. an die Steuer") == [
        "Erinnere mich am 3.11. an die Steuer"
    ]
    assert split_sentences("Termin am 03.11.2026. Dann Zahnarzt") == [
        "Termin am 03.11.2026. Dann Zahnarzt"
    ]
    assert split_sentences("Um 7.30. Danke.") == ["Um 7.30. Danke."]
    assert split_sentences("Version 1.2b. Danke.") == ["Version 1.2b.", "Danke."]


def test_slot_holding_a_dotted_date_costs_nothing() -> None:
    r = Resolver()
    c = _slotted("Erinnerung", "erinnere mich {text}")
    text = "Erinnere mich am 3.11. an die Steuer"
    assert candidate_score(text, c, r) == 100


def test_leading_parts_longest_first_without_whole() -> None:
    assert leading_parts("Eins. Zwei? Drei!") == ["Eins. Zwei?", "Eins."]
    assert leading_parts("Eins.") == []


def _slotted(intent: str, pattern: str) -> Candidate:
    text, display, slots = expand_pattern(pattern, cap=16)[0]
    return Candidate(
        intent=intent, pattern_idx=0, text=text, display_text=display, slot_names=slots
    )


def test_slot_spanning_a_sentence_end_costs_points() -> None:
    r = Resolver()
    r.match_threshold = 70
    c = _slotted("Erinnerung", "erinnere mich an {text}")
    spanning = "Erinnere mich an Milch. Was läuft im Fernsehen?"
    plain = score(spanning, c.text, r, slot_names=c.slot_names)
    assert candidate_score(spanning, c, r) == plain - 20
    assert candidate_score("Erinnere mich an Milch", c, r) == 100


def test_slot_after_a_sentence_end_costs_nothing() -> None:
    r = Resolver()
    r.match_threshold = 70
    c = _slotted("WetterInZeit", "wie ist das wetter {zeit}")
    text = "Wie ist das Wetter? Oh fuck."
    assert candidate_score(text, c, r) == score(text, c.text, r, slot_names=c.slot_names)


def test_find_best_list_value_beside_a_wildcard_counts_like_fixed_words() -> None:
    """A list value at the front of the wildcard's text explains its words:
    the candidate that takes it as its value wins the tie with the bare
    wildcard, which would take it as text."""
    plain = Candidate(
        intent="Set", pattern_idx=0, text=f"alarm {SLOT_WILDCARD}", slot_names=["when"]
    )
    days = Candidate(
        intent="Set",
        pattern_idx=1,
        text=f"alarm {SLOT_WILDCARD} {SLOT_WILDCARD}",
        slot_names=["days", "when"],
    )
    resolver = Resolver(slot_values=_DAYS.slot_values, match_threshold=70)
    for cands in ([plain, days], [days, plain]):
        best = find_best("alarm weekdays at 7", cands, resolver)
        assert best is not None and best[0] is days
        best = find_best("alarm tomorrow at 7", cands, resolver)
        assert best is not None and best[0] is plain


def test_score_uncovered_text_never_lifts_a_weak_match() -> None:
    cand = f"three {SLOT_WILDCARD}"
    weak = score("thrae", cand)
    assert weak < 70
    assert score("zero thrae", cand) <= weak


def test_score_uncovered_text_ignores_the_fragment_of_a_misheard_word() -> None:
    """The "x" of "shoppinglistx" is no dropped word of its own."""
    cand = f"set {SLOT_WILDCARD} on my shoppinglist"
    exact = score("set milk on my shoppinglist", cand)
    assert score("set milk on my shoppinglistx", cand) == exact


def test_extract_slots_value_is_cut_at_a_word_end() -> None:
    cand = Candidate(intent="X", pattern_idx=0, text=f"ist {SLOT_WILDCARD} aus", slot_names=["d"])
    assert extract_slots("ist zu spät", cand) == ["zu"]
    cand = Candidate(intent="X", pattern_idx=0, text=f"mach {SLOT_WILDCARD} an", slot_names=["d"])
    assert extract_slots("mach lampe dran", cand) == ["lampe dran"]


def test_score_uncovered_text_counts_the_word_a_fixed_part_starts_in() -> None:
    cand = f"set a timer for {SLOT_WILDCARD}"
    assert score("reset a timer for five", cand) < score("set a timer for five", cand)
    cand = f"erstelle eine erinnerung {SLOT_WILDCARD}"
    assert score("dann jetzt raus hier ist deine erinnerung erneut", cand) < 70


def test_find_best_token_overlap_beats_fewer_dropped_words() -> None:
    """A filler word is no reason to prefer a pattern that merely takes it in a wildcard
    over the one that names the command."""
    timer = Candidate(
        intent="Timer", pattern_idx=0, text=f"set a timer for {SLOT_WILDCARD}", slot_names=["d"]
    )
    other = Candidate(
        intent="Other",
        pattern_idx=0,
        text=f"{SLOT_WILDCARD} for {SLOT_WILDCARD}",
        slot_names=["a", "b"],
    )
    resolver = Resolver(match_threshold=70)
    for text in ("set a timer for five", "i set a timer for five", "well i set a timer for 3"):
        best = find_best(text, [timer, other], resolver)
        assert best is not None and best[0] is timer, text


def test_find_best_names_the_wildcards_fixed_words_over_a_shorter_pattern() -> None:
    play = Candidate(
        intent="Play", pattern_idx=0, text=f"play {SLOT_WILDCARD}", slot_names=["what"]
    )
    by = Candidate(
        intent="By", pattern_idx=0, text=f"music by {SLOT_WILDCARD}", slot_names=["artist"]
    )
    resolver = Resolver(match_threshold=70)
    for text in ("play music by bach", "please play music by bach"):
        best = find_best(text, [play, by], resolver)
        assert best is not None and best[0] is by, text


def test_find_best_keeps_a_captured_name_over_a_slightly_closer_pattern() -> None:
    """Token overlap decides the tie band only when it clearly differs: a pattern that
    takes "pasta" as the timer's name must not lose to one that leaves the word over."""
    named = Candidate(
        intent="Timer",
        pattern_idx=0,
        text=f"set a {SLOT_WILDCARD} timer for {SLOT_WILDCARD} minutes",
        slot_names=["name", "minutes"],
    )
    plain = Candidate(
        intent="Timer",
        pattern_idx=1,
        text=f"start a timer for {SLOT_WILDCARD} minutes",
        slot_names=["minutes"],
    )
    resolver = Resolver(match_threshold=70)
    for text in ("set pasta timer for 10 minutes", "set a pasta timer for 10 minutes okay"):
        for cands in ([named, plain], [plain, named]):
            best = find_best(text, cands, resolver)
            assert best is not None and best[0] is named, text


def test_score_leading_fixed_part_may_lack_its_first_word() -> None:
    """The recording started late: "on the kitchen light" is "turn on the {name}" minus "turn"."""
    cand = f"turn on the {SLOT_WILDCARD}"
    assert score("on the kitchen light", cand) >= 70
    assert score("the kitchen light", cand) < 70
    assert score("to the kitchen", cand) < 70
    assert score("in the living room", cand) < 70


def test_find_best_clipped_command_beats_a_pattern_around_a_stray_word() -> None:
    on = Candidate(
        intent="On", pattern_idx=0, text=f"turn on the {SLOT_WILDCARD}", slot_names=["name"]
    )
    around = Candidate(
        intent="Around", pattern_idx=0, text=f"the {SLOT_WILDCARD} on", slot_names=["name"]
    )
    best = find_best("on the kitchen light", [around, on], Resolver(match_threshold=70))
    assert best is not None and best[0] is on


def test_slot_captures_name_the_capture_or_fall_back_to_the_list() -> None:
    assert slot_captures("{timer_label:label} um {text}") == [
        ("timer_label", "label"),
        ("text", "text"),
    ]
