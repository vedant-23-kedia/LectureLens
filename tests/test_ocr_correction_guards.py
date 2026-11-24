"""Tests for the guards that stop OCR correction damaging correct board text.

These were written from an audit, not from imagination. The stage applied 51
corrections across the four reference lectures, and reading all 51 showed the
damage was not spread evenly - it fell into three shapes, and together they
cancelled out the genuine repairs, which is why CER moved from 19.3% to 19.4%
and the stage looked like it did nothing.

The counts in the docstrings below are what was measured, so a later change
that reopens one of these holes has something concrete to fail against.
"""

from __future__ import annotations

from lecturelens.nlp.ocr_correction import (
    americanise,
    looks_like_a_word,
    only_inflection,
    starts_mid_word,
)

#: What the lecturer said, in the cases these guards were written for.
SPOKEN = {"premodern", "century", "self-sufficient", "labor", "colonizers",
          "smithfields", "agricultural", "global", "imported"}


# ------------------------------------------------- hyphenated compounds

def test_a_hyphenated_word_is_protected():
    """No dictionary stores compounds, so every hyphenated word on every
    board sailed past the guard into the fuzzy match. `Pre-modern` was
    rewritten to `Premodern` seven times in one lecture."""
    assert looks_like_a_word("Pre-modern", SPOKEN)
    assert looks_like_a_word("self-sufficiency", SPOKEN)
    assert looks_like_a_word("long-distance", set())


def test_a_hyphenated_fragment_is_not_protected_by_its_tail():
    """`th-century` must not protect itself on `century` alone - that
    fragment is the tokeniser's doing and the guard above it must not
    launder it into a word."""
    assert not looks_like_a_word("th-century", set())


def test_a_misread_compound_is_still_repairable():
    assert not looks_like_a_word("Pre-moden", set())


# ---------------------------------------------- fragments of longer words

def test_a_token_starting_mid_word_is_refused():
    r"""`_TOKEN` must begin with a letter, so "19th-century" is matched from
    the `t` and the "19" is left behind. The fuzzy match then found
    "century" and the stage wrote it in, deleting "19th" from the board."""
    text = "19th-century trade"
    assert starts_mid_word(text, text.index("th-century"))


def test_a_token_at_a_real_boundary_is_allowed():
    text = "the Centuary of trade"
    assert not starts_mid_word(text, text.index("Centuary"))
    assert not starts_mid_word("Centuary alone", 0)


# ------------------------------------------------------ British spellings

def test_a_british_spelling_is_recognised():
    """pyspellchecker ships a US word list, so `labour` and `colonisers`
    are not words to it. On a board written in British English and a
    transcript Americanised by the speech model, the stage became a
    spelling converter - against this module's own rule that the board's
    spelling is the deliberate one."""
    assert looks_like_a_word("Labour", set())
    assert looks_like_a_word("Colonisers", set())
    assert looks_like_a_word("centre", set())
    assert looks_like_a_word("analyse", set())


def test_americanise_offers_the_us_form():
    assert "labor" in americanise("labour")
    assert "colonizers" in americanise("colonisers")
    assert "center" in americanise("centre")
    assert "catalog" in americanise("catalogue")


def test_a_genuine_misreading_is_not_laundered_as_british():
    assert not looks_like_a_word("REFRIGEPATED", set())
    assert not looks_like_a_word("nechanically", set())


# ------------------------------------------------------------ inflection

def test_a_trailing_s_is_not_a_correction():
    """`Smithfield` became `Smithfields` because the lecturer said the
    plural. OCR that read nine of ten characters did not invent the
    tenth."""
    assert only_inflection("smithfield", "smithfields")
    assert only_inflection("ships", "ship")


def test_a_real_difference_is_not_an_inflection():
    assert not only_inflection("intrest", "interest")
    assert not only_inflection("happe", "happens")
    assert not only_inflection("globa", "global")


# ------------------------- the repairs that must survive all of the above

def test_every_genuine_repair_from_the_audit_still_passes_the_guards():
    """Sixteen real misreadings, taken from the same audit. A guard that
    stops these costs more than the damage it prevents."""
    repairs = ["Centuary", "agricultura", "globa", "MPORED", "REFRIGEPATED",
               "lships", "Intrest", "COLONTAL", "Vorker", "nechanically",
               "signific", "ctors", "essure", "rrying", "ocal", "alled"]
    for token in repairs:
        assert not looks_like_a_word(token, SPOKEN), token


def test_a_digit_before_a_token_is_not_always_a_fragment():
    r"""Testing any preceding digit also threw away `1MPORED` ->
    `IMPORTED` and `1NDI` -> `INDIA`. OCR turning `I` into `1` is one of
    its commonest errors, so the digit there is the misreading itself."""
    text = "1MPORED GOODS"
    assert not starts_mid_word(text, text.index("MPORED"))


def test_an_ordinal_tail_after_a_digit_is_a_fragment():
    for text, token in (("19th-century", "th-century"),
                        ("21st century", "st"),
                        ("2nd law", "nd"),
                        ("3rd case", "rd")):
        assert starts_mid_word(text, text.index(token)), text


def test_a_letter_before_a_token_is_always_a_fragment():
    text = "overlapping"
    assert starts_mid_word(text, 4)


# ------------------------------------------------ choosing among candidates

def _best(token, candidates, threshold=82):
    from rapidfuzz import fuzz, process

    from lecturelens.nlp.ocr_correction import best_candidate
    return best_candidate(token, sorted(candidates), threshold, process, fuzz)


def test_a_missing_prefix_is_preferred_over_a_scattered_match():
    """The board read "lation between focal length and radius of curvature"
    for "Relation". `lation` scores 85.7 against both `location` and
    `relation` - fuzz.ratio is symmetric and cannot tell a missing prefix
    from a scattered mismatch - so the first alphabetically won, and
    `location` was written into a sentence about focal length."""
    assert _best("lation", ["location", "relation"])[0] == "relation"


def test_the_other_truncations_from_the_same_board_still_resolve():
    """The candidates are the words the lecturer actually said near this
    frame, which is what makes the choice decidable at all."""
    spoken = ["called", "focal", "length", "mirror", "pole"]
    assert _best("alled", spoken)[0] == "called"
    assert _best("ocal", spoken)[0] == "focal"


def test_several_candidates_containing_the_token_stay_ambiguous():
    """`alled` is the tail of called, balled and walled alike, and nothing
    in the string can separate them. This is not a defect to fix here - it
    is why the candidate list is the lecture's own vocabulary rather than a
    dictionary, and a lecture on optics does not contain `balled`."""
    chosen = _best("alled", ["balled", "called", "walled"])[0]
    assert chosen in {"balled", "called", "walled"}


def test_nothing_above_the_threshold_returns_nothing():
    assert _best("qqqqqq", ["relation", "focal"]) is None


# ------------------------------------------- where the characters differ

def test_a_middle_insertion_is_not_an_ocr_error():
    r"""`lation` was matched to `location`, but the board said "**Re**lation
    between focal length and radius of curvature". OCR loses characters off
    the edge of a crop; it does not insert two into the middle of a word."""
    from lecturelens.nlp.ocr_correction import explained_by_a_lost_edge
    assert not explained_by_a_lost_edge("lation", "location")
    assert not explained_by_a_lost_edge("compe", "complex")


def test_a_lost_edge_is_an_ocr_error():
    from lecturelens.nlp.ocr_correction import explained_by_a_lost_edge
    for token, candidate in (("ocal", "focal"), ("ctors", "factors"),
                             ("AMERI".lower(), "america"),
                             ("essure", "pressure"), ("centu", "century"),
                             ("rrying", "carrying"), ("itain", "britain")):
        assert explained_by_a_lost_edge(token, candidate), (token, candidate)


def test_a_single_character_difference_needs_no_explanation():
    """A substitution or one dropped letter is ordinary OCR, wherever it
    falls - `Centuary`/`Century`, `Intrest`/`Interest`."""
    from lecturelens.nlp.ocr_correction import explained_by_a_lost_edge
    assert explained_by_a_lost_edge("centuary", "century")
    assert explained_by_a_lost_edge("intrest", "interest")
    assert explained_by_a_lost_edge("nechanically", "mechanically")


def test_the_threshold_cannot_do_this_job():
    """Raising the score cut-off was the obvious alternative and it does not
    separate them: `lation`/`location` and `essure`/`pressure` both score
    85.7, so any threshold that kills the first kills the second."""
    from rapidfuzz import fuzz
    assert round(fuzz.ratio("lation", "location"), 1) == round(
        fuzz.ratio("essure", "pressure"), 1)


# ----------------------------------------- what the CER number can measure

def _gold(tmp_path, entries):
    import json
    path = tmp_path / "gold.json"
    path.write_text(json.dumps({"video_id": "x", "transcriptions": entries}),
                    encoding="utf-8")
    return path


def _readings(tmp_path, before, after, fixes=1):
    import json
    path = tmp_path / "ocr_correct.json"
    path.write_text(json.dumps({"readings": [{
        "index": 0, "timestamp": 10.0,
        "text_content": after, "text_content_raw": before,
        "regions": [{"correction": {"changed": fixes}}],
    }]}), encoding="utf-8")
    return path


def test_a_restored_character_scores_as_an_error_against_the_visible_text():
    """Not a bug in the metric - the point of it. The visible-text reference
    isolates the reader from cropping and occlusion losses, and that is
    precisely why it cannot judge a stage whose job is to undo them."""
    import tempfile
    from pathlib import Path

    from lecturelens.evaluation.eval_ocr import evaluate_ocr

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        gold = _gold(tmp, [{"index": 0, "timestamp": 10.0,
                            "text": "ocal length"}])
        readings = _readings(tmp, "ocal length", "focal length")
        score = evaluate_ocr(gold, readings, text_only=True)
        assert score.cer_after > score.cer_before
        assert score.recovery is None


def test_the_slide_reference_credits_the_restoration():
    import tempfile
    from pathlib import Path

    from lecturelens.evaluation.eval_ocr import evaluate_ocr

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        gold = _gold(tmp, [{"index": 0, "timestamp": 10.0,
                            "text": "ocal length",
                            "slide_text": "focal length"}])
        readings = _readings(tmp, "ocal length", "focal length")
        score = evaluate_ocr(gold, readings, text_only=True)
        assert score.recovery is not None
        assert score.recovery.cer_after < score.recovery.cer_before
        assert score.recovery.boards_helped == 1


def test_corrections_are_counted_from_the_regions():
    """Read from the frame instead, this returned 0 for every board ever
    scored - while the table beside it showed boards helped and harmed by
    those same corrections."""
    from lecturelens.evaluation.eval_ocr import corrections_in
    assert corrections_in({"regions": [{"correction": {"changed": 2}},
                                       {"correction": {"changed": 3}}]}) == 5
    assert corrections_in({"correction": {"changed": 4}}) == 4
    assert corrections_in({"regions": []}) == 0
