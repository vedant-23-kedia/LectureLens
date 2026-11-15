"""Tests for the LLM provider client and the LLM summariser.

No test here makes a network call. What is worth testing is not that Groq can
answer - that is Groq's job - but everything around it: that a missing key
degrades one comparison instead of breaking the pipeline, that a rate limit is
retried while a bad key is not, and above all that a summary produced by
TextRank is never reported as an LLM's, because that single mislabelling would
quietly corrupt the Phase 8 comparison this exists to produce.
"""

from __future__ import annotations

import pytest

from lecturelens import llm_client
from lecturelens.experts.notes import (
    LLM_SYSTEM,
    llm_prompt,
    strip_preamble,
    summarise_llm,
)


class FakeConfig:
    def __init__(self, **values):
        self.values = {"llm.provider": "groq",
                       "llm.model": "llama-3.3-70b-versatile",
                       "llm.temperature": 0.2, "llm.max_tokens": 2048,
                       "llm.timeout_seconds": 60}
        self.values.update(values)

    def get(self, key, default=None):
        return self.values.get(key, default)


class Status(Exception):
    """An exception carrying an HTTP status, as the SDK's errors do."""

    def __init__(self, status_code):
        super().__init__(f"http {status_code}")
        self.status_code = status_code


# --------------------------------------------------------------- availability

def test_no_provider_means_unavailable():
    assert llm_client.available(FakeConfig(**{"llm.provider": "none"})) is False


def test_no_config_at_all_means_unavailable():
    assert llm_client.available(None) is False


def test_a_provider_without_a_key_is_not_available(monkeypatch):
    """The normal state of a fresh clone, and not an error."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm_client.available(FakeConfig()) is False


def test_a_provider_with_a_key_is_available(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    assert llm_client.available(FakeConfig()) is True


def test_the_provider_name_is_normalised():
    assert llm_client.provider_name(FakeConfig(**{"llm.provider": " GROQ "})) == "groq"


# ------------------------------------------------------------------ complete

def test_complete_returns_none_without_a_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm_client.complete("hi", config=FakeConfig()) is None


def test_complete_raises_when_the_caller_requires_it(monkeypatch):
    """For a caller whose whole job is the LLM, silence is a wrong answer."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(llm_client.LLMUnavailable):
        llm_client.complete("hi", config=FakeConfig(), required=True)


def test_complete_passes_the_prompt_and_returns_the_text(monkeypatch):
    seen = {}
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(llm_client, "_groq_complete",
                        lambda prompt, system, config, key:
                        seen.update(prompt=prompt, system=system, key=key)
                        or "  a summary  ")
    out = llm_client.complete("the transcript", system="be brief",
                              config=FakeConfig())
    assert out == "a summary"
    assert seen["prompt"] == "the transcript"
    assert seen["system"] == "be brief"
    assert seen["key"] == "gsk_test"


def test_an_unimplemented_provider_is_reported_not_guessed(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert llm_client.complete(
        "hi", config=FakeConfig(**{"llm.provider": "gemini"})) is None


def test_an_empty_completion_counts_as_no_answer(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(llm_client, "_groq_complete",
                        lambda *a, **k: "   ")
    assert llm_client.complete("hi", config=FakeConfig()) is None


# -------------------------------------------------------------- the retrying

def test_a_rate_limit_is_retried():
    """Groq's free tier allows about 30 requests a minute and a lecture is a
    dozen sections, so a burst can legitimately hit the limit."""
    assert llm_client._should_retry(Status(429)) is True


def test_a_provider_fault_is_retried():
    assert llm_client._should_retry(Status(503)) is True


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_a_fault_of_ours_is_not_retried(status):
    """A bad key or a malformed request will fail identically every time, and
    retrying only burns the day's quota."""
    assert llm_client._should_retry(Status(status)) is False


def test_a_rate_limited_call_succeeds_on_a_later_attempt(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    attempts = {"n": 0}

    def flaky(prompt, system, config, key):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise Status(429)
        return "got there"

    monkeypatch.setattr(llm_client, "_groq_complete", flaky)
    out = llm_client.complete("hi", config=FakeConfig(), sleep=lambda s: None)
    assert out == "got there"
    assert attempts["n"] == 3


def test_retrying_gives_up_rather_than_looping(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    attempts = {"n": 0}

    def always_limited(prompt, system, config, key):
        attempts["n"] += 1
        raise Status(429)

    monkeypatch.setattr(llm_client, "_groq_complete", always_limited)
    assert llm_client.complete("hi", config=FakeConfig(),
                               sleep=lambda s: None) is None
    assert attempts["n"] == len(llm_client.RETRY_AFTER) + 1


def test_a_bad_key_is_tried_exactly_once(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "wrong")
    attempts = {"n": 0}

    def unauthorised(prompt, system, config, key):
        attempts["n"] += 1
        raise Status(401)

    monkeypatch.setattr(llm_client, "_groq_complete", unauthorised)
    assert llm_client.complete("hi", config=FakeConfig(),
                               sleep=lambda s: None) is None
    assert attempts["n"] == 1


# ----------------------------------------------------------- the prompt

def test_the_prompt_keeps_the_two_modalities_apart():
    """The whole point of this summariser in the comparison is that it sees
    the board as well as the speech, so the model has to be told which is
    which rather than handed one concatenated blob."""
    prompt = llm_prompt("she explained refraction", "n1 sin t1 = n2 sin t2")
    assert "she explained refraction" in prompt
    assert "n1 sin t1 = n2 sin t2" in prompt
    assert prompt.index("lecturer said") < prompt.index("on the board")


def test_the_board_is_labelled_as_ocr_output():
    """So recognition errors are read past rather than reproduced as if the
    lecturer had said them."""
    assert "OCR" in llm_prompt("spoken", "b0ard t3xt")


def test_a_section_with_no_board_says_so():
    """Rather than leaving the model to guess why the block is missing."""
    prompt = llm_prompt("spoken words", "   ")
    assert "Nothing legible" in prompt


def test_the_system_prompt_forbids_inventing_content():
    lowered = LLM_SYSTEM.lower()
    assert "do not add" in lowered
    assert "only what you are given" in lowered


# ------------------------------------------------------- the summariser

def test_the_summariser_is_silent_without_a_config():
    assert summarise_llm("text", "board", None) == ""


def test_the_summariser_is_silent_without_a_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert summarise_llm("text", "board", FakeConfig()) == ""


def test_the_summariser_returns_the_model_text(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(llm_client, "_groq_complete",
                        lambda *a, **k: "Refraction bends light.")
    assert summarise_llm("x", "y", FakeConfig()) == "Refraction bends light."


@pytest.mark.parametrize("raw, expected", [
    ("Here is a summary of the section: Light bends.", "Light bends."),
    ("Here's a brief summary: Light bends.", "Light bends."),
    ("Summary: Light bends.", "Light bends."),
    ("In this section, light bends.", "light bends."),
    ('"Light bends."', "Light bends."),
    ("Light bends.", "Light bends."),
])
def test_a_models_preamble_is_stripped(raw, expected):
    """Models open with 'Here is a summary' however firmly told not to, and
    that sentence would otherwise be scored as part of the notes."""
    assert strip_preamble(raw) == expected


def test_stripping_never_empties_a_summary():
    """A summary that is nothing but a preamble is still better returned than
    turned into an empty string the caller would read as a failure."""
    assert strip_preamble("Summary:") == "Summary:"


def test_a_failed_llm_summary_is_reported_as_the_summariser_that_ran(monkeypatch):
    """The one mislabelling that would corrupt the Phase 8 comparison: a
    TextRank summary recorded as an LLM's."""
    from lecturelens.experts.notes import NotesExpert

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    expert = NotesExpert(summariser="llm", config=FakeConfig())
    text = ("A convex lens converges parallel rays to its focus. "
            "The focal length is half the radius of curvature. "
            "A concave lens diverges them instead.")
    summary, used = expert.summarise(text, board="")

    assert summary
    assert used == "textrank"


def test_a_successful_llm_summary_is_labelled_llm(monkeypatch):
    from lecturelens.experts.notes import NotesExpert

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(llm_client, "_groq_complete",
                        lambda *a, **k: "A convex lens converges light.")
    expert = NotesExpert(summariser="llm", config=FakeConfig())
    summary, used = expert.summarise("some speech", board="f = R/2")

    assert used == "llm"
    assert summary == "A convex lens converges light."
