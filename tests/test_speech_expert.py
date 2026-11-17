"""Tests for the speech expert's setup decisions.

Whisper itself is not run here - transcribing real audio would make the suite
slow and network-dependent. What is tested is the choice made before it runs,
because getting that wrong is silent: the model still works, it just takes
several times longer, and nothing in the output says so.
"""

# ------------------------------------------------------- the compute type

def test_int8_becomes_float16_on_a_gpu():
    """The config ships int8 because the default device is the CPU.

    On CUDA int8 has no fast path and runs several times slower than float16.
    Nothing switched it, so a 35-minute lecture spent eleven minutes
    transcribing on a GPU that should manage it in two - while the config's
    own comment claimed "float16 on GPU".
    """
    from lecturelens.experts.speech import SpeechExpert

    expert = SpeechExpert(device="cuda", compute_type="int8")
    assert expert.compute_type == "int8", "the setting itself is unchanged"
    assert _resolved(expert) == "float16"


def test_float16_becomes_int8_on_a_cpu():
    from lecturelens.experts.speech import SpeechExpert

    assert _resolved(SpeechExpert(device="cpu", compute_type="float16")) == "int8"


def test_an_explicit_choice_is_left_alone_on_its_own_device():
    from lecturelens.experts.speech import SpeechExpert

    assert _resolved(SpeechExpert(device="cuda", compute_type="float32")) == "float32"
    assert _resolved(SpeechExpert(device="cpu", compute_type="int8")) == "int8"


def _resolved(expert) -> str:
    """The compute type the expert would hand to WhisperModel.

    Resolved by running `_load` against a stub, so the test reads the real
    decision rather than a copy of it that could drift.
    """
    import sys
    import types

    seen = {}

    class StubModel:
        def __init__(self, size, device=None, compute_type=None):
            seen["compute_type"] = compute_type

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = StubModel
    original = sys.modules.get("faster_whisper")
    sys.modules["faster_whisper"] = module
    try:
        expert.model          # the lazy loader is a property, not a method
    finally:
        if original is not None:
            sys.modules["faster_whisper"] = original
        else:
            sys.modules.pop("faster_whisper", None)
    return seen["compute_type"]


# ------------------------------------------------- translating to English

def _transcribe_call(expert, language_detected="hi"):
    """Run process() against a stub and return the kwargs Whisper was given."""
    import sys
    import types

    seen = {}

    class Info:
        language = language_detected
        language_probability = 0.99
        duration = 10.0

    class StubModel:
        def __init__(self, size, device=None, compute_type=None):
            seen["model_size"] = size

        def transcribe(self, audio, **kwargs):
            seen.update(kwargs)
            return iter(()), Info()

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = StubModel
    original = sys.modules.get("faster_whisper")
    sys.modules["faster_whisper"] = module
    try:
        import numpy as np

        import lecturelens.experts.speech as speech
        real_decode = speech.decode_audio
        speech.decode_audio = lambda *a, **k: np.zeros(16000, dtype="float32")
        try:
            out = expert.process(__file__)      # any existing path
        finally:
            speech.decode_audio = real_decode
    finally:
        if original is not None:
            sys.modules["faster_whisper"] = original
        else:
            sys.modules.pop("faster_whisper", None)
    return seen, out


def test_translation_asks_whisper_for_the_translate_task():
    from lecturelens.experts.speech import SpeechExpert

    seen, _ = _transcribe_call(SpeechExpert(translate=True))
    assert seen["task"] == "translate"


def test_translation_lets_whisper_detect_the_language():
    """Pinning language="en" on Hindi audio is how a lecture came back as
    fluent English-shaped nonsense: the model forces the words it knows onto
    speech it was never meant to hear."""
    from lecturelens.experts.speech import SpeechExpert

    seen, _ = _transcribe_call(SpeechExpert(translate=True, language="en"))
    assert seen["language"] is None


def test_an_english_only_checkpoint_is_swapped_for_a_multilingual_one():
    """`.en` models were trained on English alone. Asked to translate they do
    not error, so the swap cannot be left to whoever edits the config."""
    from lecturelens.experts.speech import SpeechExpert

    seen, _ = _transcribe_call(
        SpeechExpert(model_size="small.en", translate=True,
                     multilingual_model="small"))
    assert seen["model_size"] == "small"


def test_without_translation_the_configured_model_is_used():
    from lecturelens.experts.speech import SpeechExpert

    seen, _ = _transcribe_call(SpeechExpert(model_size="small.en"))
    assert seen["model_size"] == "small.en"
    assert seen["task"] == "transcribe"
    assert seen["language"] == "en"


def test_a_translated_transcript_says_so():
    """Exam hints are published verbatim, and an evaluation number computed
    from a translation is not the same claim as one from a transcript."""
    from lecturelens.experts.speech import SpeechExpert

    _seen, out = _transcribe_call(SpeechExpert(translate=True),
                                  language_detected="hi")
    assert out.meta["translated"] is True
    assert out.meta["source_language"] == "hi"
    assert out.meta["task"] == "translate"


def test_english_audio_under_translation_is_not_marked_translated():
    """Whisper translates into English whatever the source, so English in is
    simply transcribed - calling that a translation would be false."""
    from lecturelens.experts.speech import SpeechExpert

    _seen, out = _transcribe_call(SpeechExpert(translate=True),
                                  language_detected="en")
    assert out.meta["translated"] is False
    assert out.meta["source_language"] == "en"
