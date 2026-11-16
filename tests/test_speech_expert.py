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
