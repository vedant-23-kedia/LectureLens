"""Tests for the ExpertOutput / Expert contract."""

import pytest

from lecturelens.experts.base import Expert, ExpertOutput


def make_output(**overrides) -> ExpertOutput:
    kwargs = dict(
        modality="speech",
        content="the derivative of x squared is two x",
        confidence=0.9,
        start=10.0,
        end=14.5,
    )
    kwargs.update(overrides)
    return ExpertOutput(**kwargs)


def test_duration_and_defaults():
    out = make_output()
    assert out.duration == pytest.approx(4.5)
    assert out.meta == {}


@pytest.mark.parametrize(
    "overrides",
    [
        {"modality": "interpretive_dance"},
        {"confidence": 1.4},
        {"confidence": -0.1},
        {"start": 20.0, "end": 5.0},
    ],
)
def test_invalid_outputs_are_rejected(overrides):
    with pytest.raises(ValueError):
        make_output(**overrides)


@pytest.mark.parametrize(
    "window,expected",
    [
        ((0.0, 10.0), False),   # ends exactly where the output starts
        ((0.0, 11.0), True),    # partial overlap at the start
        ((12.0, 13.0), True),   # window inside the output
        ((14.5, 20.0), False),  # starts exactly where the output ends
        ((15.0, 20.0), False),
    ],
)
def test_overlaps_is_half_open(window, expected):
    assert make_output().overlaps(*window) is expected


def test_round_trip_through_dict():
    out = make_output(meta={"segment_id": 3})
    assert ExpertOutput.from_dict(out.to_dict()) == out


def test_expert_requires_process():
    with pytest.raises(TypeError):
        Expert()  # abstract


def test_process_batch_defaults_to_one_at_a_time():
    class EchoExpert(Expert):
        name = "echo"
        modality = "text"

        def process(self, item):
            return ExpertOutput(
                modality="text", content=item, confidence=1.0, start=0.0, end=1.0
            )

    outputs = EchoExpert().process_batch(["a", "b", "c"])
    assert [o.content for o in outputs] == ["a", "b", "c"]
