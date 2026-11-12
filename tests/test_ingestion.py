"""Tests for ingestion: URL handling, file classification, transcript parsing."""

import pytest

from lecturelens.experts.speech import CaptionExpert, logprob_to_confidence
from lecturelens.ingestion import upload, youtube
from lecturelens.schema import TranscriptSegment, format_timestamp, youtube_link


# ------------------------------------------------------------------- youtube

@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=OgbBtDCNELA",
        "https://youtu.be/OgbBtDCNELA",
        "https://www.youtube.com/watch?v=OgbBtDCNELA&list=PLx&index=2",
    ],
)
def test_youtube_urls_are_recognised(url):
    assert youtube.is_youtube_url(url)
    assert youtube.extract_video_id(url) == "OgbBtDCNELA"


@pytest.mark.parametrize("source", ["lecture.mp4", "C:/videos/x.mkv", "notes.txt"])
def test_local_paths_are_not_youtube_urls(source):
    assert not youtube.is_youtube_url(source)


def test_extract_video_id_rejects_a_non_url():
    with pytest.raises(ValueError):
        youtube.extract_video_id("lecture.mp4")


def test_caption_artefacts_are_stripped():
    assert youtube._clean_caption_text("[Music] hello") == "hello"
    assert youtube._clean_caption_text(">> so today") == "so today"
    assert youtube._clean_caption_text("two\nlines  here") == "two lines here"


def test_overlapping_captions_are_repaired():
    segments = [
        TranscriptSegment(text="first line", start=0.0, end=5.0, source="c"),
        TranscriptSegment(text="second line", start=3.0, end=8.0, source="c"),
    ]
    fixed = youtube._repair_overlaps(segments)
    assert fixed[0].end == pytest.approx(3.0), "must not overlap the next cue"
    assert all(s.end > s.start for s in fixed)


def test_zero_duration_captions_get_a_reading_rate_estimate():
    segments = [TranscriptSegment(text="a b c d e", start=10.0, end=10.0, source="c")]
    fixed = youtube._repair_overlaps(segments)
    assert fixed[0].end > fixed[0].start


# -------------------------------------------------------------------- uploads

@pytest.mark.parametrize(
    "name,expected",
    [
        ("a.mp4", "video"), ("a.MKV", "video"), ("a.webm", "video"),
        ("a.wav", "audio"), ("a.mp3", "audio"),
        ("a.vtt", "transcript"), ("a.srt", "transcript"), ("a.txt", "transcript"),
    ],
)
def test_file_classification(name, expected):
    assert upload.classify(name) == expected


def test_unsupported_extension_is_rejected():
    with pytest.raises(ValueError):
        upload.classify("slides.pptx")


VTT = """WEBVTT

00:00:01.000 --> 00:00:04.500
so today we look at <c>the</c> chain rule

00:00:04.500 --> 00:00:08.000
which says d by dx of f of g of x
"""


def test_vtt_parsing(tmp_path):
    path = tmp_path / "lecture.vtt"
    path.write_text(VTT, encoding="utf-8")
    segments = upload.parse_transcript_file(path)

    assert len(segments) == 2
    assert segments[0].start == pytest.approx(1.0)
    assert segments[0].end == pytest.approx(4.5)
    assert "<c>" not in segments[0].text, "inline karaoke tags must be stripped"
    assert segments[0].text == "so today we look at the chain rule"
    assert segments[1].source == "vtt"


SRT = """1
00:00:02,000 --> 00:00:05,000
the integral of x

2
00:00:05,000 --> 00:00:09,000
is x squared over two
"""


def test_srt_parsing(tmp_path):
    path = tmp_path / "lecture.srt"
    path.write_text(SRT, encoding="utf-8")
    segments = upload.parse_transcript_file(path)

    assert [s.text for s in segments] == [
        "the integral of x", "is x squared over two"
    ]
    assert segments[0].start == pytest.approx(2.0)
    assert segments[1].end == pytest.approx(9.0)


def test_rolling_duplicate_cues_are_deduped(tmp_path):
    rolling = """WEBVTT

00:00:01.000 --> 00:00:02.000
the chain rule

00:00:02.000 --> 00:00:03.000
the chain rule says
"""
    path = tmp_path / "rolling.vtt"
    path.write_text(rolling, encoding="utf-8")
    segments = upload.parse_transcript_file(path)
    assert len(segments) == 1
    assert segments[0].text == "the chain rule says"


def test_txt_transcript_gets_estimated_timings_and_low_confidence(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("first paragraph here\n\nsecond paragraph here", encoding="utf-8")
    segments = upload.parse_transcript_file(path)

    assert len(segments) == 2
    assert segments[0].start == 0.0
    assert segments[1].start == pytest.approx(segments[0].end)
    assert segments[0].confidence < 0.6, "invented timings must report low confidence"


def test_empty_transcript_is_rejected(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(ValueError):
        upload.parse_transcript_file(path)


# --------------------------------------------------------------- speech expert

def test_logprob_maps_into_the_unit_interval():
    assert logprob_to_confidence(0.0) == pytest.approx(1.0)
    assert logprob_to_confidence(-5.0) == 0.0
    assert 0.0 < logprob_to_confidence(-0.3) < 1.0
    # monotonic: a better decode must not score lower
    assert logprob_to_confidence(-0.1) > logprob_to_confidence(-0.8)


def test_caption_expert_wraps_segments_in_the_expert_interface():
    segments = [
        TranscriptSegment(text="one", start=0.0, end=2.0, source="vtt", confidence=0.8),
        TranscriptSegment(text="two", start=2.0, end=4.0, source="vtt", confidence=0.6),
    ]
    out = CaptionExpert().process(segments)

    assert out.modality == "speech"
    assert out.content == "one two"
    assert out.start == 0.0 and out.end == 4.0
    assert out.confidence == pytest.approx(0.7)
    assert len(out.meta["segments"]) == 2


def test_caption_expert_rejects_empty_input():
    with pytest.raises(ValueError):
        CaptionExpert().process([])


# ------------------------------------------------------------------- helpers

@pytest.mark.parametrize(
    "seconds,expected",
    [(0, "0:00"), (9, "0:09"), (65, "1:05"), (600, "10:00"), (3661, "1:01:01")],
)
def test_timestamp_formatting(seconds, expected):
    assert format_timestamp(seconds) == expected


def test_youtube_link_points_at_the_moment():
    assert youtube_link("OgbBtDCNELA", 125.7) == (
        "https://www.youtube.com/watch?v=OgbBtDCNELA&t=125s"
    )
