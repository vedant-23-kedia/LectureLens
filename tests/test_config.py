"""Tests for config loading and the per-video cache."""

import pytest

from lecturelens.cache import Cache, video_id_for
from lecturelens.config import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_config_loads_and_has_every_phase_section(cfg):
    for section in [
        "paths",
        "runtime",
        "speech",
        "cleaning",
        "segmentation",
        "keyframes",
        "board_preprocess",
        "board_router",
        "transcript_router",
        "ocr",
        "ocr_correction",
        "fusion",
        "notes",
        "quiz",
        "concept_map",
        "llm",
        "evaluation",
    ]:
        assert isinstance(cfg.section(section), dict), section


def test_dotted_lookup_and_defaults(cfg):
    assert cfg.get("keyframes.ssim_threshold") == pytest.approx(0.85)
    assert cfg.get("nope.not_here", "fallback") == "fallback"
    with pytest.raises(KeyError):
        cfg.get("nope.not_here")


def test_router_labels_match_the_brief(cfg):
    assert cfg.get("board_router.labels") == [
        "printed",
        "handwriting",
        "equation",
        "diagram",
    ]
    # The brief's five discourse classes must all be present and keep their
    # names, because the pipeline acts on them by name: off-topic is filtered,
    # exam hints are highlighted.
    transcript_labels = cfg.get("transcript_router.labels")
    for label in ("definition", "example", "derivation", "exam_hint", "off_topic"):
        assert label in transcript_labels

    # Plus one background class, and this is a deliberate departure from the
    # brief rather than drift. Phase 4 must tag *every* sentence, and most
    # lecture speech is none of the five - it is ordinary exposition. With only
    # five labels that speech has to be called a definition or a derivation,
    # which floods the classes that matter and leaves "filter off-topic,
    # highlight exam hints" meaning nothing.
    background = cfg.get("transcript_router.background_label")
    assert background == "explanation"
    assert background in transcript_labels
    assert len(transcript_labels) == 6
    # Every board-router label needs a zero-shot prompt for the CLIP v1 router.
    prompts = cfg.section("board_router")["prompts"]
    assert set(prompts) == set(cfg.get("board_router.labels"))


def walk(node, path=""):
    """Yield (dotted_path, leaf_value) for every leaf in a nested config."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from walk(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from walk(value, f"{path}[{i}]")
    else:
        yield path, node


def test_config_holds_no_secrets(cfg):
    """API keys live in .env only. Guard against pasting one into config.yaml.

    Keys are checked for credential-shaped names and string values for known key
    prefixes. Note `max_tokens` is a legitimate key, so a bare "token" substring
    search over the whole file gives false positives.
    """
    bad_key_markers = ["api_key", "apikey", "secret", "password", "credential"]
    bad_value_prefixes = ["sk-", "gsk_", "aiza", "hf_"]

    for dotted, value in walk(cfg.data):
        leaf = dotted.rsplit(".", 1)[-1].lower()
        for marker in bad_key_markers:
            assert marker not in leaf, f"credential-shaped key in config.yaml: {dotted}"
        if isinstance(value, str):
            lowered = value.lower()
            for prefix in bad_value_prefixes:
                assert not lowered.startswith(prefix), (
                    f"possible API key as the value of {dotted}"
                )


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
    ],
)
def test_youtube_urls_share_one_video_id(url):
    assert video_id_for(url) == "dQw4w9WgXcQ"


def test_local_files_get_distinct_ids(tmp_path):
    a = tmp_path / "one" / "lecture.mp4"
    b = tmp_path / "two" / "lecture.mp4"
    a.parent.mkdir()
    b.parent.mkdir()
    id_a, id_b = video_id_for(str(a)), video_id_for(str(b))
    assert id_a != id_b
    assert id_a.startswith("lecture-")
    assert video_id_for(str(a)) == id_a  # stable across calls


def test_cache_round_trip(tmp_path):
    cache = Cache(tmp_path, "vid123")
    assert not cache.has("segment")

    cache.save("segment", {"sections": [{"start": 0, "end": 60}]})
    assert cache.has("segment")
    assert cache.load("segment")["sections"][0]["end"] == 60

    frames = cache.artifact_dir("keyframes")
    assert frames.is_dir()

    cache.clear("segment")
    assert not cache.has("segment")


def test_disabled_cache_writes_nothing(tmp_path):
    cache = Cache(tmp_path, "vid123", enabled=False)
    assert cache.save("segment", {"x": 1}) is None
    assert not cache.has("segment")
