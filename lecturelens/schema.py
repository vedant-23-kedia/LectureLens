"""Shared data types that flow between pipeline stages.

The audio branch produces these in order:

    TranscriptSegment   raw caption chunk or ASR segment, as ingested
    TimedWord           one word with its own start/end, the unit cleaning works on
    Sentence            a cleaned sentence, timed from its first and last word
    Section             a run of sentences covering one topic

Keeping words as the atomic unit is what lets cleaning rewrite the text
(dropping fillers, adding punctuation, re-splitting sentences) without ever
guessing a timestamp: a sentence's time is always read back off the words that
survived into it.

All of these are JSON round-trippable so the cache can hold them.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Iterable


@dataclass
class TranscriptSegment:
    """A chunk of transcript exactly as the source gave it to us."""

    text: str
    start: float
    end: float
    source: str = "unknown"          # youtube_captions | whisper | vtt | srt | txt
    confidence: float = 1.0
    words: list["TimedWord"] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        data = asdict(self)
        data["words"] = [w.to_dict() for w in self.words]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "TranscriptSegment":
        data = dict(data)
        data["words"] = [TimedWord.from_dict(w) for w in data.get("words", [])]
        return cls(**data)


@dataclass
class TimedWord:
    """One word and the span of video it was spoken in.

    `exact` records whether the timing came from the source (Whisper word
    timestamps) or was interpolated across a caption chunk. Later phases care:
    interpolated times are only good to within a chunk, so they should not be
    used for tight audio-visual alignment without slack.
    """

    text: str
    start: float
    end: float
    exact: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TimedWord":
        return cls(**data)


@dataclass
class Sentence:
    """A cleaned sentence with the discourse label the Phase 4 router assigns."""

    text: str
    start: float
    end: float
    index: int = 0
    label: str | None = None          # filled by the transcript router (Phase 4)
    label_confidence: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Sentence":
        return cls(**data)


@dataclass
class Section:
    """One topic segment of the lecture: the unit notes and quizzes are built on."""

    index: int
    start: float
    end: float
    sentences: list[Sentence] = field(default_factory=list)
    title: str | None = None
    keywords: list[str] = field(default_factory=list)
    board_items: list[dict] = field(default_factory=list)   # attached in Phase 5
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)

    @property
    def timestamp(self) -> str:
        """Start time as H:MM:SS / M:SS, for chapter links and note headings."""
        return format_timestamp(self.start)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["timestamp"] = self.timestamp
        data["duration"] = self.duration
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Section":
        data = {k: v for k, v in data.items() if k not in ("timestamp", "duration")}
        data["sentences"] = [Sentence.from_dict(s) for s in data.get("sentences", [])]
        return cls(**data)


def format_timestamp(seconds: float) -> str:
    """Seconds -> 'M:SS', or 'H:MM:SS' once the lecture passes an hour."""
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def youtube_link(video_id: str, seconds: float) -> str:
    """A deep link back into the lecture at this moment."""
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"


def dump(items: Iterable[Any]) -> list[dict]:
    """Serialise a list of schema objects for the cache."""
    return [item.to_dict() for item in items]
