


"""Generating a synthetic lecture video with known ground truth.

Testing keyframe extraction on a real lecture can only ever be eyeballed: we do
not know when the board "really" changed. Here we build the video ourselves, so
the exact moments the board changes are known and extraction can be scored.

The synthetic lecture imitates what makes the real problem hard:

- writing **accumulates** within a board state, so the fullest view is the last
  moment before a change - which is what the extractor must pick
- the board is **wiped** between states, so the moment after a change is nearly
  blank and picking the wrong side of the boundary is visibly wrong
- a **lecturer** moves across the board continuously, so an extractor that
  looks at raw pixel difference fires on motion rather than content
- the board is **dark with light writing**, like a real blackboard, so polarity
  handling is exercised
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BOARD_COLOR = (45, 55, 45)      # dark green, like a chalkboard
CHALK_COLOR = (235, 240, 235)
ROOM_COLOR = (90, 85, 80)
PERSON_COLOR = (30, 30, 120)

# Board occupies the middle of the frame, with room visible around it.
BOARD_BOX = (80, 40, 560, 300)   # x0, y0, x1, y1 in a 640x360 frame


def make_lecture_video(
    path: str | Path,
    width: int = 640,
    height: int = 360,
    fps: int = 10,
    state_duration: float = 12.0,
    states: int = 4,
    lines_per_state: int = 4,
    with_person: bool = True,
) -> tuple[Path, list[float]]:
    """Write a synthetic lecture. Returns (path, change_timestamps).

    `change_timestamps` are the moments the board is wiped - the ground truth
    the extractor is scored against.
    """
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("could not open a VideoWriter; is the codec available?")

    x0, y0, x1, y1 = BOARD_BOX
    total_frames = int(states * state_duration * fps)
    changes: list[float] = []

    try:
        for frame_index in range(total_frames):
            timestamp = frame_index / fps
            state = min(states - 1, int(timestamp / state_duration))
            progress = (timestamp - state * state_duration) / state_duration

            if state > 0 and abs(timestamp - state * state_duration) < 1e-9:
                changes.append(timestamp)

            frame = np.full((height, width, 3), ROOM_COLOR, dtype=np.uint8)
            frame[y0:y1, x0:x1] = BOARD_COLOR

            # Writing accumulates through the state: more lines as it goes on.
            lines_written = int(progress * lines_per_state) + 1
            for line in range(min(lines_written, lines_per_state)):
                y = y0 + 45 + line * 55
                # Different text per state so states are genuinely dissimilar.
                text = f"state {state} line {line}: " + "x" * (6 + 3 * line)
                cv2.putText(
                    frame, text, (x0 + 25, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, CHALK_COLOR, 2, cv2.LINE_AA,
                )

            if with_person:
                # A lecturer pacing back and forth in front of the board.
                centre = int(
                    x0 + 60 + (x1 - x0 - 160) * (0.5 + 0.5 * np.sin(timestamp * 1.3))
                )
                cv2.rectangle(
                    frame, (centre - 28, y0 + 60), (centre + 28, y1 - 5),
                    PERSON_COLOR, -1,
                )
                cv2.circle(frame, (centre, y0 + 40), 22, PERSON_COLOR, -1)

            writer.write(frame)
    finally:
        writer.release()

    return path, changes
