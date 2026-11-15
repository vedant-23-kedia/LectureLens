"""Check that live capture can actually hear and see this machine.

Live mode is the one part of the pipeline that depends on hardware: a
loopback-capable audio device and a grabbable screen. Everything around those
two drivers is tested, but no test can prove that `soundcard` returns this
machine's output rather than silence - only running it can.

The useful thing to know is that **the drivers cannot tell a real class from
any other sound**. A loopback captures whatever the speakers are playing, so
playing a lecture on YouTube in a browser exercises exactly the code path a
live Zoom or Meet class uses. There is no need to wait for a real class to find
out whether this works.

So: start any audio playing, then run

    python scripts/check_live_devices.py

It records a few seconds, reports whether that was sound or silence, grabs one
screenshot, and says what it found. Thirty seconds, no models loaded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: Below this RMS a recording is indistinguishable from a muted device. Chosen
#: well under speech level but above the noise floor of a silent loopback.
SILENCE_RMS = 1e-4


def check_audio(seconds: float, device: str | None) -> tuple[str, str]:
    """-> ("ok" | "silent" | "broken", what to tell the reader).

    "silent" is deliberately not a failure. The device opening and returning
    the right number of samples is most of what this checks; whether those
    samples carry signal depends on whether anything was playing, which is the
    reader's business and not a fault in the code.
    """
    import numpy as np

    try:
        from lecturelens.ingestion.live import LoopbackAudio
    except ImportError as exc:
        return "broken", f"soundcard is not installed ({exc})"

    try:
        source = LoopbackAudio(device=device)
    except Exception as exc:                           # noqa: BLE001
        return "broken", (
            f"could not open a loopback device: {type(exc).__name__}: {exc}\n"
            "      On Windows this usually means no output device is active - "
            "plug in headphones or enable the speakers and retry."
        )

    try:
        print(f"  recording {seconds:.0f}s of system audio...")
        samples = source.record(seconds)
    except Exception as exc:                           # noqa: BLE001
        return "broken", f"recording failed: {type(exc).__name__}: {exc}"
    finally:
        source.close()

    if samples.size == 0:
        return "broken", "the device returned no samples at all"

    rms = float(np.sqrt(np.mean(np.square(samples))))
    peak = float(np.max(np.abs(samples)))
    detail = f"{samples.size} samples, RMS {rms:.5f}, peak {peak:.3f}"

    if rms < SILENCE_RMS:
        return "silent", (
            f"the device opened and recorded, but captured silence ({detail}).\n"
            "      That is the correct result with nothing playing, so the "
            "driver itself is fine.\n"
            "      Play a video and run this again to confirm signal arrives. "
            "If it stays silent\n"
            "      while sound is audibly playing, the loopback has the wrong "
            "device: use\n"
            "      --list-devices and pass --audio-device <name>."
        )
    return "ok", f"heard audio ({detail})"


def check_screen(monitor: int, save_to: Path | None) -> tuple[bool, str]:
    try:
        from lecturelens.ingestion.live import MonitorScreen
    except ImportError as exc:
        return False, f"mss is not installed ({exc})"

    try:
        source = MonitorScreen(monitor)
        frame = source.grab()
        source.close()
    except Exception as exc:                           # noqa: BLE001
        return False, (
            f"could not grab the screen: {type(exc).__name__}: {exc}\n"
            "      A headless machine or a remote session with no console "
            "cannot be captured; record the class and run the normal pipeline "
            "on the file instead."
        )

    height, width = frame.shape[:2]
    import numpy as np

    if float(np.std(frame)) < 1.0:
        return False, (
            f"grabbed a {width}x{height} frame, but it is a flat colour - "
            "the screen is probably locked or asleep."
        )

    note = f"captured a {width}x{height} screenshot"
    if save_to:
        import cv2

        save_to.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_to), frame)
        note += f", saved to {save_to}"
    return True, note


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--audio-device", default=None,
                        help="loopback device name; default is the default speaker")
    parser.add_argument("--save-screenshot", default=None,
                        help="write the test screenshot here so you can look at it")
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args(argv)

    if args.list_devices:
        import soundcard

        print("Loopback-capable inputs:")
        for mic in soundcard.all_microphones(include_loopback=True):
            print(f"  {mic.name}")
        print(f"\nDefault speaker: {soundcard.default_speaker().name}")
        return 0

    print("Checking what live mode can hear and see.\n"
          "Start some audio playing first - a lecture on YouTube is a fine "
          "stand-in for a class,\nbecause a loopback cannot tell them apart.\n")

    shot = Path(args.save_screenshot) if args.save_screenshot else None
    audio, audio_note = check_audio(args.seconds, args.audio_device)
    marks = {"ok": "OK  ", "silent": "HUSH", "broken": "FAIL"}
    print(f"  audio   {marks[audio]} {audio_note}")
    screen_ok, screen_note = check_screen(args.monitor, shot)
    print(f"  screen  {'OK  ' if screen_ok else 'FAIL'} {screen_note}")

    print()
    if audio == "ok" and screen_ok:
        print("Both drivers work and the audio one carried real signal. Live "
              "mode can capture\nthis machine:\n"
              "  python -m lecturelens.live_runner --id test-class --minutes 5")
        return 0
    if audio == "silent" and screen_ok:
        # Not a failure: the drivers are what is under test here, and both
        # worked. Reporting this as broken would send someone debugging a
        # sound library when all that happened is that nothing was playing.
        print("Both drivers work. The audio one recorded silence only because "
              "nothing was playing;\nplay something and run this again to "
              "finish the check.")
        return 0
    print("Live capture does not work on this machine as configured. Try "
          "--list-devices to see\nwhat else is available. If the audio driver "
          "cannot be made to work at all, record the\nclass and run the normal "
          "pipeline on the recording.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
