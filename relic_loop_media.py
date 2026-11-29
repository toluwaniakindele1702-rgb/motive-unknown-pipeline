#!/usr/bin/env python3
"""Local, deterministic camera motion and lightweight sound design for Relic Loop.

No camera website, browser automation, external sound library, or paid media API is
used. FFmpeg renders image motion; short sound cues are synthesized locally.
"""
from __future__ import annotations

import array
import math
import random
import re
import textwrap
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Sequence


def _run(command: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(
            f"Media command failed ({result.returncode}): {' '.join(command[:6])}; "
            f"{(result.stderr or '')[-1600:]}"
        )
    return result


def _motion_expression(index: int, frames: int, shot_type: str = "speaker_closeup") -> tuple[str, str, str, str]:
    """Choose camera motion that supports the dialogue coverage shot."""
    t = f"on/{max(1, frames - 1)}"
    if shot_type == "speaker_closeup":
        return ("speaker_punch_in", f"1.03+0.17*{t}", "(iw-iw/zoom)/2", "(ih-ih/zoom)/2")
    if shot_type == "reaction_closeup":
        return ("reaction_push_in", f"1.05+0.08*{t}", "(iw-iw/zoom)/2", "(ih-ih/zoom)/2")
    if shot_type == "over_shoulder":
        direction = "0.18+0.62*" if index % 2 == 0 else "0.82-0.62*"
        return ("over_shoulder_pan", "1.12", f"(iw-iw/zoom)*({direction}{t})", "(ih-ih/zoom)/2")
    if shot_type == "two_shot":
        return ("two_shot_reveal", f"1.12-0.04*{t}", "(iw-iw/zoom)/2", "(ih-ih/zoom)/2")
    if shot_type == "wide_action":
        return ("wide_action_reveal", f"1.10-0.04*{t}", f"(iw-iw/zoom)*(0.25+0.30*{t})", f"(ih-ih/zoom)*(0.62-0.24*{t})")
    presets = [
        ("gentle_push_in", f"1+0.11*{t}", "(iw-iw/zoom)/2", "(ih-ih/zoom)/2"),
        ("gentle_pull_out", f"1.14-0.10*{t}", "(iw-iw/zoom)/2", "(ih-ih/zoom)/2"),
        ("pan_left_to_right", "1.14", f"(iw-iw/zoom)*(0.16+0.68*{t})", "(ih-ih/zoom)/2"),
        ("pan_right_to_left", "1.14", f"(iw-iw/zoom)*(0.84-0.68*{t})", "(ih-ih/zoom)/2"),
        ("diagonal_reveal", f"1.08+0.08*{t}", f"(iw-iw/zoom)*(0.30+0.35*{t})", f"(ih-ih/zoom)*(0.66-0.32*{t})"),
    ]
    return presets[index % len(presets)]

def render_motion_video(
    images: Sequence[Path],
    durations: Sequence[float],
    output_path: Path,
    width: int = 576,
    height: int = 1024,
    fps: int = 30,
    shot_types: Sequence[str] | None = None,
) -> list[dict]:
    """Render each still as a real moving clip, then concatenate the clips."""
    if not images or len(images) != len(durations):
        raise ValueError("Camera motion requires matching non-empty image and duration lists")
    if shot_types is not None and len(shot_types) != len(images):
        raise ValueError("Camera motion shot types must match the image count")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for local camera motion rendering")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clip_dir = output_path.parent / "motion_clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    manifest = clip_dir / "clips.concat.txt"
    concat_lines: list[str] = []
    motion_report: list[dict] = []
    frame_counts = [max(2, round(max(0.25, float(seconds)) * fps)) for seconds in durations]
    target_frames = max(2, round(sum(max(0.25, float(seconds)) for seconds in durations) * fps))
    frame_counts[-1] = max(2, frame_counts[-1] + target_frames - sum(frame_counts))

    for index, (image, seconds) in enumerate(zip(images, durations)):
        seconds = max(0.25, float(seconds))
        frames = frame_counts[index]
        name, zoom, x_expr, y_expr = _motion_expression(index, frames, shot_types[index] if shot_types else "speaker_closeup")
        clip = clip_dir / f"scene_{index + 1:02d}.mp4"
        # Supersampling before zoompan reduces integer-pixel stepping. The
        # viewport is always cropped to the target aspect ratio before motion.
        vf = (
            f"scale={width * 2}:{height * 2}:force_original_aspect_ratio=increase,"
            f"crop={width * 2}:{height * 2},"
            f"zoompan=z='{zoom}':x='{x_expr}':y='{y_expr}':d=1:"
            f"s={width}x{height}:fps={fps},format=yuv420p"
        )
        _run([
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-loop", "1", "-framerate", str(fps), "-i", str(Path(image).resolve()),
            "-vf", vf, "-frames:v", str(frames), "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-r", str(fps), str(clip),
        ], timeout=max(90, int(seconds * 20)))
        if not clip.is_file() or clip.stat().st_size < 1000:
            raise RuntimeError(f"Camera motion render produced no usable clip for scene {index + 1}")
        escaped = str(clip.resolve()).replace("'", "'\\''")
        concat_lines.append(f"file '{escaped}'")
        motion_report.append({
            "scene": index + 1, "motion": name, "duration_seconds": round(frames / fps, 3),
            "frames": frames, "supersampling": "2x",
        })

    manifest.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    _run([
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(manifest),
        "-c", "copy", "-movflags", "+faststart", str(output_path),
    ], timeout=180)
    if not output_path.is_file() or output_path.stat().st_size < 1_000:
        raise RuntimeError("Camera motion clips could not be assembled")
    return motion_report


def _synthesize_effect(kind: str, sample_rate: int = 48000) -> array.array:
    """Create a short, quiet, non-verbal sound cue as signed 16-bit PCM."""
    duration = {"whoosh": 0.42, "pop": 0.22, "chime": 0.62}.get(kind, 0.35)
    count = int(sample_rate * duration)
    samples = array.array("h")
    rng = random.Random(1907 + len(kind))
    previous_noise = 0.0
    for i in range(count):
        t = i / sample_rate
        p = i / max(1, count - 1)
        if kind == "whoosh":
            noise = rng.uniform(-1.0, 1.0)
            filtered = noise - previous_noise * 0.72
            previous_noise = noise
            envelope = math.sin(math.pi * p) ** 1.7
            value = filtered * envelope * 0.12
        elif kind == "pop":
            low = math.sin(2 * math.pi * (105 - 48 * p) * t) * math.exp(-8 * p)
            click = math.sin(2 * math.pi * 1150 * t) * math.exp(-65 * p)
            value = (low * 0.13 + click * 0.035)
        else:
            envelope = math.exp(-4.2 * p)
            tone = (
                math.sin(2 * math.pi * 880 * t)
                + 0.62 * math.sin(2 * math.pi * 1174.66 * t)
                + 0.32 * math.sin(2 * math.pi * 1568 * t)
            ) / 1.94
            value = tone * envelope * 0.095
        # Gentle edge fades prevent clicks at cue boundaries.
        fade = min(1.0, p * 30, (1.0 - p) * 35)
        value *= max(0.0, fade)
        samples.append(max(-32767, min(32767, int(value * 32767))))
    return samples


def build_sound_effect_track(
    beats: Sequence[str],
    durations: Sequence[float],
    output_path: Path,
    sample_rate: int = 48000,
) -> list[dict]:
    """Synthesize story-aware accents for the hook, comic turns and final payoff."""
    if len(beats) != len(durations) or not beats:
        raise ValueError("Sound design requires matching non-empty beat and duration lists")
    total_seconds = sum(max(0.0, float(x)) for x in durations)
    total_samples = max(1, int(math.ceil(total_seconds * sample_rate)))
    mix = array.array("h", [0]) * total_samples

    # The opening gets a quick whoosh. Distinct absurd reveals, reversals and
    # punchline words receive a quiet pop/chime near the end of their spoken beat.
    reveal_pattern = re.compile(
        r"\b(reveal(?:ed)?|secret|truth|realiz(?:e|ed)|finally|discovered|"
        r"found out|turns out|actually|except|unless)\b", re.I)
    punch_pattern = re.compile(
        r"\b(suddenly|instead|refuses?|sells?|charged|auditioning|backwards|"
        r"protection|quantum|existential|poetry|telegram|vending machine|"
        r"time machine|crumpet|toaster|coupon|crumbs|cat|lawyer)\b", re.I)

    cue_candidates: list[tuple[float, str, int, int]] = []
    elapsed = 0.0
    for index, (beat, seconds) in enumerate(zip(beats, durations)):
        seconds = max(0.0, float(seconds))
        text = str(beat).lower()
        kind = None
        priority = 0
        if index == 0:
            kind, priority = "whoosh", 3
        if reveal_pattern.search(text):
            kind, priority = "chime", 2
        elif punch_pattern.search(text) or "!" in text or "?" in text:
            kind, priority = "pop", 1
        # Land the cue close to the comic word/button, not at the start of a line.
        cue_time = elapsed + max(0.08, seconds * (0.76 if index else 0.06))
        if kind:
            cue_candidates.append((cue_time, kind, index + 1, priority))
        elapsed += seconds

    # Preserve a clear accent on the final button, even if it has no trigger word.
    if total_seconds > 8:
        cue_candidates.append((max(0.0, total_seconds - 0.42), "chime", len(beats), 4))

    selected: list[tuple[float, str, int]] = []
    for cue_time, kind, scene, priority in sorted(cue_candidates, key=lambda x: (x[0], -x[3])):
        if scene == len(beats):
            # Final payoff is mandatory; replace a nearby non-final cue if needed.
            selected = [cue for cue in selected if cue[2] != len(beats)]
            selected.append((cue_time, "chime", scene))
            continue
        if len(selected) >= 4:
            continue
        if selected and cue_time - selected[-1][0] < 2.4:
            continue
        selected.append((cue_time, kind, scene))

    cue_report = []
    for cue_time, kind, scene in selected:
        effect = _synthesize_effect(kind, sample_rate)
        start_sample = min(total_samples, int(cue_time * sample_rate))
        for offset, sample in enumerate(effect):
            target = start_sample + offset
            if target >= total_samples:
                break
            mixed = int(mix[target]) + int(sample * 0.78)
            mix[target] = max(-32767, min(32767, mixed))
        cue_report.append({"scene": scene, "time_seconds": round(cue_time, 2),
                           "effect": kind, "level": "subtle", "purpose":
                           "opening_hook" if scene == 1 else
                           "final_payoff" if scene == len(beats) else "comic_beat"})

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array("h", mix)
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(output_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return cue_report

def self_test() -> None:
    """Render a tiny moving clip and WAV offline to catch broken media wiring."""
    for index in range(5):
        name, zoom, x, y = _motion_expression(index, 30)
        assert name and zoom and x and y
    cue = _synthesize_effect("chime")
    assert len(cue) > 1000 and max(cue) > 0
    with tempfile.TemporaryDirectory(prefix="relic-loop-media-test-") as folder:
        root = Path(folder)
        still = root / "test.png"
        _run([
            shutil.which("ffmpeg") or "ffmpeg", "-nostdin", "-hide_banner",
            "-loglevel", "error", "-y", "-f", "lavfi", "-i",
            "color=c=0x456789:s=288x512", "-frames:v", "1", str(still),
        ])
        rendered = root / "motion.mp4"
        report = render_motion_video([still], [0.6], rendered, width=144, height=256, fps=15)
        assert rendered.is_file() and report[0]["motion"] == "speaker_punch_in"
        wav_path = root / "sfx.wav"
        cues = build_sound_effect_track(["A mysterious letter appeared.", "The secret was revealed."],
                                        [0.6, 0.6], wav_path)
        assert wav_path.is_file() and wav_path.stat().st_size > 1000 and cues
        music_path = root / "music.wav"
        music = build_background_music_track([0.6, 0.6], music_path, mood="mysterious")
        assert music_path.is_file() and music_path.stat().st_size > 1000
        captions_path = root / "captions.srt"
        captions = write_word_level_captions([
            {"start": 0.0, "end": 0.2, "text": "A"},
            {"start": 0.2, "end": 0.4, "text": "secret"}
        ], captions_path, audio_duration=0.6)
        assert captions_path.is_file() and captions["caption_cues"] == 2
        assert captions["words_per_caption"] == 1 and not captions["burned_into_video"]
        assert "-->" in captions_path.read_text(encoding="utf-8")
    print("Relic Loop local motion/audio self-test passed")

def build_background_music_track(
    durations: Sequence[float],
    output_path: Path,
    mood: str = "playful",
    sample_rate: int = 48000,
) -> dict:
    """Create a gentle, original instrumental bed; no stock track or external API."""
    if not durations or any(float(x) <= 0 for x in durations):
        raise ValueError("Background music requires positive scene durations")
    total = sum(float(x) for x in durations)
    count = max(1, int(math.ceil(total * sample_rate)))
    # Soft triad progression; playful stories use a brighter major palette.
    progressions = {
        "playful": [(261.63, 329.63, 392.00), (293.66, 369.99, 440.00),
                    (329.63, 392.00, 493.88), (261.63, 329.63, 392.00)],
        "mysterious": [(220.00, 261.63, 329.63), (196.00, 233.08, 293.66),
                       (220.00, 261.63, 311.13), (196.00, 233.08, 293.66)],
        "warm": [(261.63, 329.63, 392.00), (349.23, 440.00, 523.25),
                 (293.66, 369.99, 440.00), (261.63, 329.63, 392.00)],
        "emotional": [(220.00, 261.63, 329.63), (174.61, 220.00, 261.63),
                      (196.00, 246.94, 293.66), (220.00, 261.63, 329.63)],
    }
    chords = progressions.get(mood, progressions["playful"])
    samples = array.array("h")
    fade_in = max(1, int(sample_rate * 0.8))
    fade_out = max(1, int(sample_rate * 1.8))
    for i in range(count):
        t = i / sample_rate
        chord_index = min(3, int(t / max(0.01, total / 4)))
        chord = chords[chord_index]
        # Very soft layered sine pads, with slow modulation to avoid a static beep.
        pad = sum(math.sin(2 * math.pi * f * t) for f in chord) / 3
        shimmer = math.sin(2 * math.pi * (chord[1] * 2) * t) * 0.08
        envelope = min(1.0, i / fade_in, (count - i) / fade_out)
        value = (pad * 0.72 + shimmer) * envelope * 0.12
        samples.append(max(-32767, min(32767, int(value * 32767))))
    pcm = array.array("h", samples)
    if sys.byteorder != "little":
        pcm.byteswap()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return {"mood": mood, "duration_seconds": round(total, 2),
            "source": "locally_synthesized_original_music", "target_level": "very_low_under_narration"}


def write_scene_captions(beats: Sequence[str], durations: Sequence[float], output_path: Path) -> dict:
    """Write readable, sentence-aware SRT captions synchronized to scene timing."""
    if not beats or len(beats) != len(durations):
        raise ValueError("Captions require matching non-empty beat and duration lists")
    def stamp(seconds: float) -> str:
        ms = max(0, round(seconds * 1000))
        hours, ms = divmod(ms, 3_600_000)
        minutes, ms = divmod(ms, 60_000)
        secs, ms = divmod(ms, 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"
    entries, cursor = [], 0.0
    for idx, (beat, seconds) in enumerate(zip(beats, durations), 1):
        clean = re.sub(r"\s+", " ", str(beat)).strip()
        if not clean:
            cursor += float(seconds); continue
        # Keep each caption concise and split long narration beats into readable cards.
        words = clean.split()
        chunks = [" ".join(words[i:i + 9]) for i in range(0, len(words), 9)]
        span = float(seconds) / max(1, len(chunks))
        for chunk in chunks:
            start, end = cursor, cursor + span
            entries.append(f"{len(entries)+1}\n{stamp(start)} --> {stamp(end)}\n{chunk}\n")
            cursor = end
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(entries), encoding="utf-8")
    return {"caption_cues": len(entries), "format": "srt",
            "max_words_per_caption": 9, "synchronized_to_scene_timing": True}


def write_word_level_captions(word_cues: Sequence[dict], output_path: Path,
                              audio_duration: float | None = None) -> dict:
    """Write one word per timed SRT cue, using speech-synthesis word boundaries."""
    def stamp(seconds: float) -> str:
        ms = max(0, round(seconds * 1000))
        hours, ms = divmod(ms, 3_600_000)
        minutes, ms = divmod(ms, 60_000)
        secs, ms = divmod(ms, 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"
    cues = []
    for item in word_cues:
        try:
            start = max(0.0, float(item["start"]))
            end = max(start + 0.06, float(item["end"]))
            word = re.sub(r"\s+", " ", str(item["text"])).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if word:
            cues.append((start, end, word))
    if not cues:
        raise ValueError("No speech word-boundary timings were supplied for captions")
    if audio_duration:
        cues = [(s, min(e, audio_duration), w) for s, e, w in cues if s < audio_duration]
    entries = []
    for index, (start, end, word) in enumerate(cues, 1):
        entries.append(f"{index}\n{stamp(start)} --> {stamp(end)}\n{word}\n")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(entries), encoding="utf-8")
    return {"caption_cues": len(entries), "format": "srt", "words_per_caption": 1,
            "timing_source": "Edge TTS word-boundary events", "burned_into_video": False}


if __name__ == "__main__":
    self_test()
