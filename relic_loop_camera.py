"""Smooth, story-aware camera moves for Relic Loop vertical Shorts.

All movement is rendered locally with FFmpeg. Profiles deliberately combine
slow zooms, controlled pans, diagonal reveals and brief punch-ins; there are
no static-image fallbacks when a camera render fails.
"""
from __future__ import annotations

import math

FPS = 30
W = 576
H = 1024


def _ease(frame: str, frames: int) -> str:
    """Cosine smoothstep: zero velocity at the beginning and end of a move."""
    denominator = max(frames - 1, 1)
    return f"(0.5-0.5*cos({frame}/{denominator}*{math.pi:.12f}))"


def camera_filter(profile: str, frames: int) -> str:
    """Build a smooth zoom/pan filter with enough overscan to avoid blank edges."""
    if frames < 2:
        raise ValueError("Camera motion needs at least two frames")

    progress = _ease("on", frames)
    x_margin = "(iw-iw/zoom)"
    y_margin = "(ih-ih/zoom)"
    denominator = max(frames - 1, 1)
    oscillation = f"sin(on/{denominator}*6.28318530718)"

    if profile == "push_in":
        zoom = f"1.00+0.12*{progress}"
        x, y = f"{x_margin}/2", f"{y_margin}/2"
    elif profile == "pull_out":
        zoom = f"1.14-0.12*{progress}"
        x, y = f"{x_margin}/2", f"{y_margin}/2"
    elif profile == "pan_right":
        zoom = "1.10"
        x, y = f"{x_margin}*{progress}", f"{y_margin}/2"
    elif profile == "pan_left":
        zoom = "1.10"
        x, y = f"{x_margin}*(1-{progress})", f"{y_margin}/2"
    elif profile == "diagonal_right":
        zoom = f"1.05+0.08*{progress}"
        x, y = f"{x_margin}*{progress}", f"{y_margin}*(0.72-0.44*{progress})"
    elif profile == "diagonal_left":
        zoom = f"1.05+0.08*{progress}"
        x, y = f"{x_margin}*(1-{progress})", f"{y_margin}*(0.28+0.44*{progress})"
    elif profile == "punch_in":
        fast_progress = f"min(on/({denominator}*0.24),1)"
        fast_ease = f"(0.5-0.5*cos({fast_progress}*{math.pi:.12f}))"
        zoom = f"1.00+0.16*{fast_ease}"
        x, y = f"{x_margin}/2", f"{y_margin}/2"
    elif profile == "reveal":
        zoom = f"1.16-0.12*{progress}"
        x, y = f"{x_margin}*(0.82-0.64*{progress})", f"{y_margin}*(0.28+0.44*{progress})"
    elif profile == "handheld":
        zoom = f"1.05+0.025*{progress}"
        x = f"{x_margin}/2+0.025*{x_margin}*{oscillation}"
        y = f"{y_margin}/2+0.018*{y_margin}*sin(on/{denominator}*4.71238898038)"
    else:
        raise ValueError(f"Unknown camera profile: {profile}")

    return (
        f"scale=ceil(iw*1.30/2)*2:ceil(ih*1.30/2)*2,"
        f"zoompan=z='{zoom}':x='{x}':y='{y}':"
        f"d={frames}:s={W}x{H}:fps={FPS},format=yuv420p"
    )


def camera_profile(index: int, duration: float, action: str, mood: str) -> str:
    """Choose a move from the beat's action while preventing repetitive coverage."""
    text = f"{action} {mood}".lower()
    if any(word in text for word in ("reveal", "discover", "realize", "twist", "surprise")):
        return "reveal" if index % 2 else "pull_out"
    if any(word in text for word in ("run", "chase", "rush", "move", "walk", "drive", "escape", "cross")):
        return "pan_right" if index % 2 else "pan_left"
    if any(word in text for word in ("shock", "panic", "reaction", "confused", "angry", "excited", "freeze")):
        return "punch_in" if index % 2 else "push_in"
    if any(word in text for word in ("look", "watch", "notice", "wait", "think", "listen")):
        return "push_in" if index % 2 else "diagonal_right"
    if any(word in text for word in ("talk", "speak", "argue", "reply", "explain", "conversation")):
        return "push_in" if index % 2 else "pull_out"

    profiles = (
        "push_in", "pan_right", "pull_out", "diagonal_left",
        "pan_left", "punch_in", "diagonal_right", "handheld",
    )
    return profiles[(index - 1) % len(profiles)]


def camera_description(profile: str) -> str:
    descriptions = {
        "push_in": "smooth slow zoom toward the subject",
        "pull_out": "smooth zoom out to reveal more of the scene",
        "pan_right": "controlled left-to-right camera pan",
        "pan_left": "controlled right-to-left camera pan",
        "diagonal_right": "diagonal push and pan toward the right",
        "diagonal_left": "diagonal push and pan toward the left",
        "punch_in": "quick eased punch-in for a reaction or comic emphasis",
        "reveal": "zoom-out with a diagonal reveal of the scene",
        "handheld": "very subtle stabilized handheld drift",
    }
    return descriptions[profile]
