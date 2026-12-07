#!/usr/bin/env python3
"""Independent Relic Loop video producer: Creative AI -> images -> voice -> MP4 -> QA.

No YouTube API, OAuth, publishing, or legacy production imports are used here.
Raphael is attempted when a session is configured; Cloudflare FLUX.2 is fallback.
"""
from __future__ import annotations
import asyncio, json, os, re, shutil, subprocess, tempfile, time
from pathlib import Path
from typing import Any
import requests
from PIL import Image
from io import BytesIO

from creative_ai import CreativeBrief, QualityFeedback, generate_story, create_visual_brief, generate_scene_image
from creative_ai_image_generator import inspect_image
from quality_ai import build_client_from_env, review_submission
from story_quality_gate import run_story_gate
from maintenance_ai import propose_repair, validate_patch_in_sandbox as maintenance_ai_validate
from relic_loop_media import (render_motion_video, build_sound_effect_track, build_background_music_track, write_word_level_captions)
from quality_ai_media import inspect_audio, inspect_media_files, cloudflare_config

ROOT = Path(__file__).resolve().parent
OUT_ROOT = Path(os.getenv("RELIC_LOOP_OUTPUT_DIR", ROOT / "relic_loop_output")).resolve()
IMAGE_MODEL = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b")
WIDTH, HEIGHT = 576, 1024
MAX_SCENES = 12
MIN_SCENES = 10
HOOK_STYLES = ("curiosity gap", "in-medias-res action", "mystery reveal", "emotional contradiction", "unexpected reversal")

def _run(cmd: list[str], timeout: int = 240) -> subprocess.CompletedProcess:
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd[:5])}; {(result.stderr or '')[-1800:]}")
    return result

def _image_has_visible_text(path: Path) -> tuple[bool, list[str]]:
    """Conservative OCR gate for text/speech-bubble contamination in generated art."""
    if not shutil.which("tesseract"):
        raise RuntimeError("Tesseract is required for the zero-text image gate; refusing uninspected generated art")
    result = subprocess.run(
        ["tesseract", str(path), "stdout", "--psm", "11", "tsv"],
        capture_output=True, text=True, timeout=35, check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"OCR validation failed for {path.name}: {(result.stderr or '')[-500:]}")
    findings = []
    for row in result.stdout.splitlines()[1:]:
        fields = row.split("\t")
        if len(fields) < 12:
            continue
        token = re.sub(r"[^A-Za-z0-9]", "", fields[11].strip())
        try:
            confidence = float(fields[10])
        except (TypeError, ValueError):
            confidence = -1
        if token and len(token) >= 3 and confidence >= 62:
            findings.append(f"{token}:{confidence:.0f}")
    return len(findings) >= 2, findings[:10]

def split_story_into_scenes(narration: str, count: int = 10) -> list[str]:
    """Split narration at sentence boundaries into balanced visual story beats."""
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", narration.strip()) if x.strip()]
    if len(sentences) < 5:
        # Narration can be perfectly valid while using only a few long sentences.
        # First try natural clause boundaries; if there still are not five beats,
        # split by balanced word ranges so story generation never fails solely
        # because its punctuation produced too few sentence boundaries.
        clauses = [x.strip() for x in re.split(r"(?<=[,;:—])\s+", narration.strip()) if x.strip()]
        if len(clauses) >= 5:
            sentences = clauses
        else:
            words = narration.split()
            if len(words) < 5:
                raise ValueError("Narration needs at least five words for visual storyboarding")
            target_count = max(5, min(MAX_SCENES, count, len(words)))
            beats = []
            start = 0
            for index in range(target_count):
                end = round((index + 1) * len(words) / target_count)
                beats.append(" ".join(words[start:end]))
                start = end
            return [beat for beat in beats if beat]
    target_count = max(5, min(MAX_SCENES, count, len(sentences)))
    # Partition the ordered sentences into exactly target_count non-empty groups.
    # The former rolling-threshold loop could consume too many sentences in an
    # early group and leave fewer than five groups, even when five+ sentences
    # were available. Reserve at least one sentence for every remaining group.
    beats: list[str] = []
    sentence_index = 0
    for group_index in range(target_count):
        groups_left = target_count - group_index
        sentences_left = len(sentences) - sentence_index
        if groups_left == 1:
            end_index = len(sentences)
        else:
            remaining_word_count = sum(len(x.split()) for x in sentences[sentence_index:])
            target_words = remaining_word_count / groups_left
            end_index = sentence_index
            group_words = 0
            max_end = len(sentences) - (groups_left - 1)
            while end_index < max_end:
                next_words = len(sentences[end_index].split())
                if end_index > sentence_index and group_words >= target_words:
                    break
                group_words += next_words
                end_index += 1
                if group_words >= target_words:
                    break
            end_index = max(sentence_index + 1, min(end_index, max_end))
        beats.append(" ".join(sentences[sentence_index:end_index]))
        sentence_index = end_index
    if len(beats) != target_count or any(not beat.strip() for beat in beats):
        raise ValueError("Could not partition narration into non-empty visual beats")
    return beats

def _cloudflare_image(prompt: str, refs: list[tuple[str, bytes, str]] | None = None) -> bytes:
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = (os.getenv("CLOUDFLARE_API_TOKEN") or os.getenv("CLOUDFLARE_AUTH_TOKEN") or "").strip()
    if not account or not token:
        raise RuntimeError("Cloudflare image fallback requires CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{IMAGE_MODEL}"
    form: dict[str, Any] = {"prompt": (None, prompt), "width": (None, str(WIDTH)), "height": (None, str(HEIGHT))}
    for i, (name, blob, mime) in enumerate((refs or [])[:3]):
        with Image.open(BytesIO(blob)) as im:
            im = im.convert("RGB"); im.thumbnail((511, 511), Image.Resampling.LANCZOS)
            buf = BytesIO(); im.save(buf, format="JPEG", quality=88)
        form[f"input_image_{i}"] = (f"reference_{i}.jpg", buf.getvalue(), "image/jpeg")
    response = None
    for attempt in range(1, 4):
        try:
            response = requests.post(
                url, headers={"Authorization": f"Bearer {token}"},
                files=form, timeout=(20, 180),
            )
        except requests.exceptions.RequestException as exc:
            if attempt == 3:
                raise RuntimeError(
                    f"Cloudflare image request failed after {attempt} attempts: {type(exc).__name__}: {exc}"
                ) from exc
            delay = min(20, 4 * attempt)
            print(f"[IMAGE PROVIDER] Cloudflare network error; retrying in {delay}s ({attempt}/3)")
            time.sleep(delay)
            continue

        if response.ok:
            break
        body = response.text[:1000]
        lower_body = body.lower()
        if response.status_code == 429 and any(
            marker in lower_body for marker in ("daily free allocation", "quota exceeded", "neuron quota")
        ):
            raise RuntimeError(
                "Cloudflare image quota is exhausted; retrying cannot restore account quota: " + body
            )
        transient = response.status_code == 429 or response.status_code >= 500
        if not transient or attempt == 3:
            raise RuntimeError(
                f"Cloudflare image API HTTP {response.status_code} after {attempt} attempt(s): {body}"
            )
        retry_after = response.headers.get("retry-after", "")
        try:
            delay = min(30, max(2, float(retry_after)))
        except (TypeError, ValueError):
            delay = min(20, 4 * attempt)
        print(f"[IMAGE PROVIDER] Cloudflare HTTP {response.status_code}; retrying in {delay:g}s ({attempt}/3)")
        time.sleep(delay)

    if response is None or not response.ok:
        raise RuntimeError("Cloudflare image request ended without a successful response")
    content_type = response.headers.get("content-type", "")
    if "image/" in content_type:
        blob = response.content
    else:
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError("Cloudflare returned a non-image, non-JSON success response") from exc
        result = payload.get("result") or {}
        blob = result.get("image")
        if isinstance(blob, str):
            import base64
            try:
                blob = base64.b64decode(blob, validate=True)
            except Exception as exc:
                raise RuntimeError("Cloudflare returned invalid base64 image bytes") from exc
        if not isinstance(blob, bytes):
            raise RuntimeError("Cloudflare returned no image bytes")
    if len(blob) < 2048:
        raise RuntimeError("Cloudflare returned an empty or undersized image")
    return blob

def _safe_moderation_retry_prompt(prompt: str, generic: bool = False) -> str:
    """Reframe a flagged beat as a neutral, family-friendly cartoon prompt."""
    def field(label: str, fallback: str) -> str:
        match = re.search(rf"^{re.escape(label)}:\s*(.+)$", prompt, re.M)
        return match.group(1).strip()[:900] if match else fallback
    character = field("CANONICAL CHARACTER LOCK", "one consistent expressive stickman in a charcoal hoodie and dark trousers")
    beat = ("the protagonist reacts with a surprised, playful expression to an everyday situation"
            if generic else field("EXACT NARRATION MOMENT",
                                  "the protagonist reacts to an amusing everyday misunderstanding"))
    setting = field("SETTING", "a simple everyday location")
    return (
        "Create one harmless, family-friendly 2D cartoon illustration in vertical 9:16. "
        f"Keep this exact character design consistent: {character}. "
        f"Show this lighthearted everyday comic moment: {beat}. "
        f"Location: {setting}. "
        "Use a clear expressive pose, readable face, clean bold outlines, coherent illustrated "
        "background and simple cinematic lighting. Keep the scene lighthearted and suitable "
        "for a broad audience. No text, captions, logos or watermarks. "
        "One frame only; preserve the same outfit and proportions."
    )

def image_provider(prompt: str, refs=None) -> bytes:
    """Try Raphael, Cloudflare with bounded retries, then Raphael once more."""
    raphael_enabled = os.getenv("RELIC_LOOP_USE_RAPHAEL", "1").lower() not in {"0", "false", "no"}
    session_path = os.getenv("RAPHAEL_STORAGE_STATE", "").strip()
    session_json = os.getenv("RAPHAEL_STORAGE_STATE_JSON", "").strip()
    raphael_configured = bool(raphael_enabled and (
        session_json or (session_path and Path(session_path).is_file())
    ))
    raphael_first_error = None
    if raphael_configured:
        try:
            from raphael_browser import generate as raphael_generate
            blob = raphael_generate(prompt, refs)
            if inspect_image(blob).valid:
                print("[IMAGE PROVIDER] Raphael generated an accepted image")
                return blob
            raise RuntimeError("Raphael image failed technical inspection")
        except Exception as exc:
            raphael_first_error = exc
            print(f"[IMAGE PROVIDER] Raphael first attempt failed; trying Cloudflare: {type(exc).__name__}: {exc}")
    else:
        print("[IMAGE PROVIDER] Raphael session not configured; using Cloudflare fallback")

    cloudflare_error = None
    try:
        try:
            blob = _cloudflare_image(prompt, refs)
        except RuntimeError as exc:
            message = str(exc).lower()
            if "3030" not in message and "flagged" not in message:
                raise
            print("[IMAGE PROVIDER] Cloudflare flagged this prompt/reference combination; retrying a neutral reformulation without reference images")
            try:
                blob = _cloudflare_image(_safe_moderation_retry_prompt(prompt), None)
            except RuntimeError as retry_error:
                retry_message = str(retry_error).lower()
                if "3030" not in retry_message and "flagged" not in retry_message:
                    raise
                print("[IMAGE PROVIDER] Beat-specific retry was also flagged; using a generic safe reaction frame for this beat")
                blob = _cloudflare_image(_safe_moderation_retry_prompt(prompt, generic=True), None)
        if not inspect_image(blob).valid:
            raise RuntimeError("Cloudflare image failed technical inspection")
        print("[IMAGE PROVIDER] Cloudflare generated an accepted image")
        return blob
    except Exception as exc:
        cloudflare_error = exc
        if not raphael_configured:
            raise

    # A transient website/browser failure or exhausted Cloudflare quota may
    # affect only one provider attempt. Give the primary provider one fresh
    # browser attempt before abandoning this dialogue frame.
    try:
        from raphael_browser import generate as raphael_generate
        print("[IMAGE PROVIDER] Cloudflare failed; retrying primary Raphael provider once")
        blob = raphael_generate(prompt, refs)
        if inspect_image(blob).valid:
            print("[IMAGE PROVIDER] Raphael retry generated an accepted image")
            return blob
        raise RuntimeError("Raphael retry image failed technical inspection")
    except Exception as retry_error:
        first = f"{type(raphael_first_error).__name__}: {raphael_first_error}" if raphael_first_error else "not attempted"
        raise RuntimeError(
            "Both image providers failed. "
            f"Raphael first attempt: {first}; "
            f"Cloudflare: {type(cloudflare_error).__name__}: {cloudflare_error}; "
            f"Raphael retry: {type(retry_error).__name__}: {retry_error}"
        ) from cloudflare_error

def _estimated_word_timings(text: str, duration: float) -> list[dict]:
    """Build conservative caption timings when Edge TTS omits WordBoundary events."""
    words = re.findall(r"\S+", text)
    if not words or duration <= 0:
        return []
    weights = [max(1, len(re.sub(r"[^\w']", "", word))) for word in words]
    total = sum(weights)
    cursor = 0.0
    cues = []
    for index, (word, weight) in enumerate(zip(words, weights)):
        end = duration if index == len(words) - 1 else cursor + duration * weight / total
        cues.append({"start": cursor, "end": end, "text": word})
        cursor = end
    return cues


def _qwen_text_chunks(text: str, max_chars: int = 560) -> list[str]:
    """Split narration at sentence/word boundaries under Qwen's 600-char API limit."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
        pieces: list[str] = []
        piece = ""
        for word in words:
            candidate = f"{piece} {word}".strip()
            if len(candidate) > max_chars:
                if piece:
                    pieces.append(piece)
                piece = word
            else:
                piece = candidate
        if piece:
            pieces.append(piece)
        for part in pieces:
            candidate = f"{current} {part}".strip()
            if len(candidate) > max_chars and current:
                chunks.append(current)
                current = part
            else:
                current = candidate
    if current:
        chunks.append(current)
    return chunks


def _synthesize_qwen_audio(text: str, target: Path, api_key: str) -> tuple[str, list[dict]]:
    """Generate narration with Qwen3-TTS Flash using the English male Ryan voice."""
    import wave

    endpoint = "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
    chunks = _qwen_text_chunks(text)
    if not chunks:
        raise RuntimeError("Qwen received empty narration.")
    temp_paths: list[Path] = []
    try:
        for index, chunk in enumerate(chunks):
            response = requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": "qwen3-tts-flash",
                      "input": {"text": chunk, "voice": "Ryan", "language_type": "English"}},
                timeout=180,
            )
            if not response.ok:
                raise RuntimeError(f"Qwen TTS HTTP {response.status_code}: {response.text[:900]}")
            payload = response.json()
            audio_url = (payload.get("output") or {}).get("audio", {}).get("url")
            if not audio_url:
                raise RuntimeError(f"Qwen TTS response contained no audio URL: {str(payload)[:700]}")
            audio_response = requests.get(audio_url, timeout=180)
            if not audio_response.ok or not audio_response.content.startswith(b"RIFF"):
                raise RuntimeError(f"Qwen audio download failed: HTTP {audio_response.status_code}")
            part_path = target.with_name(f"{target.stem}.qwen-part-{index}.wav")
            part_path.write_bytes(audio_response.content)
            temp_paths.append(part_path)

        if len(temp_paths) == 1:
            target.write_bytes(temp_paths[0].read_bytes())
        else:
            with wave.open(str(temp_paths[0]), "rb") as first:
                params = first.getparams()
                frames = [first.readframes(first.getnframes())]
            for part_path in temp_paths[1:]:
                with wave.open(str(part_path), "rb") as part:
                    if part.getparams()[:3] != params[:3] or part.getparams()[4:] != params[4:]:
                        raise RuntimeError("Qwen returned incompatible WAV formats across narration chunks.")
                    frames.append(part.readframes(part.getnframes()))
            with wave.open(str(target), "wb") as output:
                output.setparams(params)
                for frame_data in frames:
                    output.writeframes(frame_data)

        duration = _duration(target)
        cues = _estimated_word_timings(text, duration)
        if not cues:
            raise RuntimeError("Qwen audio was generated but caption timings could not be built.")
        print(f"[VOICE] Qwen3-TTS generated narration with male Ryan voice; {len(chunks)} chunk(s), {duration:.2f}s")
        return "Qwen3-TTS (Ryan, male)", cues
    finally:
        for part_path in temp_paths:
            try:
                part_path.unlink(missing_ok=True)
            except OSError:
                pass


def _write_ffmpeg_concat_manifest(segment_paths: list[Path], manifest_path: Path) -> None:
    """Write one valid FFmpeg concat-demuxer entry per line."""
    entries = [f"file '{path.as_posix()}'" for path in segment_paths]
    if not entries:
        raise ValueError("Cannot create an FFmpeg concat manifest without audio segments")
    manifest_path.write_text(chr(10).join(entries) + chr(10), encoding="utf-8")


async def _synthesize_voice(dialogue: list[dict], characters: list[dict], target: Path) -> tuple[str, list[dict], dict]:
    """Synthesize every character turn with a distinct, stable voice and delivery."""
    import sys
    import tempfile
    original_path = list(sys.path)
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != ROOT]
    try:
        import edge_tts
    finally:
        sys.path[:] = original_path

    # Keep voice identity stable within a story: each named character gets a
    # different voice, rate and pitch. The first two profiles are deliberately
    # far apart so dialogue cannot collapse into one narrator-like sound.
    profiles = [
        {"voice": "en-US-GuyNeural", "rate": "-4%", "pitch": "-12Hz", "style": "low, calm, dry and confident"},
        {"voice": "en-US-JennyNeural", "rate": "+5%", "pitch": "+12Hz", "style": "brighter, quicker and expressive"},
        {"voice": "en-US-DavisNeural", "rate": "+8%", "pitch": "+4Hz", "style": "playful, energetic and slightly cheeky"},
    ]
    if len(characters) < 2:
        raise RuntimeError("Multi-character voice synthesis requires at least two story characters")
    character_names = [str(c.get("name", "")).strip() for c in characters if str(c.get("name", "")).strip()]
    if len(character_names) < 2:
        raise RuntimeError("Could not identify at least two named characters for distinct voices")
    voice_map = {name.lower(): profiles[i % len(profiles)] for i, name in enumerate(character_names)}
    target.parent.mkdir(parents=True, exist_ok=True)
    cues: list[dict] = []
    offset = 0.0
    temp_dir = Path(tempfile.mkdtemp(prefix="relic-character-voices-", dir=str(target.parent)))
    segment_paths: list[Path] = []
    voice_log = {}
    try:
        for index, turn in enumerate(dialogue, 1):
            speaker = str(turn.get("speaker", "")).strip()
            text = str(turn.get("line", "")).strip()
            profile = voice_map.get(speaker.lower())
            if not profile or not text:
                raise RuntimeError(f"Dialogue turn {index} has no valid speaker voice or spoken line")
            segment = temp_dir / f"turn_{index:03d}.mp3"
            stream_cues = []
            communicate = edge_tts.Communicate(text, profile["voice"], rate=profile["rate"], pitch=profile["pitch"])
            with open(segment, "wb") as audio_file:
                async for event in communicate.stream():
                    if event.get("type") == "audio":
                        audio_file.write(event.get("data", b""))
                    elif event.get("type") == "WordBoundary":
                        begin = float(event.get("offset", 0)) / 10_000_000
                        length = float(event.get("duration", 0)) / 10_000_000
                        stream_cues.append({"start": begin, "end": begin + length, "text": event.get("text", "")})
            if not segment.is_file() or segment.stat().st_size < 512:
                raise RuntimeError(f"Voice synthesis returned no audio for {speaker} on turn {index}")
            segment_duration = _duration(segment)
            if stream_cues:
                cues.extend({"start": offset + c["start"], "end": offset + c["end"], "text": c["text"]}
                            for c in stream_cues if c["end"] > c["start"])
            else:
                cues.extend({**c, "start": offset + c["start"], "end": offset + c["end"]}
                            for c in _estimated_word_timings(text, segment_duration))
            offset += segment_duration
            segment_paths.append(segment)
            voice_log[speaker] = {k: profile[k] for k in ("voice", "rate", "pitch", "style")}
            print(f"[VOICE] Turn {index}/{len(dialogue)}: {speaker} -> {profile['voice']} ({profile['style']})")
        concat_list = temp_dir / "segments.txt"
        _write_ffmpeg_concat_manifest(segment_paths, concat_list)
        _run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
              "-f", "concat", "-safe", "0", "-i", str(concat_list),
              "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(target)], timeout=360)
        duration = _duration(target)
        if not cues or target.stat().st_size < 5000:
            raise RuntimeError("Multi-speaker audio or word-level caption timing is incomplete")
        print(f"[VOICE] Multi-speaker dialogue ready: {len(character_names)} distinct voices, {len(dialogue)} turns, {duration:.2f}s")
        return "Edge TTS multi-speaker dialogue", cues, voice_log
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def _duration(path: Path) -> float:
    raw = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path)], 30).stdout.strip()
    value = float(raw)
    if value <= 0: raise RuntimeError("Media duration is invalid")
    return value

def _assemble(images: list[Path], beats: list[str], narration_audio: Path,
              output: Path, word_cues: list[dict], shot_types: list[str] | None = None):
    """Render video with clean audio; export word-level captions as a separate SRT track."""
    duration = _duration(narration_audio)
    counts = [max(1, len(x.split())) for x in beats]
    total = sum(counts)
    durations = [duration * n / total for n in counts]
    motion_video = output.parent / "motion_video.mp4"
    motion_report = render_motion_video(images, durations, motion_video, WIDTH, HEIGHT, fps=30, shot_types=shot_types)
    sfx_path = output.parent / "story_sound_effects.wav"
    sfx_report = build_sound_effect_track(beats, durations, sfx_path)
    music_path = output.parent / "background_music.wav"
    joined = " ".join(beats).lower()
    mood = ("mysterious" if any(x in joined for x in ("secret", "mystery", "shadow", "strange"))
            else "emotional" if any(x in joined for x in ("lonely", "missed", "heart", "sad"))
            else "warm" if any(x in joined for x in ("family", "friend", "thank", "kind"))
            else "playful")
    music_report = build_background_music_track(durations, music_path, mood=mood)
    captions_path = output.parent / "captions.srt"
    caption_report = write_word_level_captions(word_cues, captions_path, audio_duration=duration)
    _run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(motion_video), "-i", str(narration_audio), "-i", str(sfx_path), "-i", str(music_path),
        "-filter_complex",
        "[1:a]aresample=48000,volume=1.0[narration];"
        "[2:a]aresample=48000,volume=0.34[sfx];"
        "[3:a]aresample=48000,volume=0.22[music];"
        "[narration][sfx][music]amix=inputs=3:duration=first:dropout_transition=0,"
        "alimiter=limit=0.92[audio]",
        "-map", "0:v:0", "-map", "[audio]", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
        "-t", f"{duration:.3f}", "-movflags", "+faststart", str(output),
    ], timeout=360)
    if not output.is_file() or output.stat().st_size < 100_000:
        raise RuntimeError("FFmpeg did not produce a usable MP4 with narration, music and sound effects")
    return _duration(output), motion_report, sfx_report, music_report, caption_report, captions_path


def _generate_valid_story(client, model: str, topic: str, feedback: QualityFeedback,
                         recent_story_summaries: list[str] | None = None) -> dict:
    """Generate a structured, high-density dialogue sketch with bounded format retries."""
    last_error = None
    hook_families = ("immediate absurdity", "disaster already in progress", "impossible request",
                     "outrageous confession", "ridiculous accusation", "confidently wrong complaint")
    hook_style = hook_families[(int(time.strftime("%j")) + len(topic or "")) % len(hook_families)]
    target_words = (180, 0)
    retry_feedback = QualityFeedback.from_mapping(feedback)
    for attempt in range(3):
        brief = CreativeBrief(topic=topic, hook_style=hook_style, duration_seconds=(50, 90), target_words=target_words)
        try:
            story = generate_story(client, model, brief, retry_feedback, recent_story_summaries or [])
            story["hook_style"] = hook_style
            return story
        except ValueError as exc:
            message = str(exc)
            format_error = any(term in message.lower() for term in ("dialogue sketch", "dialogue turn", "consistent characters", "visual descriptions", "visual direction", "at least two characters", "principal characters", "every described character", "spoken words; required range"))
            too_short = "words; minimum is" in message
            if not (format_error or too_short):
                raise
            last_error = exc
            retry_feedback.story_notes = (retry_feedback.story_notes + [f"FORMAT REPAIR {attempt + 1}: previous draft failed validation ({message}). Return the exact structured dialogue schema with 2–3 described characters, 14–24 valid speaker turns, at least 180 spoken words; no upper limit, and visual_action plus shot for every line. Do not revert to narrated prose."])[-8:]
            print(f"[CREATIVE AI] Dialogue format/length invalid; requesting a corrected sketch ({attempt + 1}/3): {message}")
    raise ValueError(f"Creative AI could not produce a valid dialogue comedy sketch of at least 180 spoken words after three attempts: {last_error}")

def produce_video(topic: str = "", previous_feedback: dict | None = None,
                  recent_story_summaries: list[str] | None = None) -> dict:
    """Generate a complete local MP4, review it, and save an auditable run package."""
    started = time.time()
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    run_dir = OUT_ROOT / run_id
    image_dir = run_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "pipeline": "relic-loop-independent-video-v1", "run_id": run_id,
        "status": "running", "production_touched": False, "published": False,
        "youtube_auth_required": False, "stages": [],
    }
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY is missing; cannot generate the story")
    from groq import Groq
    client = Groq(api_key=groq_key)
    if previous_feedback is None:
        feedback_path = OUT_ROOT / "latest_quality_feedback.json"
        if feedback_path.is_file():
            try:
                previous_feedback = json.loads(feedback_path.read_text(encoding="utf-8"))
                print("[QUALITY FEEDBACK] Loaded advisory feedback from the previous run")
            except (OSError, json.JSONDecodeError):
                previous_feedback = None
    feedback = QualityFeedback.from_mapping(previous_feedback)
    creative_model = (os.getenv("CREATIVE_AI_MODEL", "").strip() or "openai/gpt-oss-20b")
    quality_model = (os.getenv("QUALITY_AI_MODEL", "").strip() or creative_model)
    def draft_story(coaching):
        return _generate_valid_story(client, creative_model, topic,
            QualityFeedback.from_mapping(coaching), recent_story_summaries)
    story, story_reviews, coached_feedback = run_story_gate(
        client, quality_model, draft_story, feedback, max_rewrites=3,
        candidate_count=2
    )
    report["story"] = story
    report["dialogue_direction"] = {
        "format": "character_dialogue_comedy",
        "turn_count": len(story["dialogue"]),
        "characters": story["characters"],
        "speaker_sequence": [turn["speaker"] for turn in story["dialogue"]],
        "shot_sequence": [turn["shot"] for turn in story["dialogue"]],
        "visuals_follow_each_speaker_turn": True,
        "voice_track_text_is_dialogue_only": True,
    }
    report["story_quality_reviews"] = story_reviews
    report["story_quality_summary"] = {
        "candidate_count": sum(1 for r in story_reviews if "candidate" in r),
        "attempts": len(story_reviews),
        "review_count": len(story_reviews),
        "last_overall_score": next((r.get("overall_score") for r in reversed(story_reviews) if r.get("overall_score") is not None), None),
        "rewrite_attempts": sum(1 for r in story_reviews if "rewrite_attempt" in r),
        "selected_hook_style": story.get("hook_style"),
        "advisory_only": True, "production_blocked": False,
    }
    report["stages"].append({"name": "creative_ai", "status": "completed"})
    report["stages"].append({"name": "story_quality_coaching", "status": "completed", "attempts": len(story_reviews), "advisory_only": True})
    dialogue_turns = story["dialogue"]
    beats = [turn["line"] for turn in dialogue_turns]
    character_descriptions = {
        str(character["name"]).lower(): str(character["visual_description"]).strip()
        for character in story["characters"]
    }
    character_locks = " | ".join(
        f'{character["name"]}: {character["visual_description"]}'
        for character in story["characters"]
    )
    images: list[Path] = []
    # Keep one accepted reference per character. Reusing the immediately
    # previous frame would feed Mike's image into Jude's next generation (and
    # vice versa), which encourages visual identity/wardrobe swapping.
    character_reference_images: dict[str, bytes] = {}
    shot_descriptions = {
        "speaker_closeup": "tight close-up on the CURRENT SPEAKER face and upper body; speaker centered and identifiable; eyeline toward off-camera listener",
        "over_shoulder": "over-the-shoulder angle from listener toward CURRENT SPEAKER; clear speaker focus",
        "two_shot": "medium two-character shot, both facing each other; preserve left/right screen positions",
        "reaction_closeup": "tight close-up on the LISTENER, not the current speaker; capture the silent reaction that makes the line funny",
        "wide_action": "wide vertical shot showing both characters and the specific physical action; preserve geography",
    }
    for index, turn in enumerate(dialogue_turns, 1):
        speaker = turn["speaker"]
        listener = next((character["name"] for character in story["characters"]
                         if character["name"].lower() != speaker.lower()), "")
        # Each frame is generated around the exact speaking character's own
        # visual description. The full cast lock remains in the continuity state,
        # but must never be used as a generic interchangeable protagonist.
        speaker_identity = character_descriptions.get(speaker.lower())
        if not speaker_identity:
            raise RuntimeError(f"No canonical visual identity found for dialogue speaker {speaker!r}")
        focus_character = speaker
        visual_beat = (
            f'CURRENT SPEAKER: {speaker} (this is the ONLY in-focus speaking character). '
            f'LISTENER: {listener} (if visible, keep them secondary and never swap identities). '
            f'FOCUS CHARACTER: {speaker}. EXACT SPEAKER APPEARANCE: {speaker_identity}. '
            f'SPOKEN LINE: {turn["line"]}. DELIVERY: {turn["delivery"]}. '
            f'VISIBLE ACTION: {turn["visual_action"]}. SHOT INTENT: speaker_closeup. '
            'Show this named speaker speaking; do not show the listener speaking.'
        )
        shot_direction = (
            "tight medium close-up on CURRENT SPEAKER only, face and upper torso clearly visible; "
            "speaker fills 55-70 percent of frame; listener must be off-camera; "
            "preserve speaker-specific face, outfit, silhouette and accessories exactly"
        )
        cast_state = (
            f"CANONICAL FULL CAST LOCK: {character_locks}. "
            f"CURRENT FRAME SPEAKER LOCK: {speaker} = {speaker_identity}. "
            "Do not transfer any other character's face, clothing, hair, accessories or body features "
            "to the current speaker. Keep non-speaking characters off-camera."
        )
        brief = create_visual_brief(
            index, visual_beat, cast_state, story["setting"],
            previous_scene_state=(
                "Continue the same conversation in the same room. Preserve the full cast identities "
                "and wardrobe from the canonical cast lock. Do not copy the previous frame's focal "
                "character identity onto the current speaker. Camera angle may change; identities must not."
                if index > 1 else "Establish the room and canonical cast identities; keep the current speaker as the only visible character."
            ),
            shot_direction=f"vertical 9:16 cinematic 2D comedy coverage; {shot_direction}",
        )
        same_character_reference = character_reference_images.get(speaker.lower())
        refs = (
            [(f"{speaker.lower()}_accepted_identity.png", same_character_reference, "image/png")]
            if same_character_reference else None
        )
        path = image_dir / f"dialogue_turn_{index:02d}.png"
        meta = None
        blob = None
        text_findings = []
        # Do not silently keep frames containing speech bubbles, pseudo-text or
        # accidental typography. Retry with a stronger zero-text refinement; if
        # OCR remains positive, fail this production before it can be published.
        for text_attempt in range(1, 3):
            path.unlink(missing_ok=True)
            blob, meta = generate_scene_image(
                brief, image_provider, references=refs, output_path=path
            )
            has_text, text_findings = _image_has_visible_text(path)
            if not has_text:
                break
            print(
                f"[ZERO TEXT] Dialogue frame {index} rejected by OCR "
                f"(attempt {text_attempt}/2): {text_findings}"
            )
            brief = create_visual_brief(
                index, visual_beat + " ABSOLUTE REQUIREMENT: blank surfaces only; "
                "no speech bubbles, captions, signs, letters, numbers, symbols or pseudo-text.",
                cast_state, story["setting"],
                previous_scene_state="Same canonical cast and room. Remove every text-like visual element.",
                shot_direction=shot_direction + "; no bubbles, signs, posters or screens",
            )
        else:
            raise RuntimeError(
                f"Dialogue frame {index} still contains likely in-image text after two "
                f"generation attempts: {text_findings}"
            )
        if blob is None or meta is None:
            raise RuntimeError(f"Dialogue frame {index} did not produce an accepted image")
        character_reference_images[speaker.lower()] = blob
        images.append(path)
        report.setdefault("image_generation", []).append({
            "scene": index, "speaker": speaker, "shot": turn["shot"],
            "delivery": turn["delivery"], "provider_attempts": meta["attempts"],
            "dimensions": meta["final_inspection"],
        })
        print(f"[VIDEO] dialogue frame {index}/{len(dialogue_turns)} complete")
    report["stages"].append({"name": "image_generation", "status": "completed", "count": len(images)})

    audio_path = run_dir / "narration.wav"
    voice_used, word_cues, character_voices = asyncio.run(_synthesize_voice(dialogue_turns, story["characters"], audio_path))
    report["stages"].append({"name": "voice_generation", "status": "completed", "voice": voice_used, "character_voices": character_voices, "distinct_speaker_count": len(character_voices)})
    video_path = run_dir / "relic_loop_video.mp4"
    actual_duration, motion_report, sfx_report, music_report, caption_report, captions_path = _assemble(images, beats, audio_path, video_path, word_cues, [turn["shot"] for turn in dialogue_turns])
    report["camera_motion"] = motion_report
    report["sound_effects"] = sfx_report
    report["background_music"] = music_report
    report["captions"] = caption_report
    report["video"] = {"path": str(video_path), "duration_seconds": round(actual_duration, 2),
                       "width": WIDTH, "height": HEIGHT, "fps": 30, "codec": "h264+aac"}
    report["stages"].append({"name": "video_assembly", "status": "completed"})

    # Quality AI always runs. Media vision is attempted when Cloudflare credentials
    # are configured; local audio diagnostics and deterministic checks remain available.
    evidence: dict[str, Any] = {
        "title": story["title"], "narration": story["narration"],
        "dialogue": dialogue_turns, "characters": story["characters"],
        "duration_seconds": actual_duration, "scenes": beats,
        "image_inspections": [
            item.get("dimensions", {}) for item in report.get("image_generation", [])
        ],
    }
    # The media inspector samples eight evenly spaced frames. Supply matching
    # scene descriptions rather than the first eight dialogue turns only.
    sampled_descriptions = [
        beats[round(i * (len(beats) - 1) / 7)]
        for i in range(8)
    ] if len(beats) >= 8 else list(beats)
    try:
        account, token, vision_model = cloudflare_config()
        media = inspect_media_files(image_paths=[], audio_path=None,
                                    video_path=str(video_path), account_id=account,
                                    api_token=token, model=vision_model,
                                    scene_descriptions=sampled_descriptions)
        evidence.update(media)
        report["stages"].append({"name": "quality_media_inspection", "status": "completed"})
    except Exception as exc:
        try:
            # Even if cloud vision is unavailable, inspect the actual final mix,
            # not merely the narration source track.
            with tempfile.TemporaryDirectory(prefix="relic-loop-final-audio-") as temp_dir:
                final_audio = Path(temp_dir) / "final_mix.wav"
                _run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                      "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
                      str(final_audio)], timeout=90)
                evidence.update(inspect_audio(str(final_audio)))
        except Exception as audio_exc:
            evidence["technical_observations"] = [f"Final-mix audio diagnostics unavailable: {audio_exc}"]
        evidence["media_review_unavailable"] = f"{type(exc).__name__}: {exc}"
        report["stages"].append({"name": "quality_media_inspection", "status": "partial",
                                 "reason": str(exc)[:500]})
    qclient, qmodel = build_client_from_env()
    review = review_submission(evidence, client=qclient, model=qmodel)
    report["quality_review"] = review
    report["next_creative_feedback"] = review["creative_ai_feedback"]
    report["stages"].append({"name": "quality_ai", "status": "completed", "advisory_only": True})

    # Save feedback for the next run in the same workspace; it is not a production gate.
    (OUT_ROOT / "latest_quality_feedback.json").write_text(
        json.dumps(report["next_creative_feedback"], indent=2, ensure_ascii=False), encoding="utf-8")
    report["status"] = "completed"
    report["elapsed_seconds"] = round(time.time() - started, 1)
    report["artifacts"] = {"video": str(video_path), "audio": str(audio_path),
                           "captions": str(captions_path), "images": [str(x) for x in images]}
    (run_dir / "run_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "title": story["title"],
                      "duration_seconds": actual_duration, "video": str(video_path),
                      "quality_score": review.get("overall_score")}, indent=2))
    return report

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="")
    parser.add_argument("--output-root", default="")
    args = parser.parse_args()
    if args.output_root:
        OUT_ROOT = Path(args.output_root).resolve()
    try:
        result = produce_video(args.topic)
    except Exception as exc:
        failure = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                   "production_touched": False, "published": False, "deployment": "not_performed"}
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / "failure_report.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        try:
            key = os.getenv("GROQ_API_KEY", "").strip()
            if key:
                from groq import Groq
                source_names = ("creative_ai.py", "creative_ai_image_generator.py", "quality_ai.py",
                                "quality_ai_media.py", "maintenance_ai.py", "relic_loop_video.py")
                source_files = {name: (ROOT / name).read_text(encoding="utf-8")[:3500]
                                for name in source_names if (ROOT / name).is_file()}
                repair = propose_repair(failure["error"], source_files, Groq(api_key=key))
                patch = repair.get("patch", "")
                if (repair.get("repairable") and repair.get("category") == "code_bug"
                        and repair.get("confidence", 0) >= 0.8 and patch.strip()):
                    try:
                        repair["validation"] = maintenance_ai_validate(ROOT, patch)
                    except Exception as validation_error:
                        repair["validation"] = {"valid": False,
                            "reason": f"{type(validation_error).__name__}: {str(validation_error)[:500]}"}
                else:
                    repair["validation"] = {"valid": False, "reason": "No high-confidence code repair proposed"}
                repair["patch"] = patch
                failure["maintenance_ai"] = repair
                (OUT_ROOT / "maintenance_ai_report.json").write_text(
                    json.dumps(repair, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as diag:
            failure["maintenance_ai"] = {"diagnostic_error": str(diag)[:500], "deployment": "not_performed"}
        print(json.dumps(failure, indent=2))
        raise
