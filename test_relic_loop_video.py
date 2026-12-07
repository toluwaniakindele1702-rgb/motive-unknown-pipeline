import unittest
import asyncio
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace
import sys
from relic_loop_video import _image_has_visible_text, _synthesize_voice, _write_ffmpeg_concat_manifest, split_story_into_scenes, _duration, _safe_moderation_retry_prompt, _generate_valid_story, _estimated_word_timings, _qwen_text_chunks, image_provider
from creative_ai import QualityFeedback
from relic_loop_media import write_word_level_captions, _motion_expression

def _dialogue_fixture():
    lines = [
        "I need to report my refrigerator for impersonating a microwave.",
        "Did it heat your food or just make confident noises?",
        "It hummed for six minutes and presented me with a cold sandwich.",
        "That sounds less like a crime and more like your cooking.",
        "It also changed the temperature without asking permission.",
        "You keep opening the door every thirty seconds to check the milk.",
        "That is called supervision, and I expect the milk to respect it.",
        "The milk has filed a complaint with the cheese.",
        "Then bring the cheese in. I want the whole dairy department questioned.",
        "The cheese says it will only speak when it reaches room temperature.",
        "Fine. Put it in the witness chair, but keep it away from the crackers.",
        "The crackers already hired a lawyer, and apparently it is a biscuit.",
        "Then I want a second opinion from the toaster; it has been suspiciously quiet.",
        "The toaster says it refuses to testify without a proper breakfast allowance.",
        "Tell it the allowance is two slices, and absolutely no jam-related bribery.",
        "The toaster accepts, but insists the butter be placed under witness protection.",
    ]
    turns = [{"speaker": "Milo" if i % 2 == 0 else "Nora", "line": line,
              "delivery": "dead serious", "visual_action": "holds eye contact across desk",
              "shot": "speaker_closeup" if i % 2 == 0 else "reaction_closeup"}
             for i, line in enumerate(lines)]
    return {"title": "A test sketch", "protagonist": "Milo", "supporting_characters": ["Nora"],
            "setting": "A police interview room",
            "characters": [{"name": "Milo", "visual_description": "Milo in a red jacket", "personality": "confident"},
                           {"name": "Nora", "visual_description": "Nora in a navy uniform", "personality": "dry"}],
            "dialogue": turns, "narration": " ".join(lines)}

class RelicLoopVideoTests(unittest.TestCase):
    def test_zero_text_gate_rejects_multiple_confident_ocr_tokens(self):
        tsv = (
            "level\\tpage_num\\tblock_num\\tpar_num\\tline_num\\tword_num\\tleft\\ttop\\twidth\\theight\\tconf\\ttext\\n"
            "5\\t1\\t1\\t1\\t1\\t1\\t10\\t10\\t40\\t20\\t91\\tHELLO\\n"
            "5\\t1\\t1\\t1\\t1\\t2\\t60\\t10\\t40\\t20\\t88\\tWORLD\\n"
        )
        with patch("relic_loop_video.shutil.which", return_value="/usr/bin/tesseract"), \\
             patch("relic_loop_video.subprocess.run", return_value=SimpleNamespace(
                 returncode=0, stdout=tsv, stderr=""
             )):
            flagged, findings = _image_has_visible_text(Path("frame.png"))
        self.assertTrue(flagged)
        self.assertEqual(len(findings), 2)

    def test_zero_text_gate_does_not_flag_single_weak_ocr_token(self):
        tsv = (
            "level\\tpage_num\\tblock_num\\tpar_num\\tline_num\\tword_num\\tleft\\ttop\\twidth\\theight\\tconf\\ttext\\n"
            "5\\t1\\t1\\t1\\t1\\t1\\t10\\t10\\t40\\t20\\t35\\tNOISE\\n"
        )
        with patch("relic_loop_video.shutil.which", return_value="/usr/bin/tesseract"), \\
             patch("relic_loop_video.subprocess.run", return_value=SimpleNamespace(
                 returncode=0, stdout=tsv, stderr=""
             )):
            flagged, findings = _image_has_visible_text(Path("frame.png"))
        self.assertFalse(flagged)
        self.assertEqual(findings, [])

    def test_zero_text_gate_fails_closed_when_ocr_is_missing(self):
        with patch("relic_loop_video.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Tesseract is required"):
                _image_has_visible_text(Path("frame.png"))

    def test_ffmpeg_concat_manifest_uses_real_line_breaks(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            segments = [root / "turn_001.mp3", root / "turn_002.mp3"]
            manifest = root / "segments.txt"
            _write_ffmpeg_concat_manifest(segments, manifest)
            content = manifest.read_text(encoding="utf-8")
            self.assertEqual(content.splitlines(), [f"file '{segments[0].as_posix()}'", f"file '{segments[1].as_posix()}'"])
            self.assertTrue(content.endswith(chr(10)))
            self.assertNotIn(chr(92) + "n", content)


    def test_each_dialogue_character_gets_a_distinct_voice_and_delivery(self):
        class FakeCommunicate:
            def __init__(self, text, voice, rate, pitch):
                calls.append({"text": text, "voice": voice, "rate": rate, "pitch": pitch})
            async def stream(self):
                yield {"type": "audio", "data": b"x" * 700}
                yield {"type": "WordBoundary", "offset": 0, "duration": 5_000_000, "text": "Hello"}

        calls = []
        fake_edge = SimpleNamespace(Communicate=FakeCommunicate)
        turns = [{"speaker": "Milo", "line": "Hello there."},
                 {"speaker": "Nora", "line": "Not impressed."},
                 {"speaker": "Milo", "line": "That is fair."}]
        characters = [{"name": "Milo"}, {"name": "Nora"}]
        with patch.dict(sys.modules, {"edge_tts": fake_edge}), \
             patch("relic_loop_video._duration", return_value=1.0), \
             patch("relic_loop_video._run", side_effect=lambda cmd, timeout=240: Path(cmd[-1]).write_bytes(b"w" * 6000)):
            voice_name, cues, voice_map = asyncio.run(_synthesize_voice(turns, characters, Path("test_multivoice.wav")))
        self.assertNotEqual(voice_map["Milo"]["voice"], voice_map["Nora"]["voice"])
        self.assertNotEqual(voice_map["Milo"]["pitch"], voice_map["Nora"]["pitch"])
        self.assertNotEqual(voice_map["Milo"]["rate"], voice_map["Nora"]["rate"])
        self.assertEqual([call["voice"] for call in calls], [
            voice_map["Milo"]["voice"], voice_map["Nora"]["voice"], voice_map["Milo"]["voice"]])
        self.assertEqual(len(cues), 3)
        self.assertIn("multi-speaker", voice_name.lower())

    def test_qwen_text_chunks_respect_api_limit_and_preserve_all_words(self):
        text = " ".join([f"sentence{i}." for i in range(150)])
        chunks = _qwen_text_chunks(text, max_chars=100)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        self.assertEqual(" ".join(chunks), text)

    def test_scene_split_preserves_all_words_and_order(self):
        narration = " ".join(f"Sentence number {i} ends here." for i in range(1, 21))
        beats = split_story_into_scenes(narration, 10)
        self.assertEqual(len(beats), 10)
        self.assertEqual(" ".join(beats), narration)
    def test_short_sentence_count_keeps_complete_sentence_boundaries(self):
        narration = " ".join(f"Sentence {i} has enough extra words to become a longer narration beat." for i in range(1, 8))
        beats = split_story_into_scenes(narration, 10)
        self.assertEqual(len(beats), 7)
        self.assertEqual(" ".join(beats), narration)
        self.assertTrue(all(beat.endswith(".") for beat in beats))

    def test_five_long_sentences_always_form_five_visual_beats(self):
        narration = (
            "The first sentence is deliberately long and establishes the ridiculous situation. "
            "The second sentence adds another detail that makes the situation even stranger. "
            "The third sentence gives the supporting character a funny reaction. "
            "The fourth sentence introduces a clear reversal in the situation. "
            "The fifth sentence delivers the final comic consequence."
        )
        beats = split_story_into_scenes(narration, 10)
        self.assertEqual(len(beats), 5)
        self.assertEqual(" ".join(beats), narration)
        self.assertTrue(all(beat.strip() for beat in beats))

    def test_scene_split_reserves_enough_sentences_for_requested_groups(self):
        narration = " ".join(
            f"Sentence {i} contains a distinct visual action and a clear comic reaction."
            for i in range(1, 13)
        )
        beats = split_story_into_scenes(narration, 10)
        self.assertEqual(len(beats), 10)
        self.assertEqual(" ".join(beats), narration)

    def test_short_sentence_count_falls_back_to_balanced_visual_beats(self):
        narration = " ".join(f"word{i}" for i in range(180)) + "."
        beats = split_story_into_scenes(narration, 10)
        self.assertGreaterEqual(len(beats), 5)
        self.assertEqual(" ".join(beats), narration)
        self.assertTrue(all(beat.strip() for beat in beats))

    def test_moderation_retry_keeps_character_beat_and_setting(self):
        prompt = ("CANONICAL CHARACTER LOCK: Milo in a red hoodie\n"
                  "EXACT NARRATION MOMENT: Milo drops his lunchbox\n"
                  "SETTING: a school hallway")
        safe = _safe_moderation_retry_prompt(prompt)
        self.assertIn("Milo in a red hoodie", safe)
        self.assertIn("Milo drops his lunchbox", safe)
        self.assertIn("a school hallway", safe)
        self.assertIn("family-friendly", safe)
        generic = _safe_moderation_retry_prompt(prompt, generic=True)
        self.assertIn("everyday situation", generic)
        self.assertNotIn("Milo drops his lunchbox", generic)

    def test_structured_dialogue_sketch_is_accepted_with_50_to_90_second_brief(self):
        valid = _dialogue_fixture()
        with patch("relic_loop_video.generate_story", return_value=valid) as generate:
            result = _generate_valid_story(object(), "test-model", "topic", QualityFeedback())
        self.assertEqual(result["title"], valid["title"])
        self.assertEqual(generate.call_count, 1)
        brief = generate.call_args_list[0].args[2]
        self.assertEqual(brief.target_words, (180, 0))
        self.assertEqual(brief.duration_seconds, (50, 90))

    def test_invalid_dialogue_schema_is_retried_with_specific_format_feedback(self):
        valid = _dialogue_fixture()
        with patch("relic_loop_video.generate_story", side_effect=[ValueError("Dialogue sketch must contain 14–24 structured dialogue turns"), valid]) as generate:
            result = _generate_valid_story(object(), "test-model", "topic", QualityFeedback())
        self.assertEqual(result["title"], valid["title"])
        self.assertEqual(generate.call_count, 2)
        retry_feedback = generate.call_args_list[1].args[3]
        self.assertTrue(any("FORMAT REPAIR" in note for note in retry_feedback.story_notes))

    def test_underlength_dialogue_is_retried(self):
        valid = _dialogue_fixture()
        with patch("relic_loop_video.generate_story", side_effect=[ValueError("Dialogue contains 70 spoken words; minimum is 180; no upper limit"), valid]) as generate:
            result = _generate_valid_story(object(), "test-model", "topic", QualityFeedback())
        self.assertEqual(result["title"], valid["title"])
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(generate.call_args_list[0].args[2].target_words, (180, 0))
    def test_word_level_captions_are_sidecar_and_not_burned_in(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "captions.srt"
            result = write_word_level_captions([
                {"start": 0.0, "end": 0.2, "text": "Hello"},
                {"start": 0.2, "end": 0.45, "text": "there!"}
            ], target, audio_duration=1.0)
            content = target.read_text(encoding="utf-8")
            self.assertEqual(result["words_per_caption"], 1)
            self.assertFalse(result["burned_into_video"])
            self.assertIn("00:00:00,000 --> 00:00:00,200", content)
            self.assertIn("Hello", content)
            self.assertIn("there!", content)

    def test_estimated_word_timings_cover_audio_when_boundaries_are_missing(self):
        cues = _estimated_word_timings("Hello there, this is dialogue.", 2.0)
        self.assertEqual([cue["text"] for cue in cues],
                         ["Hello", "there,", "this", "is", "dialogue."])
        self.assertAlmostEqual(cues[0]["start"], 0.0)
        self.assertAlmostEqual(cues[-1]["end"], 2.0)
        self.assertTrue(all(cue["end"] > cue["start"] for cue in cues))
        self.assertTrue(all(cues[i]["end"] <= cues[i + 1]["start"] + 1e-9
                            for i in range(len(cues) - 1)))

    def test_estimated_word_timings_reject_empty_or_invalid_audio(self):
        self.assertEqual(_estimated_word_timings("some words", 0), [])
        self.assertEqual(_estimated_word_timings("", 1.0), [])

    def test_camera_motion_presets_follow_dialogue_shot_type(self):
        speaker = _motion_expression(0, 60, "speaker_closeup")
        reaction = _motion_expression(1, 60, "reaction_closeup")
        over_shoulder = _motion_expression(2, 60, "over_shoulder")
        two_shot = _motion_expression(3, 60, "two_shot")
        self.assertEqual(speaker[0], "speaker_punch_in")
        self.assertIn("1.03+0.17", speaker[1])
        self.assertEqual(reaction[0], "reaction_push_in")
        self.assertEqual(over_shoulder[0], "over_shoulder_pan")
        self.assertEqual(two_shot[0], "two_shot_reveal")

    def test_duration_rejects_zero(self):
        fake = type("P", (), {"stdout":"0"})()
        with patch("relic_loop_video._run", return_value=fake):
            with self.assertRaises(RuntimeError):
                _duration(Path("unused"))

    def test_cloudflare_image_retries_transient_server_error(self):
        import os
        import relic_loop_video
        image_bytes = b"\x89PNG\r\n\x1a\n" + (b"x" * 3000)
        unavailable = SimpleNamespace(
            ok=False, status_code=503, text="temporary capacity issue", headers={},
        )
        available = SimpleNamespace(
            ok=True, status_code=200, text="", headers={"content-type": "image/png"},
            content=image_bytes,
        )
        with patch.dict(os.environ, {
            "CLOUDFLARE_ACCOUNT_ID": "test-account",
            "CLOUDFLARE_API_TOKEN": "test-token",
        }), patch("relic_loop_video.requests.post", side_effect=[unavailable, available]) as post, \
             patch("relic_loop_video.time.sleep"):
            result = relic_loop_video._cloudflare_image("test prompt")
        self.assertEqual(result, image_bytes)
        self.assertEqual(post.call_count, 2)

    def test_cloudflare_daily_quota_failure_is_not_retried(self):
        import os
        import relic_loop_video
        exhausted = SimpleNamespace(
            ok=False, status_code=429, text="Daily free allocation exhausted", headers={},
        )
        with patch.dict(os.environ, {
            "CLOUDFLARE_ACCOUNT_ID": "test-account",
            "CLOUDFLARE_API_TOKEN": "test-token",
        }), patch("relic_loop_video.requests.post", return_value=exhausted) as post, \
             patch("relic_loop_video.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "quota is exhausted"):
                relic_loop_video._cloudflare_image("test prompt")
        self.assertEqual(post.call_count, 1)

    def test_raphael_is_retried_when_cloudflare_fallback_fails(self):
        import os
        import relic_loop_video
        generator = SimpleNamespace(generate=Mock(side_effect=[
            RuntimeError("temporary browser failure"), b"accepted-image",
        ]))
        with patch.dict(os.environ, {"RAPHAEL_STORAGE_STATE_JSON": "{}",
                                     "RELIC_LOOP_USE_RAPHAEL": "1"}), \
             patch.dict(sys.modules, {"raphael_browser": generator}), \
             patch("relic_loop_video._cloudflare_image",
                   side_effect=RuntimeError("Cloudflare quota is exhausted")), \
             patch("relic_loop_video.inspect_image", return_value=SimpleNamespace(valid=True)):
            result = image_provider("test prompt")
        self.assertEqual(result, b"accepted-image")
        self.assertEqual(generator.generate.call_count, 2)
if __name__ == "__main__":
    unittest.main()
