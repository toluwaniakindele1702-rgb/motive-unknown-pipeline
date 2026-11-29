import unittest
from pathlib import Path
from unittest.mock import patch
from relic_loop_video import split_story_into_scenes, _duration, _safe_moderation_retry_prompt, _generate_valid_story, _estimated_word_timings, _qwen_text_chunks
from creative_ai import QualityFeedback
from relic_loop_media import write_word_level_captions

class RelicLoopVideoTests(unittest.TestCase):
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

    def test_long_story_is_accepted_without_maximum(self):
        valid = {"title": "A Story", "narration": " ".join(["word"] * 249),
                 "protagonist": "Milo", "supporting_characters": [], "setting": "A shop"}
        with patch("relic_loop_video.generate_story", return_value=valid) as generate:
            result = _generate_valid_story(object(), "test-model", "topic", QualityFeedback())
        self.assertEqual(result["title"], valid["title"])
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(generate.call_args_list[0].args[2].target_words, (85, 0))

    def test_direct_dialogue_story_is_retried_with_reported_speech_feedback(self):
        valid = {"title": "A Story", "narration": " ".join(["word"] * 190) + " Peter told his wife he could not go.",
                 "protagonist": "Milo", "supporting_characters": [], "setting": "A shop"}
        with patch("relic_loop_video.generate_story",
                   side_effect=[ValueError("Story must use indirect/reported speech; do not write quoted dialogue"), valid]) as generate:
            result = _generate_valid_story(object(), "test-model", "topic", QualityFeedback())
        self.assertEqual(result["title"], valid["title"])
        self.assertEqual(generate.call_count, 2)
        retry_feedback = generate.call_args_list[1].args[3]
        self.assertTrue(any("CRITICAL FORMAT RETRY" in note for note in retry_feedback.story_notes))

    def test_underlength_story_is_retried(self):
        valid = {"title": "A Story", "narration": " ".join(["word"] * 190),
                 "protagonist": "Milo", "supporting_characters": [], "setting": "A shop"}
        with patch("relic_loop_video.generate_story",
                   side_effect=[ValueError("Story has 70 words; minimum is 85"), valid]) as generate:
            result = _generate_valid_story(object(), "test-model", "topic", QualityFeedback())
        self.assertEqual(result["title"], valid["title"])
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(generate.call_args_list[0].args[2].target_words, (85, 0))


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

    def test_duration_rejects_zero(self):
        fake = type("P", (), {"stdout":"0"})()
        with patch("relic_loop_video._run", return_value=fake):
            with self.assertRaises(RuntimeError):
                _duration(Path("unused"))
if __name__ == "__main__":
    unittest.main()
