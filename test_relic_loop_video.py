import unittest
from pathlib import Path
from unittest.mock import patch
from relic_loop_video import (split_story_into_scenes, build_storyboard, _duration,
                              _safe_moderation_retry_prompt, _generate_valid_story,
                              _visible_characters_for_scene)
from creative_ai import QualityFeedback, CreativeBrief, validate_story
from relic_loop_media import write_word_level_captions

class RelicLoopVideoTests(unittest.TestCase):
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

    def test_overlength_story_is_retried_without_loosening_word_limit(self):
        first = " ".join(["Milo"] * 95)
        second = " ".join(["Jade"] * 95)
        valid = {"title": "A Story", "narration": first + " " + second,
                 "protagonist": "Milo", "supporting_characters": ["Jade"], "setting": "A shop",
                 "characters": [
                     {"name": "Milo", "gender": "male", "visual_description": "red hoodie, black trousers, round glasses"},
                     {"name": "Jade", "gender": "female", "visual_description": "yellow jacket, curly hair, blue shoes"}],
                 "script": [{"type": "dialogue", "speaker": "Milo", "text": first},
                            {"type": "dialogue", "speaker": "Jade", "text": second}]}
        with patch("relic_loop_video.generate_story",
                   side_effect=[ValueError("Story has 221 words; expected 180-215"), valid]) as generate:
            result = _generate_valid_story(object(), "test-model", "topic", QualityFeedback())
        self.assertEqual(result["title"], valid["title"])
        self.assertIn(result["hook_style"], ("curiosity gap", "in-medias-res action", "mystery reveal", "emotional contradiction", "unexpected reversal"))
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(generate.call_args_list[0].args[2].target_words, (180, 215))
        self.assertEqual(generate.call_args_list[1].args[2].target_words, (180, 205))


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

    def test_storyboard_tracks_active_dialogue_speaker(self):
        script = [
            {"type": "dialogue", "speaker": "Milo", "text": "I did not touch the machine."},
            {"type": "dialogue", "speaker": "Jade", "text": "Then why is it wearing your shoes?"},
            {"type": "narration", "speaker": "Narrator", "text": "The machine slowly turned around."},
        ]
        board = build_storyboard(script, count=5)
        self.assertTrue(board)
        self.assertTrue(all("speaker" in scene and "speaker_type" in scene for scene in board))
        self.assertIn("Milo", [scene["speaker"] for scene in board])
        self.assertIn("Jade", [scene["speaker"] for scene in board])
        self.assertIn("dialogue", [scene["speaker_type"] for scene in board])

    def test_story_validation_requires_declared_gender_for_dialogue_cast(self):
        narration = "Milo said hello. Jade said goodbye."
        story = {
            "title": "Two Voices", "narration": narration, "protagonist": "Milo",
            "supporting_characters": ["Jade"], "setting": "A room",
            "characters": [
                {"name": "Milo", "gender": "male", "role": "protagonist", "voice_style": "calm", "visual_description": "red hoodie, black trousers, round glasses"},
                {"name": "Jade", "gender": "female", "role": "friend", "voice_style": "quick", "visual_description": "yellow jacket, curly hair, blue shoes"},
            ],
            "script": [
                {"type": "dialogue", "speaker": "Milo", "text": "Milo said hello."},
                {"type": "dialogue", "speaker": "Jade", "text": "Jade said goodbye."},
            ],
        }
        result = validate_story(story, CreativeBrief(target_words=(1, 50)))
        self.assertEqual([x["gender"] for x in result["characters"]], ["male", "female"])
        self.assertEqual([x["speaker"] for x in result["script"]], ["Milo", "Jade"])

    def test_duration_rejects_zero(self):
        fake = type("P", (), {"stdout":"0"})()
        with patch("relic_loop_video._run", return_value=fake):
            with self.assertRaises(RuntimeError):
                _duration(Path("unused"))
    def test_scene_character_selection_keeps_speaker_and_named_cast(self):
        cast = [
            {"name": "Milo", "visual_description": "green hoodie"},
            {"name": "Jade", "visual_description": "yellow jacket"},
            {"name": "Otto", "visual_description": "blue cap"},
        ]
        self.assertEqual(_visible_characters_for_scene("Milo drops the box beside Jade.", "Milo", cast),
                         ["Milo", "Jade"])
        self.assertEqual(_visible_characters_for_scene("The room gets quiet.", "Otto", cast), ["Otto"])

if __name__ == "__main__":
    unittest.main()
