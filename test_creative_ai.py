import unittest

from creative_ai import (
    CreativeBrief, QualityFeedback, build_scene_continuity_directive,
    build_user_prompt, parse_json_object, validate_story, word_count,
)


class CreativeAITests(unittest.TestCase):
    # Offline regression coverage for malformed model output and retry recovery.
    def test_feedback_is_advisory_and_structured(self):
        feedback = QualityFeedback.from_mapping({
            "overall_score": 4,
            "strengths": ["Good hook"],
            "improvements": ["Improve payoff"],
        })
        prompt = feedback.as_prompt_context()
        self.assertIn("advisory only", prompt)
        self.assertIn("Improve payoff", prompt)

    def test_low_score_does_not_block_prompt(self):
        feedback = QualityFeedback.from_mapping({"overall_score": 1})
        prompt = build_user_prompt(CreativeBrief(topic="A broken elevator"), feedback)
        self.assertIn("A broken elevator", prompt)
        self.assertIn("1/10", prompt)

    def test_story_schema_and_word_count(self):
        first = " ".join(f"word{i}" for i in range(95))
        second = " ".join(f"term{i}" for i in range(95))
        narration = first + " " + second
        narration = first + " " + second
        narration = first + " " + second
        narration = first + " " + second
        story = validate_story({
            "title": "A test story",
            "narration": narration,
            "protagonist": "Milo",
            "supporting_characters": ["A neighbour", "", "Extra"],
            "setting": "A shop",
            "characters": [
                {"name": "Milo", "gender": "male", "visual_description": "red hoodie, black trousers, round glasses"},
                {"name": "A neighbour", "gender": "female", "visual_description": "yellow coat, curly hair, green boots"},
            ],
            "script": [
                {"type": "dialogue", "speaker": "Milo", "text": first},
                {"type": "dialogue", "speaker": "A neighbour", "text": second},
            ],
        })
        self.assertEqual(word_count(story["narration"]), 190)
        self.assertEqual(story["supporting_characters"], ["A neighbour", "Extra"])

    def test_accepts_updated_215_word_ceiling(self):
        narration = " ".join(f"word{i}" for i in range(215))
        first = " ".join(f"word{i}" for i in range(108))
        second = " ".join(f"term{i}" for i in range(107))
        narration = first + " " + second
        story = validate_story({
            "title": "At the limit", "narration": narration,
            "characters": [
                {"name": "Milo", "gender": "male", "visual_description": "red hoodie, black trousers, round glasses"},
                {"name": "Jade", "gender": "female", "visual_description": "yellow jacket, curly hair, blue shoes"},
            ],
            "script": [{"type": "dialogue", "speaker": "Milo", "text": first},
                       {"type": "dialogue", "speaker": "Jade", "text": second}],
        })
        self.assertEqual(word_count(story["narration"]), 215)

    def test_rejects_above_updated_word_ceiling(self):
        narration = " ".join(f"word{i}" for i in range(216))
        with self.assertRaises(ValueError):
            validate_story({"title": "Over the limit", "narration": narration})

    def test_rejects_invalid_length(self):
        with self.assertRaises(ValueError):
            validate_story({"title": "Too short", "narration": "Only a few words."})

    def test_rejects_time_travel_and_chronocup_premises(self):
        narration = " ".join(["The time machine broke"] * 90 + ["Milo laughed"] * 90)
        with self.assertRaisesRegex(ValueError, "Forbidden recycled/sci-fi premise"):
            validate_story({"title": "Chronocup Returns", "narration": narration})

    def test_json_parser(self):
        self.assertEqual(parse_json_object('prefix {"score": 7} suffix'), {"score": 7})


    def test_json_parser_handles_markdown_and_surrounding_text(self):
        raw = 'Story follows:\n```json\n{"title":"A test"}\n```\nDone.'
        self.assertEqual(parse_json_object(raw), {"title": "A test"})

    def test_json_parser_rejects_plain_text_with_clear_error(self):
        with self.assertRaisesRegex(ValueError, "valid JSON object"):
            parse_json_object("The model ignored the schema.")

    def test_generate_story_retries_invalid_model_response(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import Mock
        from creative_ai import generate_story
        first = " ".join(f"word{i}" for i in range(95))
        second = " ".join(f"term{i}" for i in range(95))
        payload = {
            "title": "A Queue Disaster", "narration": first + " " + second,
            "characters": [
                {"name": "Milo", "gender": "male", "visual_description": "red jacket"},
                {"name": "Jade", "gender": "female", "visual_description": "blue coat"},
            ],
            "script": [
                {"type": "dialogue", "speaker": "Milo", "text": first},
                {"type": "dialogue", "speaker": "Jade", "text": second},
            ],
        }
        replies = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="plain text"))]),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]),
        ]
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(side_effect=replies))))
        result = generate_story(client, "test-model", CreativeBrief())
        self.assertEqual(result["title"], "A Queue Disaster")
        self.assertEqual(client.chat.completions.create.call_count, 2)
        self.assertIn("SCHEMA CORRECTION", client.chat.completions.create.call_args_list[1].kwargs["messages"][1]["content"])

    def test_scene_continuity_directive(self):
        directive = build_scene_continuity_directive("Milo, red scarf", "library", "book stays in left hand")
        self.assertIn("CHARACTER LOCK", directive)
        self.assertIn("book stays in left hand", directive)


if __name__ == "__main__":
    unittest.main()
