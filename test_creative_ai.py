import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from creative_ai import (
    CreativeBrief, QualityFeedback, build_scene_continuity_directive,
    build_user_prompt, parse_json_object, validate_story, word_count, generate_story,
)


def dialogue_fixture(title="A test sketch"):
    names = ["Milo", "Nora"]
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
    turns = []
    for i, line in enumerate(lines):
        turns.append({
            "speaker": names[i % 2], "line": line,
            "delivery": "dead serious" if i % 2 == 0 else "dry and unimpressed",
            "visual_action": "holds eye contact across the desk",
            "shot": "speaker_closeup" if i % 2 == 0 else "reaction_closeup",
        })
    return {
        "title": title, "protagonist": "Milo", "supporting_characters": ["Nora"],
        "setting": "A small police interview room",
        "characters": [
            {"name": "Milo", "visual_description": "round-headed stickman in a red jacket", "personality": "confident and irrational"},
            {"name": "Nora", "visual_description": "round-headed stickwoman in a navy uniform", "personality": "dry, practical and quick-witted"},
        ],
        "dialogue": turns, "hook_type": "impossible complaint",
    }


class CreativeAITests(unittest.TestCase):
    def test_feedback_is_advisory_and_structured(self):
        feedback = QualityFeedback.from_mapping({"overall_score": 4, "strengths": ["Good hook"], "improvements": ["Improve payoff"]})
        self.assertIn("advisory only", feedback.as_prompt_context())
        self.assertIn("Improve payoff", feedback.as_prompt_context())

    def test_prompt_requests_direct_dialogue_comedy_not_narration(self):
        prompt = build_user_prompt(CreativeBrief(topic="A broken elevator"))
        self.assertIn("A broken elevator", prompt)
        self.assertIn("DIALOGUE COMEDY SKETCH", prompt)
        self.assertIn("first spoken line must already be funny", prompt)
        self.assertIn("at least 180 words; no maximum word cap", prompt)
        self.assertIn("14–24 alternating dialogue turns", prompt)
        self.assertNotIn("indirect/reported speech", prompt)
        self.assertIn("visual_action", prompt)
        self.assertIn("Set shot='speaker_closeup' on EVERY turn.", prompt)
        self.assertIn("Do not generate listener reaction shots or shared two-shots", prompt)

    def test_structured_dialogue_schema_and_derived_speech(self):
        story = validate_story(dialogue_fixture())
        self.assertEqual(len(story["dialogue"]), len(dialogue_fixture()["dialogue"]))
        self.assertEqual(word_count(story["narration"]), sum(word_count(x["line"]) for x in story["dialogue"]))
        self.assertEqual(story["supporting_characters"], ["Nora"])
        self.assertEqual(story["dialogue"][0]["speaker"], "Milo")
        self.assertTrue(all(turn["shot"] == "speaker_closeup" for turn in story["dialogue"]))

    def test_rejects_narrated_prose_without_dialogue_turns(self):
        with self.assertRaisesRegex(ValueError, "structured dialogue turns"):
            validate_story({"title": "Old prose", "narration": " ".join(["word"] * 190)})

    def test_rejects_unknown_speaker(self):
        value = dialogue_fixture()
        value["dialogue"][0]["speaker"] = "Unknown"
        with self.assertRaisesRegex(ValueError, "valid speaker"):
            validate_story(value)

    def test_prunes_unused_optional_third_character(self):
        value = dialogue_fixture()
        value["characters"].append({
            "name": "Oliver",
            "visual_description": "round-headed stickman in a green coat",
            "personality": "overly formal",
        })
        story = validate_story(value)
        self.assertEqual([c["name"] for c in story["characters"]], ["Milo", "Nora"])
        self.assertEqual(story["supporting_characters"], ["Nora"])

    def test_rejects_sketch_when_only_one_character_speaks(self):
        value = dialogue_fixture()
        for turn in value["dialogue"]:
            turn["speaker"] = "Milo"
        with self.assertRaisesRegex(ValueError, "at least two characters"):
            validate_story(value)

    def test_accepts_longer_sketches_without_an_upper_word_cap(self):
        value = dialogue_fixture()
        value["dialogue"][-1]["line"] += " " + " ".join(["and then"] * 20)
        story = validate_story(value, CreativeBrief(target_words=(180, 0)))
        self.assertGreater(word_count(story["narration"]), 215)

    def test_rejects_underlength_dialogue(self):
        value = dialogue_fixture()
        value["dialogue"] = value["dialogue"][:14]
        with self.assertRaisesRegex(ValueError, "spoken words; required range"):
            validate_story(value)

    def test_json_parser(self):
        self.assertEqual(parse_json_object('prefix {"score": 7} suffix'), {"score": 7})

    def test_generate_story_retries_when_groq_truncates_completion(self):
        payload = dialogue_fixture("A complete sketch")
        truncated = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content='{"title":'))])
        complete = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(payload)))])
        client = Mock()
        client.chat.completions.create.side_effect = [truncated, complete]
        result = generate_story(client, "test-model", CreativeBrief())
        self.assertEqual(result["title"], "A complete sketch")
        calls = client.chat.completions.create.call_args_list
        self.assertEqual(calls[0].kwargs["max_completion_tokens"], 4096)
        self.assertEqual(calls[1].kwargs["max_completion_tokens"], 8192)

    def test_generate_story_falls_back_to_gpt_oss_20b_after_repeated_truncation(self):
        payload = dialogue_fixture("Fallback sketch")
        truncated = SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(content='{"title":'),
            )]
        )
        complete = SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=json.dumps(payload)),
            )]
        )
        client = Mock()
        client.chat.completions.create.side_effect = [truncated, truncated, truncated, complete]
        result = generate_story(client, "openai/gpt-oss-120b", CreativeBrief())
        self.assertEqual(result["title"], "Fallback sketch")
        calls = client.chat.completions.create.call_args_list
        self.assertEqual(
            [call.kwargs["model"] for call in calls],
            ["openai/gpt-oss-120b"] * 3 + ["openai/gpt-oss-20b"],
        )
        self.assertEqual(calls[-1].kwargs["max_completion_tokens"], 4096)

    def test_generate_story_retries_groq_rate_limit(self):
        payload = dialogue_fixture("Rate-limit sketch")
        error = RuntimeError("429 rate_limit_exceeded; try again in 1ms")
        error.status_code = 429
        complete = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(payload)))])
        client = Mock()
        client.chat.completions.create.side_effect = [error, complete]
        with patch("creative_ai.time.sleep"):
            result = generate_story(client, "test-model", CreativeBrief())
        self.assertEqual(result["title"], "Rate-limit sketch")
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_generate_story_does_not_retry_unrelated_errors(self):
        client = Mock()
        client.chat.completions.create.side_effect = RuntimeError("authentication failed")
        with self.assertRaisesRegex(RuntimeError, "authentication failed"):
            generate_story(client, "test-model", CreativeBrief())
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_scene_continuity_directive(self):
        directive = build_scene_continuity_directive("Milo, red scarf", "library", "book stays in left hand")
        self.assertIn("CHARACTER LOCK", directive)
        self.assertIn("book stays in left hand", directive)

    def test_parse_json_object_accepts_fenced_and_prose_wrapped_json(self):
        expected = {"title": "A test", "dialogue": []}
        self.assertEqual(parse_json_object('```json\n{"title":"A test","dialogue":[]}\n```'), expected)
        self.assertEqual(parse_json_object('Here is the result: {"title":"A test","dialogue":[]} Done.'), expected)

    def test_parse_json_object_rejects_missing_or_invalid_json(self):
        with self.assertRaises(ValueError):
            parse_json_object("The model returned commentary but no object.")
        with self.assertRaises(ValueError):
            parse_json_object('Prefix {"title": } suffix')


if __name__ == "__main__":
    unittest.main()
