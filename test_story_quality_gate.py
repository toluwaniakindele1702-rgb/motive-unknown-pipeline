import json
import unittest
from types import SimpleNamespace
from story_quality_gate import coach_feedback, _parse, DIMENSIONS, run_story_gate, STORY_REVIEW_PROMPT


class StoryQualityGateTests(unittest.TestCase):
    def test_schema_and_dimensions(self):
        payload = {"scores": {d: 7 for d in DIMENSIONS}, "overall_score": 7, "issues": [],
                   "rewrite_brief": "Add a sharper opening", "verdict": "ready"}
        self.assertEqual(_parse(json.dumps(payload))["verdict"], "ready")
        self.assertEqual(len(DIMENSIONS), 12)

    def test_low_scores_generate_specific_coaching(self):
        review = {"scores": {"opening_hook": 5, "laugh_density": 6, "payoff": 7},
                  "issues": ["Weak opening"], "rewrite_brief": "Open on the absurd complaint"}
        feedback = coach_feedback(review)
        self.assertIn("Weak opening", feedback["improvements"])
        self.assertIn("Open on the absurd complaint", feedback["pacing_notes"][0])

    def test_review_prompt_enforces_dialogue_sketch_format(self):
        self.assertIn("dialogue-driven animated comedy sketch", STORY_REVIEW_PROMPT)
        self.assertIn("laugh density", STORY_REVIEW_PROMPT.lower())
        self.assertIn("first spoken line itself", STORY_REVIEW_PROMPT.lower())
        self.assertIn("final line must transform an earlier detail", STORY_REVIEW_PROMPT.lower())
        self.assertIn("Both main speakers", STORY_REVIEW_PROMPT)
        self.assertNotIn("ONE narrator", STORY_REVIEW_PROMPT)
        self.assertNotIn("indirect/reported speech", STORY_REVIEW_PROMPT)

    def test_weaker_rewrite_never_replaces_the_best_candidate(self):
        class FakeCompletions:
            def __init__(self):
                self.responses = [(7.5, "revise"), (7.0, "revise"), (6.0, "revise")]
            def create(self, **kwargs):
                score, verdict = self.responses.pop(0)
                payload = {
                    "scores": {dimension: score for dimension in DIMENSIONS},
                    "overall_score": score, "issues": ["Needs one more polish pass"],
                    "rewrite_brief": "Sharpen the final callback", "verdict": verdict,
                }
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload))
                )])
        client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        drafts = iter([
            {"title": "Best original"},
            {"title": "Second candidate"},
            {"title": "Weaker rewrite"},
        ])
        selected, history, _ = run_story_gate(
            client, "test-model", lambda feedback: next(drafts), {},
            max_rewrites=1, candidate_count=2,
        )
        self.assertEqual(selected["title"], "Best original")
        self.assertEqual(len(history), 3)

    def test_failed_candidate_does_not_discard_later_valid_candidate(self):
        class FakeCompletions:
            def create(self, **kwargs):
                payload = {"scores": {dimension: 8 for dimension in DIMENSIONS},
                           "overall_score": 8, "issues": [], "rewrite_brief": "",
                           "verdict": "ready"}
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload))
                )])
        client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        drafts = iter([RuntimeError("transient generation failure"), {"title": "Valid second"}])
        def generate(_feedback):
            item = next(drafts)
            if isinstance(item, Exception):
                raise item
            return item
        selected, history, _ = run_story_gate(
            client, "test-model", generate, {}, max_rewrites=0, candidate_count=2,
        )
        self.assertEqual(selected["title"], "Valid second")
        self.assertIn("generation_error", history[0])

    def test_failed_rewrite_keeps_best_existing_candidate(self):
        class FakeCompletions:
            def create(self, **kwargs):
                payload = {"scores": {dimension: 7 for dimension in DIMENSIONS},
                           "overall_score": 7, "issues": ["Could sharpen"], "rewrite_brief": "Tighten",
                           "verdict": "revise"}
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload))
                )])
        client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        calls = 0
        def generate(_feedback):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"title": "Keep this"}
            raise RuntimeError("rewrite provider temporarily unavailable")
        selected, history, _ = run_story_gate(
            client, "test-model", generate, {}, max_rewrites=1, candidate_count=1,
        )
        self.assertEqual(selected["title"], "Keep this")
        self.assertTrue(history[-1]["best_candidate_retained"])

    def test_weak_callback_and_payoff_force_revision(self):
        from story_quality_gate import review_story
        class FakeCompletions:
            def create(self, **kwargs):
                scores = {dimension: 9 for dimension in DIMENSIONS}
                scores["callback"] = 4
                scores["payoff"] = 5
                payload = {"scores": scores, "overall_score": 9.5, "issues": ["Turn 18: weak button"],
                           "rewrite_brief": "Transform the opening object in the final line.", "verdict": "ready"}
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        review = review_story(client, "test-model", {"title": "Test", "dialogue": []})
        self.assertEqual(review["verdict"], "revise")
        self.assertLess(review["overall_score"], 9)

    def test_rewrites_are_based_on_best_candidate_not_last_candidate(self):
        class FakeCompletions:
            def __init__(self):
                self.scores = [7.0, 6.0, 7.5, 8.0]
            def create(self, **kwargs):
                score = self.scores.pop(0)
                payload = {"scores": {dimension: score for dimension in DIMENSIONS},
                           "overall_score": score, "issues": ["Weak callback"],
                           "rewrite_brief": "Improve the callback and final reversal.",
                           "verdict": "revise" if score < 8 else "ready"}
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        seen=[]
        drafts=iter([{"title":"A"},{"title":"B"},{"title":"C"},{"title":"D"}])
        def generate(feedback):
            seen.append(feedback)
            return next(drafts)
        selected, history, _ = run_story_gate(client,"test-model",generate,{},max_rewrites=2,candidate_count=2)
        self.assertEqual(selected["title"],"D")
        self.assertEqual(len(history),4)
        self.assertIn("COMEDY PUNCH-UP REQUIREMENTS", seen[2]["pacing_notes"][0])

    def test_two_candidates_select_the_higher_scoring_sketch(self):
        class FakeCompletions:
            def __init__(self):
                self.scores = [6.5, 9.0]
            def create(self, **kwargs):
                score = self.scores.pop(0)
                payload = {"scores": {dimension: score for dimension in DIMENSIONS},
                           "overall_score": score, "issues": [], "rewrite_brief": "",
                           "verdict": "ready"}
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload))
                )])
        client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        drafts = iter([{"title": "First"}, {"title": "Second"}])
        selected, history, _ = run_story_gate(
            client, "test-model", lambda feedback: next(drafts), {},
            max_rewrites=0, candidate_count=2,
        )
        self.assertEqual(selected["title"], "Second")
        self.assertEqual(len(history), 2)
        self.assertEqual(history[1]["overall_score"], 9.0)


if __name__ == "__main__":
    unittest.main()
