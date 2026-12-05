import tempfile, unittest, subprocess, json
from types import SimpleNamespace
from pathlib import Path
from maintenance_ai import redact, validate_patch_paths, validate_patch_in_sandbox, ALLOWED, MAX_SOURCE_CHARS, MAX_TOTAL_SOURCE_CHARS, MAX_FAILURE_CONTEXT_CHARS

class MaintenanceAITests(unittest.TestCase):
    def test_redacts_tokens(self):
        value=redact("Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345 token=supersecret")
        self.assertNotIn("abcdefghijklmnopqrstuvwxyz",value)
        self.assertNotIn("supersecret",value)
    def test_rejects_workflow_and_path_traversal(self):
        bad="diff --git a/.github/workflows/deploy.yml b/.github/workflows/deploy.yml\n--- a/.github/workflows/deploy.yml\n+++ b/.github/workflows/deploy.yml\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(ValueError): validate_patch_paths(bad)
        traversal="diff --git a/../evil.py b/../evil.py\n--- a/../evil.py\n+++ b/../evil.py\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(ValueError): validate_patch_paths(traversal)
    def test_allows_only_existing_ai_component_paths(self):
        self.assertIn("maintenance_ai.py",ALLOWED)
    def test_maintenance_request_stays_within_conservative_context_budget(self):
        # Groq's 8k TPM ceiling rejected the former 10.6k-token request.
        self.assertLessEqual(MAX_SOURCE_CHARS, 4000)
        self.assertLessEqual(MAX_TOTAL_SOURCE_CHARS, 12000)
        self.assertLessEqual(MAX_FAILURE_CONTEXT_CHARS, 3000)

    def test_source_selection_prioritizes_production_and_maintenance_files(self):
        from maintenance_ai import propose_repair
        source = {
            "creative_ai.py": "C" * 9000,
            "relic_loop_video.py": "R" * 2000,
            "maintenance_ai.py": "M" * 2000,
            "test_relic_loop_video.py": "T" * 2000,
        }
        class FakeCompletions:
            def create(self, **kwargs):
                self.payload = json.loads(kwargs["messages"][1]["content"])
                response = {"diagnosis":"test","category":"unknown","confidence":0.0,
                            "repairable":False,"patch":"","risks":[]}
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)))])
        completions = FakeCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        propose_repair("ffmpeg failed", source, client=client, model="test")
        included = list(completions.payload["source_files"])
        self.assertEqual(included[:3], ["relic_loop_video.py", "maintenance_ai.py", "test_relic_loop_video.py"])
        self.assertLessEqual(sum(map(len, completions.payload["source_files"].values())), MAX_TOTAL_SOURCE_CHARS)

    def test_sandbox_applies_patch_and_compiles_without_touching_checkout(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/"maintenance_ai.py").write_text("VALUE = 1\n")
            patch="diff --git a/maintenance_ai.py b/maintenance_ai.py\n--- a/maintenance_ai.py\n+++ b/maintenance_ai.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"
            report=validate_patch_in_sandbox(root,patch)
            self.assertTrue(report["valid"])
            self.assertTrue(report["sandbox_only"])
            self.assertEqual((root/"maintenance_ai.py").read_text(),"VALUE = 1\n")
    def test_rejects_non_ai_patch(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/"maintenance_ai.py").write_text("VALUE = 1\n")
            patch="diff --git a/chispa_pifia_v2.py b/chispa_pifia_v2.py\n--- a/chispa_pifia_v2.py\n+++ b/chispa_pifia_v2.py\n@@ -1 +1 @@\n-a\n+b\n"
            with self.assertRaises(ValueError): validate_patch_in_sandbox(root,patch)
    def test_revise_patch_returns_a_valid_json_diff(self):
        from unittest.mock import patch
        from maintenance_ai import revise_patch
        patch_text = "\n".join([
            "diff --git a/maintenance_ai.py b/maintenance_ai.py",
            "--- a/maintenance_ai.py",
            "+++ b/maintenance_ai.py",
            "@@ -1 +1 @@",
            "-VALUE = 1",
            "+VALUE = 2",
        ])
        fake_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"patch": patch_text})))]
        )
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: fake_response)
            )
        )
        fake_groq = SimpleNamespace(Groq=lambda **kwargs: fake_client)
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}), patch.dict("sys.modules", {"groq": fake_groq}):
            revised = revise_patch("failure", {"maintenance_ai.py": "VALUE = 1"}, {"patch": "bad"}, "bad headers")
        self.assertEqual(revised, patch_text)


if __name__ == "__main__": unittest.main()
