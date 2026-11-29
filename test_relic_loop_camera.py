import unittest

from relic_loop_camera import camera_description, camera_filter, camera_profile


class RelicLoopCameraTests(unittest.TestCase):
    def test_all_profiles_generate_real_zoompan_filters(self):
        profiles = (
            "push_in", "pull_out", "pan_right", "pan_left",
            "diagonal_right", "diagonal_left", "punch_in", "reveal", "handheld",
        )
        for profile in profiles:
            with self.subTest(profile=profile):
                result = camera_filter(profile, 90)
                self.assertIn("zoompan=", result)
                self.assertIn("scale=ceil(iw*1.30", result)
                self.assertIn("d=90", result)
                self.assertTrue(camera_description(profile))

    def test_action_selects_directional_pan_and_reveal_moves(self):
        self.assertEqual(camera_profile(1, 4.0, "walks across the room", ""), "pan_right")
        self.assertEqual(camera_profile(2, 4.0, "walks across the room", ""), "pan_left")
        self.assertEqual(camera_profile(1, 4.0, "discovers the hidden prop", ""), "reveal")
        self.assertEqual(camera_profile(2, 4.0, "discovers the hidden prop", ""), "pull_out")

    def test_reaction_uses_a_quick_zoom(self):
        self.assertEqual(camera_profile(1, 3.0, "shocked reaction", ""), "punch_in")
        self.assertEqual(camera_profile(2, 3.0, "shocked reaction", ""), "push_in")

    def test_unknown_profiles_and_too_short_moves_are_rejected(self):
        with self.assertRaises(ValueError):
            camera_filter("static", 60)
        with self.assertRaises(ValueError):
            camera_filter("push_in", 1)


if __name__ == "__main__":
    unittest.main()
