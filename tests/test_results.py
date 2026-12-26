"""UI boundaries with synthetic scores and no external files."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

import app


class ResultTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (16, 16))
        self.ui = MagicMock()
        patcher = patch.object(app, "st", self.ui)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_review_boundary(self):
        for score, warn in [(0.4999, True), (0.5, False), (0.8, False)]:
            with self.subTest(score=score):
                self.ui.reset_mock()
                probs = np.array([score, (1-score)/2, (1-score)/2])
                with patch.object(app, "predict", return_value=(0, probs, {"test": probs})):
                    app.show_prediction("test", self.image)
                self.assertEqual(self.ui.warning.called, warn)
                self.assertEqual(self.ui.progress.call_count, 3)

    def test_errors_do_not_leak_paths_or_produce_results(self):
        for exception in (FileNotFoundError, RuntimeError, ValueError, EOFError):
            with patch.object(app, "predict", side_effect=exception("/private/path")):
                self.assertIsNone(app.show_prediction("test", self.image))
                self.assertNotIn("/private/path", str(self.ui.error.call_args))
                self.ui.progress.assert_not_called()

    def test_heatmap_failure_does_not_skip_second_member(self):
        self.ui.columns.return_value = [MagicMock(), MagicMock()]
        with patch.object(app, "GRADCAM_AVAILABLE", True), patch.object(
            app, "load_model", side_effect=RuntimeError
        ) as load:
            app.render_gradcam(app.SUGGESTED_ENSEMBLE_OPTION, None, self.image, 1)
        self.assertEqual(load.call_count, 2)
        self.assertEqual(self.ui.warning.call_count, 2)
