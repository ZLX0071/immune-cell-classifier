"""Run the upload lifecycle without opening checkpoints or using real samples."""

import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

import app


def crop(size, solid=False):
    image = Image.new("RGB", size, "purple")
    if not solid:
        image.putpixel((0, 0), (0, 0, 0))
    data = BytesIO()
    image.save(data, "PNG")
    return ("sample.png", data.getvalue(), "image/png")


@unittest.skipUnless(hasattr(AppTest, "file_uploader"), "Requires Streamlit upload testing support")
class SampleFlowTests(unittest.TestCase):
    def setUp(self):
        self.page = AppTest.from_string("import app\napp.main()", default_timeout=15)
        self.enterContext(patch.object(app, "resolve_checkpoint_path", return_value=None))
        scores = np.array([.3, .4, .3])
        self.predict = self.enterContext(
            patch.object(app, "predict", return_value=(1, scores, {"test": scores}))
        )
        self.enterContext(patch.object(app, "render_gradcam"))
        self.page.run()
        self.assertFalse(self.page.exception)

    def upload(self, data):
        self.page.file_uploader[0].set_value(data).run()
        self.assertFalse(self.page.exception)

    def test_replacement_and_reset(self):
        self.upload(crop((64, 64)))
        self.assertEqual(len(self.page.get("progress")), 3)
        self.assertTrue(any("Upscaling" in c.value for c in self.page.caption))
        self.upload(crop((320, 240), solid=True))
        self.assertIn("single solid color", self.page.warning[0].value)
        self.assertFalse(self.page.get("progress"))
        self.upload(("sample.png", b"bad", "image/png"))
        self.assertTrue(self.page.error)
        self.assertFalse(self.page.get("progress"))
        self.predict.assert_called_once()
        self.upload(crop((320, 240)))
        self.assertTrue(any("changes proportions" in c.value for c in self.page.caption))
        next(b for b in self.page.button if b.label == "Clear sample").click().run()
        self.assertFalse(self.page.exception)
        self.assertIsNone(self.page.file_uploader[0].value)
        self.assertFalse(self.page.get("progress"))
        self.assertFalse(self.page.warning)
        self.assertEqual(self.predict.call_count, 2)

    def test_missing_member_does_not_trigger_inference(self):
        with patch.object(app, "resolve_checkpoint_path", side_effect=FileNotFoundError):
            self.upload(crop((224, 224)))
        self.predict.assert_not_called()
        self.assertEqual(len(self.page.warning), 1)
        for name in app.get_selected_model_keys(app.SUGGESTED_ENSEMBLE_OPTION):
            self.assertIn(name, self.page.warning[0].value)
