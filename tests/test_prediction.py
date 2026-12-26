"""Inference contract tests using deterministic logits and no trained weights."""

import unittest
from itertools import combinations
from unittest.mock import Mock, patch

import numpy as np
import torch

import app


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.image = torch.zeros(1, 3, 8, 8)

    def test_default_averages_probabilities_after_softmax(self):
        scores = {
            "MobileNetV3-Large": [0.80, 0.15, 0.05],
            "EfficientNet-B0": [0.02, 0.55, 0.43],
        }
        models = {
            name: Mock(return_value=torch.tensor([row]).log())
            for name, row in scores.items()
        }
        with patch.object(app, "load_model", side_effect=models.__getitem__):
            label, probs, components = app.predict(app.SUGGESTED_ENSEMBLE_OPTION, self.image)

        self.assertEqual(label, 0)
        np.testing.assert_allclose(probs, [0.41, 0.35, 0.24], atol=1e-6)
        self.assertEqual(components.keys(), scores.keys())
        for name, expected in scores.items():
            np.testing.assert_allclose(components[name], expected, atol=1e-6)

    def test_five_single_models_and_every_pair(self):
        names = set(app.MODEL_SPECS)
        self.assertEqual(len(names), 5)
        expected = {frozenset([name]) for name in names}
        expected.update(map(frozenset, combinations(names, 2)))
        self.assertEqual(len(app.MODEL_OPTIONS), len(expected))
        model = Mock(return_value=torch.tensor([[0.0, 1.0, 2.0]]))
        actual = set()
        with patch.object(app, "load_model", return_value=model):
            for option in app.MODEL_OPTIONS:
                with self.subTest(option=option):
                    label, probs, components = app.predict(option, self.image)
                    self.assertEqual(label, 2)
                    self.assertAlmostEqual(float(probs.sum()), 1, places=6)
                    actual.add(frozenset(components))
        self.assertEqual(actual, expected)

    def test_invalid_scores_do_not_produce_a_class(self):
        for bad in (float("nan"), float("inf")):
            model = Mock(return_value=torch.tensor([[bad, 0.0, 0.0]]))
            with self.subTest(bad=bad), patch.object(app, "load_model", return_value=model):
                with self.assertRaises(ValueError):
                    app.predict("ResNet50", self.image)

    def test_missing_second_checkpoint_prevents_partial_prediction(self):
        first = Mock(return_value=torch.tensor([[1.0, 0.0, 0.0]]))
        with patch.object(app, "load_model", side_effect=[first, FileNotFoundError()]):
            with self.assertRaises(FileNotFoundError):
                app.predict(app.SUGGESTED_ENSEMBLE_OPTION, self.image)

    def test_raw_and_wrapped_state_dicts(self):
        state = {"layer.weight": torch.ones(1)}
        self.assertEqual(app.extract_state_dict(state), state)
        for key in ("state_dict", "model_state_dict", "model"):
            with self.subTest(key=key):
                self.assertEqual(app.extract_state_dict({key: state, "epoch": 2}), state)
