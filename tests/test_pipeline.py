"""Unit and integration tests for the Applied AI ML pipeline suite."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from applied_ai.cli import main
from applied_ai.datasets import load_tasks
from applied_ai.evaluation import evaluate_task
from applied_ai.modeling import build_models


class TestAppliedAIPipeline(unittest.TestCase):
    def test_load_all_tasks_have_no_missing_values(self) -> None:
        tasks = load_tasks("all")
        self.assertEqual([t.key for t in tasks], ["iris", "wine", "diabetes"])
        expected_shapes = {"iris": (150, 5), "wine": (178, 14), "diabetes": (442, 11)}
        for spec in tasks:
            self.assertEqual(spec.df.shape, expected_shapes[spec.key])
            self.assertEqual(int(spec.df.isna().sum().sum()), 0)

    def test_invalid_task_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            load_tasks("unknown")

    def test_models_wrap_scaler_in_pipeline(self) -> None:
        for task_type in ("classification", "regression"):
            models = build_models(task_type)
            self.assertEqual(len(models), 3)
            for pipe in models.values():
                self.assertIn("scaler", pipe.named_steps)
                self.assertIn("model", pipe.named_steps)

    def test_iris_reproduces_expected_accuracy(self) -> None:
        spec = load_tasks("iris")[0]
        result = evaluate_task(spec, cv_folds=5)
        svc = next(m for m in result.metrics if m["model"] == "SVC")
        self.assertAlmostEqual(svc["accuracy"], 0.9667, places=4)
        self.assertAlmostEqual(svc["macro_f1"], 0.9666, places=4)
        self.assertIsNotNone(result.conf_matrix)

    def test_wine_reproduces_expected_metrics(self) -> None:
        spec = load_tasks("wine")[0]
        result = evaluate_task(spec, cv_folds=5)
        knn = next(m for m in result.metrics if m["model"] == "KNN")
        self.assertAlmostEqual(knn["accuracy"], 0.9722, places=4)
        self.assertAlmostEqual(knn["macro_f1"], 0.9718, places=4)

    def test_diabetes_reproduces_expected_metrics(self) -> None:
        spec = load_tasks("diabetes")[0]
        result = evaluate_task(spec, cv_folds=5)
        ridge = next(m for m in result.metrics if m["model"] == "Ridge")
        self.assertAlmostEqual(ridge["r2"], 0.4541, places=4)
        self.assertAlmostEqual(ridge["mae"], 42.8120, places=3)

    def test_cli_generates_metrics_and_saved_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "reports"
            models_dir = Path(tmp) / "models"
            code = main([
                "--task", "iris",
                "--output-dir", str(out_dir),
                "--models-dir", str(models_dir),
                "--no-plots",
                "--save-models",
            ])
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / "metrics.json").exists())
            self.assertTrue((out_dir / "metrics_summary.csv").exists())
            self.assertTrue(any(models_dir.glob("*.joblib")))


if __name__ == "__main__":
    unittest.main()
