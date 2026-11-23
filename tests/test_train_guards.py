from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest

from src import train


@pytest.mark.parametrize(
    ("register", "accepted"),
    [(True, True), (True, False), (False, True)],
)
def test_production_alias_requires_acceptance(monkeypatch, register, accepted):
    trainer = train.Trainer.__new__(train.Trainer)
    trainer.tags = {}
    trainer.preprocess = SimpleNamespace(steps=[])
    trainer.fit = Mock()
    frame, target = pd.DataFrame({"input": [0, 1]}), pd.Series([0, 1])
    trainer.splits = {"val": (frame, target), "test": (frame, target)}
    trainer.y_val = target
    trainer.outcomes = {"val": frame, "test": frame}
    pipeline = Mock()
    pipeline.predict_proba.return_value = np.array([[0.8, 0.2], [0.3, 0.7]])
    monkeypatch.setattr(train, "Pipeline", Mock(return_value=pipeline))
    monkeypatch.setattr(train, "MISSING_SCENARIOS", {})
    monkeypatch.setattr(train, "triage_cutoffs", lambda *_: (0.3, 0.6))
    monkeypatch.setattr(train, "triage_metrics", lambda *_: {})
    monkeypatch.setattr(train, "acceptance", lambda _: {"check": accepted})
    monkeypatch.setattr(train.skops.io, "dumps", Mock())
    monkeypatch.setattr(train.skops.io, "get_untrusted_types", Mock())
    mlflow = MagicMock()
    mlflow.sklearn.log_model.return_value.registered_model_version = "6"
    monkeypatch.setattr(train, "mlflow", mlflow)

    trainer.register(
        {"model": "lgbm", "params": {}, "stage": "baseline"},
        pd.DataFrame(),
        register=register,
    )

    client = mlflow.MlflowClient.return_value
    if register:
        client.set_model_version_tag.assert_any_call(
            train.MODEL_NAME, "6", "acceptance_passed", str(accepted)
        )
    else:
        mlflow.MlflowClient.assert_not_called()
    if register and accepted:
        client.set_registered_model_alias.assert_called_once_with(
            train.MODEL_NAME, "production", "6"
        )
    else:
        client.set_registered_model_alias.assert_not_called()


def test_training_data_fingerprint_includes_outcomes_and_all_splits():
    splits = {
        name: (pd.DataFrame({"input": [0, 1]}), pd.Series([0, 1]))
        for name in train.SPLITS
    }
    outcomes = {name: pd.DataFrame({"grade": [4, 0]}) for name in train.SPLITS}
    fingerprint = train.training_data_sha256(splits, outcomes)
    assert fingerprint == train.training_data_sha256(splits, outcomes)
    outcomes["test"].loc[0, "grade"] = 3
    assert fingerprint != train.training_data_sha256(splits, outcomes)


@pytest.mark.parametrize("stored", [None, "different", "current"])
def test_from_run_checks_saved_fingerprint_before_using_leaderboard(monkeypatch, stored):
    tags = {"model_family": "lgbm", "selected_from": "tuned"}
    if stored is not None:
        tags["training_data_sha256"] = stored
    mlflow = Mock()
    mlflow.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(tags=tags, params={"n_estimators": "400"})
    )
    monkeypatch.setattr(train, "mlflow", mlflow)

    if stored == "current":
        best, _ = train.previous_selection("source", data_sha256="current")
        assert best["params"]["n_estimators"] == 400
    else:
        with pytest.raises(ValueError, match="--reuse-params"):
            train.previous_selection("source", data_sha256="current")
        mlflow.load_table.assert_not_called()
        best, _ = train.previous_selection("source")
        assert best["params"]["n_estimators"] == 400
