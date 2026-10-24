"""
tests/conftest.py — shared v3.0 test fixtures
=============================================
v3.0 changed the defaults on purpose:

  * No trained model  => backend "UNTRAINED" => shadow-only (fail-closed)
  * Hedge legs no longer fill instantly for free

Legacy architecture tests exercise the APPROVED (real-order) code paths, so
they need an explicit "pretend we have a trained model" fixture. Making that
opt-in is the whole point: real trading must never happen by accident.
"""
from __future__ import annotations

import numpy as np
import pytest

from aegis.brain import MetaLabelerEngine


class StubTrainedLabeler(MetaLabelerEngine):
    """A labeler that behaves like a healthy calibrated model for tests ONLY."""

    def __init__(self, prob: float = 0.78, auc: float = 0.74) -> None:
        self.models_dir = None
        self.onnx_path = None
        self.meta_path = None
        self.backend = "ONNX_RUNTIME_CPP"     # pretend trained
        self._ort_session = None
        self._input_name = "float_input"
        self._sk_model = None
        self.last_inference_us = 12.0
        self.avg_inference_us = 12.0
        self.validation_auc = auc
        self.model_data_hash = "testhash"
        self.model_data_range = "test range"
        self.model_trained_at = "2026-01-01T00:00:00"
        self.model_is_stale = False
        from aegis.brain import FEATURE_NAMES
        self.feature_names = list(FEATURE_NAMES)
        self._fixed_prob = prob

    def predict_proba_single(self, feat_vec):  # noqa: ANN001
        return self._fixed_prob, self.last_inference_us


@pytest.fixture()
def trained_labeler():
    return StubTrainedLabeler()


@pytest.fixture()
def approved_engine_cfg():
    """Config for tests that must exercise real-order approval paths."""
    from aegis.config import EngineConfig

    cfg = EngineConfig()
    cfg.risk.initial_equity_usd = 10_000.0
    return cfg


def make_brain_with_stub(cfg, prob: float = 0.78, auc: float = 0.74):
    """Build a HierarchicalBrain whose meta-labeler is stubbed as trained."""
    from aegis.brain import HierarchicalBrain

    brain = HierarchicalBrain(cfg)
    brain.meta_labeler = StubTrainedLabeler(prob=prob, auc=auc)
    return brain
