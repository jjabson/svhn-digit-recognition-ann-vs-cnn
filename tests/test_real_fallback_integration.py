from pathlib import Path

import pytest

from config.fallback_inference_config import (
    FALLBACK_ENABLED_ENV,
    FALLBACK_MODEL_NAME_ENV,
    FALLBACK_MODEL_PATH_ENV,
    FALLBACK_CONFIDENCE_THRESHOLD_ENV,
    FallbackInferenceConfig,
)

from config.inference_config import InferenceConfig

from src.observability.metrics import InferenceMetrics

from src.orchestration.service_factory import (
    create_orchestrated_inference_service,
)

from src.schemas.orchestration import DecisionStatus


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FALLBACK_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "svhn_cnn_1.keras"
)

SAMPLE_IMAGES_DIR = (
    PROJECT_ROOT
    / "sample_images"
)


@pytest.fixture(scope="module")
def real_fallback_service():
    """
    Create a production inference service using the
    real primary and fallback CNN model artifacts.

    Load both models once for the module to avoid
    unnecessary TensorFlow model-loading overhead.
    """

    fallback_config = FallbackInferenceConfig(
        enabled=True,
        model_name="cnn_1",
        model_path=FALLBACK_MODEL_PATH,
        confidence_threshold=0.98,
    )

    return create_orchestrated_inference_service(
        config=InferenceConfig(
            model_name="cnn",
            confidence_threshold=0.90,
        ),
        fallback_config=fallback_config,
    )


def test_real_fallback_environment_configuration(
    monkeypatch,
):
    monkeypatch.setenv(
        FALLBACK_ENABLED_ENV,
        "true",
    )

    monkeypatch.setenv(
        FALLBACK_MODEL_NAME_ENV,
        "cnn_1",
    )

    monkeypatch.setenv(
        FALLBACK_MODEL_PATH_ENV,
        str(FALLBACK_MODEL_PATH),
    )

    monkeypatch.setenv(
        FALLBACK_CONFIDENCE_THRESHOLD_ENV,
        "0.98",
    )

    config = FallbackInferenceConfig.from_environment()

    assert config.enabled is True
    assert config.model_name == "cnn_1"
    assert config.model_path == FALLBACK_MODEL_PATH
    assert config.confidence_threshold == 0.98


def test_real_fallback_models_load_successfully(
    real_fallback_service,
):
    service = real_fallback_service

    assert service.model_name == "cnn"
    assert service.fallback_model_name == "cnn_1"

    assert service.fallback_predictor is not None

    assert (
        service.predictor
        is not service.fallback_predictor
    )

    assert (
        service.predictor.model.input_shape
        == (None, 32, 32, 1)
    )

    assert (
        service.fallback_predictor.model.input_shape
        == (None, 32, 32, 1)
    )

    assert (
        service.predictor.model.count_params()
        == 164362
    )

    assert (
        service.fallback_predictor.model.count_params()
        == 267306
    )

    assert (
        service.policy.confidence_threshold
        == 0.90
    )

    assert (
        service.policy.fallback_confidence_threshold
        == 0.98
    )


def test_real_primary_prediction_bypasses_fallback(
    real_fallback_service,
):
    image_path = (
        SAMPLE_IMAGES_DIR
        / "digit_3_true3.png"
    )

    decision = real_fallback_service.predict(
        image_path.read_bytes()
    )

    assert decision.status == DecisionStatus.ACCEPTED

    assert decision.selected_model == "cnn"

    assert decision.predicted_digit == 3

    assert decision.confidence >= 0.90

    assert decision.fallback_used is False

    assert decision.fallback_reason is None

    assert decision.review_required is False


def test_real_low_confidence_primary_triggers_fallback(
    real_fallback_service,
):
    image_path = (
        SAMPLE_IMAGES_DIR
        / "digit_8_true8.png"
    )

    image_bytes = image_path.read_bytes()

    primary_result = (
        real_fallback_service.predictor.predict(
            image_bytes
        )
    )

    assert primary_result.confidence < 0.90

    decision = real_fallback_service.predict(
        image_bytes
    )

    assert decision.status == DecisionStatus.ACCEPTED

    assert decision.selected_model == "cnn_1"

    assert decision.predicted_digit == 8

    assert decision.confidence >= 0.98

    assert decision.fallback_used is True

    assert (
        decision.fallback_reason
        == "primary_low_confidence"
    )

    assert decision.review_required is False


def test_real_fallback_records_inference_metrics(
    real_fallback_service,
    monkeypatch,
):
    metrics = InferenceMetrics()

    monkeypatch.setattr(
        real_fallback_service,
        "metrics",
        metrics,
    )

    primary_image = (
        SAMPLE_IMAGES_DIR
        / "digit_3_true3.png"
    )

    fallback_image = (
        SAMPLE_IMAGES_DIR
        / "digit_8_true8.png"
    )

    primary_decision = real_fallback_service.predict(
        primary_image.read_bytes()
    )

    fallback_decision = real_fallback_service.predict(
        fallback_image.read_bytes()
    )

    assert primary_decision.fallback_used is False
    assert fallback_decision.fallback_used is True

    snapshot = metrics.snapshot()

    assert snapshot.total_attempts == 2

    assert snapshot.accepted == 2

    assert snapshot.uncertain == 0

    assert snapshot.failed == 0

    assert snapshot.fallback_used_count == 1

    assert snapshot.fallback_rate == 0.5

    assert snapshot.total_latency_ms > 0.0