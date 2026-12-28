
"""Real-model FastAPI fallback inference integration tests."""

import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


api_module = importlib.import_module("api.app")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FALLBACK_MODEL_PATH = (
    PROJECT_ROOT / "models" / "svhn_cnn_1.keras"
)

SAMPLE_IMAGES = PROJECT_ROOT / "sample_images"

PRIMARY_THRESHOLD = 0.90
FALLBACK_THRESHOLD = 0.98

FALLBACK_ENV_VARS = (
    "SVHN_FALLBACK_ENABLED",
    "SVHN_FALLBACK_MODEL_NAME",
    "SVHN_FALLBACK_MODEL_PATH",
    "SVHN_FALLBACK_CONFIDENCE_THRESHOLD",
)

ORCHESTRATED_ENDPOINT = "/predict/orchestrated"
LEGACY_ENDPOINT = "/predict"
METRICS_ENDPOINT = "/observability/inference"


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def clean_fallback_environment(monkeypatch):
    """Remove inherited fallback configuration."""

    for name in FALLBACK_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fallback_enabled_client(
    monkeypatch,
    clean_fallback_environment,
):
    """Start FastAPI with real fallback inference enabled."""

    assert FALLBACK_MODEL_PATH.is_file(), (
        f"Missing fallback model: {FALLBACK_MODEL_PATH}"
    )

    monkeypatch.setenv(
        "SVHN_FALLBACK_ENABLED",
        "true",
    )

    monkeypatch.setenv(
        "SVHN_FALLBACK_MODEL_NAME",
        "cnn_1",
    )

    monkeypatch.setenv(
        "SVHN_FALLBACK_MODEL_PATH",
        str(FALLBACK_MODEL_PATH),
    )

    monkeypatch.setenv(
        "SVHN_FALLBACK_CONFIDENCE_THRESHOLD",
        str(FALLBACK_THRESHOLD),
    )

    with TestClient(api_module.app) as client:
        yield client

    assert api_module.inference_service is None
    assert api_module.inference_metrics is None


@pytest.fixture
def fallback_disabled_client(
    clean_fallback_environment,
):
    """Start FastAPI with default primary-only inference."""

    with TestClient(api_module.app) as client:
        yield client

    assert api_module.inference_service is None
    assert api_module.inference_metrics is None


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def post_digit(
    client: TestClient,
    digit: int,
    endpoint: str = ORCHESTRATED_ENDPOINT,
):
    """Submit a real sample image to the prediction API."""

    image_path = (
        SAMPLE_IMAGES / f"digit_{digit}_true{digit}.png"
    )

    assert image_path.is_file(), (
        f"Missing sample image: {image_path}"
    )

    with image_path.open("rb") as image_file:
        response = client.post(
            endpoint,
            files={
                "file": (
                    image_path.name,
                    image_file,
                    "image/png",
                ),
            },
        )

    assert response.status_code == 200, response.text

    return response.json()


def get_metrics(client: TestClient):
    """Retrieve process-local inference metrics."""

    response = client.get(METRICS_ENDPOINT)

    assert response.status_code == 200, response.text

    return response.json()


def assert_initial_metrics(metrics):
    """Verify a newly initialized metrics collector."""

    assert metrics["total_attempts"] == 0
    assert metrics["accepted"] == 0
    assert metrics["uncertain"] == 0
    assert metrics["failed"] == 0
    assert metrics["fallback_used_count"] == 0
    assert metrics["fallback_rate"] == 0.0
    assert metrics["total_latency_ms"] == 0.0
    assert metrics["average_latency_ms"] == 0.0
    assert metrics["max_latency_ms"] == 0.0


def assert_positive_latency(metrics):
    """Verify internally consistent latency measurements."""

    assert metrics["total_latency_ms"] > 0
    assert metrics["average_latency_ms"] > 0
    assert metrics["max_latency_ms"] > 0

    assert metrics["average_latency_ms"] == pytest.approx(
        metrics["total_latency_ms"]
        / metrics["total_attempts"]
    )

    assert (
        metrics["average_latency_ms"]
        <= metrics["max_latency_ms"]
        <= metrics["total_latency_ms"]
    )


# ---------------------------------------------------------
# Fallback-enabled integration tests
# ---------------------------------------------------------

def test_fallback_enabled_primary_accepted(
    fallback_enabled_client,
):
    """A high-confidence primary prediction bypasses fallback."""

    result = post_digit(
        fallback_enabled_client,
        digit=3,
    )

    assert result["predicted_digit"] == 3
    assert result["confidence"] >= PRIMARY_THRESHOLD
    assert result["selected_model"] == "cnn"
    assert result["status"] == "accepted"
    assert result["decision_reason"] is None
    assert result["fallback_used"] is False
    assert result["fallback_reason"] is None
    assert result["review_required"] is False


def test_fallback_enabled_low_confidence_recovery(
    fallback_enabled_client,
):
    """A low-confidence primary prediction triggers real fallback."""

    primary_result = post_digit(
        fallback_enabled_client,
        digit=8,
        endpoint=LEGACY_ENDPOINT,
    )

    assert primary_result["predicted_digit"] == 8
    assert primary_result["confidence"] < PRIMARY_THRESHOLD

    result = post_digit(
        fallback_enabled_client,
        digit=8,
    )

    assert result["predicted_digit"] == 8
    assert result["confidence"] >= FALLBACK_THRESHOLD
    assert result["selected_model"] == "cnn_1"
    assert result["status"] == "accepted"
    assert result["decision_reason"] is None
    assert result["fallback_used"] is True

    assert (
        result["fallback_reason"]
        == "primary_low_confidence"
    )

    assert result["review_required"] is False


def test_fallback_enabled_metrics(
    fallback_enabled_client,
):
    """Metrics correctly record real fallback utilization."""

    client = fallback_enabled_client

    assert_initial_metrics(get_metrics(client))

    post_digit(client, digit=3)
    post_digit(client, digit=8)

    metrics = get_metrics(client)

    assert metrics["total_attempts"] == 2
    assert metrics["accepted"] == 2
    assert metrics["uncertain"] == 0
    assert metrics["failed"] == 0
    assert metrics["fallback_used_count"] == 1
    assert metrics["fallback_rate"] == pytest.approx(0.5)

    assert_positive_latency(metrics)


# ---------------------------------------------------------
# Fallback-disabled integration tests
# ---------------------------------------------------------

def test_fallback_disabled_primary_accepted(
    fallback_disabled_client,
):
    """Default configuration preserves primary acceptance."""

    result = post_digit(
        fallback_disabled_client,
        digit=3,
    )

    assert result["predicted_digit"] == 3
    assert result["confidence"] >= PRIMARY_THRESHOLD
    assert result["selected_model"] == "cnn"
    assert result["status"] == "accepted"
    assert result["decision_reason"] is None
    assert result["fallback_used"] is False
    assert result["fallback_reason"] is None
    assert result["review_required"] is False


def test_fallback_disabled_low_confidence_uncertain(
    fallback_disabled_client,
):
    """Low confidence requires review when fallback is disabled."""

    result = post_digit(
        fallback_disabled_client,
        digit=8,
    )

    assert result["predicted_digit"] == 8
    assert result["confidence"] < PRIMARY_THRESHOLD
    assert result["selected_model"] == "cnn"
    assert result["status"] == "uncertain"
    assert result["decision_reason"] == "low_confidence"
    assert result["fallback_used"] is False
    assert result["fallback_reason"] is None
    assert result["review_required"] is True


def test_fallback_disabled_metrics(
    fallback_disabled_client,
):
    """Default configuration records no fallback utilization."""

    client = fallback_disabled_client

    assert_initial_metrics(get_metrics(client))

    post_digit(client, digit=3)
    post_digit(client, digit=8)

    metrics = get_metrics(client)

    assert metrics["total_attempts"] == 2
    assert metrics["accepted"] == 1
    assert metrics["uncertain"] == 1
    assert metrics["failed"] == 0
    assert metrics["fallback_used_count"] == 0
    assert metrics["fallback_rate"] == 0.0

    assert_positive_latency(metrics)


# ---------------------------------------------------------
# Input validation and backward compatibility
# ---------------------------------------------------------

def test_invalid_image_does_not_trigger_fallback(
    fallback_enabled_client,
):
    """Invalid input is rejected without recording an attempt."""

    client = fallback_enabled_client

    before = get_metrics(client)

    response = client.post(
        ORCHESTRATED_ENDPOINT,
        files={
            "file": (
                "invalid.png",
                b"This is not a valid image.",
                "image/png",
            ),
        },
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "The uploaded file is not a valid image."
    )

    after = get_metrics(client)

    assert after == before


def test_legacy_prediction_bypasses_fallback(
    fallback_enabled_client,
):
    """Legacy prediction preserves the original API contract."""

    client = fallback_enabled_client

    before = get_metrics(client)

    result = post_digit(
        client,
        digit=8,
        endpoint=LEGACY_ENDPOINT,
    )

    assert result["predicted_digit"] == 8
    assert result["confidence"] < PRIMARY_THRESHOLD

    assert "confidence_percent" in result
    assert "probabilities" in result

    assert set(result["probabilities"]) == {
        str(digit) for digit in range(10)
    }

    assert sum(
        result["probabilities"].values()
    ) == pytest.approx(1.0, abs=1e-6)

    assert "selected_model" not in result
    assert "status" not in result
    assert "fallback_used" not in result
    assert "fallback_reason" not in result
    assert "review_required" not in result

    after = get_metrics(client)

    assert after == before
