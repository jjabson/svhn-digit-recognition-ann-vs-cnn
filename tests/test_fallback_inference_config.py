import pytest

from config.fallback_inference_config import (
    FALLBACK_ENABLED_ENV,
    FALLBACK_MODEL_NAME_ENV,
    FALLBACK_MODEL_PATH_ENV,
    FALLBACK_CONFIDENCE_THRESHOLD_ENV,
    FallbackInferenceConfig,
    FallbackInferenceConfigurationError,
)


def test_fallback_is_disabled_by_default(
    monkeypatch,
):
    monkeypatch.delenv(
        FALLBACK_ENABLED_ENV,
        raising=False,
    )
    monkeypatch.delenv(
        FALLBACK_MODEL_NAME_ENV,
        raising=False,
    )
    monkeypatch.delenv(
        FALLBACK_MODEL_PATH_ENV,
        raising=False,
    )

    config = FallbackInferenceConfig.from_environment()

    assert config.enabled is False
    assert config.model_name is None
    assert config.model_path is None


def test_enabled_fallback_requires_model_name(
    monkeypatch,
    tmp_path,
):
    model_path = tmp_path / "fallback.keras"
    model_path.write_bytes(b"fake-model")

    monkeypatch.setenv(
        FALLBACK_ENABLED_ENV,
        "true",
    )
    monkeypatch.delenv(
        FALLBACK_MODEL_NAME_ENV,
        raising=False,
    )
    monkeypatch.setenv(
        FALLBACK_MODEL_PATH_ENV,
        str(model_path),
    )

    with pytest.raises(
        FallbackInferenceConfigurationError,
        match=(
            f"{FALLBACK_MODEL_NAME_ENV} is required"
        ),
    ):
        FallbackInferenceConfig.from_environment()


def test_enabled_fallback_requires_model_path(
    monkeypatch,
):
    monkeypatch.setenv(
        FALLBACK_ENABLED_ENV,
        "true",
    )
    monkeypatch.setenv(
        FALLBACK_MODEL_NAME_ENV,
        "ann",
    )
    monkeypatch.delenv(
        FALLBACK_MODEL_PATH_ENV,
        raising=False,
    )

    with pytest.raises(
        FallbackInferenceConfigurationError,
        match=(
            f"{FALLBACK_MODEL_PATH_ENV} is required"
        ),
    ):
        FallbackInferenceConfig.from_environment()


def test_enabled_fallback_requires_existing_model_file(
    monkeypatch,
    tmp_path,
):
    missing_path = (
        tmp_path / "missing.keras"
    )

    monkeypatch.setenv(
        FALLBACK_ENABLED_ENV,
        "true",
    )
    monkeypatch.setenv(
        FALLBACK_MODEL_NAME_ENV,
        "ann",
    )
    monkeypatch.setenv(
        FALLBACK_MODEL_PATH_ENV,
        str(missing_path),
    )

    with pytest.raises(
        FallbackInferenceConfigurationError,
        match="Fallback model file was not found",
    ):
        FallbackInferenceConfig.from_environment()


def test_enabled_fallback_loads_configuration(
    monkeypatch,
    tmp_path,
):
    model_path = (
        tmp_path / "fallback.keras"
    )
    model_path.write_bytes(b"fake-model")

    monkeypatch.setenv(
        FALLBACK_ENABLED_ENV,
        "true",
    )
    monkeypatch.setenv(
        FALLBACK_MODEL_NAME_ENV,
        "ann",
    )
    monkeypatch.setenv(
        FALLBACK_MODEL_PATH_ENV,
        str(model_path),
    )
    monkeypatch.setenv(
        FALLBACK_CONFIDENCE_THRESHOLD_ENV,
        "0.98",
    )

    config = FallbackInferenceConfig.from_environment()

    assert config.enabled is True
    assert config.model_name == "ann"
    assert config.model_path == model_path
    assert config.confidence_threshold == 0.98


def test_enabled_fallback_accepts_confidence_threshold(
    tmp_path,
):
    model_path = tmp_path / "fallback.keras"
    model_path.write_bytes(b"model")

    config = FallbackInferenceConfig(
        enabled=True,
        model_name="cnn_1",
        model_path=model_path,
        confidence_threshold=0.98,
    )

    config.validate()

    assert config.confidence_threshold == 0.98


def test_fallback_rejects_invalid_confidence_threshold():
    config = FallbackInferenceConfig(
        enabled=False,
        confidence_threshold=1.01,
    )

    with pytest.raises(
        FallbackInferenceConfigurationError,
        match="fallback confidence_threshold must be between",
    ):
        config.validate()


def test_enabled_fallback_requires_confidence_threshold(
    tmp_path,
):
    model_path = tmp_path / "fallback.keras"
    model_path.write_bytes(b"model")

    config = FallbackInferenceConfig(
        enabled=True,
        model_name="cnn_1",
        model_path=model_path,
    )

    with pytest.raises(
        FallbackInferenceConfigurationError,
        match="Fallback confidence threshold is required",
    ):
        config.validate()


def test_fallback_config_reads_confidence_threshold_from_environment(
    monkeypatch,
    tmp_path,
):
    model_path = tmp_path / "fallback.keras"
    model_path.write_bytes(b"model")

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
        str(model_path),
    )
    monkeypatch.setenv(
        "SVHN_FALLBACK_CONFIDENCE_THRESHOLD",
        "0.98",
    )

    config = FallbackInferenceConfig.from_environment()

    assert config.enabled is True
    assert config.confidence_threshold == 0.98