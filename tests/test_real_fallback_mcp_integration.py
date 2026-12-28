"""Real-model MCP fallback inference integration tests."""

import asyncio
import base64
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config.fallback_inference_config import (
    FALLBACK_ENABLED_ENV,
    FALLBACK_MODEL_NAME_ENV,
    FALLBACK_MODEL_PATH_ENV,
    FALLBACK_CONFIDENCE_THRESHOLD_ENV,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FALLBACK_MODEL_PATH = (
    PROJECT_ROOT / "models" / "svhn_cnn_1.keras"
)

SAMPLE_IMAGES_DIR = PROJECT_ROOT / "sample_images"

PRIMARY_THRESHOLD = 0.90
FALLBACK_THRESHOLD = 0.98


# ---------------------------------------------------------
# MCP session and tool helpers
# ---------------------------------------------------------

@asynccontextmanager
async def mcp_inference_session(
    runtime_dir: Path,
    *,
    fallback_enabled: bool,
):
    """Start an isolated MCP server with configurable fallback."""

    env = {
        "SVHN_RUNTIME_STATE_DIR": str(runtime_dir),
        FALLBACK_ENABLED_ENV: (
            "true" if fallback_enabled else "false"
        ),
    }

    if fallback_enabled:
        assert FALLBACK_MODEL_PATH.is_file(), (
            f"Missing fallback model: {FALLBACK_MODEL_PATH}"
        )

        env.update({
            FALLBACK_MODEL_NAME_ENV: "cnn_1",
            FALLBACK_MODEL_PATH_ENV: str(FALLBACK_MODEL_PATH),
            FALLBACK_CONFIDENCE_THRESHOLD_ENV: str(
                FALLBACK_THRESHOLD
            ),
        })

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=PROJECT_ROOT,
        env=env,
    )

    async with stdio_client(server_params) as streams:
        read_stream, write_stream = streams

        async with ClientSession(
            read_stream,
            write_stream,
        ) as session:
            await session.initialize()
            yield session


async def call_tool(
    session: ClientSession,
    name: str,
    arguments: dict | None = None,
) -> dict:
    """Invoke a structured MCP tool and validate its response."""

    result = await session.call_tool(
        name,
        arguments=arguments or {},
    )

    assert not result.is_error, (
        f"{name} returned an error: {result.content}"
    )

    assert result.structured_content is not None, (
        f"{name} returned no structured content: "
        f"{result.content}"
    )

    return result.structured_content


async def assert_tool_error(
    session: ClientSession,
    name: str,
    arguments: dict,
    expected_message: str,
) -> None:
    """Verify an MCP tool rejects invalid input."""

    result = await session.call_tool(
        name,
        arguments=arguments,
    )

    assert result.is_error is True

    assert result.structured_content is None

    assert any(
        content.type == "text"
        and expected_message in content.text
        for content in result.content
    ), (
        f"Expected error message: {expected_message!r}; "
        f"received: {result.content}"
    )


async def predict_digit(
    session: ClientSession,
    digit: int,
) -> dict:
    """Submit a real base64-encoded sample image."""

    image_path = (
        SAMPLE_IMAGES_DIR / f"digit_{digit}_true{digit}.png"
    )

    assert image_path.is_file(), (
        f"Missing sample image: {image_path}"
    )

    image_data = base64.b64encode(
        image_path.read_bytes()
    ).decode("ascii")

    return await call_tool(
        session,
        "predict_digit",
        arguments={"image_data": image_data},
    )


async def assert_primary_configuration(
    session: ClientSession,
) -> None:
    """Verify the isolated server's primary configuration."""

    config = await call_tool(
        session,
        "get_inference_config",
    )

    assert config["model_name"] == "cnn"
    assert config["confidence_threshold"] == PRIMARY_THRESHOLD


async def get_metrics(
    session: ClientSession,
) -> dict:
    """Retrieve process-local MCP inference metrics."""

    return await call_tool(
        session,
        "get_inference_metrics",
    )


def assert_initial_metrics(metrics: dict) -> None:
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


def assert_positive_latency(metrics: dict) -> None:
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

def test_mcp_fallback_enabled_primary_accepted(tmp_path):
    """High-confidence primary prediction bypasses fallback."""

    async def verify():
        async with mcp_inference_session(
                tmp_path / "runtime",
                fallback_enabled=True,
        ) as session:
            await assert_primary_configuration(session)

            result = await predict_digit(session, digit=3)

            assert result["predicted_digit"] == 3
            assert result["confidence"] >= PRIMARY_THRESHOLD
            assert result["selected_model"] == "cnn"
            assert result["status"] == "accepted"
            assert result["decision_reason"] is None
            assert result["fallback_used"] is False
            assert result["fallback_reason"] is None
            assert result["review_required"] is False

    asyncio.run(verify())


def test_mcp_fallback_enabled_low_confidence_recovery(tmp_path):
    """Low-confidence primary prediction triggers real fallback."""

    async def verify():
        async with mcp_inference_session(
                tmp_path / "runtime",
                fallback_enabled=True,
        ) as session:
            await assert_primary_configuration(session)

            result = await predict_digit(session, digit=8)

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

    asyncio.run(verify())


# ---------------------------------------------------------
# Fallback-disabled integration tests
# ---------------------------------------------------------

def test_mcp_fallback_disabled_primary_accepted(tmp_path):
    """Disabled fallback preserves primary acceptance."""

    async def verify():
        async with mcp_inference_session(
            tmp_path / "runtime",
            fallback_enabled=False,
        ) as session:
            await assert_primary_configuration(session)

            result = await predict_digit(session, digit=3)

            assert result["predicted_digit"] == 3
            assert result["confidence"] >= PRIMARY_THRESHOLD
            assert result["selected_model"] == "cnn"
            assert result["status"] == "accepted"
            assert result["decision_reason"] is None
            assert result["fallback_used"] is False
            assert result["fallback_reason"] is None
            assert result["review_required"] is False

    asyncio.run(verify())


def test_mcp_fallback_disabled_low_confidence_uncertain(
    tmp_path,
):
    """Low confidence requires review without fallback."""

    async def verify():
        async with mcp_inference_session(
            tmp_path / "runtime",
            fallback_enabled=False,
        ) as session:
            await assert_primary_configuration(session)

            result = await predict_digit(session, digit=8)

            assert result["predicted_digit"] == 8
            assert result["confidence"] < PRIMARY_THRESHOLD
            assert result["selected_model"] == "cnn"
            assert result["status"] == "uncertain"
            assert result["decision_reason"] == "low_confidence"
            assert result["fallback_used"] is False
            assert result["fallback_reason"] is None
            assert result["review_required"] is True

    asyncio.run(verify())


# ---------------------------------------------------------
# MCP observability integration tests
# ---------------------------------------------------------

def test_mcp_fallback_enabled_metrics(tmp_path):
    """Metrics correctly record real fallback utilization."""

    async def verify():
        async with mcp_inference_session(
            tmp_path / "runtime",
            fallback_enabled=True,
        ) as session:
            await assert_primary_configuration(session)

            assert_initial_metrics(
                await get_metrics(session)
            )

            primary_result = await predict_digit(
                session,
                digit=3,
            )

            fallback_result = await predict_digit(
                session,
                digit=8,
            )

            assert primary_result["status"] == "accepted"
            assert primary_result["fallback_used"] is False

            assert fallback_result["status"] == "accepted"
            assert fallback_result["fallback_used"] is True

            metrics = await get_metrics(session)

            assert metrics["total_attempts"] == 2
            assert metrics["accepted"] == 2
            assert metrics["uncertain"] == 0
            assert metrics["failed"] == 0
            assert metrics["fallback_used_count"] == 1

            assert metrics["fallback_rate"] == pytest.approx(
                0.5
            )

            assert_positive_latency(metrics)

    asyncio.run(verify())


def test_mcp_fallback_disabled_metrics(tmp_path):
    """Disabled fallback records no fallback utilization."""

    async def verify():
        async with mcp_inference_session(
            tmp_path / "runtime",
            fallback_enabled=False,
        ) as session:
            await assert_primary_configuration(session)

            assert_initial_metrics(
                await get_metrics(session)
            )

            primary_result = await predict_digit(
                session,
                digit=3,
            )

            uncertain_result = await predict_digit(
                session,
                digit=8,
            )

            assert primary_result["status"] == "accepted"
            assert primary_result["fallback_used"] is False

            assert uncertain_result["status"] == "uncertain"
            assert uncertain_result["fallback_used"] is False

            metrics = await get_metrics(session)

            assert metrics["total_attempts"] == 2
            assert metrics["accepted"] == 1
            assert metrics["uncertain"] == 1
            assert metrics["failed"] == 0
            assert metrics["fallback_used_count"] == 0
            assert metrics["fallback_rate"] == 0.0

            assert_positive_latency(metrics)

    asyncio.run(verify())


# ---------------------------------------------------------
# Invalid input integration tests
# ---------------------------------------------------------

def test_mcp_invalid_image_does_not_trigger_fallback(
    tmp_path,
):
    """Valid Base64 containing invalid image data is rejected."""

    async def verify():
        async with mcp_inference_session(
            tmp_path / "runtime",
            fallback_enabled=True,
        ) as session:
            await assert_primary_configuration(session)

            # Establish existing nonzero inference metrics.
            result = await predict_digit(session, digit=8)

            assert result["status"] == "accepted"
            assert result["fallback_used"] is True

            before = await get_metrics(session)

            assert before["total_attempts"] == 1
            assert before["fallback_used_count"] == 1

            invalid_image_data = base64.b64encode(
                b"This is not a valid image."
            ).decode("ascii")

            await assert_tool_error(
                session,
                name="predict_digit",
                arguments={
                    "image_data": invalid_image_data,
                },
                expected_message=(
                    "The uploaded file is not a valid image."
                ),
            )

            after = await get_metrics(session)

            assert after == before

    asyncio.run(verify())


def test_mcp_invalid_base64_does_not_trigger_fallback(
    tmp_path,
):
    """Malformed Base64 is rejected without inference."""

    async def verify():
        async with mcp_inference_session(
            tmp_path / "runtime",
            fallback_enabled=True,
        ) as session:
            await assert_primary_configuration(session)

            # Establish existing nonzero inference metrics.
            result = await predict_digit(session, digit=8)

            assert result["status"] == "accepted"
            assert result["fallback_used"] is True

            before = await get_metrics(session)

            assert before["total_attempts"] == 1
            assert before["fallback_used_count"] == 1

            await assert_tool_error(
                session,
                name="predict_digit",
                arguments={
                    "image_data": "!!!invalid-base64!!!",
                },
                expected_message=(
                    "image_data must be valid "
                    "base64-encoded image data."
                ),
            )

            after = await get_metrics(session)

            assert after == before

    asyncio.run(verify())