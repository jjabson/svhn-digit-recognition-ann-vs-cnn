import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config.inference_config import InferenceConfig
from config.inference_config_store import InferenceConfigStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_server_params(
    runtime_dir: Path,
) -> StdioServerParameters:
    """Configure an MCP subprocess with isolated runtime storage."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=PROJECT_ROOT,
        env={
            "SVHN_RUNTIME_STATE_DIR": str(runtime_dir),
            "SVHN_FALLBACK_ENABLED": "false",
            "SVHN_FALLBACK_MODEL_NAME": "",
            "SVHN_FALLBACK_MODEL_PATH": "",
            "SVHN_FALLBACK_CONFIDENCE_THRESHOLD": "0.98",
        },
    )


async def call_tool(
    session: ClientSession,
    name: str,
) -> dict:
    """Read structured or JSON text MCP tool responses."""
    result = await session.call_tool(
        name,
        arguments={},
    )

    assert not result.is_error, (
        f"{name} returned an error: {result.content}"
    )

    if result.structured_content is not None:
        return result.structured_content

    assert len(result.content) == 1, (
        f"{name} returned unexpected content: "
        f"{result.content}"
    )

    content = result.content[0]

    assert content.type == "text", (
        f"{name} returned unsupported content: {content}"
    )

    payload = json.loads(content.text)

    assert isinstance(payload, dict), (
        f"{name} did not return a JSON object: {payload}"
    )

    return payload


async def read_server_state(
    runtime_dir: Path,
) -> dict:
    """Start an isolated MCP server and inspect its state."""
    server_params = create_server_params(runtime_dir)

    async with stdio_client(server_params) as streams:
        read_stream, write_stream = streams

        async with ClientSession(
            read_stream,
            write_stream,
        ) as session:
            await session.initialize()

            return {
                "config": await call_tool(
                    session,
                    "get_inference_config",
                ),
                "runtime": await call_tool(
                    session,
                    "get_runtime_debug",
                ),
                "metrics": await call_tool(
                    session,
                    "get_inference_metrics",
                ),
            }


def test_mcp_uses_isolated_runtime_directory(tmp_path):
    runtime_dir = tmp_path / "runtime"

    assert not runtime_dir.exists()

    state = asyncio.run(
        read_server_state(runtime_dir)
    )

    assert state["config"]["model_name"] == "cnn"
    assert state["config"]["confidence_threshold"] == 0.90

    assert state["runtime"]["confidence_threshold"] == 0.90

    assert state["metrics"]["total_attempts"] == 0
    assert state["metrics"]["fallback_used_count"] == 0

    assert (runtime_dir / "runtime_state.db").is_file()


def test_mcp_runtime_instances_are_independent(tmp_path):
    runtime_a = tmp_path / "runtime_a"
    runtime_b = tmp_path / "runtime_b"

    state_a = asyncio.run(
        read_server_state(runtime_a)
    )

    state_b = asyncio.run(
        read_server_state(runtime_b)
    )

    assert (
        state_a["runtime"]["runtime_instance_id"]
        != state_b["runtime"]["runtime_instance_id"]
    )

    assert (runtime_a / "runtime_state.db").is_file()
    assert (runtime_b / "runtime_state.db").is_file()

    assert state_a["metrics"]["total_attempts"] == 0
    assert state_b["metrics"]["total_attempts"] == 0


def test_mcp_reads_only_its_own_persisted_config(tmp_path):
    runtime_a = tmp_path / "runtime_a"
    runtime_b = tmp_path / "runtime_b"

    store_a = InferenceConfigStore(
        database_file=runtime_a / "runtime_state.db",
    )

    store_a.save(
        InferenceConfig(
            model_name="cnn",
            confidence_threshold=0.95,
        )
    )

    state_a = asyncio.run(
        read_server_state(runtime_a)
    )

    state_b = asyncio.run(
        read_server_state(runtime_b)
    )

    assert state_a["config"]["confidence_threshold"] == 0.95
    assert state_b["config"]["confidence_threshold"] == 0.90

    assert state_a["runtime"]["confidence_threshold"] == 0.95
    assert state_b["runtime"]["confidence_threshold"] == 0.90

    persisted_config = store_a.load()

    assert persisted_config is not None
    assert persisted_config.confidence_threshold == 0.95