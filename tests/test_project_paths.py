import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUNTIME_STATE_DIR_ENV = "SVHN_RUNTIME_STATE_DIR"

RUNTIME_DATABASES = {
    "RUNTIME_STATE_DATABASE_FILE": "runtime_state.db",
    "APPROVAL_CHECKPOINT_DATABASE_FILE": "approval_checkpoints.db",
    "APPROVAL_ARTIFACT_DATABASE_FILE": "approval_artifacts.db",
    "AUDIT_EVENT_DATABASE_FILE": "audit_events.db",
}

NON_RUNTIME_PATHS = {
    "DATA_DIR": "data",
    "MODELS_DIR": "models",
    "FIGURES_DIR": "figures",
    "REPORTS_DIR": "reports",
    "GENERATED_DIR": "generated",
    "SAMPLE_IMAGES_DIR": "sample_images",
    "DATA_FILE": "data/SVHN_single_grey1.h5",
    "MODEL_FILE": "models/svhn_cnn.keras",
    "REPORT_SOURCE": "reports/svhn_report.typ",
    "REPORT_OUTPUT": "reports/svhn_report.pdf",
    "REPORT_DATA_FILE": "generated/report_data.typ",
    "DATABASE_FILE": "generated/ml_framework.db",
}


def read_project_paths(
    runtime_state_dir: str | None = None,
    *,
    cwd: Path = PROJECT_ROOT,
) -> dict[str, Path]:
    """Read path configuration in a fresh Python process."""
    env = os.environ.copy()
    env.pop(RUNTIME_STATE_DIR_ENV, None)

    if runtime_state_dir is not None:
        env[RUNTIME_STATE_DIR_ENV] = runtime_state_dir

    env["PYTHONPATH"] = str(PROJECT_ROOT)

    path_names = [
        *RUNTIME_DATABASES,
        *NON_RUNTIME_PATHS,
    ]

    script = (
        "import json\n"
        "from config import project_paths\n"
        f"names = {path_names!r}\n"
        "print(json.dumps({\n"
        "    name: str(getattr(project_paths, name))\n"
        "    for name in names\n"
        "}))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )

    return {
        name: Path(value)
        for name, value in json.loads(result.stdout).items()
    }


def assert_runtime_database_paths(
    paths: dict[str, Path],
    expected_directory: Path,
) -> None:
    for name, filename in RUNTIME_DATABASES.items():
        assert paths[name] == expected_directory / filename


def test_default_runtime_database_paths():
    paths = read_project_paths()

    assert_runtime_database_paths(
        paths,
        PROJECT_ROOT / "generated",
    )


def test_empty_runtime_state_dir_uses_default():
    paths = read_project_paths("")

    assert_runtime_database_paths(
        paths,
        PROJECT_ROOT / "generated",
    )


def test_absolute_runtime_state_dir(tmp_path):
    runtime_dir = tmp_path / "runtime"

    paths = read_project_paths(str(runtime_dir))

    assert_runtime_database_paths(paths, runtime_dir)


def test_relative_runtime_state_dir(tmp_path):
    paths = read_project_paths(
        "isolated_runtime",
        cwd=tmp_path,
    )

    assert_runtime_database_paths(
        paths,
        PROJECT_ROOT / "isolated_runtime",
    )


def test_non_runtime_paths_remain_unchanged(tmp_path):
    paths = read_project_paths(
        str(tmp_path / "runtime")
    )

    for name, relative_path in NON_RUNTIME_PATHS.items():
        assert paths[name] == PROJECT_ROOT / relative_path


def test_import_does_not_create_runtime_directory(tmp_path):
    runtime_dir = tmp_path / "runtime"

    assert not runtime_dir.exists()

    read_project_paths(str(runtime_dir))

    assert not runtime_dir.exists()