"""Stage 1 tests: verify project folder structure, templates, and configuration."""

from __future__ import annotations

import pytest

from backend.config import PROJECT_ROOT, load_settings


def test_required_directories_exist() -> None:
    """Every modular package directory from Stage 1 must exist."""
    expected_dirs = [
        "dataset",
        "dataset/synthetic",
        "dataset/experimental",
        "models",
        "training",
        "backend",
        "frontend",
        "integration",
        "integration/esp32_drainage_node",
        "firebase",
        "tests",
    ]
    for relative_dir in expected_dirs:
        assert (PROJECT_ROOT / relative_dir).is_dir(), f"Missing directory: {relative_dir}"


def test_root_project_files_exist() -> None:
    """Core root configuration and documentation files must exist."""
    for filename in [".gitignore", "requirements.txt", ".env.example", "README.md"]:
        assert (PROJECT_ROOT / filename).is_file(), f"Missing root file: {filename}"

    gitignore_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore_text
    assert "serviceAccountKey.json" in gitignore_text


def test_default_settings_load_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings should load safe defaults even when optional env vars are unset."""
    monkeypatch.delenv("SYSTEM_MODE", raising=False)
    monkeypatch.delenv("DATA_SOURCE_MODE", raising=False)
    monkeypatch.delenv("CRITICAL_WATER_LEVEL_CM", raising=False)

    cfg = load_settings(env_file=PROJECT_ROOT / ".env.nonexistent")
    assert cfg.system_mode == "DEMONSTRATION"
    assert cfg.is_demonstration_mode is True
    assert cfg.data_source_mode == "synthetic"
    assert cfg.critical_water_level_cm == 80.0
    assert cfg.warning_water_level_cm == 60.0
    assert cfg.flood_horizon_minutes == 15
    assert cfg.blockage_levels == (0, 25, 50, 75, 100)
    assert cfg.active_dataset_path == cfg.synthetic_dataset_path


def test_env_overrides_are_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables should override default configuration values."""
    monkeypatch.setenv("SYSTEM_MODE", "HARDWARE")
    monkeypatch.setenv("DATA_SOURCE_MODE", "experimental")
    monkeypatch.setenv("CRITICAL_WATER_LEVEL_CM", "95.0")
    monkeypatch.setenv("WARNING_WATER_LEVEL_CM", "70.0")
    monkeypatch.setenv("BLOCKAGE_LEVELS", "0,50,100")

    cfg = load_settings(env_file=PROJECT_ROOT / ".env.nonexistent")
    assert cfg.system_mode == "HARDWARE"
    assert cfg.is_demonstration_mode is False
    assert cfg.data_source_mode == "experimental"
    assert cfg.critical_water_level_cm == 95.0
    assert cfg.blockage_levels == (0, 50, 100)
    assert cfg.active_dataset_path == cfg.experimental_dataset_path


def test_invalid_configuration_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid modes or thresholds must fail fast with ValueError."""
    monkeypatch.setenv("SYSTEM_MODE", "INVALID_MODE")
    with pytest.raises(ValueError, match="SYSTEM_MODE"):
        load_settings(env_file=PROJECT_ROOT / ".env.nonexistent")

    monkeypatch.setenv("SYSTEM_MODE", "DEMONSTRATION")
    monkeypatch.setenv("WARNING_WATER_LEVEL_CM", "90.0")
    monkeypatch.setenv("CRITICAL_WATER_LEVEL_CM", "80.0")
    with pytest.raises(ValueError, match="WARNING_WATER_LEVEL_CM"):
        load_settings(env_file=PROJECT_ROOT / ".env.nonexistent")
