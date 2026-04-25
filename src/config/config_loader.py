"""Configuration loading contracts."""

from __future__ import annotations

from src.config.config_models import AppConfig


class ConfigLoader:
    """Loads and validates application configuration from supported sources."""

    def load_from_env(self) -> AppConfig:
        """Build AppConfig from environment variables."""
        raise NotImplementedError

    def load_from_yaml(self, path: str) -> AppConfig:
        """Build AppConfig from YAML configuration file."""
        raise NotImplementedError
