"""Configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ComplianceThresholdConfig:
    """Config for embedding and judge thresholding."""

    immediate_flag: float
    judge_min: float
    ignore_min: float


@dataclass(slots=True)
class TimingConfig:
    """Config for quiet hours and follow-up spacing."""

    quiet_hours_start_ist: str
    quiet_hours_end_ist: str
    min_followup_gap_hours: int
    dormant_after_days: int


@dataclass(slots=True)
class AppConfig:
    """Top-level app configuration object."""

    environment: str
    compliance: ComplianceThresholdConfig
    timing: TimingConfig

