"""Every variable the repo documents must actually reach the settings object.

``.env.example`` is the interface users copy from, so a variable that parses but is
silently dropped is a bug, not a documentation nit. This test loads the real file and
checks each ``QCOMMERCE_`` assignment against a freshly constructed :class:`Settings`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from qcommerce.config import Settings

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


def _documented_vars() -> list[tuple[str, str]]:
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    return re.findall(r"(?m)^(QCOMMERCE_[A-Z0-9_]+)=(.+)$", text)


def test_env_example_exists_and_declares_variables() -> None:
    assert ENV_EXAMPLE.exists(), ".env.example is the documented config interface"
    assert _documented_vars(), "no QCOMMERCE_* variables found in .env.example"


@pytest.mark.parametrize("name,value", _documented_vars(), ids=lambda v: str(v)[:34])
def test_documented_variable_resolves_to_a_settings_field(name: str, value: str) -> None:
    """A documented knob must name a real field, otherwise the value is discarded."""
    remainder = name[len("QCOMMERCE_") :]
    path = [part.lower() for part in remainder.split("__")]
    node = Settings.model_fields
    for i, part in enumerate(path):
        assert part in node, f"{name} does not resolve to a field ({'.'.join(path[: i + 1])} is unknown)"
        if i == len(path) - 1:
            break
        annotation = node[part].annotation
        node = getattr(annotation, "model_fields", {})


@pytest.mark.parametrize("name,value", _documented_vars(), ids=lambda v: f"{str(v)[:20]}-loads")
def test_documented_variable_does_not_break_settings_load(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    """Copy-the-template must not crash the service on startup."""
    for key in [k for k in os.environ if k.startswith("QCOMMERCE_")]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(name, value)
    Settings()


def test_quantiles_accept_the_comma_separated_documented_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pydantic-settings parses complex fields as JSON by default, which rejected the
    comma-separated list this repo documents and raised before validation ran."""
    monkeypatch.setenv("QCOMMERCE_QUANTILES", "0.5,0.9,0.95")
    assert Settings().quantiles == (0.5, 0.9, 0.95)


def test_cost_model_overrides_reach_the_nested_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings.cost is a nested model, so these need the __ delimiter to bind."""
    monkeypatch.setenv("QCOMMERCE_COST__UNIT_COST", "3.75")
    monkeypatch.setenv("QCOMMERCE_COST__LEAD_TIME_DAYS", "4")
    settings = Settings()
    assert settings.cost.unit_cost == pytest.approx(3.75)
    assert settings.cost.lead_time_days == 4
