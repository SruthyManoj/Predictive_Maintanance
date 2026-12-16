"""Unit tests for backend/genai.py (mocked Gemini client, no live network calls)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
GOLDEN_PATH = ROOT_DIR / "prompts" / "golden_prompts.json"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import genai as genai_mod  # noqa: E402


def _golden_cases() -> list[dict[str, Any]]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_build_prompt_matches_golden_cases() -> None:
    for case in _golden_cases():
        actual = genai_mod.build_prompt(case["readings"], case["prediction"], case["shap"])
        assert actual == case["prompt"], f"Prompt mismatch for golden case {case['case']!r}"


def test_valid_ai_response_returns_ai_source(monkeypatch: pytest.MonkeyPatch) -> None:
    case = _golden_cases()[2]  # failure_high_confidence
    valid_json = json.dumps(
        {
            "summary": "Power Failure is predicted at 91% probability with 88% confidence.",
            "likely_cause": "Mechanical power is 9969 W at 68.0 Nm torque and 1400 rpm, outside the 3,500 W to 9,000 W band.",
            "troubleshooting_steps": [
                "Isolate or slow the machine and follow the site safety procedure.",
                "Stop the machine safely and check for jams.",
                "Inspect the drive, belt and motor.",
            ],
            "preventive_actions": [
                "Inspect drives and motors on a schedule.",
                "Monitor load and set torque limits.",
            ],
        }
    )

    monkeypatch.setattr(genai_mod, "_call_gemini", lambda prompt, api_key: f"```json\n{valid_json}\n```")
    res = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=True, api_key="fake-key"
    )

    assert res["source"] == "ai"
    assert res["case"] == "failure_high_confidence"
    assert res["problem"] is None
    assert res["verification_note"] == genai_mod.VERIFICATION_NOTE


def test_broken_json_twice_falls_back_to_template(monkeypatch: pytest.MonkeyPatch) -> None:
    case = _golden_cases()[0]
    calls = 0

    def _broken(prompt: str, api_key: str) -> str:
        nonlocal calls
        calls += 1
        return "{not valid json"

    monkeypatch.setattr(genai_mod, "_call_gemini", _broken)
    monkeypatch.setattr(genai_mod.time, "sleep", lambda _: None)

    res = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=True, api_key="fake-key"
    )
    assert calls == 2
    assert res["source"] == "template"
    assert res["problem"]


def test_wrong_step_count_falls_back_to_template(monkeypatch: pytest.MonkeyPatch) -> None:
    case = _golden_cases()[0]
    bad_steps = json.dumps(
        {
            "summary": "Machine looks healthy at 2% failure probability.",
            "likely_cause": "No fault is indicated at 299.0 K air temperature.",
            "troubleshooting_steps": ["Only one step"],
            "preventive_actions": ["Replace tools on schedule.", "Keep cooling clean."],
        }
    )

    monkeypatch.setattr(genai_mod, "_call_gemini", lambda prompt, api_key: bad_steps)
    monkeypatch.setattr(genai_mod.time, "sleep", lambda _: None)

    res = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=True, api_key="fake-key"
    )
    assert res["source"] == "template"
    assert "troubleshooting_steps" in (res["problem"] or "")


def test_invented_number_fails_grounding_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    case = _golden_cases()[1]  # borderline
    invented = json.dumps(
        {
            "summary": "Failure probability is 51%, close to the 55% threshold; inspect within 24 hours.",
            "likely_cause": "Temperature difference is 10.0 K and mechanical power is 9969 W.",
            "troubleshooting_steps": [
                "Isolate or slow the machine and follow the site safety procedure.",
                "Continue normal monitoring.",
                "Check cooling system and tool condition.",
            ],
            "preventive_actions": [
                "Replace tools on schedule.",
                "Keep the cooling system clean.",
            ],
        }
    )

    monkeypatch.setattr(genai_mod, "_call_gemini", lambda prompt, api_key: invented)
    monkeypatch.setattr(genai_mod.time, "sleep", lambda _: None)

    res = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=True, api_key="fake-key"
    )
    assert res["source"] == "template"
    assert "24" in (res["problem"] or "")


def test_no_key_and_use_ai_false_never_call_api(monkeypatch: pytest.MonkeyPatch) -> None:
    case = _golden_cases()[0]

    def _boom(prompt: str, api_key: str) -> str:
        raise AssertionError("API should not be called")

    monkeypatch.setattr(genai_mod, "_call_gemini", _boom)

    res_no_key = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=True, api_key=None
    )
    assert res_no_key["source"] == "template"

    res_off = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=False, api_key="fake-key"
    )
    assert res_off["source"] == "template"


def test_all_template_cases_pass_validation_and_grounding() -> None:
    for case in _golden_cases():
        res = genai_mod.generate_explanation(
            case["readings"], case["prediction"], case["shap"], use_ai=False, api_key=None
        )
        assert res["source"] == "template"
        assert res["case"] == case["case"]
        assert res["verification_note"] == genai_mod.VERIFICATION_NOTE

        validated = genai_mod._parse_and_validate(
            json.dumps(
                {
                    "summary": res["summary"],
                    "likely_cause": res["likely_cause"],
                    "troubleshooting_steps": res["troubleshooting_steps"],
                    "preventive_actions": res["preventive_actions"],
                }
            )
        )
        genai_mod._check_grounding(validated, case["readings"], case["prediction"], case["shap"])


class _FakeHttpError(Exception):
    def __init__(self, code: int, message: str = "") -> None:
        super().__init__(message or f"HTTP {code}")
        self.code = code
        self.message = message


def _valid_ai_json() -> str:
    return json.dumps(
        {
            "summary": "Power Failure is predicted at 91% probability with 88% confidence.",
            "likely_cause": "Mechanical power is 9969 W at 68.0 Nm torque and 1400 rpm, outside the 3,500 W to 9,000 W band.",
            "troubleshooting_steps": [
                "Isolate or slow the machine and follow the site safety procedure.",
                "Stop the machine safely and check for jams.",
                "Inspect the drive, belt and motor.",
            ],
            "preventive_actions": [
                "Inspect drives and motors on a schedule.",
                "Monitor load and set torque limits.",
            ],
        }
    )


def test_failover_first_key_429_uses_second_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    genai_mod._KEY_COOLDOWNS.clear()
    case = _golden_cases()[2]
    called_keys: list[str] = []

    def _fake_call(prompt: str, api_key: str) -> str:
        called_keys.append(api_key)
        if api_key == "key-one-secret":
            raise _FakeHttpError(429, "Quota exceeded for key-one-secret")
        return _valid_ai_json()

    monkeypatch.setattr(genai_mod, "_call_gemini", _fake_call)
    caplog.set_level("WARNING")

    res = genai_mod.generate_explanation(
        case["readings"],
        case["prediction"],
        case["shap"],
        use_ai=True,
        api_key="key-one-secret, key-two-secret",
    )

    assert res["source"] == "ai"
    assert called_keys == ["key-one-secret", "key-two-secret"]
    assert "key 1 of 2 failed" in caplog.text
    assert "key-one-secret" not in caplog.text
    assert "key-two-secret" not in caplog.text


def test_failed_key_is_skipped_during_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    genai_mod._KEY_COOLDOWNS.clear()
    case = _golden_cases()[2]
    called_keys: list[str] = []

    def _fake_call(prompt: str, api_key: str) -> str:
        called_keys.append(api_key)
        if api_key == "bad-key-1":
            raise _FakeHttpError(401, "API key not valid")
        return _valid_ai_json()

    monkeypatch.setattr(genai_mod, "_call_gemini", _fake_call)

    res1 = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=True, api_key="bad-key-1\ngood-key-2"
    )
    res2 = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=True, api_key="bad-key-1\ngood-key-2"
    )

    assert res1["source"] == "ai"
    assert res2["source"] == "ai"
    assert called_keys == ["bad-key-1", "good-key-2", "good-key-2"]


def test_wrong_model_name_404_does_not_fail_over(monkeypatch: pytest.MonkeyPatch) -> None:
    genai_mod._KEY_COOLDOWNS.clear()
    case = _golden_cases()[2]
    called_keys: list[str] = []

    def _fake_call(prompt: str, api_key: str) -> str:
        called_keys.append(api_key)
        raise _FakeHttpError(404, "models/gemini-bad is not found")

    monkeypatch.setattr(genai_mod, "_call_gemini", _fake_call)

    res = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=True, api_key="k1,k2,k3"
    )

    assert res["source"] == "template"
    assert called_keys == ["k1"]


def test_all_keys_failing_falls_back_to_template_and_redacts_keys(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    genai_mod._KEY_COOLDOWNS.clear()
    case = _golden_cases()[2]

    def _fake_call(prompt: str, api_key: str) -> str:
        raise _FakeHttpError(503, f"Service unavailable using {api_key}")

    monkeypatch.setattr(genai_mod, "_call_gemini", _fake_call)
    caplog.set_level("WARNING")

    res = genai_mod.generate_explanation(
        case["readings"],
        case["prediction"],
        case["shap"],
        use_ai=True,
        api_key="AIzaSySecretOne12345, AIzaSySecretTwo67890",
    )

    assert res["source"] == "template"
    assert res["problem"]
    assert "AIzaSySecretOne12345" not in res["problem"]
    assert "AIzaSySecretTwo67890" not in res["problem"]
    assert "AIzaSySecretOne12345" not in caplog.text
    assert "AIzaSySecretTwo67890" not in caplog.text


def test_single_key_still_works_and_all_cooldown_picks_soonest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    genai_mod._KEY_COOLDOWNS.clear()
    case = _golden_cases()[2]
    called_keys: list[str] = []

    def _fake_call(prompt: str, api_key: str) -> str:
        called_keys.append(api_key)
        return _valid_ai_json()

    monkeypatch.setattr(genai_mod, "_call_gemini", _fake_call)

    res_single = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=True, api_key="solo-key"
    )
    assert res_single["source"] == "ai"
    assert called_keys == ["solo-key"]

    now = genai_mod.time.monotonic()
    genai_mod._KEY_COOLDOWNS["k1"] = now + 5000.0
    genai_mod._KEY_COOLDOWNS["k2"] = now + 10.0
    called_keys.clear()

    res_soonest = genai_mod.generate_explanation(
        case["readings"], case["prediction"], case["shap"], use_ai=True, api_key="k1,k2"
    )
    assert res_soonest["source"] == "ai"
    assert called_keys == ["k2"]


def test_health_reports_api_key_count(monkeypatch: pytest.MonkeyPatch) -> None:
    import app as app_mod

    monkeypatch.setattr(app_mod.app.state, "models", None, raising=False)
    monkeypatch.setattr(app_mod.app.state, "model_error", None, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k1, k2\nk3 , ")
    monkeypatch.delenv("GENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_BACKUP_API_KEY", raising=False)
    data = app_mod.health()
    assert data["api_key_found"] is True
    assert data["api_keys_found"] == 3

    monkeypatch.setenv("GENAI_API_KEY", "k4")
    monkeypatch.setenv("GEMINI_BACKUP_API_KEY", "k2, k5")
    data_combined = app_mod.health()
    assert data_combined["api_keys_found"] == 5
