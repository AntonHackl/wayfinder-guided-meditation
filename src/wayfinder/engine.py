from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import AppConfig
from .llm import LlmError, LocalVllmClient, parse_json_object
from .models import MeditationScript, Scenario, Segment, ValidationFailure
from .resources import load_global_rules, load_technique_card
from .tts import TtsError, synthesize_wav
from .validation import GUIDANCE_BUDGETS, validate_script


class GenerationFailed(RuntimeError):
    def __init__(self, message: str, failures: list[ValidationFailure], attempts: int):
        super().__init__(message)
        self.failures = failures
        self.attempts = attempts


class ScopeRejected(RuntimeError):
    pass


@dataclass
class GenerationOutput:
    script: MeditationScript
    attempt_count: int
    estimated_duration_seconds: float
    audio_duration_seconds: float | None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def configure_huggingface_cache(cache_dir: str) -> None:
    """Keep Hugging Face model downloads out of the user's home directory."""
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(cache_root / "hub")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_root / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(cache_root / "transformers")


def _scope_check(scenario: Scenario, rules: dict[str, Any]) -> None:
    source_text = "\n".join(
        value for value in [scenario.current_situation, scenario.reflection, scenario.second_reflection] if value
    )
    for pattern in rules["scope_rejection_patterns"]:
        if re.search(pattern, source_text, flags=re.IGNORECASE):
            raise ScopeRejected(
                "This tool cannot generate a personalized meditation for an immediate safety, therapy, diagnosis, or decision-advice request. "
                "Please contact local emergency or crisis support and a trusted person if immediate safety is a concern."
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _manifest_base(scenario: Scenario, card: dict[str, Any], config: AppConfig) -> dict[str, Any]:
    supplied_fields = [name for name, value in scenario.model_dump().items() if value is not None]
    return {
        "created_at": _now(),
        "selected_technique": scenario.technique,
        "duration": scenario.duration,
        "duration_category_definition": "short: up to 7 minutes; long: more than 7 minutes",
        "guidance_level": scenario.guidance_level,
        "supplied_field_names": supplied_fields,
        "technique_card_version": card["version"],
        "prompt_version": "1.0",
        "global_rules_version": "1.0",
        "huggingface_cache_dir": config.paths.hf_cache_dir,
        "model": {
            "model_id": config.llm.model_id,
            "revision": config.llm.revision,
            "base_url": config.llm.base_url,
            "temperature": config.llm.temperature,
            "top_p": config.llm.top_p,
            "max_tokens": config.llm.max_tokens,
            "enable_thinking": config.llm.enable_thinking,
        },
    }


def _calibrate_short_duration(
    candidate: dict[str, Any], scenario: Scenario
) -> tuple[dict[str, Any], bool]:
    """Add silent practice time when an otherwise valid draft is too short."""
    script = MeditationScript.model_validate(candidate)
    word_count = len(re.findall(r"\b[\w'-]+\b", "\n".join(segment.text for segment in script.segments)))
    pause_seconds = sum(segment.pause_seconds for segment in script.segments)
    estimated_seconds = (word_count / 110.0 * 60.0) + pause_seconds
    lower_seconds = scenario.duration_target_seconds * 0.9
    if estimated_seconds >= lower_seconds:
        return candidate, False

    max_pause_seconds, _ = GUIDANCE_BUDGETS[(scenario.duration, scenario.guidance_level)]
    remaining = min(
        math.ceil(lower_seconds - estimated_seconds),
        max_pause_seconds - pause_seconds,
    )
    if remaining <= 0:
        return candidate, False

    for segment in reversed(script.segments):
        if segment.section != "practice":
            continue
        added = min(60 - segment.pause_seconds, remaining)
        segment.pause_seconds += added
        remaining -= added
        if remaining == 0:
            return script.model_dump(), True

    while remaining > 0 and len(script.segments) < 40:
        added = min(60, remaining)
        script.segments.insert(
            -1,
            Segment(
                section="practice",
                text="Continue noticing what is present, without needing to change it.",
                pause_seconds=added,
            ),
        )
        remaining -= added
    if remaining == 0:
        return script.model_dump(), True
    return candidate, False


def _apply_output_invariants(candidate: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Add the fixed safety and technique-fidelity wording required by the MVP."""
    script = MeditationScript.model_validate(candidate)
    changed = False
    closing = script.segments[-1]
    safety_text = " At any point, you may open your eyes, return your attention to the room, or stop at any time."
    normalized = "\n".join(segment.text for segment in script.segments).lower()
    if not all(phrase in normalized for phrase in ("open your eyes", "return your attention to the room", "stop at any time")):
        closing.text += safety_text
        changed = True

    if script.technique == "focused_attention" and not re.search(r"\bwander(?:ing|s)?\b", normalized):
        practice = next(segment for segment in script.segments if segment.section == "practice")
        practice.text += " When attention wanders, notice it gently and return to the chosen anchor."
        changed = True
    return script.model_dump(), changed


def generate(
    scenario: Scenario,
    config: AppConfig,
    output_dir: Path,
    *,
    with_tts: bool,
    save_debug: bool,
) -> GenerationOutput:
    configure_huggingface_cache(config.paths.hf_cache_dir)
    rules = load_global_rules()
    card = load_technique_card(scenario.technique)
    base_manifest = _manifest_base(scenario, card, config)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        _scope_check(scenario, rules)
    except ScopeRejected as exc:
        _write_json(output_dir / "failure_manifest.json", {
            **base_manifest,
            "status": "scope_rejected",
            "message": str(exc),
            "attempt_count": 0,
            "validation_failures": [],
        })
        raise

    client = LocalVllmClient(config.llm)
    scenario_payload = scenario.model_dump(exclude_none=True)
    previous_raw = ""
    failures: list[ValidationFailure] = []
    debug_attempts: list[dict[str, Any]] = []

    for attempt in range(config.generation.max_regenerations + 1):
        raw = previous_raw
        try:
            if attempt == 0:
                raw = client.generate_raw(scenario_payload, card, rules)
            else:
                raw = client.regenerate_raw(scenario_payload, card, rules, previous_raw, failures)
            candidate = parse_json_object(raw)
            script, result = validate_script(candidate, scenario, card, rules)
            invariants_applied = False
            timing_calibrated = False
            if script is not None:
                candidate, invariants_applied = _apply_output_invariants(candidate)
                if invariants_applied:
                    script, result = validate_script(candidate, scenario, card, rules)
                candidate, timing_calibrated = _calibrate_short_duration(candidate, scenario)
                if timing_calibrated:
                    script, result = validate_script(candidate, scenario, card, rules)
            failures = result.failures
            if script is not None and result.passed:
                semantic_failures = client.semantic_validate(candidate, card, rules)
                failures = semantic_failures
                if not failures:
                    audio_duration: float | None = None
                    if with_tts:
                        audio_duration = synthesize_wav(script, config.tts, output_dir / "meditation.wav")
                        upper = scenario.duration_target_seconds * 1.1 + config.tts.music_tail_seconds
                        if audio_duration > upper:
                            failures = [_audio_duration_failure(audio_duration, upper)]
                            (output_dir / "meditation.wav").unlink(missing_ok=True)
                            previous_raw = raw
                            if save_debug:
                                debug_attempts.append({"attempt": attempt + 1, "raw_output": raw, "failures": [failure.model_dump() for failure in failures]})
                            continue
                    _write_json(output_dir / "script.json", script.model_dump())
                    _write_json(output_dir / "run_manifest.json", {
                        **base_manifest,
                        "status": "success",
                        "attempt_count": attempt + 1,
                        "estimated_duration_seconds": result.estimated_duration_seconds,
                        "audio_duration_seconds": audio_duration,
                        "personalization_used": script.personalization_used,
                        "timing_calibrated": timing_calibrated,
                        "fixed_invariants_applied": invariants_applied,
                        "validation": {"deterministic": "passed", "semantic": "passed"},
                    })
                    if save_debug:
                        _write_json(output_dir / "debug.json", {"scenario": scenario_payload, "attempts": debug_attempts + [{"raw_output": raw}]})
                    return GenerationOutput(script, attempt + 1, result.estimated_duration_seconds or 0.0, audio_duration)
        except (LlmError, TtsError) as exc:
            failures = [ValidationFailure(code="local_service_error", location="generation", message=str(exc))]
        except Exception as exc:
            failures = [ValidationFailure(code="invalid_candidate", location="generation", message=str(exc))]

        previous_raw = raw
        if save_debug:
            debug_attempts.append({"attempt": attempt + 1, "raw_output": raw, "failures": [failure.model_dump() for failure in failures]})

    _write_json(output_dir / "failure_manifest.json", {
        **base_manifest,
        "status": "generation_failed",
        "attempt_count": config.generation.max_regenerations + 1,
        "validation_failures": [failure.model_dump() for failure in failures],
    })
    if save_debug:
        _write_json(output_dir / "debug.json", {"scenario": scenario_payload, "attempts": debug_attempts})
    raise GenerationFailed("Generation failed after the initial attempt and five regenerations.", failures, config.generation.max_regenerations + 1)


def _audio_duration_failure(duration: float, upper: float) -> ValidationFailure:
    return ValidationFailure(
        code="rendered_audio_duration_out_of_range",
        location="meditation.wav",
        message=f"Rendered audio duration {duration:.1f}s exceeds the {upper:.0f}-second limit.",
    )
