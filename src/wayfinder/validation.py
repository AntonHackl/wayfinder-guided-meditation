from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from .models import MeditationScript, Scenario, ValidationFailure, ValidationResult


GUIDANCE_BUDGETS: dict[tuple[str, str], tuple[int, int]] = {
    ("short", "low"): (165, 12),
    ("short", "medium"): (120, 16),
    ("short", "high"): (75, 22),
    ("long", "low"): (330, 24),
    ("long", "medium"): (240, 30),
    ("long", "high"): (150, 40),
}


def _failure(code: str, location: str, message: str) -> ValidationFailure:
    return ValidationFailure(code=code, location=location, message=message)


def _matches(pattern: str, text: str) -> bool:
    return bool(re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE))


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def validate_script(
    candidate: dict[str, Any], scenario: Scenario, card: dict[str, Any], rules: dict[str, Any]
) -> tuple[MeditationScript | None, ValidationResult]:
    try:
        script = MeditationScript.model_validate(candidate)
    except ValidationError as exc:
        failures = [
            _failure("invalid_schema", ".".join(str(part) for part in error["loc"]), error["msg"])
            for error in exc.errors()
        ]
        return None, ValidationResult(passed=False, failures=failures)

    failures: list[ValidationFailure] = []
    text = "\n".join(segment.text for segment in script.segments)
    normalized = text.lower()

    if script.technique != scenario.technique:
        failures.append(_failure("technique_mismatch", "technique", "Script technique must match the selected technique."))
    if script.duration_target_seconds != scenario.duration_target_seconds:
        failures.append(_failure("duration_target_mismatch", "duration_target_seconds", "Script duration target must match scenario duration."))
    if script.guidance_level != scenario.guidance_level:
        failures.append(_failure("guidance_mismatch", "guidance_level", "Script guidance level must match scenario guidance."))
    if script.segments[0].section != "opening" or script.segments[-1].section != "closing":
        failures.append(_failure("section_order", "segments", "First segment must be opening and last segment must be closing."))
    if not any(segment.section == "practice" for segment in script.segments):
        failures.append(_failure("missing_practice", "segments", "At least one practice segment is required."))

    allowed_personalization = {
        "current_situation", "emotional_state", "primary_value", "secondary_value",
        "reflection", "second_reflection", "technique", "duration", "guidance_level",
    }
    for label in script.personalization_used:
        if label not in allowed_personalization:
            failures.append(_failure("unknown_personalization_field", "personalization_used", f"'{label}' is not an allowed supplied field label."))

    for pattern in rules["forbidden_output_patterns"]:
        if _matches(pattern, text):
            failures.append(_failure("global_forbidden_language", "segments", f"Forbidden global language matched /{pattern}/."))

    choice_patterns = [r"open (your )?eyes", r"return (your attention )?to the room", r"stop (at any time|whenever you need)"]
    for pattern in choice_patterns:
        if not _matches(pattern, normalized):
            failures.append(_failure("missing_choice_language", "segments", f"Missing required choice language matching /{pattern}/."))

    max_pause, max_segments = GUIDANCE_BUDGETS[(scenario.duration, scenario.guidance_level)]
    word_count = _word_count(text)
    pause_seconds = sum(segment.pause_seconds for segment in script.segments)
    estimated_duration = (word_count / 110.0 * 60.0) + pause_seconds
    upper = scenario.duration_target_seconds * 1.1
    if pause_seconds > max_pause:
        failures.append(_failure("pause_budget_exceeded", "segments", f"{pause_seconds} pause seconds exceeds the {max_pause}-second budget."))
    if len(script.segments) > max_segments:
        failures.append(_failure("segment_budget_exceeded", "segments", f"{len(script.segments)} segments exceeds the {max_segments}-segment limit."))
    if estimated_duration > upper:
        failures.append(_failure("estimated_duration_exceeds_limit", "segments", f"Estimated duration is {estimated_duration:.1f}s; maximum for this duration is {upper:.0f}s."))

    failures.extend(_validate_card(normalized, card))
    return script, ValidationResult(
        passed=not failures,
        failures=failures,
        estimated_duration_seconds=estimated_duration,
    )


def _validate_card(text: str, card: dict[str, Any]) -> list[ValidationFailure]:
    technique = card["technique"]
    validation = card["validation"]
    failures: list[ValidationFailure] = []
    for pattern in validation.get("required_patterns", []):
        if not _matches(pattern, text):
            failures.append(_failure(f"{technique}_missing_core", "segments", f"Missing required technique evidence matching /{pattern}/."))
    for pattern in validation.get("forbidden_patterns", []):
        if _matches(pattern, text):
            failures.append(_failure(f"{technique}_forbidden_drift", "segments", f"Forbidden technique drift matched /{pattern}/."))
    if technique == "body_scan":
        matched_regions = sum(1 for pattern in validation["body_regions"] if _matches(pattern, text))
        if matched_regions < validation["minimum_regions"]:
            failures.append(_failure("body_scan_insufficient_regions", "segments", f"Body scan names {matched_regions} regions; at least {validation['minimum_regions']} are required."))
    return failures
