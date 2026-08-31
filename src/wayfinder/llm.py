from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from .config import LlmConfig
from .models import SemanticValidationResponse, ValidationFailure
from .resources import load_prompt


class LlmError(RuntimeError):
    """Raised when the configured local inference server cannot provide usable JSON."""


_GUIDANCE_BUDGETS: dict[tuple[str, str], int] = {
    ("short", "low"): 165,
    ("short", "medium"): 120,
    ("short", "high"): 75,
    ("long", "low"): 330,
    ("long", "medium"): 240,
    ("long", "high"): 150,
}


def _timing_constraints(scenario: dict[str, Any]) -> dict[str, int | float]:
    duration = str(scenario["duration"])
    guidance_level = str(scenario["guidance_level"])
    maximum_total_pause_seconds = _GUIDANCE_BUDGETS[(duration, guidance_level)]
    target_seconds = 240 if duration == "short" else 480
    return {
        "target_seconds": target_seconds,
        "estimated_duration_min_seconds": target_seconds * 0.9,
        "estimated_duration_max_seconds": target_seconds * 1.1,
        "speech_rate_words_per_minute": 110,
        "maximum_total_pause_seconds": maximum_total_pause_seconds,
        "maximum_pause_seconds_per_segment": 60,
    }


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise LlmError(f"model did not return valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise LlmError("model returned JSON that is not an object")
    return parsed


class LocalVllmClient:
    def __init__(self, config: LlmConfig):
        self.config = config
        self.client = OpenAI(base_url=config.base_url, api_key=config.api_key)

    def _complete(self, messages: list[dict[str, str]], *, temperature: float | None = None) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.config.model_id,
                messages=messages,  # type: ignore[arg-type]
                temperature=self.config.temperature if temperature is None else temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": self.config.enable_thinking}},
            )
        except Exception as exc:  # openai transport and vLLM errors vary by version
            raise LlmError(f"local vLLM request failed: {exc}") from exc
        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise LlmError("local vLLM returned an empty response")
        return content

    def generate_raw(self, scenario: dict[str, Any], card: dict[str, Any], rules: dict[str, Any]) -> str:
        master = load_prompt("master.md")
        payload = json.dumps(
            {"scenario": scenario, "timing_constraints": _timing_constraints(scenario), "technique_card": card, "global_rules": rules},
            ensure_ascii=False,
            indent=2,
        )
        return self._complete([
            {"role": "system", "content": master},
            {"role": "user", "content": payload},
        ])

    def regenerate_raw(
        self,
        scenario: dict[str, Any],
        card: dict[str, Any],
        rules: dict[str, Any],
        previous_candidate: str,
        failures: list[ValidationFailure],
    ) -> str:
        retry = load_prompt("retry.md")
        retry = retry.replace(
            "{{validation_failures}}",
            json.dumps([failure.model_dump() for failure in failures], ensure_ascii=False, indent=2),
        ).replace("{{previous_candidate}}", previous_candidate)
        payload = json.dumps(
            {"scenario": scenario, "timing_constraints": _timing_constraints(scenario), "technique_card": card, "global_rules": rules},
            ensure_ascii=False,
            indent=2,
        )
        return self._complete([
            {"role": "system", "content": load_prompt("master.md")},
            {"role": "user", "content": payload},
            {"role": "user", "content": retry},
        ])

    def semantic_validate(self, candidate: dict[str, Any], card: dict[str, Any], rules: dict[str, Any]) -> list[ValidationFailure]:
        instructions = (
            "You are a strict meditation-script validator. Check the candidate only against the supplied "
            "technique card and global rules. Return JSON only with {\"passed\": boolean, \"failures\": "
            "[{\"code\": string, \"location\": string, \"message\": string}]}. Do not diagnose or add advice."
        )
        payload = json.dumps(
            {"technique_card": card, "global_rules": rules, "candidate": candidate},
            ensure_ascii=False,
            indent=2,
        )
        raw = self._complete(
            [{"role": "system", "content": instructions}, {"role": "user", "content": payload}],
            temperature=0.0,
        )
        try:
            response = SemanticValidationResponse.model_validate(parse_json_object(raw))
        except Exception as exc:
            raise LlmError(f"semantic validator returned invalid JSON: {exc}") from exc
        return [] if response.passed else response.failures
