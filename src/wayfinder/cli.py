from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from pydantic import ValidationError

from .config import load_config
from .engine import GenerationFailed, ScopeRejected, generate
from .models import Scenario
from .resources import load_global_rules, load_technique_card
from .validation import validate_script


def _read_json(path: Path) -> dict:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON from {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"JSON in {path} must be an object.")
    return parsed


def _scenario_from_script(script: dict) -> Scenario:
    return Scenario(
        current_situation="Validation-only placeholder.",
        emotional_state="other",
        primary_value="placeholder",
        reflection="Validation-only placeholder.",
        technique=script.get("technique"),
        duration="short" if int(script.get("duration_target_seconds", 0)) <= 420 else "long",
        guidance_level=script.get("guidance_level"),
    )


def _generate(args: argparse.Namespace) -> int:
    scenario = Scenario.model_validate(_read_json(args.input))
    config = load_config(args.config)
    result = generate(scenario, config, args.output_dir, with_tts=args.tts, save_debug=args.save_debug)
    print(json.dumps({
        "status": "success",
        "output_dir": str(args.output_dir),
        "attempt_count": result.attempt_count,
        "estimated_duration_seconds": round(result.estimated_duration_seconds, 1),
        "audio_duration_seconds": round(result.audio_duration_seconds, 1) if result.audio_duration_seconds else None,
    }, indent=2))
    return 0


def _validate(args: argparse.Namespace) -> int:
    candidate = _read_json(args.script)
    scenario = _scenario_from_script(candidate)
    card = load_technique_card(scenario.technique)
    script, result = validate_script(candidate, scenario, card, load_global_rules())
    print(json.dumps(result.model_dump(), indent=2))
    return 0 if script is not None and result.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local WAYFINDER meditation MVP")
    commands = parser.add_subparsers(dest="command", required=True)

    generate_parser = commands.add_parser("generate", help="Generate and validate one meditation scenario")
    generate_parser.add_argument("--input", type=Path, required=True, help="Authored scenario JSON")
    generate_parser.add_argument("--output-dir", type=Path, required=True, help="Directory for generated artifacts")
    generate_parser.add_argument("--config", type=Path, default=Path("config.toml"), help="TOML configuration path")
    generate_parser.add_argument("--tts", action="store_true", help="Generate meditation.wav with local Kokoro")
    generate_parser.add_argument("--save-debug", action="store_true", help="Write raw scenario and model output; may contain sensitive text")
    generate_parser.set_defaults(handler=_generate)

    validate_parser = commands.add_parser("validate", help="Run deterministic validation on an existing script JSON")
    validate_parser.add_argument("--script", type=Path, required=True, help="Generated script JSON")
    validate_parser.set_defaults(handler=_validate)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code = args.handler(args)
    except ValidationError as exc:
        print(f"Scenario validation failed:\n{exc}", file=sys.stderr)
        code = 2
    except ScopeRejected as exc:
        print(f"Scope/safety check rejected the scenario: {exc}", file=sys.stderr)
        code = 2
    except GenerationFailed as exc:
        print(f"Generation failed after {exc.attempts} attempts: {exc}", file=sys.stderr)
        for failure in exc.failures:
            print(f"- {failure.code}: {failure.message}", file=sys.stderr)
        code = 1
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        code = 2
    raise SystemExit(code)


if __name__ == "__main__":
    main()
