from __future__ import annotations

import json
from importlib.resources import files
from typing import Any


def _resource_text(*parts: str) -> str:
    return files("wayfinder").joinpath("resources", *parts).read_text(encoding="utf-8")


def load_global_rules() -> dict[str, Any]:
    return json.loads(_resource_text("global_rules.json"))


def load_technique_card(technique: str) -> dict[str, Any]:
    return json.loads(_resource_text("techniques", f"{technique}.json"))


def load_prompt(name: str) -> str:
    return _resource_text("prompts", name)
