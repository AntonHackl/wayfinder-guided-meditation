from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class LlmConfig:
    model_id: str
    revision: str
    base_url: str
    api_key: str
    dtype: str
    max_model_len: int
    gpu_memory_utilization: float
    max_num_seqs: int
    tensor_parallel_size: int
    temperature: float
    top_p: float
    max_tokens: int
    enable_thinking: bool


@dataclass(frozen=True)
class GenerationConfig:
    max_regenerations: int


@dataclass(frozen=True)
class PathsConfig:
    hf_cache_dir: str


@dataclass(frozen=True)
class TtsConfig:
    voice: str
    language_code: str
    speed: float
    pause_scale: float
    music_volume: float
    music_tail_seconds: float


@dataclass(frozen=True)
class AppConfig:
    llm: LlmConfig
    generation: GenerationConfig
    paths: PathsConfig
    tts: TtsConfig


def load_config(path: Path) -> AppConfig:
    config_path = path.resolve()
    with config_path.open("rb") as config_file:
        raw = tomllib.load(config_file)
    configured_cache_dir = os.environ.get("WAYFINDER_HF_CACHE_DIR", raw["paths"]["hf_cache_dir"])
    cache_path = Path(configured_cache_dir).expanduser()
    if not cache_path.is_absolute():
        cache_path = config_path.parent / cache_path
    raw["paths"]["hf_cache_dir"] = str(cache_path.resolve())
    return AppConfig(
        llm=LlmConfig(**raw["llm"]),
        generation=GenerationConfig(**raw["generation"]),
        paths=PathsConfig(**raw["paths"]),
        tts=TtsConfig(**raw["tts"]),
    )
