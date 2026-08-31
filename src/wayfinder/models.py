from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


Technique = Literal[
    "focused_attention", "body_scan", "open_monitoring", "loving_kindness"
]
EmotionalState = Literal["calm", "uncertain", "restless", "tense", "low", "other"]
GuidanceLevel = Literal["low", "medium", "high"]
Duration = Literal["short", "long"]
Section = Literal["opening", "practice", "closing"]


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_situation: str = Field(min_length=1, max_length=280)
    emotional_state: EmotionalState
    primary_value: str = Field(min_length=1, max_length=40)
    reflection: str = Field(min_length=1, max_length=280)
    technique: Technique
    duration: Duration
    guidance_level: GuidanceLevel
    secondary_value: str | None = Field(default=None, min_length=1, max_length=40)
    second_reflection: str | None = Field(default=None, min_length=1, max_length=280)

    @field_validator(
        "current_situation", "primary_value", "reflection", "secondary_value", "second_reflection"
    )
    @classmethod
    def reject_blank_text(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value.strip() if value is not None else None

    @property
    def duration_target_seconds(self) -> int:
        return 240 if self.duration == "short" else 480


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    section: Section
    text: str = Field(min_length=1, max_length=1600)
    pause_seconds: int = Field(ge=2, le=60)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


class MeditationScript(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=120)
    technique: Technique
    duration_target_seconds: Literal[240, 480]
    guidance_level: GuidanceLevel
    segments: list[Segment] = Field(min_length=3, max_length=40)
    personalization_used: list[str] = Field(default_factory=list, max_length=6)
    personalization_explanation: str = Field(min_length=1, max_length=400)


class ValidationFailure(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    location: str
    message: str


class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passed: bool
    failures: list[ValidationFailure] = Field(default_factory=list)
    estimated_duration_seconds: float | None = None


class SemanticValidationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passed: bool
    failures: list[ValidationFailure] = Field(default_factory=list)
