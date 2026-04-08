"""Typed models for the Customer Support Email Environment."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field


class EmailSample(BaseModel):
    """A sample customer email with optional grading hints."""

    id: str
    subject: str
    body: str
    spam_label: Literal["spam", "not_spam"]
    issue_keywords: tuple[str, ...] = ()
    expected_solution_hints: tuple[str, ...] = ()


class TaskDefinition(BaseModel):
    """Metadata for a graded task."""

    name: str
    difficulty: Literal["easy", "medium", "hard"]
    instruction: str


class EnvState(BaseModel):
    """Full environment state after reset/step."""

    task_name: str
    difficulty: Literal["easy", "medium", "hard"]
    email_id: str
    email_subject: str
    email_body: str
    step_count: int = 0
    last_action: Optional[str] = None
    last_reward: Optional[float] = None
    done: bool = False
    total_reward: float = 0.0


class Observation(BaseModel):
    """What the agent observes (no hidden labels)."""

    task: str
    difficulty: str
    instructions: str
    email_subject: str
    email_body: str


class StepResult(BaseModel):
    """Result of one environment step."""

    observation: Observation
    reward: float = Field(ge=0.0, le=1.0)
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)
