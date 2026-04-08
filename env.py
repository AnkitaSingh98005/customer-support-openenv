"""Customer Support Email Environment — OpenEnv-style API."""

from __future__ import annotations

import random
from typing import Optional

from grader import compute_reward
from models import EmailSample, EnvState, Observation, StepResult
from tasks import (
    ALL_TASK_NAMES,
    EMAIL_BY_ID,
    TASK_DEFINITIONS,
    TASK_EMAIL_ID,
)


class CustomerSupportEmailEnv:
    """
    Minimal OpenEnv-compliant environment:
    - reset()
    - step(action)
    - state()
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)
        self._state: Optional[EnvState] = None
        self._email: Optional[EmailSample] = None
        self._pending_task: Optional[str] = None

    def _build_observation(self) -> Observation:
        assert self._state is not None
        meta = TASK_DEFINITIONS[self._state.task_name]
        return Observation(
            task=self._state.task_name,
            difficulty=meta.difficulty,
            instructions=meta.instruction,
            email_subject=self._state.email_subject,
            email_body=self._state.email_body,
        )

    def reset(
        self,
        *,
        task_name: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> EnvState:
        """Start an episode. Returns full initial `EnvState` (includes observation fields)."""
        if seed is not None:
            self._rng.seed(seed)

        name = task_name or self._rng.choice(list(ALL_TASK_NAMES))
        if name not in TASK_DEFINITIONS:
            raise ValueError(f"Unknown task: {name}")

        eid = TASK_EMAIL_ID[name]
        email = EMAIL_BY_ID[eid]

        self._email = email
        self._pending_task = name
        self._state = EnvState(
            task_name=name,
            difficulty=TASK_DEFINITIONS[name].difficulty,
            email_id=email.id,
            email_subject=email.subject,
            email_body=email.body,
            step_count=0,
            last_action=None,
            last_reward=None,
            done=False,
            total_reward=0.0,
        )
        return self._state.model_copy(deep=True)

    def state(self) -> EnvState:
        """Current environment state."""
        if self._state is None:
            raise RuntimeError("Call reset() before state().")
        return self._state.model_copy(deep=True)

    def step(self, action: str) -> StepResult:
        """
        Submit agent action (raw string). Single-step episodes: `done` is True after this call.
        Returns observation (unchanged content), reward in [0,1], and done.
        """
        if self._state is None or self._email is None or self._pending_task is None:
            raise RuntimeError("Call reset() before step().")
        if self._state.done:
            raise RuntimeError("Episode already finished; call reset().")

        task = self._pending_task
        reward = float(compute_reward(task, action, self._email))
        reward = max(0.0, min(1.0, reward))

        self._state.step_count += 1
        self._state.last_action = action
        self._state.last_reward = reward
        self._state.total_reward += reward
        self._state.done = True

        obs = self._build_observation()
        return StepResult(
            observation=obs,
            reward=reward,
            done=True,
            info={"task": task, "email_id": self._email.id},
        )
