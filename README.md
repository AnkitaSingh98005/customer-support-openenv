# Customer Support Email OpenEnv Environment

A real-world OpenEnv-compliant environment where an AI agent processes customer support emails by performing classification and generating responses. The environment evaluates agent performance using deterministic reward functions (0.0–1.0).

---

## 📌 Overview

This environment simulates a customer support workflow:

- The agent receives an email (state)
- Takes an action (classification or reply)
- Receives a reward based on correctness and quality

---

## ⚙️ OpenEnv API

### `reset(task_name=None, seed=None)`

Initializes the environment and returns the starting state (customer email).

### `step(action: str)`

Executes the agent's action and returns:

- `observation`: updated state
- `reward`: score (0.0–1.0)
- `done`: whether task is complete

### `state()`

Returns the current environment state.

---

## 🧠 Action Space

- Text-based actions:
  - `"spam"` / `"not_spam"`
  - Short reply text
  - Full professional email response

---

## 👁️ Observation Space

- Text input representing:
  - Customer email content
  - Context of the task

---

## 🎯 Tasks

### 🟢 classify_spam_easy

Classify email as:

- `spam`
- `not_spam`

### 🟡 reply_short_medium

Generate a short helpful reply to the customer.

### 🔴 reply_full_hard

Generate a full professional response including:

- Proper tone
- Apology (if needed)
- Clear resolution

---

## 🏆 Reward System (0.0 – 1.0)

- **1.0** → Fully correct response
- **0.5** → Partially correct / incomplete
- **0.0** → Incorrect response

Rewards are computed using rule-based graders in `grader.py`.

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
python inference.py
```
