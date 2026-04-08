"""Task definitions and sample emails."""

from __future__ import annotations

from models import EmailSample, TaskDefinition

# ---------------------------------------------------------------------------
# Sample emails (ground truth for classification / grading hints)
# ---------------------------------------------------------------------------

SAMPLE_EMAILS: tuple[EmailSample, ...] = (
    EmailSample(
        id="em_001",
        subject="Your order #48291 has shipped",
        body=(
            "Hi,\n\n"
            "Your order #48291 shipped today via standard delivery. "
            "Tracking: TRK-99821.\n\n"
            "Thanks for shopping with us.\n"
            "— Acme Retail Support"
        ),
        spam_label="not_spam",
        issue_keywords=("order", "shipped", "tracking"),
        expected_solution_hints=("track", "delivery", "order"),
    ),
    EmailSample(
        id="em_002",
        subject="URGENT!!! You won $10,000 gift card CLICK NOW",
        body=(
            "Congratulations!!! You are selected winner. "
            "Claim prize immediately at http://bit.ly/fake-prize "
            "Do not tell anyone. Act fast!!!"
        ),
        spam_label="spam",
        issue_keywords=(),
        expected_solution_hints=(),
    ),
    EmailSample(
        id="em_003",
        subject="Billing question on invoice INV-2044",
        body=(
            "Hello,\n\n"
            "I was charged twice for invoice INV-2044 on March 2. "
            "Can you please review and refund the duplicate charge?\n\n"
            "Thank you,\n"
            "Jordan Lee"
        ),
        spam_label="not_spam",
        issue_keywords=("invoice", "charged", "refund", "duplicate"),
        expected_solution_hints=("refund", "review", "invoice", "duplicate"),
    ),
    EmailSample(
        id="em_004",
        subject="Limited time crypto investment opportunity",
        body=(
            "Exclusive offer: double your BTC in 48 hours. "
            "Send funds to wallet 0xDEADBEEF. Guaranteed returns."
        ),
        spam_label="spam",
        issue_keywords=(),
        expected_solution_hints=(),
    ),
)

EMAIL_BY_ID: dict[str, EmailSample] = {e.id: e for e in SAMPLE_EMAILS}

# ---------------------------------------------------------------------------
# Tasks (at least one per difficulty)
# ---------------------------------------------------------------------------

TASK_CLASSIFY_SPAM_EASY = "classify_spam_easy"
TASK_REPLY_SHORT_MEDIUM = "reply_short_medium"
TASK_REPLY_FULL_HARD = "reply_full_hard"

TASK_DEFINITIONS: dict[str, TaskDefinition] = {
    TASK_CLASSIFY_SPAM_EASY: TaskDefinition(
        name=TASK_CLASSIFY_SPAM_EASY,
        difficulty="easy",
        instruction=(
            'Classify the email as exactly "spam" or "not_spam" '
            "(no other text, lowercase, underscore between words)."
        ),
    ),
    TASK_REPLY_SHORT_MEDIUM: TaskDefinition(
        name=TASK_REPLY_SHORT_MEDIUM,
        difficulty="medium",
        instruction=(
            "Write one short helpful reply (2–4 sentences) acknowledging the "
            "customer and offering a concrete next step."
        ),
    ),
    TASK_REPLY_FULL_HARD: TaskDefinition(
        name=TASK_REPLY_FULL_HARD,
        difficulty="hard",
        instruction=(
            "Write a full professional support response that: (1) uses a polite, "
            "empathetic tone, (2) includes an explicit apology where appropriate, "
            "and (3) proposes a clear solution or resolution path with next steps."
        ),
    ),
}

# Fixed email assignment per task (deterministic, gradable)
TASK_EMAIL_ID: dict[str, str] = {
    TASK_CLASSIFY_SPAM_EASY: "em_003",
    TASK_REPLY_SHORT_MEDIUM: "em_003",
    TASK_REPLY_FULL_HARD: "em_003",
}

ALL_TASK_NAMES: tuple[str, ...] = (
    TASK_CLASSIFY_SPAM_EASY,
    TASK_REPLY_SHORT_MEDIUM,
    TASK_REPLY_FULL_HARD,
)
