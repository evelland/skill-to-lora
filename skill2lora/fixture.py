"""Deterministic, explicitly synthetic demo data with verifiable labels.

This fixture is *not* a general SKILL.md -> examples generator. It is a
known-answer testbed to verify training/evaluation wiring without paid APIs.
"""
from __future__ import annotations
import hashlib
import json
import random
from pathlib import Path

# Each scenario is (key, queue, priority, needs_human, subject fragments).
SCENARIOS = [
    ("phishing", "security", "urgent", True, ["phishing email asking for my password", "fake sign-in page from an unknown sender", "suspicious credential request"]),
    ("compromise", "security", "urgent", True, ["unrecognized sign-in to our account", "our account may have been compromised", "password leaked to a stranger"]),
    ("prod-down", "support", "urgent", True, ["production site is down for customers", "live API has an outage", "failed live deployment broke production"]),
    ("live-failure", "support", "urgent", True, ["checkout fails on the live site", "production requests return errors", "our release broke the live dashboard"]),
    ("staging", "support", "routine", False, ["staging site has a visual bug", "test environment shows a warning", "dev build fails in my sandbox"]),
    ("normal-support", "support", "routine", False, ["how to export a report", "help configuring an optional feature", "where the settings are documented"]),
    ("invoice", "billing", "routine", False, ["copy of last month's invoice", "receipt for my subscription", "where to see our billing history"]),
    ("pricing", "billing", "routine", False, ["pricing tiers for another seat", "change my subscription next month", "explanation of a regular line item"]),
    ("duplicate-charge", "billing", "urgent", True, ["charged twice for the same month", "duplicate transaction on our card", "two charges for one subscription"]),
    ("fraud-charge", "billing", "urgent", True, ["card was charged without authorization", "fraudulent payment on the statement", "unknown subscription charge that appears fraudulent"]),
    ("scheduling", "general", "routine", False, ["schedule a call next week", "best time for a demo", "availability for a brief meeting"]),
    ("follow-up", "general", "routine", False, ["following up on the conversation", "thanks for yesterday's help", "general question about the team"]),
]
PREFIXES = [
    "Hi team, could you look into",
    "Hello! I'm writing about",
    "Please route this request concerning",
    "We need assistance with",
    "Customer inquiry:",
    "Can you handle the following matter:",
]
SUFFIXES = [
    "Please advise.", "Thank you.", "Let me know who should take this.",
    "I'd appreciate the right next step.", "Who should own this?", "Could someone follow up?"
]


def as_jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def make(seed=42, n_train_each=20, n_test_each=6):
    if min(n_train_each, n_test_each) < 1:
        raise ValueError("train/test count must be positive")
    rng = random.Random(seed)
    train, test = [], []
    prompts = set()
    for key, queue, priority, human, fragments in SCENARIOS:
        # Per-scenario distinct examples and fresh wording, no prompt overlap.
        for i in range(n_train_each + n_test_each):
            prompt = (f"{rng.choice(PREFIXES)} {rng.choice(fragments)}. "
                      f"{rng.choice(SUFFIXES)} Reference {rng.getrandbits(40):010x}.")
            if prompt in prompts:
                raise ValueError("Duplicate generated prompt")
            prompts.add(prompt)
            expected = {"queue": queue, "priority": priority, "needs_human": human}
            row = {"id": f"{key}-{i:03d}", "family": key, "prompt": prompt,
                   "response": json.dumps(expected, separators=(",", ":"), sort_keys=True)}
            (train if i < n_train_each else test).append(row)
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def write(out, seed=42, n_train_each=20, n_test_each=6):
    out = Path(out)
    if any((out / name).exists() for name in ("train.jsonl", "test.jsonl", "manifest.json")):
        raise FileExistsError(f"Refusing to overwrite demo dataset in {out}")
    train, test = make(seed, n_train_each, n_test_each)
    out.mkdir(parents=True, exist_ok=True)
    raw_train, raw_test = as_jsonl(train), as_jsonl(test)
    (out / "train.jsonl").write_text(raw_train, encoding="utf8")
    (out / "test.jsonl").write_text(raw_test, encoding="utf8")
    manifest = {
        "source": "synthetic_known_answer_fixture", "seed": seed,
        "train_count": len(train), "test_count": len(test),
        "train_sha256": hashlib.sha256(raw_train.encode()).hexdigest(),
        "test_sha256": hashlib.sha256(raw_test.encode()).hexdigest(),
        "families": sorted(set(r["family"] for r in train)),
        "warning": "Template-generated labels test pipeline and narrow behavior, not real agent skill transfer."
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    return manifest
