"""Test-wide fixtures and env setup.

Loads OPENAI_API_KEY from .api_keys.json (project runtime pattern) so tests
that instantiate CAMEL ChatAgent-backed strategies (e.g. JointFLCoupled,
JointFLCoupledPlusPlus) can construct without each test needing to mock.
If the key is missing entirely, fall back to a non-empty placeholder so
constructor validation passes; any test that actually calls out to the
network should be mocked or skipped separately.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _load_api_keys() -> None:
    if os.environ.get("OPENAI_API_KEY"):
        return
    candidate = Path(__file__).resolve().parent.parent / ".api_keys.json"
    if candidate.exists():
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("OPENAI_API_KEY"):
                os.environ["OPENAI_API_KEY"] = data["OPENAI_API_KEY"]
                return
        except (json.JSONDecodeError, OSError):
            pass
    # Placeholder: satisfies CAMEL's "non-empty" check without being a real key.
    os.environ.setdefault("OPENAI_API_KEY", "test-placeholder-not-a-real-key")


_load_api_keys()
