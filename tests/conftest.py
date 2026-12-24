"""Pytest configuration wiring local community providers onto ``music_assistant.providers``."""

from __future__ import annotations

from pathlib import Path

import music_assistant.providers as ma_providers

PROVIDERS_DIR = Path(__file__).resolve().parents[1] / "providers"
if str(PROVIDERS_DIR) not in ma_providers.__path__:
    # Prepend so tests always exercise this repository's providers rather than any bundled copy.
    ma_providers.__path__.insert(0, str(PROVIDERS_DIR))
