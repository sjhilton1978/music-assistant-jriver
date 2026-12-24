"""Manifest, icon, and Community Catalog compatibility tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from music_assistant.controllers.community_catalog.installer import content_hash
from music_assistant.controllers.community_catalog.loader import _provider_folders
from music_assistant.helpers.provider_manifest import read_manifest_file

REPO_ROOT = Path(__file__).resolve().parents[1]
PROVIDERS_DIR = REPO_ROOT / "providers"
EXPECTED_DOMAINS = ("jriver_player", "jriver_server")


def test_community_catalog_discovers_both_providers() -> None:
    """Music Assistant's Community Catalog folder scanner discovers both JRiver providers."""
    discovered = sorted(folder.name for folder in _provider_folders(REPO_ROOT))
    assert discovered == list(EXPECTED_DOMAINS)


@pytest.mark.parametrize("domain", EXPECTED_DOMAINS)
async def test_manifest_icons_and_content_hash(domain: str) -> None:
    """Each provider manifest parses cleanly, stays within icon budgets, and hashes cleanly."""
    folder = PROVIDERS_DIR / domain
    manifest_path = folder / "manifest.json"
    manifest, _ = await read_manifest_file(str(manifest_path))

    assert manifest.domain == domain
    assert manifest.codeowners
    assert all(owner.startswith("@") for owner in manifest.codeowners)
    assert manifest.support_url is not None
    assert manifest.support_url.startswith("https://")
    assert manifest.builtin is False

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "tier" not in raw

    for icon_name in ("icon.svg", "icon_monochrome.svg"):
        icon_path = folder / icon_name
        assert icon_path.is_file()
        assert icon_path.stat().st_size <= 5 * 1024

    digest = content_hash(folder)
    assert len(digest) == 64
