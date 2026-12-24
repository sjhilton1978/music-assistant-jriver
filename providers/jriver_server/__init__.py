"""JRiver Media Center Music Provider for Music Assistant."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .provider import SUPPORTED_FEATURES, JRiverMusicProvider

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.provider import ProviderManifest

    from music_assistant.mass import MusicAssistant
    from music_assistant.models import ProviderInstanceType

__all__ = ["SUPPORTED_FEATURES", "JRiverMusicProvider", "setup"]


async def setup(
    mass: MusicAssistant,
    manifest: ProviderManifest,
    config: ProviderConfig,
) -> ProviderInstanceType:
    """
    Initialize the JRiver Media Center music provider instance.

    :param mass: Music Assistant server instance.
    :param manifest: Provider manifest metadata.
    :param config: Provider configuration.
    """
    return JRiverMusicProvider(mass, manifest, config, SUPPORTED_FEATURES)
