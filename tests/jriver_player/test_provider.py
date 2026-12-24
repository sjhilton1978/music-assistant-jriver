"""Standalone unit tests for JRiverPlayerProvider lifecycle, discovery, and link leadership."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from music_assistant_models.errors import LoginFailed, SetupFailedError

from music_assistant.constants import CONF_PASSWORD, CONF_USERNAME, CONF_VERIFY_SSL
from music_assistant.providers.jriver_player.client import (
    JRiverAuthError,
    JRiverConnectionError,
    JRiverServerInfo,
    JRiverZone,
)
from music_assistant.providers.jriver_player.constants import CONF_URL, ZONE_REFRESH_INTERVAL
from music_assistant.providers.jriver_player.provider import JRiverPlayerProvider


def _make_zone(zone_id: int, name: str, *, is_dlna: bool = False) -> JRiverZone:
    return JRiverZone(
        zone_id=zone_id,
        zone_index=zone_id,
        name=name,
        guid=f"{{11111111-1111-1111-1111-00000000000{zone_id}}}",
        is_dlna=is_dlna,
    )


def _make_provider(
    *,
    include_dlna: bool = False,
) -> tuple[JRiverPlayerProvider, MagicMock]:
    setup_data = {
        CONF_URL: "http://jriver.local:52199",
        CONF_USERNAME: "user",
        CONF_PASSWORD: "test-value",
        CONF_VERIFY_SSL: True,
    }
    mass = MagicMock()
    mass.http_session = MagicMock()
    mass.http_session_no_ssl = MagicMock()
    mass.config.get = MagicMock(return_value=setup_data)
    mass.config.decrypt_string = MagicMock(side_effect=lambda value: value)
    mass.config.get_raw_provider_config_value = MagicMock(return_value=None)
    mass.players.wants_protocol = MagicMock(return_value=True)
    mass.players.register = AsyncMock()
    mass.call_later = MagicMock()
    mass.cancel_timer = MagicMock()

    manifest = MagicMock(domain="jriver_player")
    config = MagicMock(instance_id="jriver_player--test")
    config.values = {}
    config.get_value.side_effect = lambda key, default=None: (
        include_dlna if key == "include_dlna_zones" else default
    )

    provider = JRiverPlayerProvider(mass, manifest, config, set())
    return provider, mass


def _mock_client(zones: list[JRiverZone]) -> MagicMock:
    client = MagicMock()
    client.alive = AsyncMock(
        return_value=JRiverServerInfo(
            runtime_guid="rt-1",
            friendly_name="Studio JRiver",
            program_name="JRiver Media Center",
            program_version="36.0.64",
            product_version="36",
            platform="Linux",
            library_version="24",
        )
    )
    client.authenticate = AsyncMock(return_value="tok")
    client.get_zones = AsyncMock(return_value=zones)
    client.list_audio_devices = AsyncMock(return_value=[])
    return client


async def test_init_discovery_skips_dlna_and_schedules_refresh() -> None:
    """Native zones register on load, DLNA zones skip by default, and unload cancels the timer."""
    zones = [_make_zone(0, "Studio"), _make_zone(1, "Chromecast", is_dlna=True)]
    provider, mass = _make_provider(include_dlna=False)
    client = _mock_client(zones)

    with patch(
        "music_assistant.providers.jriver_player.provider.JRiverClient", return_value=client
    ):
        await provider.handle_async_init()
        await provider.loaded_in_mass()

    assert mass.players.register.await_count == 1
    registered = mass.players.register.call_args.args[0]
    assert registered.zone_name == "Studio"
    mass.call_later.assert_called_once_with(
        ZONE_REFRESH_INTERVAL,
        provider._refresh_zones,
        task_id="jriver_player_zone_refresh_jriver_player--test",
    )

    await provider.unload()
    mass.cancel_timer.assert_called_once_with("jriver_player_zone_refresh_jriver_player--test")


async def test_init_error_translation() -> None:
    """Auth and connection errors translate into LoginFailed and SetupFailedError."""
    provider, _ = _make_provider()
    auth_client = _mock_client([])
    auth_client.authenticate = AsyncMock(side_effect=JRiverAuthError("401"))
    with (
        patch(
            "music_assistant.providers.jriver_player.provider.JRiverClient",
            return_value=auth_client,
        ),
        pytest.raises(LoginFailed),
    ):
        await provider.handle_async_init()

    offline_client = _mock_client([])
    offline_client.alive = AsyncMock(side_effect=JRiverConnectionError("refused"))
    with (
        patch(
            "music_assistant.providers.jriver_player.provider.JRiverClient",
            return_value=offline_client,
        ),
        pytest.raises(SetupFailedError),
    ):
        await provider.handle_async_init()
