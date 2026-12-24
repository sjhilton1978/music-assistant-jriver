"""Unit and HTTP mock tests for the JRiver MCWS async client."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import aiohttp
import pytest

from music_assistant.providers.jriver_player.client import (
    JRiverAuthError,
    JRiverClient,
    JRiverCommandError,
    JRiverConnectionError,
    normalize_server_url,
    parse_audio_devices,
    parse_mcws_xml,
    parse_playback_info,
    parse_server_info,
    parse_zones,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping

ALIVE_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<Response Status="OK">
<Item Name="RuntimeGUID">{01F79236-DD7C-EC42-BA3C-CB69A826BAED}</Item>
<Item Name="LibraryVersion">24</Item>
<Item Name="ProgramName">JRiver Media Center</Item>
<Item Name="ProgramVersion">36.0.64</Item>
<Item Name="FriendlyName">MediaServer</Item>
<Item Name="ProductVersion">36 Linux</Item>
<Item Name="Platform">Linux</Item>
</Response>
"""

ZONES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<Response Status="OK">
<Item Name="NumberZones">2</Item>
<Item Name="CurrentZoneID">0</Item>
<Item Name="CurrentZoneIndex">0</Item>
<Item Name="ZoneName0">Living Room</Item>
<Item Name="ZoneID0">0</Item>
<Item Name="ZoneGUID0">{3F43756E-6925-C148-926E-CB6F1EC66523}</Item>
<Item Name="ZoneDLNA0">0</Item>
<Item Name="ZoneName1">Bedroom DLNA</Item>
<Item Name="ZoneID1">10001</Item>
<Item Name="ZoneGUID1">{136f563c-bfb0-6a44-aa07-340567c541e8}</Item>
<Item Name="ZoneDLNA1">1</Item>
</Response>
"""

PLAYBACK_INFO_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<Response Status="OK">
<Item Name="ZoneID">0</Item>
<Item Name="ZoneName">Living Room</Item>
<Item Name="State">2</Item>
<Item Name="Status">Playing</Item>
<Item Name="FileKey">42</Item>
<Item Name="NextFileKey">43</Item>
<Item Name="PositionMS">12500</Item>
<Item Name="DurationMS">215000</Item>
<Item Name="PlayingNowPosition">0</Item>
<Item Name="PlayingNowTracks">2</Item>
<Item Name="PlayingNowChangeCounter">5</Item>
<Item Name="Volume">0.72</Item>
<Item Name="VolumeDisplay">Muted</Item>
<Item Name="Artist">Test Artist</Item>
<Item Name="Album">Test Album</Item>
<Item Name="Name">Test Track</Item>
<Item Name="ImageURL">MCWS/v1/File/GetImage?File=42</Item>
<Item Name="SampleRate">48000</Item>
<Item Name="Bitdepth">24</Item>
<Item Name="Bitrate">1411</Item>
<Item Name="Channels">2</Item>
<Item Name="LinkedZones">Living Room;Kitchen</Item>
<Item Name="Filename">http://192.168.1.10:8097/stream/track1.flac</Item>
</Response>
"""

DEVICES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<Response Status="OK">
<Item Name="NumberDevices">2</Item>
<Item Name="DeviceName0"/>
<Item Name="DevicePlugin0">Null Output</Item>
<Item Name="DeviceName1">USB DAC</Item>
<Item Name="DevicePlugin1">WASAPI</Item>
</Response>
"""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("192.168.1.50", "http://192.168.1.50:52199"),
        ("jriver.local:52200", "http://jriver.local:52200"),
        ("http://192.168.1.50:52199/", "http://192.168.1.50:52199"),
        ("https://media.example.com:443", "https://media.example.com:443"),
        ("https://media.example.com/MCWS/v1/", "https://media.example.com"),
        ("http://media.example.com:52199/MCWS", "http://media.example.com:52199"),
    ],
)
def test_normalize_server_url_valid(raw: str, expected: str) -> None:
    """Valid hostnames, host:port pairs, and full URLs normalize cleanly."""
    assert normalize_server_url(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "ftp://example.com", "http://"])
def test_normalize_server_url_invalid(raw: str) -> None:
    """Empty or invalid URLs raise ValueError."""
    with pytest.raises(ValueError, match="JRiver server"):
        normalize_server_url(raw)


def test_xml_parsers() -> None:
    """MCWS XML payloads parse into typed dataclasses."""
    server_info = parse_server_info(parse_mcws_xml(ALIVE_XML))
    assert server_info.program_name == "JRiver Media Center"
    assert server_info.program_version == "36.0.64"
    assert server_info.friendly_name == "MediaServer"

    zones = parse_zones(parse_mcws_xml(ZONES_XML))
    assert len(zones) == 2
    assert zones[0].zone_id == 0
    assert zones[0].name == "Living Room"
    assert zones[0].is_dlna is False
    assert zones[1].zone_id == 10001
    assert zones[1].is_dlna is True

    info = parse_playback_info(parse_mcws_xml(PLAYBACK_INFO_XML), fallback_zone_id=0)
    assert info.state == 2
    assert info.position_ms == 12500
    assert info.duration_ms == 215000
    assert info.volume == pytest.approx(0.72)
    assert info.is_muted is True
    assert info.filename == "http://192.168.1.10:8097/stream/track1.flac"
    assert info.linked_zones == ("Living Room", "Kitchen")

    devices = parse_audio_devices(parse_mcws_xml(DEVICES_XML))
    assert [d.display_name for d in devices] == ["Null Output", "USB DAC (WASAPI)"]


def test_parse_mcws_xml_errors() -> None:
    """Non-OK MCWS responses raise JRiverCommandError and invalid XML raises JRiverConnectionError."""
    with pytest.raises(JRiverCommandError, match="Unknown zone"):
        parse_mcws_xml(
            '<Response Status="Error"><Item Name="Information">Unknown zone</Item></Response>'
        )
    with pytest.raises(JRiverConnectionError):
        parse_mcws_xml("<Response><broken")


class _FakeResponse:
    """Minimal async HTTP response returned by the mock MCWS session."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body

    async def text(self) -> str:
        return self._body


def _make_mock_mcws_session() -> tuple[MagicMock, list[tuple[str, dict[str, str]]], list[int]]:
    """Build a mock aiohttp ClientSession simulating a JRiver MCWS v1 server."""
    calls: list[tuple[str, dict[str, str]]] = []
    token_counter = [0]

    def _dispatch(
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        **_kwargs: Any,
    ) -> _FakeResponse:
        endpoint = url.split("/MCWS/v1/", 1)[1]
        query = dict(params or {})
        auth_header = (headers or {}).get("Authorization")
        calls.append((endpoint, query))

        if endpoint == "Authenticate":
            if auth_header != aiohttp.encode_basic_auth("user", "pass"):
                return _FakeResponse(401, "Unauthorized")
            token_counter[0] += 1
            return _FakeResponse(
                200,
                f'<Response Status="OK"><Item Name="Token">tok-{token_counter[0]}</Item></Response>',
            )

        if endpoint == "Playback/Zones" and query.get("Token") == "tok-1":
            # Force one token expiration to verify automatic re-authentication.
            return _FakeResponse(401, "Token expired")

        if query.get("Token") not in ("tok-1", "tok-2", "static-access-key"):
            return _FakeResponse(401, "Unauthorized")

        static_responses = {
            "Alive": ALIVE_XML,
            "Playback/Zones": ZONES_XML,
            "Playback/Info": PLAYBACK_INFO_XML,
            "Configuration/Audio/ListDevices": DEVICES_XML,
            "Configuration/Audio/GetDevice": (
                '<Response Status="OK"><Item Name="DeviceIndex">1</Item></Response>'
            ),
        }
        if endpoint in static_responses:
            return _FakeResponse(200, static_responses[endpoint])
        if endpoint == "Playback/Mute":
            state = query.get("Set", "0")
            return _FakeResponse(
                200, f'<Response Status="OK"><Item Name="State">{state}</Item></Response>'
            )
        if endpoint == "Playback/Volume":
            level = query.get("Level", "0.5")
            return _FakeResponse(
                200, f'<Response Status="OK"><Item Name="Level">{level}</Item></Response>'
            )
        if endpoint == "Playback/Position":
            pos = query.get("Position", "0")
            return _FakeResponse(
                200, f'<Response Status="OK"><Item Name="Position">{pos}</Item></Response>'
            )
        if endpoint == "DSP/Loudness":
            val = query.get("Set", "1")
            return _FakeResponse(
                200, f'<Response Status="OK"><Item Name="Current">{val}</Item></Response>'
            )
        return _FakeResponse(200, '<Response Status="OK"/>')

    @asynccontextmanager
    async def _fake_get(
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[_FakeResponse]:
        yield _dispatch(url, params=params, headers=headers, **kwargs)

    session = MagicMock(spec=aiohttp.ClientSession)
    session.get.side_effect = _fake_get
    return session, calls, token_counter


async def test_client_auth_token_refresh_and_commands() -> None:
    """Client authenticates via Basic Auth, caches token, refreshes on 401, and invokes commands."""
    session, calls, token_counter = _make_mock_mcws_session()
    base_url = "http://jriver.local:52199"

    client = JRiverClient(base_url, session, username="user", password="pass")
    assert await client.authenticate() == "tok-1"

    zones = await client.get_zones()
    assert len(zones) == 2
    assert token_counter[0] == 2

    info = await client.get_playback_info(0)
    assert info.name == "Test Track"
    assert await client.set_mute(0, True) is True
    assert await client.set_volume(0, 0.5) == pytest.approx(0.5)
    assert await client.set_position(0, 15000) == 15000
    await client.clear_playlist(0)
    await client.play_by_filename(0, ["http://host/track.flac"], location="Next")
    await client.set_file_info(
        "http://host/track.flac",
        {"Name": "Song, Live", "Artist": "The Band", "Album": "Live Album"},
    )
    await client.edit_playlist_remove(0, 1)
    await client.link_zones(0, 10001)
    await client.unlink_zone(10001)
    await client.load_dsp_preset(0, "Headphones")
    assert await client.set_loudness(0, True) is True
    await client.set_adaptive_volume(0, 2)
    assert await client.get_audio_device(0) == 1
    await client.set_audio_device(0, 0)

    # Access Key / static Token auth works without username/password.
    key_client = JRiverClient(base_url, session, access_key="static-access-key")
    assert len(await key_client.get_zones()) == 2

    bad_client = JRiverClient(base_url, session, username="user", password="wrong")
    with pytest.raises(JRiverAuthError):
        await bad_client.authenticate()

    play_calls = [c for c in calls if c[0] == "Playback/PlayByFilename"]
    assert len(play_calls) == 1
    assert play_calls[0][1]["Filenames"] == "http://host/track.flac"
    assert play_calls[0][1]["Location"] == "Next"

    info_calls = [c for c in calls if c[0] == "File/SetInfo"]
    assert len(info_calls) == 1
    assert info_calls[0][1]["FileType"] == "Filename"
    assert info_calls[0][1]["Field"] == "Name,Artist,Album"
    assert info_calls[0][1]["Value"] == '"Song, Live",The Band,Live Album'
    assert info_calls[0][1]["List"] == "CSV"
    assert info_calls[0][1]["Dirty"] == "0"
