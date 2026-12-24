"""Unit tests for the JRiver MCWS library client."""

from __future__ import annotations

import json
from typing import Any, Self
from unittest.mock import MagicMock

import aiohttp
import pytest

from music_assistant.providers.jriver_server.client import (
    JRiverAuthError,
    JRiverCommandError,
    JRiverConnectionError,
    JRiverLibraryClient,
    JRiverNotFoundError,
    normalize_server_url,
    parse_browse_children_xml,
    parse_mcws_xml,
    parse_playlists_xml,
)


class _FakeResponse:
    """Minimal async context manager emulating ``aiohttp.ClientResponse``."""

    def __init__(
        self,
        *,
        status: int = 200,
        text: str = "",
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self._text = text
        self._body = body if body is not None else text.encode("utf-8")
        self.headers = headers or {}

    async def text(self) -> str:
        return self._text

    async def read(self) -> bytes:
        return self._body

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


def _mock_session(
    responses: list[_FakeResponse | Exception],
) -> tuple[MagicMock, list[dict[str, Any]]]:
    """Create a mock ``aiohttp.ClientSession`` recording all GET calls."""
    calls: list[dict[str, Any]] = []
    queue = list(responses)

    def _fake_get(url: str, **kwargs: Any) -> _FakeResponse:
        calls.append({"url": url, **kwargs})
        nxt = queue.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    session = MagicMock(spec=aiohttp.ClientSession)
    session.get.side_effect = _fake_get
    return session, calls


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("192.168.1.50", "http://192.168.1.50:52199"),
        ("jriver.local:8080", "http://jriver.local:8080"),
        ("https://jriver.example.com:443/", "https://jriver.example.com:443"),
        ("http://10.0.0.5:52199/MCWS/v1", "http://10.0.0.5:52199"),
        ("http://10.0.0.5:52199/MCWS/", "http://10.0.0.5:52199"),
        ("::1", "http://[::1]:52199"),
    ],
)
def test_normalize_server_url_valid(raw: str, expected: str) -> None:
    """Valid hostnames, IPs, and URLs normalize to clean base URLs."""
    assert normalize_server_url(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "ftp://jriver.local", "http://"])
def test_normalize_server_url_invalid(raw: str) -> None:
    """Empty or unsupported-scheme addresses raise ValueError."""
    with pytest.raises(ValueError, match="JRiver server"):
        normalize_server_url(raw)


def test_parse_mcws_xml_ok_and_errors() -> None:
    """MCWS XML parser extracts key-value items and rejects Failure or malformed XML."""
    ok_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Response Status="OK">'
        '<Item Name="Master">42</Item>'
        '<Item Name="Sync">10</Item>'
        "</Response>"
    )
    assert parse_mcws_xml(ok_xml) == {"Master": "42", "Sync": "10"}

    fail_xml = '<Response Status="Failure"><Item Name="Information">Bad key</Item></Response>'
    with pytest.raises(JRiverCommandError, match="Bad key"):
        parse_mcws_xml(fail_xml)

    with pytest.raises(JRiverConnectionError):
        parse_mcws_xml("<not-closed")


def test_parse_playlists_and_browse_xml() -> None:
    """Playlist and browse XML parsers extract structured records cleanly."""
    playlists_xml = (
        '<Response Status="OK">'
        "<Item>"
        '<Field Name="ID">101</Field>'
        '<Field Name="Name">Favorites</Field>'
        '<Field Name="Path">Favorites</Field>'
        '<Field Name="Type">Playlist</Field>'
        '<Field Name="MediaTypes">Audio,Video</Field>'
        "</Item>"
        "</Response>"
    )
    playlists = parse_playlists_xml(playlists_xml)
    assert len(playlists) == 1
    assert playlists[0].playlist_id == "101"
    assert playlists[0].media_types == ("Audio", "Video")

    browse_xml = (
        '<Response Status="OK"><Item Name="Audio" Type="2" SchemeID="10">1</Item></Response>'
    )
    nodes = parse_browse_children_xml(browse_xml)
    assert len(nodes) == 1
    assert nodes[0].node_id == "1"
    assert nodes[0].name == "Audio"


async def test_client_authenticate_and_token_refresh_on_401() -> None:
    """Client authenticates with Basic Auth, caches Token, and refreshes once on HTTP 401."""
    auth_ok_1 = _FakeResponse(
        text=(
            '<Response Status="OK">'
            '<Item Name="Token">tok-initial</Item>'
            '<Item Name="ReadOnly">0</Item>'
            "</Response>"
        )
    )
    expired_401 = _FakeResponse(status=401)
    auth_ok_2 = _FakeResponse(
        text=(
            '<Response Status="OK">'
            '<Item Name="Token">tok-refreshed</Item>'
            '<Item Name="ReadOnly">0</Item>'
            "</Response>"
        )
    )
    rev_ok = _FakeResponse(
        text=(
            '<Response Status="OK">'
            '<Item Name="Master">55</Item>'
            '<Item Name="Sync">12</Item>'
            '<Item Name="LibraryStartup">999</Item>'
            "</Response>"
        )
    )
    session, calls = _mock_session([auth_ok_1, expired_401, auth_ok_2, rev_ok])
    client = JRiverLibraryClient(
        session,
        "http://jriver.local:52199",
        username="user",
        password="pw",
    )

    token, read_only = await client.authenticate()
    assert token == "tok-initial"
    assert read_only is False

    rev = await client.get_library_revision()
    assert rev.key == "999:55"
    assert calls[1]["params"] == {"Token": "tok-initial"}
    assert calls[3]["params"] == {"Token": "tok-refreshed"}
    assert "Token=tok-refreshed" in client.build_stream_url("1234")
    assert "Playback=0" in client.build_stream_url("1234")


async def test_client_auth_failure_raises_auth_error() -> None:
    """HTTP 401 from Authenticate raises JRiverAuthError."""
    session, _ = _mock_session([_FakeResponse(status=401)])
    client = JRiverLibraryClient(
        session, "http://jriver.local:52199", username="user", password="bad"
    )
    with pytest.raises(JRiverAuthError):
        await client.authenticate()


async def test_client_search_and_file_info() -> None:
    """JSON search and single-file lookup handle lists, empty results, and XML failures."""
    payload = json.dumps([{"Key": 42, "Name": "Song", "Media Type": "Audio"}])
    session, calls = _mock_session(
        [
            _FakeResponse(text=payload),
            _FakeResponse(text=payload),
            _FakeResponse(text="[]"),
            _FakeResponse(text='<Response Status="Failure"/>'),
        ]
    )
    client = JRiverLibraryClient(session, "http://jriver.local:52199")

    items = await client.search_files("[Media Type]=[Audio]", limit=10)
    assert len(items) == 1
    assert calls[0]["params"]["Limit"] == "10"

    info = await client.get_file_info("42")
    assert info["Name"] == "Song"

    with pytest.raises(JRiverNotFoundError):
        await client.get_file_info("999")

    with pytest.raises(JRiverNotFoundError):
        await client.get_file_info("998")


async def test_client_playlist_mutations_and_image_fetch() -> None:
    """Playlist write endpoints, mark_played, and get_image build expected MCWS calls."""
    ok = _FakeResponse(text='<Response Status="OK"/>')
    created = _FakeResponse(
        text='<Response Status="OK"><Item Name="PlaylistID">555</Item></Response>'
    )
    img_ok = _FakeResponse(body=b"\xff\xd8\xff\xe0", headers={"Content-Type": "image/jpeg"})
    img_miss = _FakeResponse(status=404)
    img_xml = _FakeResponse(
        text='<Response Status="Failure"/>', headers={"Content-Type": "text/xml"}
    )
    session, calls = _mock_session([created, ok, ok, ok, ok, img_ok, img_miss, img_xml])
    client = JRiverLibraryClient(session, "http://jriver.local:52199", access_key="key123")

    assert await client.create_playlist("Road Trip") == "555"
    await client.add_playlist_files("555", ["1", "2"])
    await client.remove_playlist_files("555", ["1"])
    await client.move_playlist_file("555", "2", 0)
    await client.mark_played("2")
    assert await client.get_image("2") == b"\xff\xd8\xff\xe0"
    assert await client.get_image("3") is None
    assert await client.get_image("4") is None

    assert calls[0]["url"].endswith("/MCWS/v1/Playlists/Add")
    assert calls[1]["params"]["Keys"] == "1,2"
    assert calls[2]["params"]["Keys"] == "1"
    assert calls[3]["params"]["NewIndex"] == "0"
    assert calls[4]["url"].endswith("/MCWS/v1/File/Played")


async def test_client_timeout_raises_connection_error() -> None:
    """Network timeouts translate to JRiverConnectionError."""
    session, _ = _mock_session([TimeoutError()])
    client = JRiverLibraryClient(session, "http://jriver.local:52199")
    with pytest.raises(JRiverConnectionError, match="Timed out"):
        await client.alive()
