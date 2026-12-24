"""Tests for JRiverMusicProvider behavior, caching, streaming, playlists, and browsing."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from music_assistant_models.config_entries import ConfigEntry, ProviderConfig
from music_assistant_models.enums import (
    ConfigEntryType,
    ContentType,
    MediaType,
    ProviderFeature,
    ProviderType,
    StreamType,
)
from music_assistant_models.errors import (
    InvalidDataError,
    LoginFailed,
    MediaNotFoundError,
    ProviderPermissionDenied,
    ProviderUnavailableError,
)
from music_assistant_models.media_items import BrowseFolder
from music_assistant_models.provider import ProviderManifest

from music_assistant.constants import CONF_PASSWORD, CONF_USERNAME, CONF_VERIFY_SSL
from music_assistant.providers.jriver_server import SUPPORTED_FEATURES, JRiverMusicProvider
from music_assistant.providers.jriver_server.client import (
    JRiverAuthError,
    JRiverBrowseNode,
    JRiverConnectionError,
    JRiverLibraryRevision,
    JRiverNotFoundError,
    JRiverPlaylistInfo,
    JRiverServerInfo,
)
from music_assistant.providers.jriver_server.constants import (
    CONF_INCLUDE_RECENT_PLAYING_NOW,
    CONF_INCLUDE_SMARTLISTS,
    CONF_REPORT_PLAYS,
    CONF_URL,
    DOMAIN,
)
from music_assistant.providers.jriver_server.parsers import make_album_id, make_artist_id

SAMPLE_TRACKS: list[dict[str, Any]] = [
    {
        "Key": 1001,
        "Name": "Track Two",
        "Artist": "Alpine",
        "Album": "A is for Alpine",
        "Album Artist": "Alpine",
        "Track #": 2,
        "Disc #": 1,
        "Genre": "Indie",
        "Date (readable)": "2012",
        "Duration": 200.4,
        "Bitrate": 1000,
        "Sample Rate": 44100,
        "Bit Depth": 16,
        "Channels": 2,
        "File Type": "flac",
        "Compression": "FLAC",
        "File Size": 25_000_000,
        "Image File": "INTERNAL",
        "Rating": 5,
        "Number Plays": 12,
        "Volume Level (R128)": -11.5,
        "Media Type": "Audio",
    },
    {
        "Key": 1002,
        "Name": "Track One",
        "Artist": "Alpine",
        "Album": "A is for Alpine",
        "Album Artist": "Alpine",
        "Track #": 1,
        "Disc #": 1,
        "Genre": "Indie",
        "Date (readable)": "2012",
        "Duration": 180.0,
        "Bitrate": 980,
        "Sample Rate": 44100,
        "Bit Depth": 16,
        "Channels": 2,
        "File Type": "flac",
        "Compression": "FLAC",
        "File Size": 22_000_000,
        "Image File": "",
        "Rating": 3,
        "Number Plays": 2,
        "Media Type": "Audio",
    },
    {
        "Key": 2001,
        "Name": "White Teeth Teens",
        "Artist": "Lorde",
        "Album": "Pure Heroine",
        "Album Artist": "Lorde",
        "Track #": 9,
        "Disc #": 1,
        "Genre": "Alternative",
        "Date (readable)": "2014",
        "Duration": 216.0,
        "Bitrate": 1644,
        "Sample Rate": 48000,
        "Bit Depth": 24,
        "Channels": 2,
        "File Type": "flac",
        "Compression": "FLAC",
        "File Size": 44_740_231,
        "Image File": "INTERNAL",
        "Rating": 4,
        "Number Plays": 9,
        "Media Type": "Audio",
    },
]

SAMPLE_PLAYLISTS: list[JRiverPlaylistInfo] = [
    JRiverPlaylistInfo("50", "Road Trip", "Road Trip", "Playlist", ("Audio",)),
    JRiverPlaylistInfo("51", "Top Hits", "Top Hits", "Smartlist", ()),
    JRiverPlaylistInfo("52", "Smartlists", "Smartlists", "Group", ()),
]


def _make_mass(setup_data: dict[str, Any] | None = None) -> MagicMock:
    """Create a minimal mocked MusicAssistant instance for unit tests."""
    mass = MagicMock()
    mass.http_session = MagicMock()
    mass.http_session_no_ssl = MagicMock()
    mass.config.get = MagicMock(return_value=setup_data or {})
    mass.config.decrypt_string = MagicMock(side_effect=lambda value: value)
    mass.config.get_raw_provider_config_value = MagicMock(return_value=None)
    mass.cache.get = AsyncMock(return_value=None)
    mass.cache.get_with_freshness = AsyncMock(return_value=(None, False, False))
    mass.cache.set = AsyncMock()
    mass.cache.delete = AsyncMock()
    mass.cache.delete_prefix = AsyncMock()
    mass.streams.audio_analysis.set_track_loudness = AsyncMock()

    def _create_task(coro: Any, **_kwargs: Any) -> asyncio.Task[Any]:
        return asyncio.create_task(coro)

    mass.create_task = MagicMock(side_effect=_create_task)
    return mass


def _make_config(
    *,
    url: str = "http://jriver.local:52199",
    username: str = "user",
    include_smartlists: bool = True,
    include_recent_playing_now: bool = False,
    report_plays: bool = True,
) -> tuple[ProviderConfig, dict[str, Any]]:
    """Build a ProviderConfig and setup_data dict with test setup and runtime values."""
    values: dict[str, ConfigEntry] = {
        CONF_INCLUDE_SMARTLISTS: ConfigEntry(
            key=CONF_INCLUDE_SMARTLISTS,
            type=ConfigEntryType.BOOLEAN,
            value=include_smartlists,
            default_value=True,
        ),
        CONF_INCLUDE_RECENT_PLAYING_NOW: ConfigEntry(
            key=CONF_INCLUDE_RECENT_PLAYING_NOW,
            type=ConfigEntryType.BOOLEAN,
            value=include_recent_playing_now,
            default_value=False,
        ),
        CONF_REPORT_PLAYS: ConfigEntry(
            key=CONF_REPORT_PLAYS,
            type=ConfigEntryType.BOOLEAN,
            value=report_plays,
            default_value=True,
        ),
    }
    setup_data: dict[str, Any] = {
        CONF_URL: url,
        CONF_USERNAME: username,
        CONF_PASSWORD: "test-value",
        CONF_VERIFY_SSL: True,
    }
    config = ProviderConfig(
        type=ProviderType.MUSIC,
        domain=DOMAIN,
        instance_id="jriver_server--test",
        values=values,
        setup_data=setup_data,
    )
    return config, setup_data


def _make_manifest() -> ProviderManifest:
    return ProviderManifest(
        type=ProviderType.MUSIC,
        domain=DOMAIN,
        name="JRiver Media Center Library",
        description="Test manifest",
        codeowners=["@sjhilton1978"],
    )


def _mock_client(*, read_only: bool = False) -> MagicMock:
    """Create a mocked JRiverLibraryClient with realistic defaults."""
    client = MagicMock()
    client.base_url = "http://jriver.local:52199"
    client.read_only = read_only
    client.alive = AsyncMock(
        return_value=JRiverServerInfo(
            runtime_guid="guid-1",
            friendly_name="Studio JRiver",
            program_name="JRiver Media Center",
            program_version="36.0.64",
            product_version="36",
            platform="Linux",
            library_version="24",
        )
    )
    client.authenticate = AsyncMock(return_value=("tok-1", read_only))
    client.ensure_token = AsyncMock(return_value="tok-1")
    client.get_library_revision = AsyncMock(
        return_value=JRiverLibraryRevision(master="10", sync="5", library_startup="100")
    )
    client.search_files = AsyncMock(return_value=list(SAMPLE_TRACKS))
    client.get_file_info = AsyncMock(return_value={**SAMPLE_TRACKS[0], "Lyrics": "Hello lyrics"})
    client.get_playlists = AsyncMock(return_value=list(SAMPLE_PLAYLISTS))
    client.get_playlist_files = AsyncMock(return_value=list(SAMPLE_TRACKS[:2]))
    client.create_playlist = AsyncMock(return_value="99")
    client.add_playlist_files = AsyncMock()
    client.remove_playlist_files = AsyncMock()
    client.move_playlist_file = AsyncMock()
    client.mark_played = AsyncMock()
    client.get_image = AsyncMock(return_value=b"\xff\xd8\xff\xe0")
    client.get_browse_children = AsyncMock(
        side_effect=[
            [JRiverBrowseNode("1", "Audio", "2", "10")],
            [JRiverBrowseNode("1000", "Albums (by year)", "2", "11")],
        ]
    )
    client.get_browse_files = AsyncMock(return_value=[SAMPLE_TRACKS[0]])
    client.build_stream_url = MagicMock(
        side_effect=lambda key, *, token=None: (
            f"http://jriver.local:52199/MCWS/v1/File/GetFile?File={key}&Playback=0&Token={token}"
        )
    )
    return client


async def _init_provider(
    *, read_only: bool = False, **config_kwargs: Any
) -> tuple[JRiverMusicProvider, MagicMock]:
    config, setup_data = _make_config(**config_kwargs)
    mass = _make_mass(setup_data)
    provider = JRiverMusicProvider(mass, _make_manifest(), config, set(SUPPORTED_FEATURES))
    client = _mock_client(read_only=read_only)
    with patch(
        "music_assistant.providers.jriver_server.provider.JRiverLibraryClient",
        return_value=client,
    ):
        await provider.handle_async_init()
    return provider, client


async def test_init_errors_and_read_only_features() -> None:
    """Auth/connection errors map to LoginFailed/ProviderUnavailableError; read-only drops writes."""
    config, setup_data = _make_config()
    mass = _make_mass(setup_data)
    provider = JRiverMusicProvider(mass, _make_manifest(), config, set(SUPPORTED_FEATURES))
    bad_auth_client = _mock_client()
    bad_auth_client.authenticate = AsyncMock(side_effect=JRiverAuthError("401"))
    with (
        patch(
            "music_assistant.providers.jriver_server.provider.JRiverLibraryClient",
            return_value=bad_auth_client,
        ),
        pytest.raises(LoginFailed),
    ):
        await provider.handle_async_init()

    offline_client = _mock_client()
    offline_client.alive = AsyncMock(side_effect=JRiverConnectionError("refused"))
    with (
        patch(
            "music_assistant.providers.jriver_server.provider.JRiverLibraryClient",
            return_value=offline_client,
        ),
        pytest.raises(ProviderUnavailableError),
    ):
        await provider.handle_async_init()

    ro_provider, _ = await _init_provider(read_only=True)
    assert ProviderFeature.PLAYLIST_TRACKS_EDIT not in ro_provider.supported_features
    assert ProviderFeature.PLAYLIST_CREATE not in ro_provider.supported_features
    assert ProviderFeature.LIBRARY_TRACKS in ro_provider.supported_features


async def test_library_sync_reuses_single_fetch_and_sorts_album_tracks() -> None:
    """Artists, albums, and tracks share one library fetch and sort album tracks by disc/track."""
    provider, client = await _init_provider()

    artists = [item async for item in provider.get_library_artists()]
    albums = [item async for item in provider.get_library_albums()]
    tracks = [item async for item in provider.get_library_tracks()]
    playlists = [item async for item in provider.get_library_playlists()]

    # Single catalog fetch shared across artists, albums, and tracks!
    assert client.search_files.await_count == 1
    assert {a.name for a in artists} == {"Alpine", "Lorde"}
    assert {a.name for a in albums} == {"A is for Alpine", "Pure Heroine"}
    assert len(tracks) == 3
    assert [p.name for p in playlists] == ["Road Trip", "Top Hits"]

    alpine_album_id = make_album_id("Alpine", "A is for Alpine")
    album_tracks = await provider.get_album_tracks(alpine_album_id)
    assert [t.name for t in album_tracks] == ["Track One", "Track Two"]

    alpine_artist_id = make_artist_id("Alpine")
    top_tracks = await provider.get_artist_toptracks(alpine_artist_id)
    assert top_tracks[0].name == "Track Two"  # 12 plays > 2 plays

    artist_albums = await provider.get_artist_albums(alpine_artist_id)
    assert [a.name for a in artist_albums] == ["A is for Alpine"]


async def test_single_item_getters_and_not_found() -> None:
    """get_track includes lyrics and missing IDs raise MediaNotFoundError."""
    provider, client = await _init_provider()

    track = await provider.get_track("1001")
    assert track.metadata.lyrics == "Hello lyrics"

    client.get_file_info = AsyncMock(side_effect=JRiverNotFoundError("missing"))
    with pytest.raises(MediaNotFoundError):
        await provider.get_track("999999")

    with pytest.raises(MediaNotFoundError):
        await provider.get_artist("does-not-exist")

    with pytest.raises(MediaNotFoundError):
        await provider.get_album("does-not-exist")

    with pytest.raises(MediaNotFoundError):
        await provider.get_playlist("999999")


async def test_stream_details_images_and_on_played() -> None:
    """get_stream_details returns HTTP stream with loudness; resolve_image proxies bytes; on_played marks played."""
    provider, client = await _init_provider()

    stream = await provider.get_stream_details("1001", MediaType.TRACK)
    assert stream.stream_type == StreamType.HTTP
    assert stream.audio_format.content_type == ContentType.FLAC
    assert stream.can_seek is True
    assert stream.allow_seek is True
    assert stream.path is not None
    assert "File=1001" in stream.path
    assert "Token=tok-1" in stream.path
    assert stream.loudness == pytest.approx(-11.5)
    provider.mass.create_task.assert_called_once()  # type: ignore[attr-defined]

    assert provider.accepts_stored_image_path("file:1001") is True
    assert provider.accepts_stored_image_path("http://example.com/a.jpg") is False
    assert await provider.resolve_image("file:1001") == b"\xff\xd8\xff\xe0"
    assert await provider.resolve_image("invalid") is None

    # Transient image fetch errors surface as ProviderUnavailableError rather than a permanent miss.
    client.get_image = AsyncMock(side_effect=JRiverConnectionError("timeout"))
    with pytest.raises(ProviderUnavailableError):
        await provider.resolve_image("file:1001")

    track = await provider.get_track("1001")
    await provider.on_played(MediaType.TRACK, "1001", True, 200, track, is_playing=False)
    client.mark_played.assert_awaited_once_with("1001")

    # Partial play does not trigger File/Played.
    client.mark_played.reset_mock()
    await provider.on_played(MediaType.TRACK, "1001", False, 30, track, is_playing=True)
    client.mark_played.assert_not_awaited()


async def test_playlist_crud_and_guards() -> None:
    """Regular playlists support create/add/remove/move; Smartlists and duplicate partial removes are rejected."""
    provider, client = await _init_provider()

    created = await provider.create_playlist("New List", {MediaType.TRACK})
    assert created.item_id == "99"
    assert created.is_editable is True

    await provider.add_playlist_tracks("50", ["1001", "2001"])
    client.add_playlist_files.assert_awaited_once_with("50", ["1001", "2001"])

    await provider.remove_playlist_tracks("50", (2,))
    client.remove_playlist_files.assert_awaited_once_with("50", ["1002"])

    await provider.move_playlist_track("50", 2, 1)
    client.move_playlist_file.assert_awaited_once_with("50", "1002", 0)

    # Smartlist edits are rejected.
    with pytest.raises(InvalidDataError, match="Smartlists"):
        await provider.add_playlist_tracks("51", ["1001"])

    # Duplicate partial removal is rejected.
    client.get_playlist_files = AsyncMock(
        return_value=[{"Key": 1001, "Media Type": "Audio"}, {"Key": 1001, "Media Type": "Audio"}]
    )
    with pytest.raises(InvalidDataError, match="all copies"):
        await provider.remove_playlist_tracks("50", (1,))

    # Read-only account raises ProviderPermissionDenied.
    ro_provider, _ = await _init_provider(read_only=True)
    with pytest.raises(ProviderPermissionDenied):
        await ro_provider.create_playlist("Denied", {MediaType.TRACK})


async def test_search_and_browse_views() -> None:
    """Search matches across all media types and browse exposes JRiver native Views."""
    provider, client = await _init_provider()

    res = await provider.search(
        "alpine",
        [MediaType.ARTIST, MediaType.ALBUM, MediaType.TRACK, MediaType.PLAYLIST],
        limit=10,
    )
    assert [a.name for a in res.artists] == ["Alpine"]
    assert [a.name for a in res.albums] == ["A is for Alpine"]
    assert len(res.tracks) == 2

    views = await provider.browse(f"{provider.instance_id}://views")
    assert len(views) == 1
    assert views[0].name == "Albums (by year)"

    # Leaf browse node returns tracks via Browse/Files.
    client.get_browse_children = AsyncMock(return_value=[])
    leaf_items = await provider.browse(f"{provider.instance_id}://views/1000")
    assert len(leaf_items) == 1
    assert leaf_items[0].name == "Track Two"

    # Root browse includes the localized JRiver Views folder and unload releases the index.
    root_folders = await provider.browse(f"{provider.instance_id}://")
    views_folder = next(f for f in root_folders if f.item_id == "views")
    assert isinstance(views_folder, BrowseFolder)
    assert views_folder.translation_key == "jriver_views"

    await provider.unload()
    assert provider._index is None
