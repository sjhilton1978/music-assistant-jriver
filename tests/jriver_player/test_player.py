"""Tests for JRiverPlayer commands, polling, gapless transitions, linking, and DSP options."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from music_assistant_models.enums import ContentType, MediaType, PlaybackState, PlayerFeature
from music_assistant_models.errors import PlayerCommandFailed, PlayerUnavailableError
from music_assistant_models.player import PlayerMedia

from music_assistant.providers.jriver_player.client import (
    JRiverAudioDevice,
    JRiverConnectionError,
    JRiverPlaybackInfo,
    JRiverServerInfo,
    JRiverZone,
)
from music_assistant.providers.jriver_player.constants import (
    OPTION_ADAPTIVE_VOLUME,
    OPTION_AUDIO_DEVICE,
    OPTION_LOUDNESS,
    SOURCE_JRIVER_LIBRARY,
)
from music_assistant.providers.jriver_player.player import (
    JRiverPlayer,
    map_jriver_state,
    zone_protocol_id,
)
from music_assistant.providers.jriver_player.provider import JRiverPlayerProvider


def _make_zone(zone_id: int = 0, name: str = "Living Room", *, is_dlna: bool = False) -> JRiverZone:
    return JRiverZone(
        zone_id=zone_id,
        zone_index=zone_id,
        name=name,
        guid=f"{{00000000-0000-0000-0000-00000000000{zone_id}}}",
        is_dlna=is_dlna,
    )


def _make_info(**overrides: object) -> JRiverPlaybackInfo:
    defaults: dict[str, object] = {
        "zone_id": 0,
        "zone_name": "Living Room",
        "state": 2,
        "status": "Playing",
        "position_ms": 5000,
        "duration_ms": 180000,
        "volume": 0.65,
        "volume_display": "65% (-10.0 dB)",
        "file_key": 100,
        "next_file_key": 101,
        "playing_now_position": 0,
        "playing_now_tracks": 1,
        "playing_now_change_counter": 1,
        "filename": "http://192.168.1.2:8097/stream/a.flac",
        "artist": "Artist",
        "album": "Album",
        "name": "Track",
        "image_url": "MCWS/v1/File/GetImage?File=100",
        "sample_rate": 44100,
        "bit_depth": 16,
        "bitrate": 900,
        "channels": 2,
        "linked_zones": (),
    }
    defaults.update(overrides)
    return JRiverPlaybackInfo(**defaults)  # type: ignore[arg-type]


def _make_provider_and_players(
    zones: list[JRiverZone],
    *,
    dsp_presets: list[str] | None = None,
) -> tuple[JRiverPlayerProvider, dict[int, JRiverPlayer], AsyncMock]:
    mass = MagicMock()
    mass.streams.base_url = "http://192.168.1.2:8097"
    mass.streams.resolve_stream_url = AsyncMock(side_effect=lambda _pid, media: media.uri)
    mass.config.get_base_protocol_config.return_value = MagicMock(
        get_value=MagicMock(return_value=None)
    )

    mass.players.trigger_player_update = MagicMock()

    manifest = MagicMock(domain="jriver_player")
    config = MagicMock(instance_id="jriver_player_test")
    config.values = {}
    config.get_value.side_effect = lambda key, default=None: (
        dsp_presets if key == "dsp_presets" else default
    )

    provider = JRiverPlayerProvider(mass, manifest, config, set())
    client = AsyncMock()
    client.build_media_url = MagicMock(
        side_effect=lambda path: f"http://jriver:52199/{path.lstrip('/')}"
    )
    client.set_mute.side_effect = lambda _z, muted: muted
    client.set_position.side_effect = lambda _z, ms: ms
    client.get_loudness.return_value = False
    client.set_loudness.side_effect = lambda _z, enabled: enabled
    client.get_audio_device.return_value = 0

    provider.client = client
    provider._server_info = JRiverServerInfo(
        runtime_guid="guid",
        friendly_name="Server",
        program_name="JRiver Media Center",
        program_version="36.0.64",
        product_version="36 Linux",
        platform="Linux",
        library_version="24",
    )
    provider._audio_devices = [
        JRiverAudioDevice(index=0, name="", plugin="Null Output"),
        JRiverAudioDevice(index=1, name="USB DAC", plugin="WASAPI"),
    ]
    provider._zones = {z.zone_id: z for z in zones}
    provider._players = {}
    provider._link_leaders = {}

    players: dict[int, JRiverPlayer] = {}
    for zone in zones:
        player = JRiverPlayer(provider, zone)
        provider._players[zone.zone_id] = player
        players[zone.zone_id] = player

    by_pid = {p.protocol_id: p for p in players.values()}
    provider.get_protocol = MagicMock(side_effect=lambda pid, **_kw: by_pid.get(pid))  # type: ignore[method-assign]
    return provider, players, client


def _state(player: JRiverPlayer) -> PlaybackState:
    return player.playback_state


@pytest.mark.parametrize(
    ("state", "status", "expected"),
    [
        (0, "Stopped", PlaybackState.IDLE),
        (1, "Paused", PlaybackState.PAUSED),
        (2, "Playing", PlaybackState.PLAYING),
        (3, "Buffering...", PlaybackState.PLAYING),
        (3, "Aborting, Please wait", PlaybackState.IDLE),
        (3, "Stopping...", PlaybackState.IDLE),
    ],
)
def test_map_jriver_state(state: int, status: str, expected: PlaybackState) -> None:
    """JRiver integer states and transient stopping statuses map to MA PlaybackState."""
    assert map_jriver_state(state, status) == expected


def test_zone_protocol_id_uses_guid_or_zone_id() -> None:
    """Protocol IDs normalize zone GUIDs and fall back to numeric zone IDs."""
    zone = _make_zone(3)
    assert zone_protocol_id("jriver_1", zone) == "jriver_1_00000000-0000-0000-0000-000000000003"
    no_guid = JRiverZone(zone_id=7, zone_index=0, name="Office", guid="", is_dlna=False)
    assert zone_protocol_id("jriver_1", no_guid) == "jriver_1_zone_7"


async def test_play_media_enqueue_gapless_and_transport() -> None:
    """play_media, enqueue_next_media, gapless promotion, pause, seek, volume, and stop work."""
    _, players, client = _make_provider_and_players([_make_zone(0)])
    player = players[0]

    media1 = PlayerMedia(
        uri="http://192.168.1.2:8097/stream/track1.flac",
        media_type=MediaType.TRACK,
        title="Track 1",
        artist="Artist 1",
        album="Album 1",
        image_url="http://192.168.1.2:8095/imageproxy?path=cover1.jpg",
        duration=180,
    )
    media2 = PlayerMedia(
        uri="http://192.168.1.2:8097/stream/track2.flac",
        media_type=MediaType.TRACK,
        title="Track 2",
        duration=200,
    )
    media3 = PlayerMedia(
        uri="http://192.168.1.2:8097/stream/track3.flac",
        media_type=MediaType.TRACK,
        title="Track 3",
        duration=210,
    )

    await player.play_media(media1)
    client.clear_playlist.assert_awaited_once_with(0)
    client.play_by_filename.assert_awaited_with(0, [media1.uri], location="End")
    client.set_file_info.assert_awaited_with(
        media1.uri,
        {
            "Name": "Track 1",
            "Artist": "Artist 1",
            "Album Artist": "Artist 1",
            "Album": "Album 1",
            "Image File": "http://192.168.1.2:8095/imageproxy?path=cover1.jpg",
        },
        file_type="Filename",
        dirty=False,
    )
    assert ContentType.FLAC not in {fmt.codec for fmt in player.playable_formats}
    assert _state(player) == PlaybackState.PLAYING
    assert player.can_seek_in_file is True

    # Enqueue track 2, then replace with track 3: stale entry at index 1 must be removed first.
    client.get_playback_info.return_value = _make_info(
        filename=media1.uri, playing_now_position=0, playing_now_tracks=1
    )
    await player.enqueue_next_media(media2)
    client.edit_playlist_remove.assert_not_awaited()
    client.play_by_filename.assert_awaited_with(0, [media2.uri], location="Next")

    client.get_playback_info.return_value = _make_info(
        filename=media1.uri, playing_now_position=0, playing_now_tracks=2
    )
    await player.enqueue_next_media(media3)
    client.edit_playlist_remove.assert_awaited_once_with(0, 1)
    client.play_by_filename.assert_awaited_with(0, [media3.uri], location="Next")

    # Poll detects gapless transition to media3.
    client.get_playback_info.return_value = _make_info(
        filename=media3.uri, position_ms=1500, duration_ms=210000, volume=0.8
    )
    await player.poll()
    assert player.current_media is not None
    assert player.current_media.uri == media3.uri
    assert player.elapsed_time == pytest.approx(1.5)
    assert player.volume_level == 80

    await player.pause()
    client.pause.assert_awaited_with(0, paused=True)
    assert _state(player) == PlaybackState.PAUSED

    await player.play()
    client.pause.assert_awaited_with(0, paused=False)
    assert _state(player) == PlaybackState.PLAYING

    await player.seek(45)
    client.set_position.assert_awaited_with(0, 45000)
    assert player.elapsed_time == pytest.approx(45.0)

    await player.volume_set(55)
    client.set_volume.assert_awaited_with(0, 0.55)
    assert player.volume_level == 55

    await player.volume_mute(True)
    client.set_mute.assert_awaited_with(0, True)
    assert player.volume_muted is True

    await player.stop()
    client.stop.assert_awaited_with(0)
    assert _state(player) == PlaybackState.IDLE


async def test_external_jriver_playback_and_unavailable_poll() -> None:
    """External JRiver playback populates metadata and connection loss marks unavailable."""
    _, players, client = _make_provider_and_players([_make_zone(0)])
    player = players[0]

    client.get_playback_info.return_value = _make_info(
        filename="/music/local_track.flac",
        artist="Local Artist",
        album="Local Album",
        name="Local Track",
        duration_ms=240000,
    )
    await player.poll()
    assert player.active_source == SOURCE_JRIVER_LIBRARY
    assert player.current_media is not None
    assert player.current_media.title == "Local Track"
    assert player.current_media.artist == "Local Artist"
    assert player.current_media.image_url == "http://jriver:52199/MCWS/v1/File/GetImage?File=100"

    client.get_playback_info.side_effect = JRiverConnectionError("offline")
    with pytest.raises(PlayerUnavailableError):
        await player.poll()
    assert player.available is False


async def test_linked_zone_grouping_and_reconciliation() -> None:
    """set_members links/unlinks zones and poll reconciles LinkedZones topology."""
    _, players, client = _make_provider_and_players(
        [_make_zone(0, "Living Room"), _make_zone(1, "Kitchen")]
    )
    leader = players[0]
    member = players[1]

    await leader.set_members(player_ids_to_add=[member.protocol_id])
    client.link_zones.assert_awaited_once_with(0, 1)
    assert leader.group_members == [leader.protocol_id, member.protocol_id]
    assert member.group_members == []

    # Poll confirms linked group stays intact with leader first.
    client.get_playback_info.return_value = _make_info(linked_zones=("Living Room", "Kitchen"))
    await leader.poll()
    assert leader.group_members == [leader.protocol_id, member.protocol_id]

    await leader.set_members(player_ids_to_remove=[member.protocol_id])
    client.unlink_zone.assert_awaited_once_with(1)
    assert leader.group_members == []


async def test_dsp_presets_and_player_options() -> None:
    """Configured DSP presets expose SELECT_SOUND_MODE and options control Loudness/Adaptive/AudioDevice."""
    _, players, client = _make_provider_and_players(
        [_make_zone(0, "Studio")],
        dsp_presets=["Flat", "Room EQ"],
    )
    player = players[0]

    assert PlayerFeature.SELECT_SOUND_MODE in player.supported_features
    assert [m.id for m in player.sound_mode_list] == ["Flat", "Room EQ"]

    await player.select_sound_mode("Room EQ")
    client.load_dsp_preset.assert_awaited_once_with(0, "Room EQ")
    assert player.active_sound_mode == "Room EQ"

    await player.set_option(OPTION_LOUDNESS, True)
    client.set_loudness.assert_awaited_once_with(0, True)

    await player.set_option(OPTION_ADAPTIVE_VOLUME, 2)
    client.set_adaptive_volume.assert_awaited_once_with(0, 2)

    await player.set_option(OPTION_AUDIO_DEVICE, 1)
    client.set_audio_device.assert_awaited_once_with(0, 1)

    with pytest.raises(PlayerCommandFailed):
        await player.set_option("unknown_option", True)
