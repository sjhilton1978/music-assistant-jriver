"""Unit tests for JRiver Media Center music metadata parsers."""

from __future__ import annotations

import pytest
from music_assistant_models.enums import AlbumType, ContentType, ImageType

from music_assistant.constants import UNKNOWN_ARTIST, VARIOUS_ARTISTS_NAME
from music_assistant.providers.jriver_server.client import JRiverPlaylistInfo
from music_assistant.providers.jriver_server.parsers import (
    JRiverAlbumRecord,
    JRiverArtistRecord,
    build_album,
    build_artist,
    build_playlist,
    build_track,
    file_key_from_image_path,
    image_path_for_file,
    is_audio_playlist,
    make_album_id,
    make_artist_id,
    parse_audio_format,
    parse_loudness,
    parse_track_record,
    parse_year,
    split_jriver_list,
)


def test_deterministic_ids_and_image_paths() -> None:
    """Artist/album IDs are deterministic and case-insensitive; image paths validate cleanly."""
    assert make_artist_id("Lorde") == make_artist_id("  lorde ")
    assert make_artist_id("") == UNKNOWN_ARTIST
    assert make_album_id("Queen", "Greatest Hits") != make_album_id(
        "Fleetwood Mac", "Greatest Hits"
    )
    assert make_album_id("Lorde", "Pure Heroine") == make_album_id("lorde", "pure heroine")

    path = image_path_for_file("1474516")
    assert path == "file:1474516"
    assert file_key_from_image_path(path) == "1474516"
    assert file_key_from_image_path("file:abc") is None
    assert file_key_from_image_path("http://example.com/a.jpg") is None


def test_split_jriver_list() -> None:
    """Multi-value semicolon strings and JSON lists are split and deduplicated."""
    assert split_jriver_list("Artist A; Artist B ; artist a") == ("Artist A", "Artist B")
    assert split_jriver_list(["Rock", "Indie", "rock"]) == ("Rock", "Indie")
    assert split_jriver_list(None) == ()


@pytest.mark.parametrize(
    ("file_type", "compression", "expected_content", "expected_codec"),
    [
        ("flac", "FLAC", ContentType.FLAC, ContentType.FLAC),
        ("dsf", "DSD128 (2x)", ContentType.DSF, ContentType.DSF),
        ("aif", "None (PCM)", ContentType.AIFF, ContentType.AIFF),
        ("m4a", "Apple Lossless (ALAC)", ContentType.M4A, ContentType.ALAC),
        ("m4a", "MP4 AAC", ContentType.M4A, ContentType.AAC),
        ("wma", "WMA Lossless", ContentType.WMALOSSLESS, ContentType.WMALOSSLESS),
        ("mp3", "CBR (MPEG-1 Layer 3)", ContentType.MP3, ContentType.MP3),
        ("wv", "WavPack", ContentType.WAVPACK, ContentType.WAVPACK),
    ],
)
def test_parse_audio_format(
    file_type: str,
    compression: str,
    expected_content: ContentType,
    expected_codec: ContentType,
) -> None:
    """File Type + Compression map accurately to MA ContentType and codec_type."""
    fmt = parse_audio_format(file_type, compression, 96000, 24, 2, 2800)
    assert fmt.content_type == expected_content
    assert fmt.codec_type == expected_codec
    assert fmt.sample_rate == 96000
    assert fmt.bit_depth == 24
    assert fmt.bit_rate == 2800


def test_parse_loudness_and_year() -> None:
    """R128 (-23 LUFS ref) and ReplayGain (-18 LUFS ref) convert accurately to LUFS."""
    assert parse_loudness({"Volume Level (R128)": -12.0}) == pytest.approx(-11.0)
    assert parse_loudness({"Volume Level (ReplayGain)": -7.0}) == pytest.approx(-11.0)
    assert parse_loudness({}) is None

    assert parse_year({"Date (readable)": "2014"}) == 2014
    assert parse_year({"Date (readable)": "2016-05-12"}) == 2016
    assert parse_year({"Date": 2020}) == 2020
    assert parse_year({"Date": 41640}) is None


def test_parse_track_record_and_builders() -> None:
    """Raw JRiver JSON parses into Track, Album, and Artist models with compact ItemMappings."""
    raw = {
        "Key": 1474516,
        "Name": "White Teeth Teens",
        "Artist": "Lorde",
        "Album": "Pure Heroine (48kHz/24bit)",
        "Album Artist": "Lorde",
        "Track #": 9,
        "Disc #": "1/2",
        "Genre": "Alternative;Pop",
        "Date (readable)": "2014",
        "Duration": 216.43,
        "Bitrate": 1644,
        "Sample Rate": 48000,
        "Bit Depth": 24,
        "Channels": 2,
        "File Type": "flac",
        "Compression": "FLAC",
        "File Size": 44740231,
        "Image File": "INTERNAL",
        "Rating": 5,
        "Number Plays": 9,
        "Volume Level (R128)": -12.14,
        "Media Type": "Audio",
    }
    record = parse_track_record(raw)
    assert record is not None
    assert record.file_key == "1474516"
    assert record.disc_number == 1
    assert record.track_number == 9
    assert record.duration == 216
    assert record.year == 2014
    assert record.genres == ("Alternative", "Pop")
    assert record.has_image is True
    assert record.loudness == pytest.approx(-10.86)

    track = build_track("jriver_server--test", record, lyrics="Sample lyrics")
    assert track.item_id == "1474516"
    assert track.name == "White Teeth Teens"
    assert track.artists[0].name == "Lorde"
    assert track.album is not None
    assert track.album.name == "Pure Heroine (48kHz/24bit)"
    assert track.favorite is True
    assert track.metadata.lyrics == "Sample lyrics"
    assert track.metadata.images is not None
    assert track.metadata.images[0].type == ImageType.THUMB
    assert track.metadata.images[0].path == "file:1474516"
    assert track.metadata.images[0].remotely_accessible is False

    # Non-audio items are rejected.
    assert parse_track_record({"Key": 10, "Name": "Clip", "Media Type": "Video"}) is None

    # Compilation album normalization.
    comp_record = parse_track_record(
        {
            "Key": 200,
            "Name": "Track 1",
            "Artist": "Artist X",
            "Album": "Summer Hits",
            "Album Artist": "(Multiple Artists)",
            "Media Type": "Audio",
        }
    )
    assert comp_record is not None
    assert comp_record.album_artist == VARIOUS_ARTISTS_NAME
    assert comp_record.is_compilation is True
    assert comp_record.album_id is not None

    album = build_album(
        "jriver_server--test",
        JRiverAlbumRecord(
            album_id=comp_record.album_id,
            name="Summer Hits (Deluxe)",
            artist_id=make_artist_id(VARIOUS_ARTISTS_NAME),
            artist_name=VARIOUS_ARTISTS_NAME,
            year=2022,
            is_compilation=True,
            image_file_key="200",
        ),
    )
    assert album.name == "Summer Hits"
    assert album.version == "Deluxe"
    assert album.album_type == AlbumType.COMPILATION
    assert album.metadata.images is not None
    assert album.metadata.images[0].path == "file:200"

    artist = build_artist(
        "jriver_server--test",
        JRiverArtistRecord(artist_id=UNKNOWN_ARTIST, name=UNKNOWN_ARTIST),
    )
    assert artist.mbid is not None


def test_is_audio_playlist_filtering_and_editability() -> None:
    """Playlist filtering excludes groups, image/video lists, maintenance smartlists, and history."""
    regular_audio = JRiverPlaylistInfo(
        "1", "Wedding tracks", "Wedding tracks", "Playlist", ("Audio",)
    )
    video_only = JRiverPlaylistInfo("2", "Movies", "Movies", "Playlist", ("Video",))
    image_group_pl = JRiverPlaylistInfo("3", "Cuba 2010", "Images\\Cuba 2010", "Playlist", ())
    group = JRiverPlaylistInfo("4", "Smartlists", "Smartlists", "Group", ())
    recent = JRiverPlaylistInfo(
        "5", "02/10/2026", "Recent Playing Now's\\02/10/2026", "Playlist", ("Audio",)
    )
    smart_audio = JRiverPlaylistInfo(
        "6", "Audio -- 100 Random Songs", "Smartlists\\Audio -- 100 Random Songs", "Smartlist", ()
    )
    smart_task = JRiverPlaylistInfo(
        "7",
        "Audio -- Task -- Missing files",
        "Smartlists\\Audio -- Task -- Missing files",
        "Smartlist",
        (),
    )

    assert is_audio_playlist(
        regular_audio, include_smartlists=True, include_recent_playing_now=False
    )
    assert not is_audio_playlist(
        video_only, include_smartlists=True, include_recent_playing_now=False
    )
    assert not is_audio_playlist(
        image_group_pl, include_smartlists=True, include_recent_playing_now=False
    )
    assert not is_audio_playlist(group, include_smartlists=True, include_recent_playing_now=False)
    assert not is_audio_playlist(recent, include_smartlists=True, include_recent_playing_now=False)
    assert is_audio_playlist(recent, include_smartlists=True, include_recent_playing_now=True)
    assert is_audio_playlist(smart_audio, include_smartlists=True, include_recent_playing_now=False)
    assert not is_audio_playlist(
        smart_audio, include_smartlists=False, include_recent_playing_now=False
    )
    assert not is_audio_playlist(
        smart_task, include_smartlists=True, include_recent_playing_now=False
    )

    pl_regular = build_playlist("jriver_server--1", regular_audio, can_edit=True)
    pl_smart = build_playlist("jriver_server--1", smart_audio, can_edit=True)
    pl_readonly = build_playlist("jriver_server--1", regular_audio, can_edit=False)
    assert pl_regular.is_editable is True
    assert pl_smart.is_editable is False
    assert pl_readonly.is_editable is False
