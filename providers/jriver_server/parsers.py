"""Synchronous, IO-free parsers for JRiver Media Center MCWS metadata."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from music_assistant_models.enums import AlbumType, ContentType, ImageType, MediaType
from music_assistant_models.media_items import (
    Album,
    Artist,
    AudioFormat,
    ItemMapping,
    MediaItemImage,
    Playlist,
    ProviderMapping,
    Track,
    UniqueList,
)

from music_assistant.constants import UNKNOWN_ARTIST, UNKNOWN_ARTIST_ID_MBID, VARIOUS_ARTISTS_NAME
from music_assistant.helpers.util import parse_title_and_version

from .client import JRiverPlaylistInfo
from .constants import (
    DOMAIN,
    IMAGE_PATH_PREFIX,
    NON_AUDIO_PLAYLIST_GROUPS,
    NON_AUDIO_SMARTLIST_NAMES,
    NON_AUDIO_SMARTLIST_PREFIXES,
)

_YEAR_RE = re.compile(r"\b((?:1[0-9]|20)\d{2})\b")
_VARIOUS_ARTIST_NAMES = frozenset({"(multiple artists)", "various artists", "various"})

_FILE_TYPE_MAP: dict[str, ContentType] = {
    "aif": ContentType.AIFF,
    "aiff": ContentType.AIFF,
    "alac": ContentType.ALAC,
    "aac": ContentType.AAC,
    "ape": ContentType.APE,
    "dsf": ContentType.DSF,
    "flac": ContentType.FLAC,
    "m4a": ContentType.M4A,
    "m4b": ContentType.M4B,
    "mp2": ContentType.MP2,
    "mp3": ContentType.MP3,
    "mp4": ContentType.MP4,
    "mpc": ContentType.MUSEPACK,
    "ogg": ContentType.OGG,
    "opus": ContentType.OPUS,
    "tak": ContentType.TAK,
    "wav": ContentType.WAV,
    "wma": ContentType.WMA,
    "wv": ContentType.WAVPACK,
}


@dataclass(slots=True)
class JRiverTrackRecord:
    """Compact in-memory representation of a JRiver audio file."""

    file_key: str
    name: str
    artists: tuple[str, ...]
    album_artist: str
    album: str
    album_id: str | None
    track_number: int
    disc_number: int
    duration: int
    year: int | None
    genres: tuple[str, ...]
    audio_format: AudioFormat
    file_size: int | None
    has_image: bool
    rating: int
    play_count: int
    loudness: float | None
    is_compilation: bool


@dataclass(slots=True)
class JRiverAlbumRecord:
    """Compact in-memory representation of a JRiver album aggregated from its tracks."""

    album_id: str
    name: str
    artist_id: str
    artist_name: str
    year: int | None = None
    genres: set[str] = field(default_factory=set)
    track_keys: list[str] = field(default_factory=list)
    image_file_key: str | None = None
    is_compilation: bool = False


@dataclass(slots=True)
class JRiverArtistRecord:
    """Compact in-memory representation of a JRiver artist aggregated from library tracks."""

    artist_id: str
    name: str
    album_ids: set[str] = field(default_factory=set)
    track_keys: list[str] = field(default_factory=list)


def make_artist_id(name: str) -> str:
    """
    Return a deterministic, URI-safe provider ID for an artist name.

    :param name: Artist display name.
    """
    normalized = name.strip()
    if not normalized or normalized == UNKNOWN_ARTIST:
        return UNKNOWN_ARTIST
    return hashlib.sha256(normalized.casefold().encode("utf-8")).hexdigest()[:16]


def make_album_id(album_artist: str, album_name: str) -> str:
    """
    Return a deterministic, URI-safe provider ID for an (album artist, album) pair.

    :param album_artist: Canonical album artist name.
    :param album_name: Album title.
    """
    key = f"{album_artist.strip().casefold()}\x00{album_name.strip().casefold()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def image_path_for_file(file_key: str) -> str:
    """
    Build a compact stored image path for a JRiver file key.

    :param file_key: JRiver numeric file key.
    """
    return f"{IMAGE_PATH_PREFIX}{file_key}"


def file_key_from_image_path(path: str) -> str | None:
    """
    Extract the numeric JRiver file key from a stored provider image path.

    :param path: Stored image path such as ``file:1474516``.
    :return: Numeric file key string, or None if the path is invalid.
    """
    if not path.startswith(IMAGE_PATH_PREFIX):
        return None
    file_key = path[len(IMAGE_PATH_PREFIX) :].strip()
    if not file_key or not file_key.isdigit():
        return None
    return file_key


def split_jriver_list(value: Any) -> tuple[str, ...]:
    """
    Split a JRiver multi-value field (list or semicolon-delimited string) into unique values.

    :param value: Raw JSON field value from JRiver MCWS.
    """
    raw_items: list[str]
    if isinstance(value, list):
        raw_items = [str(part) for part in value if part is not None]
    elif isinstance(value, str):
        raw_items = value.split(";")
    else:
        return ()
    seen: set[str] = set()
    result: list[str] = []
    for part in raw_items:
        cleaned = part.strip()
        if not cleaned:
            continue
        folded = cleaned.casefold()
        if folded not in seen:
            seen.add(folded)
            result.append(cleaned)
    return tuple(result)


def normalize_artist_name(name: str) -> tuple[str, bool]:
    """
    Normalize a JRiver artist/album-artist string and indicate whether it represents a compilation.

    :param name: Raw artist name from JRiver.
    :return: Tuple of ``(normalized_name, is_compilation)``.
    """
    cleaned = name.strip()
    if not cleaned:
        return UNKNOWN_ARTIST, False
    if cleaned.casefold() in _VARIOUS_ARTIST_NAMES:
        return VARIOUS_ARTISTS_NAME, True
    return cleaned, False


def parse_audio_format(
    file_type: str,
    compression: str,
    sample_rate: int,
    bit_depth: int,
    channels: int,
    bit_rate: int | None,
) -> AudioFormat:
    """
    Build a Music Assistant ``AudioFormat`` from JRiver file properties.

    :param file_type: JRiver ``File Type`` extension (e.g. ``flac``, ``mp3``, ``dsf``).
    :param compression: JRiver ``Compression`` description (e.g. ``FLAC``, ``MP4 AAC``).
    :param sample_rate: Sample rate in Hz.
    :param bit_depth: Bits per sample.
    :param channels: Audio channel count.
    :param bit_rate: Bitrate in kbps, if known.
    """
    ext = file_type.strip().lower().lstrip(".")
    comp_lower = compression.strip().lower()
    content_type = _FILE_TYPE_MAP.get(ext, ContentType.UNKNOWN)
    if content_type == ContentType.UNKNOWN and ext:
        content_type = ContentType.try_parse(ext)

    codec_type = ContentType.UNKNOWN
    if content_type == ContentType.M4A:
        if "alac" in comp_lower or "lossless" in comp_lower:
            codec_type = ContentType.ALAC
        elif "aac" in comp_lower:
            codec_type = ContentType.AAC
    elif content_type == ContentType.WMA:
        if "lossless" in comp_lower:
            content_type = ContentType.WMALOSSLESS
            codec_type = ContentType.WMALOSSLESS
        elif "pro" in comp_lower:
            codec_type = ContentType.WMAPRO
    elif content_type == ContentType.OGG:
        if "opus" in comp_lower:
            codec_type = ContentType.OPUS
        elif "vorbis" in comp_lower:
            codec_type = ContentType.VORBIS
    elif content_type != ContentType.UNKNOWN:
        codec_type = content_type

    return AudioFormat(
        content_type=content_type,
        codec_type=codec_type,
        sample_rate=sample_rate if sample_rate > 0 else 44100,
        bit_depth=bit_depth if bit_depth > 0 else (1 if content_type == ContentType.DSF else 16),
        channels=channels if channels > 0 else 2,
        bit_rate=bit_rate if bit_rate and bit_rate > 0 else None,
    )


def parse_loudness(raw: dict[str, Any]) -> float | None:
    """
    Extract track integrated loudness in LUFS from JRiver R128 or ReplayGain fields.

    JRiver stores ``Volume Level (R128)`` as gain relative to -23 LUFS and
    ``Volume Level (ReplayGain)`` as gain relative to -18 LUFS.

    :param raw: Raw JRiver track JSON dict.
    """
    if (r128 := _as_float(raw.get("Volume Level (R128)"))) is not None:
        return -23.0 - r128
    if (rg := _as_float(raw.get("Volume Level (ReplayGain)"))) is not None:
        return -18.0 - rg
    return None


def parse_year(raw: dict[str, Any]) -> int | None:
    """
    Extract a four-digit release year from JRiver ``Date (readable)`` or ``Date`` fields.

    :param raw: Raw JRiver track JSON dict.
    """
    for key in ("Date (readable)", "Date"):
        value = raw.get(key)
        if value is None:
            continue
        if isinstance(value, int) and 1000 <= value <= 2999:
            return value
        if isinstance(value, str) and (match := _YEAR_RE.search(value)):
            return int(match.group(1))
    return None


def parse_track_record(raw: dict[str, Any]) -> JRiverTrackRecord | None:
    """
    Parse a raw JRiver JSON file dict into a compact ``JRiverTrackRecord``.

    Returns None for non-audio entries or entries without a valid ``Key``.

    :param raw: Raw JSON object returned by ``Files/Search``, ``File/GetInfo``, or ``Playlist/Files``.
    """
    raw_key = raw.get("Key")
    if raw_key is None:
        return None
    file_key = str(raw_key).strip()
    if not file_key:
        return None

    media_type = str(raw.get("Media Type", "") or "").strip()
    if media_type and media_type.casefold() != "audio":
        return None

    name = str(raw.get("Name", "") or "").strip() or f"Track {file_key}"
    raw_artists = split_jriver_list(raw.get("Artist"))
    normalized_artists: list[str] = []
    for raw_artist in raw_artists:
        norm_name, _ = normalize_artist_name(raw_artist)
        if norm_name not in normalized_artists:
            normalized_artists.append(norm_name)
    if not normalized_artists:
        normalized_artists = [UNKNOWN_ARTIST]

    raw_album_artists = split_jriver_list(raw.get("Album Artist"))
    if raw_album_artists:
        album_artist, is_compilation = normalize_artist_name(raw_album_artists[0])
    else:
        album_artist, is_compilation = normalize_artist_name(normalized_artists[0])

    album = str(raw.get("Album", "") or "").strip()
    album_id = make_album_id(album_artist, album) if album else None

    duration_float = _as_float(raw.get("Duration"))
    duration = max(0, round(duration_float)) if duration_float is not None else 0

    audio_fmt = parse_audio_format(
        file_type=str(raw.get("File Type", "") or ""),
        compression=str(raw.get("Compression", "") or ""),
        sample_rate=_as_int(raw.get("Sample Rate"), default=44100),
        bit_depth=_as_int(raw.get("Bit Depth"), default=16),
        channels=_as_int(raw.get("Channels"), default=2),
        bit_rate=_as_optional_int(raw.get("Bitrate")),
    )

    image_file = str(raw.get("Image File", "") or "").strip()

    return JRiverTrackRecord(
        file_key=file_key,
        name=name,
        artists=tuple(normalized_artists),
        album_artist=album_artist,
        album=album,
        album_id=album_id,
        track_number=_as_int(raw.get("Track #"), default=0),
        disc_number=_as_int(raw.get("Disc #"), default=0),
        duration=duration,
        year=parse_year(raw),
        genres=split_jriver_list(raw.get("Genre")),
        audio_format=audio_fmt,
        file_size=_as_optional_int(raw.get("File Size")),
        has_image=bool(image_file),
        rating=_as_int(raw.get("Rating"), default=0),
        play_count=_as_int(raw.get("Number Plays"), default=0),
        loudness=parse_loudness(raw),
        is_compilation=is_compilation,
    )


def build_artist(instance_id: str, record: JRiverArtistRecord) -> Artist:
    """
    Build a Music Assistant ``Artist`` model from a ``JRiverArtistRecord``.

    :param instance_id: Music Assistant provider instance ID.
    :param record: Aggregated JRiver artist record.
    """
    artist = Artist(
        item_id=record.artist_id,
        provider=instance_id,
        name=record.name,
        provider_mappings={
            ProviderMapping(
                item_id=record.artist_id,
                provider_domain=DOMAIN,
                provider_instance=instance_id,
            )
        },
    )
    if record.artist_id == UNKNOWN_ARTIST:
        artist.mbid = UNKNOWN_ARTIST_ID_MBID
    return artist


def build_album(instance_id: str, record: JRiverAlbumRecord) -> Album:
    """
    Build a Music Assistant ``Album`` model from a ``JRiverAlbumRecord``.

    Uses a compact ``ItemMapping`` for the album artist so multi-item listings
    remain lightweight.

    :param instance_id: Music Assistant provider instance ID.
    :param record: Aggregated JRiver album record.
    """
    name, version = parse_title_and_version(record.name)
    album = Album(
        item_id=record.album_id,
        provider=instance_id,
        name=name,
        version=version,
        year=record.year,
        album_type=AlbumType.COMPILATION if record.is_compilation else AlbumType.ALBUM,
        provider_mappings={
            ProviderMapping(
                item_id=record.album_id,
                provider_domain=DOMAIN,
                provider_instance=instance_id,
            )
        },
    )
    album.artists.append(
        ItemMapping(
            media_type=MediaType.ARTIST,
            item_id=record.artist_id,
            provider=instance_id,
            name=record.artist_name,
        )
    )
    if record.genres:
        album.metadata.genres = set(record.genres)
    if record.image_file_key:
        album.metadata.images = UniqueList(
            [
                MediaItemImage(
                    type=ImageType.THUMB,
                    path=image_path_for_file(record.image_file_key),
                    provider=instance_id,
                    remotely_accessible=False,
                )
            ]
        )
    return album


def build_track(
    instance_id: str,
    record: JRiverTrackRecord,
    *,
    lyrics: str | None = None,
    position: int | None = None,
) -> Track:
    """
    Build a Music Assistant ``Track`` model from a ``JRiverTrackRecord``.

    Uses compact ``ItemMapping`` references for nested artists and album.

    :param instance_id: Music Assistant provider instance ID.
    :param record: Parsed JRiver track record.
    :param lyrics: Optional plain-text lyrics (populated on single-track detail lookups).
    :param position: Optional explicit track position (e.g. 1-based playlist position).
    """
    name, version = parse_title_and_version(record.name)
    track = Track(
        item_id=record.file_key,
        provider=instance_id,
        name=name,
        version=version,
        duration=record.duration,
        disc_number=record.disc_number,
        track_number=record.track_number,
        provider_mappings={
            ProviderMapping(
                item_id=record.file_key,
                provider_domain=DOMAIN,
                provider_instance=instance_id,
                audio_format=record.audio_format,
                available=True,
            )
        },
    )
    if position is not None:
        track.position = position
    elif record.track_number > 0:
        track.position = record.track_number

    for artist_name in record.artists:
        track.artists.append(
            ItemMapping(
                media_type=MediaType.ARTIST,
                item_id=make_artist_id(artist_name),
                provider=instance_id,
                name=artist_name,
            )
        )

    if record.album and record.album_id:
        track.album = ItemMapping(
            media_type=MediaType.ALBUM,
            item_id=record.album_id,
            provider=instance_id,
            name=record.album,
        )

    if record.genres:
        track.metadata.genres = set(record.genres)
    if lyrics:
        track.metadata.lyrics = lyrics
    if record.has_image:
        track.metadata.images = UniqueList(
            [
                MediaItemImage(
                    type=ImageType.THUMB,
                    path=image_path_for_file(record.file_key),
                    provider=instance_id,
                    remotely_accessible=False,
                )
            ]
        )
    if record.rating >= 4:
        track.favorite = True
    return track


def build_playlist(
    instance_id: str,
    info: JRiverPlaylistInfo,
    *,
    can_edit: bool,
) -> Playlist:
    """
    Build a Music Assistant ``Playlist`` model from a ``JRiverPlaylistInfo``.

    :param instance_id: Music Assistant provider instance ID.
    :param info: JRiver playlist metadata entry.
    :param can_edit: Whether the authenticated account can edit regular playlists.
    """
    is_smartlist = info.playlist_type.casefold() == "smartlist"
    return Playlist(
        item_id=info.playlist_id,
        provider=instance_id,
        name=info.name,
        owner="JRiver Media Center",
        is_editable=can_edit and not is_smartlist,
        provider_mappings={
            ProviderMapping(
                item_id=info.playlist_id,
                provider_domain=DOMAIN,
                provider_instance=instance_id,
            )
        },
    )


def is_audio_playlist(
    info: JRiverPlaylistInfo,
    *,
    include_smartlists: bool,
    include_recent_playing_now: bool,
) -> bool:
    """
    Return whether a JRiver playlist entry should be exposed as an audio playlist.

    :param info: JRiver playlist entry from ``Playlists/List``.
    :param include_smartlists: Whether JRiver Smartlists should be included.
    :param include_recent_playing_now: Whether auto-generated Recent Playing Now playlists
        should be included.
    """
    ptype = info.playlist_type.casefold()
    if ptype == "group":
        return False

    path_lower = info.path.casefold()
    name_lower = info.name.casefold()

    if any(path_lower.startswith(prefix) for prefix in NON_AUDIO_PLAYLIST_GROUPS):
        return False

    if not include_recent_playing_now and path_lower.startswith("recent playing now"):
        return False

    if ptype == "smartlist":
        if not include_smartlists:
            return False
        if name_lower in NON_AUDIO_SMARTLIST_NAMES:
            return False
        return not any(name_lower.startswith(prefix) for prefix in NON_AUDIO_SMARTLIST_PREFIXES)

    # Regular playlist: exclude if MediaTypes is populated and lacks Audio.
    if info.media_types:
        return any(mt.casefold() == "audio" for mt in info.media_types)
    # Empty playlists (e.g. newly created) under non-excluded groups are included unless
    # they are built-in empty media buckets.
    return name_lower not in ("loopback", "web media", "radio")


def _as_int(value: Any, *, default: int = 0) -> int:
    """Convert a JSON value to int, returning ``default`` if missing or non-numeric."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if "/" in cleaned:
            cleaned = cleaned.split("/", 1)[0].strip()
        try:
            return int(float(cleaned))
        except ValueError:
            return default
    return default


def _as_optional_int(value: Any) -> int | None:
    """Convert a JSON value to int or None if missing/non-numeric."""
    parsed = _as_int(value, default=-1)
    return parsed if parsed >= 0 else None


def _as_float(value: Any) -> float | None:
    """Convert a JSON value to float or None if missing/non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None
