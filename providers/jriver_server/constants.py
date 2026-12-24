"""Constants for the JRiver Media Center music provider."""

from __future__ import annotations

from typing import Final

DOMAIN: Final[str] = "jriver_server"

CONF_URL: Final[str] = "url"
CONF_ACCESS_KEY: Final[str] = "access_key"
CONF_INCLUDE_SMARTLISTS: Final[str] = "include_smartlists"
CONF_INCLUDE_RECENT_PLAYING_NOW: Final[str] = "include_recent_playing_now"
CONF_REPORT_PLAYS: Final[str] = "report_plays"

DEFAULT_PORT: Final[int] = 52199
REQUEST_TIMEOUT: Final[float] = 15.0
LIBRARY_FETCH_TIMEOUT: Final[float] = 120.0
INDEX_REVISION_TTL: Final[float] = 30.0
PLAYLIST_PAGE_SIZE: Final[int] = 200
PLAYLIST_EDIT_BATCH_SIZE: Final[int] = 100
YIELD_BATCH_SIZE: Final[int] = 250

IMAGE_PATH_PREFIX: Final[str] = "file:"
BROWSE_VIEWS_SUBPATH: Final[str] = "views"
BROWSE_AUDIO_NODE_NAME: Final[str] = "Audio"

# Compact field list requested during full library sync (omits bulky Waveform/Rich Data/Lyrics).
AUDIO_SYNC_FIELDS: Final[str] = (
    "Key,Name,Artist,Album,Album Artist,Track #,Disc #,Genre,Date,"
    "Duration,Bitrate,Sample Rate,Channels,Bit Depth,File Type,Compression,"
    "File Size,Image File,Rating,Number Plays,Volume Level (R128),"
    "Volume Level (ReplayGain),Media Type,Date Imported"
)

# Extended field list used for single-track lookups (includes Lyrics and additional metadata).
TRACK_DETAIL_FIELDS: Final[str] = (
    f"{AUDIO_SYNC_FIELDS},Lyrics,Composer,Comment,Total Discs,Total Tracks,Last Played"
)

# Standard JRiver playlist group prefixes that never contain audio playlists.
NON_AUDIO_PLAYLIST_GROUPS: Final[tuple[str, ...]] = (
    "images\\",
    "video\\",
    "videos\\",
    "television\\",
    "tv\\",
)

# Built-in JRiver Smartlist name prefixes for non-audio media or library maintenance tasks.
NON_AUDIO_SMARTLIST_PREFIXES: Final[tuple[str, ...]] = (
    "image & video",
    "images & video",
    "image --",
    "video --",
    "television --",
    "podcasts -- photo",
    "podcasts -- video",
    "audio -- task --",
    "audio -- missing",
    "audio -- cover art",
)

# Built-in JRiver Smartlist exact names (lowercased) that are non-audio or utility lists.
NON_AUDIO_SMARTLIST_NAMES: Final[frozenset[str]] = frozenset(
    {
        "all files (empty search)",
        "is file linked?",
        "missing",
        "tv",
        "handheld -- 5 gb video (shuffled)",
        "handheld -- 200 most recent photos",
        "handheld -- 500 photos (shuffled)",
    }
)
