"""Constants for the JRiver Media Center player provider."""

from __future__ import annotations

DOMAIN = "jriver_player"

CONF_URL = "url"
CONF_ACCESS_KEY = "access_key"
CONF_INCLUDE_DLNA_ZONES = "include_dlna_zones"
CONF_DSP_PRESETS = "dsp_presets"

DEFAULT_PORT = 52199
REQUEST_TIMEOUT = 10

# Adaptive polling intervals (seconds) for zone state updates.
POLL_INTERVAL_PLAYING = 2
POLL_INTERVAL_IDLE = 10

# Background zone-list refresh interval (seconds) to detect newly added or removed zones.
ZONE_REFRESH_INTERVAL = 60

# MCWS Playback/Info State integer values.
JRIVER_STATE_STOPPED = 0
JRIVER_STATE_PAUSED = 1
JRIVER_STATE_PLAYING = 2
JRIVER_STATE_WAITING = 3

# PlayerOption keys exposed on each JRiver zone player.
OPTION_LOUDNESS = "loudness"
OPTION_ADAPTIVE_VOLUME = "adaptive_volume"
OPTION_AUDIO_DEVICE = "audio_device"

# JRiver DSP/SetAdaptiveVolume strength values and display labels.
ADAPTIVE_VOLUME_MODES: tuple[tuple[int, str], ...] = (
    (0, "Off"),
    (1, "Low"),
    (2, "Night Mode"),
    (3, "High"),
)

# External source identifier when JRiver is playing media not initiated by Music Assistant.
SOURCE_JRIVER_LIBRARY = "jriver_library"
