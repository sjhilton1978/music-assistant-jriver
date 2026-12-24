"""Async client for the JRiver Media Center Web Service (MCWS) v1 API."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlparse
from xml.etree.ElementTree import ParseError

import aiohttp
import defusedxml.ElementTree as DefusedET

from .constants import DEFAULT_PORT, REQUEST_TIMEOUT

if TYPE_CHECKING:
    from collections.abc import Mapping


class JRiverError(Exception):
    """Base exception for JRiver MCWS client errors."""


class JRiverConnectionError(JRiverError):
    """Raised when the JRiver MCWS server cannot be reached or returns an invalid response."""


class JRiverAuthError(JRiverError):
    """Raised when JRiver MCWS authentication fails."""


class JRiverCommandError(JRiverError):
    """Raised when JRiver MCWS rejects a command with a non-OK status."""


@dataclass(frozen=True)
class JRiverServerInfo:
    """Metadata returned by MCWS/v1/Alive."""

    runtime_guid: str
    friendly_name: str
    program_name: str
    program_version: str
    product_version: str
    platform: str
    library_version: str


@dataclass(frozen=True)
class JRiverZone:
    """Single playback zone reported by MCWS/v1/Playback/Zones."""

    zone_id: int
    zone_index: int
    name: str
    guid: str
    is_dlna: bool


@dataclass(frozen=True)
class JRiverPlaybackInfo:
    """Playback status snapshot returned by MCWS/v1/Playback/Info."""

    zone_id: int
    zone_name: str
    state: int
    status: str
    position_ms: int
    duration_ms: int
    volume: float | None
    volume_display: str
    file_key: int
    next_file_key: int
    playing_now_position: int
    playing_now_tracks: int
    playing_now_change_counter: int
    filename: str
    artist: str
    album: str
    name: str
    image_url: str
    sample_rate: int
    bit_depth: int
    bitrate: int
    channels: int
    linked_zones: tuple[str, ...]

    @property
    def is_muted(self) -> bool:
        """Return whether ``VolumeDisplay`` indicates the zone is muted."""
        return "muted" in self.volume_display.lower()


@dataclass(frozen=True)
class JRiverAudioDevice:
    """Audio output device entry reported by MCWS/v1/Configuration/Audio/ListDevices."""

    index: int
    name: str
    plugin: str

    @property
    def display_name(self) -> str:
        """Return a human-readable label for this audio output device."""
        if self.name and self.plugin and self.plugin not in self.name:
            return f"{self.name} ({self.plugin})"
        return self.name or self.plugin or f"Device {self.index}"


def normalize_server_url(raw_url: str) -> str:
    """
    Normalize a user-supplied JRiver server address into a base HTTP(S) URL.

    Accepts bare hostnames/IPs, ``host:port``, or full ``http(s)://`` URLs,
    defaulting the scheme to ``http`` and the port to ``52199`` when omitted
    from a schemeless address.

    :param raw_url: Raw URL, hostname, or IP address from user configuration.
    :raises ValueError: If the address does not contain a valid hostname.
    """
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Empty JRiver server address")
    if "://" not in cleaned:
        parsed = urlparse(f"http://{cleaned.rstrip('/')}")
        if not parsed.hostname:
            raise ValueError(f"Invalid JRiver server address: {raw_url}")
        if parsed.port is None:
            host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
            return f"http://{host}:{DEFAULT_PORT}"
        return f"http://{parsed.netloc}".rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid JRiver server URL: {raw_url}")
    # Strip trailing /MCWS or /MCWS/v1 if the user pasted the API path directly.
    path = parsed.path.rstrip("/")
    for suffix in ("/MCWS/v1", "/MCWS"):
        if path.lower().endswith(suffix.lower()):
            path = path[: -len(suffix)]
            break
    return f"{parsed.scheme}://{parsed.netloc}{path}".rstrip("/")


def parse_mcws_xml(xml_text: str) -> dict[str, str]:
    """
    Parse a standard MCWS XML ``<Response>`` payload into a key-value dict.

    :param xml_text: Raw XML response body from JRiver MCWS.
    :raises JRiverConnectionError: If the XML cannot be parsed.
    :raises JRiverCommandError: If the MCWS response status is not ``OK``.
    """
    try:
        root = DefusedET.fromstring(xml_text)
    except ParseError as err:
        raise JRiverConnectionError(f"Invalid XML response from JRiver MCWS: {err}") from err

    status = root.attrib.get("Status", "")
    items = {
        element.attrib["Name"]: (element.text or "")
        for element in root.findall("Item")
        if "Name" in element.attrib
    }
    if status and status.upper() != "OK":
        detail = items.get("Information") or items.get("Error") or status
        raise JRiverCommandError(f"JRiver MCWS error ({status}): {detail}")
    return items


def parse_server_info(items: Mapping[str, str]) -> JRiverServerInfo:
    """
    Parse ``MCWS/v1/Alive`` items into a :class:`JRiverServerInfo`.

    :param items: Parsed MCWS key-value response items.
    """
    return JRiverServerInfo(
        runtime_guid=items.get("RuntimeGUID", ""),
        friendly_name=items.get("FriendlyName", "") or "JRiver Media Center",
        program_name=items.get("ProgramName", "") or "JRiver Media Center",
        program_version=items.get("ProgramVersion", ""),
        product_version=items.get("ProductVersion", ""),
        platform=items.get("Platform", ""),
        library_version=items.get("LibraryVersion", ""),
    )


def parse_zones(items: Mapping[str, str]) -> list[JRiverZone]:
    """
    Parse ``MCWS/v1/Playback/Zones`` items into a list of :class:`JRiverZone`.

    :param items: Parsed MCWS key-value response items.
    """
    count = _safe_int(items.get("NumberZones"), 0)
    zones: list[JRiverZone] = []
    for idx in range(count):
        zone_id_raw = items.get(f"ZoneID{idx}")
        if zone_id_raw is None:
            continue
        zone_id = _safe_int(zone_id_raw, idx)
        name = items.get(f"ZoneName{idx}", "") or f"Zone {zone_id}"
        guid = items.get(f"ZoneGUID{idx}", "")
        is_dlna = items.get(f"ZoneDLNA{idx}", "0") == "1"
        zones.append(
            JRiverZone(
                zone_id=zone_id,
                zone_index=idx,
                name=name,
                guid=guid,
                is_dlna=is_dlna,
            )
        )
    return zones


def parse_playback_info(items: Mapping[str, str], fallback_zone_id: int) -> JRiverPlaybackInfo:
    """
    Parse ``MCWS/v1/Playback/Info`` items into a :class:`JRiverPlaybackInfo`.

    :param items: Parsed MCWS key-value response items.
    :param fallback_zone_id: Zone ID to use if ``ZoneID`` is absent in the response.
    """
    linked_raw = items.get("LinkedZones", "")
    linked_zones = tuple(name.strip() for name in linked_raw.split(";") if name.strip())
    return JRiverPlaybackInfo(
        zone_id=_safe_int(items.get("ZoneID"), fallback_zone_id),
        zone_name=items.get("ZoneName", ""),
        state=_safe_int(items.get("State"), 0),
        status=items.get("Status", ""),
        position_ms=_safe_int(items.get("PositionMS"), 0),
        duration_ms=_safe_int(items.get("DurationMS"), 0),
        volume=_safe_float(items.get("Volume")),
        volume_display=items.get("VolumeDisplay", ""),
        file_key=_safe_int(items.get("FileKey"), -1),
        next_file_key=_safe_int(items.get("NextFileKey"), -1),
        playing_now_position=_safe_int(items.get("PlayingNowPosition"), 0),
        playing_now_tracks=_safe_int(items.get("PlayingNowTracks"), 0),
        playing_now_change_counter=_safe_int(items.get("PlayingNowChangeCounter"), 0),
        filename=items.get("Filename", ""),
        artist=items.get("Artist", ""),
        album=items.get("Album", ""),
        name=items.get("Name", ""),
        image_url=items.get("ImageURL", ""),
        sample_rate=_safe_int(items.get("SampleRate"), 0),
        bit_depth=_safe_int(items.get("Bitdepth"), 0),
        bitrate=_safe_int(items.get("Bitrate"), 0),
        channels=_safe_int(items.get("Channels"), 0),
        linked_zones=linked_zones,
    )


def parse_audio_devices(items: Mapping[str, str]) -> list[JRiverAudioDevice]:
    """
    Parse ``MCWS/v1/Configuration/Audio/ListDevices`` items into audio devices.

    :param items: Parsed MCWS key-value response items.
    """
    count = _safe_int(items.get("NumberDevices"), 0)
    return [
        JRiverAudioDevice(
            index=idx,
            name=items.get(f"DeviceName{idx}", ""),
            plugin=items.get(f"DevicePlugin{idx}", ""),
        )
        for idx in range(count)
    ]


class JRiverClient:
    """Async client for JRiver Media Center's MCWS v1 HTTP API."""

    def __init__(
        self,
        base_url: str,
        http_session: aiohttp.ClientSession,
        *,
        username: str | None = None,
        password: str | None = None,
        access_key: str | None = None,
        timeout: int = REQUEST_TIMEOUT,
    ) -> None:
        """
        Initialize the JRiver MCWS client.

        :param base_url: Normalized base URL of the JRiver server (without ``/MCWS/v1``).
        :param http_session: Shared aiohttp ClientSession owned by Music Assistant.
        :param username: Optional Media Network username for HTTP Basic authentication.
        :param password: Optional Media Network password for HTTP Basic authentication.
        :param access_key: Optional MCWS token or Access Key.
        :param timeout: Request timeout in seconds.
        """
        self._base_url = base_url.rstrip("/")
        self._session = http_session
        self._username = username or None
        self._password = password or ""
        self._access_key = access_key or None
        self._token: str | None = None
        self._timeout = aiohttp.ClientTimeout(total=timeout)

    @property
    def base_url(self) -> str:
        """Return the base URL of the JRiver MCWS server."""
        return self._base_url

    def build_media_url(self, relative_path: str) -> str:
        """
        Build an absolute URL for a relative MCWS resource path (such as artwork).

        :param relative_path: Relative path returned by MCWS (e.g. ``MCWS/v1/File/GetImage?...``).
        """
        if not relative_path:
            return ""
        if relative_path.startswith(("http://", "https://")):
            return relative_path
        return f"{self._base_url}/{relative_path.lstrip('/')}"

    async def alive(self) -> JRiverServerInfo:
        """Query server liveness and version metadata."""
        items = await self._request("Alive")
        return parse_server_info(items)

    async def authenticate(self) -> str:
        """
        Verify credentials with MCWS and cache the returned session token.

        :return: The session token issued by JRiver MCWS.
        :raises JRiverAuthError: If credentials are invalid or access is denied.
        """
        items = await self._request("Authenticate", use_token=False)
        token = items.get("Token", "")
        if token:
            self._token = token
        return token

    async def get_zones(self, *, include_hidden: bool = False) -> list[JRiverZone]:
        """
        Return all playback zones configured on the JRiver server.

        :param include_hidden: Whether to include hidden zones.
        """
        params: dict[str, str] = {}
        if include_hidden:
            params["Hidden"] = "1"
        items = await self._request("Playback/Zones", params=params)
        return parse_zones(items)

    async def get_playback_info(self, zone_id: int) -> JRiverPlaybackInfo:
        """
        Fetch playback status, position, volume, metadata, and link state for a zone.

        :param zone_id: Target JRiver zone ID.
        """
        items = await self._request(
            "Playback/Info",
            params={"Zone": str(zone_id), "ZoneType": "ID", "Fields": "Filename"},
        )
        return parse_playback_info(items, fallback_zone_id=zone_id)

    async def set_mute(self, zone_id: int, muted: bool) -> bool:
        """
        Set the mute state of the given zone.

        :param zone_id: Target JRiver zone ID.
        :param muted: True to mute, False to unmute.
        """
        items = await self._request(
            "Playback/Mute",
            params={"Zone": str(zone_id), "ZoneType": "ID", "Set": "1" if muted else "0"},
        )
        return items.get("State", "1" if muted else "0") == "1"

    async def get_volume(self, zone_id: int) -> float | None:
        """
        Return the current volume level (0.0 to 1.0) of the given zone.

        :param zone_id: Target JRiver zone ID.
        """
        items = await self._request(
            "Playback/Volume",
            params={"Zone": str(zone_id), "ZoneType": "ID"},
        )
        return _safe_float(items.get("Level"))

    async def set_volume(self, zone_id: int, level: float) -> float | None:
        """
        Set the volume level (0.0 to 1.0) of the given zone.

        :param zone_id: Target JRiver zone ID.
        :param level: Target volume level clamped to ``[0.0, 1.0]``.
        """
        clamped = max(0.0, min(1.0, level))
        items = await self._request(
            "Playback/Volume",
            params={"Zone": str(zone_id), "ZoneType": "ID", "Level": f"{clamped:.4f}"},
        )
        return _safe_float(items.get("Level"))

    async def play(self, zone_id: int) -> None:
        """
        Start playback on the given zone.

        :param zone_id: Target JRiver zone ID.
        """
        await self._request(
            "Playback/Play",
            params={"Zone": str(zone_id), "ZoneType": "ID", "NoUI": "1"},
        )

    async def pause(self, zone_id: int, *, paused: bool = True) -> None:
        """
        Set the pause state of the given zone.

        :param zone_id: Target JRiver zone ID.
        :param paused: True to pause, False to unpause.
        """
        await self._request(
            "Playback/Pause",
            params={
                "Zone": str(zone_id),
                "ZoneType": "ID",
                "State": "1" if paused else "0",
            },
        )

    async def stop(self, zone_id: int) -> None:
        """
        Stop playback on the given zone.

        :param zone_id: Target JRiver zone ID.
        """
        await self._request(
            "Playback/Stop",
            params={"Zone": str(zone_id), "ZoneType": "ID"},
        )

    async def next_track(self, zone_id: int) -> None:
        """
        Advance to the next track in Playing Now on the given zone.

        :param zone_id: Target JRiver zone ID.
        """
        await self._request(
            "Playback/Next",
            params={"Zone": str(zone_id), "ZoneType": "ID"},
        )

    async def previous_track(self, zone_id: int) -> None:
        """
        Jump to the previous track in Playing Now on the given zone.

        :param zone_id: Target JRiver zone ID.
        """
        await self._request(
            "Playback/Previous",
            params={"Zone": str(zone_id), "ZoneType": "ID"},
        )

    async def set_position(self, zone_id: int, position_ms: int) -> int:
        """
        Seek to an absolute playback position in milliseconds.

        :param zone_id: Target JRiver zone ID.
        :param position_ms: Target position in milliseconds.
        :return: Resulting position reported by JRiver in milliseconds.
        """
        items = await self._request(
            "Playback/Position",
            params={
                "Zone": str(zone_id),
                "ZoneType": "ID",
                "Position": str(max(0, position_ms)),
                "Mode": "ms",
            },
        )
        return _safe_int(items.get("Position"), position_ms)

    async def clear_playlist(self, zone_id: int) -> None:
        """
        Clear the Playing Now playlist and stop playback on the given zone.

        :param zone_id: Target JRiver zone ID.
        """
        await self._request(
            "Playback/ClearPlaylist",
            params={"Zone": str(zone_id), "ZoneType": "ID"},
        )

    async def play_by_filename(
        self,
        zone_id: int,
        filenames: list[str],
        *,
        location: str = "End",
    ) -> None:
        """
        Play or enqueue one or more filenames or HTTP stream URLs on a zone.

        :param zone_id: Target JRiver zone ID.
        :param filenames: List of file paths or stream URLs (joined with ``|``).
        :param location: Insertion mode (``End``, ``Next``, or 0-based index).
        """
        await self._request(
            "Playback/PlayByFilename",
            params={
                "Zone": str(zone_id),
                "ZoneType": "ID",
                "Filenames": "|".join(filenames),
                "Location": location,
                "NoUI": "1",
            },
        )

    async def edit_playlist_remove(self, zone_id: int, source_index: int) -> None:
        """
        Remove the entry at ``source_index`` from the zone's Playing Now playlist.

        :param zone_id: Target JRiver zone ID.
        :param source_index: Zero-based index of the item to remove.
        """
        await self._request(
            "Playback/EditPlaylist",
            params={
                "Zone": str(zone_id),
                "ZoneType": "ID",
                "Action": "Remove",
                "Source": str(source_index),
            },
        )

    async def set_file_info(
        self,
        file_ref: str,
        fields: Mapping[str, str],
        *,
        file_type: str = "Filename",
        dirty: bool = False,
    ) -> None:
        """
        Set metadata fields on a JRiver Playing Now or library item.

        Uses RFC 4180 CSV lists so field values containing commas or quotes
        are preserved cleanly.

        :param file_ref: File key or filename/URL identifying the item.
        :param fields: Mapping of JRiver field names (e.g. ``Name``, ``Artist``,
            ``Album``, ``Image File``) to their values.
        :param file_type: Identifier type passed to ``FileType`` (``Filename`` or ``Key``).
        :param dirty: Whether JRiver should mark the item dirty for tag writing.
        """
        if not fields:
            return
        field_names = list(fields.keys())
        field_values = [fields[name] for name in field_names]
        await self._request(
            "File/SetInfo",
            params={
                "File": file_ref,
                "FileType": file_type,
                "Field": _encode_csv_row(field_names),
                "Value": _encode_csv_row(field_values),
                "List": "CSV",
                "Dirty": "1" if dirty else "0",
            },
        )

    async def link_zones(self, zone1_id: int, zone2_id: int) -> None:
        """
        Link two JRiver zones together for synchronized multi-room playback.

        :param zone1_id: Primary (leader) zone ID.
        :param zone2_id: Zone ID to link with the primary zone.
        """
        await self._request(
            "Playback/LinkZones",
            params={
                "Zone1": str(zone1_id),
                "ZoneType1": "ID",
                "Zone2": str(zone2_id),
                "ZoneType2": "ID",
            },
        )

    async def unlink_zone(self, zone_id: int) -> None:
        """
        Unlink a zone from its linked-zone group.

        :param zone_id: Target JRiver zone ID to unlink.
        """
        await self._request(
            "Playback/UnlinkZones",
            params={"Zone": str(zone_id), "ZoneType": "ID"},
        )

    async def load_dsp_preset(self, zone_id: int, preset_name: str) -> None:
        """
        Load a saved DSP Studio preset on the given zone.

        :param zone_id: Target JRiver zone ID.
        :param preset_name: Name of the saved JRiver DSP preset.
        """
        await self._request(
            "Playback/LoadDSPPreset",
            params={
                "Zone": str(zone_id),
                "ZoneType": "ID",
                "Name": preset_name,
            },
        )

    async def get_loudness(self, zone_id: int) -> bool:
        """
        Return whether DSP Loudness is enabled on the given zone.

        :param zone_id: Target JRiver zone ID.
        """
        items = await self._request(
            "DSP/Loudness",
            params={"Zone": str(zone_id), "ZoneType": "ID"},
        )
        return items.get("Current", "0") == "1"

    async def set_loudness(self, zone_id: int, enabled: bool) -> bool:
        """
        Enable or disable DSP Loudness on the given zone.

        :param zone_id: Target JRiver zone ID.
        :param enabled: True to enable loudness, False to disable.
        """
        items = await self._request(
            "DSP/Loudness",
            params={
                "Zone": str(zone_id),
                "ZoneType": "ID",
                "Set": "1" if enabled else "0",
            },
        )
        return items.get("Current", "1" if enabled else "0") == "1"

    async def set_adaptive_volume(self, zone_id: int, strength: int) -> None:
        """
        Set the DSP Adaptive Volume strength on the given zone.

        :param zone_id: Target JRiver zone ID.
        :param strength: Strength level (0=Off, 1=Low, 2=Night Mode, 3=High).
        """
        await self._request(
            "DSP/SetAdaptiveVolume",
            params={
                "Zone": str(zone_id),
                "ZoneType": "ID",
                "Strength": str(max(0, min(3, strength))),
            },
        )

    async def list_audio_devices(self) -> list[JRiverAudioDevice]:
        """Return the available local audio output devices on the JRiver server."""
        items = await self._request("Configuration/Audio/ListDevices")
        return parse_audio_devices(items)

    async def get_audio_device(self, zone_id: int) -> int | None:
        """
        Return the active audio output device index for the given zone.

        :param zone_id: Target JRiver zone ID.
        """
        items = await self._request(
            "Configuration/Audio/GetDevice",
            params={"Zone": str(zone_id), "ZoneType": "ID"},
        )
        raw_index = items.get("DeviceIndex")
        return _safe_int(raw_index, -1) if raw_index is not None else None

    async def set_audio_device(self, zone_id: int, device_index: int) -> None:
        """
        Switch the active audio output device for the given zone.

        :param zone_id: Target JRiver zone ID.
        :param device_index: Index of the audio device from ``list_audio_devices``.
        """
        await self._request(
            "Configuration/Audio/SetDevice",
            params={
                "Zone": str(zone_id),
                "ZoneType": "ID",
                "DeviceIndex": str(device_index),
            },
        )

    async def _request(
        self,
        endpoint: str,
        params: Mapping[str, str] | None = None,
        *,
        use_token: bool = True,
        _retry_auth: bool = True,
    ) -> dict[str, str]:
        """Execute an HTTP GET against ``/MCWS/v1/<endpoint>`` and parse its XML response."""
        url = f"{self._base_url}/MCWS/v1/{endpoint.lstrip('/')}"
        query: dict[str, str] = dict(params) if params else {}
        headers: dict[str, str] = {}

        if use_token and self._token:
            query["Token"] = self._token
        elif self._username:
            headers["Authorization"] = aiohttp.encode_basic_auth(self._username, self._password)
        elif self._access_key:
            query["Token"] = self._access_key

        try:
            async with self._session.get(
                url,
                params=query,
                headers=headers,
                timeout=self._timeout,
            ) as response:
                if response.status in (401, 403):
                    # If a cached session token expired and Basic Auth credentials are available,
                    # clear the token and retry once after re-authenticating.
                    if _retry_auth and use_token and self._token and self._username:
                        self._token = None
                        await self.authenticate()
                        return await self._request(
                            endpoint, params=params, use_token=True, _retry_auth=False
                        )
                    raise JRiverAuthError(
                        f"Authentication failed for JRiver MCWS ({response.status})"
                    )
                if response.status >= 400:
                    raise JRiverConnectionError(
                        f"JRiver MCWS HTTP {response.status} for {endpoint}"
                    )
                body = await response.text()
        except (aiohttp.ClientError, TimeoutError) as err:
            raise JRiverConnectionError(
                f"Failed to communicate with JRiver MCWS at {self._base_url}: {err}"
            ) from err

        return parse_mcws_xml(body)


def _encode_csv_row(values: list[str]) -> str:
    """Encode a sequence of strings as a single RFC 4180 CSV row without trailing newline."""
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow(values)
    return buf.getvalue()


def _safe_int(value: str | None, default: int = 0) -> int:
    """Parse an integer string, returning ``default`` if absent or non-numeric."""
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except ValueError:
        return default


def _safe_float(value: str | None) -> float | None:
    """Parse a float string, returning ``None`` if absent or non-numeric."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None
