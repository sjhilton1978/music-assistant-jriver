"""Async MCWS v1 library client for the JRiver Media Center music provider."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode, urlparse
from xml.etree.ElementTree import ParseError

import aiohttp
import defusedxml.ElementTree as DefusedET

from .constants import (
    AUDIO_SYNC_FIELDS,
    DEFAULT_PORT,
    LIBRARY_FETCH_TIMEOUT,
    PLAYLIST_EDIT_BATCH_SIZE,
    REQUEST_TIMEOUT,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class JRiverError(Exception):
    """Base exception for JRiver MCWS library client errors."""


class JRiverConnectionError(JRiverError):
    """Raised when the JRiver MCWS server cannot be reached or returns an invalid response."""


class JRiverAuthError(JRiverError):
    """Raised when JRiver MCWS authentication fails."""


class JRiverCommandError(JRiverError):
    """Raised when JRiver MCWS rejects a command with a non-OK status."""


class JRiverNotFoundError(JRiverError):
    """Raised when a requested JRiver library item does not exist."""


@dataclass(frozen=True, slots=True)
class JRiverServerInfo:
    """Metadata returned by MCWS/v1/Alive."""

    runtime_guid: str
    friendly_name: str
    program_name: str
    program_version: str
    product_version: str
    platform: str
    library_version: str


@dataclass(frozen=True, slots=True)
class JRiverLibraryRevision:
    """Library revision counters returned by MCWS/v1/Library/GetRevision."""

    master: str
    sync: str
    library_startup: str

    @property
    def key(self) -> str:
        """Return a composite revision key that changes whenever the library changes."""
        return f"{self.library_startup}:{self.master}"


@dataclass(frozen=True, slots=True)
class JRiverPlaylistInfo:
    """Playlist entry returned by MCWS/v1/Playlists/List."""

    playlist_id: str
    name: str
    path: str
    playlist_type: str
    media_types: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class JRiverBrowseNode:
    """Browse hierarchy node returned by MCWS/v1/Browse/Children."""

    node_id: str
    name: str
    node_type: str
    scheme_id: str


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
        candidate = cleaned.rstrip("/")
        if candidate.count(":") >= 2 and not candidate.startswith("["):
            candidate = f"[{candidate}]"
        parsed = urlparse(f"http://{candidate}")
        if not parsed.hostname:
            raise ValueError(f"Invalid JRiver server address: {raw_url}")
        if parsed.port is None:
            host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
            return f"http://{host}:{DEFAULT_PORT}"
        return f"http://{parsed.netloc}".rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid JRiver server URL: {raw_url}")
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
    :raises JRiverCommandError: If the response ``Status`` attribute is not ``OK``.
    """
    try:
        root = DefusedET.fromstring(xml_text)
    except ParseError as err:
        raise JRiverConnectionError(f"Invalid XML from JRiver MCWS: {err}") from err
    status = root.attrib.get("Status", "")
    if status.upper() != "OK":
        detail = ""
        for item in root.findall("Item"):
            if item.attrib.get("Name") in ("Information", "Error", "Message") and item.text:
                detail = item.text.strip()
                break
        msg = f"JRiver MCWS returned status {status or 'unknown'}"
        if detail:
            msg = f"{msg}: {detail}"
        raise JRiverCommandError(msg)
    return {
        name: (item.text or "")
        for item in root.findall("Item")
        if (name := item.attrib.get("Name")) is not None
    }


def parse_playlists_xml(xml_text: str) -> list[JRiverPlaylistInfo]:
    """
    Parse an MCWS ``Playlists/List`` XML payload into structured playlist records.

    :param xml_text: Raw XML response body from ``MCWS/v1/Playlists/List``.
    :raises JRiverConnectionError: If the XML cannot be parsed.
    :raises JRiverCommandError: If the response status is not ``OK``.
    """
    try:
        root = DefusedET.fromstring(xml_text)
    except ParseError as err:
        raise JRiverConnectionError(f"Invalid playlists XML from JRiver MCWS: {err}") from err
    status = root.attrib.get("Status", "")
    if status.upper() != "OK":
        raise JRiverCommandError(
            f"JRiver MCWS Playlists/List returned status {status or 'unknown'}"
        )
    playlists: list[JRiverPlaylistInfo] = []
    for item in root.findall("Item"):
        fields = {
            name: (field.text or "").strip()
            for field in item.findall("Field")
            if (name := field.attrib.get("Name")) is not None
        }
        playlist_id = fields.get("ID", "")
        if not playlist_id:
            continue
        raw_media_types = fields.get("MediaTypes", "")
        media_types = tuple(part.strip() for part in raw_media_types.split(",") if part.strip())
        playlists.append(
            JRiverPlaylistInfo(
                playlist_id=playlist_id,
                name=fields.get("Name", "") or playlist_id,
                path=fields.get("Path", ""),
                playlist_type=fields.get("Type", ""),
                media_types=media_types,
            )
        )
    return playlists


def parse_browse_children_xml(xml_text: str) -> list[JRiverBrowseNode]:
    """
    Parse an MCWS ``Browse/Children`` XML payload into structured browse nodes.

    :param xml_text: Raw XML response body from ``MCWS/v1/Browse/Children``.
    :raises JRiverConnectionError: If the XML cannot be parsed.
    :raises JRiverCommandError: If the response status is not ``OK``.
    """
    try:
        root = DefusedET.fromstring(xml_text)
    except ParseError as err:
        raise JRiverConnectionError(f"Invalid browse XML from JRiver MCWS: {err}") from err
    status = root.attrib.get("Status", "")
    if status.upper() != "OK":
        raise JRiverCommandError(
            f"JRiver MCWS Browse/Children returned status {status or 'unknown'}"
        )
    nodes: list[JRiverBrowseNode] = []
    for item in root.findall("Item"):
        node_id = (item.text or "").strip()
        name = item.attrib.get("Name", "").strip()
        if not node_id or not name:
            continue
        nodes.append(
            JRiverBrowseNode(
                node_id=node_id,
                name=name,
                node_type=item.attrib.get("Type", ""),
                scheme_id=item.attrib.get("SchemeID", ""),
            )
        )
    return nodes


class JRiverLibraryClient:
    """Async client for JRiver Media Center Web Service (MCWS) v1 library endpoints."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
        *,
        username: str | None = None,
        password: str | None = None,
        access_key: str | None = None,
        timeout: float = REQUEST_TIMEOUT,
    ) -> None:
        """
        Initialize the JRiver MCWS library client.

        :param session: Shared ``aiohttp.ClientSession`` managed by Music Assistant.
        :param base_url: Normalized base URL of the JRiver MCWS server.
        :param username: Optional Media Network username.
        :param password: Optional Media Network password.
        :param access_key: Optional MCWS token or Access Key.
        :param timeout: Default request timeout in seconds.
        """
        self._session = session
        self._base_url = normalize_server_url(base_url)
        self._username = username or None
        self._password = password or None
        self._access_key = access_key or None
        self._timeout = timeout
        self._token: str | None = self._access_key
        self._read_only: bool = False

    @property
    def base_url(self) -> str:
        """Return the normalized base URL of the JRiver server."""
        return self._base_url

    @property
    def read_only(self) -> bool:
        """Return whether the authenticated JRiver account is read-only."""
        return self._read_only

    @property
    def has_credentials(self) -> bool:
        """Return whether any authentication credentials are configured."""
        return bool(self._username or self._access_key)

    async def alive(self) -> JRiverServerInfo:
        """Call ``MCWS/v1/Alive`` and return server metadata."""
        data = await self._request_xml("Alive", use_auth=False)
        return JRiverServerInfo(
            runtime_guid=data.get("RuntimeGUID", ""),
            friendly_name=data.get("FriendlyName", ""),
            program_name=data.get("ProgramName", ""),
            program_version=data.get("ProgramVersion", ""),
            product_version=data.get("ProductVersion", ""),
            platform=data.get("Platform", ""),
            library_version=data.get("LibraryVersion", ""),
        )

    async def authenticate(self) -> tuple[str | None, bool]:
        """
        Authenticate with JRiver MCWS via ``Authenticate`` and cache the session token.

        When no username/password is configured, validates an optional Access Key or
        unauthenticated access via ``Library/GetRevision``.

        :return: Tuple of ``(token, read_only)``.
        :raises JRiverAuthError: If credentials are rejected.
        """
        if self._username:
            headers = {
                "Authorization": aiohttp.encode_basic_auth(self._username, self._password or "")
            }
            data = await self._request_xml(
                "Authenticate",
                use_auth=False,
                extra_headers=headers,
            )
            token = data.get("Token") or None
            if token:
                self._token = token
            self._read_only = data.get("ReadOnly", "0") == "1"
            return self._token, self._read_only

        # Access key or unauthenticated LAN mode: verify access via Library/GetRevision.
        await self.get_library_revision()
        self._read_only = False
        return self._token, self._read_only

    async def ensure_token(self) -> str | None:
        """Return a valid MCWS token if authentication is configured, minting one if needed."""
        if self._token:
            return self._token
        if self._username:
            token, _ = await self.authenticate()
            return token
        return None

    async def get_library_revision(self) -> JRiverLibraryRevision:
        """Fetch library revision counters via ``MCWS/v1/Library/GetRevision``."""
        data = await self._request_xml("Library/GetRevision")
        return JRiverLibraryRevision(
            master=data.get("Master", "0"),
            sync=data.get("Sync", "0"),
            library_startup=data.get("LibraryStartup", "0"),
        )

    async def search_files(
        self,
        query: str,
        *,
        fields: str = AUDIO_SYNC_FIELDS,
        limit: int | None = None,
        timeout: float = LIBRARY_FETCH_TIMEOUT,
    ) -> list[dict[str, Any]]:
        """
        Query JRiver library files as JSON via ``MCWS/v1/Files/Search``.

        :param query: JRiver search expression (e.g. ``[Media Type]=[Audio]``).
        :param fields: Comma-delimited list of JRiver field names to return.
        :param limit: Optional maximum number of results.
        :param timeout: Request timeout in seconds.
        """
        params: dict[str, str] = {
            "Query": query,
            "Action": "JSON",
            "Fields": fields,
        }
        if limit is not None:
            params["Limit"] = str(limit)
        return await self._request_json_list("Files/Search", params=params, timeout=timeout)

    async def get_file_info(
        self,
        file_key: str,
        *,
        fields: str = AUDIO_SYNC_FIELDS,
    ) -> dict[str, Any]:
        """
        Fetch metadata for a single file key via ``MCWS/v1/File/GetInfo``.

        :param file_key: JRiver numeric file key.
        :param fields: Comma-delimited list of JRiver field names to return.
        :raises JRiverNotFoundError: If the file key does not exist in JRiver.
        """
        params = {
            "File": file_key,
            "FileType": "Key",
            "Action": "JSON",
            "Fields": fields,
        }
        try:
            items = await self._request_json_list("File/GetInfo", params=params)
        except JRiverCommandError as err:
            raise JRiverNotFoundError(f"JRiver file {file_key} not found") from err
        if not items:
            raise JRiverNotFoundError(f"JRiver file {file_key} not found")
        return items[0]

    async def get_playlists(self) -> list[JRiverPlaylistInfo]:
        """Fetch all playlists, Smartlists, and groups via ``MCWS/v1/Playlists/List``."""
        xml_text = await self._request_text(
            "Playlists/List",
            params={"IncludeMediaTypes": "1"},
        )
        return parse_playlists_xml(xml_text)

    async def get_playlist_files(
        self,
        playlist_id: str,
        *,
        fields: str = AUDIO_SYNC_FIELDS,
    ) -> list[dict[str, Any]]:
        """
        Fetch files in a playlist or Smartlist via ``MCWS/v1/Playlist/Files``.

        :param playlist_id: JRiver playlist ID.
        :param fields: Comma-delimited list of JRiver field names to return.
        :raises JRiverNotFoundError: If the playlist does not exist.
        """
        params = {
            "Playlist": playlist_id,
            "PlaylistType": "ID",
            "Action": "JSON",
            "Fields": fields,
        }
        try:
            return await self._request_json_list(
                "Playlist/Files",
                params=params,
                timeout=LIBRARY_FETCH_TIMEOUT,
            )
        except JRiverCommandError as err:
            raise JRiverNotFoundError(f"JRiver playlist {playlist_id} not found") from err

    async def create_playlist(self, name: str) -> str:
        """
        Create a new regular playlist via ``MCWS/v1/Playlists/Add``.

        :param name: Playlist name or backslash-delimited path.
        :return: The newly created JRiver playlist ID.
        """
        data = await self._request_xml(
            "Playlists/Add",
            params={
                "Type": "Playlist",
                "Path": name,
                "CreateMode": "Rename",
            },
        )
        playlist_id = data.get("PlaylistID", "").strip()
        if not playlist_id:
            raise JRiverCommandError("JRiver Playlists/Add did not return a PlaylistID")
        return playlist_id

    async def add_playlist_files(self, playlist_id: str, file_keys: Sequence[str]) -> None:
        """
        Append file keys to a regular playlist via ``MCWS/v1/Playlist/AddFiles``.

        :param playlist_id: JRiver playlist ID.
        :param file_keys: File keys to append in order.
        """
        for batch in batched(file_keys, PLAYLIST_EDIT_BATCH_SIZE, strict=False):
            await self._request_xml(
                "Playlist/AddFiles",
                params={
                    "Playlist": playlist_id,
                    "PlaylistType": "ID",
                    "Keys": ",".join(batch),
                },
            )

    async def remove_playlist_files(self, playlist_id: str, file_keys: Sequence[str]) -> None:
        """
        Remove file keys from a regular playlist via ``MCWS/v1/Playlist/RemoveFiles``.

        :param playlist_id: JRiver playlist ID.
        :param file_keys: File keys to remove.
        """
        for batch in batched(file_keys, PLAYLIST_EDIT_BATCH_SIZE, strict=False):
            await self._request_xml(
                "Playlist/RemoveFiles",
                params={
                    "Playlist": playlist_id,
                    "PlaylistType": "ID",
                    "Keys": ",".join(batch),
                },
            )

    async def move_playlist_file(self, playlist_id: str, file_key: str, new_index: int) -> None:
        """
        Move a file within a playlist via ``MCWS/v1/Playlist/MoveFile``.

        :param playlist_id: JRiver playlist ID.
        :param file_key: File key to move.
        :param new_index: Zero-based target index in the playlist.
        """
        await self._request_xml(
            "Playlist/MoveFile",
            params={
                "Playlist": playlist_id,
                "PlaylistType": "ID",
                "File": file_key,
                "FileType": "Key",
                "NewIndex": str(new_index),
            },
        )

    async def mark_played(self, file_key: str) -> None:
        """
        Update play count and last-played timestamp via ``MCWS/v1/File/Played``.

        :param file_key: JRiver file key.
        """
        await self._request_xml(
            "File/Played",
            params={"File": file_key, "FileType": "Key"},
        )

    async def get_browse_children(self, node_id: str | None = None) -> list[JRiverBrowseNode]:
        """
        Fetch child nodes of a JRiver Browse view via ``MCWS/v1/Browse/Children``.

        :param node_id: Parent browse node ID, or None for the root view.
        """
        params: dict[str, str] = {"ErrorOnMissing": "1"}
        if node_id is not None:
            params["ID"] = node_id
        xml_text = await self._request_text("Browse/Children", params=params)
        return parse_browse_children_xml(xml_text)

    async def get_browse_files(
        self,
        node_id: str,
        *,
        fields: str = AUDIO_SYNC_FIELDS,
    ) -> list[dict[str, Any]]:
        """
        Fetch files belonging to a JRiver Browse node via ``MCWS/v1/Browse/Files``.

        :param node_id: Browse node ID.
        :param fields: Comma-delimited list of JRiver field names to return.
        """
        return await self._request_json_list(
            "Browse/Files",
            params={"ID": node_id, "Action": "JSON", "Fields": fields},
            timeout=LIBRARY_FETCH_TIMEOUT,
        )

    async def get_image(self, file_key: str) -> bytes | None:
        """
        Fetch full-resolution cover art bytes for a file key via ``MCWS/v1/File/GetImage``.

        :param file_key: JRiver numeric file key.
        :return: Raw image bytes, or None if no artwork is available.
        """
        params = {
            "File": file_key,
            "FileType": "Key",
            "Type": "Full",
            "Format": "jpg",
        }
        return await self._request_bytes("File/GetImage", params=params)

    def build_stream_url(self, file_key: str, *, token: str | None = None) -> str:
        """
        Build the server-side ``File/GetFile`` streaming URL for a track.

        Uses ``Playback=0`` so FFmpeg probing, preloading, and range-seeking do not
        distort JRiver play statistics (completed plays are reported via ``on_played``).

        :param file_key: JRiver numeric file key.
        :param token: Optional MCWS authentication token.
        """
        params: dict[str, str] = {
            "File": file_key,
            "FileType": "Key",
            "Playback": "0",
        }
        effective_token = token or self._token
        if effective_token:
            params["Token"] = effective_token
        return f"{self._base_url}/MCWS/v1/File/GetFile?{urlencode(params)}"

    def _auth_params_and_headers(
        self,
        *,
        use_auth: bool,
        extra_headers: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Build authentication query parameters and HTTP headers for a request."""
        params: dict[str, str] = {}
        headers: dict[str, str] = dict(extra_headers) if extra_headers else {}
        if not use_auth:
            return params, headers
        if self._token:
            params["Token"] = self._token
        elif self._username:
            headers["Authorization"] = aiohttp.encode_basic_auth(
                self._username, self._password or ""
            )
        return params, headers

    async def _request_text(
        self,
        endpoint: str,
        *,
        params: Mapping[str, str] | None = None,
        use_auth: bool = True,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        _retry_auth: bool = True,
    ) -> str:
        """Execute a GET request against ``MCWS/v1/<endpoint>`` and return response text."""
        auth_params, headers = self._auth_params_and_headers(
            use_auth=use_auth, extra_headers=extra_headers
        )
        merged_params = {**auth_params, **(dict(params) if params else {})}
        url = f"{self._base_url}/MCWS/v1/{endpoint.lstrip('/')}"
        req_timeout = aiohttp.ClientTimeout(total=timeout or self._timeout)
        try:
            async with self._session.get(
                url,
                params=merged_params or None,
                headers=headers or None,
                timeout=req_timeout,
            ) as resp:
                status = resp.status
                body = "" if status in (401, 403, 404) else await resp.text()
        except TimeoutError as err:
            raise JRiverConnectionError(
                f"Timed out connecting to JRiver MCWS at {self._base_url} ({endpoint})"
            ) from err
        except aiohttp.ClientError as err:
            raise JRiverConnectionError(
                f"Failed connecting to JRiver MCWS at {self._base_url} ({endpoint}): {err}"
            ) from err

        if status in (401, 403):
            if _retry_auth and use_auth and self._username and self._token:
                # Cached token may have expired after a server restart; re-authenticate once.
                self._token = None
                await self.authenticate()
                return await self._request_text(
                    endpoint,
                    params=params,
                    use_auth=use_auth,
                    extra_headers=extra_headers,
                    timeout=timeout,
                    _retry_auth=False,
                )
            raise JRiverAuthError(
                f"JRiver MCWS authentication failed (HTTP {status}) on {endpoint}"
            )
        if status == 404:
            raise JRiverNotFoundError(f"JRiver MCWS resource not found on {endpoint}")
        if status >= 400:
            if "<Response" in body:
                # Surface the structured MCWS XML failure detail.
                parse_mcws_xml(body)
            raise JRiverConnectionError(f"JRiver MCWS HTTP {status} on {endpoint}")
        return body

    async def _request_xml(
        self,
        endpoint: str,
        *,
        params: Mapping[str, str] | None = None,
        use_auth: bool = True,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> dict[str, str]:
        """Send an MCWS request and parse its standard XML ``<Response>`` body."""
        body = await self._request_text(
            endpoint,
            params=params,
            use_auth=use_auth,
            extra_headers=extra_headers,
            timeout=timeout,
        )
        return parse_mcws_xml(body)

    async def _request_json_list(
        self,
        endpoint: str,
        *,
        params: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        """Send an MCWS request with ``Action=JSON`` and return a list of item dicts."""
        body = await self._request_text(endpoint, params=params, timeout=timeout)
        stripped = body.strip()
        if not stripped:
            return []
        if stripped.startswith("<"):
            # JRiver returns an XML <Response Status="Failure"> on invalid IDs or queries.
            parse_mcws_xml(stripped)
            return []
        try:
            if len(stripped) > 65_536:
                parsed = await asyncio.to_thread(json.loads, stripped)
            else:
                parsed = json.loads(stripped)
        except json.JSONDecodeError as err:
            raise JRiverConnectionError(
                f"Invalid JSON from JRiver MCWS on {endpoint}: {err}"
            ) from err
        if not isinstance(parsed, list):
            raise JRiverConnectionError(
                f"Unexpected JSON payload type from JRiver MCWS on {endpoint}: "
                f"{type(parsed).__name__}"
            )
        return [item for item in parsed if isinstance(item, dict)]

    async def _request_bytes(
        self,
        endpoint: str,
        *,
        params: Mapping[str, str] | None = None,
        _retry_auth: bool = True,
    ) -> bytes | None:
        """Fetch raw binary data (such as artwork) from an MCWS endpoint, returning None on miss."""
        auth_params, headers = self._auth_params_and_headers(use_auth=True)
        merged_params = {**auth_params, **(dict(params) if params else {})}
        url = f"{self._base_url}/MCWS/v1/{endpoint.lstrip('/')}"
        req_timeout = aiohttp.ClientTimeout(total=self._timeout)
        try:
            async with self._session.get(
                url,
                params=merged_params or None,
                headers=headers or None,
                timeout=req_timeout,
            ) as resp:
                status = resp.status
                content_type = resp.headers.get("Content-Type", "").lower()
                data = await resp.read() if status < 400 else b""
        except TimeoutError as err:
            raise JRiverConnectionError(
                f"Timed out fetching image from JRiver MCWS at {self._base_url} ({endpoint})"
            ) from err
        except aiohttp.ClientError as err:
            raise JRiverConnectionError(
                f"Failed fetching image from JRiver MCWS at {self._base_url} ({endpoint}): {err}"
            ) from err

        if status in (401, 403):
            if _retry_auth and self._username and self._token:
                self._token = None
                await self.authenticate()
                return await self._request_bytes(endpoint, params=params, _retry_auth=False)
            raise JRiverAuthError(
                f"JRiver MCWS authentication failed (HTTP {status}) on {endpoint}"
            )
        if status >= 400:
            return None
        if "xml" in content_type or "html" in content_type or "text" in content_type:
            return None
        return data or None
