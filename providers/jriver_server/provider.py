"""MusicProvider implementation for JRiver Media Center libraries via MCWS."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from music_assistant_models.config_entries import ConfigEntry
from music_assistant_models.enums import (
    ConfigEntryType,
    MediaType,
    ProviderFeature,
    StreamType,
)
from music_assistant_models.errors import (
    InvalidDataError,
    LoginFailed,
    MediaNotFoundError,
    ProviderPermissionDenied,
    ProviderUnavailableError,
)
from music_assistant_models.media_items import (
    Album,
    Artist,
    BrowseFolder,
    ItemMapping,
    MediaItemType,
    Playlist,
    SearchResults,
    Track,
)
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.constants import (
    CONF_PASSWORD,
    CONF_USERNAME,
    CONF_VERIFY_SSL,
    UNKNOWN_ARTIST,
)
from music_assistant.controllers.cache import use_cache
from music_assistant.models.music_provider import MusicProvider

from .client import (
    JRiverAuthError,
    JRiverCommandError,
    JRiverError,
    JRiverLibraryClient,
    JRiverNotFoundError,
    JRiverPlaylistInfo,
    normalize_server_url,
)
from .constants import (
    AUDIO_SYNC_FIELDS,
    BROWSE_AUDIO_NODE_NAME,
    BROWSE_VIEWS_SUBPATH,
    CONF_ACCESS_KEY,
    CONF_INCLUDE_RECENT_PLAYING_NOW,
    CONF_INCLUDE_SMARTLISTS,
    CONF_REPORT_PLAYS,
    CONF_URL,
    INDEX_REVISION_TTL,
    PLAYLIST_PAGE_SIZE,
    TRACK_DETAIL_FIELDS,
    YIELD_BATCH_SIZE,
)
from .parsers import (
    JRiverAlbumRecord,
    JRiverArtistRecord,
    JRiverTrackRecord,
    build_album,
    build_artist,
    build_playlist,
    build_track,
    file_key_from_image_path,
    is_audio_playlist,
    make_artist_id,
    parse_track_record,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

_WRITE_PLAYLIST_FEATURES: frozenset[ProviderFeature] = frozenset(
    {
        ProviderFeature.PLAYLIST_TRACKS_EDIT,
        ProviderFeature.PLAYLIST_TRACKS_MOVE,
        ProviderFeature.PLAYLIST_CREATE,
        ProviderFeature.PLAYLIST_CREATE_TRACKS,
    }
)

SUPPORTED_FEATURES: set[ProviderFeature] = {
    ProviderFeature.LIBRARY_ARTISTS,
    ProviderFeature.LIBRARY_ALBUMS,
    ProviderFeature.LIBRARY_TRACKS,
    ProviderFeature.LIBRARY_PLAYLISTS,
    ProviderFeature.ARTIST_ALBUMS,
    ProviderFeature.ARTIST_TOPTRACKS,
    ProviderFeature.SEARCH,
    ProviderFeature.BROWSE,
    ProviderFeature.LYRICS,
    *_WRITE_PLAYLIST_FEATURES,
}


@dataclass(slots=True)
class _LibraryIndex:
    """Revision-tracked snapshot of the JRiver audio library."""

    revision: str
    checked_at: float
    tracks: dict[str, JRiverTrackRecord]
    albums: dict[str, JRiverAlbumRecord]
    artists: dict[str, JRiverArtistRecord]


class JRiverMusicProvider(MusicProvider):
    """Music provider for JRiver Media Center libraries via MCWS v1."""

    _client: JRiverLibraryClient
    _verify_ssl: bool = True
    _include_smartlists: bool = True
    _include_recent_playing_now: bool = False
    _report_plays: bool = True
    _index: _LibraryIndex | None = None
    _index_lock: asyncio.Lock

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return runtime configuration options for this provider instance."""
        return (
            ConfigEntry(
                key=CONF_INCLUDE_SMARTLISTS,
                type=ConfigEntryType.BOOLEAN,
                required=False,
                default_value=True,
            ),
            ConfigEntry(
                key=CONF_INCLUDE_RECENT_PLAYING_NOW,
                type=ConfigEntryType.BOOLEAN,
                required=False,
                advanced=True,
                default_value=False,
            ),
            ConfigEntry(
                key=CONF_REPORT_PLAYS,
                type=ConfigEntryType.BOOLEAN,
                required=False,
                default_value=True,
            ),
        )

    async def handle_async_init(self) -> None:
        """Initialize the MCWS library client and verify connectivity and credentials."""
        self._index = None
        self._index_lock = asyncio.Lock()

        raw_url = str(self.get_setup_value(CONF_URL) or "").strip()
        try:
            base_url = normalize_server_url(raw_url)
        except ValueError as err:
            raise ProviderUnavailableError(f"Invalid JRiver server URL: {err}") from err

        username = str(self.get_setup_value(CONF_USERNAME) or "").strip() or None
        password = str(self.get_setup_value(CONF_PASSWORD) or "") or None
        access_key = str(self.get_setup_value(CONF_ACCESS_KEY) or "").strip() or None
        verify_ssl_raw = self.get_setup_value(CONF_VERIFY_SSL)
        self._verify_ssl = True if verify_ssl_raw is None else bool(verify_ssl_raw)

        self._include_smartlists = bool(self.get_config_value(CONF_INCLUDE_SMARTLISTS, True))
        self._include_recent_playing_now = bool(
            self.get_config_value(CONF_INCLUDE_RECENT_PLAYING_NOW, False)
        )
        self._report_plays = bool(self.get_config_value(CONF_REPORT_PLAYS, True))

        http_session = self.mass.http_session if self._verify_ssl else self.mass.http_session_no_ssl
        self._client = JRiverLibraryClient(
            session=http_session,
            base_url=base_url,
            username=username,
            password=password,
            access_key=access_key,
        )

        try:
            server_info = await self._client.alive()
            await self._client.authenticate()
        except JRiverAuthError as err:
            raise LoginFailed(f"JRiver authentication failed: {err}") from err
        except JRiverError as err:
            raise ProviderUnavailableError(
                f"Unable to connect to JRiver Media Center at {base_url}: {err}"
            ) from err

        self.logger.info(
            "Connected to JRiver Media Center library %s (%s %s, read_only=%s)",
            server_info.friendly_name or base_url,
            server_info.program_name,
            server_info.program_version,
            self._client.read_only,
        )

    async def unload(self, is_removed: bool = False) -> None:
        """
        Release the cached in-memory library index on provider unload.

        :param is_removed: True when the provider configuration is being removed.
        """
        self._index = None

    @property
    def supported_features(self) -> set[ProviderFeature]:
        """Return features supported for this JRiver account (read-only drops playlist writes)."""
        if getattr(self, "_client", None) is not None and self._client.read_only:
            return self._supported_features - _WRITE_PLAYLIST_FEATURES
        return self._supported_features

    @property
    def is_streaming_provider(self) -> bool:
        """Return False because JRiver is a self-hosted local library."""
        return False

    def accepts_stored_image_path(self, path: str) -> bool:
        """Return whether a stored provider image path belongs to this JRiver provider."""
        return file_key_from_image_path(path) is not None

    async def resolve_image(self, path: str) -> str | bytes | None:
        """
        Resolve a stored JRiver image path into raw JPEG bytes via ``File/GetImage``.

        :param path: Stored image path such as ``file:1474516``.
        """
        file_key = file_key_from_image_path(path)
        if file_key is None:
            return None
        try:
            return await self._client.get_image(file_key)
        except JRiverAuthError as err:
            raise LoginFailed(f"JRiver authentication failed fetching artwork: {err}") from err
        except JRiverError as err:
            raise ProviderUnavailableError(
                f"Failed fetching JRiver artwork for file {file_key}: {err}"
            ) from err

    async def get_library_artists(self) -> AsyncGenerator[Artist]:
        """Retrieve all library artists from the JRiver audio catalog."""
        index = await self._ensure_index()
        for count, record in enumerate(index.artists.values(), start=1):
            yield build_artist(self.instance_id, record)
            if count % YIELD_BATCH_SIZE == 0:
                await asyncio.sleep(0)

    async def get_library_albums(self) -> AsyncGenerator[Album]:
        """Retrieve all library albums from the JRiver audio catalog."""
        index = await self._ensure_index()
        for count, record in enumerate(index.albums.values(), start=1):
            yield build_album(self.instance_id, record)
            if count % YIELD_BATCH_SIZE == 0:
                await asyncio.sleep(0)

    async def get_library_tracks(self) -> AsyncGenerator[Track]:
        """Retrieve all library tracks from the JRiver audio catalog."""
        index = await self._ensure_index()
        for count, record in enumerate(index.tracks.values(), start=1):
            yield build_track(self.instance_id, record)
            if count % YIELD_BATCH_SIZE == 0:
                await asyncio.sleep(0)

    async def get_library_playlists(self) -> AsyncGenerator[Playlist]:
        """Retrieve audio playlists and (optionally) audio Smartlists from JRiver."""
        playlists = await self._fetch_audio_playlists()
        can_edit = not self._client.read_only
        for count, info in enumerate(playlists, start=1):
            yield build_playlist(self.instance_id, info, can_edit=can_edit)
            if count % YIELD_BATCH_SIZE == 0:
                await asyncio.sleep(0)

    async def get_artist(self, prov_artist_id: str) -> Artist:
        """
        Get full artist details by provider artist ID.

        :param prov_artist_id: Deterministic JRiver artist ID.
        :raises MediaNotFoundError: If the artist is not present in the JRiver library.
        """
        if prov_artist_id == UNKNOWN_ARTIST:
            return build_artist(
                self.instance_id,
                JRiverArtistRecord(artist_id=UNKNOWN_ARTIST, name=UNKNOWN_ARTIST),
            )
        index = await self._ensure_index()
        record = index.artists.get(prov_artist_id)
        if record is None:
            raise MediaNotFoundError(f"JRiver artist {prov_artist_id} not found")
        return build_artist(self.instance_id, record)

    async def get_artist_albums(self, prov_artist_id: str) -> list[Album]:
        """
        Get all albums associated with the given artist.

        :param prov_artist_id: Deterministic JRiver artist ID.
        """
        index = await self._ensure_index()
        artist_record = index.artists.get(prov_artist_id)
        if artist_record is None:
            return []
        albums = [
            build_album(self.instance_id, album_record)
            for album_id in artist_record.album_ids
            if (album_record := index.albums.get(album_id)) is not None
        ]
        albums.sort(key=lambda alb: (alb.year or 0, alb.name.casefold()), reverse=True)
        return albums

    async def get_artist_toptracks(self, prov_artist_id: str) -> list[Track]:
        """
        Get top tracks for an artist ordered by JRiver play count and rating.

        :param prov_artist_id: Deterministic JRiver artist ID.
        """
        index = await self._ensure_index()
        artist_record = index.artists.get(prov_artist_id)
        if artist_record is None:
            return []
        records = [
            record
            for key in artist_record.track_keys
            if (record := index.tracks.get(key)) is not None
        ]
        records.sort(
            key=lambda rec: (rec.play_count, rec.rating, rec.name.casefold()),
            reverse=True,
        )
        return [build_track(self.instance_id, rec) for rec in records[:25]]

    async def get_album(self, prov_album_id: str) -> Album:
        """
        Get full album details by provider album ID.

        :param prov_album_id: Deterministic JRiver album ID.
        :raises MediaNotFoundError: If the album is not present in the JRiver library.
        """
        index = await self._ensure_index()
        record = index.albums.get(prov_album_id)
        if record is None:
            raise MediaNotFoundError(f"JRiver album {prov_album_id} not found")
        return build_album(self.instance_id, record)

    async def get_album_tracks(self, prov_album_id: str) -> list[Track]:
        """
        Get all tracks belonging to the given album, ordered by disc and track number.

        :param prov_album_id: Deterministic JRiver album ID.
        :raises MediaNotFoundError: If the album is not present in the JRiver library.
        """
        index = await self._ensure_index()
        album_record = index.albums.get(prov_album_id)
        if album_record is None:
            raise MediaNotFoundError(f"JRiver album {prov_album_id} not found")
        return [
            build_track(self.instance_id, track_record)
            for key in album_record.track_keys
            if (track_record := index.tracks.get(key)) is not None
        ]

    @use_cache(60 * 15)
    async def get_track(self, prov_track_id: str) -> Track:
        """
        Get full track details (including lyrics) for a JRiver file key.

        :param prov_track_id: JRiver numeric file key.
        :raises MediaNotFoundError: If the track does not exist in JRiver.
        """
        raw = await self._get_raw_track(prov_track_id, fields=TRACK_DETAIL_FIELDS)
        record = parse_track_record(raw)
        if record is None:
            raise MediaNotFoundError(f"JRiver track {prov_track_id} is not an audio file")
        lyrics = str(raw.get("Lyrics", "") or "").strip() or None
        return build_track(self.instance_id, record, lyrics=lyrics)

    @use_cache(60 * 5)
    async def get_playlist(self, prov_playlist_id: str) -> Playlist:
        """
        Get full playlist details by JRiver playlist ID.

        :param prov_playlist_id: JRiver playlist ID.
        :raises MediaNotFoundError: If the playlist does not exist.
        """
        playlists = await self._fetch_all_playlists()
        for info in playlists:
            if info.playlist_id == prov_playlist_id and info.playlist_type.casefold() != "group":
                return build_playlist(self.instance_id, info, can_edit=not self._client.read_only)
        raise MediaNotFoundError(f"JRiver playlist {prov_playlist_id} not found")

    @use_cache(60 * 15)
    async def get_playlist_tracks(self, prov_playlist_id: str, page: int = 0) -> list[Track]:
        """
        Get a page of tracks from a JRiver playlist or Smartlist.

        :param prov_playlist_id: JRiver playlist ID.
        :param page: Zero-based page number.
        """
        try:
            raw_files = await self._client.get_playlist_files(
                prov_playlist_id, fields=AUDIO_SYNC_FIELDS
            )
        except JRiverNotFoundError as err:
            raise MediaNotFoundError(f"JRiver playlist {prov_playlist_id} not found") from err
        except JRiverError as err:
            raise ProviderUnavailableError(
                f"Failed fetching JRiver playlist {prov_playlist_id}: {err}"
            ) from err

        tracks: list[Track] = []
        audio_pos = 0
        start = page * PLAYLIST_PAGE_SIZE
        end = start + PLAYLIST_PAGE_SIZE
        for count, raw in enumerate(raw_files, start=1):
            record = parse_track_record(raw)
            if record is None:
                continue
            audio_pos += 1
            if start < audio_pos <= end:
                tracks.append(build_track(self.instance_id, record, position=audio_pos))
            if count % YIELD_BATCH_SIZE == 0:
                await asyncio.sleep(0)
        return tracks

    async def create_playlist(self, name: str, media_types: set[MediaType]) -> Playlist:
        """
        Create a new regular playlist in JRiver Media Center.

        :param name: Name of the new playlist.
        :param media_types: Target media types for the playlist.
        """
        if self._client.read_only:
            raise ProviderPermissionDenied("JRiver account is read-only")
        try:
            playlist_id = await self._client.create_playlist(name)
        except JRiverAuthError as err:
            raise ProviderPermissionDenied(f"JRiver denied playlist creation: {err}") from err
        except JRiverError as err:
            raise ProviderUnavailableError(f"Failed creating JRiver playlist: {err}") from err
        await self.mass.cache.delete(None, category=0, provider=self.instance_id)
        return build_playlist(
            self.instance_id,
            JRiverPlaylistInfo(
                playlist_id=playlist_id,
                name=name,
                path=name,
                playlist_type="Playlist",
                media_types=("Audio",),
            ),
            can_edit=True,
        )

    async def add_playlist_tracks(self, prov_playlist_id: str, prov_track_ids: list[str]) -> None:
        """
        Append tracks to a regular JRiver playlist.

        :param prov_playlist_id: JRiver playlist ID.
        :param prov_track_ids: JRiver file keys to append.
        """
        if not prov_track_ids:
            return
        await self._require_editable_playlist(prov_playlist_id)
        try:
            await self._client.add_playlist_files(prov_playlist_id, prov_track_ids)
        except JRiverAuthError as err:
            raise ProviderPermissionDenied(f"JRiver denied playlist edit: {err}") from err
        except JRiverError as err:
            raise ProviderUnavailableError(
                f"Failed adding tracks to JRiver playlist {prov_playlist_id}: {err}"
            ) from err
        finally:
            await self.forget_playlist_tracks(prov_playlist_id)

    async def remove_playlist_tracks(
        self, prov_playlist_id: str, positions_to_remove: tuple[int, ...]
    ) -> None:
        """
        Remove tracks at the given 1-based positions from a regular JRiver playlist.

        :param prov_playlist_id: JRiver playlist ID.
        :param positions_to_remove: 1-based positions to remove.
        """
        if not positions_to_remove:
            return
        if any(pos < 1 for pos in positions_to_remove):
            raise InvalidDataError("Playlist positions must be positive")
        await self._require_editable_playlist(prov_playlist_id)
        file_keys = await self._get_playlist_audio_keys(prov_playlist_id)
        selected_keys: list[str] = []
        for pos in sorted(set(positions_to_remove)):
            if pos > len(file_keys):
                raise InvalidDataError(f"Playlist position {pos} is out of range")
            selected_keys.append(file_keys[pos - 1])

        # JRiver Playlist/RemoveFiles removes by file key, removing all occurrences of that key.
        total_counts = Counter(file_keys)
        remove_counts = Counter(selected_keys)
        if any(total_counts[key] != count for key, count in remove_counts.items()):
            raise InvalidDataError(
                "JRiver can only remove all copies of a track that appears more than once "
                "in a playlist"
            )
        try:
            await self._client.remove_playlist_files(
                prov_playlist_id, list(dict.fromkeys(selected_keys))
            )
        except JRiverAuthError as err:
            raise ProviderPermissionDenied(f"JRiver denied playlist edit: {err}") from err
        except JRiverError as err:
            raise ProviderUnavailableError(
                f"Failed removing tracks from JRiver playlist {prov_playlist_id}: {err}"
            ) from err
        finally:
            await self.forget_playlist_tracks(prov_playlist_id)

    async def move_playlist_track(
        self, prov_playlist_id: str, from_position: int, to_position: int
    ) -> None:
        """
        Move a single track within a regular JRiver playlist (1-based positions).

        :param prov_playlist_id: JRiver playlist ID.
        :param from_position: Current 1-based track position.
        :param to_position: Target 1-based track position.
        """
        await self._require_editable_playlist(prov_playlist_id)
        file_keys = await self._get_playlist_audio_keys(prov_playlist_id)
        if not (1 <= from_position <= len(file_keys) and 1 <= to_position <= len(file_keys)):
            raise InvalidDataError("Playlist move position is out of range")
        file_key = file_keys[from_position - 1]
        if file_keys.index(file_key) != from_position - 1:
            raise InvalidDataError("JRiver cannot move a repeated copy of a track independently")
        try:
            await self._client.move_playlist_file(prov_playlist_id, file_key, to_position - 1)
        except JRiverAuthError as err:
            raise ProviderPermissionDenied(f"JRiver denied playlist move: {err}") from err
        except JRiverError as err:
            raise ProviderUnavailableError(
                f"Failed moving track in JRiver playlist {prov_playlist_id}: {err}"
            ) from err
        finally:
            await self.forget_playlist_tracks(prov_playlist_id)

    async def search(
        self,
        search_query: str,
        media_types: list[MediaType],
        limit: int = 20,
    ) -> SearchResults:
        """
        Search artists, albums, tracks, and playlists in the JRiver library.

        :param search_query: Free-text search query.
        :param media_types: Media types to search.
        :param limit: Maximum number of results per media type.
        """
        results = SearchResults()
        query = search_query.strip().casefold()
        if not query or limit <= 0:
            return results
        tokens = [token for token in query.split() if token]

        if any(mt in media_types for mt in (MediaType.ARTIST, MediaType.ALBUM, MediaType.TRACK)):
            index = await self._ensure_index()

            if MediaType.ARTIST in media_types:
                matched_artists: list[Artist] = []
                for count, artist_rec in enumerate(index.artists.values(), start=1):
                    if _matches_tokens(artist_rec.name.casefold(), tokens):
                        matched_artists.append(build_artist(self.instance_id, artist_rec))
                        if len(matched_artists) >= limit:
                            break
                    if count % YIELD_BATCH_SIZE == 0:
                        await asyncio.sleep(0)
                results.artists = matched_artists

            if MediaType.ALBUM in media_types:
                matched_albums: list[Album] = []
                for count, album_rec in enumerate(index.albums.values(), start=1):
                    haystack = f"{album_rec.artist_name} {album_rec.name}".casefold()
                    if _matches_tokens(haystack, tokens):
                        matched_albums.append(build_album(self.instance_id, album_rec))
                        if len(matched_albums) >= limit:
                            break
                    if count % YIELD_BATCH_SIZE == 0:
                        await asyncio.sleep(0)
                results.albums = matched_albums

            if MediaType.TRACK in media_types:
                matched_tracks: list[Track] = []
                for count, track_rec in enumerate(index.tracks.values(), start=1):
                    haystack = (
                        f"{' '.join(track_rec.artists)} {track_rec.album} {track_rec.name}"
                    ).casefold()
                    if _matches_tokens(haystack, tokens):
                        matched_tracks.append(build_track(self.instance_id, track_rec))
                        if len(matched_tracks) >= limit:
                            break
                    if count % YIELD_BATCH_SIZE == 0:
                        await asyncio.sleep(0)
                results.tracks = matched_tracks

        if MediaType.PLAYLIST in media_types:
            playlists = await self._fetch_audio_playlists()
            can_edit = not self._client.read_only
            results.playlists = [
                build_playlist(self.instance_id, info, can_edit=can_edit)
                for info in playlists
                if _matches_tokens(info.name.casefold(), tokens)
            ][:limit]

        return results

    async def browse(self, path: str) -> Sequence[MediaItemType | ItemMapping | BrowseFolder]:
        """
        Browse JRiver library categories and native JRiver Audio Views.

        :param path: Browse URI path (e.g. ``jriver_server://`` or ``jriver_server://views/1000``).
        """
        _, _, raw_subpath = path.partition("://")
        parts = [part for part in raw_subpath.split("/") if part]

        if not parts:
            base_folders = list(await super().browse(path))
            base_folders.append(
                BrowseFolder(
                    item_id=BROWSE_VIEWS_SUBPATH,
                    provider=self.instance_id,
                    path=f"{self.instance_id}://{BROWSE_VIEWS_SUBPATH}",
                    name="JRiver Views",
                    translation_key="jriver_views",
                )
            )
            return base_folders

        if parts[0] == BROWSE_VIEWS_SUBPATH:
            node_id = parts[-1] if len(parts) > 1 else None
            return await self._browse_jriver_views(node_id)

        return await super().browse(path)

    async def get_stream_details(self, item_id: str, media_type: MediaType) -> StreamDetails:
        """
        Return HTTP stream details for streaming the original file from JRiver MCWS.

        :param item_id: JRiver numeric file key.
        :param media_type: Requested media type (``MediaType.TRACK``).
        :raises MediaNotFoundError: If the track does not exist or is not playable audio.
        """
        raw = await self._get_raw_track(item_id, fields=AUDIO_SYNC_FIELDS)
        record = parse_track_record(raw)
        if record is None:
            raise MediaNotFoundError(f"JRiver track {item_id} is not a playable audio file")

        try:
            token = await self._client.ensure_token()
        except JRiverAuthError as err:
            raise LoginFailed(f"JRiver authentication failed: {err}") from err
        except JRiverError as err:
            raise ProviderUnavailableError(f"JRiver server unavailable: {err}") from err

        stream_url = self._client.build_stream_url(record.file_key, token=token)
        stream_details = StreamDetails(
            item_id=record.file_key,
            provider=self.instance_id,
            audio_format=record.audio_format,
            media_type=media_type,
            stream_type=StreamType.HTTP,
            duration=record.duration or None,
            size=record.file_size,
            path=stream_url,
            can_seek=True,
            allow_seek=True,
            verify_ssl=self._verify_ssl,
        )
        if record.loudness is not None:
            stream_details.loudness = record.loudness
            self.mass.create_task(
                self.mass.streams.audio_analysis.set_track_loudness(
                    item_id=stream_details.item_id,
                    provider_instance_id_or_domain=self.instance_id,
                    loudness=record.loudness,
                )
            )
        return stream_details

    async def on_played(
        self,
        media_type: MediaType,
        prov_item_id: str,
        fully_played: bool,
        position: int,
        media_item: MediaItemType,
        is_playing: bool = False,
    ) -> None:
        """Report completed track plays back to JRiver via ``File/Played``."""
        if (
            not fully_played
            or is_playing
            or media_type != MediaType.TRACK
            or not self._report_plays
            or self._client.read_only
        ):
            return
        try:
            await self._client.mark_played(prov_item_id)
        except JRiverError as err:
            self.logger.debug(
                "Could not report completed play for JRiver file %s: %s",
                prov_item_id,
                err,
            )

    async def _ensure_index(self) -> _LibraryIndex:
        """Return an up-to-date in-memory library index, refreshing when JRiver's revision changes."""
        now = time.monotonic()
        if self._index is not None and (now - self._index.checked_at) < INDEX_REVISION_TTL:
            return self._index

        async with self._index_lock:
            now = time.monotonic()
            if self._index is not None and (now - self._index.checked_at) < INDEX_REVISION_TTL:
                return self._index

            try:
                revision_info = await self._client.get_library_revision()
            except JRiverAuthError as err:
                raise LoginFailed(f"JRiver authentication failed: {err}") from err
            except JRiverError as err:
                if self._index is not None:
                    self.logger.warning(
                        "Failed checking JRiver library revision, using cached catalog: %s",
                        err,
                    )
                    self._index.checked_at = now
                    return self._index
                raise ProviderUnavailableError(
                    f"Failed reaching JRiver Media Center: {err}"
                ) from err

            if self._index is not None and self._index.revision == revision_info.key:
                self._index.checked_at = now
                return self._index

            try:
                raw_tracks = await self._client.search_files(
                    "[Media Type]=[Audio]",
                    fields=AUDIO_SYNC_FIELDS,
                )
            except JRiverAuthError as err:
                raise LoginFailed(f"JRiver authentication failed: {err}") from err
            except JRiverError as err:
                raise ProviderUnavailableError(
                    f"Failed fetching JRiver audio library: {err}"
                ) from err

            self._index = await self._build_index(revision_info.key, raw_tracks)
            return self._index

    async def _build_index(
        self,
        revision: str,
        raw_tracks: list[dict[str, Any]],
    ) -> _LibraryIndex:
        """Build the compact tracks, albums, and artists index cooperatively."""
        tracks: dict[str, JRiverTrackRecord] = {}
        albums: dict[str, JRiverAlbumRecord] = {}
        artists: dict[str, JRiverArtistRecord] = {}

        for count, raw in enumerate(raw_tracks, start=1):
            record = parse_track_record(raw)
            if record is None:
                continue
            tracks[record.file_key] = record

            for artist_name in record.artists:
                artist_id = make_artist_id(artist_name)
                artist_entry = artists.get(artist_id)
                if artist_entry is None:
                    artist_entry = JRiverArtistRecord(artist_id=artist_id, name=artist_name)
                    artists[artist_id] = artist_entry
                artist_entry.track_keys.append(record.file_key)

            if record.album and record.album_id:
                album_artist_id = make_artist_id(record.album_artist)
                album_artist_entry = artists.get(album_artist_id)
                if album_artist_entry is None:
                    album_artist_entry = JRiverArtistRecord(
                        artist_id=album_artist_id, name=record.album_artist
                    )
                    artists[album_artist_id] = album_artist_entry
                album_artist_entry.album_ids.add(record.album_id)

                album_entry = albums.get(record.album_id)
                if album_entry is None:
                    album_entry = JRiverAlbumRecord(
                        album_id=record.album_id,
                        name=record.album,
                        artist_id=album_artist_id,
                        artist_name=record.album_artist,
                        year=record.year,
                        is_compilation=record.is_compilation,
                    )
                    albums[record.album_id] = album_entry
                album_entry.track_keys.append(record.file_key)
                if album_entry.year is None and record.year is not None:
                    album_entry.year = record.year
                if record.genres:
                    album_entry.genres.update(record.genres)
                if album_entry.image_file_key is None and record.has_image:
                    album_entry.image_file_key = record.file_key

            if count % YIELD_BATCH_SIZE == 0:
                await asyncio.sleep(0)

        for count, album_entry in enumerate(albums.values(), start=1):
            album_entry.track_keys.sort(
                key=lambda key: (
                    tracks[key].disc_number,
                    tracks[key].track_number,
                    tracks[key].name.casefold(),
                )
            )
            if count % YIELD_BATCH_SIZE == 0:
                await asyncio.sleep(0)

        self.logger.debug(
            "Indexed JRiver library (revision %s): %d tracks, %d albums, %d artists",
            revision,
            len(tracks),
            len(albums),
            len(artists),
        )
        return _LibraryIndex(
            revision=revision,
            checked_at=time.monotonic(),
            tracks=tracks,
            albums=albums,
            artists=artists,
        )

    async def _get_raw_track(self, file_key: str, *, fields: str) -> dict[str, Any]:
        """Fetch raw JSON metadata for a single file key, translating errors to MA exceptions."""
        try:
            return await self._client.get_file_info(file_key, fields=fields)
        except JRiverNotFoundError as err:
            raise MediaNotFoundError(f"JRiver track {file_key} not found") from err
        except JRiverAuthError as err:
            raise LoginFailed(f"JRiver authentication failed: {err}") from err
        except JRiverError as err:
            raise ProviderUnavailableError(
                f"Failed fetching JRiver track {file_key}: {err}"
            ) from err

    @use_cache(60 * 5)
    async def _fetch_all_playlists(self) -> list[JRiverPlaylistInfo]:
        """Fetch all JRiver playlist entries, translating client errors."""
        try:
            return await self._client.get_playlists()
        except JRiverAuthError as err:
            raise LoginFailed(f"JRiver authentication failed: {err}") from err
        except JRiverError as err:
            raise ProviderUnavailableError(f"Failed fetching JRiver playlists: {err}") from err

    async def _fetch_audio_playlists(self) -> list[JRiverPlaylistInfo]:
        """Fetch and filter JRiver playlists down to configured audio playlists and Smartlists."""
        playlists = await self._fetch_all_playlists()
        return [
            info
            for info in playlists
            if is_audio_playlist(
                info,
                include_smartlists=self._include_smartlists,
                include_recent_playing_now=self._include_recent_playing_now,
            )
        ]

    async def _require_editable_playlist(self, prov_playlist_id: str) -> None:
        """Ensure the current account and target playlist allow modifications."""
        if self._client.read_only:
            raise ProviderPermissionDenied("JRiver account is read-only")
        playlist = await self.get_playlist(prov_playlist_id)
        if not playlist.is_editable:
            raise InvalidDataError(
                f"JRiver playlist {playlist.name} is read-only (Smartlists cannot be edited)"
            )

    async def _get_playlist_audio_keys(self, prov_playlist_id: str) -> list[str]:
        """Return ordered audio file keys currently in a JRiver playlist."""
        try:
            raw_files = await self._client.get_playlist_files(
                prov_playlist_id, fields="Key,Media Type"
            )
        except JRiverNotFoundError as err:
            raise MediaNotFoundError(f"JRiver playlist {prov_playlist_id} not found") from err
        except JRiverError as err:
            raise ProviderUnavailableError(
                f"Failed reading JRiver playlist {prov_playlist_id}: {err}"
            ) from err
        keys: list[str] = []
        for raw in raw_files:
            media_type = str(raw.get("Media Type", "") or "").strip()
            if media_type and media_type.casefold() != "audio":
                continue
            if (raw_key := raw.get("Key")) is not None:
                keys.append(str(raw_key).strip())
        return keys

    async def _browse_jriver_views(
        self, node_id: str | None
    ) -> Sequence[MediaItemType | ItemMapping | BrowseFolder]:
        """Browse JRiver's native Audio Browse tree via ``Browse/Children`` and ``Browse/Files``."""
        try:
            if node_id is None:
                root_nodes = await self._client.get_browse_children(None)
                audio_root = next(
                    (
                        node
                        for node in root_nodes
                        if node.name.casefold() == BROWSE_AUDIO_NODE_NAME.casefold()
                    ),
                    None,
                )
                children = (
                    await self._client.get_browse_children(audio_root.node_id)
                    if audio_root is not None
                    else root_nodes
                )
            else:
                try:
                    children = await self._client.get_browse_children(node_id)
                except JRiverCommandError:
                    children = []
        except JRiverAuthError as err:
            raise LoginFailed(f"JRiver authentication failed: {err}") from err
        except JRiverError as err:
            raise ProviderUnavailableError(f"Failed browsing JRiver views: {err}") from err

        if children:
            return [
                BrowseFolder(
                    item_id=node.node_id,
                    provider=self.instance_id,
                    path=f"{self.instance_id}://{BROWSE_VIEWS_SUBPATH}/{node.node_id}",
                    name=node.name,
                )
                for node in children
            ]

        if node_id is None:
            return []

        # Leaf node in JRiver's browse tree: fetch its audio tracks.
        try:
            raw_files = await self._client.get_browse_files(node_id, fields=AUDIO_SYNC_FIELDS)
        except JRiverError as err:
            raise ProviderUnavailableError(
                f"Failed fetching tracks for JRiver view {node_id}: {err}"
            ) from err

        tracks: list[Track] = []
        for count, raw in enumerate(raw_files, start=1):
            if (record := parse_track_record(raw)) is not None:
                tracks.append(build_track(self.instance_id, record))
            if count % YIELD_BATCH_SIZE == 0:
                await asyncio.sleep(0)
        return tracks


def _matches_tokens(haystack: str, tokens: list[str]) -> bool:
    """Return True when every search token appears in ``haystack``."""
    return all(token in haystack for token in tokens)
