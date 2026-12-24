"""JRiver Media Center zone player protocol implementation."""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from typing import TYPE_CHECKING, cast

from music_assistant_models.enums import (
    ContentType,
    IdentifierType,
    PlaybackState,
    PlayerFeature,
    PlayerType,
    ProtocolRole,
)
from music_assistant_models.errors import PlayerCommandFailed, PlayerUnavailableError
from music_assistant_models.player import (
    DeviceInfo,
    PlayerMedia,
    PlayerOption,
    PlayerOptionEntry,
    PlayerOptionType,
    PlayerOptionValueType,
    PlayerSoundMode,
    PlayerSource,
)

from music_assistant import constants as ma_constants
from music_assistant.models.player_protocol import PlayableFormat, PlayerProtocol

from .client import (
    JRiverAuthError,
    JRiverConnectionError,
    JRiverError,
    JRiverPlaybackInfo,
    JRiverZone,
)
from .constants import (
    ADAPTIVE_VOLUME_MODES,
    JRIVER_STATE_PAUSED,
    JRIVER_STATE_PLAYING,
    JRIVER_STATE_STOPPED,
    JRIVER_STATE_WAITING,
    OPTION_ADAPTIVE_VOLUME,
    OPTION_AUDIO_DEVICE,
    OPTION_LOUDNESS,
    POLL_INTERVAL_IDLE,
    POLL_INTERVAL_PLAYING,
    SOURCE_JRIVER_LIBRARY,
)

if TYPE_CHECKING:
    from music_assistant.constants import IcyMetadata

    from .client import JRiverClient
    from .provider import JRiverPlayerProvider


def zone_protocol_id(instance_id: str, zone: JRiverZone) -> str:
    """
    Return the stable protocol identifier for a JRiver playback zone.

    Uses the normalized JRiver zone GUID when available so protocol identity
    survives zone reordering; falls back to the numeric zone ID.

    :param instance_id: Instance ID of the owning JRiver provider.
    :param zone: JRiver zone descriptor.
    """
    normalized_guid = zone.guid.strip("{}").strip().lower()
    if normalized_guid:
        return f"{instance_id}_{normalized_guid}"
    return f"{instance_id}_zone_{zone.zone_id}"


def map_jriver_state(state: int, status: str) -> PlaybackState:
    """
    Map a JRiver ``Playback/Info`` state integer and status string to a :class:`PlaybackState`.

    :param state: JRiver integer state (0=Stopped, 1=Paused, 2=Playing, 3=Waiting/Aborting).
    :param status: Human-readable status text returned by JRiver.
    """
    if state == JRIVER_STATE_PLAYING:
        return PlaybackState.PLAYING
    if state == JRIVER_STATE_PAUSED:
        return PlaybackState.PAUSED
    if state == JRIVER_STATE_WAITING:
        lowered = status.lower()
        if "abort" in lowered or "stop" in lowered:
            return PlaybackState.IDLE
        return PlaybackState.PLAYING
    if state == JRIVER_STATE_STOPPED:
        return PlaybackState.IDLE
    return PlaybackState.IDLE


class JRiverPlayer(PlayerProtocol):
    """Represents a single JRiver Media Center playback zone as a Music Assistant player."""

    _attr_role = ProtocolRole.NATIVE
    _attr_paused_position_reliable = True
    _attr_replaces_enqueued_media = True
    _attr_end_of_item_advance_delay = 5

    def __init__(self, provider: JRiverPlayerProvider, zone: JRiverZone) -> None:
        """
        Initialize the JRiver zone player protocol.

        :param provider: Owning :class:`JRiverPlayerProvider`.
        :param zone: JRiver zone metadata from ``MCWS/v1/Playback/Zones``.
        """
        super().__init__(provider, zone_protocol_id(provider.instance_id, zone))
        self._zone_id = zone.zone_id
        self._zone_name = zone.name
        self._zone_guid = zone.guid
        self._is_dlna = zone.is_dlna
        self._playback_lock = asyncio.Lock()

        self._current_stream_url: str | None = None
        self._enqueued_next_url: str | None = None
        self._enqueued_next_media: PlayerMedia | None = None
        self._last_duration_ms: int = 0
        self._loudness_enabled: bool = False
        self._adaptive_volume_strength: int = 0
        self._active_audio_device_index: int | None = None
        self._metadata_write_denied: bool = False

        self._attr_name = zone.name
        self._attr_type = PlayerType.PLAYER
        self._attr_needs_poll = True
        self._attr_poll_interval = POLL_INTERVAL_IDLE
        self._attr_can_group_with = {provider.instance_id}
        self._attr_source_list = [
            PlayerSource(
                id=SOURCE_JRIVER_LIBRARY,
                name="JRiver Media Center",
                passive=True,
                can_play_pause=True,
                can_seek=True,
                can_next_previous=True,
            )
        ]

        model = (
            f"{provider.server_info.program_name} DLNA Zone"
            if zone.is_dlna
            else f"{provider.server_info.program_name} Zone"
        )
        self._attr_device_info = DeviceInfo(
            manufacturer="JRiver",
            model=model,
            software_version=provider.server_info.program_version or None,
        )
        normalized_guid = zone.guid.strip("{}").strip().lower()
        self._attr_device_info.add_identifier(
            IdentifierType.UUID, normalized_guid or self.protocol_id
        )

        self._refresh_static_capabilities()
        self._rebuild_options()

    @property
    def zone_id(self) -> int:
        """Return the numeric JRiver zone ID."""
        return self._zone_id

    @property
    def zone_name(self) -> str:
        """Return the current JRiver zone name."""
        return self._zone_name

    @property
    def is_dlna(self) -> bool:
        """Return whether this JRiver zone is backed by a DLNA renderer."""
        return self._is_dlna

    @property
    def fetches_files(self) -> bool:
        """Return True so Music Assistant serves seekable HTTP files when possible."""
        return True

    @property
    def playable_formats(self) -> list[PlayableFormat]:
        """Return WAV and MP3, which Music Assistant serves as finite seekable HTTP files."""
        # JRiver immediately probes every queued URL via HTTP GET; chunked FLAC streams have
        # no Content-Length (causing JRiver to show "Live" duration) and probing consumes the
        # single-use stream before playback advances. WAV (lossless) and MP3 use Delivery.FILE.
        return [fmt for fmt in super().playable_formats if fmt.codec != ContentType.FLAC]

    @property
    def can_seek_in_file(self) -> bool:
        """Return True when the active stream has a known duration that JRiver can seek within."""
        return self._last_duration_ms > 0

    @property
    def default_icy_metadata(self) -> IcyMetadata | None:
        """Enable ICY metadata by default for endless streams (flow mode / radio)."""
        icy_enum = getattr(ma_constants, "IcyMetadata", None)
        return cast("IcyMetadata | None", icy_enum.FULL if icy_enum is not None else None)

    @property
    def poll_interval(self) -> int:
        """Return a faster poll interval while playing and a slower one while idle."""
        if self._attr_playback_state == PlaybackState.PLAYING:
            return POLL_INTERVAL_PLAYING
        return POLL_INTERVAL_IDLE

    def update_zone_metadata(self, zone: JRiverZone) -> None:
        """
        Refresh zone name, DLNA flag, sound modes, and audio device options after a zone refresh.

        :param zone: Latest JRiver zone metadata.
        """
        self._zone_name = zone.name
        self._is_dlna = zone.is_dlna
        self._attr_name = zone.name
        self._refresh_static_capabilities()
        self._rebuild_options()
        self.update_state()

    def set_unavailable(self) -> None:
        """Mark the zone as temporarily unavailable."""
        if not self._attr_available:
            return
        self._attr_available = False
        self.update_state()

    async def play_media(self, media: PlayerMedia) -> None:
        """
        Clear the zone playlist and start playing a Music Assistant stream URL.

        :param media: Media item to stream to the JRiver zone.
        """
        url = await self.mass.streams.resolve_stream_url(self.protocol_id, media)
        async with self._playback_lock:
            try:
                await self._client.clear_playlist(self._zone_id)
                await self._client.play_by_filename(self._zone_id, [url], location="End")
            except JRiverError as err:
                raise PlayerCommandFailed(
                    f"Failed to start playback on JRiver zone {self._zone_name}: {err}"
                ) from err

            await self._push_media_metadata(url, media)

            self._current_stream_url = url
            self._enqueued_next_url = None
            self._enqueued_next_media = None
            self._last_duration_ms = int((media.duration or 0) * 1000)
            self._attr_active_source = self.protocol_id
            self._attr_current_media = media
            self._attr_playback_state = PlaybackState.PLAYING
            self._attr_elapsed_time = 0.0
            self._attr_elapsed_time_last_updated = time.time()
            self.update_state()

    async def enqueue_next_media(self, media: PlayerMedia) -> None:
        """
        Enqueue the next track directly after the currently playing item for gapless playback.

        Replaces any previously enqueued upcoming item in Playing Now so queue edits
        stay in sync with Music Assistant.

        :param media: Next media item to enqueue on the JRiver zone.
        """
        url = await self.mass.streams.resolve_stream_url(self.protocol_id, media)
        async with self._playback_lock:
            try:
                # Trim any previously enqueued entries after the active track before inserting Next.
                info = await self._client.get_playback_info(self._zone_id)
                for idx in range(info.playing_now_tracks - 1, info.playing_now_position, -1):
                    await self._client.edit_playlist_remove(self._zone_id, idx)
                await self._client.play_by_filename(self._zone_id, [url], location="Next")
            except JRiverError as err:
                raise PlayerCommandFailed(
                    f"Failed to enqueue next item on JRiver zone {self._zone_name}: {err}"
                ) from err
            await self._push_media_metadata(url, media)
            self._enqueued_next_url = url
            self._enqueued_next_media = media

    async def play(self) -> None:
        """Resume or start playback on the JRiver zone."""
        try:
            if self._attr_playback_state == PlaybackState.PAUSED:
                await self._client.pause(self._zone_id, paused=False)
            else:
                await self._client.play(self._zone_id)
        except JRiverError as err:
            raise PlayerCommandFailed(
                f"Failed to resume playback on JRiver zone {self._zone_name}: {err}"
            ) from err
        self._attr_playback_state = PlaybackState.PLAYING
        self._attr_elapsed_time_last_updated = time.time()
        self.update_state()

    async def pause(self) -> None:
        """Pause playback on the JRiver zone."""
        try:
            await self._client.pause(self._zone_id, paused=True)
        except JRiverError as err:
            raise PlayerCommandFailed(
                f"Failed to pause JRiver zone {self._zone_name}: {err}"
            ) from err
        self._attr_playback_state = PlaybackState.PAUSED
        self.update_state()

    async def stop(self) -> None:
        """Stop playback and clear pending enqueued tracks on the JRiver zone."""
        if self.player is not None:
            self.player.mark_stop_called()
        async with self._playback_lock:
            try:
                await self._client.stop(self._zone_id)
            except JRiverError as err:
                raise PlayerCommandFailed(
                    f"Failed to stop JRiver zone {self._zone_name}: {err}"
                ) from err
            self._current_stream_url = None
            self._enqueued_next_url = None
            self._enqueued_next_media = None
            self._last_duration_ms = 0
            self._attr_playback_state = PlaybackState.IDLE
            self._attr_current_media = None
            self._attr_elapsed_time = None
            self._attr_elapsed_time_last_updated = None
            self.update_state()

    async def next_track(self) -> None:
        """Skip to the next track in JRiver Playing Now."""
        try:
            await self._client.next_track(self._zone_id)
        except JRiverError as err:
            raise PlayerCommandFailed(
                f"Failed to skip next on JRiver zone {self._zone_name}: {err}"
            ) from err

    async def previous_track(self) -> None:
        """Return to the previous track in JRiver Playing Now."""
        try:
            await self._client.previous_track(self._zone_id)
        except JRiverError as err:
            raise PlayerCommandFailed(
                f"Failed to skip previous on JRiver zone {self._zone_name}: {err}"
            ) from err

    async def seek(self, position: int) -> None:
        """
        Seek to a position in seconds within the currently playing track.

        :param position: Target position in seconds.
        """
        try:
            actual_ms = await self._client.set_position(self._zone_id, position * 1000)
        except JRiverError as err:
            raise PlayerCommandFailed(
                f"Failed to seek on JRiver zone {self._zone_name}: {err}"
            ) from err
        self._attr_elapsed_time = actual_ms / 1000.0
        self._attr_elapsed_time_last_updated = time.time()
        self.update_state()

    async def volume_set(self, volume_level: int) -> None:
        """
        Set the JRiver zone volume (0..100).

        :param volume_level: Desired volume percentage from 0 to 100.
        """
        clamped = max(0, min(100, volume_level))
        try:
            await self._client.set_volume(self._zone_id, clamped / 100.0)
        except JRiverError as err:
            raise PlayerCommandFailed(
                f"Failed to set volume on JRiver zone {self._zone_name}: {err}"
            ) from err
        self._attr_volume_level = clamped
        self.update_state()

    async def volume_mute(self, muted: bool) -> None:
        """
        Set the mute state of the JRiver zone.

        :param muted: True to mute, False to unmute.
        """
        try:
            actual_muted = await self._client.set_mute(self._zone_id, muted)
        except JRiverError as err:
            raise PlayerCommandFailed(
                f"Failed to set mute on JRiver zone {self._zone_name}: {err}"
            ) from err
        self._attr_volume_muted = actual_muted
        self.update_state()

    async def set_members(
        self,
        player_ids_to_add: list[str] | None = None,
        player_ids_to_remove: list[str] | None = None,
    ) -> None:
        """
        Link or unlink JRiver zones for synchronized multi-room playback.

        :param player_ids_to_add: Protocol IDs of sibling JRiver zones to link to this zone.
        :param player_ids_to_remove: Protocol IDs of sibling JRiver zones to unlink.
        """
        affected: set[str] = set()
        members = list(self._attr_group_members)

        if player_ids_to_add:
            if self.protocol_id not in members:
                members.insert(0, self.protocol_id)
            for member_id in player_ids_to_add:
                if member_id == self.protocol_id:
                    continue
                member = self._get_sibling_player(member_id)
                if member is None:
                    continue
                try:
                    await self._client.link_zones(self._zone_id, member.zone_id)
                except JRiverError as err:
                    raise PlayerCommandFailed(
                        f"Failed to link JRiver zone {member.zone_name} to {self._zone_name}: {err}"
                    ) from err
                if member_id not in members:
                    members.append(member_id)
                # Child zone is no longer an independent group leader.
                member._attr_group_members = []
                affected.add(member_id)

        if player_ids_to_remove:
            for member_id in player_ids_to_remove:
                member = (
                    self if member_id == self.protocol_id else self._get_sibling_player(member_id)
                )
                if member is None:
                    continue
                try:
                    await self._client.unlink_zone(member.zone_id)
                except JRiverError as err:
                    raise PlayerCommandFailed(
                        f"Failed to unlink JRiver zone {member.zone_name}: {err}"
                    ) from err
                self._prov.clear_link_leader(member.zone_id)
                affected.add(member_id)
            if self.protocol_id in player_ids_to_remove:
                members = []
            else:
                members = [m for m in members if m not in player_ids_to_remove]

        self._attr_group_members = [] if len(members) <= 1 else members
        if len(self._attr_group_members) > 1:
            zone_ids = [
                p.zone_id
                for mid in self._attr_group_members
                if (p := (self if mid == self.protocol_id else self._get_sibling_player(mid)))
                is not None
            ]
            self._prov.register_link_leader(zone_ids, self._zone_id)
        else:
            self._prov.clear_link_leader(self._zone_id)

        self.update_state()
        for member_id in affected:
            if (
                member_id != self.protocol_id
                and (member := self._get_sibling_player(member_id)) is not None
            ):
                member.update_state()

    async def select_sound_mode(self, sound_mode: str) -> None:
        """
        Load a configured JRiver DSP Studio preset on this zone.

        :param sound_mode: Preset name from ``sound_mode_list``.
        """
        try:
            await self._client.load_dsp_preset(self._zone_id, sound_mode)
        except JRiverError as err:
            raise PlayerCommandFailed(
                f"Failed to load DSP preset '{sound_mode}' on JRiver zone {self._zone_name}: {err}"
            ) from err
        self._attr_active_sound_mode = sound_mode
        self.update_state()

    async def set_option(self, option_key: str, option_value: PlayerOptionValueType) -> None:
        """
        Apply a JRiver DSP or audio output option on this zone.

        :param option_key: Key of the :class:`PlayerOption` to update.
        :param option_value: New value for the option.
        """
        try:
            if option_key == OPTION_LOUDNESS:
                enabled = bool(option_value)
                self._loudness_enabled = await self._client.set_loudness(self._zone_id, enabled)
            elif option_key == OPTION_ADAPTIVE_VOLUME:
                strength = int(option_value)
                await self._client.set_adaptive_volume(self._zone_id, strength)
                self._adaptive_volume_strength = max(0, min(3, strength))
            elif option_key == OPTION_AUDIO_DEVICE and not self._is_dlna:
                device_index = int(option_value)
                await self._client.set_audio_device(self._zone_id, device_index)
                self._active_audio_device_index = device_index
            else:
                raise PlayerCommandFailed(
                    f"Unsupported option '{option_key}' for JRiver zone {self._zone_name}"
                )
        except (JRiverError, ValueError, TypeError) as err:
            raise PlayerCommandFailed(
                f"Failed to set option '{option_key}' on JRiver zone {self._zone_name}: {err}"
            ) from err
        self._rebuild_options()
        self.update_state()

    async def poll(self) -> None:
        """Poll JRiver MCWS for playback state, position, volume, mute, link, and DSP status."""
        try:
            info = await self._client.get_playback_info(self._zone_id)
        except (JRiverConnectionError, JRiverAuthError) as err:
            self.set_unavailable()
            raise PlayerUnavailableError(
                f"JRiver zone {self._zone_name} is unavailable: {err}"
            ) from err
        except JRiverError as err:
            self.logger.debug("Transient poll error for JRiver zone %s: %s", self._zone_name, err)
            return

        if not self._is_dlna:
            with suppress(JRiverError):
                self._loudness_enabled = await self._client.get_loudness(self._zone_id)
            with suppress(JRiverError):
                self._active_audio_device_index = await self._client.get_audio_device(self._zone_id)

        self._apply_playback_info(info)

    async def on_remove(self) -> None:
        """Release provider bookkeeping when this zone player is permanently removed."""
        self._prov.forget_zone(self._zone_id)

    @property
    def _prov(self) -> JRiverPlayerProvider:
        """Return the typed owning JRiver provider."""
        return cast("JRiverPlayerProvider", self.provider)

    @property
    def _client(self) -> JRiverClient:
        """Return the shared JRiver MCWS client."""
        return self._prov.client

    def _get_sibling_player(self, protocol_id: str) -> JRiverPlayer | None:
        """Look up another JRiver zone protocol belonging to this provider instance."""
        protocol = self.provider.get_protocol(protocol_id)
        return protocol if isinstance(protocol, JRiverPlayer) else None

    async def _push_media_metadata(self, stream_url: str, media: PlayerMedia) -> None:
        """Populate track title, artist, album, and cover art URL on JRiver's Playing Now entry."""
        if self._metadata_write_denied:
            return
        fields: dict[str, str] = {}
        if media.title:
            fields["Name"] = media.title
        if media.artist:
            fields["Artist"] = media.artist
            fields["Album Artist"] = media.artist
        if media.album:
            fields["Album"] = media.album
        if media.image_url and media.image_url.startswith(("http://", "https://")):
            fields["Image File"] = media.image_url
        if not fields:
            return
        try:
            await self._client.set_file_info(stream_url, fields, file_type="Filename", dirty=False)
        except JRiverAuthError:
            self._metadata_write_denied = True
            self.logger.warning(
                "JRiver MCWS denied File/SetInfo (401/403) on zone %s; configure a JRiver "
                "Media Network username and password with write access to display track "
                "details and cover art on JRiver",
                self._zone_name,
            )
        except JRiverError as err:
            self.logger.debug(
                "Could not update JRiver track metadata on zone %s: %s",
                self._zone_name,
                err,
            )

    def _refresh_static_capabilities(self) -> None:
        """Populate supported features and DSP preset sound modes from provider config."""
        features = {
            PlayerFeature.PLAY_MEDIA,
            PlayerFeature.PAUSE,
            PlayerFeature.VOLUME_SET,
            PlayerFeature.VOLUME_MUTE,
            PlayerFeature.SEEK,
            PlayerFeature.NEXT_PREVIOUS,
            PlayerFeature.ENQUEUE,
            PlayerFeature.GAPLESS_PLAYBACK,
            PlayerFeature.SET_MEMBERS,
            PlayerFeature.OPTIONS,
        }
        presets = self._prov.dsp_presets
        self._attr_sound_mode_list = [
            PlayerSoundMode(id=preset, name=preset, passive=False) for preset in presets
        ]
        if presets:
            features.add(PlayerFeature.SELECT_SOUND_MODE)
        self._attr_supported_features = features

    def _rebuild_options(self) -> None:
        """Rebuild the list of exposed JRiver DSP and audio output player options."""
        options: list[PlayerOption] = [
            PlayerOption(
                key=OPTION_LOUDNESS,
                name="Loudness",
                type=PlayerOptionType.BOOLEAN,
                translation_key="loudness",
                value=self._loudness_enabled,
            ),
            PlayerOption(
                key=OPTION_ADAPTIVE_VOLUME,
                name="Adaptive Volume",
                type=PlayerOptionType.INTEGER,
                translation_key="adaptive_volume",
                value=self._adaptive_volume_strength,
                options=[
                    PlayerOptionEntry(
                        key=str(strength),
                        name=label,
                        type=PlayerOptionType.INTEGER,
                        value=strength,
                    )
                    for strength, label in ADAPTIVE_VOLUME_MODES
                ],
            ),
        ]
        devices = self._prov.audio_devices
        if not self._is_dlna and devices:
            current_index = (
                self._active_audio_device_index
                if self._active_audio_device_index is not None
                else devices[0].index
            )
            options.append(
                PlayerOption(
                    key=OPTION_AUDIO_DEVICE,
                    name="Audio Output Device",
                    type=PlayerOptionType.INTEGER,
                    translation_key="audio_device",
                    value=current_index,
                    options=[
                        PlayerOptionEntry(
                            key=str(device.index),
                            name=device.display_name,
                            type=PlayerOptionType.INTEGER,
                            value=device.index,
                        )
                        for device in devices
                    ],
                )
            )
        self._attr_options = options

    def _apply_playback_info(self, info: JRiverPlaybackInfo) -> None:
        """Apply polled JRiver playback telemetry and link topology to player attributes."""
        self._attr_available = True
        if info.zone_name:
            self._zone_name = info.zone_name
            self._attr_name = info.zone_name

        if info.volume is not None:
            self._attr_volume_level = max(0, min(100, round(info.volume * 100)))
        self._attr_volume_muted = info.is_muted

        playback_state = map_jriver_state(info.state, info.status)
        self._attr_playback_state = playback_state
        self._last_duration_ms = info.duration_ms

        if playback_state == PlaybackState.IDLE:
            self._attr_elapsed_time = None
            self._attr_elapsed_time_last_updated = None
            self._attr_active_source = None
            self._current_stream_url = None
            self._enqueued_next_url = None
            self._enqueued_next_media = None
            self._attr_current_media = None
        else:
            self._attr_elapsed_time = info.position_ms / 1000.0
            self._attr_elapsed_time_last_updated = time.time()
            self._sync_current_media(info)

        self._sync_linked_zones(info.linked_zones)
        self._rebuild_options()
        self.update_state()

    def _sync_current_media(self, info: JRiverPlaybackInfo) -> None:
        """Update active source and current media from polled JRiver playback info."""
        filename = info.filename
        # Detect gapless transition into the previously enqueued Music Assistant track.
        if filename and self._enqueued_next_url and filename == self._enqueued_next_url:
            self._current_stream_url = self._enqueued_next_url
            self._attr_current_media = self._enqueued_next_media
            self._enqueued_next_url = None
            self._enqueued_next_media = None
            self._attr_active_source = self.protocol_id
            self.set_current_media(uri=filename, clear_all=False)
            return

        streams_base = self.mass.streams.base_url
        is_ma_stream = bool(
            filename
            and (
                filename == self._current_stream_url
                or (streams_base and filename.startswith(streams_base))
            )
        )
        if is_ma_stream:
            self._attr_active_source = self.protocol_id
            self.set_current_media(uri=filename, clear_all=False)
            return

        if filename or info.name:
            self._attr_active_source = SOURCE_JRIVER_LIBRARY
            image_url = self._client.build_media_url(info.image_url) if info.image_url else None
            duration = info.duration_ms // 1000 if info.duration_ms > 0 else None
            self.set_current_media(
                uri=filename or f"jriver://file/{info.file_key}",
                clear_all=True,
                title=info.name or None,
                artist=info.artist or None,
                album=info.album or None,
                image_url=image_url,
                duration=duration,
            )

    def _sync_linked_zones(self, linked_zone_names: tuple[str, ...]) -> None:
        """Reconcile Music Assistant sync group membership from JRiver ``LinkedZones``."""
        resolved = self._prov.resolve_linked_group(linked_zone_names)
        if resolved is None:
            if self._attr_group_members:
                self._attr_group_members = []
                self._prov.clear_link_leader(self._zone_id)
            return
        leader, members = resolved
        member_ids = [member.protocol_id for member in members]
        if leader is self:
            self._attr_group_members = member_ids
        else:
            self._attr_group_members = []
            if leader._attr_group_members != member_ids:
                leader._attr_group_members = member_ids
                leader.update_state()
