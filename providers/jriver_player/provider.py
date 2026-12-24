"""JRiver Media Center Player Provider implementation."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, cast

from music_assistant_models.config_entries import ConfigEntry
from music_assistant_models.enums import ConfigEntryType
from music_assistant_models.errors import LoginFailed, SetupFailedError

from music_assistant.constants import CONF_PASSWORD, CONF_USERNAME, CONF_VERIFY_SSL
from music_assistant.models.player_provider import PlayerProvider

from .client import (
    JRiverAudioDevice,
    JRiverAuthError,
    JRiverClient,
    JRiverError,
    JRiverServerInfo,
    JRiverZone,
    normalize_server_url,
)
from .constants import (
    CONF_ACCESS_KEY,
    CONF_DSP_PRESETS,
    CONF_INCLUDE_DLNA_ZONES,
    CONF_URL,
    ZONE_REFRESH_INTERVAL,
)
from .player import JRiverPlayer, zone_protocol_id

if TYPE_CHECKING:
    from collections.abc import Iterable


class JRiverPlayerProvider(PlayerProvider):
    """Player provider for JRiver Media Center playback zones via MCWS."""

    client: JRiverClient
    _server_info: JRiverServerInfo
    _zones: dict[int, JRiverZone]
    _players: dict[int, JRiverPlayer]
    _audio_devices: list[JRiverAudioDevice]
    _link_leaders: dict[frozenset[int], int]
    _unloading: bool = False

    @property
    def server_info(self) -> JRiverServerInfo:
        """Return server metadata fetched from ``MCWS/v1/Alive``."""
        return self._server_info

    @property
    def audio_devices(self) -> list[JRiverAudioDevice]:
        """Return the available local audio output devices on the JRiver server."""
        return self._audio_devices

    @property
    def include_dlna_zones(self) -> bool:
        """Return whether JRiver DLNA renderer zones should be exposed as players."""
        return bool(self.get_config_value(CONF_INCLUDE_DLNA_ZONES, False))

    @property
    def dsp_presets(self) -> list[str]:
        """Return the user-configured JRiver DSP Studio preset names."""
        raw = cast("list[str]", self.get_config_value(CONF_DSP_PRESETS, []) or [])
        seen: set[str] = set()
        presets: list[str] = []
        for entry in raw:
            name = entry.strip()
            if name and name not in seen:
                seen.add(name)
                presets.append(name)
        return presets

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return provider-level options editable after initial setup."""
        return (
            ConfigEntry(
                key=CONF_INCLUDE_DLNA_ZONES,
                type=ConfigEntryType.BOOLEAN,
                default_value=False,
                required=False,
            ),
            ConfigEntry(
                key=CONF_DSP_PRESETS,
                type=ConfigEntryType.STRING,
                default_value=[],
                required=False,
                multi_value=True,
                category="advanced",
            ),
        )

    async def handle_async_init(self) -> None:
        """Initialize the MCWS client, authenticate, and fetch initial zone metadata."""
        self._unloading = False
        self._zones = {}
        self._players = {}
        self._audio_devices = []
        self._link_leaders = {}

        raw_url = cast("str", self.get_setup_value(CONF_URL) or "")
        try:
            base_url = normalize_server_url(raw_url)
        except ValueError as err:
            raise SetupFailedError(f"Invalid JRiver server URL: {err}") from err

        username = cast("str | None", self.get_setup_value(CONF_USERNAME) or None)
        password = cast("str | None", self.get_setup_value(CONF_PASSWORD) or None)
        access_key = cast("str | None", self.get_setup_value(CONF_ACCESS_KEY) or None)
        verify_ssl = self.get_setup_value(CONF_VERIFY_SSL)
        use_verify_ssl = True if verify_ssl is None else bool(verify_ssl)
        http_session = self.mass.http_session if use_verify_ssl else self.mass.http_session_no_ssl

        self.client = JRiverClient(
            base_url=base_url,
            http_session=http_session,
            username=username,
            password=password,
            access_key=access_key,
        )

        try:
            self._server_info = await self.client.alive()
            await self.client.authenticate()
            zones = await self.client.get_zones()
        except JRiverAuthError as err:
            raise LoginFailed(f"Authentication failed for JRiver at {base_url}") from err
        except JRiverError as err:
            raise SetupFailedError(f"Unable to connect to JRiver at {base_url}: {err}") from err

        self._zones = {zone.zone_id: zone for zone in zones}
        with suppress(JRiverError):
            self._audio_devices = await self.client.list_audio_devices()

    async def loaded_in_mass(self) -> None:
        """Discover initial zones and schedule periodic zone refresh."""
        await self.discover_players()
        self._schedule_zone_refresh()

    async def unload(self, is_removed: bool = False) -> None:
        """
        Cancel scheduled zone refreshes and release provider bookkeeping.

        :param is_removed: True when the provider configuration is being removed.
        """
        self._unloading = True
        self.mass.cancel_timer(self._refresh_task_id)
        self._players.clear()
        self._link_leaders.clear()

    async def discover_players(self) -> None:
        """Register every eligible JRiver zone that does not yet have an attached protocol."""
        for zone in self._zones.values():
            if zone.is_dlna and not self.include_dlna_zones:
                continue
            protocol_id = zone_protocol_id(self.instance_id, zone)
            player = self._players.get(zone.zone_id)
            if (player is not None and self.get_protocol(protocol_id) is player) or (
                not self.mass.players.wants_protocol(protocol_id)
            ):
                continue
            if player is None:
                player = JRiverPlayer(self, zone)
                self._players[zone.zone_id] = player
            else:
                player.update_zone_metadata(zone)
            await self.mass.players.register(player)
            if self.get_protocol(protocol_id) is player:
                with suppress(JRiverError):
                    await player.poll()

    async def on_protocol_removed(self, protocol_id: str) -> None:
        """
        Forget a removed zone protocol so it can be re-discovered cleanly if re-added.

        :param protocol_id: Protocol ID of the removed player.
        """
        for zone_id, player in list(self._players.items()):
            if player.protocol_id == protocol_id:
                self.forget_zone(zone_id)
                break

    def forget_zone(self, zone_id: int) -> None:
        """
        Drop cached protocol bookkeeping for a zone.

        :param zone_id: JRiver zone ID to forget.
        """
        self._players.pop(zone_id, None)
        self.clear_link_leader(zone_id)

    def zone_player(self, zone_id: int) -> JRiverPlayer | None:
        """
        Return the player protocol for a JRiver zone ID, if registered.

        :param zone_id: JRiver zone ID.
        """
        return self._players.get(zone_id)

    def zone_player_by_name(self, zone_name: str) -> JRiverPlayer | None:
        """
        Return the player protocol matching a JRiver zone name, if registered.

        :param zone_name: Exact JRiver zone name as reported in ``LinkedZones``.
        """
        for player in self._players.values():
            if player.zone_name == zone_name:
                return player
        return None

    def register_link_leader(self, zone_ids: Iterable[int], leader_zone_id: int) -> None:
        """
        Record the Music Assistant group leader for a set of linked JRiver zones.

        :param zone_ids: All JRiver zone IDs participating in the link group.
        :param leader_zone_id: Zone ID acting as the group leader.
        """
        key = frozenset(zone_ids)
        # Drop any stale entries overlapping with this new topology.
        for existing in list(self._link_leaders):
            if not existing.isdisjoint(key):
                del self._link_leaders[existing]
        if len(key) > 1:
            self._link_leaders[key] = leader_zone_id

    def clear_link_leader(self, zone_id: int) -> None:
        """
        Remove a zone from tracked linked-zone leader mappings.

        :param zone_id: JRiver zone ID leaving a link group.
        """
        for existing, leader in list(self._link_leaders.items()):
            if zone_id not in existing:
                continue
            del self._link_leaders[existing]
            remaining = existing - {zone_id}
            if len(remaining) > 1 and leader in remaining:
                self._link_leaders[remaining] = leader

    def resolve_linked_group(
        self, linked_zone_names: tuple[str, ...]
    ) -> tuple[JRiverPlayer, list[JRiverPlayer]] | None:
        """
        Resolve JRiver ``LinkedZones`` names into a leader and ordered member list.

        :param linked_zone_names: Zone names reported by ``Playback/Info.LinkedZones``.
        :return: ``(leader, members)`` with the leader first, or ``None`` if unlinked.
        """
        if len(linked_zone_names) < 2:
            return None
        resolved: list[JRiverPlayer] = []
        seen_ids: set[int] = set()
        for zone_name in linked_zone_names:
            player = self.zone_player_by_name(zone_name)
            if player is not None and player.zone_id not in seen_ids:
                resolved.append(player)
                seen_ids.add(player.zone_id)
        if len(resolved) < 2:
            return None

        key = frozenset(seen_ids)
        leader_id = self._link_leaders.get(key)
        leader = next((p for p in resolved if p.zone_id == leader_id), None)
        if leader is None:
            # Externally linked group: pick a deterministic leader (lowest zone ID).
            leader = min(resolved, key=lambda p: p.zone_id)
            self._link_leaders[key] = leader.zone_id

        others = sorted(
            (p for p in resolved if p.zone_id != leader.zone_id),
            key=lambda p: p.zone_id,
        )
        return leader, [leader, *others]

    @property
    def _refresh_task_id(self) -> str:
        """Return the timer task ID used for periodic zone refreshes."""
        return f"jriver_player_zone_refresh_{self.instance_id}"

    def _schedule_zone_refresh(self) -> None:
        """Schedule the next periodic zone refresh via Music Assistant's timer scheduler."""
        if self._unloading:
            return
        self.mass.call_later(
            ZONE_REFRESH_INTERVAL,
            self._refresh_zones,
            task_id=self._refresh_task_id,
        )

    async def _refresh_zones(self) -> None:
        """Refresh JRiver zones and audio devices to reflect server changes."""
        try:
            zones = await self.client.get_zones()
        except JRiverError as err:
            self.logger.debug("JRiver zone refresh failed: %s", err)
            self._schedule_zone_refresh()
            return

        with suppress(JRiverError):
            self._audio_devices = await self.client.list_audio_devices()

        new_zones = {zone.zone_id: zone for zone in zones}
        self._zones = new_zones

        # Mark zones that disappeared from JRiver as unavailable; update metadata on survivors.
        for zone_id, player in list(self._players.items()):
            zone = new_zones.get(zone_id)
            if zone is None or (zone.is_dlna and not self.include_dlna_zones):
                player.set_unavailable()
            else:
                player.update_zone_metadata(zone)

        await self.discover_players()
        self._schedule_zone_refresh()
