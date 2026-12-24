# JRiver Media Center Player Provider

Native player provider for JRiver Media Center using the Media Center Web Service (MCWS) v1 HTTP API.

## Architecture

- **`client.py`** — Async MCWS v1 HTTP client reusing `mass.http_session` (or `mass.http_session_no_ssl` when SSL verification is disabled) and IO-free XML parsers built on `defusedxml`. Supports unauthenticated LAN access, HTTP Basic authentication with automatic session token acquisition/refresh via `MCWS/v1/Authenticate`, and direct Access Key / Token authentication.
- **`setup_flow.py`** — Interactive setup flow collecting the server URL (normalizing bare hosts/IPs to default port `52199`), optional credentials or Access Key, and SSL verification toggle.
- **`provider.py`** (`JRiverPlayerProvider`) — Connects to a JRiver Media Center server, discovers zones via `MCWS/v1/Playback/Zones`, exposes each eligible zone as a `JRiverPlayer`, tracks linked-zone leadership, and periodically refreshes the zone and local audio device lists. DLNA renderer zones are skipped by default (`include_dlna_zones=False`) to avoid duplicating DLNA devices already discovered natively by Music Assistant.
- **`player.py`** (`JRiverPlayer`) — `PlayerProtocol` implementation for a single JRiver zone:
  - **Streaming & Gapless Queueing**: Uses `Playback/ClearPlaylist` + `Playback/PlayByFilename?Location=End` to start a Music Assistant stream and `Playback/PlayByFilename?Location=Next` (trimming any stale upcoming items via `Playback/EditPlaylist`) for gapless `enqueue_next_media` playback. Streams WAV (lossless) and MP3 via `Delivery.FILE` so JRiver receives exact track durations, supports byte-range seeking, and does not prematurely consume single-use streams when probing queued URLs. Track title, artist, album artist, album, and cover art URL (`Image File`) are pushed in a single `File/SetInfo` (`Dirty=0`) call when credentials have write access; ICY metadata is also enabled for endless streams.
  - **Transport, Seek & Volume**: Maps `Playback/Play`, `Playback/Pause`, `Playback/Stop`, `Playback/Next`, `Playback/Previous`, `Playback/Position` (ms), `Playback/Volume` (`0.0..1.0`), and `Playback/Mute`.
  - **Multi-Room Sync (`SET_MEMBERS`)**: Maps Music Assistant sync grouping onto JRiver's native `Playback/LinkZones` and `Playback/UnlinkZones` endpoints and reconciles external links reported by `Playback/Info.LinkedZones`.
  - **DSP & Audio Output Controls**: Exposes user-configured JRiver DSP Studio presets via `SELECT_SOUND_MODE` (`Playback/LoadDSPPreset`), plus `Loudness`, `Adaptive Volume`, and local `Audio Output Device` selection via `PlayerFeature.OPTIONS`.

## Polling and State

MCWS does not push state changes, so each `JRiverPlayer` uses Music Assistant's adaptive polling (`2s` while playing, `10s` while idle) against `Playback/Info?Fields=Filename`. Mute state is read from `VolumeDisplay` in `Playback/Info` rather than calling `Playback/Mute` without `Set` (which unmutes the zone in JRiver). When JRiver reports `State=3` with an aborting/stopping status right after a stop, it is mapped to `PlaybackState.IDLE` to avoid transient playing flicker.
