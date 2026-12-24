# JRiver Media Center Server Music Provider

Stream your JRiver Media Center audio library, playlists, Smartlists, and native Audio Views directly in Music Assistant via the JRiver Media Center Web Service (MCWS) v1 API.

## Architecture

- **`client.py`** (`JRiverLibraryClient`) — Async MCWS v1 HTTP client reusing `mass.http_session` (or `mass.http_session_no_ssl` when SSL verification is disabled). Parses XML payloads with `defusedxml` and offloads large JSON responses (`Files/Search`) to a worker thread via `asyncio.to_thread` to keep the event loop responsive.
- **`parsers.py`** — Synchronous, IO-free parsers mapping JRiver track JSON and playlist XML into Music Assistant models (`Artist`, `Album`, `Track`, `Playlist`) with compact `ItemMapping` references, R128/ReplayGain → LUFS loudness conversion, and compilation normalization (`(Multiple Artists)` → `Various Artists`).
- **`provider.py`** (`JRiverMusicProvider`) — Because JRiver is a flat file-tag database without native artist or album primary keys, the provider maintains a lightweight revision-keyed in-memory index (validated against `MCWS/v1/Library/GetRevision` and cleared on `unload()`) using deterministic SHA-256 artist/album IDs. A single compact `Files/Search` call feeds artists, albums, tracks, relational lookups, and search cooperatively without N+1 queries. Playlist listings, single-track detail lookups (including lyrics), and playlist tracks use Music Assistant's `@use_cache`.
- **Streaming & Cover Art** — `get_stream_details()` hands Music Assistant's stream pipeline an authenticated, server-side `MCWS/v1/File/GetFile` URL (`Playback=0`, full HTTP byte-range seeking) that is never serialized to clients. Cover art is stored as compact `file:<key>` paths (`remotely_accessible=False`) and resolved server-side via `resolve_image()` (`MCWS/v1/File/GetImage`).

## Features

- **Full library sync**: Syncs artists, albums, tracks, audio format details (FLAC, DSD/DSF, WAV, AIFF, ALAC/AAC, MP3, WMA, OGG, Opus, APE, WavPack), genres, release years, and R128/ReplayGain loudness metadata.
- **Bit-perfect HTTP streaming**: Streams original untouched files via `MCWS/v1/File/GetFile` with full HTTP byte-range seeking support.
- **Playlists & Smartlists**: Imports regular audio playlists (with add, remove, move, and create support for non-read-only accounts) plus optional read-only JRiver Smartlists.
- **Secure cover art proxying**: Resolves artwork server-side via `MCWS/v1/File/GetImage` without exposing JRiver credentials or tokens to clients.
- **Lyrics & play count reporting**: Fetches embedded lyrics on track detail views and optionally updates JRiver play counts via `MCWS/v1/File/Played` when tracks finish playing.
- **Native JRiver Views**: Browse JRiver's configured Audio Views (`Browse/Children` and `Browse/Files`) alongside standard Artists, Albums, Tracks, and Playlists folders.

## Configuration

Enable Media Network in JRiver Media Center (`Tools -> Options -> Media Network`) and provide:

- **Server URL**: Hostname, IP address, or full HTTP(S) URL (port defaults to `52199` if omitted).
- **Username / Password** (optional): Media Network credentials if authentication is enabled.
- **Access Key / Token** (optional, advanced): MCWS Access Key or authentication token.
- **Verify SSL** (advanced): Disable only if connecting over HTTPS with a self-signed certificate.
- **Include Smartlists**: Toggle importing audio Smartlists (enabled by default).
- **Include Recent Playing Now playlists** (advanced): Toggle importing JRiver's auto-generated history playlists (disabled by default).
- **Report completed plays to JRiver**: Update JRiver play statistics when tracks finish playing (enabled by default).
