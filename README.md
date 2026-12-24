# JRiver Media Center Providers for Music Assistant

Community Catalog providers adding native **JRiver Media Center** support to [Music Assistant](https://music-assistant.io/) via the Media Center Web Service (MCWS) v1 API:

- **`jriver_player`** ([providers/jriver_player](providers/jriver_player/README.md)) — Native **Player Provider** (**JRiver Media Center Player**) exposing JRiver playback zones with gapless queueing, seek, volume/mute, linked-zone multi-room sync (`SET_MEMBERS`), DSP Studio presets (`SELECT_SOUND_MODE`), Loudness/Adaptive Volume/Audio Output Device controls (`OPTIONS`), and live track metadata + cover art display.
- **`jriver_server`** ([providers/jriver_server](providers/jriver_server/README.md)) — Native **Music Source Provider** (**JRiver Media Center Server**) syncing your JRiver audio library (artists, albums, tracks, genres, R128/ReplayGain loudness), playlists & Smartlists, search, lyrics, native JRiver Audio Views, bit-perfect HTTP streaming (`File/GetFile`), server-side cover art proxying (`File/GetImage`), and completed play reporting (`File/Played`).

## Prerequisites

Enable **Media Network** in JRiver Media Center (`Tools → Options → Media Network`).

- **JRiver Media Center Player (`jriver_player`)**: Works with or without authentication; configuring a Media Network username & password with write access is recommended so Music Assistant can populate track metadata and cover art in JRiver's Playing Now / Theater View.
- **JRiver Media Center Server (`jriver_server`)**: Connects to your JRiver Media Network server (HTTP or HTTPS, default port `52199`).

## Testing Locally with Music Assistant (`--dev-providers`)

Run Music Assistant in developer mode pointing at this repository:

```bash
python -m music_assistant --dev-providers /path/to/music-assistant-jriver --log-level debug
```

Music Assistant's Community Catalog dev loader automatically discovers both `providers/jriver_player` and `providers/jriver_server`.

## Submitting to the Music Assistant Community Catalog

1. Push this repository to GitHub as a **public, unarchived** repository (e.g. `sjhilton1978/music-assistant-jriver`) and create a GitHub release tag (e.g. `v0.1.0`).
2. Verify `manifest.json` `codeowners`, `documentation`, and `support_url` match your repository.
3. Submit the repository to the [Music Assistant Community Catalog](https://github.com/music-assistant/community-catalog).

## License

Licensed under the [Apache License 2.0](LICENSE).
