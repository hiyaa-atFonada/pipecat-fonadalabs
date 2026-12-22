# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-22

### Changed

- Migrate segmented STT to Kapture 3.1 (`POST /v1/speech-to-text`) with automatic language detection, code-mix mode, hot words, and fallback language support.

## [0.1.0] - 2026-12-18

### Added

- `FonadaLabsSTTService`: Kapture v3 speech-to-text (segmented, one request per utterance).
- `FonadaLabsTTSService`: Klone v3 Flash streaming text-to-speech (24 kHz PCM).
- `fetch_catalog()`: languages and voices supported by FonadaLabs.
- Foundational example and a full voice agent example with language and voice selection.
