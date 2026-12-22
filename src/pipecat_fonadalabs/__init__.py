"""FonadaLabs speech services for Pipecat.

- :class:`FonadaLabsSTTService` — Kapture 3.1 speech-to-text.
- :class:`FonadaLabsTTSService` — Klone v3 Flash streaming text-to-speech.
- :func:`fetch_catalog` — the languages and voices you can use.
"""

from .catalog import FonadaLabsCatalog, FonadaLabsVoice, fetch_catalog
from .stt import FonadaLabsSTTService, FonadaLabsSTTSettings
from .tts import FonadaLabsTTSService, FonadaLabsTTSSettings

__version__ = "0.1.0"

__all__ = [
    "FonadaLabsCatalog",
    "FonadaLabsSTTService",
    "FonadaLabsSTTSettings",
    "FonadaLabsTTSService",
    "FonadaLabsTTSSettings",
    "FonadaLabsVoice",
    "fetch_catalog",
]
