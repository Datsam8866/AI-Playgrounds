# Token strategy

Scanning, analysis, scoring arithmetic, schema validation, rendering, transcription, and automated QA run locally with zero LLM tokens. Asset hashes and the clip analysis configuration control incremental processing.

The GPT packet includes at most ai.max_frames keyframes, at most ai.max_transcript_chars transcript characters, selected scene ranges, the project brief, and up to three recent feedback notes. The first pass favors diverse sources and high-value marked material. For a second pass, supply one or more --media-id flags. Identical packets are reused, and imported semantic annotations are tied to the originating local cache version.

Cloud transfer and retry are operator actions. The CLI sends no packet and invokes no LLM. After a separately approved GPT run, use token-usage with the approved packet path, model, and actual counts if available. Unknown counts remain NULL in SQLite. Planning and review can use different models in a manually controlled workflow. Current runtime has no automatic model switching.
