# Architecture

1. Scan hashes source bytes, probes streams, records unsupported files, and stores a manifest and metadata.
2. Analyze produces scene cuts on reduced proxies, bounded scene-aware keyframes, blur/brightness/motion metrics, audio activity, and optional local transcripts. SQLite caches results and their backing keyframe files.
3. Plan selects unique source intervals, uses supplied semantic scores where available, inserts a story highlight, and validates a JSON timeline before encoding.
4. Render trims and normalizes media to square pixels and constant FPS. FFmpeg applies fades or crossfades, mixes authorized music, normalizes loudness, and writes captions.
5. Review decodes the complete draft, checks stream properties, silence-independent audio presence, clipping, black segments, captions and source integrity. Run retries within the configured limit. Only a passing draft is exported to final.
6. Optional GPT handoff uses selected frames and nearby transcript excerpts. The operator controls any external transfer. Import plans and semantic annotations through the same validation as local work.

Runtime paths are configurable. Input media can be shared between project IDs, while work, logs, outputs, and DB records are isolated by ID. Give projects a different input path in their own configuration if their source collections should be separate.

The CLI uses FFmpeg for both video processing and local PCM extraction before Whisper inference. This keeps input decode and timestamp handling in one tool. OpenCV is used for visual metrics and PySceneDetect for scene detection. Reduced proxies are removed automatically after scene detection.
