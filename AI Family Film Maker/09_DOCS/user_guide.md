# User guide

Open PowerShell in the project checkout. Run the README setup and use a lowercase project ID. By default the media folders and all analysis work are outside OneDrive under LOCALAPPDATA.

1. Copy source photos and videos into 01_INPUT/photos and 01_INPUT/videos. Subfolders are supported. The tool reads originals in place.
2. If you choose a soundtrack, place audio you have permission to use in 01_INPUT/music and supply its relative filename with --music and --music-rights.
3. Start with run. Add --transcribe for offline speech recognition. Use soft subtitles in settings for a switchable track, burn for an embedded visual overlay, and off to suppress captions.
4. Open the output reports and the final film. Preview contact sheets under the work directory. Use the plan JSON for human edits, preserving fields and validated time ranges. Import it or edit the saved plan and run render --reuse-plan followed by validate.
5. To use GPT, generate a local packet with gpt-packet --prepare-private-packet. Inspect its selected images, preferences, and transcript excerpts. Approve that exact dataset before separately sharing it with any external service. Whole source videos and filenames are omitted from the packet. Use the prompts in 07_PROMPTS and include the current plan/schema when needed.
6. Import a returned plan with import-plan. Import semantic or manual scores with import-annotations. Use feedback with a local JSON file containing a notes string. Feedback is available to the next approved GPT packet.

The default natural daily-life preset targets 75 seconds. Travel targets 240, growing-up 180, and annual review 420. Set --duration to override. A short set of sources may yield a shorter film, recorded explicitly in the report.
