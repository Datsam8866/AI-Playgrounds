# AI Family Film Maker

A Windows CLI that turns photos and videos into an H.264/AAC family film using local analysis, an editable production plan, and FFmpeg.

## Current Status

- V1 scans and analyzes media, drafts an edit plan, renders and checks a movie, and exports passing drafts.
- SQLite reuses unchanged analyses. Whisper transcription is optional and runs offline. The optional GPT packet is created locally for manual review and approved transfer.
- The 16-second synthetic demo passed all 15 output checks. Default output is 1920 × 1080 at 30 fps.

## Next Action

- Once the first batch is in the local input folders, run a 30–60 second Daily Life edit entirely on-device. Review story pacing, original sound, and captions.

## Open Issues

- Real family footage, device-specific HEIC variants, GPU inference, and subjective film quality still need validation.
- AI Memory is pending namespace provisioning. The V1 CLI uses local SQLite.

## Last Updated

- 2026-12-22 07:28 +08:00

## Setup

Use PowerShell in the project folder. This workstation has a Python 3.12 virtual environment and portable FFmpeg 9.1. For another Windows machine, install Python 3.12 and a build of FFmpeg with `ffprobe`, `libx264`, `libass`, and `zscale`. Put the executables on PATH or configure their paths in `05_CONFIG/settings.yaml`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m family_film check
```

The installed Faster-Whisper base model is in `.tools/models/base`. For an offline speech run on another machine, first download the base model there with permission or point `paths.model` to an existing local CTranslate2 model. Runtime transcriptions use local model files.

## Run a project

The checkout may live in OneDrive. By default all inputs, reports, transcripts, render files, and the database are under `%LOCALAPPDATA%\AI-Family-Film-Maker`. Set `runtime_root` and the input/output paths in a private settings file to use another local disk. Each project ID gets its own workspace, output, and history. A project-specific config can also set a separate input directory.

```powershell
$ff = '.\.venv\Scripts\python.exe'
& $ff -m family_film --project first-film scan
```

Place photos in `01_INPUT/photos` and videos in `01_INPUT/videos` below the runtime root. Place a soundtrack you have rights to in `01_INPUT/music` if needed.

```powershell
& $ff -m family_film --project first-film run --preset daily_life --duration 60 --transcribe
```

For a soundtrack, add `--music soundtrack.wav --music-rights`. For selectable captions set `planning.subtitle_mode: "soft"` in your settings. Use `--no-transcribe` to disable speech processing. Reports and passing films are under `03_OUTPUT/first-film/reports` and `03_OUTPUT/first-film/final`.

To run phases separately or revise an edit, use these commands after adding the input files.

```powershell
& $ff -m family_film --project first-film scan
& $ff -m family_film --project first-film analyze --transcribe
& $ff -m family_film --project first-film plan --preset daily_life
& $ff -m family_film --project first-film render --reuse-plan
& $ff -m family_film --project first-film validate
```

The saved plan is `02_WORKSPACE/first-film/edit_plans/edit_plan.json`. Use `import-plan <file>` to validate and import a different plan, followed by render and validate. To prepare a local GPT packet, run `gpt-packet --prepare-private-packet` with your project ID. Review the packet and approve any external transfer separately.

## Verification

```powershell
& $ff -m pytest -q
```

The test suite uses synthetic media. It checks edit-plan validation, digest integrity, cache reuse and incremental analysis, project isolation, crossfades, soft and burned captions, 90-degree rotation, variable frame rates, HDR to SDR conversion, and rejection of a corrupt draft. The separate 16-second 1080p synthetic demo passed 15 output checks and reused all five analyses on repeat.

See [user guide](09_DOCS/user_guide.md), [architecture](09_DOCS/architecture.md), [database schema](09_DOCS/database_schema.md), [token strategy](09_DOCS/token_strategy.md), and [troubleshooting](09_DOCS/troubleshooting.md).
