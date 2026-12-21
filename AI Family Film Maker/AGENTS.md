# AI Family Film Maker

- Purpose: build family films with a local Python CLI and optional GPT editorial review.
- Scope: `AI Family Film Maker/` in the [AI Playgrounds repository](https://github.com/Datsam8866/AI-Playgrounds), branch `main`.
- Project cockpit: `AI Playgrounds/AI Family Film Maker 工作筆記.md` in `C:\Users\dat_s\OneDrive\Documents\Obsidian Vault`.
- AI Memory: Not configured: namespace provisioning required.

## Workflow

- Start with the README status, the latest cockpit entry, and `git status --short --branch -- .` from this directory.
- Update the README and cockpit after meaningful milestones. Change this file only when stable project rules change.
- Scope Git operations to relevant project files. Publish or deploy only with explicit authorization.
- Run `.venv/Scripts/python.exe -m family_film check` and `.venv/Scripts/python.exe -m pytest -q` from the checkout.

## Media and credentials

- Keep private media, transcripts, edits, and SQLite data in the configured runtime outside synced folders. Use synthetic media for tests.
- Read originals in place and verify their hashes. Obtain approval for the exact items before any cloud transfer.
- Keep keys, tokens, and service credentials outside the repository and cockpit.
