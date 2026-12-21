# Troubleshooting

- Tool not found: run check. Point FAMILY_FILM_FFMPEG and FAMILY_FILM_FFPROBE at executables or set the paths in tools. This setup discovers the portable FFmpeg distribution in .tools/ffmpeg.
- Speech unavailable: check paths.model and the offline base files. CPU with int8 is the tested default. CUDA and its matching libraries require separate verification.
- Unsupported HEIC, HEVC or HDR: look in the manifest's skipped list. Use an FFmpeg build supporting the input codec and the zscale/tonemap filters for HDR. If necessary, export a compatible copy from another tool and retain the original separately.
- Source hash changed: run scan and analyze again before modifying or reusing the edit plan. Never replace a source to fix a render result.
- Failed output checks: inspect the project's reports and error logs. Review black intervals and clipping, inspect the plan, then re-render. An intentional black screen longer than the threshold needs an explicit quality setting and human review.
- Too little footage: the report records the difference between the requested duration and the selected timeline. Add footage or request a shorter video.
- Captions lack glyphs in burn mode: make a font supporting those characters available to libass, or use soft subtitles and verify them in the intended player.
