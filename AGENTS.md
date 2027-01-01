# Notes for agents

What the application does and how to set it up: [README.md](README.md). Which setting solves which
problem: [docs/tuning.md](docs/tuning.md). Terms: [GLOSSARY.md](GLOSSARY.md). Decisions behind the
planned GUI: [docs/adr](docs/adr).

## Restoring pictures

`config.toml` and `review/` stand for the config in use (`-c` or `PHR_CONFIG` can name another one) and
its `review_dir`.

1. `mise run doctor` must exit with 0.
2. `mise run sample 20`. The summary is JSON on stdout. It needs `input_dir`: if the config has only an
   inbox, ask the user for a folder with copies of some scans and set it. `status`, `review` and `clean`
   then need `--inbox` to show the inbox.
3. Look at every `review/overview_###.jpg`, then at `review/images/<id>.jpg` of each picture with
   warnings (`mise run status --json`).
4. Check what the measurements cannot decide: dusk and interiors that became bright, sunsets and lamp
   light that became neutral, a wrong `scene_key` in the manifest.
5. Change `config.toml` and go back to 2. Prefer an override for a batch to a change for all, and
   write the reason into a comment.
6. Start `mise run restore` or `mise run watch` only after the user has approved the sample.

Boundaries:

- `input_dir` is only read. Delete results, backups, `05_originals` or `99_failed` only if the user
  asks for it.
- While `phr watch` runs, leave `02_processing` alone.
- Turn on `steps.faces` only if the user asks for it: it can change how a person looks.

## Changing the code

- Raise `VERSION` in the module when a step (`crates/phr-core/src/steps/`), a pipeline stage
  (`crates/phr-app/src/pipeline/`) or the export can give another result. The cache follows it, not
  the code. Dust detection also uses the face detection in `faces.rs`: if that changes, raise both.
- A new or changed default goes into `crates/phr-core/src/config/schema.rs` and
  `config.example.toml`.
- Judge a change to the picture by numbers and by looking at the sheets:

  | Step | Measure |
  |---|---|
  | dust | `mise run eval-dust`; not damaging details counts more than finding all dust |
  | border | `mise run smear-testdata` once, then `mise run eval-border` |
  | all | `mise run eval-real` before and after, on the user's own slides; setup in `crates/phr-app/examples/eval_real.rs` |

  The first `eval-real` needs `--save "<reason>"`: run it before the change. Later it tells what moved,
  not whether that is better. The user decides, and only then are the new values saved.
- Fix the cause for all pictures instead of tuning for one.
- Slides in `testdata/` are private. Their names, contents and measured values stay out of code,
  commits and pull requests.
- Tools: change `mise.toml`, then run `mise lock`. ExifTool checksums come from
  https://exiftool.org/checksums.txt.
- ONNX Runtime, the CUDA packages (`crates/phr-app/src/runtime.rs`) and `ort` in `Cargo.toml` belong
  together: upgrade them in one change.
- Done means that `mise run test` and `mise run lint` pass, and `mise run ui-e2e` after a change in
  `ui/`.

## Changing the desktop app

`ui/` holds the Angular pages, `crates/phr-desktop` the window and the commands they call,
`crates/phr-service` all rules. A rule never goes into the pages or the window.

- Follow https://angular.dev/assets/context/best-practices.md.
- Only `src/app/set/backend.ts` calls the program, so that a browser version can replace it.
- Angular Material owns controls, colors and fonts: change them in `src/styles.scss`. Tailwind arranges
  our own elements, never `mat-*` elements, and only has the colors of `src/tailwind.css`.
- Surfaces stay neutral gray: a tinted one changes how a photo beside it looks.
- Pictures reach the page converted to sRGB (`crates/phr-io/src/display.rs`).
- Mark every text with `i18n` or `$localize`. After a change run `mise run ui-i18n`, take the new texts
  over into `src/locale/messages.de.xlf` and delete `messages.xlf`. A missing text fails the build.
- Lists never move by themselves, and every action works with the keyboard.
