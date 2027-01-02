# photo-restorer

Restores digitized slides and photos: removes dust, hairs and scratches, trims smeared scan borders,
reduces grain and corrects faded colors. It keeps the resolution, and with the default settings it
invents detail only where it fills a defect. The optional face restoration can change how a person
looks.

One program, `phr`, does all of it on your own PC. Settings live in one text file, and every picture
gets a before/after sheet, so you can judge the result and adjust it.

- **Originals are safe.** The input folder is only ever read, and `phr` refuses to put results inside
  it. Still, keep a backup of scans you cannot replace, and take away your own write permission on
  the folder if you want to be sure.
- **Made for large sets.** Finished work is kept: after a stop or a changed setting only what is
  affected runs again.
- **Cautious.** Leaving a speck is better than damaging a detail, so some dust will stay.

## Requirements

- Windows or Linux, 64-bit (x86-64).
- An NVIDIA graphics card is recommended. Without one the models run on the processor, which is much
  slower: minutes instead of seconds per picture.
- About 8 GB of disk space, plus the results. With the default settings each picture takes about 10
  bytes per pixel, half of it for the cache: 1.2 GB for a scan of 120 megapixels.
- To build it: [mise](https://mise.jdx.dev), which installs everything else, and a C compiler (on
  Windows the Visual Studio Build Tools with the C++ workload).

## Setup

In the folder of this repository:

```text
mise trust && mise install     # Rust, ExifTool, Python, uv, Node.js
mise run setup                 # builds phr, downloads the GPU runtime and the models, checks all
mise run warmup                # optional: a few minutes now instead of at the first run
```

`mise run setup` can be repeated: what is complete is not downloaded again. `phr` is then
`target/release/phr`.

For a PC without these tools, `mise run dist` puts the application and its models into
`dist/photo-restorer`. Copy that folder; its `START.txt` tells how to go on.

## Restore a folder

```text
target/release/phr init --input "D:/Scans/Slides"   # writes config.toml
mise run sample 20                                  # 20 pictures, spread over the whole set
```

1. Look at all sheets `review/overview_*.jpg`, and at `review/images/` for single pictures.
2. Change `config.toml` if something is off. [docs/tuning.md](docs/tuning.md) lists what to change for
   which problem. Then run the sample again.
3. `mise run restore` processes everything. Ctrl+C or, from another terminal, `phr stop` stops it, and the
   same command goes on later. The PC does not go to sleep by itself while it works. On Linux this needs
   `systemd-inhibit`; without it, turn off automatic sleep.
   It warns if the disk space will not be enough, and stops before a drive is full. To make room, delete
   the large files of the cache with `phr clean --yes`; the results stay. The same
   command then goes on with the rest. A finished picture needs its cache only if you change a setting:
   removing its dust and grain then runs again.
4. `mise run status` lists the pictures with errors or warnings.

| Folder | Content |
|---|---|
| `output/` | the results as 16-bit TIFF and JPEG, in the same sub-folders as the originals, with their metadata and color profile (sRGB if they have no valid RGB one) |
| `review/` | overview sheets, and per picture: before, after, the removed dust in red, a detail at 100 % |
| `manifest/` | one JSON file per picture: settings, measured values, warnings |
| `feedback/` | what you decided about single pictures in the desktop app, with the history; `phr clean` never deletes it |
| `work/` | cache; `phr clean --all` shows its size, with `--yes` it is deleted |

Results are named after the original without its extension. `phr run` therefore refuses a folder that
holds both `a.jpg` and `a.tif`.

## Or let it watch a folder

For scanning over days or weeks: whatever is dropped into the inbox gets restored.

```text
target/release/phr init --inbox "D:/Photo-Restore"  # writes config.toml, creates the folders
mise run watch                                      # until Ctrl+C; `mise run intake` runs once
```

| Folder | Content |
|---|---|
| `01_inbox/` | drop scans here; sub-folders are kept |
| `02_processing/` | in progress; continued after an interruption |
| `03_outbox/` | results |
| `04_review/` | review sheets |
| `05_originals/` | originals of finished pictures, read-only |
| `99_failed/` | originals that failed, each with the reason in `<name>.error.txt`; move them back to `01_inbox` to try again |

To try the settings on a sample first, also set `input_dir` in `config.toml` to a folder outside
`D:/Photo-Restore`, with copies of some scans in the same sub-folders as later in the inbox. `mise run sample 20`
then works as above, with the same settings. From then on `phr status`, `review` and `clean` show the
sample; add `--inbox` for the inbox.

Unlike `phr run`, this mode **moves** the originals, so give it copies if they must stay where they
are. A file is taken when it has not changed for 30 seconds (`stable_seconds`). If a copy can pause
longer than that, finish it next to the inbox and then move it in.

A different picture with a name that is already used becomes `name_2`. The same picture again gets a
new result only if the settings have changed or the old result was deleted.

## Desktop app

The app is in development. It opens a set that has a `config.toml` with an `input_dir`, starts and stops
its runs, and compares before and after. You approve or decline each result, or keep the original, which
is then exported without restoring it. Runs, also those of `phr run`, leave approved results as they are.
Inboxes cannot be opened yet.

`mise run app` builds and opens it. A run goes on when the window is closed, and the app finds it again.
On Linux, building needs the
[system packages of Tauri](https://v2.tauri.app/start/prerequisites/#linux).

## Commands

`target/release/phr --help` describes all commands and the exit codes, `mise tasks` lists the tasks.
More arguments are passed on: `mise run restore --only "Box 07/*"`.

Another config is chosen with `-c <file>` or, for the tasks too, the variable `PHR_CONFIG`.

## Limits

- Reads JPEG, PNG and TIFF. Convert raw files to 16-bit TIFF first.
- Dust is found in the visible picture only. If the scanner has infrared cleaning (Digital ICE, iSRD),
  use it: it is more reliable, except on Kodachrome and black-and-white film.
- Dust on strongly textured areas such as foliage, hair or wood is left alone on purpose.
- The color correction cannot tell every intended color from a cast. Check sunsets, candlelight and
  dusk on the review sheets.
- Two configs with different `work_dir` but the same output folders can run at the same time. Do not do
  that: only runs that share `work_dir` keep each other out.

## Development

| Crate | Content |
|---|---|
| `phr-imaging` | image buffers and operations |
| `phr-core` | settings and the restoration steps, without file access |
| `phr-io` | reading and writing pictures, metadata |
| `phr-infer` | ONNX Runtime and the models |
| `phr-app` | pipeline, cache, review sheets, inbox, downloads |
| `phr-cli` | the `phr` program |
| `phr-service` | what a user interface can do with a set |
| `phr-desktop` | the window of the desktop app; its pages are in `ui/` |

Each step is described at the top of its module in
[crates/phr-core/src/steps](crates/phr-core/src/steps). `mise run test` and `mise run lint` check a
change. How to measure what it does to pictures is in [AGENTS.md](AGENTS.md). Open work is in
[TODO.md](TODO.md).

## License

[MIT + No Capture (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE), see
[LICENSE](LICENSE): MIT-style rights, commercial use included, for everyone except AI companies that
restrict research or access in the ways the license describes. This makes the project
source-available, not open source as the OSI defines it. Models and GPU libraries used by the
application are not part of this repository and keep their own licenses, see
[licenses/](licenses/README.md).
