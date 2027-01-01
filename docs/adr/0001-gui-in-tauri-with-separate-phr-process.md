# GUI in Tauri, restoration in a separate `phr` process

The GUI is a Tauri 2 window with an Angular frontend, and it starts `phr` for every run instead of calling
the pipeline itself. A crash in the GPU libraries then does not take the window down, closing the window
does not stop a run of many hours, and the command line stays the one tested way to restore.

## Considered options

- **Local web server with a browser tab:** avoids WebKitGTK, which has open bugs with NVIDIA cards on
  Linux. Rejected as the first version, because a window fits a desktop program better. It follows later for
  servers without a screen, so the rules must live in a crate that both use.
- **Pure Rust toolkits:** the viewer for very large pictures would have to be built from scratch.

## Consequences

The two processes only share files, see `crates/phr-app/src/control.rs`. The Linux GUI stays experimental
until it works on NVIDIA cards under Wayland and X11.
