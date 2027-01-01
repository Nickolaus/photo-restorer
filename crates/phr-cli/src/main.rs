//! `phr`: restoration pipeline for digitized slides, made for people and AI agents.
//!
//! Results go to stdout (JSON for `run`, `watch --once` and with `--json`), progress and warnings
//! to stderr. Exit codes: 0 ok, 1 something failed, 2 wrong usage or configuration, 130 interrupted.

mod images;
mod setup;

use clap::builder::NonEmptyStringValueParser;
use clap::{Args, Parser, Subcommand};
use phr_core::config::Config;
use std::fmt::Display;
use std::io::Write;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "phr",
    version,
    about = "Restoration pipeline for digitized slides.",
    after_help = "Exit codes: 0 ok, 1 something failed, 2 wrong usage or configuration, 130 interrupted"
)]
struct Cli {
    /// config file
    #[arg(
        short,
        long,
        global = true,
        env = "PHR_CONFIG",
        default_value = "config.toml"
    )]
    config: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args)]
struct Select {
    /// only N images, spread evenly over the set
    #[arg(long, value_name = "N")]
    sample: Option<NonZeroUsize>,
    /// only paths (relative to input_dir) that match a glob or contain a text
    #[arg(long, num_args = 1.., value_parser = NonEmptyStringValueParser::new())]
    only: Vec<String>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Write a starter config
    Init {
        /// folder with the digitized slides, only ever read (`phr run`)
        #[arg(long, required_unless_present = "inbox")]
        input: Option<PathBuf>,
        /// base folder of the inbox (`phr watch`); its sub-folders are created
        #[arg(long)]
        inbox: Option<PathBuf>,
        /// replace an existing config
        #[arg(long)]
        overwrite: bool,
    },
    /// Check the config, GPU runtime, ExifTool and models
    Doctor,
    /// Download, list or warm up the models
    #[command(subcommand)]
    Models(ModelsCmd),
    /// The GPU runtime (ONNX Runtime, CUDA, cuDNN, TensorRT)
    #[command(subcommand)]
    Runtime(RuntimeCmd),
    /// Show the images `phr run` would process
    List {
        #[command(flatten)]
        sel: Select,
        #[arg(long)]
        json: bool,
    },
    /// Process the images in input_dir; finished work is cached
    Run {
        #[command(flatten)]
        sel: Select,
        /// ignore the cache
        #[arg(long)]
        force: bool,
        /// images processed at the same time by the CPU stages
        #[arg(long)]
        workers: Option<NonZeroUsize>,
    },
    /// Process the files dropped into the inbox, until Ctrl+C (exit code 0); results go to the log
    Watch {
        /// process what is ready now, then exit
        #[arg(long)]
        once: bool,
        /// images processed at the same time by the CPU stages
        #[arg(long)]
        workers: Option<NonZeroUsize>,
    },
    /// Ask a running `phr run` or `phr watch` to stop after the images in progress
    Stop {
        /// the inbox instead of the batch folders (default if input_dir is not set)
        #[arg(long)]
        inbox: bool,
    },
    /// Show the result of every image
    Status {
        /// the inbox instead of the batch folders (default if input_dir is not set)
        #[arg(long)]
        inbox: bool,
        #[arg(long)]
        json: bool,
        /// only errors and images with warnings
        #[arg(long)]
        problems: bool,
    },
    /// Build the overview sheets again, for all processed images
    Review {
        /// the inbox instead of the batch folders (default if input_dir is not set)
        #[arg(long)]
        inbox: bool,
    },
    /// Delete the GPU checkpoints in work_dir; originals, results and manifests stay
    Clean {
        /// delete everything the pipeline has cached in work_dir
        #[arg(long)]
        all: bool,
        /// delete; without this the command only shows what it would do
        #[arg(long)]
        yes: bool,
        /// the inbox instead of the batch folders (default if input_dir is not set)
        #[arg(long)]
        inbox: bool,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// Download and verify models (default: all that the standard settings need)
    Download {
        names: Vec<String>,
        /// download again even if the file is intact
        #[arg(long)]
        force: bool,
    },
    /// Show the models, whether they are there and where they come from
    List,
    /// Show the models folder of the config
    Dir,
    /// Open the models once: TensorRT builds its engines (minutes, only the first time)
    Warmup,
}

#[derive(Subcommand)]
enum RuntimeCmd {
    /// Download and verify the libraries (about 3 GB, over 4 GB on disk)
    Download {
        /// target folder (default: runtime.dir of the config, else runtime/ next to phr)
        #[arg(long)]
        dir: Option<PathBuf>,
        /// leave out TensorRT: smaller, but denoising is slower
        #[arg(long)]
        no_tensorrt: bool,
        /// download again even if the runtime is complete
        #[arg(long)]
        force: bool,
    },
}

/// Exit code and message.
struct Failure(u8, String);

impl From<String> for Failure {
    fn from(e: String) -> Self {
        Failure(1, e)
    }
}

type CmdResult = Result<u8, Failure>;

/// Wrong usage or configuration.
fn usage(msg: impl Display) -> Failure {
    Failure(2, msg.to_string())
}

/// A line on stdout. Unlike `println!` it does not end the process if nobody reads it any more, such
/// as in `phr status | head`.
fn out(s: impl Display) {
    let _ = writeln!(std::io::stdout(), "{s}");
}

/// A line on stderr. The inbox service goes on when its terminal is closed.
fn log(s: impl Display) {
    let _ = writeln!(std::io::stderr(), "{s}");
}

fn load(path: &Path) -> Result<Config, Failure> {
    if !path.exists() {
        return Err(usage(format!(
            "config not found: {} (create one with `phr init --input <folder>` or \
             `phr init --inbox <folder>`)",
            path.display()
        )));
    }
    Config::load(path).map_err(|e| usage(format!("config: {e}")))
}

/// Put the folder of the GPU runtime first on the library search path: its libraries load each
/// other by name.
fn use_runtime_libraries(config: &Path) {
    let configured = Config::load(config).ok().and_then(|c| c.runtime_dir);
    let Some(dir) = phr_infer::find_runtime_dir(configured.as_deref()) else {
        return;
    };
    let var = if cfg!(windows) {
        "PATH"
    } else {
        "LD_LIBRARY_PATH"
    };
    let old = std::env::var_os(var).unwrap_or_default();
    let old: Vec<PathBuf> = std::env::split_paths(&old).collect();
    if old.first() == Some(&dir) {
        return;
    }
    // an empty entry would be the current folder
    let old = old.into_iter().filter(|p| !p.as_os_str().is_empty());
    match std::env::join_paths(std::iter::once(dir).chain(old)) {
        Ok(paths) => set_library_path(var, &paths),
        Err(e) => log(format!("warning: GPU libraries may not be found: {e}")),
    }
}

#[cfg(windows)]
fn set_library_path(var: &str, paths: &std::ffi::OsStr) {
    // SAFETY: always sound on Windows; besides, no other thread has been started yet
    #[allow(unsafe_code)]
    unsafe {
        std::env::set_var(var, paths)
    };
}

/// The system reads the variable only when a process starts: start again.
#[cfg(unix)]
fn set_library_path(var: &str, paths: &std::ffi::OsStr) {
    use std::os::unix::process::CommandExt;
    let mut args = std::env::args_os();
    let name = args.next().unwrap_or_else(|| "phr".into());
    let e = match std::env::current_exe() {
        Ok(exe) => std::process::Command::new(exe)
            .arg0(name)
            .args(args)
            .env(var, paths)
            .exec(), // only returns if it fails
        Err(e) => e,
    };
    log(format!("warning: GPU libraries may not be found: {e}"));
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let c = cli.config.as_path();
    if matches!(
        cli.cmd,
        Cmd::Doctor | Cmd::Models(ModelsCmd::Warmup) | Cmd::Run { .. } | Cmd::Watch { .. }
    ) {
        use_runtime_libraries(c);
    }
    let filter = tracing_subscriber::EnvFilter::try_from_env("PHR_LOG");
    tracing_subscriber::fmt()
        .with_env_filter(filter.unwrap_or_else(|_| "warn".into()))
        .with_writer(std::io::stderr)
        .with_target(false)
        .init();
    let result = match cli.cmd {
        Cmd::Init {
            input,
            inbox,
            overwrite,
        } => setup::init(c, input.as_deref(), inbox.as_deref(), overwrite),
        Cmd::Doctor => setup::doctor(c),
        Cmd::Models(ModelsCmd::Download { names, force }) => {
            setup::download_models(c, &names, force)
        }
        Cmd::Models(ModelsCmd::List) => setup::list_models(c),
        Cmd::Models(ModelsCmd::Dir) => setup::models_dir(c),
        Cmd::Models(ModelsCmd::Warmup) => setup::warmup(c),
        Cmd::Runtime(RuntimeCmd::Download {
            dir,
            no_tensorrt,
            force,
        }) => setup::download_runtime(c, dir, !no_tensorrt, force),
        Cmd::List { sel, json } => images::list(c, &sel, json),
        Cmd::Run {
            sel,
            force,
            workers,
        } => images::run(c, &sel, force, workers),
        Cmd::Watch { once, workers } => images::watch(c, once, workers),
        Cmd::Stop { inbox } => images::stop(c, inbox),
        Cmd::Status {
            inbox,
            json,
            problems,
        } => images::status(c, inbox, json, problems),
        Cmd::Review { inbox } => images::review(c, inbox),
        Cmd::Clean { all, yes, inbox } => images::clean(c, all, yes, inbox),
    };
    match result {
        Ok(code) => ExitCode::from(code),
        Err(Failure(code, msg)) => {
            log(format!("error: {msg}"));
            ExitCode::from(code)
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_arguments_are_consistent() {
        use clap::CommandFactory;
        super::Cli::command().debug_assert();
    }
}
