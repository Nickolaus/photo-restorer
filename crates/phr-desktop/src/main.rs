//! The desktop window. Everything it can do is in `phr-service`; here are only the window, the
//! commands the page calls, and the pictures it loads from `phr://`.
#![forbid(unsafe_code)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod pictures;
mod settings;

use phr_service::{Changes, Detail, Set, Verdict, runner};
use serde::Serialize;
use settings::Settings;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Manager, State, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_dialog::DialogExt;

#[derive(Default)]
struct App {
    set: Mutex<Option<Arc<Set>>>,
    /// Sets are opened one after the other, so that the one the user asked for last stays.
    opening: Mutex<()>,
}

impl App {
    fn set(&self) -> Result<Arc<Set>, String> {
        let set = self.set.lock().expect("poisoned");
        set.clone().ok_or_else(|| "no set is open".into())
    }
}

#[derive(Serialize)]
struct Opened {
    name: String,
    config: PathBuf,
}

/// Only while `App::opening` is locked.
fn open(app: &AppHandle, config: &Path) -> Result<Opened, String> {
    let set = Set::open(config, runner::default_program())?;
    let opened = Opened {
        name: set.name(),
        config: set.config().to_path_buf(),
    };
    *app.state::<App>().set.lock().expect("poisoned") = Some(Arc::new(set));
    let mut settings = Settings::load(app);
    settings.last_set = Some(opened.config.clone());
    settings.save(app);
    Ok(opened)
}

/// The set that was open last, if there is one.
#[tauri::command(async)]
fn reopen_set(app: AppHandle) -> Result<Option<Opened>, String> {
    let state = app.state::<App>();
    let _one = state.opening.lock().expect("poisoned");
    let last = Settings::load(&app).last_set;
    last.map(|config| open(&app, &config)).transpose()
}

/// Let the user choose a config file. Nothing if they cancel.
#[tauri::command(async)]
fn choose_set(app: AppHandle) -> Result<Option<Opened>, String> {
    let dialog = app.dialog().file().add_filter("config.toml", &["toml"]);
    let Some(file) = dialog.blocking_pick_file() else {
        return Ok(None);
    };
    let file = file.into_path().map_err(|e| e.to_string())?;
    let state = app.state::<App>();
    let _one = state.opening.lock().expect("poisoned");
    open(&app, &file).map(Some)
}

#[tauri::command(async)]
fn changes(app: State<App>, since: u64) -> Result<Changes, String> {
    Ok(app.set()?.changes(since))
}

#[tauri::command(async)]
fn detail(app: State<App>, id: &str) -> Result<Detail, String> {
    app.set()?.detail(id)
}

#[tauri::command(async)]
fn start_run(app: State<App>) -> Result<(), String> {
    app.set()?.start_run()
}

#[tauri::command(async)]
fn stop_run(app: State<App>) -> Result<(), String> {
    app.set()?.stop_run()
}

/// Who decides in this window.
const USER: &str = "user";

#[tauri::command(async)]
fn judge(
    app: State<App>,
    id: &str,
    verdict: Verdict,
    version: Option<&str>,
    note: Option<&str>,
) -> Result<(), String> {
    app.set()?.judge(id, USER, verdict, version, note)
}

#[tauri::command(async)]
fn reopen(app: State<App>, id: &str) -> Result<(), String> {
    app.set()?.reopen(id, USER)
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| {
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.unminimize();
                let _ = w.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .manage(App::default())
        .register_asynchronous_uri_scheme_protocol("phr", |ctx, request, responder| {
            let app = ctx.app_handle().clone();
            tauri::async_runtime::spawn_blocking(move || {
                let set = app.state::<App>().set();
                responder.respond(pictures::respond(set, request.uri()));
            });
        })
        .invoke_handler(tauri::generate_handler![
            reopen_set, choose_set, changes, detail, start_run, stop_run, judge, reopen
        ])
        .setup(|app| {
            let page = format!("{}/index.html", settings::language());
            WebviewWindowBuilder::new(app, "main", WebviewUrl::App(page.into()))
                .title("photo-restorer")
                .inner_size(1400.0, 900.0)
                .min_inner_size(720.0, 480.0)
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!());
    if let Err(e) = app {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
