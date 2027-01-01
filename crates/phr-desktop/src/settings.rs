//! What the app remembers between two starts.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use tauri::{AppHandle, Manager};

#[derive(Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Settings {
    /// config file
    pub last_set: Option<PathBuf>,
}

fn file(app: &AppHandle) -> Option<PathBuf> {
    Some(app.path().app_config_dir().ok()?.join("settings.json"))
}

impl Settings {
    pub fn load(app: &AppHandle) -> Self {
        let read = file(app).and_then(|f| phr_app::util::read_json(&f));
        read.unwrap_or_default()
    }

    /// Losing them only means to choose the set again.
    pub fn save(&self, app: &AppHandle) {
        if let Some(f) = file(app) {
            let _ = phr_app::util::write_json(&f, self);
        }
    }
}

/// The folder of the pages in the language of the system.
pub fn language() -> &'static str {
    match sys_locale::get_locale() {
        Some(l) if l.to_lowercase().starts_with("de") => "de",
        _ => "en",
    }
}
