//! Keeps the PC from going to sleep while a run works: Windows and Linux desktops only count
//! keyboard and mouse as activity. The screen may turn off, and closing the lid or choosing sleep
//! still works.

#[cfg(windows)]
use windows_sys::Win32::System::Power::{
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, EXECUTION_STATE, SetThreadExecutionState,
};

/// In effect until it is dropped. On Windows it belongs to the thread that made it.
pub(crate) struct Awake {
    #[cfg(windows)]
    _thread: std::marker::PhantomData<*const ()>,
    #[cfg(unix)]
    inhibitor: Option<std::process::Child>,
}

/// Returns the state before.
#[cfg(windows)]
fn set(state: EXECUTION_STATE) -> EXECUTION_STATE {
    // SAFETY: takes no pointers and only changes the power state this thread asks for
    #[allow(unsafe_code)]
    unsafe {
        SetThreadExecutionState(state)
    }
}

#[cfg(windows)]
impl Awake {
    pub fn new() -> Self {
        set(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
        Self {
            _thread: std::marker::PhantomData,
        }
    }
}

#[cfg(windows)]
impl Drop for Awake {
    fn drop(&mut self) {
        set(ES_CONTINUOUS);
    }
}

#[cfg(unix)]
impl Awake {
    /// Without systemd nothing happens. `cat` ends when its input is closed, so also if this
    /// process is killed.
    pub fn new() -> Self {
        use std::process::{Command, Stdio};
        let inhibitor = Command::new("systemd-inhibit")
            .args(["--what=idle:sleep", "--who=phr", "--why=restoring pictures"])
            .args(["--mode=block", "cat"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        Self {
            inhibitor: inhibitor.ok(),
        }
    }
}

#[cfg(unix)]
impl Drop for Awake {
    fn drop(&mut self) {
        if let Some(mut child) = self.inhibitor.take() {
            drop(child.stdin.take());
            let _ = child.wait();
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn windows_is_told_to_stay_awake_and_then_released() {
        let awake = ES_CONTINUOUS | ES_SYSTEM_REQUIRED;
        let guard = Awake::new();
        assert_eq!(set(awake), awake);
        drop(guard);
        assert_eq!(set(ES_CONTINUOUS), ES_CONTINUOUS);
    }
}
