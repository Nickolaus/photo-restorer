//! Limit of the originals held in memory at the same time.

use std::sync::{Arc, Condvar, Mutex};

/// 8 slides of 120 megapixels, or 12 GB: a pixel takes 12 bytes. The working copies come on top.
/// The queues and 8 workers per stage could hold 21 images.
const MAX_PIXELS: u64 = 1_000_000_000;

#[derive(Clone, Default)]
pub(super) struct Memory(Arc<(Mutex<u64>, Condvar)>);

/// Pixels in use until this is dropped.
pub(super) struct Reserved {
    memory: Memory,
    pixels: u64,
}

impl Memory {
    /// Wait until there is room. A picture above the limit has to be the only one. Only for the
    /// first stage: a later one would wait for images that are queued behind it.
    pub fn reserve(&self, pixels: u64) -> Reserved {
        let (used, freed) = &*self.0;
        let mut used = freed
            .wait_while(used.lock().expect("poisoned"), |used| {
                *used > 0 && *used + pixels > MAX_PIXELS
            })
            .expect("poisoned");
        *used += pixels;
        Reserved {
            memory: self.clone(),
            pixels,
        }
    }
}

impl Drop for Reserved {
    fn drop(&mut self) {
        let (used, freed) = &*self.memory.0;
        *used.lock().expect("poisoned") -= self.pixels;
        freed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    #[test]
    fn a_large_picture_waits_for_room() {
        let memory = Memory::default();
        let small = [memory.reserve(1), memory.reserve(MAX_PIXELS - 1)];
        let (tx, rx) = channel();
        std::thread::scope(|sc| {
            sc.spawn(|| tx.send(memory.reserve(MAX_PIXELS + 1)).unwrap());
            assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());
            drop(small);
            let large = rx.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_eq!(*memory.0.0.lock().unwrap(), MAX_PIXELS + 1);
            drop(large);
        });
        assert_eq!(*memory.0.0.lock().unwrap(), 0);
    }
}
