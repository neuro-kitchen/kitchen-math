//! [`Math`]: what every operation of the new API needs, passed once: the device client, named
//! scratch buffers reused across calls, progress reporting and the device-memory budget that
//! sizes batches.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::array::Scratch;

/// Progress of a long operation: `(done, total)`.
pub type Progress = Arc<dyn Fn(u64, u64) + Send + Sync>;

/// Share of the device-memory budget one streamed operation may hold at a time.
const BATCH_SHARE: u64 = 4;

/// The device and what operations share on it.
pub struct Math {
    client: Client,
    scratch: Mutex<HashMap<&'static str, Scratch>>,
    progress: Option<Progress>,
    budget_bytes: u64,
}

impl Math {
    /// A context on `client`, with kitchen-compute's memory budget for its device.
    pub fn new(client: Client) -> Self {
        let budget_bytes = crate::compute::budget::device_limit(&client);
        Self { client, scratch: Mutex::new(HashMap::new()), progress: None, budget_bytes }
    }

    /// Reports progress of long operations (restarts, epochs, rounds) to `progress`.
    pub fn with_progress(mut self, progress: Progress) -> Self {
        self.progress = Some(progress);
        self
    }

    /// Caps the memory budget at `bytes` (tests, or a program sharing the device).
    pub fn with_budget(mut self, bytes: u64) -> Self {
        self.budget_bytes = bytes.max(1);
        self
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Tells the progress callback, if any.
    pub fn report(&self, done: u64, total: u64) {
        if let Some(p) = &self.progress {
            p(done, total);
        }
    }

    /// A callback for the older functions that take `&mut dyn FnMut(u64, u64)`.
    pub fn progress_fn(&self) -> impl FnMut(u64, u64) + '_ {
        move |done, total| self.report(done, total)
    }

    /// Scratch buffer `slot` of at least `len` elements, kept for the next call (grown when too
    /// small). One operation uses a slot at a time: each names its own.
    pub fn scratch<E: CubeElement>(&self, slot: &'static str, len: usize) -> Handle {
        self.scratch.lock().expect("scratch pool").entry(slot).or_default().get::<E>(&self.client, len)
    }

    /// Frees every scratch buffer.
    pub fn clear_scratch(&self) {
        self.scratch.lock().expect("scratch pool").clear();
    }

    /// Rows of `bytes_per_row` a streamed operation may hold at once: a quarter of the budget,
    /// at least one row.
    pub fn batch_rows(&self, bytes_per_row: usize) -> usize {
        ((self.budget_bytes / BATCH_SHARE) as usize / bytes_per_row.max(1)).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_is_reused_and_batches_follow_the_budget(client: &Client) {
        let math = Math::new(client.clone()).with_budget(4 << 20);
        let a = math.scratch::<f32>("a", 100);
        let b = math.scratch::<f32>("a", 50);
        assert_eq!(a.size_in_used(), b.size_in_used(), "a smaller request reuses the slot");
        assert_eq!(math.batch_rows(1024), 1024);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        let math = math.with_progress(Arc::new(move |d, t| log.lock().unwrap().push((d, t))));
        math.report(1, 2);
        assert_eq!(*seen.lock().unwrap(), vec![(1, 2)]);
    }
    runtime_test!(test_context, scratch_is_reused_and_batches_follow_the_budget);
}
