//! What the clays' strokes read back from the card (clay_card.rs READ), for whoever asks by the ticket the line had.
//!
//! The one who asks is the stroke's own thread, while another draws with the engine. So the answers are the process's, not
//! an engine's: the card writes them into memory the processor sees, then a word behind them that says it did, and any
//! thread looks at that word. An engine that goes leaves what was finished here, and the rest is lost.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::mem::GpuBuffer;

/// What the card writes into the word behind a page's bytes when they are there.
pub const WRITTEN: u32 = 1;

/// One submission's answers: `bytes` of mapped memory at `at`, and the word behind them.
#[derive(Debug)]
pub struct Page {
    at: usize,
    bytes: u64,
}

impl Page {
    /// `buf` is mapped and holds `bytes` (words) and one word more. Nothing is in it yet.
    pub fn new(buf: &GpuBuffer, bytes: u64) -> Arc<Page> {
        let page = Page { at: buf.mapped as usize, bytes };
        // SAFETY: the word is inside the buffer, and the card has no work on it yet
        unsafe { std::ptr::write_volatile(page.word(), 0) };
        Arc::new(page)
    }

    fn word(&self) -> *mut u32 {
        (self.at + self.bytes as usize) as *mut u32
    }

    fn written(&self) -> bool {
        // SAFETY: a page's memory is let go under the table's lock, once no ticket names it; every caller holds that lock
        let there = unsafe { std::ptr::read_volatile(self.word()) } == WRITTEN;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        there
    }

    fn part(&self, from: u64, bytes: u64) -> Vec<u8> {
        // SAFETY: as `written`; a part lies within the page
        unsafe { std::slice::from_raw_parts((self.at + from as usize) as *const u8, bytes as usize) }.to_vec()
    }
}

enum Held {
    /// The card has it in hand, or is done: (page, first byte, bytes).
    Page(Arc<Page>, u64, u64),
    /// Its engine is gone.
    Bytes(Vec<u8>),
    Lost,
}

/// What `take` says of a ticket.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Told {
    Here,
    /// Its line didn't run yet (or nobody ever had such a line), or the card is still at it.
    NotYet,
    /// It never comes: the stroke was refused or over before the line ran, or the card was lost.
    Lost,
}

static TABLE: Mutex<Option<HashMap<u32, Held>>> = Mutex::new(None);

fn table() -> MutexGuard<'static, Option<HashMap<u32, Held>>> {
    TABLE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The lines `parts` (ticket, first byte, bytes) went to the card, to be answered in `page`.
pub fn sent(page: &Arc<Page>, parts: &[(u32, u64, u64)]) {
    let mut t = table();
    let t = t.get_or_insert_with(HashMap::new);
    for &(ticket, from, bytes) in parts {
        t.insert(ticket, Held::Page(Arc::clone(page), from, bytes));
    }
}

/// These will never run.
pub fn lost(tickets: impl IntoIterator<Item = u32>) {
    let mut t = table();
    let t = t.get_or_insert_with(HashMap::new);
    for ticket in tickets {
        t.insert(ticket, Held::Lost);
    }
}

/// Nobody asks for this one any more.
pub fn forget(ticket: u32) {
    if let Some(t) = table().as_mut() {
        t.remove(&ticket);
    }
}

/// The bytes of `ticket` put in `out`, as many as its line asked for; once told Here or Lost, the ticket is used up.
/// `wait`: how long to stay for them.
pub fn take(ticket: u32, out: &mut [u8], wait: Duration) -> Told {
    let until = Instant::now() + wait;
    loop {
        if let Some(t) = table().as_mut() {
            let answer = match t.get(&ticket) {
                Some(Held::Page(page, from, bytes)) if page.written() => Some((*bytes == out.len() as u64).then(|| page.part(*from, *bytes))),
                Some(Held::Bytes(b)) => Some((b.len() == out.len()).then(|| b.clone())),
                Some(Held::Lost) => Some(None),
                Some(Held::Page(..)) | None => None,
            };
            if let Some(answer) = answer {
                t.remove(&ticket);
                return match answer {
                    Some(b) => {
                        out.copy_from_slice(&b);
                        Told::Here
                    }
                    None => Told::Lost,
                };
            }
        }
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Told::NotYet;
        }
        std::thread::sleep(left.min(Duration::from_millis(1)));
    }
}

/// Whether a page's memory can go: every ticket in it was answered or forgotten, and the card is done with it.
pub fn done_with(page: &Arc<Page>) -> bool {
    let _t = table();
    Arc::strong_count(page) == 1 && page.written()
}

/// A page's engine goes, its device idle: what it holds is kept here, and what the card never wrote is lost.
pub fn settle(page: &Arc<Page>) {
    let mut t = table();
    let Some(t) = t.as_mut() else { return };
    for h in t.values_mut() {
        let now = match h {
            Held::Page(p, from, bytes) if Arc::ptr_eq(p, page) => {
                if p.written() { Held::Bytes(p.part(*from, *bytes)) } else { Held::Lost }
            }
            _ => continue,
        };
        *h = now;
    }
}
