//! Reading one offer's `text/uri-list` through the event loop, bounded in time and in size.
//!
//! The pipe is set non-blocking here (the glue creates it with `CLOEXEC` alone), so no read ever waits:
//! the pipe's source reads one chunk per readiness, and [`Reader::drain`] reads only what is already
//! there. A read ends at EOF, on an error, when the list would pass [`MAX_LIST_BYTES`], or at its
//! deadline. The deadline is an instant, checked by every path that could complete the read (the
//! pipe's source and [`Reader::drain`], before reading and again at EOF), so a list whose end
//! arrives after it is refused whichever path sees the end first; [`Reader::stop`] reports whether
//! it had passed, so that a drop does not take an offer whose hover read is over. A calloop [`Timer`] set to that same instant, registered in winit's own
//! loop, ends a read whose source sends nothing more. The [`Reader`] removes it with the pipe's
//! source, so a read that ends and whose `Reader` is dropped (the glue drops it in `done`) leaves no
//! timer, thread or descriptor behind (held by `an_ended_read_leaves_no_timer_in_the_loop`). The limit: an application that polls winit's
//! descriptor from outside, instead of letting winit wait, is not woken at the deadline, and the
//! read ends at its next dispatch (unchecked: a loop polled from outside).
//!
//! No source callback holds a [`LoopHandle`] (which owns the loop's sources, a cycle that would keep
//! a stalled read alive after the loop is dropped). The [`Reader`] holds the handle and removes both
//! sources when it is dropped, drained or stopped, which ends the read; held by the tests below.
//!
//! Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last changed by
//! claude-opus-5-5 (medium effort, sp-worker), 2026-11-30.

use std::cell::RefCell;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::os::fd::OwnedFd;
use std::rc::Rc;
use std::time::{Duration, Instant};

use ahash::AHashMap;
use calloop::generic::Generic;
use calloop::timer::{TimeoutAction, Timer};
use calloop::{Interest, LoopHandle, Mode, PostAction, RegistrationToken};
use tracing::warn;

use super::machine::ReadId;

/// The most a list may hold. A list of a thousand long paths is well under 1 MiB; a source sending
/// more than this is not sending a file list, and its read is abandoned.
pub const MAX_LIST_BYTES: usize = 4 << 20;

/// How long a source has to send its whole list.
pub const READ_TIMEOUT: Duration = Duration::from_secs(5);

/// One read in progress: its pipe and its deadline's timer, both registered with the event loop.
/// Dropping it ends the read without calling `done`.
pub struct Reader<D: 'static> {
    shared: Rc<RefCell<Shared>>,
    handle: LoopHandle<'static, D>,
    /// The sources still registered.
    tokens: Vec<RegistrationToken>,
}

#[derive(Debug)]
struct Shared {
    /// The read end, a second descriptor of the one the loop watches.
    file: File,
    list: Vec<u8>,
    /// From this instant on the read is over, whatever the pipe holds.
    deadline: Instant,
}

/// What one read of the pipe found.
#[derive(Debug, PartialEq)]
enum Step {
    /// Bytes were read; there may be more.
    More,
    /// Nothing is there now.
    Blocked,
    /// The read is over: the whole list at EOF, or `None` when it failed, was too long or was not
    /// complete by the deadline.
    Done(Option<Vec<u8>>),
}

impl Shared {
    /// Whether the read is over by `now`.
    fn expired(&self, now: Instant) -> bool {
        now >= self.deadline
    }

    /// Reads once, asking `now` for the time before the read and again at EOF: at or past the
    /// deadline it reads nothing, and an EOF seen at or past it (the thread descheduled between the
    /// check and the read) refuses the list. Held by `an_eof_seen_at_the_deadline_is_refused`.
    fn step(&mut self, now: impl Fn() -> Instant) -> Step {
        if self.expired(now()) {
            warn!("The dropped file list was not sent in time");
            return Step::Done(None);
        }
        let mut chunk = [0u8; 16 * 1024];
        match self.file.read(&mut chunk) {
            Ok(0) if self.expired(now()) => {
                warn!("The dropped file list was not sent in time");
                Step::Done(None)
            },
            Ok(0) => Step::Done(Some(std::mem::take(&mut self.list))),
            Ok(n) if self.list.len() + n <= MAX_LIST_BYTES => {
                self.list.extend_from_slice(&chunk[..n]);
                Step::More
            },
            Ok(_) => {
                warn!("The dropped file list is longer than {MAX_LIST_BYTES} bytes");
                Step::Done(None)
            },
            Err(error) if error.kind() == ErrorKind::WouldBlock => Step::Blocked,
            Err(error) if error.kind() == ErrorKind::Interrupted => Step::More,
            Err(error) => {
                warn!("Failed to read the dropped file list: {error}");
                Step::Done(None)
            },
        }
    }
}

/// Takes `done` and calls it; once taken it is never called again.
fn end<D, F: FnOnce(&mut D, Option<Vec<u8>>)>(
    done: &RefCell<Option<F>>,
    data: &mut D,
    list: Option<Vec<u8>>,
) {
    let done = done.borrow_mut().take();
    if let Some(done) = done {
        done(data, list);
    }
}

/// Watches `pipe` until its list is complete, then calls `done` with the list, or with `None` when
/// the read failed, passed [`MAX_LIST_BYTES`] or was not complete within `timeout`. `done` is called
/// at most once, and never after the [`Reader`] is drained, stopped or dropped. `None` when the
/// pipe could not be watched (and `done` is never called).
pub fn watch<D: 'static>(
    handle: &LoopHandle<'static, D>,
    pipe: OwnedFd,
    timeout: Duration,
    done: impl FnOnce(&mut D, Option<Vec<u8>>) + 'static,
) -> Option<Reader<D>> {
    if let Err(error) = rustix::io::ioctl_fionbio(&pipe, true) {
        warn!("Failed to make the dropped file list's pipe non-blocking: {error}");
        return None;
    }
    let watched = File::from(pipe);
    let file = match watched.try_clone() {
        Ok(file) => file,
        Err(error) => {
            warn!("Failed to watch the dropped file list: {error}");
            return None;
        },
    };
    let deadline = Instant::now() + timeout;
    let shared = Rc::new(RefCell::new(Shared { file, list: Vec::new(), deadline }));
    let done = Rc::new(RefCell::new(Some(done)));
    // From here on, returning without the reader drops it, which removes what was registered.
    let mut reader = Reader { shared: shared.clone(), handle: handle.clone(), tokens: Vec::new() };

    let pipe_done = done.clone();
    let source = Generic::new(watched, Interest::READ, Mode::Level);
    let pipe_token = handle.insert_source(source, move |_, _, data| {
        if pipe_done.borrow().is_none() {
            return Ok(PostAction::Remove);
        }
        let step = shared.borrow_mut().step(Instant::now);
        let Step::Done(list) = step else { return Ok(PostAction::Continue) };
        end(&pipe_done, data, list);
        Ok(PostAction::Remove)
    });
    match pipe_token {
        Ok(token) => reader.tokens.push(token),
        Err(error) => {
            warn!("Failed to watch the dropped file list: {}", error.error);
            return None;
        },
    }

    let timer = Timer::from_deadline(deadline);
    let timer_shared = reader.shared.clone();
    let timer_token = handle.insert_source(timer, move |_, &mut (), data| {
        if done.borrow().is_some() {
            timer_shared.borrow_mut().list = Vec::new();
            warn!("The dropped file list was not sent within {timeout:?}");
            end(&done, data, None);
        }
        TimeoutAction::Drop
    });
    match timer_token {
        Ok(token) => reader.tokens.push(token),
        Err(error) => {
            warn!("Failed to bound the dropped file list's read: {}", error.error);
            return None;
        },
    }
    Some(reader)
}

impl<D: 'static> Reader<D> {
    /// Ends the read without waiting: reads what the pipe holds now and returns the whole list if
    /// that reaches EOF before the deadline, or `None` if it does not, fails or is too long.
    pub fn drain(mut self) -> Option<Vec<u8>> {
        self.unregister();
        let mut shared = self.shared.borrow_mut();
        loop {
            match shared.step(Instant::now) {
                Step::More => continue,
                Step::Blocked => return None,
                Step::Done(list) => return list,
            }
        }
    }

    /// Ends the read and drops what it read: `true` when its deadline had passed, though its
    /// timeout may not have been dispatched yet.
    pub fn stop(self) -> bool {
        self.shared.borrow().expired(Instant::now())
    }

    fn unregister(&mut self) {
        for token in self.tokens.drain(..) {
            self.handle.remove(token);
        }
    }
}

/// One seat's reads in progress, by [`ReadId`]. The glue's [`Port`](super::machine::Port) reads
/// go through these operations, and the tests call the same ones.
///
/// Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
pub struct Readers<D: 'static>(AHashMap<ReadId, Reader<D>>);

impl<D: 'static> std::fmt::Debug for Readers<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(&self.0).finish()
    }
}

impl<D: 'static> Default for Readers<D> {
    fn default() -> Self {
        Self(AHashMap::default())
    }
}

impl<D: 'static> Readers<D> {
    pub fn insert(&mut self, read: ReadId, reader: Reader<D>) {
        self.0.insert(read, reader);
    }

    /// `read` called its `done`: its reader is dropped, which removes both its sources. Called
    /// from within `done` itself (held by `a_read_dropped_from_its_own_callback_ends_cleanly`).
    pub fn finished(&mut self, read: ReadId) {
        self.0.remove(&read);
    }

    /// Ends `read` ([`Reader::stop`]): `true` when its deadline had passed. Held, through
    /// `Machine::drop`, by `the_drop_takes_the_reader_maps_answer_on_the_hover_deadline`.
    pub fn stop(&mut self, read: ReadId) -> bool {
        self.0.remove(&read).is_some_and(Reader::stop)
    }

    /// Ends `read` without waiting ([`Reader::drain`]).
    pub fn drain(&mut self, read: ReadId) -> Option<Vec<u8>> {
        self.0.remove(&read)?.drain()
    }

    #[cfg(test)]
    pub fn contains(&self, read: ReadId) -> bool {
        self.0.contains_key(&read)
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<D: 'static> std::fmt::Debug for Reader<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reader")
            .field("shared", &self.shared)
            .field("tokens", &self.tokens)
            .finish()
    }
}

impl<D: 'static> Drop for Reader<D> {
    fn drop(&mut self) {
        self.unregister();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calloop::EventLoop;
    use std::io::Write;

    /// What `done` received, and how often.
    type Seen = Vec<Option<Vec<u8>>>;

    /// A pipe from rustix (`std::io::pipe` is newer than the crate's minimum Rust).
    fn pipe() -> (OwnedFd, File) {
        let (reader, writer) = rustix::pipe::pipe().unwrap();
        (reader, File::from(writer))
    }

    fn watched(timeout: Duration) -> (EventLoop<'static, Seen>, Reader<Seen>, File) {
        let event_loop = EventLoop::<Seen>::try_new().unwrap();
        let (reader, writer) = pipe();
        let reader =
            watch(&event_loop.handle(), reader, timeout, |seen: &mut Seen, list| seen.push(list))
                .unwrap();
        (event_loop, reader, writer)
    }

    /// Runs the loop until `done` has been called or `limit` passes.
    fn run(event_loop: &mut EventLoop<'static, Seen>, seen: &mut Seen, limit: Duration) {
        let end = Instant::now() + limit;
        while seen.is_empty() && Instant::now() < end {
            event_loop.dispatch(Some(Duration::from_millis(20)), seen).unwrap();
        }
    }

    /// The reader's end is closed: every source and descriptor of the read is gone.
    fn closed(writer: &mut File) -> bool {
        matches!(writer.write(b"x"), Err(error) if error.kind() == ErrorKind::BrokenPipe)
    }

    #[test]
    fn the_limits_are_five_seconds_and_four_mebibytes() {
        assert_eq!(READ_TIMEOUT, Duration::from_secs(5));
        assert_eq!(MAX_LIST_BYTES, 4 * 1024 * 1024);
    }

    #[test]
    fn a_list_sent_in_parts_is_read_whole_at_eof() {
        let (mut event_loop, _reader, mut writer) = watched(READ_TIMEOUT);
        let mut seen = Seen::new();
        writer.write_all(b"file:///a\r\n").unwrap();
        // A partial list leaves the loop free and calls nothing.
        event_loop.dispatch(Some(Duration::from_millis(50)), &mut seen).unwrap();
        event_loop.dispatch(Some(Duration::from_millis(50)), &mut seen).unwrap();
        assert!(seen.is_empty());
        writer.write_all(b"file:///b\r\n").unwrap();
        drop(writer);
        run(&mut event_loop, &mut seen, Duration::from_secs(5));
        assert_eq!(seen, [Some(b"file:///a\r\nfile:///b\r\n".to_vec())]);
    }

    #[test]
    fn a_source_that_never_ends_its_list_is_cut_off_at_the_deadline() {
        let (mut event_loop, _reader, mut writer) = watched(Duration::from_millis(200));
        let mut seen = Seen::new();
        writer.write_all(b"file:///a\r\n").unwrap();
        run(&mut event_loop, &mut seen, Duration::from_secs(5));
        assert_eq!(seen, [None]);
        // Nothing more after the deadline, even at EOF.
        writer.write_all(b"file:///b\r\n").unwrap();
        drop(writer);
        event_loop.dispatch(Some(Duration::from_millis(100)), &mut seen).unwrap();
        assert_eq!(seen.len(), 1);
    }

    #[test]
    fn a_list_ended_after_the_deadline_is_refused_when_the_loop_runs_late() {
        // The whole list and its EOF are in the pipe, but the loop runs only after the deadline.
        // The pipe's source and the deadline's timer are both ready, in an order the loop picks;
        // the pipe's own deadline check is held by `a_step_past_the_deadline_refuses_a_finished_list`.
        let (mut event_loop, _reader, mut writer) = watched(Duration::from_millis(100));
        let mut seen = Seen::new();
        writer.write_all(b"file:///a\r\n").unwrap();
        drop(writer);
        std::thread::sleep(Duration::from_millis(300));
        run(&mut event_loop, &mut seen, Duration::from_secs(5));
        assert_eq!(seen, [None]);
        // The deadline's timer then finds the read over.
        event_loop.dispatch(Some(Duration::from_millis(50)), &mut seen).unwrap();
        assert_eq!(seen.len(), 1);
    }

    #[test]
    fn a_step_past_the_deadline_refuses_a_finished_list() {
        let (reader, mut writer) = pipe();
        writer.write_all(b"file:///a\r\n").unwrap();
        drop(writer);
        let now = Instant::now();
        let mut shared = Shared { file: File::from(reader), list: Vec::new(), deadline: now };
        assert_eq!(shared.step(|| now), Step::Done(None));
        shared.deadline = now + Duration::from_secs(1);
        assert_eq!(shared.step(|| now), Step::More);
        assert_eq!(shared.step(|| now), Step::Done(Some(b"file:///a\r\n".to_vec())));
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
    #[test]
    fn an_eof_seen_at_the_deadline_is_refused() {
        // The step starts before the deadline; the clock reaches it before the read returns EOF.
        let (reader, mut writer) = pipe();
        writer.write_all(b"file:///a\r\n").unwrap();
        drop(writer);
        let start = Instant::now();
        let deadline = start + Duration::from_secs(1);
        let mut shared = Shared { file: File::from(reader), list: Vec::new(), deadline };
        assert_eq!(shared.step(|| start), Step::More);
        let times = std::cell::Cell::new(0);
        let clock = || {
            times.set(times.get() + 1);
            if times.get() == 1 {
                start
            } else {
                deadline
            }
        };
        assert_eq!(shared.step(clock), Step::Done(None));
        assert_eq!(times.get(), 2, "the clock is asked again at EOF");
    }

    #[test]
    fn stop_tells_whether_the_deadline_had_passed() {
        // Neither loop is dispatched: the timeout is pending in the second.
        let (_event_loop, reader, _writer) = watched(READ_TIMEOUT);
        assert!(!reader.stop());
        let (_event_loop, reader, _writer) = watched(Duration::from_millis(50));
        std::thread::sleep(Duration::from_millis(100));
        assert!(reader.stop());
    }

    /// A loop's data that owns its read in [`Readers`], as the glue's seat does, and ends it from
    /// `done` with [`Readers::finished`], as the glue's `done` does.
    #[derive(Default)]
    struct Owner {
        readers: Readers<Owner>,
        seen: Seen,
    }

    /// The read's id in its [`Readers`].
    const READ: ReadId = 1;

    /// Also returns the read's [`Shared`], held weakly: both sources' callbacks hold it, so it is
    /// gone only once the loop has dropped both.
    fn owned(
        timeout: Duration,
    ) -> (EventLoop<'static, Owner>, Owner, File, std::rc::Weak<RefCell<Shared>>) {
        let event_loop = EventLoop::<Owner>::try_new().unwrap();
        let (reader, writer) = pipe();
        let reader = watch(&event_loop.handle(), reader, timeout, |owner: &mut Owner, list| {
            // Removes the source being dispatched.
            owner.readers.finished(READ);
            owner.seen.push(list);
        })
        .unwrap();
        let shared = Rc::downgrade(&reader.shared);
        let mut owner = Owner::default();
        owner.readers.insert(READ, reader);
        (event_loop, owner, writer, shared)
    }

    #[test]
    fn a_read_dropped_from_its_own_callback_ends_cleanly() {
        // At EOF, through the pipe's source: the list is whole and the deadline far, so only the
        // pipe can end it, with the list. At the deadline, through the timer: the pipe is empty
        // and its writer open, so only the timer can end it, with `None`.
        for (timeout, eof) in [(READ_TIMEOUT, true), (Duration::from_millis(50), false)] {
            let (mut event_loop, mut owner, mut writer, shared) = owned(timeout);
            let list = if eof {
                writer.write_all(b"file:///a\r\n").unwrap();
                Some(b"file:///a\r\n".to_vec())
            } else {
                None
            };
            let mut writer = if eof {
                drop(writer);
                None
            } else {
                Some(writer)
            };
            let end = Instant::now() + Duration::from_secs(5);
            while owner.seen.is_empty() && Instant::now() < end {
                event_loop.dispatch(Some(Duration::from_millis(20)), &mut owner).unwrap();
            }
            assert_eq!(owner.seen, std::slice::from_ref(&list), "eof {eof}");
            assert!(owner.readers.is_empty());
            assert!(shared.upgrade().is_none(), "a source outlived its reader");
            // The loop goes on dispatching, and calls nothing more.
            event_loop.dispatch(Some(Duration::from_millis(100)), &mut owner).unwrap();
            event_loop.dispatch(Some(Duration::from_millis(100)), &mut owner).unwrap();
            assert_eq!(owner.seen.len(), 1);
            // The pipe is closed.
            if let Some(writer) = &mut writer {
                assert!(closed(writer));
            }
        }
    }

    /// Whether anything of the read is still held once its [`Reader`] is dropped: both sources'
    /// callbacks hold its [`Shared`], so this is false only when the loop dropped both of them.
    fn outlives_its_reader(reader: Reader<Seen>) -> bool {
        let shared = Rc::downgrade(&reader.shared);
        drop(reader);
        shared.upgrade().is_some()
    }

    #[test]
    fn an_ended_read_leaves_no_timer_in_the_loop() {
        // A read that ends early at EOF, its reader then dropped as the glue does in `done`.
        let (mut event_loop, reader, mut writer) = watched(Duration::from_millis(100));
        let mut seen = Seen::new();
        writer.write_all(b"file:///a\r\n").unwrap();
        drop(writer);
        run(&mut event_loop, &mut seen, Duration::from_secs(5));
        assert_eq!(seen, [Some(b"file:///a\r\n".to_vec())]);
        assert!(!outlives_its_reader(reader));
        // Past the deadline the loop calls nothing more.
        event_loop.dispatch(Some(Duration::from_millis(200)), &mut seen).unwrap();
        assert_eq!(seen.len(), 1);

        // A read still running, and one that timed out.
        let (_event_loop, reader, _writer) = watched(READ_TIMEOUT);
        assert!(!outlives_its_reader(reader));
        let (mut event_loop, reader, _writer) = watched(Duration::from_millis(50));
        let mut seen = Seen::new();
        run(&mut event_loop, &mut seen, Duration::from_secs(5));
        assert_eq!(seen, [None]);
        assert!(!outlives_its_reader(reader));

        // Stopped and drained reads: the same `unregister`.
        let (_event_loop, reader, _writer) = watched(READ_TIMEOUT);
        let shared = Rc::downgrade(&reader.shared);
        assert!(!reader.stop());
        assert!(shared.upgrade().is_none());
        let (_event_loop, reader, _writer) = watched(READ_TIMEOUT);
        let shared = Rc::downgrade(&reader.shared);
        assert_eq!(reader.drain(), None);
        assert!(shared.upgrade().is_none());
    }

    fn send(size: usize) -> Seen {
        let (mut event_loop, reader, mut writer) = watched(READ_TIMEOUT);
        let writing = std::thread::spawn(move || {
            // The writer stops at a closed pipe once the list is refused.
            let _ = writer.write_all(&vec![b'a'; size]);
        });
        let mut seen = Seen::new();
        run(&mut event_loop, &mut seen, Duration::from_secs(10));
        drop(reader);
        drop(event_loop);
        writing.join().unwrap();
        seen
    }

    #[test]
    fn exactly_the_limit_is_read_and_one_byte_more_is_refused() {
        let seen = send(MAX_LIST_BYTES);
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].as_ref().map(Vec::len), Some(MAX_LIST_BYTES));
        assert_eq!(send(MAX_LIST_BYTES + 1), [None]);
    }

    #[test]
    fn drain_takes_a_finished_list_and_refuses_an_unfinished_or_late_one() {
        let (_event_loop, reader, mut writer) = watched(READ_TIMEOUT);
        writer.write_all(b"file:///a\r\n").unwrap();
        drop(writer);
        assert_eq!(reader.drain(), Some(b"file:///a\r\n".to_vec()));

        let (mut event_loop, reader, mut writer) = watched(READ_TIMEOUT);
        writer.write_all(b"file:///a\r\n").unwrap();
        // Returns at once with the writer still open: the descriptor does not block.
        assert_eq!(reader.drain(), None);
        // The pipe is closed, and `done` is never called after a drain.
        assert!(closed(&mut writer));
        let mut seen = Seen::new();
        event_loop.dispatch(Some(Duration::from_millis(100)), &mut seen).unwrap();
        assert!(seen.is_empty());

        // The whole list is there, but the deadline has passed: refused.
        let (_event_loop, reader, mut writer) = watched(Duration::from_millis(50));
        writer.write_all(b"file:///a\r\n").unwrap();
        drop(writer);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(reader.drain(), None);
    }

    #[test]
    fn stop_ends_the_read_without_calling_done() {
        let (mut event_loop, reader, mut writer) = watched(Duration::from_millis(50));
        assert!(!reader.stop());
        assert!(closed(&mut writer));
        let mut seen = Seen::new();
        event_loop.dispatch(Some(Duration::from_millis(150)), &mut seen).unwrap();
        assert!(seen.is_empty());
    }

    #[test]
    fn dropping_the_reader_or_the_loop_mid_read_closes_the_pipe() {
        // The reader's owner goes first, the loop still running.
        let (mut event_loop, reader, mut writer) = watched(READ_TIMEOUT);
        writer.write_all(b"file:///a\r\n").unwrap();
        drop(reader);
        assert!(closed(&mut writer));
        let mut seen = Seen::new();
        event_loop.dispatch(Some(Duration::from_millis(50)), &mut seen).unwrap();
        assert!(seen.is_empty());

        // The loop goes first, then the reader's owner.
        let (event_loop, reader, mut writer) = watched(READ_TIMEOUT);
        writer.write_all(b"file:///a\r\n").unwrap();
        drop(event_loop);
        drop(reader);
        assert!(closed(&mut writer));
    }
}
