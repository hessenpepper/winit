//! The drag-and-drop decisions, apart from the compositor: what each `wl_data_device` event asks of
//! the offer and which file events a window gets. [`Machine`] holds one seat's drag and drop;
//! [`Port`] carries out its requests. The Wayland glue in `dnd/mod.rs` implements `Port` over the data device,
//! and the tests below over a recording fake. The comparisons (a window by id and identity, an offer
//! by identity with its selected action, the MIME type, the seat owning a window) are the functions
//! here, which the glue and the fake both call.
//!
//! The rules it keeps, each held by a test below:
//! - Only a version 3 offer over an open window of ours offering exactly `text/uri-list`, whose
//!   list read could start, is accepted, with copy as its only action. Versions 1 and 2 cannot
//!   negotiate an action, so the copy-only rule cannot be kept and they are refused (no accept, no
//!   events).
//! - One seat at a time per window: while one seat's drag or drop holds a window, another seat's
//!   drag entering it is refused and gets no events, since the file events name only the window and
//!   two seats' events would interleave. The window is released when that drag ends or its drop is
//!   concluded.
//! - Enter reads the list and sends `HoveredFile` per path; a leave without a drop sends
//!   `HoveredFileCancelled` only when `HoveredFile` was sent. A hover read that fails, times out or
//!   ends with the window gone cancels the offer (its drop is refused).
//! - A drop is taken only for the seat's current offer, the one that entered, with exactly copy as
//!   its selected action; it reads the list again and sends `DroppedFile` per path, then finishes and
//!   destroys the offer. When `HoveredFile` was not yet sent for the drag, the dropped paths are sent
//!   as hovered first, so `HoveredFile` always precedes `DroppedFile`.
//! - A refused, failed, timed-out or empty drop sends no `DroppedFile`, destroys the offer without
//!   finishing it, and sends `HoveredFileCancelled` when `HoveredFile` was sent.
//! - After each read, the window and the offer are looked up again: a window closed or replaced
//!   meanwhile gets no events and its offer is destroyed, never finished; an offer that is no longer
//!   the seat's current one is neither finished nor destroyed, and its drop is cancelled.
//! - Events never reorder: a drag entering while an earlier drop's read is pending ends that drop
//!   first, with what its pipe already holds (its `DroppedFile`s, or `HoveredFileCancelled`), and
//!   only then starts the new drag. The seat's offer table has destroyed the earlier offer by then,
//!   so it is neither finished nor destroyed again.
//! - A read that completes after its drag has ended is ignored (reads are matched by [`ReadId`]).
//!
//! Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last changed by
//! claude-opus-5-5 (medium effort, sp-worker), 2026-11-30.

use std::collections::hash_map::Entry;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};

use ahash::AHashMap;
use sctk::reexports::client::protocol::wl_data_device_manager::DndAction;

use crate::platform_impl::wayland::window::WindowRequests;
use crate::platform_impl::wayland::WindowId;

/// The one MIME type taken.
pub const URI_LIST: &str = "text/uri-list";

/// Whether an offer's MIME types include `text/uri-list`, compared exactly (no case folding, no
/// parameters, no prefix).
pub fn offers_uri_list(mime_types: &[String]) -> bool {
    mime_types.iter().any(|mime| mime == URI_LIST)
}

/// Whether a drop of `offer` may be taken: `current`, the seat's offer as it is now with its
/// selected action, is the same offer, and the action is exactly copy.
pub fn drop_allowed<O: PartialEq>(current: Option<&(O, DndAction)>, offer: &O) -> bool {
    current.is_some_and(|(current, action)| current == offer && *action == DndAction::Copy)
}

/// A window of ours, by its id and the identity of its `WindowRequests`, which a later window
/// given the same id does not share.
#[derive(Debug, Clone)]
pub struct Target {
    pub id: WindowId,
    pub requests: Weak<WindowRequests>,
}

impl Target {
    /// The window under `id` now.
    pub fn of(id: WindowId, requests: &Arc<WindowRequests>) -> Self {
        Self { id, requests: Arc::downgrade(requests) }
    }
}

/// Whether `target` is still the same open window: `requests` holds the very `WindowRequests` it
/// was taken with (not another window's under the same id), not marked closed, and `windows` holds
/// its id.
pub fn window_open<V>(
    target: &Target,
    requests: &AHashMap<WindowId, Arc<WindowRequests>>,
    windows: &AHashMap<WindowId, V>,
) -> bool {
    let same = requests.get(&target.id).is_some_and(|now| {
        target.requests.upgrade().is_some_and(|held| Arc::ptr_eq(&held, now))
            && !now.closed.load(Ordering::Relaxed)
    });
    same && windows.contains_key(&target.id)
}

/// Which seat holds each window's file events, by window id and seat key.
#[derive(Debug)]
pub struct Claims<S> {
    owners: AHashMap<WindowId, S>,
}

impl<S> Default for Claims<S> {
    fn default() -> Self {
        Self { owners: AHashMap::default() }
    }
}

impl<S: Clone + PartialEq> Claims<S> {
    /// Takes `window` for `seat`: `false` when another seat holds it.
    pub fn claim(&mut self, window: WindowId, seat: &S) -> bool {
        match self.owners.entry(window) {
            Entry::Occupied(owner) => owner.get() == seat,
            Entry::Vacant(free) => {
                free.insert(seat.clone());
                true
            },
        }
    }

    /// Gives up `window`, when `seat` holds it.
    pub fn release(&mut self, window: WindowId, seat: &S) {
        if self.owners.get(&window) == Some(seat) {
            self.owners.remove(&window);
        }
    }
}

/// Tells one read from every other read on the seat.
pub type ReadId = u64;

/// A file event for one window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileEvent {
    Hovered(PathBuf),
    HoverCancelled,
    Dropped(PathBuf),
}

/// What the machine asks of the protocol and the application, for one seat.
pub trait Port {
    /// A drag offer, equal only to itself.
    type Offer: Clone + PartialEq;
    /// One window of ours, held so that it can be looked up again later.
    type Window: Clone;

    /// Answers `offer`: `true` accepts `text/uri-list` with copy as the only action; `false`
    /// accepts no type and no action.
    fn answer(&mut self, offer: &Self::Offer, accept: bool);
    /// Starts reading `offer`'s `text/uri-list`, to end in [`Machine::read_done`] with `read`;
    /// `false` when it could not start.
    fn start_read(&mut self, offer: &Self::Offer, read: ReadId) -> bool;
    /// Ends `read` and drops it.
    fn stop_read(&mut self, read: ReadId);
    /// Ends `read` without waiting: the paths when what the pipe holds now reaches the end of the
    /// list before the read's deadline, else `None`.
    fn drain_read(&mut self, read: ReadId) -> Option<Vec<PathBuf>>;
    /// The seat's drag offer as it is now, with its selected action.
    fn current_offer(&mut self) -> Option<(Self::Offer, DndAction)>;
    /// Whether `window` is still the same open window ([`window_open`]).
    fn window_open(&mut self, window: &Self::Window) -> bool;
    /// Takes `window` for this seat ([`Claims::claim`]).
    fn claim(&mut self, window: &Self::Window) -> bool;
    /// Gives up `window` ([`Claims::release`]).
    fn release(&mut self, window: &Self::Window);
    fn send(&mut self, window: &Self::Window, event: FileEvent);
    fn finish(&mut self, offer: &Self::Offer);
    fn destroy(&mut self, offer: &Self::Offer);
}

/// What enter found.
#[derive(Debug, Clone)]
pub struct Entered<O, W> {
    pub offer: O,
    /// The offer's protocol version.
    pub version: u32,
    pub mime_types: Vec<String>,
    /// The window entered, when it is an open window of ours.
    pub window: Option<W>,
}

/// A drag between its enter and its leave or drop.
#[derive(Debug)]
struct Drag<O, W> {
    offer: O,
    /// `None` when the drag is not over a window of ours.
    window: Option<W>,
    /// The offer was answered with `text/uri-list` and copy, and not cancelled since.
    accepted: bool,
    /// The drag holds its window's claim.
    claimed: bool,
    /// `HoveredFile` was sent.
    hovered: bool,
    /// The enter read, while it runs.
    read: Option<ReadId>,
}

/// A drop whose list is being read. It holds its window's claim.
#[derive(Debug)]
struct Dropping<O, W> {
    read: ReadId,
    offer: O,
    window: W,
    hovered: bool,
}

/// One seat's drag and pending drop.
#[derive(Debug)]
pub struct Machine<O, W> {
    drag: Option<Drag<O, W>>,
    dropping: Option<Dropping<O, W>>,
    next_read: ReadId,
}

impl<O, W> Default for Machine<O, W> {
    fn default() -> Self {
        Self { drag: None, dropping: None, next_read: 0 }
    }
}

impl<O: Clone + PartialEq, W: Clone> Machine<O, W> {
    fn new_read(&mut self) -> ReadId {
        self.next_read += 1;
        self.next_read
    }

    /// A drag entered a surface. The seat's offer table has already destroyed the previous offer.
    pub fn enter<P: Port<Offer = O, Window = W>>(
        &mut self,
        port: &mut P,
        entered: Option<Entered<O, W>>,
    ) {
        if let Some(dropping) = self.dropping.take() {
            let paths = port.drain_read(dropping.read);
            conclude(port, dropping, paths, false);
        }
        if let Some(drag) = self.drag.take() {
            end_drag(port, drag);
        }
        let Some(entered) = entered else { return };
        let window = entered.window.clone();
        let wanted = entered.version >= 3 && offers_uri_list(&entered.mime_types);
        let claimed = wanted && window.as_ref().is_some_and(|window| port.claim(window));
        let mut read = None;
        if claimed {
            let id = self.new_read();
            read = port.start_read(&entered.offer, id).then_some(id);
            if read.is_none() {
                if let Some(window) = &window {
                    port.release(window);
                }
            }
        }
        let accepted = read.is_some();
        port.answer(&entered.offer, accepted);
        self.drag = Some(Drag {
            offer: entered.offer,
            window,
            accepted,
            claimed: accepted,
            hovered: false,
            read,
        });
    }

    /// The drag left without a drop. The seat's offer table destroys the offer.
    pub fn leave<P: Port<Offer = O, Window = W>>(&mut self, port: &mut P) {
        if let Some(drag) = self.drag.take() {
            end_drag(port, drag);
        }
    }

    /// The drag moved within its surface: nothing changes.
    pub fn motion<P: Port<Offer = O, Window = W>>(&mut self, _port: &mut P) {}

    /// The drag was dropped: taken when the seat's current offer is still the drag's, with copy
    /// selected ([`drop_allowed`]).
    pub fn drop<P: Port<Offer = O, Window = W>>(&mut self, port: &mut P) {
        let Some(drag) = self.drag.take() else { return };
        let current = port.current_offer();
        let copy = drop_allowed(current.as_ref(), &drag.offer);
        if let Some(read) = drag.read {
            port.stop_read(read);
        }
        let window =
            drag.window.clone().filter(|window| drag.accepted && copy && port.window_open(window));
        let Some(window) = window else {
            port.destroy(&drag.offer);
            if let Some(window) = &drag.window {
                if drag.hovered {
                    send_if_open(port, window, FileEvent::HoverCancelled);
                }
                if drag.claimed {
                    port.release(window);
                }
            }
            return;
        };
        let read = self.new_read();
        let dropping = Dropping { read, offer: drag.offer, window, hovered: drag.hovered };
        if port.start_read(&dropping.offer, read) {
            self.dropping = Some(dropping);
        } else {
            conclude(port, dropping, None, true);
        }
    }

    /// `read` ended with the paths of its list, or `None` when it failed, timed out or was too
    /// long. A read of an ended drag is ignored.
    pub fn read_done<P: Port<Offer = O, Window = W>>(
        &mut self,
        port: &mut P,
        read: ReadId,
        paths: Option<Vec<PathBuf>>,
    ) {
        if self.dropping.as_ref().is_some_and(|dropping| dropping.read == read) {
            let dropping = self.dropping.take().expect("checked above");
            let alive = port.current_offer().is_some_and(|(current, _)| current == dropping.offer);
            let paths = if alive { paths } else { None };
            conclude(port, dropping, paths, alive);
            return;
        }
        let Some(drag) = self.drag.as_mut().filter(|drag| drag.read == Some(read)) else { return };
        drag.read = None;
        let window = drag.window.clone().filter(|window| port.window_open(window));
        match (paths, window) {
            (Some(paths), Some(window)) => {
                drag.hovered = !paths.is_empty();
                for path in paths {
                    port.send(&window, FileEvent::Hovered(path));
                }
            },
            _ => {
                // Failed, timed out, or the window is gone: the offer is cancelled and its drop
                // will be refused.
                drag.accepted = false;
                port.answer(&drag.offer, false);
            },
        }
    }

    /// The seat is gone: its drag and its drop end, and their offers are destroyed.
    pub fn seat_removed<P: Port<Offer = O, Window = W>>(&mut self, port: &mut P) {
        if let Some(dropping) = self.dropping.take() {
            port.stop_read(dropping.read);
            conclude(port, dropping, None, true);
        }
        if let Some(drag) = self.drag.take() {
            port.destroy(&drag.offer);
            end_drag(port, drag);
        }
    }
}

/// Ends a drag without a drop: stops its read, cancels its hover and gives up its window. Its offer
/// is the seat's offer table's to destroy.
fn end_drag<P: Port>(port: &mut P, drag: Drag<P::Offer, P::Window>) {
    if let Some(read) = drag.read {
        port.stop_read(read);
    }
    if let Some(window) = &drag.window {
        if drag.hovered {
            send_if_open(port, window, FileEvent::HoverCancelled);
        }
        if drag.claimed {
            port.release(window);
        }
    }
}

/// Ends a drop with the paths its read found and gives up its window. `offer_alive` is false when
/// the offer is no longer the seat's (its offer table has destroyed it), which is then neither
/// finished nor destroyed.
fn conclude<P: Port>(
    port: &mut P,
    dropping: Dropping<P::Offer, P::Window>,
    paths: Option<Vec<PathBuf>>,
    offer_alive: bool,
) {
    let window = dropping.window;
    port.release(&window);
    if !port.window_open(&window) {
        if offer_alive {
            port.destroy(&dropping.offer);
        }
        return;
    }
    let paths = paths.filter(|paths| !paths.is_empty());
    let Some(paths) = paths else {
        if offer_alive {
            port.destroy(&dropping.offer);
        }
        if dropping.hovered {
            port.send(&window, FileEvent::HoverCancelled);
        }
        return;
    };
    if !dropping.hovered {
        for path in &paths {
            port.send(&window, FileEvent::Hovered(path.clone()));
        }
    }
    for path in paths {
        port.send(&window, FileEvent::Dropped(path));
    }
    if offer_alive {
        port.finish(&dropping.offer);
        port.destroy(&dropping.offer);
    }
}

fn send_if_open<P: Port>(port: &mut P, window: &P::Window, event: FileEvent) {
    if port.window_open(window) {
        port.send(window, event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::atomic::AtomicBool;

    /// Every request and event of every seat, in order. Windows are by their id's number.
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Call {
        Answer(u32, bool),
        StartRead(u32, ReadId),
        StopRead(ReadId),
        DrainRead(ReadId),
        Send(u64, FileEvent),
        Finish(u32),
        Destroy(u32),
    }
    use Call::*;
    use FileEvent::*;

    /// The windows and claims every seat sees, and the calls of every seat.
    #[derive(Default)]
    struct World {
        requests: AHashMap<WindowId, Arc<WindowRequests>>,
        windows: AHashMap<WindowId, ()>,
        /// Replaced windows' `WindowRequests`, kept alive so that only their identity tells them
        /// from their replacements.
        retired: Vec<Arc<WindowRequests>>,
        claims: Claims<u32>,
        calls: Vec<Call>,
    }

    fn requests() -> Arc<WindowRequests> {
        Arc::new(WindowRequests {
            closed: AtomicBool::new(false),
            redraw_requested: AtomicBool::new(false),
        })
    }

    /// One seat. Offers are numbers.
    struct Fake {
        world: Rc<RefCell<World>>,
        seat: u32,
        /// The seat's offer as its offer table holds it now, with its selected action.
        current: Option<(u32, DndAction)>,
        /// What a drain finds.
        drained: Option<Vec<PathBuf>>,
        /// `start_read` fails.
        no_reads: bool,
    }

    impl Fake {
        fn new() -> Self {
            Self::on(Rc::default(), 1)
        }

        fn on(world: Rc<RefCell<World>>, seat: u32) -> Self {
            Self { world, seat, current: None, drained: None, no_reads: false }
        }

        /// Another seat on the same windows.
        fn other_seat(&self) -> Self {
            Self::on(self.world.clone(), self.seat + 1)
        }

        /// Window `n`, opened when it is not open.
        fn window(&self, n: u64) -> Target {
            let mut world = self.world.borrow_mut();
            let id = WindowId::from(n);
            let requests = world.requests.entry(id).or_insert_with(requests).clone();
            world.windows.insert(id, ());
            Target::of(id, &requests)
        }

        fn close(&self, n: u64) {
            let world = self.world.borrow();
            world.requests[&WindowId::from(n)].closed.store(true, Ordering::Relaxed);
        }

        /// Another window under the same id, the old one still alive.
        fn replace(&self, n: u64) {
            let mut world = self.world.borrow_mut();
            let old = world.requests.insert(WindowId::from(n), requests()).unwrap();
            world.retired.push(old);
        }

        fn unmap(&self, n: u64) {
            self.world.borrow_mut().windows.remove(&WindowId::from(n));
        }

        fn forget(&self, n: u64) {
            self.world.borrow_mut().requests.remove(&WindowId::from(n));
        }

        fn calls(&self) -> Vec<Call> {
            self.world.borrow().calls.clone()
        }

        fn clear(&self) {
            self.world.borrow_mut().calls.clear();
        }

        fn push(&self, call: Call) {
            self.world.borrow_mut().calls.push(call);
        }
    }

    impl Port for Fake {
        type Offer = u32;
        type Window = Target;

        fn answer(&mut self, offer: &u32, accept: bool) {
            self.push(Answer(*offer, accept));
        }
        fn start_read(&mut self, offer: &u32, read: ReadId) -> bool {
            self.push(StartRead(*offer, read));
            !self.no_reads
        }
        fn stop_read(&mut self, read: ReadId) {
            self.push(StopRead(read));
        }
        fn drain_read(&mut self, read: ReadId) -> Option<Vec<PathBuf>> {
            self.push(DrainRead(read));
            self.drained.take()
        }
        fn current_offer(&mut self) -> Option<(u32, DndAction)> {
            self.current
        }
        fn window_open(&mut self, window: &Target) -> bool {
            let world = self.world.borrow();
            window_open(window, &world.requests, &world.windows)
        }
        fn claim(&mut self, window: &Target) -> bool {
            self.world.borrow_mut().claims.claim(window.id, &self.seat)
        }
        fn release(&mut self, window: &Target) {
            self.world.borrow_mut().claims.release(window.id, &self.seat);
        }
        fn send(&mut self, window: &Target, event: FileEvent) {
            self.push(Send(window.id.into(), event));
        }
        fn finish(&mut self, offer: &u32) {
            self.push(Finish(*offer));
        }
        fn destroy(&mut self, offer: &u32) {
            self.push(Destroy(*offer));
        }
    }

    type M = Machine<u32, Target>;

    /// What enter finds for `offer` over window `window`, with these MIME types and version.
    fn found(
        f: &Fake,
        offer: u32,
        window: u64,
        mime_types: &[&str],
        version: u32,
    ) -> Entered<u32, Target> {
        let mime_types = mime_types.iter().map(|mime| mime.to_string()).collect();
        Entered { offer, version, mime_types, window: Some(f.window(window)) }
    }

    /// A version 3 `text/uri-list` offer enters window `window`; as the offer table does, it becomes the
    /// seat's current offer, with copy selected (the action winit asks for).
    fn enter(m: &mut M, f: &mut Fake, offer: u32, window: u64) {
        let entered = found(f, offer, window, &[URI_LIST], 3);
        f.current = Some((offer, DndAction::Copy));
        m.enter(f, Some(entered));
    }

    fn p(s: &str) -> PathBuf {
        PathBuf::from(s)
    }

    fn some(paths: &[&str]) -> Option<Vec<PathBuf>> {
        Some(paths.iter().map(|s| p(s)).collect())
    }

    /// Enter on window 7 with offer 1, its hover read (1) done with `/a`.
    fn hovering() -> (M, Fake) {
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        m.read_done(&mut f, 1, some(&["/a"]));
        f.clear();
        (m, f)
    }

    #[test]
    fn enter_motion_leave() {
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        m.read_done(&mut f, 1, some(&["/a", "/b"]));
        m.motion(&mut f);
        m.motion(&mut f);
        m.leave(&mut f);
        assert_eq!(
            f.calls(),
            [
                StartRead(1, 1),
                Answer(1, true),
                Send(7, Hovered(p("/a"))),
                Send(7, Hovered(p("/b"))),
                Send(7, HoverCancelled),
            ]
        );
    }

    #[test]
    fn a_leave_before_the_hover_read_ends_sends_no_cancel() {
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        m.leave(&mut f);
        // The read ending late is ignored.
        m.read_done(&mut f, 1, some(&["/a"]));
        assert_eq!(f.calls(), [StartRead(1, 1), Answer(1, true), StopRead(1)]);
    }

    #[test]
    fn a_drop_reads_again_and_takes_the_drop_list() {
        let (mut m, mut f) = hovering();
        m.drop(&mut f);
        m.read_done(&mut f, 2, some(&["/b"]));
        // A leave after the drop sends nothing.
        m.leave(&mut f);
        assert_eq!(f.calls(), [StartRead(1, 2), Send(7, Dropped(p("/b"))), Finish(1), Destroy(1)]);
    }

    #[test]
    fn a_drop_before_the_hover_read_ends_sends_hovered_first() {
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        m.drop(&mut f);
        m.read_done(&mut f, 1, some(&["/old"]));
        m.read_done(&mut f, 2, some(&["/a", "/b"]));
        assert_eq!(
            f.calls(),
            [
                StartRead(1, 1),
                Answer(1, true),
                StopRead(1),
                StartRead(1, 2),
                Send(7, Hovered(p("/a"))),
                Send(7, Hovered(p("/b"))),
                Send(7, Dropped(p("/a"))),
                Send(7, Dropped(p("/b"))),
                Finish(1),
                Destroy(1),
            ]
        );
    }

    #[test]
    fn a_drop_is_taken_only_for_the_same_offer_with_copy_selected() {
        let refused = [
            Some((1, DndAction::Move)),
            Some((1, DndAction::Ask)),
            Some((1, DndAction::empty())),
            Some((1, DndAction::Copy | DndAction::Move)),
            Some((2, DndAction::Copy)),
            None,
        ];
        for current in refused {
            let (mut m, mut f) = hovering();
            f.current = current;
            m.drop(&mut f);
            assert_eq!(f.calls(), [Destroy(1), Send(7, HoverCancelled)], "{current:?}");
        }
        let (mut m, mut f) = hovering();
        f.current = Some((1, DndAction::Copy));
        m.drop(&mut f);
        assert_eq!(f.calls(), [StartRead(1, 2)]);
    }

    #[test]
    fn a_failed_or_empty_drop_cancels_the_hover_and_never_finishes() {
        for paths in [None, some(&[])] {
            let (mut m, mut f) = hovering();
            m.drop(&mut f);
            m.read_done(&mut f, 2, paths);
            assert_eq!(f.calls(), [StartRead(1, 2), Destroy(1), Send(7, HoverCancelled)]);
        }
        // A drop read that cannot start.
        let (mut m, mut f) = hovering();
        f.no_reads = true;
        m.drop(&mut f);
        assert_eq!(f.calls(), [StartRead(1, 2), Destroy(1), Send(7, HoverCancelled)]);
    }

    #[test]
    fn a_timed_out_hover_read_cancels_the_offer_and_its_drop() {
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        m.read_done(&mut f, 1, None);
        m.drop(&mut f);
        assert_eq!(f.calls(), [StartRead(1, 1), Answer(1, true), Answer(1, false), Destroy(1)]);
    }

    #[test]
    fn a_hover_read_that_cannot_start_cancels_the_offer_and_its_drop() {
        let (mut m, mut f) = (M::default(), Fake::new());
        f.no_reads = true;
        enter(&mut m, &mut f, 1, 7);
        // A read at drop would start now, but the offer was refused.
        f.no_reads = false;
        m.drop(&mut f);
        assert_eq!(f.calls(), [StartRead(1, 1), Answer(1, false), Destroy(1)]);
    }

    #[test]
    fn a_hover_read_ending_on_a_closed_window_cancels_the_offer_and_sends_nothing() {
        for paths in [some(&["/a"]), None] {
            let (mut m, mut f) = (M::default(), Fake::new());
            enter(&mut m, &mut f, 1, 7);
            f.close(7);
            m.read_done(&mut f, 1, paths);
            m.leave(&mut f);
            assert_eq!(f.calls(), [StartRead(1, 1), Answer(1, true), Answer(1, false)]);
        }
    }

    #[test]
    fn a_window_is_the_same_only_by_its_id_and_identity_while_open() {
        let f = Fake::new();
        let target = f.window(7);
        let open = |f: &Fake, target: &Target| {
            let world = f.world.borrow();
            window_open(target, &world.requests, &world.windows)
        };
        assert!(open(&f, &target));
        // Another open window is not this one.
        assert!(!open(&f, &Target { id: WindowId::from(8), requests: target.requests.clone() }));
        type Change = fn(&Fake, u64);
        let changes: [(&str, Change); 4] = [
            ("closed, still in the maps", Fake::close),
            ("replaced under the same id", Fake::replace),
            ("no longer in the windows", Fake::unmap),
            ("no longer in the requests", Fake::forget),
        ];
        for (what, change) in changes {
            let f = Fake::new();
            let target = f.window(7);
            change(&f, 7);
            assert!(!open(&f, &target), "{what}");
        }
    }

    #[test]
    fn a_drop_on_a_closed_or_replaced_window_sends_nothing_and_never_finishes() {
        type Change = fn(&Fake, u64);
        let changes: [Change; 4] = [Fake::close, Fake::replace, Fake::unmap, Fake::forget];
        for change in changes {
            // While the drop was read.
            let (mut m, mut f) = hovering();
            m.drop(&mut f);
            change(&f, 7);
            m.read_done(&mut f, 2, some(&["/a"]));
            assert_eq!(f.calls(), [StartRead(1, 2), Destroy(1)]);
            // Before the drop.
            let (mut m, mut f) = hovering();
            change(&f, 7);
            m.drop(&mut f);
            assert_eq!(f.calls(), [Destroy(1)]);
        }
    }

    #[test]
    fn a_drop_read_ending_after_its_offer_is_gone_is_cancelled() {
        for current in [None, Some((9, DndAction::Copy))] {
            let (mut m, mut f) = hovering();
            m.drop(&mut f);
            f.current = current;
            m.read_done(&mut f, 2, some(&["/a"]));
            assert_eq!(f.calls(), [StartRead(1, 2), Send(7, HoverCancelled)], "{current:?}");
        }
    }

    #[test]
    fn a_second_enter_ends_a_pending_drop_first() {
        // The earlier list is all in the pipe: its drop is delivered before the new drag's events,
        // and its offer, destroyed by the offer table, is not used.
        let (mut m, mut f) = hovering();
        m.drop(&mut f);
        f.drained = some(&["/a"]);
        enter(&mut m, &mut f, 2, 7);
        m.read_done(&mut f, 3, some(&["/b"]));
        // The earlier read ending late is ignored.
        m.read_done(&mut f, 2, some(&["/a"]));
        assert_eq!(
            f.calls(),
            [
                StartRead(1, 2),
                DrainRead(2),
                Send(7, Dropped(p("/a"))),
                StartRead(2, 3),
                Answer(2, true),
                Send(7, Hovered(p("/b"))),
            ]
        );

        // The earlier list is not all there: its hover is cancelled first.
        let (mut m, mut f) = hovering();
        m.drop(&mut f);
        enter(&mut m, &mut f, 2, 8);
        m.read_done(&mut f, 3, some(&["/b"]));
        assert_eq!(
            f.calls(),
            [
                StartRead(1, 2),
                DrainRead(2),
                Send(7, HoverCancelled),
                StartRead(2, 3),
                Answer(2, true),
                Send(8, Hovered(p("/b"))),
            ]
        );
    }

    #[test]
    fn an_enter_without_a_leave_ends_the_last_drag() {
        let (mut m, mut f) = hovering();
        enter(&mut m, &mut f, 2, 8);
        assert_eq!(f.calls(), [Send(7, HoverCancelled), StartRead(2, 2), Answer(2, true)]);
    }

    #[test]
    fn versions_1_and_2_are_refused() {
        for version in [1, 2] {
            let (mut m, mut f) = (M::default(), Fake::new());
            let entered = found(&f, 1, 7, &[URI_LIST], version);
            m.enter(&mut f, Some(entered));
            f.current = Some((1, DndAction::Copy));
            m.drop(&mut f);
            assert_eq!(f.calls(), [Answer(1, false), Destroy(1)], "version {version}");
        }
    }

    #[test]
    fn only_exactly_text_uri_list_over_our_window_is_accepted() {
        let refused: [&[&str]; 7] = [
            &[],
            &["text/plain"],
            &["text/uri-list-extra"],
            &["TEXT/URI-LIST"],
            &["text/uri-list "],
            &["text/uri-list;charset=utf-8"],
            &["text/uri"],
        ];
        for mime_types in refused {
            let (mut m, mut f) = (M::default(), Fake::new());
            let entered = found(&f, 1, 7, mime_types, 3);
            m.enter(&mut f, Some(entered));
            assert_eq!(f.calls(), [Answer(1, false)], "{mime_types:?}");
        }
        // Off our windows.
        let (mut m, mut f) = (M::default(), Fake::new());
        let mut entered = found(&f, 1, 7, &[URI_LIST], 3);
        entered.window = None;
        m.enter(&mut f, Some(entered));
        assert_eq!(f.calls(), [Answer(1, false)]);
        // Among other types.
        let (mut m, mut f) = (M::default(), Fake::new());
        let entered = found(&f, 1, 7, &["text/plain", URI_LIST], 3);
        m.enter(&mut f, Some(entered));
        assert_eq!(f.calls(), [StartRead(1, 1), Answer(1, true)]);
    }

    #[test]
    fn a_removed_seat_ends_its_drag_and_drop() {
        let (mut m, mut f) = hovering();
        m.seat_removed(&mut f);
        assert_eq!(f.calls(), [Destroy(1), Send(7, HoverCancelled)]);

        let (mut m, mut f) = hovering();
        m.drop(&mut f);
        m.seat_removed(&mut f);
        m.read_done(&mut f, 2, some(&["/a"]));
        assert_eq!(f.calls(), [StartRead(1, 2), StopRead(2), Destroy(1), Send(7, HoverCancelled)]);
        // And its window is free for another seat.
        let mut g = f.other_seat();
        let mut n = M::default();
        f.clear();
        enter(&mut n, &mut g, 5, 7);
        assert_eq!(f.calls(), [StartRead(5, 1), Answer(5, true)]);
    }

    #[test]
    fn claims_are_by_window_and_seat() {
        let mut claims = Claims::<u32>::default();
        let (w7, w8) = (WindowId::from(7), WindowId::from(8));
        assert!(claims.claim(w7, &1));
        assert!(claims.claim(w7, &1));
        assert!(!claims.claim(w7, &2));
        assert!(claims.claim(w8, &2));
        // Only the holder gives a window up.
        claims.release(w7, &2);
        assert!(!claims.claim(w7, &2));
        claims.release(w7, &1);
        assert!(claims.claim(w7, &2));
    }

    #[test]
    fn a_second_seat_is_refused_while_another_seat_drags_on_the_window() {
        let (mut a, mut fa) = hovering();
        let (mut b, mut fb) = (M::default(), fa.other_seat());
        enter(&mut b, &mut fb, 2, 7);
        b.drop(&mut fb);
        // Another window is free.
        enter(&mut b, &mut fb, 3, 8);
        b.leave(&mut fb);
        a.leave(&mut fa);
        // Free again once A has left.
        enter(&mut b, &mut fb, 4, 7);
        assert_eq!(
            fa.calls(),
            [
                Answer(2, false),
                Destroy(2),
                StartRead(3, 1),
                Answer(3, true),
                StopRead(1),
                Send(7, HoverCancelled),
                StartRead(4, 2),
                Answer(4, true),
            ]
        );
    }

    #[test]
    fn a_second_seat_is_refused_while_another_seats_drop_is_read() {
        // A drops on 7 and its list is still being read when B enters 7; A's drop then ends, in
        // both ways, with no event of B's between A's.
        for (paths, ending) in [
            (some(&["/a"]), vec![Send(7, Dropped(p("/a"))), Finish(1), Destroy(1)]),
            (None, vec![Destroy(1), Send(7, HoverCancelled)]),
        ] {
            let (mut a, mut fa) = hovering();
            a.drop(&mut fa);
            let (mut b, mut fb) = (M::default(), fa.other_seat());
            enter(&mut b, &mut fb, 2, 7);
            // B's offer was refused: no read of B's ever completes.
            b.read_done(&mut fb, 1, some(&["/b"]));
            a.read_done(&mut fa, 2, paths);
            b.leave(&mut fb);
            let mut expected = vec![StartRead(1, 2), Answer(2, false)];
            expected.extend(ending);
            assert_eq!(fa.calls(), expected);
            // B's next drag on 7, after A's drop, is accepted.
            fa.clear();
            enter(&mut b, &mut fb, 3, 7);
            assert_eq!(fa.calls(), [StartRead(3, 1), Answer(3, true)]);
        }
    }
}
