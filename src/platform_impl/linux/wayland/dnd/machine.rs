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
//!   ends with the window gone or the offer no longer the seat's cancels the drag (its drop is
//!   refused) and gives up its window, so another seat may take it before this drag leaves.
//! - A drop is taken only for the seat's current offer, the one that entered, with exactly copy as
//!   its selected action, and only when its hover read, if still running, is not past its deadline
//!   (a timeout not yet dispatched still refuses the drop); it reads the list again and sends `DroppedFile` per path, then finishes and
//!   destroys the offer. When `HoveredFile` was not yet sent for the drag, the dropped paths are sent
//!   as hovered first, so `HoveredFile` always precedes `DroppedFile`.
//! - A refused, failed, timed-out or empty drop sends no `DroppedFile`, destroys the offer without
//!   finishing it, and sends `HoveredFileCancelled` when `HoveredFile` was sent.
//! - After each read, the window and the offer are looked up again: a window closed or replaced
//!   meanwhile gets no events and its offer is destroyed, never finished; an offer that is no longer
//!   the seat's current one gets no request at all (no answer, finish or destroy), and its hover or
//!   drop is cancelled.
//! - Events never reorder: a drag entering while an earlier drop's read is pending ends that drop
//!   first, with what its pipe already holds (its `DroppedFile`s, or `HoveredFileCancelled`), and
//!   only then starts the new drag. The seat's offer table has destroyed the earlier offer by then,
//!   so it is neither finished nor destroyed again.
//! - A read that completes after its drag has ended is ignored (reads are matched by [`ReadId`]).
//! - A seat removed or replaced ends its drag and drop first ([`replace_seat`]): its hover is
//!   cancelled, its windows given up, and its offers destroyed only while still current.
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
    /// Ends `read` and drops it: `true` when its deadline had passed (its timeout not yet
    /// dispatched), so that what it read must not be taken.
    fn stop_read(&mut self, read: ReadId) -> bool;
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
    /// The drag holds its window's claim. Given up when its hover read fails or is cancelled.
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
    /// selected ([`drop_allowed`]), and its hover read, if still running, is within its deadline.
    /// A refused drop destroys the offer only while it is still the seat's current one.
    pub fn drop<P: Port<Offer = O, Window = W>>(&mut self, port: &mut P) {
        let Some(drag) = self.drag.take() else { return };
        let expired = drag.read.is_some_and(|read| port.stop_read(read));
        let current = port.current_offer();
        let live = current.as_ref().is_some_and(|(current, _)| *current == drag.offer);
        let copy = drop_allowed(current.as_ref(), &drag.offer);
        let window = drag
            .window
            .clone()
            .filter(|window| drag.accepted && !expired && copy && port.window_open(window));
        let Some(window) = window else {
            if live {
                port.destroy(&drag.offer);
            }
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
            let alive = is_current(port, &dropping.offer);
            let paths = if alive { paths } else { None };
            conclude(port, dropping, paths, alive);
            return;
        }
        let Some(drag) = self.drag.as_mut().filter(|drag| drag.read == Some(read)) else { return };
        drag.read = None;
        let live = is_current(port, &drag.offer);
        let window = drag.window.clone().filter(|window| live && port.window_open(window));
        match (paths, window) {
            (Some(paths), Some(window)) => {
                drag.hovered = !paths.is_empty();
                for path in paths {
                    port.send(&window, FileEvent::Hovered(path));
                }
            },
            _ => {
                // Failed, timed out, the window is gone or the offer is no longer the seat's: the
                // drag is cancelled, its drop will be refused, and its window is given up for
                // another seat. `HoveredFile` was not sent (only this read sends it), so nothing
                // of this drag's can follow another seat's events on the window. A stale offer
                // gets no request.
                drag.accepted = false;
                if live {
                    port.answer(&drag.offer, false);
                }
                if drag.claimed {
                    drag.claimed = false;
                    if let Some(window) = &drag.window {
                        port.release(window);
                    }
                }
            },
        }
    }

    /// The seat is gone or replaced: its drag and its drop end, and their offers are destroyed
    /// while still the seat's current one ([`is_current`]); an offer no longer current gets no
    /// request, and is the offer table's to destroy. Held by `a_removed_seat_ends_its_drag_and_drop`
    /// and `a_removed_seat_sends_no_request_to_a_stale_offer`.
    pub fn seat_removed<P: Port<Offer = O, Window = W>>(&mut self, port: &mut P) {
        if let Some(dropping) = self.dropping.take() {
            port.stop_read(dropping.read);
            let alive = is_current(port, &dropping.offer);
            conclude(port, dropping, None, alive);
        }
        if let Some(drag) = self.drag.take() {
            if is_current(port, &drag.offer) {
                port.destroy(&drag.offer);
            }
            end_drag(port, drag);
        }
    }
}

/// Installs `new` as `seat`'s entry of the map `map` picks out of `state` (`None` when the seat is
/// removed), after ending the entry it replaces with `end`. `end` runs while the map holds no entry
/// for the seat, so the old drag and drop end (their hover cancelled, their windows' claims given
/// up) before anything of the new one exists, and the old entry is dropped when `end` returns.
/// Held by `a_replaced_seat_ends_its_drag_and_drop_before_the_new_one_is_installed`.
///
/// Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
pub fn replace_seat<St, K: Eq + std::hash::Hash + Clone, S>(
    state: &mut St,
    map: fn(&mut St) -> &mut AHashMap<K, S>,
    seat: &K,
    new: Option<S>,
    end: impl FnOnce(&mut St, S),
) {
    if let Some(old) = map(state).remove(seat) {
        end(state, old);
    }
    if let Some(new) = new {
        map(state).insert(seat.clone(), new);
    }
}

/// Whether `offer` is still the seat's current drag offer. Every decision after a read (hover and
/// drop completion), at a drop and at the seat's removal asks this before taking the read or
/// sending the offer a request. It asks identity only, never the selected action: a hover read may
/// end before the compositor selects copy (held by
/// `a_hover_read_ending_before_copy_is_selected_is_taken`).
fn is_current<P: Port>(port: &mut P, offer: &P::Offer) -> bool {
    port.current_offer().is_some_and(|(current, _)| current == *offer)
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
    use std::time::Duration;

    use calloop::EventLoop;

    use crate::platform_impl::wayland::dnd::read::{self, Readers};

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
        /// Every read stopped is past its deadline, unless it is in `readers`.
        expired: bool,
        /// Real reads, stopped through the glue's own [`Readers::stop`].
        readers: Readers<()>,
    }

    impl Fake {
        fn new() -> Self {
            Self::on(Rc::default(), 1)
        }

        fn on(world: Rc<RefCell<World>>, seat: u32) -> Self {
            Self {
                world,
                seat,
                current: None,
                drained: None,
                no_reads: false,
                expired: false,
                readers: Readers::default(),
            }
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

        /// Whether another seat could take window `n` now (the probe gives it back at once).
        fn free(&self, n: u64) -> bool {
            let mut world = self.world.borrow_mut();
            let (id, probe) = (WindowId::from(n), u32::MAX);
            let free = world.claims.claim(id, &probe);
            world.claims.release(id, &probe);
            free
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
        fn stop_read(&mut self, read: ReadId) -> bool {
            self.push(StopRead(read));
            if self.readers.contains(read) {
                self.readers.stop(read)
            } else {
                self.expired
            }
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
        // The literal protocol value, not `URI_LIST`, so a wrong constant fails here.
        let entered = found(f, offer, window, &["text/uri-list"], 3);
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
        // The same offer with another action: refused, and the offer, still the seat's, destroyed.
        let refused = [
            DndAction::Move,
            DndAction::Ask,
            DndAction::empty(),
            DndAction::Copy | DndAction::Move,
        ];
        for action in refused {
            let (mut m, mut f) = hovering();
            f.current = Some((1, action));
            m.drop(&mut f);
            assert_eq!(f.calls(), [Destroy(1), Send(7, HoverCancelled)], "{action:?}");
            assert!(f.free(7), "{action:?}");
        }
        // Another offer, or none: refused, and the stale offer gets no request.
        for current in [Some((2, DndAction::Copy)), None] {
            let (mut m, mut f) = hovering();
            f.current = current;
            m.drop(&mut f);
            assert_eq!(f.calls(), [Send(7, HoverCancelled)], "{current:?}");
            assert!(f.free(7), "{current:?}");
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
        // Its window is free for another seat at once.
        assert!(f.free(7));
        f.no_reads = false;
        m.drop(&mut f);
        assert_eq!(f.calls(), [StartRead(1, 1), Answer(1, false), Destroy(1)]);
    }

    #[test]
    fn a_hover_read_ending_on_a_closed_or_replaced_window_cancels_the_offer_and_sends_nothing() {
        type Change = fn(&Fake, u64);
        let changes: [Change; 2] = [Fake::close, Fake::replace];
        for change in changes {
            for paths in [some(&["/a"]), None] {
                let (mut m, mut f) = (M::default(), Fake::new());
                enter(&mut m, &mut f, 1, 7);
                change(&f, 7);
                m.read_done(&mut f, 1, paths);
                // The window is given up at once, before the drag leaves.
                assert!(f.free(7));
                // Another seat takes the window now under id 7, while this drag is still on.
                let (mut n, mut g) = (M::default(), f.other_seat());
                enter(&mut n, &mut g, 2, 7);
                m.leave(&mut f);
                assert!(!f.free(7), "this seat's leave gave up the other seat's window");
                assert_eq!(
                    f.calls(),
                    [
                        StartRead(1, 1),
                        Answer(1, true),
                        Answer(1, false),
                        StartRead(2, 1),
                        Answer(2, true)
                    ]
                );
            }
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
            assert!(f.free(7));
            // Before the drop.
            let (mut m, mut f) = hovering();
            change(&f, 7);
            m.drop(&mut f);
            assert_eq!(f.calls(), [Destroy(1)]);
            assert!(f.free(7));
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
            assert!(f.free(7), "{current:?}");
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
            let entered = found(&f, 1, 7, &["text/uri-list"], version);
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
        let mut entered = found(&f, 1, 7, &["text/uri-list"], 3);
        entered.window = None;
        m.enter(&mut f, Some(entered));
        assert_eq!(f.calls(), [Answer(1, false)]);
        // Among other types.
        let (mut m, mut f) = (M::default(), Fake::new());
        let entered = found(&f, 1, 7, &["text/plain", "text/uri-list"], 3);
        m.enter(&mut f, Some(entered));
        assert_eq!(f.calls(), [StartRead(1, 1), Answer(1, true)]);
    }

    #[test]
    fn a_removed_seat_ends_its_drag_and_drop() {
        let (mut m, mut f) = hovering();
        assert!(!f.free(7));
        m.seat_removed(&mut f);
        assert_eq!(f.calls(), [Destroy(1), Send(7, HoverCancelled)]);
        assert!(f.free(7));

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

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
    #[test]
    fn a_drop_while_the_hover_read_is_past_its_deadline_is_refused() {
        // The hover read is still pending (its timeout not yet dispatched) when the drop comes.
        // Within its deadline the drop is taken.
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        m.drop(&mut f);
        assert_eq!(f.calls(), [StartRead(1, 1), Answer(1, true), StopRead(1), StartRead(1, 2)]);
        // Past it, the drop is refused although the offer was accepted, and the window is free.
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        f.expired = true;
        m.drop(&mut f);
        m.read_done(&mut f, 1, some(&["/a"]));
        assert_eq!(f.calls(), [StartRead(1, 1), Answer(1, true), StopRead(1), Destroy(1)]);
        assert!(f.free(7));
    }

    #[test]
    fn a_failed_hover_read_gives_its_window_up_to_another_seat() {
        // A's hover read fails or times out (both end in `None`) while A stays over window 7.
        let (mut a, mut fa) = (M::default(), Fake::new());
        enter(&mut a, &mut fa, 1, 7);
        a.read_done(&mut fa, 1, None);
        // B enters window 7 before A leaves, and is accepted.
        let (mut b, mut fb) = (M::default(), fa.other_seat());
        fa.clear();
        enter(&mut b, &mut fb, 2, 7);
        b.read_done(&mut fb, 1, some(&["/b"]));
        // A's leave keeps B's claim and sends nothing on 7.
        a.leave(&mut fa);
        assert!(!fa.free(7));
        b.leave(&mut fb);
        assert!(fa.free(7));
        assert_eq!(
            fa.calls(),
            [StartRead(2, 1), Answer(2, true), Send(7, Hovered(p("/b"))), Send(7, HoverCancelled)]
        );
    }

    #[test]
    fn a_hover_read_ending_after_its_offer_is_gone_sends_nothing_and_no_request() {
        for current in [None, Some((9, DndAction::Copy))] {
            for paths in [some(&["/a"]), None] {
                let (mut m, mut f) = (M::default(), Fake::new());
                enter(&mut m, &mut f, 1, 7);
                f.current = current;
                f.clear();
                m.read_done(&mut f, 1, paths.clone());
                // Neither events nor an answer to the stale offer; the window is free.
                assert_eq!(f.calls(), [], "{current:?} {paths:?}");
                assert!(f.free(7), "{current:?} {paths:?}");
                // Its drop is refused without a request against the stale offer.
                m.drop(&mut f);
                assert_eq!(f.calls(), [], "{current:?} {paths:?}");
            }
        }
    }

    #[test]
    fn a_refused_seats_ending_never_releases_the_owners_window() {
        let (mut a, mut fa) = hovering();
        let (mut b, mut fb) = (M::default(), fa.other_seat());
        // B is refused on 7 and ends in each way; A holds 7 throughout.
        enter(&mut b, &mut fb, 2, 7);
        b.leave(&mut fb);
        assert!(!fa.free(7));
        enter(&mut b, &mut fb, 3, 7);
        fb.current = Some((3, DndAction::Copy));
        b.drop(&mut fb);
        assert!(!fa.free(7));
        enter(&mut b, &mut fb, 4, 7);
        b.seat_removed(&mut fb);
        assert!(!fa.free(7));
        // A's drop is still taken and concluded, then the window is free.
        a.drop(&mut fa);
        a.read_done(&mut fa, 2, some(&["/a"]));
        assert!(fa.free(7));
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
    #[test]
    fn a_removed_seat_sends_no_request_to_a_stale_offer() {
        for current in [None, Some((9, DndAction::Copy))] {
            // A hover whose read ended after its offer stopped being the seat's.
            let (mut m, mut f) = (M::default(), Fake::new());
            enter(&mut m, &mut f, 1, 7);
            f.current = current;
            m.read_done(&mut f, 1, some(&["/a"]));
            f.clear();
            m.seat_removed(&mut f);
            assert_eq!(f.calls(), [], "{current:?}");
            assert!(f.free(7), "{current:?}");
            // A hovering drag whose offer stopped being the seat's before the seat went.
            let (mut m, mut f) = hovering();
            f.current = current;
            m.seat_removed(&mut f);
            assert_eq!(f.calls(), [Send(7, HoverCancelled)], "{current:?}");
            assert!(f.free(7), "{current:?}");
            // A pending drop, likewise: its read is stopped and its window given up.
            let (mut m, mut f) = hovering();
            m.drop(&mut f);
            f.current = current;
            f.clear();
            m.seat_removed(&mut f);
            assert_eq!(f.calls(), [StopRead(2), Send(7, HoverCancelled)], "{current:?}");
            assert!(f.free(7), "{current:?}");
        }
    }

    /// Seats by number, each with its machine, over one [`Fake`] port.
    struct Seats {
        machines: AHashMap<u32, M>,
        port: Fake,
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
    #[test]
    fn a_replaced_seat_ends_its_drag_and_drop_before_the_new_one_is_installed() {
        let hover = hovering();
        let mut dropping = hovering();
        dropping.0.drop(&mut dropping.1);
        dropping.1.clear();
        let ended = [
            (hover, vec![Destroy(1), Send(7, HoverCancelled)]),
            (dropping, vec![StopRead(2), Destroy(1), Send(7, HoverCancelled)]),
        ];
        for ((m, f), calls) in ended {
            assert!(!f.free(7));
            let mut seats = Seats { machines: [(1, m)].into_iter().collect(), port: f };
            let new = M { next_read: 100, ..M::default() };
            replace_seat(
                &mut seats,
                |seats| &mut seats.machines,
                &1,
                Some(new),
                |seats, mut old| {
                    assert!(!seats.machines.contains_key(&1), "the new seat came first");
                    old.seat_removed(&mut seats.port);
                },
            );
            assert_eq!(seats.port.calls(), calls);
            assert!(seats.port.free(7));
            assert_eq!(seats.machines[&1].next_read, 100);
            // Removed: ended likewise, and nothing installed.
            let (m, f) = hovering();
            let mut seats = Seats { machines: [(1, m)].into_iter().collect(), port: f };
            replace_seat(
                &mut seats,
                |seats| &mut seats.machines,
                &1,
                None,
                |seats, mut old| old.seat_removed(&mut seats.port),
            );
            assert_eq!(seats.port.calls(), [Destroy(1), Send(7, HoverCancelled)]);
            assert!(seats.port.free(7));
            assert!(seats.machines.is_empty());
        }
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
    #[test]
    fn the_drop_takes_the_reader_maps_answer_on_the_hover_deadline() {
        // The hover read is a real one in the glue's `Readers`, never dispatched: within its
        // deadline the drop is taken, past it (its timeout pending) it is refused.
        for (timeout, taken) in [(read::READ_TIMEOUT, true), (Duration::from_millis(50), false)] {
            let event_loop = EventLoop::<()>::try_new().unwrap();
            let (pipe, _writer) = rustix::pipe::pipe().unwrap();
            let reader = read::watch(&event_loop.handle(), pipe, timeout, |_, _| {}).unwrap();
            let (mut m, mut f) = (M::default(), Fake::new());
            enter(&mut m, &mut f, 1, 7);
            f.readers.insert(1, reader);
            std::thread::sleep(Duration::from_millis(100));
            m.drop(&mut f);
            assert!(f.readers.is_empty());
            let mut calls = vec![StartRead(1, 1), Answer(1, true), StopRead(1)];
            calls.push(if taken { StartRead(1, 2) } else { Destroy(1) });
            assert_eq!(f.calls(), calls, "{timeout:?}");
        }
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
    #[test]
    fn a_hover_read_ending_before_copy_is_selected_is_taken() {
        // The read ends before the compositor's action event: the hover is sent.
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        f.current = Some((1, DndAction::empty()));
        m.read_done(&mut f, 1, some(&["/a"]));
        assert!(!f.free(7));
        // Copy is selected, then the drop is taken.
        f.current = Some((1, DndAction::Copy));
        m.drop(&mut f);
        m.read_done(&mut f, 2, some(&["/a"]));
        assert_eq!(
            f.calls(),
            [
                StartRead(1, 1),
                Answer(1, true),
                Send(7, Hovered(p("/a"))),
                StartRead(1, 2),
                Send(7, Dropped(p("/a"))),
                Finish(1),
                Destroy(1),
            ]
        );
    }
}
