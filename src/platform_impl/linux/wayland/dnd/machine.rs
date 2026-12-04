//! The drag-and-drop decisions, apart from the compositor: what each `wl_data_device` event asks of
//! the offer and which file events a window gets. [`Machine`] holds one seat's drag and drop;
//! [`Port`] carries out its requests. The Wayland glue in `dnd/mod.rs` implements `Port` over the data device,
//! and the tests below over a recording fake. The comparisons (a window by id and identity, an offer
//! by identity with its actions, the MIME type, the seat owning a window) are the functions
//! here, which the glue and the fake both call.
//!
//! The rules it keeps, each held by a test below:
//! - Only a version 3 offer over an open window of ours, not held by another seat, offering
//!   exactly `text/uri-list` is accepted, with copy as its only action. Versions 1 and 2 cannot
//!   negotiate an action, so a drop could not be kept from asking its source to move, and they are
//!   refused (no accept, no events).
//! - One seat at a time per window: while one seat's drag or drop holds a window, another seat's
//!   drag entering it is refused and gets no events, since the file events name only the window and
//!   two seats' events would interleave. The window is released when that drag ends or its drop is
//!   concluded.
//! - Enter reads the list and sends `HoveredFile` per path; a leave without a drop sends
//!   `HoveredFileCancelled` only when `HoveredFile` was sent. A hover read that fails or times out
//!   sends nothing and gives up its window, so another seat may take it before this drag leaves;
//!   the offer stays accepted and its drop reads the list itself. A hover read ending with the
//!   window gone or the offer no longer the seat's cancels the drag.
//! - Two things are decided at the drop, once, and kept with the pending drop, never read again:
//!   whether it is taken, and whether its offer will be finished. It is taken for an offer the
//!   seat still holds, the one that entered, a version 3 `text/uri-list` offer whose last answer
//!   from us named `text/uri-list` (an offer answered `accept(NULL)` is never taken, so never
//!   finished, even when its window is free again: `an_offer_answered_accept_null_is_never_taken`),
//!   whose source mask contains copy ([`drop_allowed`]; any selection, move or none, does not
//!   refuse it, and an explicit mask without copy refuses even a selected copy), over an open
//!   window of ours that no other seat holds (claimed again at the drop when the hover gave it
//!   up). Its hover read, whether done, failed or still running, does not decide it (held by
//!   `a_failed_hover_read_leaves_the_drop_to_its_own_read`). It reads the list again and sends
//!   `DroppedFile` per path; then the offer is finished only when the selection at the drop was
//!   copy ([`finish_allowed`]: finishing a move tells the source to delete its files, finishing
//!   none or ask is a protocol error; an action event after the drop changes nothing), and
//!   destroyed. When `HoveredFile` was not yet sent
//!   for the drag, the dropped paths are sent as hovered first, so `HoveredFile` always precedes
//!   `DroppedFile`. A `leave` after the drop (Hyprland sends one at once) does not touch it (held
//!   by `a_leave_right_after_a_drop_keeps_the_drop`).
//! - A refused, failed, timed-out or empty drop sends no `DroppedFile`, destroys the offer without
//!   finishing it, sends `HoveredFileCancelled` when `HoveredFile` was sent, and logs its reason
//!   with `warn!` (unchecked by the tests, which do not capture the log).
//! - After each read, the window and the offer are looked up again: a window closed or replaced
//!   meanwhile gets no events and its offer is destroyed, never finished; an offer the seat no
//!   longer holds gets no request at all (no answer, finish or destroy), and its hover or
//!   drop is cancelled.
//! - A taken drop's read lives until its own end (EOF, failure or its own deadline): a later
//!   enter or drop never ends it. The seat's offer table keeps each dropped offer, and each drop
//!   is delivered, finished or not by its own decision, and destroyed on its own offer (held by
//!   `a_second_enter_leaves_a_pending_drop_to_its_own_read`). Events never reorder: drops are
//!   delivered in the order they were made, a later one's ended read waiting for the earlier, and
//!   a new drag's `HoveredFile`s are held until no drop is pending.
//! - A read that completes after its drag has ended is ignored (reads are matched by [`ReadId`]).
//! - A seat removed or replaced ends its drag and drop first ([`replace_seat`]): its hover is
//!   cancelled, its windows given up, and its offers destroyed only while still current.
//!
//! Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last changed by
//! claude-opus-5-5 (medium effort, sp-worker), 2026-12-04.

use std::collections::hash_map::Entry;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};

use ahash::AHashMap;
use sctk::reexports::client::protocol::wl_data_device_manager::DndAction;
use tracing::warn;

use crate::platform_impl::wayland::window::WindowRequests;
use crate::platform_impl::wayland::WindowId;

/// The one MIME type taken.
pub const URI_LIST: &str = "text/uri-list";

/// Whether an offer's MIME types include `text/uri-list`, compared exactly (no case folding, no
/// parameters, no prefix).
pub fn offers_uri_list(mime_types: &[String]) -> bool {
    mime_types.iter().any(|mime| mime == URI_LIST)
}

/// An offer's actions as they are now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Actions {
    /// The actions its source offers (`wl_data_offer.source_actions`).
    pub source: DndAction,
    /// The action the compositor selected last (`wl_data_offer.action`).
    pub selected: DndAction,
}

impl Actions {
    /// Nothing offered and nothing selected.
    pub const NONE: Self = Self { source: DndAction::empty(), selected: DndAction::empty() };
}

/// Whether a drop of an offer of protocol `version`, with these actions as they are at the drop,
/// may be taken, as far as its actions decide: its source mask contains copy; or the mask is
/// unknown, because the offer's version is below 3 (which has no `source_actions`), and copy is
/// selected. An explicit mask without copy refuses whatever is selected. Any other selection, move
/// or none, does not refuse a source offering copy. Decided once, at the drop
/// ([`Machine::drop`]), with the offer still the seat's and our last answer naming
/// `text/uri-list`. Held by `a_drop_is_taken_when_the_source_offers_copy_whatever_is_selected`.
pub fn drop_allowed(version: u32, actions: Actions) -> bool {
    actions.source.contains(DndAction::Copy) || (version < 3 && actions.selected == DndAction::Copy)
}

/// Whether a taken drop's offer will be finished: the selection recorded at the drop is exactly
/// copy. Decided once, at the drop, and kept with the pending drop; an action event after the
/// drop never changes it (the protocol fixes the action at the drop). Finishing a move tells the
/// source to delete its files, and finishing none or ask is a protocol error, so any other
/// selection destroys the offer unfinished. Held by
/// `a_drop_is_taken_when_the_source_offers_copy_whatever_is_selected`.
pub fn finish_allowed(actions: Actions) -> bool {
    actions.selected == DndAction::Copy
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
    /// dispatched).
    fn stop_read(&mut self, read: ReadId) -> bool;
    /// `offer`'s actions as they are now, while the seat's offer table still holds it: as its drag
    /// offer, or as a dropped offer kept for its drop after a later drag entered. `None` once the
    /// table has ended it.
    fn offer_actions(&mut self, offer: &Self::Offer) -> Option<Actions>;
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
    /// The offer's protocol version.
    version: u32,
    /// The offer offers `text/uri-list`.
    uri_list: bool,
    /// `None` when the drag is not over a window of ours.
    window: Option<W>,
    /// Our last answer to the offer named `text/uri-list` (`accept(NULL)` was never sent after
    /// it). An offer answered `accept(NULL)` is never taken, so never finished, even when its
    /// window is free again at the drop.
    accepted: bool,
    /// The drag holds its window's claim. Given up when its hover read fails or is cancelled.
    claimed: bool,
    /// `HoveredFile` was sent.
    hovered: bool,
    /// The enter read, while it runs.
    read: Option<ReadId>,
    /// What the enter read found, held while an earlier drop's read is pending so that the
    /// drop's events come first.
    held: Option<Option<Vec<PathBuf>>>,
}

/// A taken drop whose list is being read. It holds its window's claim.
#[derive(Debug)]
struct Dropping<O, W> {
    read: ReadId,
    offer: O,
    window: W,
    hovered: bool,
    /// Decided at the drop ([`finish_allowed`] on the selection then), never read again.
    finish: bool,
    /// What its read found, once it ended: kept until every earlier drop has ended, so that drops
    /// are delivered in the order they were made.
    ended: Option<Option<Vec<PathBuf>>>,
}

/// One seat's drag and pending drops.
#[derive(Debug)]
pub struct Machine<O, W> {
    drag: Option<Drag<O, W>>,
    /// The taken drops whose lists are being read, oldest first. Each lives until its own read
    /// ends (its EOF or its own deadline); a later drop or enter never ends it.
    dropping: VecDeque<Dropping<O, W>>,
    next_read: ReadId,
}

impl<O, W> Default for Machine<O, W> {
    fn default() -> Self {
        Self { drag: None, dropping: VecDeque::new(), next_read: 0 }
    }
}

impl<O: Clone + PartialEq, W: Clone> Machine<O, W> {
    fn new_read(&mut self) -> ReadId {
        self.next_read += 1;
        self.next_read
    }

    /// A drag entered a surface. The seat's offer table has already ended the previous drag's
    /// offer, unless it was dropped: a drop whose read is pending goes on, and ends on its own.
    pub fn enter<P: Port<Offer = O, Window = W>>(
        &mut self,
        port: &mut P,
        entered: Option<Entered<O, W>>,
    ) {
        if let Some(drag) = self.drag.take() {
            end_drag(port, drag);
        }
        if let Some(entered) = entered {
            let window = entered.window.clone();
            let uri_list = offers_uri_list(&entered.mime_types);
            let wanted = entered.version >= 3 && uri_list;
            // Accepted over a window of ours that no other seat holds.
            let accepted = wanted && window.as_ref().is_some_and(|window| port.claim(window));
            let mut claimed = accepted;
            let mut read = None;
            if accepted {
                let id = self.new_read();
                read = port.start_read(&entered.offer, id).then_some(id);
                if read.is_none() {
                    // No hover: the window is given up for another seat, and the drop reads the
                    // list itself.
                    claimed = false;
                    if let Some(window) = &window {
                        port.release(window);
                    }
                }
            }
            port.answer(&entered.offer, accepted);
            self.drag = Some(Drag {
                offer: entered.offer,
                version: entered.version,
                uri_list,
                window,
                accepted,
                claimed,
                hovered: false,
                read,
                held: None,
            });
        }
        self.reclaim(port);
    }

    /// The drag left without a drop. The seat's offer table destroys the offer.
    pub fn leave<P: Port<Offer = O, Window = W>>(&mut self, port: &mut P) {
        if let Some(drag) = self.drag.take() {
            end_drag(port, drag);
        }
        self.reclaim(port);
    }

    /// Claims again the windows this seat still holds: a pending drop's, and its drag's while
    /// claimed. A seat's drop and its next drag may be over one window, and a release for one of
    /// them must not free the window while the other still holds it (held by
    /// `a_second_enter_leaves_a_pending_drop_to_its_own_read`). A claim by the seat that already
    /// holds the window changes nothing.
    fn reclaim<P: Port<Offer = O, Window = W>>(&self, port: &mut P) {
        for dropping in &self.dropping {
            port.claim(&dropping.window);
        }
        if let Some(Drag { window: Some(window), claimed: true, .. }) = &self.drag {
            port.claim(window);
        }
    }

    /// The drag moved within its surface: nothing changes.
    pub fn motion<P: Port<Offer = O, Window = W>>(&mut self, _port: &mut P) {}

    /// The drag was dropped. Two things are decided here, once, and kept with the pending drop,
    /// never read again: whether it is taken, and whether its offer will be finished
    /// ([`finish_allowed`] on the selection now). It is taken when the seat still holds its offer,
    /// a version 3 offer of `text/uri-list` whose last answer from us named `text/uri-list` (never
    /// one answered `accept(NULL)`), whose actions allow a copy ([`drop_allowed`]), over an open
    /// window of ours that no other seat holds. Whether its hover read succeeded, failed or is
    /// still running does not matter: the drop reads the list itself. A drop whose read is still
    /// pending goes on to its own end; this one's events come after it. A refused drop is logged
    /// with its reason and destroys the offer only while the seat still holds it.
    pub fn drop<P: Port<Offer = O, Window = W>>(&mut self, port: &mut P) {
        let Some(mut drag) = self.drag.take() else {
            warn!("Refused a drop: no drag offer entered a window of ours before it");
            return;
        };
        if let Some(read) = drag.read {
            port.stop_read(read);
        }
        let actions = port.offer_actions(&drag.offer);
        let live = actions.is_some();
        let refusal = match actions {
            None => Some("the offer is no longer the seat's drag offer"),
            Some(_) if drag.version < 3 => {
                Some("source actions unknown (protocol version below 3)")
            },
            Some(_) if !drag.uri_list => Some("the offer has no text/uri-list"),
            Some(_) if !drag.accepted => Some(
                "our last answer to the offer accepted no type (another seat held the window, \
                 or it closed)",
            ),
            Some(actions) if !drop_allowed(drag.version, actions) => {
                Some("the source does not offer copy")
            },
            Some(_) => match &drag.window {
                None => Some("not over an open window of ours"),
                Some(window) if !port.window_open(window) => Some("the window is closed"),
                Some(window) if !drag.claimed && !port.claim(window) => {
                    Some("another seat's drag or drop holds the window")
                },
                Some(_) => {
                    drag.claimed = true;
                    None
                },
            },
        };
        let window = drag.window.clone().filter(|_| refusal.is_none());
        let Some(window) = window else {
            warn!("Refused a drop: {}", refusal.unwrap_or("no window"));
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
        let finish = actions.is_some_and(finish_allowed);
        let started = port.start_read(&drag.offer, read);
        self.dropping.push_back(Dropping {
            read,
            offer: drag.offer,
            window,
            hovered: drag.hovered,
            finish,
            // A read that could not start has ended with nothing.
            ended: (!started).then_some(None),
        });
        self.deliver(port);
    }

    /// Concludes the pending drops whose reads have ended, oldest first, stopping at the first
    /// still being read, so drops are delivered in the order they were made; then, with no drop
    /// left pending, the drag's held hover. Each drop's offer is looked up again now: one the seat
    /// no longer holds gets no request and its paths are not taken.
    fn deliver<P: Port<Offer = O, Window = W>>(&mut self, port: &mut P) {
        while self.dropping.front().is_some_and(|dropping| dropping.ended.is_some()) {
            let mut dropping = self.dropping.pop_front().expect("checked above");
            let paths = dropping.ended.take().flatten();
            let alive = is_current(port, &dropping.offer);
            conclude(port, dropping, if alive { paths } else { None }, alive);
        }
        if self.dropping.is_empty() {
            if let Some(held) = self.drag.as_mut().and_then(|drag| drag.held.take()) {
                self.hovered(port, held);
            }
        }
        self.reclaim(port);
    }

    /// `read` ended with the paths of its list, or `None` when it failed, timed out or was too
    /// long. A read of an ended drag is ignored.
    pub fn read_done<P: Port<Offer = O, Window = W>>(
        &mut self,
        port: &mut P,
        read: ReadId,
        paths: Option<Vec<PathBuf>>,
    ) {
        let pending = self.dropping.iter_mut().find(|dropping| dropping.read == read);
        if let Some(dropping) = pending.filter(|dropping| dropping.ended.is_none()) {
            dropping.ended = Some(paths);
            self.deliver(port);
            return;
        }
        let Some(drag) = self.drag.as_mut().filter(|drag| drag.read == Some(read)) else { return };
        drag.read = None;
        if !self.dropping.is_empty() {
            drag.held = Some(paths);
            return;
        }
        self.hovered(port, paths);
        self.reclaim(port);
    }

    /// The drag's hover read ended with `paths`: `HoveredFile` per path while the seat holds the
    /// offer and the window is open. Otherwise the window is given up for another seat and no
    /// `HoveredFile` is sent (only this sends it, so nothing of this drag's can follow another
    /// seat's events on the window). A read that failed or timed out leaves the offer accepted,
    /// for the drop reads the list itself (held by
    /// `a_failed_hover_read_leaves_the_drop_to_its_own_read`); a window gone, or an offer the seat
    /// no longer holds, cancels the drag, and a stale offer gets no request.
    fn hovered<P: Port<Offer = O, Window = W>>(
        &mut self,
        port: &mut P,
        paths: Option<Vec<PathBuf>>,
    ) {
        let Some(drag) = self.drag.as_mut() else { return };
        let live = is_current(port, &drag.offer);
        let window = drag.window.clone().filter(|window| live && port.window_open(window));
        if let (Some(paths), Some(window)) = (&paths, &window) {
            drag.hovered = !paths.is_empty();
            for path in paths {
                port.send(window, FileEvent::Hovered(path.clone()));
            }
            return;
        }
        if live && window.is_none() {
            port.answer(&drag.offer, false);
            drag.accepted = false;
        }
        if drag.claimed {
            drag.claimed = false;
            if let Some(window) = &drag.window {
                port.release(window);
            }
        }
    }

    /// The seat is gone or replaced: its drag and its drop end, and their offers are destroyed
    /// while still the seat's current one ([`is_current`]); an offer no longer current gets no
    /// request, and is the offer table's to destroy. Held by `a_removed_seat_ends_its_drag_and_drop`
    /// and `a_removed_seat_sends_no_request_to_a_stale_offer`.
    pub fn seat_removed<P: Port<Offer = O, Window = W>>(&mut self, port: &mut P) {
        while let Some(dropping) = self.dropping.pop_front() {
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

/// Whether the seat's offer table still holds `offer` ([`Port::offer_actions`]). Every decision
/// after a read (hover and drop completion), at a drop and at the seat's removal asks this before
/// taking the read or sending the offer a request. It asks identity only, never the actions: a
/// hover read may end before the compositor selects one (held by
/// `a_hover_read_ending_before_copy_is_selected_is_taken`).
fn is_current<P: Port>(port: &mut P, offer: &P::Offer) -> bool {
    port.offer_actions(offer).is_some()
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
/// finished nor destroyed. A live offer whose paths are delivered is finished only when the drop
/// decided so ([`Dropping::finish`], from the selection at the drop; never read again here), and
/// is destroyed either way.
fn conclude<P: Port>(
    port: &mut P,
    dropping: Dropping<P::Offer, P::Window>,
    paths: Option<Vec<PathBuf>>,
    offer_alive: bool,
) {
    let window = dropping.window;
    port.release(&window);
    if !port.window_open(&window) {
        warn!("Refused a drop: the window closed before its file list was read");
        if offer_alive {
            port.destroy(&dropping.offer);
        }
        return;
    }
    let empty = paths.as_ref().is_some_and(Vec::is_empty);
    let paths = paths.filter(|paths| !paths.is_empty());
    let Some(paths) = paths else {
        if empty {
            warn!("Refused a drop: its file list names no local file");
        } else if offer_alive {
            warn!(
                "Refused a drop: its file list could not be read (failed, timed out or too long)"
            );
        } else {
            warn!("Refused a drop: the offer is no longer the seat's drag offer");
        }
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
        if dropping.finish {
            port.finish(&dropping.offer);
        }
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
        /// Dropped offers the offer table keeps past the next enter, with their selected actions.
        kept: Vec<(u32, DndAction)>,
        /// The actions the current offer's source offers: copy, move and ask, as Thunar's do,
        /// unless a test says otherwise.
        source: DndAction,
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
                kept: Vec::new(),
                source: DndAction::Copy | DndAction::Move | DndAction::Ask,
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
        fn offer_actions(&mut self, offer: &u32) -> Option<Actions> {
            let source = self.source;
            self.current
                .iter()
                .chain(&self.kept)
                .find(|(held, _)| held == offer)
                .map(|&(_, selected)| Actions { source, selected })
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

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-12-04.
    #[test]
    fn a_drop_is_taken_when_the_source_offers_copy_whatever_is_selected() {
        // The source offers copy (with move and ask, as Thunar's does) and the compositor selected
        // something else, or nothing: the drop is taken, its paths sent, and the offer destroyed
        // without a finish, which for a move would tell the source to delete its files.
        let unfinished = [
            DndAction::Move,
            DndAction::Ask,
            DndAction::empty(),
            DndAction::Copy | DndAction::Move,
        ];
        for selected in unfinished {
            let (mut m, mut f) = hovering();
            f.current = Some((1, selected));
            m.drop(&mut f);
            m.read_done(&mut f, 2, some(&["/b"]));
            assert_eq!(
                f.calls(),
                [StartRead(1, 2), Send(7, Dropped(p("/b"))), Destroy(1)],
                "{selected:?}"
            );
            assert!(f.free(7), "{selected:?}");
        }
        // Copy selected: finished, then destroyed. A source offering copy alone likewise.
        for source in [DndAction::Copy | DndAction::Move | DndAction::Ask, DndAction::Copy] {
            let (mut m, mut f) = hovering();
            f.source = source;
            f.current = Some((1, DndAction::Copy));
            m.drop(&mut f);
            m.read_done(&mut f, 2, some(&["/b"]));
            assert_eq!(
                f.calls(),
                [StartRead(1, 2), Send(7, Dropped(p("/b"))), Finish(1), Destroy(1)],
                "{source:?}"
            );
        }
        // Defensive, not a valid negotiation: a compositor that changes the selection after the
        // drop (the protocol fixes it at the drop) changes nothing; the finish is decided by the
        // selection at the drop, so a move at the drop is never finished on a later copy.
        for (at_drop, at_end, finished) in
            [(DndAction::Move, DndAction::Copy, false), (DndAction::Copy, DndAction::Move, true)]
        {
            let (mut m, mut f) = hovering();
            f.current = Some((1, at_drop));
            m.drop(&mut f);
            f.current = Some((1, at_end));
            m.read_done(&mut f, 2, some(&["/b"]));
            assert_eq!(f.calls().contains(&Finish(1)), finished, "{at_drop:?} then {at_end:?}");
            assert_eq!(f.calls().last(), Some(&Destroy(1)), "{at_drop:?} then {at_end:?}");
        }
        // A version 3 source whose mask has no copy (move only, move and ask, or none sent):
        // refused whatever is selected, copy included, and the offer, still the seat's,
        // destroyed. Its mask is explicit (a version 3 offer), so a selected copy does not stand
        // for it.
        for source in [DndAction::Move, DndAction::Move | DndAction::Ask, DndAction::empty()] {
            for selected in [DndAction::Copy, DndAction::Move, DndAction::Ask, DndAction::empty()] {
                let (mut m, mut f) = hovering();
                f.source = source;
                f.current = Some((1, selected));
                m.drop(&mut f);
                m.read_done(&mut f, 2, some(&["/b"]));
                let case = format!("{source:?} {selected:?}");
                assert_eq!(f.calls(), [Destroy(1), Send(7, HoverCancelled)], "{case}");
                assert!(f.free(7), "{case}");
            }
        }
        // Another offer, or none: refused, and the stale offer gets no request.
        for current in [Some((2, DndAction::Copy)), None] {
            let (mut m, mut f) = hovering();
            f.current = current;
            m.drop(&mut f);
            assert_eq!(f.calls(), [Send(7, HoverCancelled)], "{current:?}");
            assert!(f.free(7), "{current:?}");
        }
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-12-04.
    #[test]
    fn a_leave_right_after_a_drop_keeps_the_drop() {
        // Hyprland sends `leave` at once after `drop`, before the drop's list is read; the
        // leave ends nothing and the drop is delivered, finished or not by its selected action.
        for (selected, finished) in [(DndAction::Copy, true), (DndAction::Move, false)] {
            let (mut m, mut f) = hovering();
            f.current = Some((1, selected));
            m.drop(&mut f);
            m.leave(&mut f);
            assert!(!f.free(7), "{selected:?}: the leave gave up the dropped window");
            m.read_done(&mut f, 2, some(&["/b"]));
            let mut calls = vec![StartRead(1, 2), Send(7, Dropped(p("/b")))];
            if finished {
                calls.push(Finish(1));
            }
            calls.push(Destroy(1));
            assert_eq!(f.calls(), calls, "{selected:?}");
        }
        // A drop not yet hovered: the leave sends no cancel, and the drop sends hovered first.
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        f.current = Some((1, DndAction::empty()));
        m.drop(&mut f);
        m.leave(&mut f);
        m.read_done(&mut f, 2, some(&["/a"]));
        assert_eq!(
            f.calls(),
            [
                StartRead(1, 1),
                Answer(1, true),
                StopRead(1),
                StartRead(1, 2),
                Send(7, Hovered(p("/a"))),
                Send(7, Dropped(p("/a"))),
                Destroy(1),
            ]
        );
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

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-12-04.
    #[test]
    fn an_offer_answered_accept_null_is_never_taken() {
        // Seat B enters window 7 while seat A holds it: B's offer is answered `accept(NULL)`.
        // A then leaves, so the window is free when the compositor delivers B's drop anyway,
        // with copy selected: the drop is refused, its offer destroyed and never finished, and
        // the window is not claimed.
        let (mut a, mut fa) = hovering();
        let (mut b, mut fb) = (M::default(), fa.other_seat());
        enter(&mut b, &mut fb, 2, 7);
        a.leave(&mut fa);
        assert!(fa.free(7));
        fa.clear();
        b.drop(&mut fb);
        b.read_done(&mut fb, 1, some(&["/b"]));
        assert_eq!(fb.calls(), [Destroy(2)]);
        assert!(fb.free(7));
        // An offer answered `accept(NULL)` after its hover read ended on a closed window: refused
        // likewise.
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        f.close(7);
        m.read_done(&mut f, 1, some(&["/a"]));
        f.clear();
        m.drop(&mut f);
        assert_eq!(f.calls(), [Destroy(1)]);
        // The actions' own rule: an explicit mask without copy refuses a selected copy; the
        // unknown mask of a version below 3 does not.
        let actions = |source, selected| Actions { source, selected };
        assert!(!drop_allowed(3, actions(DndAction::Move, DndAction::Copy)));
        assert!(!drop_allowed(3, actions(DndAction::empty(), DndAction::Copy)));
        assert!(drop_allowed(2, actions(DndAction::empty(), DndAction::Copy)));
        assert!(!drop_allowed(2, actions(DndAction::empty(), DndAction::Move)));
        assert!(drop_allowed(3, actions(DndAction::Copy | DndAction::Move, DndAction::Move)));
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last
    // changed by claude-opus-5-5 (medium effort, sp-worker), 2026-12-04.
    #[test]
    fn a_failed_hover_read_leaves_the_drop_to_its_own_read() {
        // The hover read failed or timed out (both end in `None`): no hover, the offer stays
        // accepted, the window is free for another seat, and the drop reads the list itself.
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        m.read_done(&mut f, 1, None);
        assert!(f.free(7));
        m.drop(&mut f);
        assert!(!f.free(7), "the drop claims its window again");
        m.read_done(&mut f, 2, some(&["/a"]));
        assert_eq!(
            f.calls(),
            [
                StartRead(1, 1),
                Answer(1, true),
                StartRead(1, 2),
                Send(7, Hovered(p("/a"))),
                Send(7, Dropped(p("/a"))),
                Finish(1),
                Destroy(1),
            ]
        );
        assert!(f.free(7));
        // Another seat took the window after the failed hover: the drop is refused, its window
        // left to the other seat.
        let (mut m, mut f) = (M::default(), Fake::new());
        enter(&mut m, &mut f, 1, 7);
        m.read_done(&mut f, 1, None);
        let (mut n, mut g) = (M::default(), f.other_seat());
        enter(&mut n, &mut g, 2, 7);
        f.clear();
        m.drop(&mut f);
        assert_eq!(f.calls(), [Destroy(1)]);
        assert!(!f.free(7));
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last
    // changed by claude-opus-5-5 (medium effort, sp-worker), 2026-12-04.
    #[test]
    fn a_hover_read_that_cannot_start_leaves_the_drop_to_its_own_read() {
        let (mut m, mut f) = (M::default(), Fake::new());
        f.no_reads = true;
        enter(&mut m, &mut f, 1, 7);
        // Accepted without a hover; its window is free for another seat at once.
        assert!(f.free(7));
        f.no_reads = false;
        m.drop(&mut f);
        m.read_done(&mut f, 2, some(&["/a"]));
        assert_eq!(
            f.calls(),
            [
                StartRead(1, 1),
                Answer(1, true),
                StartRead(1, 2),
                Send(7, Hovered(p("/a"))),
                Send(7, Dropped(p("/a"))),
                Finish(1),
                Destroy(1),
            ]
        );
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

    /// As `enter`, after a drop: the offer table keeps the dropped offer past the enter.
    fn enter_after_drop(m: &mut M, f: &mut Fake, offer: u32, window: u64) {
        f.kept.extend(f.current);
        enter(m, f, offer, window);
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last
    // changed by claude-opus-5-5 (medium effort, sp-worker), 2026-12-04.
    #[test]
    fn a_second_enter_leaves_a_pending_drop_to_its_own_read() {
        // A drag enters the same window while the drop's list is still read, and its hover read
        // ends first: the drop is delivered, finished and destroyed on its own offer when its read
        // ends, and the new drag's hover comes after it.
        let (mut m, mut f) = hovering();
        m.drop(&mut f);
        enter_after_drop(&mut m, &mut f, 2, 7);
        m.read_done(&mut f, 3, some(&["/b"]));
        m.read_done(&mut f, 2, some(&["/a"]));
        assert_eq!(
            f.calls(),
            [
                StartRead(1, 2),
                StartRead(2, 3),
                Answer(2, true),
                Send(7, Dropped(p("/a"))),
                Finish(1),
                Destroy(1),
                Send(7, Hovered(p("/b"))),
            ]
        );
        // The drop's release left the window to the new drag, which still holds it.
        assert!(!f.free(7));
        m.leave(&mut f);
        assert!(f.free(7));

        // Over another window, with the new hover read ending after the drop's.
        let (mut m, mut f) = hovering();
        m.drop(&mut f);
        enter_after_drop(&mut m, &mut f, 2, 8);
        m.read_done(&mut f, 2, some(&["/a"]));
        m.read_done(&mut f, 3, some(&["/b"]));
        assert_eq!(
            f.calls(),
            [
                StartRead(1, 2),
                StartRead(2, 3),
                Answer(2, true),
                Send(7, Dropped(p("/a"))),
                Finish(1),
                Destroy(1),
                Send(8, Hovered(p("/b"))),
            ]
        );
        assert!(f.free(7) && !f.free(8));

        // The new drag leaves while the drop is read: the window stays the drop's until it ends.
        let (mut m, mut f) = hovering();
        m.drop(&mut f);
        enter_after_drop(&mut m, &mut f, 2, 7);
        m.leave(&mut f);
        assert!(!f.free(7), "the new drag's leave gave up the pending drop's window");
        m.read_done(&mut f, 2, some(&["/a"]));
        assert!(f.free(7));

        // The new drag is dropped before the first drop's list has reached its end: the first
        // read goes on to its own end, and both drops are delivered, in the order they were
        // made, each on its own offer and finished or not by the selection at its own drop (move
        // for the first, copy for the second), whichever read ends first.
        for second_ends_first in [true, false] {
            let (mut m, mut f) = hovering();
            f.current = Some((1, DndAction::Move));
            m.drop(&mut f);
            enter_after_drop(&mut m, &mut f, 2, 7);
            m.read_done(&mut f, 3, some(&["/b"]));
            m.drop(&mut f);
            assert!(!f.calls().contains(&Destroy(1)), "the first drop was ended early");
            if second_ends_first {
                m.read_done(&mut f, 4, some(&["/b"]));
                m.read_done(&mut f, 2, some(&["/a"]));
            } else {
                m.read_done(&mut f, 2, some(&["/a"]));
                m.read_done(&mut f, 4, some(&["/b"]));
            }
            assert_eq!(
                f.calls(),
                [
                    StartRead(1, 2),
                    StartRead(2, 3),
                    Answer(2, true),
                    StartRead(2, 4),
                    Send(7, Dropped(p("/a"))),
                    Destroy(1),
                    Send(7, Hovered(p("/b"))),
                    Send(7, Dropped(p("/b"))),
                    Finish(2),
                    Destroy(2),
                ],
                "{second_ends_first}"
            );
            assert!(f.free(7), "{second_ends_first}");
        }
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

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last
    // changed by claude-opus-5-5 (medium effort, sp-worker), 2026-12-04.
    #[test]
    fn a_drop_while_the_hover_read_is_pending_reads_the_list_itself() {
        // The hover read is still pending when the drop comes, within its deadline or past it
        // (its timeout not yet dispatched): it is stopped and the drop is taken with its own read;
        // the hover read ending late is ignored.
        for expired in [false, true] {
            let (mut m, mut f) = (M::default(), Fake::new());
            enter(&mut m, &mut f, 1, 7);
            f.expired = expired;
            m.drop(&mut f);
            m.read_done(&mut f, 1, some(&["/old"]));
            m.read_done(&mut f, 2, some(&["/a"]));
            assert_eq!(
                f.calls(),
                [
                    StartRead(1, 1),
                    Answer(1, true),
                    StopRead(1),
                    StartRead(1, 2),
                    Send(7, Hovered(p("/a"))),
                    Send(7, Dropped(p("/a"))),
                    Finish(1),
                    Destroy(1),
                ],
                "{expired}"
            );
            assert!(f.free(7));
        }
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

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last
    // changed by claude-opus-5-5 (medium effort, sp-worker), 2026-12-04.
    #[test]
    fn the_drop_stops_the_real_hover_reader_either_side_of_its_deadline() {
        // The hover read is a real one in the glue's `Readers`, never dispatched: within its
        // deadline or past it (its timeout pending), the drop stops it and takes the drop with
        // its own read.
        for timeout in [read::READ_TIMEOUT, Duration::from_millis(50)] {
            let event_loop = EventLoop::<()>::try_new().unwrap();
            let (pipe, _writer) = rustix::pipe::pipe().unwrap();
            let reader = read::watch(&event_loop.handle(), pipe, timeout, |_, _| {}).unwrap();
            let (mut m, mut f) = (M::default(), Fake::new());
            enter(&mut m, &mut f, 1, 7);
            f.readers.insert(1, reader);
            std::thread::sleep(Duration::from_millis(100));
            m.drop(&mut f);
            assert!(f.readers.is_empty());
            let calls = [StartRead(1, 1), Answer(1, true), StopRead(1), StartRead(1, 2)];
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
