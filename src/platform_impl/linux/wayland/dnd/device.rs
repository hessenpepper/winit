//! A seat's `wl_data_device` and the offers it announces, kept so that nothing of an offer outlives
//! it.
//!
//! The offer's user data, [`OfferData`], holds only what the offer told us (its MIME types and
//! actions), never a proxy: a `WlDataOffer` owns its user data, so user data holding the offer's own
//! proxy would be a cycle that `destroy` does not break. The proxies themselves are held only by
//! [`Offers`], one per seat, which gives each up when its offer ends:
//! - an announced offer when the next `enter` or `selection` names it or another (the protocol
//!   names the new offer right after announcing it);
//! - a selection offer at once (the clipboard is not read through this device);
//! - the drag's offer at the next `enter` or at `leave`, unless it was dropped; a dropped offer
//!   when its drop is concluded ([`Offers::concluded`], called by the glue's `destroy`), even after
//!   later drags have entered and been dropped (held by `a_dropped_offer_outlives_the_next_enter`);
//! - every offer when the seat's `SeatDrop` is dropped, at its removal or replacement
//!   ([`Offers::clear`]);
//! - an offer announced by a device that is not the seat's current one, at once ([`untracked`]):
//!   the seat has no `SeatDrop` (an event queued before its removal), or its `SeatDrop` holds
//!   another device (an event queued before the seat's replacement).
//!
//! [`route`] decides which: an event goes to the seat's offers only from the device its `SeatDrop`
//! holds, compared by proxy. Each offer given up is destroyed ([`track`]). Held by
//! `many_cycles_leave_nothing_behind` (the table), `ended_offers_free_their_data` (real proxies
//! over a fake compositor), `a_dropped_or_removed_seats_offers_free_their_data` and
//! `a_replaced_devices_queued_events_reach_nothing`, the last three through [`route`].
//!
//! Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last changed by
//! claude-opus-5-5 (medium effort, sp-worker), 2026-12-04.

use std::sync::Mutex;

use sctk::reexports::client::backend::ObjectId;
use sctk::reexports::client::protocol::wl_data_device::{self, WlDataDevice};
use sctk::reexports::client::protocol::wl_data_device_manager::DndAction;
use sctk::reexports::client::protocol::wl_data_offer::{self, WlDataOffer};
use sctk::reexports::client::{Proxy, WEnum};

use super::machine::Actions;
use super::SeatDrops;

/// The data device's user data: its seat, by id.
#[derive(Debug)]
pub struct DeviceData {
    pub seat: ObjectId,
}

/// A seat's data device, released when dropped.
#[derive(Debug)]
pub struct Device(pub WlDataDevice);

impl Drop for Device {
    fn drop(&mut self) {
        if self.0.version() >= 2 {
            self.0.release();
        }
    }
}

/// What an offer told us. Holds no proxy (see the module comment).
#[derive(Debug, Default)]
pub struct OfferData {
    inner: Mutex<OfferInfo>,
}

#[derive(Debug)]
struct OfferInfo {
    mime_types: Vec<String>,
    source_actions: DndAction,
    selected_action: DndAction,
}

impl Default for OfferInfo {
    fn default() -> Self {
        Self {
            mime_types: Vec::new(),
            source_actions: DndAction::empty(),
            selected_action: DndAction::empty(),
        }
    }
}

impl OfferData {
    /// Records one `wl_data_offer` event.
    pub fn record(&self, event: wl_data_offer::Event) {
        let mut inner = self.inner.lock().unwrap_or_else(|poison| poison.into_inner());
        match event {
            wl_data_offer::Event::Offer { mime_type } => inner.mime_types.push(mime_type),
            // A mask with bits this protocol version does not know keeps the bits it does know.
            wl_data_offer::Event::SourceActions { source_actions } => {
                inner.source_actions = match source_actions {
                    WEnum::Value(actions) => actions,
                    WEnum::Unknown(raw) => DndAction::from_bits_truncate(raw),
                }
            },
            // A selection that is not a known value is no selection: it never leaves an earlier
            // copy standing, so the offer is not finished on it (held by
            // `an_unknown_action_clears_an_earlier_copy`).
            wl_data_offer::Event::Action { dnd_action } => {
                inner.selected_action = match dnd_action {
                    WEnum::Value(action) => action,
                    WEnum::Unknown(_) => DndAction::empty(),
                }
            },
            _ => {},
        }
    }

    pub fn mime_types(&self) -> Vec<String> {
        self.inner.lock().unwrap_or_else(|poison| poison.into_inner()).mime_types.clone()
    }

    /// The actions the source offers, as it announced them last, and the action the compositor
    /// selected last.
    pub fn actions(&self) -> Actions {
        let inner = self.inner.lock().unwrap_or_else(|poison| poison.into_inner());
        Actions { source: inner.source_actions, selected: inner.selected_action }
    }
}

/// The seat's drag offer.
#[derive(Debug)]
pub struct Dragged<O> {
    pub offer: O,
    /// The serial of the `enter` that named it.
    pub serial: u32,
    dropped: bool,
}

/// One seat's offers, matched by the offer itself (a proxy compares by its id).
#[derive(Debug)]
pub struct Offers<O> {
    /// Announced, not yet named by `enter` or `selection`.
    announced: Vec<O>,
    drag: Option<Dragged<O>>,
    /// Earlier drags' dropped offers, each kept past the next `enter` until its drop is concluded,
    /// so that a later drag or drop does not end a drop whose list is still being read. The drop
    /// code concludes every drop it takes and destroys every one it refuses, so each kept offer
    /// leaves; they all end with the seat.
    kept: Vec<O>,
}

impl<O> Default for Offers<O> {
    fn default() -> Self {
        Self { announced: Vec::new(), drag: None, kept: Vec::new() }
    }
}

impl<O: PartialEq> Offers<O> {
    pub fn announced(&mut self, offer: O) {
        self.announced.push(offer);
    }

    /// A drag entered, with `offer`: every other offer ends, except the last drag's offer when it
    /// was dropped, which is kept until its drop is concluded.
    pub fn enter(&mut self, offer: Option<O>, serial: u32) -> Vec<O> {
        let mut ended = self.unnamed(offer.as_ref());
        match self.drag.take() {
            Some(drag) if drag.dropped => self.kept.push(drag.offer),
            drag => ended.extend(drag.map(|drag| drag.offer)),
        }
        self.drag = offer.map(|offer| Dragged { offer, serial, dropped: false });
        ended
    }

    /// Whether `offer` is still the seat's: its drag offer, or a dropped offer kept for its drop.
    pub fn holds(&self, offer: &O) -> bool {
        self.drag.as_ref().is_some_and(|drag| drag.offer == *offer) || self.kept.contains(offer)
    }

    /// The drag left: its offer ends unless it was dropped, when it ends at [`Self::concluded`].
    pub fn leave(&mut self) -> Vec<O> {
        match self.drag.take() {
            Some(drag) if drag.dropped => {
                self.drag = Some(drag);
                Vec::new()
            },
            drag => drag.map(|drag| drag.offer).into_iter().collect(),
        }
    }

    pub fn dropped(&mut self) {
        if let Some(drag) = &mut self.drag {
            drag.dropped = true;
        }
    }

    /// The selection changed to `offer`: it ends at once, with every other announced offer.
    pub fn selection(&mut self, offer: Option<O>) -> Vec<O> {
        let mut ended = self.unnamed(offer.as_ref());
        ended.extend(offer);
        ended
    }

    /// `offer` was destroyed by the drop code: no longer the seat's drag offer or kept drop.
    pub fn concluded(&mut self, offer: &O) -> Option<O> {
        if self.drag.as_ref().is_some_and(|drag| drag.offer == *offer) {
            return self.drag.take().map(|drag| drag.offer);
        }
        let at = self.kept.iter().position(|kept| kept == offer)?;
        Some(self.kept.remove(at))
    }

    /// The seat is gone: every offer ends.
    pub fn clear(&mut self) -> Vec<O> {
        let mut ended = std::mem::take(&mut self.announced);
        ended.extend(self.drag.take().map(|drag| drag.offer));
        ended.append(&mut self.kept);
        ended
    }

    pub fn drag(&self) -> Option<&Dragged<O>> {
        self.drag.as_ref()
    }

    /// Takes the announced offers, all but `named`, which is dropped from the list.
    fn unnamed(&mut self, named: Option<&O>) -> Vec<O> {
        let mut ended = std::mem::take(&mut self.announced);
        ended.retain(|offer| Some(offer) != named);
        ended
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.announced.is_empty() && self.drag.is_none() && self.kept.is_empty()
    }
}

/// Destroys the offers that ended.
pub fn destroy_all(ended: Vec<WlDataOffer>) {
    for offer in ended {
        offer.destroy();
    }
}

/// One `wl_data_device` event of a seat whose offers are no longer kept: an offer it announces is
/// destroyed at once, since nothing else would.
pub fn untracked(event: &wl_data_device::Event) {
    if let wl_data_device::Event::DataOffer { id } = event {
        id.destroy();
    }
}

/// Routes one event of `device`, a data device of `seat`. When `device` is the one the seat's
/// `SeatDrop` holds (compared by proxy, so a replaced device under the same seat is another), its
/// offers are kept up to date ([`track`]) and `true` asks the machine to decide. Otherwise the
/// event reaches nothing of the seat's, an offer it announces is destroyed ([`untracked`]), and
/// `false` is returned. Held by `a_replaced_devices_queued_events_reach_nothing` and
/// `a_dropped_or_removed_seats_offers_free_their_data`.
///
/// Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
pub fn route(
    drops: &mut SeatDrops,
    seat: &ObjectId,
    device: &WlDataDevice,
    event: &wl_data_device::Event,
) -> bool {
    match drops.get_mut(seat) {
        Some(seat_drop) if seat_drop.device.0 == *device => {
            track(&mut seat_drop.offers, event);
            true
        },
        _ => {
            untracked(event);
            false
        },
    }
}

/// Keeps `offers` up to date with one `wl_data_device` event, destroying the offers it ends.
pub fn track(offers: &mut Offers<WlDataOffer>, event: &wl_data_device::Event) {
    let ended = match event {
        wl_data_device::Event::DataOffer { id } => {
            offers.announced(id.clone());
            Vec::new()
        },
        wl_data_device::Event::Enter { serial, id, .. } => offers.enter(id.clone(), *serial),
        wl_data_device::Event::Leave => offers.leave(),
        wl_data_device::Event::Drop => {
            offers.dropped();
            Vec::new()
        },
        wl_data_device::Event::Selection { id } => offers.selection(id.clone()),
        _ => Vec::new(),
    };
    destroy_all(ended);
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::Write;
    use std::os::unix::net::UnixStream;
    use std::sync::{Arc, Weak};

    use sctk::reexports::client::backend::ObjectData;
    use sctk::reexports::client::protocol::wl_compositor::WlCompositor;
    use sctk::reexports::client::protocol::wl_data_device_manager::WlDataDeviceManager;
    use sctk::reexports::client::protocol::wl_registry::{self, WlRegistry};
    use sctk::reexports::client::protocol::wl_seat::{self, WlSeat};
    use sctk::reexports::client::protocol::wl_surface::{self, WlSurface};
    use sctk::reexports::client::{
        delegate_noop, event_created_child, Connection, Dispatch, QueueHandle,
    };

    /// An offer that counts itself, so a test sees each one end exactly once.
    #[derive(Debug, PartialEq)]
    struct Fake(u32);

    #[test]
    fn many_cycles_leave_nothing_behind() {
        let mut offers = Offers::default();
        let mut next = 0;
        let mut ended = Vec::new();
        let mut new = |offers: &mut Offers<Fake>| {
            next += 1;
            offers.announced(Fake(next));
            next
        };
        for _ in 0..100 {
            // Enter and leave.
            let id = new(&mut offers);
            ended.extend(offers.enter(Some(Fake(id)), 1));
            assert_eq!(offers.drag().map(|drag| drag.offer.0), Some(id));
            ended.extend(offers.leave());
            assert!(offers.is_empty());
            // A clipboard selection, and one cleared.
            let id = new(&mut offers);
            ended.extend(offers.selection(Some(Fake(id))));
            ended.extend(offers.selection(None));
            assert!(offers.is_empty());
            // A drop, left, then concluded by the drop code.
            let id = new(&mut offers);
            ended.extend(offers.enter(Some(Fake(id)), 2));
            offers.dropped();
            ended.extend(offers.leave());
            assert_eq!(offers.drag().map(|drag| drag.offer.0), Some(id));
            ended.extend(offers.concluded(&Fake(id)));
            assert!(offers.is_empty());
            // A drop whose leave comes after the drop code concluded it.
            let id = new(&mut offers);
            ended.extend(offers.enter(Some(Fake(id)), 3));
            offers.dropped();
            ended.extend(offers.concluded(&Fake(id)));
            ended.extend(offers.leave());
            assert!(offers.is_empty());
            // A drag replaced by another enter, an announced offer never named, then the seat goes.
            let first = new(&mut offers);
            ended.extend(offers.enter(Some(Fake(first)), 4));
            new(&mut offers);
            let second = new(&mut offers);
            ended.extend(offers.enter(Some(Fake(second)), 5));
            new(&mut offers);
            ended.extend(offers.clear());
            assert!(offers.is_empty());
        }
        // Every offer ended exactly once.
        let mut ids: Vec<u32> = ended.iter().map(|offer| offer.0).collect();
        ids.sort_unstable();
        assert_eq!(ids, (1..=next).collect::<Vec<_>>());
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-12-04.
    #[test]
    fn an_offer_records_its_source_and_selected_actions_apart() {
        let data = OfferData::default();
        assert_eq!(data.actions(), Actions::NONE);
        let source = DndAction::Copy | DndAction::Move | DndAction::Ask;
        data.record(wl_data_offer::Event::SourceActions { source_actions: WEnum::Value(source) });
        data.record(wl_data_offer::Event::Action { dnd_action: WEnum::Value(DndAction::Move) });
        assert_eq!(data.actions(), Actions { source, selected: DndAction::Move });
        // A later selection replaces the selected action only.
        data.record(wl_data_offer::Event::Action { dnd_action: WEnum::Value(DndAction::Copy) });
        assert_eq!(data.actions(), Actions { source, selected: DndAction::Copy });
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-12-04.
    #[test]
    fn an_unknown_action_clears_an_earlier_copy() {
        let data = OfferData::default();
        let source = DndAction::Copy | DndAction::Move;
        data.record(wl_data_offer::Event::SourceActions { source_actions: WEnum::Value(source) });
        data.record(wl_data_offer::Event::Action { dnd_action: WEnum::Value(DndAction::Copy) });
        assert!(super::super::machine::finish_allowed(data.actions()));
        // An action this version does not know: no selection, so no finish.
        data.record(wl_data_offer::Event::Action { dnd_action: WEnum::Unknown(8) });
        assert_eq!(data.actions(), Actions { source, selected: DndAction::empty() });
        assert!(!super::super::machine::finish_allowed(data.actions()));
        // A source mask with an unknown bit keeps the bits it knows.
        data.record(wl_data_offer::Event::SourceActions { source_actions: WEnum::Unknown(1 | 8) });
        assert_eq!(data.actions().source, DndAction::Copy);
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-12-04.
    #[test]
    fn a_dropped_offer_outlives_the_next_enter() {
        let mut offers = Offers::default();
        offers.announced(Fake(1));
        assert!(offers.enter(Some(Fake(1)), 1).is_empty());
        offers.dropped();
        assert!(offers.leave().is_empty());
        // The next drag enters while the drop is read: the dropped offer is kept.
        offers.announced(Fake(2));
        assert!(offers.enter(Some(Fake(2)), 2).is_empty());
        assert!(offers.holds(&Fake(1)) && offers.holds(&Fake(2)));
        assert!(!offers.holds(&Fake(3)));
        // Concluding the drop ends it and keeps the new drag.
        assert_eq!(offers.concluded(&Fake(1)), Some(Fake(1)));
        assert!(!offers.holds(&Fake(1)));
        assert_eq!(offers.drag().map(|drag| drag.serial), Some(2));
        // A drag that was not dropped still ends at the next enter.
        offers.announced(Fake(3));
        assert_eq!(offers.enter(Some(Fake(3)), 3), [Fake(2)]);
        // Two drops kept at once (a second drop while the first is read): each is kept until its
        // own drop is concluded, in any order, and the rest end with the seat.
        offers.dropped();
        offers.announced(Fake(4));
        assert!(offers.enter(Some(Fake(4)), 4).is_empty());
        offers.dropped();
        offers.announced(Fake(5));
        assert!(offers.enter(Some(Fake(5)), 5).is_empty());
        assert!(offers.holds(&Fake(3)) && offers.holds(&Fake(4)) && offers.holds(&Fake(5)));
        assert_eq!(offers.concluded(&Fake(4)), Some(Fake(4)));
        assert!(offers.holds(&Fake(3)) && !offers.holds(&Fake(4)));
        assert_eq!(offers.clear(), [Fake(5), Fake(3)]);
        assert!(offers.is_empty());
    }

    #[test]
    fn concluding_another_offer_keeps_the_drag() {
        let mut offers = Offers::default();
        offers.announced(Fake(1));
        assert!(offers.enter(Some(Fake(1)), 1).is_empty());
        offers.dropped();
        assert_eq!(offers.concluded(&Fake(2)), None);
        assert_eq!(offers.drag().map(|drag| drag.serial), Some(1));
    }

    /// A client over one end of a socket, with a fake compositor writing on the other. Its seats'
    /// `SeatDrop`s get the device's events through [`route`], as the glue's do.
    #[derive(Default)]
    struct Probe {
        drops: SeatDrops,
        /// Each announced offer's user data, held weakly.
        data: Vec<Weak<dyn ObjectData>>,
        leaves: usize,
        /// The events [`route`] passed on for the machine to decide, by device.
        decided: Vec<(ObjectId, u16)>,
    }

    impl Probe {
        fn offers(&mut self, seat: &WlSeat) -> &mut Offers<WlDataOffer> {
            &mut self.drops.get_mut(&seat.id()).unwrap().offers
        }

        /// Installs `device` as the seat's, dropping the `SeatDrop` it replaces.
        fn install(&mut self, seat: &WlSeat, device: Option<Device>) {
            let new = device.map(|device| super::super::SeatDrop {
                device,
                offers: Offers::default(),
                machine: Default::default(),
                readers: Default::default(),
            });
            super::super::machine::replace_seat(
                self,
                |probe| &mut probe.drops,
                &seat.id(),
                new,
                |_, old| drop(old),
            );
        }
    }

    impl Dispatch<WlDataDevice, DeviceData> for Probe {
        event_created_child!(Probe, WlDataDevice, [
            wl_data_device::EVT_DATA_OFFER_OPCODE => (WlDataOffer, OfferData::default())
        ]);

        fn event(
            state: &mut Self,
            device: &WlDataDevice,
            event: wl_data_device::Event,
            data: &DeviceData,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let wl_data_device::Event::DataOffer { id } = &event {
                state.data.push(Arc::downgrade(id.object_data().unwrap()));
            }
            if let wl_data_device::Event::Leave = &event {
                state.leaves += 1;
            }
            if route(&mut state.drops, &data.seat, device, &event) {
                state.decided.push((device.id(), event.opcode()));
            }
        }
    }

    impl Dispatch<WlDataOffer, OfferData> for Probe {
        fn event(
            _: &mut Self,
            _: &WlDataOffer,
            event: wl_data_offer::Event,
            data: &OfferData,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            data.record(event);
        }
    }

    impl Dispatch<WlRegistry, ()> for Probe {
        fn event(
            _: &mut Self,
            _: &WlRegistry,
            _: wl_registry::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlSeat, ()> for Probe {
        fn event(
            _: &mut Self,
            _: &WlSeat,
            _: wl_seat::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlSurface, ()> for Probe {
        fn event(
            _: &mut Self,
            _: &WlSurface,
            _: wl_surface::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    delegate_noop!(Probe: ignore WlDataDeviceManager);
    delegate_noop!(Probe: ignore WlCompositor);

    /// Writes one event in the Wayland wire format.
    fn event(out: &mut Vec<u8>, object: u32, opcode: u16, args: &[u32]) {
        let size = 8 + 4 * args.len() as u32;
        out.extend(object.to_ne_bytes());
        out.extend(((size << 16) | u32::from(opcode)).to_ne_bytes());
        for arg in args {
            out.extend(arg.to_ne_bytes());
        }
    }

    /// A string argument: its length with the NUL, then its bytes padded to four.
    fn string(text: &str) -> Vec<u32> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        let len = bytes.len() as u32;
        bytes.resize(bytes.len().div_ceil(4) * 4, 0);
        let mut words = vec![len];
        words.extend(bytes.chunks(4).map(|word| u32::from_ne_bytes(word.try_into().unwrap())));
        words
    }

    /// A client with a seat's data device over a fake compositor.
    struct Client {
        server: UnixStream,
        conn: Connection,
        queue: sctk::reexports::client::EventQueue<Probe>,
        seat: WlSeat,
        manager: WlDataDeviceManager,
        device: Device,
        surface: WlSurface,
    }

    fn client() -> Client {
        let (client, server) = UnixStream::pair().unwrap();
        let conn = Connection::from_socket(client).unwrap();
        let queue = conn.new_event_queue::<Probe>();
        let qh = queue.handle();
        let registry = conn.display().get_registry(&qh, ());
        let seat: WlSeat = registry.bind(1, 1, &qh, ());
        let manager: WlDataDeviceManager = registry.bind(2, 3, &qh, ());
        let compositor: WlCompositor = registry.bind(3, 4, &qh, ());
        let surface = compositor.create_surface(&qh, ());
        let device = Device(manager.get_data_device(&seat, &qh, DeviceData { seat: seat.id() }));
        conn.flush().unwrap();
        Client { server, conn, queue, seat, manager, device, surface }
    }

    /// Whether each announced offer's data is still held.
    fn alive(probe: &Probe) -> usize {
        probe.data.iter().filter(|data| data.upgrade().is_some()).count()
    }

    #[test]
    fn ended_offers_free_their_data() {
        let Client { mut server, mut queue, seat, device, surface, .. } = client();
        let device_id = device.0.id().protocol_id();
        let surface_id = surface.id().protocol_id();
        let mut probe = Probe::default();
        probe.install(&seat, Some(device));

        // Drags that enter and leave, selections, and drops that leave and are concluded.
        const CYCLES: u32 = 50;
        let mut out = Vec::new();
        let mut offer = 0xff00_0000;
        for cycle in 0..CYCLES {
            for kind in 0..3 {
                event(&mut out, device_id, 0, &[offer]);
                event(&mut out, offer, 0, &string("text/uri-list"));
                if kind == 1 {
                    event(&mut out, device_id, 5, &[offer]);
                } else {
                    event(&mut out, device_id, 1, &[cycle, surface_id, 0, 0, offer]);
                    if kind == 2 {
                        event(&mut out, device_id, 4, &[]);
                    }
                }
                event(&mut out, device_id, 2, &[]);
                offer += 1;
            }
        }
        server.write_all(&out).unwrap();

        while probe.leaves < 3 * CYCLES as usize {
            queue.blocking_dispatch(&mut probe).unwrap();
        }
        assert_eq!(probe.data.len(), 3 * CYCLES as usize);
        // Only the drops' offers are still held, waiting for the drop code (absent here) to
        // conclude them: the last as the drag's, every earlier one kept past the next enter.
        assert_eq!(alive(&probe), CYCLES as usize, "offers whose data outlived them");
        let offers = probe.offers(&seat);
        let dropped = offers.drag().map(|drag| drag.offer.clone()).unwrap();
        let kept = offers.kept.clone();
        assert_eq!(kept.len(), CYCLES as usize - 1);
        assert_eq!(dropped.data::<OfferData>().unwrap().mime_types(), ["text/uri-list"]);
        destroy_all(offers.concluded(&dropped).into_iter().collect());
        for offer in &kept {
            destroy_all(offers.concluded(offer).into_iter().collect());
        }
        drop((dropped, kept));
        assert!(probe.offers(&seat).is_empty());
        let alive = alive(&probe);
        assert_eq!(alive, 0, "offers whose data outlived them");
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
    #[test]
    fn a_dropped_or_removed_seats_offers_free_their_data() {
        let Client { mut server, mut queue, seat, device, surface, .. } = client();
        let device_id = device.0.id().protocol_id();
        let surface_id = surface.id().protocol_id();
        // Offers announced to the seat while it has no `SeatDrop`, and named by its events.
        let mut probe = Probe::default();
        let mut out = Vec::new();
        event(&mut out, device_id, 0, &[0xff00_0000]);
        event(&mut out, device_id, 1, &[1, surface_id, 0, 0, 0xff00_0000]);
        event(&mut out, device_id, 0, &[0xff00_0001]);
        event(&mut out, device_id, 5, &[0xff00_0001]);
        server.write_all(&out).unwrap();
        while probe.data.len() < 2 {
            queue.blocking_dispatch(&mut probe).unwrap();
        }
        assert_eq!(alive(&probe), 0, "offers announced to a removed seat");
        assert_eq!(probe.decided, []);

        // A dropped drag's offer, not yet concluded, and an announced offer never named.
        probe.install(&seat, Some(device));
        let mut out = Vec::new();
        event(&mut out, device_id, 0, &[0xff00_0002]);
        event(&mut out, device_id, 1, &[2, surface_id, 0, 0, 0xff00_0002]);
        event(&mut out, device_id, 4, &[]);
        event(&mut out, device_id, 0, &[0xff00_0003]);
        server.write_all(&out).unwrap();
        while probe.data.len() < 4 {
            queue.blocking_dispatch(&mut probe).unwrap();
        }
        assert_eq!(alive(&probe), 2);
        // The seat is removed: its `SeatDrop` is dropped holding both.
        probe.install(&seat, None);
        assert!(probe.drops.is_empty());
        assert_eq!(alive(&probe), 0, "offers the dropped seat held");
    }

    // Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.
    #[test]
    fn a_replaced_devices_queued_events_reach_nothing() {
        let Client { mut server, conn, mut queue, seat, manager, device, surface } = client();
        let qh = queue.handle();
        let surface_id = surface.id().protocol_id();
        let a = device.0.clone();
        let mut probe = Probe::default();
        probe.install(&seat, Some(device));
        // The seat's replacement device, for the same seat.
        let b = Device(manager.get_data_device(&seat, &qh, DeviceData { seat: seat.id() }));
        let b_proxy = b.0.clone();
        conn.flush().unwrap();
        let (a_id, b_id) = (a.id().protocol_id(), b.0.id().protocol_id());

        // A announces offers and enters, B does too, then A again, leaving and dropping.
        let mut out = Vec::new();
        event(&mut out, a_id, 0, &[0xff00_0000]);
        event(&mut out, a_id, 1, &[1, surface_id, 0, 0, 0xff00_0000]);
        event(&mut out, b_id, 0, &[0xff00_0001]);
        event(&mut out, b_id, 1, &[2, surface_id, 0, 0, 0xff00_0001]);
        event(&mut out, a_id, 0, &[0xff00_0002]);
        event(&mut out, a_id, 1, &[3, surface_id, 0, 0, 0xff00_0002]);
        event(&mut out, a_id, 3, &[4, 0, 0]);
        event(&mut out, a_id, 4, &[]);
        event(&mut out, a_id, 2, &[]);
        server.write_all(&out).unwrap();
        // All of it is queued before the seat is replaced.
        while queue.prepare_read().unwrap().read().unwrap() < 9 {}

        // The seat is replaced (as `new_seat` does): A's `SeatDrop` is dropped, A released.
        probe.install(&seat, Some(b));
        conn.flush().unwrap();
        queue.dispatch_pending(&mut probe).unwrap();

        // A's queued events were dispatched, and reached nothing of the seat's.
        assert_eq!(probe.data.len(), 3, "A's queued events were not dispatched");
        assert_eq!(probe.decided, [(b_proxy.id(), 0), (b_proxy.id(), 1)]);
        // B's drag is its own offer, entered with its serial; A's offers are destroyed.
        let drag = probe.offers(&seat).drag().map(|drag| (drag.offer.clone(), drag.serial));
        let (offer, serial) = drag.unwrap();
        assert_eq!((offer.id().protocol_id(), serial), (0xff00_0001, 2));
        drop(offer);
        assert_eq!(alive(&probe), 1, "A's offers outlived it");
        assert!(probe.data[1].upgrade().is_some(), "B's offer was destroyed");
    }
}
