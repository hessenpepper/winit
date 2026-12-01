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
//! - the drag's offer at the next `enter`, at `leave` unless it was dropped, and, once dropped, when
//!   the drop is concluded ([`Offers::concluded`], called by the glue's `destroy`);
//! - every offer when the seat is removed ([`Offers::clear`]).
//!
//! Each offer given up is destroyed ([`track`]). Held by `many_cycles_leave_nothing_behind` (the
//! table) and `ended_offers_free_their_data` (real proxies over a fake compositor).
//!
//! Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30.

use std::sync::Mutex;

use sctk::reexports::client::backend::ObjectId;
use sctk::reexports::client::protocol::wl_data_device::{self, WlDataDevice};
use sctk::reexports::client::protocol::wl_data_device_manager::DndAction;
use sctk::reexports::client::protocol::wl_data_offer::{self, WlDataOffer};
use sctk::reexports::client::{Proxy, WEnum};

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
    selected_action: DndAction,
}

impl Default for OfferInfo {
    fn default() -> Self {
        Self { mime_types: Vec::new(), selected_action: DndAction::empty() }
    }
}

impl OfferData {
    /// Records one `wl_data_offer` event.
    pub fn record(&self, event: wl_data_offer::Event) {
        let mut inner = self.inner.lock().unwrap_or_else(|poison| poison.into_inner());
        match event {
            wl_data_offer::Event::Offer { mime_type } => inner.mime_types.push(mime_type),
            wl_data_offer::Event::Action { dnd_action: WEnum::Value(action) } => {
                inner.selected_action = action
            },
            _ => {},
        }
    }

    pub fn mime_types(&self) -> Vec<String> {
        self.inner.lock().unwrap_or_else(|poison| poison.into_inner()).mime_types.clone()
    }

    /// The action the compositor selected last.
    pub fn selected_action(&self) -> DndAction {
        self.inner.lock().unwrap_or_else(|poison| poison.into_inner()).selected_action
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
}

impl<O> Default for Offers<O> {
    fn default() -> Self {
        Self { announced: Vec::new(), drag: None }
    }
}

impl<O: PartialEq> Offers<O> {
    pub fn announced(&mut self, offer: O) {
        self.announced.push(offer);
    }

    /// A drag entered, with `offer`: every other offer ends.
    pub fn enter(&mut self, offer: Option<O>, serial: u32) -> Vec<O> {
        let mut ended = self.unnamed(offer.as_ref());
        ended.extend(self.drag.take().map(|drag| drag.offer));
        self.drag = offer.map(|offer| Dragged { offer, serial, dropped: false });
        ended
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

    /// `offer` was destroyed by the drop code: no longer the seat's drag offer.
    pub fn concluded(&mut self, offer: &O) -> Option<O> {
        if self.drag.as_ref().is_some_and(|drag| drag.offer == *offer) {
            return self.drag.take().map(|drag| drag.offer);
        }
        None
    }

    /// The seat is gone: every offer ends.
    pub fn clear(&mut self) -> Vec<O> {
        let mut ended = std::mem::take(&mut self.announced);
        ended.extend(self.drag.take().map(|drag| drag.offer));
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
        self.announced.is_empty() && self.drag.is_none()
    }
}

/// Destroys the offers that ended.
pub fn destroy_all(ended: Vec<WlDataOffer>) {
    for offer in ended {
        offer.destroy();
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

    #[test]
    fn concluding_another_offer_keeps_the_drag() {
        let mut offers = Offers::default();
        offers.announced(Fake(1));
        assert!(offers.enter(Some(Fake(1)), 1).is_empty());
        offers.dropped();
        assert_eq!(offers.concluded(&Fake(2)), None);
        assert_eq!(offers.drag().map(|drag| drag.serial), Some(1));
    }

    /// A client over one end of a socket, with a fake compositor writing on the other.
    #[derive(Default)]
    struct Probe {
        offers: Offers<WlDataOffer>,
        /// Each announced offer's user data, held weakly.
        data: Vec<Weak<dyn ObjectData>>,
        leaves: usize,
    }

    impl Dispatch<WlDataDevice, DeviceData> for Probe {
        event_created_child!(Probe, WlDataDevice, [
            wl_data_device::EVT_DATA_OFFER_OPCODE => (WlDataOffer, OfferData::default())
        ]);

        fn event(
            state: &mut Self,
            _: &WlDataDevice,
            event: wl_data_device::Event,
            _: &DeviceData,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let wl_data_device::Event::DataOffer { id } = &event {
                state.data.push(Arc::downgrade(id.object_data().unwrap()));
            }
            if let wl_data_device::Event::Leave = &event {
                state.leaves += 1;
            }
            track(&mut state.offers, &event);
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

    #[test]
    fn ended_offers_free_their_data() {
        let (client, mut server) = UnixStream::pair().unwrap();
        let conn = Connection::from_socket(client).unwrap();
        let mut queue = conn.new_event_queue::<Probe>();
        let qh = queue.handle();
        let registry = conn.display().get_registry(&qh, ());
        let seat: WlSeat = registry.bind(1, 1, &qh, ());
        let manager: WlDataDeviceManager = registry.bind(2, 3, &qh, ());
        let compositor: WlCompositor = registry.bind(3, 4, &qh, ());
        let surface = compositor.create_surface(&qh, ());
        let device = Device(manager.get_data_device(&seat, &qh, DeviceData { seat: seat.id() }));
        conn.flush().unwrap();
        let device_id = device.0.id().protocol_id();
        let surface_id = surface.id().protocol_id();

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

        let mut probe = Probe::default();
        while probe.leaves < 3 * CYCLES as usize {
            queue.blocking_dispatch(&mut probe).unwrap();
        }
        assert_eq!(probe.data.len(), 3 * CYCLES as usize);
        let alive =
            |probe: &Probe| probe.data.iter().filter(|data| data.upgrade().is_some()).count();
        // Only the last drop's offer is still held, waiting for the drop code to conclude it.
        assert_eq!(alive(&probe), 1, "offers whose data outlived them");
        let dropped = probe.offers.drag().map(|drag| drag.offer.clone()).unwrap();
        assert_eq!(dropped.data::<OfferData>().unwrap().mime_types(), ["text/uri-list"]);
        destroy_all(probe.offers.concluded(&dropped).into_iter().collect());
        drop(dropped);
        assert!(probe.offers.is_empty());
        let alive = alive(&probe);
        assert_eq!(alive, 0, "offers whose data outlived them");
    }
}
