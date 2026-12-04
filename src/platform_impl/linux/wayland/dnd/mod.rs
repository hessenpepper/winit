//! Files dropped on a window: `wl_data_device` drag-and-drop offers of `text/uri-list`,
//! sent as `HoveredFile`, `HoveredFileCancelled` and `DroppedFile`.
//!
//! The decisions are in [`machine`], which states the rules and holds them in its tests; this
//! module carries them out over the seat's `wl_data_device`, whose offers [`device`] keeps so that
//! nothing of an offer outlives it (sctk's data device is not used: its offer data holds the offer's
//! own proxy, a cycle). The events keep the meaning and order of the X11 backend and
//! the Windows drop handler:
//! - `HoveredFile` once per path when a drag enters a window with a `text/uri-list` offer (X11 sends
//!   them on its first `XdndPosition`, Windows on `DragEnter`), and always before `DroppedFile`;
//! - one `HoveredFileCancelled` when the drag leaves without a drop, only when `HoveredFile` was sent
//!   (as Windows' `hovered_is_valid`; X11 sends it on every leave);
//! - `DroppedFile` once per path on a drop, and no `HoveredFileCancelled` (X11 and Windows alike);
//! - for a drop that is refused or names no file, `HoveredFileCancelled` when `HoveredFile` was sent,
//!   and no `DroppedFile` (Windows' refused `Drop`).
//!
//! A drop never asks its source to move or delete what is dropped. As the Windows handler checks
//! that the source allows a copy and answers copy itself, the offer is answered with
//! `set_actions(copy, copy)`, and a drop the compositor delivers, of an offer we last answered
//! with `text/uri-list`, is taken when the source offers copy among its actions, whatever the
//! compositor selected ([`machine::drop_allowed`]). The offer is finished only when the action
//! selected at the drop is copy ([`machine::finish_allowed`], decided at the drop and never read
//! again); otherwise the paths are delivered and the offer destroyed
//! without finishing it: the protocol lets a source delete its data on `dnd_finished` with move,
//! which only `finish` brings, and finishing none or ask is a protocol error. Both decisions are
//! held by `a_drop_is_taken_when_the_source_offers_copy_whatever_is_selected`; what a compositor
//! then tells the source is its own, unchecked here. A drag the compositor cancels without a drop
//! reaches none of this. Offers of protocol versions 1 and 2, which cannot negotiate an action, are
//! refused (X11 accepts with `XdndActionPrivate` instead). Every refused drop is logged with its
//! reason (`warn!`, target `winit::...::dnd::machine`); which log shows it is the application's
//! (unchecked here).
//!
//! The list is read from the offer on enter and again on drop; the dropped paths never come from
//! what enter read. Reads never block the loop and are bounded by
//! [`read::READ_TIMEOUT`] and [`read::MAX_LIST_BYTES`]; a list complete only after the deadline is
//! refused.
//!
//! A `wl_data_device` event is the seat's only while it comes from the seat's current data device,
//! compared by proxy: an event queued by a device since replaced, or of a seat since removed, does
//! not reach the seat's offers or drag, and an offer it announces is destroyed at once
//! ([`device::route`]).
//!
//! A window is held by its `WindowId` and its `WindowRequests`, and looked up again by both after
//! each read, so a window closed meanwhile, or another window given the same `WindowId`, gets
//! nothing. A window takes one seat's drag at a time ([`machine::Claims`], held in
//! `WinitState::drop_claims`), since the file events name no seat and two seats' events would
//! interleave. The X11 backend keeps one drag state for all windows and Windows' OLE runs one drag
//! at a time, so neither can see a second drag; Wayland has one per seat.
//!
//! Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last changed by
//! claude-opus-5-5 (medium effort, sp-worker), 2026-12-04.

use std::os::fd::{AsFd, OwnedFd};
use std::path::PathBuf;

use ahash::AHashMap;
use tracing::warn;

use sctk::data_device_manager::DataDeviceManagerState;
use sctk::globals::GlobalData;
use sctk::reexports::client::backend::ObjectId;
use sctk::reexports::client::protocol::wl_data_device::{self, WlDataDevice};
use sctk::reexports::client::protocol::wl_data_device_manager::{DndAction, WlDataDeviceManager};
use sctk::reexports::client::protocol::wl_data_offer::{self, WlDataOffer};
use sctk::reexports::client::protocol::wl_seat::WlSeat;
use sctk::reexports::client::protocol::wl_surface::WlSurface;
use sctk::reexports::client::{event_created_child, Connection, Dispatch, Proxy, QueueHandle};

use crate::event::WindowEvent;
use crate::platform_impl::wayland::state::WinitState;

use device::{Device, DeviceData, OfferData, Offers};
use machine::{window_open, Actions, Entered, FileEvent, Machine, Port, ReadId, Target, URI_LIST};
use read::Readers;

pub use machine::Claims;

mod device;
mod machine;
mod read;
mod uri_list;

/// A drag offer, by its proxy (compared by id), with the serial of the `enter` that named it.
#[derive(Debug, Clone)]
pub struct Offer {
    proxy: WlDataOffer,
    serial: u32,
}

impl PartialEq for Offer {
    fn eq(&self, other: &Self) -> bool {
        self.proxy == other.proxy
    }
}

/// One seat's data device, its offers, its drag and drop, and their reads. Dropping it destroys
/// the offers it still holds, ends the reads and releases the device; the drag and drop are ended
/// first by [`WinitState::replace_seat_drop`], which also gives up their windows' claims.
#[derive(Debug)]
pub struct SeatDrop {
    /// The seat's current data device: only its events reach the offers and the machine
    /// ([`device::route`]). Dropping it releases the device.
    device: Device,
    offers: Offers<WlDataOffer>,
    machine: Machine<Offer, Target>,
    readers: Readers<WinitState>,
}

impl SeatDrop {
    pub fn new(
        manager: &DataDeviceManagerState,
        queue_handle: &QueueHandle<WinitState>,
        seat: &WlSeat,
    ) -> Self {
        let device = manager.data_device_manager().get_data_device(
            seat,
            queue_handle,
            DeviceData { seat: seat.id() },
        );
        Self {
            device: Device(device),
            offers: Offers::default(),
            machine: Machine::default(),
            readers: Readers::default(),
        }
    }
}

impl Drop for SeatDrop {
    fn drop(&mut self) {
        device::destroy_all(self.offers.clear());
    }
}

/// The local host name, so that `file://<this host>/path` is taken as local.
fn local_host() -> Vec<u8> {
    rustix::system::uname().nodename().to_bytes().to_vec()
}

fn decode(list: Vec<u8>) -> Vec<PathBuf> {
    uri_list::file_paths(&list, Some(&local_host()))
}

impl WinitState {
    /// Runs `f` on the seat's machine, with the seat's [`Port`].
    fn with_seat_drop(
        &mut self,
        seat: &ObjectId,
        f: impl FnOnce(&mut Machine<Offer, Target>, &mut Glue<'_>),
    ) {
        let Some(mut seat_drop) = self.data_devices.remove(seat) else { return };
        let mut glue = Glue {
            state: self,
            seat,
            offers: &mut seat_drop.offers,
            readers: &mut seat_drop.readers,
        };
        f(&mut seat_drop.machine, &mut glue);
        self.data_devices.insert(seat.clone(), seat_drop);
    }

    /// Installs `new` as the seat's [`SeatDrop`] (`None` when the seat is removed). The one it
    /// replaces first ends its drag and drop, giving up their windows, and is then dropped, which
    /// destroys its offers and releases its data device; the order is [`machine::replace_seat`]'s.
    pub fn replace_seat_drop(&mut self, seat: &ObjectId, new: Option<SeatDrop>) {
        machine::replace_seat(
            self,
            |state| &mut state.data_devices,
            seat,
            new,
            |state, mut old| {
                let mut glue =
                    Glue { state, seat, offers: &mut old.offers, readers: &mut old.readers };
                old.machine.seat_removed(&mut glue);
            },
        );
    }

    /// The seat's drag offer, as the machine sees it entering.
    fn entered(&mut self, seat: &ObjectId, surface: &WlSurface) -> Option<Entered<Offer, Target>> {
        let dragged = self.data_devices.get(seat)?.offers.drag()?;
        let offer = Offer { proxy: dragged.offer.clone(), serial: dragged.serial };
        let mime_types =
            offer.proxy.data::<OfferData>().map(OfferData::mime_types).unwrap_or_default();
        Some(Entered {
            version: offer.proxy.version(),
            mime_types,
            window: self.target(surface),
            offer,
        })
    }

    /// One event of `device`, a data device of `seat`: the offers are kept up to date first, then
    /// the machine decides. An event of a device that is not the seat's current one (the seat
    /// removed, or replaced since the event was queued) reaches neither ([`device::route`]).
    fn device_event(
        &mut self,
        seat: &ObjectId,
        device: &WlDataDevice,
        event: wl_data_device::Event,
    ) {
        if !device::route(&mut self.data_devices, seat, device, &event) {
            return;
        }
        match event {
            wl_data_device::Event::Enter { surface, .. } => {
                let entered = self.entered(seat, &surface);
                self.with_seat_drop(seat, |machine, glue| machine.enter(glue, entered));
            },
            wl_data_device::Event::Leave => {
                self.with_seat_drop(seat, |machine, glue| machine.leave(glue));
            },
            wl_data_device::Event::Motion { .. } => {
                self.with_seat_drop(seat, |machine, glue| machine.motion(glue));
            },
            wl_data_device::Event::Drop => {
                self.with_seat_drop(seat, |machine, glue| machine.drop(glue));
            },
            _ => {},
        }
    }

    /// The open window of ours under `surface`.
    fn target(&mut self, surface: &WlSurface) -> Option<Target> {
        let id = super::make_wid(surface);
        let target = Target::of(id, self.window_requests.get_mut().get(&id)?);
        window_open(&target, self.window_requests.get_mut(), self.windows.get_mut())
            .then_some(target)
    }
}

/// The [`Port`] over the data device for one seat.
struct Glue<'a> {
    state: &'a mut WinitState,
    seat: &'a ObjectId,
    offers: &'a mut Offers<WlDataOffer>,
    readers: &'a mut Readers<WinitState>,
}

impl Port for Glue<'_> {
    type Offer = Offer;
    type Window = Target;

    fn answer(&mut self, offer: &Offer, accept: bool) {
        let (mime_type, action) = if accept {
            (Some(URI_LIST.to_owned()), DndAction::Copy)
        } else {
            (None, DndAction::empty())
        };
        offer.proxy.accept(offer.serial, mime_type);
        if offer.proxy.version() >= 3 {
            offer.proxy.set_actions(action, action);
        }
    }

    fn start_read(&mut self, offer: &Offer, read: ReadId) -> bool {
        let pipe = match receive(&offer.proxy) {
            Ok(pipe) => pipe,
            Err(error) => {
                warn!("Failed to receive the dropped file list: {error}");
                return false;
            },
        };
        let seat = self.seat.clone();
        let reader = read::watch(
            &self.state.loop_handle,
            pipe,
            read::READ_TIMEOUT,
            move |state: &mut WinitState, list| {
                let paths = list.map(decode);
                state.with_seat_drop(&seat, |machine, glue| {
                    glue.readers.finished(read);
                    machine.read_done(glue, read, paths);
                });
            },
        );
        match reader {
            Some(reader) => {
                self.readers.insert(read, reader);
                true
            },
            None => false,
        }
    }

    fn stop_read(&mut self, read: ReadId) -> bool {
        self.readers.stop(read)
    }

    fn offer_actions(&mut self, offer: &Offer) -> Option<Actions> {
        if !self.offers.holds(&offer.proxy) {
            return None;
        }
        Some(offer.proxy.data::<OfferData>().map_or(Actions::NONE, OfferData::actions))
    }

    fn window_open(&mut self, window: &Target) -> bool {
        window_open(window, self.state.window_requests.get_mut(), self.state.windows.get_mut())
    }

    fn claim(&mut self, window: &Target) -> bool {
        self.state.drop_claims.claim(window.id, self.seat)
    }

    fn release(&mut self, window: &Target) {
        self.state.drop_claims.release(window.id, self.seat);
    }

    fn send(&mut self, window: &Target, event: FileEvent) {
        let event = match event {
            FileEvent::Hovered(path) => WindowEvent::HoveredFile(path),
            FileEvent::HoverCancelled => WindowEvent::HoveredFileCancelled,
            FileEvent::Dropped(path) => WindowEvent::DroppedFile(path),
        };
        self.state.events_sink.push_window_event(event, window.id);
        self.state.dispatched_events = true;
    }

    fn finish(&mut self, offer: &Offer) {
        if offer.proxy.version() >= 3 {
            offer.proxy.finish();
        }
    }

    /// Destroys the offer and gives it up, when it is still the seat's drag offer.
    fn destroy(&mut self, offer: &Offer) {
        offer.proxy.destroy();
        self.offers.concluded(&offer.proxy);
    }
}

/// Asks the source to write `offer`'s `text/uri-list` into a new pipe; returns its read end.
fn receive(offer: &WlDataOffer) -> rustix::io::Result<OwnedFd> {
    let (read, write) = rustix::pipe::pipe_with(rustix::pipe::PipeFlags::CLOEXEC)?;
    offer.receive(URI_LIST.to_owned(), write.as_fd());
    Ok(read)
}

impl Dispatch<WlDataDevice, DeviceData> for WinitState {
    event_created_child!(WinitState, WlDataDevice, [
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
        state.device_event(&data.seat, device, event);
    }
}

impl Dispatch<WlDataOffer, OfferData> for WinitState {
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

/// The data devices of the seats, by seat.
pub type SeatDrops = AHashMap<ObjectId, SeatDrop>;

sctk::reexports::client::delegate_dispatch!(WinitState:
    [WlDataDeviceManager: GlobalData] => DataDeviceManagerState);
