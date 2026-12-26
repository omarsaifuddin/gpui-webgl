//! The backends that draw a [`Snapshot`]: each turns it into a pass the window's renderer runs
//! on its own device and frame.

use std::{
    collections::HashMap,
    sync::{Arc, Weak, atomic::Ordering},
};

use anyhow::{Result, bail};

use crate::{
    Effect, Read, Snapshot,
    effect::{PackedFrame, Pin, Texels},
};

#[cfg(target_os = "windows")]
pub mod d3d11;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub mod wgpu;

#[cfg(test)]
mod tests;

/// A surface source drawing `snapshot` with `context`'s backend.
pub(crate) fn source(snapshot: Arc<Snapshot>, context: &gpui::GpuContext) -> Result<gpui::SurfaceSource> {
    match context {
        #[cfg(target_os = "windows")]
        gpui::GpuContext::D3D11 { .. } => Ok(gpui::SurfaceSource::D3D11(Arc::new(d3d11::Frame(snapshot)))),
        #[cfg(target_os = "macos")]
        gpui::GpuContext::Metal(_) => Ok(gpui::SurfaceSource::Metal(Arc::new(metal::Frame(snapshot)))),
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        gpui::GpuContext::Renderer(payload) if payload.is::<gpui_renderer_wgpu::WgpuDevice>() => {
            Ok(gpui_renderer_wgpu::surface(Arc::new(wgpu::Frame(snapshot)) as Arc<dyn gpui_renderer_wgpu::WgpuSurfacePass>))
        }
        other => bail!("no backend for {other:?}"),
    }
}

/// Makes `effect`'s device-independent backend code now (HLSL bytecode, Metal source), and
/// on macOS its pipelines on the default device.
pub(crate) fn prewarm(effect: &Effect) {
    for pass in &effect.passes {
        let _ = &pass.pass.program;
        #[cfg(target_os = "windows")]
        d3d11::prewarm(&pass.pass.program);
        #[cfg(target_os = "macos")]
        metal::prewarm(&pass.pass.program);
    }
    #[cfg(target_os = "macos")]
    metal::prewarm_effect(effect);
}

/// Uploaded images on one device, shared by an effect's surfaces: each known by its texels,
/// uploaded again when its stamp changes, dropped once its texels are.
pub(crate) struct Uploads<V> {
    pub(crate) map: HashMap<Texels, (Pin, u64, V)>,
}

impl<V> Default for Uploads<V> {
    fn default() -> Self {
        Self { map: Default::default() }
    }
}

impl<V: Clone> Uploads<V> {
    /// `image`'s upload, made by `upload` if there's none of its stamp.
    pub fn get(&mut self, image: &crate::Image, upload: impl FnOnce(&crate::Image) -> Result<V>) -> Result<V> {
        let Some((texels, pin)) = image.pin() else { bail!("a surface's output isn't uploaded") };
        if let Some((_, stamp, v)) = self.map.get(&texels)
            && *stamp == image.stamp
        {
            return Ok(v.clone());
        }
        let v = upload(image)?;
        self.map.insert(texels, (pin, image.stamp, v.clone()));
        Ok(v)
    }

    /// Lets go of the uploads of images whose texels are gone.
    pub fn prune(&mut self) {
        if !self.map.is_empty() {
            self.map.retain(|_, (pin, _, _)| pin.alive());
        }
    }
}

/// Targets an effect's surfaces share, by pass and size, for passes only the frame that draws
/// them reads: surfaces draw one after another, each done with them before the next. The
/// surfaces hold them, so they go with the last that draws at their size.
pub(crate) struct Shared<T>(HashMap<(usize, [u32; 2]), Weak<T>>);

impl<T> Default for Shared<T> {
    fn default() -> Self {
        Self(Default::default())
    }
}

/// A target and its size, once there is one.
type Held<T> = Option<([u32; 2], Arc<T>)>;

/// What a surface keeps on one device from frame to frame: its targets, and which frame they
/// hold.
pub(crate) struct Canvas<T> {
    /// Frames drawn so far, which numbers the one being drawn.
    pub frame: u64,
    /// Per pass: its target, or two for a pass whose last frame is read.
    pub targets: Vec<[Held<T>; 2]>,
    last: Option<Drawn>,
}

impl<T> Default for Canvas<T> {
    fn default() -> Self {
        Self { frame: 0, targets: Vec::new(), last: None }
    }
}

impl<T> Canvas<T> {
    /// Whether `snapshot` draws the same as the last frame, without modifying state.
    #[cfg(target_os = "windows")]
    pub fn is_unchanged(&self, snapshot: &Arc<Snapshot>) -> bool {
        let Some(last) = &self.last else {
            return false;
        };
        // Replaying the same snapshot can still read a newer frame of another surface.
        if snapshot.images.is_empty() && std::ptr::eq(last.snapshot.as_ptr(), Arc::as_ptr(snapshot)) {
            return true;
        }
        last.same(&Drawn::new(snapshot))
    }

    /// What to remember `snapshot` by if it has to be drawn, for [`Self::drew`]; `None` if the
    /// last frame drew the same. Until `drew`, no frame counts as the last, so one that fails is
    /// drawn again.
    pub fn changed(&mut self, snapshot: &Arc<Snapshot>) -> Option<Drawn> {
        let now = Drawn::new(snapshot);
        if self.last.take().is_some_and(|last| last.same(&now)) {
            self.last = Some(now);
            return None;
        }
        self.targets.resize_with(snapshot.packed.passes.len(), Default::default);
        for (targets, pass) in self.targets.iter_mut().zip(snapshot.packed.passes.iter()) {
            if !pass.drawn {
                *targets = Default::default();
            }
        }
        Some(now)
    }

    /// Takes note that `snapshot` has been drawn.
    pub fn drew(&mut self, snapshot: &Snapshot, now: Drawn) {
        self.frame += 1;
        self.last = Some(now);
        snapshot.surface.redrawn();
    }

    /// Takes back the last frame, whose commands turned out never to have run. The next one is
    /// drawn whatever it is.
    // ponytail: if that frame also changed the output's size, its picture went with the old
    // target, and surfaces that read it see nothing till it's painted again. Keep replaced
    // targets for a frame if that ever shows.
    pub fn undo(&mut self) {
        if self.last.take().is_some() {
            self.frame -= 1;
        }
    }

    /// The target pass `i` draws into, made by `make` if there's none of its size. It's the
    /// surface's own if anything reads it after the frame, and one of `shared` otherwise.
    pub fn target(&mut self, effect: &Effect, i: usize, size: [u32; 2], shared: &mut Shared<T>, make: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
        let pass = &effect.passes[i];
        let own = pass.keeps || i + 1 == effect.passes.len();
        let slot = &mut self.targets[i][written(pass.doubled, self.frame)];
        let held = match slot {
            Some((made, target)) if own && *made == size => Some(target.clone()),
            _ if own => None,
            _ => shared.0.get(&(i, size)).and_then(Weak::upgrade),
        };
        let (target, created) = match held {
            Some(target) => (target, false),
            None => (Arc::new(make()?), true),
        };
        if !own && created {
            shared.0.retain(|_, target| target.strong_count() > 0);
            shared.0.insert((i, size), Arc::downgrade(&target));
        }
        *slot = Some((size, target.clone()));
        Ok(target)
    }

    /// Pass `i`'s last frame, if it has two targets and that one's of this frame's `size`: to
    /// copy into this frame's when the pass draws over it.
    pub fn before(&self, effect: &Effect, i: usize, size: [u32; 2]) -> Option<&Arc<T>> {
        let (made, target) = self.targets[i][previous(self.frame)].as_ref()?;
        (effect.passes[i].doubled && *made == size).then_some(target)
    }

    /// The target `read` finds in this frame; none before a persistent pass's first.
    pub fn read(&self, effect: &Effect, read: &Read) -> Option<&Arc<T>> {
        let (k, at) = match read {
            Read::Pass(k) => (*k, written(effect.passes[*k].doubled, self.frame)),
            Read::Previous(k) => (*k, previous(self.frame)),
            Read::Image(_) => return None,
        };
        self.targets[k][at].as_ref().map(|(_, target)| target)
    }

    /// What the last frame left for the screen, and for surfaces that read this one.
    pub fn output(&self, effect: &Effect) -> Option<&Arc<T>> {
        let last = effect.passes.len() - 1;
        let at = written(effect.passes[last].doubled, self.frame.checked_sub(1)?);
        self.targets.get(last)?[at].as_ref().map(|(_, target)| target)
    }
}

/// What a surface remembers of the frame it drew last, to tell whether the next would draw the
/// same. It keeps no image's texels, nor the surface itself, alive.
pub(crate) struct Drawn {
    snapshot: Weak<Snapshot>,
    /// `None` if a pass keeps what it draws: each frame then goes on from the last, however
    /// alike they are, and only the very same one, presented again, is drawn already.
    packed: Option<Arc<PackedFrame>>,
    /// Each image's texels and their stamp, or which frame a surface's output held.
    images: Vec<(Option<Texels>, u64)>,
    /// These keep other images from turning up at the texels' addresses.
    _pins: Vec<Pin>,
}

impl Drawn {
    fn new(snapshot: &Arc<Snapshot>) -> Self {
        let keeps = snapshot.effect().passes.iter().any(|p| p.keeps);
        let (mut images, mut pins) = (Vec::with_capacity(snapshot.images.len()), Vec::new());
        for image in &snapshot.images {
            images.push(match (&image.data, image.pin()) {
                (crate::ImageData::Surface(surface), _) => (None, surface.drawn.load(Ordering::Relaxed)),
                (_, pin) => {
                    let (texels, pin) = pin.unzip();
                    pins.extend(pin);
                    (texels, image.stamp)
                }
            });
        }
        Self { snapshot: Arc::downgrade(snapshot), packed: (!keeps).then(|| snapshot.packed.clone()), images, _pins: pins }
    }

    fn same(&self, next: &Self) -> bool {
        self.images == next.images && (self.snapshot.ptr_eq(&next.snapshot) || self.packed.is_some() && self.packed == next.packed)
    }
}

/// Which of its targets a pass writes in a frame: the only one, or if it's doubled the one it
/// didn't write last frame.
fn written(doubled: bool, frame: u64) -> usize {
    if doubled { (frame % 2) as usize } else { 0 }
}

/// Which target a doubled pass wrote last frame.
fn previous(frame: u64) -> usize {
    ((frame + 1) % 2) as usize
}
