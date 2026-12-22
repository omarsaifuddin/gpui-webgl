//! The backends that draw a [`Snapshot`]: each turns it into a pass the window's renderer runs
//! on its own device and frame.

use std::sync::Arc;

use anyhow::{Result, bail};

use crate::{Effect, Snapshot};

#[cfg(target_os = "windows")]
pub mod d3d11;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub mod wgpu;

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

/// Uploaded images on one device, shared by an effect's surfaces: each known by its texels'
/// address and whether it's flipped, uploaded again when its stamp changes, dropped once its
/// texels are.
pub(crate) struct Uploads<V> {
    pub(crate) map: std::collections::HashMap<(usize, bool), (crate::effect::Pin, u64, V)>,
}

impl<V> Default for Uploads<V> {
    fn default() -> Self {
        Self { map: Default::default() }
    }
}

impl<V: Clone> Uploads<V> {
    /// `image`'s upload, made by `upload` if there's none of its stamp.
    pub fn get(&mut self, image: &crate::Image, upload: impl FnOnce(&crate::Image) -> Result<V>) -> Result<V> {
        let Some((at, pin)) = image.pin() else { bail!("a surface's output isn't uploaded") };
        let key = (at, image.flip_y);
        if let Some((_, stamp, v)) = self.map.get(&key)
            && *stamp == image.stamp
        {
            return Ok(v.clone());
        }
        let v = upload(image)?;
        self.map.insert(key, (pin, image.stamp, v.clone()));
        Ok(v)
    }

    /// Lets go of the uploads of images whose texels are gone.
    pub fn prune(&mut self) {
        self.map.retain(|_, (pin, _, _)| pin.alive());
    }
}

/// Per pass, the target each frame writes: its own, or for a persistent pass the one of its
/// two it didn't write last frame.
pub(crate) fn written(persistent: bool, frame: u64) -> usize {
    if persistent { (frame % 2) as usize } else { 0 }
}

/// The target a persistent pass wrote last frame.
pub(crate) fn previous(frame: u64) -> usize {
    ((frame + 1) % 2) as usize
}
