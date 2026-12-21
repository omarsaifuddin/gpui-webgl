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

/// Per pass, the target each frame writes: its own, or for a persistent pass the one of its
/// two it didn't write last frame.
pub(crate) fn written(persistent: bool, frame: u64) -> usize {
    if persistent { (frame % 2) as usize } else { 0 }
}

/// The target a persistent pass wrote last frame.
pub(crate) fn previous(frame: u64) -> usize {
    ((frame + 1) % 2) as usize
}
