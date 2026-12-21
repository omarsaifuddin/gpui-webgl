//! An element painting an effect each frame.

use std::sync::Arc;

use crate::{Effect, FrameData, Surface};

/// A canvas painting `surface` with the frame `frame` gives each time it's painted (call
/// `window.request_animation_frame()` in it to animate). Errors are logged.
pub fn effect_canvas(
    surface: Surface,
    frame: impl Fn(&Arc<Effect>, &mut gpui::Window) -> FrameData + 'static,
) -> gpui::Canvas<()> {
    gpui::canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            let data = frame(surface.effect(), window);
            if let Err(error) = surface.paint_frame(window, bounds, data) {
                eprintln!("gpui-webgl: {error:#}");
            }
        },
    )
}
