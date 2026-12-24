//! A WebGL fragment shader animating in a GPUI window.
//!
//! `cargo run --example plasma`

use std::{sync::Arc, time::Instant};

use gpui::{App, AppContext as _, Context, IntoElement, Render, Styled as _, Window, WindowOptions, div, prelude::*};
use gpui_webgl::{Effect, FrameData, Surface, effect_canvas};

pub const PLASMA: &str = "precision mediump float;
uniform float u_time;
uniform vec2 u_size;
varying vec2 v_uv;
void main() {
    vec2 p = (v_uv - 0.5) * vec2(u_size.x / u_size.y, 1.0) * 6.0;
    float v = sin(p.x + u_time) + sin(p.y + u_time * 0.7)
        + sin(p.x + p.y + u_time * 0.5) + sin(length(p) * 1.5 - u_time);
    vec3 colour = 0.5 + 0.5 * cos(vec3(0.0, 2.1, 4.2) + v * 1.2);
    gl_FragColor = vec4(colour, 1.0);
}";

/// The plasma at `time` seconds, on a canvas of `size`.
pub fn frame(effect: &Arc<Effect>, time: f32, size: [f32; 2]) -> FrameData {
    effect.frame().values(&[("u_time", &[time]), ("u_size", &size)])
}

struct Plasma {
    surface: Surface,
    start: Instant,
}

impl Render for Plasma {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let start = self.start;
        div().size_full().child(
            effect_canvas(self.surface.clone(), move |effect, window| {
                window.request_animation_frame();
                let size = window.viewport_size();
                frame(effect, start.elapsed().as_secs_f32(), [size.width.into(), size.height.into()])
            })
            .size_full(),
        )
    }
}

fn main() {
    gpui_platform::application().run(|cx: &mut App| {
        let effect = Effect::fragment(PLASMA).expect("the shader compiles");
        // Compile the backend code before the first frame needs it.
        effect.prewarm();
        cx.open_window(WindowOptions::default(), move |_, cx| {
            cx.new(|_| Plasma { surface: effect.surface(), start: Instant::now() })
        })
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}
