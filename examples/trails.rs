//! A multipass effect: instanced particles drawn additively into half floats, a persistent
//! pass that fades last frame's trails and adds this frame's particles (feedback), a
//! half-size blur of the trails, and a composite of both.
//!
//! `cargo run --example trails`

use std::{sync::Arc, time::Instant};

use gpui::{App, AppContext as _, Context, IntoElement, Render, Styled as _, Window, WindowOptions, div, prelude::*};
use gpui_webgl::{Blend, Effect, Format, FrameData, Input, Pass, Program, Stream, Surface, effect_canvas};

const PARTICLES: usize = 400;

const PARTICLE_VS: &str = "attribute vec2 corner;
attribute vec3 seed;
uniform float u_time;
uniform vec2 u_size;
varying vec2 v_corner;
varying vec3 v_colour;
void main() {
    float t = u_time * (0.2 + seed.z * 0.3) + seed.x * 6.283;
    vec2 centre = vec2(sin(t * 1.3 + seed.y * 4.0), cos(t * 0.9 + seed.x * 3.0)) * 0.8;
    vec2 radius = vec2(u_size.y / u_size.x, 1.0) * 0.012;
    v_corner = corner;
    v_colour = 0.5 + 0.5 * cos(vec3(0.0, 2.0, 4.0) + seed.y * 6.283);
    gl_Position = vec4(centre + corner * radius, 0.0, 1.0);
}";

const PARTICLE_FS: &str = "precision mediump float;
varying vec2 v_corner;
varying vec3 v_colour;
void main() {
    float glow = max(0.0, 1.0 - dot(v_corner, v_corner));
    gl_FragColor = vec4(v_colour * glow * glow, glow);
}";

const TRAILS: &str = "precision mediump float;
uniform sampler2D u_last;
uniform sampler2D u_particles;
varying vec2 v_uv;
void main() {
    gl_FragColor = texture2D(u_last, v_uv) * 0.94 + texture2D(u_particles, v_uv);
}";

const BLUR: &str = "precision mediump float;
uniform sampler2D u_src;
uniform vec2 u_texel;
varying vec2 v_uv;
void main() {
    // Gaussian weights, so the glow is round rather than a box.
    vec4 sum = vec4(0.0);
    float total = 0.0;
    for (int i = -4; i <= 4; i++) {
        for (int j = -4; j <= 4; j++) {
            float w = exp(-float(i * i + j * j) / 8.0);
            sum += texture2D(u_src, v_uv + vec2(float(i), float(j)) * u_texel) * w;
            total += w;
        }
    }
    gl_FragColor = sum / total;
}";

const COMPOSITE: &str = "precision mediump float;
uniform sampler2D u_trails;
uniform sampler2D u_glow;
varying vec2 v_uv;
void main() {
    vec3 c = texture2D(u_trails, v_uv).rgb + texture2D(u_glow, v_uv).rgb * 1.5;
    gl_FragColor = vec4(c / (1.0 + c), 1.0);
}";

pub fn effect() -> anyhow::Result<Arc<Effect>> {
    let corners = Stream { widths: vec![2], data: vec![-1., -1., 1., -1., -1., 1., 1., 1.], per_instance: false };
    let seeds = Stream {
        widths: vec![3],
        data: (0..PARTICLES * 3).map(|i| ((i as f32 * 12.9898).sin() * 43758.547).fract().abs()).collect(),
        per_instance: true,
    };
    Effect::new()
        .pass(
            "particles",
            Pass::new(Program::glsl(PARTICLE_VS, PARTICLE_FS)?)
                .geometry(vec![corners, seeds])
                .format(Format::Rgba16Float)
                .blend(Blend::Additive),
        )
        .pass(
            "trails",
            Pass::new(Program::fragment(TRAILS)?)
                .input("u_last", Input::previous("trails"))
                .input("u_particles", Input::pass("particles"))
                .format(Format::Rgba16Float)
                .persistent()
                .clear(Some([0.; 4])),
        )
        .pass("glow", Pass::new(Program::fragment(BLUR)?).input("u_src", Input::pass("trails")).scale(0.5))
        .pass(
            "composite",
            Pass::new(Program::fragment(COMPOSITE)?)
                .input("u_trails", Input::pass("trails"))
                .input("u_glow", Input::pass("glow")),
        )
        .build()
}

/// The particles at `time` seconds, on a canvas of `size`.
pub fn frame(effect: &Arc<Effect>, time: f32, [w, h]: [f32; 2]) -> FrameData {
    effect.frame().values(&[("u_time", &[time]), ("u_size", &[w, h]), ("u_texel", &[2. / w, 2. / h])])
}

struct Trails {
    surface: Surface,
    start: Instant,
}

impl Render for Trails {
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
        let effect = effect().expect("the effect builds");
        effect.prewarm();
        cx.open_window(WindowOptions::default(), move |_, cx| {
            cx.new(|_| Trails { surface: effect.surface(), start: Instant::now() })
        })
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}
