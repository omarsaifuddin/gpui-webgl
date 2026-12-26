//! `plasma` and `trails`, and small effects that isolate what they rely on, on every backend
//! this platform has, drawn the way GPUI's renderers draw them: a window's surfaces recorded
//! one after another, then submitted together.

use std::{collections::HashSet, hash::Hash, sync::Arc};

use image::{Rgba, RgbaImage};

use crate::{
    Blend, Draw, Effect, Filter, Format, FrameData, Image, ImageData, Input, Pass, Program, Read, Snapshot, Stream, Surface,
};

#[allow(dead_code)]
#[path = "../../examples/plasma.rs"]
mod plasma;
#[allow(dead_code)]
#[path = "../../examples/trails.rs"]
mod trails;

/// A backend's device.
pub(super) trait Gpu: Sized {
    /// The texture a surface was drawn into.
    type Output;
    /// Tells one texture from another.
    type Texture: Eq + Hash;

    /// `None` where the machine has no such device.
    fn new() -> Option<Self>;

    /// Draws a GPUI frame with these surfaces in it, in order.
    fn draw(&self, frames: &[Arc<Snapshot>]) -> Vec<Self::Output>;

    /// Records such a frame and drops it, as GPUI does when it can't record the rest of it.
    /// False where commands run as they're given, so there's nothing to drop.
    fn abandon(&self, _frames: &[Arc<Snapshot>]) -> bool {
        false
    }

    fn read(&self, output: &Self::Output) -> Vec<[u8; 4]>;

    /// Fills `output` with [`SCRIBBLE`], which is still there later if it isn't drawn again.
    fn scribble(&self, output: &Self::Output);

    /// The textures `surface` draws into.
    fn textures(&self, surface: &Surface) -> HashSet<Self::Texture>;

    fn draw_one(&self, frame: &Arc<Snapshot>) -> Self::Output {
        self.draw(std::slice::from_ref(frame)).remove(0)
    }

    /// Draws `frame` and reads it back.
    fn picture(&self, frame: &Arc<Snapshot>) -> Vec<[u8; 4]> {
        self.read(&self.draw_one(frame))
    }

    /// Whether `output` still holds the scribble.
    fn untouched(&self, output: &Self::Output) -> bool {
        self.read(output).iter().all(|texel| *texel == SCRIBBLE)
    }
}

/// A colour none of the effects here draws all over.
pub(super) const SCRIBBLE: [u8; 4] = [255, 0, 255, 255];

/// A half float target's channel as an eight bit one would hold it.
pub(super) fn half_to_byte(h: u16) -> u8 {
    let (sign, exp, frac) = (h >> 15, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    let v = if exp == 0 { frac / 1024. * 2f32.powi(-14) } else { (1. + frac / 1024.) * 2f32.powi(exp - 15) };
    if sign == 1 { 0 } else { (v.min(1.) * 255.).round() as u8 }
}

fn run<G: Gpu>(test: fn(&G)) {
    if let Some(gpu) = G::new() {
        test(&gpu);
    }
}

/// Makes each of these a test on each backend.
macro_rules! on_every_backend {
    ($($test:ident),* $(,)?) => {
        #[cfg(target_os = "windows")]
        mod d3d11 {
            $(#[test] fn $test() { super::run(super::$test::<crate::backend::d3d11::tests::Direct3D>) })*
        }
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        mod wgpu {
            $(#[test] fn $test() { super::run(super::$test::<crate::backend::wgpu::tests::Wgpu>) })*
        }
        #[cfg(target_os = "macos")]
        mod metal {
            $(#[test] fn $test() { super::run(super::$test::<crate::backend::metal::tests::Metal>) })*
        }
    };
}

on_every_backend! {
    plasma_follows_its_formula,
    plasma_is_drawn_once_while_nothing_changes,
    plasma_is_drawn_again_when_its_time_or_size_changes,
    trails_match_a_simulation,
    trails_move_on_once_however_often_a_frame_is_presented,
    trails_painted_again_at_the_same_time_still_move_on,
    trails_outlive_a_resize,
    canvases_of_trails_do_not_disturb_each_other,
    canvases_of_trails_share_what_only_one_frame_needs,
    whatever_a_frame_changes_is_drawn,
    a_new_picture_is_never_taken_for_the_last_one,
    texels_read_in_two_ways_are_two_pictures,
    multi_draws_share_image_slots_and_override_one_sampler,
    a_canvas_reading_another_is_drawn_again_when_that_one_is,
    passes_nothing_reads_are_left_out,
    a_persistent_pass_nobody_reads_back_takes_one_texture,
    dynamic_streams_replace_instances_and_partial_vertices,
    frames_gpui_drops_are_drawn_later,
    frames_gpui_drops_are_not_read,
    random_effects_match_a_model,
}

pub(super) const SIZE: [u32; 2] = [48, 32];

const SOLID: &str = "precision mediump float;
uniform vec4 u_colour;
void main() { gl_FragColor = u_colour; }";

const COPY: &str = "precision mediump float;
uniform sampler2D u_src;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_src, v_uv); }";

fn close(got: [u8; 4], want: [u8; 4], tolerance: u8) -> bool {
    got.iter().zip(want).all(|(g, w)| g.abs_diff(w) <= tolerance)
}

#[track_caller]
fn assert_all(texels: &[[u8; 4]], want: [u8; 4]) {
    assert!(texels.iter().all(|t| close(*t, want, 2)), "{:?} isn't {want:?}", texels[0]);
}

// Plasma: one pass, its picture all in its uniforms.

pub(super) fn plasma_canvas() -> Surface {
    Effect::fragment(plasma::PLASMA).unwrap().surface()
}

pub(super) fn plasma_frame(surface: &Surface, size: [u32; 2], time: f32) -> Arc<Snapshot> {
    surface.snapshot(size, plasma::frame(surface.effect(), time, size.map(|v| v as f32))).unwrap()
}

/// Checks a canvas against `plasma`'s formula worked out on the CPU.
#[track_caller]
pub(super) fn assert_plasma(texels: &[[u8; 4]], [w, h]: [u32; 2], time: f32) {
    assert_eq!(texels.len() as u32, w * h);
    for (i, got) in texels.iter().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        let px = ((x as f32 + 0.5) / w as f32 - 0.5) * (w as f32 / h as f32) * 6.;
        let py = ((y as f32 + 0.5) / h as f32 - 0.5) * 6.;
        let v = (px + time).sin() + (py + time * 0.7).sin() + (px + py + time * 0.5).sin() + (px.hypot(py) * 1.5 - time).sin();
        let channel = |phase: f32| ((0.5 + 0.5 * (phase + v * 1.2).cos()) * 255.).round() as u8;
        let want = [channel(0.), channel(2.1), channel(4.2), 255];
        assert!(close(*got, want, 2), "at ({x}, {y}) of {w} x {h}, {time} s: {got:?} isn't {want:?}");
    }
}

fn plasma_follows_its_formula<G: Gpu>(gpu: &G) {
    let surface = plasma_canvas();
    for (size, time) in [([48, 32], 0.), ([97, 41], 1.25), ([31, 120], 40.)] {
        assert_plasma(&gpu.picture(&plasma_frame(&surface, size, time)), size, time);
    }
}

fn plasma_is_drawn_once_while_nothing_changes<G: Gpu>(gpu: &G) {
    let surface = plasma_canvas();
    let frame = plasma_frame(&surface, SIZE, 2.);
    gpu.scribble(&gpu.draw_one(&frame));
    // GPUI presents a scene again; a view painted again gives the same values in a new frame.
    for again in [frame, plasma_frame(&surface, SIZE, 2.), plasma_frame(&surface, SIZE, 2.)] {
        assert!(gpu.untouched(&gpu.draw_one(&again)), "drawn again though nothing changed");
    }
}

fn plasma_is_drawn_again_when_its_time_or_size_changes<G: Gpu>(gpu: &G) {
    let surface = plasma_canvas();
    // One change at a time, the last two back to what was drawn before.
    for (size, time) in [([40, 24], 0.5), ([40, 24], 0.75), ([40, 40], 0.75), ([40, 24], 0.75), ([40, 24], 0.5)] {
        let output = gpu.draw_one(&plasma_frame(&surface, size, time));
        assert_plasma(&gpu.read(&output), size, time);
        gpu.scribble(&output);
    }
}

// Trails: particles, feedback, a half-size glow and a composite.

pub(super) fn trails_canvas() -> Surface {
    trails::effect().unwrap().surface()
}

pub(super) fn trails_frame(surface: &Surface, size: [u32; 2], time: f32) -> Arc<Snapshot> {
    surface.snapshot(size, trails::frame(surface.effect(), time, size.map(|v| v as f32))).unwrap()
}

/// The last picture of a new canvas painted at each of these times, each frame presented as
/// often as it says.
fn trails_after<G: Gpu>(gpu: &G, effect: &Arc<Effect>, frames: &[(f32, usize)]) -> Vec<[u8; 4]> {
    let surface = effect.surface();
    let mut last = None;
    for &(time, times) in frames {
        let frame = trails_frame(&surface, SIZE, time);
        for _ in 0..times {
            last = Some(gpu.draw_one(&frame));
        }
    }
    gpu.read(&last.unwrap())
}

/// How much light a picture has in it.
fn light(texels: &[[u8; 4]]) -> u64 {
    texels.iter().flat_map(|t| &t[..3]).map(|c| *c as u64).sum()
}

/// `trails` on the CPU, for a square canvas `n` across painted at each of `times`: what the
/// four shaders do, a texel at a time.
#[allow(clippy::approx_constant)] // 6.283 is what the shader has.
fn simulate_trails(effect: &Effect, times: &[f32], n: usize) -> Vec<[u8; 4]> {
    let seeds = &effect.passes[0].pass.streams[1].data;
    let mut trails = vec![[0f32; 4]; n * n];
    for time in times {
        trails.iter_mut().flatten().for_each(|c| *c *= 0.94);
        for seed in seeds.chunks(3) {
            let t = time * (0.2 + seed[2] * 0.3) + seed[0] * 6.283;
            let centre = [(t * 1.3 + seed[1] * 4.).sin() * 0.8, (t * 0.9 + seed[0] * 3.).cos() * -0.8];
            let [x, y] = centre.map(|c| (c + 1.) * n as f32 / 2.);
            let radius = 0.012 * n as f32 / 2.;
            let colour = [0., 2., 4.].map(|phase: f32| 0.5 + 0.5 * (phase + seed[1] * 6.283).cos());
            for ty in (y - radius) as usize..=(y + radius) as usize {
                for tx in (x - radius) as usize..=(x + radius) as usize {
                    let (dx, dy) = ((tx as f32 + 0.5 - x) / radius, (ty as f32 + 0.5 - y) / radius);
                    let glow = (1. - dx * dx - dy * dy).max(0.);
                    let texel = &mut trails[ty * n + tx];
                    for c in 0..3 {
                        texel[c] += colour[c] * glow * glow;
                    }
                    texel[3] += glow;
                }
            }
        }
    }
    let at = |x: isize, y: isize| {
        let clamp = |v: isize| v.clamp(0, n as isize - 1) as usize;
        trails[clamp(y) * n + clamp(x)]
    };
    // Each sample of the glow falls where four texels meet, two texels from the last.
    let half = n / 2;
    let weight = |i: isize, j: isize| (-((i * i + j * j) as f32) / 8.).exp();
    let total: f32 = (-4..=4).flat_map(|i| (-4..=4).map(move |j| (i, j))).map(|(i, j)| weight(i, j)).sum();
    let mut glow = vec![[0f32; 3]; half * half];
    for (at_texel, texel) in glow.iter_mut().enumerate() {
        let (x, y) = ((at_texel % half * 2) as isize, (at_texel / half * 2) as isize);
        for i in -4..=4 {
            for j in -4..=4 {
                let (sx, sy) = (x + 2 * i, y + 2 * j);
                let four = [at(sx, sy), at(sx + 1, sy), at(sx, sy + 1), at(sx + 1, sy + 1)];
                for c in 0..3 {
                    texel[c] += four.iter().map(|t| t[c]).sum::<f32>() / 4. * weight(i, j) / total;
                }
            }
        }
        // Its target is eight bits a channel.
        *texel = texel.map(|c| (c.min(1.) * 255.).round() / 255.);
    }
    let glow_at = |x: usize, y: usize, c: usize| {
        let (gx, gy) = (x as f32 / 2. - 0.25, y as f32 / 2. - 0.25);
        let (fx, fy) = (gx - gx.floor(), gy - gy.floor());
        let read = |dx: isize, dy: isize| {
            let clamp = |v: isize| v.clamp(0, half as isize - 1) as usize;
            glow[clamp(gy.floor() as isize + dy) * half + clamp(gx.floor() as isize + dx)][c]
        };
        (read(0, 0) * (1. - fx) + read(1, 0) * fx) * (1. - fy) + (read(0, 1) * (1. - fx) + read(1, 1) * fx) * fy
    };
    (0..n * n)
        .map(|i| {
            let channel = |c: usize| {
                let v = trails[i][c] + glow_at(i % n, i / n, c) * 1.5;
                (v / (1. + v) * 255.).round() as u8
            };
            [channel(0), channel(1), channel(2), 255]
        })
        .collect()
}

fn trails_match_a_simulation<G: Gpu>(gpu: &G) {
    let effect = trails::effect().unwrap();
    let surface = effect.surface();
    let (side, times) = (160, [0., 0.1, 0.25, 0.3, 0.5]);
    let mut got = Vec::new();
    for time in times {
        got = gpu.picture(&trails_frame(&surface, [side; 2], time));
    }
    let want = simulate_trails(&effect, &times, side as usize);
    assert!(light(&want) > 0);
    // A particle is a pixel or two across, so a GPU placing one a little to the side shows.
    let off = got.iter().zip(&want).filter(|(g, w)| !close(**g, **w, 4)).count();
    assert!(off * 1000 <= want.len(), "{off} of {} texels are off", want.len());
}

fn trails_move_on_once_however_often_a_frame_is_presented<G: Gpu>(gpu: &G) {
    let effect = trails::effect().unwrap();
    let once = trails_after(gpu, &effect, &[(0., 1), (0.1, 1), (0.2, 1), (0.3, 1)]);
    let often = trails_after(gpu, &effect, &[(0., 2), (0.1, 1), (0.2, 4), (0.3, 3)]);
    assert!(once == often, "presenting a frame again moved the trails on");
}

fn trails_painted_again_at_the_same_time_still_move_on<G: Gpu>(gpu: &G) {
    let effect = trails::effect().unwrap();
    // The particles stay put, so their light builds up.
    let once = light(&trails_after(gpu, &effect, &[(1., 1)]));
    let thrice = light(&trails_after(gpu, &effect, &[(1., 1); 3]));
    assert!(thrice > once * 3 / 2, "{once} grew only to {thrice}");
}

fn trails_outlive_a_resize<G: Gpu>(gpu: &G) {
    let surface = trails_canvas();
    for _ in 0..8 {
        gpu.draw_one(&trails_frame(&surface, [64, 64], 0.));
    }
    // One frame at another size, its particles elsewhere: most of the light is old.
    let resized = light(&gpu.picture(&trails_frame(&surface, [48, 80], 5.)));
    let new = light(&gpu.picture(&trails_frame(&trails_canvas(), [48, 80], 5.)));
    assert!(resized > new * 2, "{resized}, and {new} on a new canvas");
}

fn canvases_of_trails_do_not_disturb_each_other<G: Gpu>(gpu: &G) {
    let effect = trails::effect().unwrap();
    // Two of one size, painted at different times, and one of another size.
    let canvases = [([48, 32], 0.), ([48, 32], 10.), ([32, 48], 20.)];
    let frame = |surface: &Surface, (size, start): ([u32; 2], f32), step: u32| trails_frame(surface, size, start + step as f32 / 10.);
    let alone = canvases.map(|canvas| {
        let surface = effect.surface();
        (0..5).for_each(|step| drop(gpu.draw_one(&frame(&surface, canvas, step))));
        gpu.picture(&frame(&surface, canvas, 5))
    });
    assert!(alone[0] != alone[1], "the canvases have to differ to show a mix-up");
    let surfaces = canvases.map(|_| effect.surface());
    let mut together = Vec::new();
    for step in 0..6 {
        let frames: Vec<_> = surfaces.iter().zip(canvases).map(|(surface, canvas)| frame(surface, canvas, step)).collect();
        together = gpu.draw(&frames);
    }
    for (i, (output, alone)) in together.iter().zip(&alone).enumerate() {
        assert!(gpu.read(output) == *alone, "canvas {i} differs from the same canvas drawn alone");
    }
}

fn canvases_of_trails_share_what_only_one_frame_needs<G: Gpu>(gpu: &G) {
    let effect = trails::effect().unwrap();
    let canvases: Vec<_> = (0..5).map(|_| effect.surface()).collect();
    // Twice: the trails take their second texture in the second frame.
    for time in [0., 0.1] {
        gpu.draw(&canvases.iter().map(|c| trails_frame(c, SIZE, time)).collect::<Vec<_>>());
    }
    let all: HashSet<_> = canvases.iter().flat_map(|c| gpu.textures(c)).collect();
    // One of particles and one of glow; two of trails and a composite for each canvas.
    assert_eq!(all.len(), 2 + 3 * canvases.len());
}

// What the two rely on, a piece at a time.

fn whatever_a_frame_changes_is_drawn<G: Gpu>(gpu: &G) {
    let program = Program::glsl(
        "attribute vec2 position;
attribute float shade;
varying vec2 v_uv;
varying float v_shade;
void main() { v_uv = position * 0.5 + 0.5; v_shade = shade; gl_Position = vec4(position, 0.0, 1.0); }",
        "precision mediump float;
uniform vec4 u_colour;
uniform sampler2D u_src;
varying vec2 v_uv;
varying float v_shade;
void main() { gl_FragColor = texture2D(u_src, v_uv) * u_colour * v_shade; }",
    );
    let shades = Stream { widths: vec![1], data: vec![0.5, 0.75], per_instance: true };
    let pass = Pass::new(program.unwrap()).geometry(vec![Stream::quad(), shades]).input("u_src", Input::image("src"));
    let effect = Effect::new().pass("main", pass).build().unwrap();
    let picture = Arc::new(RgbaImage::from_fn(2, 2, |x, y| Rgba([200, x as u8 * 90, y as u8 * 90, 255])));
    let show = |image| effect.frame().values(&[("u_colour", &[1., 0.5, 0.25, 1.])]).image("src", image);
    let frame = || show(Image::rgba(picture.clone(), 1));
    let draws = |draws: Vec<Draw>| frame().draws("main", draws).unwrap();
    let faded = |k| draws(vec![Draw::new().blend(Blend::Constant).constant(k)]);
    let half = vec![-1., -1., 0., -1., -1., 1., 0., 1.];
    let changes = [
        ("a uniform", frame(), frame().values(&[("u_colour", &[1.; 4])])),
        ("the instances", frame(), frame().instances("main", 1).unwrap()),
        ("the vertices", frame(), frame().vertices("main", half).unwrap()),
        ("a picture", frame(), show(Image::rgba(Arc::new((*picture).clone()), 1))),
        ("a picture's stamp", frame(), show(Image::rgba(picture.clone(), 2))),
        ("a picture's row order", frame(), show(Image::rgba(picture.clone(), 1).flip_y())),
        ("a picture's channel order", frame(), show(Image::bgra(picture.clone(), 1))),
        ("the number of draws", draws(vec![Draw::new()]), draws(vec![Draw::new(); 2])),
        ("a draw's viewport", draws(vec![Draw::new()]), draws(vec![Draw::new().viewport([0., 0., 8., 8.])])),
        ("a draw's blend", draws(vec![Draw::new()]), draws(vec![Draw::new().blend(Blend::Additive)])),
        ("a draw's constant", faded(0.25), faded(0.5)),
    ];
    for (what, before, after) in changes {
        let surface = effect.surface();
        gpu.scribble(&gpu.draw_one(&surface.snapshot(SIZE, before).unwrap()));
        let output = gpu.draw_one(&surface.snapshot(SIZE, after).unwrap());
        assert!(!gpu.untouched(&output), "{what} changed, and the last frame was kept");
    }
}

/// Shows an image as it is.
fn show_effect() -> Arc<Effect> {
    let pass = Pass::new(Program::fragment(COPY).unwrap()).input("u_src", Input::image("src")).filter(Filter::Nearest);
    Effect::new().pass("show", pass).build().unwrap()
}

fn a_new_picture_is_never_taken_for_the_last_one<G: Gpu>(gpu: &G) {
    let effect = show_effect();
    let (surface, other) = (effect.surface(), effect.surface());
    let draw = |surface: &Surface, picture: &Arc<RgbaImage>| {
        gpu.draw_one(&surface.snapshot([4, 4], effect.frame().image("src", Image::rgba(picture.clone(), 1))).unwrap())
    };
    let still = Arc::new(RgbaImage::new(2, 2));
    let mut last = std::ptr::null();
    for i in 0..10u8 {
        // All have one stamp. One of so many would be where the last was, were its place free.
        let colour = [i * 25, 255 - i * 25, 0, 255];
        let many: Vec<_> = (0..4000).map(|_| Arc::new(RgbaImage::from_pixel(2, 2, Rgba(colour)))).collect();
        let picture = many.iter().find(|p| Arc::as_ptr(p) == last).unwrap_or(&many[0]).clone();
        last = Arc::as_ptr(&picture);
        drop(many);
        assert_all(&gpu.read(&draw(&surface, &picture)), colour);
        drop(picture);
        // Another canvas's frame lets go of its upload.
        draw(&other, &still);
    }
}

fn texels_read_in_two_ways_are_two_pictures<G: Gpu>(gpu: &G) {
    let effect = show_effect();
    let surface = effect.surface();
    let show = |image| gpu.picture(&surface.snapshot([2, 2], effect.frame().image("src", image)).unwrap());
    let pixels = Arc::new(RgbaImage::from_pixel(2, 2, Rgba([255, 128, 0, 255])));
    assert_all(&show(Image::rgba(pixels.clone(), 1)), [255, 128, 0, 255]);
    assert_all(&show(Image::bgra(pixels, 1)), [0, 128, 255, 255]);
    let values = Arc::new(vec![0., 1.]);
    let red = |texels: Vec<[u8; 4]>| texels.iter().map(|t| t[0]).collect::<Vec<_>>();
    assert_eq!(red(show(Image::float(2, 1, 1, values.clone(), 1).unwrap())), [0, 255, 0, 255]);
    assert_eq!(red(show(Image::float(1, 2, 1, values, 1).unwrap())), [0, 0, 255, 255]);
}

fn multi_draws_share_image_slots_and_override_one_sampler<G: Gpu>(gpu: &G) {
    let shader = "precision mediump float;
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform float weight;
varying vec2 v_uv;
void main() { gl_FragColor = mix(texture2D(u_a, v_uv), texture2D(u_b, v_uv), weight); }";
    let pass = Pass::new(Program::fragment(shader).unwrap())
        .input("u_a", Input::image("base"))
        .input("u_b", Input::image("base"));
    let effect = Effect::new().pass("mix", pass).build().unwrap();
    let slot = effect.image_slot("base").unwrap();
    assert!(effect.image_slot("u_a").is_none());
    let solid = |rgba| Image::rgba(Arc::new(RgbaImage::from_pixel(1, 1, Rgba(rgba))), 1);
    let red = solid([255, 0, 0, 255]);
    let blue = solid([0, 0, 255, 255]);
    let draw = |x, weight| Draw::new().viewport([x, 0., 2., 2.]).values(&[("weight", &[weight])]);
    let frame = effect.frame()
        .image("base", blue.clone())
        .set_image(slot, red.clone())
        .draws("mix", [
            draw(0., 1.),
            draw(2., 0.5).image("u_b", red).image("u_b", blue),
        ]).unwrap();
    let pixels = gpu.picture(&effect.surface().snapshot([4, 2], frame).unwrap());
    assert_eq!(pixels.len(), 8);
    for row in pixels.as_chunks::<4>().0 {
        assert_all(&row[..2], [255, 0, 0, 255]);
        assert_all(&row[2..], [128, 0, 128, 255]);
    }
}

fn a_canvas_reading_another_is_drawn_again_when_that_one_is<G: Gpu>(gpu: &G) {
    let (source, effect) = (plasma_canvas(), show_effect());
    let reader = effect.surface();
    let reading = reader.snapshot(SIZE, effect.frame().image("src", Image::surface(&source))).unwrap();
    let shown = plasma_frame(&source, SIZE, 1.);
    let first = gpu.draw(&[shown.clone(), reading.clone()]);
    assert_plasma(&gpu.read(&first[1]), SIZE, 1.);
    gpu.scribble(&first[1]);
    let again = gpu.draw(&[shown, reading.clone()]);
    assert!(gpu.untouched(&again[1]), "drawn again though neither changed");
    // Its own frame is the same one still.
    let moved = gpu.draw(&[plasma_frame(&source, SIZE, 2.), reading]);
    assert_plasma(&gpu.read(&moved[1]), SIZE, 2.);
}

/// Shows a scene through a blur, unless a frame covers it: then nothing reads either.
pub(super) fn covered_canvas() -> Surface {
    let copy = Arc::new(Program::fragment(COPY).unwrap());
    let effect = Effect::new()
        .pass("scene", Pass::new(copy.clone()).input("u_src", Input::image("scene")))
        .pass("blur", Pass::new(copy.clone()).input("u_src", Input::pass("scene")).scale(0.5))
        .pass("show", Pass::new(copy).input("u_src", Input::pass("blur")));
    effect.build().unwrap().surface()
}

/// A frame of it, its scene all of one colour.
pub(super) fn covered_frame(surface: &Surface, scene: [u8; 4], cover: Option<&Arc<RgbaImage>>) -> Arc<Snapshot> {
    let scene = Image::rgba(Arc::new(RgbaImage::from_pixel(1, 1, Rgba(scene))), 1);
    let show = cover.map_or(Draw::new(), |cover| Draw::new().image("u_src", Image::rgba(cover.clone(), 1)));
    surface.snapshot(SIZE, surface.effect().frame().image("scene", scene).draws("show", [show]).unwrap()).unwrap()
}

fn passes_nothing_reads_are_left_out<G: Gpu>(gpu: &G) {
    let [red, green, blue] = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
    let surface = covered_canvas();
    let cover = Arc::new(RgbaImage::from_pixel(1, 1, Rgba(blue)));
    for _ in 0..2 {
        assert_all(&gpu.picture(&covered_frame(&surface, green, Some(&cover))), blue);
        assert_eq!(gpu.textures(&surface).len(), 1, "only what's shown");
        assert_all(&gpu.picture(&covered_frame(&surface, green, None)), green);
        assert_eq!(gpu.textures(&surface).len(), 3);
    }
    gpu.scribble(&gpu.draw_one(&covered_frame(&surface, green, Some(&cover))));
    let again = gpu.draw_one(&covered_frame(&surface, red, Some(&cover)));
    assert!(gpu.untouched(&again), "drawn again for a scene that doesn't show");
}

fn a_persistent_pass_nobody_reads_back_takes_one_texture<G: Gpu>(gpu: &G) {
    let pass = Pass::new(Program::fragment(SOLID).unwrap()).persistent().blend(Blend::Additive);
    let effect = Effect::new().pass("sum", pass).build().unwrap();
    let surface = effect.surface();
    let frame = |size| surface.snapshot(size, effect.frame().values(&[("u_colour", &[0.25; 4])])).unwrap();
    // It draws over its last frame, and starts clear at another size.
    for (size, want) in [([4, 4], 64), ([4, 4], 128), ([4, 4], 191), ([6, 4], 64), ([6, 4], 128)] {
        assert_all(&gpu.picture(&frame(size)), [want; 4]);
        assert_eq!(gpu.textures(&surface).len(), 1);
    }
}

fn dynamic_streams_replace_instances_and_partial_vertices<G: Gpu>(gpu: &G) {
    // Stream 0: static quad; stream 1: dynamic per-instance shades (capacity 4).
    let vs = "attribute vec2 position;
attribute float shade;
varying float v_shade;
void main() { v_shade = shade; gl_Position = vec4(position, 0.0, 1.0); }";
    let fs = "precision mediump float;
varying float v_shade;
void main() { gl_FragColor = vec4(v_shade, 0.0, 0.0, 1.0); }";
    let pass = Pass::new(Program::glsl(vs, fs).unwrap())
        .geometry(vec![Stream::quad(), Stream { widths: vec![1], data: vec![0.; 4], per_instance: true }])
        .format(Format::Rgba16Float)
        .blend(Blend::Additive);
    let instanced = Effect::new().pass("sum", pass).build().unwrap();
    let surface = instanced.surface();
    // First 2 instances (0.25 + 0.5 = 0.75 -> 191), then 3 instances (3 * 0.2 = 0.6 -> 153) in the same buffer.
    let two = surface.snapshot([2, 2], instanced.frame().stream_vertices("sum", 1, vec![0.25, 0.5]).unwrap()).unwrap();
    assert_all(&gpu.picture(&two), [191, 0, 0, 255]);
    let three = surface.snapshot([2, 2], instanced.frame().stream_vertices("sum", 1, vec![0.2, 0.2, 0.2]).unwrap()).unwrap();
    assert_all(&gpu.picture(&three), [153, 0, 0, 255]);

    // Partial per-vertex stream: capacity for 2 triangles (6 vertices), drawing 1 triangle first, then 2.
    let mesh_vs = "attribute vec2 position;\nvoid main() { gl_Position = vec4(position, 0.0, 1.0); }";
    let mesh_fs = "precision mediump float;\nvoid main() { gl_FragColor = vec4(1.0); }";
    let mesh_pass = Pass::new(Program::glsl(mesh_vs, mesh_fs).unwrap())
        .geometry(vec![Stream { widths: vec![2], data: vec![0.; 12], per_instance: false }])
        .topology(crate::Topology::TriangleList);
    let mesh = Effect::new().pass("mesh", mesh_pass).build().unwrap();
    let mesh_surface = mesh.surface();
    let left_tri = vec![-1., -1., 0., -1., -1., 1.];
    let both_tris = vec![-1., -1., 0., -1., -1., 1., 0., -1., 1., -1., 1., 1.];
    let one_tri = gpu.picture(&mesh_surface.snapshot([4, 4], mesh.frame().vertices("mesh", left_tri).unwrap()).unwrap());
    assert!(close(one_tri[12], [255; 4], 2) && close(one_tri[15], [0; 4], 2));
    let two_tris = gpu.picture(&mesh_surface.snapshot([4, 4], mesh.frame().vertices("mesh", both_tris).unwrap()).unwrap());
    assert!(close(two_tris[12], [255; 4], 2) && close(two_tris[15], [255; 4], 2));
}

fn frames_gpui_drops_are_drawn_later<G: Gpu>(gpu: &G) {
    let surface = plasma_canvas();
    let frame = plasma_frame(&surface, SIZE, 3.);
    if !gpu.abandon(std::slice::from_ref(&frame)) {
        return;
    }
    assert_plasma(&gpu.picture(&frame), SIZE, 3.);

    let effect = trails::effect().unwrap();
    let want = trails_after(gpu, &effect, &[(0., 1), (0.1, 1), (0.2, 1)]);
    // The first frame of a canvas is dropped once, a later one twice, another three times.
    let surface = effect.surface();
    let mut last = None;
    for (time, dropped) in [(0., 1), (0.1, 2), (0.2, 3)] {
        let frame = trails_frame(&surface, SIZE, time);
        gpu.abandon(std::slice::from_ref(&frame));
        for _ in 1..dropped {
            gpu.abandon(&[trails_frame(&surface, SIZE, 9.)]);
        }
        last = Some(gpu.draw_one(&frame));
    }
    assert!(gpu.read(&last.unwrap()) == want, "the dropped frames left their mark");
}

fn frames_gpui_drops_are_not_read<G: Gpu>(gpu: &G) {
    // A quarter more light each frame, over its last one.
    let add = "precision mediump float;
uniform sampler2D u_last;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_last, v_uv) + 0.25; }";
    let sum = Pass::new(Program::fragment(add).unwrap()).input("u_last", Input::previous("sum")).persistent().clear(Some([0.; 4]));
    let source = Effect::new().pass("sum", sum).build().unwrap().surface();
    let brighter = || source.snapshot([4, 4], source.effect().frame()).unwrap();
    for want in [64, 128] {
        assert_all(&gpu.picture(&brighter()), [want; 4]);
    }
    gpu.abandon(&[brighter()]);
    // Painted without its source, the reader finds the last frame that was drawn.
    let reader = show_effect().surface();
    let reading = reader.snapshot([4, 4], reader.effect().frame().image("src", Image::surface(&source))).unwrap();
    assert_all(&gpu.picture(&reading), [128; 4]);
}

// What the backends share, with numbers for targets.

#[test]
fn a_frame_after_one_that_failed_is_drawn() {
    let surface = plasma_canvas();
    let mut canvas = super::Canvas::<u32>::default();
    let (good, bad) = (plasma_frame(&surface, SIZE, 1.), plasma_frame(&surface, SIZE, 2.));
    let now = canvas.changed(&good).unwrap();
    canvas.drew(&good, now);
    assert!(canvas.changed(&good).is_none());
    // It fails somewhere between `changed` and `drew`, whatever it has drawn by then.
    assert!(canvas.changed(&bad).is_some());
    assert!(canvas.changed(&good).is_some());
}

#[test]
fn shared_targets_go_with_the_last_canvas_of_their_size() {
    let effect = trails::effect().unwrap();
    let (mut shared, mut made) = (super::Shared::default(), 0);
    let mut canvases = [(); 2].map(|_| (effect.surface(), super::Canvas::<u32>::default()));
    for step in 0..20 {
        for (surface, canvas) in &mut canvases {
            // A new size each time, and half of it.
            let frame = trails_frame(surface, [SIZE[0] + 2 * step, SIZE[1]], 0.);
            let now = canvas.changed(&frame).unwrap();
            for (i, pass) in frame.packed.passes.iter().enumerate() {
                let make = || {
                    made += 1;
                    Ok(made)
                };
                canvas.target(&effect, i, pass.size, &mut shared, make).unwrap();
            }
            canvas.drew(&frame, now);
            // Particles and a glow, at this size and the one before.
            assert!(shared.0.len() <= 4, "{} targets kept track of", shared.0.len());
        }
    }
    // Those two between the canvases, and each one's own trails and composite.
    assert_eq!(made, 20 * (2 + 2 * 2));
}

// Through GPUI's own renderers, which each backend's tests hand in.

/// What GPUI draws of a window `side` pixels square with `source` painted all over it.
pub(super) fn scene(source: gpui::SurfaceSource, side: u32) -> gpui::Scene {
    use gpui::{AlphaMode, Bounds, ContentMask, Corners, PaintSurface, ScaledPixels, Scene, point, size};
    let side = ScaledPixels(side as f32);
    let bounds = Bounds { origin: point(ScaledPixels(0.), ScaledPixels(0.)), size: size(side, side) };
    let mut scene = Scene::default();
    scene.insert_primitive(PaintSurface {
        order: 0,
        bounds,
        content_mask: ContentMask { bounds },
        corner_radii: Corners::default(),
        opacity: 1.,
        alpha_mode: AlphaMode::Straight,
        source,
    });
    scene.finish();
    scene
}

/// A window 64 pixels square that `present`s one canvas a frame, again and again when nothing
/// in it changes: that shows each frame of `plasma` as it is, and moves `trails` on only once.
pub(super) fn a_window_presents_its_frames_again(mut present: impl FnMut(&Arc<Snapshot>) -> RgbaImage) {
    let size = [64, 64];
    let surface = plasma_canvas();
    for time in [1., 2.] {
        let frame = plasma_frame(&surface, size, time);
        for _ in 0..3 {
            let shown: Vec<[u8; 4]> = present(&frame).pixels().map(|p| p.0).collect();
            assert_plasma(&shown, size, time);
        }
    }
    let effect = trails::effect().unwrap();
    let mut last = |times: usize| {
        let surface = effect.surface();
        let mut shown = RgbaImage::default();
        for step in 0..5 {
            let frame = trails_frame(&surface, size, step as f32 / 10.);
            (0..times).for_each(|_| shown = present(&frame));
        }
        shown
    };
    let once = last(1);
    assert!(once.pixels().any(|p| p.0[..3] != [0; 3]), "nothing to compare");
    assert!(once == last(3), "presenting a frame again moved the trails on");
}

// Effects put together at random, against a model that keeps none of the backends' shortcuts.

/// Numbers that come out the same each time, so a failing effect can be made again.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn colour(&mut self) -> [f32; 4] {
        std::array::from_fn(|_| self.below(9) as f32 / 32.)
    }
}

/// A canvas on the CPU, for effects whose every target is one colour.
#[derive(Default)]
struct Model {
    /// The size and colour the last frame left each pass.
    passes: Vec<([u32; 2], [f32; 4])>,
    /// How many frames it has drawn.
    version: u64,
    /// The frame it drew last, and the versions of the canvases that one read.
    last: Option<(Arc<Snapshot>, Vec<u64>)>,
}

/// Draws `snapshot` on `canvases[at]` and returns true, unless that's what it drew last.
fn draw_model(canvases: &mut [Model], surfaces: &[Surface], at: usize, snapshot: &Arc<Snapshot>) -> bool {
    let index = |s: &Surface| surfaces.iter().position(|other| Arc::ptr_eq(&s.state, &other.state)).unwrap();
    let effect = snapshot.effect();
    let mut read = Vec::new();
    for image in &snapshot.images {
        if let ImageData::Surface(s) = &image.data {
            read.push(canvases[index(s)].version);
        }
    }
    if canvases[at].last.as_ref().is_some_and(|(last, versions)| Arc::ptr_eq(last, snapshot) && *versions == read) {
        return false;
    }
    let before = std::mem::take(&mut canvases[at].passes);
    let mut now: Vec<([u32; 2], [f32; 4])> = Vec::new();
    // Only a pass that nothing reads, now or later, can be left out of a frame.
    let outlasts = |i: usize| i + 1 == effect.passes.len() || effect.passes[i].pass.clear.is_none() || effect.passes.iter().any(|p| p.reads.contains(&Read::Previous(i)));
    for (i, (p, data)) in effect.passes.iter().zip(snapshot.packed.passes.iter()).enumerate() {
        assert!(data.drawn || !outlasts(i), "pass {i} was left out, but outlasts the frame");
        let mut colour = match (p.pass.clear, before.get(i)) {
            (Some(clear), _) => clear,
            (None, Some((size, held))) if *size == data.size => *held,
            _ => [0.; 4],
        };
        for d in &data.draws {
            let mut out: [f32; 4] = std::array::from_fn(|c| f32::from_bits(snapshot.block(d, 1)[c]));
            for ((read, image), share) in p.reads.iter().zip(snapshot.reads(d)).zip([0.5, 0.25]) {
                let input = match (image, read) {
                    (Some(image), _) => match &snapshot.images[*image].data {
                        ImageData::Rgba8 { pixels, .. } => pixels.get_pixel(0, 0).0.map(|c| c as f32 / 255.),
                        ImageData::Surface(s) => canvases[index(s)].passes.last().map_or([0.; 4], |p| p.1),
                        ImageData::Float { .. } => unreachable!(),
                    },
                    (None, Read::Pass(k)) => {
                        assert!(snapshot.packed.passes[*k].drawn, "pass {k} was left out, but pass {i} reads it");
                        now[*k].1
                    }
                    (None, Read::Previous(k)) => before.get(*k).map_or([0.; 4], |p| p.1),
                    (None, Read::Image(_)) => unreachable!(),
                };
                out = std::array::from_fn(|c| out[c] + input[c] * share);
            }
            colour = if d.blend == Blend::Additive { std::array::from_fn(|c| colour[c] + out[c]) } else { out };
        }
        now.push((data.size, colour));
    }
    canvases[at].passes = now;
    canvases[at].version += 1;
    canvases[at].last = Some((snapshot.clone(), read));
    true
}

/// Draws `snapshot` in a frame that's then dropped: the canvas is as it was, but takes its next
/// frame for a new one, and an output that was to change size is gone.
fn drop_model(canvases: &mut [Model], surfaces: &[Surface], at: usize, snapshot: &Arc<Snapshot>) {
    let before = canvases[at].passes.clone();
    if draw_model(canvases, surfaces, at, snapshot) {
        let output = canvases[at].passes.last().unwrap().0;
        canvases[at].passes = before;
        canvases[at].last = None;
        if let Some(held) = canvases[at].passes.last_mut()
            && held.0 != output
            && !snapshot.effect().passes.last().unwrap().doubled
        {
            held.1 = [0.; 4];
        }
    }
}

/// An effect of up to five passes that read each other, last frames and pictures.
fn random_effect(dice: &mut Dice, programs: &[Arc<Program>; 3]) -> Arc<Effect> {
    let count = 2 + dice.below(4);
    // Some effects keep nothing from one frame to the next, as plasma.
    let keeps = dice.chance(60);
    let persistent: Vec<bool> = (0..count).map(|_| keeps && dice.chance(50)).collect();
    let name = |i: usize| format!("pass{i}");
    let mut builder = Effect::new();
    for i in 0..count {
        let mut inputs: Vec<Input> = (0..i).map(|k| Input::pass(&name(k))).collect();
        inputs.extend((0..count).filter(|k| persistent[*k]).map(|k| Input::previous(&name(k))));
        inputs.push(Input::image("picture"));
        let reads = if i + 1 == count { 1 + dice.below(2) } else { dice.below(3) };
        let mut pass = Pass::new(programs[reads].clone()).format(Format::Rgba16Float);
        for sampler in &["u_a", "u_b"][..reads] {
            pass = pass.input(sampler, inputs[dice.below(inputs.len())].clone());
        }
        if persistent[i] {
            pass = pass.persistent();
        }
        pass = pass.clear((!keeps || dice.chance(60)).then(|| dice.colour()));
        if dice.chance(50) {
            pass = pass.blend(Blend::Additive);
        }
        pass = match dice.below(4) {
            0 => pass.scale(0.5),
            1 => pass.size(3, 2),
            _ => pass,
        };
        builder = builder.pass(&name(i), pass);
    }
    builder.build().unwrap()
}

/// A frame of such an effect, reading `pictures` and the canvases painted before it.
fn random_frame(dice: &mut Dice, effect: &Arc<Effect>, pictures: &[Arc<RgbaImage>], canvases: &[Surface]) -> FrameData {
    let picture = |dice: &mut Dice| Image::rgba(pictures[dice.below(pictures.len())].clone(), 1);
    let mut frame = effect.frame().values(&[("u_add", &dice.colour())]).image("picture", picture(dice));
    for p in &effect.passes {
        if dice.chance(50) {
            continue;
        }
        let mut draws = Vec::new();
        for _ in 0..dice.below(3) {
            let mut draw = Draw::new().values(&[("u_add", &dice.colour())]);
            if dice.chance(30) {
                draw = draw.blend(if dice.chance(50) { Blend::Additive } else { Blend::Replace });
            }
            for sampler in p.pass.program.samplers() {
                if dice.chance(40) {
                    let canvas = !canvases.is_empty() && dice.chance(50);
                    let image = if canvas { Image::surface(&canvases[dice.below(canvases.len())]) } else { picture(dice) };
                    draw = draw.image(sampler, image);
                }
            }
            draws.push(draw);
        }
        frame = frame.draws(&p.name, draws).unwrap();
    }
    frame
}

fn random_effects_match_a_model<G: Gpu>(gpu: &G) {
    let programs = ["", " + texture2D(u_a, v_uv) * 0.5", " + texture2D(u_a, v_uv) * 0.5 + texture2D(u_b, v_uv) * 0.25"].map(|reads| {
        let samplers: String = ["u_a", "u_b"].iter().filter(|s| reads.contains(**s)).map(|s| format!("uniform sampler2D {s};\n")).collect();
        let source = format!("precision highp float;\nuniform vec4 u_add;\n{samplers}varying vec2 v_uv;\nvoid main() {{ gl_FragColor = u_add{reads}; }}");
        Arc::new(Program::fragment(&source).unwrap())
    });
    let pictures = [[255, 0, 0, 255], [0, 128, 0, 64], [32, 64, 96, 128]].map(|c| Arc::new(RgbaImage::from_pixel(2, 2, Rgba(c))));
    for seed in 1..=80 {
        let mut dice = Dice(seed);
        let effect = random_effect(&mut dice, &programs);
        let surfaces: Vec<Surface> = (0..3).map(|_| effect.surface()).collect();
        let mut models: Vec<Model> = (0..3).map(|_| Model::default()).collect();
        let mut last: [Option<(Arc<Snapshot>, u64)>; 3] = Default::default();
        for step in 0..12 {
            let mut painted = Vec::new();
            for i in 0..3 {
                // A new width now and then, never one it had before.
                let size = [4 + step / 5 * 2, 4];
                let paint = |seed: u64| surfaces[i].snapshot(size, random_frame(&mut Dice(seed), &effect, &pictures, &surfaces[..i])).unwrap();
                let (frame, seed) = match (dice.below(6), last[i].take()) {
                    // Presented again, painted again the same, or not in the window this time.
                    (0 | 1, Some(same)) => same,
                    (2, Some((_, seed))) => (paint(seed), seed),
                    (3, kept) => {
                        last[i] = kept;
                        continue;
                    }
                    _ => {
                        let seed = dice.below(1 << 30) as u64;
                        (paint(seed), seed)
                    }
                };
                last[i] = Some((frame.clone(), seed));
                painted.push((i, frame));
            }
            let frames: Vec<_> = painted.iter().map(|(_, frame)| frame.clone()).collect();
            if dice.chance(15) && gpu.abandon(&frames) {
                painted.iter().for_each(|(i, frame)| drop_model(&mut models, &surfaces, *i, frame));
                continue;
            }
            let outputs = gpu.draw(&frames);
            for ((i, frame), output) in painted.iter().zip(&outputs) {
                draw_model(&mut models, &surfaces, *i, frame);
                let want = models[*i].passes.last().unwrap().1.map(|c| (c.clamp(0., 1.) * 255.).round() as u8);
                let got = gpu.read(output);
                assert!(got.iter().all(|t| close(*t, want, 2)), "seed {seed}, step {step}, canvas {i}: {:?} isn't {want:?}", got[0]);
            }
        }
    }
}
