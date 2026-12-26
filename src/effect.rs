//! Multipass effects: named passes, each a [`Program`] drawing into a target of its own, with
//! textures read from earlier passes, from a pass's previous frame (feedback), or from
//! images the application supplies. The last pass is what's painted.
//!
//! An [`Effect`] is immutable and shares its compiled pipelines between canvases; each
//! canvas is a [`Surface`] with its own targets. A frame is snapshotted on paint (uniforms
//! packed, vertex data moved in) so GPUI can replay it, and drawn by the backend of the window
//! it's painted in: Metal, Direct3D 11 or wgpu.

use std::{
    any::Any,
    borrow::Cow,
    collections::HashMap,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context as _, Result, bail, ensure};

use crate::{Program, Uniform};

/// A uniform's value by name: tightly packed floats (array elements one after another).
pub type Value<'a> = (&'a str, &'a [f32]);

/// The vertex shader of fragment-only programs: a quad over the target, `v_uv` from the top
/// left.
pub const QUAD_VERTEX: &str = "attribute vec2 position;
varying vec2 v_uv;
void main() {
  v_uv = position * 0.5 + 0.5;
  v_uv.y = 1.0 - v_uv.y;
  gl_Position = vec4(position, 0.0, 1.0);
}";

impl Program {
    /// A WebGL fragment shader over a quad covering the target, its `v_uv` from the top left.
    pub fn fragment(source: &str) -> Result<Self> {
        Self::glsl(QUAD_VERTEX, source)
    }
}

/// Interleaved float attributes, in the vertex shader's input order.
#[derive(Clone, Debug)]
pub struct Stream {
    /// Components of each attribute in the stream.
    pub widths: Vec<usize>,
    pub data: Vec<f32>,
    /// Advanced per instance rather than per vertex.
    pub per_instance: bool,
}

impl Stream {
    /// A quad over the target, as a triangle strip of `position`s.
    pub fn quad() -> Self {
        Self { widths: vec![2], data: vec![-1., -1., 1., -1., -1., 1., 1., 1.], per_instance: false }
    }

    fn stride(&self) -> usize {
        self.widths.iter().sum()
    }
}

/// A target's pixel format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    /// 8 bits a channel, unsigned normalized.
    Rgba8,
    /// Half floats: for sums beyond 1 (additive particles, bloom).
    Rgba16Float,
}

/// How a pass's output combines with what its target holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Blend {
    /// Overwrite.
    Replace,
    /// Straight alpha over.
    Alpha,
    /// Source alpha for colour and alpha alike, as WebGL's
    /// `blendFunc(SRC_ALPHA, ONE_MINUS_SRC_ALPHA)`: a canvas drawn this way holds colour times
    /// alpha, and alpha squared.
    SrcAlpha,
    /// Premultiplied alpha over.
    Premultiplied,
    /// Sum colour and alpha.
    Additive,
    /// Replace colour, accumulate coverage in alpha (a single-colour mesh whose triangles
    /// overlap).
    Coverage,
    /// A crossfade by the draw's constant k ([`Draw::constant`]): colour src·k + dst·(1 − k),
    /// alpha the source's.
    Constant,
}

/// Texture filtering for a pass's inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Filter {
    Linear,
    Nearest,
}

/// Texture addressing outside 0..1 for a pass's inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Address {
    Clamp,
    Repeat,
    Mirror,
}

/// How a pass's vertices make triangles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Topology {
    TriangleStrip,
    TriangleList,
}

/// A pass's target size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TargetSize {
    /// A fraction of the canvas.
    Scale(f32),
    /// Fixed pixels.
    Fixed(u32, u32),
}

/// What a pass's sampler reads.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    /// An earlier pass's output this frame.
    Pass(String),
    /// A persistent pass's output from the previous frame (feedback; its own included).
    Previous(String),
    /// An image the application supplies with the frame ([`FrameData::image`]).
    Image(String),
}

impl Input {
    pub fn pass(name: &str) -> Self {
        Input::Pass(name.into())
    }
    pub fn previous(name: &str) -> Self {
        Input::Previous(name.into())
    }
    pub fn image(name: &str) -> Self {
        Input::Image(name.into())
    }
}

/// One pass of an [`Effect`].
#[derive(Clone, Debug)]
pub struct Pass {
    pub(crate) program: Arc<Program>,
    pub(crate) streams: Vec<Stream>,
    pub(crate) indices: Option<Vec<u32>>,
    pub(crate) topology: Topology,
    pub(crate) inputs: Vec<(String, Input)>,
    pub(crate) size: TargetSize,
    pub(crate) format: Format,
    pub(crate) blend: Blend,
    pub(crate) clear: Option<[f32; 4]>,
    pub(crate) filter: Filter,
    pub(crate) address: Address,
    pub(crate) persistent: bool,
}

impl Pass {
    /// A pass drawing `program`: over a quad covering its target unless given geometry.
    pub fn new(program: impl Into<Arc<Program>>) -> Self {
        Self {
            program: program.into(),
            streams: Vec::new(),
            indices: None,
            topology: Topology::TriangleStrip,
            inputs: Vec::new(),
            size: TargetSize::Scale(1.),
            format: Format::Rgba8,
            blend: Blend::Replace,
            clear: Some([0.; 4]),
            filter: Filter::Linear,
            address: Address::Clamp,
            persistent: false,
        }
    }

    /// Vertex streams, in the vertex shader's input order.
    pub fn geometry(mut self, streams: Vec<Stream>) -> Self {
        self.streams = streams;
        self
    }

    /// Draws `indices` into the streams' vertices.
    pub fn indexed(mut self, indices: Vec<u32>) -> Self {
        self.indices = Some(indices);
        self
    }

    pub fn topology(mut self, topology: Topology) -> Self {
        self.topology = topology;
        self
    }

    /// Binds the fragment shader's `sampler` to `input`.
    pub fn input(mut self, sampler: &str, input: Input) -> Self {
        self.inputs.push((sampler.into(), input));
        self
    }

    /// The target at a fraction of the canvas.
    pub fn scale(mut self, scale: f32) -> Self {
        self.size = TargetSize::Scale(scale);
        self
    }

    /// The target at a fixed size.
    pub fn size(mut self, width: u32, height: u32) -> Self {
        self.size = TargetSize::Fixed(width, height);
        self
    }

    pub fn format(mut self, format: Format) -> Self {
        self.format = format;
        self
    }

    pub fn blend(mut self, blend: Blend) -> Self {
        self.blend = blend;
        self
    }

    /// The colour the target is cleared to first, or `None` to draw over what it held.
    pub fn clear(mut self, clear: Option<[f32; 4]>) -> Self {
        self.clear = clear;
        self
    }

    pub fn filter(mut self, filter: Filter) -> Self {
        self.filter = filter;
        self
    }

    pub fn address(mut self, address: Address) -> Self {
        self.address = address;
        self
    }

    /// Keeps last frame's output for [`Input::Previous`] (two targets, alternating, if a pass
    /// reads it so). Starts cleared, and draws over the previous frame's output unless told to
    /// clear.
    pub fn persistent(mut self) -> Self {
        self.persistent = true;
        self.clear = None;
        self
    }

    /// Vertices per draw and the most instances, from the streams.
    fn counts(&self) -> Result<(usize, usize)> {
        let (mut vertices, mut instances) = (usize::MAX, usize::MAX);
        for s in &self.streams {
            ensure!(
                !s.widths.is_empty() && s.widths.iter().all(|w| (1..=4).contains(w)),
                "attribute widths must be 1 to 4"
            );
            let stride = s.stride();
            ensure!(!s.data.is_empty() && s.data.len() % stride == 0, "a stream's data isn't whole vertices");
            let n = s.data.len() / stride;
            if s.per_instance {
                instances = instances.min(n);
            } else {
                vertices = vertices.min(n);
            }
        }
        ensure!(vertices != usize::MAX, "a pass needs a per-vertex stream");
        Ok((vertices, if instances == usize::MAX { 1 } else { instances }))
    }
}

impl From<Program> for Pass {
    fn from(program: Program) -> Self {
        Pass::new(program)
    }
}

impl From<Arc<Program>> for Pass {
    fn from(program: Arc<Program>) -> Self {
        Pass::new(program)
    }
}

/// Which uniform a value goes to, resolved once ([`Effect::slot`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slot(usize);

/// An image input resolved once with [`Effect::image_slot`]. Use it with that effect only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageSlot(usize);

/// A built pass: its uniforms by slot, its counts.
#[derive(Debug)]
pub(crate) struct BuiltPass {
    pub name: String,
    pub pass: Pass,
    /// Per stage (vertex, fragment): each uniform and its slot.
    pub uniforms: [Vec<(Slot, Uniform)>; 2],
    pub vertices: usize,
    pub capacity: usize,
    /// Per sampler of the program, in index order: what it reads.
    pub reads: Vec<Read>,
    /// Whether a pass reads its last frame, so it needs two targets.
    pub doubled: bool,
    /// Whether what it draws outlasts the frame: it's doubled, or draws over its last frame.
    pub keeps: bool,
}

/// What a sampler reads, resolved.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Read {
    Pass(usize),
    Previous(usize),
    Image(ImageSlot),
}

/// Passes building an [`Effect`].
#[derive(Default)]
pub struct EffectBuilder {
    passes: Vec<(String, Pass)>,
}

impl EffectBuilder {
    /// Adds a pass named `name`; later passes read it by name.
    pub fn pass(mut self, name: &str, pass: impl Into<Pass>) -> Self {
        self.passes.push((name.into(), pass.into()));
        self
    }

    /// Checks the passes fit together and resolves their uniforms and inputs.
    pub fn build(self) -> Result<Arc<Effect>> {
        Effect::build(self.passes)
    }
}

/// A multipass effect: see the module docs.
pub struct Effect {
    pub(crate) passes: Vec<BuiltPass>,
    slots: HashMap<String, Slot>,
    image_names: Vec<String>,
    /// Backend pipelines, by backend.
    pub(crate) caches: Mutex<HashMap<&'static str, Box<dyn Any + Send>>>,
}

impl std::fmt::Debug for Effect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Effect").field("passes", &self.passes.iter().map(|p| &p.name).collect::<Vec<_>>()).finish()
    }
}

impl Effect {
    /// Starts an effect: add passes, then build.
    #[allow(clippy::new_ret_no_self)]
    pub fn new() -> EffectBuilder {
        EffectBuilder::default()
    }

    /// A one-pass effect over a quad.
    pub fn fragment(source: &str) -> Result<Arc<Self>> {
        Self::new().pass("main", Program::fragment(source)?).build()
    }

    fn build(passes: Vec<(String, Pass)>) -> Result<Arc<Self>> {
        ensure!(!passes.is_empty(), "an effect needs a pass");
        let mut slots: HashMap<String, Slot> = HashMap::new();
        let mut image_names = Vec::new();
        let mut built = Vec::with_capacity(passes.len());
        let names: Vec<&str> = passes.iter().map(|(n, _)| n.as_str()).collect();
        for (i, name) in names.iter().enumerate() {
            ensure!(!names[..i].contains(name), "two passes are named {name}");
        }
        for (index, (name, mut pass)) in passes.iter().cloned().enumerate() {
            let context = || format!("pass {name}");
            let program = pass.program.clone();
            if pass.streams.is_empty() {
                ensure!(
                    program.inputs.len() == 1 && program.inputs[0].components == 2,
                    "pass {name} has no geometry and its vertex shader doesn't take one vec2 position"
                );
                pass.streams = vec![Stream::quad()];
            }
            let widths: Vec<u32> = pass.streams.iter().flat_map(|s| s.widths.iter().map(|w| *w as u32)).collect();
            let wanted: Vec<u32> = program.inputs.iter().map(|i| i.components).collect();
            ensure!(
                widths == wanted,
                "pass {name}: the streams give attributes of {widths:?} components, the vertex shader takes {wanted:?}"
            );
            let (vertices, capacity) = pass.counts().with_context(context)?;
            match pass.size {
                TargetSize::Scale(s) => ensure!(s.is_finite() && s > 0., "pass {name}: invalid target scale {s}"),
                TargetSize::Fixed(w, h) => ensure!(
                    (1..=16384).contains(&w) && (1..=16384).contains(&h),
                    "pass {name}: invalid target size {w}x{h}"
                ),
            }
            if let Some(indices) = &pass.indices {
                ensure!(!indices.is_empty(), "pass {name}: empty index buffer");
                ensure!(
                    indices.iter().all(|&i| (i as usize) < vertices),
                    "pass {name}: an index past its {vertices} vertices"
                );
            }
            let mut reads = Vec::new();
            let samplers = program.samplers();
            for sampler in samplers {
                let input = pass
                    .inputs
                    .iter()
                    .find(|(s, _)| s == sampler)
                    .map(|(_, i)| i.clone())
                    .with_context(|| format!("pass {name}: nothing bound to sampler {sampler}"))?;
                reads.push(match input {
                    Input::Pass(p) => {
                        let at = names[..index]
                            .iter()
                            .position(|n| *n == p)
                            .with_context(|| format!("pass {name} reads {p}, which isn't an earlier pass"))?;
                        Read::Pass(at)
                    }
                    Input::Previous(p) => {
                        let at = names
                            .iter()
                            .position(|n| *n == p)
                            .with_context(|| format!("pass {name} reads the previous frame of {p}, which isn't a pass"))?;
                        ensure!(passes[at].1.persistent, "pass {name} reads the previous frame of {p}, which isn't persistent");
                        Read::Previous(at)
                    }
                    Input::Image(name) => {
                        let index = image_names.iter().position(|n| n == &name).unwrap_or_else(|| {
                            image_names.push(name);
                            image_names.len() - 1
                        });
                        Read::Image(ImageSlot(index))
                    }
                });
            }
            for (sampler, _) in &pass.inputs {
                ensure!(samplers.contains(sampler), "pass {name} binds {sampler}, which its shaders don't sample");
            }
            let mut stage_slots = |uniforms: &[Uniform]| -> Vec<(Slot, Uniform)> {
                uniforms
                    .iter()
                    .map(|u| {
                        let next = Slot(slots.len());
                        (*slots.entry(u.name.clone()).or_insert(next), u.clone())
                    })
                    .collect()
            };
            let uniforms = [stage_slots(&program.vertex.uniforms), stage_slots(&program.fragment.uniforms)];
            built.push(BuiltPass { name, pass, uniforms, vertices, capacity, reads, doubled: false, keeps: false });
        }
        for i in 0..built.len() {
            built[i].doubled = built.iter().any(|p| p.reads.contains(&Read::Previous(i)));
            built[i].keeps = built[i].doubled || built[i].pass.clear.is_none();
        }
        // A uniform shared by name must be the same shape everywhere.
        let mut shapes: HashMap<Slot, (crate::UniformType, Option<u32>)> = HashMap::new();
        for p in &built {
            for (slot, u) in p.uniforms.iter().flatten() {
                let shape = (u.ty, u.count);
                if let Some(other) = shapes.insert(*slot, shape) {
                    ensure!(other == shape, "uniform {} has two shapes: {other:?} and {shape:?}", u.name);
                }
            }
        }
        Ok(Arc::new(Self { passes: built, slots, image_names, caches: Mutex::default() }))
    }

    /// The slot of uniform `name`, to set it without looking it up each frame.
    pub fn slot(&self, name: &str) -> Option<Slot> {
        self.slots.get(name).copied()
    }

    /// Resolve an [`Input::image`] name once for [`FrameData::set_image`].
    pub fn image_slot(&self, name: &str) -> Option<ImageSlot> {
        self.image_names.iter().position(|n| n == name).map(ImageSlot)
    }

    /// A new canvas of this effect, with targets of its own.
    pub fn surface(self: &Arc<Self>) -> Surface {
        Surface { effect: self.clone(), state: Arc::default(), drawn: Arc::default(), last_error: Arc::default() }
    }

    /// Per-frame data for this effect.
    pub fn frame(self: &Arc<Self>) -> FrameData {
        FrameData {
            effect: self.clone(),
            uniform_ranges: vec![None; self.slots.len()],
            uniform_arena: Vec::new(),
            streams: Vec::new(),
            instances: Vec::new(),
            images: Vec::new(),
            draws: Vec::new(),
        }
    }

    pub(crate) fn pass_index(&self, name: &str) -> Result<usize> {
        self.passes.iter().position(|p| p.name == name).with_context(|| format!("no pass named {name}"))
    }

    /// Prepares the backend code that doesn't need a device (HLSL bytecode, Metal source) on
    /// a background thread, so the first draw doesn't compile shaders.
    pub fn prewarm(self: &Arc<Self>) {
        let effect = self.clone();
        std::thread::spawn(move || crate::backend::prewarm(&effect));
    }

    /// Does [`Effect::prewarm`]'s work now, on this thread.
    pub fn prewarm_now(&self) {
        crate::backend::prewarm(self);
    }
}

/// An application-supplied image. Its upload is shared by every surface of the effect and
/// kept while its texels live: an image is known by its texels' `Arc`, and uploaded again
/// when its stamp changes.
#[derive(Clone, Debug)]
pub struct Image {
    pub data: ImageData,
    /// Changes when the data does; equal stamps aren't uploaded again.
    pub stamp: u64,
    /// Uploaded bottom row first, as WebGL's `UNPACK_FLIP_Y_WEBGL` does.
    pub flip_y: bool,
}

/// An image's texels.
#[derive(Clone, Debug)]
pub enum ImageData {
    /// 8-bit RGBA, or BGRA (as GPUI's `RenderImage`s).
    Rgba8 { pixels: Arc<image::RgbaImage>, bgra: bool },
    /// Floats, one or four channels a texel, top row first: uploaded as half floats, which
    /// every backend can filter (sampled values come back in `.r`, or `.rgba`).
    Float { width: u32, height: u32, channels: u32, values: Arc<Vec<f32>> },
    /// Another surface's output as its last drawn frame left it, on the same device: paint
    /// that surface first in the frame to read this frame's.
    Surface(Surface),
}

impl Image {
    pub fn rgba(pixels: Arc<image::RgbaImage>, stamp: u64) -> Self {
        Self { data: ImageData::Rgba8 { pixels, bgra: false }, stamp, flip_y: false }
    }

    pub fn bgra(pixels: Arc<image::RgbaImage>, stamp: u64) -> Self {
        Self { data: ImageData::Rgba8 { pixels, bgra: true }, stamp, flip_y: false }
    }

    /// `values`: `width` x `height` texels of `channels` (1 or 4) floats.
    pub fn float(width: u32, height: u32, channels: u32, values: Arc<Vec<f32>>, stamp: u64) -> Result<Self> {
        let image = Self { data: ImageData::Float { width, height, channels, values }, stamp, flip_y: false };
        image.check()?;
        Ok(image)
    }

    /// `surface`'s output (see [`ImageData::Surface`]).
    pub fn surface(surface: &Surface) -> Self {
        Self { data: ImageData::Surface(surface.clone()), stamp: 0, flip_y: false }
    }

    /// Uploaded bottom row first.
    pub fn flip_y(mut self) -> Self {
        self.flip_y = true;
        self
    }

    /// Texels across and down; (0, 0) for a surface's output.
    pub fn size(&self) -> (u32, u32) {
        match &self.data {
            ImageData::Rgba8 { pixels, .. } => pixels.dimensions(),
            ImageData::Float { width, height, .. } => (*width, *height),
            ImageData::Surface(_) => (0, 0),
        }
    }

    /// Whether the texels are what the image says they are, before they go to a GPU.
    fn check(&self) -> Result<()> {
        match &self.data {
            ImageData::Rgba8 { pixels, .. } => {
                ensure!(pixels.width() > 0 && pixels.height() > 0, "an empty image");
            }
            ImageData::Float { width, height, channels, values } => {
                ensure!(*width > 0 && *height > 0, "an empty image");
                ensure!(matches!(channels, 1 | 4), "float images have 1 or 4 channels");
                let expected = (*width as usize)
                    .checked_mul(*height as usize)
                    .and_then(|n| n.checked_mul(*channels as usize));
                ensure!(expected == Some(values.len()), "float image of the wrong length");
            }
            ImageData::Surface(_) => {}
        }
        Ok(())
    }

    /// The bytes to upload, and their bytes per row.
    pub(crate) fn bytes(&self) -> (Cow<'_, [u8]>, u32) {
        let (bytes, pitch) = match &self.data {
            ImageData::Rgba8 { pixels, .. } => (Cow::Borrowed(pixels.as_raw().as_slice()), pixels.width() * 4),
            ImageData::Float { width, channels, values, .. } => {
                let bytes = values.iter().flat_map(|v| to_half(*v).to_le_bytes()).collect();
                (Cow::Owned(bytes), width * channels * 2)
            }
            ImageData::Surface(_) => (Cow::Borrowed(&[][..]), 0),
        };
        if !self.flip_y || pitch == 0 {
            return (bytes, pitch);
        }
        let mut flipped = Vec::with_capacity(bytes.len());
        for row in bytes.chunks_exact(pitch as usize).rev() {
            flipped.extend_from_slice(row);
        }
        (Cow::Owned(flipped), pitch)
    }

    /// What names the texels, and a weak reference that keeps their address from being reused
    /// while something is known by it; `None` for a surface's output.
    pub(crate) fn pin(&self) -> Option<(Texels, Pin)> {
        let (at, layout, pin) = match &self.data {
            ImageData::Rgba8 { pixels, bgra } => (Arc::as_ptr(pixels) as usize, [u32::from(*bgra), 0, 0], Pin::Rgba(Arc::downgrade(pixels))),
            ImageData::Float { width, height, channels, values } => {
                (Arc::as_ptr(values) as usize, [*width, *height, *channels], Pin::Float(Arc::downgrade(values)))
            }
            ImageData::Surface(_) => return None,
        };
        Some((Texels { at, layout, flip_y: self.flip_y }, pin))
    }
}

/// An image's texels by their address, and how it reads them: equal for images that look the
/// same while their stamps are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Texels {
    at: usize,
    /// Whether they're BGRA; or their width, height and channels.
    layout: [u32; 3],
    flip_y: bool,
}

/// See [`Image::pin`].
pub(crate) enum Pin {
    Rgba(std::sync::Weak<image::RgbaImage>),
    Float(std::sync::Weak<Vec<f32>>),
}

impl Pin {
    pub(crate) fn alive(&self) -> bool {
        match self {
            Pin::Rgba(w) => w.strong_count() > 0,
            Pin::Float(w) => w.strong_count() > 0,
        }
    }
}

/// One draw of a pass in a frame ([`FrameData::draws`]): where in the target, and the
/// uniforms, images and blend that differ from the frame's and the pass's.
#[derive(Clone, Debug)]
pub struct Draw {
    pub(crate) viewport: Option<[f32; 4]>,
    pub(crate) values: Vec<(usize, String, Vec<f32>)>,
    pub(crate) slots: Vec<(usize, Slot, usize, usize)>,
    pub(crate) next_order: usize,
    pub(crate) arena: Vec<f32>,
    pub(crate) images: Vec<(String, Image)>,
    pub(crate) blend: Option<Blend>,
    pub(crate) constant: f32,
}

impl Default for Draw {
    fn default() -> Self {
        Self {
            viewport: None,
            values: Vec::new(),
            slots: Vec::new(),
            next_order: 0,
            arena: Vec::new(),
            images: Vec::new(),
            blend: None,
            constant: 1.,
        }
    }
}

impl Draw {
    pub fn new() -> Self {
        Self::default()
    }

    /// Draws into x, y, width, height of the target, pixels from its top left (it may reach
    /// past the target's edges); the whole target otherwise.
    pub fn viewport(mut self, rect: [f32; 4]) -> Self {
        self.viewport = Some(rect);
        self
    }

    /// Uniforms by name for this draw, over the frame's.
    pub fn values(mut self, values: &[Value]) -> Self {
        for (n, v) in values {
            let order = self.next_order;
            self.next_order += 1;
            self.values.push((order, (*n).to_string(), v.to_vec()));
        }
        self
    }

    /// Sets a uniform by slot for this draw, over the frame's, without allocating per uniform.
    pub fn set(mut self, slot: Slot, values: &[f32]) -> Self {
        let order = self.next_order;
        self.next_order += 1;
        let start = self.arena.len();
        self.arena.extend_from_slice(values);
        self.slots.push((order, slot, start, values.len()));
        self
    }

    /// Binds `sampler` to `image` for this draw, over the pass's input.
    pub fn image(mut self, sampler: &str, image: Image) -> Self {
        self.images.push((sampler.into(), image));
        self
    }

    pub fn blend(mut self, blend: Blend) -> Self {
        self.blend = Some(blend);
        self
    }

    /// The constant of [`Blend::Constant`], 0..1.
    pub fn constant(mut self, k: f32) -> Self {
        self.constant = k;
        self
    }
}

/// `v` as an IEEE half float, rounded to nearest.
pub(crate) fn to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    if exp >= 31 {
        // Too large (or infinite, or NaN).
        return sign | 0x7c00 | if v.is_nan() { 0x200 } else { 0 };
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mantissa | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let half = sign as u32 | ((exp as u32) << 10) | (mantissa >> 13);
    // Round to nearest (the carry can step into the exponent, which is right).
    (half + ((mantissa >> 12) & 1)) as u16
}

/// One frame's uniforms, vertex data, instance counts and images.
pub struct FrameData {
    effect: Arc<Effect>,
    uniform_ranges: Vec<Option<(usize, usize)>>,
    uniform_arena: Vec<f32>,
    streams: Vec<Vec<Option<Vertices>>>,
    instances: Vec<Option<usize>>,
    images: Vec<Option<Image>>,
    draws: Vec<Option<Vec<Draw>>>,
}

impl FrameData {
    /// Sets uniforms by name; names no pass uses are ignored.
    pub fn values(mut self, values: &[Value]) -> Self {
        for (name, v) in values {
            if let Some(slot) = self.effect.slot(name) {
                let start = self.uniform_arena.len();
                self.uniform_arena.extend_from_slice(v);
                self.uniform_ranges[slot.0] = Some((start, v.len()));
            }
        }
        self
    }

    /// Sets a uniform by slot.
    pub fn set(mut self, slot: Slot, values: &[f32]) -> Self {
        let start = self.uniform_arena.len();
        self.uniform_arena.extend_from_slice(values);
        self.uniform_ranges[slot.0] = Some((start, values.len()));
        self
    }

    fn uniform_slice(&self, slot: Slot) -> Option<&[f32]> {
        let (start, len) = self.uniform_ranges[slot.0]?;
        Some(&self.uniform_arena[start..start + len])
    }

    /// Replaces pass `pass`'s first stream's data this frame (up to its initial capacity, in
    /// whole vertices/instances). When shorter than capacity, draws only the supplied count.
    pub fn vertices(self, pass: &str, data: Vec<f32>) -> Result<Self> {
        self.set_stream(pass, 0, data, None)
    }

    /// Like [`Self::vertices`], with a caller-supplied `stamp` for O(1) frame-change checks.
    pub fn vertices_stamped(self, pass: &str, data: Vec<f32>, stamp: u64) -> Result<Self> {
        self.set_stream(pass, 0, data, Some(stamp))
    }

    /// Replaces pass `pass`'s stream `slot` (per-vertex or per-instance) this frame, up to its
    /// initial capacity in whole elements.
    pub fn stream_vertices(self, pass: &str, slot: usize, data: Vec<f32>) -> Result<Self> {
        self.set_stream(pass, slot, data, None)
    }

    /// Like [`Self::stream_vertices`], with a caller-supplied `stamp` for O(1) frame-change checks.
    pub fn stream_vertices_stamped(self, pass: &str, slot: usize, data: Vec<f32>, stamp: u64) -> Result<Self> {
        self.set_stream(pass, slot, data, Some(stamp))
    }

    fn set_stream(mut self, pass: &str, slot: usize, data: Vec<f32>, stamp: Option<u64>) -> Result<Self> {
        let i = self.effect.pass_index(pass)?;
        let stream = self.effect.passes[i]
            .pass
            .streams
            .get(slot)
            .with_context(|| format!("pass {pass} has no stream {slot}"))?;
        let stride = stream.stride();
        ensure!(
            !data.is_empty() && data.len().is_multiple_of(stride),
            "pass {pass}, stream {slot}: data isn't whole elements"
        );
        ensure!(
            data.len() <= stream.data.len(),
            "pass {pass}, stream {slot}: {} floats exceeds capacity {}",
            data.len(),
            stream.data.len()
        );
        if self.streams.is_empty() {
            self.streams.resize_with(self.effect.passes.len(), Vec::new);
        }
        if self.streams[i].is_empty() {
            self.streams[i].resize_with(self.effect.passes[i].pass.streams.len(), || None);
        }
        self.streams[i][slot] = Some(Vertices { data, stamp });
        Ok(self)
    }

    /// Draws `count` instances of pass `pass` (at most its per-instance stream's length).
    pub fn instances(mut self, pass: &str, count: usize) -> Result<Self> {
        let i = self.effect.pass_index(pass)?;
        ensure!(
            (1..=self.effect.passes[i].capacity).contains(&count),
            "pass {pass} has room for 1 to {} instances",
            self.effect.passes[i].capacity
        );
        if self.instances.is_empty() {
            self.instances.resize(self.effect.passes.len(), None);
        }
        self.instances[i] = Some(count);
        Ok(self)
    }

    /// Supplies the image read by `Input::Image(name)`.
    pub fn image(self, name: &str, image: Image) -> Self {
        match self.effect.image_slot(name) {
            Some(slot) => self.set_image(slot, image),
            None => self,
        }
    }

    /// Supply an image by slot. The last assignment by name or slot wins.
    pub fn set_image(mut self, slot: ImageSlot, image: Image) -> Self {
        if self.images.is_empty() {
            self.images.resize_with(self.effect.image_names.len(), || None);
        }
        if let Some(value) = self.images.get_mut(slot.0) {
            *value = Some(image);
        }
        self
    }

    /// Draws pass `pass` once per [`Draw`] this frame, in order, rather than once over its
    /// whole target; with none, its target is only cleared (or left, if it doesn't clear).
    pub fn draws(mut self, pass: &str, draws: impl IntoIterator<Item = Draw>) -> Result<Self> {
        let i = self.effect.pass_index(pass)?;
        let samplers = self.effect.passes[i].pass.program.samplers();
        let draws: Vec<Draw> = draws.into_iter().collect();
        for d in &draws {
            for (sampler, _) in &d.images {
                ensure!(samplers.contains(sampler), "pass {pass} doesn't sample {sampler}");
            }
        }
        if self.draws.is_empty() {
            self.draws.resize_with(self.effect.passes.len(), || None);
        }
        self.draws[i] = Some(draws);
        Ok(self)
    }
}

/// One canvas: see the module docs. Paint each surface at most once per frame.
#[derive(Clone)]
pub struct Surface {
    pub(crate) effect: Arc<Effect>,
    /// Backend targets, by backend.
    pub(crate) state: Arc<Mutex<HashMap<&'static str, Box<dyn Any + Send>>>>,
    /// Which frame its output holds, of all that any surface drew; 0 before its first.
    pub(crate) drawn: Arc<AtomicU64>,
    /// Deduplicates consecutive identical paint errors logged by [`crate::EffectCanvas`].
    pub(crate) last_error: Arc<Mutex<Option<String>>>,
}

impl std::fmt::Debug for Surface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Surface").field("effect", &self.effect).finish()
    }
}

impl Surface {
    pub fn effect(&self) -> &Arc<Effect> {
        &self.effect
    }

    /// A styled GPUI element painting this surface each frame, passing its snapped physical
    /// pixel dimensions and logical layout bounds to `frame`.
    pub fn canvas(
        &self,
        frame: impl FnOnce(&crate::CanvasContext<'_>, &mut gpui::Window, &mut gpui::App) -> FrameData + 'static,
    ) -> crate::EffectCanvas {
        crate::EffectCanvas::new(self.clone(), frame)
    }

    pub(crate) fn report_paint_result(&self, result: Result<()>) {
        match result {
            Ok(()) => {
                if let Ok(mut last) = self.last_error.lock() {
                    *last = None;
                }
            }
            Err(error) => {
                let message = format!("{error:#}");
                let should_log = match self.last_error.lock() {
                    Ok(last) if last.as_deref() == Some(message.as_str()) => false,
                    Ok(mut last) => {
                        *last = Some(message.clone());
                        true
                    }
                    Err(_) => true,
                };
                if should_log {
                    eprintln!("gpui-webgl: {message}");
                }
            }
        }
    }

    /// Takes note that its output has changed, for the surfaces that read it.
    pub(crate) fn redrawn(&self) {
        static FRAMES: AtomicU64 = AtomicU64::new(0);
        self.drawn.store(FRAMES.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
    }

    /// Snapshots a frame at `size` physical pixels.
    pub fn snapshot(&self, size: [u32; 2], mut frame: FrameData) -> Result<Arc<Snapshot>> {
        ensure!(Arc::ptr_eq(&frame.effect, &self.effect), "frame data from another effect");
        ensure!(size.iter().all(|s| (1..=16384).contains(s)), "invalid canvas size {size:?}");
        let mut passes = Vec::with_capacity(self.effect.passes.len());
        let mut images = Vec::new();
        let whole = [Draw::new()];
        let draws_for = |i: usize| frame.draws.get(i).and_then(Option::as_ref).map_or(&whole[..], Vec::as_slice);
        // Reserve once even when a pass has many draws. Only the ranges vary per draw.
        let (mut words, mut inputs) = (0, 0);
        for (i, p) in self.effect.passes.iter().enumerate() {
            let n = draws_for(i).len();
            for (code, _) in p.pass.program.stages() {
                words += n * (code.block_size as usize / 4);
            }
            inputs += n * p.reads.len();
        }
        let mut uniforms = Vec::with_capacity(words);
        let mut reads = Vec::with_capacity(inputs);
        // The passes this frame needs: those that keep what they draw, the last, and any that
        // one it needs reads. Only later passes read a pass, so they're gone through first.
        let mut drawn: Vec<bool> = self.effect.passes.iter().map(|p| p.keeps).collect();
        drawn[self.effect.passes.len() - 1] = true;
        for (i, p) in self.effect.passes.iter().enumerate().rev() {
            let program = &p.pass.program;
            let samplers = program.samplers();
            let requested = draws_for(i);
            let mut draws = Vec::with_capacity(requested.len());
            let before = (images.len(), uniforms.len(), reads.len());
            for d in requested {
                let mut blocks = [0..0, 0..0];
                for (stage, (code, _)) in program.stages().iter().enumerate() {
                    let start = uniforms.len();
                    uniforms.resize(start + code.block_size as usize / 4, 0);
                    blocks[stage] = start..uniforms.len();
                    for (slot, uniform) in &p.uniforms[stage] {
                        let by_slot = d.slots.iter().rev().find(|(_, s, _, _)| *s == *slot);
                        let by_name = d.values.iter().rev().find(|(_, n, _)| *n == uniform.name);
                        let v = match (by_slot, by_name) {
                            (Some((os, _, start, len)), Some((on, _, v))) => {
                                if os >= on { &d.arena[*start..*start + *len] } else { v.as_slice() }
                            }
                            (Some((_, _, start, len)), None) => &d.arena[*start..*start + *len],
                            (None, Some((_, _, v))) => v.as_slice(),
                            (None, None) => {
                                frame.uniform_slice(*slot).with_context(|| format!("missing uniform {}", uniform.name))?
                            }
                        };
                        uniform.pack(v, &mut uniforms[start..])?;
                    }
                }
                let start = reads.len();
                for (sampler, read) in samplers.iter().zip(&p.reads) {
                    let image = match (d.images.iter().rev().find(|(s, _)| s == sampler), read) {
                        (Some((_, image)), _) => Some(image),
                        (None, Read::Image(slot)) => Some(frame.images.get(slot.0).and_then(Option::as_ref).with_context(|| {
                            let name = &self.effect.image_names[slot.0];
                            format!("pass {} reads image {name}, which the frame doesn't give", p.name)
                        })?),
                        (None, Read::Pass(k)) => {
                            drawn[*k] |= drawn[i];
                            None
                        }
                        (None, Read::Previous(_)) => None,
                    };
                    if let Some(image) = image {
                        image.check().with_context(|| format!("pass {}, sampler {sampler}", p.name))?;
                        ensure!(
                            !matches!(&image.data, ImageData::Surface(s) if Arc::ptr_eq(&s.state, &self.state)),
                            "pass {} reads its own surface's output: make the pass persistent instead",
                            p.name
                        );
                        images.push(image.clone());
                    }
                    reads.push(image.map(|_| images.len() - 1));
                }
                draws.push(DrawFrame {
                    viewport: d.viewport,
                    blocks,
                    reads: start..reads.len(),
                    blend: d.blend.unwrap_or(p.pass.blend),
                    constant: d.constant,
                });
            }
            let replaced = frame.streams.get(i).filter(|s| !s.is_empty());
            let (mut vertex_count, mut max_instances) = (usize::MAX, usize::MAX);
            for (slot, s) in p.pass.streams.iter().enumerate() {
                let len = replaced
                    .and_then(|r| r[slot].as_ref())
                    .map_or(s.data.len(), |v| v.data.len());
                let n = len / s.stride();
                if s.per_instance {
                    max_instances = max_instances.min(n);
                } else {
                    vertex_count = vertex_count.min(n);
                }
            }
            if max_instances == usize::MAX {
                max_instances = 1;
            }
            if let Some(indices) = &p.pass.indices
                && vertex_count < p.vertices
            {
                ensure!(
                    indices.iter().all(|&idx| (idx as usize) < vertex_count),
                    "pass {}: an index past its {vertex_count} vertices",
                    p.name
                );
            }
            let instances = match frame.instances.get(i).and_then(|c| *c) {
                Some(wanted) => {
                    ensure!(
                        wanted <= max_instances,
                        "pass {} draws {wanted} instances, but its stream holds {max_instances}",
                        p.name
                    );
                    wanted
                }
                None => max_instances,
            };
            let target = match p.pass.size {
                TargetSize::Scale(s) => size.map(|v| ((v as f32 * s).round() as u32).max(1)),
                TargetSize::Fixed(w, h) => [w, h],
            };
            ensure!(
                target.iter().all(|s| (1..=16384).contains(s)),
                "pass {}: invalid target size {target:?}",
                p.name
            );
            passes.push(if drawn[i] {
                PassFrame {
                    size: target,
                    drawn: true,
                    draws,
                    streams: frame.streams.get_mut(i).map(std::mem::take).unwrap_or_default(),
                    vertex_count,
                    instances,
                }
            } else {
                // Checked like the others, then left out: a change here changes nothing.
                images.truncate(before.0);
                uniforms.truncate(before.1);
                reads.truncate(before.2);
                PassFrame { size: target, ..Default::default() }
            });
        }
        passes.reverse();
        let packed = Arc::new(PackedFrame { passes, uniforms, reads });
        Ok(Arc::new(Snapshot { surface: self.clone(), size, packed, images }))
    }

    /// Paints into logical `bounds` with uniforms by name, at the size GPUI snaps them to.
    pub fn paint(&self, window: &mut gpui::Window, bounds: gpui::Bounds<gpui::Pixels>, values: &[Value]) -> Result<()> {
        self.paint_frame(window, bounds, self.effect.frame().values(values))
    }

    /// Paints a frame into logical `bounds`, drawn by the window's own backend.
    pub fn paint_frame(&self, window: &mut gpui::Window, bounds: gpui::Bounds<gpui::Pixels>, frame: FrameData) -> Result<()> {
        self.paint_frame_with(window, bounds, frame, Default::default(), Default::default())
    }

    /// Paints a frame into logical `bounds` with rounded `corner_radii` and `alpha_mode`.
    pub fn paint_frame_with(
        &self,
        window: &mut gpui::Window,
        bounds: gpui::Bounds<gpui::Pixels>,
        frame: FrameData,
        corner_radii: gpui::Corners<gpui::Pixels>,
        alpha_mode: gpui::AlphaMode,
    ) -> Result<()> {
        let size = window.snapped_size(bounds);
        if size.width.0 <= 0 || size.height.0 <= 0 {
            return Ok(());
        }
        let snapshot = self.snapshot([size.width.0 as u32, size.height.0 as u32], frame)?;
        snapshot.paint_with(window, bounds, corner_radii, alpha_mode)
    }
}

/// Dynamic vertex data for a pass, compared bit-exactly (or by stamp when provided).
#[derive(Clone, Debug)]
pub(crate) struct Vertices {
    pub data: Vec<f32>,
    pub stamp: Option<u64>,
}

impl PartialEq for Vertices {
    fn eq(&self, other: &Self) -> bool {
        if let (Some(a), Some(b)) = (self.stamp, other.stamp) {
            return a == b;
        }
        self.data.len() == other.data.len()
            && self.data.iter().zip(&other.data).all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

/// Shared with the last-frame cache. Image indices are kept here, never the images themselves.
#[derive(Debug, PartialEq)]
pub(crate) struct PackedFrame {
    pub passes: Vec<PassFrame>,
    uniforms: Vec<u32>,
    reads: Vec<Option<usize>>,
}

/// A pass's data in one frame. Numbers only (floats that matter as their bits), so that equal
/// ones draw the same.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct PassFrame {
    pub size: [u32; 2],
    /// Whether the frame needs this pass; if not, the rest is left empty.
    pub drawn: bool,
    pub draws: Vec<DrawFrame>,
    pub streams: Vec<Option<Vertices>>,
    pub vertex_count: usize,
    pub instances: usize,
}

/// One draw of a pass, resolved.
#[derive(Debug, PartialEq)]
pub(crate) struct DrawFrame {
    pub viewport: Option<[f32; 4]>,
    /// Packed uniform blocks: vertex, fragment.
    blocks: [Range<usize>; 2],
    /// Per sampler: which of the snapshot's images it reads, or `None` to read the pass it's
    /// bound to.
    reads: Range<usize>,
    pub blend: Blend,
    pub constant: f32,
}

impl DrawFrame {
    /// The viewport (x, y, width, height) in a target of `size`.
    pub fn rect(&self, size: [u32; 2]) -> [f32; 4] {
        self.viewport.unwrap_or([0., 0., size[0] as f32, size[1] as f32])
    }
}

/// A frame of a surface, ready to draw (and to draw again when GPUI replays the scene).
pub struct Snapshot {
    pub(crate) surface: Surface,
    pub(crate) size: [u32; 2],
    /// Shared with what the surface remembers of its last frame.
    pub(crate) packed: Arc<PackedFrame>,
    pub(crate) images: Vec<Image>,
}

impl std::fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Snapshot").field("effect", &self.surface.effect).field("size", &self.size).finish()
    }
}

impl Snapshot {
    pub(crate) fn block(&self, draw: &DrawFrame, stage: usize) -> &[u32] {
        &self.packed.uniforms[draw.blocks[stage].clone()]
    }

    pub(crate) fn reads(&self, draw: &DrawFrame) -> &[Option<usize>] {
        &self.packed.reads[draw.reads.clone()]
    }

    /// The surface source that draws this frame with `context`'s backend.
    pub fn source(self: &Arc<Self>, context: &gpui::GpuContext) -> Result<gpui::SurfaceSource> {
        crate::backend::source(self.clone(), context)
    }

    pub(crate) fn effect(&self) -> &Effect {
        &self.surface.effect
    }

    /// Paints this frame into logical `bounds` with the window's backend.
    pub fn paint(self: &Arc<Self>, window: &mut gpui::Window, bounds: gpui::Bounds<gpui::Pixels>) -> Result<()> {
        self.paint_with(window, bounds, Default::default(), Default::default())
    }

    /// Paints this frame into logical `bounds` with rounded `corner_radii` and `alpha_mode`.
    pub fn paint_with(
        self: &Arc<Self>,
        window: &mut gpui::Window,
        bounds: gpui::Bounds<gpui::Pixels>,
        corner_radii: gpui::Corners<gpui::Pixels>,
        alpha_mode: gpui::AlphaMode,
    ) -> Result<()> {
        let context = window.gpu_context().context("the window has no GPU device")?;
        let surface = gpui::gpu_surface(bounds, self.source(&context)?)
            .corner_radii(corner_radii)
            .alpha_mode(alpha_mode);
        window.paint_gpu_surface(surface);
        Ok(())
    }

    /// Runs `f` on this surface's state for backend `name`, made by `make` the first time.
    pub(crate) fn with_state<T: Any + Send, R>(
        &self,
        name: &'static str,
        make: impl FnOnce() -> T,
        f: impl FnOnce(&mut T) -> Result<R>,
    ) -> Result<R> {
        with_entry(&self.surface.state, name, make, f)
    }

    /// Runs `f` on the effect's cache for backend `name`.
    pub(crate) fn with_cache<T: Any + Send, R>(
        &self,
        name: &'static str,
        make: impl FnOnce() -> T,
        f: impl FnOnce(&mut T) -> Result<R>,
    ) -> Result<R> {
        with_entry(&self.surface.effect.caches, name, make, f)
    }
}

fn with_entry<T: Any + Send, R>(
    map: &Mutex<HashMap<&'static str, Box<dyn Any + Send>>>,
    name: &'static str,
    make: impl FnOnce() -> T,
    f: impl FnOnce(&mut T) -> Result<R>,
) -> Result<R> {
    let mut map = map.lock().map_err(|_| anyhow::anyhow!("poisoned"))?;
    let entry = map.entry(name).or_insert_with(|| Box::new(make()));
    match entry.downcast_mut::<T>() {
        Some(state) => f(state),
        None => bail!("backend state of the wrong type"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLUR: &str = "precision mediump float;
uniform sampler2D u_src;
uniform vec2 u_dir;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_src, v_uv + u_dir) * 0.5 + texture2D(u_src, v_uv - u_dir) * 0.5; }";

    const SOLID: &str = "precision mediump float;
uniform vec4 u_colour;
void main() { gl_FragColor = u_colour; }";

    #[test]
    fn regression_rejects_short_image_before_upload() {
        let pass = Pass::new(Program::fragment(BLUR).unwrap()).input("u_src", Input::image("source"));
        let effect = Effect::new().pass("blur", pass).build().unwrap();
        let mut image = Image::float(2, 2, 1, Arc::new(vec![0.; 4]), 1).unwrap();
        let frame = |image| effect.frame().values(&[("u_dir", &[0., 0.])]).image("source", image);
        let surface = effect.surface();
        surface.snapshot([2, 2], frame(image.clone())).unwrap();
        if let ImageData::Float { height, .. } = &mut image.data {
            *height = 3;
        }
        // Never submit the malformed buffer to a graphics API.
        assert!(surface.snapshot([2, 2], frame(image)).is_err());
    }

    #[test]
    fn effects_resolve_inputs_and_share_uniform_slots() {
        let blur = Arc::new(Program::fragment(BLUR).unwrap());
        let effect = Effect::new()
            .pass("solid", Program::fragment(SOLID).unwrap())
            .pass("blur_x", Pass::new(blur.clone()).input("u_src", Input::pass("solid")).scale(0.5))
            .pass("blur_y", Pass::new(blur).input("u_src", Input::pass("blur_x")))
            .build()
            .unwrap();
        assert_eq!(effect.passes[2].reads, [Read::Pass(1)]);
        // Both blur passes fill u_dir from one slot.
        let dir = effect.slot("u_dir").unwrap();
        assert_eq!(effect.passes[1].uniforms[1][0].0, dir);
        assert_eq!(effect.passes[2].uniforms[1][0].0, dir);
        let surface = effect.surface();
        let frame = effect.frame().values(&[("u_colour", &[1., 0., 0., 1.])]).set(dir, &[0.01, 0.]);
        let snapshot = surface.snapshot([100, 50], frame).unwrap();
        assert_eq!(snapshot.packed.passes[1].size, [50, 25]);
        assert_eq!(f32::from_bits(snapshot.block(&snapshot.packed.passes[0].draws[0], 1)[0]), 1.);
    }

    #[test]
    fn mistakes_are_caught_when_building() {
        let blur = || Program::fragment(BLUR).unwrap();
        let err = |b: EffectBuilder| format!("{:#}", b.build().unwrap_err());
        assert!(err(Effect::new().pass("a", blur())).contains("nothing bound to sampler u_src"));
        assert!(err(Effect::new().pass("a", Pass::new(blur()).input("u_src", Input::pass("b")))).contains("isn't an earlier pass"));
        let not_persistent = Effect::new()
            .pass("a", Program::fragment(SOLID).unwrap())
            .pass("b", Pass::new(blur()).input("u_src", Input::previous("a")));
        assert!(err(not_persistent).contains("isn't persistent"));
        let wrong_stream = Effect::new().pass(
            "a",
            Pass::new(Program::fragment(SOLID).unwrap())
                .geometry(vec![Stream { widths: vec![3], data: vec![0.; 9], per_instance: false }]),
        );
        assert!(err(wrong_stream).contains("the vertex shader takes [2]"));
        let feedback = Effect::new().pass(
            "trail",
            Pass::new(blur()).input("u_src", Input::previous("trail")).persistent(),
        );
        assert!(feedback.build().is_ok());
    }

    #[test]
    fn halves_round_trip_the_values_shaders_use() {
        let back = |h: u16| {
            let (sign, exp, frac) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
            let v = if exp == 0 { frac / 1024. * 2f32.powi(-14) } else { (1. + frac / 1024.) * 2f32.powi(exp - 15) };
            if sign == 1 { -v } else { v }
        };
        for v in [0., 1., -1., 0.5, 0.488, -0.0731, 3.25, 1e-5, 65504.] {
            let got = back(to_half(v));
            assert!((got - v).abs() <= v.abs() / 1024. + 1e-7, "{v} came back {got}");
        }
    }

    #[test]
    fn flipping_an_image_turns_its_rows_over_and_nothing_else() {
        // Three texels across and five rows, each saying where it is.
        let pixels = image::RgbaImage::from_fn(3, 5, |x, y| image::Rgba([x as u8, y as u8, 7, 9]));
        let image = Image::rgba(Arc::new(pixels), 1).flip_y();
        let (bytes, pitch) = image.bytes();
        let want: Vec<u8> = (0..5).rev().flat_map(|y| (0..3).flat_map(move |x| [x, y, 7, 9])).collect();
        assert_eq!((&*bytes, pitch), (&want[..], 12));
        // 1, 2, 4 and 8 down a column, as half floats: 0x3c00, 0x4000, 0x4400 and 0x4800.
        let column = Image::float(1, 4, 1, Arc::new(vec![1., 2., 4., 8.]), 1).unwrap().flip_y();
        let (bytes, pitch) = column.bytes();
        assert_eq!((&*bytes, pitch), (&[0, 0x48, 0, 0x44, 0, 0x40, 0, 0x3c][..], 2));
    }

    #[test]
    fn frames_must_give_every_uniform_and_image() {
        let effect = Effect::new()
            .pass("a", Pass::new(Program::fragment(BLUR).unwrap()).input("u_src", Input::image("wall")))
            .build()
            .unwrap();
        let surface = effect.surface();
        let no_dir = surface.snapshot([4, 4], effect.frame());
        assert!(format!("{:#}", no_dir.unwrap_err()).contains("missing uniform u_dir"));
        let no_image = surface.snapshot([4, 4], effect.frame().values(&[("u_dir", &[0., 0.])]));
        assert!(format!("{:#}", no_image.unwrap_err()).contains("image wall"));
    }

    #[test]
    fn draw_slot_overrides_and_stamped_vertices() {
        let effect = Effect::fragment(SOLID).unwrap();
        let colour = effect.slot("u_colour").unwrap();
        let surface = effect.surface();
        let frame = effect.frame().set(colour, &[0., 0., 0., 1.]).draws(
            "main",
            [Draw::new().set(colour, &[0.25, 0.5, 0.75, 1.])],
        ).unwrap();
        let snapshot = surface.snapshot([2, 2], frame).unwrap();
        assert_eq!(f32::from_bits(snapshot.block(&snapshot.packed.passes[0].draws[0], 1)[0]), 0.25);
        assert_eq!(f32::from_bits(snapshot.block(&snapshot.packed.passes[0].draws[0], 1)[2]), 0.75);

        let a = surface.snapshot(
            [2, 2],
            effect.frame().set(colour, &[1.; 4]).vertices_stamped("main", vec![-1.; 8], 42).unwrap(),
        ).unwrap();
        let b = surface.snapshot(
            [2, 2],
            effect.frame().set(colour, &[1.; 4]).vertices_stamped("main", vec![0.; 8], 42).unwrap(),
        ).unwrap();
        assert_eq!(a.packed.passes[0].streams, b.packed.passes[0].streams);
    }

    #[test]
    fn stream_vertices_validates_slot_stride_capacity_and_indices() {
        let vs = "attribute vec2 pos;\nattribute vec3 inst;\nvoid main() { gl_Position = vec4(pos + inst.xy, 0.0, 1.0); }";
        let pass = Pass::new(Program::glsl(vs, SOLID).unwrap())
            .geometry(vec![
                Stream::quad(),
                Stream { widths: vec![3], data: vec![0.; 9], per_instance: true },
            ])
            .indexed(vec![0, 1, 2, 3]);
        let effect = Effect::new().pass("p", pass).build().unwrap();
        let colour = &[1., 0., 0., 1.];

        // Out-of-bounds stream index, partial element, or exceeding initial capacity.
        assert!(effect.frame().stream_vertices("p", 2, vec![0.; 3]).is_err());
        assert!(effect.frame().stream_vertices("p", 1, vec![0.; 4]).is_err());
        assert!(effect.frame().stream_vertices("p", 1, vec![0.; 12]).is_err());

        // Replacing per-instance stream 1 with 2 instances (6 floats <= capacity 9) updates instances to 2.
        let surface = effect.surface();
        let snap = surface
            .snapshot([4, 4], effect.frame().values(&[("u_colour", colour)]).stream_vertices("p", 1, vec![0.; 6]).unwrap())
            .unwrap();
        assert_eq!(snap.packed.passes[0].instances, 2);

        // Replacing vertex stream 0 with 3 vertices fails snapshot because index 3 is out of range.
        let too_short_for_indices = effect
            .frame()
            .values(&[("u_colour", colour)])
            .vertices("p", vec![0.; 6])
            .unwrap();
        assert!(surface.snapshot([4, 4], too_short_for_indices).is_err());
    }

    #[test]
    fn validates_empty_indices_float_image_overflow_target_scales_and_draw_override_order() {
        // Empty index buffers, bad scales, and oversized fixed targets fail at build time.
        assert!(Effect::new().pass("a", Pass::new(Program::fragment(SOLID).unwrap()).indexed(vec![])).build().is_err());
        assert!(Effect::new().pass("a", Pass::new(Program::fragment(SOLID).unwrap()).scale(0.)).build().is_err());
        assert!(Effect::new().pass("a", Pass::new(Program::fragment(SOLID).unwrap()).scale(-1.)).build().is_err());
        assert!(Effect::new().pass("a", Pass::new(Program::fragment(SOLID).unwrap()).scale(f32::NAN)).build().is_err());
        assert!(Effect::new().pass("a", Pass::new(Program::fragment(SOLID).unwrap()).size(0, 4)).build().is_err());
        assert!(Effect::new().pass("a", Pass::new(Program::fragment(SOLID).unwrap()).size(20000, 4)).build().is_err());

        // Scaled targets exceeding 16384 fail at snapshot time.
        let double = Effect::new().pass("a", Pass::new(Program::fragment(SOLID).unwrap()).scale(2.)).build().unwrap();
        assert!(double.surface().snapshot([10000, 4], double.frame().values(&[("u_colour", &[1.; 4])])).is_err());

        // Empty float images and u32-overflowing dimensions (65536 * 65536 == 0 mod 2^32) are rejected.
        assert!(Image::float(0, 0, 1, Arc::new(vec![]), 1).is_err());
        assert!(Image::float(65536, 65536, 1, Arc::new(vec![]), 1).is_err());

        // On Draw, `.values()` after `.set()` wins, and `.set()` after `.values()` wins.
        let effect = Effect::fragment(SOLID).unwrap();
        let slot = effect.slot("u_colour").unwrap();
        let surface = effect.surface();
        let values_last = Draw::new().set(slot, &[1., 0., 0., 1.]).values(&[("u_colour", &[0., 1., 0., 1.])]);
        let set_last = Draw::new().values(&[("u_colour", &[0., 1., 0., 1.])]).set(slot, &[0., 0., 1., 1.]);
        let snap = surface.snapshot([2, 2], effect.frame().draws("main", [values_last, set_last]).unwrap()).unwrap();
        assert_eq!(f32::from_bits(snap.block(&snap.packed.passes[0].draws[0], 1)[1]), 1.);
        assert_eq!(f32::from_bits(snap.block(&snap.packed.passes[0].draws[1], 1)[2]), 1.);
    }
}
