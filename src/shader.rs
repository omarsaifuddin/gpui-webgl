//! The original single-program API, now a one- or two-pass [`Effect`]: a program over its
//! geometry, additive into half floats or not, and an optional second fragment pass reading
//! the first through its one sampler.

use std::sync::Arc;

use anyhow::{Result, ensure};

use crate::{Blend, Effect, Format, Input, Pass, Program, QUAD_VERTEX, Snapshot, Stream, Surface, Value};

/// A program and its built-in canvas. For several canvases of one shader, give each a
/// [`Surface`] of its own ([`Shader::surface`]).
pub struct Shader {
    effect: Arc<Effect>,
    own: Surface,
}

impl Shader {
    /// A fragment shader over a quad, `v_uv` from the top left.
    pub fn fragment(src: &str) -> Result<Self> {
        Self::new(QUAD_VERTEX, src, vec![Stream::quad()], false, None)
    }

    /// A program over `streams` (a triangle strip). `additive` sums into half floats; `post`,
    /// a fragment shader reading the first pass through its one sampler.
    pub fn new(vertex: &str, fragment: &str, streams: Vec<Stream>, additive: bool, post: Option<&str>) -> Result<Self> {
        let mut main = Pass::new(Program::glsl(vertex, fragment)?).geometry(streams);
        if additive {
            main = main.format(Format::Rgba16Float).blend(Blend::Additive);
        }
        Self::from_passes(main, post)
    }

    /// A single-colour triangle strip whose overlaps combine coverage, colour kept straight.
    pub fn coverage_strip(vertex: &str, fragment: &str, stream: Stream) -> Result<Self> {
        Self::from_passes(Pass::new(Program::glsl(vertex, fragment)?).geometry(vec![stream]).blend(Blend::Coverage), None)
    }

    fn from_passes(main: Pass, post: Option<&str>) -> Result<Self> {
        let mut builder = Effect::new().pass("main", main);
        if let Some(post) = post {
            let program = Program::fragment(post)?;
            let samplers = program.samplers();
            ensure!(samplers.len() == 1, "the post pass reads the first through one sampler2D");
            let sampler = samplers[0].clone();
            builder = builder.pass("post", Pass::new(program).input(&sampler, Input::pass("main")));
        }
        let effect = builder.build()?;
        let own = effect.surface();
        Ok(Self { effect, own })
    }

    /// The effect this shader draws.
    pub fn effect(&self) -> &Arc<Effect> {
        &self.effect
    }

    /// A new canvas sharing this shader's pipelines.
    pub fn surface(&self) -> Surface {
        self.effect.surface()
    }

    /// Paints the built-in canvas into logical `bounds`.
    pub fn paint(&self, window: &mut gpui::Window, bounds: gpui::Bounds<gpui::Pixels>, values: &[Value]) -> Result<()> {
        self.own.paint(window, bounds, values)
    }

    /// A frame of the built-in canvas at `size` physical pixels with `instances` instances.
    pub fn frame(&self, size: [usize; 2], instances: usize, values: &[Value]) -> Result<Arc<Snapshot>> {
        let frame = self.effect.frame().values(values).instances("main", instances)?;
        self.own.snapshot(size.map(|v| v as u32), frame)
    }

    /// A frame of the built-in canvas with the first stream's data replaced.
    pub fn frame_with_vertices(&self, size: [usize; 2], vertices: Vec<f32>, values: &[Value]) -> Result<Arc<Snapshot>> {
        let frame = self.effect.frame().values(values).vertices("main", vertices)?;
        self.own.snapshot(size.map(|v| v as u32), frame)
    }
}
