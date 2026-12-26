//! A compiled program: its vertex and fragment stages as naga modules, and what they expose,
//! reflected from naga rather than read from the source: each uniform's type, offset and
//! array stride, the samplers in binding order, and the vertex inputs.
//!
//! Bindings, whichever language the source is in (group 0):
//! - 0: the vertex stage's uniform block, 1: the fragment stage's;
//! - 2 + 2i: texture i, 3 + 2i: its sampler.
//!
//! GLSL (WebGL 1) is translated to that layout ([`crate::translate_program`]); WGSL is written
//! to it directly, with a `@vertex` and a `@fragment` entry point.

#[cfg(any(target_os = "windows", target_os = "macos"))]
use std::sync::{Arc, OnceLock};

use anyhow::{Context as _, Result, bail, ensure};

use crate::{Stage, Translated, translate_program};

/// A uniform's type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniformType {
    /// `float`, `vecN` (1-4 components).
    Float(u32),
    /// `int`, `ivecN`, WGSL `i32` / `vecN<i32>`.
    Int(u32),
    /// WGSL `u32` / `vecN<u32>`.
    Uint(u32),
    /// `matCxR`: columns, rows; columns 16 bytes apart (8 with two rows, as WGSL has them).
    Matrix(u32, u32),
}

impl UniformType {
    /// Floats an application passes for one element.
    pub fn components(self) -> u32 {
        match self {
            UniformType::Float(n) | UniformType::Int(n) | UniformType::Uint(n) => n,
            UniformType::Matrix(c, r) => c * r,
        }
    }
}

/// A member of a stage's uniform block, as naga lays it out.
#[derive(Clone, Debug, PartialEq)]
pub struct Uniform {
    pub name: String,
    pub ty: UniformType,
    /// Byte offset in the block.
    pub offset: u32,
    /// Elements, for an array.
    pub count: Option<u32>,
    /// Bytes between elements, for an array.
    pub stride: u32,
}

impl Uniform {
    /// Floats an application passes for the whole uniform (array elements packed tightly).
    pub fn floats(&self) -> usize {
        (self.ty.components() * self.count.unwrap_or(1)) as usize
    }

    /// Writes `values` (tightly packed) into the block at its layout.
    pub fn pack(&self, values: &[f32], block: &mut [u32]) -> Result<()> {
        ensure!(
            values.len() == self.floats(),
            "uniform {} takes {} floats, not {}",
            self.name,
            self.floats(),
            values.len()
        );
        let per = self.ty.components() as usize;
        for (element, chunk) in values.chunks(per).enumerate() {
            let base = (self.offset + element as u32 * self.stride) as usize / 4;
            match self.ty {
                UniformType::Float(_) => {
                    for (i, v) in chunk.iter().enumerate() {
                        block[base + i] = v.to_bits();
                    }
                }
                UniformType::Int(_) => {
                    for (i, v) in chunk.iter().enumerate() {
                        block[base + i] = (*v as i32) as u32;
                    }
                }
                UniformType::Uint(_) => {
                    for (i, v) in chunk.iter().enumerate() {
                        block[base + i] = *v as u32;
                    }
                }
                UniformType::Matrix(columns, rows) => {
                    // naga aligns a column as a vector of its rows: two rows 8 bytes apart.
                    let column = if rows == 2 { 2 } else { 4 };
                    for c in 0..columns as usize {
                        for r in 0..rows as usize {
                            block[base + c * column + r] = chunk[c * rows as usize + r].to_bits();
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// One compiled stage.
pub struct StageCode {
    pub module: naga::Module,
    pub info: naga::valid::ModuleInfo,
    /// The entry point's name in `module`.
    pub entry: String,
    pub uniforms: Vec<Uniform>,
    /// The uniform block's size in bytes (0 without one).
    pub block_size: u32,
    /// The samplers this stage reads, sorted by program-wide index. Both stages can
    /// share an index. Texture i uses binding 2 + 2i.
    pub samplers: Vec<(u32, String)>,
    /// Set by [`Program::assume_loops_end`].
    pub(crate) loops_end: bool,
    /// Backend code made once per program: HLSL bytecode, Metal source.
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    pub(crate) backend: OnceLock<Result<Arc<dyn std::any::Any + Send + Sync>, String>>,
}

impl std::fmt::Debug for StageCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StageCode")
            .field("entry", &self.entry)
            .field("uniforms", &self.uniforms)
            .field("samplers", &self.samplers)
            .finish()
    }
}

/// A vertex input: its location and component count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexInput {
    pub location: u32,
    pub components: u32,
}

/// A vertex and fragment stage, compiled and reflected.
#[derive(Debug)]
pub struct Program {
    pub vertex: StageCode,
    pub fragment: StageCode,
    /// Vertex inputs, by location.
    pub inputs: Vec<VertexInput>,
    samplers: Vec<String>,
}

impl Program {
    /// WebGL 1 GLSL, translated (see the crate docs).
    pub fn glsl(vertex: &str, fragment: &str) -> Result<Self> {
        Self::glsl_flipped(vertex, fragment, false)
    }

    /// WebGL 1 GLSL whose vertex shader ends by flipping `gl_Position.y`: for passes that
    /// keep WebGL's bottom-row-first idea of textures in an API whose textures start at the
    /// top (see [`crate::translate`]).
    pub fn glsl_flipped(vertex: &str, fragment: &str, flip_y: bool) -> Result<Self> {
        let (vs, fs) = translate_program(vertex, fragment, flip_y)?;
        let vertex = stage_from_glsl(&vs, vertex, Stage::Vertex).context("vertex shader")?;
        let fragment = stage_from_glsl(&fs, fragment, Stage::Fragment).context("fragment shader")?;
        Self::new(vertex, fragment)
    }

    /// WGSL with one `@vertex` and one `@fragment` entry point, bound as the crate docs say.
    pub fn wgsl(source: &str) -> Result<Self> {
        let module = naga::front::wgsl::parse_str(source)
            .map_err(|e| anyhow::anyhow!("WGSL: {}", e.emit_to_string(source)))?;
        let info = validate(&module).map_err(|e| anyhow::anyhow!("WGSL: {}", e.emit_to_string(source)))?;
        let entry = |stage| {
            module
                .entry_points
                .iter()
                .find(|e| e.stage == stage)
                .map(|e| e.name.clone())
                .with_context(|| format!("no {stage:?} entry point"))
        };
        let (vs_entry, fs_entry) = (entry(naga::ShaderStage::Vertex)?, entry(naga::ShaderStage::Fragment)?);
        let vertex = stage_code(module.clone(), info.clone(), vs_entry, 0)?;
        let fragment = stage_code(module, info, fs_entry, 1)?;
        Self::new(vertex, fragment)
    }

    fn new(vertex: StageCode, fragment: StageCode) -> Result<Self> {
        let inputs = vertex_inputs(&vertex)?;
        let mut all: Vec<(u32, String)> = vertex.samplers.iter().chain(&fragment.samplers).cloned().collect();
        all.sort();
        all.dedup();
        let mut samplers = Vec::with_capacity(all.len());
        for (i, (index, name)) in all.into_iter().enumerate() {
            ensure!(index as usize == i, "textures must take bindings 2, 4, 6 … without gaps (at {name})");
            samplers.push(name);
        }
        Ok(Self { vertex, fragment, inputs, samplers })
    }

    /// Leaves out the check naga adds to every loop to end one that doesn't, which on some GPUs
    /// slows a pass that loops over many samples. (Direct3D's compiler drops it by itself where
    /// it can tell how often a loop goes round.)
    ///
    /// # Safety
    ///
    /// Every loop in both shaders has to end, whatever their uniforms, textures and vertices
    /// hold: one that doesn't is undefined behaviour.
    pub unsafe fn assume_loops_end(mut self) -> Self {
        self.vertex.loops_end = true;
        self.fragment.loops_end = true;
        self
    }

    /// Every sampler the program reads, by name, in index order (texture i at binding
    /// 2 + 2i), from either stage.
    pub fn samplers(&self) -> &[String] {
        &self.samplers
    }

    /// Both stages.
    pub fn stages(&self) -> [(&StageCode, Stage); 2] {
        [(&self.vertex, Stage::Vertex), (&self.fragment, Stage::Fragment)]
    }
}

fn validate(module: &naga::Module) -> Result<naga::valid::ModuleInfo, Box<naga::WithSpan<naga::valid::ValidationError>>> {
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(module)
}

/// Parses translated GLSL, reporting errors at the lines of the shader as written.
fn stage_from_glsl(t: &Translated, original: &str, stage: Stage) -> Result<StageCode> {
    let naga_stage = match stage {
        Stage::Vertex => naga::ShaderStage::Vertex,
        Stage::Fragment => naga::ShaderStage::Fragment,
    };
    let module = naga::front::glsl::Frontend::default()
        .parse(&naga::front::glsl::Options::from(naga_stage), &t.glsl)
        .map_err(|e| {
            let lines: Vec<String> = e
                .errors
                .iter()
                .map(|error| at_line(t, original, error.meta, &error.kind.to_string()))
                .collect();
            anyhow::anyhow!("{}", lines.join("\n"))
        })?;
    let info = validate(&module).map_err(|e| {
        let message = e.as_inner().to_string();
        match e.spans().next() {
            Some((span, _)) => anyhow::anyhow!("{}", at_line(t, original, *span, &message)),
            None => anyhow::anyhow!("{message}"),
        }
    })?;
    stage_code(module, info, "main".into(), if stage == Stage::Vertex { 0 } else { 1 })
}

/// `message` at the line of the original shader that `span` of the translation came from.
fn at_line(t: &Translated, original: &str, span: naga::Span, message: &str) -> String {
    if !span.is_defined() {
        return message.to_string();
    }
    let line = span.location(&t.glsl).line_number as usize;
    match t.lines.get(line.saturating_sub(1)).copied().flatten() {
        Some(at) => {
            let text = original.lines().nth(at).unwrap_or("").trim();
            format!("line {}: {message}\n    {text}", at + 1)
        }
        None => format!("{message} (in code the translation added)"),
    }
}

fn stage_code(module: naga::Module, info: naga::valid::ModuleInfo, entry: String, block_binding: u32) -> Result<StageCode> {
    let entry_point = module
        .entry_points
        .iter()
        .find(|e| e.name == entry)
        .context("missing entry point")?;
    let used = info.get_entry_point(module.entry_points.iter().position(|e| e.name == entry).unwrap());
    let _ = entry_point;
    // A WGSL module holds both stages: each takes only the resources its entry point uses.
    let shared = module.entry_points.len() > 1;
    let mut uniforms = Vec::new();
    let mut block_size = 0;
    let mut samplers: Vec<(u32, String)> = Vec::new();
    let mut sampler_slots: Vec<u32> = Vec::new();
    let mut seen_bindings: Vec<u32> = Vec::new();
    for (handle, var) in module.global_variables.iter() {
        let Some(binding) = &var.binding else { continue };
        if shared && used[handle].is_empty() {
            continue;
        }
        ensure!(
            binding.group == 0,
            "resource {} is in group {}: everything must be in group 0",
            var.name.as_deref().unwrap_or(""),
            binding.group
        );
        ensure!(
            !seen_bindings.contains(&binding.binding),
            "two resources share binding {}",
            binding.binding
        );
        seen_bindings.push(binding.binding);
        match (&var.space, binding.binding) {
            (naga::AddressSpace::Uniform, b) if b == block_binding => {
                let naga::TypeInner::Struct { members, span } = &module.types[var.ty].inner else {
                    bail!("the uniform block isn't a struct");
                };
                block_size = *span;
                for m in members {
                    uniforms.push(uniform(&module, m)?);
                }
            }
            (naga::AddressSpace::Uniform, b) => {
                bail!("a uniform block at binding {b}: the vertex stage's is 0, the fragment stage's 1")
            }
            (naga::AddressSpace::Handle, b) if b >= 2 && b % 2 == 0 => {
                match &module.types[var.ty].inner {
                    naga::TypeInner::Image {
                        dim: naga::ImageDimension::D2,
                        arrayed: false,
                        class: naga::ImageClass::Sampled { kind: naga::ScalarKind::Float, multi: false },
                    } => {
                        samplers.push(((b - 2) / 2, var.name.clone().unwrap_or_default()));
                    }
                    other => bail!("binding {b} must be a single-sampled 2D float texture, not {other:?}"),
                }
            }
            (naga::AddressSpace::Handle, b) if b >= 3 && b % 2 == 1 => {
                match &module.types[var.ty].inner {
                    naga::TypeInner::Sampler { comparison: false } => {
                        sampler_slots.push((b - 3) / 2);
                    }
                    other => bail!("binding {b} must be a filtering sampler, not {other:?}"),
                }
            }
            (space, b) => bail!("a {space:?} resource at binding {b} this can't bind"),
        }
    }
    for s in sampler_slots {
        ensure!(
            samplers.iter().any(|(idx, _)| *idx == s),
            "sampler at binding {} has no matching texture at binding {}",
            3 + 2 * s,
            2 + 2 * s
        );
    }
    samplers.sort();
    Ok(StageCode {
        module, info, entry, uniforms, block_size, samplers, loops_end: false,
        #[cfg(any(target_os = "windows", target_os = "macos"))]
        backend: OnceLock::new(),
    })
}

fn uniform(module: &naga::Module, member: &naga::StructMember) -> Result<Uniform> {
    let name = member.name.clone().unwrap_or_default();
    let element = |ty: &naga::TypeInner| -> Result<UniformType> {
        Ok(match ty {
            naga::TypeInner::Scalar(s) if s.kind == naga::ScalarKind::Float && s.width == 4 => UniformType::Float(1),
            naga::TypeInner::Scalar(s) if s.kind == naga::ScalarKind::Sint && s.width == 4 => UniformType::Int(1),
            naga::TypeInner::Scalar(s) if s.kind == naga::ScalarKind::Uint && s.width == 4 => UniformType::Uint(1),
            naga::TypeInner::Vector { size, scalar } if scalar.kind == naga::ScalarKind::Float && scalar.width == 4 => {
                UniformType::Float(*size as u32)
            }
            naga::TypeInner::Vector { size, scalar } if scalar.kind == naga::ScalarKind::Sint && scalar.width == 4 => {
                UniformType::Int(*size as u32)
            }
            naga::TypeInner::Vector { size, scalar } if scalar.kind == naga::ScalarKind::Uint && scalar.width == 4 => {
                UniformType::Uint(*size as u32)
            }
            naga::TypeInner::Matrix { columns, rows, scalar }
                if scalar.kind == naga::ScalarKind::Float && scalar.width == 4 =>
            {
                UniformType::Matrix(*columns as u32, *rows as u32)
            }
            other => bail!("uniform {name} has a type this can't fill: {other:?}"),
        })
    };
    let inner = &module.types[member.ty].inner;
    Ok(match inner {
        naga::TypeInner::Array { base, size: naga::ArraySize::Constant(count), stride } => Uniform {
            name: name.clone(),
            ty: element(&module.types[*base].inner)?,
            offset: member.offset,
            count: Some(count.get()),
            stride: *stride,
        },
        other => Uniform { name: name.clone(), ty: element(other)?, offset: member.offset, count: None, stride: 0 },
    })
}

fn vertex_inputs(vertex: &StageCode) -> Result<Vec<VertexInput>> {
    let entry = vertex
        .module
        .entry_points
        .iter()
        .find(|e| e.name == vertex.entry)
        .context("missing entry point")?;
    let mut inputs = Vec::new();
    let mut add = |binding: &Option<naga::Binding>, ty: naga::Handle<naga::Type>| -> Result<()> {
        if let Some(naga::Binding::Location { location, .. }) = binding {
            let components = match &vertex.module.types[ty].inner {
                naga::TypeInner::Scalar(_) => 1,
                naga::TypeInner::Vector { size, .. } => *size as u32,
                other => bail!("vertex input {location} has a type this can't feed: {other:?}"),
            };
            inputs.push(VertexInput { location: *location, components });
        }
        Ok(())
    };
    for argument in &entry.function.arguments {
        match &vertex.module.types[argument.ty].inner {
            naga::TypeInner::Struct { members, .. } => {
                for m in members {
                    add(&m.binding, m.ty)?;
                }
            }
            _ => add(&argument.binding, argument.ty)?,
        }
    }
    inputs.sort_by_key(|i| i.location);
    for (i, input) in inputs.iter().enumerate() {
        ensure!(input.location as usize == i, "vertex inputs must take locations 0, 1, 2 … without gaps");
    }
    Ok(inputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VS: &str = "attribute vec2 position;
attribute vec4 colour;
varying vec4 v_colour;
uniform vec2 u_offset;
void main() {
    v_colour = colour;
    gl_Position = vec4(position + u_offset, 0.0, 1.0);
}";

    const FS: &str = "precision mediump float;
uniform float u_gain;
uniform vec3 u_points[3];
uniform mat3 u_turn;
uniform int u_mode;
uniform sampler2D u_a;
uniform sampler2D u_b;
varying vec4 v_colour;
void main() {
    vec2 t = (u_turn * vec3(1.0, 0.0, 0.0)).xy;
    gl_FragColor = v_colour * u_gain + vec4(u_points[2], float(u_mode)) * t.x
        + texture2D(u_a, t) + texture2D(u_b, t);
}";

    #[test]
    fn reflects_uniforms_samplers_and_inputs_from_naga() {
        let p = Program::glsl(VS, FS).unwrap();
        assert_eq!(p.inputs, [VertexInput { location: 0, components: 2 }, VertexInput { location: 1, components: 4 }]);
        assert_eq!(p.vertex.uniforms.len(), 1);
        assert_eq!(p.vertex.uniforms[0].ty, UniformType::Float(2));
        let fs = &p.fragment;
        let by = |n: &str| fs.uniforms.iter().find(|u| u.name == n).unwrap().clone();
        assert_eq!(by("u_gain").ty, UniformType::Float(1));
        let points = by("u_points");
        assert_eq!((points.ty, points.count, points.stride), (UniformType::Float(3), Some(3), 16));
        assert_eq!(by("u_turn").ty, UniformType::Matrix(3, 3));
        assert_eq!(by("u_mode").ty, UniformType::Int(1));
        assert_eq!(p.samplers(), ["u_a", "u_b"]);
    }

    #[test]
    fn packs_arrays_matrices_and_ints_at_their_strides() {
        let p = Program::glsl(VS, FS).unwrap();
        let fs = &p.fragment;
        let mut block = vec![0u32; fs.block_size as usize / 4];
        let by = |n: &str| fs.uniforms.iter().find(|u| u.name == n).unwrap().clone();
        by("u_points").pack(&[1., 2., 3., 4., 5., 6., 7., 8., 9.], &mut block).unwrap();
        let points = by("u_points");
        let at = |i: u32| f32::from_bits(block[(points.offset / 4 + i) as usize]);
        // Each vec3 starts a 16-byte slot.
        assert_eq!([at(0), at(1), at(2), at(4), at(8), at(10)], [1., 2., 3., 4., 7., 9.]);
        by("u_turn").pack(&[1., 2., 3., 4., 5., 6., 7., 8., 9.], &mut block).unwrap();
        let turn = by("u_turn").offset / 4;
        // Each column starts a 16-byte slot: the second column's first value is the fourth.
        assert_eq!(f32::from_bits(block[turn as usize + 4]), 4.);
        assert_eq!(f32::from_bits(block[turn as usize + 10]), 9.);
        by("u_mode").pack(&[2.], &mut block).unwrap();
        assert_eq!(block[by("u_mode").offset as usize / 4] as i32, 2);
        assert!(by("u_gain").pack(&[1., 2.], &mut block).is_err());
    }

    #[test]
    fn regression_precision_preserves_the_following_statement() {
        Program::fragment("precision mediump float; void main() { gl_FragColor = vec4(1.0); }").unwrap();
    }

    #[test]
    fn errors_name_the_line_of_the_shader_as_written() {
        let fs = "precision mediump float;
uniform float u_gain;
void main() {
    gl_FragColor = vec4(u_gain) + undefined_thing;
}";
        let error = format!("{:#}", Program::glsl(VS, fs).unwrap_err());
        assert!(error.contains("line 4"), "{error}");
        assert!(error.contains("undefined_thing"), "{error}");
    }

    #[test]
    fn vertex_shaders_read_textures_at_level_zero() {
        let vs = "attribute vec2 position;
uniform sampler2D u_height;
void main() {
    float h = texture2D(u_height, (position + 1.0) * 0.5).r;
    gl_Position = vec4(position.x, position.y + h, 0.0, 1.0);
}";
        let fs = "precision mediump float;
uniform sampler2D u_colour;
void main() { gl_FragColor = texture2D(u_colour, vec2(0.5)); }";
        let p = Program::glsl(vs, fs).unwrap();
        // One binding each, the fragment shader's after the vertex shader's.
        assert_eq!(p.vertex.samplers, [(0, "u_height".to_string())]);
        assert_eq!(p.fragment.samplers, [(1, "u_colour".to_string())]);
        assert_eq!(p.samplers(), ["u_height", "u_colour"]);
    }

    #[test]
    fn regression_wgsl_mat2_has_two_word_columns() {
        let p = Program::wgsl(
            "struct Params { transform: mat2x2<f32> }
@group(0) @binding(0) var<uniform> params: Params;
@vertex fn vs(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4(params.transform * pos, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0); }",
        )
        .unwrap();
        let mut block = vec![0; p.vertex.block_size as usize / 4];
        let values = [1f32, 2., 3., 4.];
        p.vertex.uniforms[0].pack(&values, &mut block).unwrap();
        assert_eq!(block[..4], values.map(f32::to_bits));
    }

    #[test]
    fn wgsl_programs_reflect_the_same_way() {
        let p = Program::wgsl(
            "struct VsParams { offset: vec2<f32> }
@group(0) @binding(0) var<uniform> vs_params: VsParams;
struct FsParams { tint: vec4<f32>, weights: array<vec4<f32>, 2> }
@group(0) @binding(1) var<uniform> fs_params: FsParams;
@group(0) @binding(2) var t_image: texture_2d<f32>;
@group(0) @binding(3) var s_image: sampler;
struct Out { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs(@location(0) position: vec2<f32>) -> Out {
    return Out(vec4(position + vs_params.offset, 0.0, 1.0), position);
}
@fragment fn fs(input: Out) -> @location(0) vec4<f32> {
    return textureSample(t_image, s_image, input.uv) * fs_params.tint + fs_params.weights[1];
}",
        )
        .unwrap();
        assert_eq!(p.vertex.entry, "vs");
        assert_eq!(p.fragment.entry, "fs");
        assert_eq!(p.inputs, [VertexInput { location: 0, components: 2 }]);
        assert_eq!(p.samplers(), ["t_image"]);
        assert_eq!(p.fragment.uniforms[1].count, Some(2));
    }

    #[test]
    fn wgsl_validates_groups_bindings_scalar_widths_and_uint_packing() {
        let base_vs = "@vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4(p, 0.0, 1.0); }\n";
        // Non-zero bind group is rejected.
        let wrong_group = format!(
            "{base_vs}struct P {{ x: f32 }}\n@group(1) @binding(1) var<uniform> p: P;\n@fragment fn fs() -> @location(0) vec4<f32> {{ return vec4(p.x); }}"
        );
        assert!(Program::wgsl(&wrong_group).is_err());

        // Texture at odd binding or non-2D-float texture is rejected.
        let odd_texture = format!(
            "{base_vs}@group(0) @binding(3) var t: texture_2d<f32>;\n@fragment fn fs() -> @location(0) vec4<f32> {{ return textureLoad(t, vec2(0), 0); }}"
        );
        assert!(Program::wgsl(&odd_texture).is_err());
        let cube_texture = format!(
            "{base_vs}@group(0) @binding(2) var t: texture_cube<f32>;\n@group(0) @binding(3) var s: sampler;\n@fragment fn fs() -> @location(0) vec4<f32> {{ return textureSample(t, s, vec3(1.0)); }}"
        );
        assert!(Program::wgsl(&cube_texture).is_err());

        // Orphan sampler with no matching texture at 2 + 2i is rejected.
        let mismatched_sampler = format!(
            "{base_vs}@group(0) @binding(2) var t: texture_2d<f32>;\n@group(0) @binding(5) var s: sampler;\n@fragment fn fs() -> @location(0) vec4<f32> {{ return textureSample(t, s, vec2(0.5)); }}"
        );
        assert!(Program::wgsl(&mismatched_sampler).is_err());

        // Non-32-bit uniform scalars (`f16`) are rejected instead of panicking during packing.
        let f16_uniform = format!(
            "enable f16;\n{base_vs}struct P {{ x: f16 }}\n@group(0) @binding(1) var<uniform> p: P;\n@fragment fn fs() -> @location(0) vec4<f32> {{ return vec4(f32(p.x)); }}"
        );
        assert!(Program::wgsl(&f16_uniform).is_err());

        // WGSL `u32` uniforms above i32::MAX pack without saturating to i32::MAX.
        let u32_prog = Program::wgsl(&format!(
            "{base_vs}struct P {{ mask: u32 }}\n@group(0) @binding(1) var<uniform> p: P;\n@fragment fn fs() -> @location(0) vec4<f32> {{ return vec4(f32(p.mask)); }}"
        ))
        .unwrap();
        assert_eq!(u32_prog.fragment.uniforms[0].ty, UniformType::Uint(1));
        let mut block = [0u32; 1];
        u32_prog.fragment.uniforms[0].pack(&[3_000_000_000.0], &mut block).unwrap();
        assert_eq!(block[0], 3_000_000_000u32);
    }
}
