//! wgpu: each pass's naga modules handed to wgpu as they are, pipelines made once per effect
//! and device, targets once per surface, or per effect where surfaces can share them, and
//! uniform buffers and bind groups once per surface; a frame records into GPUI's own command
//! encoder, before its window pass, unless the surface already shows it.

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use anyhow::{Context as _, Result, ensure};

use super::{Canvas, Shared, Uploads};
use crate::{Address, Blend, Filter, Format, Image, ImageData, Read, Snapshot, StageCode, Topology};

pub(crate) const NAME: &str = "wgpu";

/// A frame drawn by GPUI's wgpu renderer.
#[derive(Debug)]
pub struct Frame(pub Arc<Snapshot>);

struct Pipeline {
    /// Render pipelines by blend mode, made as draws ask for them.
    variants: Vec<(Blend, wgpu::RenderPipeline)>,
    vs: wgpu::ShaderModule,
    fs: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    streams: Vec<wgpu::Buffer>,
    indices: Option<(wgpu::Buffer, u32)>,
}

impl Pipeline {
    /// Makes the render pipeline for `blend` if there isn't one.
    fn variant(&mut self, device: &wgpu::Device, pass: &crate::effect::BuiltPass, blend: Blend) {
        if self.variants.iter().any(|(b, _)| *b == blend) {
            return;
        }
        let program = &pass.pass.program;
        let mut attributes: Vec<Vec<wgpu::VertexAttribute>> = Vec::new();
        let mut location = 0;
        for s in &pass.pass.streams {
            let mut offset = 0;
            let mut list = Vec::new();
            for &w in &s.widths {
                list.push(wgpu::VertexAttribute {
                    format: [wgpu::VertexFormat::Float32, wgpu::VertexFormat::Float32x2, wgpu::VertexFormat::Float32x3, wgpu::VertexFormat::Float32x4][w - 1],
                    offset,
                    shader_location: location,
                });
                offset += 4 * w as u64;
                location += 1;
            }
            attributes.push(list);
        }
        let buffers: Vec<Option<wgpu::VertexBufferLayout>> = pass
            .pass
            .streams
            .iter()
            .zip(&attributes)
            .map(|(s, attributes)| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: 4 * s.widths.iter().sum::<usize>() as u64,
                    step_mode: if s.per_instance { wgpu::VertexStepMode::Instance } else { wgpu::VertexStepMode::Vertex },
                    attributes,
                })
            })
            .collect();
        let strip = pass.pass.topology == Topology::TriangleStrip;
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&pass.name),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.vs,
                entry_point: Some(&program.vertex.entry),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology: if strip { wgpu::PrimitiveTopology::TriangleStrip } else { wgpu::PrimitiveTopology::TriangleList },
                // An indexed strip names its index format.
                strip_index_format: (strip && pass.pass.indices.is_some()).then_some(wgpu::IndexFormat::Uint32),
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.fs,
                entry_point: Some(&program.fragment.entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format(pass.pass.format),
                    blend: blend_state(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.variants.push((blend, pipeline));
    }
}

#[derive(Default)]
struct Cache {
    device: Option<wgpu::Device>,
    pipelines: Vec<Pipeline>,
    images: Uploads<wgpu::TextureView>,
    targets: Shared<Target>,
    /// Clear, for samplers with nothing to read yet.
    empty: Option<wgpu::TextureView>,
}

struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// As GPUI takes it.
    shown: gpui_renderer_wgpu::WgpuTexture,
}

/// What a pass's draws bind, kept for as long as they bind the same.
#[derive(Default)]
struct Bound {
    /// Per stage: its uniform buffer, a block per draw, and the words in it.
    blocks: [Option<(wgpu::Buffer, Vec<u32>)>; 2],
    /// Bind groups shared across draws with matching textures, with last-used tick for LRU eviction.
    groups: Vec<(Vec<wgpu::TextureView>, wgpu::BindGroup, u64)>,
    tick: u64,
}

#[derive(Default)]
struct State {
    device: Option<wgpu::Device>,
    canvas: Canvas<Target>,
    /// Per pass.
    bound: Vec<Bound>,
    /// Per (pass, stream slot): a buffer for replaced stream data.
    dynamic: HashMap<(usize, usize), wgpu::Buffer>,
    /// Shared per-frame submission token from the last frame that drew.
    ran: Option<Arc<gpui_renderer_wgpu::FrameSubmitted>>,
    scratch: Vec<u32>,
    views_scratch: Vec<wgpu::TextureView>,
}

impl State {
    /// Takes back the last frame if its commands were dropped before they ran, which GPUI does
    /// when it can't record the rest of the window's frame.
    fn settle(&mut self) {
        if self.ran.as_ref().is_some_and(|ran| ran.is_dropped()) {
            self.canvas.undo();
            for b in &mut self.bound {
                for (_, held) in b.blocks.iter_mut().flatten() {
                    held.clear();
                }
            }
            self.ran = None;
        }
    }
}

fn texture_format(format: Format) -> wgpu::TextureFormat {
    match format {
        Format::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
        Format::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
    }
}

fn blend_state(blend: Blend) -> Option<wgpu::BlendState> {
    use wgpu::{BlendComponent as C, BlendFactor as F, BlendOperation as O};
    let c = |src, dst| C { src_factor: src, dst_factor: dst, operation: O::Add };
    Some(match blend {
        Blend::Replace => return None,
        Blend::Alpha => wgpu::BlendState { color: c(F::SrcAlpha, F::OneMinusSrcAlpha), alpha: c(F::One, F::OneMinusSrcAlpha) },
        Blend::SrcAlpha => wgpu::BlendState { color: c(F::SrcAlpha, F::OneMinusSrcAlpha), alpha: c(F::SrcAlpha, F::OneMinusSrcAlpha) },
        Blend::Premultiplied => wgpu::BlendState { color: c(F::One, F::OneMinusSrcAlpha), alpha: c(F::One, F::OneMinusSrcAlpha) },
        Blend::Additive => wgpu::BlendState { color: c(F::One, F::One), alpha: c(F::One, F::One) },
        Blend::Coverage => wgpu::BlendState { color: c(F::One, F::Zero), alpha: c(F::One, F::OneMinusSrcAlpha) },
        Blend::Constant => wgpu::BlendState { color: c(F::Constant, F::OneMinusConstant), alpha: c(F::One, F::Zero) },
    })
}

/// The checks wgpu adds to a stage: all it has, but for loops the application says end.
fn checks(code: &StageCode) -> wgpu::ShaderRuntimeChecks {
    wgpu::ShaderRuntimeChecks { force_loop_bounding: !code.loops_end, ..wgpu::ShaderRuntimeChecks::checked() }
}

fn module(device: &wgpu::Device, code: &StageCode) -> wgpu::ShaderModule {
    let source = wgpu::ShaderSource::Naga(Cow::Owned(code.module.clone()));
    // SAFETY: only the check on loops can be missing, and then `Program::assume_loops_end`'s
    // caller has vouched for them.
    unsafe { device.create_shader_module_trusted(wgpu::ShaderModuleDescriptor { label: Some("gpui-webgl"), source }, checks(code)) }
}

fn build(device: &wgpu::Device, snapshot: &Snapshot) -> Result<Vec<Pipeline>> {
    use wgpu::util::DeviceExt as _;
    let mut pipelines = Vec::new();
    for p in &snapshot.effect().passes {
        let program = &p.pass.program;
        let mut entries = Vec::new();
        let uniform = |binding, visibility, size: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(size as u64),
            },
            count: None,
        };
        if program.vertex.block_size > 0 {
            entries.push(uniform(0, wgpu::ShaderStages::VERTEX, program.vertex.block_size));
        }
        if program.fragment.block_size > 0 {
            entries.push(uniform(1, wgpu::ShaderStages::FRAGMENT, program.fragment.block_size));
        }
        for j in 0..program.samplers().len() as u32 {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 2 + 2 * j,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 3 + 2 * j,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gpui-webgl"), entries: &entries });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpui-webgl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let (vs, fs) = (module(device, &program.vertex), module(device, &program.fragment));
        let address = match p.pass.address {
            Address::Clamp => wgpu::AddressMode::ClampToEdge,
            Address::Repeat => wgpu::AddressMode::Repeat,
            Address::Mirror => wgpu::AddressMode::MirrorRepeat,
        };
        let filter = match p.pass.filter {
            Filter::Linear => wgpu::FilterMode::Linear,
            Filter::Nearest => wgpu::FilterMode::Nearest,
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gpui-webgl"),
            address_mode_u: address,
            address_mode_v: address,
            address_mode_w: address,
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
        });
        let streams = p
            .pass
            .streams
            .iter()
            .map(|s| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gpui-webgl stream"),
                    contents: as_bytes(&s.data),
                    usage: wgpu::BufferUsages::VERTEX,
                })
            })
            .collect();
        let indices = p.pass.indices.as_ref().map(|i| {
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gpui-webgl indices"),
                contents: as_bytes(i),
                usage: wgpu::BufferUsages::INDEX,
            });
            (buffer, i.len() as u32)
        });
        let mut pipeline = Pipeline { variants: Vec::new(), vs, fs, pipeline_layout, layout, sampler, streams, indices };
        pipeline.variant(device, p, p.pass.blend);
        pipelines.push(pipeline);
    }
    Ok(pipelines)
}

fn as_bytes<T: Copy>(data: &[T]) -> &[u8] {
    // SAFETY: plain numbers; the bytes live as long as `data`.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

/// A target; wgpu starts textures clear, so a persistent pass's first frame starts from nothing.
fn target(device: &wgpu::Device, size: [u32; 2], format: Format) -> Result<Target> {
    let limit = device.limits().max_texture_dimension_2d;
    ensure!(
        size.iter().all(|&s| (1..=limit).contains(&s)),
        "target size {size:?} exceeds device limit {limit}"
    );
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gpui-webgl target"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: texture_format(format),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&Default::default());
    let shown = gpui_renderer_wgpu::WgpuTexture::from_view(device, &texture, view.clone())?;
    Ok(Target { texture, view, shown })
}

impl gpui_renderer_wgpu::WgpuSurfacePass for Frame {
    fn encode(&self, ctx: &mut gpui_renderer_wgpu::WgpuSurfaceContext<'_>) -> Result<gpui_renderer_wgpu::WgpuTexture> {
        let snapshot = &self.0;
        snapshot.with_cache(NAME, Cache::default, |cache| {
            if cache.device.as_ref() != Some(ctx.device) || cache.pipelines.is_empty() {
                let empty = Some(target(ctx.device, [1, 1], Format::Rgba8)?.view);
                *cache = Cache { device: Some(ctx.device.clone()), pipelines: build(ctx.device, snapshot)?, empty, ..Default::default() };
            }
            cache.images.prune();
            snapshot.with_state(NAME, State::default, |state| {
                if state.device.as_ref() != Some(ctx.device) {
                    *state = State { device: Some(ctx.device.clone()), ..Default::default() };
                }
                state.settle();
                if let Some(now) = state.canvas.changed(snapshot) {
                    draw(ctx, snapshot, cache, state)?;
                    state.ran = Some(ctx.submitted.clone());
                    state.canvas.drew(snapshot, now);
                }
                Ok(state.canvas.output(snapshot.effect()).context("no output")?.shown.clone())
            })
        })
    }
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, image: &Image) -> Result<wgpu::TextureView> {
    let (w, h) = image.size();
    let limit = device.limits().max_texture_dimension_2d;
    ensure!(
        (1..=limit).contains(&w) && (1..=limit).contains(&h),
        "image {w}x{h} exceeds device limit {limit}"
    );
    let (bytes, pitch) = image.bytes();
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gpui-webgl image"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: match &image.data {
            ImageData::Rgba8 { bgra: true, .. } => wgpu::TextureFormat::Bgra8Unorm,
            ImageData::Float { channels: 1, .. } => wgpu::TextureFormat::R16Float,
            ImageData::Float { .. } => wgpu::TextureFormat::Rgba16Float,
            _ => wgpu::TextureFormat::Rgba8Unorm,
        },
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        texture.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch), rows_per_image: None },
        size,
    );
    Ok(texture.create_view(&Default::default()))
}

/// `image`'s view on `device`: its upload, or another surface's output.
fn image_view(device: &wgpu::Device, queue: &wgpu::Queue, images: &mut Uploads<wgpu::TextureView>, image: &Image) -> Result<Option<wgpu::TextureView>> {
    match &image.data {
        ImageData::Surface(surface) => {
            let mut map = surface.state.lock().map_err(|_| anyhow::anyhow!("poisoned"))?;
            let state = map.get_mut(NAME).and_then(|s| s.downcast_mut::<State>()).filter(|s| s.device.as_ref() == Some(device));
            Ok(state.and_then(|s| {
                s.settle();
                s.canvas.output(&surface.effect).map(|t| t.view.clone())
            }))
        }
        _ => images.get(image, |image| upload(device, queue, image)).map(Some),
    }
}

fn write_staged(
    ctx: &mut gpui_renderer_wgpu::WgpuSurfaceContext<'_>,
    buffer: &wgpu::Buffer,
    bytes: &[u8],
) {
    if let Some(size) = wgpu::BufferSize::new(bytes.len() as u64) {
        ctx.staging_belt.write_buffer(ctx.encoder, buffer, 0, size).copy_from_slice(bytes);
    }
}

fn draw(
    ctx: &mut gpui_renderer_wgpu::WgpuSurfaceContext<'_>,
    snapshot: &Snapshot,
    cache: &mut Cache,
    state: &mut State,
) -> Result<()> {
    let effect = snapshot.effect();
    // Before anything is drawn: a frame whose images can't be had leaves its targets alone.
    let images = snapshot.images.iter().map(|image| image_view(ctx.device, ctx.queue, &mut cache.images, image)).collect::<Result<Vec<_>>>()?;
    state.bound.resize_with(effect.passes.len(), Default::default);
    let align = ctx.device.limits().min_uniform_buffer_offset_alignment as u64;
    for (i, (p, pipeline)) in effect.passes.iter().zip(&mut cache.pipelines).enumerate() {
        let data = &snapshot.packed.passes[i];
        let bound = &mut state.bound[i];
        if !data.drawn {
            *bound = Default::default();
            continue;
        }
        let out = state.canvas.target(effect, i, data.size, &mut cache.targets, || target(ctx.device, data.size, p.pass.format))?;
        let load = match p.pass.clear {
            Some([r, g, b, a]) => wgpu::LoadOp::Clear(wgpu::Color { r: r as f64, g: g as f64, b: b as f64, a: a as f64 }),
            None => {
                if let Some(last) = state.canvas.before(effect, i, data.size) {
                    ctx.encoder.copy_texture_to_texture(last.texture.as_image_copy(), out.texture.as_image_copy(), out.texture.size());
                }
                wgpu::LoadOp::Load
            }
        };
        let program = &p.pass.program;
        // Each draw's blocks, `align` apart in one buffer per stage.
        let mut sizes = [0u64; 2];
        let mut steps = [0u32; 2];
        for (stage, code) in [&program.vertex, &program.fragment].into_iter().enumerate() {
            if code.block_size == 0 || data.draws.is_empty() {
                continue;
            }
            let size = (code.block_size as u64).next_multiple_of(16);
            sizes[stage] = size;
            let stride = size.next_multiple_of(align);
            steps[stage] = stride as u32;
            let step = stride as usize / 4;
            state.scratch.clear();
            state.scratch.resize(step * data.draws.len(), 0);
            for (words, d) in state.scratch.chunks_exact_mut(step).zip(&data.draws) {
                let block = snapshot.block(d, stage);
                words[..block.len()].copy_from_slice(block);
            }
            let bytes = as_bytes(&state.scratch);
            let wanted = bytes.len() as u64;
            let slot = &mut bound.blocks[stage];
            if slot.as_ref().is_none_or(|(buffer, _)| buffer.size() < wanted) {
                let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpui-webgl uniforms"),
                    size: wanted,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                *slot = Some((buffer, Vec::new()));
                bound.groups.clear();
            }
            let (buffer, held) = slot.as_mut().unwrap();
            if held != &state.scratch {
                write_staged(ctx, buffer, bytes);
                held.clear();
                held.extend_from_slice(&state.scratch);
            }
        }
        // Reading a pass with two targets goes back and forth between two groups.
        let kept = 1 + usize::from(p.reads.iter().any(|r| matches!(r, Read::Pass(k) | Read::Previous(k) if effect.passes[*k].doubled)));
        let max_groups = (kept * data.draws.len()).max(kept);
        let n_offsets = usize::from(sizes[0] > 0) + usize::from(sizes[1] > 0);
        let mut draw_bindings = Vec::with_capacity(data.draws.len());
        for (k, d) in data.draws.iter().enumerate() {
            pipeline.variant(ctx.device, p, d.blend);
            state.views_scratch.clear();
            for (read, image) in p.reads.iter().zip(snapshot.reads(d)) {
                let view = match image {
                    Some(image) => images[*image].as_ref(),
                    None => state.canvas.read(effect, read).map(|t| &t.view),
                };
                state.views_scratch.push(view.or(cache.empty.as_ref()).context("no empty texture")?.clone());
            }
            bound.tick += 1;
            let tick = bound.tick;
            let group_idx = if let Some(idx) = bound.groups.iter().position(|(of, _, _)| of.as_slice() == state.views_scratch.as_slice()) {
                bound.groups[idx].2 = tick;
                idx
            } else {
                let mut entries: Vec<wgpu::BindGroupEntry> = Vec::new();
                for (stage, block) in bound.blocks.iter().enumerate() {
                    if let (Some((buffer, _)), Some(size)) = (block, wgpu::BufferSize::new(sizes[stage])) {
                        entries.push(wgpu::BindGroupEntry {
                            binding: stage as u32,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: Some(size) }),
                        });
                    }
                }
                for (j, view) in state.views_scratch.iter().enumerate() {
                    entries.push(wgpu::BindGroupEntry { binding: 2 + 2 * j as u32, resource: wgpu::BindingResource::TextureView(view) });
                    entries.push(wgpu::BindGroupEntry { binding: 3 + 2 * j as u32, resource: wgpu::BindingResource::Sampler(&pipeline.sampler) });
                }
                let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gpui-webgl"),
                    layout: &pipeline.layout,
                    entries: &entries,
                });
                let idx = bound.groups.len();
                bound.groups.push((state.views_scratch.clone(), group, tick));
                idx
            };
            let mut offsets = [0u32; 2];
            let mut m = 0;
            for stage in 0..2 {
                if sizes[stage] > 0 {
                    offsets[m] = k as u32 * steps[stage];
                    m += 1;
                }
            }
            draw_bindings.push((group_idx, offsets));
        }
        for (slot, vertices) in data.streams.iter().enumerate() {
            if let Some(vertices) = vertices {
                let capacity = std::mem::size_of_val(p.pass.streams[slot].data.as_slice()) as u64;
                let buffer = state.dynamic.entry((i, slot)).or_insert_with(|| {
                    ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gpui-webgl vertices"),
                        size: capacity,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                });
                write_staged(ctx, buffer, as_bytes(&vertices.data));
            }
        }
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(&p.name),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out.view,
                resolve_target: None,
                ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                depth_slice: None,
            })],
            ..Default::default()
        });
        for (slot, buffer) in pipeline.streams.iter().enumerate() {
            let buffer = match (data.streams.get(slot).and_then(Option::as_ref), state.dynamic.get(&(i, slot))) {
                (Some(_), Some(dynamic)) => dynamic,
                _ => buffer,
            };
            pass.set_vertex_buffer(slot as u32, buffer.slice(..));
        }
        if let Some((buffer, _)) = &pipeline.indices {
            pass.set_index_buffer(buffer.slice(..), wgpu::IndexFormat::Uint32);
        }
        for (d, (group_idx, offsets)) in data.draws.iter().zip(&draw_bindings) {
            let variant = &pipeline.variants.iter().find(|(b, _)| *b == d.blend).context("no pipeline")?.1;
            pass.set_pipeline(variant);
            pass.set_bind_group(0, &bound.groups[*group_idx].1, &offsets[..n_offsets]);
            let [x, y, width, height] = d.rect(data.size);
            pass.set_viewport(x, y, width, height, 0., 1.);
            let k = d.constant as f64;
            pass.set_blend_constant(wgpu::Color { r: k, g: k, b: k, a: k });
            let instances = 0..data.instances as u32;
            match &pipeline.indices {
                Some((_, count)) => pass.draw_indexed(0..*count, 0, instances),
                None => pass.draw(0..data.vertex_count as u32, instances),
            }
        }
        drop(pass);
        if data.draws.is_empty() {
            bound.groups.clear();
        } else if bound.groups.len() > max_groups {
            bound.groups.sort_by_key(|(_, _, tick)| *tick);
            bound.groups.drain(..bound.groups.len() - max_groups);
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::{Effect, Image, Input, Pass, Program, Stream, Surface, backend::tests::{Gpu, SCRIBBLE, half_to_byte}};
    use gpui_renderer_wgpu::WgpuSurfacePass as _;
    use std::{mem::ManuallyDrop, sync::{LazyLock, mpsc}, thread};

    /// A device for the tests every backend runs.
    pub(in crate::backend) struct Wgpu {
        device: wgpu::Device,
        queue: wgpu::Queue,
    }

    impl Wgpu {
        /// Records a frame with these surfaces in it.
        fn record(
            &self,
            frames: &[Arc<Snapshot>],
            belt: &mut wgpu::util::StagingBelt,
            submitted: &Arc<gpui_renderer_wgpu::FrameSubmitted>,
        ) -> wgpu::CommandEncoder {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            for f in frames {
                let mut ctx = gpui_renderer_wgpu::WgpuSurfaceContext {
                    device: &self.device,
                    queue: &self.queue,
                    encoder: &mut encoder,
                    staging_belt: belt,
                    submitted,
                };
                Frame(f.clone()).encode(&mut ctx).unwrap();
            }
            belt.finish();
            encoder
        }
    }

    impl Gpu for Wgpu {
        type Output = wgpu::Texture;
        type Texture = wgpu::Texture;

        fn new() -> Option<Self> {
            let (device, queue) = device();
            Some(Self { device, queue })
        }

        fn draw(&self, frames: &[Arc<Snapshot>]) -> Vec<wgpu::Texture> {
            let mut belt = wgpu::util::StagingBelt::new(self.device.clone(), 64 * 1024);
            let (submitted, guard) = gpui_renderer_wgpu::FrameSubmitted::new();
            let encoder = self.record(frames, &mut belt, &submitted);
            guard.mark_submitted();
            self.queue.submit([encoder.finish()]);
            belt.recall();
            frames.iter().map(|f| surface_output(&f.surface)).collect()
        }

        fn abandon(&self, frames: &[Arc<Snapshot>]) -> bool {
            let mut belt = wgpu::util::StagingBelt::new(self.device.clone(), 64 * 1024);
            let (submitted, _guard) = gpui_renderer_wgpu::FrameSubmitted::new();
            drop(self.record(frames, &mut belt, &submitted));
            true
        }

        fn read(&self, output: &wgpu::Texture) -> Vec<[u8; 4]> {
            read(&self.device, &self.queue, output)
        }

        fn scribble(&self, output: &wgpu::Texture) {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let [r, g, b, a] = SCRIBBLE.map(|c| c as f64 / 255.);
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output.create_view(&Default::default()),
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                ..Default::default()
            });
            self.queue.submit([encoder.finish()]);
        }

        fn textures(&self, surface: &Surface) -> std::collections::HashSet<wgpu::Texture> {
            let map = surface.state.lock().unwrap();
            let state = map[NAME].downcast_ref::<State>().unwrap();
            state.canvas.targets.iter().flatten().flatten().map(|(_, t)| t.texture.clone()).collect()
        }
    }

    /// One device for every test that doesn't count what's on it.
    fn device() -> (wgpu::Device, wgpu::Queue) {
        static SHARED: LazyLock<(wgpu::Device, wgpu::Queue)> = LazyLock::new(new_device);
        SHARED.clone()
    }

    /// What `make` returns, from the one thread that looks for adapters. NVIDIA's Windows driver
    /// can crash when two do at once, and lock up when one that has comes to an end: this one
    /// doesn't. Nor does the one each instance has, so instances are never dropped.
    fn on_the_device_thread<T: Send + 'static>(make: impl FnOnce() -> T + std::panic::UnwindSafe + Send + 'static) -> T {
        static JOBS: LazyLock<mpsc::Sender<Box<dyn FnOnce() + Send>>> = LazyLock::new(|| {
            let (send, jobs) = mpsc::channel::<Box<dyn FnOnce() + Send>>();
            thread::spawn(move || jobs.into_iter().for_each(|job| job()));
            send
        });
        let (send, made) = mpsc::channel();
        JOBS.send(Box::new(move || send.send(std::panic::catch_unwind(make)).unwrap())).unwrap();
        match made.recv().unwrap() {
            Ok(value) => value,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }

    fn new_device() -> (wgpu::Device, wgpu::Queue) {
        static INSTANCE: LazyLock<wgpu::Instance> = LazyLock::new(|| {
            let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
            if std::env::var("GPUI_WEBGL_REQUIRE_LAVAPIPE").as_deref() == Ok("1") {
                descriptor.backends = wgpu::Backends::VULKAN;
            }
            wgpu::Instance::new(descriptor)
        });
        on_the_device_thread(|| {
            gpui::block_on(async {
                let adapter = INSTANCE.request_adapter(&wgpu::RequestAdapterOptions::default()).await.expect("an adapter");
                if std::env::var("GPUI_WEBGL_REQUIRE_LAVAPIPE").as_deref() == Ok("1") {
                    let info = adapter.get_info();
                    assert_eq!(info.backend, wgpu::Backend::Vulkan, "{info:?}");
                    assert_eq!(info.device_type, wgpu::DeviceType::Cpu, "{info:?}");
                }
                adapter.request_device(&wgpu::DeviceDescriptor::default()).await.expect("a device")
            })
        })
    }

    /// Draws `frame` and reads the output back, RGBA 0..255 (half floats converted).
    fn run_on(device: &wgpu::Device, queue: &wgpu::Queue, surface: &crate::Surface, size: [u32; 2], frame: crate::FrameData) -> Vec<[u8; 4]> {
        let snapshot = surface.snapshot(size, frame).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut belt = wgpu::util::StagingBelt::new(device.clone(), 64 * 1024);
        let (submitted, guard) = gpui_renderer_wgpu::FrameSubmitted::new();
        let mut ctx = gpui_renderer_wgpu::WgpuSurfaceContext { device, queue, encoder: &mut encoder, staging_belt: &mut belt, submitted: &submitted };
        Frame(snapshot).encode(&mut ctx).unwrap();
        belt.finish();
        guard.mark_submitted();
        queue.submit([encoder.finish()]);
        belt.recall();
        read(device, queue, &surface_output(surface))
    }

    /// A target's texels, RGBA 0..255 (half floats converted).
    fn read(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<[u8; 4]> {
        let size = [texture.width(), texture.height()];
        let half = texture.format() == wgpu::TextureFormat::Rgba16Float;
        let bytes_per_texel = if half { 8 } else { 4 };
        let row = (size[0] * bytes_per_texel).next_multiple_of(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * size[1]) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
            wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = buffer.slice(..).get_mapped_range().unwrap();
        let mut texels = Vec::new();
        for y in 0..size[1] {
            for x in 0..size[0] {
                let at = (y * row + x * bytes_per_texel) as usize;
                texels.push(if half {
                    std::array::from_fn(|c| half_to_byte(u16::from_le_bytes([mapped[at + 2 * c], mapped[at + 2 * c + 1]])))
                } else {
                    std::array::from_fn(|c| mapped[at + c])
                });
            }
        }
        texels
    }

    /// The surface's output, from its state: GPUI keeps the texture it's handed to itself.
    fn surface_output(surface: &crate::Surface) -> wgpu::Texture {
        let map = surface.state.lock().unwrap();
        map[NAME].downcast_ref::<State>().unwrap().canvas.output(&surface.effect).unwrap().texture.clone()
    }

    /// How many buffers, textures, texture views and bind groups are on `device`.
    fn held(device: &wgpu::Device) -> [isize; 4] {
        let hal = device.get_internal_counters().hal;
        [hal.buffers.read(), hal.textures.read(), hal.texture_views.read(), hal.bind_groups.read()]
    }

    /// Records and submits `frame`, waits for it, and returns what recording it made.
    fn made_by(device: &wgpu::Device, queue: &wgpu::Queue, belt: &mut wgpu::util::StagingBelt, frame: &Arc<Snapshot>) -> [isize; 4] {
        let mut encoder = device.create_command_encoder(&Default::default());
        // Nothing the surface lets go of for this frame may go before it's counted.
        let kept = frame.surface.state.lock().unwrap().get(NAME).and_then(|s| s.downcast_ref::<State>()).map(|state| {
            let groups: Vec<_> = state.bound.iter().flat_map(|b| b.groups.iter().map(|(_, group, _)| group.clone())).collect();
            (groups, state.canvas.targets.clone())
        });
        let before = held(device);
        let (submitted, guard) = gpui_renderer_wgpu::FrameSubmitted::new();
        let mut ctx = gpui_renderer_wgpu::WgpuSurfaceContext { device, queue, encoder: &mut encoder, staging_belt: belt, submitted: &submitted };
        let shown = Frame(frame.clone()).encode(&mut ctx).unwrap();
        belt.finish();
        let after = held(device);
        drop((kept, shown));
        guard.mark_submitted();
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        belt.recall();
        std::array::from_fn(|i| after[i] - before[i])
    }

    #[test]
    fn plasma_and_trails_only_upload_what_changed_once_they_run() {
        use crate::backend::tests::{SIZE, plasma_canvas, plasma_frame, trails_canvas, trails_frame};
        type Paint = fn(&Surface, [u32; 2], f32) -> Arc<Snapshot>;
        for (surface, paint) in [(plasma_canvas(), plasma_frame as Paint), (trails_canvas(), trails_frame as Paint)] {
            // Its own device, as others' tests would count.
            let (device, queue) = new_device();
            let mut belt = wgpu::util::StagingBelt::new(device.clone(), 64 * 1024);
            for step in 0..4 {
                made_by(&device, &queue, &mut belt, &paint(&surface, SIZE, step as f32));
            }
            let settled = held(&device);
            for step in 4..8 {
                // Shared StagingBelt reuses chunks once recalled: zero new buffers per frame.
                assert_eq!(made_by(&device, &queue, &mut belt, &paint(&surface, SIZE, step as f32)), [0, 0, 0, 0]);
            }
            // Resized over and over, then back: it keeps what it needs at its size, no more.
            for step in 0..40 {
                made_by(&device, &queue, &mut belt, &paint(&surface, [SIZE[0] + step, SIZE[1]], 8.));
            }
            for step in 0..4 {
                made_by(&device, &queue, &mut belt, &paint(&surface, SIZE, step as f32));
            }
            assert_eq!(held(&device), settled);
        }
    }

    #[test]
    fn passes_left_out_let_go_of_what_they_bound() {
        use crate::backend::tests::{covered_canvas, covered_frame};
        let (device, queue) = new_device();
        let mut belt = wgpu::util::StagingBelt::new(device.clone(), 64 * 1024);
        let surface = covered_canvas();
        let cover = Arc::new(image::RgbaImage::new(1, 1));
        let paint = |belt: &mut wgpu::util::StagingBelt, cover| {
            for _ in 0..3 {
                made_by(&device, &queue, belt, &covered_frame(&surface, [255; 4], cover));
            }
        };
        paint(&mut belt, Some(&cover));
        let covered = held(&device);
        paint(&mut belt, None);
        assert_ne!(held(&device), covered);
        paint(&mut belt, Some(&cover));
        assert_eq!(held(&device), covered);
    }

    #[test]
    fn only_loops_said_to_end_go_unchecked() {
        let program = || {
            Program::fragment(
                "precision mediump float;
void main() {
    float sum = 0.0;
    for (int i = 0; i < 9; i++) {
        for (int j = 0; j < 9; j++) { sum += float(i * j) * 0.0005; }
    }
    gl_FragColor = vec4(sum, 0.0, 0.0, 1.0);
}",
            )
            .unwrap()
        };
        // SAFETY: both loops count to nine.
        let assumed = unsafe { program().assume_loops_end() };
        let checked = wgpu::ShaderRuntimeChecks::checked();
        // Everything else stays checked.
        let unbounded = wgpu::ShaderRuntimeChecks { force_loop_bounding: false, ..checked };
        for (program, want) in [(&program(), checked), (&assumed, unbounded)] {
            for (code, _) in program.stages() {
                assert_eq!(format!("{:?}", checks(code)), format!("{want:?}"));
            }
        }
        let (device, queue) = device();
        for program in [program(), assumed] {
            let effect = Effect::new().pass("main", program).build().unwrap();
            // (0 + 1 + … + 8) squared, times 0.0005.
            near(run_on(&device, &queue, &effect.surface(), [2, 2], effect.frame())[0], [165, 0, 0, 255]);
        }
    }

    // GPUI shares one device across headless windows. Keep other windows off it while
    // the resize test measures the device's live textures, views and bind groups.
    static HEADLESS: std::sync::RwLock<()> = std::sync::RwLock::new(());

    /// GPUI's own wgpu renderer, drawing into an image. Must be called on the device thread.
    /// It may hold the last of its instance, so it's kept.
    fn gpui_renderer() -> ManuallyDrop<gpui_renderer_wgpu::WgpuHeadlessRenderer> {
        ManuallyDrop::new(gpui_renderer_wgpu::WgpuHeadlessRenderer::new().expect("GPUI's wgpu renderer"))
    }

    fn render(window: &mut gpui_renderer_wgpu::WgpuHeadlessRenderer, scene: &gpui::Scene) -> Result<image::RgbaImage> {
        use gpui::{DevicePixels, PlatformHeadlessRenderer as _, size};
        let bgra = window.render_scene_to_image(scene, size(DevicePixels(64), DevicePixels(64)))?;
        let width = bgra.size().width.0 as u32;
        let height = bgra.size().height.0 as u32;
        let mut bytes = bgra.into_bytes();
        for px in bytes.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        Ok(image::RgbaImage::from_raw(width, height, bytes).expect("valid RGBA dimensions"))
    }

    fn scene(frame: &Arc<Snapshot>) -> gpui::Scene {
        let pass = Arc::new(Frame(frame.clone())) as Arc<dyn gpui_renderer_wgpu::WgpuSurfacePass>;
        crate::backend::tests::scene(gpui_renderer_wgpu::surface(pass), 64)
    }

    #[test]
    fn gpui_presents_plasma_and_trails_again() {
        let _guard = HEADLESS.read().unwrap();
        on_the_device_thread(|| {
            let mut window = gpui_renderer();
            crate::backend::tests::a_window_presents_its_frames_again(|frame| render(&mut window, &scene(frame)).unwrap());
        });
    }

    #[test]
    fn gpui_releases_retired_surface_textures_during_resize() {
        use crate::backend::tests::{plasma_canvas, plasma_frame};
        let _guard = HEADLESS.write().unwrap();
        on_the_device_thread(|| {
            let mut window = gpui_renderer();
            let surface = plasma_canvas();
            let mut paint = |width| {
                let frame = plasma_frame(&surface, [width, 64], 1.);
                render(&mut window, &scene(&frame)).unwrap();
            };
            paint(64);
            let device = surface.state.lock().unwrap()[NAME].downcast_ref::<State>().unwrap().device.clone().unwrap();
            let resources = || {
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let [_, textures, views, groups] = held(&device);
                [textures, views, groups]
            };
            paint(65);
            let baseline = resources();
            for width in 66..86 {
                paint(width);
            }
            paint(85);
            assert_eq!(resources(), baseline);
        });
    }

    #[test]
    fn frames_too_large_for_gpui_are_drawn_later() {
        let _guard = HEADLESS.read().unwrap();
        on_the_device_thread(|| {
            use crate::backend::tests::{assert_plasma, plasma_canvas, plasma_frame, trails_canvas, trails_frame};
            let mut window = gpui_renderer();
            // More quads than its instance data has room for: it records the surface, then gives
            // up on the frame.
            let quads = vec![gpui::Quad::default(); (256 << 20) / size_of::<gpui::Quad>() + 1];
            let mut quads = Some(quads);
            let mut fail = |window: &mut _, frame: &Arc<Snapshot>| {
                let mut scene = scene(frame);
                scene.quads = quads.take().unwrap();
                assert!(render(window, &scene).is_err(), "the scene has to be too large");
                quads = Some(scene.quads);
            };
            let frame = plasma_frame(&plasma_canvas(), [64, 64], 1.);
            fail(&mut window, &frame);
            let shown: Vec<[u8; 4]> = render(&mut window, &scene(&frame)).unwrap().pixels().map(|p| p.0).collect();
            assert_plasma(&shown, [64, 64], 1.);

            let [whole, broken] = [false, true].map(|breaks| {
                let surface = trails_canvas();
                let mut shown = image::RgbaImage::default();
                for step in 0..4 {
                    let frame = trails_frame(&surface, [64, 64], step as f32 / 10.);
                    if breaks && step % 2 == 0 {
                        fail(&mut window, &frame);
                    }
                    shown = render(&mut window, &scene(&frame)).unwrap();
                }
                shown
            });
            assert!(whole == broken, "a frame GPUI gave up on left its mark");
        });
    }

    #[test]
    fn multiple_draws_share_one_bind_group_with_dynamic_offsets() {
        let effect = Effect::fragment("precision mediump float;\nuniform vec4 u_colour;\nvoid main() { gl_FragColor = u_colour; }").unwrap();
        let colour = effect.slot("u_colour").unwrap();
        let surface = effect.surface();
        let draws = (0..5).map(|k| crate::Draw::new().set(colour, &[k as f32 / 5., 0., 0., 1.]));
        let snapshot = surface.snapshot([4, 4], effect.frame().draws("main", draws).unwrap()).unwrap();
        let (device, queue) = new_device();
        let mut belt = wgpu::util::StagingBelt::new(device.clone(), 64 * 1024);
        made_by(&device, &queue, &mut belt, &snapshot);
        let map = surface.state.lock().unwrap();
        let state = map[NAME].downcast_ref::<State>().unwrap();
        assert_eq!(state.bound[0].groups.len(), 1);
    }

    #[test]
    fn bind_groups_evict_least_recently_used_and_clear_on_empty_draws() {
        let copy = Effect::new()
            .pass("copy", Pass::new(Program::fragment(COPY).unwrap()).input("u_src", Input::image("src")).filter(Filter::Nearest))
            .build()
            .unwrap();
        let surface = copy.surface();
        let (device, queue) = new_device();
        let mut belt = wgpu::util::StagingBelt::new(device.clone(), 64 * 1024);
        let tex_a = Arc::new(image::RgbaImage::from_pixel(1, 1, image::Rgba([255, 0, 0, 255])));
        let tex_b = Arc::new(image::RgbaImage::from_pixel(1, 1, image::Rgba([0, 255, 0, 255])));
        let tex_c = Arc::new(image::RgbaImage::from_pixel(1, 1, image::Rgba([0, 0, 255, 255])));
        let two_draws = |second: &Arc<image::RgbaImage>| {
            let draws = [
                crate::Draw::new().viewport([0., 0., 1., 1.]).image("u_src", Image::rgba(tex_a.clone(), 1)),
                crate::Draw::new().viewport([1., 0., 1., 1.]).image("u_src", Image::rgba(second.clone(), 1)),
            ];
            surface.snapshot([2, 1], copy.frame().image("src", Image::rgba(tex_a.clone(), 1)).draws("copy", draws).unwrap()).unwrap()
        };

        // Frame 1 binds [A, B]; Frame 2 hits A and misses C -> B (stale) is evicted, A stays cached.
        made_by(&device, &queue, &mut belt, &two_draws(&tex_b));
        made_by(&device, &queue, &mut belt, &two_draws(&tex_c));
        // Frame 3 reuses [A, C]: both are already in `bound.groups`, so 0 new bind groups are created.
        assert_eq!(made_by(&device, &queue, &mut belt, &two_draws(&tex_c))[3], 0, "actively used bind group A was evicted");

        // A 0-draw clear-only frame drops held bind groups and their texture views.
        let empty = surface.snapshot([2, 1], copy.frame().image("src", Image::rgba(tex_a.clone(), 1)).draws("copy", []).unwrap()).unwrap();
        made_by(&device, &queue, &mut belt, &empty);
        let map = surface.state.lock().unwrap();
        let state = map[NAME].downcast_ref::<State>().unwrap();
        assert!(state.bound[0].groups.is_empty(), "0-draw pass still held bind groups");
    }

    #[test]
    fn oversized_image_fails_cleanly_without_panicking_or_advancing_state() {
        let (device, queue) = device();
        let sum = Pass::new(Program::fragment("precision mediump float;\nuniform vec4 u_colour;\nvoid main() { gl_FragColor = u_colour; }").unwrap())
            .persistent()
            .blend(Blend::Additive);
        let show = Pass::new(Program::fragment("precision mediump float;\nuniform sampler2D u_sum;\nuniform sampler2D u_pic;\nvarying vec2 v_uv;\nvoid main() { gl_FragColor = texture2D(u_sum, v_uv) + texture2D(u_pic, v_uv); }").unwrap())
            .input("u_sum", Input::pass("sum"))
            .input("u_pic", Input::image("pic"));
        let effect = Effect::new().pass("sum", sum).pass("show", show).build().unwrap();
        let surface = effect.surface();
        let encode = |width| {
            let pic = Image::rgba(Arc::new(image::RgbaImage::new(width, 1)), 1);
            let snap = surface.snapshot([2, 2], effect.frame().values(&[("u_colour", &[0.25; 4])]).image("pic", pic)).unwrap();
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut belt = wgpu::util::StagingBelt::new(device.clone(), 1024);
            let (submitted, guard) = gpui_renderer_wgpu::FrameSubmitted::new();
            let mut ctx = gpui_renderer_wgpu::WgpuSurfaceContext { device: &device, queue: &queue, encoder: &mut encoder, staging_belt: &mut belt, submitted: &submitted };
            let res = Frame(snap).encode(&mut ctx);
            if res.is_ok() {
                belt.finish();
                guard.mark_submitted();
                queue.submit([encoder.finish()]);
                belt.recall();
            }
            res
        };
        assert!(encode(1).is_ok());
        near(read(&device, &queue, &surface_output(&surface))[0], [64; 4]);
        let too_wide = device.limits().max_texture_dimension_2d + 1;
        assert!(encode(too_wide).is_err(), "oversized texture should return Err, not panic");
        assert!(encode(1).is_ok());
        near(read(&device, &queue, &surface_output(&surface))[0], [128; 4]);
    }

    #[track_caller]
    fn near(got: [u8; 4], want: [u8; 4]) {
        assert!(got.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 2), "{got:?} isn't {want:?}");
    }

    const COPY: &str = "precision mediump float;
uniform sampler2D u_src;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_src, v_uv); }";

    #[test]
    fn passes_read_earlier_passes_and_images_top_row_first() {
        let (device, queue) = device();
        let effect = Effect::new()
            .pass("a", Pass::new(Program::fragment(COPY).unwrap()).input("u_src", Input::image("picture")).filter(Filter::Nearest))
            .pass("b", Pass::new(Program::fragment(COPY).unwrap()).input("u_src", Input::pass("a")).filter(Filter::Nearest))
            .build()
            .unwrap();
        let picture = image::RgbaImage::from_fn(2, 2, |_, y| if y == 0 { image::Rgba([255, 0, 0, 255]) } else { image::Rgba([0, 0, 255, 255]) });
        let frame = effect.frame().image("picture", Image::rgba(Arc::new(picture), 1));
        let texels = run_on(&device, &queue, &effect.surface(), [4, 4], frame);
        near(texels[1], [255, 0, 0, 255]);
        near(texels[13], [0, 0, 255, 255]);
    }

    #[test]
    fn regression_persistent_load_keeps_the_first_frame() {
        let (device, queue) = device();
        let program = Program::fragment("precision mediump float;\nvoid main() { gl_FragColor = vec4(0.25); }").unwrap();
        let pass = Pass::new(program).persistent().clear(None).blend(Blend::Additive);
        let effect = Effect::new().pass("sum", pass).build().unwrap();
        let surface = effect.surface();
        for expected in [64, 128, 192] {
            near(run_on(&device, &queue, &surface, [2, 2], effect.frame())[0], [expected; 4]);
        }
    }

    #[test]
    fn regression_indexed_strip_covers_the_quad() {
        let (device, queue) = device();
        let program = Program::fragment("precision mediump float;\nvoid main() { gl_FragColor = vec4(1.0); }").unwrap();
        let pass = Pass::new(program).indexed(vec![0, 1, 2, 3]);
        let effect = Effect::new().pass("quad", pass).build().unwrap();
        for pixel in run_on(&device, &queue, &effect.surface(), [2, 2], effect.frame()) {
            near(pixel, [255; 4]);
        }
    }

    #[test]
    fn additive_instances_and_feedback() {
        let (device, queue) = device();
        let vs = "attribute vec2 position;
attribute float shade;
varying float v_shade;
void main() { v_shade = shade; gl_Position = vec4(position, 0.0, 1.0); }";
        let fs = "precision mediump float;
varying float v_shade;
void main() { gl_FragColor = vec4(v_shade, 0.0, 0.0, 0.5); }";
        let pass = Pass::new(Program::glsl(vs, fs).unwrap())
            .geometry(vec![Stream::quad(), Stream { widths: vec![1], data: vec![0.75, 0.75], per_instance: true }])
            .format(Format::Rgba16Float)
            .blend(Blend::Additive);
        let effect = Effect::new().pass("sum", pass).build().unwrap();
        near(run_on(&device, &queue, &effect.surface(), [2, 2], effect.frame())[0], [255, 0, 0, 255]);

        let acc = "precision mediump float;
uniform sampler2D u_last;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_last, v_uv) + vec4(0.25, 0.0, 0.0, 0.25); }";
        let feedback = Effect::new()
            .pass("acc", Pass::new(Program::fragment(acc).unwrap()).input("u_last", Input::previous("acc")).persistent().clear(Some([0.; 4])))
            .build()
            .unwrap();
        let surface = feedback.surface();
        let mut last = [0; 4];
        for _ in 0..3 {
            last = run_on(&device, &queue, &surface, [2, 2], feedback.frame())[0];
        }
        near(last, [191, 0, 0, 191]);
    }

    #[test]
    fn wgsl_effects_draw_too() {
        let (device, queue) = device();
        let program = Program::wgsl(
            "struct Params { colour: vec4<f32> }
@group(0) @binding(1) var<uniform> params: Params;
@vertex fn vs(@location(0) position: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4(position, 0.0, 1.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return params.colour; }",
        )
        .unwrap();
        let effect = Effect::new().pass("main", program).build().unwrap();
        let texels = run_on(&device, &queue, &effect.surface(), [2, 2], effect.frame().values(&[("colour", &[0., 1., 0., 1.])]));
        near(texels[3], [0, 255, 0, 255]);
    }

    const HEIGHT_VS: &str = "attribute vec2 position;
uniform sampler2D u_height;
varying float v_height;
void main() {
    // Each corner reads the texel on its side.
    v_height = texture2D(u_height, vec2(position.x < 0.0 ? 0.25 : 0.75, 0.5)).r;
    gl_Position = vec4(position, 0.0, 1.0);
}";
    const HEIGHT_FS: &str = "precision mediump float;
varying float v_height;
void main() { gl_FragColor = vec4(v_height, 0.0, 0.0, 1.0); }";

    fn height_effect() -> (Arc<Effect>, crate::FrameData) {
        let pass = Pass::new(Program::glsl(HEIGHT_VS, HEIGHT_FS).unwrap()).input("u_height", Input::image("height")).filter(Filter::Nearest);
        let effect = Effect::new().pass("h", pass).build().unwrap();
        let image = Image::float(2, 1, 1, Arc::new(vec![0.25, 0.75]), 1).unwrap();
        let frame = effect.frame().image("height", image);
        (effect, frame)
    }

    #[test]
    fn vertex_shaders_read_float_images() {
        let (device, queue) = device();
        let (effect, frame) = height_effect();
        let texels = run_on(&device, &queue, &effect.surface(), [8, 2], frame);
        near(texels[0], [70, 0, 0, 255]);
        near(texels[7], [185, 0, 0, 255]);
    }

    #[test]
    fn draws_flips_shared_uploads_and_surface_reads() {
        let (device, queue) = device();
        let solid = Effect::fragment("precision mediump float;
uniform vec4 u_colour;
void main() { gl_FragColor = u_colour; }").unwrap();
        let draws = [
            crate::Draw::new().viewport([0., 0., 2., 2.]).values(&[("u_colour", &[1., 0., 0., 1.])]),
            crate::Draw::new().viewport([2., 0., 2., 2.]).values(&[("u_colour", &[0., 1., 0., 1.])]),
            crate::Draw::new().values(&[("u_colour", &[1., 1., 1., 1.])]).blend(Blend::Constant).constant(0.25),
        ];
        let texels = run_on(&device, &queue, &solid.surface(), [4, 2], solid.frame().draws("main", draws).unwrap());
        near(texels[0], [255, 64, 64, 255]);
        near(texels[3], [64, 255, 64, 255]);

        let copy = Effect::new()
            .pass("copy", Pass::new(Program::fragment(COPY).unwrap()).input("u_src", Input::image("src")).filter(Filter::Nearest))
            .build()
            .unwrap();
        let picture = Arc::new(image::RgbaImage::from_fn(2, 2, |_, y| if y == 0 { image::Rgba([255, 0, 0, 255]) } else { image::Rgba([0, 0, 255, 255]) }));
        let flipped = || copy.frame().image("src", Image::rgba(picture.clone(), 1).flip_y());
        let (a, b) = (copy.surface(), copy.surface());
        near(run_on(&device, &queue, &a, [2, 2], flipped())[0], [0, 0, 255, 255]);
        near(run_on(&device, &queue, &b, [2, 2], flipped())[0], [0, 0, 255, 255]);
        let uploads = || copy.caches.lock().unwrap()[NAME].downcast_ref::<Cache>().unwrap().images.map.len();
        assert_eq!(uploads(), 1, "both surfaces drew from one upload");
        let texels = run_on(&device, &queue, &copy.surface(), [2, 2], copy.frame().image("src", Image::surface(&a)));
        near(texels[0], [0, 0, 255, 255]);
        near(texels[2], [255, 0, 0, 255]);
    }
}
