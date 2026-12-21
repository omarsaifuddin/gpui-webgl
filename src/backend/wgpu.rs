//! wgpu: each pass's naga modules handed to wgpu as they are, pipelines made once per effect
//! and device, targets and uniform buffers once per surface; a frame records into GPUI's own
//! command encoder, before its window pass.

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use anyhow::{Context as _, Result};

use super::{previous, written};
use crate::{Address, Blend, Filter, Format, Read, Snapshot, StageCode, Topology};

pub(crate) const NAME: &str = "wgpu";

/// A frame drawn by GPUI's wgpu renderer.
#[derive(Debug)]
pub struct Frame(pub Arc<Snapshot>);

struct Pipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    streams: Vec<wgpu::Buffer>,
    indices: Option<(wgpu::Buffer, u32)>,
}

#[derive(Default)]
struct Cache {
    device: Option<wgpu::Device>,
    pipelines: Vec<Pipeline>,
}

struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: [u32; 2],
    format: Format,
}

#[derive(Default)]
struct State {
    device: Option<wgpu::Device>,
    frame: u64,
    targets: Vec<[Option<Target>; 2]>,
    /// Per pass: its vertex and fragment uniform buffers.
    blocks: Vec<[Option<wgpu::Buffer>; 2]>,
    /// Per pass: a buffer for its replaced first stream.
    dynamic: HashMap<usize, wgpu::Buffer>,
    images: HashMap<String, (u64, wgpu::TextureView)>,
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
        Blend::Premultiplied => wgpu::BlendState { color: c(F::One, F::OneMinusSrcAlpha), alpha: c(F::One, F::OneMinusSrcAlpha) },
        Blend::Additive => wgpu::BlendState { color: c(F::One, F::One), alpha: c(F::One, F::One) },
        Blend::Coverage => wgpu::BlendState { color: c(F::One, F::Zero), alpha: c(F::One, F::OneMinusSrcAlpha) },
    })
}

fn module(device: &wgpu::Device, code: &StageCode) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpui-webgl"),
        source: wgpu::ShaderSource::Naga(Cow::Owned(code.module.clone())),
    })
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
                has_dynamic_offset: false,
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
        let mut attributes: Vec<Vec<wgpu::VertexAttribute>> = Vec::new();
        let mut location = 0;
        for s in &p.pass.streams {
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
        let buffers: Vec<Option<wgpu::VertexBufferLayout>> = p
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
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&p.name),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &vs,
                entry_point: Some(&program.vertex.entry),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology: match p.pass.topology {
                    Topology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
                    Topology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
                },
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &fs,
                entry_point: Some(&program.fragment.entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format(p.pass.format),
                    blend: blend_state(p.pass.blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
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
        pipelines.push(Pipeline { pipeline, layout, sampler, streams, indices });
    }
    Ok(pipelines)
}

fn as_bytes<T: Copy>(data: &[T]) -> &[u8] {
    // SAFETY: plain numbers; the bytes live as long as `data`.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

fn target(device: &wgpu::Device, size: [u32; 2], format: Format) -> Target {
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
    Target { texture, view, size, format }
}

impl gpui_renderer_wgpu::WgpuSurfacePass for Frame {
    fn encode(&self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) -> Result<gpui_renderer_wgpu::WgpuTexture> {
        let snapshot = &self.0;
        snapshot.with_cache(NAME, Cache::default, |cache| {
            if cache.device.as_ref() != Some(device) || cache.pipelines.is_empty() {
                *cache = Cache { device: Some(device.clone()), pipelines: build(device, snapshot)? };
            }
            snapshot.with_state(NAME, State::default, |state| {
                if state.device.as_ref() != Some(device) {
                    *state = State { device: Some(device.clone()), ..Default::default() };
                }
                draw(device, queue, encoder, snapshot, &cache.pipelines, state)
            })
        })
    }
}

fn draw(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    snapshot: &Snapshot,
    pipelines: &[Pipeline],
    state: &mut State,
) -> Result<gpui_renderer_wgpu::WgpuTexture> {
    let effect = snapshot.effect();
    let frame = state.frame;
    let n = effect.passes.len();
    state.targets.resize_with(n, Default::default);
    state.blocks.resize_with(n, Default::default);
    for (name, image) in &snapshot.images {
        if state.images.get(name).is_some_and(|(stamp, _)| *stamp == image.stamp) {
            continue;
        }
        let (w, h) = image.size();
        let (bytes, pitch) = image.bytes();
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpui-webgl image"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: match &image.data {
                crate::ImageData::Rgba8 { bgra: true, .. } => wgpu::TextureFormat::Bgra8Unorm,
                crate::ImageData::Rgba8 { .. } => wgpu::TextureFormat::Rgba8Unorm,
                crate::ImageData::Float { channels: 1, .. } => wgpu::TextureFormat::R16Float,
                crate::ImageData::Float { .. } => wgpu::TextureFormat::Rgba16Float,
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
        state.images.insert(name.clone(), (image.stamp, texture.create_view(&Default::default())));
    }
    for (i, (p, pipeline)) in effect.passes.iter().zip(pipelines).enumerate() {
        let data = &snapshot.passes[i];
        let w = written(p.pass.persistent, frame);
        let fresh = state.targets[i][w].as_ref().is_some_and(|t| t.size == data.size && t.format == p.pass.format);
        let mut new_target = false;
        if !fresh {
            state.targets[i][w] = Some(target(device, data.size, p.pass.format));
            new_target = true;
        }
        let load = match p.pass.clear {
            Some([r, g, b, a]) => wgpu::LoadOp::Clear(wgpu::Color { r: r as f64, g: g as f64, b: b as f64, a: a as f64 }),
            None if new_target => wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            None => {
                if p.pass.persistent {
                    // Draw over last frame's output, which the other target holds.
                    let out = state.targets[i][w].as_ref().unwrap();
                    if let Some(last) = state.targets[i][previous(frame)].as_ref().filter(|t| t.size == out.size && t.format == out.format) {
                        encoder.copy_texture_to_texture(
                            last.texture.as_image_copy(),
                            out.texture.as_image_copy(),
                            wgpu::Extent3d { width: out.size[0], height: out.size[1], depth_or_array_layers: 1 },
                        );
                    }
                }
                wgpu::LoadOp::Load
            }
        };
        let program = &p.pass.program;
        let mut entries: Vec<wgpu::BindGroupEntry> = Vec::new();
        for (stage, code) in [&program.vertex, &program.fragment].into_iter().enumerate() {
            if code.block_size == 0 {
                continue;
            }
            let buffer = state.blocks[i][stage].get_or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpui-webgl uniforms"),
                    size: code.block_size.next_multiple_of(16) as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            queue.write_buffer(buffer, 0, as_bytes(&data.blocks[stage]));
        }
        let mut views = Vec::new();
        for read in &p.reads {
            let view = match read {
                Read::Pass(k) => state.targets[*k][written(effect.passes[*k].pass.persistent, frame)].as_ref().map(|t| t.view.clone()),
                Read::Previous(k) => state.targets[*k][previous(frame)].as_ref().map(|t| t.view.clone()),
                Read::Image(name) => state.images.get(name).map(|(_, v)| v.clone()),
            };
            // Nothing to read yet (a persistent pass's first frame): a clear texture.
            let view = match view {
                Some(v) => v,
                None => target(device, [1, 1], Format::Rgba8).view,
            };
            views.push(view);
        }
        for (stage, buffer) in state.blocks[i].iter().enumerate() {
            if let Some(buffer) = buffer {
                entries.push(wgpu::BindGroupEntry { binding: stage as u32, resource: buffer.as_entire_binding() });
            }
        }
        for (j, view) in views.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: 2 + 2 * j as u32, resource: wgpu::BindingResource::TextureView(view) });
            entries.push(wgpu::BindGroupEntry { binding: 3 + 2 * j as u32, resource: wgpu::BindingResource::Sampler(&pipeline.sampler) });
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("gpui-webgl"), layout: &pipeline.layout, entries: &entries });
        if let Some(vertices) = &data.vertices {
            let buffer = state.dynamic.entry(i).or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpui-webgl vertices"),
                    size: std::mem::size_of_val(vertices.as_slice()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            queue.write_buffer(buffer, 0, as_bytes(vertices));
        }
        let out = state.targets[i][w].as_ref().context("no target")?;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(&p.name),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out.view,
                resolve_target: None,
                ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                depth_slice: None,
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        for (slot, buffer) in pipeline.streams.iter().enumerate() {
            let buffer = match (slot, state.dynamic.get(&i)) {
                (0, Some(dynamic)) if data.vertices.is_some() => dynamic,
                _ => buffer,
            };
            pass.set_vertex_buffer(slot as u32, buffer.slice(..));
        }
        let instances = 0..data.instances as u32;
        match &pipeline.indices {
            Some((buffer, count)) => {
                pass.set_index_buffer(buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..*count, 0, instances);
            }
            None => pass.draw(0..p.vertices as u32, instances),
        }
    }
    let last = n - 1;
    let output = state.targets[last][written(effect.passes[last].pass.persistent, frame)].as_ref().context("no output")?;
    state.frame += 1;
    gpui_renderer_wgpu::WgpuTexture::new(device, &output.texture)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Effect, Image, Input, Pass, Program, Stream};
    use gpui_renderer_wgpu::WgpuSurfacePass as _;

    fn device() -> (wgpu::Device, wgpu::Queue) {
        gpui::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await.expect("an adapter");
            adapter.request_device(&wgpu::DeviceDescriptor::default()).await.expect("a device")
        })
    }

    /// Draws `frame` and reads the output back, RGBA 0..255 (half floats converted).
    fn run_on(device: &wgpu::Device, queue: &wgpu::Queue, surface: &crate::Surface, size: [u32; 2], frame: crate::FrameData) -> Vec<[u8; 4]> {
        let snapshot = surface.snapshot(size, frame).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        Frame(snapshot).encode(device, queue, &mut encoder).unwrap();
        // The surface's output is the last pass's target; read it from the surface state.
        let (texture, half) = surface_output(surface);
        let bytes_per_texel = if half { 8 } else { 4 };
        let row = (size[0] * bytes_per_texel).next_multiple_of(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * size[1]) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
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
                    std::array::from_fn(|c| {
                        let h = u16::from_le_bytes([mapped[at + 2 * c], mapped[at + 2 * c + 1]]);
                        (half_to_f32(h).clamp(0., 1.) * 255.).round() as u8
                    })
                } else {
                    std::array::from_fn(|c| mapped[at + c])
                });
            }
        }
        texels
    }

    fn surface_output(surface: &crate::Surface) -> (wgpu::Texture, bool) {
        let map = surface.state.lock().unwrap();
        let state = map.get(NAME).unwrap().downcast_ref::<State>().unwrap();
        let effect = &surface.effect;
        let last = effect.passes.len() - 1;
        // The frame counter has moved past the frame just drawn.
        let w = written(effect.passes[last].pass.persistent, state.frame - 1);
        let t = state.targets[last][w].as_ref().unwrap();
        (t.texture.clone(), t.format == Format::Rgba16Float)
    }

    fn half_to_f32(h: u16) -> f32 {
        let (sign, exp, frac) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
        let v = if exp == 0 { frac / 1024. * 2f32.powi(-14) } else { (1. + frac / 1024.) * 2f32.powi(exp - 15) };
        if sign == 1 { -v } else { v }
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
}
