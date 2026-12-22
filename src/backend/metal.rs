//! Metal: each pass's stages written as Metal source once per program (device independent,
//! so [`crate::Effect::prewarm`] does it early, and builds the pipelines on the system's
//! default device in the background), pipelines made once per effect and device, targets
//! once per surface; a frame encodes on GPUI's command buffer before its window pass.
//!
//! Indices follow the bindings: each stage's uniform block in buffer 0 (inline bytes),
//! stream s in buffer s + 1, texture i and sampler i at index i.

use std::{
    collections::HashMap,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context as _, Result, bail, ensure};
use naga::back::msl;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;

use super::{Uploads, previous, written};
use crate::{Address, Blend, Effect, Filter, Format, Image, ImageData, Program, Read, Snapshot, StageCode, Topology};

pub(crate) const NAME: &str = "metal";

type Obj<T> = Retained<ProtocolObject<T>>;
type Device = ProtocolObject<dyn MTLDevice>;

/// A frame drawn by GPUI's Metal renderer.
#[derive(Debug)]
pub struct Frame(pub Arc<Snapshot>);

/// A stage's Metal source and its entry point's name.
struct Source {
    code: String,
    entry: String,
}

pub(crate) fn prewarm(program: &Program) {
    for (code, _) in program.stages() {
        let _ = source(code);
    }
}

/// Builds `effect`'s pipelines on the system's default device, so a window drawing with it
/// finds them made.
pub(crate) fn prewarm_effect(effect: &Effect) {
    let Some(device) = MTLCreateSystemDefaultDevice() else { return };
    let id = device.registryID();
    let mut caches = match effect.caches.lock() {
        Ok(c) => c,
        Err(_) => return,
    };
    let entry = caches.entry(NAME).or_insert_with(|| Box::new(Cache::default()));
    if let Some(cache) = entry.downcast_mut::<Cache>() {
        if cache.device != id || cache.pipelines.is_empty() {
            if let Ok(pipelines) = build(&device, effect) {
                *cache = Cache { device: id, pipelines, images: Uploads::default() };
            }
        }
    }
}

fn source(code: &StageCode) -> Result<Arc<Source>> {
    let made = code.backend.get_or_init(|| {
        write_source(code).map(|s| Arc::new(s) as Arc<dyn std::any::Any + Send + Sync>).map_err(|e| format!("{e:#}"))
    });
    match made {
        Ok(any) => any.clone().downcast::<Source>().map_err(|_| anyhow::anyhow!("not Metal source")),
        Err(e) => bail!("{e}"),
    }
}

fn write_source(code: &StageCode) -> Result<Source> {
    let mut resources = msl::EntryPointResources::default();
    for (_, v) in code.module.global_variables.iter() {
        let Some(key) = v.binding else { continue };
        let mut target = msl::BindTarget::default();
        match key.binding {
            0 | 1 => target.buffer = Some(0),
            b if b % 2 == 0 => target.texture = Some(((b - 2) / 2) as u8),
            b => target.sampler = Some(msl::BindSamplerTarget::Resource(((b - 3) / 2) as u8)),
        }
        resources.resources.insert(key, target);
    }
    let mut options = msl::Options { lang_version: (2, 2), fake_missing_bindings: false, ..Default::default() };
    for e in &code.module.entry_points {
        options.per_entry_point_map.insert(e.name.clone(), resources.clone());
    }
    let (text, output) = msl::write_string(
        &code.module,
        &code.info,
        &options,
        &msl::PipelineOptions { vertex_pulling_transform: false, ..Default::default() },
    )?;
    let index = code.module.entry_points.iter().position(|e| e.name == code.entry).context("no entry point")?;
    let entry = output.entry_point_names.into_iter().nth(index).context("no entry point")??;
    ensure!(code.block_size <= 4096, "a uniform block over Metal's 4 KiB of inline bytes");
    Ok(Source { code: text, entry })
}

fn function(device: &Device, code: &StageCode) -> Result<Obj<dyn MTLFunction>> {
    let source = source(code)?;
    device
        .newLibraryWithSource_options_error(&NSString::from_str(&source.code), None)
        .map_err(|e| anyhow::anyhow!("compiling Metal source: {e:?}"))?
        .newFunctionWithName(&NSString::from_str(&source.entry))
        .context("Metal entry point")
}

struct Pipeline {
    /// Pipeline states by blend mode, made as draws ask for them from `desc`.
    states: Vec<(Blend, Obj<dyn MTLRenderPipelineState>)>,
    desc: Retained<MTLRenderPipelineDescriptor>,
    sampler: Obj<dyn MTLSamplerState>,
    streams: Vec<Obj<dyn MTLBuffer>>,
    indices: Option<(Obj<dyn MTLBuffer>, usize)>,
}

impl Pipeline {
    /// The pipeline state blending by `blend`, made the first time.
    fn state(&mut self, device: &Device, blend: Blend) -> Result<Obj<dyn MTLRenderPipelineState>> {
        if let Some((_, state)) = self.states.iter().find(|(b, _)| *b == blend) {
            return Ok(state.clone());
        }
        // SAFETY: colour attachment zero always exists.
        let a = unsafe { self.desc.colorAttachments().objectAtIndexedSubscript(0) };
        let factors = match blend {
            Blend::Replace => None,
            Blend::Alpha => Some((MTLBlendFactor::SourceAlpha, MTLBlendFactor::OneMinusSourceAlpha, MTLBlendFactor::One, MTLBlendFactor::OneMinusSourceAlpha)),
            Blend::SrcAlpha => Some((MTLBlendFactor::SourceAlpha, MTLBlendFactor::OneMinusSourceAlpha, MTLBlendFactor::SourceAlpha, MTLBlendFactor::OneMinusSourceAlpha)),
            Blend::Premultiplied => Some((MTLBlendFactor::One, MTLBlendFactor::OneMinusSourceAlpha, MTLBlendFactor::One, MTLBlendFactor::OneMinusSourceAlpha)),
            Blend::Additive => Some((MTLBlendFactor::One, MTLBlendFactor::One, MTLBlendFactor::One, MTLBlendFactor::One)),
            Blend::Coverage => Some((MTLBlendFactor::One, MTLBlendFactor::Zero, MTLBlendFactor::One, MTLBlendFactor::OneMinusSourceAlpha)),
            Blend::Constant => Some((MTLBlendFactor::BlendColor, MTLBlendFactor::OneMinusBlendColor, MTLBlendFactor::One, MTLBlendFactor::Zero)),
        };
        a.setBlendingEnabled(factors.is_some());
        if let Some((src, dst, src_a, dst_a)) = factors {
            a.setSourceRGBBlendFactor(src);
            a.setDestinationRGBBlendFactor(dst);
            a.setSourceAlphaBlendFactor(src_a);
            a.setDestinationAlphaBlendFactor(dst_a);
        }
        let state = device.newRenderPipelineStateWithDescriptor_error(&self.desc).map_err(|e| anyhow::anyhow!("linking a pipeline: {e:?}"))?;
        self.states.push((blend, state.clone()));
        Ok(state)
    }
}

#[derive(Default)]
struct Cache {
    device: u64,
    pipelines: Vec<Pipeline>,
    images: Uploads<Obj<dyn MTLTexture>>,
}

struct Target {
    texture: Obj<dyn MTLTexture>,
    size: [u32; 2],
    format: Format,
}

/// A vertex buffer for a pass's replaced stream, reused once the GPU is done with it.
struct Pooled {
    buffer: Obj<dyn MTLBuffer>,
    in_flight: Arc<AtomicBool>,
}

#[derive(Default)]
struct State {
    device: u64,
    frame: u64,
    targets: Vec<[Option<Target>; 2]>,
    /// Per pass: buffers for its replaced first stream.
    pool: HashMap<usize, Vec<Pooled>>,
    /// The last frame's output, for other surfaces that read it.
    output: Option<Obj<dyn MTLTexture>>,
}

// SAFETY: Metal objects are thread-safe to retain and release; they're encoded only on
// GPUI's render thread, under the effect's and surface's locks.
unsafe impl Send for Cache {}
unsafe impl Send for State {}

fn pixel_format(format: Format) -> MTLPixelFormat {
    match format {
        Format::Rgba8 => MTLPixelFormat::RGBA8Unorm,
        Format::Rgba16Float => MTLPixelFormat::RGBA16Float,
    }
}

fn build(device: &Device, effect: &Effect) -> Result<Vec<Pipeline>> {
    let mut pipelines = Vec::new();
    for p in &effect.passes {
        let program = &p.pass.program;
        let desc = MTLRenderPipelineDescriptor::new();
        let vs = function(device, &program.vertex).with_context(|| format!("pass {}", p.name))?;
        let fs = function(device, &program.fragment).with_context(|| format!("pass {}", p.name))?;
        desc.setVertexFunction(Some(&vs));
        desc.setFragmentFunction(Some(&fs));
        let vd = MTLVertexDescriptor::new();
        let mut location = 0;
        let mut streams = Vec::new();
        for (i, s) in p.pass.streams.iter().enumerate() {
            // SAFETY: at most 30 attributes; buffer 0 holds uniforms, streams follow.
            unsafe {
                let layout = vd.layouts().objectAtIndexedSubscript(i + 1);
                layout.setStepFunction(if s.per_instance { MTLVertexStepFunction::PerInstance } else { MTLVertexStepFunction::PerVertex });
                layout.setStepRate(1);
                let mut offset = 0;
                for &w in &s.widths {
                    let a = vd.attributes().objectAtIndexedSubscript(location);
                    a.setBufferIndex(i + 1);
                    a.setFormat([MTLVertexFormat::Float, MTLVertexFormat::Float2, MTLVertexFormat::Float3, MTLVertexFormat::Float4][w - 1]);
                    a.setOffset(offset);
                    offset += 4 * w;
                    location += 1;
                }
                layout.setStride(offset);
                streams.push(buffer(device, &s.data)?);
            }
        }
        desc.setVertexDescriptor(Some(&vd));
        // SAFETY: colour attachment zero always exists.
        let a = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
        a.setPixelFormat(pixel_format(p.pass.format));
        let sd = MTLSamplerDescriptor::new();
        let filter = match p.pass.filter {
            Filter::Linear => MTLSamplerMinMagFilter::Linear,
            Filter::Nearest => MTLSamplerMinMagFilter::Nearest,
        };
        sd.setMinFilter(filter);
        sd.setMagFilter(filter);
        let address = match p.pass.address {
            Address::Clamp => MTLSamplerAddressMode::ClampToEdge,
            Address::Repeat => MTLSamplerAddressMode::Repeat,
            Address::Mirror => MTLSamplerAddressMode::MirrorRepeat,
        };
        sd.setSAddressMode(address);
        sd.setTAddressMode(address);
        let sampler = device.newSamplerStateWithDescriptor(&sd).context("sampler")?;
        let indices = match &p.pass.indices {
            Some(i) => Some((buffer(device, i)?, i.len())),
            None => None,
        };
        let mut pipeline = Pipeline { states: Vec::new(), desc, sampler, streams, indices };
        pipeline.state(device, p.pass.blend).with_context(|| format!("pass {}", p.name))?;
        pipelines.push(pipeline);
    }
    Ok(pipelines)
}

/// A shared buffer holding a copy of `data`.
fn buffer<T: Copy>(device: &Device, data: &[T]) -> Result<Obj<dyn MTLBuffer>> {
    ensure!(!data.is_empty(), "an empty buffer");
    // SAFETY: Metal copies the whole slice.
    unsafe { device.newBufferWithBytes_length_options(NonNull::from(&data[0]).cast(), std::mem::size_of_val(data), MTLResourceOptions::StorageModeShared) }
        .context("buffer")
}

fn texture(device: &Device, size: [u32; 2], format: MTLPixelFormat, usage: MTLTextureUsage, storage: MTLStorageMode) -> Result<Obj<dyn MTLTexture>> {
    let desc = MTLTextureDescriptor::new();
    // SAFETY: sizes are checked when frames are snapshotted (1..=16384).
    unsafe {
        desc.setWidth(size[0] as usize);
        desc.setHeight(size[1] as usize);
    }
    desc.setPixelFormat(format);
    desc.setUsage(usage);
    desc.setStorageMode(storage);
    device.newTextureWithDescriptor(&desc).context("texture")
}

impl gpui::MetalSurface for Frame {
    fn encode(&self, device: &Device, commands: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<Obj<dyn MTLTexture>> {
        let snapshot = &self.0;
        let id = device.registryID();
        snapshot.with_cache(NAME, Cache::default, |cache| {
            if cache.device != id || cache.pipelines.is_empty() {
                *cache = Cache { device: id, pipelines: build(device, snapshot.effect())?, images: Uploads::default() };
            }
            cache.images.prune();
            snapshot.with_state(NAME, State::default, |state| {
                if state.device != id {
                    *state = State { device: id, ..Default::default() };
                }
                draw(device, commands, snapshot, cache, state)
            })
        })
    }
}

fn upload(device: &Device, image: &Image) -> Result<Obj<dyn MTLTexture>> {
    let (w, h) = image.size();
    let (bytes, pitch) = image.bytes();
    let format = match &image.data {
        ImageData::Rgba8 { bgra: true, .. } => MTLPixelFormat::BGRA8Unorm,
        ImageData::Float { channels: 1, .. } => MTLPixelFormat::R16Float,
        ImageData::Float { .. } => MTLPixelFormat::RGBA16Float,
        _ => MTLPixelFormat::RGBA8Unorm,
    };
    let t = texture(device, [w, h], format, MTLTextureUsage::ShaderRead, MTLStorageMode::Shared)?;
    let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: w as usize, height: h as usize, depth: 1 } };
    // SAFETY: the pixels hold w * h texels for the call.
    unsafe {
        t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::from(&*bytes).cast(), pitch as usize);
    }
    Ok(t)
}

/// `image`'s texture on `device`: its upload, or another surface's output.
fn image_texture(device: &Device, images: &mut Uploads<Obj<dyn MTLTexture>>, image: &Image) -> Result<Option<Obj<dyn MTLTexture>>> {
    match &image.data {
        ImageData::Surface(surface) => {
            let id = device.registryID();
            let map = surface.state.lock().map_err(|_| anyhow::anyhow!("poisoned"))?;
            Ok(map.get(NAME).and_then(|s| s.downcast_ref::<State>()).filter(|s| s.device == id).and_then(|s| s.output.clone()))
        }
        _ => images.get(image, |image| upload(device, image)).map(Some),
    }
}

fn draw(
    device: &Device,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    snapshot: &Snapshot,
    cache: &mut Cache,
    state: &mut State,
) -> Result<Obj<dyn MTLTexture>> {
    let effect = snapshot.effect();
    let frame = state.frame;
    state.targets.resize_with(effect.passes.len(), Default::default);
    for (i, (p, pipeline)) in effect.passes.iter().zip(&mut cache.pipelines).enumerate() {
        let data = &snapshot.passes[i];
        let w = written(p.pass.persistent, frame);
        let fresh = state.targets[i][w].as_ref().is_some_and(|t| t.size == data.size && t.format == p.pass.format);
        let mut new_target = false;
        if !fresh {
            let t = texture(device, data.size, pixel_format(p.pass.format), MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead, MTLStorageMode::Private)?;
            state.targets[i][w] = Some(Target { texture: t, size: data.size, format: p.pass.format });
            new_target = true;
        }
        let load = match p.pass.clear {
            Some(c) => Some(c),
            None => {
                // A persistent pass draws over last frame's output, which the other target
                // holds; a new target with nothing to copy starts clear.
                let out = state.targets[i][w].as_ref().unwrap();
                let last = state.targets[i][previous(frame)].as_ref().filter(|t| p.pass.persistent && t.size == out.size && t.format == out.format);
                match last {
                    Some(last) => {
                        let blit = commands.blitCommandEncoder().context("blit encoder")?;
                        // SAFETY: same size and format, both private textures on this device.
                        unsafe { blit.copyFromTexture_toTexture(&last.texture, &out.texture) };
                        blit.endEncoding();
                        None
                    }
                    None if new_target => Some([0.; 4]),
                    None => None,
                }
            }
        };
        let mut draws = Vec::with_capacity(data.draws.len());
        for d in &data.draws {
            let state_for = pipeline.state(device, d.blend)?;
            let mut views = Vec::new();
            for (read, image) in p.reads.iter().zip(&d.images) {
                views.push(match (image, read) {
                    (Some(image), _) => image_texture(device, &mut cache.images, image)?,
                    (None, Read::Pass(k)) => state.targets[*k][written(effect.passes[*k].pass.persistent, frame)].as_ref().map(|t| t.texture.clone()),
                    (None, Read::Previous(k)) => state.targets[*k][previous(frame)].as_ref().map(|t| t.texture.clone()),
                    (None, Read::Image(_)) => None,
                });
            }
            draws.push((d, state_for, views));
        }
        let vertices = match &data.vertices {
            Some(v) => Some(pooled(device, commands, state.pool.entry(i).or_default(), v)?),
            None => None,
        };
        let out = state.targets[i][w].as_ref().unwrap();
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: colour attachment zero always exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&out.texture));
        match load {
            Some([r, g, b, alpha]) => {
                a.setLoadAction(MTLLoadAction::Clear);
                a.setClearColor(MTLClearColor { red: r as f64, green: g as f64, blue: b as f64, alpha: alpha as f64 });
            }
            None => a.setLoadAction(MTLLoadAction::Load),
        }
        a.setStoreAction(MTLStoreAction::Store);
        let e = commands.renderCommandEncoderWithDescriptor(&pass).context("render encoder")?;
        // SAFETY: stream lengths were checked when the effect was built and the frame
        // snapshotted; inline bytes are copied at once; the command buffer retains what's bound.
        unsafe {
            for (s, b) in pipeline.streams.iter().enumerate() {
                let b = if s == 0 { vertices.as_ref().unwrap_or(b) } else { b };
                e.setVertexBuffer_offset_atIndex(Some(b), 0, s + 1);
            }
            let primitive = match p.pass.topology {
                Topology::TriangleStrip => MTLPrimitiveType::TriangleStrip,
                Topology::TriangleList => MTLPrimitiveType::Triangle,
            };
            for (d, state_for, views) in &draws {
                e.setRenderPipelineState(state_for);
                let [x, y, width, height] = d.rect(data.size);
                e.setViewport(MTLViewport { originX: x as f64, originY: y as f64, width: width as f64, height: height as f64, znear: 0., zfar: 1. });
                e.setBlendColorRed_green_blue_alpha(d.constant, d.constant, d.constant, d.constant);
                if let Some(x) = d.blocks[0].first() {
                    e.setVertexBytes_length_atIndex(NonNull::from(x).cast(), d.blocks[0].len() * 4, 0);
                }
                if let Some(x) = d.blocks[1].first() {
                    e.setFragmentBytes_length_atIndex(NonNull::from(x).cast(), d.blocks[1].len() * 4, 0);
                }
                // Either stage may read texture j.
                for (j, view) in views.iter().enumerate() {
                    e.setVertexTexture_atIndex(view.as_deref(), j);
                    e.setFragmentTexture_atIndex(view.as_deref(), j);
                    e.setVertexSamplerState_atIndex(Some(&pipeline.sampler), j);
                    e.setFragmentSamplerState_atIndex(Some(&pipeline.sampler), j);
                }
                match &pipeline.indices {
                    Some((buffer, count)) => e.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(
                        primitive,
                        *count,
                        MTLIndexType::UInt32,
                        buffer,
                        0,
                        data.instances,
                    ),
                    None => e.drawPrimitives_vertexStart_vertexCount_instanceCount(primitive, 0, p.vertices, data.instances),
                }
            }
        }
        e.endEncoding();
    }
    let last = effect.passes.len() - 1;
    let output = state.targets[last][written(effect.passes[last].pass.persistent, frame)].as_ref().context("no output")?.texture.clone();
    state.frame += 1;
    state.output = Some(output.clone());
    Ok(output)
}

/// A buffer holding `data` that no in-flight command buffer reads, from `pool` (made when all
/// are in use); marked free again when `commands` completes.
fn pooled(device: &Device, commands: &ProtocolObject<dyn MTLCommandBuffer>, pool: &mut Vec<Pooled>, data: &[f32]) -> Result<Obj<dyn MTLBuffer>> {
    let bytes = std::mem::size_of_val(data);
    let free = pool.iter().position(|p| !p.in_flight.load(Ordering::Acquire) && p.buffer.length() >= bytes);
    let index = match free {
        Some(i) => i,
        None => {
            pool.push(Pooled { buffer: buffer(device, data)?, in_flight: Arc::default() });
            pool.len() - 1
        }
    };
    let pooled = &pool[index];
    // SAFETY: the buffer is shared, at least `bytes` long and not read by the GPU now.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), pooled.buffer.contents().as_ptr().cast::<u8>(), bytes) };
    pooled.in_flight.store(true, Ordering::Release);
    let flag = pooled.in_flight.clone();
    let done = block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| flag.store(false, Ordering::Release));
    // SAFETY: the block is copied by Metal and only touches an atomic.
    unsafe { commands.addCompletedHandler(block2::RcBlock::as_ptr(&done)) };
    Ok(pooled.buffer.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Image, Input, Pass, Stream};
    use gpui::MetalSurface as _;

    fn read(texture: &ProtocolObject<dyn MTLTexture>, device: &Device, queue: &ProtocolObject<dyn MTLCommandQueue>) -> Vec<[u8; 4]> {
        let (w, h) = (texture.width(), texture.height());
        let shared = super::texture(device, [w as u32, h as u32], texture.pixelFormat(), MTLTextureUsage::ShaderRead, MTLStorageMode::Shared).unwrap();
        let commands = queue.commandBuffer().unwrap();
        let blit = commands.blitCommandEncoder().unwrap();
        // SAFETY: same size and format.
        unsafe { blit.copyFromTexture_toTexture(texture, &shared) };
        blit.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        let mut bytes = vec![0u8; w * h * 4];
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: w, height: h, depth: 1 } };
        // SAFETY: `bytes` holds w * h RGBA8 texels.
        unsafe { shared.getBytes_bytesPerRow_fromRegion_mipmapLevel(NonNull::from(bytes.as_mut_slice()).cast(), w * 4, region, 0) };
        bytes.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
    }

    fn run(surface: &crate::Surface, size: [u32; 2], frame: crate::FrameData) -> Option<Vec<[u8; 4]>> {
        let device = MTLCreateSystemDefaultDevice()?;
        let queue = device.newCommandQueue().unwrap();
        let commands = queue.commandBuffer().unwrap();
        let out = Frame(surface.snapshot(size, frame).unwrap()).encode(&device, &commands).unwrap();
        commands.commit();
        commands.waitUntilCompleted();
        Some(read(&out, &device, &queue))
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
        let effect = Effect::new()
            .pass("a", Pass::new(Program::fragment(COPY).unwrap()).input("u_src", Input::image("picture")).filter(Filter::Nearest))
            .pass("b", Pass::new(Program::fragment(COPY).unwrap()).input("u_src", Input::pass("a")).filter(Filter::Nearest))
            .build()
            .unwrap();
        let picture = image::RgbaImage::from_fn(2, 2, |_, y| if y == 0 { image::Rgba([255, 0, 0, 255]) } else { image::Rgba([0, 0, 255, 255]) });
        let frame = effect.frame().image("picture", Image::rgba(Arc::new(picture), 1));
        let Some(texels) = run(&effect.surface(), [4, 4], frame) else { return };
        near(texels[1], [255, 0, 0, 255]);
        near(texels[13], [0, 0, 255, 255]);
    }

    #[test]
    fn surfaces_of_one_effect_keep_their_own_targets() {
        let effect = Effect::fragment("precision mediump float;\nuniform float u_v;\nvoid main() { gl_FragColor = vec4(u_v); }").unwrap();
        let Some(device) = MTLCreateSystemDefaultDevice() else { return };
        let queue = device.newCommandQueue().unwrap();
        let commands = queue.commandBuffer().unwrap();
        let (left, right) = (effect.surface(), effect.surface());
        let a = Frame(left.snapshot([2, 2], effect.frame().values(&[("u_v", &[0.])])).unwrap()).encode(&device, &commands).unwrap();
        let b = Frame(right.snapshot([2, 2], effect.frame().values(&[("u_v", &[1.])])).unwrap()).encode(&device, &commands).unwrap();
        commands.commit();
        commands.waitUntilCompleted();
        near(read(&a, &device, &queue)[0], [0; 4]);
        near(read(&b, &device, &queue)[0], [255; 4]);
    }

    #[test]
    fn feedback_and_replaced_vertices() {
        let acc = "precision mediump float;
uniform sampler2D u_last;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_last, v_uv) + vec4(0.25, 0.0, 0.0, 0.25); }";
        let effect = Effect::new()
            .pass("acc", Pass::new(Program::fragment(acc).unwrap()).input("u_last", Input::previous("acc")).persistent().clear(Some([0.; 4])))
            .build()
            .unwrap();
        let surface = effect.surface();
        let mut last = None;
        for _ in 0..3 {
            last = run(&surface, [2, 2], effect.frame());
        }
        let Some(texels) = last else { return };
        near(texels[0], [191, 0, 0, 191]);

        let vs = "attribute vec2 position;\nvoid main() { gl_Position = vec4(position, 0.0, 1.0); }";
        let fs = "precision mediump float;\nvoid main() { gl_FragColor = vec4(1.0); }";
        let mesh = Effect::new()
            .pass(
                "mesh",
                Pass::new(Program::glsl(vs, fs).unwrap())
                    .geometry(vec![Stream { widths: vec![2], data: vec![0.; 6], per_instance: false }])
                    .topology(Topology::TriangleList),
            )
            .build()
            .unwrap();
        let surface = mesh.surface();
        let right = vec![0., -1., 1., -1., 1., 1.];
        let texels = run(&surface, [4, 4], mesh.frame().vertices("mesh", right).unwrap()).unwrap();
        near(texels[12], [0; 4]);
        near(texels[15], [255; 4]);
    }

    #[test]
    fn draws_place_their_own_uniforms_and_blends() {
        let effect = Effect::fragment("precision mediump float;\nuniform vec4 u_colour;\nvoid main() { gl_FragColor = u_colour; }").unwrap();
        let draws = [
            crate::Draw::new().viewport([0., 0., 2., 2.]).values(&[("u_colour", &[1., 0., 0., 1.])]),
            crate::Draw::new().viewport([2., 0., 2., 2.]).values(&[("u_colour", &[0., 1., 0., 1.])]),
            crate::Draw::new().values(&[("u_colour", &[1., 1., 1., 1.])]).blend(Blend::Constant).constant(0.25),
        ];
        let Some(texels) = run(&effect.surface(), [4, 2], effect.frame().draws("main", draws).unwrap()) else { return };
        near(texels[0], [255, 64, 64, 255]);
        near(texels[3], [64, 255, 64, 255]);
        // Another surface's output, flipped pictures and one upload for both surfaces.
        let copy = Effect::new()
            .pass("copy", Pass::new(Program::fragment(COPY).unwrap()).input("u_src", Input::image("src")).filter(Filter::Nearest))
            .build()
            .unwrap();
        let picture = Arc::new(image::RgbaImage::from_fn(2, 2, |_, y| if y == 0 { image::Rgba([255, 0, 0, 255]) } else { image::Rgba([0, 0, 255, 255]) }));
        let a = copy.surface();
        near(run(&a, [2, 2], copy.frame().image("src", Image::rgba(picture.clone(), 1).flip_y())).unwrap()[0], [0, 0, 255, 255]);
        run(&copy.surface(), [2, 2], copy.frame().image("src", Image::rgba(picture.clone(), 1).flip_y()));
        assert_eq!(copy.caches.lock().unwrap()[NAME].downcast_ref::<Cache>().unwrap().images.map.len(), 1);
        let texels = run(&copy.surface(), [2, 2], copy.frame().image("src", Image::surface(&a))).unwrap();
        near(texels[0], [0, 0, 255, 255]);
    }
}
