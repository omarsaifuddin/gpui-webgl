//! Direct3D 11: each pass's stages compiled to HLSL bytecode once per program (device
//! independent, so [`crate::Effect::prewarm`] can do it early), pipelines made once per
//! effect and device, targets once per surface, or per effect where surfaces can share them; a
//! frame runs as a GPUI D3D11 surface pass, in the clean device context state GPUI gives
//! passes, unless the surface already shows it.
//!
//! Registers follow the bindings: the vertex block in b0, the fragment block in b1, texture i
//! in t(i) and its sampler in s(i); vertex input location n is semantic `LOC` n.

use std::{collections::HashMap, sync::Arc};

use anyhow::{Context as _, Result, bail, ensure};
use windows::Win32::Graphics::{
    Direct3D::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP, Fxc::*, ID3DBlob,
    },
    Direct3D11::*,
    Dxgi::Common::*,
};
use windows::core::{Interface as _, PCSTR};

use super::{Canvas, Shared, Uploads};
use crate::{Address, Blend, Filter, Format, Image, ImageData, Program, Snapshot, Stage, StageCode, Topology};

pub(crate) const NAME: &str = "d3d11";

/// A frame drawn by GPUI's D3D11 renderer.
#[derive(Debug)]
pub struct Frame(pub Arc<Snapshot>);

pub(crate) fn prewarm(program: &Program) {
    for (code, stage) in program.stages() {
        let _ = bytecode(code, stage);
    }
}

/// HLSL bytecode for a stage, compiled the first time it's asked for.
fn bytecode(code: &StageCode, stage: Stage) -> Result<Arc<Vec<u8>>> {
    let made = code.backend.get_or_init(|| {
        compile_stage(code, stage)
            .map(|bytes| Arc::new(bytes) as Arc<dyn std::any::Any + Send + Sync>)
            .map_err(|e| format!("{e:#}"))
    });
    match made {
        Ok(any) => any.clone().downcast::<Vec<u8>>().map_err(|_| anyhow::anyhow!("not D3D11 bytecode")),
        Err(e) => bail!("{e}"),
    }
}

fn compile_stage(code: &StageCode, stage: Stage) -> Result<Vec<u8>> {
    let (hlsl, entry) = write_hlsl(&code.module, &code.info, &code.entry, !code.loops_end)?;
    compile(&hlsl, &entry, if stage == Stage::Vertex { "vs_5_0" } else { "ps_5_0" })
}

/// HLSL for shader model 5.0 and the entry point's name in it. naga reads samplers from a
/// Direct3D 12 sampler heap; each becomes a plain sampler in s0, s1, … in texture order.
pub fn hlsl(module: &naga::Module, info: &naga::valid::ModuleInfo, entry: &str) -> Result<(String, String)> {
    write_hlsl(module, info, entry, true)
}

fn write_hlsl(module: &naga::Module, info: &naga::valid::ModuleInfo, entry: &str, bound_loops: bool) -> Result<(String, String)> {
    let mut options = naga::back::hlsl::Options {
        shader_model: naga::back::hlsl::ShaderModel::V5_0,
        fake_missing_bindings: true,
        force_loop_bounding: bound_loops,
        ..Default::default()
    };
    // HLSL has separate texture and sampler registers. Pack each texture next to the
    // previous one so a stage can bind a whole run of views with one D3D11 call.
    for (_, var) in module.global_variables.iter() {
        if let Some(binding) = var.binding
            && binding.group == 0 && binding.binding >= 2 && binding.binding % 2 == 0
            && matches!(module.types[var.ty].inner, naga::TypeInner::Image { .. })
        {
            let register = (binding.binding - 2) / 2;
            options.binding_map.insert(binding, naga::back::hlsl::BindTarget { register, ..Default::default() });
        }
    }
    let mut out = String::new();
    let reflection = naga::back::hlsl::Writer::new(&mut out, &options, &Default::default())
        .write(module, info, None)
        .map_err(|e| anyhow::anyhow!("naga couldn't write HLSL: {e}"))?;
    let index = module.entry_points.iter().position(|e| e.name == entry).context("no entry point")?;
    let entry = reflection
        .entry_point_names
        .into_iter()
        .nth(index)
        .context("no entry point")?
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut hlsl = String::new();
    for line in out.lines() {
        let line = line.trim_end();
        if line.starts_with("SamplerState nagaSamplerHeap")
            || line.starts_with("SamplerComparisonState nagaComparisonSamplerHeap")
            || line.starts_with("StructuredBuffer<uint> nagaGroup0SamplerIndexArray")
        {
            continue;
        }
        if let Some(rest) = line.strip_prefix("static const SamplerState ") {
            // `name = nagaSamplerHeap[nagaGroup0SamplerIndexArray[binding]];`
            let (name, at) = rest.split_once(" = ").context("a sampler line this can't read")?;
            let binding: u32 = at
                .trim_start_matches("nagaSamplerHeap[nagaGroup0SamplerIndexArray[")
                .trim_end_matches("]];")
                .parse()
                .context("a sampler binding this can't read")?;
            hlsl.push_str(&format!("SamplerState {name} : register(s{});\n", (binding - 3) / 2));
            continue;
        }
        hlsl.push_str(line);
        hlsl.push('\n');
    }
    ensure!(!hlsl.contains("nagaSamplerHeap") && !hlsl.contains("space"), "HLSL still wants a sampler heap or register spaces");
    Ok((hlsl, entry))
}

/// Compiles HLSL with the system's D3DCompiler.
pub fn compile(src: &str, entry: &str, target: &str) -> Result<Vec<u8>> {
    let entry = std::ffi::CString::new(entry)?;
    let target = std::ffi::CString::new(target)?;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source, entry and target outlive the call; the blobs are written by it.
    let result = unsafe {
        D3DCompile(
            src.as_ptr() as *const _,
            src.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR(entry.as_ptr() as *const u8),
            PCSTR(target.as_ptr() as *const u8),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    // SAFETY: a blob's pointer and size describe its bytes while it lives.
    let bytes = |b: &ID3DBlob| unsafe {
        std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()).to_vec()
    };
    if let Err(e) = result {
        let log = errors.as_ref().map(|b| String::from_utf8_lossy(&bytes(b)).into_owned()).unwrap_or_default();
        bail!("compiling HLSL ({e}): {log}");
    }
    Ok(bytes(&code.context("no bytecode")?))
}

/// One pass's pipeline on a device.
struct Pipeline {
    vs: ID3D11VertexShader,
    ps: ID3D11PixelShader,
    layout: Option<ID3D11InputLayout>,
    blocks: [Option<ID3D11Buffer>; 2],
    /// Blend states by mode, made as draws ask for them.
    blends: [Option<Option<ID3D11BlendState>>; 7],
    sampler: ID3D11SamplerState,
    /// One buffer per stream (the first replaced per frame from the surface's own).
    streams: Vec<(ID3D11Buffer, u32)>,
    indices: Option<(ID3D11Buffer, u32)>,
}

#[derive(Default)]
struct Cache {
    device: usize,
    pipelines: Vec<Pipeline>,
    raster: Option<ID3D11RasterizerState>,
    images: Uploads<ID3D11ShaderResourceView>,
    targets: Shared<Target>,
}

struct Target {
    texture: ID3D11Texture2D,
    rtv: ID3D11RenderTargetView,
    srv: ID3D11ShaderResourceView,
}

#[derive(Default)]
struct State {
    device: usize,
    canvas: Canvas<Target>,
    /// Per (pass, stream slot): a dynamic buffer for replaced stream data.
    dynamic: HashMap<(usize, usize), ID3D11Buffer>,
    views_scratch: Vec<Option<ID3D11ShaderResourceView>>,
    prev_views: Vec<Option<ID3D11ShaderResourceView>>,
    samplers_scratch: Vec<Option<ID3D11SamplerState>>,
}

// SAFETY: D3D11 objects are free-threaded; they're only used on GPUI's render thread, under
// the effect's and surface's locks, though a surface may let go of a shared target on another.
unsafe impl Send for Cache {}
unsafe impl Send for State {}
unsafe impl Send for Target {}
unsafe impl Sync for Target {}

impl gpui::D3D11Surface for Frame {
    fn needs_encode_on(&self, device: &ID3D11Device) -> bool {
        let snapshot = &self.0;
        snapshot
            .with_state(NAME, State::default, |state| {
                Ok(state.device != device.as_raw() as usize || !state.canvas.is_unchanged(snapshot))
            })
            .unwrap_or(true)
    }

    fn encode(&self, device: &ID3D11Device, context: &ID3D11DeviceContext) -> Result<gpui::SurfaceTexture> {
        let snapshot = &self.0;
        let id = device.as_raw() as usize;
        snapshot.with_cache(NAME, Cache::default, |cache| {
            if cache.device != id || cache.pipelines.is_empty() {
                *cache = Cache {
                    device: id,
                    pipelines: build(device, snapshot)?,
                    raster: Some(unsafe { raster(device) }?),
                    ..Default::default()
                };
            }
            cache.images.prune();
            snapshot.with_state(NAME, State::default, |state| {
                if state.device != id {
                    *state = State { device: id, ..Default::default() };
                }
                if let Some(now) = state.canvas.changed(snapshot) {
                    draw(device, context, snapshot, cache, state)?;
                    state.canvas.drew(snapshot, now);
                }
                let output = state.canvas.output(snapshot.effect()).context("no output")?;
                gpui::SurfaceTexture::new(output.srv.clone())
            })
        })
    }
}

fn build(device: &ID3D11Device, snapshot: &Snapshot) -> Result<Vec<Pipeline>> {
    let mut pipelines = Vec::new();
    for p in &snapshot.effect().passes {
        let program = &p.pass.program;
        let vs_code = bytecode(&program.vertex, Stage::Vertex).with_context(|| format!("pass {}", p.name))?;
        let ps_code = bytecode(&program.fragment, Stage::Fragment).with_context(|| format!("pass {}", p.name))?;
        // SAFETY: plain object creation on `device`; descriptions outlive their calls.
        unsafe {
            let mut vs = None;
            device.CreateVertexShader(&vs_code, None, Some(&mut vs))?;
            let mut ps = None;
            device.CreatePixelShader(&ps_code, None, Some(&mut ps))?;
            let mut elements = Vec::new();
            let mut location = 0;
            for (slot, s) in p.pass.streams.iter().enumerate() {
                let mut offset = 0;
                for &w in &s.widths {
                    elements.push(D3D11_INPUT_ELEMENT_DESC {
                        SemanticName: windows::core::s!("LOC"),
                        SemanticIndex: location,
                        Format: [DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT][w - 1],
                        InputSlot: slot as u32,
                        AlignedByteOffset: offset,
                        InputSlotClass: if s.per_instance { D3D11_INPUT_PER_INSTANCE_DATA } else { D3D11_INPUT_PER_VERTEX_DATA },
                        InstanceDataStepRate: u32::from(s.per_instance),
                    });
                    offset += 4 * w as u32;
                    location += 1;
                }
            }
            let mut layout = None;
            if !elements.is_empty() {
                device.CreateInputLayout(&elements, &vs_code, Some(&mut layout))?;
            }
            let block = |code: &StageCode| -> Result<Option<ID3D11Buffer>> {
                if code.block_size == 0 {
                    return Ok(None);
                }
                let desc = D3D11_BUFFER_DESC {
                    ByteWidth: code.block_size.next_multiple_of(16),
                    Usage: D3D11_USAGE_DYNAMIC,
                    BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                    CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                    ..Default::default()
                };
                let mut buffer = None;
                device.CreateBuffer(&desc, None, Some(&mut buffer))?;
                Ok(buffer)
            };
            let streams = p
                .pass
                .streams
                .iter()
                .map(|s| Ok((immutable(device, &s.data, D3D11_BIND_VERTEX_BUFFER)?, 4 * s.widths.iter().sum::<usize>() as u32)))
                .collect::<Result<Vec<_>>>()?;
            let indices = match &p.pass.indices {
                Some(i) => Some((immutable(device, i, D3D11_BIND_INDEX_BUFFER)?, i.len() as u32)),
                None => None,
            };
            pipelines.push(Pipeline {
                vs: vs.context("no vertex shader")?,
                ps: ps.context("no pixel shader")?,
                layout,
                blocks: [block(&program.vertex)?, block(&program.fragment)?],
                blends: std::array::from_fn(|_| None),
                sampler: sampler(device, p.pass.filter, p.pass.address)?,
                streams,
                indices,
            });
        }
    }
    Ok(pipelines)
}

/// An immutable buffer of `data`.
unsafe fn immutable<T: Copy>(device: &ID3D11Device, data: &[T], bind: D3D11_BIND_FLAG) -> Result<ID3D11Buffer> {
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: std::mem::size_of_val(data) as u32,
        Usage: D3D11_USAGE_IMMUTABLE,
        BindFlags: bind.0 as u32,
        ..Default::default()
    };
    let init = D3D11_SUBRESOURCE_DATA { pSysMem: data.as_ptr().cast(), ..Default::default() };
    let mut buffer = None;
    // SAFETY: `data` outlives the call; immutable buffers copy it.
    unsafe { device.CreateBuffer(&desc, Some(&init), Some(&mut buffer))? };
    buffer.context("no buffer")
}

unsafe fn blend_state(device: &ID3D11Device, blend: Blend) -> Result<Option<ID3D11BlendState>> {
    let (src, dst, src_a, dst_a) = match blend {
        Blend::Replace => return Ok(None),
        Blend::Alpha => (D3D11_BLEND_SRC_ALPHA, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_ONE, D3D11_BLEND_INV_SRC_ALPHA),
        Blend::SrcAlpha => (D3D11_BLEND_SRC_ALPHA, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_SRC_ALPHA, D3D11_BLEND_INV_SRC_ALPHA),
        Blend::Premultiplied => (D3D11_BLEND_ONE, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_ONE, D3D11_BLEND_INV_SRC_ALPHA),
        Blend::Additive => (D3D11_BLEND_ONE, D3D11_BLEND_ONE, D3D11_BLEND_ONE, D3D11_BLEND_ONE),
        Blend::Coverage => (D3D11_BLEND_ONE, D3D11_BLEND_ZERO, D3D11_BLEND_ONE, D3D11_BLEND_INV_SRC_ALPHA),
        Blend::Constant => (D3D11_BLEND_BLEND_FACTOR, D3D11_BLEND_INV_BLEND_FACTOR, D3D11_BLEND_ONE, D3D11_BLEND_ZERO),
    };
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        SrcBlend: src,
        DestBlend: dst,
        BlendOp: D3D11_BLEND_OP_ADD,
        SrcBlendAlpha: src_a,
        DestBlendAlpha: dst_a,
        BlendOpAlpha: D3D11_BLEND_OP_ADD,
        RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
    };
    let mut state = None;
    // SAFETY: `desc` outlives the call.
    unsafe { device.CreateBlendState(&desc, Some(&mut state))? };
    Ok(state)
}

unsafe fn sampler(device: &ID3D11Device, filter: Filter, address: Address) -> Result<ID3D11SamplerState> {
    let address = match address {
        Address::Clamp => D3D11_TEXTURE_ADDRESS_CLAMP,
        Address::Repeat => D3D11_TEXTURE_ADDRESS_WRAP,
        Address::Mirror => D3D11_TEXTURE_ADDRESS_MIRROR,
    };
    let desc = D3D11_SAMPLER_DESC {
        Filter: match filter {
            Filter::Linear => D3D11_FILTER_MIN_MAG_MIP_LINEAR,
            Filter::Nearest => D3D11_FILTER_MIN_MAG_MIP_POINT,
        },
        AddressU: address,
        AddressV: address,
        AddressW: address,
        MaxLOD: D3D11_FLOAT32_MAX,
        ..Default::default()
    };
    let mut state = None;
    // SAFETY: `desc` outlives the call.
    unsafe { device.CreateSamplerState(&desc, Some(&mut state))? };
    state.context("no sampler")
}

unsafe fn raster(device: &ID3D11Device) -> Result<ID3D11RasterizerState> {
    let desc = D3D11_RASTERIZER_DESC {
        FillMode: D3D11_FILL_SOLID,
        CullMode: D3D11_CULL_NONE,
        DepthClipEnable: true.into(),
        ..Default::default()
    };
    let mut state = None;
    // SAFETY: `desc` outlives the call.
    unsafe { device.CreateRasterizerState(&desc, Some(&mut state))? };
    state.context("no rasterizer state")
}

fn dxgi(format: Format) -> DXGI_FORMAT {
    match format {
        Format::Rgba8 => DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::Rgba16Float => DXGI_FORMAT_R16G16B16A16_FLOAT,
    }
}

/// A clear target, so a persistent pass's first frame starts from nothing.
unsafe fn target(device: &ID3D11Device, context: &ID3D11DeviceContext, size: [u32; 2], format: Format) -> Result<Target> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: size[0],
        Height: size[1],
        MipLevels: 1,
        ArraySize: 1,
        Format: dxgi(format),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
        ..Default::default()
    };
    // SAFETY: plain creation on `device`.
    unsafe {
        let mut texture = None;
        device.CreateTexture2D(&desc, None, Some(&mut texture))?;
        let texture = texture.context("no texture")?;
        let (mut rtv, mut srv) = (None, None);
        device.CreateRenderTargetView(&texture, None, Some(&mut rtv))?;
        device.CreateShaderResourceView(&texture, None, Some(&mut srv))?;
        let rtv = rtv.context("no target view")?;
        context.ClearRenderTargetView(&rtv, &[0.; 4]);
        Ok(Target { texture, rtv, srv: srv.context("no resource view")? })
    }
}

unsafe fn upload_image(device: &ID3D11Device, image: &crate::Image) -> Result<ID3D11ShaderResourceView> {
    let (w, h) = image.size();
    let limit = D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION;
    ensure!(w <= limit && h <= limit, "image {w}x{h} exceeds the D3D11 texture dimension limit of {limit}");
    let (bytes, pitch) = image.bytes();
    let desc = D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        MipLevels: 1,
        ArraySize: 1,
        Format: match &image.data {
            ImageData::Rgba8 { bgra: true, .. } => DXGI_FORMAT_B8G8R8A8_UNORM,
            ImageData::Float { channels: 1, .. } => DXGI_FORMAT_R16_FLOAT,
            ImageData::Float { .. } => DXGI_FORMAT_R16G16B16A16_FLOAT,
            _ => DXGI_FORMAT_R8G8B8A8_UNORM,
        },
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_IMMUTABLE,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        ..Default::default()
    };
    let init = D3D11_SUBRESOURCE_DATA { pSysMem: bytes.as_ptr().cast(), SysMemPitch: pitch, SysMemSlicePitch: 0 };
    // SAFETY: the pixels outlive the call; immutable textures copy them.
    unsafe {
        let mut texture = None;
        device.CreateTexture2D(&desc, Some(&init), Some(&mut texture))?;
        let mut srv = None;
        device.CreateShaderResourceView(&texture.context("no texture")?, None, Some(&mut srv))?;
        srv.context("no resource view")
    }
}

/// Writes `data` into a dynamic buffer with discard.
unsafe fn write<T: Copy>(context: &ID3D11DeviceContext, buffer: &ID3D11Buffer, data: &[T]) -> Result<()> {
    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    // SAFETY: the buffer is dynamic and at least `data`'s size; the map is released at once.
    unsafe {
        context.Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped))?;
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), mapped.pData.cast::<u8>(), std::mem::size_of_val(data));
        context.Unmap(buffer, 0);
    }
    Ok(())
}

/// `image`'s view on `device`: its upload, or another surface's output.
fn image_view(device: &ID3D11Device, images: &mut Uploads<ID3D11ShaderResourceView>, image: &Image) -> Result<Option<ID3D11ShaderResourceView>> {
    match &image.data {
        ImageData::Surface(surface) => {
            let id = device.as_raw() as usize;
            let map = surface.state.lock().map_err(|_| anyhow::anyhow!("poisoned"))?;
            let state = map.get(NAME).and_then(|s| s.downcast_ref::<State>()).filter(|s| s.device == id);
            Ok(state.and_then(|s| s.canvas.output(&surface.effect)).map(|t| t.srv.clone()))
        }
        // SAFETY: uploads on `device`.
        _ => images.get(image, |image| unsafe { upload_image(device, image) }).map(Some),
    }
}

/// Stage reflection is sorted by texture index. Other stages may occupy the gaps.
fn sampler_ranges(stage: &StageCode) -> impl Iterator<Item = std::ops::Range<usize>> {
    stage.samplers.chunk_by(|a, b| a.0 + 1 == b.0).map(|run| {
        let start = run[0].0 as usize;
        start..start + run.len()
    })
}

fn draw(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    snapshot: &Snapshot,
    cache: &mut Cache,
    state: &mut State,
) -> Result<()> {
    let effect = snapshot.effect();
    // Before anything is drawn: a frame whose images can't be had leaves its targets alone.
    let images = snapshot.images.iter().map(|image| image_view(device, &mut cache.images, image)).collect::<Result<Vec<_>>>()?;
    for (i, (p, pipeline)) in effect.passes.iter().zip(&mut cache.pipelines).enumerate() {
        let data = &snapshot.packed.passes[i];
        if !data.drawn {
            continue;
        }
        // SAFETY: everything bound below was made on `device`; the context is GPUI's, in the
        // clean state it gives passes; each binding outlives the draw that reads it.
        unsafe {
            let out = state.canvas.target(effect, i, data.size, &mut cache.targets, || target(device, context, data.size, p.pass.format))?;
            match (p.pass.clear, state.canvas.before(effect, i, data.size)) {
                (Some(colour), _) => context.ClearRenderTargetView(&out.rtv, &colour),
                (None, Some(last)) => context.CopyResource(&out.texture, &last.texture),
                (None, None) => {}
            }
            if data.draws.is_empty() {
                continue;
            }
            context.OMSetRenderTargets(Some(&[Some(out.rtv.clone())]), None);
            context.RSSetState(cache.raster.as_ref());
            context.VSSetConstantBuffers(0, Some(&[pipeline.blocks[0].clone()]));
            context.PSSetConstantBuffers(1, Some(&[pipeline.blocks[1].clone()]));
            context.IASetInputLayout(pipeline.layout.as_ref());
            context.IASetPrimitiveTopology(match p.pass.topology {
                Topology::TriangleStrip => D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
                Topology::TriangleList => D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            });
            for (slot, (buffer, stride)) in pipeline.streams.iter().enumerate() {
                let mut buffer = buffer.clone();
                if let Some(Some(vertices)) = data.streams.get(slot) {
                    let capacity = std::mem::size_of_val(p.pass.streams[slot].data.as_slice()) as u32;
                    let dynamic = match state.dynamic.entry((i, slot)) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            let desc = D3D11_BUFFER_DESC {
                                ByteWidth: capacity,
                                Usage: D3D11_USAGE_DYNAMIC,
                                BindFlags: D3D11_BIND_VERTEX_BUFFER.0 as u32,
                                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                                ..Default::default()
                            };
                            let mut made = None;
                            device.CreateBuffer(&desc, None, Some(&mut made))?;
                            e.insert(made.context("no buffer")?)
                        }
                    };
                    write(context, dynamic, &vertices.data)?;
                    buffer = dynamic.clone();
                }
                context.IASetVertexBuffers(slot as u32, 1, Some(&Some(buffer)), Some(stride), Some(&0));
            }
            context.VSSetShader(&pipeline.vs, None);
            context.PSSetShader(&pipeline.ps, None);
            let program = &p.pass.program;
            let n_samplers = p.reads.len();
            if n_samplers > 0 {
                state.samplers_scratch.clear();
                state.samplers_scratch.resize(n_samplers, Some(pipeline.sampler.clone()));
                for range in sampler_ranges(&program.vertex) {
                    context.VSSetSamplers(range.start as u32, Some(&state.samplers_scratch[range]));
                }
                for range in sampler_ranges(&program.fragment) {
                    context.PSSetSamplers(range.start as u32, Some(&state.samplers_scratch[range]));
                }
            }
            state.prev_views.clear();
            let mut last_viewport: Option<[f32; 4]> = None;
            let mut last_blend: Option<(Blend, f32)> = None;
            let mut prev_blocks: [Option<&[u32]>; 2] = [None, None];
            for (draw_idx, d) in data.draws.iter().enumerate() {
                let rect = d.rect(data.size);
                if last_viewport != Some(rect) {
                    let [x, y, width, height] = rect;
                    context.RSSetViewports(Some(&[D3D11_VIEWPORT { TopLeftX: x, TopLeftY: y, Width: width, Height: height, MinDepth: 0., MaxDepth: 1. }]));
                    last_viewport = Some(rect);
                }
                if last_blend != Some((d.blend, d.constant)) {
                    let slot = &mut pipeline.blends[d.blend as usize];
                    let blend = match slot {
                        Some(state) => state.as_ref(),
                        None => {
                            let made = blend_state(device, d.blend)?;
                            slot.insert(made).as_ref()
                        }
                    };
                    context.OMSetBlendState(blend, Some(&[d.constant; 4]), 0xffff_ffff);
                    last_blend = Some((d.blend, d.constant));
                }
                for (stage, buffer) in pipeline.blocks.iter().enumerate() {
                    let block = snapshot.block(d, stage);
                    if let Some(buffer) = buffer && prev_blocks[stage] != Some(block) {
                        write(context, buffer, block)?;
                        prev_blocks[stage] = Some(block);
                    }
                }
                state.views_scratch.clear();
                for (read, image) in p.reads.iter().zip(snapshot.reads(d)) {
                    // With nothing there yet, the shader reads zeros.
                    state.views_scratch.push(match image {
                        Some(image) => images[*image].clone(),
                        None => state.canvas.read(effect, read).map(|t| t.srv.clone()),
                    });
                }
                let changed = |range: &std::ops::Range<usize>| {
                    draw_idx == 0 || state.views_scratch[range.clone()] != state.prev_views[range.clone()]
                };
                for range in sampler_ranges(&program.vertex).filter(changed) {
                    context.VSSetShaderResources(range.start as u32, Some(&state.views_scratch[range]));
                }
                for range in sampler_ranges(&program.fragment).filter(changed) {
                    context.PSSetShaderResources(range.start as u32, Some(&state.views_scratch[range]));
                }
                std::mem::swap(&mut state.prev_views, &mut state.views_scratch);
                match &pipeline.indices {
                    Some((buffer, count)) => {
                        context.IASetIndexBuffer(buffer, DXGI_FORMAT_R32_UINT, 0);
                        context.DrawIndexedInstanced(*count, data.instances as u32, 0, 0, 0);
                    }
                    None => context.DrawInstanced(data.vertex_count as u32, data.instances as u32, 0, 0),
                }
            }
            state.views_scratch.clear();
            state.prev_views.fill(None);
            for range in sampler_ranges(&program.vertex) {
                context.VSSetShaderResources(range.start as u32, Some(&state.prev_views[range]));
            }
            for range in sampler_ranges(&program.fragment) {
                context.PSSetShaderResources(range.start as u32, Some(&state.prev_views[range]));
            }
            context.OMSetRenderTargets(None, None);
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::{Effect, Image, Input, Pass, Stream, Surface, backend::tests::{Gpu, SCRIBBLE, half_to_byte}};
    use gpui::D3D11Surface as _;
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP};

    fn device() -> (ID3D11Device, ID3D11DeviceContext) {
        let (mut device, mut context) = (None, None);
        // SAFETY: a plain device of its own; WARP where there's no hardware one.
        unsafe {
            if D3D11CreateDevice(None, D3D_DRIVER_TYPE_HARDWARE, HMODULE::default(), D3D11_CREATE_DEVICE_FLAG(0), None, D3D11_SDK_VERSION, Some(&mut device), None, Some(&mut context)).is_err() {
                D3D11CreateDevice(None, D3D_DRIVER_TYPE_WARP, HMODULE::default(), D3D11_CREATE_DEVICE_FLAG(0), None, D3D11_SDK_VERSION, Some(&mut device), None, Some(&mut context)).unwrap();
            }
        }
        (device.unwrap(), context.unwrap())
    }

    /// A device of its own, for the tests every backend runs.
    pub(in crate::backend) struct Direct3D {
        device: ID3D11Device,
        context: ID3D11DeviceContext,
    }

    impl Gpu for Direct3D {
        type Output = ID3D11ShaderResourceView;
        type Texture = usize;

        fn new() -> Option<Self> {
            let (device, context) = device();
            Some(Self { device, context })
        }

        fn draw(&self, frames: &[Arc<Snapshot>]) -> Vec<Self::Output> {
            frames.iter().map(|f| Frame(f.clone()).encode(&self.device, &self.context).unwrap().view().clone()).collect()
        }

        fn read(&self, output: &Self::Output) -> Vec<[u8; 4]> {
            read(&self.device, &self.context, output).1
        }

        fn scribble(&self, output: &Self::Output) {
            // SAFETY: a surface's output is a target made on this device.
            unsafe {
                let mut target = None;
                self.device.CreateRenderTargetView(&output.GetResource().unwrap(), None, Some(&mut target)).unwrap();
                self.context.ClearRenderTargetView(&target.unwrap(), &SCRIBBLE.map(|c| c as f32 / 255.));
            }
        }

        fn textures(&self, surface: &Surface) -> std::collections::HashSet<usize> {
            let map = surface.state.lock().unwrap();
            let state = map[NAME].downcast_ref::<State>().unwrap();
            state.canvas.targets.iter().flatten().flatten().map(|(_, t)| t.texture.as_raw() as usize).collect()
        }
    }

    /// The output texture's texels, RGBA, as 0..255 (half floats converted).
    fn read(device: &ID3D11Device, context: &ID3D11DeviceContext, view: &ID3D11ShaderResourceView) -> (u32, Vec<[u8; 4]>) {
        // SAFETY: reads back through a staging copy on the same device.
        unsafe {
            let texture: ID3D11Texture2D = view.GetResource().unwrap().cast().unwrap();
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            texture.GetDesc(&mut desc);
            let staging_desc = D3D11_TEXTURE2D_DESC {
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                ..desc
            };
            let mut staging = None;
            device.CreateTexture2D(&staging_desc, None, Some(&mut staging)).unwrap();
            let staging = staging.unwrap();
            context.CopyResource(&staging, &texture);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
            let half = desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT;
            let mut texels = Vec::new();
            for y in 0..desc.Height as usize {
                let row = (mapped.pData as *const u8).add(y * mapped.RowPitch as usize);
                for x in 0..desc.Width as usize {
                    texels.push(if half {
                        let p = row.add(x * 8) as *const u16;
                        std::array::from_fn(|c| half_to_byte(*p.add(c)))
                    } else {
                        let p = row.add(x * 4);
                        std::array::from_fn(|c| *p.add(c))
                    });
                }
            }
            context.Unmap(&staging, 0);
            (desc.Width, texels)
        }
    }

    fn run(effect: &Arc<Effect>, surface: &crate::Surface, size: [u32; 2], frame: crate::FrameData) -> (u32, Vec<[u8; 4]>) {
        let (device, context) = device();
        run_on(&device, &context, effect, surface, size, frame)
    }

    fn run_on(device: &ID3D11Device, context: &ID3D11DeviceContext, _effect: &Arc<Effect>, surface: &crate::Surface, size: [u32; 2], frame: crate::FrameData) -> (u32, Vec<[u8; 4]>) {
        let snapshot = surface.snapshot(size, frame).unwrap();
        let texture = Frame(snapshot).encode(device, context).unwrap();
        read(device, context, texture.view())
    }

    #[track_caller]
    fn near(got: [u8; 4], want: [u8; 4]) {
        assert!(got.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 2), "{got:?} isn't {want:?}");
    }

    const SOLID: &str = "precision mediump float;
uniform vec4 u_colour;
void main() { gl_FragColor = u_colour; }";

    #[test]
    fn a_fragment_effect_draws_its_uniforms() {
        let effect = Effect::fragment(SOLID).unwrap();
        let (_, texels) = run(&effect, &effect.surface(), [8, 4], effect.frame().values(&[("u_colour", &[1., 0.5, 0., 1.])]));
        assert_eq!(texels.len(), 32);
        near(texels[17], [255, 128, 0, 255]);
    }

    /// The paint-surface path on Windows: GPUI runs the effect as a D3D11 surface pass of the
    /// window's frame and composites its output. `run` above tests the pass alone; this drives
    /// the real `D3D11Renderer`, as `Window::paint_gpu_surface` does.
    struct GpuiRenderer {
        renderer: gpui_renderer_d3d11::D3D11Renderer,
        hwnd: windows::Win32::Foundation::HWND,
        device: ID3D11Device,
        context: ID3D11DeviceContext,
        side: i32,
    }

    impl GpuiRenderer {
        fn new(side: i32) -> Self {
            use gpui::{DevicePixels, size};
            use gpui_renderer_d3d11::{D3D11Session, FontRenderingParams};
            use windows::Win32::UI::WindowsAndMessaging::{
                CreateWindowExW, WINDOW_EX_STYLE, WS_POPUP,
            };
            use windows::core::w;
            // SAFETY: a hidden popup, destroyed in `drop` on this thread.
            let hwnd = unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    w!("STATIC"),
                    w!(""),
                    WS_POPUP,
                    0,
                    0,
                    side,
                    side,
                    None,
                    None,
                    None,
                    None,
                )
            }
            .expect("a hidden window");
            let session = D3D11Session::new(true).expect("a D3D11 session");
            let mut renderer = session
                .create_renderer(
                    hwnd,
                    FontRenderingParams {
                        gamma_ratios: [0.; 4],
                        grayscale_enhanced_contrast: 1.,
                        subpixel_enhanced_contrast: 1.,
                        is_bgr: false,
                    },
                )
                .expect("a D3D11 renderer");
            renderer.resize(size(DevicePixels(side), DevicePixels(side)));
            let (device, context) = renderer.device().expect("the window's device");
            Self { renderer, hwnd, device, context, side }
        }

        fn context(&self) -> gpui::GpuContext {
            gpui::GpuContext::D3D11 { device: self.device.clone(), context: self.context.clone() }
        }

        /// Paints `source` over the whole window and returns the frame.
        fn paint(&mut self, source: gpui::SurfaceSource) -> image::RgbaImage {
            let bgra = self.renderer
                .render_to_image(&crate::backend::tests::scene(source, self.side as u32), gpui::WindowBackgroundAppearance::Opaque)
                .expect("a rendered frame");
            let width = bgra.size().width.0 as u32;
            let height = bgra.size().height.0 as u32;
            let mut bytes = bgra.into_bytes();
            for px in bytes.chunks_exact_mut(4) {
                px.swap(0, 2);
            }
            image::RgbaImage::from_raw(width, height, bytes).expect("valid RGBA dimensions")
        }
    }

    impl Drop for GpuiRenderer {
        fn drop(&mut self) {
            // SAFETY: the window was made by this harness on this thread.
            unsafe { windows::Win32::UI::WindowsAndMessaging::DestroyWindow(self.hwnd).ok() };
        }
    }

    fn centre(image: &image::RgbaImage) -> [u8; 4] {
        image.get_pixel(image.width() / 2, image.height() / 2).0
    }

    #[test]
    fn gpui_draws_an_effect_as_a_painted_surface() {
        let mut window = GpuiRenderer::new(64);
        let effect = Effect::fragment(SOLID).unwrap();
        let snapshot = effect
            .surface()
            .snapshot([64, 64], effect.frame().values(&[("u_colour", &[1., 0.5, 0., 1.])]))
            .unwrap();
        let source = snapshot.source(&window.context()).unwrap();
        near(centre(&window.paint(source)), [255, 128, 0, 255]);
    }

    #[test]
    fn gpui_replays_a_static_surface_after_device_recovery_without_changing_its_rasterizer() {
        use std::sync::atomic::Ordering;

        let mut window = GpuiRenderer::new(64);
        let effect = Effect::fragment(SOLID).unwrap();
        let surface = effect.surface();
        let snapshot = surface
            .snapshot([64, 64], effect.frame().values(&[("u_colour", &[1., 0., 0., 1.])]))
            .unwrap();
        let source = snapshot.source(&window.context()).unwrap();
        let pass = Frame(snapshot);
        assert!(pass.needs_encode_on(&window.device));
        near(centre(&window.paint(source.clone())), [255, 0, 0, 255]);
        let first = surface.drawn.load(Ordering::Relaxed);
        assert!(!pass.needs_encode_on(&window.device));
        near(centre(&window.paint(source.clone())), [255, 0, 0, 255]);
        assert_eq!(surface.drawn.load(Ordering::Relaxed), first);

        let replacement = gpui_renderer_d3d11::D3D11Session::new(true).unwrap();
        replacement.recover_renderer(&mut window.renderer).unwrap();
        window.renderer.mark_drawable();
        let (device, context) = window.renderer.device().unwrap();
        assert_ne!(device, window.device);
        assert!(pass.needs_encode_on(&device));
        window
            .renderer
            .render_to_image(&gpui::Scene::default(), gpui::WindowBackgroundAppearance::Opaque)
            .unwrap();
        // SAFETY: read the live context on the renderer's thread, on either side of replay.
        let rasterizer = || unsafe { context.RSGetState().unwrap() };
        let before = rasterizer();
        near(centre(&window.paint(source)), [255, 0, 0, 255]);
        assert_ne!(surface.drawn.load(Ordering::Relaxed), first);
        assert_eq!(rasterizer(), before);
        assert!(!pass.needs_encode_on(&device));
    }

    #[test]
    fn gpui_keeps_a_persistent_pass_across_frames() {
        const ADD: &str = "precision mediump float;
uniform sampler2D u_last;
varying vec2 v_uv;
void main() { gl_FragColor = vec4(texture2D(u_last, v_uv).r + 0.25, 0.0, 0.0, 1.0); }";
        let effect = Effect::new()
            .pass(
                "trail",
                Pass::new(Program::fragment(ADD).unwrap())
                    .input("u_last", Input::previous("trail"))
                    .persistent()
                    .clear(Some([0.; 4])),
            )
            .build()
            .unwrap();
        let surface = effect.surface();
        let mut window = GpuiRenderer::new(64);
        // Each frame adds a quarter to the last one: 0.25, then 0.5.
        for want in [64, 128] {
            let snapshot = surface.snapshot([64, 64], effect.frame()).unwrap();
            let source = snapshot.source(&window.context()).unwrap();
            near(centre(&window.paint(source)), [want, 0, 0, 255]);
        }
    }

    #[test]
    fn gpui_presents_plasma_and_trails_again() {
        let mut window = GpuiRenderer::new(64);
        crate::backend::tests::a_window_presents_its_frames_again(|frame| {
            let source = frame.source(&window.context()).unwrap();
            window.paint(source)
        });
    }

    #[test]
    fn a_frame_that_fails_is_drawn_again_from_the_start() {
        // A quarter more each frame, shown under a picture.
        let sum = Pass::new(Program::fragment(SOLID).unwrap()).persistent().blend(Blend::Additive);
        let show = Pass::new(Program::fragment("precision mediump float;
uniform sampler2D u_sum;
uniform sampler2D u_picture;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_sum, v_uv) + texture2D(u_picture, v_uv); }").unwrap());
        let effect = Effect::new()
            .pass("sum", sum)
            .pass("show", show.input("u_sum", Input::pass("sum")).input("u_picture", Input::image("picture")))
            .build()
            .unwrap();
        let surface = effect.surface();
        let (device, context) = device();
        let frame = |width| {
            let picture = Image::rgba(Arc::new(image::RgbaImage::new(width, 1)), 1);
            surface.snapshot([2, 2], effect.frame().values(&[("u_colour", &[0.25; 4])]).image("picture", picture)).unwrap()
        };
        let draw = |frame: &Arc<Snapshot>| Frame(frame.clone()).encode(&device, &context).map(|t| read(&device, &context, t.view()).1[0]);
        near(draw(&frame(1)).unwrap(), [64; 4]);
        // Wider than any texture can be. It mustn't count as drawn, nor leave its quarter behind.
        let bad = frame(20000);
        assert!(draw(&bad).is_err() && draw(&bad).is_err());
        near(draw(&frame(1)).unwrap(), [128; 4]);
    }

    #[test]
    fn only_loops_said_to_end_go_unchecked() {
        // Direct3D's compiler can't tell how often this goes round, so it can't drop the check.
        let program = || {
            Program::fragment(
                "precision mediump float;
uniform float u_times;
void main() {
    float sum = 0.0;
    for (float i = 0.0; i < u_times; i += 1.0) { sum += 0.125; }
    gl_FragColor = vec4(sum);
}",
            )
            .unwrap()
        };
        // SAFETY: it's only drawn with a count of four.
        let assumed = unsafe { program().assume_loops_end() };
        let length = |program: &Program| bytecode(&program.fragment, Stage::Fragment).unwrap().len();
        assert!(length(&assumed) < length(&program()));
        for program in [program(), assumed] {
            let effect = Effect::new().pass("main", program).build().unwrap();
            let (_, texels) = run(&effect, &effect.surface(), [2, 2], effect.frame().values(&[("u_times", &[4.])]));
            near(texels[0], [128; 4]);
        }
    }

    #[test]
    fn passes_read_earlier_passes_and_images_top_row_first() {
        // An image: red top row, blue bottom row; the second pass copies the first, which
        // copies the image, through v_uv (top left origin).
        let copy = "precision mediump float;
uniform sampler2D u_src;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_src, v_uv); }";
        let effect = Effect::new()
            .pass("a", Pass::new(Program::fragment(copy).unwrap()).input("u_src", Input::image("picture")).filter(Filter::Nearest))
            .pass("b", Pass::new(Program::fragment(copy).unwrap()).input("u_src", Input::pass("a")).filter(Filter::Nearest))
            .build()
            .unwrap();
        let picture = image::RgbaImage::from_fn(2, 2, |_, y| if y == 0 { image::Rgba([255, 0, 0, 255]) } else { image::Rgba([0, 0, 255, 255]) });
        let frame = effect.frame().image("picture", Image::rgba(Arc::new(picture), 1));
        let (w, texels) = run(&effect, &effect.surface(), [4, 4], frame);
        near(texels[1], [255, 0, 0, 255]);
        near(texels[(3 * w + 1) as usize], [0, 0, 255, 255]);
    }

    #[test]
    fn surfaces_of_one_effect_keep_their_own_targets() {
        let effect = Effect::fragment(SOLID).unwrap();
        let (device, context) = device();
        let (left, right) = (effect.surface(), effect.surface());
        let a = Frame(left.snapshot([2, 2], effect.frame().values(&[("u_colour", &[0., 0., 0., 1.])])).unwrap()).encode(&device, &context).unwrap();
        let b = Frame(right.snapshot([2, 2], effect.frame().values(&[("u_colour", &[1., 1., 1., 1.])])).unwrap()).encode(&device, &context).unwrap();
        near(read(&device, &context, a.view()).1[0], [0, 0, 0, 255]);
        near(read(&device, &context, b.view()).1[0], [255, 255, 255, 255]);
    }

    #[test]
    fn additive_instanced_geometry_sums_in_half_floats() {
        // Two instances of a quad, each adding 0.75 red: 1.5, clamped on read.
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
        let (_, texels) = run(&effect, &effect.surface(), [2, 2], effect.frame());
        near(texels[0], [255, 0, 0, 255]);
        let one = run(&effect, &effect.surface(), [2, 2], effect.frame().instances("sum", 1).unwrap()).1;
        near(one[0], [191, 0, 0, 128]);
    }

    #[test]
    fn indexed_triangles_cover_what_they_index() {
        let vs = "attribute vec2 position;
void main() { gl_Position = vec4(position, 0.0, 1.0); }";
        let fs = "precision mediump float;
void main() { gl_FragColor = vec4(0.0, 1.0, 0.0, 1.0); }";
        // A quad's four corners; only the lower-left triangle indexed.
        let pass = Pass::new(Program::glsl(vs, fs).unwrap())
            .geometry(vec![Stream { widths: vec![2], data: vec![-1., -1., 1., -1., -1., 1., 1., 1.], per_instance: false }])
            .indexed(vec![0, 1, 2])
            .topology(Topology::TriangleList);
        let effect = Effect::new().pass("tri", pass).build().unwrap();
        let (w, texels) = run(&effect, &effect.surface(), [4, 4], effect.frame());
        near(texels[(3 * w) as usize], [0, 255, 0, 255]);
        near(texels[3], [0, 0, 0, 0]);
    }

    #[test]
    fn persistent_passes_feed_back_their_previous_frame() {
        // Each frame adds 0.25 to what the pass drew last frame.
        let fs = "precision mediump float;
uniform sampler2D u_last;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_last, v_uv) + vec4(0.25, 0.0, 0.0, 0.25); }";
        let pass = Pass::new(Program::fragment(fs).unwrap()).input("u_last", Input::previous("acc")).persistent().clear(Some([0.; 4]));
        let effect = Effect::new().pass("acc", pass).build().unwrap();
        let surface = effect.surface();
        let (device, context) = device();
        let mut last = [0; 4];
        for _ in 0..3 {
            last = run_on(&device, &context, &effect, &surface, [2, 2], effect.frame()).1[0];
        }
        near(last, [191, 0, 0, 191]);
    }

    #[test]
    fn varying_vertex_data_replaces_the_stream_per_frame() {
        let vs = "attribute vec2 position;
void main() { gl_Position = vec4(position, 0.0, 1.0); }";
        let fs = "precision mediump float;
void main() { gl_FragColor = vec4(1.0); }";
        let pass = Pass::new(Program::glsl(vs, fs).unwrap())
            .geometry(vec![Stream { widths: vec![2], data: vec![0.; 6], per_instance: false }])
            .topology(Topology::TriangleList);
        let effect = Effect::new().pass("mesh", pass).build().unwrap();
        let surface = effect.surface();
        let (device, context) = device();
        // The left half, then the right.
        let left = vec![-1., -1., 0., -1., -1., 1.];
        let right = vec![0., -1., 1., -1., 1., 1.];
        let a = run_on(&device, &context, &effect, &surface, [4, 4], effect.frame().vertices("mesh", left).unwrap()).1;
        near(a[12], [255; 4]);
        let b = run_on(&device, &context, &effect, &surface, [4, 4], effect.frame().vertices("mesh", right).unwrap()).1;
        near(b[12], [0; 4]);
        near(b[15], [255; 4]);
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
        let (effect, frame) = height_effect();
        let (w, texels) = run(&effect, &effect.surface(), [8, 2], frame);
        // Interpolated from 0.25 at the left edge to 0.75 at the right.
        near(texels[0], [70, 0, 0, 255]);
        near(texels[(w - 1) as usize], [185, 0, 0, 255]);
    }

    #[test]
    fn draws_place_their_own_uniforms_and_blends() {
        // A 4 x 2 target: red over the left half, green over the right, then white faded in
        // at a quarter over everything.
        let effect = Effect::fragment(SOLID).unwrap();
        let draws = [
            crate::Draw::new().viewport([0., 0., 2., 2.]).values(&[("u_colour", &[1., 0., 0., 1.])]),
            crate::Draw::new().viewport([2., 0., 2., 2.]).values(&[("u_colour", &[0., 1., 0., 1.])]),
            crate::Draw::new().values(&[("u_colour", &[1., 1., 1., 1.])]).blend(Blend::Constant).constant(0.25),
        ];
        let frame = effect.frame().draws("main", draws).unwrap();
        let (_, texels) = run(&effect, &effect.surface(), [4, 2], frame);
        near(texels[0], [255, 64, 64, 255]);
        near(texels[3], [64, 255, 64, 255]);
        // No draws: only cleared.
        let (_, none) = run(&effect, &effect.surface(), [4, 2], effect.frame().draws("main", []).unwrap());
        near(none[0], [0; 4]);
    }

    const COPY: &str = "precision mediump float;
uniform sampler2D u_src;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_src, v_uv); }";

    #[test]
    fn replay_needs_context_when_an_input_surface_was_redrawn() {
        let (device, context) = device();
        let source = crate::backend::tests::plasma_canvas();
        let copy = Effect::new()
            .pass("copy", Pass::new(Program::fragment(COPY).unwrap()).input("u_src", Input::image("src")))
            .build()
            .unwrap();
        let pass = Frame(copy.surface().snapshot([2, 2], copy.frame().image("src", Image::surface(&source))).unwrap());
        pass.encode(&device, &context).unwrap();
        assert!(!pass.needs_encode_on(&device));
        Frame(crate::backend::tests::plasma_frame(&source, [2, 2], 1.)).encode(&device, &context).unwrap();
        assert!(pass.needs_encode_on(&device));
        pass.encode(&device, &context).unwrap();
        assert!(!pass.needs_encode_on(&device));
    }

    #[test]
    fn images_flip_share_one_upload_and_read_other_surfaces() {
        let (device, context) = device();
        let copy = Effect::new()
            .pass("copy", Pass::new(Program::fragment(COPY).unwrap()).input("u_src", Input::image("src")).filter(Filter::Nearest))
            .build()
            .unwrap();
        let picture = Arc::new(image::RgbaImage::from_fn(2, 2, |_, y| if y == 0 { image::Rgba([255, 0, 0, 255]) } else { image::Rgba([0, 0, 255, 255]) }));
        let flipped = || copy.frame().image("src", Image::rgba(picture.clone(), 1).flip_y());
        let (a, b) = (copy.surface(), copy.surface());
        near(run_on(&device, &context, &copy, &a, [2, 2], flipped()).1[0], [0, 0, 255, 255]);
        near(run_on(&device, &context, &copy, &b, [2, 2], flipped()).1[0], [0, 0, 255, 255]);
        let uploads = || copy.caches.lock().unwrap()[NAME].downcast_ref::<Cache>().unwrap().images.map.len();
        assert_eq!(uploads(), 1, "both surfaces drew from one upload");
        // Another surface's output, read as an image: a's, which is the flipped picture.
        let c = copy.surface();
        let texels = run_on(&device, &context, &copy, &c, [2, 2], copy.frame().image("src", Image::surface(&a))).1;
        near(texels[0], [0, 0, 255, 255]);
        near(texels[2], [255, 0, 0, 255]);
        assert!(c.snapshot([2, 2], copy.frame().image("src", Image::surface(&c))).is_err(), "a surface can't read itself");
        drop(picture);
        run_on(&device, &context, &copy, &c, [2, 2], copy.frame().image("src", Image::surface(&a)));
        assert_eq!(uploads(), 0, "the upload goes with its texels");
    }
}
