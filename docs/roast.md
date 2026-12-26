# Performance Review & Optimization Notes

> **Status update:** Most items in this initial performance review were implemented in `gpui-webgl` (`3f5e059` + follow-up pass) and `../gpui-paint-surface` (`831d8a5e`). See [`docs/findings.md`](findings.md) for the current audit of remaining correctness, safety, and architectural items.

Notes from reviewing `gpui-webgl` and the GPU surface integration in `../gpui-paint-surface` (`gpui`, `gpui_renderer_d3d11`, `gpui_renderer_wgpu`, and `gpui_platform_apple`).

---

## How `gpui-webgl` works

- **Translation & reflection** ([`src/lib.rs`](../src/lib.rs), [`src/program.rs`](../src/program.rs)): WebGL 1 GLSL is mechanically rewritten into Vulkan-style GLSL 4.50 with unified bindings (`0` = VS uniforms, `1` = FS uniforms, `2 + 2i` = texture, `3 + 2i` = sampler). `naga` validates and reflects uniforms (offsets, types, array strides), samplers, and vertex inputs. WGSL skips translation and uses the same bindings.
- **Effect & snapshot** ([`src/effect.rs`](../src/effect.rs)): `Effect::build` resolves pass inputs, vertex layouts, and uniform `Slot`s. Each frame, `Surface::snapshot` packs uniforms into `Vec<u32>` blocks per stage/draw, prunes unused passes, and produces an immutable `Arc<Snapshot>` so GPUI can replay scenes.
- **Backends** ([`src/backend/mod.rs`](../src/backend/mod.rs), [`d3d11.rs`](../src/backend/d3d11.rs), [`wgpu.rs`](../src/backend/wgpu.rs), [`metal.rs`](../src/backend/metal.rs)): Pipelines, samplers, static geometry, uploaded images (keyed by `Arc` address + `stamp`), and non-persistent intermediate targets are cached per effect/device. Each backend tracks the last drawn `Snapshot` (`Canvas::changed`) to skip redrawing unchanged frames.
- **GPUI side** (`gpui/src/gpu_surface.rs`, `gpui_renderer_wgpu/src/surface.rs`): Each renderer runs surface passes in paint order *before* the window pass, then composites the returned textures into the scene with rounded corners, masks, and alpha modes.

---

## Optimization opportunities in `gpui-webgl`

### 1. Per-frame CPU allocations in `effect.rs`

- **`FrameData` & `Draw` allocate heavily every frame**:
  - `Effect::frame()` allocates `vec![None; self.slots.len()]` plus 4 `HashMap`s (`vertices`, `instances`, `images`, `draws`) (`src/effect.rs:467-476`).
  - `FrameData::values` / `set` copy every uniform slice with `v.to_vec()` (`src/effect.rs:700-713`) — even for single floats. Storing inline `SmallVec` or a flat `Vec<f32>` arena / `(offset, len)` eliminates per-uniform heap allocations.
  - `Draw::values` allocates `n.to_string()` and `v.to_vec()` per uniform, and `Surface::snapshot` does linear string lookups against `d.values` and `d.images` (`src/effect.rs:816-830`). Allowing `Slot`-based overrides on `Draw` avoids both strings and linear scans.
- **`program.samplers()` called every frame per pass**: `Program::samplers()` clones, sorts, and deduplicates both stages' sampler lists into a new `Vec<String>` (`src/program.rs:179-199`), and `Surface::snapshot` calls it on every pass every frame (`src/effect.rs:807`). Cache it once on `Program` or `BuiltPass`.
- **Vertex buffer conversion**: `Surface::snapshot` converts `Vec<f32>` to `Vec<u32>` with `.iter().map(|v| v.to_bits()).collect()` (`src/effect.rs:859`), which allocates and copies again. Storing `Vec<f32>` (or zero-cost byte view) removes that copy.
- **`Drawn::same` deep comparisons**: When a frame is a new `Snapshot`, it compares all packed `PassFrame` data word-for-word (`src/backend/mod.rs:228-234`), including replaced vertex arrays. For large dynamic vertex buffers, comparing every word every frame can be costly; a caller-provided stamp or version for dynamic vertices would make it O(1).
- **`Image::bytes()` with `flip_y`**: Uses `.chunks_exact(pitch).rev().collect::<Vec<_>>().concat()` (`src/effect.rs:569-579`), creating two temporary allocations instead of copying reversed rows straight into one `Vec<u8>`.

### 2. `wgpu` backend (`src/backend/wgpu.rs`)

- **Dynamic uniform offsets instead of per-draw `BindGroup`s**: Each draw `k` currently creates its own `BindGroup` pointing at offset `k * aligned_size` (`src/backend/wgpu.rs:455-473`). Setting `has_dynamic_offset: true` on the uniform bindings lets all draws sharing the same textures reuse a single `BindGroup` with `pass.set_bind_group(0, group, &[vs_off, fs_off])`.
- **Avoid per-frame `Vec<u32>` allocation & staging churn**: `draw()` allocates `let mut words = vec![0; step * data.draws.len()]` per stage per frame (`src/backend/wgpu.rs:417-423`). Reusing a scratch `Vec<u32>` removes the CPU allocation. As `plasma_and_trails_only_upload_what_changed_once_they_run` shows (`[1, 0, 0, 0]` at `src/backend/wgpu.rs:662-664`), `queue.write_buffer` also causes a staging buffer allocation per updated frame (addressable with a shared `StagingBelt` — see below).
- **Skip cloning `naga::Module`**: `module()` clones the entire `naga::Module` AST on pipeline creation (`src/backend/wgpu.rs:179`).
- **Shared bind group layouts & cached `TextureView` list**: Passes with matching resource counts/types could share `BindGroupLayout`s, and `bound.groups` can avoid allocating a fresh `Vec<wgpu::TextureView>` per draw to check for cache hits.
- **Avoid duplicate `TextureView` on targets**: `target()` creates `view` for `Target::view` and then calls `WgpuTexture::new(device, &texture)` (`src/backend/wgpu.rs:305-306`), which creates a second `TextureView` on the same texture.

### 3. `d3d11` backend (`src/backend/d3d11.rs`)

- **Don't bind/unbind every sampler & SRV to both stages one-by-one**: `draw()` calls `VSSetShaderResources`, `PSSetShaderResources`, `VSSetSamplers`, and `PSSetSamplers` for every texture slot on every draw, then unbinds them individually (`src/backend/d3d11.rs:539-553`). Batch into arrays and only touch VS when `program.vertex.samplers` is non-empty.
- **Skip redundant per-draw state changes**: `OMSetBlendState`, `RSSetViewports`, and constant buffer `Map(WRITE_DISCARD)`/`Unmap` run on every draw even when unchanged from the previous draw (`src/backend/d3d11.rs:514-530`).
- **Share the `ID3D11RasterizerState`**: Every pass creates an identical cull-none solid rasterizer state (`src/backend/d3d11.rs:276`).
- **Use a fixed array for `pipeline.blends`**: There are only 7 `Blend` variants, so `[Option<ID3D11BlendState>; 7]` beats scanning a `Vec` per draw.

### 4. `metal` backend (`src/backend/metal.rs`)

- **Only bind textures/samplers to stages that read them**: Like D3D11, `draw()` binds every texture and sampler to both VS and PS on every draw (`src/backend/metal.rs:449-454`).
- **One completion handler per command buffer instead of per pass**: `pooled()` calls `commands.addCompletedHandler(...)` once for every pass that replaces vertices (`src/backend/metal.rs:483`). Collecting flags for the frame and registering one handler reduces block allocations and Metal callback overhead.
- **Reuse per-draw scratch `Vec`s**: Avoid allocating `draws` and per-draw `views` `Vec`s every frame (`src/backend/metal.rs:398-408`).

### 5. Shared cache housekeeping (`src/backend/mod.rs`)

- `Uploads::prune()` iterates the entire image cache on **every frame** in all three backends (`d3d11.rs:190`, `wgpu.rs:321`, `metal.rs:312`). Pruning only when inserting a new upload or periodically (e.g., every N frames) avoids O(images) work per frame.
- `Shared<T>` calls `retain()` on every non-own target lookup (`src/backend/mod.rs:168`). Only pruning when a target is created/dropped (or periodically) is cheaper.

---

## What needs to be added / improved in `../gpui-paint-surface`

1. **Cache surface `wgpu::BindGroup`s instead of recreating them every frame**
   In `gpui_renderer_wgpu/src/wgpu_renderer.rs:1697-1701`, `prepare_surfaces` calls `self.create_texture_bind_group("surface_bind_group", &texture.view)` **every frame for every surface** — even when the surface didn't redraw or reuses the same texture.
   - **What to add**: Allow `WgpuTexture` (or `WgpuRendererCore`) to carry/cache a `BindGroup` keyed by texture/view identity (similar to `atlas_texture_bind_groups`), invalidated only when the texture is replaced or recreated.

2. **Allow `WgpuTexture` to reuse an existing `wgpu::TextureView`**
   `gpui_renderer_wgpu/src/surface.rs:43` always calls `texture.create_view(...)`. Adding `WgpuTexture::from_view(...)` (or exposing `view` construction once) avoids duplicate views for every offscreen target in `gpui-webgl`.

3. **Pass a shared `wgpu::util::StagingBelt` (or frame scratch allocator) to `WgpuSurfacePass::encode`**
   Because `WgpuSurfacePass::encode` only receives `(device, queue, encoder)` (`gpui_renderer_wgpu/src/surface.rs:65-70`), `gpui-webgl` falls back to `queue.write_buffer`, allocating a staging buffer on every animated frame. Adding a shared staging belt (or letting the renderer own one and flush it before `queue.submit`) eliminates those per-frame buffer allocations across all surfaces.

4. **Batch state setup in `D3D11Renderer::draw_surfaces`**
   In `gpui_renderer_d3d11/src/directx_renderer.rs:1012-1035`, each surface in a batch calls `draw_range_with_texture`, which re-binds VS, PS, topology, blend state, depth-stencil state, and sampler, runs `Map/Unmap` on `batch_params_buffer`, draws 1 instance, and unbinds SRVs. Setting the pipeline state once for the batch and only updating the SRV and `start_index` cuts redundant D3D11 state churn.

5. **Avoid unnecessary `SwapDeviceContextState` on D3D11 when no surface is dirty**
   In `gpui_renderer_d3d11/src/directx_renderer.rs:943-1009`, `prepare_surfaces` swaps the device context state twice every frame that contains *any* `SurfaceSource::D3D11(_)`, even when every surface skips redrawing because its snapshot didn't change.
   - **What to add**: An optional `fn needs_encode(&self) -> bool` (or lazy swap inside the pass before its first draw) on `D3D11Surface` so static surfaces pay zero context-swap cost.

6. **Skip redundant pipeline/uniform binds in `MetalRenderer::draw_surfaces`**
   In `gpui_platform_apple/src/metal_renderer.rs:1244-1266`, `draw_surfaces` calls `setRenderPipelineState(&self.rgba_pipeline_state)` and `setFragmentBytes(&srgb)` for *every* surface in the loop, even when consecutive surfaces are RGBA with the same `srgb` flag. Track the last bound pipeline/`srgb` value in the loop.

7. **Frame-completion signal for surface passes (removes per-frame callbacks)**
   On `wgpu`, `gpui-webgl` registers `encoder.on_submitted_work_done(...)` every frame (`src/backend/wgpu.rs:329`) to detect dropped encoders; on `Metal`, it retains the entire `MTLCommandBuffer` and polls `status()` (`src/backend/metal.rs:318`). If `gpui-paint-surface` tracked a single per-frame submitted/dropped token (or callback list) and exposed it to surface passes, all surfaces in a window could share one completion signal.

8. **Opaque / full-window fast path (larger architectural win)**
   Currently all surfaces are composited in the transparent pass after `draw_opaque_quads` with blending enabled, even when `AlphaMode::Opaque` is set. Two additions in `gpui-paint-surface` would cut GPU memory bandwidth significantly:
   - Support `AlphaMode::Opaque` surfaces without blending (and/or participating in the depth buffer so pixels behind them are skipped).
   - For a single full-window, opaque, unmasked, square-cornered surface with no overlays behind it, optionally render directly into the window's drawable/backbuffer instead of an intermediate texture + fullscreen blit.

---

## Suggested order to tackle

1. **In `gpui-paint-surface`**: Cache surface `wgpu::BindGroup`s, add `WgpuTexture::from_view`, and batch pipeline state in `D3D11Renderer::draw_surfaces` / `MetalRenderer::draw_surfaces`.
2. **In `gpui-webgl` (`effect.rs`)**: Cache `program.samplers()`, eliminate per-uniform `Vec` allocations in `FrameData`/`Draw`, and add `Slot`-based draw overrides.
3. **In `gpui-webgl` (`wgpu.rs`)**: Switch uniform bindings to dynamic offsets and reuse the scratch `Vec<u32>`.
4. **In `gpui-paint-surface` + `gpui-webgl`**: Shared `wgpu` staging belt, D3D11 lazy/dirty `SwapDeviceContextState`, and shared frame-completion signaling.
