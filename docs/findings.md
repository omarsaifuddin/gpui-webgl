# Codebase Audit & Findings (`gpui-webgl` + `gpui-paint-surface`)

Audit of `gpui-webgl` (at `1f493f6`) and its paired GPU surface integration in `../gpui-paint-surface` (at `831d8a5e`).

> **Current status** — The working tree pins [gpui-paint-surface `f5a7c799`](https://github.com/omarsaifuddin/gpui-paint-surface/commit/f5a7c799f02b16290ac512e9925bb8569c764d61). The problem descriptions and source locations below describe the original audit revisions.
>
> **Windows verification** — `cargo test --locked` passed 103 unit and GPU tests plus one doc-test, up from 86 tests at the baseline. The paired renderer suites passed 25 D3D11 and 60 wgpu tests. One unrelated wgpu test for a mislabelled device remains ignored.
>
> **Platform coverage** — Clippy passed with warnings denied on Windows and for the Linux x86-64 and macOS arm64 cross-targets. The Windows cross-check used an empty build-time Metal library for Rust type checking. Native Linux and macOS execution, including Metal shader compilation, is pending.

---

## Summary of Priority Findings

| Severity | Repo | Area | Finding |
|---|---|---|---|
| ~~Critical~~ **(Resolved)** | `gpui-webgl` | Metal (`metal.rs`) | Uninitialized `Input::previous` / `Image::surface` reads now bind a 1×1 cleared fallback texture (`cache.empty`) instead of `nil` |
| ~~Critical~~ **(Resolved)** | `gpui-webgl` | Metal (`metal.rs`) | `upload()` and test `read()` now use `MTLStorageMode::Managed` (with `synchronizeResource`) on Intel/AMD Macs and `Shared` only on Apple Silicon |
| ~~Critical~~ **(Resolved)** | `gpui-webgl` | GLSL (`lib.rs`) | `precision` statement stripper now enforces a whitespace word boundary so `precision_*` identifiers are preserved |
| ~~Critical~~ **(Resolved)** | `gpui-paint-surface` | wgpu | After preparing each scene, the renderer drops bind groups for retired surface textures, including on cache hits and empty scenes. |
| ~~High~~ **(Resolved)** | `gpui-webgl` | Validation (`effect.rs`, `wgpu.rs`, `metal.rs`) | `Image::check` uses `usize::checked_mul`, rejects `0×0` `Image::float`, validates `TargetSize::Scale`/`Fixed`, and checks `wgpu`/`Metal` texture dimension limits before GPU creation |
| ~~High~~ **(Resolved)** | Both | D3D11 | `needs_encode_on(device)` checks the device and input surface revisions. GPUI isolates passes and restores the window state after replay. |
| ~~High~~ **(Resolved)** | `gpui-webgl` | WGSL (`program.rs`) | `Program::wgsl` now enforces `@group(0)`, 32-bit scalar widths, single-sampled 2D float textures at `2 + 2i`, filtering samplers at `3 + 2i`, and distinct `Uint` (`u32`) packing |
| ~~High~~ **(Resolved)** | `gpui-paint-surface` | Compositing | All three renderers use premultiplied blending for surfaces, preserving additive pixels and bright highlights. |
| ~~Medium-High~~ **(Resolved)** | `gpui-webgl` | Metal (`metal.rs`) | Pooled vertex `in_flight` flags are armed only after all passes succeed and cleared in `State::settle` when command buffers are abandoned (`FrameSubmitted` parity with `gpui-paint-surface` remains optional) |
| ~~Medium-High~~ **(Implemented)** | `gpui-paint-surface` | Metal | Checks device, texture type, sample count and shader-read usage. Skips unsupported Core Video formats and failed plane conversions. Native testing is pending. |
| ~~Medium~~ **(Resolved)** | `gpui-webgl` | API & Examples (`element.rs`, `examples/*`) | `EffectCanvas` / `Surface::canvas` now passes physical `size` & `bounds`, forwards `.rounded(...)` / `.opacity(...)` / `.alpha_mode(...)`, and deduplicates error logs |
| ~~Medium~~ **(Resolved)** | `gpui-webgl` | wgpu (`wgpu.rs`) | `bound.groups` now uses tick-based LRU eviction and clears held bind groups on 0-draw passes |

---

## 1. Correctness & Safety Bugs in `gpui-webgl`

> **Status** — Fixes for 1.1 through 1.10 are implemented. For 1.5, GPUI keeps the old `needs_encode()` method deprecated and uses `needs_encode_on(device)` for state isolation. Replaying a snapshot also checks whether an input surface has drawn since the last presentation.

### 1.1 [Critical] Metal binds `nil` textures on frame 0 of feedback and uninitialized surface reads
- **Location:** [`src/backend/metal.rs:444-456`](../src/backend/metal.rs#L444-L456) (compare [`src/backend/wgpu.rs:103, 315, 436`](../src/backend/wgpu.rs#L436))
- **Problem:** On the first frame of a persistent feedback pass (`Input::previous`) or when reading an `Image::surface` that has not rendered yet, `state.canvas.read(effect, read)` returns `None`. `metal.rs` passes `None` directly to `setVertexTexture_atIndex` / `setFragmentTexture_atIndex`. While Direct3D 11 defines sampling an unbound `NULL` SRV as `(0, 0, 0, 0)`, sampling a `nil` texture in Metal is GPU undefined behavior and immediately aborts under `MTL_DEBUG_LAYER=1` (`feedback_and_replaced_vertices`, `trails_match_a_simulation`, and `random_effects_match_a_model` will fail on macOS).
- **Remedy:** Allocate a 1×1 cleared `[0, 0, 0, 0]` `RGBA8Unorm` fallback texture in `metal::Cache` (just like `cache.empty` in `wgpu.rs`) and bind `view.or(cache.empty.as_deref())`.

### 1.2 [Critical] Metal `MTLStorageMode::Shared` 2D textures fail on Intel and AMD Macs
- **Location:** [`src/backend/metal.rs:339`](../src/backend/metal.rs#L339) (`upload`), [`src/backend/metal.rs:607`](../src/backend/metal.rs#L607) (`tests::read`)
- **Problem:** `upload()` and `tests::read()` create 2D `MTLTexture`s with `MTLStorageMode::Shared`. On macOS, Metal only permits `MTLStorageMode::Shared` for textures on Apple Silicon GPUs (`supportsFamily(MTLGPUFamily::Apple1)`); Intel integrated GPUs (even though `hasUnifiedMemory()` is true) and AMD discrete GPUs reject `MTLStorageMode::Shared` on 2D textures with a Metal validation failure (compare `../gpui-paint-surface/crates/gpui_platform_apple/src/metal_renderer.rs:636-643`).
- **Remedy:** Check `device.supportsFamily(MTLGPUFamily::Apple1)` (or use `MTLStorageMode::Managed` on non-Apple macOS GPUs, plus `blit.synchronizeResource(&shared)` before `getBytes` in `tests::read`).

### 1.3 [Critical] GLSL `precision` stripper silently deletes user statements starting with `"precision..."`
- **Location:** [`src/lib.rs:88-98`](../src/lib.rs#L88-L98)
- **Problem:**
  ```rust
  while code.trim_start().starts_with("precision") {
      let Some(semi) = code.find(';') else { break };
      ...
  ```
  `starts_with("precision")` does not check for a word boundary. Any line inside a shader starting with an identifier prefixed by `precision` — such as `precision_scale = 2.0;`, `precisionFactor += 0.5;`, or `precision_helper();` — is treated as a `precision` qualifier statement and silently deleted from the shader.
- **Remedy:** Require whitespace after `"precision"`, e.g. `code.trim_start().strip_prefix("precision").is_some_and(|r| r.starts_with(char::is_whitespace))`.

### 1.4 [High] `Image::check` integer overflow, `0×0` float images, unvalidated scaled target sizes, and `wgpu` panics
- **Location:** [`src/effect.rs:587-594`](../src/effect.rs#L587-L594), [`src/effect.rs:826, 886-889`](../src/effect.rs#L886-L889), [`src/backend/wgpu.rs:289-307, 341-368`](../src/backend/wgpu.rs#L341-L368)
- **Problems:**
  1. **32-bit overflow in `Image::check`:** `(width * height * channels) as usize` multiplies `u32` values before casting to `usize`. Large dimensions panic on arithmetic overflow in debug builds and wrap modulo $2^{32}$ in release builds. If wrapped, a short `Vec<f32>` could pass `Image::check` and cause out-of-bounds heap reads inside `unsafe` `D3D11::CreateTexture2D` / `MTLTexture::replaceRegion`.
  2. **`0×0` `ImageData::Float` accepted:** `Image::check` rejects `width == 0 || height == 0` only for `ImageData::Rgba8`, not `ImageData::Float`. `Image::float(0, 0, 1, Arc::new(vec![]), 1)` passes `0 * 0 * 1 == 0` and crashes `wgpu` / `Metal` texture creation.
  3. **Pass target sizes bypass bounds checks:** `Surface::snapshot` checks `size` against `1..=16384`, but does not check `target` after applying `TargetSize::Scale(s)` or `TargetSize::Fixed(w, h)`. Negative or `NaN` scales silently clamp to `1×1` via `.max(1)`, while `Scale(2.0)` on a `10000×10000` canvas or `Fixed(30000, 30000)` produces invalid GPU dimensions.
  4. **`wgpu` panics instead of returning `Err`:** Unlike D3D11 (where `CreateTexture2D` returns an `HRESULT` `Err`, tested in `d3d11::tests::a_frame_that_fails_is_drawn_again_from_the_start`), `wgpu::Device::create_texture` panics and terminates the process if `width` or `height` exceeds `device.limits().max_texture_dimension_2d` (which defaults to `8192` unless elevated limits are requested).
- **Remedy:** Validate `1..=16384` on width/height for both `Image` variants and computed pass `target` sizes, reject non-finite or `<= 0.0` `Pass::scale`, compute expected float length with `usize::checked_mul`, and check `device.limits().max_texture_dimension_2d` in `wgpu::target` and `wgpu::upload` so oversized textures return `anyhow::Result::Err` cleanly.

### 1.5 [High] D3D11 device recovery bypasses `SwapDeviceContextState` and corrupts GPUI's pipeline state
- **Location:** [`src/backend/d3d11.rs:193-220`](../src/backend/d3d11.rs#L193-L220), `../gpui-paint-surface/crates/gpui/src/gpu_surface.rs:110`, `../gpui-paint-surface/crates/gpui_renderer_d3d11/src/directx_renderer.rs:956-974`
- **Problem:** When GPUI recovers from `DXGI_ERROR_DEVICE_REMOVED` / `DEVICE_RESET` with a new `ID3D11Device`, a static `Surface` still holds `state.device == old_device_id` and `state.canvas.last == Some(snapshot)`. Because `D3D11Surface::needs_encode(&self)` does not receive `&ID3D11Device`, `Frame::needs_encode` returns `false`. `D3D11Renderer::prepare_surfaces` then skips `SwapDeviceContextState`, calls `Frame::encode(&new_device, &new_context)`, and `Frame::encode` sees `state.device != id`, resets `state`, and executes `draw()` directly on GPUI's main device context state — overwriting GPUI's RTV, shaders, input layout, viewport, blend state, and rasterizer state (which GPUI only binds once at renderer creation).
- **Remedy:** Change `D3D11Surface::needs_encode(&self, device: &ID3D11Device) -> bool` in `gpui-paint-surface` and return `state.device != device.as_raw() as usize || !state.canvas.is_unchanged(snapshot)` in `gpui-webgl`.

### 1.6 [High] `Program::wgsl` reflection & validation gaps cause render-thread panics or bad uniform packing
- **Location:** [`src/program.rs:58-92, 256-306`](../src/program.rs#L256-L306)
- **Problems:**
  1. **Unchecked bind group index:** `stage_code` checks `binding.binding` without checking `binding.group == 0`. A WGSL resource at `@group(1)` passes `Program::wgsl` and panics in `wgpu::Device::create_render_pipeline`.
  2. **Unchecked handle bindings and image dimensions/types:** `stage_code` (`lines 270-275`) silently ignores non-`Image` globals at even bindings (`@binding(2) var s: sampler`), ignores *all* `Handle` globals at odd bindings `>= 3` (`@binding(3) var t: texture_2d<f32>`, or an orphan sampler at `@binding(5)`), and accepts any `naga::TypeInner::Image` (`texture_cube`, `texture_2d_array`, `texture_3d`, `texture_multisampled_2d`, `texture_storage_2d`, `texture_2d<u32>`). All of these pass `Program::wgsl` and panic when `wgpu` links the pipeline against the hardcoded 2D filterable-float + filtering-sampler `BindGroupLayout`.
  3. **Unchecked scalar byte width:** `uniform()` matches `ScalarKind::Float` and `Sint | Uint` without checking `scalar.width == 4`. WGSL `f16` (`width == 2`) or `f64`/`i64` (`width == 8`) uniforms pass reflection and either panic out-of-bounds in `Uniform::pack` (`block_size / 4 == 0` for a 2-byte struct) or corrupt uniform blocks.
  4. **`u32` uniform saturation & `f32` precision loss:** `Uniform::pack` converts `UniformType::Int` via `(*v as i32) as u32`. WGSL `u32` values `>= 2^31` saturate to `i32::MAX` instead of converting as `u32`, and passing 32-bit integers as `&[f32]` loses integer precision past $2^{24}$ (`16,777,216`).
- **Remedy:** Enforce `binding.group == 0`, `scalar.width == 4`, `Image { dim: D2, arrayed: false, class: Sampled { kind: Float, multi: false } }` at `2 + 2i`, and a non-comparison `Sampler` at `3 + 2i` (with matching counts); distinguish `Sint` vs `Uint` (or offer integer slice setters).

### 1.7 [Medium-High] Metal abandoned command buffers leak pooled vertex buffers and retain uncommitted `MTLCommandBuffer`s
- **Location:** [`src/backend/metal.rs:186-205, 321, 413, 470-496`](../src/backend/metal.rs#L470-L496)
- **Problems:**
  1. `pooled()` sets `pooled.in_flight = true` (`line 493`) during the pass loop, before `commands.addCompletedHandler` is registered (`line 477`). If an error occurs later in `draw()`, `addCompletedHandler` is never registered and `in_flight` remains `true` permanently. Moreover, if GPUI drops an uncommitted `MTLCommandBuffer`, Metal never invokes `completedHandler` on uncommitted buffers, permanently leaking those pooled `MTLBuffer`s.
  2. `state.commands = Some(commands.retain())` (`line 321`) keeps the `MTLCommandBuffer` alive inside each `Surface` until its next encode. If surfaces become hidden/inactive after an abandoned frame, they hold uncommitted `MTLCommandBuffer`s alive against Metal's per-queue command buffer cap (default 64).
- **Remedy:** Pass a lightweight `FrameSubmitted` drop-guard token in `MetalSurface::encode` (mirroring `WgpuSurfaceContext::submitted`), or store a weak/status token that clears `in_flight` flags if dropped before `commit()`.

### 1.8 [Medium] `Pass::indexed(vec![])` passes `Effect::build` and fails at draw time
- **Location:** [`src/effect.rs:407-411`](../src/effect.rs#L407-L411), [`src/backend/d3d11.rs:289`](../src/backend/d3d11.rs#L289), [`src/backend/metal.rs:299`](../src/backend/metal.rs#L299)
- **Problem:** `indices.iter().all(|&i| (i as usize) < vertices)` returns `true` for an empty `Vec`, allowing `Effect::build` to succeed, after which D3D11 `CreateBuffer(ByteWidth: 0)` fails with `E_INVALIDARG` and Metal `buffer()` bails with `"an empty buffer"`.
- **Remedy:** Add `ensure!(!indices.is_empty(), "pass {name}: empty index buffer")` in `Effect::build`.

### 1.9 [Medium] `Draw::set` unconditionally overrides `Draw::values` regardless of call order
- **Location:** [`src/effect.rs:847-853`](../src/effect.rs#L847-L853)
- **Problem:** On `FrameData`, `.set(slot, ...)` and `.values(&[(name, ...)])` write to the same `uniform_ranges` table so the last call wins. On `Draw`, `Surface::snapshot` always checks `d.slots` before `d.values`, so `Draw::new().set(slot, a).values(&[("u", b)])` silently ignores `b`.
- **Remedy:** Store a monotonic sequence number alongside entries in `d.slots` and `d.values` (or resolve `Draw` overrides in order during `snapshot`) so last-write-wins holds consistently.

### 1.10 [Medium] GLSL translator edge cases: multiline `texture2D` line-map drift, duplicate VS/FS samplers, and spaced array uniforms
- **Location:** [`src/lib.rs:60-64, 102-158, 190, 239-275`](../src/lib.rs#L239-L275)
- **Problems:**
  1. **Error line-number drift:** `Translated.lines` is recorded *before* `rewrite()` (`line 190`). When a `texture2D(\n u_tex,\n uv)` call contains a newline before the first comma, `rewrite()` collapses `texture2D(... ,` onto one line, shifting `Translated.lines` out of sync with `Translated.glsl` for all subsequent lines.
  2. **Shared VS + FS `sampler2D` names:** `translate_program` numbers fragment samplers after vertex samplers without deduplicating shared names. If both stages declare `uniform sampler2D u_tex;`, `Program::samplers()` returns `["u_tex", "u_tex"]` and binds the same texture/sampler twice at bindings 2/3 and 4/5.
  3. **Whitespace before array brackets:** `uniform vec3 u_pts [3];` or `uniform vec3 u_pts[ 3 ];` splits into more than 3 tokens and fails with `"a uniform this can't translate"`.

---

## 2. Findings in Paired `../gpui-paint-surface`

> **Status** — Sections 2.1 through 2.4 landed in `f5a7c799`. The previously ignored D3D11 viewport test now runs and passes. Renderer tests verify additive and bright premultiplied pixels on D3D11 and wgpu. The Metal equivalent still needs a Mac.

### 2.1 [Critical] `WgpuRenderer::surface_bind_groups` pins up to 63 dead window-sized textures in VRAM
- **Location:** `../gpui-paint-surface/crates/gpui_renderer_wgpu/src/wgpu_renderer.rs:1726-1743`
- **Problem:**
  ```rust
  if self.resources.surface_bind_groups.len() >= 64 {
      self.resources
          .surface_bind_groups
          .retain(|_, (weak, _)| weak.strong_count() > 0);
  }
  ```
  Every `wgpu::BindGroup` holds a strong reference inside `wgpu-core` to its `wgpu::TextureView` and underlying `wgpu::Texture`. When a user drags a window border through 50–63 intermediate sizes, `gpui-webgl` drops each old `Target`, **but `WgpuRenderer::surface_bind_groups` keeps all 50–63 old `BindGroup`s alive indefinitely** once resizing stops (because `len < 64`, or once at 64, steady-state frames hit `get(&key)` and never enter the `else` branch). At 4K (`3840×2160`), 63 retained `Rgba16Float` targets pin **~4.1 GB of VRAM** (`>2 GB` for `Rgba8`).
- **Remedy:** Call `self.resources.surface_bind_groups.retain(|_, (weak, _)| weak.strong_count() > 0)` unconditionally on every cache miss (which only happens on resize or new surface creation), or at the end of `prepare_surfaces` whenever `surface_bind_groups.len() > scene.surfaces.len()`.

### 2.2 [High] `AlphaMode::Premultiplied` shader un-premultiplication clamps HDR/bloom edges and erases `a == 0` additive glow
- **Location:**
  - `../gpui-paint-surface/crates/gpui_renderer_d3d11/src/shaders.hlsl:1451-1463`
  - `../gpui-paint-surface/crates/gpui_platform_apple/src/shaders.metal:935-947`
  - `../gpui-paint-surface/crates/gpui_renderer_wgpu/src/shaders.wgsl:1487-1501`
- **Problem:** All three renderers implement `AlphaMode::Premultiplied` by computing `color.rgb = color.a > 0.0 ? color.rgb / color.a : 0.0` in the fragment shader and using a straight-alpha blend state (`SRC_ALPHA, ONE_MINUS_SRC_ALPHA`).
  1. Purely additive premultiplied pixels (`rgb > 0, a == 0`) become `(0, 0, 0, 0)` and vanish.
  2. Superluminescent/glowing premultiplied pixels (`rgb > a > 0`, e.g. `(0.8, 0.4, 0.1, 0.2)`) divide to `> 1.0`, which D3D11, Metal, and Vulkan **clamp to `[0.0, 1.0]` on `UNORM` swapchain targets prior to the blend unit's `* SRC_ALPHA`**, darkening `(0.8, ...)` down to `(0.2, ...)`.
- **Remedy:** Configure the surface compositing pipeline on all three renderers to blend with **premultiplied over** (`ONE, ONE_MINUS_SRC_ALPHA`), and output premultiplied values for all three modes without division:
  - `Straight`: `vec4(color.rgb * (color.a * mask), color.a * mask)`
  - `Premultiplied`: `vec4(color.rgb * mask, color.a * mask)`
  - `Opaque`: `vec4(color.rgb * mask, mask)`

### 2.3 [Medium-High] `MetalRenderer` lacks texture validation and aborts the entire window frame on unsupported `CVPixelBuffer` formats
- **Location:** `../gpui-paint-surface/crates/gpui_platform_apple/src/metal_renderer.rs:734-740, 843-855, 1249-1305`
- **Problems:**
  1. Unlike `D3D11Renderer` (`SurfaceTexture::check`) and `WgpuRenderer` (`WgpuTexture::check` + device check), `MetalRenderer` does not verify that a `MetalTexture` or `MetalSurface::encode` output belongs to `self.device`, is `MTLTextureType::Type2D` (`sampleCount == 1`), and has `MTLTextureUsage::ShaderRead`.
  2. In `MetalRenderer::draw_surfaces` (`line 1293`), `anyhow::ensure!(pixel_format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, ...)` aborts the entire window frame if a `CVPixelBuffer` uses video-range NV12 (`420v`, common from hardware decoders) or BGRA, dropping the `MTLCommandBuffer` after `MetalSurface` passes already encoded. It should log a warning once and skip that surface (`continue`), matching D3D11 and wgpu.

### 2.4 [Low-Medium] D3D11 inter-pass state isolation (`#[ignore]`d test)
- **Location:** `../gpui-paint-surface/crates/gpui_renderer_d3d11/src/directx_renderer.rs:956-975`, `surface_tests.rs:621`
- **Problem:** `SwapDeviceContextState` wraps all `D3D11Surface` passes as one group. If an application mixes a custom `D3D11Surface` pass (that leaves scissor rects, depth-stencil state, or a geometry shader bound) before a `gpui-webgl` surface pass, the second pass inherits any state it doesn't explicitly reset (`gpui-webgl` resets rasterizer state, shaders, RTV, blend, viewport, VB/IB/CB, samplers, and SRVs, though not `GSSetShader`/`HSSetShader`/`DSSetShader` or `OMSetDepthStencilState`).

---

## 3. Performance & Memory Improvements

> **Status** — The working tree implements the wgpu LRU, shared snapshot storage for uniform words and sampler inputs, indexed pass data, `ImageSlot`, and stage-specific binding. Dynamic stream data moves into snapshots. D3D11 maps textures to contiguous registers and batches adjacent views. Metal skips redundant state changes. Upload pruning stays per frame to release dropped images promptly. The cold-path wgpu module clone remains.

### 3.1 `wgpu` `bound.groups` uses FIFO instead of LRU and holds stale `TextureView`s on 0-draw frames
- **Location:** [`src/backend/wgpu.rs:119, 425-458, 496-498`](../src/backend/wgpu.rs#L425-L458)
- **Problems:**
  1. New bind groups are `.push()`ed to the end and old ones drained from `..len - max_groups`, **without promoting cache hits**. If Draw 0 binds static Texture A every frame and Draw 1 alternates Textures B and C (`max_groups = 2`), Texture A is evicted and recreated every other frame.
  2. When `data.draws.is_empty()` (clear-only frame), `max_groups` is `(kept * 0).max(kept) == kept` (>= 1), keeping old `BindGroup`s and their `TextureView`s (including uploaded `Image` textures whose CPU `Arc`s were dropped) alive in VRAM.
- **Remedy:** Clear `bound.groups` when `data.draws.is_empty()`, and promote hit entries (or tag entries with the current frame number) so actively bound groups are never evicted ahead of stale ones.

### 3.2 Remaining per-frame allocations in `Surface::snapshot` and `FrameData`
- **Location:** [`src/effect.rs:479-488, 839-898`](../src/effect.rs#L839-L898)
- **Details:**
  - `Surface::snapshot` allocates two `Vec<u32>` uniform blocks (`blocks = [Vec::new(), Vec::new()]`) plus `reads: Vec<Option<usize>>` for *every draw of every pass on every frame*. Packing all stage blocks for the frame into one flat `Vec<u32>` on `Snapshot` (storing `[Range<usize>; 2]` per `DrawFrame`) reduces `2 × passes × draws` heap allocations per frame to 1.
  - `FrameData` uses four `HashMap`s (`vertices`, `instances`, `images`, `draws`). Since an `Effect` typically has 1–5 passes, indexing `vertices`, `instances`, and `draws` by pass index in small `Vec`s (or `SmallVec`) and offering `ImageSlot` (just like uniform `Slot`) eliminates per-frame hashing and string cloning when images or multi-draws are used.

### 3.3 Contiguous SRV registers in D3D11 & stage-specific texture binding in D3D11/Metal
- **Location:** [`src/backend/d3d11.rs:84-96, 536-550`](../src/backend/d3d11.rs#L536-L550), [`src/backend/metal.rs:444-456`](../src/backend/metal.rs#L444-L456)
- **Details:**
  - `d3d11::write_hlsl` already rewrites samplers to contiguous `register(s0), register(s1), ...`, while textures remain at sparse `t2, t4, t6, ...`. Rewriting textures to `t0, t1, ...` would allow one batched `PSSetShaderResources(0, &views)` call per draw (skipped if identical to the previous draw) and one batched unbind at pass end, instead of `2 × n_samplers` individual D3D11 calls.
  - Both `d3d11.rs` and `metal.rs` bind *all* `0..n_samplers` textures to the vertex shader whenever `has_vs_samplers` is true, even if VS only samples index `0` and FS samples `1..8`. `program.vertex.samplers` and `program.fragment.samplers` already know the exact per-stage indices.

### 3.4 Redundant per-draw state calls in `metal.rs` & per-frame `Uploads::prune()`
- **Location:** [`src/backend/metal.rs:429-457`](../src/backend/metal.rs#L429-L457), [`src/backend/mod.rs:80-84`](../src/backend/mod.rs#L80-L84)
- **Details:**
  - Unlike `d3d11.rs` (which tracks `last_viewport`, `last_blend`, and `prev_blocks` across `data.draws`), `metal.rs` re-binds pipeline state, viewport, blend color, uniform bytes, and sampler states on every draw in `data.draws` (even though `pipeline.sampler` is constant for the entire pass).
  - `cache.images.prune()` still iterates the entire `Uploads` map every frame on all three backends instead of pruning on upload misses.
  - `wgpu::module()` (`src/backend/wgpu.rs:186`) still clones `code.module` on pipeline creation (minor, cold path only).

---

## 4. API Ergonomics, HiDPI Correctness & Feature Gaps

> **Status:** Items **4.1**, **4.2**, **4.3**, and **4.4** have all been **resolved** in the working tree:
> - Added [`EffectCanvas`](../src/element.rs) and [`CanvasContext`](../src/element.rs) (`Surface::canvas`), forwarding snapped physical target size (`ctx.size` / `ctx.size_f32()`), logical `bounds`, GPUI styles (`.rounded(...)`, `.opacity(...)`), and `.alpha_mode(...)` (plus `Surface::paint_frame_with` / `Snapshot::paint_with`).
> - Updated [`examples/plasma.rs`](../examples/plasma.rs) and [`examples/trails.rs`](../examples/trails.rs) to use `Surface::canvas` with physical `ctx.size_f32()` and `AlphaMode::Opaque`.
> - Added [`FrameData::stream_vertices`](../src/effect.rs) / `stream_vertices_stamped` supporting any stream slot (including dynamic per-instance streams) and partial element counts up to initial capacity across D3D11, Metal, and wgpu.
> - Deduplicated consecutive identical paint errors per `Surface`.

### 4.1 `effect_canvas` drops `bounds: Bounds<Pixels>`, causing HiDPI & layout bugs in `examples/plasma.rs` and `examples/trails.rs`
- **Location:** [`src/element.rs:10-22`](../src/element.rs#L10-L22), [`examples/plasma.rs:38-41`](../examples/plasma.rs#L38-L41), [`examples/trails.rs:104, 120-123`](../examples/trails.rs#L104)
- **Problem:** `gpui::canvas`'s paint callback receives `(bounds, _, window, cx)`, but `effect_canvas` only forwards `(effect, window)` to the user's closure.
  - Both `plasma.rs` and `trails.rs` work around this by reading `window.viewport_size()`, which is the **entire window's logical pixel size** — wrong whenever the element is not fullscreen, and wrong on HiDPI displays!
  - In `trails.rs:104`, `u_texel` for the half-scale `"glow"` blur pass is set to `[2. / logical_w, 2. / logical_h]`, whereas `Surface::paint_frame` sizes the `"glow"` texture from `0.5 * window.snapped_size(bounds)` (**physical** device pixels). On a 2× Retina or 1.5× Windows HiDPI display, the blur kernel steps by 2 or 1.5 texels instead of 1 texel, causing visible blur banding.
  - `Draw::viewport([x, y, w, h])` also takes **physical** target pixels, which callers inside `effect_canvas` cannot compute without `bounds` / `window.snapped_size(bounds)`.
- **Remedy:** Pass `bounds: Bounds<Pixels>` (or a small frame context containing `bounds`, `physical_size: [u32; 2]`, and `&mut App`) to the `effect_canvas` closure, and update `plasma.rs` / `trails.rs` to use the canvas's snapped physical size.

### 4.2 No support for `AlphaMode` or `corner_radii` in `Surface::paint_frame`, `Snapshot::paint`, or `effect_canvas`
- **Location:** [`src/effect.rs:905-918, 976-980`](../src/effect.rs#L905-L918), [`src/element.rs:10-22`](../src/element.rs#L10-L22)
- **Problem:** All high-level paint helpers hardcode `gpui::gpu_surface(bounds, source)` (`AlphaMode::Straight`, `Corners::default()`).
  - Transparent effects using `Blend::Premultiplied` or `Blend::Additive` suffer double-premultiplication dark halos unless composited with `AlphaMode::Premultiplied`.
  - Opaque effects (`plasma`, `trails`) cannot opt into `AlphaMode::Opaque`.
  - Callers cannot apply GPUI's anti-aliased SDF rounded corners (`.rounded(...)`) without bypassing `Surface::paint_frame` and manually constructing `gpui::PaintGpuSurface`.
- **Remedy:** Implement `gpui::Element` + `gpui::Styled` on a dedicated `EffectElement` (mirroring `gpui::surface(...)` in `gpui-paint-surface/crates/gpui/src/elements/surface.rs`), automatically forwarding style `.rounded(...)`, `.opacity(...)`, and `.alpha_mode(...)` to `PaintGpuSurface`.

### 4.3 Dynamic geometry (`FrameData::vertices`) only replaces stream 0 at fixed full length
- **Location:** [`src/effect.rs:733-748`](../src/effect.rs#L733-L748)
- **Problem:** `FrameData::vertices` requires `data.len() == stream.data.len()` and only targets `streams[0]`. Applications cannot:
  - update a per-instance stream (`streams[1]`) each frame when `streams[0]` is a static quad (e.g. CPU-simulated instanced particles/glyphs), unless stream order is inverted;
  - draw a variable number of vertices (`0..vertex_count`) from a preallocated dynamic vertex buffer without uploading the entire capacity every frame.
- **Remedy:** Allow `vertices_for_stream(pass, stream_index, data)` with `data.len() <= capacity_len` (updating drawn vertex/instance count accordingly, or adding `FrameData::vertex_count`).

### 4.4 Unthrottled `eprintln!` in `effect_canvas`
- **Location:** [`src/element.rs:17-19`](../src/element.rs#L17-L19)
- **Problem:** Frame errors print to stderr via `eprintln!` on every animation frame (60–120 Hz) instead of using `log::error!` (ideally deduplicated/throttled per surface).

---

## 5. Documentation, Hygiene, Clippy & Testing Gaps

1. **[Resolved]** Both [Cargo.toml](../Cargo.toml) and [README.md](../README.md) pin GPUI at `f5a7c799`.
2. **[Resolved] Outdated [`docs/roast.md`](roast.md):** Added status header pointing to `docs/findings.md`.
3. **[Resolved] Active `cargo clippy --all-targets` warnings (3):** Fixed all warnings (`cargo clippy --all-targets -- -D warnings` is now clean).
4. **[Native runs pending]** The [CI workflow](../.github/workflows/ci.yml) runs Clippy, tests and doc-tests on Windows, Ubuntu with Mesa Vulkan, and macOS with Metal validation. The macOS renderer test warns if no Metal device is present and fails on renderer initialization errors when a device is available.
5. **[Resolved] Regression tests and doc-tests**
   - Added crate-level runnable doc-test (`cargo test --doc`), `wgpu` LRU/0-draw bind-group test, `wgpu` oversized-image non-panicking recovery test, fractional-scale GPUI `EffectCanvas` & error-dedup tests, cross-backend dynamic instance/partial-vertex stream tests, GLSL `precision_*` / multiline `texture2D` / shared VS+FS `sampler2D` / spaced array uniform tests, WGSL `@group(0)` / handle-binding / `f16` / `u32` packing tests, and `Effect`/`Image`/`Draw` validation & override-precedence tests.
   - The D3D11 tests verify that a cached frame redraws after device replacement, preserves the window rasterizer, and invalidates when an input surface changes.
   - The headless wgpu resize test measures live GPU resources after the device finishes its work. On the old pin, 20 resizes added 20 textures, 40 views and 20 bind groups. On the new pin the counts stayed at baseline.
   - A multi-draw test covers shared image slots, draw overrides, and independent uniform values on each backend.
