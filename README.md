# gpui-webgl

Shaders inside [GPUI](https://github.com/zed-industries/gpui) elements: WebGL 1 GLSL or WGSL,
one pass or many, drawn on the window's own GPU device and composited like an image, with
nothing copied through the CPU. One API on all three of GPUI's renderers:

| Platform | GPUI renderer | gpui-webgl backend |
|---|---|---|
| macOS | Metal | Metal source written by naga, encoded on GPUI's command buffer |
| Windows | Direct3D 11 (or wgpu) | HLSL bytecode from naga and D3DCompile, run as a GPUI surface pass |
| Linux | wgpu (Vulkan) | naga modules handed to wgpu, recorded into GPUI's frame encoder |

```rust
let effect = gpui_webgl::Effect::fragment("
precision mediump float;
uniform float u_time;
varying vec2 v_uv;
void main() {
    gl_FragColor = vec4(v_uv, 0.5 + 0.5 * sin(u_time), 1.0);
}")?;
let surface = effect.surface();

// In a view's render:
surface
    .canvas(move |ctx, window, _| {
        window.request_animation_frame();
        ctx.frame().values(&[
            ("u_time", &[start.elapsed().as_secs_f32()]),
            ("u_size", &ctx.size_f32()),
        ])
    })
    .alpha_mode(gpui::AlphaMode::Opaque)
    .size_full()
```

`cargo run --example plasma` and `cargo run --example trails` show a single pass and a
four-pass effect (instanced particles, feedback trails, a half-size glow, a composite).

## Requirements

gpui-webgl draws through `Window::paint_gpu_surface`, which upstream GPUI doesn't have yet. It
depends on the GPUI branch that adds it:
[omarsaifuddin/gpui-paint-surface](https://github.com/omarsaifuddin/gpui-paint-surface)
(`windows-paint-surface`). Your application must use the same GPUI:

```toml
[dependencies]
gpui-webgl = { git = "https://github.com/omarsaifuddin/gpui-webgl" }
gpui = { git = "https://github.com/omarsaifuddin/gpui-paint-surface", rev = "f5a7c799" }
gpui_platform = { git = "https://github.com/omarsaifuddin/gpui-paint-surface", rev = "f5a7c799" }
```

On macOS, GPUI compiles its own Metal shaders with Xcode's `metal` tool; without Xcode, turn on
`gpui_platform`'s `runtime_shaders` feature. Windows needs the system's `d3dcompiler_47.dll`,
which Windows 10 and 11 ship. The pinned GPUI uses an API that is unstable before Rust 1.100;
the repository's `rust-toolchain.toml` selects 1.100.0 for builds and tests.

## The pieces

- **[`Program`]**: a vertex and a fragment stage, parsed and validated by naga and reflected:
  each uniform's type, offset and array stride, the samplers either stage reads, and the
  vertex inputs. `Program::glsl(vertex, fragment)` takes WebGL 1 shaders;
  `Program::fragment(source)` puts a fragment shader over a quad with `v_uv` from the top
  left; `Program::wgsl(source)` takes WGSL. Errors in GLSL name the line of your shader.
  `assume_loops_end` (unsafe) leaves out the check naga adds to every loop, for shaders whose
  loops you know to end.
- **[`Effect`]**: named passes, each a program drawing into a target of its own. A pass reads
  textures from earlier passes (`Input::pass`), from a persistent pass's previous frame
  (`Input::previous`, for feedback), or from images you give each frame (`Input::image`,
  8-bit or float, or another surface's output). Per pass: target scale or size,
  `Format::Rgba8` or `Rgba16Float`, blend (`Replace`, `Alpha`, `SrcAlpha` as WebGL's
  `blendFunc(SRC_ALPHA, ONE_MINUS_SRC_ALPHA)`, `Premultiplied`, `Additive`, `Coverage`,
  `Constant` for a crossfade), clear colour, filter, addressing, vertex streams with
  instancing, indices and topology. The last pass is what's
  painted. Building an effect checks that it all fits: every sampler bound, inputs that exist,
  streams that match the vertex shader, uniforms shared by name that agree on their shape.
- **[`Surface`]** and **[`EffectCanvas`]**: one canvas of an effect; any number of surfaces
  share the effect's compiled pipelines, and the targets of passes no later frame reads. Paint
  each surface at most once a frame via `surface.canvas(...)` (which passes snapped physical
  target pixels and layout bounds to your closure, and forwards GPUI styles like `.rounded(...)`,
  `.opacity(...)`, and `.alpha_mode(...)`), `effect_canvas`, or `Surface::paint_frame` /
  `paint_frame_with`. It draws only when its frame has changed: presenting the window again
  costs it nothing, and feedback moves on once per frame you paint.
- **[`FrameData`]** and **[`Snapshot`]** hold uniforms, images, instance counts and replacement
  vertex or instance streams. Set uniforms and images by name, or resolve a [`Slot`] with
  `Effect::slot` and an [`ImageSlot`] with `Effect::image_slot` once, then call `FrameData::set`
  and `FrameData::set_image`. Use `stream_vertices` to update any stream up to its original
  capacity. Painting packs the frame so GPUI can replay it with the scene.
- **[`Draw`]**: a pass drawn several times a frame (`FrameData::draws`), each draw with its
  own viewport (which may reach past the target), uniforms, images and blend; none clears
  the target only.
- **[`Image`]**: 8-bit or float texels, uploaded once for every surface of the effect while
  they live (an image is known by its `Arc`) and again when its stamp changes; `flip_y()`
  uploads it bottom row first, as WebGL's `UNPACK_FLIP_Y_WEBGL`; `Image::surface` reads
  another surface's last output on the same device.
- **[`Shader`]**: the original single-program API (a program, optionally additive, with an
  optional second fragment pass), kept as a one- or two-pass effect.

```rust
let blur = Arc::new(Program::fragment(BLUR)?);
let effect = Effect::new()
    .pass("scene", Program::fragment(SCENE)?)
    .pass("blur_x", Pass::new(blur.clone()).input("u_src", Input::pass("scene")).scale(0.5))
    .pass("blur_y", Pass::new(blur).input("u_src", Input::pass("blur_x")))
    .pass("trail", Pass::new(Program::fragment(TRAIL)?)
        .input("u_last", Input::previous("trail"))
        .input("u_new", Input::pass("blur_y"))
        .persistent())
    .build()?;
let dir = effect.slot("u_dir").unwrap();
let frame = effect.frame().values(&[("u_time", &[t])]).set(dir, &[1. / 512., 0.]);

// A pass drawn twice: a picture into the left half, another faded in over the right.
let frame = frame.draws("scene", [
    Draw::new().viewport([0., 0., 256., 512.]).image("u_src", Image::rgba(left, 1)),
    Draw::new().viewport([256., 0., 256., 512.]).image("u_src", Image::rgba(right, 1))
        .blend(Blend::Constant).constant(0.5),
])?;
```

`effect.prewarm()` compiles what doesn't need a device on a background thread (HLSL
bytecode on Windows, Metal source and the pipelines on the default device on macOS), so the
first frame doesn't stall on a shader compiler.

## Shaders

### WebGL 1 GLSL

What WebGL 1 shaders use, translated mechanically into the Vulkan-style GLSL naga reads, the
shading itself untouched:

- `attribute`, `varying`, loose `uniform`s and `sampler2D`s, one declaration a line.
  Precision qualifiers are dropped wherever they are.
- Varyings are matched between the stages by name and type.
- `texture2D(sampler, uv)` (and `texture2DLod`); vertex shaders read textures at level 0.
- `gl_FragColor`; `gl_Position`. Fragment coordinates and textures start at the top left on
  every backend, as `v_uv` from `Program::fragment` does.
- Uniforms are filled with tightly packed floats: a `vec3[4]` takes 12, a `mat3` 9 (column
  by column); `int`s take floats too.

Not covered: WebGL 2, several render targets, `gl_FragData`, cube maps, and naga's own limits
(no `mat2`/`mat3x2` in uniform blocks).

### WGSL

One `@vertex` and one `@fragment` entry point in one module, bound in group 0: the vertex
stage's uniforms at binding 0, the fragment stage's at 1, texture *i* at 2 + 2*i* and its
sampler at 3 + 2*i*. Vertex inputs are `@location`s 0, 1, 2 … in stream order.

## Status

The Direct3D 11 and wgpu backends are tested on Windows by drawing on real devices and
reading the pixels back: multipass chains and images, separate targets per surface,
additive instancing in half floats, indexed geometry, feedback across frames, replaced
vertex data, float images read in vertex shaders, WGSL, draws with their own viewports,
uniforms and blends, flipped and shared uploads, and surfaces reading each other. The two
examples are held to what their shaders say, worked out on the CPU, and random effects to a
model, through frames presented again, painted again, resized, and dropped. The Metal backend
has the same tests; at the time of writing they've been type-checked for macOS but not yet run
on a Mac. `cargo test` runs whichever apply to the platform. The [CI workflow](.github/workflows/ci.yml)
checks Windows, Linux and macOS on pull requests and pushes to `main`. Linux uses Mesa's
Lavapipe Vulkan driver. Hosted macOS compiles the Metal shaders and reports skipped rendering
in the job summary if the runner has no Metal device. To require GPU execution, dispatch the
workflow from `main` with `metal_hardware` enabled and a Mac runner labelled `gpui-metal`.

GPUI's side (surfaces drawn like images, passes run in the renderer's own frame) is tested
in the GPUI branch, on each renderer.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).

[`Program`]: src/program.rs
[`Effect`]: src/effect.rs
[`Surface`]: src/effect.rs
[`EffectCanvas`]: src/element.rs
[`FrameData`]: src/effect.rs
[`Snapshot`]: src/effect.rs
[`Slot`]: src/effect.rs
[`ImageSlot`]: src/effect.rs
[`Draw`]: src/effect.rs
[`Image`]: src/effect.rs
[`Shader`]: src/shader.rs
