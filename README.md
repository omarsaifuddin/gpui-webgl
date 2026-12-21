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
gpui_webgl::effect_canvas(surface.clone(), move |effect, window| {
    window.request_animation_frame();
    effect.frame().values(&[("u_time", &[start.elapsed().as_secs_f32()])])
})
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
gpui = { git = "https://github.com/omarsaifuddin/gpui-paint-surface", rev = "4d59d1c2" }
gpui_platform = { git = "https://github.com/omarsaifuddin/gpui-paint-surface", rev = "4d59d1c2" }
```

On macOS, GPUI compiles its own Metal shaders with Xcode's `metal` tool; without Xcode, turn on
`gpui_platform`'s `runtime_shaders` feature. Windows needs the system's `d3dcompiler_47.dll`,
which Windows 10 and 11 ship.

## The pieces

- **[`Program`]**: a vertex and a fragment stage, parsed and validated by naga and reflected:
  each uniform's type, offset and array stride, the samplers either stage reads, and the
  vertex inputs. `Program::glsl(vertex, fragment)` takes WebGL 1 shaders;
  `Program::fragment(source)` puts a fragment shader over a quad with `v_uv` from the top
  left; `Program::wgsl(source)` takes WGSL. Errors in GLSL name the line of your shader.
- **[`Effect`]**: named passes, each a program drawing into a target of its own. A pass reads
  textures from earlier passes (`Input::pass`), from a persistent pass's previous frame
  (`Input::previous`, for feedback), or from images you give each frame (`Input::image`,
  8-bit or float). Per pass: target scale or size, `Format::Rgba8` or `Rgba16Float`, blend
  (`Replace`, `Alpha`, `Premultiplied`, `Additive`, `Coverage`), clear colour, filter,
  addressing, vertex streams with instancing, indices and topology. The last pass is what's
  painted. Building an effect checks that it all fits: every sampler bound, inputs that exist,
  streams that match the vertex shader, uniforms shared by name that agree on their shape.
- **[`Surface`]**: one canvas of an effect, with its own targets; any number of surfaces share
  the effect's compiled pipelines. Paint each surface at most once a frame.
- **[`FrameData`]** and **[`Snapshot`]**: a frame's uniforms (by name, or by a [`Slot`]
  resolved once), replaced vertex data, instance counts and images. Painting snapshots the
  frame (uniforms packed into each stage's block) so GPUI can replay it with the scene.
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
vertex data, float images read in vertex shaders, and WGSL. The Metal backend has the same
tests; at the time of writing they've been compiled for macOS but not yet run on a Mac.
`cargo test` runs whichever apply to the platform.

GPUI's side (surfaces drawn like images, passes run in the renderer's own frame) is tested
in the GPUI branch, on each renderer.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).

[`Program`]: src/program.rs
[`Effect`]: src/effect.rs
[`Surface`]: src/effect.rs
[`FrameData`]: src/effect.rs
[`Snapshot`]: src/effect.rs
[`Slot`]: src/effect.rs
[`Shader`]: src/shader.rs
