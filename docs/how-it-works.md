# How gpui-webgl works

<!-- diagram: the pieces (Program, Effect, Surface, Snapshot, backends, GPUI) -->

## From source to a program

A WebGL 1 shader isn't something naga reads, so `translate_program` rewrites it into the
Vulkan-style GLSL 4.50 naga's GLSL frontend takes. The rewrite is token-aware and leaves
comments and the shading alone:

1. `#version 450`; `precision` statements and qualifiers go.
2. `attribute`s become `layout(location = n) in`, in declaration order.
3. `varying`s become `out` in the vertex shader, in declaration order, and `in` in the
   fragment shader at the location of the vertex varying with the same name (a name or type
   that doesn't match is an error).
4. Loose `uniform`s go into one block per stage, `Params`, at binding 0 (vertex) or 1
   (fragment). Members keep their names, so the body reads them unchanged.
5. Each `sampler2D` becomes a texture at binding 2 + 2*i* and a sampler at 3 + 2*i*, the
   fragment shader's numbered after the vertex shader's (sharing one binding when both
   stages declare the same name), and `texture2D(s, …)` reads
   `texture(sampler2D(s, s_sampler), …)`. In a vertex shader, which has no derivatives to
   pick a mip with, it's `textureLod(…, 0.0)`.
6. `gl_FragColor` becomes an output at location 0.

The translator keeps a map from each line it wrote to the line of your shader it came from,
so a naga error names your line.

naga parses and validates the result, and [`Program`](../src/program.rs) reflects what it
needs from the module rather than from the source: each uniform's type, byte offset and array
stride as naga lays the block out (std140), the samplers by binding, and the vertex inputs
by location. WGSL skips the translation: it's written to the same bindings.

## An effect

[`Effect::build`](../src/effect.rs) resolves everything that can be resolved once:

- each pass's inputs to an earlier pass, a persistent pass (feedback) or an image name;
- its vertex streams against the vertex shader's inputs, and its vertex and instance counts;
- every uniform name to a **slot**, shared by every stage of every pass that declares it,
  with each stage's list of (slot, layout).

A frame's values are kept by slot, so packing a frame is a walk over each stage's layout with
no string comparisons; [`Effect::slot`] hands a slot to code that sets a uniform every frame.

A pass draws once over its whole target, or once per [`Draw`] the frame gives it
(`FrameData::draws`): each with its own viewport, uniforms over the frame's, images over the
pass's inputs, blend and blend constant. Snapshotting packs each draw's blocks and resolves
each sampler to a pass's target or an image.

## Painting a frame

<!-- diagram: one frame, from paint to the screen -->

1. `Surface::paint_frame` asks GPUI for the bounds' size in device pixels as GPUI will snap
   them (`Window::snapped_size`), so a texture maps one texel to one pixel at fractional
   scales too.
2. It **snapshots** the frame. Draws refer to ranges in two shared arrays of packed uniform
   words and sampler inputs. The snapshot takes ownership of replacement vertex data.
   A pass that nothing reads in this frame, say
   because the draws that would have were given images instead, is left out. A snapshot is
   immutable, so GPUI can draw it again when it replays the scene.
3. It looks at `Window::gpu_context()` and wraps the snapshot in the matching GPUI surface
   source: a `MetalSurface` pass, a `D3D11Surface` pass, or a `WgpuSurfacePass`.
4. `Window::paint_gpu_surface` records the surface in the scene at the current draw order,
   with the bounds, content mask, element opacity and corner radii, like an image.
5. When GPUI draws the frame, the renderer runs each surface's pass on its own device before
   its window pass (Metal: on GPUI's command buffer; Direct3D 11: on the immediate context
   in a clean device context state of its own; wgpu: recorded into GPUI's frame encoder).
   The pass draws the effect's passes into their targets, unless the surface already shows
   this frame, and returns the last one.
6. The renderer composites that texture in paint order using premultiplied blending.
   It applies opacity and corner coverage to both colour and alpha, preserving additive
   colour even where a premultiplied surface has zero alpha.

GPUI keeps control of submission and presentation throughout: nothing is read back,
uploaded again, or synchronised by hand.

## Frames already drawn

GPUI presents a window's whole scene when any of it changes, and runs every surface's pass
each time. A surface remembers the frame it drew last, and draws only one that can come out
different:

- If no pass keeps anything from frame to frame, that's one with other sizes, uniforms,
  vertices, draws or images. An image is the same if its texels and its stamp are; another
  surface's output, if that surface hasn't drawn since.
- If one does (see Feedback), each frame goes on from the last. Every frame you paint is
  drawn, even one with the same values, and only the very same one, presented again, isn't.

On Direct3D 11, `needs_encode_on` checks the renderer's current device and the input surfaces
before GPUI skips the context state swap. After device recovery even a static snapshot draws
again. GPUI clears the isolated state between passes and restores the window's state afterward.
On wgpu, GPUI drops cached bind groups for retired surface textures after preparing each scene.

A frame that failed doesn't count, and nor does one GPUI dropped after the surface had drawn,
which its wgpu and Metal renderers do when they can't record the rest of the window's frame:
the surface goes back to the frame before it, and draws the next whatever it is.

## Caches

- **Per program**: the device-independent backend code: HLSL bytecode on Windows, Metal
  source on macOS. Made on first use or by `Effect::prewarm`.
- **Per effect and device**: pipelines (shaders linked with their vertex layout, blend state
  and target format), samplers, and the vertex and index buffers of fixed geometry. Shared by
  every surface of the effect; rebuilt if the device changes.
- **Per effect and device**, too: uploaded images, shared by every surface. An image is
  known by the address of its texels' `Arc` (a weak reference keeps that address from being
  reused while the upload is cached), how it reads them (channel order, or size and channels)
  and whether it's flipped; it's uploaded again when its stamp changes, and dropped once its
  texels are.
- **Per effect and device**, as well: the targets of passes that only the frame drawing them
  reads. Surfaces draw one after another, each done with these before the next starts, so all
  that draw at one size share them (on Metal, all in one window: only work on one command
  queue runs in order). They go with the last surface using them.
- **Per surface and device**: the other targets, which are the last pass's (for the screen and
  `Image::surface`) and those of passes that keep what they draw; on wgpu, uniform buffers
  (one per stage, a block per draw at the device's offset alignment, written only when a block
  changes, bound via dynamic offsets) and an LRU cache of bind groups over them (cleared on
  zero-draw passes); and the capacity-sized buffers replaced vertex or instance streams are
  written into: dynamic buffers written with discard on Direct3D 11, staged per-stream buffers
  on wgpu, and on Metal a pool whose buffers are reused once the command buffer that read them
  has completed.

## Feedback

<!-- diagram: a persistent pass's two targets alternating -->

A persistent pass read through `Input::previous` has two targets. Frame *n* writes target
*n* mod 2 and reads the other, which holds frame *n* − 1. Unless the pass clears, the previous
frame is copied into the target first, so it draws over what it drew last time. Targets
start clear, so the first frame reads zeros. A persistent pass that nothing reads so needs
only one target, and draws over what's there.

Feedback moves on once for each frame you paint, however often GPUI presents it. To keep it
moving, paint again: `window.request_animation_frame()` asks for the next frame.

## Bindings on each backend

| | Uniforms | Texture *i* | Sampler *i* | Vertex stream *s* |
|---|---|---|---|---|
| Direct3D 11 | b0 (vertex), b1 (fragment) | t(*i*) | s(*i*) | slot *s*, semantic `LOC` *n* |
| Metal | buffer 0 in each stage (inline bytes, up to 4 KiB) | texture *i* | sampler *i* | buffer *s* + 1 |
| wgpu | bindings 0 and 1 | binding 2 + 2*i* | binding 3 + 2*i* | buffer *s* |

## Limits

- Paint a surface at most once a frame: two paints of one surface draw into the same targets.
- `Image::surface` reads the other surface's output as its last drawn frame left it: paint
  that surface earlier in the frame (GPUI runs surface passes in draw order, which follows
  paint order where they overlap) to read this frame's. A surface can't read its own; a
  persistent pass does that.
- If GPUI drops the very frame in which a surface's output changes size (wgpu and Metal; see
  Frames already drawn), surfaces reading that output see nothing until it's painted again.
- Vertex textures are read at level 0; there's no mipmapping of targets.
- Uniform blocks are std140, as naga lays them out; naga doesn't support `matCx2` there.
