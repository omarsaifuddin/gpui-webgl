//! Shaders inside GPUI elements: WebGL 1 GLSL or WGSL, one pass or many, drawn on the
//! window's own device (Metal, Direct3D 11 or wgpu) and composited like an image.
//!
//! - [`Program`]: a vertex and fragment stage, translated (GLSL) and reflected by naga.
//! - [`Effect`]: named passes, their inputs (earlier passes, feedback, images), targets,
//!   blending and geometry.
//! - [`Surface`] and [`EffectCanvas`]: one canvas of an effect, painted with
//!   [`Surface::canvas`], [`effect_canvas`], or [`Surface::paint`].
//!
//! ```
//! let effect = gpui_webgl::Effect::fragment("
//! precision mediump float;
//! uniform float u_time;
//! varying vec2 v_uv;
//! void main() { gl_FragColor = vec4(v_uv, u_time, 1.0); }
//! ").unwrap();
//! let time = effect.slot("u_time").unwrap();
//! let surface = effect.surface();
//! let snapshot = surface.snapshot([64, 64], effect.frame().set(time, &[0.5])).unwrap();
//! ```
//!
//! The GLSL translation ([`translate_program`]): `#version 450`; precision qualifiers
//! dropped; `attribute`s and `varying`s given locations (varyings matched between the stages
//! by name and type); loose uniforms gathered into one block per stage, `Params`, at binding
//! 0 (vertex) or 1 (fragment), members keeping their names; each `sampler2D` split into a
//! texture at 2 + 2i and a sampler at 3 + 2i (the fragment shader's after the vertex
//! shader's), with `texture2D` rewritten to match (at level 0 in vertex shaders);
//! `gl_FragColor` an output at location 0. With `flip_y`, `main` becomes `cc_main`, called
//! from a new `main` that then flips `gl_Position.y`, for passes that keep WebGL's
//! bottom-row-first idea of textures. See `docs/how-it-works.md`.

use anyhow::{Context as _, Result, bail};

// The backends' tests draw the examples, which name this crate as an application does.
#[cfg(test)]
extern crate self as gpui_webgl;

/// A sampler the shader reads, and where its texture and sampler are bound.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampler {
    pub name: String,
    pub texture_binding: u32,
    pub sampler_binding: u32,
}

/// A translated shader: its Vulkan-style GLSL, the loose uniforms gathered into `Params`
/// (type, name) in order, its samplers, and its varyings (type, name) by location.
#[derive(Clone, Debug)]
pub struct Translated {
    pub glsl: String,
    pub uniforms: Vec<(String, String)>,
    pub samplers: Vec<Sampler>,
    pub varyings: Vec<(String, String)>,
    /// For each line of `glsl`, the line of the source it came from (0-based), if any.
    pub lines: Vec<Option<usize>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Fragment,
}

/// Translates one of the library's shaders. A fragment shader translated alone numbers
/// its varyings in declaration order; [`translate_program`] matches them to the vertex
/// shader's by name instead.
pub fn translate(src: &str, stage: Stage, flip_y: bool) -> Result<Translated> {
    translate_with(src, stage, flip_y, None, &[])
}

/// Translates a vertex and fragment shader together, giving each fragment varying the
/// location of the vertex varying with its name (and checking their types agree). Samplers
/// declared in both stages under the same name share one binding.
pub fn translate_program(vertex: &str, fragment: &str, flip_y: bool) -> Result<(Translated, Translated)> {
    let vs = translate_with(vertex, Stage::Vertex, flip_y, None, &[]).context("vertex shader")?;
    // Fragment-only textures follow the vertex shader's; shared names reuse the vertex binding.
    let fs = translate_with(fragment, Stage::Fragment, false, Some(&vs.varyings), &vs.samplers)
        .context("fragment shader")?;
    Ok((vs, fs))
}

const PRECISION: [&str; 3] = ["lowp", "mediump", "highp"];

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && chars.all(is_ident)
}

/// Joins tokens of a uniform's `name` or `name[size]` (allowing spaces around `[` and `]`),
/// returning `None` for anything else (such as comma lists or initialisers).
fn parse_uniform_name(tokens: &[&str]) -> Option<String> {
    if tokens.is_empty() {
        return None;
    }
    if tokens.len() > 1 && !tokens[0].contains('[') && !tokens[1].starts_with('[') {
        return None;
    }
    let joined = tokens.concat();
    if joined.contains([',', '=']) {
        return None;
    }
    match joined.split_once('[') {
        None => is_valid_ident(&joined).then_some(joined),
        Some((ident, rest)) => {
            let size = rest.strip_suffix(']')?;
            (is_valid_ident(ident) && !size.is_empty() && !size.contains(['[', ']'])).then_some(joined)
        }
    }
}

fn translate_with(
    src: &str,
    stage: Stage,
    flip_y: bool,
    link: Option<&[(String, String)]>,
    shared_samplers: &[Sampler],
) -> Result<Translated> {
    let mut uniforms = Vec::new();
    let mut samplers: Vec<Sampler> = Vec::new();
    let mut next_sampler = shared_samplers.len() as u32;
    let mut varyings = Vec::new();
    let mut body = Vec::new();
    let mut origin = Vec::new();
    let (mut ins, mut outs) = (0, 0);
    let mut block_at = None;
    let code = strip_comments(src);
    for (at, (line, code)) in src.lines().zip(code.lines()).enumerate() {
        let before = body.len();
        // Precision statements go, and whatever follows them on the line stays.
        let (mut line, mut code, mut stripped) = (line.to_string(), code.to_string(), false);
        while code
            .trim_start()
            .strip_prefix("precision")
            .is_some_and(|rest| rest.starts_with(char::is_whitespace))
        {
            let Some(semi) = code.find(';') else { break };
            let skip = code[..=semi].chars().count();
            line = line.chars().skip(skip).collect();
            code = code[semi + 1..].to_string();
            stripped = true;
        }
        if stripped && code.trim().is_empty() {
            continue;
        }
        let (line, code) = (line.as_str(), code.as_str());
        let words: Vec<&str> = code
            .trim()
            .trim_end_matches(';')
            .split_whitespace()
            .filter(|w| !PRECISION.contains(w))
            .collect();
        match words.as_slice() {
            ["precision", ..] | ["#version", "100"] => continue,
            ["attribute", ty, name] => {
                body.push(format!("layout(location = {ins}) in {ty} {name};"));
                ins += 1;
            }
            ["varying", ty, name] => {
                let (dir, at) = match (stage, link) {
                    (Stage::Vertex, _) => ("out", outs),
                    (Stage::Fragment, None) => ("in", ins),
                    (Stage::Fragment, Some(vs)) => {
                        let at = vs
                            .iter()
                            .position(|(_, n)| n == name)
                            .with_context(|| format!("varying {name} isn't written by the vertex shader"))?;
                        if vs[at].0 != *ty {
                            bail!("varying {name} is {ty} here but {} in the vertex shader", vs[at].0);
                        }
                        ("in", at)
                    }
                };
                body.push(format!("layout(location = {at}) {dir} {ty} {name};"));
                match stage {
                    Stage::Vertex => outs += 1,
                    Stage::Fragment => ins += 1,
                }
                varyings.push((ty.to_string(), name.to_string()));
            }
            ["uniform", "sampler2D", name] if is_valid_ident(name) => {
                if samplers.iter().any(|s| s.name == *name) {
                    bail!("line {}: sampler {name} is declared twice", at + 1);
                }
                let binding = match shared_samplers.iter().find(|s| s.name == *name) {
                    Some(existing) => existing.texture_binding,
                    None => {
                        let b = 2 + 2 * next_sampler;
                        next_sampler += 1;
                        b
                    }
                };
                body.push(format!(
                    "layout(set = 0, binding = {binding}) uniform texture2D {name};"
                ));
                body.push(format!(
                    "layout(set = 0, binding = {}) uniform sampler {name}_sampler;",
                    binding + 1
                ));
                samplers.push(Sampler {
                    name: (*name).to_string(),
                    texture_binding: binding,
                    sampler_binding: binding + 1,
                });
            }
            ["uniform", ty, rest @ ..] if *ty != "sampler2D" => {
                let Some(name) = parse_uniform_name(rest) else {
                    bail!("line {}: a uniform this can't translate: {line}", at + 1);
                };
                block_at.get_or_insert(body.len());
                uniforms.push(((*ty).to_string(), name));
            }
            [first, ..] if first.starts_with("uniform") => {
                bail!("line {}: a uniform this can't translate: {line}", at + 1)
            }
            _ => body.push(line.to_string()),
        }
        origin.resize(body.len().max(before), Some(at));
    }
    let mut glsl = String::from("#version 450\n");
    let mut lines = vec![None];
    if stage == Stage::Fragment {
        glsl.push_str("layout(location = 0) out vec4 cc_FragColor;\n");
        lines.push(None);
    }
    for (i, line) in body.iter().enumerate() {
        if block_at == Some(i) {
            let binding = if stage == Stage::Vertex { 0 } else { 1 };
            glsl.push_str(&format!(
                "layout(set = 0, binding = {binding}) uniform Params {{\n"
            ));
            for (ty, name) in &uniforms {
                glsl.push_str(&format!("    {ty} {name};\n"));
            }
            glsl.push_str("};\n");
            lines.extend(std::iter::repeat_n(None, uniforms.len() + 2));
        }
        glsl.push_str(line);
        glsl.push('\n');
        lines.push(origin.get(i).copied().flatten());
    }
    let mut glsl = rewrite(&glsl, &samplers, flip_y, stage)?;
    if flip_y {
        // A wrapper, so the flip runs after any `return` and wherever main is defined.
        glsl.push_str("void main() {\n\tcc_main();\n\tgl_Position.y = -gl_Position.y;\n}\n");
        lines.extend([None; 4]);
    }
    Ok(Translated {
        glsl,
        uniforms,
        samplers,
        varyings,
        lines,
    })
}

/// The source with its comments blanked out, newlines kept, so lines still line up.
fn strip_comments(src: &str) -> String {
    let code: Vec<char> = src.chars().collect();
    let map = comment_map(&code);
    code.iter()
        .zip(map)
        .map(|(&c, comment)| if comment && c != '\n' { ' ' } else { c })
        .collect()
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Token-aware rewriting outside comments: `texture2D(name, …` reads the split texture and
/// sampler, `gl_FragColor` the declared output, precision qualifiers go, and with `flip`,
/// `void main(` becomes `void cc_main(`.
fn rewrite(glsl: &str, samplers: &[Sampler], flip: bool, stage: Stage) -> Result<String> {
    let code: Vec<char> = glsl.chars().collect();
    let in_comment = comment_map(&code);
    let mut out = String::with_capacity(glsl.len());
    let mut i = 0;
    let mut last_word = String::new();
    // Parenthesis depth, and the depths of vertex texture calls that need a level added
    // before their closing parenthesis (vertex shaders have no derivatives to pick one).
    let mut depth = 0usize;
    let mut add_level: Vec<usize> = Vec::new();
    while i < code.len() {
        let c = code[i];
        if in_comment[i] || !(c.is_ascii_alphabetic() || c == '_') || (i > 0 && is_ident(code[i - 1])) {
            if !in_comment[i] {
                if c == '(' {
                    depth += 1;
                } else if c == ')' {
                    if add_level.last() == Some(&depth) {
                        add_level.pop();
                        out.push_str(", 0.0");
                    }
                    depth = depth.saturating_sub(1);
                }
            }
            out.push(c);
            if !in_comment[i] && !c.is_whitespace() {
                last_word.clear();
            }
            i += 1;
            continue;
        }
        let start = i;
        while i < code.len() && is_ident(code[i]) {
            i += 1;
        }
        let word: String = code[start..i].iter().collect();
        let next = (i..code.len()).find(|&j| !code[j].is_whitespace());
        match word.as_str() {
            "texture2D" | "texture2DLod" if next.is_some_and(|j| code[j] == '(') => {
                let mut j = next.unwrap() + 1;
                while j < code.len() && (code[j].is_whitespace() || in_comment[j]) {
                    j += 1;
                }
                let name_start = j;
                while j < code.len() && is_ident(code[j]) {
                    j += 1;
                }
                let name: String = code[name_start..j].iter().collect();
                while j < code.len() && (code[j].is_whitespace() || in_comment[j]) {
                    j += 1;
                }
                if j >= code.len() || code[j] != ',' || !samplers.iter().any(|s| s.name == name) {
                    bail!("a texture2D call this can't translate: texture2D({name} …");
                }
                let newlines = code[i..=j].iter().filter(|&&ch| ch == '\n').count();
                let lod = word == "texture2DLod";
                if lod || stage == Stage::Vertex {
                    out.push_str(&format!("textureLod(sampler2D({name}, {name}_sampler),"));
                    depth += 1;
                    if !lod {
                        add_level.push(depth);
                    }
                } else {
                    out.push_str(&format!("texture(sampler2D({name}, {name}_sampler),"));
                    depth += 1;
                }
                for _ in 0..newlines {
                    out.push('\n');
                }
                i = j + 1;
            }
            "gl_FragColor" => out.push_str("cc_FragColor"),
            w if PRECISION.contains(&w) => {}
            "main" if flip && last_word == "void" && next.is_some_and(|j| code[j] == '(') => {
                out.push_str("cc_main")
            }
            _ => out.push_str(&word),
        }
        last_word = word;
    }
    Ok(out)
}

/// Which chars of `code` lie in a comment.
fn comment_map(code: &[char]) -> Vec<bool> {
    let mut map = vec![false; code.len()];
    let mut i = 0;
    while i < code.len() {
        let end = match (code[i], code.get(i + 1)) {
            ('/', Some('/')) => (i..code.len()).find(|&j| code[j] == '\n').unwrap_or(code.len()),
            ('/', Some('*')) => (i + 2..code.len())
                .find(|&j| code[j] == '*' && code.get(j + 1) == Some(&'/'))
                .map_or(code.len(), |j| j + 2),
            _ => {
                i += 1;
                continue;
            }
        };
        map[i..end].fill(true);
        i = end;
    }
    map
}

/// Parses and validates a translated shader with naga.
pub fn module(t: &Translated, stage: Stage) -> Result<(naga::Module, naga::valid::ModuleInfo)> {
    let stage = match stage {
        Stage::Vertex => naga::ShaderStage::Vertex,
        Stage::Fragment => naga::ShaderStage::Fragment,
    };
    let module = naga::front::glsl::Frontend::default()
        .parse(&naga::front::glsl::Options::from(stage), &t.glsl)
        .map_err(|e| anyhow::anyhow!("naga couldn't read it: {}", e.emit_to_string(&t.glsl)))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| anyhow::anyhow!("naga couldn't validate it: {}", e.emit_to_string(&t.glsl)))?;
    Ok((module, info))
}

/// Where each of `Params`'s members lies in the uniform buffer, by name, and its size, as
/// naga lays the block out.
pub fn params_layout(module: &naga::Module) -> Option<(Vec<(String, u32)>, u32)> {
    let (_, var) = module
        .global_variables
        .iter()
        .find(|(_, v)| v.space == naga::AddressSpace::Uniform)?;
    match &module.types[var.ty].inner {
        naga::TypeInner::Struct { members, span } => Some((
            members
                .iter()
                .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
                .collect(),
            *span,
        )),
        _ => None,
    }
}

pub mod backend;
mod effect;
mod program;
pub use effect::*;
pub use program::*;

#[cfg(test)]
mod tests {
    use super::*;

    const VS: &str = "attribute vec2 position;
varying highp vec2 v_uv;
varying float v_shade;
void main() {
    v_uv = position;
    v_shade = 1.0;
    gl_Position = vec4(position, 0.0, 1.0);
}

void helper() {
}
";

    fn valid(t: &Translated, stage: Stage) {
        module(t, stage).unwrap_or_else(|e| panic!("{e:#}
{}", t.glsl));
    }

    #[test]
    fn flip_runs_after_main_even_with_a_helper_after_it() {
        let t = translate(VS, Stage::Vertex, true).unwrap();
        valid(&t, Stage::Vertex);
        let helper = &t.glsl[t.glsl.find("void helper").unwrap()..];
        let wrapper = helper.find("void main()").expect("wrapper after the helper");
        assert!(!helper[..wrapper].contains("gl_Position.y"), "flip landed in helper:
{}", t.glsl);
        assert!(t.glsl.contains("void cc_main()"));
    }

    #[test]
    fn texture_calls_tolerate_whitespace_and_comments() {
        let fs = "precision mediump float;
uniform sampler2D image; // the picture
varying vec2 v_uv;
void main() {
    /* texture2D(nothing, here) */
    vec4 a = texture2D( image , v_uv);
    vec4 b = texture2D(image,v_uv); // texture2D(also, nothing)
    gl_FragColor = a + b;
}";
        let t = translate(fs, Stage::Fragment, false).unwrap();
        valid(&t, Stage::Fragment);
        assert_eq!(t.glsl.matches("texture(sampler2D(image, image_sampler),").count(), 2, "{}", t.glsl);
        // Comments are left alone.
        assert!(t.glsl.contains("/* texture2D(nothing, here) */"));
    }

    #[test]
    fn texture_of_an_undeclared_sampler_is_an_error() {
        let fs = "void main() { gl_FragColor = texture2D( other, vec2(0.0)); }";
        assert!(translate(fs, Stage::Fragment, false).is_err());
    }

    #[test]
    fn precision_qualifiers_in_declarations_and_bodies() {
        let fs = "precision highp float;
uniform mediump vec2 u_size;
varying lowp vec2 v_uv;
void main() {
    highp float x = v_uv.x * u_size.x;
    gl_FragColor = vec4(x);
}";
        let t = translate(fs, Stage::Fragment, false).unwrap();
        valid(&t, Stage::Fragment);
        assert_eq!(t.uniforms, [("vec2".to_string(), "u_size".to_string())]);
    }

    #[test]
    fn program_links_varyings_by_name() {
        // Declared in the other order, and only one of the two read.
        let fs = "varying float v_shade;
void main() { gl_FragColor = vec4(v_shade); }";
        let (vs, f) = translate_program(VS, fs, false).unwrap();
        valid(&vs, Stage::Vertex);
        valid(&f, Stage::Fragment);
        assert!(vs.glsl.contains("layout(location = 1) out float v_shade;"));
        assert!(f.glsl.contains("layout(location = 1) in float v_shade;"), "{}", f.glsl);
    }

    #[test]
    fn program_rejects_mismatched_varyings() {
        let missing = "varying vec2 v_other;
void main() { gl_FragColor = vec4(v_other, 0.0, 1.0); }";
        assert!(translate_program(VS, missing, false).is_err());
        let wrong_type = "varying vec3 v_uv;
void main() { gl_FragColor = vec4(v_uv, 1.0); }";
        assert!(translate_program(VS, wrong_type, false).is_err());
    }

    #[test]
    fn identifiers_starting_with_precision_are_preserved() {
        let fs = "precision mediump float;
void main() {
    float precision_scale = 0.25;
    precision_scale = 0.75;
    gl_FragColor = vec4(precision_scale);
}";
        let t = translate(fs, Stage::Fragment, false).unwrap();
        valid(&t, Stage::Fragment);
        assert!(t.glsl.contains("precision_scale = 0.75;"), "{}", t.glsl);
    }

    #[test]
    fn shared_samplers_between_stages_and_spaced_uniform_arrays() {
        let vs = "attribute vec2 position;
uniform sampler2D u_shared;
uniform vec2 u_offsets [ 2 ];
void main() {
    float h = texture2D(u_shared, position).r;
    gl_Position = vec4(position + u_offsets[0] + h, 0.0, 1.0);
}";
        let fs = "precision mediump float;
uniform sampler2D u_shared;
uniform sampler2D u_only_fs;
void main() {
    gl_FragColor = texture2D(u_shared, vec2(0.5)) + texture2D(u_only_fs, vec2(0.5));
}";
        let p = Program::glsl(vs, fs).unwrap();
        assert_eq!(p.samplers(), ["u_shared", "u_only_fs"]);
        assert_eq!(p.vertex.samplers, [(0, "u_shared".to_string())]);
        assert_eq!(p.fragment.samplers, [(0, "u_shared".to_string()), (1, "u_only_fs".to_string())]);
        assert_eq!(p.vertex.uniforms[0].count, Some(2));
    }

    #[test]
    fn multiline_texture2d_keeps_error_line_numbers_aligned() {
        let fs = "precision mediump float;
uniform sampler2D u_tex;
void main() {
    vec4 c = texture2D(
        u_tex,
        vec2(0.5)
    );
    gl_FragColor = c + missing_variable;
}";
        let err = format!("{:#}", Program::fragment(fs).unwrap_err());
        assert!(err.contains("line 8"), "wrong line reported: {err}");
    }
}

mod element;
mod shader;
pub use element::*;
pub use shader::*;
