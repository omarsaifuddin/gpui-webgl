//! A WebGL shader reading an application-owned Direct3D 11 texture: the application clears a
//! render-target texture on the window's own device every frame, the shader samples it through
//! `Image::d3d11` with no upload, and GPUI paints the result as a surface.
//!
//! `cargo run --example application_texture` (Windows)

#[cfg(not(target_os = "windows"))]
fn main() {
    eprintln!("application_texture shows an application D3D11 texture sampled by a shader; it runs on Windows only");
}

#[cfg(target_os = "windows")]
fn main() {
    example::main();
}

#[cfg(target_os = "windows")]
mod example {
    use std::{cell::RefCell, rc::Rc, time::Instant};

    use gpui::{
        App, AppContext as _, Context, IntoElement, Render, Styled as _, Window, WindowOptions,
        div, prelude::*,
    };
    use gpui_webgl::{Effect, Image, Input, Pass, Program, Surface, effect_canvas};
    use windows::core::Interface as _;
    use windows::Win32::Graphics::Direct3D11::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    const SHADER: &str = "precision mediump float;
uniform sampler2D u_src;
uniform float u_time;
varying vec2 v_uv;
void main() {
    vec2 uv = v_uv + vec2(0.04 * sin(u_time + v_uv.y * 9.0), 0.0);
    vec3 src = texture2D(u_src, uv).rgb;
    float bands = 0.75 + 0.25 * sin((v_uv.x + v_uv.y) * 40.0 + u_time * 2.0);
    gl_FragColor = vec4(src * bands, 1.0);
}";

    /// The application's texture on the current window device.
    struct State {
        device: usize,
        rtv: ID3D11RenderTargetView,
        image: gpui::SurfaceTexture,
    }

    impl State {
        fn new(device: &ID3D11Device) -> Option<Self> {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 256,
                Height: 256,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
                ..Default::default()
            };
            // SAFETY: objects are created on `device`; the views keep the texture alive.
            unsafe {
                let mut texture = None;
                device.CreateTexture2D(&desc, None, Some(&mut texture)).ok()?;
                let texture = texture?;
                let mut rtv = None;
                device.CreateRenderTargetView(&texture, None, Some(&mut rtv)).ok()?;
                let mut srv = None;
                device.CreateShaderResourceView(&texture, None, Some(&mut srv)).ok()?;
                let image = gpui::SurfaceTexture::new(srv?).ok()?;
                Some(Self { device: device.as_raw() as usize, rtv: rtv?, image })
            }
        }
    }

    /// Clears the application texture on the window's device and returns it as a shader image.
    fn application_texture(
        state: &Rc<RefCell<Option<State>>>,
        window: &mut Window,
        time: f32,
    ) -> Option<Image> {
        let gpui::GpuContext::D3D11 { device, context } = window.gpu_context()? else {
            return None;
        };
        let mut state = state.borrow_mut();
        if state.as_ref().is_none_or(|s| s.device != device.as_raw() as usize) {
            *state = State::new(&device);
        }
        let state = state.as_mut()?;
        let colour = [
            0.5 + 0.5 * time.sin(),
            0.5 + 0.5 * (time * 1.3).cos(),
            0.5 + 0.5 * (time * 0.7).sin(),
            1.0,
        ];
        // SAFETY: the view belongs to the window's device and its immediate context is current
        // on this thread; GPUI draws afterwards with the same context.
        unsafe { context.ClearRenderTargetView(&state.rtv, &colour) };
        Image::d3d11(state.image.clone()).ok()
    }

    struct ApplicationTexture {
        surface: Surface,
        start: Instant,
        state: Rc<RefCell<Option<State>>>,
    }

    impl Render for ApplicationTexture {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let start = self.start;
            let state = self.state.clone();
            div().size_full().child(
                effect_canvas(self.surface.clone(), move |effect, window| {
                    window.request_animation_frame();
                    let time = start.elapsed().as_secs_f32();
                    let frame = effect.frame().values(&[("u_time", &[time])]);
                    match application_texture(&state, window, time) {
                        Some(image) => frame.image("app_texture", image),
                        None => frame,
                    }
                })
                .size_full(),
            )
        }
    }

    pub fn main() {
        gpui_platform::application().run(|cx: &mut App| {
            let effect = Effect::new()
                .pass(
                    "show",
                    Pass::new(Program::fragment(SHADER).expect("the shader compiles"))
                        .input("u_src", Input::image("app_texture")),
                )
                .build()
                .expect("the effect builds");
            effect.prewarm();
            cx.open_window(WindowOptions::default(), move |_, cx| {
                cx.new(|_| ApplicationTexture {
                    surface: effect.surface(),
                    start: Instant::now(),
                    state: Rc::new(RefCell::new(None)),
                })
            })
            .detach_and_log_err(cx);
            cx.activate(true);
        });
    }
}
