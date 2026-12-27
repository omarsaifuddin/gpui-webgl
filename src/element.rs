//! A styled GPUI element painting an effect each frame, forwarding its snapped physical
//! size, layout bounds, rounded corners, opacity and alpha mode.

use std::sync::Arc;

use crate::{Effect, FrameData, Surface};

type FrameBuilder = Box<dyn FnOnce(&CanvasContext<'_>, &mut gpui::Window, &mut gpui::App) -> FrameData>;

/// Layout bounds and physical target metrics passed to [`Surface::canvas`] when building a
/// frame.
pub struct CanvasContext<'a> {
    effect: &'a Arc<Effect>,
    /// The element's logical layout bounds in the window.
    pub bounds: gpui::Bounds<gpui::Pixels>,
    /// The surface's snapped target size in physical device pixels (`>= [1, 1]`).
    pub size: [u32; 2],
}

impl<'a> CanvasContext<'a> {
    /// The effect being painted.
    pub fn effect(&self) -> &'a Arc<Effect> {
        self.effect
    }

    /// Starts per-frame data for this effect.
    pub fn frame(&self) -> FrameData {
        self.effect.frame()
    }

    /// `self.size` as floats, ready for resolution and texel-step uniforms.
    pub fn size_f32(&self) -> [f32; 2] {
        [self.size[0] as f32, self.size[1] as f32]
    }
}

/// A GPUI element painting a [`Surface`], supporting GPUI layout and styling (such as
/// `.size_full()`, `.rounded(...)`, `.opacity(...)`) and [`Self::alpha_mode`].
pub struct EffectCanvas {
    surface: Surface,
    frame: Option<FrameBuilder>,
    alpha_mode: gpui::AlphaMode,
    style: gpui::StyleRefinement,
}

impl EffectCanvas {
    pub(crate) fn new(
        surface: Surface,
        frame: impl FnOnce(&CanvasContext<'_>, &mut gpui::Window, &mut gpui::App) -> FrameData + 'static,
    ) -> Self {
        Self {
            surface,
            frame: Some(Box::new(frame)),
            alpha_mode: gpui::AlphaMode::Straight,
            style: gpui::StyleRefinement::default(),
        }
    }

    /// Sets how the surface's colour and alpha channels composite over what lies beneath it.
    pub fn alpha_mode(mut self, alpha_mode: gpui::AlphaMode) -> Self {
        self.alpha_mode = alpha_mode;
        self
    }
}

impl gpui::Styled for EffectCanvas {
    fn style(&mut self) -> &mut gpui::StyleRefinement {
        &mut self.style
    }
}

impl gpui::Element for EffectCanvas {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<gpui::ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&gpui::GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        window: &mut gpui::Window,
        cx: &mut gpui::App,
    ) -> (gpui::LayoutId, Self::RequestLayoutState) {
        let mut style = gpui::Style::default();
        gpui::Refineable::refine(&mut style, &self.style);
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&gpui::GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        _bounds: gpui::Bounds<gpui::Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        _window: &mut gpui::Window,
        _cx: &mut gpui::App,
    ) -> Self::PrepaintState {
    }

    fn paint(
        &mut self,
        _id: Option<&gpui::GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        bounds: gpui::Bounds<gpui::Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        _prepaint: &mut Self::PrepaintState,
        window: &mut gpui::Window,
        cx: &mut gpui::App,
    ) {
        let Some(build_frame) = self.frame.take() else { return };
        let snapped = window.snapped_size(bounds);
        if snapped.width.0 <= 0 || snapped.height.0 <= 0 {
            return;
        }
        let size = [snapped.width.0 as u32, snapped.height.0 as u32];
        let ctx = CanvasContext { effect: self.surface.effect(), bounds, size };
        let data = build_frame(&ctx, window, cx);
        let alpha_mode = self.alpha_mode;
        let style = self.style.clone();
        let result = self.surface.snapshot(size, data).and_then(|snapshot| {
            let Some(context) = window.gpu_context() else {
                return Ok(());
            };
            let mut inner = gpui::surface(snapshot.source(&context)?).alpha_mode(alpha_mode);
            *gpui::Styled::style(&mut inner) = style;
            gpui::Element::paint(&mut inner, None, None, bounds, &mut (), &mut (), window, cx);
            Ok(())
        });
        self.surface.report_paint_result(result);
    }
}

/// An element painting `surface` with the frame `frame` gives each time it's painted (call
/// `window.request_animation_frame()` in it to animate). For access to layout bounds and
/// snapped physical pixel dimensions, use [`Surface::canvas`].
pub fn effect_canvas(
    surface: Surface,
    frame: impl FnOnce(&Arc<Effect>, &mut gpui::Window) -> FrameData + 'static,
) -> EffectCanvas {
    EffectCanvas::new(surface, move |ctx, window, _| frame(ctx.effect(), window))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    use gpui::{AlphaMode, IntoElement as _, ParentElement as _, Styled as _, TestAppContext, div, point, px, size};

    const SOLID: &str = "precision mediump float;
uniform vec4 u_colour;
void main() { gl_FragColor = u_colour; }";

    #[gpui::test]
    fn canvas_reports_snapped_physical_size_and_skips_empty_bounds(cx: &mut TestAppContext) {
        let effect = Effect::fragment(SOLID).unwrap();
        let surface = effect.surface();
        let observed = Arc::new(Mutex::new(None));
        let mut window = cx.add_empty_window();
        window.simulate_scale_factor_change(1.5);

        let recorded = observed.clone();
        let canvas_surface = surface.clone();
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), move |_, _| {
            let recorded = recorded.clone();
            div()
                .size_full()
                .child(
                    canvas_surface
                        .canvas(move |ctx, _, _| {
                            *recorded.lock().unwrap() = Some((ctx.bounds, ctx.size, ctx.size_f32()));
                            ctx.frame().values(&[("u_colour", &[1., 0., 0., 1.])])
                        })
                        .ml(px(11.))
                        .w(px(11.))
                        .h(px(20.))
                        .rounded(px(6.))
                        .opacity(0.5)
                        .alpha_mode(AlphaMode::Opaque),
                )
                .into_any_element()
        });

        // At 1.5x scale, GPUI grid-snaps 11px layout to 16 device pixels (10.6667 logical px)
        // and 20px height to 30 device pixels.
        let (bounds, physical, floats) = observed.lock().unwrap().expect("painted non-empty canvas");
        assert!((f32::from(bounds.origin.x) - 16. / 1.5).abs() < 1e-4 && (f32::from(bounds.size.width) - 16. / 1.5).abs() < 1e-4);
        assert_eq!(bounds.size.height, px(20.));
        assert_eq!(physical, [16, 30]);
        assert_eq!(floats, [16., 30.]);

        // Zero-width elements skip invoking the frame builder altogether.
        let calls = Arc::new(AtomicUsize::new(0));
        let ran = calls.clone();
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), move |_, _| {
            let ran = ran.clone();
            surface
                .canvas(move |ctx, _, _| {
                    ran.fetch_add(1, Ordering::SeqCst);
                    ctx.frame().values(&[("u_colour", &[1.; 4])])
                })
                .w(px(0.))
                .h(px(20.))
                .into_any_element()
        });
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn surface_deduplicates_consecutive_identical_paint_errors() {
        let effect = Effect::fragment(SOLID).unwrap();
        let surface = effect.surface();
        assert!(surface.last_error.lock().unwrap().is_none());

        surface.report_paint_result(Err(anyhow::anyhow!("missing uniform u_colour")));
        assert_eq!(surface.last_error.lock().unwrap().as_deref(), Some("missing uniform u_colour"));

        // Repeating the same error keeps the recorded message; succeeding clears it.
        surface.report_paint_result(Err(anyhow::anyhow!("missing uniform u_colour")));
        assert_eq!(surface.last_error.lock().unwrap().as_deref(), Some("missing uniform u_colour"));

        surface.report_paint_result(Ok(()));
        assert!(surface.last_error.lock().unwrap().is_none());
    }
}
