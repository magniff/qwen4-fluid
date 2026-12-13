//! Interactive GPU-accelerated fluid simulation.
//!
//! A Stam-style "stable fluids" solver (advection + pressure projection +
//! vorticity confinement) running entirely in wgpu compute shaders, with a
//! winit window for interaction:
//!
//!   left-drag    stir the fluid (injects dye + velocity)
//!   Space         pause / resume the simulation
//!   R             reset (clear fields + random burst)
//!   V             toggle vorticity confinement
//!   1 .. 4        display mode: dye / velocity / curl / pressure
//!   [ / ]         simulation resolution down / up
//!   Esc           quit

mod fluid;

use bytemuck::Zeroable;
use fluid::{FluidSim, Params, Splat, MAX_SPLATS};
use std::collections::HashSet;
use std::time::{Duration, Instant};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, KeyEvent, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowAttributes, WindowId},
};

// ---- Tunables -----------------------------------------------------------

/// Mouse speed (cells/frame) -> injected velocity scale.
const FORCE_GAIN: f32 = 40.0;
/// Dye added per splat (pre-dissipation accumulation is tone-mapped on display).
const DYE_INTENSITY: f32 = 0.30;
/// Per-frame dye retention factor.
const DYE_DISSIPATION: f32 = 0.996;
/// Per-frame velocity retention factor.
const VEL_DISSIPATION: f32 = 0.999;
/// Vorticity confinement strength (V toggles between this and 0).
const VORTICITY_EPS: f32 = 10.0;
/// Initial simulation grid height in cells; width follows the window aspect.
const SIM_HEIGHT: u32 = 384;
/// Hard cap on injected velocity magnitude (cells/second).
const MAX_INJECT_SPEED: f32 = 2048.0;

const MODE_NAMES: [&str; 4] = ["dye", "velocity", "curl", "pressure"];

// ---- App ----------------------------------------------------------------

struct App {
    // winit / wgpu
    window: Option<&'static Window>,
    instance: Option<wgpu::Instance>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    surface_format: Option<wgpu::TextureFormat>,
    present_mode: Option<wgpu::PresentMode>,
    sim: Option<FluidSim>,

    // Simulation control
    paused: bool,
    vorticity_on: bool,
    display_mode: usize,
    sim_height: u32,

    // Input
    dragging: bool,
    last_cursor: Option<[f32; 2]>,
    pending_delta: [f32; 2],
    pressed_keys: HashSet<Key>,

    // Splat staging (filled by input events, consumed once per frame)
    splats: Vec<Splat>,

    // Timing / stats
    rng_state: u64,
    start: Instant,
    last_frame: Instant,
    fps_last: Instant,
    frames: u32,
    fps: f64,
    occluded_streak: u32,
    throttled: bool,
}

impl Default for App {
    fn default() -> Self {
        Self {
            window: None,
            instance: None,
            surface: None,
            device: None,
            queue: None,
            surface_format: None,
            present_mode: None,
            sim: None,
            paused: false,
            vorticity_on: true,
            display_mode: 0,
            sim_height: SIM_HEIGHT,
            dragging: false,
            last_cursor: None,
            pending_delta: [0.0; 2],
            pressed_keys: HashSet::new(),
            splats: Vec::new(),
            rng_state: 0x2545_F491_4F6C_DD1D,
            start: Instant::now(),
            last_frame: Instant::now(),
            fps_last: Instant::now(),
            frames: 0,
            fps: 0.0,
            occluded_streak: 0,
            throttled: false,
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App::default();
    event_loop.run_app(&mut app)?;
    Ok(())
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = event_loop
            .create_window(
                WindowAttributes::default()
                    .with_title("GPU Fluid Simulation")
                    .with_inner_size(LogicalSize::new(1280.0, 720.0))
                    .with_resizable(true),
            )
            .expect("failed to create window");
        self.init(window);
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event: key_event, .. } => self.on_key(event_loop, &key_event),
            WindowEvent::MouseInput {
                state, button, ..
            } => {
                if button == MouseButton::Left {
                    self.dragging = state == ElementState::Pressed;
                    if self.dragging {
                        // First move after a press establishes the baseline so
                        // the click itself doesn't inject a huge impulse.
                        self.last_cursor = None;
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => self.on_cursor(position),
            WindowEvent::Resized(size) => self.on_resize(size),
            WindowEvent::RedrawRequested => self.render_frame(event_loop),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // Continuous render loop: schedule the next frame while we're awake.
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

impl App {
    // -- Setup ----------------------------------------------------------------

    fn init(&mut self, window: Window) {
        // wgpu's `Surface<'static>` requires a target that lives for `'static`,
        // and winit closes the window when its `Window` handle is dropped.
        // Leak a reference instead: the window is meant to live for the whole
        // process anyway.
        let window: &'static Window = Box::leak(Box::new(window));

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
        if adapters.is_empty() {
            eprintln!("no GPU adapters found — is a Vulkan driver installed?");
            std::process::exit(1);
        }
        let adapter = adapters
            .iter()
            .find(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
            .cloned()
            .or_else(|| adapters.into_iter().next())
            .expect("no adapter");

        println!(
            "GPU: {} ({:?})",
            adapter.get_info().name,
            adapter.get_info().device_type
        );

        // The simulation binds 8 storage textures in a single compute stage,
        // above the WebGPU-guaranteed minimum of 4. Use the adapter's real
        // limits (and make sure that one is at least 8).
        let mut limits = adapter.limits();
        limits.max_storage_textures_per_shader_stage =
            limits.max_storage_textures_per_shader_stage.max(8);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .expect("failed to request device");

        let surface = instance
            .create_surface(window)
            .expect("failed to create surface");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .first()
            .copied()
            .unwrap_or(wgpu::TextureFormat::Bgra8Unorm);
        // Prefer vsynced presentation; it keeps the event loop efficient.
        let present_mode = caps
            .present_modes
            .iter()
            .copied()
            .find(|m| matches!(m, wgpu::PresentMode::Fifo))
            .unwrap_or_else(|| {
                caps.present_modes
                    .first()
                    .copied()
                    .unwrap_or(wgpu::PresentMode::Fifo)
            });

        let size = window.inner_size();
        surface.configure(&device, &self.surface_config(size.width, size.height));

        println!(
            "controls: drag = stir | Space = pause | R = reset | V = vorticity | 1-4 = view | [ ] = resolution | Esc = quit"
        );

        self.sim = Some(FluidSim::new(&device, &queue, self.sim_grid_size(size), format));
        self.instance = Some(instance);
        self.surface_format = Some(format);
        self.present_mode = Some(present_mode);
        self.device = Some(device);
        self.queue = Some(queue);
        self.surface = Some(surface);
        self.window = Some(window);
        self.start = Instant::now();
        self.last_frame = self.start;
        self.fps_last = self.start;
        self.random_burst();
    }

    fn surface_config(&self, width: u32, height: u32) -> wgpu::SurfaceConfiguration {
        wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: self
                .surface_format
                .unwrap_or(wgpu::TextureFormat::Bgra8Unorm),
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: width.max(1),
            height: height.max(1),
            present_mode: self
                .present_mode
                .unwrap_or(wgpu::PresentMode::Fifo),
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
        }
    }

    fn sim_grid_size(&self, size: winit::dpi::PhysicalSize<u32>) -> [u32; 2] {
        if size.width == 0 || size.height == 0 {
            return [SIM_HEIGHT, SIM_HEIGHT];
        }
        let w = ((self.sim_height as f64 * size.width as f64 / size.height as f64).round() as u32)
            .clamp(64, 4096);
        [w, self.sim_height]
    }

    // -- Input ------------------------------------------------------------------

    fn on_key(&mut self, event_loop: &ActiveEventLoop, key_event: &KeyEvent) {
        if key_event.state != ElementState::Pressed {
            self.pressed_keys.remove(&key_event.logical_key);
            return;
        }
        // Ignore OS key auto-repeat for toggles.
        if !self.pressed_keys.insert(key_event.logical_key.clone()) {
            return;
        }
        match &key_event.logical_key {
            Key::Named(NamedKey::Space) => self.paused = !self.paused,
            Key::Named(NamedKey::Escape) => event_loop.exit(),
            Key::Character(c) => {
                let s: &str = c;
                match s {
                    "r" | "R" => self.reset(),
                    "v" | "V" => self.vorticity_on = !self.vorticity_on,
                    "1" => self.display_mode = 0,
                    "2" => self.display_mode = 1,
                    "3" => self.display_mode = 2,
                    "4" => self.display_mode = 3,
                    "[" => self.scale_sim_height(0.5),
                    "]" => self.scale_sim_height(2.0),
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn on_cursor(&mut self, position: winit::dpi::PhysicalPosition<f64>) {
        let Some(window) = &self.window else { return };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        if !self.dragging {
            self.last_cursor = None;
            return;
        }
        let [sim_w, sim_h] = self.sim.as_ref().map(|s| s.sim_size()).unwrap_or([1, 1]);
        let cell = [
            position.x as f32 / size.width as f32 * sim_w as f32,
            position.y as f32 / size.height as f32 * sim_h as f32,
        ];
        if let Some(last) = self.last_cursor {
            self.pending_delta[0] += cell[0] - last[0];
            self.pending_delta[1] += cell[1] - last[1];
        }
        self.last_cursor = Some(cell);
    }

    fn on_resize(&mut self, size: winit::dpi::PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        if let (Some(surface), Some(device)) = (&self.surface, &self.device) {
            surface.configure(device, &self.surface_config(size.width, size.height));
        }
        self.apply_sim_resolution();
    }

    fn scale_sim_height(&mut self, factor: f32) {
        self.sim_height =
            ((self.sim_height as f32 * factor) as u32).clamp(64, 2048);
        self.apply_sim_resolution();
    }

    fn apply_sim_resolution(&mut self) {
        let Some(window) = &self.window else { return };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let grid = self.sim_grid_size(size);
        if let Some(sim) = &mut self.sim {
            sim.resize(grid);
        }
    }

    fn reset(&mut self) {
        if let Some(sim) = &mut self.sim {
            sim.request_clear();
        }
        self.random_burst();
    }

    // -- Splats -------------------------------------------------------------------

    fn next_f32(&mut self) -> f32 {
        // xorshift64
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 11) as f32) / ((1u64 << 53) as f32)
    }

    fn push_splat(&mut self, s: Splat) {
        if self.splats.len() < MAX_SPLATS {
            self.splats.push(s);
        }
    }

    /// Turn the accumulated mouse movement into splats along the stroke.
    fn flush_pending_splats(&mut self, sim_h: u32, time: f32) {
        let delta = self.pending_delta;
        self.pending_delta = [0.0; 2];
        self.splats.clear();
        if sim_h == 0 {
            return;
        }
        let len = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
        if len < 1e-4 {
            return;
        }
        let end = self.last_cursor.unwrap_or([0.0; 2]);
        let start = [end[0] - delta[0], end[1] - delta[1]];
        let radius = splat_radius(sim_h);
        let spacing = (radius * 0.5).max(1.0);
        let n = ((len / spacing).ceil() as usize).clamp(1, MAX_SPLATS);
        let gain = FORCE_GAIN / n as f32;
        let hue0 = time * 0.05;
        for i in 0..n {
            let t = if n == 1 { 1.0 } else { i as f32 / (n - 1) as f32 };
            let pos = [start[0] + delta[0] * t, start[1] + delta[1] * t];
            let hue = (hue0 + i as f32 * 0.02).fract();
            let [r, g, b] = hsv_to_rgb(hue, 1.0, 1.0);
            let mut vel = [delta[0] * gain, delta[1] * gain];
            let vlen = (vel[0] * vel[0] + vel[1] * vel[1]).sqrt();
            if vlen > MAX_INJECT_SPEED {
                let scale = MAX_INJECT_SPEED / vlen;
                vel = [vel[0] * scale, vel[1] * scale];
            }
            self.push_splat(Splat::new(pos, vel, radius, [r, g, b, DYE_INTENSITY]));
        }
    }

    /// A burst of random splats so the sim is alive immediately.
    fn random_burst(&mut self) {
        let Some(sim) = &self.sim else { return };
        let [w, h] = sim.sim_size();
        if h == 0 || w == 0 {
            return;
        }
        let radius = splat_radius(h);
        for _ in 0..MAX_SPLATS {
            let pos = [self.next_f32() * w as f32, self.next_f32() * h as f32];
            let angle = self.next_f32() * std::f32::consts::TAU;
            let speed = h as f32 * (0.15 + 0.35 * self.next_f32());
            let vel = [angle.cos() * speed, angle.sin() * speed];
            let hue = self.next_f32();
            let [r, g, b] = hsv_to_rgb(hue, 1.0, 1.0);
            let rad = radius * (0.7 + 0.8 * self.next_f32());
            self.push_splat(Splat::new(pos, vel, rad, [r, g, b, DYE_INTENSITY]));
        }
    }

    // -- Frame ----------------------------------------------------------------------

    fn render_frame(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            return;
        }

        // Timing.
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(1e-4, 0.05);
        self.last_frame = now;
        let time = now.duration_since(self.start).as_secs_f32();

        let [sim_w, sim_h] = self
            .sim
            .as_ref()
            .map(|s| s.sim_size())
            .unwrap_or([1, 1]);

        // Input -> splats -> params.
        self.flush_pending_splats(sim_h, time);
        let mut params = Params::zeroed();
        params.time = time;
        params.dt = dt;
        params.sim_size = [sim_w as f32, sim_h as f32];
        params.texel_size = [1.0 / sim_w.max(1) as f32, 1.0 / sim_h.max(1) as f32];
        params.display_mode = self.display_mode as f32;
        params.vorticity_eps = if self.vorticity_on { VORTICITY_EPS } else { 0.0 };
        params.dye_dissipation = DYE_DISSIPATION;
        params.vel_dissipation = VEL_DISSIPATION;
        params.splat_count = self.splats.len() as u32;
        for (i, s) in self.splats.iter().enumerate() {
            params.splats[i] = *s;
        }
        self.splats.clear();

        // Acquire the next surface frame, simulate, render, present.
        let acquired = self.surface.as_ref().map(|s| s.get_current_texture());
        match acquired {
            Some(wgpu::CurrentSurfaceTexture::Success(st))
            | Some(wgpu::CurrentSurfaceTexture::Suboptimal(st)) => {
                self.occluded_streak = 0;
                if self.throttled {
                    event_loop.set_control_flow(ControlFlow::Wait);
                    self.throttled = false;
                }
                let view = st.texture.create_view(&wgpu::TextureViewDescriptor::default());
                if let Some(sim) = self.sim.as_mut() {
                    sim.step(params, !self.paused, Some(&view));
                }
                if let Some(queue) = &self.queue {
                    queue.present(st);
                }
            }
            Some(wgpu::CurrentSurfaceTexture::Timeout)
            | Some(wgpu::CurrentSurfaceTexture::Occluded) => {
                self.occluded_streak += 1;
                if self.occluded_streak >= 30 && !self.throttled {
                    event_loop.set_control_flow(ControlFlow::WaitUntil(
                        Instant::now() + Duration::from_millis(100),
                    ));
                    self.throttled = true;
                }
            }
            Some(wgpu::CurrentSurfaceTexture::Outdated) => {
                let size = self.window.map(|w| w.inner_size());
                if let Some(size) = size
                    && size.width > 0
                    && size.height > 0
                    && let (Some(surface), Some(device)) = (&self.surface, &self.device)
                {
                    surface.configure(device, &self.surface_config(size.width, size.height));
                }
            }
            Some(wgpu::CurrentSurfaceTexture::Lost) => {
                eprintln!("surface lost");
                event_loop.exit();
            }
            Some(wgpu::CurrentSurfaceTexture::Validation) => {
                eprintln!("surface validation error");
            }
            None => {}
        }

        // FPS + title.
        self.frames += 1;
        let elapsed = now.duration_since(self.fps_last);
        if elapsed >= Duration::from_millis(500) {
            self.fps = self.frames as f64 / elapsed.as_secs_f64();
            self.frames = 0;
            self.fps_last = now;
            let title = format!(
                "GPU Fluid — {:.0} fps — {}×{} — {}{}",
                self.fps,
                sim_w,
                sim_h,
                MODE_NAMES[self.display_mode],
                if self.paused { " — paused" } else { "" },
            );
            if let Some(window) = &self.window {
                window.set_title(&title);
            }
        }
    }
}

// ---- Helpers --------------------------------------------------------------------

fn splat_radius(sim_h: u32) -> f32 {
    (sim_h as f32 * 0.03).max(3.0)
}

/// HSV -> RGB (same hue-rotation trick as the WGSL version).
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let k = [1.0, 2.0 / 3.0, 1.0 / 3.0];
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let p = (((h + k[i]).fract() * 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0);
        out[i] = v * ((1.0 - s) + s * p);
    }
    out
}