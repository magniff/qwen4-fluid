//! GPU fluid simulation: a Stam-style "stable fluids" solver running entirely
//! in wgpu compute shaders.
//!
//! Per frame the solver runs, in order:
//!   1. splat             — inject mouse velocity + dye
//!   2. advect_velocity   — semi-Lagrangian advection of velocity
//!   3. curl              — vorticity of the velocity field (optional)
//!   4. vorticity         — vorticity confinement force (optional)
//!   5. divergence        — div(v)
//!   6. jacobi x N       — pressure Poisson solve
//!   7. gradient_subtract — project: v -= grad(p)
//!   8. advect_dye        — semi-Lagrangian advection of dye
//!
//! Velocity / dye / pressure ping-pong between two textures each. The schedule
//! is fully deterministic (every field is back in slot 0 at the end of a
//! frame), so all bind groups are created once and reused every frame.

use bytemuck::{Pod, Zeroable};

pub const MAX_SPLATS: usize = 16;
pub const JACOBI_ITERATIONS: u32 = 40;
const WORKGROUP: u32 = 8;

const SIM_SRC: &str = concat!(
    include_str!("shaders/common.wgsl"),
    include_str!("shaders/sim.wgsl"),
);
// The reset pass needs its own module: it stores to every slot, including the
// velocity/dye inputs that sim.wgsl declares read-only.
const CLEAR_SRC: &str = concat!(
    include_str!("shaders/common.wgsl"),
    include_str!("shaders/clear.wgsl"),
);
const DISPLAY_SRC: &str = concat!(
    include_str!("shaders/common.wgsl"),
    include_str!("shaders/display.wgsl"),
);

/// One gaussian injection of velocity + dye. Mirrors `struct Splat` in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Splat {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub radius: f32,
    _pad0: f32,
    _pad1: [f32; 2],
    pub color: [f32; 4],
}

impl Splat {
    pub fn new(pos: [f32; 2], vel: [f32; 2], radius: f32, color: [f32; 4]) -> Self {
        Self {
            pos,
            vel,
            radius,
            _pad0: 0.0,
            _pad1: [0.0; 2],
            color,
        }
    }
}

const _: () = assert!(std::mem::size_of::<Splat>() == 48);
const _: () = assert!(std::mem::offset_of!(Splat, color) == 32);

/// Per-frame simulation parameters. Mirrors `struct Params` in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub time: f32,
    pub dt: f32,
    pub sim_size: [f32; 2],
    pub texel_size: [f32; 2],
    pub display_mode: f32,
    pub vorticity_eps: f32,
    pub splat_count: u32,
    pub dye_dissipation: f32,
    pub vel_dissipation: f32,
    _pad0: f32,
    pub splats: [Splat; MAX_SPLATS],
}

const _: () = assert!(std::mem::size_of::<Params>() == 816);
const _: () = assert!(std::mem::offset_of!(Params, splats) == 48);

// Plain fn (not a closure) so the bind-group-entry lifetime follows each
// texture view at every call site.
fn tex_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

/// Unused layout slots still need a format-compatible resource; reuse whatever
/// is at hand.
fn dummy_r(view: &wgpu::TextureView, bindings: std::ops::RangeInclusive<u32>) -> Vec<wgpu::BindGroupEntry<'_>> {
    bindings.map(|b| tex_entry(b, view)).collect()
}

/// The simulation's field textures. Recreated on resize. The texture handles
/// are kept alongside the views so the GPU allocations outlive every view
/// that references them (dropping a `Texture` may invalidate its views).
#[allow(dead_code)]
struct Fields {
    velocity: [wgpu::Texture; 2],
    dye: [wgpu::Texture; 2],
    pressure: [wgpu::Texture; 2],
    divergence: wgpu::Texture,
    curl: wgpu::Texture,
    vel_views: [wgpu::TextureView; 2],
    dye_views: [wgpu::TextureView; 2],
    pressure_views: [wgpu::TextureView; 2],
    divergence_view: wgpu::TextureView,
    curl_view: wgpu::TextureView,
}

fn make_field(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_fields(device: &wgpu::Device, sim_size: [u32; 2]) -> Fields {
    let [w, h] = sim_size;
    let (a, av) = make_field(device, w, h, wgpu::TextureFormat::Rg32Float, "velocity a");
    let (b, bv) = make_field(device, w, h, wgpu::TextureFormat::Rg32Float, "velocity b");
    let (a2, av2) = make_field(device, w, h, wgpu::TextureFormat::Rgba32Float, "dye a");
    let (b2, bv2) = make_field(device, w, h, wgpu::TextureFormat::Rgba32Float, "dye b");
    let (p0, p0v) = make_field(device, w, h, wgpu::TextureFormat::R32Float, "pressure a");
    let (p1, p1v) = make_field(device, w, h, wgpu::TextureFormat::R32Float, "pressure b");
    let (div, div_view) = make_field(device, w, h, wgpu::TextureFormat::R32Float, "divergence");
    let (curl, curl_view) = make_field(device, w, h, wgpu::TextureFormat::R32Float, "curl");
    Fields {
        velocity: [a, b],
        dye: [a2, b2],
        pressure: [p0, p1],
        divergence: div,
        curl,
        vel_views: [av, bv],
        dye_views: [av2, bv2],
        pressure_views: [p0v, p1v],
        divergence_view: div_view,
        curl_view,
    }
}

/// All bind groups for one frame's passes. Recreated on resize (they capture
/// texture views).
struct BindGroups {
    splat: wgpu::BindGroup,
    advect_velocity: wgpu::BindGroup,
    curl: wgpu::BindGroup,
    vorticity: wgpu::BindGroup,
    divergence: wgpu::BindGroup,
    jacobi: [wgpu::BindGroup; 2],
    gradient_subtract: wgpu::BindGroup,
    advect_dye: wgpu::BindGroup,
    clear: wgpu::BindGroup,
    display: [wgpu::BindGroup; 4],
}

fn create_bind_groups(
    device: &wgpu::Device,
    compute_layout: &wgpu::BindGroupLayout,
    clear_layout: &wgpu::BindGroupLayout,
    display_layout: &wgpu::BindGroupLayout,
    params_buffer: &wgpu::Buffer,
    fields: &Fields,
) -> BindGroups {
    let buf_entry = |binding: u32| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: params_buffer,
            offset: 0,
            size: None,
        }),
    };
    let make = |entries: &[wgpu::BindGroupEntry]| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: compute_layout,
            entries,
        })
    };

    let vel0 = &fields.vel_views[0];
    let vel1 = &fields.vel_views[1];
    let dye0 = &fields.dye_views[0];
    let dye1 = &fields.dye_views[1];
    let p0 = &fields.pressure_views[0];
    let p1 = &fields.pressure_views[1];
    let div = &fields.divergence_view;
    let curl = &fields.curl_view;

    // splat: reads vel[0]/dye[0], writes vel[1]/dye[1]
    let mut entries = vec![
        buf_entry(0),
        tex_entry(1, vel0),
        tex_entry(2, vel1),
        tex_entry(3, dye0),
        tex_entry(4, dye1),
    ];
    entries.extend(dummy_r(div, 5..=8));
    let bg_splat = make(&entries);

    // advect_velocity: reads vel[1], writes vel[0]
    let mut entries = vec![buf_entry(0), tex_entry(1, vel1), tex_entry(2, vel0)];
    entries.push(tex_entry(3, dye0));
    entries.push(tex_entry(4, dye1));
    entries.extend(dummy_r(div, 5..=8));
    let bg_advect_velocity = make(&entries);

    // curl: reads vel[0], writes curl. b2 (vel_out) is unused by the shader,
    // but WRITE_ONLY usage is exclusive, so the dummy must be a *different*
    // texture than the read-only vel_in (b1) — hence vel1 here.
    let mut entries = vec![buf_entry(0), tex_entry(1, vel0), tex_entry(2, vel1)];
    entries.push(tex_entry(3, dye0));
    entries.push(tex_entry(4, dye1));
    entries.extend(dummy_r(div, 5..=7));
    entries.push(tex_entry(8, curl));
    let bg_curl = make(&entries);

    // vorticity: reads vel[0] + curl, writes vel[1]
    let mut entries = vec![buf_entry(0), tex_entry(1, vel0), tex_entry(2, vel1)];
    entries.push(tex_entry(3, dye0));
    entries.push(tex_entry(4, dye1));
    entries.extend(dummy_r(div, 5..=7));
    entries.push(tex_entry(8, curl));
    let bg_vorticity = make(&entries);

    // divergence: reads vel[1], writes divergence. b2 dummy uses vel0 (see curl).
    let mut entries = vec![buf_entry(0), tex_entry(1, vel1), tex_entry(2, vel0)];
    entries.push(tex_entry(3, dye0));
    entries.push(tex_entry(4, dye1));
    entries.extend(dummy_r(p0, 5..=6));
    entries.push(tex_entry(7, div));
    entries.push(tex_entry(8, curl));
    let bg_divergence = make(&entries);

    // jacobi x2: pressure ping-pong + divergence read
    let jacobi_bg = |p_in: &wgpu::TextureView, p_out: &wgpu::TextureView| {
        make(&[
            buf_entry(0),
            tex_entry(1, vel0),
            tex_entry(2, vel1),
            tex_entry(3, dye0),
            tex_entry(4, dye1),
            tex_entry(5, p_in),
            tex_entry(6, p_out),
            tex_entry(7, div),
            tex_entry(8, curl),
        ])
    };
    let bg_jacobi = [jacobi_bg(p0, p1), jacobi_bg(p1, p0)];

    // gradient_subtract: reads vel[1] + pressure[0], writes vel[0]
    let mut entries = vec![buf_entry(0), tex_entry(1, vel1), tex_entry(2, vel0)];
    entries.push(tex_entry(3, dye0));
    entries.push(tex_entry(4, dye1));
    entries.push(tex_entry(5, p0));
    entries.extend(dummy_r(p0, 6..=7));
    entries.push(tex_entry(8, curl));
    let bg_gradient_subtract = make(&entries);

    // advect_dye: reads vel[0] + dye[1], writes dye[0]. b2 dummy uses vel1 (see curl).
    let mut entries = vec![buf_entry(0), tex_entry(1, vel0), tex_entry(2, vel1)];
    entries.push(tex_entry(3, dye1));
    entries.push(tex_entry(4, dye0));
    entries.extend(dummy_r(div, 5..=8));
    let bg_advect_dye = make(&entries);

    // clear: writes every field
    let mut entries = vec![buf_entry(0)];
    entries.extend([
        tex_entry(1, vel0),
        tex_entry(2, vel1),
        tex_entry(3, dye0),
        tex_entry(4, dye1),
        tex_entry(5, p0),
        tex_entry(6, p1),
        tex_entry(7, div),
        tex_entry(8, curl),
    ]);
    let bg_clear = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: clear_layout,
        entries: &entries,
    });

    // Display bind groups: one per display mode (dye, velocity, curl,
    // pressure). At display time the "current" slot of every ping-pong pair
    // is slot 0 (see module docs).
    let display_make = |view: &wgpu::TextureView| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: display_layout,
            entries: &[buf_entry(0), tex_entry(1, view)],
        })
    };
    let bg_display = [
        display_make(dye0),
        display_make(vel0),
        display_make(curl),
        display_make(p0),
    ];

    BindGroups {
        splat: bg_splat,
        advect_velocity: bg_advect_velocity,
        curl: bg_curl,
        vorticity: bg_vorticity,
        divergence: bg_divergence,
        jacobi: bg_jacobi,
        gradient_subtract: bg_gradient_subtract,
        advect_dye: bg_advect_dye,
        clear: bg_clear,
        display: bg_display,
    }
}

/// All GPU resources for the simulation.
pub struct FluidSim {
    device: wgpu::Device,
    queue: wgpu::Queue,
    fields: Fields,
    bgs: BindGroups,
    compute_layout: wgpu::BindGroupLayout,
    clear_layout: wgpu::BindGroupLayout,
    display_layout: wgpu::BindGroupLayout,
    splat_pipeline: wgpu::ComputePipeline,
    advect_velocity_pipeline: wgpu::ComputePipeline,
    curl_pipeline: wgpu::ComputePipeline,
    vorticity_pipeline: wgpu::ComputePipeline,
    divergence_pipeline: wgpu::ComputePipeline,
    jacobi_pipeline: wgpu::ComputePipeline,
    gradient_subtract_pipeline: wgpu::ComputePipeline,
    advect_dye_pipeline: wgpu::ComputePipeline,
    clear_pipeline: wgpu::ComputePipeline,
    display_pipeline: wgpu::RenderPipeline,
    params_buffer: wgpu::Buffer,
    params: Params,
    sim_size: [u32; 2],
    clear_pending: bool,
}

impl FluidSim {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sim_size: [u32; 2],
        surface_format: wgpu::TextureFormat,
    ) -> Self {
        let device = device.clone();
        let queue = queue.clone();

        let sim_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(SIM_SRC)),
        });
        let clear_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clear shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(CLEAR_SRC)),
        });
        let display_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("display shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(DISPLAY_SRC)),
        });

        // Two layouts for the compute pipelines. WebGPU only guarantees
        // read-only / write-only storage access for the multi-channel float
        // formats (rg32f, rgba32f) — never read-write — so the velocity/dye
        // slots use split access:
        //
        //   sim layout:   vel_in/dye_in read-only, vel_out/dye_out write-only
        //   clear layout: everything write-only (the reset pass only stores)
        //
        // The scratch slots (r32f) support read-write and are used for both.
        // Which physical texture lands in which slot is decided per bind group.
        let storage_entry = |binding: u32, format: wgpu::TextureFormat, access: wgpu::StorageTextureAccess| {
            wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access,
                    format,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            }
        };
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        // wgpu requires each shader storage-texture access mode to match the
        // layout entry exactly (validation.rs). The multi-channel float formats
        // (rg32f, rgba32f) only guarantee read-only / write-only storage access
        // — never read-write — so the velocity/dye slots use split access that
        // mirrors the `read`/`write` annotations in sim.wgsl:
        //
        //   compute layout: vel_in/dye_in read-only, vel_out/dye_out write-only
        //   clear layout:   everything write-only (the reset pass only stores)
        //
        // The scratch slots (r32f) support read-write and are used for both.
        // Which physical texture lands in which slot is decided per bind group.
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compute"),
            entries: &[
                uniform_entry,
                storage_entry(1, wgpu::TextureFormat::Rg32Float, wgpu::StorageTextureAccess::ReadOnly),
                storage_entry(2, wgpu::TextureFormat::Rg32Float, wgpu::StorageTextureAccess::WriteOnly),
                storage_entry(3, wgpu::TextureFormat::Rgba32Float, wgpu::StorageTextureAccess::ReadOnly),
                storage_entry(4, wgpu::TextureFormat::Rgba32Float, wgpu::StorageTextureAccess::WriteOnly),
                storage_entry(5, wgpu::TextureFormat::R32Float, wgpu::StorageTextureAccess::ReadWrite),
                storage_entry(6, wgpu::TextureFormat::R32Float, wgpu::StorageTextureAccess::ReadWrite),
                storage_entry(7, wgpu::TextureFormat::R32Float, wgpu::StorageTextureAccess::ReadWrite),
                storage_entry(8, wgpu::TextureFormat::R32Float, wgpu::StorageTextureAccess::ReadWrite),
            ],
        });
        let clear_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clear"),
            entries: &[
                uniform_entry,
                storage_entry(1, wgpu::TextureFormat::Rg32Float, wgpu::StorageTextureAccess::WriteOnly),
                storage_entry(2, wgpu::TextureFormat::Rg32Float, wgpu::StorageTextureAccess::WriteOnly),
                storage_entry(3, wgpu::TextureFormat::Rgba32Float, wgpu::StorageTextureAccess::WriteOnly),
                storage_entry(4, wgpu::TextureFormat::Rgba32Float, wgpu::StorageTextureAccess::WriteOnly),
                storage_entry(5, wgpu::TextureFormat::R32Float, wgpu::StorageTextureAccess::WriteOnly),
                storage_entry(6, wgpu::TextureFormat::R32Float, wgpu::StorageTextureAccess::WriteOnly),
                storage_entry(7, wgpu::TextureFormat::R32Float, wgpu::StorageTextureAccess::WriteOnly),
                storage_entry(8, wgpu::TextureFormat::R32Float, wgpu::StorageTextureAccess::WriteOnly),
            ],
        });

        let display_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("display"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let compute_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compute pipeline layout"),
            bind_group_layouts: &[Some(&compute_layout)],
            immediate_size: 0,
        });
        let clear_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clear pipeline layout"),
            bind_group_layouts: &[Some(&clear_layout)],
            immediate_size: 0,
        });
        let display_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("display pipeline layout"),
            bind_group_layouts: &[Some(&display_layout)],
            immediate_size: 0,
        });

        let make_compute = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&compute_pipeline_layout),
                module: &sim_module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let display_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("display"),
            layout: Some(&display_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &display_module,
                entry_point: Some("vertex_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &display_module,
                entry_point: Some("fragment_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: (std::mem::size_of::<Params>()) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let fields = create_fields(&device, sim_size);
        let bgs = create_bind_groups(
            &device,
            &compute_layout,
            &clear_layout,
            &display_layout,
            &params_buffer,
            &fields,
        );

        // Create all compute pipelines before `device` is moved into `Self`
        // (the closure borrows it).
        let splat_pipeline = make_compute("splat_main");
        let advect_velocity_pipeline = make_compute("advect_velocity_main");
        let curl_pipeline = make_compute("curl_main");
        let vorticity_pipeline = make_compute("vorticity_main");
        let divergence_pipeline = make_compute("divergence_main");
        let jacobi_pipeline = make_compute("jacobi_main");
        let gradient_subtract_pipeline = make_compute("gradient_subtract_main");
        let advect_dye_pipeline = make_compute("advect_dye_main");
        // The clear pass only stores, so it uses the all-write-only layout and
        // its own shader module.
        let clear_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("clear_main"),
            layout: Some(&clear_pipeline_layout),
            module: &clear_module,
            entry_point: Some("clear_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            device,
            queue,
            fields,
            bgs,
            compute_layout,
            clear_layout,
            display_layout,
            splat_pipeline,
            advect_velocity_pipeline,
            curl_pipeline,
            vorticity_pipeline,
            divergence_pipeline,
            jacobi_pipeline,
            gradient_subtract_pipeline,
            advect_dye_pipeline,
            clear_pipeline,
            display_pipeline,
            params_buffer,
            params: Params::zeroed(),
            sim_size,
            clear_pending: true,
        }
    }

    pub fn sim_size(&self) -> [u32; 2] {
        self.sim_size
    }

    /// Zero all fields on the next `step`.
    pub fn request_clear(&mut self) {
        self.clear_pending = true;
    }

    /// Recreate field textures at a new resolution (also clears the fluid).
    pub fn resize(&mut self, sim_size: [u32; 2]) {
        if sim_size == self.sim_size {
            return;
        }
        self.sim_size = sim_size;
        self.fields = create_fields(&self.device, sim_size);
        self.bgs = create_bind_groups(
            &self.device,
            &self.compute_layout,
            &self.clear_layout,
            &self.display_layout,
            &self.params_buffer,
            &self.fields,
        );
        self.clear_pending = true;
    }

    fn dispatch(
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        groups: [u32; 3],
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
    }

    /// Run one frame: write params, advance the simulation (unless `simulate`
    /// is false), and render into `target` if given. Single queue submit.
    pub fn step(&mut self, params: Params, simulate: bool, target: Option<&wgpu::TextureView>) {
        self.params = params;
        self.queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        let [w, h] = self.sim_size;
        let groups = [w.div_ceil(WORKGROUP), h.div_ceil(WORKGROUP), 1];

        if self.clear_pending {
            self.clear_pending = false;
            Self::dispatch(&mut encoder, &self.clear_pipeline, &self.bgs.clear, groups);
        }

        if simulate {
            Self::dispatch(&mut encoder, &self.splat_pipeline, &self.bgs.splat, groups);
            Self::dispatch(
                &mut encoder,
                &self.advect_velocity_pipeline,
                &self.bgs.advect_velocity,
                groups,
            );
            if self.params.vorticity_eps != 0.0 {
                Self::dispatch(&mut encoder, &self.curl_pipeline, &self.bgs.curl, groups);
                Self::dispatch(&mut encoder, &self.vorticity_pipeline, &self.bgs.vorticity, groups);
            }
            Self::dispatch(
                &mut encoder,
                &self.divergence_pipeline,
                &self.bgs.divergence,
                groups,
            );
            for i in 0..JACOBI_ITERATIONS {
                Self::dispatch(
                    &mut encoder,
                    &self.jacobi_pipeline,
                    &self.bgs.jacobi[(i % 2) as usize],
                    groups,
                );
            }
            Self::dispatch(
                &mut encoder,
                &self.gradient_subtract_pipeline,
                &self.bgs.gradient_subtract,
                groups,
            );
            Self::dispatch(&mut encoder, &self.advect_dye_pipeline, &self.bgs.advect_dye, groups);
        }

        if let Some(view) = target {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.display_pipeline);
            pass.set_bind_group(0, &self.bgs.display[self.params.display_mode as usize], &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
        }

        self.queue.submit(Some(encoder.finish()));
    }
}