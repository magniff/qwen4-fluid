// Types and helpers shared by the simulation and display shaders.
// This file is concatenated in front of sim.wgsl and display.wgsl at compile time.

struct Splat {
    pos: vec2f,       // injection position, in simulation cell coordinates
    vel: vec2f,       // velocity impulse to add (cells / second)
    radius: f32,      // gaussian radius (cells)
    _pad0: f32,
    _pad1: vec2f,
    color: vec4f,     // dye color (rgb) and intensity (a)
};

struct Params {
    time: f32,               // 0   seconds since start
    dt: f32,                 // 4   simulation timestep (seconds)
    sim_size: vec2f,         // 8   simulation grid resolution (cells)
    texel_size: vec2f,       // 16  1 / sim_size
    display_mode: f32,       // 24  0 dye, 1 velocity, 2 curl, 3 pressure
    vorticity_eps: f32,      // 28  vorticity confinement strength (0 = off)
    splat_count: u32,        // 32  number of active splats this frame
    dye_dissipation: f32,    // 36  per-frame dye retention factor
    vel_dissipation: f32,    // 40  per-frame velocity retention factor
    _pad0: f32,              // 44
    splats: array<Splat, 16> // 48 .. 816
};
// Total size: 816 bytes (asserted on the Rust side in fluid.rs).

fn hsv2rgb(c: vec3f) -> vec3f {
    let k = vec3f(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(c.xxx + k.xyz) * 6.0 - 3.0);
    return c.z * mix(vec3f(1.0), clamp(p - 1.0, vec3f(0.0), vec3f(1.0)), c.y);
}

// Blue (negative) -> near-white (zero) -> orange (positive).
fn diverging(t: f32) -> vec3f {
    let a = clamp(abs(t), 0.0, 1.0);
    let warm = vec3f(1.0, 0.35, 0.05);
    let cool = vec3f(0.1, 0.35, 1.0);
    let col = select(cool, warm, t > 0.0);
    return mix(vec3f(0.92), col, a);
}

fn clamp_i(p: vec2i, size: vec2i) -> vec2i {
    return clamp(p, vec2i(0), size - vec2i(1));
}