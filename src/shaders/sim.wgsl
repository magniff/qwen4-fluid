// Fluid simulation compute entry points (Jos Stam's "stable fluids" solver).
//
// All compute pipelines share one bind group layout:
//   binding 0: uniform Params
//   binding 1, 2: rg32f storage  — velocity ping-pong
//   binding 3, 4: rgba32f storage — dye ping-pong
//   binding 5..8: r32f storage    — pressure / divergence / curl scratch
// Which physical texture lands in which slot is decided by the CPU-side bind
// groups (see fluid.rs); the ping-pong schedule there keeps every pass
// out-of-place so no storage texture is ever read and written by the same
// dispatch.

@group(0) @binding(0) var<uniform> params: Params;
// Access modes must match the bind group layout exactly (wgpu validates this).
// rg32f/rgba32f storage never supports read-write, so the velocity/dye slots
// use split access: the "_in" slots are read-only, the "_out" slots write-only.
// The scratch slots (r32f) support read-write and are used for both.
@group(0) @binding(1) var vel_in: texture_storage_2d<rg32float, read>;
@group(0) @binding(2) var vel_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(3) var dye_in: texture_storage_2d<rgba32float, read>;
@group(0) @binding(4) var dye_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var scratch_a: texture_storage_2d<r32float, read_write>;
@group(0) @binding(6) var scratch_b: texture_storage_2d<r32float, read_write>;
@group(0) @binding(7) var scratch_c: texture_storage_2d<r32float, read_write>;
@group(0) @binding(8) var scratch_d: texture_storage_2d<r32float, read_write>;

fn grid() -> vec2i {
    return vec2i(params.sim_size);
}

// Manual bilinear tap of an rg32f storage texture at continuous cell coords.
// Float textures are not filterable without extra features, so we interpolate
// the four surrounding texels by hand.
fn bilinear_vel(t: texture_storage_2d<rg32float, read>, p: vec2f, sz: vec2i) -> vec2f {
    let base = floor(p);
    let f = p - base;
    let i0 = clamp_i(vec2i(base), sz);
    let i1 = clamp_i(i0 + vec2i(1), sz);
    let a = textureLoad(t, i0).xy;
    let b = textureLoad(t, vec2i(i1.x, i0.y)).xy;
    let c = textureLoad(t, vec2i(i0.x, i1.y)).xy;
    let d = textureLoad(t, i1).xy;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn bilinear_dye(t: texture_storage_2d<rgba32float, read>, p: vec2f, sz: vec2i) -> vec4f {
    let base = floor(p);
    let f = p - base;
    let i0 = clamp_i(vec2i(base), sz);
    let i1 = clamp_i(i0 + vec2i(1), sz);
    let a = textureLoad(t, i0);
    let b = textureLoad(t, vec2i(i1.x, i0.y));
    let c = textureLoad(t, vec2i(i0.x, i1.y));
    let d = textureLoad(t, i1);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Add mouse-driven splats: velocity impulse + dye, both gaussian-falloff.
@compute @workgroup_size(8, 8)
fn splat_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    if any(c >= grid()) { return; }
    var vel = textureLoad(vel_in, c).xy;
    var dye = textureLoad(dye_in, c);
    let center = vec2<f32>(c) + 0.5;
    for (var i: u32 = 0; i < params.splat_count; i++) {
        let s = params.splats[i];
        let d = distance(center, s.pos);
        let r = max(s.radius, 0.5);
        let w = exp(-(d * d) / (r * r));
        vel += s.vel * w;
        dye += vec4f(s.color.rgb * (s.color.a * w), 0.0);
    }
    textureStore(vel_out, c, vec4f(vel, 0.0, 0.0));
    textureStore(dye_out, c, dye);
}

// Semi-Lagrangian advection of the velocity field: for every cell, trace the
// position the fluid at this cell came from and sample the source field there.
@compute @workgroup_size(8, 8)
fn advect_velocity_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    let sz = grid();
    if any(c >= sz) { return; }
    let v = textureLoad(vel_in, c).xy;
    let src = vec2<f32>(c) + 0.5 - v * params.dt;
    let out = bilinear_vel(vel_in, src, sz) * params.vel_dissipation;
    textureStore(vel_out, c, vec4f(out, 0.0, 0.0));
}

// Vorticity (curl of velocity, z component) via central differences.
@compute @workgroup_size(8, 8)
fn curl_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    let sz = grid();
    if any(c >= sz) { return; }
    let vr = textureLoad(vel_in, clamp_i(c + vec2i(1, 0), sz)).y;
    let vl = textureLoad(vel_in, clamp_i(c + vec2i(-1, 0), sz)).y;
    let vd = textureLoad(vel_in, clamp_i(c + vec2i(0, 1), sz)).x;
    let vu = textureLoad(vel_in, clamp_i(c + vec2i(0, -1), sz)).x;
    let w = 0.5 * ((vr - vl) - (vd - vu));
    textureStore(scratch_d, c, vec4f(w, 0.0, 0.0, 1.0));
}

// Vorticity confinement: push velocity along N x omega, where N points toward
// increasing |curl|. Re-injects the small-scale swirl that semi-Lagrangian
// advection numerically damps away.
@compute @workgroup_size(8, 8)
fn vorticity_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    let sz = grid();
    if any(c >= sz) { return; }
    let wr = abs(textureLoad(scratch_d, clamp_i(c + vec2i(1, 0), sz)).x);
    let wl = abs(textureLoad(scratch_d, clamp_i(c + vec2i(-1, 0), sz)).x);
    let wd = abs(textureLoad(scratch_d, clamp_i(c + vec2i(0, 1), sz)).x);
    let wu = abs(textureLoad(scratch_d, clamp_i(c + vec2i(0, -1), sz)).x);
    let grad = vec2f(wr - wl, wd - wu) * 0.5;
    let len = length(grad);
    var force = vec2f(0.0);
    if len > 1e-8 {
        let n = grad / len;
        let w = textureLoad(scratch_d, c).x;
        force = vec2f(n.y, -n.x) * (w * params.vorticity_eps);
    }
    let v = textureLoad(vel_in, c).xy;
    textureStore(vel_out, c, vec4f(v + force * params.dt, 0.0, 0.0));
}

// Divergence of the velocity field (central differences, clamped edges).
@compute @workgroup_size(8, 8)
fn divergence_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    let sz = grid();
    if any(c >= sz) { return; }
    let ur = textureLoad(vel_in, clamp_i(c + vec2i(1, 0), sz)).x;
    let ul = textureLoad(vel_in, clamp_i(c + vec2i(-1, 0), sz)).x;
    let vd = textureLoad(vel_in, clamp_i(c + vec2i(0, 1), sz)).y;
    let vu = textureLoad(vel_in, clamp_i(c + vec2i(0, -1), sz)).y;
    let div = 0.5 * ((ur - ul) + (vd - vu));
    textureStore(scratch_c, c, vec4f(div, 0.0, 0.0, 1.0));
}

// One Jacobi iteration of the pressure Poisson equation:
// solve lap(p) = div  =>  p = (p_neighbors - div) / 4  (cell size = 1).
@compute @workgroup_size(8, 8)
fn jacobi_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    let sz = grid();
    if any(c >= sz) { return; }
    let pl = textureLoad(scratch_a, clamp_i(c + vec2i(-1, 0), sz)).x;
    let pr = textureLoad(scratch_a, clamp_i(c + vec2i(1, 0), sz)).x;
    let pu = textureLoad(scratch_a, clamp_i(c + vec2i(0, -1), sz)).x;
    let pd = textureLoad(scratch_a, clamp_i(c + vec2i(0, 1), sz)).x;
    let div = textureLoad(scratch_c, c).x;
    let p = 0.25 * (pl + pr + pu + pd - div);
    textureStore(scratch_b, c, vec4f(p, 0.0, 0.0, 1.0));
}

// Pressure projection: v -= grad(p), making the field divergence-free.
@compute @workgroup_size(8, 8)
fn gradient_subtract_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    let sz = grid();
    if any(c >= sz) { return; }
    let pr = textureLoad(scratch_a, clamp_i(c + vec2i(1, 0), sz)).x;
    let pl = textureLoad(scratch_a, clamp_i(c + vec2i(-1, 0), sz)).x;
    let pd = textureLoad(scratch_a, clamp_i(c + vec2i(0, 1), sz)).x;
    let pu = textureLoad(scratch_a, clamp_i(c + vec2i(0, -1), sz)).x;
    let v = textureLoad(vel_in, c).xy;
    let grad = vec2f(pr - pl, pd - pu) * 0.5;
    textureStore(vel_out, c, vec4f(v - grad, 0.0, 0.0));
}

// Semi-Lagrangian advection of the dye field by the (projected) velocity.
@compute @workgroup_size(8, 8)
fn advect_dye_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    let sz = grid();
    if any(c >= sz) { return; }
    let v = textureLoad(vel_in, c).xy;
    let src = vec2<f32>(c) + 0.5 - v * params.dt;
    let dye = bilinear_dye(dye_in, src, sz) * params.dye_dissipation;
    textureStore(dye_out, c, dye);
}