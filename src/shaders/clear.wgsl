// Reset pass: zero every simulation field in one dispatch.
//
// This lives in its own shader module (rather than in sim.wgsl) because it
// stores to *every* slot, including the velocity/dye input slots that the
// compute module declares read-only. wgpu requires the layout's storage access
// to match the shader's exactly, and the rg32f/rgba32f formats never support
// read-write — so the clear layout is all write-only and this module matches it.
// common.wgsl is concatenated in front and provides the Params struct.

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var vel_in: texture_storage_2d<rg32float, write>;
@group(0) @binding(2) var vel_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(3) var dye_in: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var dye_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var scratch_a: texture_storage_2d<r32float, write>;
@group(0) @binding(6) var scratch_b: texture_storage_2d<r32float, write>;
@group(0) @binding(7) var scratch_c: texture_storage_2d<r32float, write>;
@group(0) @binding(8) var scratch_d: texture_storage_2d<r32float, write>;

fn grid() -> vec2i {
    return vec2i(params.sim_size);
}

@compute @workgroup_size(8, 8)
fn clear_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    if any(c >= grid()) { return; }
    let zero = vec4f(0.0);
    textureStore(vel_in, c, zero);
    textureStore(vel_out, c, zero);
    textureStore(dye_in, c, zero);
    textureStore(dye_out, c, zero);
    textureStore(scratch_a, c, zero);
    textureStore(scratch_b, c, zero);
    textureStore(scratch_c, c, zero);
    textureStore(scratch_d, c, zero);
}