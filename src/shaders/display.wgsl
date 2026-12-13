// Visualization: fullscreen triangle + manual bilinear field sampling with
// per-mode colormaps.
//
// Bindings: 0 = uniform Params (fragment), 1 = the field to display
// (sampled texture, fragment).

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var field: texture_2d<f32>;

struct Varyings {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vertex_main(@builtin(vertex_index) vid: u32) -> Varyings {
    // Oversized triangle covering clip space [-1, 1]^2.
    var p = vec2f(-1.0, -1.0);
    if vid == 1u { p = vec2f(3.0, -1.0); }
    if vid == 2u { p = vec2f(-1.0, 3.0); }
    var out: Varyings;
    out.pos = vec4f(p, 0.0, 1.0);
    out.uv = p * 0.5 + 0.5;
    return out;
}

// Bilinear tap of the bound field texture at continuous cell coords.
fn bilinear_field(p: vec2f, sz: vec2i) -> vec4f {
    let base = floor(p);
    let f = p - base;
    let i0 = clamp_i(vec2i(base), sz);
    let i1 = clamp_i(i0 + vec2i(1), sz);
    let a = textureLoad(field, i0, 0);
    let b = textureLoad(field, vec2i(i1.x, i0.y), 0);
    let c = textureLoad(field, vec2i(i0.x, i1.y), 0);
    let d = textureLoad(field, i1, 0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

const TAU: f32 = 6.28318530718;

@fragment
fn fragment_main(in: Varyings) -> @location(0) vec4f {
    let sz = vec2i(params.sim_size);
    // Flip y so texture row 0 (the top of the sim grid, matching the cursor's
    // top-left origin) appears at the top of the window.
    let cell = vec2f(in.uv.x, 1.0 - in.uv.y) * vec2f(params.sim_size);
    let mode = u32(params.display_mode);
    var color = vec3f(0.0);

    if mode == 0u {
        // Dye: tone-mapped accumulation, saturating to white in dense regions.
        let d = bilinear_field(cell, sz);
        color = vec3f(1.0) - exp(-d.rgb * 1.4);
    } else if mode == 1u {
        // Velocity: hue = direction, brightness = speed.
        let v = bilinear_field(cell, sz).xy;
        let speed = length(v);
        let hue = atan2(v.y, v.x) / TAU + 0.5;
        let val = 1.0 - exp(-speed * 0.04);
        color = hsv2rgb(vec3f(hue, 1.0, val));
    } else if mode == 2u {
        // Curl (vorticity), diverging colormap.
        let w = bilinear_field(cell, sz).x;
        color = diverging(w * 0.05);
    } else {
        // Pressure, diverging colormap.
        let p = bilinear_field(cell, sz).x;
        color = diverging(p * 0.004);
    }

    return vec4f(color, 1.0);
}