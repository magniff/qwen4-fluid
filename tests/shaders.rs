//! Validate the WGSL shaders without needing a GPU: parse both concatenated
//! shader sources (the same ones `fluid.rs` feeds to wgpu) with naga's WGSL
//! front end and fail on any diagnostic.

use wgpu::naga::front::wgsl;

const SIM_SRC: &str = concat!(
    include_str!("../src/shaders/common.wgsl"),
    include_str!("../src/shaders/sim.wgsl"),
);
const CLEAR_SRC: &str = concat!(
    include_str!("../src/shaders/common.wgsl"),
    include_str!("../src/shaders/clear.wgsl"),
);
const DISPLAY_SRC: &str = concat!(
    include_str!("../src/shaders/common.wgsl"),
    include_str!("../src/shaders/display.wgsl"),
);

#[test]
fn shaders_parse() {
    for (name, src) in [
        ("sim", SIM_SRC),
        ("clear", CLEAR_SRC),
        ("display", DISPLAY_SRC),
    ] {
        match wgsl::parse_str(src) {
            Ok(_) => println!("{name}: ok"),
            Err(err) => panic!("{name} shader parse error:\n{err}"),
        }
    }
}
