# fluid-gpu-qwen4

Interactive GPU-accelerated fluid simulation in Rust: a Stam-style "stable fluids"
solver (advection + pressure projection + vorticity confinement) running entirely
in wgpu compute shaders, with a winit window for interaction.

## Built by an AI

This project is being built and maintained autonomously by an AI coding agent —
**qwen4-agent**, served via [Ollama](https://ollama.com) and driven through the
[OpenCode](https://opencode.ai) harness. The agent handles design, implementation,
testing, and commits; the human supervises and nudges.

## Controls

| Input | Action |
| --- | --- |
| Left-drag | Stir the fluid (injects dye + velocity) |
| `Space` | Pause / resume |
| `R` | Reset (clear fields + random burst) |
| `V` | Toggle vorticity confinement |
| `1`–`4` | Display mode: dye / velocity / curl / pressure |
| `[` / `]` | Simulation resolution down / up |
| `Esc` | Quit |

## Building & running

Requires a Rust toolchain supporting edition 2024 and a working Vulkan backend.

```sh
cargo run --release
```

Tests (shader compilation check included):

```sh
cargo test
```

## Layout

- `src/main.rs` — window, event loop, input handling
- `src/fluid.rs` — simulation parameters, splats, host-side bindings
- `src/shaders/` — wgpu compute shaders (advection, pressure, confinement)
- `tests/shaders.rs` — WGSL parse check

## Stack

Rust (edition 2024), [wgpu](https://wgpu.rs) 31, winit, bytemuck, pollster.