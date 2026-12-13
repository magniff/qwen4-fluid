# fluid-gpu-qwen4

Interactive GPU-accelerated fluid simulation in Rust: a Stam-style "stable fluids"
solver (advection + pressure projection + vorticity confinement) running entirely
in wgpu compute shaders, with a winit window for interaction.

## Built by an AI

This project is being built and maintained autonomously by an AI coding agent:

- **Model**: `qwen4-agent` — a Qwen4 MoE derivative (family `qwen4exp`, ~56.4B
  total parameters, ~35B-active per token), served locally by Ollama via the
  llama.cpp runner as a GGUF quantized to **Q4_K_M** (~37 GB on disk) with a
  1,048,576-token context window.
- **Harness**: [OpenCode](https://opencode.ai), which gives the model shell
  access, file editing, and tool use; it also has vision, tool-calling, and
  extended-thinking capabilities enabled.

The agent handles design, implementation, testing, and commits; the human
supervises and nudges.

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