# Next 150% Ideas (Queued for Sweep)

- Wire `mapsynth` CLI subcommands (`stats`, `crystal`, `pcb`, `weave`) into `src/bin/mapsynth.rs`.
- Add a real `Tessera` RTIN (`micromesh::build`) + `Iguazu` `GristGrainDescriptor` integration proof example exporting meshlet counts & error bounds alongside grain JSON.
- Render a real side-by-side comparison sheet: generic smooth noise vs `Crystal::Obsidian` / `Crystal::TealMineral` / `Pcb` / `WeaveMicro::Bedouin` with quantitative `MicroStats` deltas (kurtosis, Minkowski `V/S/χ`, orientation anisotropy).
- Verify WGSL shaders parse cleanly with `naga` (via cargo or installed tools if present).
