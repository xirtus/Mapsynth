# Ecosystem Map: `sem-micro-holo`

| System | Path / Repo | Role in This Run |
| --- | --- | --- |
| **MapSynth** (target) | `/Users/xmacbookm5/Projects/mapsynth-amok` (`xirtus/mapsynth` `f214b8b`) | Core procedural PBR/holographic engine (MPL-2.0, zero added deps). Existing modules reused: `field::Field`, `material::{Material, to_srgb, from_srgb}`, `micromesh`, `horizon`, `ab`, `fit`, `shaders/tools.wgsl`. |
| **Iguazu / `Grist`** | `foreplay/crates/foreplay-iguazu` (`xirtus/iguazu`) | GPU particle & clump-to-grain expansion (`GristConfig::grain`, `pixels = 0.6`). `holo::GristGrainDescriptor` emits layout-aligned JSON descriptors so `crystal.rs` grains plug straight into `Grist`. |
| **Tessera** | `foreplay/crates/foreplay-tessera-scatter` (`xirtus/tessera`) & `foreplay-render/src/tessera*` | Virtual geometry meshlets (`<=64 verts / <=64 tris`). `mapsynth::micromesh::build` consumes our height/SDF fields to emit crack-free RTIN meshlets. |
| **Foreplay Engine** | `/Users/xmacbookm5/Projects/deluxeSoftware/foreplay` & `fp-engine` | Consumes `mapsynth` via Cargo git pin. Left untouched during this run because `fp-engine` has active unrelated edits. |
| **External Public Datasets** | `gvecchio/MatSynth`, `ambientCG`, `EPFL RGL BRDF`, `Bonn BTF`, `Digital Rocks Portal`, `cigRockSEM`, `FeM`, `OD_MetalDAM`, `HCCI`, `Cornell ctcloth`, `InsideWood`, `V3Geo`, `FPIC`, `DeepPCB`, `HRIPCB` | Distilled offline by `scripts/distill_datasets.py` into ~1 KB `.mstat` target profiles. Zero raw scan images ever committed. |
