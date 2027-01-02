# Parking Lot — `jungle-rock-150`

Honest ledger of subtle remaining polish opportunities deferred past the zero-gap gate:

1. **Per-variant curved card meshes (`P2-4`):** `examples/jungle_rock_live.rs` currently shares `build_curved_card_mesh(kind, 0, 3)` across all 4 variants per kind; instancing 4 distinct variant meshes (`16` tiny ~`1 KiB` buffers) adds subtle silhouette curl variety.
2. **Fork-junction fillet & vein tilt art polish:** Sharp >90° side-branch roots still break ring continuity cleanly (avoiding inverted quads), and `LeafB` lateral vein angle could sweep slightly steeper toward the drip tip in a future botanical art pass.
3. **Live `foreplay-iguazu` `Grist` integration:** `src/jungle_vines.rs::EpiphyteGrain` already matches `foreplay-iguazu` PR `#1151`'s exact `32 B` `Grist::grind_packed_materials` ABI (`cleavage_planes <= 8`). Next cross-repo step is streaming live cliff-hugging `EpiphyteGrain` dust/buds/petals inside Foreplay's Fernbank cliff scene alongside `wind.rs` sway.
4. **Dynamic rain runoff simulation:** Coupling `jungle_rock`'s `moisture` / `wetness` uniform directly to `mapsynth::events` virtual-pipe water flow or `foreplay-wetness` beading turns this static-sun proof into a live storm-soaking / sun-drying cliff.
5. **Multi-frame temporal `wet = 0 -> 1` GIF / video:** Static `WET = 0.0` vs `WET = 1.0` side-by-side is verified (`-28.82%` rock-only linear luminance); animating wind sway + wetness ramp in an interactive viewer (`trace_view`-style) is a natural follow-up.
