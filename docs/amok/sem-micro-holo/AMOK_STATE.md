# AMOK State: `sem-micro-holo`

- **Target Repo:** `/Users/xmacbookm5/Projects/mapsynth-amok` (branch `amok/sem-micro-holo`, branched cleanly from `xirtus/mapsynth` HEAD `f214b8b`)
- **Source Repos Left Untouched:** `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine` (active WIP from another thread) and `/Users/xmacbookm5/Projects/matsynth-checkout` (`main`)
- **Status:** DONE
- **Critical Path:** `S0 -> (S1 | S2 | S3 | S4 | S5) -> AUDIT -> FIX+POLISH -> BRIDGE -> VISUAL`
- **Serial Spine ($S$):** `S0` — `src/holo.rs` frozen contract + `src/lib.rs` exports + run docs
- **Amdahl Target:** parallel width = 5 disjoint slices, zero lockfile or sibling-file overlap

## Slices
| ID | Title | Wave | Depends On | Owned Paths | Status | Verifier |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | Frozen holo contract & exports | 0 (spine) | - | `src/holo.rs`, `src/lib.rs`, `docs/amok/sem-micro-holo/*` | done | `cargo test` |
| S1 | Micro-stats & Minkowski `.mstat` | 1 + Fix | S0 | `src/micro_stats.rs`, `tests/micro_stats.rs` | done | `10/10 PASS` |
| S2 | 3D cleavage crystal/gravel + Grist | 1 + Fix | S0 | `src/crystal.rs`, `src/shaders/crystal.wgsl`, `examples/crystal.rs`, `tests/crystal.rs` | done | `6/6 PASS` |
| S3 | PCB FR-4 + copper/solder/defects | 1 + Fix | S0 | `src/pcb.rs`, `src/shaders/pcb.wgsl`, `examples/pcb.rs`, `tests/pcb.rs` | done | `8/8 PASS` |
| S4 | Bedouin micro-CT yarn & weave | 1 + Fix | S0 | `src/weave_micro.rs`, `src/shaders/weave_micro.wgsl`, `examples/weave_micro.rs`, `tests/weave_micro.rs` | done | `8/8 PASS` |
| S5 | Dataset distiller & open catalog | 1 + Fix | S0 | `scripts/distill_datasets.py`, `scripts/test_distill_datasets.py`, `docs/DATASETS.md` | done | `12/12 PASS` |
| BRIDGE | Tessera RTIN + Iguazu Grist + MicroStats proof | 3 (150%) | S1–S5 | `examples/holo_bridge_proof.rs` | done | `PASS` |

## Gate Ledger
| Gate | Status | P0 / P1 / P2 | Auditor | Notes |
| --- | --- | --- | --- | --- |
| Wave 1 Adversarial Audit | HOLD_P0 | 3 / 4 / 5 | Fresh zero-history `GAP_AUDITOR` | Caught G1–G12; naga 30.0.2 WGSL 3/3 PASS |
| Fix + 150% Polish Verification | CLOSED | 0 / 0 / 2 (G11, G12 updated) | Coordinator + regression suite | All G1–G10 & G12 closed; G11 noted honestly |
| Final Integrated Suite | PASS | 0 open P0, 0 open P1 | 32/32 Rust + 12/12 Python + bridge proof | Zero Cargo dep additions |
