# Parking Lot (Deferred / Non-Verified / Killed Bets)

- Live bulk download of multi-GB external datasets (`gvecchio/MatSynth`, `Digital Rocks Portal`, `Cornell ctcloth`) is intentionally **not** run inside this repo/session; `scripts/distill_datasets.py` + `docs/DATASETS.md` provide exact zero-bloat offline pipelines tested on deterministic synthetic ground truths.
- Updating `fp-engine`'s dirty working tree `Cargo.lock` pin from `matsynth` to `mapsynth` is deferred so we don't clobber active edits from another thread.
