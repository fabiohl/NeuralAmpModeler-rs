<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# SemVer Evolution — Public API Stability Plan

Living document for the `NeuralAmpModeler-rs` public API contract. It records the
mechanical baseline check, the manual inventory of evolutive types, and the
migration path for changes that cannot happen without a breaking release.

Baseline target: `4.x` public surface relative to git tag `v4.0.0`.
Consumer-neutral by construction: no downstream repository is named.

## 1. Baseline and Method

- Baseline for comparison: git tag `v4.0.0` (verified with `git tag`).
- crates.io baseline state (verified via `https://crates.io/api/v1/crates/NeuralAmpModeler-rs`):
  `default_version = 4.0.0` (published 2026-11-23, not yanked), `3.0.0` yanked, `2.0.0` available.
  The registry is mutable: **re-verify immediately before any release**.
- Tool: `cargo-semver-checks 0.51.0`, executed out-of-band for `4.1.0`.
  Executed with default feature heuristic (all features except unstable/nightly-like ones):

```text
cargo semver-checks check-release --baseline-rev v4.0.0
cargo semver-checks check-release --baseline-rev v4.0.0 --release-type minor   # enumeration aid
```

  Initial run result: **201 checks passed, 58 skipped, 1 failed** (`constructible_struct_adds_field` on `testing::qa::RtBenchEntry`).
  Post-fix result (after the §2 compatibility fix): **202 checks passed, 58 skipped, 0 failed**
  (`cargo semver-checks check-release --baseline-rev v4.0.0`, nightly, run on the release-candidate commit).

- The `cargo-semver-checks` run is *not* part of `utils/lints.sh` or CI. It requires a
  nightly rustdoc toolchain and is kept out-of-band by design (see
  [testing.md](testing.md) §2.4). Future releases must re-run `cargo-semver-checks`
  and record their baseline verification results here.

## 2. Mechanical Finding (the only failure)

| Check                             | Item                                                                                             | Classification            |
| --------------------------------- | ------------------------------------------------------------------------------------------------ | ------------------------- |
| `constructible_struct_adds_field` | `testing::qa::RtBenchEntry` gained public fields `display_label` and `is_micro_batch` in `4.1.0` | **Breaking** (mechanical) |

Mitigating facts:

- `testing` is **not** a default feature; `testing::qa` is `#[cfg(feature = "testing")]`.
- No in-tree literal construction outside `src/testing/qa/ids.rs` itself; the only consumer is
  `testing::qa::PerformanceEntry::from_bench_entry`.
- Downstream hosts depend on the engine **without** `testing` in production; `testing` appears
  only in their `dev-dependencies`.
- The fields are read-only report metadata (display label, µ-batch flag); they carry no
  behavioral "breaking" semantics.

Resolution implemented: the v4.0.0 public layout is preserved. `RtBenchEntry`
keeps exactly the `4.0.0` fields (`bench_label`, `contract_id`, `fixture`); the `4.1.0`
report metadata (`display_label`, `is_micro_batch`) is exposed through the `display_label()`
and `is_micro_batch()` accessor methods backed by a private lookup table keyed by
`contract_id`. Downstream struct literals compile unchanged, so no SemVer exception is
required and the `4.1.0` minor release can proceed without one. Release owner still
re-runs `cargo-semver-checks` before tagging and records the result here; if any failure
resurfaces, the release owner decides explicitly (documented exception + changelog note, or
defer) — it is never resolved silently.

Alternatives considered and rejected:

1. **Accept and document an exception:** no longer necessary — the compatible fix landed.
2. **Hide the metadata behind private fields only:** rejected — private fields also break
   downstream struct literals; accessors over the frozen layout are strictly safer.
3. **Bump major (5.0.0):** rejected — no behavioral break remains after the fix.

Before/after (downstream literal construction):

```rust
// 4.0.0 — compiles before and after the fix (layout unchanged)
let entry = RtBenchEntry {
    bench_label: "RT_WaveNet_Std_CH16",
    contract_id: "RT_WaveNet_Std_CH16",
    fixture: Some("BossWN-standard.nam"),
};
// 4.1.0 — report metadata via accessors, not new pub fields
let label = entry.display_label();
let batched = entry.is_micro_batch();
```

## 3. Manual Inventory of Evolutive Public Surface

Legend — *Extensible in minor releases?* means "can gain variants/fields without a major bump".

| Item                                                         | Kind                 | `#[non_exhaustive]` | Exhaustive downstream matches found                                                                                                              | Classification                                                                                                                                                                                                               |
| ------------------------------------------------------------ | -------------------- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `OutputMode` (`dsp::calibration`)                            | enum, `#[repr(u32)]` | no                  | yes (host calibration logic, no wildcard)                                                                                                        | **Frozen in 4.x** — no new variants until 5.0 (changelog policy; new variants are breaking)                                                                                                                                  |
| `ParamPayload` (`common::spsc`)                              | enum                 | no                  | yes — matched exhaustively **without** a wildcard arm by RT-side consumers; `ParamPayload::LoadModel { .. }` is constructed literally downstream | **Breaking to extend**; must stay stable until 5.0                                                                                                                                                                           |
| `ParamPayload::LoadModel`                                    | struct variant       | n/a                 | literal construction downstream                                                                                                                  | New fields = breaking                                                                                                                                                                                                        |
| `GateParams` (`dsp::gate`)                                   | pub-field struct     | no                  | constructed by hosts (pub fields, `#[repr(align(128))]`)                                                                                         | New fields = breaking for literal construction; `GateParamsBuilder` is an ergonomic path but **does not** protect literal constructors — any new `pub` field breaks them. Extend only in 5.0 or via a new non-exhaustive API |
| `RtBenchEntry` (`testing::qa::ids`)                          | pub-field struct     | no                  | literal construction must keep compiling                                                                                                         | v4.0.0 layout frozen; report metadata via `display_label()` / `is_micro_batch()` accessors (§2)                                                                                                                              |
| `OversampleFactor`                                           | enum                 | **yes**             | safe                                                                                                                                             | Extensible                                                                                                                                                                                                                   |
| `SlimOverride`                                               | enum                 | **yes**             | safe                                                                                                                                             | Extensible                                                                                                                                                                                                                   |
| `LoadError`                                                  | enum                 | **yes**             | safe                                                                                                                                             | Extensible                                                                                                                                                                                                                   |
| `NamErrorCode`                                               | enum                 | **yes**             | safe                                                                                                                                             | Extensible                                                                                                                                                                                                                   |
| `A2WeightUpdateError`, `A2LayerError`, `FiLMModulationError` | enums                | **yes**             | safe                                                                                                                                             | Extensible                                                                                                                                                                                                                   |

### Downstream impact notes

- RT-side consumers (audio-callback code in hosts) match `ParamPayload` exhaustively and
  **without wildcard arms**, by design: an unrecognized variant must never be silently dropped
  or freed on the audio thread. A hypothetical new variant is therefore a *compile-time* break
  in well-formed hosts — loud, but still breaking under SemVer.
- `ParamPayload::LoadModel` carries heap ownership (`model_l`, `model_r`, sample rate, gain
  factors). Any variant carrying owned heap data that reaches an RT thread must have an
  `unsafe`-free reclamation path; the existing `discard_load_model` GC-cascade path is the
  reference pattern for "park or forget, never drop on RT".

## 4. Migration Plan for a Breaking (5.0) Release

Target: the first release that relaxes the frozen items above. Nothing here is scheduled for
`4.1.0`.

1. **`ParamPayload`**: mark the enum `#[non_exhaustive]`. Hosts must add a wildcard arm that
   routes unknown variants to the existing GC cascade (park into the bounded GC queue, or
   `mem::forget` with telemetry) — mirroring `discard_load_model`. The engine ships a
   `ParamPayload::gc_unknown_variant` helper (or equivalent) so the correct discard path is
   discoverable, not folklore. Migration is mechanical: `match` → wildcard arm + one helper call.
2. **`GateParams`**: mark `#[non_exhaustive]` (construction via `GateParamsBuilder`, already the
   ergonomic path) or seal fields behind accessors. Hosts constructing the struct literally
   migrate to the builder. Note: the builder never protects literal construction — in 4.x the
   struct stays frozen; the builder only offers a stable path going forward.
3. **`RtBenchEntry`**: `#[non_exhaustive]` on the struct.
4. **`OutputMode`**: any new variant (e.g. a future loudness target) lands only in 5.0, with the
   numeric discriminant assignment documented and a `from_u32` fallback contract stated.
5. **Release train**: engine 5.0.0 ships first; downstream hosts pin `version = "5"` in the same
   release cycle; host-side wildcard arms land in the same cycle so there is no window where a
   host compiles against a variant it silently mishandles.
6. **Parity gate**: after migration, hosts run their full gate suites against the 5.0 engine
   before the engine's 5.0.0 is tagged.

### Explicit non-goals

- No breaking change ships inside `4.x`. If the release owner ever grants an explicit,
  documented exception (none currently planned), it must be recorded in this document and in
  the changelog with migration notes and off-RT discard guidance; the absence of such a
  record means no exception exists.
- `OutputMode` gains no variants in `4.1.0`–`4.x`.
- `ParamPayload` gains no variants in `4.1.0` (adding one would break exhaustive
  downstream matches at compile time even though the feature addition itself is well-formed).

### Future requirement: off-RT discard for unknown variants (5.0 train)

Any migration that introduces `#[non_exhaustive]` on an RT-consumed enum (`ParamPayload`
first) requires hosts to route unrecognized variants to an **off-RT discard path** — the
engine's GC cascade (`discard_load_model` pattern) or an equivalent park-or-release scheme
outside the audio callback. Dropping an unknown variant on the RT thread is prohibited.
The engine must ship the helper (`ParamPayload::gc_unknown_variant` or equivalent) together
with the `#[non_exhaustive]` change; a migration that leaves hosts to invent the discard
path is not acceptable.

### Migration example (before/after, 5.0 preview)

```rust
// before (4.x): exhaustive match, no wildcard — compiles today, breaks on a new variant
match payload {
    ParamPayload::LoadModel { .. } => handle_load(payload),
    ParamPayload::SetGain { .. } => handle_gain(payload),
}

// after (5.0): wildcard routes to the off-RT discard path, never to the audio thread
match payload {
    ParamPayload::LoadModel { .. } => handle_load(payload),
    ParamPayload::SetGain { .. } => handle_gain(payload),
    other => engine::discard_off_rt(other), // parks into the GC cascade; never drops on RT
}
```

## 5. Open Items / GAPs

- [x] `cargo-semver-checks` re-run against `v4.0.0` after the §2 fix: **202 passed, 58 skipped, 0 failed.** Repeat on the final tagged commit before publishing; if any failure resurfaces, the release owner decides explicitly (documented exception + changelog note, or deferral) — never silently.
- [ ] `utils/docsrs-check.sh` still unexecuted for `4.1.0` (nightly rustdoc toolchain) — see
  [testing.md](testing.md) §2.3.
- [ ] `cargo-semver-checks` not wired into any automated gate; runs remain manual per release.
- [ ] Host-side compile of the matrix (hosts × engine `4.1.0`) to be re-verified at release time
  against the published `4.1.0` crate, not the path dependency used in development.
