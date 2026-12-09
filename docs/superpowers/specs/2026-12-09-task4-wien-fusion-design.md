# Task4 wien_fusion_deeponet Port — Design

**Date:** 2026-12-09
**Source model:** `Task2_Cylinder/model_wien_fusion_deeponet.py` (the aligned-defaults
version: haar, J=2, noc2f, model-level learnable_act, zero-init cumulative-skip gates;
Task1 score 0.01641 — best of the WIEN family)

## Intent

Port the Task1/Task2 winner `wien_fusion_deeponet` to Task4 (registry key
`wien_fusion_deeponet`) and score it under the golden protocol. Scientific question:
does the fusion gates' layerwise theta->trunk pathway help Task4's few-sample
interpolation plateau (all single models land at RL2E 0.133–0.146; identified
failure mode is theta-generalization from 36 train samples, exactly what fusion
injects). The 7th Task4 attempt (plain SIREN WIEN, no fusion) was deleted before
ever getting a golden run — the SIREN line on Task4 is unfinished business.

## Ground: the "unstructured" grid is a structured body-fitted tensor grid

Measured, not assumed:

- x axis: all 384 columns share one coordinate vector, spacing exactly uniform
  (0.00% variation).
- y axis: `cy(i,j) = a(j) + i*s(j)` holds to 1.5e-8 (float32 noise). Row 0 lies on
  the body profile `a(j)`; each column marches uniformly with stretch `s(j)` in
  [0, 0.0046].
- Consequence: index space IS the boundary-layer coordinate system. An index-space
  Haar wavelet has physically sensible (body-aligned, warped-quad) support — the
  classic reason body-fitted meshes exist.

## Approaches considered (wavelet-on-mesh)

1. **Lifting-scheme wavelets on the mesh coordinates** — dropped: the mesh is
   near-tensor-product, so index space already provides the natural coordinate;
   days of work for no expected gain over 17 rows.
2. **Resample to uniform Cartesian + physical-space DWT** — dropped: bakes 17-row
   interpolation error into the representation before training, smears
   body-aligned features, double-resampling for the on-mesh metric.
3. **Index-space ragged Haar on (17,384)** (Task4's `wavelet_haar.py`: exact-PR
   fast path, odd-side replicate padding, per-level shapes
   `A_j = ceil(A_{j-1}/2)`) — **picked**. Evidence converges on Haar from three
   sides: Task4 6th-attempt sweep (haar 0.1464 << db2 0.1643 < db4 0.1808),
   Task1 fusion optimum (db4 hurts fusion), Task2 default.

## User decisions (2026-12-09)

- **Loss space: Task1-faithful coefficient domain.** Per-level MSE on
  train-stat-normalized coefficients, uniform 1/L level weights. Not field-space,
  not hybrid.
- **Depth: J=2.** Bands (coarse->fine) `A=(5,96)`, `D_2=(5,96)`, `D_1=(9,192)` —
  3 levels, exactly the Task2 wien_fusion structure (trunk widths
  (194,160,160)), ported 1:1.

## Design

### New file `Task4_DoubleCone/model_wien_fusion_deeponet.py`

- `WIENDeepONet` base, Task4 flavor, ported from Task2 minus the affine
  phys<->[-1,1] mapping (invalid on the curvilinear y axis — 7th-attempt finding;
  trunk query grids are normalized index mgrids of the band shapes, measured from
  one real DWT at init, not hardcoded tables).
- `WIENFusionDeepONet(WIENDeepONet)`: `FusionLevelTrunk` (SineLayer stack with
  `forward_with_gates`, `h * (1+g)` after every non-final layer), `LearnableAct`
  branch activations, zero-init gate projections from the CUMULATIVE branch
  hidden states — ported verbatim from Task2.
- DWT/IDWT backend: `wavelet_haar.py` (`dwt2_stack`/`idwt2_stack`, haar fast
  path default; db2/db4 route through pytorch_wavelets for optional sweeps).
- Grid-native forward (5th/7th-attempt pattern): dispatches on input rank —
  `forward(x[B,2+P,17,384], y=None)` -> field `[B,4,17,384]` via IDWT of the
  denormalized coefficient predictions; branch input = `x[:, 2:, 0, 0]` (the
  trainer passes already-encoded grids — slice AFTER encode, never before).
- Coefficient targets computed ON THE FLY from `y` (no disk cache): harmonic fill
  (prefactored `harmonic_fill_operator(vac)` via ctx, non-persistent buffer ->
  strict-load safe) -> `dwt2_stack` -> normalize by train-split stats -> exposed
  as `self.coef_loss` (masked-mean, denominator clamped). Stats computed once at
  trainer startup from the train split (36 samples, seconds) — eliminates the
  cache-row/consolidate pitfalls entirely.
- **Task1-faithful masking choice: fill + ALL coefficients trained** (no support
  masks). The 7th-attempt support-mask protocol is the documented fallback
  ablation if near-body artifacts appear; `support_masks` already exists in
  `wavelet_haar.py`.
- Params: branch_dim=4, basis 32, branch_hidden 192 x4 layers, trunk_layers 4,
  lact on (trunk omegas learnable via the lact flag, as in Task2) ->
  **1,003,596** (~1.00M family budget). use_c2f exists in the class (hardwired
  detach) but defaults False (Task1/Task2 optimum).

### Wiring (minimal, pattern precedented)

- `train.py`: import + `wien_fusion_deeponet` choice + `build_model` branch
  (passes `ctx={'n_param', 'vac'}`); trainer loop: `uses_target` models get
  `(x_enc, y_enc)` and train on `model.coef_loss`; test loss path unchanged
  (field MSE, vacuum-masked — same as eval). Model NOT wrapped in GridAdapter.
- `eval.py`: add to choices + the same grid-native set that skips GridAdapter;
  zero other changes.
- `test_wien_fusion_deeponet.py` (new, Task4 test-file convention): param count
  assert, zero-init-gates == plain WIEN, cumulative-skip wiring, forward /
  predict_field shapes on (17,384), fill+DWT round-trip, coef_loss path, short
  CPU/GPU smoke.

### Verification ladder

1. Self-tests green.
2. 3-epoch smoke: trainer test MSE == eval MSE recomputation (metric-path
   equivalence).
3. Golden 2500ep seed 42 (~10–15 min on the 4GB card) -> RL2E vs
   hyperdeeponet_relog 0.1425 (single-seed) and plateau 0.133–0.146.
4. If within noise (<0.015), seeds 43/44 for a mean — Task4 convention
   (differences below the noise line are not claims).

## Non-goals

No c2f cascade, no curriculum, no ensemble, no edits to other models, no changes
to the shared golden trainer beyond the target-conditioned hook that already
existed for the 5th attempt.

## Honest expectation

Prior Task4 evidence says architecture changes inside the plateau rarely move
RL2E beyond ±0.01. The port is worth scoring because (a) the 7th-attempt SIREN
base never got its golden run, (b) fusion gates are the one mechanism aimed at
the diagnosed failure mode (theta interpolation), and (c) J=2/haar keeps every
band physically meaningful on the 17-row mesh.
