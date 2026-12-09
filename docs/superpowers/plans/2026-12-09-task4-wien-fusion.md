# Task4 wien_fusion_deeponet Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port Task2's `WIENFusionDeepONet` (fusion-gated WIEN-DeepONet, Task1/Task2 family winner) to Task4 as registry key `wien_fusion_deeponet`, trained in wavelet-coefficient space (Task1 recipe) on the (17,384) body-fitted grid, scored under the golden protocol.

**Architecture:** Per-level SIREN trunks queried on index-mgrids of a Haar J=2 pyramid (`A=(5,96), D2=(5,96), D1=(9,192)`), one shared GELU/LearnableAct branch latent, zero-init cumulative-skip fusion gates modulating every trunk layer. A thin grid-native wrapper owns the Task4 data contract: branch = encoded params (sliced AFTER encode), targets = harmonic-filled DWT coefficients computed on the fly (no disk cache), field output via `idwt2_stack` for eval/model-selection. Index-space Haar is physically principled here: the mesh is a tensor-product body-fitted grid (`cy(i,j)=a(j)+i·s(j)` exact to float32 noise), so index space is the boundary-layer coordinate.

**Tech Stack:** PyTorch (`C:/Users/86177/Anaconda3/envs/pytorch/python.exe`), existing `wavelet_haar.py` (ragged exact-PR Haar + prefactored harmonic fill), no new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-09-task4-wien-fusion-design.md`

## Global Constraints

- Every python invocation uses `/c/Users/86177/Anaconda3/envs/pytorch/python.exe` (bash default python has no torch).
- Code comments in English, brief intent-only — no experiment narrative, no score history in comments.
- Golden-protocol comparability: model selection = unweighted vacuum-masked field MSE on the test split (existing trainer path, unchanged); eval = eval.py RL2E (normalized [0,1], log10 rho/p, vacuum excluded). Allowed train.py/eval.py edits: registration, `--levels`/`--wavelet` args, ctx plumbing, the target-conditioned forward hook, ckpt config fields.
- Data contract: `x [45, 6, 17, 384]` (ch 0:2 grid coords, ch 2:6 params; trainer passes x AFTER `x_norm.encode`, whole 6 channels), `y [45, 4, 17, 384]` encoded (log10 ch 0/3, then min-max; stats train-split, fluid cells only). 36/9 split seed 42. `vac [17,384]` bool from RAW p (already handled by `data_loader.vacuum_mask` before log10).
- Param budget: 1,003,596 with `learnable_act=True` (default), 1,003,564 without. Trunk 0 output dim is `out_dims[0]*basis = 4*32 = 128`, NOT 384 (low band has no subbands).
- User decisions locked: coefficient-domain loss (Task1 recipe, uniform 1/L level weights, NO support masks — fill + all coefficients); J=2; haar default.
- Known-good patterns to reuse exactly: rank-dispatch grid-native interface + `uses_target`/`coef_loss_only` trainer hook (5th-attempt `wien_deeponet`, deleted but pattern proven), non-persistent `vac`/`fill_M` buffers for strict-load-safe rebuild (5th attempt), ckpt config carries `levels`/`wavelet` through `build_model` ctx (7th attempt).
- Long training runs launch from an anchored script (`cd "$(dirname "$0")"` first) — bare command chains die on cwd; before launching, check `nvidia-smi` for orphan python.

## Review Focus

1. **Odd-side Haar padding**: DWT→IDWT on (17,384) must reconstruct exactly (replicate-pad 17→18→crop back), never emit 18 rows. → Task 1 test: roundtrip < 1e-5.
2. **Branch slicing on encoded grid**: the wrapper must read `x[:, 2:, 0, 0]` from the tensor it receives; the trainer encodes the WHOLE 6-channel x first. Slicing before encoding mis-broadcasts 6-ch stats. → Task 2 test: wrapper output equals manual `encode → slice → inner model` composition.
3. **Stats leakage**: coefficient normalization stats must come from the train split only. → Task 2 test: `fit_coeff_stats` uses exactly the tensors passed; trainer passes train split only.
4. **Eval rebuild without vac**: at eval the wrapper is constructed with `vac=None`; strict `load_state_dict` must succeed because `vac`/`fill_M` are non-persistent. → Task 2 test: save/load roundtrip both with and without vac.
5. **Denorm path in the field output**: `predict_bands` denormalizes with the SAME buffers the loss normalizes with; a denorm/permute mismatch shows up as eval MSE >> trainer test MSE. → Task 3 smoke: trainer final test loss ≡ eval MSE recomputation (< 1e-6 relative).

---

### Task 1: Core model — SIREN trunks + branch latent + fusion gates

**Files:**
- Create: `Task4_DoubleCone/model_wien_fusion_deeponet.py`
- Test: `Task4_DoubleCone/test_wien_fusion_deeponet.py` (new; direct-run assert script, Task4 test-file convention — no pytest dependency)

**Interfaces:**
- Consumes: `wavelet_haar.dwt2_stack`, `wavelet_haar.idwt2_stack` (signatures in `Task4_DoubleCone/wavelet_haar.py`).
- Produces (used by Tasks 2–3):
  - `SineLayer(in_features, out_features, is_first=False, omega_0=30.0, learnable_omega=False)` — port verbatim from `Task2_Cylinder/model_wien_deeponet.py:70-97`.
  - `LevelTrunk(in_features, out_features, hidden_features, hidden_layers, first_omega=30.0, hidden_omega=30.0, activation="siren", learnable_omega=False)` — port verbatim minus the GELU ablation branch (YAGNI).
  - `LearnableAct`, `FusionLevelTrunk` (with `forward_with_gates(x, gates)`), `WIENFusionDeepONet` — port verbatim from `Task2_Cylinder/model_wien_fusion_deeponet.py` with the Task4 adaptations below.
  - `WIENDeepONet.__init__(self, branch_dim=4, basis=32, trunk_widths=(194,160,160), trunk_layers=4, wavelet="haar", J=2, use_c2f=False, learnable_omega=False, curriculum=False, grid_shapes=None)` — grid_shapes auto-probed when None (one `dwt2_stack` on a zeros (1,1,17,384) tensor; haar J=2 → `((5,96),(5,96),(9,192))`).
  - `WIENDeepONet.forward(x_branch: (B,4)) -> list[(B,P_l,o_l)]` with `P = (480,480,1728)`, `o = (4,12,12)`; `predict_bands(preds) -> (B,4,17,384)` (denorm + reshape + `idwt2_stack`, coarsest-first Ds, `A=preds[0]`); `predict_field(x_branch)` = `predict_bands(forward(x_branch))`; `level_loss(preds, targets)` uniform 1/L; `load_coeff_stats(stats)`.
  - Class attr `OUT_DIMS = (4,) + (12,) * J` computed in `__init__` (no module-level constant — J varies).

**Task4 adaptations vs the Task2 source (the only deltas):**
- DWT/IDWT via `wavelet_haar` instead of `pytorch_wavelets` (ragged odd sides, size-exact on 17 rows); no `_get_ifm` / `mode` / pywt import.
- No `phys_min`/`phys_span`/`phys_to_norm`/`norm_to_phys`/`query_field` — the y axis is curvilinear, affine mapping invalid (7th-attempt finding).
- No `xmin/xmax/ymin/ymax`, no `c2f_cond` variants (keep hardwired `detach` in the c2f path; default off anyway).
- Docstring: brief intent only (what the model is, the two Task4 adaptations), no history.

- [ ] **Step 1: Write the failing test** — `test_wien_fusion_deeponet.py`, checks 1–5:

```python
# 1. Param budget (lact off = bare base)
m = WIENFusionDeepONet(learnable_act=False)
total = sum(p.numel() for p in m.parameters())
assert total == 1_003_564, total
# trunk params [139032, 139584, 139584], branch 188556, gates 396808
# 2. learnable_act on (default): +32 (20 branch scalars + 12 log_omegas)
assert sum(p.numel() for p in WIENFusionDeepONet().parameters()) == 1_003_596
# 3. Zero-init gates == plain WIEN base (build WIENDeepONet, copy trunk+branch
#    weights, forward both, max|diff| < 1e-5)
# 4. Cumulative-skip wiring: randomize gate weights, gates[l][i] must equal
#    Linear_{l,i}(h_0+...+h_i) and differ from Linear_{l,i}(h_i)
# 5. Forward shapes + predict_field:
preds = m(torch.randn(2, 4))
assert [tuple(p.shape) for p in preds] == [(2,480,4),(2,480,12),(2,1728,12)]
assert m.predict_field(torch.randn(2,4)).shape == (2, 4, 17, 384)
```

- [ ] **Step 2: Run test, verify it fails** — `cd Task4_DoubleCone && /c/Users/86177/Anaconda3/envs/pytorch/python.exe -I test_wien_fusion_deeponet.py` → ModuleNotFoundError (model file absent).

- [ ] **Step 3: Implement the model file** — port from Task2 sources named in Interfaces; include a `__main__` block that runs checks 1–5 quickly (mirrors Task1/2 convention, separate test file stays authoritative).

- [ ] **Step 4: Run test, verify pass** — same command; expected `ALL CHECKS PASSED` for checks 1–5.

- [ ] **Step 5: Commit** — `git add Task4_DoubleCone/model_wien_fusion_deeponet.py Task4_DoubleCone/test_wien_fusion_deeponet.py` + commit "Task4: WIEN-Fusion-DeepONet core — per-level SIREN trunks, fusion gates, haar J=2 pyramid".

### Task 2: Grid-native wrapper — coefficient targets, stats, field head

**Files:**
- Modify: `Task4_DoubleCone/model_wien_fusion_deeponet.py` (append `WienFusionGrid`)
- Test: `Task4_DoubleCone/test_wien_fusion_deeponet.py` (append checks 6–10)

**Interfaces:**
- Consumes: `wavelet_haar.harmonic_fill_operator(vac) -> M (n,n)`, `wavelet_haar.harmonic_fill(y, M, vac) -> y_filled`; Task 1's `WIENFusionDeepONet`, `dwt2_stack`.
- Produces (used by Task 3):
  - `WienFusionGrid(inner: WIENFusionDeepONet, vac: torch.Tensor | None)` — class attrs `uses_target = True`, `coef_loss_only = True`; non-persistent buffers `vac`, `fill_M` when vac given (strict-load safe without them).
  - `forward(x: (B,6,17,384) ENCODED, y: (B,4,17,384) ENCODED | None) -> (B,4,17,384)`: `x_branch = x[:, 2:, 0, 0]`; `field = inner.predict_bands(inner(x_branch))`; when y given, `self.coef_loss = inner.level_loss(preds, self.coef_targets(y))` else `self.coef_loss = None`.
  - `coef_targets(y) -> list[(B,P_l,o_l)]`: `harmonic_fill(y, fill_M, vac)` → `dwt2_stack(filled, J, wavelet)` → flatten coarsest-first (`A` then `Ds[0]` D2, `Ds[1]` D1) as `(B,H,W,K,C)→(B,P,o)` matching Task1's permute — normalize by `inner.coef_mean/coef_maxx`.
  - `fit_coeff_stats(y_train_enc: (N,4,17,384)) -> self`: one no-grad pass — fill → DWT → per-level mean / max-abs over dims (0,1) → `inner.load_coeff_stats`; clamp max-abs min 1e-8. Trainer calls this ONCE on the train split before epoch 0.
  - Property `m` → `inner` (convention the trainer already uses: `inner = getattr(model, 'm', model)`).

- [ ] **Step 1: Write failing tests** — checks 6–10:

```python
# 6. Fill correctness: synthetic (2,4,17,384) random fluid values, a fixed
#    vac mask; harmonic_fill output at vac cells == independent Jacobi solve
#    (port Task1's iterative harmonic_fill as the test-local reference,
#    tol 1e-4), fluid cells unchanged.
# 7. Stats: after fit_coeff_stats(train_y), normalize(train_y) per level has
#    max-abs <= 1.0 exactly on the fitted set; denorm(norm(x)) == x to 1e-6.
# 8. Wrapper composition: WienFusionGrid(m, vac)(x_enc).field equals
#    m.predict_field(x_norm-style manual: x_enc[:, 2:, 0, 0]) — pins the
#    slice-after-encode contract.
# 9. coef_loss: with y given, finite scalar > 0; zero-init-gate grads alive
#    (no dead fusion_gates params after backward).
# 10. state_dict roundtrip: save wrapper built WITH vac, load into wrapper
#     built with vac=None, strict=True succeeds; predictions identical.
```

- [ ] **Step 2: Run, verify fail** — same command; AttributeError/ImportError on `WienFusionGrid`.

- [ ] **Step 3: Implement `WienFusionGrid`** — as in Interfaces. One intent-only comment on the encode-order contract ("expects x already encoded; branch = ch 2: of the encoded grid").

- [ ] **Step 4: Run, verify pass** — checks 1–10 all pass.

- [ ] **Step 5: Commit** — "Task4: WienFusionGrid — on-the-fly coefficient targets, train-split stats, field head".

### Task 3: Wire into train.py / eval.py, smoke equivalence

**Files:**
- Modify: `Task4_DoubleCone/train.py` (import + choices + args + build_model + ctx + grid-native set + target hook + ckpt config)
- Modify: `Task4_DoubleCone/eval.py:14,35` (choices + grid-native set) and the `build_model` ctx call (pass `levels`/`wavelet` from ckpt cfg)
- Modify: `Task4_DoubleCone/param_count.py` (names list)
- Modify: `Task4_DoubleCone/README.md` (model list, one line)

**Interfaces:**
- Consumes: Task 2's `WienFusionGrid`; existing `ctx`/`build_model(model_name, use_fourier, ctx)` plumbing; `vac` already returned by `get_dataloader_and_stats`.
- Produces: CLI `--model wien_fusion_deeponet --levels {2,3,4} (default 2) --wavelet {haar,db2,db4} (default haar)`; ckpt `config` gains `levels`, `wavelet`; `build_model` branch:

```python
elif model_name == 'wien_fusion_deeponet':
    J = (ctx or {}).get('levels', 2)
    wave = (ctx or {}).get('wavelet', 'haar')
    inner = WIENFusionDeepONet(branch_dim=npar, wavelet=wave, J=J,
                               use_c2f=False, learnable_act=True)
    return WienFusionGrid(inner, (ctx or {}).get('vac'))
```

- Trainer hook (5th-attempt pattern, restored): inside the batch loop `out_enc = model(x_enc, y_enc) if getattr(model, 'uses_target', False) else model(x_enc)`; then `loss = model.coef_loss` when `getattr(model, 'coef_loss_only', False)` else the existing weighted-MSE block. After model construction: `if getattr(model, 'uses_target', False): model.fit_coeff_stats(y_norm.encode(torch.cat([y for _, y in train_loader])))` — the loader yields RAW y (encoding happens inside the batch loop), so encode BEFORE fitting stats; train split only, eval tensors never enter. Test-loss path unchanged (`model(x_enc_test)` → field).
- `grid_native = {'wien_fusion_deeponet'}`: NOT in `coord_models` (no GridAdapter), but in `fourierless` (both train.py and eval.py).

- [ ] **Step 1: Smoke run fails first** — `python -I train.py --model wien_fusion_deeponet --epochs 3` → argparse error (choice absent). This is the wiring's failing test.

- [ ] **Step 2: Implement the wiring** — as in Interfaces. Keep `--levels`/`--wavelet` generic names (7th-attempt convention).

- [ ] **Step 3: 3-epoch smoke + metric equivalence** —
  `T4_SAVE_DIR=output/wien_fusion_smoke python -I train.py --model wien_fusion_deeponet --epochs 3 --best_after 0`
  then `python -I eval.py --model wien_fusion_deeponet --checkpoint output/wien_fusion_smoke/best_model.pth --output_dir output/wien_fusion_smoke`.
  Expected: training runs (4 steps/epoch), best model saved, eval MSE from eval_results.txt == trainer's final test loss to <1e-6 relative (Review Focus 5).

- [ ] **Step 4: Full test file re-run** — checks 1–10 pass.

- [ ] **Step 5: Commit** — "Task4: wire wien_fusion_deeponet into train/eval (+levels/wavelet knobs, target-conditioned loss hook)".

### Task 4: Golden run, score, report

**Files:**
- Create: `Task4_DoubleCone/run_wien_fusion.sh` (anchored launcher: `cd "$(dirname "$0")"`, then train + eval; gitignored outputs under `output/wien_fusion_deeponet/`)
- No registry changes.

**Interfaces:** Consumes Task 3's CLI. Produces: `output/wien_fusion_deeponet/{best_model.pth, eval_results.txt, train.log}`.

- [ ] **Step 1: Pre-flight** — `nvidia-smi` for orphan python (kill via `taskkill` if found, with user confirmation); confirm `~10–15 min` budget on the 4GB card.

- [ ] **Step 2: Golden 2500ep seed 42** — launch anchored script in background; verify per-epoch loss decreasing and coef_loss finite mid-run.

- [ ] **Step 3: Eval + comparison** — eval.py on the golden ckpt; report RL2E / RL2E(p) vs `hyperdeeponet_relog 0.1425`, `wien_scale_cps_energy 0.1464`, plateau 0.133–0.146. Single-run differences < 0.015 are NOT claims (noise line).

- [ ] **Step 4: Multi-seed (conditional)** — if seed-42 RL2E within 0.015 of baseline: seeds 43/44 (`--seed`), report mean±std like the family convention; else report and stop for user decision.

- [ ] **Step 5: Commit** — plan/spec docs + launcher: "Task4: wien_fusion golden-run launcher + docs" (results live in gitignored output/, report in conversation + memory).

## Self-Review

- Spec coverage: wavelet approach (Task 1 backend), J=2/haar defaults (Task 1 + Task 3 knobs), Task1-faithful coef loss fill+unmasked (Task 2), on-the-fly stats no disk cache (Task 2), grid-native interface (Task 2), wiring (Task 3), verification ladder incl. multi-seed (Tasks 3–4). User decisions and my calls from the spec all map to tasks. ✓
- Step scan: no TBDs; port steps reference exact Task2 line ranges instead of transcribing bodies. ✓
- Type consistency: `WienFusionGrid(inner, vac)` / `fit_coeff_stats(y_train_enc)` / `coef_loss` names consistent across Tasks 2–3; `build_model` ctx keys (`levels`, `wavelet`, `vac`, `n_param`) consistent. ✓
- Review Focus: all five lines have owning-task tests. ✓
- Proportion: plan ≈ spec length; code blocks are asserts/signatures only. ✓
