"""
WIEN-DeepONet for Task2 (cylinder flow), ported from the Task1 airfoil
implementation (see Task1_Airfoil/model_wien_deeponet.py for the full WIEN
recipe: wavelet-coefficient-space training, per-level SIREN trunks with a
~4x parameter ladder, one shared GELU branch latent, optional c2f cascade
and symmetric curriculum). Differences mandated by the Task2 data protocol:

- Grid 128x192 (not 128x128). Wavelet is HAAR (exact halving, filter
  length 2): band shapes (16,24)x4 levels coarse->fine, no boundary growth,
  IDWT needs no crop (unlike db4 on odd band rows in the Task4 port).
- Branch input is the 2 scalar flow parameters (Kn, Ma), not Task1's
  674-d geometry code. The freed budget goes into the trunks: widths
  (38, 65, 170, 391) keep the ~4x ladder at 1,008,026 params with the
  full c2f cascade (1,001,034 with use_c2f=False).
- Physical domain x in [-3, 5.5], y in [-3, 3]: the shared Cartesian grid
  is uniform, so Task1's affine phys <-> [-1,1] mapping applies directly.
- rho is stored as log10; the whole pipeline (fill, DWT, coefficient
  normalization, loss) runs in the train-normalized [0,1] space where rho
  lives in log10 space (Task4-validated protocol). denormalize() at eval
  inverts the transform.
- Cylinder-interior cells (~1.5%) are harmonic-filled before the DWT so
  the solid-body zeros do not inject artificial high frequencies (Task1
  protocol); eval metrics exclude interior points (Task2 mask protocol).
- c2f conditioning defaults to "detach": Task1's investigated terminal
  configuration (stable; plain c2f can ignite via cross-level gradient
  gain growth, see Task1 probe_wien_grad).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse

# Haar/J=3 on 128x192: exact halving (both dims divisible by 8), coarse->fine.
LEVEL_SHAPES_192_HAAR = ((16, 24), (16, 24), (32, 48), (64, 96))
# db4/J=3/symmetric on 128x192 (boundary growth, measured with one DWT):
# IDWT reconstructs exactly 128x192 -- no crop needed (both dims even).
LEVEL_SHAPES_192_DB4 = ((22, 30), (22, 30), (37, 53), (67, 99))
# db2/db6/J=3/symmetric on 128x192 (boundary growth, measured with one DWT).
LEVEL_SHAPES_192_DB2 = ((18, 26), (18, 26), (34, 50), (65, 97))
LEVEL_SHAPES_192_DB6 = ((25, 33), (25, 33), (40, 56), (69, 101))
EXPECTED_SHAPES = {"haar": LEVEL_SHAPES_192_HAAR, "db2": LEVEL_SHAPES_192_DB2,
                   "db4": LEVEL_SHAPES_192_DB4, "db6": LEVEL_SHAPES_192_DB6}
# J=2 on 128x192 (coarse->fine, measured with one DWT; IDWT size-exact):
# LL2 is the J=3 second-coarsest shape, so the two coarsest J=2 bands share it.
LEVEL_SHAPES_192_HAAR_J2 = ((32, 48), (32, 48), (64, 96))
LEVEL_SHAPES_192_DB2_J2 = ((34, 50), (34, 50), (65, 97))
LEVEL_SHAPES_192_DB4_J2 = ((37, 53), (37, 53), (67, 99))
LEVEL_SHAPES_192_DB6_J2 = ((40, 56), (40, 56), (69, 101))
EXPECTED_SHAPES_J2 = {"haar": LEVEL_SHAPES_192_HAAR_J2,
                      "db2": LEVEL_SHAPES_192_DB2_J2,
                      "db4": LEVEL_SHAPES_192_DB4_J2,
                      "db6": LEVEL_SHAPES_192_DB6_J2}
# Coefficients per query point per level: low = C, high = 3 subbands x C.
# (4,) + (12,) * J; OUT_DIMS below is the J=3 instance, kept for imports.
OUT_DIMS = (4, 12, 12, 12)


def get_mgrid(shape):
    """Flattened (x, y) grid in [-1, 1] matching a coefficient shape
    (source: INC4Sci base_models.get_mgrid)."""
    ty = torch.linspace(-1, 1, shape[0])
    tx = torch.linspace(-1, 1, shape[1])
    my, mx = torch.meshgrid(ty, tx, indexing="ij")
    return torch.stack([mx, my], dim=-1).reshape(-1, 2)  # (P, 2), row-major


class SineLayer(nn.Module):
    """SIREN layer with the original initialization scheme.

    is_first: U(-1/in, 1/in); otherwise U(-sqrt(6/in)/w0, sqrt(6/in)/w0).

    learnable_omega: omega is a positive learnable scalar exp(log_omega)
    initialized at omega_0 (on Task1 the full c2f model diverged at epoch
    ~575 with this knob -- kept off by default).
    """

    def __init__(self, in_features, out_features, is_first=False, omega_0=30.0,
                 learnable_omega=False):
        super().__init__()
        self.learnable_omega = learnable_omega
        self.omega_0 = omega_0
        if learnable_omega:
            self.log_omega = nn.Parameter(torch.tensor(math.log(omega_0)))
        self.linear = nn.Linear(in_features, out_features, bias=True)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1.0 / in_features, 1.0 / in_features)
            else:
                bound = math.sqrt(6.0 / in_features) / omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        omega = torch.exp(self.log_omega) if self.learnable_omega else self.omega_0
        return torch.sin(omega * self.linear(x))


class LevelTrunk(nn.Module):
    """Per-level trunk: `hidden_layers` SineLayers + linear output with the
    SIREN final init; or (ablation) the same stack with GELU activations and
    PyTorch-default init. Both variants have identical parameter counts."""

    def __init__(self, in_features, out_features, hidden_features, hidden_layers,
                 first_omega=30.0, hidden_omega=30.0, activation="siren",
                 learnable_omega=False):
        super().__init__()
        if activation == "gelu":
            dims = [in_features] + [hidden_features] * hidden_layers + [out_features]
            layers = []
            for i in range(len(dims) - 2):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                layers.append(nn.GELU())
            layers.append(nn.Linear(dims[-2], dims[-1]))
        else:
            layers = [SineLayer(in_features, hidden_features, is_first=True,
                                omega_0=first_omega,
                                learnable_omega=learnable_omega)]
            for _ in range(hidden_layers - 1):
                layers.append(SineLayer(hidden_features, hidden_features,
                                        is_first=False, omega_0=hidden_omega,
                                        learnable_omega=learnable_omega))
            final = nn.Linear(hidden_features, out_features)
            with torch.no_grad():
                bound = math.sqrt(6.0 / hidden_features) / hidden_omega
                final.weight.uniform_(-bound, bound)
            layers.append(final)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class WIENDeepONet(nn.Module):
    """Shared-branch multi-scale DeepONet in wavelet-coefficient space.

    forward(x_branch) -> per-level normalized coefficient predictions
        preds[l] of shape (B, P_l, o_l).
    predict_field(x_branch) -> denormalized IDWT reconstruction
        (B, 4, 128, 192) in the [0,1] train-normalized space (rho channel
        in log10 space), cylinder interior filled.
    """

    def __init__(self, branch_dim=2, basis=32, trunk_widths=(38, 65, 170, 391),
                 trunk_layers=4, wavelet="haar", J=3, mode="symmetric",
                 grid_shapes=LEVEL_SHAPES_192_HAAR, first_omega=30.0,
                 hidden_omega=30.0, branch_hidden=192, branch_layers=4,
                 activation="siren", use_c2f=True, learnable_omega=False,
                 curriculum=False, curriculum_r_max=4.0, c2f_cond="detach",
                 xmin=-3.0, xmax=5.5, ymin=-3.0, ymax=3.0):
        super().__init__()
        assert len(trunk_widths) == J + 1
        assert c2f_cond in ("plain", "scale", "tanh", "detach")
        self.J = J
        self.n_levels = J + 1
        self.basis = basis
        self.first_omega = first_omega
        self.c2f_cond = c2f_cond
        self.out_dims = (4,) + (12,) * J  # low band C, high bands 3 subbands x C
        # Curriculum (optional): per-level coefficient-loss weights glide
        # from coarse-heavy (w_l ~ r^(3-l)) at progress=0 to uniform at
        # progress=0.5 to fine-heavy (mirror) at progress=1.
        self.curriculum = curriculum
        self.curriculum_r_max = curriculum_r_max
        self.wavelet_cfg = dict(wave=wavelet, J=J, mode=mode)
        self.grid_shapes = tuple(tuple(s) for s in grid_shapes)

        # --- physical <-> normalized coordinate mapping (Task2 domain) ---
        self.register_buffer("phys_min", torch.tensor([xmin, ymin]))
        self.register_buffer("phys_span", torch.tensor(
            [xmax - xmin, ymax - ymin]))

        # --- trunks, one per level, ~4x param ladder coarse->fine ---
        # use_c2f=False (ablation): coords only, no coarse-estimate input
        in_dims = [2]
        for l in range(1, self.n_levels):
            in_dims.append(2 + self.out_dims[l - 1] if use_c2f else 2)
        self.use_c2f = use_c2f
        self.trunks = nn.ModuleList([
            LevelTrunk(in_dims[l], self.out_dims[l] * basis, trunk_widths[l],
                       trunk_layers, first_omega, hidden_omega, activation,
                       learnable_omega=learnable_omega)
            for l in range(self.n_levels)
        ])

        # --- shared branch (GELU MLP): ONE latent code for all trunks ---
        o_max = max(self.out_dims)
        assert all(o_max % o == 0 for o in self.out_dims)
        branch_out = o_max * (self.basis + 1)  # 12 weight rows + 12 biases
        dims = [branch_dim] + [branch_hidden] * branch_layers + [branch_out]
        acts = [nn.GELU()] * (len(dims) - 2)
        self.branch_net = nn.Sequential(*[
            m for pair in zip(
                [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)],
                acts + [nn.Identity()]) for m in pair])

        # --- per-level query grids (constants, saved in state_dict) ---
        for l, sh in enumerate(self.grid_shapes):
            self.register_buffer(f"grid_{l}", get_mgrid(sh))

        # --- coefficient normalization buffers (train-set stats, filled by
        #     load_coeff_stats; restored from checkpoint at eval time) ---
        self.register_buffer("coef_mean", torch.zeros(self.n_levels, o_max))
        self.register_buffer("coef_maxx", torch.ones(self.n_levels, o_max))

        # lazy per-device IDWT (never a submodule: keep filters out of the
        # optimizer / state_dict)
        self._ifm_cache = {}

    # ------------------------------------------------------------------ #
    def load_coeff_stats(self, cache):
        """Copy train-set coefficient normalization stats into the buffers."""
        for l in range(self.n_levels):
            o = self.out_dims[l]
            self.coef_mean[l, :o] = cache["mean"][l]
            self.coef_maxx[l, :o] = cache["maxx"][l]

    # --- coordinate mapping ------------------------------------------ #
    def phys_to_norm(self, xy):
        """Physical coordinates (..., 2) -> normalized [-1, 1]^2."""
        return (xy - self.phys_min) / self.phys_span * 2.0 - 1.0

    def norm_to_phys(self, uv):
        """Normalized coordinates (..., 2) -> physical Task2 domain."""
        return (uv + 1.0) / 2.0 * self.phys_span + self.phys_min

    def _branch_slices(self, x_branch):
        """One shared latent: (B, o_max, basis) weights + (B, o_max) bias."""
        B = x_branch.shape[0]
        out = self.branch_net(x_branch)
        o_max = max(self.out_dims)
        w = out[:, :o_max * self.basis].view(B, 1, o_max, self.basis)
        b = out[:, o_max * self.basis:].view(B, 1, o_max)
        return [(w[:, :, :o], b[:, :, :o]) for o in self.out_dims]

    def _cond_in(self, cond):
        """Coarse-level conditioning transform before the first SineLayer
        of the next trunk (see c2f_cond in __init__)."""
        if self.c2f_cond == "scale":
            return cond * (3.0 / self.first_omega)
        if self.c2f_cond == "tanh":
            return torch.tanh(cond)
        if self.c2f_cond == "detach":
            # keep the conditioning VALUE (c2f at inference), cut the
            # cross-level gradient path entirely (Task1 terminal config)
            return cond.detach()
        return cond

    def forward(self, x_branch):
        """Per-level normalized coefficient predictions at each level's grid.

        x_branch: (B, 2). Returns list preds[l] of shape (B, P_l, o_l).
        """
        B = x_branch.shape[0]
        slices = self._branch_slices(x_branch)
        preds_own = [None] * self.n_levels
        if not self.use_c2f:  # ablation: each trunk sees only its own coords
            for l in range(self.n_levels):
                w, b = slices[l]
                o = self.out_dims[l]
                grid = getattr(self, f"grid_{l}")
                t = self.trunks[l](grid.unsqueeze(0).expand(B, -1, -1))
                preds_own[l] = (t.view(B, t.shape[1], o, self.basis) * w).sum(-1) + b
            return preds_own
        coarse = None  # level l-1 predictions at grids g = l..L-1
        for l in range(self.n_levels):
            w, b = slices[l]
            o = self.out_dims[l]
            new_coarse = []
            for g in range(l, self.n_levels):
                grid = getattr(self, f"grid_{g}")  # (P_g, 2)
                if l == 0:
                    inp = grid.unsqueeze(0).expand(B, -1, -1)
                else:
                    inp = torch.cat(
                        [grid.unsqueeze(0).expand(B, -1, -1),
                         self._cond_in(coarse[g - l + 1])],
                        dim=-1)
                t = self.trunks[l](inp)  # (B, P_g, o*basis)
                pred = (t.view(B, t.shape[1], o, self.basis) * w).sum(-1) + b
                new_coarse.append(pred)  # (B, P_g, o)
            preds_own[l] = new_coarse[0]
            coarse = new_coarse
        return preds_own

    def level_loss(self, preds, targets, progress=1.0):
        """Weighted MSE over the per-level normalized coefficients.

        With curriculum the weights follow a symmetric coarse-to-fine
        evolution (r glides R_max -> 1 -> 1/R_max, symmetric about 0.5);
        without it, uniform 1/L. Always normalized to sum 1.
        """
        L = self.n_levels
        if self.curriculum:
            p = min(max(float(progress), 0.0), 1.0)
            r = self.curriculum_r_max ** (1.0 - 2.0 * p)
            w = torch.tensor([r ** (3 - l) for l in range(L)],
                             device=preds[0].device)
            w = w / w.sum()
        else:
            w = torch.full((L,), 1.0 / L, device=preds[0].device)
        return sum(w[l] * F.mse_loss(preds[l], targets[l]) for l in range(L))

    def _denorm(self, pred, l):
        o = self.out_dims[l]
        return (pred * self.coef_maxx[l, :o].view(1, 1, o)
                + self.coef_mean[l, :o].view(1, 1, o))

    def _get_ifm(self, device):
        key = str(device)
        if key not in self._ifm_cache:
            self._ifm_cache[key] = DWTInverse(
                wave=self.wavelet_cfg["wave"], mode=self.wavelet_cfg["mode"]
            ).to(device)
        return self._ifm_cache[key]

    def predict_field(self, x_branch):
        """Reconstruct the flow field from predicted coefficients via IDWT.

        Returns (B, 4, 128, 192) in the [0,1] train-normalized space (rho
        in log10 space), cylinder interior harmonic-filled. Haar IDWT on
        128x192 is size-exact: no crop needed.
        """
        B = x_branch.shape[0]
        preds = self.forward(x_branch)

        def to_band(l):
            d = self._denorm(preds[l], l)  # (B, P, o)
            h, wd = self.grid_shapes[l]
            if l == 0:  # (B, H, W, C) -> (B, C, H, W)
                return d.view(B, h, wd, 4).permute(0, 3, 1, 2)
            # (B, H, W, K, C) -> (B, C, K, H, W)
            return d.view(B, h, wd, 3, 4).permute(0, 4, 3, 1, 2)

        Yl = to_band(0)
        # model levels 1..J are coarse->fine; pytorch_wavelets Yh is fine->coarse
        Yh = [to_band(l) for l in range(self.J, 0, -1)]
        return self._get_ifm(x_branch.device)((Yl, Yh))

    def query_field(self, x_branch, phys_xy):
        """Flow-field values at arbitrary physical coordinates.

        phys_xy: (..., 2) tensor in the Task2 physical domain (a plain
        (Q, 2) tensor; per-sample batched queries are not supported --
        loop over samples instead). The IDWT is a
        global operator, so a point query = full-field reconstruction +
        bilinear interpolation at the normalized location of phys_xy.
        """
        field = self.predict_field(x_branch)  # (B, 4, H, W), grid [-1,1]
        assert phys_xy.dim() <= 2, \
            "query_field takes a (Q, 2) tensor; loop per sample for batches"
        B = field.shape[0]
        uv = self.phys_to_norm(phys_xy)       # (..., 2)
        flat = uv.reshape(1, -1, 2).expand(B, -1, -1)  # (B, Q, 2)
        grid = flat.unsqueeze(2)              # (B, Q, 1, 2); x = width index
        vals = F.grid_sample(field, grid, mode="bilinear", align_corners=True)
        vals = vals.squeeze(2)                # (B, 4, Q)
        if B == 1:
            return vals[0].T.reshape(*uv.shape[:-1], 4)
        return vals.permute(0, 2, 1).reshape(B, *uv.shape[:-1], 4)


# ---------------------------------------------------------------------- #
# Data pipeline: harmonic fill + DWT + train-set coefficient statistics  #
# ---------------------------------------------------------------------- #

def harmonic_fill(fields, fluid, n_iter=500, tol=1e-9):
    """Fill non-fluid cells by solving Laplace's equation with the fluid
    values as Dirichlet boundary (Jacobi iterations, batched).

    fields: (N, C, H, W); fluid: (N, 1, H, W) bool, True = keep.
    """
    f = fields.clone()
    body = ~fluid
    if not body.any():
        return f
    m = fluid.to(f.dtype)
    mean_v = (f * m).sum(dim=(2, 3), keepdim=True) / m.sum(dim=(2, 3), keepdim=True)
    f = torch.where(fluid, f, mean_v)  # flat init at the fluid mean
    k = torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]],
                     device=f.device).view(1, 1, 3, 3)
    kc = k.expand(f.shape[1], 1, 3, 3)  # per-channel (grouped) kernel
    ones = torch.ones_like(m)           # (N, 1, H, W), broadcasts over C
    for _ in range(n_iter):
        nb_sum = F.conv2d(f, kc, padding=1, groups=f.shape[1])
        nb_cnt = F.conv2d(ones, k, padding=1)
        new = torch.where(fluid, f, nb_sum / nb_cnt)
        res = (new - f).abs().max()
        f = new
        if res < tol:
            break
    return f


def build_or_load_coef_cache(data_path, cache_path, wavelet="haar", J=3,
                             mode="symmetric", device=None):
    """Harmonic-fill + DWT the train-normalized fields, compute per-(level,
    channel[, subband]) mean / max-abs statistics over the TRAIN split, and
    cache the normalized flattened targets.

    Must reproduce the train.py pipeline exactly (same seed-42 split, same
    train-only [0,1] normalization), so the cache is valid for training.
    Samples are processed in slabs: the full 2400-sample dataset does not
    fit a 4GB GPU in one piece (fields + fill temporaries + DWT bands).
    """
    import os
    if cache_path is not None and os.path.exists(cache_path):
        try:
            cache = torch.load(cache_path, map_location="cpu", weights_only=True)
            fresh = (cache.get("wavelet_cfg") == dict(wave=wavelet, J=J, mode=mode)
                     and cache.get("data_path") == os.path.abspath(data_path)
                     and cache.get("data_size") == os.path.getsize(data_path)
                     and cache.get("data_mtime") == os.path.getmtime(data_path))
        except Exception:
            print("Coefficient cache unreadable (truncated save?) -- rebuilding.")
            fresh = False
        if fresh:
            print(f"Loaded coefficient cache: {cache_path}")
            return cache
        print("Coefficient cache metadata mismatch -- rebuilding.")

    from torch.utils.data import random_split
    from data_loader import CylinderDataset

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = CylinderDataset(data_path, mode="grid")
    train_size = int(0.8 * len(ds))
    sub_train, _ = random_split(ds, [train_size, len(ds) - train_size],
                                generator=torch.Generator().manual_seed(42))
    ds.fit_train_normalizer(sub_train.indices)  # same [0,1] space as training
    train_idx = torch.tensor(sub_train.indices)
    N, H, W = ds.n_samples, ds.H, ds.W

    # Band shapes from one dummy decomposition (fails fast on a wavelet
    # config whose band shapes are not the hardcoded Haar ones, BEFORE the
    # expensive fill), then preallocate CPU target storage.
    dwt = DWTForward(J=J, wave=wavelet, mode=mode).to(device)
    with torch.no_grad():
        Yl0, Yh0 = dwt(torch.zeros(1, 1, H, W, device=device))
    shapes = [tuple(t.shape[-2:]) for t in [Yl0] + Yh0[::-1]]  # coarse->fine
    expected = EXPECTED_SHAPES if J == 3 else EXPECTED_SHAPES_J2
    assert tuple(shapes) == expected[wavelet], shapes
    o_ls = [4] + [12] * J
    targets = [torch.empty(N, sh[0] * sh[1], o)
               for sh, o in zip(shapes, o_ls)]

    fluid = ds.fluid_mask.to(device).view(1, 1, H, W)
    print(f"Harmonic-filling cylinder interior + DWT ({N} samples, slabs)...")
    SLAB = 64  # ponytail: fixed slab size; lower it if the 4GB card complains
    with torch.no_grad():
        for s in range(0, N, SLAB):
            e = min(s + SLAB, N)
            fields_s = ds.flow_label[s:e].permute(0, 3, 1, 2).to(device)
            filled = harmonic_fill(fields_s, fluid.expand(e - s, 1, H, W))
            Yl, Yh = dwt(filled)
            bands = [Yl] + [Yh[J - 1 - i] for i in range(J)]
            for l, band in enumerate(bands):
                if band.dim() == 4:  # Yl (B, C, H, W)
                    flat = band.permute(0, 2, 3, 1).reshape(e - s, -1, 4)
                else:                # Yh (B, C, K, H, W)
                    flat = band.permute(0, 3, 4, 2, 1).reshape(e - s, -1, 12)
                targets[l][s:e] = flat.cpu()
            del fields_s, filled, Yl, Yh, bands

    # Train-split stats per (level, channel[, subband]) on CPU, then normalize.
    means, maxxs = [], []
    for l in range(len(targets)):
        tr = targets[l][train_idx]
        mean = tr.mean(dim=(0, 1))
        maxx = (tr - mean).abs().amax(dim=(0, 1)).clamp_min(1e-8)
        targets[l] = (targets[l] - mean) / maxx
        means.append(mean)
        maxxs.append(maxx)

    cache = {
        "wavelet_cfg": dict(wave=wavelet, J=J, mode=mode),
        "data_path": os.path.abspath(data_path) if cache_path else data_path,
        "data_size": os.path.getsize(data_path),
        "data_mtime": os.path.getmtime(data_path),
        "shapes": shapes,
        "targets": targets,
        "mean": means,
        "maxx": maxxs,
        "train_indices": train_idx,
    }
    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp = cache_path + ".tmp"
        torch.save(cache, tmp)
        os.replace(tmp, cache_path)  # atomic: a killed run cannot truncate it
        print(f"Saved coefficient cache: {cache_path}")
    return cache


# ---------------------------------------------------------------------- #
# Self-check: parameter budget, fill/DWT round-trip, forward shapes      #
# ---------------------------------------------------------------------- #

if __name__ == "__main__":
    torch.manual_seed(0)

    # 1. Parameter budget: ~4x ladder between adjacent trunks, ~1M total
    model = WIENDeepONet()
    trunk_p = [sum(p.numel() for p in t.parameters()) for t in model.trunks]
    branch_p = sum(p.numel() for p in model.branch_net.parameters())
    print("trunk params (coarse->fine):", trunk_p)
    print("trunk ratios:",
          [round(trunk_p[i + 1] / trunk_p[i], 3) for i in range(3)])
    print(f"branch params: {branch_p}, total: {sum(trunk_p) + branch_p:,}")
    assert trunk_p == [9552, 38669, 155424, 616209]
    assert branch_p == 188172 and sum(trunk_p) + branch_p == 1008026

    # 2. Harmonic fill + DWT/IDWT round-trip on a synthetic case.
    # TF32 conv only round-trips to ~1e-4; drop to true fp32 so the assert
    # tests DWT exactness, not the GPU's reduced-precision mode.
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f = torch.randn(2, 4, 128, 192, device=dev)
    fluid = torch.ones(2, 1, 128, 192, dtype=torch.bool, device=dev)
    fluid[:, 0, 60:64, 30:40] = False  # fake small body
    filled = harmonic_fill(f, fluid)
    dwt = DWTForward(J=3, wave="haar", mode="symmetric").to(dev)
    ifm = DWTInverse(wave="haar", mode="symmetric").to(dev)
    with torch.no_grad():
        Yl, Yh = dwt(filled)
        shapes = tuple(tuple(t.shape[-2:]) for t in [Yl] + Yh[::-1])
        assert shapes == LEVEL_SHAPES_192_HAAR, shapes
        rec = ifm((Yl, Yh))
    err = (rec - filled).abs().max().item()
    print(f"fill+DWT/IDWT round-trip max err: {err:.2e}")
    assert err < 1e-5

    # 2b. db4 variant: measured band shapes, exact IDWT (no crop), forward
    m_db4 = WIENDeepONet(use_c2f=False, wavelet="db4",
                         grid_shapes=LEVEL_SHAPES_192_DB4).to(dev)
    dwt4 = DWTForward(J=3, wave="db4", mode="symmetric").to(dev)
    ifm4 = DWTInverse(wave="db4", mode="symmetric").to(dev)
    with torch.no_grad():
        Yl4, Yh4 = dwt4(filled)
        sh4 = tuple(tuple(t.shape[-2:]) for t in [Yl4] + Yh4[::-1])
        rec4 = ifm4((Yl4, Yh4))
    assert sh4 == LEVEL_SHAPES_192_DB4, sh4
    assert rec4.shape == filled.shape, rec4.shape
    err4 = (rec4 - filled).abs().max().item()
    print(f"db4 fill+DWT/IDWT round-trip max err: {err4:.2e}")
    assert err4 < 1e-5
    xb4 = torch.randn(2, 2, device=dev)
    p4 = m_db4(xb4)
    assert [tuple(q.shape) for q in p4] == [
        (2, 660, 4), (2, 660, 12), (2, 1961, 12), (2, 6633, 12)]
    assert m_db4.predict_field(xb4).shape == (2, 4, 128, 192)
    tp4 = [sum(p.numel() for p in t.parameters()) for t in m_db4.trunks]
    assert tp4 == [9552, 38409, 153384, 611517]  # wavelet-independent
    print("db4 variant OK:", sh4)

    # 3. Forward / predict_field shapes
    xb = torch.randn(2, 2, device=dev)
    model = model.to(dev)
    preds = model(xb)
    print("pred shapes:", [tuple(p.shape) for p in preds])
    assert [tuple(p.shape) for p in preds] == [
        (2, 384, 4), (2, 384, 12), (2, 1536, 12), (2, 6144, 12)]
    field = model.predict_field(xb)
    print("field shape:", tuple(field.shape), "| device:", field.device)
    assert field.shape == (2, 4, 128, 192) and field.device.type == dev[:4]

    # 4. One optimization step works; all trunk params get gradients
    tgt = [torch.randn_like(p) for p in preds]
    loss = sum(F.mse_loss(preds[l], tgt[l]) for l in range(4)) / 4.0
    loss.backward()
    assert all(p.grad is not None for t in model.trunks for p in t.parameters())
    print(f"backward ok, loss={loss.item():.3f}")

    # 5. Coordinate mapping round-trip + domain corners
    xy = torch.tensor([[5.5, 3.0], [-3.0, -3.0], [1.0, 0.0]], device=dev)
    uv = model.phys_to_norm(xy)
    assert torch.allclose(model.norm_to_phys(uv), xy, atol=1e-6)
    assert torch.allclose(model.phys_to_norm(torch.tensor(
        [[-3., -3.], [5.5, 3.]], device=dev)),
        torch.tensor([[-1., -1.], [1., 1.]], device=dev), atol=1e-6)
    print("coord mapping round-trip OK (domain [-3,5.5]x[-3,3])")

    # 6. Point-query interface: values match an independent grid_sample
    model.eval()
    with torch.no_grad():
        q = model.query_field(xb[:1], xy)          # (3, 4)
        field = model.predict_field(xb[:1])        # (1, 4, 128, 192)
    uvq = model.phys_to_norm(xy)                   # (3, 2)
    ref = F.grid_sample(field, uvq.reshape(1, 3, 1, 2), mode="bilinear",
                        align_corners=True)[0, :, :, 0].T          # (Q, 4)
    assert torch.allclose(q, ref, atol=1e-6), (q - ref).abs().max()
    print("query_field matches grid_sample reference:", tuple(q.shape))

    # 7. Curriculum level_loss: p=0.5 uniform == plain mean; p=1 mirrors p=0
    m_cur = WIENDeepONet(curriculum=True)
    tgts = [torch.randn_like(p) for p in preds]
    l_start = m_cur.level_loss(preds, tgts, progress=0.0)
    l_end = m_cur.level_loss(preds, tgts, progress=1.0)
    l_unif = m_cur.level_loss(preds, tgts, progress=0.5)
    l_plain = sum(F.mse_loss(preds[l], tgts[l]) for l in range(4)) / 4.0
    assert torch.allclose(l_unif, l_plain, atol=1e-7)
    mse_l = torch.tensor([F.mse_loss(preds[l], tgts[l]) for l in range(4)])
    w0 = torch.tensor([64., 16., 4., 1.]); w0 = w0 / w0.sum()
    w1 = torch.tensor([1., 4., 16., 64.]); w1 = w1 / w1.sum()
    assert torch.allclose(l_start, (w0 * mse_l).sum(), atol=1e-6)
    assert torch.allclose(l_end, (w1 * mse_l).sum(), atol=1e-6)
    print(f"curriculum loss: start={l_start.item():.4f} mid={l_unif.item():.4f} "
          f"(= plain mean) end={l_end.item():.4f} (mirror)")

    # 8. Ablation variants: GELU trunks (identical param count), no-c2f
    m_gelu = WIENDeepONet(activation="gelu")
    tp = [sum(p.numel() for p in t.parameters()) for t in m_gelu.trunks]
    total_gelu = sum(tp) + sum(p.numel() for p in m_gelu.branch_net.parameters())
    assert total_gelu == 1008026
    m_nc = WIENDeepONet(use_c2f=False)
    tp_nc = [sum(p.numel() for p in t.parameters()) for t in m_nc.trunks]
    total_nc = sum(tp_nc) + sum(p.numel() for p in m_nc.branch_net.parameters())
    print(f"gelu total: {total_gelu:,} | noc2f trunks: {tp_nc}, total: {total_nc:,}")
    assert tp_nc == [9552, 38409, 153384, 611517] and total_nc == 1001034
    xb2 = torch.randn(2, 2)
    expect = [(2, 384, 4), (2, 384, 12), (2, 1536, 12), (2, 6144, 12)]
    m_scale = WIENDeepONet(c2f_cond="scale")
    m_tanh = WIENDeepONet(c2f_cond="tanh")
    m_plain = WIENDeepONet(c2f_cond="plain")
    for name, m in [("gelu", m_gelu), ("noc2f", m_nc), ("c2f_scale", m_scale),
                    ("c2f_tanh", m_tanh), ("c2f_plain", m_plain)]:
        ps = m(xb2)
        assert [tuple(p.shape) for p in ps] == expect, name
        fld = m.predict_field(xb2)
        assert fld.shape == (2, 4, 128, 192), name
    print("ALL SELF-CHECKS PASSED")
