"""WIEN-Fusion-DeepONet for Task4 (double cone flow), ported from
Task2_Cylinder/model_wien_fusion_deeponet.py.

Per-level SIREN trunks predict train-stat-normalized DWT coefficients of the
(17, 384) field; one shared branch latent modulates every trunk layer through
zero-init fusion gates. Two Task4 adaptations vs the Task2 source:
- Haar pyramid on the body-fitted grid via wavelet_haar (ragged exact-PR
  transform, odd sides replicate-padded); trunk query grids are normalized
  index mgrids of the band shapes — the physical y axis is curvilinear
  (y(i,j) = a(j) + i*s(j)), so no affine phys<->norm map exists.
- Branch input is the 4 flow parameters.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from wavelet_haar import dwt2_stack, idwt2_stack, harmonic_fill, harmonic_fill_operator

# Data contract: field shape (17, 384), 4 channels (rho, u, v, p).
FIELD_SHAPE = (17, 384)


def get_mgrid(shape):
    """Flattened (x, y) grid in [-1, 1] matching a coefficient shape."""
    ty = torch.linspace(-1, 1, shape[0])
    tx = torch.linspace(-1, 1, shape[1])
    my, mx = torch.meshgrid(ty, tx, indexing="ij")
    return torch.stack([mx, my], dim=-1).reshape(-1, 2)  # (P, 2), row-major


def probe_pyramid(H, W, J, wavelet):
    """Pyramid geometry from one real DWT: (grid_shapes, hw).

    grid_shapes: band shapes coarsest-first, [(H_J, W_J)] + [D_j for
        j = J..1] (for haar the coarsest A and D bands share a shape).
    hw: low-pass shapes finest-first with the input prepended, the layout
        idwt2_stack expects.
    """
    _, _, hw = dwt2_stack(torch.zeros(1, 1, H, W), J, wavelet)
    grid_shapes = (hw[J],) + tuple(hw[J:0:-1])
    return grid_shapes, tuple(hw)


class SineLayer(nn.Module):
    """SIREN layer with the original initialization scheme.

    is_first: U(-1/in, 1/in); otherwise U(-sqrt(6/in)/w0, sqrt(6/in)/w0).
    learnable_omega: omega is a positive learnable scalar exp(log_omega)
    initialized at omega_0.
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
    """Per-level trunk: hidden_layers SineLayers + linear output with the
    SIREN final init."""

    def __init__(self, in_features, out_features, hidden_features, hidden_layers,
                 first_omega=30.0, hidden_omega=30.0, learnable_omega=False):
        super().__init__()
        layers = [SineLayer(in_features, hidden_features, is_first=True,
                            omega_0=first_omega, learnable_omega=learnable_omega)]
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
    predict_bands(preds) -> denormalized IDWT reconstruction
        (B, C, 17, 384) in the [0,1] train-normalized space.
    """

    def __init__(self, branch_dim=4, basis=32, trunk_widths=(194, 160, 160),
                 trunk_layers=4, wavelet="haar", J=2, use_c2f=False,
                 learnable_omega=False, curriculum=False, curriculum_r_max=4.0,
                 grid_shapes=None):
        super().__init__()
        assert len(trunk_widths) == J + 1
        self.J = J
        self.n_levels = J + 1
        self.basis = basis
        self.out_dims = (4,) + (12,) * J  # low band C, high bands 3 x C
        self.curriculum = curriculum
        self.curriculum_r_max = curriculum_r_max
        self.wavelet = wavelet
        shapes, hw = probe_pyramid(*FIELD_SHAPE, J, wavelet)
        if grid_shapes is not None:
            assert tuple(tuple(s) for s in grid_shapes) == shapes, \
                f"grid_shapes {grid_shapes} != probed pyramid {shapes}"
        self.grid_shapes = shapes
        self._hw = hw

        # use_c2f: each finer trunk also consumes the previous level's
        # prediction at its own query points (detached: cut the cross-level
        # gradient path)
        in_dims = [2]
        for l in range(1, self.n_levels):
            in_dims.append(2 + self.out_dims[l - 1] if use_c2f else 2)
        self.use_c2f = use_c2f
        self.trunks = nn.ModuleList([
            LevelTrunk(in_dims[l], self.out_dims[l] * basis, trunk_widths[l],
                       trunk_layers, learnable_omega=learnable_omega)
            for l in range(self.n_levels)
        ])

        # shared branch (GELU MLP): ONE latent code for all trunks
        o_max = max(self.out_dims)
        assert all(o_max % o == 0 for o in self.out_dims)
        branch_out = o_max * (self.basis + 1)  # o_max weight rows + biases
        dims = [branch_dim] + [192] * 4 + [branch_out]
        acts = [nn.GELU()] * (len(dims) - 2)
        self.branch_net = nn.Sequential(*[
            m for pair in zip(
                [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)],
                acts + [nn.Identity()]) for m in pair])

        # per-level query grids and coefficient normalization buffers
        for l, sh in enumerate(self.grid_shapes):
            self.register_buffer(f"grid_{l}", get_mgrid(sh))
        self.register_buffer("coef_mean", torch.zeros(self.n_levels, o_max))
        self.register_buffer("coef_maxx", torch.ones(self.n_levels, o_max))

    def load_coeff_stats(self, stats):
        """Copy train-set coefficient normalization stats into the buffers."""
        for l in range(self.n_levels):
            o = self.out_dims[l]
            self.coef_mean[l, :o] = stats["mean"][l]
            self.coef_maxx[l, :o] = stats["maxx"][l]

    def _branch_slices(self, x_branch):
        """One shared latent: (B, o_max, basis) weights + (B, o_max) bias."""
        B = x_branch.shape[0]
        out = self.branch_net(x_branch)
        o_max = max(self.out_dims)
        w = out[:, :o_max * self.basis].view(B, 1, o_max, self.basis)
        b = out[:, o_max * self.basis:].view(B, 1, o_max)
        return [(w[:, :, :o], b[:, :, :o]) for o in self.out_dims]

    def forward(self, x_branch):
        """Per-level normalized coefficient predictions at each level's grid.

        x_branch: (B, 4). Returns list preds[l] of shape (B, P_l, o_l).
        """
        B = x_branch.shape[0]
        slices = self._branch_slices(x_branch)
        preds_own = [None] * self.n_levels
        if not self.use_c2f:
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
                grid = getattr(self, f"grid_{g}")
                if l == 0:
                    inp = grid.unsqueeze(0).expand(B, -1, -1)
                else:
                    inp = torch.cat(
                        [grid.unsqueeze(0).expand(B, -1, -1),
                         coarse[g - l + 1].detach()],
                        dim=-1)
                t = self.trunks[l](inp)
                pred = (t.view(B, t.shape[1], o, self.basis) * w).sum(-1) + b
                new_coarse.append(pred)
            preds_own[l] = new_coarse[0]
            coarse = new_coarse
        return preds_own

    def level_loss(self, preds, targets, progress=1.0):
        """Weighted MSE over the per-level normalized coefficients (uniform
        1/L without curriculum)."""
        L = self.n_levels
        if self.curriculum:
            p = min(max(float(progress), 0.0), 1.0)
            r = self.curriculum_r_max ** (1.0 - 2.0 * p)
            w = torch.tensor([r ** (L - 1 - l) for l in range(L)],
                             device=preds[0].device)
            w = w / w.sum()
        else:
            w = torch.full((L,), 1.0 / L, device=preds[0].device)
        return sum(w[l] * F.mse_loss(preds[l], targets[l]) for l in range(L))

    def _denorm(self, pred, l):
        o = self.out_dims[l]
        return (pred * self.coef_maxx[l, :o].view(1, 1, o)
                + self.coef_mean[l, :o].view(1, 1, o))

    def predict_bands(self, preds):
        """IDWT of denormalized per-level predictions -> (B, C, 17, 384)."""
        B = preds[0].shape[0]

        def to_band(l):
            d = self._denorm(preds[l], l)  # (B, P, o)
            h, wd = self.grid_shapes[l]
            if l == 0:  # (B, H, W, C) -> (B, C, H, W)
                return d.view(B, h, wd, 4).permute(0, 3, 1, 2)
            # (B, H, W, K, C) -> (B, C, K, H, W)
            return d.view(B, h, wd, 3, 4).permute(0, 4, 3, 1, 2)

        Yl = to_band(0)
        # model levels 1..J are coarse->fine; idwt2_stack Ds is coarsest-first
        Ds = []
        for l in range(1, self.n_levels):
            band = to_band(l)  # (B, C, 3, H, W)
            Ds.append((band[:, :, 0], band[:, :, 1], band[:, :, 2]))
        return idwt2_stack(Yl, Ds, self._hw, self.wavelet)

    def predict_field(self, x_branch):
        return self.predict_bands(self.forward(x_branch))


class LearnableAct(nn.Module):
    """Learnable branch activation: act(10*a*z + c) + 10*a1*sin(10*F1*z + c1)."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.1))
        self.c = nn.Parameter(torch.tensor(0.1))
        self.a1 = nn.Parameter(torch.tensor(0.0))
        self.F1 = nn.Parameter(torch.tensor(0.1))
        self.c1 = nn.Parameter(torch.tensor(0.0))
        self.base = nn.GELU()

    def forward(self, z):
        return self.base(10.0 * self.a * z + self.c) + \
            10.0 * self.a1 * torch.sin(10.0 * self.F1 * z + self.c1)


class FusionLevelTrunk(nn.Module):
    """Per-level SIREN trunk with layerwise fusion-gating inputs."""

    def __init__(self, in_features, out_features, hidden_features, hidden_layers,
                 first_omega=30.0, hidden_omega=30.0, learnable_omega=False):
        super().__init__()
        layers = [SineLayer(in_features, hidden_features, is_first=True,
                            omega_0=first_omega, learnable_omega=learnable_omega)]
        for _ in range(hidden_layers - 1):
            layers.append(SineLayer(hidden_features, hidden_features,
                                    is_first=False, omega_0=hidden_omega,
                                    learnable_omega=learnable_omega))
        final = nn.Linear(hidden_features, out_features)
        with torch.no_grad():
            bound = (6.0 / hidden_features) ** 0.5 / hidden_omega
            final.weight.uniform_(-bound, bound)
        layers.append(final)
        self.net = nn.ModuleList(layers)

    def forward_with_gates(self, x, gates):
        """x: (B, P, in); gates: list over gated layers i of (B, 1, hidden)."""
        h = x
        n = len(self.net)
        for i, layer in enumerate(self.net):
            h = layer(h)
            if i < n - 1 and gates is not None and gates[i] is not None:
                h = h * (1.0 + gates[i])
        return h


class WIENFusionDeepONet(WIENDeepONet):
    """WIEN-DeepONet with layerwise residual branch->trunk fusion."""

    def __init__(self, branch_dim=4, basis=32,
                 trunk_widths=(194, 160, 160), trunk_layers=4,
                 wavelet="haar", J=2, grid_shapes=None,
                 learnable_omega=False, learnable_act=True, use_c2f=False,
                 curriculum=False, curriculum_r_max=4.0):
        # Build the plain parent (branch, buffers, grids), then replace the
        # trunks with fusion trunks and add the gate projections.
        super().__init__(branch_dim=branch_dim, basis=basis,
                         trunk_widths=trunk_widths, trunk_layers=trunk_layers,
                         wavelet=wavelet, J=J, use_c2f=use_c2f,
                         learnable_omega=learnable_omega, curriculum=curriculum,
                         curriculum_r_max=curriculum_r_max,
                         grid_shapes=grid_shapes)

        if learnable_act:
            for i, m in enumerate(self.branch_net):
                if isinstance(m, nn.GELU):
                    self.branch_net[i] = LearnableAct()
        # one gate per trunk layer needs one branch hidden state per layer
        assert 4 == trunk_layers  # branch hidden depth (see branch_net dims)

        in_dims = [2]
        for l in range(1, self.n_levels):
            in_dims.append(2 + self.out_dims[l - 1] if use_c2f else 2)
        self.trunks = nn.ModuleList([
            FusionLevelTrunk(in_dims[l], self.out_dims[l] * basis,
                             trunk_widths[l], trunk_layers,
                             learnable_omega=learnable_act or learnable_omega)
            for l in range(self.n_levels)])

        # gate projections: branch hidden -> trunk width, per (level, layer),
        # zero-init so training starts exactly as the plain WIEN model
        self.fusion_gates = nn.ModuleList([
            nn.ModuleList([nn.Linear(192, trunk_widths[l])
                           for _ in range(trunk_layers)])
            for l in range(self.n_levels)])
        for modlist in self.fusion_gates:
            for lin in modlist:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    # --- branch with per-layer hidden export --------------------------- #
    def _branch_hidden_states(self, x_branch):
        """Final latent plus the hidden states after each activation.
        branch_net layout: [Linear, Act] x 4 + [Linear, Identity]."""
        act_types = (nn.GELU, LearnableAct)
        h = x_branch
        hiddens = []
        modules = list(self.branch_net)
        for i in range(0, len(modules), 2):
            z = modules[i](h)
            act = modules[i + 1] if i + 1 < len(modules) else None
            h = act(z) if isinstance(act, act_types) else z
            if isinstance(act, act_types):
                hiddens.append(h)
        return h, hiddens

    def _branch_slices_and_gates(self, x_branch):
        """Latent (w, b) slices per level + per-level gate signals.

        Gate i is projected from the CUMULATIVE branch state s_i =
        h_0 + ... + h_i, not from h_i alone."""
        out, hiddens = self._branch_hidden_states(x_branch)
        B = x_branch.shape[0]
        o_max = max(self.out_dims)
        w = out[:, :o_max * self.basis].view(B, 1, o_max, self.basis)
        b = out[:, o_max * self.basis:].view(B, 1, o_max)
        slices = [(w[:, :, :o], b[:, :, :o]) for o in self.out_dims]
        skips = []
        s = 0
        for h in hiddens:
            s = s + h
            skips.append(s)
        gates = [[self.fusion_gates[l][i](skips[i]).unsqueeze(1)
                  for i in range(len(self.fusion_gates[l]))]
                 for l in range(self.n_levels)]
        return slices, gates

    def forward(self, x_branch):
        """Per-level normalized coefficient predictions (parent contract),
        with layerwise fusion gating inside every trunk call."""
        B = x_branch.shape[0]
        slices, gates = self._branch_slices_and_gates(x_branch)
        preds_own = [None] * self.n_levels
        if not self.use_c2f:
            for l in range(self.n_levels):
                w, b = slices[l]
                o = self.out_dims[l]
                grid = getattr(self, f"grid_{l}")
                inp = grid.unsqueeze(0).expand(B, -1, -1)
                t = self.trunks[l].forward_with_gates(inp, gates[l])
                preds_own[l] = (t.view(B, t.shape[1], o, self.basis) * w).sum(-1) + b
            return preds_own
        coarse = None
        for l in range(self.n_levels):
            w, b = slices[l]
            o = self.out_dims[l]
            new_coarse = []
            for g in range(l, self.n_levels):
                grid = getattr(self, f"grid_{g}")
                if l == 0:
                    inp = grid.unsqueeze(0).expand(B, -1, -1)
                else:
                    inp = torch.cat(
                        [grid.unsqueeze(0).expand(B, -1, -1),
                         coarse[g - l + 1].detach()],
                        dim=-1)
                t = self.trunks[l].forward_with_gates(inp, gates[l])
                pred = (t.view(B, t.shape[1], o, self.basis) * w).sum(-1) + b
                new_coarse.append(pred)
            preds_own[l] = new_coarse[0]
            coarse = new_coarse
        return preds_own


class WienFusionGrid(nn.Module):
    """Grid-native shell around WIENFusionDeepONet for the Task4 data
    contract.

    Expects x ALREADY min-max encoded, whole 6 channels: the branch input is
    ch 2: of the ENCODED grid (encode first, slice after — 6-channel stats
    mis-broadcast if sliced first). forward returns the IDWT field; with y
    (encoded targets) it also fills self.coef_loss, the Task1-style per-level
    coefficient loss used as the whole training loss. Coefficient targets
    are computed on the fly: harmonic fill -> DWT -> train-stat
    normalization. vac / fill_M are non-persistent so eval rebuilds
    strict-load cleanly without them.
    """

    uses_target = True
    coef_loss_only = True

    def __init__(self, inner, vac=None):
        super().__init__()
        self.m = inner
        self.coef_loss = None
        if vac is not None:
            self.register_buffer("vac", vac.clone(), persistent=False)
            self.register_buffer("fill_M", harmonic_fill_operator(vac),
                                 persistent=False)

    def _flatten_band(self, band):
        """(B,C,H,W)->(B,P,4) or (B,C,3,H,W)->(B,P,12), Task1 layout."""
        if band.dim() == 4:
            return band.permute(0, 2, 3, 1).reshape(band.shape[0], -1, 4)
        return band.permute(0, 3, 4, 2, 1).reshape(band.shape[0], -1, 12)

    def _bands(self, y):
        """Fill -> DWT -> coarsest-first flattened bands [(B,P,o)] x L."""
        filled = harmonic_fill(y, self.fill_M, self.vac)
        A, Ds, _ = dwt2_stack(filled, self.m.J, self.m.wavelet)
        return [self._flatten_band(A)] + \
            [self._flatten_band(torch.stack(d, dim=2)) for d in Ds]

    def _norm(self, flat, l):
        o = self.m.out_dims[l]
        mean = self.m.coef_mean[l, :o].view(1, 1, o)
        maxx = self.m.coef_maxx[l, :o].view(1, 1, o)
        return (flat - mean) / maxx

    def fit_coeff_stats(self, y_train_enc):
        """Fill + DWT the encoded train fields once; load per-(level, dim)
        mean / max-abs stats into the inner model's buffers."""
        with torch.no_grad():
            means, maxxs = [], []
            for l, flat in enumerate(self._bands(y_train_enc)):
                mean = flat.mean(dim=(0, 1))
                maxx = (flat - mean).abs().amax(dim=(0, 1)).clamp_min(1e-8)
                means.append(mean)
                maxxs.append(maxx)
        self.m.load_coeff_stats({"mean": means, "maxx": maxxs})
        return self

    def coef_targets(self, y):
        """Normalized per-level coefficient targets of encoded y."""
        return [self._norm(flat, l)
                for l, flat in enumerate(self._bands(y))]

    def forward(self, x, y=None):
        """x: (B, 2+P, 17, 384) encoded; y: (B, C, 17, 384) encoded or None.

        Returns the reconstructed field (B, C, 17, 384); with y, also sets
        self.coef_loss (the whole training loss)."""
        assert y is None or getattr(self, "vac", None) is not None, \
            "coefficient targets need the vacuum mask (construct with vac)"
        preds = self.m(x[:, 2:, 0, 0])
        field = self.m.predict_bands(preds)
        self.coef_loss = None
        if y is not None:
            self.coef_loss = self.m.level_loss(preds, self.coef_targets(y))
        return field

