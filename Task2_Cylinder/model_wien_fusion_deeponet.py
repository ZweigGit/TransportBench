"""
WIEN-Fusion-DeepONet for Task2: the fresh WIEN-DeepONet with layerwise
branch-to-trunk fusion in the spirit of Residual_Fusion_DeepONet.

Defaults (since 2026-12-08) are the flat3 configuration -- the transplant
of the wien_flat3 ablation: wavelet depth J=2 (bands LL2+J2+J1), flat
trunk ladder (194/160/160; level 0 one notch wider to offset its smaller
head: 4 vs 12 output coefficients), learnable_act on, noc2f. Wavelet:
haar since 2026-12-10 -- the flat3 multi-seed sweep found db4's nominal
edge (0.01313+/-0.00067 vs haar 0.01343+/-0.00054, Welch t=+0.70) inside
seed noise, and haar matches the Task1 fusion default.

Why: the J=3 oracle split (LL3 70% / J3 18% / J2 13% / J1 5% of the
field-error energy) plus the flat4/flat3 ablations showed (a) the old
geometric ladder (27/45/119/274) starved the coarse trunks, which carry
~88% of the learnable signal, and (b) the two finest J=3 bands are
unlearnable on Task2. 225-protocol RL2E: flat3 0.01313 +/- 0.00067
(seeds 42/1/2/3) vs flat4 0.01547 vs the old J=3 ladder default 0.01586
(seed 42). The wien_flat4_deeponet train.py entry stays registered as the
ablation record for "restore the J2/J1 bands" (db4-based). The standalone
flat3/ll3j3/refine model files of this lineage were removed 2026-12-09;
their checkpoints remain under output/.
"""

import torch
import torch.nn as nn

from model_wien_deeponet import (
    EXPECTED_SHAPES, EXPECTED_SHAPES_J2, SineLayer, WIENDeepONet,
)


class LearnableAct(nn.Module):
    """Residual_Fusion_DeepONet's learnable activation, ported verbatim:

        act(10*a*z + c) + 10*a1*sin(10*F1*z + c1)

    with one scalar set per layer. a1=0 init: starts as GELU(z + 0.1); the
    sine branch only grows in if the optimizer wants it. Five params/layer,
    so the ~1M budget is unchanged for all practical purposes."""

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
    """WIEN-DeepONet with layerwise residual branch->trunk fusion.

    Trunk widths are smaller than the plain model's: the gate projections
    (~branch_hidden x width per gated layer) must fit the same ~1M budget.
    Defaults are the flat3 config (see module docstring); J=3 callers pass
    trunk_widths/grid_shapes explicitly (see wien_flat4_deeponet in
    train.py).
    """

    def __init__(self, branch_dim=2, basis=32,
                 trunk_widths=(194, 160, 160), trunk_layers=4,
                 wavelet="haar", J=2, mode="symmetric",
                 grid_shapes=None, first_omega=30.0,
                 hidden_omega=30.0, branch_hidden=192, branch_layers=4,
                 use_c2f=False, learnable_omega=False, learnable_act=True,
                 xmin=-3.0, xmax=5.5, ymin=-3.0, ymax=3.0):
        # Grid shapes follow (wavelet, J); resolve from the Task2 tables
        # unless the caller passes them explicitly.
        assert J in (2, 3), J
        if grid_shapes is None:
            table = EXPECTED_SHAPES if J == 3 else EXPECTED_SHAPES_J2
            grid_shapes = table[wavelet]
        # Build the plain parent (branch, buffers, grids, c2f wiring), then
        # replace the trunks with fusion trunks and add the gate projections.
        super().__init__(branch_dim=branch_dim, basis=basis,
                         trunk_widths=trunk_widths, trunk_layers=trunk_layers,
                         wavelet=wavelet, J=J, mode=mode,
                         grid_shapes=grid_shapes, first_omega=first_omega,
                         hidden_omega=hidden_omega,
                         branch_hidden=branch_hidden,
                         branch_layers=branch_layers, activation="siren",
                         use_c2f=use_c2f, learnable_omega=learnable_omega,
                         xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        # Port of Residual_Fusion_DeepONet's learnable activation onto the
        # branch GELU stack. The trunk keeps its SIREN activation (no sine
        # bypass -- that would be a double-frequency surgery on the init
        # spectrum), but the flag also switches every trunk omega to
        # learnable, so both streams get tunable nonlinearity scales.
        # Plain nn.GELU()/fixed omegas have no parameters, so checkpoints
        # from the non-learnable variant stay load-compatible.
        if learnable_act:
            for i, m in enumerate(self.branch_net):
                if isinstance(m, nn.GELU):
                    self.branch_net[i] = LearnableAct()
        # The gate input s_i is the running sum of branch hidden states
        # h_0..h_i, so one gate per trunk layer needs one branch hidden
        # state per trunk layer.
        assert branch_layers == trunk_layers

        in_dims = [2]
        for l in range(1, self.n_levels):
            in_dims.append(2 + self.out_dims[l - 1] if use_c2f else 2)
        self.trunks = nn.ModuleList([
            FusionLevelTrunk(in_dims[l], self.out_dims[l] * basis,
                             trunk_widths[l], trunk_layers,
                             first_omega, hidden_omega,
                             learnable_omega or learnable_act)
            for l in range(self.n_levels)])

        # Gate projections: branch hidden -> trunk width, per (level, layer),
        # zero-init so training starts exactly as the plain WIEN model
        # (random init measured 0.02168 vs 0.0203 on the 225 sweep; kept
        # zero for the safe plain-WIEN start).
        self.fusion_gates = nn.ModuleList([
            nn.ModuleList([nn.Linear(branch_hidden, trunk_widths[l])
                           for _ in range(trunk_layers)])
            for l in range(self.n_levels)])
        for modlist in self.fusion_gates:
            for lin in modlist:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    # --- branch with per-layer hidden export --------------------------- #
    def _branch_hidden_states(self, x_branch):
        """Final latent plus the hidden states after each activation (every
        state feeding the next Linear). branch_net layout: [Linear, Act] x
        branch_layers + [Linear, Identity], Act = GELU or LearnableAct."""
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
        h_0 + ... + h_i -- the running in-place skip sums of
        Residual_Fusion_DeepONet (skip[i] = skip[i-1] + skip[i]) -- not
        from h_i alone."""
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

    # --- forward with fusion ------------------------------------------- #
    def forward(self, x_branch):
        """Per-level normalized coefficient predictions (WIENDeepONet
        contract), with layerwise fusion gating inside every trunk call."""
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
                         self._cond_in(coarse[g - l + 1])],
                        dim=-1)
                t = self.trunks[l].forward_with_gates(inp, gates[l])
                pred = (t.view(B, t.shape[1], o, self.basis) * w).sum(-1) + b
                new_coarse.append(pred)
            preds_own[l] = new_coarse[0]
            coarse = new_coarse
        return preds_own


if __name__ == "__main__":
    import torch.nn.functional as F

    torch.manual_seed(0)

    # 1. Parameter budget and breakdown (flat3 defaults, lact off to test
    #    the bare base: lact adds 20 branch scalars + 12 trunk log_omegas)
    model = WIENFusionDeepONet(use_c2f=False, learnable_act=False)
    trunk_p = [sum(p.numel() for p in t.parameters()) for t in model.trunks]
    branch_p = sum(p.numel() for p in model.branch_net.parameters())
    gate_p = sum(p.numel() for p in model.fusion_gates.parameters())
    total = sum(trunk_p) + branch_p + gate_p
    print("trunk params (coarse->fine):", trunk_p)
    print(f"branch: {branch_p:,}, gates: {gate_p:,}, total: {total:,}")
    assert total == 1003180, total
    assert len(trunk_p) == 3 and max(trunk_p) / min(trunk_p) < 1.01, trunk_p

    # 2. Zero-init gates => start as the plain WIEN model (identity path)
    xb = torch.randn(2, 2)
    m_plain = WIENDeepONet(branch_dim=2, basis=32,
                           trunk_widths=(194, 160, 160), trunk_layers=4,
                           use_c2f=False, learnable_omega=False,
                           wavelet="haar", J=2,
                           grid_shapes=EXPECTED_SHAPES_J2["haar"])
    model.trunks.load_state_dict(m_plain.trunks.state_dict())
    model.branch_net.load_state_dict(m_plain.branch_net.state_dict())
    with torch.no_grad():
        out_f = model(xb)
        out_p = m_plain(xb)
    dmax = max((a - c).abs().max().item() for a, c in zip(out_f, out_p))
    print(f"zero-init fusion == plain WIEN: max|diff| = {dmax:.2e}")
    assert dmax < 1e-5

    # 2b. Cumulative-skip wiring: gate i must be projected from
    # s_i = h_0 + ... + h_i, NOT from h_i alone. Randomize the gate
    # weights so the wiring is observable.
    with torch.no_grad():
        for ml in model.fusion_gates:
            for lin in ml:
                lin.weight.normal_(0.0, 0.05)
                lin.bias.normal_(0.0, 0.05)
    xb2 = torch.randn(3, 2)
    _, gates = model._branch_slices_and_gates(xb2)
    _, hiddens = model._branch_hidden_states(xb2)
    s = hiddens[0].clone()
    for i in range(1, 4):
        s = s + hiddens[i]
        expect = model.fusion_gates[0][i](s).unsqueeze(1)
        assert torch.allclose(gates[0][i], expect, atol=1e-5), i
        alone = model.fusion_gates[0][i](hiddens[i]).unsqueeze(1)
        assert not torch.allclose(gates[0][i], alone, atol=1e-3), i
    print("cumulative-skip wiring verified (direct h_i wiring would differ)")

    # 3. Forward / predict_field shapes (haar, J=2, noc2f)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = model.to(dev)
    xb = torch.randn(2, 2, device=dev)
    preds = m(xb)
    assert [tuple(p.shape) for p in preds] == [
        (2, 1536, 4), (2, 1536, 12), (2, 6144, 12)]
    field = m.predict_field(xb)
    assert field.shape == (2, 4, 128, 192)
    xy = torch.tensor([[-2.0, 2.0], [5.0, -2.5]], device=dev)
    q = m.query_field(xb[:1], xy)
    assert q.shape == (2, 4)

    # 4. Gradients reach trunks, branch, AND every gate projection
    loss = sum(F.mse_loss(preds[l], torch.randn_like(preds[l]))
               for l in range(3)) / 3.0
    loss.backward()
    dead = [n for n, p in m.named_parameters()
            if p.grad is None or p.grad.abs().sum() == 0]
    dead_gates = [n for n in dead if "fusion_gates" in n]
    assert not dead_gates, dead_gates[:3]
    print(f"backward ok (loss={loss.item():.3f}); no dead gate grads "
          f"({sum(1 for _ in m.fusion_gates.parameters())} gate tensors)")

    # 5. c2f variant constructs (Task1 family best was noc2f; c2f kept
    # available for ablations)
    m_c2f = WIENFusionDeepONet(use_c2f=True)
    total_c2f = sum(p.numel() for p in m_c2f.parameters())
    ps = m_c2f(torch.randn(2, 2))
    assert [tuple(p.shape) for p in ps] == [
        (2, 1536, 4), (2, 1536, 12), (2, 6144, 12)]
    print(f"c2f ok ({total_c2f:,} params)")

    # 6. learnable_act (the default): +32 params (4 branch GELUs x 5
    #    scalars + 12 SineLayers x 1 log_omega) -> 1,003,212 total, a1=0
    #    start, forward shapes, hidden-state export, gradient flow
    m_la = WIENFusionDeepONet(use_c2f=False)
    total_la = sum(p.numel() for p in m_la.parameters())
    assert total_la == 1003212, total_la
    assert sum(1 for n, _ in m_la.named_parameters() if n.endswith("log_omega")) == 12
    preds = m_la(torch.randn(2, 2))
    assert [tuple(p.shape) for p in preds] == [
        (2, 1536, 4), (2, 1536, 12), (2, 6144, 12)]
    _, hiddens = m_la._branch_hidden_states(torch.randn(3, 2))
    assert len(hiddens) == 4 and hiddens[0].shape == (3, 192)
    loss = sum(F.mse_loss(preds[l], torch.randn_like(preds[l]))
               for l in range(3)) / 3.0
    loss.backward()
    la_params = [n for n, _ in m_la.named_parameters()
                 if ".base" not in n and n.startswith("branch_net.")
                 and not n.endswith(".weight") and not n.endswith(".bias")]
    assert len(la_params) == 20, la_params
    dead = [n for n in la_params
            if m_la.get_parameter(n).grad is None
            or m_la.get_parameter(n).grad.abs().sum() == 0]
    # F1/c1 feed the sine term whose weight a1=0 at init, so their gradient
    # is exactly zero until a1 moves (same as the original model). The gain,
    # bias and sine weight itself must be alive from step one.
    assert all(n.endswith((".F1", ".c1")) for n in dead), dead[:5]
    alive = {n.rsplit(".", 1)[1] for n in la_params} - {"F1", "c1"}
    assert alive == {"a", "c", "a1"}
    omegas = [(n, p) for n, p in m_la.named_parameters() if n.endswith("log_omega")]
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for _, p in omegas)
    with torch.no_grad():  # exp(log(omega_0)) == omega_0: exact SIREN start
        assert abs(torch.exp(omegas[0][1]).item() - 30.0) < 1e-4
    with torch.no_grad():  # a1 = 0 => sine term exactly absent at init
        z = torch.randn(64, 64) * 3.0
        la = m_la.branch_net[1]
        assert torch.allclose(la(z), torch.nn.functional.gelu(z + 0.1))
    print(f"learnable_act ok ({total_la:,} params, sine term off at init)")
    print("ALL SELF-CHECKS PASSED")
