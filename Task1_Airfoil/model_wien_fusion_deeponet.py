"""
WIEN-Fusion-DeepONet for Task1: the fresh WIEN-DeepONet with layerwise
branch-to-trunk fusion in the spirit of Residual_Fusion_DeepONet.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_wien_deeponet import (
    OUT_DIMS, LEVEL_SHAPES_128, SineLayer, get_mgrid,
    build_or_load_coef_cache, harmonic_fill, WIENDeepONet,
)


class FusionLevelTrunk(nn.Module):
    """Per-level SIREN trunk with layerwise fusion-gating inputs.
    """

    def __init__(self, in_features, out_features, hidden_features, hidden_layers,
                 first_omega=30.0, hidden_omega=30.0, learnable_omega=False,
                 learnable_act=False):
        super().__init__()
        assert not (learnable_act and learnable_omega), \
            "learnable_act bypasses the SineLayer forward (omega unused)"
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
        # gates are built by the parent (FusionBranchTrunkPair-style wiring)
        # -- kept here only for shape bookkeeping (empty by default).
        self.n_act_layers = hidden_layers  # gated layers = all but final
        self.learnable_act = learnable_act
        if learnable_act:
            L = hidden_layers
            self.act_a = nn.Parameter(torch.full((L,), 3.0))   # 10*a = omega 30
            self.act_c = nn.Parameter(torch.zeros(L,))
            self.act_a1 = nn.Parameter(torch.zeros(L,))        # side path off
            self.act_F1 = nn.Parameter(torch.full((L,), 0.1))
            self.act_c1 = nn.Parameter(torch.zeros(L,))

    def _apply_layer(self, i, layer, h):
        """Layer i forward: plain SineLayer/Linear, or the learnable
        modulated activation on the SineLayers (final linear untouched)."""
        if not self.learnable_act or i >= self.n_act_layers:
            return layer(h)
        z = layer.linear(h)
        main = torch.sin(10.0 * self.act_a[i] * z + self.act_c[i])
        side = F.gelu(10.0 * self.act_F1[i] * z + self.act_c1[i])
        return main + 10.0 * self.act_a1[i] * side

    def forward_with_gates(self, x, gates):
        """x: (B, P, in); gates: list over layers i of (B, 1, hidden) or None."""
        h = x
        n = len(self.net)
        for i, layer in enumerate(self.net):
            h = self._apply_layer(i, layer, h)
            if i < n - 1 and gates is not None and gates[i] is not None:
                h = h * (1.0 + gates[i])
        return h


class WIENFusionDeepONet(WIENDeepONet):
    """WIEN-DeepONet with layerwise residual branch->trunk fusion.
    """

    def __init__(self, branch_dim=674, basis=32,
                 trunk_widths=(24, 41, 103, 239), trunk_layers=4,
                 wavelet="db4", J=3, mode="symmetric",
                 grid_shapes=LEVEL_SHAPES_128, first_omega=30.0,
                 hidden_omega=30.0, branch_hidden=192, branch_layers=4,
                 use_c2f=True, learnable_omega=False, learnable_act=False,
                 xmin=-2.0, xmax=4.0, ymin=-3.0, ymax=3.0):
        # Build the plain parent (branch, buffers, grids, c2f wiring), then
        # replace the trunks with fusion trunks and add the gate projections.
        super().__init__(branch_dim=branch_dim, basis=basis,
                         trunk_widths=trunk_widths, trunk_layers=trunk_layers,
                         wavelet=wavelet, J=J, mode=mode,
                         grid_shapes=grid_shapes, first_omega=first_omega,
                         hidden_omega=hidden_omega,
                         branch_hidden=branch_hidden,
                         branch_layers=branch_layers, use_c2f=use_c2f,
                         learnable_omega=learnable_omega,
                         xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)

        # --- replace the plain LevelTrunks with FusionLevelTrunks ---
        in_dims = [2]
        for l in range(1, self.n_levels):
            in_dims.append(2 + self.out_dims[l - 1] if use_c2f else 2)
        self.trunks = nn.ModuleList([
            FusionLevelTrunk(in_dims[l], self.out_dims[l] * basis,
                             trunk_widths[l], trunk_layers,
                             first_omega, hidden_omega, learnable_omega,
                             learnable_act=learnable_act)
            for l in range(self.n_levels)
        ])

        # --- gate projections: branch hidden (192) -> trunk width, per
        #     (level, layer) pair, zero-init (start = plain WIEN) ---
        n_gated = trunk_layers  # all but the final linear of the trunk
        self.fusion_gates = nn.ModuleList([
            nn.ModuleList([
                nn.Linear(branch_hidden, trunk_widths[l])
                for _ in range(n_gated)])
            for l in range(self.n_levels)
        ])
        for modlist in self.fusion_gates:
            for lin in modlist:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

        # --- learnable activation (residual_fusion port), branch side:
        #     h = GELU(10*ab*z + cb) + 10*a1b*sin(10*F1b*z + c1b), EXACTLY
        #     the original scalars/inits (ab=0.1 -> GELU(z), a1b=0 -> side
        #     path off at init). The exported hidden states h_i (and hence
        #     the cumulative sums feeding the gates) are these modulated
        #     states, as in the original where skip.append happens after
        #     the modulation.
        self.learnable_act = learnable_act
        if learnable_act:
            L = branch_layers
            self.br_ab = nn.Parameter(torch.full((L,), 0.1))
            self.br_cb = nn.Parameter(torch.zeros(L,))
            self.br_a1b = nn.Parameter(torch.zeros(L,))
            self.br_F1b = nn.Parameter(torch.full((L,), 0.1))
            self.br_c1b = nn.Parameter(torch.zeros(L,))

    # --- branch with per-layer hidden export --------------------------- #
    def _branch_hidden_states(self, x_branch):
        """Run the shared branch net, collecting hidden states after each
        activation (i.e. every state feeding the next Linear). Layout of
        branch_net: [Linear, GELU] x branch_layers + [Linear, Identity].
        With learnable_act the GELU is replaced by the residual_fusion
        modulated dual-path activation. Returns (final_out, [h_0..h_{L-1}])."""
        h = x_branch
        hiddens = []
        modules = list(self.branch_net)
        j = 0
        for i in range(0, len(modules), 2):
            z = modules[i](h)
            act = modules[i + 1] if i + 1 < len(modules) else None
            if isinstance(act, nn.GELU):
                if self.learnable_act:
                    main = act(10.0 * self.br_ab[j] * z + self.br_cb[j])
                    side = torch.sin(
                        10.0 * self.br_F1b[j] * z + self.br_c1b[j])
                    h = main + 10.0 * self.br_a1b[j] * side
                else:
                    h = act(z)
                hiddens.append(h)
                j += 1
            else:
                h = z  # latent head (Identity)
        return h, hiddens

    def _branch_slices_and_gates(self, x_branch):
        """Latent (w, b) slices per level + per-level gate signals.
        gates[l] = [g_{l,0..T-1}], each (B, 1, trunk_width_l).

        Gate i is projected from the CUMULATIVE branch state s_i =
        h_0 + ... + h_i — the running in-place skip sums of
        Residual_Fusion_DeepONet (skip[i] = skip[i-1] + skip[i]) — not from
        h_i alone."""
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
        gates = []
        for l in range(self.n_levels):
            gates.append([
                self.fusion_gates[l][i](skips[i]).unsqueeze(1)
                for i in range(len(self.fusion_gates[l]))])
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
                         coarse[g - l + 1].detach()],
                        dim=-1)
                t = self.trunks[l].forward_with_gates(inp, gates[l])
                pred = (t.view(B, t.shape[1], o, self.basis) * w).sum(-1) + b
                new_coarse.append(pred)
            preds_own[l] = new_coarse[0]
            coarse = new_coarse
        return preds_own


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1. Parameter budget and breakdown
    model = WIENFusionDeepONet(use_c2f=False)
    trunk_p = [sum(p.numel() for p in t.parameters()) for t in model.trunks]
    branch_p = sum(p.numel() for p in model.branch_net.parameters())
    gate_p = sum(p.numel() for p in model.fusion_gates.parameters())
    total = sum(trunk_p) + branch_p + gate_p
    print("trunk params (coarse->fine):", trunk_p)
    print(f"branch: {branch_p:,}, gates: {gate_p:,}, total: {total:,}")
    assert total == 995227, total

    # 2. Zero-init gates => start as the plain WIEN model (identity path)
    xb = torch.randn(2, 674)
    m_plain = WIENDeepONet(branch_dim=674, basis=32,
                           trunk_widths=(24, 41, 103, 239), trunk_layers=4,
                           use_c2f=False, learnable_omega=False)
    # copy trunk + branch weights into the fusion model
    model.trunks.load_state_dict(m_plain.trunks.state_dict())
    model.branch_net.load_state_dict(m_plain.branch_net.state_dict())
    with torch.no_grad():
        out_f = model(xb)
        out_p = m_plain(xb)
    dmax = max((a - c).abs().max().item() for a, c in zip(out_f, out_p))
    print(f"zero-init fusion == plain WIEN: max|diff| = {dmax:.2e}")
    assert dmax < 1e-5

    # 2b. Cumulative-skip wiring: gate i must be projected from
    # s_i = h_0 + ... + h_i (residual_fusion's skip[i] = skip[i-1] +
    # skip[i]), NOT from h_i alone. Randomize the still-zero gate weights
    # so the wiring is observable, then compare with a hand-computed
    # projection of the running sums.
    with torch.no_grad():
        for ml in model.fusion_gates:
            for lin in ml:
                lin.weight.normal_(0.0, 0.05)
                lin.bias.normal_(0.0, 0.05)
    xb2 = torch.randn(3, 674)
    _, gates = model._branch_slices_and_gates(xb2)
    _, hiddens = model._branch_hidden_states(xb2)
    s = hiddens[0].clone()
    for i in range(1, 4):
        s = s + hiddens[i]
        expect = model.fusion_gates[0][i](s).unsqueeze(1)
        assert torch.allclose(gates[0][i], expect, atol=1e-5), i
        alone = model.fusion_gates[0][i](hiddens[i]).unsqueeze(1)
        assert not torch.allclose(gates[0][i], alone, atol=1e-3), i
    print("cumulative-skip wiring: g_{l,i} = Linear_{l,i}(h_0+...+h_i) "
          "verified (direct h_i wiring would differ)")

    # 2c. learnable_act variant: EXACTLY the v2 function at init
    # (branch ab=0.1 -> GELU(z), a1b=0 side off; trunk a=3.0 -> sin(30z),
    # a1=0 side off) + 100 scalar params, and the side-path coefficients
    # receive gradients at step 0 (they multiply a live activation).
    xb3 = torch.randn(2, 674)
    torch.manual_seed(7)
    m_v2 = WIENFusionDeepONet(use_c2f=False)
    torch.manual_seed(7)
    m_la = WIENFusionDeepONet(use_c2f=False, learnable_act=True)
    total_la = sum(p.numel() for p in m_la.parameters())
    assert total_la == 995327, total_la  # 995,227 + 20 branch + 80 trunk
    with torch.no_grad():
        o_v2 = m_v2(xb3)
        o_la = m_la(xb3)
    dla = max((a - c).abs().max().item() for a, c in zip(o_la, o_v2))
    assert dla < 1e-6, dla
    o_la = m_la(xb3)  # fresh forward WITH grad for the backward test
    loss_la = sum(F.mse_loss(o_la[l], torch.randn_like(o_la[l]))
                  for l in range(4)) / 4.0
    loss_la.backward()
    assert m_la.br_a1b.grad.abs().sum() > 0          # branch side path alive
    assert all(t.act_a1.grad.abs().sum() > 0 for t in m_la.trunks)
    assert all(t.act_a.grad.abs().sum() > 0 for t in m_la.trunks)
    print(f"learnable_act: 995,327 params, init == v2 (max|diff| {dla:.1e}), "
          f"side paths + trunk frequencies get step-0 grads")

    # 3. Forward / predict_field / query_field shapes
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = model.to(dev)
    xb = torch.randn(2, 674, device=dev)
    preds = m(xb)
    assert [tuple(p.shape) for p in preds] == [
        (2, 484, 4), (2, 484, 12), (2, 1369, 12), (2, 4489, 12)]
    field = m.predict_field(xb)
    assert field.shape == (2, 4, 128, 128)
    xy = torch.tensor([[2.0, 2.0], [-2.0, -3.0]], device=dev)
    q = m.query_field(xb[:1], xy)
    assert q.shape == (2, 4)

    # 4. Gradients reach trunks, branch, AND every gate projection
    loss = sum(F.mse_loss(preds[l], torch.randn_like(preds[l]))
               for l in range(4)) / 4.0
    loss.backward()
    dead = [n for n, p in m.named_parameters()
            if p.grad is None or p.grad.abs().sum() == 0]
    # zero-init gates DO receive gradients (their input path is alive)
    dead_gates = [n for n in dead if "fusion_gates" in n]
    assert not dead_gates, dead_gates[:3]
    print(f"backward ok (loss={loss.item():.3f}); no dead gate grads "
          f"({sum(1 for _ in m.fusion_gates.parameters())} gate tensors)")

    # 5. c2f variant constructs and stays ~1M
    m_c2f = WIENFusionDeepONet(use_c2f=True)
    total_c2f = sum(p.numel() for p in m_c2f.parameters())
    print(f"c2f total: {total_c2f:,}")
    assert total_c2f == 999495, total_c2f
    ps = m_c2f(torch.randn(2, 674))
    assert [tuple(p.shape) for p in ps] == [
        (2, 484, 4), (2, 484, 12), (2, 1369, 12), (2, 4489, 12)]
    print("c2f (hardwired detach) ok (999,495 params)")
    print("ALL SELF-CHECKS PASSED")
