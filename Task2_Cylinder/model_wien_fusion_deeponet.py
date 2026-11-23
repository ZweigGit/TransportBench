"""
WIEN-Fusion-DeepONet for Task2: the fresh WIEN-DeepONet with layerwise
branch-to-trunk fusion in the spirit of Residual_Fusion_DeepONet.
"""

import torch
import torch.nn as nn

from model_wien_deeponet import (
    LEVEL_SHAPES_192_HAAR, SineLayer, WIENDeepONet,
)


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
    """

    def __init__(self, branch_dim=2, basis=32,
                 trunk_widths=(27, 45, 119, 274), trunk_layers=4,
                 wavelet="haar", J=3, mode="symmetric",
                 grid_shapes=LEVEL_SHAPES_192_HAAR, first_omega=30.0,
                 hidden_omega=30.0, branch_hidden=192, branch_layers=4,
                 use_c2f=False, learnable_omega=False,
                 xmin=-3.0, xmax=5.5, ymin=-3.0, ymax=3.0):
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
                             first_omega, hidden_omega, learnable_omega)
            for l in range(self.n_levels)])

        # Gate projections: branch hidden -> trunk width, per (level, layer),
        # zero-init so training starts exactly as the plain WIEN model.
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
        """Final latent plus the hidden states after each GELU (every state
        feeding the next Linear). branch_net layout: [Linear, GELU] x
        branch_layers + [Linear, Identity]."""
        h = x_branch
        hiddens = []
        modules = list(self.branch_net)
        for i in range(0, len(modules), 2):
            z = modules[i](h)
            act = modules[i + 1] if i + 1 < len(modules) else None
            h = act(z) if isinstance(act, nn.GELU) else z
            if isinstance(act, nn.GELU):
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

    # 1. Parameter budget and breakdown
    model = WIENFusionDeepONet(use_c2f=False)
    trunk_p = [sum(p.numel() for p in t.parameters()) for t in model.trunks]
    branch_p = sum(p.numel() for p in model.branch_net.parameters())
    gate_p = sum(p.numel() for p in model.fusion_gates.parameters())
    total = sum(trunk_p) + branch_p + gate_p
    print("trunk params (coarse->fine):", trunk_p)
    print(f"branch: {branch_p:,}, gates: {gate_p:,}, total: {total:,}")
    assert total == 998843, total

    # 2. Zero-init gates => start as the plain WIEN model (identity path)
    xb = torch.randn(2, 2)
    m_plain = WIENDeepONet(branch_dim=2, basis=32,
                           trunk_widths=(27, 45, 119, 274), trunk_layers=4,
                           use_c2f=False, learnable_omega=False)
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

    # 3. Forward / predict_field shapes (haar, noc2f)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = model.to(dev)
    xb = torch.randn(2, 2, device=dev)
    preds = m(xb)
    assert [tuple(p.shape) for p in preds] == [
        (2, 384, 4), (2, 384, 12), (2, 1536, 12), (2, 6144, 12)]
    field = m.predict_field(xb)
    assert field.shape == (2, 4, 128, 192)
    xy = torch.tensor([[-2.0, 2.0], [5.0, -2.5]], device=dev)
    q = m.query_field(xb[:1], xy)
    assert q.shape == (2, 4)

    # 4. Gradients reach trunks, branch, AND every gate projection
    loss = sum(F.mse_loss(preds[l], torch.randn_like(preds[l]))
               for l in range(4)) / 4.0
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
        (2, 384, 4), (2, 384, 12), (2, 1536, 12), (2, 6144, 12)]
    print(f"c2f ok ({total_c2f:,} params)")
    print("ALL SELF-CHECKS PASSED")
