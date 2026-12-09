"""Self-checks for the Task4 WIEN-Fusion-DeepONet port (direct-run, no pytest).

Covers the core model (Task 1): parameter budget, zero-init gate identity
with the plain WIEN base, cumulative-skip gate wiring, forward shapes on the
(17, 384) haar J=2 pyramid, and the field reconstruction head. The wrapper
checks (6-10) live in the same file and are added with the wrapper.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from model_wien_fusion_deeponet import WIENDeepONet, WIENFusionDeepONet


def check_param_budget():
    # 1. bare base (learnable_act off): trunks [139032, 139584, 139584],
    #    branch 188556, gates 396808
    m = WIENFusionDeepONet(learnable_act=False)
    trunk_p = [sum(p.numel() for p in t.parameters()) for t in m.trunks]
    branch_p = sum(p.numel() for p in m.branch_net.parameters())
    gate_p = sum(p.numel() for p in m.fusion_gates.parameters())
    total = sum(trunk_p) + branch_p + gate_p
    assert trunk_p == [139032, 139584, 139584], trunk_p
    assert branch_p == 188556, branch_p
    assert gate_p == 396808, gate_p
    assert total == 1_003_564, total

    # 2. learnable_act on (the default): +32 = 20 branch scalars + 12 log_omegas
    total_la = sum(p.numel() for p in WIENFusionDeepONet().parameters())
    assert total_la == 1_003_596, total_la
    print(f"1-2. params: bare {total:,}, learnable_act {total_la:,}")


def check_zero_init_identity():
    # 3. zero-init gates => fusion forward equals the plain WIEN base given
    #    the same trunk + branch weights
    torch.manual_seed(0)
    fusion = WIENFusionDeepONet(use_c2f=False, learnable_act=False)
    plain = WIENDeepONet(use_c2f=False, learnable_omega=False)
    fusion.trunks.load_state_dict(plain.trunks.state_dict())
    fusion.branch_net.load_state_dict(plain.branch_net.state_dict())
    xb = torch.randn(3, 4)
    with torch.no_grad():
        out_f = fusion(xb)
        out_p = plain(xb)
    dmax = max((a - c).abs().max().item() for a, c in zip(out_f, out_p))
    assert dmax < 1e-5, dmax
    print(f"3. zero-init gates == plain WIEN: max|diff| = {dmax:.2e}")


def check_cumulative_skip_wiring():
    # 4. gate i is projected from the running sum s_i = h_0 + ... + h_i
    torch.manual_seed(1)
    m = WIENFusionDeepONet(use_c2f=False, learnable_act=False)
    with torch.no_grad():
        for ml in m.fusion_gates:
            for lin in ml:
                lin.weight.normal_(0.0, 0.05)
                lin.bias.normal_(0.0, 0.05)
    xb = torch.randn(3, 4)
    _, gates = m._branch_slices_and_gates(xb)
    _, hiddens = m._branch_hidden_states(xb)
    s = hiddens[0].clone()
    for i in range(1, len(hiddens)):
        s = s + hiddens[i]
        expect = m.fusion_gates[0][i](s).unsqueeze(1)
        assert torch.allclose(gates[0][i], expect, atol=1e-5), i
        alone = m.fusion_gates[0][i](hiddens[i]).unsqueeze(1)
        assert not torch.allclose(gates[0][i], alone, atol=1e-3), i
    print("4. cumulative-skip gate wiring verified (h_0+...+h_i, not h_i)")


def check_forward_shapes():
    # 5. per-level coefficient shapes on haar J=2 over (17, 384) and the
    #    IDWT field head
    torch.manual_seed(2)
    m = WIENFusionDeepONet(use_c2f=False)
    preds = m(torch.randn(2, 4))
    assert [tuple(p.shape) for p in preds] == [
        (2, 480, 4), (2, 480, 12), (2, 1728, 12)], \
        [tuple(p.shape) for p in preds]
    field = m.predict_field(torch.randn(2, 4))
    assert field.shape == (2, 4, 17, 384), tuple(field.shape)
    print(f"5. forward shapes ok; field {tuple(field.shape)}")


if __name__ == "__main__":
    check_param_budget()
    check_zero_init_identity()
    check_cumulative_skip_wiring()
    check_forward_shapes()
    print("CHECKS 1-5 PASSED")
