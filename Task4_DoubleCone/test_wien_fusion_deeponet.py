"""Self-checks for the Task4 WIEN-Fusion-DeepONet port (direct-run, no pytest).

Checks 1-5 cover the core model: parameter budget, zero-init gate identity
with the plain WIEN base, cumulative-skip gate wiring, forward shapes on the
(17, 384) haar J=2 pyramid, and the field reconstruction head. Checks 6-10
cover the grid-native wrapper: harmonic fill, coefficient stats, the
slice-after-encode contract, the coefficient loss path, and strict-load
rebuild without the vacuum mask.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F

from model_wien_fusion_deeponet import WIENDeepONet, WIENFusionDeepONet, WienFusionGrid
from wavelet_haar import dwt2_stack, harmonic_fill, harmonic_fill_operator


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


def _jacobi_fill(fields, vac, n_iter=3000, tol=1e-10):
    """Test-local reference: Task1's iterative Laplace fill (Jacobi)."""
    fluid = (~vac).view(1, 1, *vac.shape).expand(fields.shape[0], 1, -1, -1)
    fluid = fluid.contiguous()
    f = fields.clone()
    m = fluid.to(f.dtype)
    mean_v = (f * m).sum(dim=(2, 3), keepdim=True) / m.sum(dim=(2, 3), keepdim=True)
    f = torch.where(fluid, f, mean_v)
    k = torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)
    kc = k.expand(f.shape[1], 1, 3, 3)
    ones = torch.ones_like(m)
    for _ in range(n_iter):
        nb_sum = F.conv2d(f, kc, padding=1, groups=f.shape[1])
        nb_cnt = F.conv2d(ones, k, padding=1)
        new = torch.where(fluid, f, nb_sum / nb_cnt)
        res = (new - f).abs().max()
        f = new
        if res < tol:
            break
    return f


def _synthetic_vac():
    vac = torch.zeros(17, 384, dtype=torch.bool)
    vac[6:10, 120:132] = True    # body-interior-style blob
    vac[16, 350:] = True         # outflow-corner-style edge strip
    return vac


def _flatten_band(band):
    """(B,C,H,W)->(B,P,4) or (B,C,3,H,W)->(B,P,12), Task1 layout."""
    if band.dim() == 4:
        return band.permute(0, 2, 3, 1).reshape(band.shape[0], -1, 4)
    return band.permute(0, 3, 4, 2, 1).reshape(band.shape[0], -1, 12)


def check_harmonic_fill():
    # 6. operator fill == independent Jacobi solve at vac cells; fluid cells
    #    pass through unchanged
    torch.manual_seed(3)
    vac = _synthetic_vac()
    y = torch.randn(2, 4, 17, 384)
    M = harmonic_fill_operator(vac)
    filled = harmonic_fill(y, M, vac)
    ref = _jacobi_fill(y, vac)
    d_vac = (filled[:, :, vac] - ref[:, :, vac]).abs().max().item()
    assert d_vac < 1e-4, d_vac
    assert torch.equal(filled[:, :, ~vac], y[:, :, ~vac])
    print(f"6. harmonic fill == Jacobi reference (max|diff| {d_vac:.2e}); "
          f"fluid cells unchanged")


def check_coeff_stats():
    # 7. fitted stats normalize the fitted set to max-abs exactly 1 per
    #    (level, dim); denorm inverts the normalization
    from model_wien_fusion_deeponet import WienFusionGrid
    torch.manual_seed(4)
    vac = _synthetic_vac()
    w = WienFusionGrid(WIENFusionDeepONet(use_c2f=False, learnable_act=False), vac)
    y_train = torch.randn(5, 4, 17, 384)
    w.fit_coeff_stats(y_train)
    targets = w.coef_targets(y_train)
    for l, t in enumerate(targets):
        assert t.abs().max() <= 1.0 + 1e-5, (l, t.abs().max())
        assert abs(t.abs().max().item() - 1.0) < 1e-4, (l, t.abs().max())
    # roundtrip: denorm(coef_targets(y)) == raw fill+DWT flatten
    M = harmonic_fill_operator(vac)
    filled = harmonic_fill(y_train, M, vac)
    A, Ds, _ = dwt2_stack(filled, w.m.J, w.m.wavelet)
    raw = [_flatten_band(A)] + [_flatten_band(torch.stack(d, dim=2)) for d in Ds]
    for l in range(w.m.n_levels):
        denorm = w.m._denorm(targets[l], l)
        assert torch.allclose(denorm, raw[l], atol=1e-5), l
    print("7. coeff stats: normalized max-abs == 1 on the fitted set; "
          "denorm inverts")


def check_wrapper_composition():
    # 8. the wrapper's field == inner.predict_field(branch slice of the SAME
    #    encoded tensor) — pins slice-after-encode
    from model_wien_fusion_deeponet import WienFusionGrid
    torch.manual_seed(5)
    w = WienFusionGrid(WIENFusionDeepONet(use_c2f=False), _synthetic_vac())
    w.eval()
    x_enc = torch.randn(3, 6, 17, 384)
    with torch.no_grad():
        f_wrap = w(x_enc)
        f_ref = w.m.predict_field(x_enc[:, 2:, 0, 0])
    assert torch.allclose(f_wrap, f_ref, atol=1e-6)
    assert f_wrap.shape == (3, 4, 17, 384)
    print("8. wrapper field == inner.predict_field(branch slice of x_enc)")


def check_coef_loss_path():
    # 9. coef_loss is a finite positive scalar; backward leaves no dead
    #    fusion-gate params
    from model_wien_fusion_deeponet import WienFusionGrid
    torch.manual_seed(6)
    w = WienFusionGrid(WIENFusionDeepONet(use_c2f=False), _synthetic_vac())
    y = torch.randn(2, 4, 17, 384)
    w.fit_coeff_stats(torch.randn(5, 4, 17, 384))
    x_enc = torch.randn(2, 6, 17, 384)
    out = w(x_enc, y)
    assert out.shape == (2, 4, 17, 384)
    assert w.coef_loss is not None and torch.isfinite(w.coef_loss)
    assert w.coef_loss.item() > 0
    w.coef_loss.backward()
    dead = [n for n, p in w.named_parameters()
            if p.grad is None or p.grad.abs().sum() == 0]
    dead_gates = [n for n in dead if "fusion_gates" in n]
    assert not dead_gates, dead_gates[:3]
    print(f"9. coef_loss finite ({w.coef_loss.item():.3f}); "
          "all gate params receive gradients")


def check_state_dict_roundtrip():
    # 10. strict load into a wrapper built WITHOUT vac; identical predictions
    from model_wien_fusion_deeponet import WienFusionGrid
    torch.manual_seed(7)
    w1 = WienFusionGrid(WIENFusionDeepONet(use_c2f=False), _synthetic_vac())
    w1.fit_coeff_stats(torch.randn(5, 4, 17, 384))
    w2 = WienFusionGrid(WIENFusionDeepONet(use_c2f=False), None)
    w2.load_state_dict(w1.state_dict(), strict=True)
    w1.eval(); w2.eval()
    x_enc = torch.randn(2, 6, 17, 384)
    with torch.no_grad():
        f1 = w1(x_enc)
        f2 = w2(x_enc)
    assert torch.allclose(f1, f2, atol=1e-6)
    print("10. strict state_dict roundtrip with vac=None; predictions identical")


def check_dwt_roundtrip():
    # 11. backend pin: dwt2_stack -> idwt2_stack reconstructs (17, 384)
    #     exactly through the ragged odd-side padding (never 18 rows)
    from wavelet_haar import idwt2_stack
    torch.manual_seed(8)
    x = torch.randn(3, 4, 17, 384)
    A, Ds, hw = dwt2_stack(x, 2, 'haar')
    rec = idwt2_stack(A, Ds, hw, 'haar')
    assert rec.shape == (3, 4, 17, 384), tuple(rec.shape)
    err = (rec - x).abs().max().item()
    assert err < 1e-5, err
    print(f"11. haar DWT/IDWT roundtrip on (17,384): max err {err:.2e}")


def check_target_field_glue():
    # 12. glue pin: the target path and the field path are exact inverses
    #     through the same buffers — predict_bands(coef_targets(y)) must
    #     reproduce harmonic_fill(y); a swapped subband or a K/C-order
    #     drift between _flatten_band and to_band breaks this
    torch.manual_seed(9)
    vac = _synthetic_vac()
    w = WienFusionGrid(WIENFusionDeepONet(use_c2f=False), vac)
    y = torch.randn(2, 4, 17, 384)
    w.fit_coeff_stats(torch.randn(5, 4, 17, 384))
    with torch.no_grad():
        rec = w.m.predict_bands(w.coef_targets(y))
        ref = harmonic_fill(y, w.fill_M, w.vac)
    err = (rec - ref).abs().max().item()
    assert err < 1e-5, err
    print(f"12. target/field glue: predict_bands(coef_targets(y)) == fill(y) "
          f"(max err {err:.2e})")


if __name__ == "__main__":
    check_param_budget()
    check_zero_init_identity()
    check_cumulative_skip_wiring()
    check_forward_shapes()
    check_harmonic_fill()
    check_coeff_stats()
    check_wrapper_composition()
    check_coef_loss_path()
    check_state_dict_roundtrip()
    check_dwt_roundtrip()
    check_target_field_glue()
    print("CHECKS 1-12 PASSED")
