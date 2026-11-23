"""Subsample the cylinder dataset to a 15x15 (Kn x Ma) parameter grid.

Takes 15 evenly-spaced values (endpoints included) from each axis of the
full 48x50 grid, keeps the 225 samples whose (Kn, Ma) are both selected,
and saves a .pt with the identical structure (input_params / flow_label /
mask / grid_coords / flow_stats), so CylinderDataset loads it unchanged.
Stored [-1,1] values and flow_stats stay in the FULL-dataset space;
fit_train_normalizer re-normalizes from the stored values at load time.
"""

import os

import torch

FULL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         '..', 'data', 'cylinder_full_2400.pt')
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'data', 'cylinder_full_225.pt')
N_PER_AXIS = 15


def main():
    data = torch.load(FULL_PATH, map_location='cpu', weights_only=True)
    params = data['input_params']  # (2400, 2) = (Kn, Ma)

    kn_vals = params[:, 0].unique()
    ma_vals = params[:, 1].unique()
    assert kn_vals.numel() * ma_vals.numel() == params.shape[0], \
        "input_params is not a full Kn x Ma grid"

    # Evenly-spaced picks per axis (endpoints included; spacing > 1 index
    # on both axes, so no duplicates)
    kn_pick = kn_vals[torch.linspace(0, kn_vals.numel() - 1, N_PER_AXIS).round().long()]
    ma_pick = ma_vals[torch.linspace(0, ma_vals.numel() - 1, N_PER_AXIS).round().long()]
    assert kn_pick.numel() == N_PER_AXIS and ma_pick.numel() == N_PER_AXIS

    # Keep samples on the picked sub-grid, ordered by (Kn, Ma) grid position
    ki = torch.searchsorted(kn_vals, params[:, 0])
    mi = torch.searchsorted(ma_vals, params[:, 1])
    # searchsorted maps by value; a 1-ulp drift in a stored parameter would
    # silently pick the wrong grid cell, so require exact membership
    assert torch.equal(kn_vals[ki], params[:, 0]), "Kn values off-grid"
    assert torch.equal(ma_vals[mi], params[:, 1]), "Ma values off-grid"
    keep = torch.isin(ki, torch.searchsorted(kn_vals, kn_pick)) & \
        torch.isin(mi, torch.searchsorted(ma_vals, ma_pick))
    order = torch.argsort(ki[keep] * ma_vals.numel() + mi[keep])

    small = {
        'input_params': params[keep][order],
        'flow_label': data['flow_label'][keep][order],
        'mask': data['mask'][keep][order],
        'grid_coords': data['grid_coords'][keep][order],
        'flow_stats': data['flow_stats'],
    }
    assert small['input_params'].shape[0] == N_PER_AXIS ** 2

    torch.save(small, OUT_PATH)
    print(f"Saved {OUT_PATH}")
    print(f"Kn ({N_PER_AXIS}): {[round(v, 4) for v in kn_pick.tolist()]}")
    print(f"Ma ({N_PER_AXIS}): {[round(v, 4) for v in ma_pick.tolist()]}")
    print(f"samples: {small['input_params'].shape[0]}")

    # Round-trip check through the task's own loader
    from data_loader import CylinderDataset
    ds = CylinderDataset(OUT_PATH, mode='deeponet')
    assert ds.n_samples == N_PER_AXIS ** 2
    assert len(ds) == N_PER_AXIS ** 2
    b, t, y = ds[0]
    print(f"loader OK: branch {tuple(b.shape)}, trunk {tuple(t.shape)}, "
          f"target {tuple(y.shape)}")


if __name__ == '__main__':
    main()
