import torch
from torch.utils.data import Dataset

class CylinderDataset(Dataset):
    def __init__(self, pt_path, mode='deeponet'):
        """
        Cylinder flow dataset loader
        """
        super().__init__()
        self.mode = mode.lower()
        
        print(f"Loading cylinder data from {pt_path}...")
        data_dict = torch.load(pt_path)
        
        self.input_params = data_dict["input_params"]  # [N, 2] -> Kn, Ma
        self.flow_label   = data_dict["flow_label"]    # [N, 128, 192, 4] -> Flow fields
        self.mask         = data_dict["mask"]          # [N, 1, 128, 192] -> Cylinder mask
        self.grid_coords  = data_dict["grid_coords"]   # [N, 128, 192, 2] -> Coordinates
        self.stats        = data_dict["flow_stats"]    # Statistics for denormalization
        
        self.n_samples = self.flow_label.shape[0]
        self.H, self.W = self.flow_label.shape[1], self.flow_label.shape[2]
        self.train_min = None
        self.train_max = None

        # Fluid points (outside cylinder), shared grid: [H*W] bool, True where
        # EVERY sample marks fluid (mask >= 0.5). Cylinder-interior cells are
        # non-physical fillers and are excluded from training/val loss
        # (Task4 vacuum-mask protocol).
        self.fluid_mask = (self.mask[:, 0] >= 0.5).all(dim=0).reshape(-1)
        print(f"Data loaded. Samples: {self.n_samples}, Grid: {self.H}x{self.W}, "
              f"Fluid points: {self.fluid_mask.sum().item()}/{self.fluid_mask.numel()}")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        target = self.flow_label[idx].permute(2, 0, 1)  # (128, 192, 4) -> (4, 128, 192)
        
        if self.mode == 'deeponet':
            branch_in = self.input_params[idx]  # [2] (Kn, Ma)
            trunk_in = self.grid_coords[idx].reshape(-1, 2)  # [24576, 2]
            target_flat = self.flow_label[idx].reshape(-1, 4)  # [24576, 4]
            return branch_in, trunk_in, target_flat

        elif self.mode == 'grid':
            # Grid mode for FNO, U-Net, ViT, AutoEncoder
            kn_ma = self.input_params[idx].view(2, 1, 1).expand(-1, self.H, self.W)
            coords = self.grid_coords[idx].permute(2, 0, 1)
            x_input = torch.cat([kn_ma, coords], dim=0)  # [4, H, W]
            return x_input, target

        elif self.mode == 'wien':
            # WIEN-DeepONet: dataset index (coefficient targets live in a
            # precomputed cache) + branch input + flat target for eval loss.
            # Flatten from flow_label (H, W, C) directly: `target` above is
            # permuted C-first and reshaping it would scramble the rows.
            return idx, self.input_params[idx], self.flow_label[idx].reshape(-1, 4)

        elif self.mode == 'point':
            # Point mode for Point Transformer
            kn_ma = self.input_params[idx].view(2, 1, 1).expand(-1, self.H, self.W)
            coords = self.grid_coords[idx].permute(2, 0, 1)
            x_input = torch.cat([kn_ma, coords], dim=0)
            x_input = x_input.permute(1, 2, 0).reshape(-1, 4)  # [H*W, 4]
            target_flat = target.permute(1, 2, 0).reshape(-1, 4)  # [H*W, 4]
            return x_input, target_flat

    def fit_train_normalizer(self, train_indices):
        """Re-normalize flow_label in place: un-normalize stored [-1,1] (full-data stats),
        then min-max normalize to [0,1] with per-channel stats from TRAIN split only.

        All arithmetic happens in the file's own value space. For channels stored
        as log10 (flow_stats[...]['transform'] == 'log10', i.e. rho in the default
        cylinder_full_2400.pt) that space is log10 of the physical field, so the
        [0,1] values the loss sees are log-space as well. denormalize() maps
        those back to physical values.
        """
        self.train_min, self.train_max = {}, {}
        for i, var in enumerate(self.stats.keys()):
            gmin, gmax = self.stats[var]['min'], self.stats[var]['max']
            v = self.flow_label[train_indices][..., i]  # (T, H, W) stored in [-1,1]
            vphys = (v + 1.0) / 2.0 * (gmax - gmin) + gmin
            tmin, tmax = vphys.min(), vphys.max()
            self.train_min[var], self.train_max[var] = float(tmin), float(tmax)
            rng = tmax - tmin
            rng = rng if rng > 1e-12 else 1.0
            # affine from stored z in [-1,1] to train-only [0,1]: v2 = a*z + b
            a = (gmax - gmin) / (2.0 * rng)
            b = ((gmax + gmin) / 2.0 - tmin) / rng
            self.flow_label[..., i] = self.flow_label[..., i] * a + b
        print(f"Train-only min-max normalization applied: {len(train_indices)} train samples.")
        for var in self.stats.keys():
            if self.stats[var].get('transform', 'identity') != 'identity':
                print(f"  note: channel '{var}' is stored as {self.stats[var]['transform']}; "
                      f"[0,1] values are in that space, not physical units.")

    def denormalize(self, tensor, var_name):
        """Denormalize from [0, 1] train-only to physical values.

        Inverts the stored transform as well: a log10 channel is exponentiated
        back before the affine map, so the result is in physical units.
        """
        if self.train_min is None:
            raise RuntimeError("fit_train_normalizer() must be called before denormalize()")
        _min, _max = self.train_min[var_name], self.train_max[var_name]
        out = tensor * (_max - _min) + _min
        if self.stats[var_name].get('transform', 'identity') == 'log10':
            out = torch.pow(10.0, out)
        return out
