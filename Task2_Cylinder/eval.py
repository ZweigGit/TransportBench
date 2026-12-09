import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split

from model_deeponet import BoltzmannDeepONet
from model_fno import FNO2d
from model_unet import FluidUNet
from model_vit import VisionTransformer
from model_ae import Autoencoder
from model_pt import PointTransformer
from model_mscale_deeponet import MscaleDeepONet
from model_hyperdeeponet import HyperDeepONet
from model_hyper_mscale_deeponet import HyperMscaleDeepONet
from model_c_hyperdeeponet import c_HyperDeepONet
from model_fusion_deeponet import Fusion_DeepONet
from model_residual_fusion_deeponet import Residual_Fusion_DeepONet
from model_residual_fusion_deeponet_phi import Residual_Fusion_DeepONet_Phi
from model_wavelet_deeponet import WaveletDeepONet
from model_wien_deeponet import (WIENDeepONet, EXPECTED_SHAPES,
                                 EXPECTED_SHAPES_J2)
from model_wien_fusion_deeponet import WIENFusionDeepONet
from data_loader import CylinderDataset

def get_args():
    parser = argparse.ArgumentParser(description="Evaluation Script for Task II: Cylinder Flow")
    parser.add_argument('--model', type=str, required=True,
                        choices=['deeponet', 'fno', 'unet', 'vit', 'ae', 'pt', 'mscale_deeponet', 'hyperdeeponet', 'c_hyperdeeponet', 'hyper_mscale_deeponet', 'fusion_deeponet', 'residual_fusion_deeponet', 'residual_fusion_deeponet_phi', 'wavelet_deeponet', 'wien_deeponet', 'wien_fusion_deeponet', 'wien_flat4_deeponet'],
                        help='Choose the baseline model to evaluate')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Path to dataset (default: <repo>/data/cylinder_full_2400.pt)')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to weights (default: output/<model>/best_model.pth)')
    parser.add_argument('--num_samples', type=int, default=3, help='Number of samples to visualize')
    parser.add_argument('--output_dir', type=str, default=None, help='Directory to save visualizations (default: output/<model>)')
    args = parser.parse_args()
    if args.data_path is None:
        # Resolve relative to this script, so the default works from any CWD
        # (the shared datasets live in <repo>/data, one level above this task).
        here = os.path.dirname(os.path.abspath(__file__))
        args.data_path = os.path.join(here, '..', 'data', 'cylinder_full_225.pt')
    return args

def main():
    args = get_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Starting Evaluation | Model: {args.model.upper()} | Device: {device}")

    # Create output directory
    if args.output_dir is None:
        args.output_dir = os.path.join('output', args.model)
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load test dataset
    data_mode = 'grid' if args.model in ['fno', 'unet', 'vit', 'ae'] else 'deeponet'
    if args.model.startswith('wien_'):
        data_mode = 'wien'  # (idx, branch, target): same contract as train.py
    dataset = CylinderDataset(args.data_path, mode=data_mode)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_data, test_data = random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(42))
    dataset.fit_train_normalizer(train_data.indices)
    test_loader = DataLoader(test_data, batch_size=1, shuffle=False)

    # 2. Initialize model
    if args.model == 'fno':
        model = FNO2d(modes1=12, modes2=12, width=32, in_channels=4, out_channels=4)
    elif args.model == 'unet':
        model = FluidUNet(in_channels=4, out_channels=4, base_dim=19)
    elif args.model == 'vit':
        model = VisionTransformer(img_size=(128, 192), patch_size=8, in_chans=4, out_chans=4, embed_dim=144, depth=4)
    elif args.model == 'ae':
        model = Autoencoder(in_channels=4, out_channels=4, base_width=36)
    elif args.model == 'deeponet':
        model = BoltzmannDeepONet(branch_dim=2, trunk_dim=2, hidden_dim=280, num_outputs=4)
    elif args.model == 'pt':
        model = PointTransformer(in_dim=4, out_dim=4, embed_dim=144, depth=4)
    elif args.model == 'mscale_deeponet':
        model = MscaleDeepONet(branch_dim=2, trunk_dim=2, hidden_dim=192, num_outputs=4,
                               scales=[1, 2, 4, 8, 16], depth=4, activation='GELU')
    elif args.model == 'hyperdeeponet':
        model = HyperDeepONet(branch_dim=2, trunk_dim=2, hidden_dim=78, num_outputs=4,
                              trunk_depth=3, branch_depth=3, activation='GELU')
    elif args.model == 'c_hyperdeeponet':
        # 1'' config: 1,000,099 params (~1.00M budget), trunk [2,160,160,160,128,4]
        model = c_HyperDeepONet(branch_dim=2, trunk_dim=2, hidden_dim=160, num_basis=128,
                                num_outputs=4, trunk_depth=3, branch_depth=3, activation='GELU',
                                chunk_in=2525, chunk_out=384)
    elif args.model == 'hyper_mscale_deeponet':
        model = HyperMscaleDeepONet(branch_dim=2, trunk_dim=2, hidden_dim=68, num_outputs=4,
                                    depth=4, activation='GELU')
    elif args.model == 'fusion_deeponet':
        # 1,010,034 params (~1.01M budget), branch [2,278,...,278,1112], trunk [2,278,...,278,278]
        model = Fusion_DeepONet(branch_dim=2, trunk_dim=2, hidden_dim=278, num_outputs=4,
                                depth=5, activation='GELU')
    elif args.model == 'residual_fusion_deeponet':
        # Same 1,010,034 params; branch-to-trunk gate uses 1+skip (residual)
        model = Residual_Fusion_DeepONet(branch_dim=2, trunk_dim=2, hidden_dim=278, num_outputs=4,
                                         depth=5, activation='GELU')
    elif args.model == 'residual_fusion_deeponet_phi':
        # 1,010,016 params; Phi (B-spline) trunk activation, no trunk sin term
        model = Residual_Fusion_DeepONet_Phi(branch_dim=2, trunk_dim=2, hidden_dim=278, num_outputs=4,
                                             depth=5, activation='GELU')
    elif args.model == 'wavelet_deeponet':
        # 991,748 real dof (~1.00M budget); complex trunk params count as 2
        model = WaveletDeepONet(branch_dim=2, trunk_dim=2, branch_hidden=256,
                                trunk_hidden=256, branch_depth=5, trunk_depth=5,
                                basis_size=128, w0=3.0, s0=3.0)
    elif args.model.startswith('wien_'):
        # Config lives in the defaults; infer use_c2f (level-1 trunk input
        # width), the wavelet (grid_0 size: haar 384 vs db4 660),
        # fusion-vs-plain (gate keys) and the trunk widths from the
        # checkpoint. Class defaults only if no checkpoint exists yet.
        ckpt_guess = args.checkpoint or os.path.join('output', args.model, 'best_model.pth')
        # grid_0 point count identifies (wavelet, J): J=3 LL3 sizes
        # 384/468/660/825 and J=2 LL2 sizes 1536/1700/1961/2240 are disjoint
        WAV_BY_G0 = {}
        for Jx, table in ((3, EXPECTED_SHAPES), (2, EXPECTED_SHAPES_J2)):
            for wname, sh in table.items():
                WAV_BY_G0[sh[0][0] * sh[0][1]] = (wname, Jx)
        wav, J, shapes, use_c2f = 'haar', 3, EXPECTED_SHAPES['haar'], True
        widths, is_fusion = None, False
        if os.path.exists(ckpt_guess):
            sd = torch.load(ckpt_guess, map_location='cpu', weights_only=True)
            use_c2f = sd['trunks.1.net.0.linear.weight'].shape[1] > 2
            g0 = sd.get('grid_0')
            if g0 is not None:
                wav, J = WAV_BY_G0[g0.shape[0]]
                shapes = (EXPECTED_SHAPES if J == 3 else EXPECTED_SHAPES_J2)[wav]
            is_fusion = 'fusion_gates.0.0.weight' in sd
            # LearnableAct has scalars where plain GELU has no params at all;
            # learnable_act also makes every trunk omega learnable
            learn_act = 'branch_net.1.a' in sd
            learn_omega = 'trunks.0.net.0.log_omega' in sd
            if is_fusion:
                widths = tuple(sd[f'trunks.{l}.net.0.linear.weight'].shape[0]
                               for l in range(J + 1))
        if is_fusion:
            model = WIENFusionDeepONet(use_c2f=use_c2f, wavelet=wav, J=J,
                                       grid_shapes=shapes, trunk_widths=widths,
                                       learnable_act=learn_act,
                                       learnable_omega=learn_omega)
        else:
            model = WIENDeepONet(use_c2f=use_c2f, wavelet=wav, J=J,
                                 grid_shapes=shapes)

    model = model.to(device)

    # 3. Load model weights
    if args.checkpoint is None:
        args.checkpoint = os.path.join('output', args.model, 'best_model.pth')
    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print(f"Loaded weights from {ckpt_path}")

    # 4. Calculate evaluation metrics and collect samples for visualization
    total_mae = 0.0
    total_mse = 0.0
    total_l2_error = 0.0
    criterion_mae = nn.L1Loss(reduction='sum')
    criterion_mse = nn.MSELoss(reduction='sum')

    GRID_H, GRID_W = 128, 192
    samples_to_plot = []
    var_names = ['rho', 'u', 'v', 'T']

    # Load full dataset for cylinder mask (visualization only)
    full_dataset = CylinderDataset(args.data_path, mode='grid')

    # Fluid-only metrics: exclude cylinder-interior filler points (same
    # protocol as the training loss)
    fluid = dataset.fluid_mask                      # [H*W] bool
    n_fluid = int(fluid.sum().item())
    fluid = fluid.to(device)
    fluid_2d = fluid.view(GRID_H, GRID_W)           # for grid-mode [B, C, H, W] tensors
    print(f"Fluid-only metrics: {n_fluid}/{fluid.numel()} points")

    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if data_mode == 'grid':
                x, y = batch[0].to(device), batch[1].to(device)
                pred = model(x)
                y_m, pred_m = y[:, :, fluid_2d], pred[:, :, fluid_2d]
            elif data_mode == 'wien':
                x_branch, y = batch[1].to(device), batch[2].to(device)
                # IDWT reconstruction (B, 4, H, W) -> flat (B, H*W, 4)
                pred = model.predict_field(x_branch).permute(
                    0, 2, 3, 1).reshape(y.shape[0], -1, 4)
                y_m, pred_m = y[:, fluid], pred[:, fluid]
            else:
                x_branch, x_trunk, y = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                x_branch = x_branch[:, :2]
                x_trunk = x_trunk[0]
                pred = model(x_branch, x_trunk)
                y_m, pred_m = y[:, fluid], pred[:, fluid]

            total_mae += criterion_mae(pred_m, y_m).item()
            total_mse += criterion_mse(pred_m, y_m).item()
            l2_err = torch.norm(pred_m - y_m, p=2) / (torch.norm(y_m, p=2) + 1e-8)
            total_l2_error += l2_err.item()

            # Collect samples for visualization
            if i < args.num_samples:
                if data_mode == 'grid':
                    gt_sample = y[0].cpu().numpy()          # [4, H, W]
                    pred_sample = pred[0].cpu().numpy()     # [4, H, W]
                else:
                    gt_sample = y[0].view(GRID_H, GRID_W, 4).permute(2, 0, 1).cpu().numpy()
                    pred_sample = pred[0].view(GRID_H, GRID_W, 4).permute(2, 0, 1).cpu().numpy()

                # Cylinder mask for visualization
                mask_2d = full_dataset.mask[i][0].cpu().numpy()  # [H, W]

                samples_to_plot.append({
                    'gt': gt_sample,
                    'pred': pred_sample,
                    'mask': mask_2d,
                    'index': i
                })

    num_samples = len(test_loader.dataset)
    num_elements = num_samples * n_fluid * 4

    final_mae = total_mae / num_elements
    final_mse = total_mse / num_elements
    final_rel_l2 = total_l2_error / num_samples

    print("-" * 50)
    print(f"Final Results for {args.model.upper()}:")
    print(f"Mean Absolute Error (MAE) : {final_mae:.4g}")
    print(f"Mean Squared Error (MSE)  : {final_mse:.4g}")
    print(f"Relative L2 Error         : {final_rel_l2:.4g}")
    print("-" * 50)

    # Save eval results
    eval_file = os.path.join(args.output_dir, 'eval_results.txt')
    with open(eval_file, 'w', encoding='utf-8') as f:
        f.write(f"Model       : {args.model.upper()}\n")
        f.write(f"Checkpoint  : {ckpt_path}\n")
        f.write(f"Metric space: normalized [0,1], fluid-only ({n_fluid} pts)\n")
        transforms = [f"{v}={dataset.stats[v]['transform']}"
                      for v in dataset.stats if dataset.stats[v].get('transform', 'identity') != 'identity']
        if transforms:
            f.write(f"Channel transforms: {', '.join(transforms)} (metrics are in that space)\n")
        f.write(f"MAE         : {final_mae:.4g}\n")
        f.write(f"MSE         : {final_mse:.4g}\n")
        f.write(f"RL2E        : {final_rel_l2:.4g}\n")
    print(f"Saved eval results to: {eval_file}")

    # 5. Generate visualizations for multiple samples and variables
    print(f"\nGenerating visualizations for {len(samples_to_plot)} samples...")

    for sample_data in samples_to_plot:
        sample_idx = sample_data['index']
        gt = sample_data['gt']       # [4, H, W]
        pred = sample_data['pred']   # [4, H, W]
        mask = sample_data['mask']   # [H, W]

        fig, axes = plt.subplots(4, 3, figsize=(15, 16))

        for var_idx, var_name in enumerate(var_names):
            gt_var = gt[var_idx]
            pred_var = pred[var_idx]
            err_var = np.abs(gt_var - pred_var)

            # Apply mask for visualization
            gt_var_masked = np.ma.masked_where(mask < 0.5, gt_var)
            pred_var_masked = np.ma.masked_where(mask < 0.5, pred_var)
            err_var_masked = np.ma.masked_where(mask < 0.5, err_var)

            vmin = min(gt_var_masked.min(), pred_var_masked.min())
            vmax = max(gt_var_masked.max(), pred_var_masked.max())

            # Ground Truth
            im0 = axes[var_idx, 0].imshow(gt_var_masked, cmap='jet', vmin=vmin, vmax=vmax)
            axes[var_idx, 0].set_title(f"GT - {var_name}", fontsize=12)
            axes[var_idx, 0].axis('off')
            plt.colorbar(im0, ax=axes[var_idx, 0], fraction=0.046, pad=0.04)

            # Prediction
            im1 = axes[var_idx, 1].imshow(pred_var_masked, cmap='jet', vmin=vmin, vmax=vmax)
            axes[var_idx, 1].set_title(f"Pred - {var_name}", fontsize=12)
            axes[var_idx, 1].axis('off')
            plt.colorbar(im1, ax=axes[var_idx, 1], fraction=0.046, pad=0.04)

            # Error
            im2 = axes[var_idx, 2].imshow(err_var_masked, cmap='hot')
            axes[var_idx, 2].set_title(f"Error - {var_name}", fontsize=12)
            axes[var_idx, 2].axis('off')
            plt.colorbar(im2, ax=axes[var_idx, 2], fraction=0.046, pad=0.04)

        plt.suptitle(f"{args.model.upper()} - Sample {sample_idx}", fontsize=16, y=0.995)
        plt.tight_layout()

        save_fig_path = os.path.join(args.output_dir, f"sample_{sample_idx}.png")
        plt.savefig(save_fig_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_fig_path}")

    print(f"\nAll visualizations saved to {args.output_dir}/")

if __name__ == "__main__":
    main()
