import os
import argparse
import random
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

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
from model_wien_deeponet import (WIENDeepONet, build_or_load_coef_cache,
                                 EXPECTED_SHAPES)
from model_wien_fusion_deeponet import WIENFusionDeepONet
from data_loader import CylinderDataset

def get_args():
    parser = argparse.ArgumentParser(description="TransportBench - Task II: Cylinder Flow")
    parser.add_argument('--model', type=str, required=True,
                        choices=['deeponet', 'fno', 'unet', 'vit', 'ae', 'pt', 'mscale_deeponet', 'hyperdeeponet', 'c_hyperdeeponet', 'hyper_mscale_deeponet', 'fusion_deeponet', 'residual_fusion_deeponet', 'residual_fusion_deeponet_phi', 'wavelet_deeponet', 'wien_deeponet', 'wien_fusion_deeponet', 'wien_flat4_deeponet'],
                        help='Choose the baseline model')
    parser.add_argument('--epochs', type=int, default=2500, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=48, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Path to dataset (default: <repo>/data/cylinder_full_2400.pt)')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Directory to save models (default: output/<model>)')
    parser.add_argument('--use_c2f', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='WIEN models: coarse-to-fine conditioning (hardwired detach)')
    parser.add_argument('--wavelet', type=str, default=None, choices=['haar', 'db2', 'db4', 'db6'],
                        help='WIEN models: DWT wavelet (default: haar for wien_deeponet/wien_fusion, db4 for the db4 ablation lineage)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Global RNG seed (model init + batch shuffle); the 80/20 data split generator stays fixed at 42 so the protocol never moves')
    args = parser.parse_args()
    if args.data_path is None:
        # Resolve relative to this script, so the default works from any CWD
        # (the shared datasets live in <repo>/data, one level above this task).
        here = os.path.dirname(os.path.abspath(__file__))
        args.data_path = os.path.join(here, '..', 'data', 'cylinder_full_225.pt')
    if args.wavelet is None:
        # Plain wien and fusion default to haar (plain: 0.03264 vs db4
        # 0.03592; fusion: 2026-12-10 flat3 multi-seed haar 0.01343+/-0.00054
        # vs db4 0.01313+/-0.00067, Welch t=+0.70 ns -- db4's nominal -2.3%
        # is inside seed noise, and haar matches the Task1 fusion default).
        # The flat4 ablation keeps db4.
        if args.model in ('wien_deeponet', 'wien_fusion_deeponet'):
            args.wavelet = 'haar'
        else:
            args.wavelet = 'db4'
    return args

def main():
    args = get_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Fix random seeds for reproducibility. The data split (below) keeps its
    # own fixed generator at 42, so --seed varies only init + batch order.
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Starting Task II Training | Model: {args.model.upper()} | Device: {device}")

    # Save to output/<model>/, aligned with Task1 structure
    args.save_dir = args.save_dir or os.path.join('output', args.model)
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, f"best_model.pth")

    # Determine data loading mode: grid-based vs coordinate-based
    data_mode = 'grid' if args.model in ['fno', 'unet', 'vit', 'ae'] else 'deeponet'
    if args.model.startswith('wien_'):
        data_mode = 'wien'

    dataset = CylinderDataset(args.data_path, mode=data_mode)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_data, test_data = random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(42))
    dataset.fit_train_normalizer(train_data.indices)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    # Initialize model
    if args.model == 'fno':
        model = FNO2d(modes1=12, modes2=12, width=32, in_channels=4, out_channels=4)
    elif args.model == 'unet':
        model = FluidUNet(in_channels=4, out_channels=4, base_dim=19)
    elif args.model == 'vit':
        model = VisionTransformer(img_size=(128, 192), patch_size=8, in_chans=4, out_chans=4, embed_dim=144, depth=4)
    elif args.model == 'ae':
        model = Autoencoder(in_channels=4, out_channels=4, base_width=36)
    elif args.model == 'deeponet':
        model = BoltzmannDeepONet(branch_dim=2, trunk_dim=2, hidden_dim=280, num_outputs=4, depth=5)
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
        # 989,188 real dof (~0.99M budget, LN-free branch); complex trunk params count as 2
        model = WaveletDeepONet(branch_dim=2, trunk_dim=2, branch_hidden=256,
                                trunk_hidden=256, branch_depth=5, trunk_depth=5,
                                basis_size=128, w0=3.0, s0=3.0)
    elif args.model == 'wien_deeponet':
        # Task1 WIEN port, Task2 domain baked into the defaults. Wavelet
        # switch: EXPECTED_SHAPES[w] (param count is wavelet-independent).
        model = WIENDeepONet(use_c2f=args.use_c2f, wavelet=args.wavelet,
                             grid_shapes=EXPECTED_SHAPES[args.wavelet])
    elif args.model == 'wien_fusion_deeponet':
        # Layerwise residual branch->trunk fusion (zero-init gates).
        # Defaults = the flat3 config (2026-12-08 transplant; wavelet haar
        # since 2026-12-10): J=2 (three bands LL2+J2+J1), flat ladder
        # (194/160/160, ~139k/trunk), learnable_act, noc2f; 1,003,212
        # params. 225-protocol RL2E (haar, seeds 42/1/2/3)
        # 0.01343 +/- 0.00054; the old J=3 geometric ladder default was
        # 0.01586 (seed 42).
        # learnable_act is a model-level constructor arg (class default
        # True; no CLI flag) -- the factory relies on the defaults.
        model = WIENFusionDeepONet(use_c2f=args.use_c2f, wavelet=args.wavelet)
    elif args.model == 'wien_flat4_deeponet':
        # Mirror of the Task1 flat ladder: all four levels trained (no
        # structural zeros), per-level trunk params equalized
        # (98,372/98,305/98,305/98,305), level 0 one notch wider to offset
        # its smaller head. learnable_act on, noc2f, db4; 999,131 params.
        # J=3 passed explicitly (the fusion default is J=2 since the flat3
        # transplant). Registered as the ablation record for "restore the
        # J2/J1 bands" (0.01547 vs the fused-J=2 default's 0.01335 db4).
        model = WIENFusionDeepONet(use_c2f=False, wavelet=args.wavelet, J=3,
                                   grid_shapes=EXPECTED_SHAPES[args.wavelet],
                                   trunk_widths=(160, 127, 127, 127),
                                   learnable_act=True)

    model = model.to(device)
    print(f"Model Parameters: {sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters()) / 1e6:.2f} M")

    # WIEN family trains in wavelet-coefficient space: precompute the
    # harmonic-fill + DWT coefficient targets (train-set normalized) once.
    # Cache name/fingerprint follow the wavelet set in the factory above.
    wien_targets = None
    if args.model.startswith('wien_'):
        wav = model.wavelet_cfg['wave']
        J = model.wavelet_cfg['J']
        # J=3 keeps the historical cache name; other depths get a suffix
        # (the fingerprint inside also checks wavelet/J/mode + data file)
        cname = f'coef_cache_{wav}.pt' if J == 3 else f'coef_cache_{wav}_J{J}.pt'
        cache = build_or_load_coef_cache(
            args.data_path,
            os.path.join('output', 'wien_deeponet', cname),
            wavelet=wav, J=J, device=device)
        model.load_coeff_stats(cache)
        wien_targets = cache['targets']  # list of (N, P_l, o_l), normalized

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Paper: no scheduler for Tasks I-III
    # Fluid-only points for all losses (cylinder interior excluded, Task4
    # vacuum-mask protocol); grid models index [B, C, H, W] with the 2D view
    fluid = dataset.fluid_mask.to(device)                       # [H*W] bool
    fluid_2d = fluid.view(128, 192)

    best_test_loss = float('inf')
    history = {'train_loss': [], 'test_loss': []}

    print("Training Started...")
    pbar = tqdm(range(args.epochs), desc="Training")
    for epoch in pbar:
        # --- Train Phase ---
        model.train()
        train_loss_acc = 0.0
        for batch in train_loader:
            optimizer.zero_grad()

            if data_mode == 'grid':
                x, y = batch[0].to(device), batch[1].to(device)
                pred = model(x)
                loss = torch.nn.functional.mse_loss(pred[:, :, fluid_2d], y[:, :, fluid_2d])
            elif data_mode == 'wien':
                # Coefficient-space MSE against cached normalized targets;
                # chunked forward/backward to bound activation memory.
                batch_idx = batch[0]
                x_branch = batch[1].to(device)
                tgt = [t[batch_idx].to(device) for t in wien_targets]
                B = x_branch.shape[0]
                loss_val = 0.0
                for s in range(0, B, 8):
                    e = min(s + 8, B)
                    preds = model(x_branch[s:e])
                    chunk = model.level_loss(
                        preds, [t[s:e] for t in tgt],
                        progress=epoch / max(1, args.epochs - 1))
                    (chunk * (e - s) / B).backward()
                    loss_val += chunk.item() * (e - s) / B
                # The c2f cascade can ignite (Task1 probe_wien_grad): cap
                # the step norm so a heavy-tailed gradient cannot catapult
                # the weights. Healthy norms are far below the cap.
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss_acc += loss_val
                continue  # backward/step/accumulate already done above
            else:
                x_branch, x_trunk, y = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                x_branch = x_branch[:, :2]  # (Kn, Ma)
                x_trunk = x_trunk[0]  # All samples share the same grid
                pred = model(x_branch, x_trunk)
                loss = torch.nn.functional.mse_loss(pred[:, fluid], y[:, fluid])

            loss.backward()
            optimizer.step()
            train_loss_acc += loss.item()

        avg_train_loss = train_loss_acc / len(train_loader)
        history['train_loss'].append(avg_train_loss)

        # --- Test Phase ---
        model.eval()
        test_loss_acc = 0.0
        with torch.no_grad():
            for batch in test_loader:
                if data_mode == 'grid':
                    x, y = batch[0].to(device), batch[1].to(device)
                    pred = model(x)
                    loss = torch.nn.functional.mse_loss(pred[:, :, fluid_2d], y[:, :, fluid_2d])
                elif data_mode == 'wien':
                    # Checkpoint selection metric: reconstructed-field
                    # fluid-only MSE (same protocol as every other model)
                    x_branch = batch[1].to(device)
                    y = batch[2].to(device)
                    pred = model.predict_field(x_branch)  # (B, 4, H, W)
                    pred = pred.permute(0, 2, 3, 1).reshape(y.shape[0], -1, 4)
                    loss = torch.nn.functional.mse_loss(pred[:, fluid], y[:, fluid])
                else:
                    x_branch, x_trunk, y = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                    x_branch = x_branch[:, :2]
                    x_trunk = x_trunk[0]
                    pred = model(x_branch, x_trunk)
                    loss = torch.nn.functional.mse_loss(pred[:, fluid], y[:, fluid])

                test_loss_acc += loss.item()

        avg_test_loss = test_loss_acc / len(test_loader)
        history['test_loss'].append(avg_test_loss)

        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            torch.save(model.state_dict(), save_path)
            saved_flag = True
        else:
            saved_flag = False

        pbar.set_postfix({
            'train': f'{avg_train_loss:.4g}',
            'test': f'{avg_test_loss:.4g}',
            'best': f'{best_test_loss:.4g}',
            'lr': f'{optimizer.param_groups[0]["lr"]:.2e}',
        })
        if saved_flag and (epoch + 1) % 50 == 0:
            tqdm.write(f"  [BEST SAVED @ epoch {epoch+1}]")

    print(f"Training Complete! Best Test Loss: {best_test_loss:.4g}. Model saved to {save_path}")

    # Save loss history
    np.save(os.path.join(args.save_dir, 'history.npy'), history)

    # Save loss curve plot
    fig_path = os.path.join(args.save_dir, 'loss_curve.png')
    plt.figure(figsize=(8, 5))
    plt.plot(history['train_loss'], label='Train', alpha=0.8)
    plt.plot(history['test_loss'], label='Test', alpha=0.8)
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{args.model.upper()} Loss Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Loss curve saved to {fig_path}")

if __name__ == "__main__":
    main()
