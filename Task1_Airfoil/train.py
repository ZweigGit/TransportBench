import os
import argparse
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm


from model_deeponet import BoltzmannDeepONet
from model_fno import FNO2d
from model_unet import FluidUNet
from model_vit import VisionTransformer
from model_ae import AutoEncoder
from model_pt import PointTransformerONet
from model_mscale_deeponet import MscaleDeepONet
from model_hyperdeeponet import HyperDeepONet
from model_hyper_mscale_deeponet import HyperMscaleDeepONet
from model_hyper_wavelet_deeponet import HyperWaveletDeepONet
from model_c_hyperdeeponet import c_HyperDeepONet
from model_fusion_deeponet import Fusion_DeepONet
from model_residual_fusion_deeponet import Residual_Fusion_DeepONet
from model_wavelet_deeponet import WaveletDeepONet
from model_mwavelet_deeponet import MwaveletDeepONet
from model_wien_deeponet import (WIENDeepONet, build_or_load_coef_cache)
from model_wien_fusion_deeponet import WIENFusionDeepONet
# Import custom Dataset
from data_loader import AirfoilDataset

def get_args():
    parser = argparse.ArgumentParser(description="TransportBench - Task I: Airfoil Flow")
    parser.add_argument('--model', type=str, required=True,
                        choices=['deeponet', 'fno', 'unet', 'vit', 'ae', 'pt', 'mscale_deeponet', 'hyperdeeponet', 'c_hyperdeeponet', 'hyper_mscale_deeponet', 'hyper_wavelet_deeponet', 'fusion_deeponet', 'residual_fusion_deeponet', 'wavelet_deeponet', 'mwavelet_deeponet', 'wien_deeponet', 'wien_fusion_deeponet'],
                        help='Choose the baseline model')
    parser.add_argument('--epochs', type=int, default=2500, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Path to dataset (default: <repo>/data/airfoil_unified_128x128.pt)')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Directory to save models (default: output/<model>)')
    parser.add_argument('--use_c2f', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='WIEN models: coarse-to-fine conditioning (hardwired detach); Task1 optimum is noc2f for both wien models')
    parser.add_argument('--wavelet', type=str, default=None, choices=['haar', 'db2', 'db4', 'db6'],
                        help='WIEN models: DWT wavelet (default: db4 for wien_deeponet, haar for wien_fusion_deeponet)')
    parser.add_argument('--curriculum', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='wien_deeponet: symmetric coarse->fine glide of the per-level loss weights')
    parser.add_argument('--seed', type=int, default=42,
                        help='Global RNG seed (model init + batch shuffle); the 80/20 data split generator stays fixed at 42 so the protocol never moves')
    args = parser.parse_args()
    if args.data_path is None:
        # Resolve relative to this script, so the default works from any CWD
        # (the shared datasets live in <repo>/data, one level above this task).
        here = os.path.dirname(os.path.abspath(__file__))
        args.data_path = os.path.join(here, '..', 'data', 'airfoil_unified_128x128.pt')
    if args.wavelet is None:
        # Per-model optima from the 2026-11 sweep: plain wien noc2f+db4
        # (RL2E 0.01609), fusion noc2f+haar (0.01642; db4 hurts fusion).
        args.wavelet = 'db4' if args.model == 'wien_deeponet' else 'haar'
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

    print(f"Starting Task I Training | Model: {args.model.upper()} | Device: {device}")

    # 1. Save to output/<model>/ unless --save_dir overrides (seed-run dirs)
    args.save_dir = args.save_dir or os.path.join('output', args.model)
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, f"best_model.pth")

    # 2. Determine Dataset mode based on model architecture (Grid-based vs Coordinate-based)
    # FNO/UNet/ViT/AE require image-like formats [B, 3, H, W]
    # DeepONet/PT require coordinate formats [B, 674] and [N_grid, 2]
    data_mode = 'fno' if args.model in['fno', 'unet', 'vit', 'ae'] else 'deeponet'
    
    dataset = AirfoilDataset(args.data_path, mode=data_mode)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_data, test_data = random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(42))
    dataset.fit_train_normalizer(train_data.indices)

    # For coordinate-based models, wrap subsets to expose original indices for mask lookup
    if data_mode != 'fno':
        mask_source = AirfoilDataset(args.data_path, mode='fno')
        class _IndexedSubset:
            """Wraps a Subset to return (subset_idx, *data) so we can look up geometry masks."""
            def __init__(self, subset):
                self.subset = subset
                self.indices = subset.indices
                self.dataset = subset.dataset
            def __getitem__(self, idx):
                return idx, *self.subset[idx]
            def __len__(self):
                return len(self.subset)
        train_data = _IndexedSubset(train_data)
        test_data = _IndexedSubset(test_data)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    # WIEN models train in wavelet-coefficient space: build/load the cache
    # FIRST -- it records the actual per-level grid shapes for this (wavelet, J).
    wien_targets = None
    wien_cache = None
    if args.model.startswith('wien_'):
        wien_cache = build_or_load_coef_cache(
            args.data_path, os.path.join('output', 'wien_deeponet',
                                         f'coef_cache_{args.wavelet}.pt'),
            wavelet=args.wavelet, device=device)

    # 3. Initialize model
    if args.model == 'fno':
        model = FNO2d(modes1=12, modes2=12, width=28, in_channels=3, out_channels=4)
    elif args.model == 'unet':
        model = FluidUNet(in_channels=3, out_channels=4, base_dim=20)
    elif args.model == 'vit':
        model = VisionTransformer(embed_dim=144, depth=4)
    elif args.model == 'ae':
        model = AutoEncoder(in_channels=3, out_channels=4, base_dim=24)
    elif args.model == 'deeponet':
        model = BoltzmannDeepONet(branch_dim=674, trunk_dim=2, hidden_dim=256, num_outputs=4, depth=5)
    elif args.model == 'pt':
        model = PointTransformerONet(hidden_dim=256, num_outputs=4)
    elif args.model == 'mscale_deeponet':
        model = MscaleDeepONet(branch_dim=674, trunk_dim=2, hidden_dim=256, num_outputs=4, depth=5)
    elif args.model == 'hyperdeeponet':
        model = HyperDeepONet(branch_dim=674, trunk_dim=2, hidden_dim=76, num_outputs=4,
                              trunk_depth=3, branch_depth=3, activation='GELU')
    elif args.model == 'c_hyperdeeponet':
        # 1'' config: 999,047 params (~1.00M budget), trunk [2,256,256,256,256,4], branch hidden 225
        model = c_HyperDeepONet(branch_dim=674, trunk_dim=2, trunk_hidden_dim=256, branch_hidden_dim=225,
                                num_outputs=4, trunk_depth=4, branch_depth=3, activation='GELU',
                                chunk_in=1024, chunk_out=512)
    elif args.model == 'hyper_mscale_deeponet':
        model = HyperMscaleDeepONet(branch_dim=674, trunk_dim=2, hidden_dim=67, num_outputs=4,
                                    depth=4, activation='GELU')
    elif args.model == 'hyper_wavelet_deeponet':
        # 1,001,311 params (~1.00M budget); trunk weights/biases + log_w0/log_s0 all from branch
        model = HyperWaveletDeepONet(branch_dim=674, trunk_dim=2, branch_hidden=63,
                                     trunk_hidden=48, branch_depth=4, trunk_depth=4,
                                     num_outputs=4, w0=3.0, s0=3.0)
    elif args.model == 'fusion_deeponet':
        # 1,007,000 params (~1.01M budget), branch [674,253,...,253,1012], trunk [2,253,...,253,253]
        model = Fusion_DeepONet(branch_dim=674, trunk_dim=2, hidden_dim=253, num_outputs=4,
                                depth=5, activation='GELU')
    elif args.model == 'residual_fusion_deeponet':
        # Same 1,007,000 params; branch-to-trunk gate uses 1+skip (residual)
        model = Residual_Fusion_DeepONet(branch_dim=674, trunk_dim=2, hidden_dim=253, num_outputs=4,
                                         depth=5, activation='GELU')
    elif args.model == 'wavelet_deeponet':
        # 1,003,608 real dof (~1.00M budget, LN-free branch); complex trunk params count as 2
        model = WaveletDeepONet(branch_dim=674, trunk_dim=2, branch_hidden=204,
                                trunk_hidden=256, branch_depth=5, trunk_depth=5,
                                basis_size=128, w0=3.0, s0=3.0)
    elif args.model == 'mwavelet_deeponet':
        # 1,002,436 real dof (~1.00M budget); multi-branch real-Gabor trunk
        # (w0s=[0,5,10,15], s0=1.0 shared), branch 256/4 as in Task4 port
        model = MwaveletDeepONet(branch_dim=674, trunk_dim=2, branch_hidden=256,
                                 trunk_hidden=198, branch_depth=4, trunk_depth=4,
                                 basis_size=128, s0=2.0, w0s=[0.0, 5.0, 10.0, 15.0])
    elif args.model == 'wien_deeponet':
        # full c2f cascade (detach hardwired) + fixed SIREN omegas
        model = WIENDeepONet(branch_dim=674, basis=32, trunk_widths=(35, 59, 151, 352),
                             trunk_layers=4, use_c2f=args.use_c2f, learnable_omega=False,
                             curriculum=args.curriculum, wavelet=args.wavelet,
                             grid_shapes=tuple(wien_cache['shapes']))
    elif args.model == 'wien_fusion_deeponet':
        # Layerwise residual branch->trunk fusion (zero-init gates), FLAT
        # trunk ladder (per-level params equalized ~79.6k; the old ~4x
        # coarse->fine ladder (24,41,103,239) starves the coarse levels:
        # haar+lact flat 0.01582 vs ladder 0.01622, 2026-12-07 ablation).
        # learnable_act is a model-level constructor arg (class default
        # True since 2026-12-09; the CLI flag was removed): noc2f+lact
        # 1,000,016 params (the defaults), 1,003,096 with c2f
        model = WIENFusionDeepONet(branch_dim=674, basis=32, trunk_widths=(142, 110, 110, 110),
                                    trunk_layers=4, use_c2f=args.use_c2f, learnable_omega=False,
                                    wavelet=args.wavelet,
                                    grid_shapes=tuple(wien_cache['shapes']))

    model = model.to(device)
    print(f"Model Parameters: {sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters()) / 1e6:.2f} M")

    # WIEN-DeepONet trains in wavelet-coefficient space: the cache was built
    # before model construction (grid shapes); load its normalization stats.
    serial_stages = None
    if wien_cache is not None:
        model.load_coeff_stats(wien_cache)
        wien_targets = wien_cache['targets']  # list of (N, P_l, o_l) normalized
    if args.model.startswith('wien_serial'):
        # Staged coarse -> fine training: stage l trains only (branch_l,
        # trunk_l); the epoch budget is split evenly across the 4 stages.
        serial_stages = [args.epochs // 4] * 3 + [args.epochs - 3 * (args.epochs // 4)]

    # 4. Define optimizer and loss function (Masked L1 or MSE)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Paper: no scheduler for Tasks I-III
    # scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ================= Core: Logic for saving the best model =================
    best_test_loss = float('inf')
    history = {'train_loss':[], 'test_loss':[]}

    print("Training Started...")
    pbar = tqdm(range(args.epochs), desc="Training")
    for epoch in pbar:
        # --- Staged training for wien_serial_*: switch the active stage at
        # the stage boundaries (freeze everything but the current pair,
        # rebuild the optimizer so frozen params leave the Adam state) ---
        if serial_stages is not None:
            cum = 0
            for st, n_ep in enumerate(serial_stages):
                cum += n_ep
                if epoch < cum:
                    if getattr(model, '_active_stage', -1) != st:
                        model.begin_stage(st)
                        optimizer = optim.Adam(
                            (p for p in model.stage_params(st)),
                            lr=args.lr, weight_decay=1e-4)
                        model._active_stage = st
                        print(f"\n[serial] stage {st} starts at epoch {epoch+1} "
                              f"({n_ep} epochs)")
                    break

        # --- Train Phase ---
        model.train()
        train_loss_acc = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            
            if data_mode == 'fno':
                x, y = batch[0].to(device), batch[1].to(device)
                pred = model(x)
                mask = x[:, 0:1, :, :] # Extract geometry mask
                loss = ((pred - y) ** 2 * mask).sum() / (mask.sum() * 4)  # fluid-only MSE, matches eval
            elif args.model.startswith('wien_'):
                batch_indices, x_branch = batch[0], batch[1].to(device)
                orig = torch.tensor([train_data.indices[i] for i in batch_indices.tolist()])
                tgt = [t[orig].to(device) for t in wien_targets]
                B = x_branch.shape[0]
                optimizer.zero_grad()
                loss_val = 0.0
                for s in range(0, B, 8):
                    e = min(s + 8, B)
                    preds = model(x_branch[s:e])
                    loss = model.level_loss(preds, [t[s:e] for t in tgt],
                                            progress=epoch / max(1, args.epochs - 1))
                    (loss * (e - s) / B).backward()
                    loss_val += loss.item() * (e - s) / B
                optimizer.step()
                train_loss_acc += loss_val
                continue  # backward/step/accumulate already done above
            else:
                # Coordinate-based models (DeepONet, PT)
                batch_indices, x_branch, x_trunk, y = batch
                x_branch = x_branch.to(device)
                x_trunk = x_trunk.to(device)
                y = y.to(device)

                batch_size = x_branch.shape[0]

                # Forward: each sample individually (DeepONet trunk batching limitation)
                pred_list = []
                for i in range(batch_size):
                    pred_i = model(x_branch[i:i+1], x_trunk[i])  # [1, N_points, 4]
                    pred_list.append(pred_i)
                pred = torch.cat(pred_list, dim=0)  # [Batch, N_points, 4]

                # Build geometry mask for the batch
                masks = []
                for i in range(batch_size):
                    orig_idx = train_data.indices[batch_indices[i].item()]
                    masks.append(mask_source.geo_mask[orig_idx].reshape(-1, 1))  # [16384, 1]
                mask = torch.stack(masks, dim=0).to(device)  # [B, 16384, 1]

                # Masked MSE (paper Eq. 14): exclude solid interior points
                loss = ((pred - y) ** 2 * mask).sum() / (mask.sum() * 4)  # fluid-only MSE, matches eval
            loss.backward()
            optimizer.step()
            train_loss_acc += loss.item()
            
        # scheduler.step()
        avg_train_loss = train_loss_acc / len(train_loader)
        history['train_loss'].append(avg_train_loss)

        # --- Test Phase (Eval to save best model) ---
        model.eval()
        test_loss_acc = 0.0
        with torch.no_grad():
            for batch in test_loader:
                if data_mode == 'fno':
                    x, y = batch[0].to(device), batch[1].to(device)
                    pred = model(x)
                    mask = x[:, 0:1, :, :]
                    loss = ((pred - y) ** 2 * mask).sum() / (mask.sum() * 4)  # fluid-only MSE, matches eval
                elif args.model.startswith('wien_'):
                    # Checkpoint selection metric: reconstructed-field fluid-only
                    # MSE (same protocol as every other model)
                    batch_indices, x_branch, x_trunk, y = batch
                    x_branch, y = x_branch.to(device), y.to(device)
                    B = x_branch.shape[0]
                    pred = model.predict_field(x_branch)  # (B, 4, 128, 128)
                    pred = pred.permute(0, 2, 3, 1).reshape(B, -1, 4)
                    masks = []
                    for i in range(B):
                        orig_idx = test_data.indices[batch_indices[i].item()]
                        masks.append(mask_source.geo_mask[orig_idx].reshape(-1, 1))
                    mask = torch.stack(masks, dim=0).to(device)
                    loss = ((pred - y) ** 2 * mask).sum() / (mask.sum() * 4)
                else:
                    batch_indices, x_branch, x_trunk, y = batch
                    x_branch = x_branch.to(device)
                    x_trunk = x_trunk.to(device)
                    y = y.to(device)

                    batch_size = x_branch.shape[0]

                    # Forward
                    pred_list = []
                    for i in range(batch_size):
                        pred_i = model(x_branch[i:i+1], x_trunk[i])
                        pred_list.append(pred_i)
                    pred = torch.cat(pred_list, dim=0)

                    # Build geometry mask for the batch
                    masks = []
                    for i in range(batch_size):
                        orig_idx = test_data.indices[batch_indices[i].item()]
                        masks.append(mask_source.geo_mask[orig_idx].reshape(-1, 1))
                    mask = torch.stack(masks, dim=0).to(device)

                    loss = ((pred - y) ** 2 * mask).sum() / (mask.sum() * 4)  # fluid-only MSE, matches eval
                    
                test_loss_acc += loss.item()
                
        avg_test_loss = test_loss_acc / len(test_loader)
        history['test_loss'].append(avg_test_loss)

        # 🌟 Core: If the current test loss is the historical minimum, overwrite and save the weights!
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            torch.save(model.state_dict(), save_path)
            saved_flag = " [BEST SAVED]"
        else:
            saved_flag = ""

        pbar.set_postfix({
            'train': f'{avg_train_loss:.4g}',
            'test': f'{avg_test_loss:.4g}',
            'best': f'{best_test_loss:.4g}',
            'lr': f'{optimizer.param_groups[0]["lr"]:.2e}',
        })
        if saved_flag and (epoch + 1) % 50 == 0:
            print(f"  [BEST SAVED @ epoch {epoch+1}]")

    print(f"Training Complete! Best Test Loss: {best_test_loss:.4g}. Model saved to {save_path}")
    
    # Save loss history for visualization plotting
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
