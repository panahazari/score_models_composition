#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Gaussian federated vs central with Itô estimator gate (predictor-only)
Enhanced for stronger centralized training at large node counts
-------------------------------------------------------------------
Key additions over your version (EMA removed):
  • Central epochs scale with node count: epochs = ceil(base * N^pow), capped
  • Mixed precision (AMP) + optional gradient accumulation
  • t sampling bias toward large t via power schedule (t = T * u**t_power)
  • Deeper central network (configurable) while still matching param budget
  • Save loss curve PNG + CSV for each (nodes, run) for central training
  • Fixed-size evaluation for WD across node counts (fair comparison)
  • Optional torch.compile for a small speedup on PyTorch 2.x

Everything else (data, WD metric, federated Itô gate, plots, summaries)
stays compatible.
"""

import os
import math
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# plotting (save-only)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import wasserstein_distance


# -----------------------
# Utils
# -----------------------

def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_wd_2d(x: np.ndarray, y: np.ndarray) -> float:
    wd_x = wasserstein_distance(x[:, 0], y[:, 0])
    wd_y = wasserstein_distance(x[:, 1], y[:, 1])
    return 0.5 * (wd_x + wd_y)

def save_loss_plot(losses, out_png: str, title: str = ""):
    ensure_dir(os.path.dirname(out_png))
    plt.figure(figsize=(6,4))
    plt.plot(np.arange(1, len(losses)+1), losses)
    plt.xlabel("Epoch")
    plt.ylabel("Train loss")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def save_loss_csv(losses, out_csv: str):
    ensure_dir(os.path.dirname(out_csv))
    with open(out_csv, "w") as f:
        f.write("epoch,loss\n")
        for i, v in enumerate(losses, 1):
            f.write(f"{i},{float(v)}\n")

def maybe_compile(model):
    try:
        return torch.compile(model)  # PyTorch 2.x
    except Exception:
        return model

def sample_equalized(arr: np.ndarray, m_eval: int, rng: np.random.Generator) -> np.ndarray:
    n = arr.shape[0]
    if n >= m_eval:
        idx = rng.choice(n, size=m_eval, replace=False)
    else:
        idx = rng.choice(n, size=m_eval, replace=True)
    return arr[idx]


# -----------------------
# Data: Gaussian per node on grid (+ jitter per run)
# -----------------------

def make_nodes_gaussian(num_nodes: int, n_samples: int, spacing: float = 5.0, seed: int = 1234,
                        jitter_std: float = 0.0):
    rng = np.random.RandomState(seed)
    grid_size = int(math.ceil(num_nodes ** 0.5))
    means = []
    for i in range(num_nodes):
        row = i // grid_size
        col = i % grid_size
        x = spacing * col - spacing * (grid_size // 2)
        y = spacing * row - spacing * (grid_size // 2)
        means.append([x, y])
    means = np.array(means, dtype=np.float32)

    if jitter_std > 0:
        means = means + rng.normal(0.0, jitter_std, size=means.shape).astype(np.float32)

    cov = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    data_list = []
    for mu in means:
        X = rng.multivariate_normal(mu, cov, n_samples).astype(np.float32)
        data_list.append(torch.from_numpy(X))

    means_t = torch.from_numpy(means)
    covs_t = torch.stack([torch.from_numpy(cov)] * num_nodes, dim=0)
    return data_list, means_t, covs_t


# -----------------------
# OU helpers (Itô gate)
# -----------------------

def ou_mean_coef(t):  # e^{-t/2}
    return torch.exp(-0.5 * t)

def ou_var(t):       # 1 - e^{-t}
    return 1.0 - torch.exp(-t)

def perturb_ou(x0, t, z):
    c, s2 = ou_mean_coef(t), ou_var(t)
    return c * x0 + torch.sqrt(s2) * z

def cond_score_ou(x_t, x0, t):
    c, s2 = ou_mean_coef(t), ou_var(t)
    return (c * x0 - x_t) / (s2 + 1e-12)


# -----------------------
# Time embedding + Score net (OU DSM)
# -----------------------

EMBED_DIM = 64

class TimeEmbed(nn.Module):
    def __init__(self, dim=EMBED_DIM):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv)

    def forward(self, t):  # (B,1)
        arg = t * self.inv_freq
        return torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1)

class ScoreNet(nn.Module):
    """
    Depth is configurable (>=2). With depth=D:
      [in -> h] + (D-2) * [h -> h] + [h -> out]
    """
    def __init__(self, x_dim=2, t_dim=EMBED_DIM, hidden=256, depth=3, dropout=0.0):
        super().__init__()
        assert depth >= 2
        self.temb = TimeEmbed(t_dim)
        layers = []
        in_dim = x_dim + t_dim
        # first
        layers += [nn.Linear(in_dim, hidden), nn.SiLU()]
        if dropout > 0: layers += [nn.Dropout(dropout)]
        # middles
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
            if dropout > 0: layers += [nn.Dropout(dropout)]
        # out
        layers += [nn.Linear(hidden, x_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.net(torch.cat([x, self.temb(t)], dim=-1))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

def params_for_width(hidden, x_dim, t_dim, depth):
    return count_params(ScoreNet(x_dim=x_dim, t_dim=t_dim, hidden=hidden, depth=depth))

def choose_central_width_ou(num_nodes: int, x_dim: int, t_dim: int,
                            local_hidden: int, local_depth: int,
                            central_depth: int) -> tuple[int, int, int, int]:
    """
    Choose central width so params(central) ≈ num_nodes * params(local).
    We search over a narrow band around h_local * sqrt(N) but account for depth.
    """
    p_local = params_for_width(local_hidden, x_dim, t_dim, local_depth)
    p_target = num_nodes * p_local

    # heuristic seed
    w0 = max(8, int(round(local_hidden * math.sqrt(num_nodes))))
    band = max(16, int(0.3 * w0))
    best = (float("inf"), w0, None)
    for h in range(max(8, w0 - band), w0 + band + 1):
        p = params_for_width(h, x_dim, t_dim, central_depth)
        diff = abs(p - p_target)
        if diff < best[0]:
            best = (diff, h, p)
    _, h_best, p_best = best
    return h_best, p_local, p_target, p_best


# -----------------------
# Train OU score model (one dataset)
# -----------------------

def sample_t(B, T_final, t_power: float, device):
    # u ~ Uniform(0,1), t = T * u**t_power (t_power < 1 biases toward larger t)
    u = torch.rand(B, 1, device=device)
    return (u ** t_power) * T_final

def train_score(
    model: nn.Module,
    loader: DataLoader,
    epochs: int = 100,
    lr: float = 1.5e-3,
    wd: float = 1e-4,
    clip: float = 1.0,
    T_final: float = 10.0,
    t_power: float = 0.5,
    device: str = "cpu",
    use_amp: bool = True,
    grad_accum_steps: int = 1,
    verbose_every: int = 1,
):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and device.startswith("cuda")))
    model.train()

    losses = []
    for ep in range(1, epochs + 1):
        running = 0.0
        steps = 0
        opt.zero_grad(set_to_none=True)
        for i, (x0_raw,) in enumerate(loader, 1):
            x0 = x0_raw.to(device).float()
            B = x0.size(0)
            t = sample_t(B, T_final, t_power, device)
            with torch.cuda.amp.autocast(enabled=(use_amp and device.startswith("cuda"))):
                x_t = perturb_ou(x0, t, torch.randn_like(x0))
                target = cond_score_ou(x_t, x0, t)
                pred = model(x_t, t)
                w = ou_var(t).detach()
                loss = ((w * (pred - target).pow(2)).sum(dim=1)).mean()

            scaler.scale(loss / grad_accum_steps).backward()
            if (i % grad_accum_steps) == 0:
                if clip is not None:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            running += loss.item()
            steps += 1

        epoch_loss = running / max(1, steps)
        losses.append(epoch_loss)
        sch.step()
        if (ep % verbose_every == 0) or (ep == 1) or (ep == epochs):
            print(f"[score] epoch {ep:4d}/{epochs}  loss={epoch_loss:.5f}  lr={sch.get_last_lr()[0]:.2e}")

    return losses


# -----------------------
# Itô log-likelihood increment (for gate)
# -----------------------

@torch.no_grad()
def get_stoch_dll(x, dt, dx, sscore, div_f_const):
    f = -0.5 * x
    inner1 = (dx * sscore).sum(dim=1)
    inner2 = div_f_const + ((f - 0.5 * sscore) * sscore).sum(dim=1)
    return inner1 + dt * inner2


# -----------------------
# Samplers (predictor-only)
# -----------------------

@torch.no_grad()
def centralized_ito_pred(score_model: nn.Module, n: int, T: float = 10.0, dt: float = 0.01,
                         x_dim: int = 2, device: str = "cpu") -> torch.Tensor:
    score_model.eval()
    steps = math.ceil(T / dt); dt = T / steps; sqrt_dt = math.sqrt(dt)
    x = torch.randn(n, x_dim, device=device)
    t = torch.full((n, 1), T, device=device)
    for _ in range(steps):
        s = score_model(x, t)
        v = -0.5 * x - s
        noise = torch.randn_like(x) * sqrt_dt
        dx = -dt * v + noise
        x = x + dx
        t = t - dt
    return x


@torch.no_grad()
def federated_ito_pred_multi(local_models: list[nn.Module], n: int, T: float = 10.0, dt: float = 0.01,
                             x_dim: int = 2, device: str = "cpu") -> torch.Tensor:
    for m in local_models:
        m.eval()
    K = len(local_models)
    steps = math.ceil(T / dt); dt = T / steps; sqrt_dt = math.sqrt(dt)
    div_f = -0.5 * x_dim

    x = torch.randn(n, x_dim, device=device)
    t = torch.full((n, 1), T, device=device)

    # initialize log p_t under N(0,I)
    const = -0.5 * x_dim * torch.log(torch.tensor(2.0 * math.pi, device=device))
    log0 = const - 0.5 * (x * x).sum(dim=1)  # [B]
    logs = torch.stack([log0.clone() for _ in range(K)], dim=1)  # [B,K]

    for _ in range(steps):
        S = torch.stack([m(x, t) for m in local_models], dim=2)  # [B,2,K]
        kappa = torch.softmax(logs, dim=1).unsqueeze(1)          # [B,1,K]
        s_mix = (S * kappa).sum(dim=2)                           # [B,2]
        v = -0.5 * x - s_mix
        noise = torch.randn_like(x) * sqrt_dt
        dx = -dt * v + noise
        x_next = x + dx

        for k in range(K):
            logs[:, k] = logs[:, k] + get_stoch_dll(x, dt, dx, S[:, :, k], div_f)

        x, t = x_next, t - dt

    return x


# -----------------------
# Main experiment loop
# -----------------------

def run(args):
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Using device: {device}")

    exp_id = time.strftime("%Y%m%d_%H%M%S")
    plots_dir = os.path.join(args.save_dir, "plots", exp_id)
    ensure_dir(plots_dir)
    ensure_dir(args.save_dir)

    # incremental summaries
    summary_csv = os.path.join(args.save_dir, f"summary_{exp_id}.csv")
    summary_jsonl = os.path.join(args.save_dir, f"summary_{exp_id}.jsonl")

    import csv
    if not os.path.exists(summary_csv):
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["nodes", "model", "wd_mean", "wd_std", "runs"])
            writer.writeheader()

    for N in args.nodes_list:
        print("\n" + "=" * 80)
        print(f"NUM_NODES = {N}")
        print("=" * 80)

        wd_fed_runs = []
        wd_cen_runs = []

        for run_idx in range(1, args.num_runs + 1):
            print(f"\n--- Run {run_idx}/{args.num_runs} for N={N} ---")
            seed = args.seed + 97 * N + 1000 * run_idx
            set_seed(seed)
            rng = np.random.default_rng(seed + 1337)

            # Data (Gaussian per node with optional jitter)
            data_list, _, _ = make_nodes_gaussian(
                N, args.n_samples, spacing=args.spacing, seed=seed, jitter_std=args.jitter_std
            )
            central_data = torch.cat(data_list, dim=0)  # keep on CPU; move during training

            # === Local OU score models (one per node) ===
            local_models = []
            for i in range(N):
                loader_i = DataLoader(
                    TensorDataset(data_list[i]),
                    batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers
                )
                m = ScoreNet(x_dim=2, hidden=args.local_hidden, depth=args.local_depth, dropout=args.dropout).to(device)
                if args.compile:
                    m = maybe_compile(m)
                print(f"[Local {i+1}/{N}] params: {count_params(m):,}")
                _ = train_score(
                    m, loader_i,
                    epochs=args.local_epochs,
                    lr=args.lr, wd=args.weight_decay, clip=1.0,
                    T_final=args.ou_T, t_power=args.t_power, device=str(device),
                    use_amp=args.amp,
                    grad_accum_steps=args.grad_accum_steps,
                    verbose_every=max(1, args.local_epochs // 5),
                )
                local_models.append(m)

            # === Central OU score model with matched parameter budget (depth may differ) ===
            central_hidden, p_local, p_target, p_central = choose_central_width_ou(
                N, x_dim=2, t_dim=EMBED_DIM,
                local_hidden=args.local_hidden, local_depth=args.local_depth,
                central_depth=args.central_depth
            )

            # scale central epochs with node count
            scaled_central_epochs = int(min(
                args.central_epochs_max,
                math.ceil(args.central_epochs_base * (N ** args.central_epochs_pow))
            ))
            print("\nParam accounting:")
            print(f" - Local model params (depth={args.local_depth}): {p_local:,}")
            print(f" - Aggregated local params (N={N}): {p_target:,}")
            print(f" - Centralized hidden: {central_hidden} (depth={args.central_depth}) "
                  f"-> params: {p_central:,}  (diff={p_central - p_target:+,})")
            print(f"[Central] epochs scaled: base={args.central_epochs_base}, pow={args.central_epochs_pow} "
                  f"-> epochs={scaled_central_epochs} (cap={args.central_epochs_max})")

            central_loader = DataLoader(
                TensorDataset(central_data), batch_size=args.batch_size, shuffle=True, drop_last=True,
                num_workers=args.num_workers
            )
            central_model = ScoreNet(
                x_dim=2, hidden=central_hidden, depth=args.central_depth, dropout=args.dropout
            ).to(device)
            if args.compile:
                central_model = maybe_compile(central_model)

            print("\n[Central] training (OU DSM)... AMP={} grad_accum_steps={}".format(
                bool(args.amp), args.grad_accum_steps
            ))
            losses = train_score(
                central_model, central_loader,
                epochs=scaled_central_epochs,
                lr=args.lr, wd=args.weight_decay, clip=1.0,
                T_final=args.ou_T, t_power=args.t_power, device=str(device),
                use_amp=args.amp,
                grad_accum_steps=args.grad_accum_steps,
                verbose_every=max(1, scaled_central_epochs // 10),
            )

            # Save loss artifacts for this (nodes, run)
            loss_png = os.path.join(plots_dir, f"loss_central_nodes{N}_run{run_idx}.png")
            loss_csv = os.path.join(plots_dir, f"loss_central_nodes{N}_run{run_idx}.csv")
            save_loss_plot(losses, loss_png, title=f"Central loss (N={N}, run={run_idx})")
            save_loss_csv(losses, loss_csv)
            print(f"[Central] Saved loss plot: {loss_png}")
            print(f"[Central] Saved loss CSV:  {loss_csv}")

            # === Sampling (predictor-only; Itô gate for federated) ===
            num_gen = args.n_samples * N
            print("\nSampling (federated: Itô gate over local models)...")
            fed = federated_ito_pred_multi(local_models, n=num_gen, T=args.ou_T, dt=args.ou_dt, x_dim=2, device=device)

            print("Sampling (central model; predictor-only)...")
            cen = centralized_ito_pred(central_model, n=num_gen, T=args.ou_T, dt=args.ou_dt, x_dim=2, device=device)

            # Bounds filtering like your code
            real_np = central_data.detach().cpu().numpy()
            x_min, y_min = real_np.min(axis=0) - 2.0
            x_max, y_max = real_np.max(axis=0) + 2.0

            def in_bounds(a):
                return (a[:, 0] >= x_min) & (a[:, 0] <= x_max) & (a[:, 1] >= y_min) & (a[:, 1] <= y_max)

            fed_np = fed.detach().cpu().numpy(); fed_np = fed_np[in_bounds(fed_np)]
            cen_np = cen.detach().cpu().numpy(); cen_np = cen_np[in_bounds(cen_np)]

            # === Fair WD evaluation: fixed eval sample count across N & methods ===
            M_eval = args.eval_samples
            rng = np.random.default_rng(seed + 4242)
            real_eval = sample_equalized(real_np, M_eval, rng)
            fed_eval  = sample_equalized(fed_np,  M_eval, rng)
            cen_eval  = sample_equalized(cen_np,  M_eval, rng)

            wd_fed = compute_wd_2d(fed_eval, real_eval)
            wd_cen = compute_wd_2d(cen_eval, real_eval)
            print(f"WD federated = {wd_fed:.4f} | WD central = {wd_cen:.4f}")

            # Scatter (use full sets for visualization)
            fig = plt.figure(figsize=(6, 6))
            for d in data_list:
                dnp = d.detach().cpu().numpy()
                plt.scatter(dnp[:, 0], dnp[:, 1], color='navy', edgecolor='white', alpha=0.35, s=10)
            plt.scatter(cen_np[:, 0], cen_np[:, 1], color='tomato', edgecolor='white', alpha=0.35, label='Centralized', s=10)
            plt.scatter(fed_np[:, 0], fed_np[:, 1], color='lime', edgecolor='white', alpha=0.35, label='Federated', s=10)
            plt.xlim(x_min, x_max); plt.ylim(y_min, y_max)
            plt.title(f"WD fed {wd_fed:.3f} | WD cen {wd_cen:.3f}")
            plt.legend()
            out_path = os.path.join(plots_dir, f"scatter_nodes{N}_run{run_idx}.png")
            plt.savefig(out_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved plot: {out_path}")

            # accumulate
            wd_fed_runs.append(wd_fed)
            wd_cen_runs.append(wd_cen)

        # === Save results for this node count immediately ===
        fed_mean = float(np.mean(wd_fed_runs))
        fed_std  = float(np.std(wd_fed_runs, ddof=1)) if len(wd_fed_runs) > 1 else 0.0

        cen_mean = float(np.mean(wd_cen_runs))
        cen_std  = float(np.std(wd_cen_runs, ddof=1)) if len(wd_cen_runs) > 1 else 0.0

        rows = [
            {"nodes": N, "model": "federated_ito_gate", "wd_mean": fed_mean, "wd_std": fed_std, "runs": len(wd_fed_runs)},
            {"nodes": N, "model": "central_predictor",   "wd_mean": cen_mean, "wd_std": cen_std, "runs": len(wd_cen_runs)},
        ]

        with open(summary_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["nodes", "model", "wd_mean", "wd_std", "runs"])
            for r in rows:
                writer.writerow(r)

        with open(summary_jsonl, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        print(f"[Saved] N={N} → {summary_csv} (and {summary_jsonl})")

    print("\n=== DONE ===")
    print(f"Plots dir: {plots_dir}")
    print(f"Summary:   {summary_csv} (JSONL: {summary_jsonl})")


# -----------------------
# CLI
# -----------------------

def parse_args():
    p = argparse.ArgumentParser(description="Gaussian federated vs central with Itô estimator gate (predictor-only).")
    # Data / layout
    p.add_argument("--n-samples", type=int, default=1000, help="Samples per node.")
    p.add_argument("--batch-size", type=int, default=64, help="Batch size for OU-DSM training.")
    p.add_argument("--spacing", type=float, default=7.0, help="Grid spacing for node means.")
    p.add_argument("--jitter-std", type=float, default=0.3, help="Std-dev of per-run Gaussian jitter for means.")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    # OU Sampler
    p.add_argument("--ou-T", type=float, default=12.0, help="Final time horizon for OU SDE.")
    p.add_argument("--ou-dt", type=float, default=0.01, help="EM step size for OU SDE.")
    # Model/training
    p.add_argument("--local-hidden", type=int, default=128, help="Hidden width for local ScoreNet.")
    p.add_argument("--local-depth", type=int, default=3, help="Hidden layers for local ScoreNet (>=2).")
    p.add_argument("--local-epochs", type=int, default=100, help="Epochs for each local model.")
    p.add_argument("--central-depth", type=int, default=4, help="Hidden layers for central ScoreNet (>=2).")
    p.add_argument("--central-epochs-base", type=float, default=100.0, help="Base epochs for central model before scaling by N^pow.")
    p.add_argument("--central-epochs-pow", type=float, default=0.5, help="Central epochs scaling power wrt node count.")
    p.add_argument("--central-epochs-max", type=int, default=5000, help="Hard cap on central epochs.")
    p.add_argument("--t-power", type=float, default=1.0, help="t sampling power (t = T * u**t_power; <1 biases to large t).")
    p.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate.")
    p.add_argument("--weight-decay", type=float, default=1e-5, help="AdamW weight decay.")
    p.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps.")
    p.add_argument("--dropout", type=float, default=0.0, help="Dropout in hidden layers.")
    p.add_argument("--amp", dest="amp", action="store_true", help="Enable AMP (default on if CUDA).")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.set_defaults(amp=True)
    p.add_argument("--compile", action="store_true", help="Try torch.compile for small speedup.")
    p.add_argument("--cpu", action="store_true", help="Force CPU.")
    # Evaluation fairness
    p.add_argument("--eval-samples", type=int, default=10000, help="Fixed number of samples used to compute WD per model and per run.")
    # Sweep
    p.add_argument("--nodes-list", type=str, default="2,4,9,16,25,36,49,64,81,100, 121, 144, 169, 196", help="Comma-separated node counts to test (e.g., '2,4,8')." )
    p.add_argument("--num-runs", type=int, default=5, help="Runs per node count.")
    # Output
    p.add_argument("--save-dir", type=str, default="./outputs_ito_gate")
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    args.nodes_list = [int(x) for x in args.nodes_list.split(",") if x.strip()]
    return args


if __name__ == "__main__":
    args = parse_args()
    run(args)
