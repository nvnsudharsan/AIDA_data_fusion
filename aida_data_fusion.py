import os, math, argparse, random
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xarray as xr
from tqdm import tqdm


# -----------------------------
# Utilities
# -----------------------------
def seed_all(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def exists(x): return x is not None

def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def to_torch(x, device):
    return torch.from_numpy(x).to(device)

def save_ckpt(path: str, model: nn.Module, opt: Optional[torch.optim.Optimizer], step: int, stats: dict):
    payload = {
        "model": model.state_dict(),
        "opt": opt.state_dict() if opt is not None else None,
        "step": step,
        "stats": stats,
    }
    torch.save(payload, path)

def load_ckpt(path: str, model: nn.Module, opt: Optional[torch.optim.Optimizer] = None):
    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model"])
    if opt is not None and payload.get("opt", None) is not None:
        opt.load_state_dict(payload["opt"])
    return payload.get("step", 0), payload.get("stats", {})


# -----------------------------
# Data: NetCDF -> patch dataset
# -----------------------------
@dataclass
class DataConfig:
    files: List[str]
    var: str = "air"                 # variable name
    time_dim: str = "time"
    lat_dim: str = "lat"
    lon_dim: str = "lon"
    crop: Optional[Tuple[float,float,float,float]] = None
    # crop = (lat_min, lat_max, lon_min, lon_max)

    patch: int = 64
    stride: int = 64
    # normalization (computed from train set)
    mean: Optional[float] = None
    std: Optional[float] = None

class NetCDFPatchDataset(torch.utils.data.Dataset):
    """
    Loads all time slices into RAM (good for moderate datasets).
    For huge data, stream chunks instead.
    """
    def __init__(self, cfg: DataConfig, compute_stats: bool = False):
        self.cfg = cfg
        ds = xr.open_mfdataset(cfg.files, combine="by_coords")
        if cfg.crop is not None:
            lat_min, lat_max, lon_min, lon_max = cfg.crop
            ds = ds.sel({cfg.lat_dim: slice(lat_min, lat_max),
                         cfg.lon_dim: slice(lon_min, lon_max)})

        arr = ds[cfg.var].values  # (time, lat, lon) typically
        # Ensure float32
        arr = np.asarray(arr, dtype=np.float32)

        # Replace NaNs if any (rare for reanalysis)
        arr = np.nan_to_num(arr, nan=np.nanmean(arr))

        if compute_stats:
            self.mean = float(arr.mean())
            self.std = float(arr.std() + 1e-6)
        else:
            assert cfg.mean is not None and cfg.std is not None, "Provide mean/std or compute_stats=True"
            self.mean = float(cfg.mean)
            self.std = float(cfg.std)

        # normalize
        arr = (arr - self.mean) / self.std

        self.data = arr  # shape (T, H, W)
        self.T, self.H, self.W = self.data.shape

        self.patch = cfg.patch
        self.stride = cfg.stride

        # precompute patch indices (t, i, j)
        idx = []
        for t in range(self.T):
            for i in range(0, self.H - self.patch + 1, self.stride):
                for j in range(0, self.W - self.patch + 1, self.stride):
                    idx.append((t, i, j))
        self.indices = idx

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        t, i, j = self.indices[k]
        x = self.data[t, i:i+self.patch, j:j+self.patch]  # (P,P)
        x = torch.from_numpy(x).unsqueeze(0)              # (C=1,P,P)
        return x


# -----------------------------
# Simple UNet backbone (works well enough to start)
# -----------------------------
class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_ch):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_ch, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb)).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
    def forward(self, x):
        return self.conv(x)

class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    """
    Input: x (B,1,H,W), sigma embedding
    Output: same shape (B,1,H,W)
    """
    def __init__(self, base=64, emb_ch=256):
        super().__init__()
        self.emb_ch = emb_ch
        self.in_conv = nn.Conv2d(1, base, 3, padding=1)

        self.emb_mlp = nn.Sequential(
            nn.Linear(1, emb_ch),
            nn.SiLU(),
            nn.Linear(emb_ch, emb_ch),
            nn.SiLU(),
        )

        # Down
        self.rb1 = ResBlock(base, base, emb_ch)
        self.d1 = Down(base)
        self.rb2 = ResBlock(base, base*2, emb_ch)
        self.d2 = Down(base*2)
        self.rb3 = ResBlock(base*2, base*4, emb_ch)

        # Mid
        self.mid1 = ResBlock(base*4, base*4, emb_ch)
        self.mid2 = ResBlock(base*4, base*4, emb_ch)

        # Up
        self.u2 = Up(base*4)
        self.rb4 = ResBlock(base*4 + base*2, base*2, emb_ch)
        self.u1 = Up(base*2)
        self.rb5 = ResBlock(base*2 + base, base, emb_ch)

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x, sigma):
        # sigma: (B,) or (B,1)
        if sigma.ndim == 1:
            sigma = sigma[:, None]
        emb = self.emb_mlp(torch.log(sigma + 1e-8))  # log-sigma embedding

        x0 = self.in_conv(x)
        h1 = self.rb1(x0, emb)
        h = self.d1(h1)
        h2 = self.rb2(h, emb)
        h = self.d2(h2)
        h3 = self.rb3(h, emb)

        h = self.mid1(h3, emb)
        h = self.mid2(h, emb)

        h = self.u2(h)
        h = torch.cat([h, h2], dim=1)
        h = self.rb4(h, emb)

        h = self.u1(h)
        h = torch.cat([h, h1], dim=1)
        h = self.rb5(h, emb)

        out = self.out_conv(F.silu(self.out_norm(h)))
        return out


# -----------------------------
# EDM preconditioning (Karras et al.)
# -----------------------------
@dataclass
class EDMConfig:
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = 7.0

    # training noise distribution
    P_mean: float = -1.2
    P_std: float = 1.2

    # preconditioning constants
    sigma_data: float = 0.5

def edm_precond(model: nn.Module, x: torch.Tensor, sigma: torch.Tensor, cfg: EDMConfig):
    """
    Karras EDM preconditioned network:
      c_skip = sigma_data^2 / (sigma^2 + sigma_data^2)
      c_out  = sigma * sigma_data / sqrt(sigma^2 + sigma_data^2)
      c_in   = 1 / sqrt(sigma^2 + sigma_data^2)
      c_noise = log(sigma)
      D(x, sigma) = c_skip * x + c_out * f(c_in*x, c_noise)
    Here f is model() returning same shape.
    """
    sigma2 = sigma**2
    sd2 = cfg.sigma_data**2
    c_skip = sd2 / (sigma2 + sd2)
    c_out  = sigma * cfg.sigma_data / torch.sqrt(sigma2 + sd2)
    c_in   = 1.0 / torch.sqrt(sigma2 + sd2)

    # model predicts "f"
    f = model(c_in[:,None,None,None] * x, sigma)
    return c_skip[:,None,None,None] * x + c_out[:,None,None,None] * f

def edm_loss(model: nn.Module, x0: torch.Tensor, cfg: EDMConfig):
    """
    EDM training loss:
      sigma ~ lognormal(P_mean, P_std)
      n ~ N(0,1)
      x = x0 + sigma * n
      D = precond(model, x, sigma)
      weight = (sigma^2 + sigma_data^2) / (sigma*sigma_data)^2  (EDM)
      loss = weight * ||D - x0||^2
    """
    B = x0.shape[0]
    device = x0.device
    rnd = torch.randn(B, device=device)
    sigma = torch.exp(cfg.P_mean + cfg.P_std * rnd).clamp(cfg.sigma_min, cfg.sigma_max)
    n = torch.randn_like(x0)
    x = x0 + sigma[:,None,None,None] * n

    D = edm_precond(model, x, sigma, cfg)
    # weighting from EDM paper
    weight = (sigma**2 + cfg.sigma_data**2) / ((sigma * cfg.sigma_data)**2)
    loss = (weight[:,None,None,None] * (D - x0)**2).mean()
    return loss


# -----------------------------
# EDM sampler (Heun)
# -----------------------------
@torch.no_grad()
def edm_sample(model: nn.Module, shape: Tuple[int,int,int,int], cfg: EDMConfig, steps: int = 40, device="cuda"):
    """
    Karras-style sigma schedule + Heun update.
    Returns x0 samples (denoised at sigma_min).
    """
    B,C,H,W = shape
    # sigma schedule
    i = torch.linspace(0, 1, steps, device=device)
    sigmas = (cfg.sigma_max**(1/cfg.rho) + i*(cfg.sigma_min**(1/cfg.rho) - cfg.sigma_max**(1/cfg.rho)))**cfg.rho
    sigmas = torch.cat([sigmas, torch.zeros_like(sigmas[:1])], dim=0)  # append 0

    x = torch.randn(shape, device=device) * sigmas[0]
    for s in range(steps):
        sigma = sigmas[s]
        sigma_next = sigmas[s+1]

        # Denoise at sigma
        D = edm_precond(model, x, sigma.expand(B), cfg)
        d = (x - D) / sigma  # derivative

        # Euler
        x_e = x + (sigma_next - sigma) * d

        if sigma_next == 0:
            x = x_e
            break

        # Heun correction
        D_e = edm_precond(model, x_e, sigma_next.expand(B), cfg)
        d_e = (x_e - D_e) / sigma_next
        x = x + (sigma_next - sigma) * (0.5*d + 0.5*d_e)

    return x


# -----------------------------
# "4D-Var-like" assimilation with an EDM prior
# -----------------------------
@dataclass
class DAConfig:
    lam_prior: float = 1.0        # strength of diffusion prior
    lr: float = 1e-2
    iters: int = 300
    # which sigma to use for prior-consistency regularizer (you can schedule this)
    sigma_prior: float = 1.0

def da_map_edm(
    model: nn.Module,
    y_obs: torch.Tensor,          # (1,H,W) normalized, with NaNs for missing
    obs_mask: torch.Tensor,       # (1,H,W) boolean (1 where observed)
    cfg_edm: EDMConfig,
    cfg_da: DAConfig,
    x_init: Optional[torch.Tensor] = None,
):
    """
    MAP-style solve:
      minimize   || M*(x - y) ||^2  + lam * Prior(x)
    with Prior(x) approximated by denoiser-consistency:
      Prior(x) = || D(x + sigma*z, sigma) - x ||^2 / sigma^2   (acts like diffusion prior)
    This is a practical "variational DA with diffusion prior" recipe.
    """
    device = y_obs.device
    C,H,W = y_obs.shape
    assert C == 1, "This demo assumes single-channel fields."

    if x_init is None:
        x = torch.zeros_like(y_obs).normal_()
    else:
        x = x_init.clone()
    x = x.detach().requires_grad_(True)

    opt = torch.optim.Adam([x], lr=cfg_da.lr)

    # Replace NaNs in y (only used where mask=1)
    y_clean = torch.nan_to_num(y_obs, nan=0.0)

    for _ in tqdm(range(cfg_da.iters), desc="DA(MAP)"):
        opt.zero_grad()

        # Observation misfit (only where observed)
        pred_obs = x * obs_mask
        true_obs = y_clean * obs_mask
        loss_obs = F.mse_loss(pred_obs, true_obs)

        # Diffusion prior term (denoiser consistency at sigma_prior)
        sigma = torch.tensor([cfg_da.sigma_prior], device=device)
        z = torch.randn_like(x)
        x_noisy = x + sigma[:,None,None,None].squeeze(0) * z
        D = edm_precond(model, x_noisy.unsqueeze(0), sigma, cfg_edm).squeeze(0)  # (1,H,W)
        loss_prior = ((D - x)**2).mean() / (cfg_da.sigma_prior**2)

        loss = loss_obs + cfg_da.lam_prior * loss_prior
        loss.backward()
        opt.step()

    return x.detach()


# -----------------------------
# CLI
# -----------------------------
def cmd_stats(args):
    cfg = DataConfig(files=args.files, var=args.var, crop=args.crop, patch=args.patch, stride=args.stride)
    ds = NetCDFPatchDataset(cfg, compute_stats=True)
    print("mean:", ds.mean)
    print("std :", ds.std)

def cmd_train(args):
    device = default_device()
    seed_all(args.seed)

    data_cfg = DataConfig(
        files=args.files,
        var=args.var,
        crop=args.crop,
        patch=args.patch,
        stride=args.stride,
        mean=args.mean,
        std=args.std,
    )
    ds = NetCDFPatchDataset(data_cfg, compute_stats=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=2, drop_last=True)

    model = UNet(base=args.base).to(device)
    edm_cfg = EDMConfig(
        sigma_min=args.sigma_min, sigma_max=args.sigma_max, rho=args.rho,
        P_mean=args.P_mean, P_std=args.P_std, sigma_data=args.sigma_data
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    step = 0
    stats = {"loss": []}

    if args.resume and os.path.exists(args.resume):
        step, stats = load_ckpt(args.resume, model, opt)
        print(f"Resumed from {args.resume} at step {step}")

    model.train()
    pbar = tqdm(total=args.steps, desc="train")
    pbar.update(step)

    while step < args.steps:
        for x0 in dl:
            x0 = x0.to(device)  # (B,1,P,P)
            loss = edm_loss(model, x0, edm_cfg)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            step += 1
            stats["loss"].append(float(loss.item()))
            pbar.update(1)
            pbar.set_postfix(loss=float(loss.item()))

            if step % args.ckpt_every == 0:
                os.makedirs(args.outdir, exist_ok=True)
                ckpt_path = os.path.join(args.outdir, f"ckpt_{step:07d}.pt")
                save_ckpt(ckpt_path, model, opt, step, stats)

            if step >= args.steps:
                break

    # final
    os.makedirs(args.outdir, exist_ok=True)
    save_ckpt(os.path.join(args.outdir, "ckpt_final.pt"), model, opt, step, stats)
    print("Done.")

@torch.no_grad()
def cmd_sample(args):
    device = default_device()
    seed_all(args.seed)

    model = UNet(base=args.base).to(device)
    payload_step, _ = load_ckpt(args.ckpt, model, opt=None)
    model.eval()

    edm_cfg = EDMConfig(
        sigma_min=args.sigma_min, sigma_max=args.sigma_max, rho=args.rho,
        P_mean=args.P_mean, P_std=args.P_std, sigma_data=args.sigma_data
    )

    x = edm_sample(model, (args.n, 1, args.patch, args.patch), edm_cfg, steps=args.steps, device=device)
    np.save(args.out, x.squeeze(1).cpu().numpy().astype(np.float32))
    print(f"Saved samples to {args.out} (trained step={payload_step})")

def cmd_da(args):
    device = default_device()
    seed_all(args.seed)

    # Load model
    model = UNet(base=args.base).to(device)
    load_ckpt(args.ckpt, model, opt=None)
    model.eval()

    edm_cfg = EDMConfig(
        sigma_min=args.sigma_min, sigma_max=args.sigma_max, rho=args.rho,
        P_mean=args.P_mean, P_std=args.P_std, sigma_data=args.sigma_data
    )
    da_cfg = DAConfig(lam_prior=args.lam_prior, lr=args.lr, iters=args.iters, sigma_prior=args.sigma_prior)

    # Load observation field (normalized) and mask
    # Expected: .npy arrays with shape (H,W), y has NaNs for missing
    y = np.load(args.obs).astype(np.float32)     # (H,W)
    m = np.load(args.mask).astype(np.float32)    # (H,W) 1 observed else 0

    y_t = torch.from_numpy(y)[None, ...].to(device)  # (1,H,W)
    m_t = torch.from_numpy(m)[None, ...].to(device)  # (1,H,W)

    # optional init from a diffusion sample
    x0 = None
    if args.init_sample:
        samp = edm_sample(model, (1,1,y.shape[0], y.shape[1]), edm_cfg, steps=args.sample_steps, device=device)
        x0 = samp.squeeze(0)  # (1,H,W)

    x_an = da_map_edm(model, y_t, m_t, edm_cfg, da_cfg, x_init=x0)
    np.save(args.out, x_an.squeeze(0).cpu().numpy().astype(np.float32))
    print(f"Saved analysis to {args.out}")

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    # stats
    sp = sub.add_parser("stats")
    sp.add_argument("--files", nargs="+", required=True)
    sp.add_argument("--var", default="air")
    sp.add_argument("--crop", type=float, nargs=4, default=None)
    sp.add_argument("--patch", type=int, default=64)
    sp.add_argument("--stride", type=int, default=64)
    sp.set_defaults(func=cmd_stats)

    # train
    sp = sub.add_parser("train")
    sp.add_argument("--files", nargs="+", required=True)
    sp.add_argument("--var", default="air")
    sp.add_argument("--crop", type=float, nargs=4, default=None)
    sp.add_argument("--patch", type=int, default=64)
    sp.add_argument("--stride", type=int, default=64)
    sp.add_argument("--mean", type=float, required=True)
    sp.add_argument("--std", type=float, required=True)

    sp.add_argument("--base", type=int, default=64)
    sp.add_argument("--bs", type=int, default=32)
    sp.add_argument("--lr", type=float, default=2e-4)
    sp.add_argument("--steps", type=int, default=50000)
    sp.add_argument("--ckpt-every", type=int, default=2000)
    sp.add_argument("--outdir", default="runs_edm")
    sp.add_argument("--resume", default="")
    sp.add_argument("--seed", type=int, default=42)

    # EDM params
    sp.add_argument("--sigma-min", type=float, default=0.002)
    sp.add_argument("--sigma-max", type=float, default=80.0)
    sp.add_argument("--rho", type=float, default=7.0)
    sp.add_argument("--P-mean", type=float, default=-1.2)
    sp.add_argument("--P-std", type=float, default=1.2)
    sp.add_argument("--sigma-data", type=float, default=0.5)

    sp.set_defaults(func=cmd_train)

    # sample
    sp = sub.add_parser("sample")
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--base", type=int, default=64)
    sp.add_argument("--n", type=int, default=16)
    sp.add_argument("--patch", type=int, default=64)
    sp.add_argument("--steps", type=int, default=40)
    sp.add_argument("--out", default="samples.npy")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--sigma-min", type=float, default=0.002)
    sp.add_argument("--sigma-max", type=float, default=80.0)
    sp.add_argument("--rho", type=float, default=7.0)
    sp.add_argument("--P-mean", type=float, default=-1.2)
    sp.add_argument("--P-std", type=float, default=1.2)
    sp.add_argument("--sigma-data", type=float, default=0.5)
    sp.set_defaults(func=cmd_sample)

    # da
    sp = sub.add_parser("da")
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--base", type=int, default=64)

    sp.add_argument("--obs", required=True, help="obs .npy (H,W) with NaNs for missing, normalized")
    sp.add_argument("--mask", required=True, help="mask .npy (H,W) 1 observed else 0")
    sp.add_argument("--out", default="analysis.npy")

    sp.add_argument("--iters", type=int, default=300)
    sp.add_argument("--lr", type=float, default=1e-2)
    sp.add_argument("--lam-prior", type=float, default=1.0)
    sp.add_argument("--sigma-prior", type=float, default=1.0)

    sp.add_argument("--init-sample", action="store_true")
    sp.add_argument("--sample-steps", type=int, default=40)

    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--sigma-min", type=float, default=0.002)
    sp.add_argument("--sigma-max", type=float, default=80.0)
    sp.add_argument("--rho", type=float, default=7.0)
    sp.add_argument("--P-mean", type=float, default=-1.2)
    sp.add_argument("--P-std", type=float, default=1.2)
    sp.add_argument("--sigma-data", type=float, default=0.5)

    sp.set_defaults(func=cmd_da)

    args = ap.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
