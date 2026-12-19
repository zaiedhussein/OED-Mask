"""Higher-order linear and nonlinear statistical dependence diagnostics (R^2, Spearman, dCor, nHSIC, NMI)."""

from __future__ import annotations

import math
import numpy as np
from scipy import stats
import torch


@torch.no_grad()
def compute_nonlinear_dependence(
    x_np: np.ndarray,
    y_np: np.ndarray,
    max_n: int = 4096,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> dict[str, float | list[dict[str, float]]]:
    """Compute Pearson R^2, |Spearman rho|, exact dCor, normalized RBF-HSIC, Miller-Madow NMI, and quintiles."""
    x = np.asarray(x_np, dtype=np.float64).reshape(-1)
    y = np.asarray(y_np, dtype=np.float64).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 64 or x.std() < 1e-8 or y.std() < 1e-8:
        return {"pearson_r2": 0.0, "spearman_abs": 0.0, "dcor": 0.0, "nhsic": 0.0, "mi_nats": 0.0, "nmi": 0.0, "quintile_profile": []}

    r_lin = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(seed)
    idx_sp = rng.choice(x.size, size=min(x.size, 50_000), replace=False)
    rho_sp = float(stats.spearmanr(x[idx_sp], y[idx_sp]).statistic)

    # 32x32 equal-frequency quantile-binned Mutual Information with Miller-Madow bias correction
    nb = 32
    xs, ys = x[idx_sp], y[idx_sp]
    bx = np.clip(np.searchsorted(np.quantile(xs, np.linspace(0, 1, nb + 1)[1:-1]), xs), 0, nb - 1)
    by = np.clip(np.searchsorted(np.quantile(ys, np.linspace(0, 1, nb + 1)[1:-1]), ys), 0, nb - 1)
    hist2d = np.bincount(bx * nb + by, minlength=nb * nb).reshape(nb, nb).astype(np.float64)
    n_tot = hist2d.sum()
    pxy = hist2d / n_tot
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    mi_raw = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px * py)[nz])))
    mi_mm = max(0.0, mi_raw - (int(nz.sum()) - int((px > 0).sum()) - int((py > 0).sum()) + 1) / (2.0 * n_tot))
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    nmi = mi_mm / max(1e-8, math.sqrt(hx * hy))

    # Exact Distance Correlation (dCor) and median-bandwidth normalized RBF-HSIC
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx_k = rng.choice(x.size, size=min(x.size, max_n), replace=False)
    xt = torch.from_numpy((x[idx_k] - x[idx_k].mean()) / (x[idx_k].std() + 1e-8)).to(dev, dtype=torch.float32).unsqueeze(1)
    yt = torch.from_numpy((y[idx_k] - y[idx_k].mean()) / (y[idx_k].std() + 1e-8)).to(dev, dtype=torch.float32).unsqueeze(1)

    dx = torch.cdist(xt, xt, p=2.0)
    dy = torch.cdist(yt, yt, p=2.0)
    ax = dx - dx.mean(dim=0, keepdim=True) - dx.mean(dim=1, keepdim=True) + dx.mean()
    ay = dy - dy.mean(dim=0, keepdim=True) - dy.mean(dim=1, keepdim=True) + dy.mean()
    dcov2_xy = (ax * ay).mean().clamp(min=0.0)
    dcov2_xx = (ax * ax).mean().clamp(min=1e-12)
    dcov2_yy = (ay * ay).mean().clamp(min=1e-12)
    dcor = float(torch.sqrt(dcov2_xy / torch.sqrt(dcov2_xx * dcov2_yy)).item())

    sig_x = torch.median(dx[dx > 0]).clamp(min=1e-3)
    sig_y = torch.median(dy[dy > 0]).clamp(min=1e-3)
    kx = torch.exp(-(dx * dx) / (2.0 * sig_x * sig_x))
    ky = torch.exp(-(dy * dy) / (2.0 * sig_y * sig_y))
    hkx = kx - kx.mean(dim=0, keepdim=True) - kx.mean(dim=1, keepdim=True) + kx.mean()
    hky = ky - ky.mean(dim=0, keepdim=True) - ky.mean(dim=1, keepdim=True) + ky.mean()
    hsic_xy = (hkx * hky).sum().clamp(min=0.0)
    hsic_xx = (hkx * hkx).sum().clamp(min=1e-12)
    hsic_yy = (hky * hky).sum().clamp(min=1e-12)
    nhsic = float((hsic_xy / torch.sqrt(hsic_xx * hsic_yy)).item())

    qs = np.quantile(ys, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    q_prof = []
    for qi in range(5):
        sel = (ys >= qs[qi]) & (ys <= qs[qi + 1]) if qi == 4 else (ys >= qs[qi]) & (ys < qs[qi + 1])
        if sel.sum() >= 10:
            q10, q50, q90 = np.quantile(xs[sel], [0.10, 0.50, 0.90])
            q_prof.append({"quintile": qi + 1, "q10": round(float(q10), 4), "q50": round(float(q50), 4), "q90": round(float(q90), 4)})

    return {
        "pearson_r2": round(r_lin * r_lin, 5),
        "spearman_abs": round(abs(rho_sp), 5),
        "dcor": round(dcor, 5),
        "nhsic": round(nhsic, 5),
        "mi_nats": round(mi_mm, 5),
        "nmi": round(nmi, 5),
        "quintile_profile": q_prof,
    }
