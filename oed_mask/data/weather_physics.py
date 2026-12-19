"""Physics-based single and compound adverse-weather degradation engine (Fog, Night, Rain, Snow)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _depth_proxy(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth monocular road-horizon depth proxy normalized to [0.05, 1.0]."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    horizon = float(rng.uniform(0.38, 0.48))
    dist_y = np.where(
        y >= horizon,
        np.clip(1.0 - (y - horizon) / max(1e-3, 1.0 - horizon), 0.0, 1.0) ** 1.45,
        np.clip(0.85 + 0.15 * (1.0 - y / max(1e-3, horizon)), 0.0, 1.0),
    )
    coarse = rng.normal(0.0, 0.12, size=(12, 24)).astype(np.float32)
    patch = ndimage.zoom(coarse, (height / 12.0, width / 24.0), order=1)[:height, :width]
    depth = np.clip(dist_y + patch * (0.3 + 0.7 * dist_y), 0.05, 1.0)
    return depth.astype(np.float32)


def apply_fog(
    img_01: np.ndarray,
    rng: np.random.Generator,
    severity: float | None = None,
    threshold_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beer-Lambert atmospheric scattering: I_adv = t * I + (1 - t) * A, t = exp(-beta * d)."""
    height, width, _ = img_01.shape
    sev = float(rng.uniform(0.45, 1.0)) if severity is None else float(severity)
    depth = _depth_proxy(height, width, rng)
    beta = 1.1 + 2.4 * sev
    trans = np.exp(-beta * depth).astype(np.float32)
    airlight = np.array(
        [rng.uniform(0.76, 0.90), rng.uniform(0.78, 0.91), rng.uniform(0.80, 0.93)],
        dtype=np.float32,
    ).reshape(1, 1, 3)
    out = np.clip(img_01 * trans[..., None] + (1.0 - trans[..., None]) * airlight, 0.0, 1.0)
    out = np.clip(out + rng.normal(0.0, 0.008, size=out.shape).astype(np.float32), 0.0, 1.0)
    gt_invalid = (trans < (0.28 * threshold_scale)).astype(np.uint8)
    return out.astype(np.float32), trans, gt_invalid


def apply_night(
    img_01: np.ndarray,
    rng: np.random.Generator,
    severity: float | None = None,
    threshold_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Low-lux nighttime attenuation, headlight cone, Poisson-Gaussian sensor noise, and oncoming glare."""
    height, width, _ = img_01.shape
    sev = float(rng.uniform(0.45, 1.0)) if severity is None else float(severity)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    cone = np.exp(-((x / 0.55) ** 2 + ((y - 0.88) / 0.34) ** 2))
    base_gain = float(0.24 - 0.14 * sev)
    illum = np.clip(base_gain + (0.48 - 0.18 * sev) * cone, 0.06, 0.72).astype(np.float32)
    wb = np.array([0.92, 0.96, 1.08], dtype=np.float32).reshape(1, 1, 3)
    dark = np.clip((img_01 ** 1.35) * illum[..., None] * wb, 0.0, 1.0)

    sigma_read = float(0.022 + 0.032 * sev)
    shot = np.sqrt(np.clip(dark, 1e-4, 1.0) / 45.0)
    noise = rng.normal(0.0, 1.0, size=dark.shape).astype(np.float32) * np.sqrt(shot * shot + sigma_read * sigma_read)
    out = np.clip(dark + noise, 0.0, 1.0)

    glare_mask = np.zeros((height, width), dtype=np.float32)
    for _ in range(int(rng.integers(1, 3))):
        gy = float(rng.uniform(0.38, 0.58))
        gx = float(rng.uniform(-0.45, 0.45))
        rad = float(rng.uniform(0.04, 0.09))
        halo = np.exp(-(((x - gx) / rad) ** 2 + ((y - gy) / (rad * 0.7)) ** 2))
        glare_mask = np.maximum(glare_mask, halo)
    out = np.clip(out + 0.85 * glare_mask[..., None] * np.array([1.0, 0.96, 0.85], dtype=np.float32), 0.0, 1.0)

    luma_sig = 0.299 * dark[..., 0] + 0.587 * dark[..., 1] + 0.114 * dark[..., 2]
    snr = luma_sig / (np.sqrt(luma_sig / 45.0 + sigma_read * sigma_read) + 1e-5)
    vis = np.clip(snr / 3.5, 0.0, 1.0) * (1.0 - 0.85 * glare_mask)
    gt_invalid = ((vis < (0.22 * threshold_scale)) | (glare_mask > (0.55 / max(1e-3, threshold_scale)))).astype(np.uint8)
    return out.astype(np.float32), vis.astype(np.float32), gt_invalid


def apply_rain(
    img_01: np.ndarray,
    rng: np.random.Generator,
    severity: float | None = None,
    threshold_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directional motion-blurred rain streaks, wet overcast darkening, and distant rain-mist veil."""
    height, width, _ = img_01.shape
    sev = float(rng.uniform(0.45, 1.0)) if severity is None else float(severity)
    depth = _depth_proxy(height, width, rng)
    t_mist = np.exp(-(0.55 + 1.05 * sev) * depth).astype(np.float32)
    veil = np.array([0.62, 0.65, 0.70], dtype=np.float32).reshape(1, 1, 3)
    base = np.clip(img_01 * (0.78 - 0.12 * sev) * t_mist[..., None] + (1.0 - t_mist[..., None]) * veil, 0.0, 1.0)

    h2, w2 = max(16, height // 2), max(16, width // 2)
    density = 0.012 + 0.020 * sev
    drops = (rng.random((h2, w2)) < density).astype(np.float32) * rng.uniform(0.35, 0.95, size=(h2, w2)).astype(np.float32)
    klen = int(9 + 6 * sev)
    kern = np.zeros((klen, klen), dtype=np.float32)
    slope = int(rng.choice([-1, 0, 1]))
    cx = klen // 2
    for i in range(klen):
        j = int(np.clip(cx + (i - cx) * slope // 3, 0, klen - 1))
        kern[i, j] = 1.0
    kern /= kern.sum()
    streaks_2 = ndimage.convolve(drops, kern, mode="nearest")
    streaks = ndimage.zoom(streaks_2, (height / float(h2), width / float(w2)), order=1)[:height, :width]
    streaks = np.clip(streaks * (1.4 + 1.1 * sev), 0.0, 0.75).astype(np.float32)

    out = np.clip(base * (1.0 - 0.45 * streaks[..., None]) + streaks[..., None] * 0.88, 0.0, 1.0)
    vis = np.clip(t_mist * (1.0 - 0.75 * streaks), 0.0, 1.0)
    gt_invalid = (vis < (0.32 * threshold_scale)).astype(np.uint8)
    return out.astype(np.float32), vis.astype(np.float32), gt_invalid


def apply_snow(
    img_01: np.ndarray,
    rng: np.random.Generator,
    severity: float | None = None,
    threshold_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-scale snowfall flakes, atmospheric whiteout veil, and high-albedo scatter."""
    height, width, _ = img_01.shape
    sev = float(rng.uniform(0.45, 1.0)) if severity is None else float(severity)
    depth = _depth_proxy(height, width, rng)
    t_white = np.exp(-(0.80 + 1.55 * sev) * depth).astype(np.float32)
    whiteout = np.array([0.86, 0.89, 0.94], dtype=np.float32).reshape(1, 1, 3)
    base = np.clip(img_01 * t_white[..., None] + (1.0 - t_white[..., None]) * whiteout, 0.0, 1.0)

    h4, w4 = max(16, height // 4), max(16, width // 4)
    flakes_small = (rng.random((h4, w4)) < (0.015 + 0.025 * sev)).astype(np.float32)
    flakes_small = ndimage.gaussian_filter(flakes_small, sigma=0.9) * 3.2
    flakes_big = (rng.random((max(8, h4 // 2), max(8, w4 // 2))) < (0.006 + 0.012 * sev)).astype(np.float32)
    flakes_big = ndimage.gaussian_filter(flakes_big, sigma=1.1) * 4.0
    fs = ndimage.zoom(flakes_small, (height / float(h4), width / float(w4)), order=1)[:height, :width]
    fb = ndimage.zoom(flakes_big, (height / float(flakes_big.shape[0]), width / float(flakes_big.shape[1])), order=1)[:height, :width]
    snow_alpha = np.clip(fs + fb, 0.0, 0.90).astype(np.float32)

    out = np.clip(base * (1.0 - snow_alpha[..., None]) + snow_alpha[..., None] * 0.96, 0.0, 1.0)
    vis = np.clip(t_white * (1.0 - 0.85 * snow_alpha), 0.0, 1.0)
    gt_invalid = (vis < (0.30 * threshold_scale)).astype(np.uint8)
    return out.astype(np.float32), vis.astype(np.float32), gt_invalid


WEATHER_FNS = {
    "fog": apply_fog,
    "night": apply_night,
    "rain": apply_rain,
    "snow": apply_snow,
}


def synthesize_adverse(
    img_01: np.ndarray,
    condition: str,
    seed: int,
    severity: float | None = None,
    threshold_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic single-condition adverse weather synthesis returning (img_adv_01, vis_gt, gt_invalid)."""
    rng = np.random.default_rng(seed)
    if condition == "clear":
        height, width, _ = img_01.shape
        return img_01.astype(np.float32), np.ones((height, width), dtype=np.float32), np.zeros((height, width), dtype=np.uint8)
    if condition not in WEATHER_FNS:
        raise ValueError(f"Unknown condition={condition!r}; expected one of {('clear',) + tuple(WEATHER_FNS)}.")
    return WEATHER_FNS[condition](img_01, rng, severity=severity, threshold_scale=threshold_scale)


def synthesize_compound(
    img_01: np.ndarray,
    mode: str,
    seed: int,
    severity: float = 0.65,
    threshold_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic unseen compound degradation synthesis (night_fog_glare or night_rain_glare)."""
    rng1 = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 7777)
    if mode == "night_fog_glare":
        mid, vis1, inv1 = apply_fog(img_01, rng1, severity=severity, threshold_scale=threshold_scale)
        out, vis2, inv2 = apply_night(mid, rng2, severity=severity, threshold_scale=threshold_scale)
    elif mode == "night_rain_glare":
        mid, vis1, inv1 = apply_rain(img_01, rng1, severity=severity, threshold_scale=threshold_scale)
        out, vis2, inv2 = apply_night(mid, rng2, severity=severity, threshold_scale=threshold_scale)
    else:
        raise ValueError(f"Unknown compound mode={mode!r}; expected 'night_fog_glare' or 'night_rain_glare'.")
    vis_c = np.clip(vis1 * vis2, 0.0, 1.0).astype(np.float32)
    gt_inv = ((inv1 > 0) | (inv2 > 0) | (vis_c < (0.22 * threshold_scale))).astype(np.uint8)
    return out.astype(np.float32), vis_c, gt_inv
