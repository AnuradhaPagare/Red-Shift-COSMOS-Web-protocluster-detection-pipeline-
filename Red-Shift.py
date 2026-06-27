import os
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator, ScalarFormatter
from astropy.io import fits
from astropy.cosmology import Planck15 as COSMO
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from scipy.ndimage import gaussian_filter
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# ----------------------- PLOTTING STYLE -----------------------
mpl.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "grid.color": "#e0e0e0",
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "axes.grid": False,
})

def save_fig(fig, path_png, path_pdf):
    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path_png, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path_pdf, bbox_inches="tight", pad_inches=0.02)

# ----------------------- CONFIG -----------------------
FITS_PATH = "COSMOSWeb_mastercatalog_v1.fits"   # path to master FITS

# Photo-z column candidates (case-insensitive)
Z_MED_CANDS = ["zpdf_med", "z_med", "zbest", "z_best", "z_map", "zphot", "photoz"]
Z_LO_CANDS  = ["zpdf_lo",  "z_lo",  "z16",   "z_16",  "z_low", "zmin"]
Z_HI_CANDS  = ["zpdf_hi",  "z_hi",  "z84",   "z_84",  "z_high","zmax"]

# Evaluate centers in a tight z~9 bin (edit to taste)
Z_SLICE_LO = 8.90
Z_SLICE_HI = 9.10

# Cylinder half-depth in redshift (paper uses ±0.5)
COUNT_DZ = 0.5

# Aperture radii (cMpc)
R_LIST_cMpc      = [0.5, 1.0, 2.5, 5.0, 7.5]
CORE_RADIUS_cMpc = 2.5
MEMBER_LINK_cMpc = 7.5

# Monte Carlo random apertures per radius (paper baseline = 1000)
# For quick smoke tests you can set this to 10, but expect noisier δ at small radii.
N_MC_RANDOM = 1000

# Require ≥50% of the aperture area inside the footprint mask
AREA_FRACTION_MIN = 0.5

# Parallelism
USE_THREADS = True
MAX_WORKERS = min(8, (os.cpu_count() or 2))

# RNG
RNG = np.random.default_rng(42)

# Output dir
OUTDIR = "protocluster_outputs_z9"
os.makedirs(OUTDIR, exist_ok=True)

# ----------------------- UTILS -----------------------
def _native_endian_1d(arr):
    a = np.array(arr, copy=False)
    if a.ndim != 1 or a.dtype == object:
        return None
    if a.dtype.byteorder in (">", "<") and a.dtype.byteorder != "=":
        a = a.byteswap().newbyteorder()
    return np.ascontiguousarray(a)

def _to_numpy(x):
    a = np.asarray(x)
    if a.ndim == 0:
        a = a.reshape(1,)
    return a.astype(float)

def find_first(df, candidates):
    cols = {c.lower(): c for c in df.columns}
    for c in candidates:
        lc = c.lower()
        if lc in cols:
            return cols[lc]
    return None

def find_coord(df):
    ra_cand  = ["ra", "ra_deg", "ra_deg_j2000", "ra2000", "alpha_j2000"]
    dec_cand = ["dec", "dec_deg", "dec_deg_j2000","dec2000","delta_j2000"]
    ra = find_first(df, ra_cand)
    dec = find_first(df, dec_cand)
    if (ra is None) or (dec is None):
        low = [c.lower() for c in df.columns]
        if ra is None:
            for i,c in enumerate(low):
                if "ra" in c:
                    ra = df.columns[i]; break
        if dec is None:
            for i,c in enumerate(low):
                if "dec" in c:
                    dec = df.columns[i]; break
    return ra, dec

def cMpc_to_deg(R_cMpc, z):
    z = np.asarray(z, dtype=float)
    kpc_per_arcmin = COSMO.kpc_comoving_per_arcmin(z).value
    arcmin = (R_cMpc * 1000.0) / np.maximum(kpc_per_arcmin, 1e-9)
    return arcmin / 60.0

def deg_to_cMpc(angle_deg, z):
    z = np.asarray(z, dtype=float)
    kpc_per_arcmin = COSMO.kpc_comoving_per_arcmin(z).value
    arcmin = angle_deg * 60.0
    return (arcmin * kpc_per_arcmin) / 1000.0

def project_xy(ra, dec, ra0=None, dec0=None):
    ra = _to_numpy(ra); dec = _to_numpy(dec)
    if ra0 is None:  ra0 = np.nanmean(ra)
    if dec0 is None: dec0 = np.nanmean(dec)
    x = (ra - ra0) * np.cos(np.deg2rad(dec0))
    y = (dec - dec0)
    return x, y, ra0, dec0

# ----------------------- Raster footprint -----------------------
def build_raster_mask(x, y, nx=700, ny=700):
    """Boolean occupancy mask over (x,y); True where field has coverage."""
    xmin, xmax = float(np.nanmin(x)), float(np.nanmax(x))
    ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
    xi = np.linspace(xmin, xmax, nx+1)
    yi = np.linspace(ymin, ymax, ny+1)
    H, _, _ = np.histogram2d(y, x, bins=[yi, xi])  # (y,x) order
    mask = (H > 0)
    return mask, xi, yi  # mask shape (ny, nx)

def area_fraction_raster(xc, yc, R_deg, mask, xi, yi, n=192):
    """Monte-Carlo estimate of area fraction of a circular aperture within mask."""
    if (mask is None) or (R_deg <= 0):
        return 1.0
    r  = np.sqrt(RNG.random(n)) * R_deg
    th = 2*np.pi * RNG.random(n)
    xs = xc + r*np.cos(th)
    ys = yc + r*np.sin(th)
    ix = np.searchsorted(xi, xs, side="right") - 1
    iy = np.searchsorted(yi, ys, side="right") - 1
    good = (ix >= 0) & (ix < (len(xi)-1)) & (iy >= 0) & (iy < (len(yi)-1))
    inside = np.zeros_like(good, dtype=bool)
    inside[good] = mask[iy[good], ix[good]]
    return float(np.mean(inside)) if inside.size else 0.0

# ----------------------- Split-normal PDF helper -----------------------
def _erf_numpy(x):
    x = np.asarray(x, dtype=float)
    sign = np.sign(x); ax = np.abs(x)
    a1 = 0.254829592; a2 = -0.284496736; a3 = 1.421413741
    a4 = -1.453152027; a5 = 1.061405429; p = 0.3275911
    t = 1.0/(1.0 + p*ax)
    y = 1.0 - (((((a5*t + a4)*t) + a3)*t + a2)*t + a1)*t*np.exp(-ax*ax)
    return sign * y

def _erfc_numpy(x):
    return 1.0 - _erf_numpy(x)

def split_normal_cdf(z, mu, sig_lo, sig_hi):
    z   = np.asarray(z, dtype=float)
    mu  = np.asarray(mu, dtype=float)
    sl  = np.asarray(sig_lo, dtype=float)
    sh  = np.asarray(sig_hi, dtype=float)
    z, mu, sl, sh = np.broadcast_arrays(z, mu, sl, sh)
    sl = np.where(sl <= 0, 1e-6, sl)
    sh = np.where(sh <= 0, 1e-6, sh)

    def Phi(t): return 0.5 * _erfc_numpy(-t / np.sqrt(2.0))

    out = np.empty_like(z, dtype=float)
    left = z <= mu
    out[left]  = Phi((z[left]  - mu[left]) / sl[left])
    out[~left] = Phi((z[~left] - mu[~left]) / sh[~left])
    return out

def prob_between(z1, z2, mu, sig_lo, sig_hi):
    lo = split_normal_cdf(z1, mu, sig_lo, sig_hi)
    hi = split_normal_cdf(z2, mu, sig_lo, sig_hi)
    return np.clip(hi - lo, 0.0, 1.0)

def sigmas_from_bounds(mu, zlo, zhi):
    mu = np.asarray(mu, float); zlo = np.asarray(zlo, float); zhi = np.asarray(zhi, float)
    slo = np.maximum(mu - zlo, 1e-6)
    shi = np.maximum(zhi - mu, 1e-6)
    return slo, shi

def load_catalog(path):
    print(f"Filename: {path}")
    with fits.open(path, memmap=True) as hdul:
        tab_idxs = [i for i,h in enumerate(hdul) if isinstance(h, fits.BinTableHDU)]
        if len(tab_idxs) < 2:
            raise RuntimeError("Expected ≥2 BinTable HDUs (photometry & photo-z).")
        phot_hdu = hdul[tab_idxs[0]]
        leph_hdu = hdul[tab_idxs[1]]

        def table_to_df(hdu):
            data = hdu.data
            cols = {}
            for name in data.names:
                try:
                    arr = _native_endian_1d(data[name])
                    if arr is not None:
                        cols[str(name).strip().lower()] = arr
                except Exception:
                    continue
            return pd.DataFrame(cols)

        phot_df = table_to_df(phot_hdu)
        leph_df = table_to_df(leph_hdu)

    print(f"photometry rows: {len(phot_df)}")
    print(f"photo-z rows:    {len(leph_df)}")
    return phot_df, leph_df

def attach_photoz_to_phot(phot_df, leph_df):
    z_med = find_first(leph_df, Z_MED_CANDS)
    z_lo  = find_first(leph_df, Z_LO_CANDS)
    z_hi  = find_first(leph_df, Z_HI_CANDS)
    if z_med is None:
        raise ValueError("Could not find a photo-z median column in the photo-z table.")

    pz = leph_df[[z_med] + ([z_lo] if z_lo else []) + ([z_hi] if z_hi else [])].copy()
    pz.rename(columns={z_med: "_z_med"}, inplace=True)
    if z_lo: pz.rename(columns={z_lo: "_z_lo"}, inplace=True)
    if z_hi: pz.rename(columns={z_hi: "_z_hi"}, inplace=True)
    if "_z_lo" not in pz.columns: pz["_z_lo"] = pz["_z_med"] - 0.5
    if "_z_hi" not in pz.columns: pz["_z_hi"] = pz["_z_med"] + 0.5

    id_left  = find_first(phot_df, ["id", "object_id", "number", "seq", "source_id"])
    id_right = find_first(leph_df, ["id", "object_id", "number", "seq", "source_id"])

    if (id_left and id_left in phot_df.columns) and (id_right and id_right in leph_df.columns):
        key_df = leph_df[[id_right]].copy()
        key_df.columns = [id_left]
        merged = key_df.join(pz)
        out = phot_df.merge(merged, on=id_left, how="left")
    else:
        pz = pz.iloc[:len(phot_df)].reset_index(drop=True)
        out = phot_df.reset_index(drop=True).copy()
        out = pd.concat([out, pz], axis=1)

    out["_z_med"] = pd.to_numeric(out["_z_med"], errors="coerce")
    out["_z_lo"]  = pd.to_numeric(out["_z_lo"],  errors="coerce")
    out["_z_hi"]  = pd.to_numeric(out["_z_hi"],  errors="coerce")
    lo = np.minimum(out["_z_lo"].values, out["_z_hi"].values)
    hi = np.maximum(out["_z_lo"].values, out["_z_hi"].values)
    med = np.clip(out["_z_med"].values, lo, hi)
    out["_z_lo"], out["_z_hi"], out["_z_med"] = lo, hi, med
    return out

# ----------------------- XY GRID INDEX -----------------------
class XYGridIndex:
    """Uniform grid for fast radius neighbor queries in XY plane."""
    def __init__(self, x, y, cell_size):
        self.x = x; self.y = y
        self.cell = float(cell_size)
        self.xmin = float(np.nanmin(x))
        self.ymin = float(np.nanmin(y))
        ix = np.floor((x - self.xmin) / self.cell).astype(int)
        iy = np.floor((y - self.ymin) / self.cell).astype(int)
        self.bucket = {}
        for i,(gx,gy) in enumerate(zip(ix,iy)):
            self.bucket.setdefault((gx,gy), []).append(i)

    def query_radius(self, xc, yc, R):
        cx = int(np.floor((xc - self.xmin) / self.cell))
        cy = int(np.floor((yc - self.ymin) / self.cell))
        k  = int(np.ceil(R / self.cell)) + 1
        cand = []
        for gx in range(cx - k, cx + k + 1):
            for gy in range(cy - k, cy + k + 1):
                lst = self.bucket.get((gx,gy))
                if lst: cand.extend(lst)
        if not cand:
            return np.array([], dtype=int)
        cand = np.array(cand, dtype=int)
        dx = self.x[cand] - xc
        dy = self.y[cand] - yc
        return cand[(dx*dx + dy*dy) <= R*R]

# ----------------------- Random aperture cache -----------------------
class RandomApertureCache:
    """Cache random positions and neighbor lists per radius."""
    def __init__(self, x_all, y_all, grid, mask, xi, yi):
        self.x_all = x_all; self.y_all = y_all
        self.grid  = grid
        self.mask  = mask; self.xi = xi; self.yi = yi
        self.cache = {}  # (Rdeg, nrand) -> dict

    def get(self, Rdeg, nrand):
        key = (float(Rdeg), int(nrand))
        if key in self.cache:
            return self.cache[key]
        xmin, xmax = float(np.nanmin(self.x_all)), float(np.nanmax(self.x_all))
        ymin, ymax = float(np.nanmin(self.y_all)), float(np.nanmax(self.y_all))
        xr = RNG.uniform(xmin, xmax, nrand)
        yr = RNG.uniform(ymin, ymax, nrand)
        # NOTE: use local variable names to avoid masking self.xi/yi
        fracs = np.array([area_fraction_raster(xx, yy, Rdeg, self.mask, self.xi, self.yi, n=96)
                          for xx, yy in zip(xr, yr)], dtype=float)
        cand_lists = [self.grid.query_radius(xr[i], yr[i], Rdeg) for i in range(nrand)]
        out = dict(xr=xr, yr=yr, fracs=fracs, cand=cand_lists)
        self.cache[key] = out
        return out

# ----------------------- Overdensity & significance -----------------------
def pdf_weighted_counts_centered_idx(core_idx, zmed, s_lo, s_hi, Rdeg, dz,
                                     x_all, y_all, grid, mask, xi, yi,
                                     rand_cache, n_rand):
    xc = x_all[core_idx]; yc = y_all[core_idx]
    f_core = area_fraction_raster(xc, yc, Rdeg, mask, xi, yi, n=192)
    if f_core < AREA_FRACTION_MIN:
        return np.nan, np.nan, (np.nan, np.nan, np.nan)

    zc = zmed[core_idx]
    zwin_lo, zwin_hi = zc - dz, zc + dz

    # neighbors inside aperture
    idxs = grid.query_radius(xc, yc, Rdeg)
    wcount = 0.0 if idxs.size == 0 else float(np.nansum(
        prob_between(zwin_lo, zwin_hi, zmed[idxs], s_lo[idxs], s_hi[idxs])
    )) / max(f_core, 1e-6)

    # Random apertures
    Rpack = rand_cache.get(Rdeg, n_rand)
    rnd_counts = []
    for fr, cand in zip(Rpack["fracs"], Rpack["cand"]):
        if fr < AREA_FRACTION_MIN:
            continue
        if np.size(cand):
            c = float(np.nansum(
                prob_between(zwin_lo, zwin_hi, zmed[cand], s_lo[cand], s_hi[cand])
            )) / max(fr, 1e-6)
            rnd_counts.append(c)

    if not rnd_counts:
        return 0.0, 0.0, (np.nan, np.nan, np.nan)

    rnd_counts = np.asarray(rnd_counts, float)
    mu = float(np.nanmean(rnd_counts))
    if (not np.isfinite(mu)) or (mu <= 0.0):
        return 0.0, 0.0, (np.nan, np.nan, np.nan)

    delta = (wcount / mu) - 1.0
    deltas_rnd = (rnd_counts / mu) - 1.0
    mu_d = float(np.nanmean(deltas_rnd))
    sd_d = float(np.nanstd(deltas_rnd, ddof=1))
    sig = 0.0 if (not np.isfinite(sd_d) or sd_d == 0.0) else (delta - mu_d)/sd_d

    q16, q50, q84 = (np.nanpercentile(rnd_counts, p) for p in (16.0, 50.0, 84.0))
    d_lo = (q16 / mu) - 1.0
    d_md = (q50 / mu) - 1.0
    d_hi = (q84 / mu) - 1.0
    return float(delta), float(sig), (float(d_lo), float(d_md), float(d_hi))

def compute_delta_all_centered_fast(ra, dec, zmed, s_lo, s_hi, R_cMpc, dz, centers_mask,
                                    x_all, y_all, mask, xi, yi):
    Rdeg_typ = cMpc_to_deg(R_cMpc, 9.0)
    grid = XYGridIndex(x_all, y_all, cell_size=Rdeg_typ)
    n_rand = N_MC_RANDOM
    rand_cache = RandomApertureCache(x_all, y_all, grid, mask, xi, yi)

    idxs = np.where(centers_mask)[0]
    deltas = np.full_like(zmed, np.nan, dtype=float)
    sigmas = np.full_like(zmed, np.nan, dtype=float)
    ci_lo  = np.full_like(zmed, np.nan, dtype=float)
    ci_md  = np.full_like(zmed, np.nan, dtype=float)
    ci_hi  = np.full_like(zmed, np.nan, dtype=float)

    Rdegs = cMpc_to_deg(R_cMpc, np.clip(zmed[idxs], 0.1, 20.0))

    if USE_THREADS and len(idxs) > 8:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {
                ex.submit(pdf_weighted_counts_centered_idx,
                          i, zmed, s_lo, s_hi, Rdegs[k], dz,
                          x_all, y_all, grid, mask, xi, yi,
                          rand_cache, n_rand): i
                for k,i in enumerate(idxs)
            }
            for f in tqdm(as_completed(futs), total=len(futs),
                          desc=f"PDF-weighted densities (R={R_cMpc} cMpc, centered ±{dz})"):
                i = futs[f]
                dlt, sig, (dlo, dmd, dhi) = f.result()
                deltas[i] = dlt; sigmas[i] = sig
                ci_lo[i]  = dlo; ci_md[i]  = dmd; ci_hi[i]  = dhi
    else:
        for k,i in enumerate(tqdm(idxs, desc=f"PDF-weighted densities (R={R_cMpc} cMpc, centered ±{dz})")):
            dlt, sig, (dlo, dmd, dhi) = pdf_weighted_counts_centered_idx(
                i, zmed, s_lo, s_hi, Rdegs[k], dz,
                x_all, y_all, grid, mask, xi, yi,
                rand_cache, n_rand
            )
            deltas[i] = dlt; sigmas[i] = sig
            ci_lo[i]  = dlo; ci_md[i]  = dmd; ci_hi[i]  = dhi

    return idxs, deltas, sigmas, (ci_lo, ci_md, ci_hi)

# ----------------------- Core merging (7.5 cMpc, no Δz cut) -----------------------
def merge_cores_xy(core_idxs, x_all, y_all, zmed, deltas, sigmas, link_cMpc=7.5):
    """Merge cores whose projected separation is ≤ link_cMpc (keep higher σ, then higher δ)."""
    if len(core_idxs) <= 1:
        return core_idxs
    order = sorted(core_idxs, key=lambda i: (-sigmas[i], -deltas[i]))
    kept, suppressed = [], set()
    for i in order:
        if i in suppressed:
            continue
        kept.append(i)
        xa, ya = x_all[i], y_all[i]
        zref   = zmed[i] if np.isfinite(zmed[i]) else 9.0
        Rdeg   = cMpc_to_deg(link_cMpc, zref)
        for j in order:
            if j == i or j in suppressed:
                continue
            dx = x_all[j] - xa
            dy = y_all[j] - ya
            if (dx*dx + dy*dy) <= (Rdeg*Rdeg):
                suppressed.add(j)
    return sorted(kept)

# ----------------------- FIGURES -----------------------
def fig_overdensity_hist_slice(ra, dec, zmed, s_lo, s_hi, x_all, y_all, mask, xi, yi):
    centers_mask = (zmed >= Z_SLICE_LO) & (zmed <= Z_SLICE_HI)
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.9), sharey=False)

    summaries = []
    for col, R in enumerate(R_LIST_cMpc):
        idxs, deltas, _, _ = compute_delta_all_centered_fast(
            ra, dec, zmed, s_lo, s_hi, R, COUNT_DZ, centers_mask, x_all, y_all, mask, xi, yi
        )
        d = deltas[idxs]
        d = d[np.isfinite(d)]
        ax = axes[col]
        if d.size == 0:
            ax.set_title(f"R={R:.1f} cMpc | N=0")
            ax.set_xlabel("Overdensity δ"); ax.set_ylabel("Count")
            continue

        mean = float(np.nanmean(d))
        med  = float(np.nanmedian(d))
        std  = float(np.nanstd(d, ddof=1))
        summaries.append((R, d.size, med, mean, std))

        ax.hist(d, bins=28, alpha=0.85, color="#4c78a8", edgecolor="white", lw=0.4)
        ax.axvline(med,  color="#e45756", linestyle="--", lw=1.2, label=f"median={med:.2f}")
        ax.axvline(mean, color="#72b7b2", linestyle="--", lw=1.2, label=f"mean={mean:.2f}")
        ax.axvspan(mean-std, mean+std, color="#bdbdbd", alpha=0.30, label="±1σ")

        # Emphasize the selection reference at R=2.5 cMpc: mark δ95
        if abs(R - CORE_RADIUS_cMpc) < 1e-6 and d.size > 0:
            d95 = float(np.nanpercentile(d, 95.0))
            ax.axvline(d95, color="#000000", lw=1.4, linestyle=":", label=f"95th={d95:.2f}")

        ax.set_title(f"R={R:.1f} cMpc | centers in [{Z_SLICE_LO:.1f},{Z_SLICE_HI:.1f}]  N={d.size}")
        ax.set_xlabel("Overdensity δ")
        if col == 0:
            ax.set_ylabel("Count")
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle(f"Overdensity (δ) distributions for centers in z∈[{Z_SLICE_LO:.1f},{Z_SLICE_HI:.1f}] (z≈9)",
                 y=1.04, fontsize=12)
    save_fig(fig,
             os.path.join(OUTDIR, "delta_histograms.png"),
             os.path.join(OUTDIR, "delta_histograms.pdf"))
    plt.close(fig)
    print(f"🖼️  Saved {os.path.join(OUTDIR, 'delta_histograms.png')}")
    print(f"🖼️  Saved {os.path.join(OUTDIR, 'delta_histograms.pdf')}")

    # Print numeric summary per radius
    print("\n=== δ summary per radius (centers in slice) ===")
    for R, N, med, mean, std in summaries:
        print(f" R={R:3.1f} cMpc | N={N:4d} | median δ={med:6.3f} | mean δ={mean:6.3f} | std={std:6.3f}")

def _scale_inset(ax, at_xy, zref=9.0):
    """Draw a scale reference circles for R=2.5 and 7.5 cMpc."""
    import matplotlib.patches as mpatches
    x0, y0 = at_xy
    r25 = cMpc_to_deg(2.5, zref)
    r75 = cMpc_to_deg(7.5, zref)
    c1 = mpatches.Circle((x0, y0), r25, fill=False, lw=1.0, ec="k")
    c2 = mpatches.Circle((x0, y0), r75, fill=False, lw=1.0, ec="k", ls="--")
    ax.add_patch(c1); ax.add_patch(c2)
    ax.text(x0 + r75*1.05, y0, "7.5 cMpc", va="center", ha="left", fontsize=9)
    ax.text(x0 + r25*1.05, y0, "2.5 cMpc", va="center", ha="left", fontsize=9)

def fig_field_map(ra, dec, zmed, deltas_25, sigmas_25, cores, members_map,
                  x_all, y_all,
                  title="Protocluster candidates at z≈9 (R=2.5 cMpc cores)"):
    keep = (zmed >= Z_SLICE_LO) & (zmed <= Z_SLICE_HI) & np.isfinite(zmed)
    xk, yk = x_all[keep], y_all[keep]
    del_k = deltas_25[keep]; sig_k = sigmas_25[keep]

    nx, ny = 240, 240
    xi = np.linspace(np.nanmin(xk), np.nanmax(xk), nx)
    yi = np.linspace(np.nanmin(yk), np.nanmax(yk), ny)
    H = np.zeros((ny, nx), dtype=float)

    w = np.maximum(0.0, del_k)
    if np.all(~np.isfinite(w)) or (np.nanmax(w) == 0):
        w = np.ones_like(w)

    ix = np.searchsorted(xi, xk, side="left")
    iy = np.searchsorted(yi, yk, side="left")
    ix = np.clip(ix, 1, nx-1); iy = np.clip(iy, 1, ny-1)
    for j in range(ix.size):
        H[iy[j]-1, ix[j]-1] += w[j]

    if _HAS_SCIPY:
        Rdeg = cMpc_to_deg(2.5, 9.0)
        sig_x = (Rdeg / max(np.ptp(xi), 1e-6)) * nx
        sig_y = (Rdeg / max(np.ptp(yi), 1e-6)) * ny
        Hs = gaussian_filter(H, sigma=(sig_y, sig_x))
    else:
        Hs = H

    fig, ax = plt.subplots(figsize=(6.2, 6.4))
    vmax = np.nanpercentile(Hs, 98) if np.any(np.isfinite(Hs)) else 1.0
    im = ax.imshow(Hs, origin="lower",
                   extent=(xi.min(), xi.max(), yi.min(), yi.max()),
                   cmap="YlGnBu", alpha=0.90, vmax=vmax, aspect="equal")

    sizes = 10 + 24*np.clip(sig_k, 0, 6)
    ax.scatter(xk, yk, s=sizes, c="#2f2f2f", alpha=0.75, linewidths=0, label="centers in z≈9")

    for core_idx in cores:
        if not (Z_SLICE_LO <= zmed[core_idx] <= Z_SLICE_HI):
            continue
        xc, yc = x_all[core_idx], y_all[core_idx]
        ax.scatter(xc, yc, marker="*", s=220, c="#1f78b4", edgecolor="k", linewidths=0.6, zorder=5)
        for midx, W in members_map.get(core_idx, []):
            xm, ym = x_all[midx], y_all[midx]
            ax.scatter(xm, ym, marker="*", s=110, c="#33a02c", edgecolor="k", linewidths=0.4, zorder=5, alpha=0.95)

    # Scale inset (lower-left corner)
    _scale_inset(ax, (xi.min() + 0.05*np.ptp(xi), yi.min() + 0.08*np.ptp(yi)), zref=9.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Smoothed density (arb.)")

    ax.set_xlabel("ΔRA cos(Dec0) [deg]")
    ax.set_ylabel("ΔDec [deg]")
    ax.set_title(title)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.legend(frameon=False, loc="upper right")

    save_fig(fig,
             os.path.join(OUTDIR, "field_map.png"),
             os.path.join(OUTDIR, "field_map.pdf"))
    plt.close(fig)
    print(f"🖼️  Saved {os.path.join(OUTDIR, 'field_map.png')}")
    print(f"🖼️  Saved {os.path.join(OUTDIR, 'field_map.pdf')}")

def fig_core_pdfs(core_idx, zmed, s_lo, s_hi, members):
    zc = zmed[core_idx]
    z1 = zc - COUNT_DZ
    z2 = zc + COUNT_DZ
    plot_lo = max(0.0, z1-1.0)
    plot_hi = min(12.0, z2+1.0)

    fig, ax = plt.subplots(figsize=(8.2, 2.8))
    zz = np.linspace(plot_lo, plot_hi, 700)

    p_core = prob_between(zz[:-1], zz[1:], zmed[core_idx], s_lo[core_idx], s_hi[core_idx])
    p_core = np.concatenate([[0.0], np.cumsum(p_core)])
    if p_core.max() > 0:
        p_core /= p_core.max()
    ax.plot(zz, p_core, color="k", lw=2.3, label=f"Core (z≈{zmed[core_idx]:.2f})")

    # To keep legends readable, clip to top 35 members by W
    members_sorted = sorted(members, key=lambda t: -t[1])[:35]
    for midx, W in members_sorted:
        pp = prob_between(zz[:-1], zz[1:], zmed[midx], s_lo[midx], s_hi[midx])
        pp = np.concatenate([[0.0], np.cumsum(pp)])
        if pp.max() > 0:
            pp /= pp.max()
        ax.plot(zz, pp, lw=(1.4 if W>0.5 else 1.0), ls=("-" if W>0.5 else "--"),
                alpha=0.95, label=f"m{midx} (W={W:.2f})")

    ax.axvline(z1, color="#a0a0a0", ls=":", lw=1.1)
    ax.axvline(z2, color="#a0a0a0", ls=":", lw=1.1)
    ax.set_xlabel("z"); ax.set_ylabel("PDF (norm., cumulative proxy)")
    ax.set_title(f"Core {core_idx} & members PDFs (window z={z1:.2f}..{z2:.2f})")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.legend(ncol=2, frameon=False, fontsize=7)

    base = os.path.join(OUTDIR, f"core_{core_idx}_pdfs")
    save_fig(fig, base + ".png", base + ".pdf")
    plt.close(fig)
    print(f"🖼️  Saved {base+'.png'}")
    print(f"🖼️  Saved {base+'.pdf'}")

# ----------------------- MAIN -----------------------
def main():
    # Load catalog & attach photo-z
    phot_df, leph_df = load_catalog(FITS_PATH)
    work_df = attach_photoz_to_phot(phot_df, leph_df)

    # Coordinates & photo-z arrays
    ra_col, dec_col = find_coord(work_df)
    if (ra_col is None) or (dec_col is None):
        raise ValueError("Could not find RA/Dec columns in the photometry table.")

    ra  = pd.to_numeric(work_df[ra_col],  errors="coerce").values
    dec = pd.to_numeric(work_df[dec_col], errors="coerce").values
    zmed = pd.to_numeric(work_df["_z_med"], errors="coerce").values.astype(float)
    zlo  = pd.to_numeric(work_df["_z_lo"],  errors="coerce").values.astype(float)
    zhi  = pd.to_numeric(work_df["_z_hi"],  errors="coerce").values.astype(float)
    s_lo, s_hi = sigmas_from_bounds(zmed, zlo, zhi)

    good = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(zmed) & np.isfinite(s_lo) & np.isfinite(s_hi)
    ra, dec, zmed, s_lo, s_hi = ra[good], dec[good], zmed[good], s_lo[good], s_hi[good]

    # Tangent-plane projection + raster footprint
    x_all, y_all, ra0, dec0 = project_xy(ra, dec)
    mask, xi, yi = build_raster_mask(x_all, y_all, nx=700, ny=700)

    # Quick cosmology scale readout at z≈9
    kpc_per_arcmin = COSMO.kpc_comoving_per_arcmin(9.0).value
    arcmin_per_cMpc = 1000.0 / kpc_per_arcmin
    print("\n=== Scale info at z≈9 ===")
    print(f" kpc_comoving per arcmin: {kpc_per_arcmin:0.1f}")
    print(f" 1 cMpc corresponds to {arcmin_per_cMpc:0.3f} arcmin ({arcmin_per_cMpc/60.0:0.4f} deg)")
    print(f" R=2.5 cMpc aperture radius ≈ {2.5*arcmin_per_cMpc:0.3f} arcmin")
    print(f" R=7.5 cMpc linking radius ≈ {7.5*arcmin_per_cMpc:0.3f} arcmin\n")

    centers_mask = (zmed >= Z_SLICE_LO) & (zmed <= Z_SLICE_HI)
    n_centers = int(np.sum(centers_mask))
    print(f"✅ Centers in the z≈9 slice (z∈[{Z_SLICE_LO:.2f},{Z_SLICE_HI:.2f}]): {n_centers}")

    # Save centers list
    src_df = pd.DataFrame({
        "ra": ra[centers_mask], "dec": dec[centers_mask],
        "z_med": zmed[centers_mask],
        "z_lo": zmed[centers_mask] - s_lo[centers_mask],
        "z_hi": zmed[centers_mask] + s_hi[centers_mask]
    })
    src_path = os.path.join(OUTDIR, f"sources_{Z_SLICE_LO:.2f}_{Z_SLICE_HI:.2f}.csv")
    src_df.to_csv(src_path, index=False)
    print(f"💾 Saved: {src_path}")

    # δ histograms for all radii (+ numeric summary)
    fig_overdensity_hist_slice(ra, dec, zmed, s_lo, s_hi, x_all, y_all, mask, xi, yi)

    # Core selection at R=2.5 cMpc (centered ±0.5 window)
    idxs_25, deltas_25, sigmas_25, (dlo_25, dmd_25, dhi_25) = compute_delta_all_centered_fast(
        ra, dec, zmed, s_lo, s_hi, CORE_RADIUS_cMpc, COUNT_DZ, centers_mask, x_all, y_all, mask, xi, yi
    )

    # 95th percentile δ threshold
    d25 = deltas_25[idxs_25]
    d25 = d25[np.isfinite(d25)]
    prelim_cores = []
    if d25.size == 0:
        print("No δ values to compute 95th percentile (insufficient sample).")
        perc95 = np.nan
    else:
        perc95 = np.nanpercentile(d25, 95.0)
        print(f"\n📈 95th percentile δ threshold (R=2.5 cMpc, centers in z∈[{Z_SLICE_LO:.1f},{Z_SLICE_HI:.1f}]) = {perc95:.3f}")
        for i in idxs_25:
            if np.isfinite(deltas_25[i]) and np.isfinite(sigmas_25[i]):
                if (deltas_25[i] >= perc95) and (sigmas_25[i] > 3.0):
                    prelim_cores.append(int(i))

    print(f"🌌 preliminary cores above cuts: {len(prelim_cores)}")
    # Merge cores within 7.5 cMpc (no Δz cut), prefer higher σ then higher δ
    cores = merge_cores_xy(prelim_cores, x_all, y_all, zmed, deltas_25, sigmas_25,
                           link_cMpc=MEMBER_LINK_cMpc)
    print(f"🌌 core candidates at z≈9 (merged): {len(cores)}\n")

    # Members: within 7.5 cMpc; membership probability W = P(|z-z_core|≤0.5)
    members_map = {}
    for core_idx in cores:
        zc = zmed[core_idx]
        zlo_c, zhi_c = zc - COUNT_DZ, zc + COUNT_DZ
        R_deg = cMpc_to_deg(MEMBER_LINK_cMpc, zc)
        dx = x_all - x_all[core_idx]
        dy = y_all - y_all[core_idx]
        in_link = np.where((dx*dx + dy*dy) <= (R_deg*R_deg))[0]
        W = prob_between(zlo_c, zhi_c, zmed[in_link], s_lo[in_link], s_hi[in_link])
        membs = []
        for idx_m, w in zip(in_link, W):
            if idx_m == core_idx:
                continue
            if w > 0.025:
                membs.append((int(idx_m), float(w)))
        members_map[int(core_idx)] = membs

    # Name cores by descending σ (then δ)
    cores_sorted = sorted(cores, key=lambda i: (-sigmas_25[i], -deltas_25[i]))
    core_names = {i: f"COSMOSWeb_PCz9-{k+1}" for k,i in enumerate(cores_sorted)}

    # Build tables with δ uncertainties and projected sizes
    core_rows = []
    member_rows = []
    for i in cores_sorted:
        name = core_names[i]
        zc = zmed[i]

        d  = deltas_25[i]
        lo = dlo_25[i]; md = dmd_25[i]; hi = dhi_25[i]
        if not np.isfinite(lo) or not np.isfinite(hi):
            err_lo = np.nan; err_hi = np.nan
        else:
            if d <= lo:
                err_lo = 0.0; err_hi = hi - d
            elif d >= hi:
                err_lo = d - hi; err_hi = 0.0
            else:
                err_lo = d - lo; err_hi = hi - d

        membs = members_map.get(i, [])
        all_idxs = [i] + [m for m,_ in membs]
        x_set = x_all[all_idxs]; y_set = y_all[all_idxs]

        w_ra_deg  = np.nanmax(x_set) - np.nanmin(x_set)
        w_dec_deg = np.nanmax(y_set) - np.nanmin(y_set)
        width_ra_cMpc  = deg_to_cMpc(max(w_ra_deg, 0.0), zc)
        width_dec_cMpc = deg_to_cMpc(max(w_dec_deg, 0.0), zc)

        core_rows.append({
            "core_name": name,
            "index": int(i),
            "ra": float(ra[i]),
            "dec": float(dec[i]),
            "z_med": float(zc),
            "delta": float(d),
            "delta_err_lo": float(err_lo) if np.isfinite(err_lo) else np.nan,
            "delta_err_hi": float(err_hi) if np.isfinite(err_hi) else np.nan,
            "sigma": float(sigmas_25[i]),
            "delta_ci16": float(lo) if np.isfinite(lo) else np.nan,
            "delta_ci50": float(md) if np.isfinite(md) else np.nan,
            "delta_ci84": float(hi) if np.isfinite(hi) else np.nan,
            "proj_width_ra_cMpc": float(width_ra_cMpc),
            "proj_width_dec_cMpc": float(width_dec_cMpc),
            "n_members_W>0.025": int(len(membs)),
            "n_members_W>0.5": int(np.sum([1 for _,w in membs if w>0.5]))
        })

        for midx, w in membs:
            member_rows.append({
                "core_name": name,
                "core_index": int(i),
                "member_index": int(midx),
                "ra": float(ra[midx]),
                "dec": float(dec[midx]),
                "z_med": float(zmed[midx]),
                "W": float(w)
            })

    cores_df = pd.DataFrame(core_rows)
    members_df = pd.DataFrame(member_rows)

    cores_path = os.path.join(OUTDIR, "cores.csv")
    cores_df.to_csv(cores_path, index=False)
    print(f"💾 Saved: {cores_path}")

    members_path = os.path.join(OUTDIR, "members.csv")
    members_df.to_csv(members_path, index=False)
    print(f"💾 Saved: {members_path}")

    # Also write a compact top-10 text summary to console
    print("\n=== Top protocluster core candidates (sorted by σ, then δ) ===")
    for row in cores_df.sort_values(["sigma", "delta"], ascending=False).head(10).itertuples():
        n50 = members_df[(members_df.core_index==row.index) & (members_df.W>0.5)].shape[0]
        print(f" {row.core_name:<15} RA={row.ra:10.5f}  Dec={row.dec:9.5f}  z={row.z_med:4.3f} "
              f" δ={row.delta:5.3f}  σ={row.sigma:4.2f}  N50={n50:2d}  "
              f"width[cMpc]≈({row.proj_width_ra_cMpc:4.1f}×{row.proj_width_dec_cMpc:4.1f})")

    # Field map (z≈9)
    fig_field_map(ra, dec, zmed, deltas_25, sigmas_25, cores_sorted, members_map, x_all, y_all)

    # Per-core PDF panels
    for core_idx in cores_sorted:
        fig_core_pdfs(core_idx, zmed, s_lo, s_hi, members_map.get(core_idx, []))

if __name__ == "__main__":
    main()
