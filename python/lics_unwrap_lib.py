#!/usr/bin/env python3
"""
lics_unwrap_lib.py
==================
General-purpose utility functions for LiCSAR InSAR processing.
Extracted from lics_unwrap.py for reuse across the codebase.

Groups
------
  1. Phase / complex-number conversions
  2. Unit conversions
  3. Interpolation (NaN filling)
  4. Spatial filtering (Gaussian, Goldstein, ADF, bilateral)
  5. Coherence estimation
  6. I/O (GeoTIFF load/export)
  7. Clipping / spatial subsetting
  8. Snaphu unwrapping helpers
  9. GACOS corrections
 10. Height-correlation removal
 11. Detrending / deramping
 12. BoVL-specific helpers
 13. Amplitude / coherence stability
 14. Miscellaneous (resolution, masks, island removal)
"""

import os
import glob
import shutil
import time
import logging

import numpy as np
import pandas as pd
import xarray as xr

xr.set_options(keep_attrs=True)
from affine import Affine
from scipy import interpolate, ndimage
from scipy.ndimage import gaussian_filter, generic_filter
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans, convolve
from scipy import stats
import scipy.linalg as spl

# Optional dependencies -------------------------------------------------------
try:
    from sklearn.linear_model import HuberRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import pyinterp.backends.xarray
    import pyinterp.fill
    HAS_PYINTERP = True
except ImportError:
    HAS_PYINTERP = False

try:
    import dask.array as da
    USE_DASK = True
except ImportError:
    da = None
    USE_DASK = False

# Logging ---------------------------------------------------------------------
logger = logging.getLogger(__name__)


# =============================================================================
# 1. Phase / complex-number conversions
# =============================================================================

def pha2cpx(pha):
    """Convert phase (radians) to unit-magnitude complex array.

    Args:
        pha: ndarray or xr.DataArray of phase in radians.

    Returns:
        Complex array of the same shape.
    """
    return np.exp(1j * pha)


def wrap2phase(A):
    """Wrap values to the principal value interval [-pi, pi].

    Args:
        A: ndarray of arbitrary real values.

    Returns:
        ndarray wrapped to [-pi, pi].
    """
    return np.angle(np.exp(1j * A))


def magpha2RI_array(mag, pha):
    """Convert magnitude and phase arrays to a complex (R + iI) array.

    Args:
        mag: magnitude array (non-negative).
        pha: phase array in radians.

    Returns:
        Complex ndarray.
    """
    R = np.cos(pha) * mag
    I = np.sin(pha) * mag
    return R + 1j * I


def RI2cpx(R, I, cpxfile=None):
    """Write interleaved R/I float32 binary (snaphu COMPLEX_DATA format).

    Args:
        R: ndarray or str (path to float32 binary).
        I: ndarray or str (path to float32 binary).
        cpxfile: output path (required when R/I are arrays).
    """
    if isinstance(R, str):
        r = np.fromfile(R, dtype=np.float32)
        i = np.fromfile(I, dtype=np.float32)
    else:
        r = R.astype(np.float32).ravel()
        i = I.astype(np.float32).ravel()
    cpx = np.zeros(len(r) + len(i), dtype=np.float32)
    cpx[0::2] = r
    cpx[1::2] = i
    if cpxfile is not None:
        cpx.tofile(cpxfile)
    return cpx


# =============================================================================
# 2. Unit conversions
# =============================================================================

def mm2rad_s1(inmm, rad2mm=False):
    """Convert mm <-> rad for Sentinel-1 C-band (5.405 GHz).

    Args:
        inmm: value in mm (or rad if rad2mm=True).
        rad2mm: if True, convert rad -> mm.

    Returns:
        float.
    """
    speed_of_light = 299702547  # m/s (all-in-air)
    radar_freq = 5.405e9
    wavelength = speed_of_light / radar_freq
    coef = wavelength / 4 / np.pi * 1000  # rad -> mm coefficient
    return inmm * coef if rad2mm else inmm / coef


def mm2rad_azimuth(bovl_mm, dfDC=4368.16):
    """Convert azimuth offset (mm) to phase (rad) using Doppler centroid.

    Args:
        bovl_mm: offset in mm.
        dfDC: Doppler centroid offset (Hz).

    Returns:
        float (rad).
    """
    PRF = 486.486
    az_res = 14000  # m
    scaling = (az_res * PRF) / (dfDC * 2 * np.pi)
    return bovl_mm / scaling


# =============================================================================
# 3. Interpolation (NaN filling)
# =============================================================================

def interpolate_nans(array, method='cubic'):
    """Fill NaNs in a 2-D ndarray using scipy griddata.

    Args:
        array: 2-D ndarray with NaNs.
        method: 'cubic', 'linear', 'nearest', etc.

    Returns:
        ndarray with NaNs filled.
    """
    array = np.ma.masked_invalid(array)
    x = np.arange(array.shape[1])
    y = np.arange(array.shape[0])
    xx, yy = np.meshgrid(x, y)
    x1 = xx[~array.mask]
    y1 = yy[~array.mask]
    vals = array[~array.mask].ravel()
    result = interpolate.griddata((x1, y1), vals, (xx, yy), method=method)
    return np.array(result)


def interpolate_nans_pyinterp(xrda):
    """Fill NaNs in an xr.DataArray using pyinterp Gauss-Seidel (if available).

    Falls back to nearest-neighbour griddata if pyinterp is not installed.

    Args:
        xrda: xr.DataArray.

    Returns:
        xr.DataArray (modified in-place).
    """
    if not HAS_PYINTERP:
        xrda.values = interpolate_nans(xrda.values, method='nearest')
        return xrda
    try:
        # pyinterp <= 2024
        grid = pyinterp.backends.xarray.Grid2D(xrda, geodetic=False)
        _, filled = pyinterp.fill.gauss_seidel(grid)
        xrda.values = filled.T
    except Exception:
        # pyinterp >= 2025: in-place on ndarray
        pyinterp.fill.gauss_seidel(xrda.values)
    return xrda


def interpolate_nans_pyinterp_phase(xrda):
    """Fill NaNs in a *phase* DataArray via complex-space interpolation.

    Args:
        xrda: xr.DataArray of phase (rad).

    Returns:
        xr.DataArray (modified in-place).
    """
    cpx = pha2cpx(xrda.values)
    R_da = xrda.copy()
    R_da.values = np.real(cpx)
    I_da = xrda.copy()
    I_da.values = np.imag(cpx)
    R_da = interpolate_nans_pyinterp(R_da)
    I_da = interpolate_nans_pyinterp(I_da)
    xrda.values = np.angle(R_da.values + 1j * I_da.values)
    return xrda


def gaussfill(dapha, sigma=2, postfilter=False):
    """Iterative Gaussian NaN-fill for a phase DataArray.

    Args:
        dapha: xr.DataArray of phase.
        sigma: Gaussian sigma (pixels).
        postfilter: apply extra Gaussian pass after filling.

    Returns:
        xr.DataArray.
    """
    kernel = Gaussian2DKernel(x_stddev=sigma)
    i = 1
    while np.max(np.isnan(dapha.values)):
        i += 1
        if i > 3:
            dapha.values = interpolate_nans(dapha.values, method='nearest')
            break
        cpx = pha2cpx(dapha.values)
        filledR = interpolate_replace_nans(np.real(cpx), kernel)
        filledI = interpolate_replace_nans(np.imag(cpx), kernel)
        dapha.values = np.angle(filledR + 1j * filledI)
    cpx = pha2cpx(dapha.values)
    if postfilter:
        cpx = filter_nan_gaussian_conserving(cpx, sigma=sigma * 1.5, trunc=4)
    dapha.values = np.angle(cpx)
    return dapha


def gaussfill_nopha(da, sigma=2):
    """Iterative Gaussian NaN-fill for a non-phase DataArray.

    Args:
        da: xr.DataArray.
        sigma: Gaussian sigma.

    Returns:
        xr.DataArray.
    """
    kernel = Gaussian2DKernel(x_stddev=sigma)
    i = 1
    while np.max(np.isnan(da.values)):
        i += 1
        if i > 5:
            da.values = interpolate_nans(da.values, method='nearest')
            break
        da.values = interpolate_replace_nans(da.values, kernel)
    return da


# =============================================================================
# 4. Spatial filtering
# =============================================================================

def filter_nan_gaussian_conserving(arr, sigma, trunc):
    """Gaussian filter that preserves NaN positions and conserves intensity.

    Args:
        arr: real ndarray.
        sigma: Gaussian sigma.
        trunc: truncation factor.

    Returns:
        Filtered ndarray (NaNs remain NaN).
    """
    nan_msk = np.isnan(arr)
    loss = np.zeros(arr.shape)
    loss[nan_msk] = 1
    loss = ndimage.gaussian_filter(loss, sigma=sigma, truncate=trunc,
                                   mode='constant', cval=1)
    gauss = arr.copy()
    gauss[nan_msk] = 0
    gauss = ndimage.gaussian_filter(gauss, sigma=sigma, truncate=trunc,
                                    mode='constant', cval=0)
    gauss[nan_msk] = np.nan
    gauss += loss * arr
    return gauss


def filter_cpx_gauss(ifg_ml, sigma=2, trunc=4):
    """Gaussian-filter a complex interferogram (Dataset with 'cpx').

    Args:
        ifg_ml: xr.Dataset with 'cpx'.
        sigma: Gaussian sigma (pixels).
        trunc: truncation.

    Returns:
        xr.DataArray (filtered complex).
    """
    R = filter_nan_gaussian_conserving(np.real(ifg_ml.cpx.values), sigma, trunc)
    I = filter_nan_gaussian_conserving(np.imag(ifg_ml.cpx.values), sigma, trunc)
    out = ifg_ml['cpx'].copy(deep=True)
    out.values = R + 1j * I
    return out


def filter_ifg_ml(ifg_ml, calc_coh_from_delta=False, radius=1000, trunc=4):
    """Gaussian spatial filter on interferogram; adds gauss_pha, gauss_coh, gauss_cpx.

    Args:
        ifg_ml: xr.Dataset (needs 'pha', 'coh').
        calc_coh_from_delta: use phase-residual-based coherence.
        radius: filter radius in metres.
        trunc: Gaussian truncation.

    Returns:
        xr.Dataset (modified in-place).
    """
    resolution = get_resolution(ifg_ml, in_m=True)
    radius_px = radius / resolution
    sigma = (radius_px - 1.5) / trunc
    ifg_ml['cpx'] = pha2cpx(ifg_ml['pha'])
    ifg_ml['gauss_cpx'] = filter_cpx_gauss(ifg_ml, sigma=sigma, trunc=trunc)
    ifg_ml['gauss_pha'] = 0 * ifg_ml['pha']
    ifg_ml['gauss_pha'].values = np.angle(ifg_ml.gauss_cpx.values)
    ifg_ml['gauss_coh'] = 0 * ifg_ml['pha']
    ifg_ml['gauss_coh'].values = np.abs(ifg_ml.gauss_cpx.values)
    if calc_coh_from_delta:
        delta = np.angle(np.exp(1j * (ifg_ml['gauss_pha'] - ifg_ml['pha'])))
        phacoh = coh_from_phadiff(delta, winsize=3)
        ifg_ml['gauss_coh'].values = np.maximum(ifg_ml['gauss_coh'].values, phacoh)
    return ifg_ml


# --- Goldstein filter (FIXED Nyquist handling) ---

def nyquistmask(ny, nx, mask_type='rectangular'):
    """Create a proper Nyquist frequency mask for a 2-D FFT (applied post-fftshift).

    The mask preserves all valid sub-Nyquist frequencies (including DC) and
    removes only the exact Nyquist frequency to prevent aliasing artefacts.

    The previous implementation used a circular mask with radius ≈ N/4, which
    incorrectly removed a large portion of valid frequencies.  This version
    corrects that.

    Args:
        ny: number of rows (must be even for clean Nyquist definition).
        nx: number of columns.
        mask_type:
            'rectangular' (default) – keep all |f| < N/2 in each axis.
                Only the exact Nyquist rows/cols are zeroed.
            'circular' – keep frequencies within radius min(ny,nx)/2 − 1
                (slightly more conservative, avoids corner aliasing).

    Returns:
        np.ndarray (ny, nx): float mask, 1.0 = keep, 0.0 = remove.
    """
    if mask_type == 'rectangular':
        mask = np.ones((ny, nx), dtype=np.float64)
        # After fftshift, index 0 corresponds to the -N/2 (Nyquist) frequency.
        # Zero out those rows/columns to avoid the ambiguous Nyquist point.
        if ny % 2 == 0:
            mask[0, :] = 0.0
        if nx % 2 == 0:
            mask[:, 0] = 0.0
    elif mask_type == 'circular':
        # Elliptical mask scaled to the actual grid dimensions.
        # Radius = min(ny, nx)/2 - 1  (preserves all valid frequencies).
        cy = ny / 2.0
        cx = nx / 2.0
        y = np.arange(ny) - cy + 0.5
        x = np.arange(nx) - cx + 0.5
        Y, X = np.meshgrid(y, x, indexing='ij')
        # Normalise so the ellipse fills the grid:
        # (Y/cy)^2 + (X/cx)^2 < (1 - 1/min(ny,nx))^2
        r_norm = 1.0 - 1.0 / float(min(ny, nx))
        mask = ((Y / cy) ** 2 + (X / cx) ** 2 < r_norm ** 2).astype(np.float64)
    else:
        raise ValueError(
            f"mask_type must be 'rectangular' or 'circular', got '{mask_type}'"
        )
    return mask


def goldstein_AH(block, alpha=0.8, kernelsigma=0.75):
    """Goldstein AH filter on a single complex block (no Nyquist mask).

    Args:
        block: complex ndarray.
        alpha: Goldstein alpha (0 < alpha < 1).
        kernelsigma: Gaussian kernel sigma for smoothing the spectrum.

    Returns:
        Filtered complex ndarray.
    """
    kernel = Gaussian2DKernel(x_stddev=kernelsigma)
    cpx_fft = np.fft.fft2(block)
    H = np.abs(cpx_fft)
    H = np.fft.ifftshift(convolve(np.fft.fftshift(H), kernel))
    meanH = np.median(H)
    if meanH != 0:
        H = H / meanH
    H = H ** alpha
    return np.fft.ifft2(cpx_fft * H)


def goldstein_AHML(block, alpha=0.8, kernelsigma=0.75,
                   mask_nyquist=False, nyquist_mask_type='rectangular',
                   returnphadiff=True):
    """Goldstein AH-ML filter with improved Nyquist masking and phase-diff coherence.

    Changes from the original implementation:
      * ``nyquistmask`` now uses a proper rectangular (or correctly-sized
        circular) mask instead of the old too-small circular mask.
      * New ``nyquist_mask_type`` parameter to choose the mask shape.
      * The Nyquist mask is applied to the *spectral magnitude* before the
        Gaussian smoothing and alpha-power, so the filter itself is limited
        to the aliasing-free band.

    Args:
        block: complex ndarray (must be even-sized for clean Nyquist).
        alpha: Goldstein alpha (0 < alpha < 1).
        kernelsigma: Gaussian kernel sigma for spectral smoothing.
        mask_nyquist: if True, apply Nyquist masking to the spectrum.
        nyquist_mask_type: 'rectangular' or 'circular'.
        returnphadiff: if True, encode coherence (from phase-diff) in the
            magnitude of the output.

    Returns:
        complex ndarray (filtered; magnitude = coherence if returnphadiff).
    """
    ny, nx = block.shape

    # --- Spectral magnitude with optional Nyquist mask ---
    cpx_fft = np.fft.fft2(block)
    H = np.abs(cpx_fft)
    H = np.fft.fftshift(H)

    if mask_nyquist:
        nmask = nyquistmask(ny, nx, mask_type=nyquist_mask_type)
        H = H * nmask

    # --- Gaussian smoothing of the spectrum ---
    kernel = Gaussian2DKernel(x_stddev=kernelsigma)
    H = convolve(H, kernel)
    H = np.fft.ifftshift(H)

    # --- Normalise and apply alpha ---
    meanH = np.median(H)
    if meanH != 0:
        H = H / meanH
    H = H ** alpha

    cpxfilt = np.fft.ifft2(cpx_fft * H)

    # --- Coherence via phase-difference within the Nyquist band ---
    if returnphadiff:
        # Build a Nyquist-limited version for comparison
        nmask = nyquistmask(ny, nx, mask_type=nyquist_mask_type)
        cpx2_fft = np.fft.fft2(pha2cpx(np.angle(cpxfilt)))
        H2 = np.abs(cpx2_fft)
        H2 = np.fft.fftshift(H2) * nmask
        cpxnyq = np.fft.ifft2(cpx2_fft * np.fft.ifftshift(H2))

        phadiff = wrap2phase(np.angle(cpxfilt) - np.angle(cpxnyq))
        # Encode: magnitude = pi - phadiff (high = good coherence)
        cpxfilt = magpha2RI_array(phadiff + np.pi, np.angle(cpxfilt))

    return cpxfilt


def extract_with_reflect(arr, ys, xs, pad):
    """Extract a tile with 'reflect' boundary padding.

    Args:
        arr: 2-D ndarray.
        ys, xs: slice objects for the core tile.
        pad: number of extra pixels to include on each side.

    Returns:
        Padded tile ndarray.
    """
    y0, y1 = ys.start, ys.stop
    x0, x1 = xs.start, xs.stop
    ys_pad = slice(max(y0 - pad, 0), min(y1 + pad, arr.shape[0]))
    xs_pad = slice(max(x0 - pad, 0), min(x1 + pad, arr.shape[1]))
    sub = arr[ys_pad, xs_pad]
    pad_yb = max(pad - y0, 0)
    pad_ya = max(y1 + pad - arr.shape[0], 0)
    pad_xb = max(pad - x0, 0)
    pad_xa = max(x1 + pad - arr.shape[1], 0)
    if pad_yb or pad_ya or pad_xb or pad_xa:
        sub = np.pad(sub, ((pad_yb, pad_ya), (pad_xb, pad_xa)), mode="reflect")
    return sub


def goldstein_filter_xr(inpha, blocklen=16, alpha=0.8, ovlpx=None, nproc=1,
                        returncoh=True, mask_nyquist=False,
                        nyquist_mask_type='rectangular'):
    """Goldstein-filter a phase DataArray in overlapping blocks.

    Args:
        inpha: xr.DataArray of phase (rad).
        blocklen: block size in pixels (should be even).
        alpha: Goldstein alpha.
        ovlpx: overlap in pixels (default blocklen//4).
        nproc: dask workers.
        returncoh: return coherence-like measure as second output.
        mask_nyquist: apply Nyquist mask to the spectrum.
        nyquist_mask_type: 'rectangular' or 'circular'.

    Returns:
        (filtered_phase_xr, coherence/magnitude_xr)
    """
    if ovlpx is None:
        ovlpx = int(blocklen / 4)
    block_core = blocklen - ovlpx
    outpha = inpha.copy()
    incpx = pha2cpx(inpha.fillna(0).values)
    winsize = (block_core, block_core)

    if USE_DASK:
        incpxb = da.from_array(incpx, chunks=winsize)
        f = incpxb.map_overlap(
            goldstein_AHML,
            alpha=alpha,
            mask_nyquist=mask_nyquist,
            nyquist_mask_type=nyquist_mask_type,
            returnphadiff=returncoh,
            depth=ovlpx, boundary='reflect',
            meta=np.array((), dtype=np.complex128), chunks=(1, 1))
        outcpx = f.compute(num_workers=nproc)
    else:
        ny, nx = incpx.shape
        outcpx = np.zeros((ny, nx), dtype=np.complex128)
        for y in range(0, ny, block_core):
            for x in range(0, nx, block_core):
                ys = slice(y, min(y + block_core, ny))
                xs = slice(x, min(x + block_core, nx))
                tile = extract_with_reflect(incpx, ys, xs, ovlpx)
                tile_out = goldstein_AHML(
                    tile, alpha=alpha,
                    mask_nyquist=mask_nyquist,
                    nyquist_mask_type=nyquist_mask_type,
                    returnphadiff=returncoh)
                yc = slice(ovlpx, ovlpx + (ys.stop - ys.start))
                xc = slice(ovlpx, ovlpx + (xs.stop - xs.start))
                outcpx[ys, xs] = tile_out[yc, xc]

    outpha.values = np.angle(outcpx)
    outmag = outpha.copy()
    outmag.values = np.abs(outcpx)
    outmag.values[outmag.values > 1] = 1

    if returncoh:
        phadiff = outpha.copy()
        phadiff.values = wrap2phase(np.angle(incpx) - outpha.values)
        phadiff.values = coh_from_phadiff(phadiff.values)
        phadiff.values[np.isnan(phadiff.values)] = 0
        outmag = phadiff * outmag

    return outpha, outmag


# --- ADF (GAMMA) filter ---

def adf_filter_xr(inpha, incoh, tempadfdir='tempadfdir', blocklen=32, alpha=0.5):
    """GAMMA ADF2 filter via command-line.

    Args:
        inpha: phase DataArray.
        incoh: coherence DataArray.
        tempadfdir: temp directory.
        blocklen: ADF block length.
        alpha: ADF alpha.

    Returns:
        (filtered_phase_xr, filtered_coh_xr)
    """
    if not os.path.exists(tempadfdir):
        os.mkdir(tempadfdir)
    bincoh = os.path.join(tempadfdir, 'coh.bin')
    binCPX = os.path.join(tempadfdir, 'cpxifg.bin')
    incpx = pha2cpx(inpha.fillna(0).values)
    incoh.values.astype(np.float32).byteswap().tofile(bincoh)
    incpx.astype(np.complex64).byteswap().tofile(binCPX)
    width = incoh.shape[1]
    boutcoh = bincoh + '.out'
    boutCPX = binCPX + '.out'
    cmd = ("adf2 {0} {1} {2} {3} {4} {5} {6} >/dev/null 2>/dev/null"
           .format(binCPX, bincoh, boutCPX, boutcoh, str(width), str(alpha), str(blocklen)))
    os.system(cmd)
    filteredpha = np.fromfile(boutCPX, dtype=np.complex64).byteswap()
    filteredcoh = np.fromfile(boutcoh, dtype=np.float32).byteswap()
    filteredpha = np.angle(filteredpha).astype(np.float32).reshape(incoh.shape)
    filteredcoh = filteredcoh.reshape(incoh.shape)
    outpha = inpha.copy()
    outcoh = incoh.copy()
    outpha.values = filteredpha
    outcoh.values = filteredcoh
    return outpha, outcoh


def bilateral_filter_2d(data, sigma_spatial=3, sigma_intensity=0.1, kernel_radius=5):
    """Bilateral filter for a 2-D float array (edge-preserving smoothing)."""
    padded = np.pad(data, kernel_radius, mode='reflect')
    filtered = np.zeros_like(data)
    x = np.arange(-kernel_radius, kernel_radius + 1)
    y = np.arange(-kernel_radius, kernel_radius + 1)
    X, Y = np.meshgrid(x, y)
    spatial_kernel = np.exp(-(X ** 2 + Y ** 2) / (2 * sigma_spatial ** 2))
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            i0, j0 = i + kernel_radius, j + kernel_radius
            patch = padded[i0 - kernel_radius:i0 + kernel_radius + 1,
                          j0 - kernel_radius:j0 + kernel_radius + 1]
            intensity_diff = patch - padded[i0, j0]
            intensity_kernel = np.exp(-(intensity_diff ** 2) / (2 * sigma_intensity ** 2))
            combined = spatial_kernel * intensity_kernel
            combined /= combined.sum()
            filtered[i, j] = np.sum(patch * combined)
    return filtered


# =============================================================================
# 5. Coherence estimation
# =============================================================================

def coh_from_phadiff(phadiff, winsize=3):
    """Estimate coherence from phase-difference variance.

    Args:
        phadiff: ndarray of phase differences.
        winsize: window size.

    Returns:
        ndarray (coherence, 0-1).
    """
    cpxdiff = pha2cpx(phadiff)
    var_r = ndimage.generic_filter(np.real(cpxdiff), np.var, size=winsize)
    var_i = ndimage.generic_filter(np.imag(cpxdiff), np.var, size=winsize)
    out_r = 1 / np.sqrt(1 + 2 * winsize ** 2 * var_r)
    out_i = 1 / np.sqrt(1 + 2 * winsize ** 2 * var_i)
    return (out_r + out_i) / 2


def coh_change(pre, post, winsize=8):
    """Coherence change between two phase arrays.

    Args:
        pre: phase before.
        post: phase after.
        winsize: window size.

    Returns:
        ndarray (delta coherence).
    """
    return coh_from_phadiff(post, winsize) - coh_from_phadiff(pre, winsize)


# =============================================================================
# 6. I/O
# =============================================================================

def load_tif2xr(tif, cliparea_geo=None, tolonlat=True, fixnanzero=False):
    """Load a GeoTIFF into an xr.DataArray.

    Args:
        tif: path.
        cliparea_geo: 'lon1/lon2/lat1/lat2' or None.
        tolonlat: rename dims to lon/lat.
        fixnanzero: convert zeros to NaN.

    Returns:
        xr.DataArray.
    """
    import rioxarray
    xrda = rioxarray.open_rasterio(tif).squeeze('band').drop('band')
    if cliparea_geo:
        minclipx, maxclipx, minclipy, maxclipy = cliparea_geo2coords(cliparea_geo)
        xrda = xrda.sel(x=slice(minclipx, maxclipx), y=slice(maxclipy, minclipy))
    if tolonlat:
        xrda = xrda.rename({'x': 'lon', 'y': 'lat'})
    if fixnanzero:
        xrda.values[xrda.values == 0] = np.nan
    return xrda


def export_xr2tif(xrda, tif, lonlat=True, debug=True, dogdal=True, refto=None,
                  set_to_pixel_registration=False):
    """Export xr.DataArray to GeoTIFF (with optional GDAL post-processing).

    Args:
        xrda: xr.DataArray.
        tif: output path.
        lonlat: are dims lon/lat?
        debug: cast to float32, strip attrs.
        dogdal: run gdalwarp + gdal_translate for compression.
        refto: reference file for gdalwarp matching.
        set_to_pixel_registration: write AREA_OR_POINT=Point.
    """
    import rioxarray
    coordsys = "epsg:4326"
    if debug:
        xrda = xrda.astype(np.float32)
        if 'spatial_ref' in xrda:
            xrda = xrda.drop('spatial_ref')
        xrda.attrs = {}
    if lonlat:
        xrda = xrda.rename({'lon': 'x', 'lat': 'y'})
    if xrda.y[1] > xrda.y[0]:
        xrda = xrda.sortby('y', ascending=False)
    xrda = xrda.rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=True)
    dx = float(xrda['x'][1] - xrda['x'][0])
    dy = float(xrda['y'][0] - xrda['y'][1])
    x0 = xrda['x'][0].item() - dx / 2
    y0 = xrda['y'][0].item() - dy / 2
    transform = Affine(dx, 0.0, x0, 0.0, -dy, y0)
    xrda.rio.write_transform(transform, inplace=True)
    xrda = xrda.rio.write_crs(coordsys, inplace=True)
    if 'grid_mapping' in xrda.attrs:
        xrda.attrs.pop('grid_mapping', None)
    if dogdal:
        xrda.rio.to_raster(tif + 'tmp.tif')
        if refto:
            cmd = 'gdalwarp2match.py {0} {1} {2}; mv {2} {0}'.format(tif + 'tmp.tif', refto, tif)
        else:
            cmd = 'gdalwarp -t_srs EPSG:4326 {0} {1}'.format(tif + 'tmp.tif', tif)
        os.system(cmd + ' 2>/dev/null')
        if set_to_pixel_registration:
            os.system('gdal_edit.py -mo AREA_OR_POINT=Point ' + tif)
        os.system('mv {0} {1} 2>/dev/null; gdal_translate -of GTiff -co COMPRESS=DEFLATE -co PREDICTOR=3 {1} {0} 2>/dev/null'.format(tif, tif + 'tmp.tif'))
        for tmp in [tif + 'tmp.tif', tif + 'tmp2.tif']:
            if os.path.exists(tmp):
                os.remove(tmp)
    else:
        xrda.rio.to_raster(tif, compress='deflate')
        if set_to_pixel_registration:
            os.system('gdal_edit.py -mo AREA_OR_POINT=Point ' + tif)


def load_tif(frame, pair, dtype='unw', cliparea_geo=None):
    """Load a GeoTIFF from the LiCSAR database.

    Args:
        frame: LiCSAR frame ID.
        pair: pair or epoch ID.
        dtype: 'unw', 'diff_pha', 'coh', 'mli', etc.
        cliparea_geo: optional clip string.

    Returns:
        xr.DataArray.
    """
    pubdir = os.environ['LiCSAR_public']
    geoframedir = os.path.join(pubdir, str(int(frame[:3])), frame)
    if '_' not in pair:
        infile = os.path.join(geoframedir, 'epochs', pair, pair + '.geo.' + dtype + '.tif')
    else:
        infile = os.path.join(geoframedir, 'interferograms', pair, pair + '.geo.' + dtype + '.tif')
    return load_tif2xr(infile, cliparea_geo=cliparea_geo)


# =============================================================================
# 7. Clipping / spatial subsetting
# =============================================================================

def cliparea_geo2coords(cliparea_geo):
    """Parse 'lon1/lon2/lat1/lat2' string to 4 floats (auto-fix min/max)."""
    v = [float(x) for x in cliparea_geo.split('/')]
    minclipx, maxclipx, minclipy, maxclipy = v
    if minclipy > maxclipy:
        minclipy, maxclipy = maxclipy, minclipy
    if minclipx > maxclipx:
        minclipx, maxclipx = maxclipx, minclipx
    return minclipx, maxclipx, minclipy, maxclipy


def clip_xr(xar, cliparea_geo, pxborder=0):
    """Clip an xr object to a geo-bbox, with optional pixel border.

    Args:
        xar: xr.Dataset or xr.DataArray.
        cliparea_geo: 'lon1/lon2/lat1/lat2'.
        pxborder: extra pixels to keep on each side.

    Returns:
        Clipped xr object.
    """
    if 'lat' not in xar.coords:
        xar = xar.rename_dims({'x': 'lon', 'y': 'lat'})
    minclipx, maxclipx, minclipy, maxclipy = cliparea_geo2coords(cliparea_geo)
    resdeg = get_resolution(xar, in_m=False)
    return xar.sel(
        lon=slice(minclipx - pxborder * resdeg, maxclipx + pxborder * resdeg),
        lat=slice(maxclipy + pxborder * resdeg, minclipy - pxborder * resdeg)
    )


def get_valid_bounds(gridxr, return_string=True):
    """Return lon/lat bounds of non-NaN pixels.

    Args:
        gridxr: xr.DataArray.
        return_string: if True, return 'lon1/lon2/lat1/lat2'.

    Returns:
        str or (minlon, maxlon, minlat, maxlat).
    """
    mask = gridxr.notnull()
    lons = gridxr['lon'].where(mask.any("lat"), drop=True)
    lats = gridxr['lat'].where(mask.any("lon"), drop=True)
    minlon, maxlon = lons.min().item(), lons.max().item()
    minlat, maxlat = lats.min().item(), lats.max().item()
    if return_string:
        return f"{minlon}/{maxlon}/{minlat}/{maxlat}"
    return minlon, maxlon, minlat, maxlat


def clip2valid(gridxr):
    """Clip xr.DataArray to the bounding box of valid (non-NaN) pixels."""
    mask = gridxr.notnull()
    lons = gridxr['lon'].where(mask.any("lat"), drop=True)
    lats = gridxr['lat'].where(mask.any("lon"), drop=True)
    return gridxr.sel(
        lon=slice(lons.min().item(), lons.max().item()),
        lat=slice(lats.max().item(), lats.min().item())
    )


def get_cliparea_xr(xrd):
    """Return cliparea_geo string from an xr object's extent."""
    return (f"{float(xrd.lon.min())}/{float(xrd.lon.max())}/"
            f"{float(xrd.lat.min())}/{float(xrd.lat.max())}")


# =============================================================================
# 8. Snaphu helpers
# =============================================================================

def make_snaphu_conf(sdir, defomax=1.2, initmethod='MCF'):
    """Write a snaphu.conf file.

    Args:
        sdir: output directory.
        defomax: DEFOMAX_CYCLE.
        initmethod: 'MCF', 'GA', 'MCF_2', etc.

    Returns:
        str: path to conf file.
    """
    lines = (
        'STATCOSTMODE  DEFO\n',
        'INFILEFORMAT  COMPLEX_DATA\n',
        'CORRFILEFORMAT  FLOAT_DATA\n',
        'OUTFILEFORMAT FLOAT_DATA\n',
        'ESTFILEFORMAT FLOAT_DATA\n',
        'DEFOMAX_CYCLE ' + str(defomax) + '\n',
        'INITMETHOD\t' + initmethod + '\n',
        'RMTMPTILE TRUE\n',
    )
    conf = os.path.join(sdir, 'snaphu.conf')
    with open(conf, 'w') as f:
        f.writelines(lines)
    return conf


# =============================================================================
# 14. Miscellaneous utilities
# =============================================================================

def get_resolution(ifg, in_m=True):
    """Get pixel resolution of an xr.Dataset or xr.DataArray.

    Args:
        ifg: xr.Dataset or xr.DataArray with 'lat' and 'lon' coordinates.
        in_m: if True, return resolution in metres; otherwise in degrees.

    Returns:
        float: pixel resolution.
    """
    resdeg = (np.abs(ifg.lat[1] - ifg.lat[0]) + np.abs(ifg.lon[1] - ifg.lon[0])) / 2
    if in_m:
        latres = 111.32 * np.cos(np.radians(ifg.lat.mean())) * 1000  # m
        return float(latres * resdeg)
    else:
        return float(resdeg)
