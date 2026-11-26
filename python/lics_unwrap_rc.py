#!/usr/bin/env python3
"""
lics_unwrap.py
==============
LiCSAR InSAR unwrapper — main module.

Author: Milan Lazecky, 2021-2023, University of Leeds
Version: 1.1.0 (2025) — restructured with lics_unwrap_lib, UnwrapConfig, CLI

This module provides the high-level unwrapping workflow:
  - cascade_unwrap()   : multi-scale cascade unwrapping
  - process_ifg()      : process a single interferogram by frame/pair
  - process_ifg_pair() : process from raw geotiff files
  - process_ifg_core() : core unwrapping procedure
  - process_frame()    : process an entire LiCSAR frame
  - main()             : command-line entry point

General-purpose utilities (filtering, I/O, conversions, etc.) live in
  lics_unwrap_lib.py
and are imported below.
"""

import os
import glob
import shutil
import subprocess
import re
import time
import argparse
import logging
import contextlib
from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np
import pandas as pd
import xarray as xr
xr.set_options(keep_attrs=True)

import rioxarray
from affine import Affine
from osgeo import gdal
from scipy import ndimage
from scipy.ndimage import generic_filter
from scipy import stats
import scipy.signal as sps

try:
<<<<<<< HEAD
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
=======
    from sklearn.linear_model import HuberRegressor
except:
    print('WARNING - no sklearn. Thats ok as long as you do not use hgtcorr correction')

import time
import matplotlib.pyplot as plt
import glob



def _find_snaphu():
    """Locates the snaphu executable.

    Looks first in PATH, then for the binary bundled with the 'snaphu' python
    package (https://github.com/isce-framework/snaphu-py), which is installed
    automatically as a dependency of licsar_extra.
    """
    exe = shutil.which('snaphu')
    if exe is not None:
        return exe
    try:
        import snaphu as snaphu_pkg
        exe = os.path.join(os.path.dirname(os.path.abspath(snaphu_pkg.__file__)), 'snaphu')
        if os.path.isfile(exe) and os.access(exe, os.X_OK):
            return exe
    except ImportError:
        pass
    return None

SNAPHU_EXE = _find_snaphu()
if SNAPHU_EXE is None:
    print('snaphu not detected. please install it, e.g. with:')
    print('  pip install snaphu')
    print('or from source: https://web.stanford.edu/group/radar/softwareandlinks/sw/snaphu')
    print('the unwrapping functions of lics_unwrap will not work without snaphu')
else:
    print('snaphu detected at: ' + SNAPHU_EXE)
    # make sure the 'snaphu' command is available in PATH for all subprocess calls
    snaphudir = os.path.dirname(SNAPHU_EXE)
    which_exe = shutil.which('snaphu')
    if which_exe is None or os.path.dirname(which_exe) != snaphudir:
        os.environ['PATH'] = snaphudir + os.pathsep + os.environ.get('PATH', '')


# avoid cv2 in ipynb
def in_ipynb():
    try:
        cfg = get_ipython().config 
        return True
    except NameError:
        return False

'''
if not in_ipynb():
    # some extra imports, used by additional functions
    try:
        import cv2
    except:
        print('cv2 not loaded - cascade will not work')
else:
'''
if in_ipynb():
    #print('at JASMIN notebook service, cv2 does not load - cascade will not work')
    print('setting pyproj data directory')
    import pyproj
    pyproj.datadir.set_data_dir('/gws/smf/j04/nceo_geohazards/software/mambalics/share/proj')

>>>>>>> origin/main

# Optional dependencies -------------------------------------------------------
try:
    import dask.array as da
    USE_DASK = da is not None
except ImportError:
    da = None
    USE_DASK = False

try:
    import pyinterp.backends.xarray
    import pyinterp.fill
    HAS_PYINTERP = True
except ImportError:
    HAS_PYINTERP = False

try:
    from LiCSAR_lib.LiCSAR_misc import *
except ImportError:
    pass

try:
    import LiCSBAS_io_lib as io
    from LiCSBAS_tools_lib import *
except ImportError:
    pass

# --- Import from the library module -----------------------------------------
from lics_unwrap_lib import (
    # Conversions
    pha2cpx, wrap2phase, magpha2RI_array, RI2cpx,
    # Unit conversions
    mm2rad_s1, mm2rad_azimuth,
    # Interpolation
    interpolate_nans, interpolate_nans_pyinterp, interpolate_nans_pyinterp_phase,
    gaussfill, gaussfill_nopha,
    # Filtering
    filter_nan_gaussian_conserving, filter_cpx_gauss, filter_ifg_ml,
    goldstein_AH, goldstein_AHML, goldstein_filter_xr, extract_with_reflect,
    nyquistmask,
    adf_filter_xr, bilateral_filter_2d,
    # Coherence
    coh_from_phadiff, coh_change,
    # I/O
    load_tif2xr, export_xr2tif, load_tif,
    # Clipping
    cliparea_geo2coords, clip_xr, get_valid_bounds, clip2valid, get_cliparea_xr,
    # Snaphu
    make_snaphu_conf, main_unwrap, unwrap_np, unwrap_xr,
    # GACOS
    make_gacos_correction, make_gacos_ifg,
    # Height correlation
    block_hgtcorr, correct_hgt, remove_height_corr,
    # Detrending
    detrend_ifg_xr, _detrend_2d_ufunc, deramp_unw,
    # BoVL
    filter_bovl_global,
    # Misc
    get_resolution,
)

# Logging --------------------------------------------------------------------
logger = logging.getLogger(__name__)

# Check snaphu availability
if os.system('which snaphu >/dev/null 2>/dev/null') != 0:
    print('WARNING: snaphu not detected. Install from:')
    print('https://web.stanford.edu/group/radar/softwareandlinks/sw/snaphu')


# =============================================================================
# Configuration dataclass
# =============================================================================

@dataclass
class UnwrapConfig:
    """Central configuration for all process* functions.

    Replaces the previous strategy of passing many individual keyword
    arguments.  Instantiate with defaults and override as needed.
    """
    # --- Core unwrapping ---
    ml: int = 10
    fillby: str = 'gauss'          # 'gauss' | 'nearest' | 'none'
    thres: float = 0.3             # coherence / consistence threshold (0-1)
    smooth: bool = False           # extra Gaussian 2-pass
    lowpass: bool = False          # large-window Gaussian low-pass
    goldstein: bool = True         # use Goldstein filter
    specmag: bool = False          # use spectral magnitude for coherence
    defomax: float = 0.6           # snaphu DEFOMAX_CYCLE
    hgtcorr: bool = False          # height-phase correlation correction
    gacoscorr: bool = True         # apply GACOS correction
    pre_detrend: bool = True       # detrend wrapped phase before unwrapping
    use_gamma: bool = False        # use GAMMA ADF2 if available

    # --- Masking ---
    spatialmask_km: float = 2.0    # min cluster size (km) to keep
    keep_coh_px: float = 0.25      # unmask pixels with coh > this
    extweights: Optional[np.ndarray] = None
    extweights_mask_threshold: float = 0.25

    # --- Pre-correction ---
    prevest: Optional[xr.DataArray] = None   # coarse estimate for snaphu EST
    prev_ramp: Optional[xr.DataArray] = None  # ramp to remove before unwrapping
    rampit: bool = False           # strong-filter for cascade ramp

    # --- Output ---
    outtif: Optional[str] = None
    cliparea_geo: Optional[str] = None  # 'lon1/lon2/lat1/lat2'
    subtract_gacos: bool = False
    add_resid: bool = True         # add back residuals after filtering
    coh2var: bool = False

    # --- Processing flags ---
    dolocal: bool = False          # use local GEOC dir
    do_landmask: bool = True
    prefer_unfiltered: bool = True
    nproc: int = 1                 # parallel workers (pathos)
    snaphu_init: str = 'MCF'      # snaphu initialisation method

    # --- Cascade ---
    downtoml: int = 1
    only10: bool = True
    finalgoldstein: bool = True
    finalfillby: str = 'gauss'

    # --- Debug ---
    keep_coh_debug: bool = True
    debug: bool = False


# =============================================================================
# Small helpers (not generic enough for the lib)
# =============================================================================

def in_ipynb():
    """Return True if running inside a Jupyter notebook."""
    try:
        _ = get_ipython().config  # noqa: F821
        return True
    except NameError:
        return False


@contextlib.contextmanager
def nostdout():
    """Context manager to suppress stdout."""
    with open(os.devnull, 'w') as devnull:
        old_stdout = os.dup(1)
        os.dup2(devnull.fileno(), 1)
        try:
            yield
        finally:
            os.dup2(old_stdout, 1)


def runcmd(cmd, printcmd=True):
    """Run a shell command via os.system.

    Args:
        cmd: command string.
        printcmd: if True, print and show output.
    """
    if printcmd:
        print(cmd)
        rc = os.system(cmd)
    else:
        rc = os.system(cmd + ' >/dev/null 2>/dev/null')
    if rc != 0:
        print('WARNING - command did not exit as OK')


def get_fft_std(inarr):
    """Improvised FFT-based std measure (not well-tested)."""
    a = inarr.copy()
    a[np.isnan(a)] = 0
    f = np.fft.fft2(a)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-10)
    return magnitude_spectrum.mean()


def remove_islands(npa, pixelsno=50):
    """Remove isolated clusters of pixels smaller than pixelsno.

    Args:
        npa: ndarray with NaNs (NaN = not valid).
        pixelsno: minimum cluster size in pixels.

    Returns:
        ndarray with small clusters set to NaN.
    """
    print(f'removing clusters of size below {pixelsno} pixels.')
    mask = ~np.isnan(npa)
    islands, ncomp = ndimage.label(mask)
    for i in range(1, ncomp + 1):
        if len(mask[islands == i]) < pixelsno:
            npa[islands == i] = np.nan
    return npa


def unit_circle(r):
    """Create a binary disk of radius r (diameter 2r+1)."""
    A = np.arange(-r, r + 1) ** 2
    dists = np.sqrt(A[:, None] + A)
    return (dists < r).astype(int)


def get_disk_ones(block):
    """Create a disk-shaped mask matching the shape of block."""
    mask = np.zeros(block.shape)
    circle = unit_circle(int(mask.shape[0] / 2 + 0.5) - 1)
    i = int((mask.shape[0] - circle.shape[0]) / 2 + 0.5)
    j = int((mask.shape[1] - circle.shape[1]) / 2 + 0.5)
    mask[i:i + circle.shape[0], j:j + circle.shape[1]] = circle
    mask[mask == 0] = np.nan
    return mask


def filterhistmed(block, amin, amax, bins=20, medbin=True, circleblock=False):
    """Support function for generic_filter — histogram median."""
    if np.isnan(block).all():
        return np.nan
    if circleblock:
        try:
            block = get_disk_ones(block) * block
        except Exception:
            pass
    histc, histe = np.histogram(block, range=(amin, amax), bins=bins)
    histmax = np.argmax(histc)
    if histmax == 0:
        histmax = 1
    elif histmax == bins - 1:
        histmax = bins - 2
    minval = histe[histmax - 1]
    maxval = histe[histmax + 2]
    if medbin:
        bb = block[block > minval]
        bb = bb[bb < maxval]
        return np.nanmedian(bb)
    else:
        try:
            blockxr = xr.DataArray(block)
            blockxr.values = interpolate_nans(
                blockxr.where(blockxr > minval).where(blockxr < maxval).values,
                method='linear')
            blockxr.values = interpolate_nans(blockxr.values, method='nearest')
            return float(blockxr.values[int(block.shape[0] / 2), int(block.shape[1] / 2)])
        except Exception:
            return np.nan


def filter_histmed_ndarray(ndarr, winsize=32, bins=20, medbin=True):
    """Histogram-median filter over a 2-D array.

    Args:
        ndarr: 2-D ndarray or xr.DataArray.
        winsize: window size.
        bins: number of histogram bins.
        medbin: if True, return median of the dominant bin.
    """
    amin = np.nanmin(ndarr)
    amax = np.nanmax(ndarr)
    footprint = unit_circle(int(winsize / 2))
    return generic_filter(ndarr, filterhistmed, footprint=footprint,
                          mode='constant', cval=np.nan,
                          extra_keywords={'amin': amin, 'amax': amax,
                                          'bins': bins, 'medbin': medbin})


# =============================================================================
# Data loading (LiCSAR-specific)
# =============================================================================

def load_ifg(frame, pair, unw=True, dolocal=False, mag=True,
             cliparea_geo=None, prefer_unfiltered=True, do_landmask=True,
             stdout=True):
    """Load an interferogram from the LiCSAR database or local GEOC directory.

    Args:
        frame: LiCSAR frame ID.
        pair: pair identifier.
        unw: also load existing unwrapped result.
        dolocal: use local GEOC directory.
        mag: load epoch MLIs for magnitude.
        cliparea_geo: optional clip string.
        prefer_unfiltered: prefer unfiltered phase.
        do_landmask: apply landmask if available.
        stdout: print status messages.

    Returns:
        xr.Dataset or False.
    """
    if dolocal:
        geoframedir = 'GEOC'
        if not os.path.exists(geoframedir):
            geoframedir = '../GEOC'
            if not os.path.exists(geoframedir):
                print('ERROR: the GEOC directory does not exist, cancelling')
                return False
        geoifgdir = os.path.join(geoframedir, pair)
        geoepochsdir = geoframedir + '.MLI'
        try:
            hgtfile = glob.glob(geoframedir + '/*.geo.hgt.tif')[0]
        except IndexError:
            hgtfile = 'noex'
        try:
            Ufile = glob.glob(geoframedir + '/*.geo.U.tif')[0]
        except IndexError:
            Ufile = 'noex'
        landmask_file = os.path.join(geoframedir, frame + '.geo.landmask.tif')
        if not os.path.exists(landmask_file):
            try:
                landmask_file = glob.glob(geoframedir + '/*.geo.landmask.tif')[0]
            except IndexError:
                landmask_file = 'dummy'
    else:
        pubdir = os.environ['LiCSAR_public']
        geoframedir = os.path.join(pubdir, str(int(frame[:3])), frame)
        geoifgdir = os.path.join(geoframedir, 'interferograms', pair)
        geoepochsdir = os.path.join(geoframedir, 'epochs')
        hgtfile = os.path.join(geoframedir, 'metadata', frame + '.geo.hgt.tif')
        Ufile = os.path.join(geoframedir, 'metadata', frame + '.geo.U.tif')
        landmask_file = os.path.join(geoframedir, 'metadata', frame + '.geo.landmask.tif')

    if prefer_unfiltered:
        ext = 'diff_unfiltered_pha'
        ifg_pha_file = os.path.join(geoifgdir, pair + '.geo.' + ext + '.tif')
        if not os.path.exists(ifg_pha_file):
            print('WARNING: no unfiltered ifg exists - loading filtered diff_pha')
            ext = 'diff_pha'
            ifg_pha_file = os.path.join(geoifgdir, pair + '.geo.' + ext + '.tif')
        elif stdout:
            print('loading the unfiltered ifg')
    else:
        ext = 'diff_pha'
        ifg_pha_file = os.path.join(geoifgdir, pair + '.geo.' + ext + '.tif')

    coh_file = os.path.join(geoifgdir, pair + '.geo.cc.tif')

    inpha = load_tif2xr(ifg_pha_file, fixnanzero=True)
    incoh = load_tif2xr(coh_file)
    if incoh.max() > 2:
        incoh.values = incoh.values / 255
    if inpha.max() > 4:
        inpha = inpha.where(inpha != 0)
        inpha.values = (inpha.values - 1) / 254 * 2 * np.pi - np.pi

    inmask = incoh.copy(deep=True)
    inmask.values = np.byte(incoh > 0)
    if do_landmask and os.path.exists(landmask_file):
        landmask = load_tif2xr(landmask_file)
        inmask.values = landmask.values * inmask.values

    ifg = xr.Dataset()
    ifg['pha'] = inpha
    ifg['coh'] = ifg['pha']
    ifg['coh'].values = incoh.values
    ifg['mask'] = ifg['pha']
    ifg['mask'].values = inmask.values

    if unw:
        unw_file = os.path.join(geoifgdir, pair + '.geo.unw.tif')
        if os.path.exists(unw_file):
            inunw = load_tif2xr(unw_file)
            ifg['unw'] = ifg['pha']
            ifg['unw'].values = inunw.values

    if mag:
        inmag = False
        for epoch in pair.split('_'):
            epochmli = os.path.join(geoepochsdir, epoch, epoch + '.geo.mli.tif')
            if os.path.exists(epochmli):
                if type(inmag) == type(False):
                    inmag = load_tif2xr(epochmli)
                else:
                    inmag = (load_tif2xr(epochmli) + inmag) / 2
        if type(inmag) != type(False):
            ifg['mag'] = ifg['pha']
            ifg['mag'].values = inmag.values

    ifg['mask_extent'] = ~np.isnan(ifg['pha']) * 1

    if os.path.exists(hgtfile):
        try:
            inhgt = load_tif2xr(hgtfile)
            ifg['hgt'] = ifg['pha']
            ifg['hgt'].values = inhgt.values
            if os.path.exists(Ufile):
                inU = load_tif2xr(Ufile)
                ifg['U'] = ifg['pha']
                ifg['U'].values = inU.values
        except Exception:
            if stdout:
                print('ERROR in importing heights!')

    if cliparea_geo:
        ifg = clip_xr(ifg, cliparea_geo)
    return ifg


def load_from_tifs(phatif, cohtif, magtif=None, landmask_tif=None,
                   cliparea_geo=None, checkfiltcoh=True, inputs_are_xrs=False):
    """Load phase + coherence from geotiffs (or xr.DataArrays) into a Dataset.

    Args:
        phatif: path or xr.DataArray of phase.
        cohtif: path or xr.DataArray of coherence.
        magtif: optional path to magnitude.
        landmask_tif: optional path to landmask.
        cliparea_geo: optional clip string.
        checkfiltcoh: also check for filtered coherence.
        inputs_are_xrs: if True, inputs are already xr.DataArrays.

    Returns:
        xr.Dataset.
    """
    if inputs_are_xrs:
        inpha = phatif
        incoh = cohtif
    else:
        inpha = load_tif2xr(phatif, fixnanzero=True)
        incoh = load_tif2xr(cohtif)
    if incoh.max() > 2:
        incoh.values = incoh.values / 255
    if inpha.max() > 4:
        inpha = inpha.where(inpha != 0)
        inpha.values = (inpha.values - 1) / 254 * 2 * np.pi - np.pi

    inmask = incoh.copy(deep=True)
    inmask.values = np.byte(incoh > 0)
    if landmask_tif and os.path.exists(landmask_tif):
        landmask = load_tif2xr(landmask_tif)
        inmask.values = landmask.values * inmask.values

    if checkfiltcoh and not inputs_are_xrs:
        filtcoh = cohtif.replace('geo.cc.tif', 'geo.filt.cc.tif')
        if os.path.exists(filtcoh) and filtcoh.endswith('filt.cc.tif'):
            fcoh = load_tif2xr(filtcoh)
            if fcoh.max() > 2:
                fcoh.values = fcoh.values / 255
            fcmask = (fcoh > 0.45) * 1
            inmask.values = fcmask.values * inmask.values

    ifg = xr.Dataset()
    ifg['pha'] = inpha
    ifg['coh'] = ifg['pha']
    ifg['coh'].values = incoh.values
    if magtif:
        inmag = load_tif2xr(magtif)
        ifg['mag'] = ifg['pha']
        ifg['mag'].values = inmag.values
    ifg['mask'] = ifg['pha']
    ifg['mask'].values = inmask.values
    ifg['mask_extent'] = ~np.isnan(ifg['pha']) * 1
    if cliparea_geo:
        ifg = clip_xr(ifg, cliparea_geo)
    ifg['cpx'] = ifg.coh.copy()
    if magtif:
        ifg['cpx'].values = magpha2RI_array(ifg.mag.values, ifg.pha.values)
    else:
        ifg['cpx'].values = magpha2RI_array(ifg.coh.values, ifg.pha.values)
    return ifg


def load_from_nparrays(inpha, incoh, maskthres=0.05):
    """Load from numpy arrays (no GeoTIFF)."""
    if incoh.max() > 2:
        incoh = incoh / 255
    if inpha.max() > 4:
        inpha = np.pi * ((inpha - 1) / 127 - 1)
    inmask = np.byte(incoh > maskthres)
    ifg = xr.Dataset()
    ifg['pha'] = xr.DataArray(inpha.astype(np.float32), dims=["y", "x"])
    ifg['pha'] = ifg['pha'].fillna(0)
    ifg['coh'] = ifg['pha']
    ifg['coh'].values = incoh.astype(np.float32)
    ifg['mask'] = ifg['pha']
    ifg['mask'].values = inmask
    ifg['cpx'] = ifg.coh.copy()
    ifg['cpx'].values = magpha2RI_array(ifg.coh.values, ifg.pha.values)
    ifg['mask_extent'] = ~np.isnan(ifg['pha']) * 1
    ifg['mask'] = ifg['mask'] * ifg['mask_extent']
    return ifg


def load_from_xrs(phaxr, cohxr, cliparea_geo=None):
    """Load phase + coherence xr.DataArrays into a Dataset."""
    return load_from_tifs(phaxr, cohxr, inputs_are_xrs=True, cliparea_geo=cliparea_geo)


# =============================================================================
# Multilooking
# =============================================================================

def multilook_xrda(xrda_cpx, ml=10, coords=('lon', 'lat')):
    """Simple multilooking of a complex DataArray."""
    bagcpx = xrda_cpx.where(xrda_cpx != 0).coarsen({coords[0]: ml, coords[1]: ml}, boundary='trim')
    return bagcpx.sum() / bagcpx.count()


def multilook_normalised(ifg, ml=10, tmpdir=os.getcwd(), hgtcorr=True,
                         pre_detrend=True, prev_ramp=None, thres_pxcount=None,
                         keep_coh_debug=True, cfg: UnwrapConfig = None):
    """Multilooking + pre-corrections (GACOS, detrend, height, prev_ramp).

    Args:
        ifg: xr.Dataset with 'cpx', 'pha', 'coh', 'mask', 'mask_extent'.
        ml: multilooking factor.
        tmpdir: temp directory path.
        hgtcorr: apply height correlation correction.
        pre_detrend: detrend before unwrapping.
        prev_ramp: previous ramp to remove.
        thres_pxcount: min valid pixels per ML window.
        keep_coh_debug: keep original coherence.
        cfg: optional UnwrapConfig for additional parameters.

    Returns:
        xr.Dataset (multilooked, corrected).
    """
    if ml > 1:
        bagcpx = ifg[['cpx']].where(ifg.mask > 0).coarsen({'lat': ml, 'lon': ml}, boundary='trim')
        ifg_ml = bagcpx.sum() / bagcpx.count()
        bagamp = np.abs(ifg['cpx'].where(ifg.mask > 0)).coarsen({'lat': ml, 'lon': ml}, boundary='trim')
        cohlike = np.abs(bagcpx.sum()) / bagamp.sum()
        bagcoh = ifg[['coh']].where(ifg.mask > 0).coarsen({'lat': ml, 'lon': ml}, boundary='trim')
        coh_ml = bagcoh.mean()
        ifg_ml['coh'] = ifg_ml.cpx
        if ml > 9:
            ifg_ml['coh'].values = cohlike.cpx.values
        else:
            ifg_ml['coh'].values = coh_ml.coh.values
            ifg_ml['cohlike'] = ifg_ml.coh
            ifg_ml['cohlike'].values = cohlike.cpx.values
        ifg_ml['pxcount'] = ifg_ml.cpx
        ifg_ml['pxcount'].values = bagcpx.count().cpx.values.astype(np.uint16)
    else:
        ifg_ml = ifg[['cpx']].where(ifg.mask > 0)
        ifg_ml['coh'] = ifg_ml.cpx
        ifg_ml['coh'].values = ifg.coh.values

    if ml > 1:
        ifg_ml['mask'] = ifg.mask.coarsen({'lat': ml, 'lon': ml}, boundary='trim').max().astype(np.int8)
        ifg_ml['mask_extent'] = ifg.mask_extent.coarsen({'lat': ml, 'lon': ml}, boundary='trim').max().astype(np.int8)
        for var in ['gacos', 'U', 'mag', 'hgt']:
            if var in ifg.variables:
                ifg_ml[var] = ifg[var].coarsen({'lat': ml, 'lon': ml}, boundary='trim').mean()
    else:
        ifg_ml['mask'] = ifg.mask
        ifg_ml['mask_extent'] = ifg.mask_extent
        for var in ['gacos', 'U', 'hgt']:
            if var in ifg.variables:
                ifg_ml[var] = ifg[var]

    ifg_ml['origpha_noremovals'] = ifg_ml.cpx
    ifg_ml['origpha_noremovals'].values = np.angle(ifg_ml.cpx)
    ifg_ml['toremove'] = ifg_ml.cpx
    ifg_ml['toremove'].values = 0 * np.angle(ifg_ml.cpx)

    if not keep_coh_debug:
        ifg_ml['orig_coh'] = ifg_ml.coh.copy(deep=True)
        ifg_ml.coh.values = np.abs(ifg_ml['cpx'])

    # Remove previous ramp
    if prev_ramp is not None:
        prev_ramp = prev_ramp.interp_like(ifg_ml, method='linear')
        if np.max(np.isnan(prev_ramp)):
            prev_ramp.values = interpolate_nans(prev_ramp.values, method='linear')
        if np.max(np.isnan(prev_ramp)):
            prev_ramp.values = interpolate_nans(prev_ramp.values, method='nearest')
        resized = prev_ramp.values
        if 'gacos' in ifg_ml.variables:
            resized = resized - ifg_ml['gacos'].values
        ifg_ml['toremove'] = ifg_ml['toremove'] + resized
        mag = np.ones(resized.shape)
        correction = wrap2phase(resized)
        cpx_corr = magpha2RI_array(mag, correction)
        ifg_ml['cpx'].values = ifg_ml['cpx'].values * np.conjugate(cpx_corr)
        if pre_detrend:
            print('no need to detrend if prev_ramp is here, cancelling')
            pre_detrend = False

    ifg_ml['pha'] = ifg_ml.cpx
    ifg_ml['pha'].values = np.angle(ifg_ml.cpx)

    # Remove GACOS
    if 'gacos' in ifg_ml.variables:
        origphanp = ifg_ml.pha.where(ifg_ml.mask > 0).values
        ifg_ml['pha'].values = wrap2phase(ifg_ml['pha'] - ifg_ml['gacos'])
        if ml > 9:
            cohchange = coh_change(origphanp, ifg_ml.pha.where(ifg_ml.mask > 0).values)
            cohchangeval = np.nanmean(cohchange)
            if cohchangeval < 0:
                print(f'GACOS decreases avg coh by {cohchangeval}. Skipping GACOS')
                ifg_ml['pha'].values = wrap2phase(ifg_ml['pha'] + ifg_ml['gacos'])
                hgtcorr = True
            else:
                ifg_ml['toremove'] = ifg_ml['toremove'] + ifg_ml['gacos']
        else:
            ifg_ml['toremove'] = ifg_ml['toremove'] + ifg_ml['gacos']
        ifg_ml['pha'] = ifg_ml['pha'].where(ifg_ml.mask > 0)
        ifg_ml['gacos'] = ifg_ml['gacos'].where(ifg_ml.mask > 0)
        cpxa = magpha2RI_array(ifg_ml.coh.values, ifg_ml.pha.values)
        ifg_ml['cpx'].values = cpxa

    # Pre-detrend
    if pre_detrend:
        ifg_ml['cpx'], correction = detrend_ifg_xr(ifg_ml['cpx'], isphase=False, return_correction=True)
        ifg_ml['pha'].values = np.angle(ifg_ml.cpx)
        ifg_ml['toremove'] = ifg_ml['toremove'] + correction

    ifg_ml['pha'] = ifg_ml['pha'].where(ifg_ml.mask > 0)
    ifg_ml['coh'] = ifg_ml['coh'].where(ifg_ml.mask > 0)

    if 'hgt' in ifg.variables:
        ifg_ml['hgt'] = ifg_ml['hgt'].where(ifg_ml.mask > 0)
    else:
        hgtcorr = False

    # Height correlation
    if hgtcorr:
        print('calculating correlation with DEM')
        try:
            toremove_hgt = remove_height_corr(ifg_ml, tmpdir=tmpdir, dounw=True, nonlinear=False)
            if toremove_hgt.min() == 0:
                print('hgt correlation was skipped')
            else:
                pha_no_hgt = wrap2phase(ifg_ml['pha'] - toremove_hgt)
                origphanp = ifg_ml.pha.where(ifg_ml.mask > 0).values
                cohchange = coh_change(origphanp, pha_no_hgt)
                cohchangeval = np.nanmean(cohchange)
                if cohchangeval < 0:
                    print(f'hgt corr would decrease avg coh by {cohchangeval}. Skipping.')
                else:
                    ifg_ml['toremove'] = ifg_ml['toremove'] + toremove_hgt
                    ifg_ml['pha'].values = pha_no_hgt
                    ifg_ml['pha'] = ifg_ml['pha'].where(ifg_ml.mask > 0)
                    cpxa = magpha2RI_array(ifg_ml.coh.values, ifg_ml.pha.values)
                    ifg_ml['cpx'].values = cpxa
        except Exception:
            print('error in hgt corr. continuing without it')

    ifg_ml['toremove'] = ifg_ml['toremove'].where(ifg_ml.mask > 0)

    # Pixel count threshold
    if 'pxcount' in ifg_ml.data_vars:
        if not thres_pxcount:
            thres_pxcount = int(round((ml ** 2) * 4 / 5))
        ifg_ml['mask'] = ifg_ml.mask * (ifg_ml.pxcount >= thres_pxcount)
        ifg_ml['pha'] = ifg_ml['pha'].where(ifg_ml.mask > 0)
        ifg_ml['cpx'] = ifg_ml['cpx'].where(ifg_ml.mask > 0)
        ifg_ml['coh'] = ifg_ml['coh'].where(ifg_ml.mask > 0)

    if not keep_coh_debug:
        ifg_ml['coh'] = ifg_ml['orig_coh']
        ifg_ml['coh'] = ifg_ml['coh'].where(ifg_ml.mask > 0)

    return ifg_ml


# =============================================================================
# Core unwrapping
# =============================================================================

def process_ifg_core(ifg, tmpdir=os.getcwd(), cfg: UnwrapConfig = None):
    """Core interferogram unwrapping procedure.

    Args:
        ifg: xr.Dataset (loaded interferogram).
        tmpdir: temp directory for intermediates.
        cfg: UnwrapConfig with all processing parameters.

    Returns:
        xr.Dataset with 'unw', 'conncomp', and auxiliary layers.
    """
    if cfg is None:
        cfg = UnwrapConfig()

    ml = cfg.ml
    fillby = cfg.fillby
    thres = cfg.thres
    smooth = cfg.smooth
    lowpass = cfg.lowpass
    goldstein = cfg.goldstein
    specmag = cfg.specmag
    defomax = cfg.defomax
    hgtcorr = cfg.hgtcorr
    gacoscorr = cfg.gacoscorr
    pre_detrend = cfg.pre_detrend
    cliparea_geo = cfg.cliparea_geo
    outtif = cfg.outtif
    prevest = cfg.prevest
    prev_ramp = cfg.prev_ramp
    coh2var = cfg.coh2var
    add_resid = cfg.add_resid
    rampit = cfg.rampit
    subtract_gacos = cfg.subtract_gacos
    extweights = cfg.extweights
    extweights_mask_threshold = cfg.extweights_mask_threshold
    keep_coh_debug = cfg.keep_coh_debug
    keep_coh_px = cfg.keep_coh_px
    spatialmask_km = cfg.spatialmask_km
    snaphu_init = cfg.snaphu_init
    use_gamma = cfg.use_gamma

    use_pyinterp = HAS_PYINTERP and ml >= 5
    if use_gamma and goldstein:
        if os.system('which adf2 >/dev/null 2>/dev/null') != 0:
            print('Warning: GAMMA SW not found, not using ADF')
            use_gamma = False
        else:
            if thres == 0.35:
                thres = 0.5

    if extweights is None:
        extweights_mask_threshold = None

    tmpunwdir = os.path.join(tmpdir, 'temp_unw')
    if not os.path.exists(tmpdir):
        os.mkdir(tmpdir)

    cohthres = 0.15 if ml == 1 else 0.05
    ifg['mask'] = ifg['mask'] * ifg['mask'].where(ifg['coh'] < cohthres).fillna(1)

    if hgtcorr and 'hgt' not in ifg:
        print('ERROR: no heights for hgtcorr')
        hgtcorr = False

    # Build cpx with proper weighting
    ifg['cpx'] = ifg.coh.copy()
    if coh2var:
        coh = ifg['coh']
        if extweights is not None:
            coh.values = extweights
        extweights = (2 * coh.values ** 2) / (1 - coh.values ** 2)
    if extweights is not None:
        ifg['cpx'].values = magpha2RI_array(extweights, ifg.pha.values)
        if extweights_mask_threshold is not None:
            ifg['mask'] = ifg['mask'] * ifg['mask'].where(extweights > extweights_mask_threshold).fillna(0)
    else:
        if 'mag' in ifg:
            ifg['cpx'].values = magpha2RI_array(ifg.mag.values, ifg.pha.values)
        else:
            ifg['cpx'].values = magpha2RI_array(ifg.coh.values, ifg.pha.values)

    if 'lat' not in ifg.coords:
        ifg = ifg.rename_dims({'x': 'lon', 'y': 'lat'})

    if cliparea_geo:
        ifg = clip_xr(ifg, cliparea_geo, pxborder=ml)
        if prev_ramp is not None:
            prev_ramp = clip_xr(prev_ramp, cliparea_geo, pxborder=ml)

    if prevest is not None:
        if goldstein:
            if prev_ramp is None:
                prev_ramp = prevest
                prevest = None

    thres_pxcount = ml if extweights_mask_threshold else None
    ifg_ml = multilook_normalised(ifg, ml, tmpdir=tmpdir, hgtcorr=hgtcorr,
                                  thres_pxcount=thres_pxcount, pre_detrend=pre_detrend,
                                  prev_ramp=prev_ramp, keep_coh_debug=keep_coh_debug)

    width = len(ifg_ml.lon)
    length = len(ifg_ml.lat)

    if lowpass:
        ifg_ml = lowpass_gauss(ifg_ml, thres=0.35, use_gold=False, procdir=tmpdir)

    ifg_ml['origpha'] = ifg_ml.pha.copy(deep=True)

    if goldstein:
        # --- Goldstein / ADF filtering path ---
        if use_gamma:
            try:
                tmpadfdir = os.path.join(tmpdir, 'temp_adf')
                os.makedirs(tmpadfdir, exist_ok=True)
                ifg_ml['filtpha'], sp = adf_filter_xr(ifg_ml.pha, ifg_ml.coh, tempadfdir=tmpadfdir, blocklen=32)
                shutil.rmtree(tmpadfdir, ignore_errors=True)
            except Exception:
                print('ADF failed, falling back to Goldstein')
                use_gamma = False
        if not use_gamma:
            print('filtering by Goldstein')
            ifg_ml['filtpha'], sp = goldstein_filter_xr(ifg_ml.pha, blocklen=16, alpha=0.8, nproc=1, returncoh=False)

        ifg_ml['gold_coh'] = ifg_ml['coh'].copy()
        sp = sp.values
        sp[sp > 1] = 1
        sp[sp < 0] = 0
        ifg_ml['gold_coh'].values = sp
        ifg_ml['gold_coh'] = ifg_ml['gold_coh'] * ifg_ml['mask']

        if specmag:
            sp = ifg_ml['gold_coh'].values
        else:
            sp = ifg_ml['coh'].values
        spmask = sp > thres

        if spatialmask_km > 0:
            npa = spmask * 1.0
            npa[npa == 0] = np.nan
            mlres = get_resolution(ifg_ml, in_m=True)
            pixels = int(round(spatialmask_km * 1000 / mlres))
            pixelsno = min(pixels ** 2, 256)
            spmask = remove_islands(npa, pixelsno)

        ifg_ml['mask_filt'] = ifg_ml['mask_extent']
        ifg_ml['mask_filt'].values = spmask.astype(np.int8)
        ifg_ml['mask_full'] = ifg_ml['mask_filt'] * ifg_ml['mask_extent'] * ifg_ml['mask']

        # Gap-fill
        print('gapfilling')
        tofillpha = ifg_ml.filtpha.where(ifg_ml.mask_full.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
        if fillby == 'gauss':
            if use_pyinterp:
                pha2unw = interpolate_nans_pyinterp_phase(tofillpha)
            else:
                pha2unw = gaussfill(tofillpha, postfilter=False)
            cpx = pha2cpx(pha2unw.values)
        elif fillby == 'nearest':
            pha2unw = interpolate_nans(tofillpha.values, method='nearest')
            cpx = pha2cpx(pha2unw)
        else:
            cpx = pha2cpx(tofillpha.fillna(0).values)

        coh = sp if specmag else ifg_ml['coh'].values
        coh[np.isnan(coh)] = 0

        print('unwrapping filtered phase')
        unw, conncomp = unwrap_np(cpx, coh, defomax=defomax, tmpdir=tmpunwdir, conncomp=True, deltemp=True)
        ifg_ml['unw'] = ifg_ml['pha']
        ifg_ml['unw'].values = unw
        ifg_ml['conncomp'] = ifg_ml['pha']
        ifg_ml['conncomp'].values = conncomp

        if (not rampit) and add_resid:
            print('unwrapping residuals')
            cpx_r = pha2cpx(wrap2phase((ifg_ml['origpha'] - ifg_ml['filtpha']).fillna(0).values))
            coh_r = ifg_ml.coh.fillna(0.001).values
            unw_r = unwrap_np(cpx_r, coh_r, defomax=1.2, tmpdir=tmpunwdir, deltemp=True)
            unw_r = unw_r * ifg_ml.mask_full.values
            unw_r[unw_r == 0] = np.nan
            ifg_ml.unw.values = ifg_ml.unw.values + unw_r

        ifg_ml['unw'] = ifg_ml['unw'] * ifg_ml['mask_full']
        ifg_ml['pha'] = ifg_ml['origpha']

    else:
        # --- Gaussian / coherence-based masking path ---
        if smooth:
            if ml > 2 and not extweights_mask_threshold:
                calc_coh_from_delta = True
            else:
                calc_coh_from_delta = False
            calc_coh_from_delta = False
            radius = 5 * get_resolution(ifg_ml)
            ifg_ml = filter_ifg_ml(ifg_ml, calc_coh_from_delta=calc_coh_from_delta, radius=radius)
            ifg_ml['consistence'] = ifg_ml['gauss_coh'].copy()
        else:
            ifg_ml['consistence'] = ifg_ml['coh']

        mask_gauss = (ifg_ml.coh > thres) * 1
        if keep_coh_px:
            mask_gauss.values[mask_gauss.values == 0] = 1 * (ifg_ml.coh > keep_coh_px).values[mask_gauss.values == 0]
        ifg_ml['mask_coh'] = mask_gauss.fillna(0)
        ifg_ml['mask_full'] = ifg_ml['mask_coh']

        if extweights is None and spatialmask_km > 0:
            mlres = get_resolution(ifg_ml, in_m=True)
            pixels = int(round(spatialmask_km * 1000 / mlres))
            pixelsno = min(pixels ** 2, 64)
            npa = ifg_ml['mask_coh'].where(ifg_ml['mask_coh'] == 1).where(ifg_ml['mask'] == 1).values
            ifg_ml['mask_full'].values = remove_islands(npa, pixelsno)

        ifg_ml['mask_full'] = ifg_ml['mask_full'].fillna(0).astype(np.int8)

        # Gap-fill
        print('interpolating coh-based masked areas')
        if fillby == 'gauss':
            if smooth and not lowpass:
                ifg_ml['pha'] = ifg_ml.gauss_pha
            tofillpha = ifg_ml.pha.where(ifg_ml.mask_full.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
            if use_pyinterp:
                pha2unw = interpolate_nans_pyinterp_phase(tofillpha)
            else:
                pha2unw = gaussfill(tofillpha, postfilter=False)
            ifg_ml['pha'] = pha2unw
        elif fillby == 'none':
            pass
        else:
            if smooth and not lowpass:
                ifg_ml['pha'] = ifg_ml.gauss_pha
            tofillpha = ifg_ml.pha.where(ifg_ml.mask_full.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
            ifg_ml['pha'].values = interpolate_nans(tofillpha.values, method='nearest')

        if smooth and fillby == 'gauss':
            radius = 5 * get_resolution(ifg_ml)
            ifg_ml = filter_ifg_ml(ifg_ml, radius=radius)
            ifg_ml['pha'] = ifg_ml['gauss_pha']

        # --- Unwrap with snaphu ---
        ifg_ml['gauss_cpx'] = pha2cpx(ifg_ml['pha'])
        print('unwrapping by snaphu')
        binmask = os.path.join(tmpdir, 'gaussmask.bin')
        bincoh = os.path.join(tmpdir, 'coh.bin')
        binCPX = os.path.join(tmpdir, 'cpxgaussifg.bin')
        outunwbin = os.path.join(tmpdir, 'gaussunwrapped.bin')

        ifg_ml.mask.fillna(0).values.astype(np.byte).tofile(binmask)
        ifg_ml.coh.fillna(0.001).values.astype(np.float32).tofile(bincoh)
        r = np.real(ifg_ml.gauss_cpx).astype(np.float32).fillna(0).values
        i = np.imag(ifg_ml.gauss_cpx).astype(np.float32).fillna(0).values
        RI2cpx(r, i, binCPX)

        if prevest is not None:
            bin_est = os.path.join(tmpdir, 'prevest.rescaled.bin')
            bin_pre_remove = os.path.join(tmpdir, 'prevest.rescaled.remove.bin')
            prevest = prevest.interp_like(ifg_ml, method='linear')
            if np.max(np.isnan(prevest)):
                prevest.values = interpolate_nans(prevest.values, method='nearest')
            prevest.astype(np.float32).fillna(0).values.tofile(bin_est)
            ifg_ml['toremove'].astype(np.float32).fillna(0).values.tofile(bin_pre_remove)
            main_unwrap(binCPX, bincoh, binmask, outunwbin, width, bin_est,
                        bin_pre_remove=bin_pre_remove, defomax=defomax, conncomp=True)
        else:
            main_unwrap(binCPX, bincoh, binmask, outunwbin, width, defomax=defomax, conncomp=True, printout=False)

        unw1 = np.fromfile(outunwbin, dtype=np.float32).reshape(ifg_ml.pha.shape)
        ifg_ml['unw'] = ifg_ml['pha']
        ifg_ml['unw'].values = unw1

        ccomfile = outunwbin + '.conncomp'
        if os.path.exists(ccomfile):
            ccom = np.fromfile(ccomfile, dtype=np.uint8).reshape(ifg_ml.pha.shape)
            ifg_ml['conncomp'] = ifg_ml['pha']
            ifg_ml['conncomp'].values = ccom

        ifg_ml['unw'] = ifg_ml['unw'] * ifg_ml['mask_full']

        ifg_ml['origcpx'] = pha2cpx(ifg_ml.origpha.fillna(0).where(ifg_ml.mask == 1))
        if add_resid:
            print('unwrapping residuals')
            ifg_ml['resid_cpx'] = ifg_ml.origcpx * ifg_ml.gauss_cpx.conjugate()
            binCPX_r = os.path.join(tmpdir, 'resid_cpx.cpx.bin')
            outunwbin_r = os.path.join(tmpdir, 'resid_cpx.unw.bin')
            r_r = np.real(ifg_ml['resid_cpx']).astype(np.float32).fillna(0).values
            i_r = np.imag(ifg_ml['resid_cpx']).astype(np.float32).fillna(0).values
            RI2cpx(r_r, i_r, binCPX_r)
            main_unwrap(binCPX_r, bincoh, binmask, outunwbin_r, width, defomax=0.3, printout=False, snaphu_init=snaphu_init)
            unw_r = np.fromfile(outunwbin_r, dtype=np.float32).reshape(ifg_ml.pha.shape)
            ifg_ml['resid_cpx.unw'] = ifg_ml['pha']
            ifg_ml['resid_cpx.unw'].values = unw_r
            nanmed = np.nanmedian(ifg_ml['resid_cpx.unw'].where(ifg_ml.mask_full > 0).values)
            ifg_ml['resid_cpx.unw'].values = ifg_ml['resid_cpx.unw'].values - nanmed
            ifg_ml['resid_cpx.unw'] = ifg_ml['resid_cpx.unw'] * ifg_ml['mask_full']
            ifg_ml['unw'] = ifg_ml['unw'] + ifg_ml['resid_cpx.unw']

    # Add back toremove
    ifg_ml['unw'] = ifg_ml['unw'] + ifg_ml['toremove']
    ifg_ml['unw'] = ifg_ml['unw'].where(ifg_ml.mask_full > 0)

    # Rampit (cascade support)
    if rampit:
        ifg_ml['unw_orig'] = ifg_ml['unw'].copy()
        if HAS_PYINTERP:
            ifg_ml['unw'] = interpolate_nans_pyinterp(ifg_ml['unw'])
            ifg_ml['unw'] = ifg_ml['unw'].fillna(0).where(ifg_ml.mask_extent > 0)
        else:
            from astropy.convolution import interpolate_replace_nans as _irn
            kernel = Gaussian2DKernel(x_stddev=1.5)
            ifg_ml['unw'].values = _irn(ifg_ml['unw'].values, kernel)
            ifg_ml['unw'].values = filter_nan_gaussian_conserving(ifg_ml['unw'].values, sigma=2, trunc=4)
            ifg_ml['unw'] = ifg_ml['unw'].fillna(0).where(ifg_ml.mask_extent > 0)

    # Final clip
    if cliparea_geo:
        ifg_ml = clip_xr(ifg_ml, cliparea_geo, pxborder=0)

    # Final residual correction
    if add_resid:
        if 'origpha_noremovals' in ifg_ml:
            residpha = wrap2phase(wrap2phase(ifg_ml['unw'].fillna(0).values) - ifg_ml.origpha_noremovals)
        else:
            ifg_ml['unwcpx'] = pha2cpx(ifg_ml['unw'].fillna(0))
            ifg_ml['resid_final'] = ifg_ml.unwcpx * ifg_ml.origcpx.conjugate()
            residpha = np.angle(ifg_ml['resid_final'].where(ifg_ml.mask_full > 0))
        ifg_ml['unw'] = ifg_ml['unw'] - residpha
        ifg_ml['unw'] = ifg_ml['unw'].where(ifg_ml.mask_full > 0)

    # Subtract GACOS if requested
    if subtract_gacos:
        if 'gacos' in ifg_ml:
            ifg_ml['unw'] = ifg_ml['unw'] - ifg_ml['gacos']
            ifg_ml['unw'] = ifg_ml['unw'].where(ifg_ml.mask_full > 0)

    # Export
    if outtif:
        toexp = ifg_ml['unw'].copy(deep=True)
        export_xr2tif(toexp, outtif)
        try:
            os.system(f'source {os.environ["LiCSARpath"]}/lib/LiCSAR_bash_lib.sh; create_preview_unwrapped {outtif}')
        except Exception:
            print('unw.png preview not generated')

    for x in ifg_ml:
        ifg_ml[x].attrs['long_name'] = x
    return ifg_ml


# =============================================================================
# Higher-level processing
# =============================================================================

def process_ifg(frame, pair, procdir=os.getcwd(), cfg: UnwrapConfig = None):
    """Process a single interferogram by frame/pair ID.

    Args:
        frame: LiCSAR frame ID.
        pair: pair identifier.
        procdir: processing directory.
        cfg: UnwrapConfig (defaults if None).

    Returns:
        xr.Dataset or False.
    """
    if cfg is None:
        cfg = UnwrapConfig()

    try:
        ifg = load_ifg(frame, pair, unw=False, dolocal=cfg.dolocal,
                       prefer_unfiltered=cfg.prefer_unfiltered, do_landmask=cfg.do_landmask)
    except Exception:
        print('error in loading data')
        return False

    procpairdir = os.path.join(procdir, pair)
    tmpdir = os.path.join(procpairdir, 'temp_' + str(cfg.ml))
    tmpgendir = os.path.join(procpairdir, 'temp_gen')
    for dodir in [procpairdir, tmpdir, tmpgendir]:
        os.makedirs(dodir, exist_ok=True)

    # GACOS
    if cfg.gacoscorr:
        gacosdiff = make_gacos_correction(frame, pair, cfg.dolocal)
        if not type(gacosdiff) == type(False):
            print('GACOS data found, using to improve unwrapping')
            ifg['gacos'] = ifg.pha
            try:
                ifg['gacos'].values = gacosdiff.values
            except Exception:
                ifg['gacos'] = gacosdiff.interp_like(ifg['gacos'], method='nearest')
        else:
            cfg.gacoscorr = False

    if cfg.smooth and cfg.goldstein:
        print('warning: both smooth and goldstein ON - turning OFF goldstein')
        cfg.goldstein = False

    ifg_ml = process_ifg_core(ifg, tmpdir=tmpdir, cfg=cfg)
    return ifg_ml


def process_ifg_pair(phatif, cohtif, procpairdir=os.getcwd(), landmask_tif=None, magtif=None,
                     cfg: UnwrapConfig = None):
    """Process interferogram from raw geotiff files.

    Args:
        phatif: path to phase GeoTIFF.
        cohtif: path to coherence GeoTIFF.
        procpairdir: processing directory.
        landmask_tif: optional landmask path.
        magtif: optional magnitude path.
        cfg: UnwrapConfig.

    Returns:
        xr.Dataset or False.
    """
    if cfg is None:
        cfg = UnwrapConfig()

    try:
        ifg = load_from_tifs(phatif, cohtif, magtif=magtif, landmask_tif=landmask_tif)
    except Exception:
        print('error in loading data')
        return False

    if not os.path.exists(procpairdir):
        os.mkdir(procpairdir)
    tmpdir = os.path.join(procpairdir, 'tmp_unwrap', 'temp_' + str(cfg.ml))
    os.makedirs(tmpdir, exist_ok=True)

    pair = procpairdir.split('/')[-1]
    if cfg.gacoscorr and ('_' in pair):
        gacosdiff = make_gacos_correction(cfg.frame if hasattr(cfg, 'frame') else '', pair, dolocal=True)
        if not type(gacosdiff) == type(False):
            ifg['gacos'] = gacosdiff.interp_like(ifg.pha, method='nearest')
        else:
            cfg.gacoscorr = False
            cfg.hgtcorr = False

    ifg_ml = process_ifg_core(ifg, tmpdir=tmpdir, cfg=cfg)
    return ifg_ml


def cascade_unwrap(frame, pair, cfg: UnwrapConfig = None, procdir=os.getcwd()):
    """Multi-scale cascade unwrapping.

    Args:
        frame: LiCSAR frame ID.
        pair: pair identifier.
        cfg: UnwrapConfig.
        procdir: processing directory.

    Returns:
        xr.Dataset.
    """
    if cfg is None:
        cfg = UnwrapConfig()

    procpairdir = os.path.join(procdir, pair)
    os.makedirs(procpairdir, exist_ok=True)
    print('performing cascade unwrapping')
    starttime = time.time()

    # Step 1: coarse
    cfg1 = UnwrapConfig(
        ml=10 * cfg.downtoml, fillby='gauss', thres=0.3, smooth=True,
        goldstein=False, specmag=False, defomax=0, hgtcorr=cfg.hgtcorr,
        rampit=True, add_resid=False, gacoscorr=cfg.gacoscorr,
        dolocal=cfg.dolocal, do_landmask=cfg.do_landmask,
        pre_detrend=cfg.pre_detrend)
    ifg_mlc = process_ifg(frame, pair, procdir=procpairdir, cfg=cfg1)

    # Optional intermediate steps
    if not cfg.only10:
        for ii in [5, 3]:
            i = int(cfg.downtoml * ii)
            print(f'processing cascade of ML{i}')
            cfg_i = UnwrapConfig(
                ml=i, fillby='gauss', thres=0.2, smooth=True,
                prev_ramp=ifg_mlc['unw'], defomax=0.5,
                hgtcorr=cfg.hgtcorr, rampit=True, add_resid=False,
                goldstein=False, specmag=False, gacoscorr=cfg.gacoscorr,
                dolocal=cfg.dolocal, do_landmask=cfg.do_landmask,
                pre_detrend=cfg.pre_detrend)
            ifg_mla = process_ifg(frame, pair, procdir=procpairdir, cfg=cfg_i)
            ifg_mlc = ifg_mla.copy(deep=True)

    # Final step
    cfg_final = UnwrapConfig(
        ml=cfg.downtoml, fillby=cfg.finalfillby, thres=cfg.thres,
        prev_ramp=ifg_mlc['unw'], defomax=cfg.defomax, add_resid=True,
        hgtcorr=False, outtif=cfg.outtif, gacoscorr=cfg.gacoscorr,
        subtract_gacos=cfg.subtract_gacos, goldstein=cfg.finalgoldstein,
        use_gamma=cfg.use_gamma, cliparea_geo=cfg.cliparea_geo,
        dolocal=cfg.dolocal, smooth=cfg.smooth, do_landmask=cfg.do_landmask,
        pre_detrend=cfg.pre_detrend)
    ifg_ml = process_ifg(frame, pair, procdir=procpairdir, cfg=cfg_final)

    elapsed = time.time() - starttime
    print(f"\nTotal elapsed: {int(elapsed//3600):02}h {int(elapsed%3600//60):02}m {int(elapsed%60):02}s")
    return ifg_ml


# =============================================================================
# Frame-level processing
# =============================================================================

def get_ml_hgt(hgtfile, ml=1, cliparea_geo=None):
    """Load DEM, optionally multilook and clip."""
    hgt = load_tif2xr(hgtfile)
    hgt = hgt.where(hgt != 0)
    if ml > 1:
        if cliparea_geo:
            hgt = clip_xr(hgt, cliparea_geo, pxborder=ml)
        hgt = hgt.coarsen({'lat': ml, 'lon': ml}, boundary='trim').mean()
    if cliparea_geo:
        hgt = clip_xr(hgt, cliparea_geo, pxborder=0)
    return hgt


def process_frame(frame='dummy', cfg: UnwrapConfig = None, pairsetfile=None,
                  export_to_tif=False, nproc=1, freq=5405000000, gacosdir='../GACOS'):
    """Process an entire LiCSAR frame (all pairs).

    Args:
        frame: LiCSAR frame ID.
        cfg: UnwrapConfig.
        pairsetfile: optional CSV with pair list.
        export_to_tif: export to GeoTIFF.
        nproc: parallel workers.
        freq: SAR carrier frequency (Hz).
        gacosdir: path to GACOS directory.
    """
    if cfg is None:
        cfg = UnwrapConfig()

    if cfg.use_gamma and cfg.goldstein:
        if os.system('which adf2 >/dev/null 2>/dev/null') != 0:
            cfg.use_gamma = False

    try:
        pubdir = os.environ['LiCSAR_public']
        track = int(frame[:3])
        geoframedir = os.path.join(pubdir, str(track), frame)
    except Exception:
        if cfg.dolocal:
            geoframedir = frame
        else:
            print('wrong frame id')
            return False

    if cfg.gacoscorr and not os.path.exists(gacosdir):
        if os.path.exists('GACOS'):
            gacosdir = 'GACOS'
        elif os.path.exists('../GACOS'):
            gacosdir = '../GACOS'
        else:
            print('no GACOS folder - turning OFF')
            cfg.gacoscorr = False

    if cfg.dolocal:
        geoifgdir = 'GEOC'
        if not os.path.exists(geoifgdir):
            geoifgdir = '../GEOC'
            if not os.path.exists(geoifgdir):
                print('ERROR: GEOC does not exist')
                return False
        hgtfile = glob.glob(geoifgdir + '/*.geo.hgt.tif')
        if not hgtfile:
            print('ERROR: no .geo.hgt.tif in GEOC')
            return False
        hgtfile = hgtfile[0]
    else:
        geoifgdir = os.path.join(geoframedir, 'interferograms')
        hgtfile = os.path.join(geoframedir, 'metadata', frame + '.geo.hgt.tif')

    raster = gdal.Open(hgtfile)
    framewid = raster.RasterXSize
    framelen = raster.RasterYSize

    # Pair list
    pairset = None
    if pairsetfile:
        try:
            pairset = pd.read_csv(pairsetfile, header=None)
            pairset = list(pairset[0].values)
        except Exception:
            pairset = None
    if not pairset:
        pairset = os.listdir(geoifgdir)
    r = re.compile(r'[12]\d{3}[01]\d[0-3]\d_[12]\d{3}[01]\d[0-3]\d')
    pairset = [p for p in pairset if r.match(p)]
    if not pairset:
        print(f'ERROR: no pairs in {geoifgdir}')
        return False

    # Process each pair
    def check_and_process_ifg(pair):
        if os.path.exists(os.path.join(geoifgdir, pair, pair + '.geo.diff_unfiltered_pha.tif')):
            ext = 'diff_unfiltered_pha'
        else:
            ext = 'diff_pha'
        if not os.path.exists(os.path.join(geoifgdir, pair, pair + '.geo.' + ext + '.tif')):
            return False
        if not os.path.exists(pair):
            os.mkdir(pair)
        raster_p = gdal.Open(os.path.join(geoifgdir, pair, pair + '.geo.' + ext + '.tif'))
        if raster_p.RasterXSize != framewid or raster_p.RasterYSize != framelen:
            print(f'ERROR: {pair} has wrong dimensions, skipping')
            return False
        if not os.path.exists(os.path.join(pair, pair + '.unw')):
            print(f'processing pair {pair}')
            outtif = os.path.join(pair, pair + '.geo.unw.tif') if export_to_tif else None
            cfg.outtif = outtif
            try:
                procdir = os.getcwd()
                if not cfg.dolocal:
                    ifg_ml = process_ifg(frame, pair, procdir=procdir, cfg=cfg)
                else:
                    phatif = os.path.join(geoifgdir, pair, pair + '.geo.' + ext + '.tif')
                    cohtif = os.path.join(geoifgdir, pair, pair + '.geo.cc.tif')
                    magtif = os.path.join(geoifgdir, pair, pair + '.geo.mag_cc.tif')
                    if not os.path.exists(magtif):
                        magtif = None
                    ifg_ml = process_ifg_pair(phatif, cohtif, magtif=magtif,
                                              procpairdir=os.path.join(procdir, pair), cfg=cfg)
                (ifg_ml.unw.where(ifg_ml.mask_full > 0).values).astype(np.float32).tofile(pair + '/' + pair + '.unw')
                ((ifg_ml.coh.where(ifg_ml.mask > 0) * 255).astype(np.byte).fillna(0).values).tofile(pair + '/' + pair + '.cc')
                if 'conncomp' in ifg_ml:
                    ifg_ml.conncomp.values.tofile(pair + '/' + pair + '.conncomp')
            except Exception as e:
                print(f'ERROR processing {pair}: {e}')
        return True

    if nproc > 1:
        try:
            from pathos.multiprocessing import ProcessingPool as Pool
            p = Pool(nproc)
            p.map(check_and_process_ifg, pairset)
            p.close()
        except Exception:
            nproc = 1
    if nproc == 1:
        for pair in pairset:
            check_and_process_ifg(pair)

    # Additional outputs
    try:
        hgt = get_ml_hgt(hgtfile, ml=cfg.ml, cliparea_geo=cfg.cliparea_geo)
        framewid_ml = len(hgt.lon)
        framelen_ml = len(hgt.lat)
        mlipar = 'slc.mli.par'
        if not os.path.exists(mlipar):
            with open(mlipar, 'w') as f:
                f.write(f'range_samples: {framewid_ml}\n')
                f.write(f'azimuth_lines: {framelen_ml}\n')
                f.write(f'radar_frequency: {freq} Hz\n')
        if not os.path.exists('hgt'):
            hgt.fillna(0).astype(np.float32).values.tofile('hgt')
    except Exception:
        print('fix_additionals() failed')


# =============================================================================
# Lowpass
# =============================================================================

def lowpass_gauss(ifg_ml, thres=0.35, defomax=0, use_gold=True, goldwin=16, procdir=os.getcwd()):
    """Lowpass filtering via Goldstein or Gaussian."""
    tmpdirunw = os.path.join(procdir, 'tmpunw')
    ifg_ml['origpha'] = ifg_ml['pha']
    if use_gold:
        mask = ifg_ml.mask.values
        dapha = ifg_ml.pha.where(mask != 0)
        ifg_ml['pha'].values = interpolate_nans(dapha.values, method='nearest')
        dd, cc = goldstein_filter_xr(ifg_ml['pha'], blocklen=goldwin)
        ifg_ml['pha'].values = dd.values
        mask = (cc > thres).fillna(0).values * ifg_ml.mask.fillna(0).values
    else:
        radius = 15 * get_resolution(ifg_ml)
        ifg_ml = filter_ifg_ml(ifg_ml, radius=radius)
        ifg_ml['pha'] = ifg_ml['gauss_pha']
        mask = (ifg_ml.gauss_coh > thres).fillna(0).values

    lenthres = 2000
    mlres = get_resolution(ifg_ml, in_m=True)
    pixels = int(round(lenthres / mlres))
    pixelsno = min(pixels ** 2, 256)
    npa = mask * 1.0
    npa[npa == 0] = np.nan
    mask = remove_islands(npa, pixelsno).astype(np.int8)

    dapha = ifg_ml.pha.where(mask != 0)
    cpx = pha2cpx(dapha)
    real = interpolate_nans(np.real(cpx), method='linear')
    imag = interpolate_nans(np.imag(cpx), method='linear')
    ifg_ml['pha'].values = np.angle(real + 1j * imag)

    coh = ifg_ml.coh.fillna(0).values
    cpx_unw = np.complex64(pha2cpx(ifg_ml.pha.fillna(0).values))
    unw = unwrap_np(cpx_unw, coh, defomax=0, deltemp=True, tmpdir=tmpdirunw)
    unw = filter_nan_gaussian_conserving(unw, sigma=4, trunc=4)
    if 'toremove' in ifg_ml:
        ifg_ml['toremove'] = ifg_ml['toremove'] + unw
    else:
        ifg_ml['toremove'] = ifg_ml['pha']
        ifg_ml.toremove.values = unw
    if 'origpha' in ifg_ml:
        ifg_ml['origpha'].values = wrap2phase(ifg_ml['origpha'] - unw)
        ifg_ml['pha'].values = ifg_ml['origpha'].values
    if 'cpx' in ifg_ml:
        ifg_ml['cpx'].values = magpha2RI_array(ifg_ml.coh.values, ifg_ml.origpha.values)
    ifg_ml['unwlow'] = ifg_ml['pha']
    ifg_ml['unwlow'].values = unw
    return ifg_ml


# =============================================================================
# BoVL / offset-related helpers
# =============================================================================

def filter_gold_float(intif, thres_m=5, ml=10):
    """Filter BoVL offsets using Goldstein."""
    redfac = thres_m / np.pi
    azi = load_tif2xr(intif)
    azi2 = azi.where(np.abs(azi) < thres_m).copy()
    azi2 = azi2.coarsen({'lat': ml, 'lon': ml}, boundary='trim').median()
    if HAS_PYINTERP:
        azi2 = interpolate_nans_pyinterp(azi2)
    else:
        from astropy.convolution import interpolate_replace_nans as _irn
        kernel = Gaussian2DKernel(x_stddev=1.5)
        azi2.values = _irn(azi2.values, kernel)
        azi2.values = filter_nan_gaussian_conserving(azi2.values, sigma=2, trunc=4)
        azi2 = azi2.fillna(0)
    azi2 = goldstein_filter_xr(azi2 / redfac)[0]
    azi2.values = azi2.values * redfac
    azi2 = azi2.interp_like(azi, method='linear')
    return azi2


def filter_savgol2d_xr(da, window_length=51, polyorder=2):
    """Savitzky-Golay 2-D filter."""
    mask = np.isfinite(da.values)
    if np.isnan(da).count() > 0:
        da = interpolate_nans_pyinterp(da.copy())
    from scipy.signal import savgol_filter
    arr = da.values
    arr = savgol_filter(arr, window_length=window_length, polyorder=polyorder, axis=0, mode="interp")
    arr = savgol_filter(arr, window_length=window_length, polyorder=polyorder, axis=1, mode="interp")
    out = xr.DataArray(arr, coords=da.coords, dims=da.dims, attrs=da.attrs)
    return out.where(mask)


def filter_tureq(intif, thres_m=5):
    """BoVL filter using Goldstein + histogram median."""
    redfac = thres_m / np.pi
    ml = 10
    azi = load_tif2xr(intif)
    azi2 = azi.where(np.abs(azi) < thres_m).copy()
    azi2 = azi2.coarsen({'lat': ml, 'lon': ml}, boundary='trim').median()
    azi2 = goldstein_filter_xr(azi2 / redfac)[0]
    azi2.values = azi2.values * redfac
    azi2.values = filter_histmed_ndarray(azi2.values, winsize=32, bins=10)
    azi2 = azi2.interp_like(azi, method='nearest')
    medres = (azi - azi2).copy().fillna(0)
    medres = filter_histmed_ndarray(medres.values, winsize=64)
    azi2 = azi2 + medres
    return azi2


def load_rngoffsets_as_prevest(rngtif, thres_m=9, golditer=3, is_azi=False, dfDC=None):
    """Load range/azimuth offsets as a prevest for snaphu."""
    prevest = load_tif2xr(rngtif)
    prevest = prevest.where(prevest != 0)
    prevest = prevest.where(np.abs(prevest) < thres_m)
    ml = 10
    prevest = prevest.coarsen({'lat': ml, 'lon': ml}, boundary='trim').median()
    for _ in range(golditer):
        redfac = float(np.abs(prevest).max()) / np.pi
        filtrd = goldstein_filter_xr(prevest / redfac)[0]
        prevest.values = filtrd.values * redfac
    prevest = prevest.where(prevest != 0)
    if is_azi:
        if not dfDC:
            dfDC = 4370
        prevest = mm2rad_azimuth(prevest * 1000, dfDC=dfDC)
    else:
        prevest = mm2rad_s1(prevest * 1000)
    return prevest


def load_vector2grid(geojsonfile, gridxr, all_touched=True):
    """Burn a GeoJSON vector onto a grid."""
    import geopandas as gpd
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    vec = gpd.read_file(geojsonfile)
    a = gridxr.copy()
    a = a.rio.set_spatial_dims(x_dim="lon", y_dim="lat", inplace=False)
    a = a.rio.write_crs("EPSG:4326", inplace=False)
    shapes = [(geom, 1) for geom in vec.geometry]
    transform = from_bounds(
        float(a.lon.min()), float(a.lat.min()),
        float(a.lon.max()), float(a.lat.max()),
        a.sizes["lon"], a.sizes["lat"])
    mask = rasterize(shapes, out_shape=(a.sizes["lat"], a.sizes["lon"]),
                     transform=transform, fill=0, dtype=np.uint8, all_touched=all_touched)
    return xr.DataArray(mask, coords=a.coords, dims=a.dims)