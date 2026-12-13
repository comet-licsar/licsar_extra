#!/usr/bin/env python3

################################################################################
# LiCSAR Unwrapper
# by Milan Lazecky, 2021-2023, University of Leeds
#
# version: 1.0.1 (2023-04-13) ---- number of improvements (Goldstein implementation, cascade etc.)
# version: 1.0.0 (2022-06-03) ---- with updates up to 02/2023 etc
#
# A tool to unwrap LiCSAR (or any other) interferogram, starting from geotiffs
# Mandatory inputs: geotiffs of phase, coherence
# Optional inputs: geotiffs with GACOS corrections, DEM, landmask, magnitude (automatically found for LiCSAR)
#
# Pre-requisities: snaphu [, cpxfiddle (doris) - used only for preview if LiCSBAS is not installed]
#
################################################################################
#Imports
################################################################################
import os, glob
import shutil
import subprocess
import re

import xarray as xr
xr.set_options(keep_attrs=True)
import rioxarray
from affine import Affine
from osgeo import gdal

import numpy as np
import pandas as pd

from scipy import interpolate
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from scipy.ndimage import generic_filter
from scipy import stats
import scipy.signal as sps
import scipy.linalg as spl
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans, convolve_fft, convolve
try:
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


try:
    import dask.array as da
    # needed for hgt correlation but also for goldstein filter...
except ImportError:
    print('dask not loaded - not using parallelism')
    da = None

USE_DASK = da is not None

try:
    import pyinterp.backends.xarray
    # Module that handles the filling of undefined values.
    import pyinterp.fill
    HAS_PYINTERP = True
except ImportError:
    print('WARNING, pyinterp not installed - will use bit worse interpolator')
    HAS_PYINTERP = False

try:
    from LiCSAR_lib.LiCSAR_misc import *
except:
    print('licsar misc not loaded')


try:
    import LiCSBAS_io_lib as io
    from LiCSBAS_tools_lib import *
except:
    print('licsbas not loaded - the amplitude/coherence average/stability will fail')


################################################################################
# Main functions to perform the unwrapping
################################################################################
'''
class UnwOptions(object):
    def __init__(self):
        self.frame = None
        self.pair = None
        self.procdir = os.getcwd()
        
        # standard ifg processing parameters
        self.ml = 10
        self.fillby = 'nearest'
        self.thres = 0.3
        self.smooth = False
        self.lowpass = True
        self.goldstein = True
        self.specmag = False
        self.defomax = 0.6
        self.hgtcorr = False
        self.gacoscorr = True
        self.pre_detrend = True
        self.cliparea_geo = None
        self.outtif = None
        self.prevest = None
        self.prev_ramp = None
        self.coh2var = False
        self.add_resid = True
        self.rampit=False
        self.subtract_gacos = False
        self.dolocal = False,
        self.extweights = None
        self.keep_coh_debug = True
        
        # parameters for cascade processing
        self.downtoml = 1
        self.only10 = True
        #
        
        
    def show_params(self):
        for x in self.__dict__.items():
            print(x[0]+': '+str(x[1]))
'''
def cascade_unwrap(frame, pair, downtoml = 1, procdir = os.getcwd(), finalgoldstein = True, use_gamma = False,
                   only10 = True, smooth = False, thres=0.3, hgtcorr = True, defomax = 0.3, finalfillby = 'gauss',
                   outtif = None, cliparea_geo = None, subtract_gacos = False, dolocal = False, do_landmask=True):
    """Main function to unwrap a geocoded LiCSAR interferogram using a cascade approach.
    
    Args:
        frame (string): LiCSAR frame ID
        pair (string): identifier of interferometric pair, e.g. '20200120_20200201'
        downtoml (int): target multilook factor (default: 1, no extra multilooking)
        procdir (string): path to processing directory (here, this will create subdirectory of *pair* and use this to generate result)
        only10 (boolean): switch to use only 1 previous ramp, scaled 10x to the downtoml, instead of few cascades
        finalgoldstein (boolean): switch to use Goldstein filter for the final unwrapping pass (ON by default)
        smooth (boolean): switch to use extra Gaussian filtering for 2-pass unwrapping
        thres (float): threshold between 0-1 for gaussian-based coherence-like measure (spatial phase consistence?); higher number - more is masked prior to unwrapping
        
        hgtcorr (boolean): switch to perform correction for height-phase correlation.
        outtif (string or None): path to geotiff file to export result to.
        cliparea_geo (string or None): use GMT/LiCSBAS string to identify area to clip, in geo-coordinates, as ``'lon1/lon2/lat1/lat2'``
        subtract_gacos (boolean): switch whether to return the interferograms with GACOS being subtracted (by default, GACOS is used only to support unwrapping and would be added back)
        dolocal (boolean): switch to use local directory to find interferograms, rather than search for LiCSAR_public directory in JASMIN
    
    Returns:
        xarray.Dataset: unwrapped multilooked interferogram with additional layers
    """
    # fix to ensure unique directory per processing (issues with parallelism..)
    procpairdir = os.path.join(procdir,pair)
    if not os.path.exists(procpairdir):
        os.mkdir(procpairdir)
        deleteafter = True
    else:
        deleteafter = False
    print('performing cascade unwrapping')
    starttime = time.time()
    # 06/2023: 
    # 01/2022: updating parameters: defomax = 0.3, thres = 0.3
    # 08/2025: updating parameters: defomax = 0, thres = 0.3
    if downtoml>1:
        print('WARNING, this will do first cascade in 10x the final factor - recommended value is downtoml=1')
    fillby = 'gauss'  # 'gauss' is often better than using fillby = 'nearest',
    ifg_mlc = process_ifg(frame, pair, procdir = procpairdir, ml = 10*downtoml, fillby = fillby,
            defomax = 0, thres = 0.3, add_resid = False, hgtcorr = hgtcorr, rampit=True,
            dolocal = dolocal, smooth=True, goldstein = False, specmag = False, do_landmask = do_landmask)
    if not only10:
        # do additional 5x and 3x step cascade
        for ii in [5, 3]:
            i=int(downtoml*ii)
            print('processing cascade of ML'+str(i))
            ifg_mla = process_ifg(frame, pair, procdir = procpairdir, ml = i, fillby = fillby,
                    prev_ramp = ifg_mlc['unw'], defomax = 0.5, add_resid = False, hgtcorr = hgtcorr, 
                    rampit=True,  dolocal = dolocal, goldstein = False, specmag = False,
                    smooth = True, thres = 0.2, do_landmask = do_landmask)
            ifg_mlc = ifg_mla.copy(deep=True)
    # now do the final step
    ifg_ml = process_ifg(frame, pair, procdir = procpairdir, ml = downtoml, fillby = finalfillby,
                prev_ramp = ifg_mlc['unw'], thres = thres, defomax = defomax, add_resid = True, 
                hgtcorr = False, outtif=outtif, subtract_gacos = subtract_gacos, goldstein=finalgoldstein, use_gamma = use_gamma,
                cliparea_geo = cliparea_geo,  dolocal = dolocal, smooth=smooth, specmag = False, do_landmask = do_landmask)
    elapsed_time = time.time()-starttime
    hour = int(elapsed_time/3600)
    minite = int(np.mod((elapsed_time/60),60))
    sec = int(np.mod(elapsed_time,60))
    print("\nTotal elapsed time: {0:02}h {1:02}m {2:02}s".format(hour,minite,sec))
    if deleteafter:
        shutil.rmtree(procpairdir)
    return ifg_ml


def get_cliparea_xr(xrd):
    return str(float(xrd.lon.min()))+'/'+str(float(xrd.lon.max()))+'/'+str(float(xrd.lat.min()))+'/'+str(float(xrd.lat.max()))


def mm2rad_s1(inmm, rad2mm=False):
    """Converts from mm to radians (for Sentinel-1)
    """
    #speed_of_light = 299792458 #m/s
    speed_of_light = 299702547  #m/s ... in case of all-in-air 299792458 #m/s
    radar_freq = 5.405e9  #for S1
    wavelength = speed_of_light/radar_freq #meter
    coef_r2m = wavelength/4/np.pi*1000 #rad -> mm,
    if rad2mm:
        # apologies for the inmm/outrad naming
        outrad = inmm*coef_r2m
    else:
        outrad = inmm/coef_r2m
    return outrad


'''
intif = 'GEOC/20230129_20230210/20230129_20230210.geo.azi.tif'
'''

def unwrap_with_rngoffs(phatif, cohtif, rngtif, outtif, ml = 1, cohthres=0.15,
                        defomax = 1.2, clip_filt_m = 5,add_resid = True):
    ''' basically as this was done for Fentale'''
    a=filter_gold_float(rngtif, thres_m=clip_filt_m) # default threshold is 5 m. should be really good enough..
    prevest=mm2rad_s1(a*1000)
    d=process_ifg_pair(phatif, cohtif, ml = ml, fillby = 'nearest', thres = cohthres,
                       lowpass =  False, gacoscorr = False, pre_detrend = False, 
                       outtif = outtif, prevest = prevest, defomax = defomax, 
                       add_resid = add_resid, keep_coh_px = 0.2)
    # convert back to metres
    dm=mm2rad_s1(d.unw, True)/1000
    export_xr2tif(dm, outtif.replace('.tif','.m.tif'))
    # and mask it:
    coh = load_tif2xr(cohtif)/255
    coh = coh.interp_like(dm, method='nearest')
    export_xr2tif(dm.where(coh>=cohthres), outtif.replace('.tif', '.m.masked.tif'))
    return d


def filter_bovl_global(da, method='quadratic', mask_back = True):
    ''' method either quadratic or linear'''
    yy, xx = np.meshgrid(da[da.dims[0]], da[da.dims[1]], indexing="ij")
    mask = np.isfinite(da.values)
    if method == 'linear':
        A = np.c_[
            xx[mask],
            yy[mask],
            np.ones(mask.sum())
        ]
        coef, *_ = np.linalg.lstsq(A, da.values[mask], rcond=None)
        out = xr.DataArray(
            coef[0] * xx + coef[1] * yy + coef[2],
            coords=da.coords,
            dims=da.dims
        )
    if method == 'quadratic':
        A = np.c_[
            xx[mask] ** 2,
            yy[mask] ** 2,
            xx[mask] * yy[mask],
            xx[mask],
            yy[mask],
            np.ones(mask.sum())
        ]
        coef, *_ = np.linalg.lstsq(A, da.values[mask], rcond=None)
        out = xr.DataArray(
            coef[0] * xx ** 2
            + coef[1] * yy ** 2
            + coef[2] * xx * yy
            + coef[3] * xx
            + coef[4] * yy
            + coef[5],
            coords=da.coords,
            dims=da.dims
        )
    else:
        print('only linear or quadratic method are allowed')
        return False
    if mask_back:
        out = out.where(~np.isnan(da))
    return out


def filter_savgol2d_xr(da, window_length=51, polyorder=2):
    ''' true Savitzky–Golay filter (helped by Copilot..but seems not working well..)'''
    mask = np.isfinite(da.values)
    if np.isnan(da).count()>0:
        xrda = da.copy()
        _ = interpolate_nans_pyinterp(xrda)
        da = xrda
    from scipy.signal import savgol_filter
    arr = da.values
    # First smooth rows
    arr = savgol_filter(
        arr,
        window_length=window_length,
        polyorder=polyorder,
        axis=0,
        mode="interp"
    )
    # Then smooth columns
    arr = savgol_filter(
        arr,
        window_length=window_length,
        polyorder=polyorder,
        axis=1,
        mode="interp"
    )
    out = xr.DataArray(
        arr,
        coords=da.coords,
        dims=da.dims,
        attrs=da.attrs
    )
    return out.where(mask)


def filter_gold_float(intif, thres_m = 5, ml = 10):
    redfac = thres_m/np.pi
    outif = intif.replace('.tif','.filtered.tif')
    azi = load_tif2xr(intif)
    azi2=azi.where(np.abs(azi)<thres_m).copy()
    azi2 = azi2.coarsen({'lat': ml, 'lon': ml}, boundary='trim').median()
    # there are nans in the data, so we need to fill them first
    if HAS_PYINTERP:
        print('interpolating nans (filter_gold_float)')
        azi2 = interpolate_nans_pyinterp(azi2)
    else:
        print('interpolating nans with Gaussian kernel, not using pyinterp that is (much) better..')
        kernel = Gaussian2DKernel(x_stddev=1.5)
        azi2.values= interpolate_replace_nans(azi2.values, kernel)
        azi2.values = filter_nan_gaussian_conserving(azi2.values, sigma=2, trunc=4)
        azi2 = azi2.fillna(0)
    azi2 = goldstein_filter_xr(azi2/redfac)[0]
    azi2.values = azi2.values*redfac
    azi2=azi2.interp_like(azi, method='linear')
    # azi2=azi2.interp_like(azi, method='nearest')
    export_xr2tif(azi2, outif)
    return azi2


def filter_tureq(intif, thres_m = 5):
    redfac = thres_m/np.pi
    ml=10
    outif = intif.replace('.tif','.filtered.tif')
    azi = load_tif2xr(intif)
    azi2=azi.where(np.abs(azi)<thres_m).copy()
    azi2 = azi2.coarsen({'lat': ml, 'lon': ml}, boundary='trim').median()
    azi2 = goldstein_filter_xr(azi2/redfac)[0]
    azi2.values = azi2.values*redfac
    azi2.values = filter_histmed_ndarray(azi2.values, winsize=32, bins=10)
    azi2=azi2.interp_like(azi, method='nearest')
    medres = (azi-azi2).copy()
    medres=medres.fillna(0) # just in case..
    medres=medianfilter_array(medres, ws=64)
    azi2=azi2+medres
    export_xr2tif(azi2, outif)
    return azi2
'''

ml10=process_ifg_core(ifg, tmpdir = 'bagrr', ml = 10, fillby = 'nearest',smooth = False, goldstein = True, lowpass =False, specmag = True); ml10.unw.plot(); plt.show()
'''
def load_rngoffsets_as_prevest(rngtif, thres_m = 9, golditer = 3, is_azi = False, dfDC = None):
    """Loads the range offsets result in the form to be used as prevest
    (can use azi offs if is_azi, but best to add real dfDC - e.g. daz_lib_licsar.get_dfDC)

    Args:
        rngtif (str): path to the range offsets geotiff
    
    Returns:
        prevest (xr.DataArray)
    """
    prevest = load_tif2xr(rngtif)
    #prevest = prevest.fillna(0)
    prevest = prevest.where(prevest != 0)
    prevest = prevest.where(np.abs(prevest)<thres_m)
    # filter .. .somehow..... mmmmmmmm remove the noise... important!
    #prevest.values = filter_nan_gaussian_conserving(prevest.values, sigma = 4, trunc = 4) # orig: sigma=2
    # making it smaller (2023-02: anyway oversampling the estimates
    ml=10
    prevest = prevest.coarsen({'lat': ml, 'lon': ml}, boundary='trim').median()
    # mmmm... faking to do it through goldstein ))
    # CAREFUL - will work only for values -3.14 to 3.14 [m], so need to scale it first!
    #redfac = 2.5
    for i in range(golditer):
        redfac = float(np.abs(prevest).max())/np.pi
        filtrd = goldstein_filter_xr(prevest/redfac)[0]
        prevest.values = filtrd.values*redfac
    # now fill the nans (NN?)
    #prevest.values = interpolate_nans(prevest.values, method='nearest')
    prevest = prevest.where(prevest !=0)  # maybe helps?
    # recalculate to radians
    if is_azi:
        print('WARNING, using default dfDC - best to set yours')
        if not dfDC:
            dfDC = 4370
        prevest = mm2rad_azimuth(prevest*1000, dfDC = dfDC)
    else:
        prevest=mm2rad_s1(prevest*1000)
    return prevest


def mm2rad_azimuth(bovl_mm, dfDC = 4368.16):
    PRF = 486.486
    az_res = 14000
    #
    scaling = (az_res * PRF) / (dfDC * 2 * np.pi)
    bovlpha = bovl_mm / scaling
    return bovlpha


def load_vector2grid(geojsonfile, gridxr, all_touched=True):
    ''' This will load a geojson file and convert to grid compatible with gridxr (see load_tif2xr)
    (it worked well for Myanmar unw task, loading the fault in geojson)

    Args:
        geojsonfile: str
        gridxr: xr.DataArray
        all_touched: boolean - make False if too much area is burned
    Returns:
        xr.DataArray
    '''
    import geopandas as gpd
    vec = gpd.read_file(geojsonfile)
    a = gridxr.copy()
    a = a.rio.set_spatial_dims(
        x_dim="lon",
        y_dim="lat",
        inplace=False
    )
    a = a.rio.write_crs("EPSG:4326", inplace=False)
    # burning solution by Copilot
    from rasterio.features import rasterize
    import numpy as np
    import xarray as xr
    shapes = [(geom, 1) for geom in vec.geometry]
    #
    from rasterio.transform import from_bounds
    transform = from_bounds(
        float(a.lon.min()),
        float(a.lat.min()),
        float(a.lon.max()),
        float(a.lat.max()),
        a.sizes["lon"],
        a.sizes["lat"],
    )
    mask = rasterize(
        shapes,
        out_shape=(a.sizes["lat"], a.sizes["lon"]),
        transform=transform,
        fill=0,
        dtype=np.uint8,
        all_touched=all_touched,
    )
    #mask = rasterize(
    #    shapes=shapes,
    #    out_shape=a.shape,
    #    transform=a.rio.transform(),
    #    fill=0,
    #    dtype=np.uint8,
    #    all_touched=all_touched
    #)
    burned = xr.DataArray(
        mask,
        coords=a.coords,
        dims=a.dims,
    )
    return burned


"""
import cv2
d=100
sig_c=0.1
sig_s=20
prevest.values = cv2.bilateralFilter(prevest.values,d,sig_c,sig_s)

pair='20230129_20230210'
procdir = 'tmptmp'
frame='021D_05266_252525'
prevest = load_rngoffsets_as_prevest(rngtif)
ddd= process_ifg(frame, pair, procdir = 'tmptmp', ml = 20, fillby = 'nearest',
smooth = True, lowpass = False, goldstein = False,
prevest = prevest, dolocal = True,
thres = 0.3, specmag = True)

ddd= process_ifg(frame, pair, procdir = 'tmptmp', ml = 20, fillby = 'nearest',
smooth = True, lowpass = False, goldstein = False,
prevest = prevest, dolocal = True,
thres = 0.3, specmag = True)


ifg_ml10 = process_ifg(frame, pair, procdir = 'tmptmp', ml = 10, fillby = 'nearest',
smooth = True, lowpass = False, goldstein = False,
prevest = prevest, dolocal = True, rampit=True,
thres = 0.3, specmag = True)
ifg_ml10[['unw','consistence','toremove']].to_netcdf('ifg_ml10.nc')

ifg_ml = process_ifg(frame, pair, procdir = procdir, ml = 1, 
   fillby = 'nearest', smooth = smooth, prev_ramp = ifg_ml10['unw'], 
   add_resid = True, hgtcorr = False, outtif='final_cascade.unw.tif', dolocal = True)
"""

def check_tophu():
    """Check whether the 'tophu' multi-scale unwrapping framework can be imported.

    On failure, prints installation instructions and returns False (so the caller
    can cancel the run loudly instead of failing deep in the pipeline).
    """
    try:
        import tophu  # noqa: F401
        return True
    except Exception as e:
        print('=' * 76, flush=True)
        print('tophu is NOT available (import failed: {}).'.format(
            str(e).splitlines()[0] if str(e) else 'unknown error'), flush=True)
        print('Tophu is a multi-scale 2-D phase unwrapping framework (Caltech, see', flush=True)
        print('https://tophu.readthedocs.io). It is not on PyPI - install from source:', flush=True)
        print('    $ git clone https://github.com/opera-adt/tophu', flush=True)
        print('    $ cd tophu', flush=True)
        print('    $ conda install --file requirements.txt --channel conda-forge', flush=True)
        print('    $ pip install --no-deps .', flush=True)
        print('(its requirements pull isce3 + rasterio; snaphu is still used as the per-tile', flush=True)
        print('engine unless ICU/PHASS is explicitly selected as the tophu engine)', flush=True)
        print('=' * 76, flush=True)
        return False


def unwrap_with_tophu(cpx, coh, lon, lat, nlooks = None, tmpdir = None,
                      unwrap_func = 'snaphu', downsample_factor = (3, 3), ntiles = (2, 2)):
    """Primary unwrapping with the tophu multi-scale framework (Caltech,
    https://tophu.readthedocs.io), replacing the direct snaphu call at the core
    stage (i.e. AFTER optional clipping, GACOS correction/removal, filtering and
    gap-filling - the prepared phase is what tophu unwraps).

    Args:
        cpx (np.ndarray): complex64 wrapped interferogram (L x W)
        coh (np.ndarray): float32 coherence, values in [0, 1] (L x W)
        lon, lat (1D arrays): pixel-center coordinates (deg)
        nlooks (float): effective number of looks used to form the coherence
        tmpdir (str): scratch directory (created if missing)
        unwrap_func (str): tophu per-tile engine - 'snaphu' (default), 'icu' or 'phass'
        downsample_factor, ntiles (tuples of int): tophu multiresolution settings

    Returns:
        (unwrapped np.float32 2D array, conncomp 2D array) - or None on failure
        (with a loud message, incl. installation instructions if tophu is missing)
    """
    if not check_tophu():
        return None
    try:
        import tophu
        import rasterio
        import rasterio.transform as xform
    except Exception as e:
        print('tophu/rasterio import failed: ' + str(e), flush=True)
        return None

    cpx = np.asanyarray(cpx, dtype=np.complex128 if cpx.dtype not in (np.complex64, np.complex128) else cpx.dtype)
    coh = np.asanyarray(coh).astype(np.float32)
    if cpx.ndim != 2 or cpx.shape != coh.shape:
        print('tophu: incompatible input shapes ({} vs {})'.format(cpx.shape, coh.shape), flush=True)
        return None
    height, width = coh.shape
    lon = np.asarray(lon, dtype=np.float64).ravel()
    lat = np.asarray(lat, dtype=np.float64).ravel()
    if lon.size < 2 or lat.size < 2:
        print('tophu: cannot derive pixel size from lon/lat', flush=True)
        return None
    xres = (lon[-1] - lon[0]) / max(width - 1, 1)
    yres = (lat[-1] - lat[0]) / max(height - 1, 1)
    transform = xform.Affine(abs(xres), 0.0, float(lon[0]), 0.0, yres, float(lat[0]))
    crs = rasterio.CRS.from_string('EPSG:4326')

    scratch = os.path.join(tmpdir if tmpdir else os.getcwd(), 'tophu_tmp')
    os.makedirs(scratch, exist_ok=True)
    igram_path = os.path.join(scratch, 'igram.tif')
    coh_path = os.path.join(scratch, 'coherence.tif')
    unw_path = os.path.join(scratch, 'unwrapped.tif')
    cc_path = os.path.join(scratch, 'conncomp.tif')

    base_profile = dict(driver='GTiff', width=width, height=height, count=1,
                        crs=crs, transform=transform)
    with rasterio.open(igram_path, 'w', dtype='complex64', **base_profile) as dst:
        dst.write(np.asarray(cpx, dtype=np.complex64)[np.newaxis, :, :], 1)
    with rasterio.open(coh_path, 'w', dtype='float32', **base_profile) as dst:
        dst.write(coh[np.newaxis, :, :], 1)

    if nlooks is None:
        nlooks = 40.0
    igram_tb = tophu.RasterBand(igram_path)
    coh_tb = tophu.RasterBand(coh_path)
    unw_tb = tophu.RasterBand(unw_path, width, height, np.float32, driver='GTiff', crs=crs, transform=transform)
    cc_tb = tophu.RasterBand(cc_path, width, height, np.uint16, driver='GTiff', crs=crs, transform=transform)
    if unwrap_func == 'icu':
        uf = tophu.ICUUnwrap()
    elif unwrap_func == 'phass':
        uf = tophu.PhassUnwrap()
    else:
        # mirror the LiCSBAS snaphu.conf settings (STATCOSTMODE DEFO with DEFOMAX_CYCLE 0.3 by
        # default, INITMETHOD MCF): isce3's default max_defo_cycles of 0.3 matches LiCSBAS exactly
        uf = tophu.SnaphuUnwrap(cost='defo', init_method='mcf')
    print('tophu: multiscale unwrapping (engine={}, nlooks={}, downsample_factor={}, ntiles={})'.format(
        type(uf).__name__, nlooks, tuple(downsample_factor), tuple(ntiles)), flush=True)
    try:
        tophu.multiscale_unwrap(unw_tb, cc_tb, igram_tb, coh_tb,
                                nlooks=float(nlooks), unwrap_func=uf,
                                downsample_factor=tuple(int(v) for v in downsample_factor),
                                ntiles=tuple(int(v) for v in ntiles),
                                scratchdir=scratch)
    except Exception as e:
        print('tophu: multiscale_unwrap failed: {}'.format(e), flush=True)
        return None
    try:
        with rasterio.open(unw_path) as src:
            unw = src.read(1).astype(np.float32)
        with rasterio.open(cc_path) as src:
            cc = src.read(1)
    except Exception as e:
        print('tophu: reading back the result failed: {}'.format(e), flush=True)
        return None
    for f in (igram_path, coh_path, unw_path, cc_path):
        try:
            os.remove(f)
        except Exception:
            pass
    return unw, cc


def process_ifg(frame, pair, procdir = os.getcwd(), 
        ml = 10, fillby = 'gauss', thres = 0.2, smooth = False, lowpass = False,
        goldstein = True, specmag = False, prefer_unfiltered = True,
        defomax = 0.6, hgtcorr = False, gacoscorr = True, pre_detrend = True,
        cliparea_geo = None, outtif = None, prevest = None, prev_ramp = None,
        coh2var = False, add_resid = True,  rampit=False, subtract_gacos = False, dolocal = False,
        extweights = None, extweights_mask_threshold = 0.25, keep_coh_debug = True, keep_coh_px = 0.25,
        do_landmask = True, use_gamma = False, use_rg_offs = False, use_tophu = False):
    """Main function to unwrap a geocoded LiCSAR interferogram. Works on JASMIN (but can be easily adapted for local use)
    
    Args:
        frame (string): LiCSAR frame ID
        pair (string): identifier of interferometric pair, e.g. ``'20200120_20200201'``
        procdir (string): path to processing directory (here, this will create subdirectory of *pair* and use this to generate result)
        ml (int): multilooking factor used to reduce the interferogram in lon/lat
        fillby (string): algorithm to fill gaps. use one of values: ``'gauss'``, ``'nearest'``, ``'none'`` (where ``'none'`` would only fill NaNs by zeroes)
        thres (float): threshold between 0-1 for gaussian-based coherence-like measure (spatial phase consistence?); higher number - more is masked prior to unwrapping
        smooth (boolean): switch to use extra Gaussian filtering for 2-pass unwrapping (not recommended anymore)
        lowpass (boolean): additional large-window Gaussian low-pass filtering (recommended to use)
        goldstein (boolean): use Goldstein filter (recommended to use, but might slow down the procedure)
        specmag (boolean): use spectral magnitude of the Goldstein filter (if it is on) as an experimental measure of coherence
        defomax (float): parameter to snaphu for maximum deformation in rad per 2pi cycle (DEFOMAX_CYCLE)
        
        hgtcorr (boolean): switch to perform correction for height-phase correlation
        gacoscorr (boolean): switch to apply GACOS corrections (if detected)
        pre_detrend (boolean): switch to apply detrending on wrapped phase to support unwrapping
        
        cliparea_geo (string or None): use GMT/LiCSBAS string to identify area to clip, in geo-coordinates, as ``'lon1/lon2/lat1/lat2'``
        outtif (string or None): path to geotiff file to export result to.
        prevest (xarray.DataArray or None): a previous rough estimate to be used by snaphu as the ESTFILE
        prev_ramp (xarray.DataArray or None): a previous estimate or a ramp that will be removed prior to unwrapping (and added back)
        
        coh2var (boolean): convert coherence to variance for weighting. now used wrongly, for experimentation - please avoid
        add_resid (boolean): switch to add back residuals from spatially filtered unwrapping (makes sense if smooth is ON)
        rampit (boolean): perform an extra strong gaussian filter to get a very rough unwrapping result. basically a longwave signal ramp. used by cascade approach
        subtract_gacos (boolean): switch whether to return the interferograms with GACOS being subtracted (by default, GACOS is used only to support unwrapping and would be added back)
        dolocal (boolean): switch to use local directory to find interferograms, rather than search for LiCSAR_public directory in JASMIN
        
        extweights (np.ndarray): external weights, e.g. amplitude stability or coherence ratio (or another array) to be used for weighting the phase instead of the original coherence
        keep_coh_debug (boolean): only in combination with use_coh_stab or use_amp_stab - whether or not to keep original (downsampled) ifg coherence after using the amp/coh_stab to weight the phase during multilooking
        keep_coh_px (float or None): threshold for coherence upon which pixels would be unmasked (default: 0.25, use None or False to not add back coherent pixels). Practically, we mask based on consistence and then unmask coherent pixels.
        use_rg_offs (boolean): if True, will try find and use range offsets to support unwrapping

    Returns:
        xarray.Dataset: unwrapped multilooked interferogram with additional layers
    """
    try:
        ifg = load_ifg(frame, pair, unw=False, dolocal=dolocal, prefer_unfiltered=prefer_unfiltered, do_landmask = do_landmask)
    except:
        print('error in loading data')
        return False
    
    # prepare tmp dir structure
    tmpdir = os.path.join(procdir,pair,'temp_'+str(ml))
    tmpgendir = os.path.join(procdir,pair,'temp_gen')
    #tmpunwdir = os.path.join(procdir,pair,'temp_unw')
    for dodir in [os.path.join(procdir,pair), tmpdir, tmpgendir]:
        if not os.path.exists(dodir):
            os.mkdir(dodir)
    
    # do gacos if exists
    if gacoscorr:
        gacosdiff = make_gacos_correction(frame,pair,dolocal)
        if not type(gacosdiff) == type(False):
            print('GACOS data found, using to improve unwrapping')
            ifg['gacos'] = ifg.pha
            #ifg.gacos.values = gacosdiff
            #if dolocal:
            #    ifg['gacos'] = gacosdiff.interp_like(ifg['gacos'] ,method='nearest')
            #else:
            try:
                ifg['gacos'].values = gacosdiff.values
            except:
                ifg['gacos'] = gacosdiff.interp_like(ifg['gacos'] ,method='nearest')
            gacosdiff = None
        else:
            gacoscorr = False

    if use_rg_offs:
        # assuming rng tif file location
        print('This is not implemented yet - assuming rg offsets not found for pair '+pair)

    #if gacoscorr:
    #    gacoscorrfile = os.path.join(tmpgendir,'gacos.tif')
    #    try:
    #        gacoscorrfile = make_gacos_ifg(frame, pair, gacoscorrfile)
    #    except:
    #        print('error processing gacos data for pair '+pair)
    #        gacoscorrfile = False
    #else:
    #    gacoscorrfile = False
    #
    #if gacoscorrfile:
    #    print('GACOS data found, using to improve unwrapping')
        #ingacos = xr.open_dataset(gacoscorrfile)
    #    try:
    #        ingacos = load_tif2xr(gacoscorrfile)
    #        ifg['gacos'] = ifg.pha
            #if dolocal:
            #    ifg['gacos'] = ingacos.interp_like(ifg['gacos'] ,method='nearest')
            #else:
            #    try:
            #        ifg['gacos'].values = ingacos.values
            #    except:
            #        ifg['gacos'] = ingacos.interp_like(ifg['gacos'] ,method='nearest')
        #except:
        #    print('error reading gacos correction, continuing without it')
        #    gacoscorr = False
    #else:
    #    gacoscorr = False
    
    if smooth and goldstein:
        print('warning, both smooth and goldstein filter set - turning off goldstein filer. you may use goldstein+lowpass')
        goldstein = False
    
    ifg_ml = process_ifg_core(ifg, 
        ml = ml, fillby = fillby, thres = thres, smooth = smooth, lowpass = lowpass, goldstein = goldstein, specmag = specmag,
        defomax = defomax, hgtcorr = hgtcorr, gacoscorr = gacoscorr, pre_detrend = pre_detrend, use_gamma = use_gamma,
        cliparea_geo = cliparea_geo, outtif = outtif, prevest = prevest, prev_ramp = prev_ramp,
        coh2var = coh2var, add_resid = add_resid,  rampit=rampit, subtract_gacos = subtract_gacos,
        extweights = extweights, extweights_mask_threshold = extweights_mask_threshold, keep_coh_debug = keep_coh_debug, keep_coh_px = keep_coh_px, tmpdir = tmpdir, use_tophu = use_tophu)
    
    return ifg_ml

'''
import glob
pairs=glob.glob('2*')
for p in pairs:
    print(p)
    phatif=os.path.join(p,p+'.geo.diff_pha.tif')
    cohtif=os.path.join(p,p+'.geo.cc.tif')
    outtif=os.path.join(p,p+'.geo.unw.tif')
    b=process_ifg_pair(phatif, cohtif, procdir = os.getcwd(), ml = 1, fillby = 'nearest', 
        thres = 0.3, smooth = False, lowpass = True, goldstein = True, specmag = True, defomax = 0.6, hgtcorr = False, outtif=outtif, gacoscorr = False)

'''



def process_ifg_pair(phatif, cohtif, procpairdir = os.getcwd(), landmask_tif = None, magtif = None,
        ml = 10, fillby = 'gauss', thres = 0.2, cascade = False, 
        smooth = False, lowpass = False, goldstein = True, specmag = False, spatialmask_km = 2.0,
        defomax = 0.6, frame = '', hgtcorr = False, gacoscorr = True, pre_detrend = True,
        cliparea_geo = None, outtif = None, prevest = None, prev_ramp = None,
        coh2var = False, add_resid = True,  rampit=False, subtract_gacos = False,
        extweights = None, keep_coh_debug = True, keep_coh_px = 0.25, use_gamma = False, use_tophu = False):
    """Process pair data from their geotiffs (phase and coherence)
    Args:
        phatif (string): path to the input wrapped interferogram geotiff (recommended unfiltered version)
        cohtif (string): path to the input coherence geotiff
        procdir (string): path to processing directory (here, this will create subdirectory of *pair* and use this to generate result)
        
        ml (int): multilooking factor used to reduce the interferogram in lon/lat
        fillby (string): algorithm to fill gaps. use one of values: ``'gauss'``, ``'nearest'``, ``'none'`` (where ``'none'`` would only fill NaNs by zeroes)
        thres (float): threshold between 0-1 for coherence (or a coherence-like measure if using either goldstein or (gaussian) smooth filter); higher number - more is masked prior to unwrapping
        cascade (boolean): whether to use the multiscale/cascade approach
        
        smooth (boolean): switch to use extra Gaussian filtering for 2-pass unwrapping (not recommended anymore)
        lowpass (boolean): additional large-window Gaussian low-pass filtering (recommended to use)
        goldstein (boolean): use Goldstein filter (recommended to use, but might slow down the procedure)
        specmag (boolean): use spectral magnitude of the Goldstein filter (if it is on) as an experimental measure of coherence
        defomax (float): parameter to snaphu for maximum deformation in rad per 2pi cycle (DEFOMAX_CYCLE)
        spatialmask_km (float): removing small clusters of pixels below spatialmask_km**2 - set 0 to disable (and keep random pixels with 'coherence by luck')

        frame (str): used only for hgtcorr and gacoscorr. works only within LiCSAR system
        hgtcorr (boolean): switch to perform correction for height-phase correlation
        gacoscorr (boolean): switch to apply GACOS corrections (if detected)
        pre_detrend (boolean): switch to apply detrending on wrapped phase to support unwrapping
        
        cliparea_geo (string or None): use GMT/LiCSBAS string to identify area to clip, in geo-coordinates, as ``'lon1/lon2/lat1/lat2'``
        outtif (string or None): path to geotiff file to export result to.
        prevest (xarray.DataArray or None): a previous rough estimate to be used by snaphu as the ESTFILE
        prev_ramp (xarray.DataArray or None): a previous estimate or a ramp that will be removed prior to unwrapping (and added back)
        
        coh2var (boolean): convert coherence to variance for weighting. now used wrongly, for experimentation - please avoid
        add_resid (boolean): switch to add back residuals from spatially filtered unwrapping (makes sense if smooth is ON)
        rampit (boolean): perform an extra strong gaussian filter to get a very rough unwrapping result. basically a longwave signal ramp. used by cascade approach
        subtract_gacos (boolean): switch whether to return the interferograms with GACOS being subtracted (by default, GACOS is used only to support unwrapping and would be added back)
        
        extweights (np.ndarray): external weights, e.g. amplitude stability or coherence ratio (or another array) to be used for weighting the phase instead of the original coherence
        keep_coh_debug (boolean): only in combination with use_coh_stab or use_amp_stab - whether or not to keep original (downsampled) ifg coherence after using the amp/coh_stab to weight the phase during multilooking
        keep_coh_px (float or None): threshold for coherence upon which pixels would be unmasked (default: 0.25, use None or False to not add back coherent pixels). Practically, we mask based on consistence and then unmask coherent pixels.
    
    Returns:
        xarray.Dataset: unwrapped multilooked interferogram with additional layers
    """
    try:
        ifg = load_from_tifs(phatif, cohtif, magtif = magtif, landmask_tif = landmask_tif) #, cliparea_geo = cliparea_geo) # do not clip here, it will be done later!
    except:
        print('error in loading data')
        return False
    # prepare tmp dir structure
    if not os.path.exists(procpairdir):
        os.mkdir(procpairdir)
    tmpdir = os.path.join(procpairdir,'tmp_unwrap','temp_'+str(ml))
    if not os.path.exists(os.path.join(procpairdir,'tmp_unwrap')):
        os.mkdir(os.path.join(procpairdir,'tmp_unwrap'))
    if not os.path.exists(tmpdir):
        os.mkdir(tmpdir)
    # overcoming issues:
    pair = procpairdir.split('/')[-1]
    if gacoscorr and ('_' in pair):
        gacosdiff = make_gacos_correction(frame,pair,dolocal = True)
        if not type(gacosdiff) == type(False):
            print('GACOS data found, using to improve unwrapping')
            ifg['gacos'] = ifg.pha
            ifg['gacos'] = gacosdiff.interp_like(ifg['gacos'] ,method='nearest')
            gacosdiff = None
        else:
            gacoscorr = False
    else:
        gacoscorr = False
        hgtcorr = False
    #
    #if frame != '':
    #    if os.path.exists(os.path.join(os.environ['LiCSAR_public']), str(int(frame[:3])), frame):
    #        print('WARNING - check for gacos/hgt not implemented in this function yet - TODO')
    # else: not ready now for gacos or hgt correlation
    #
    if not cascade:
        ifg_ml = process_ifg_core(ifg, 
            ml = ml, fillby = fillby, thres = thres, smooth = smooth, lowpass = lowpass, goldstein = goldstein, specmag = specmag,
            defomax = defomax, hgtcorr = hgtcorr, gacoscorr = gacoscorr, pre_detrend = pre_detrend,
            cliparea_geo = cliparea_geo, outtif = outtif, prevest = prevest, prev_ramp = prev_ramp,
            coh2var = coh2var, add_resid = add_resid,  rampit=rampit, subtract_gacos = subtract_gacos,
            extweights = extweights, keep_coh_debug = keep_coh_debug, keep_coh_px = keep_coh_px,
            tmpdir = tmpdir, use_gamma = use_gamma, spatialmask_km = spatialmask_km, use_tophu = use_tophu)
    else:
        print('performing 1 step cascade')
        if ml < 5:
            ml10 = 10
        else:
            ml10 = 20
        # ml10=10*ml
        ifg_ml10 = process_ifg_core(ifg, 
            ml = ml10, fillby = fillby, thres = 0.3, smooth = True, lowpass = lowpass,
            goldstein = False, specmag = False,
            defomax = 0, hgtcorr = hgtcorr, gacoscorr = gacoscorr, pre_detrend = pre_detrend,
            cliparea_geo = cliparea_geo, outtif = None, prevest = prevest, prev_ramp = prev_ramp,
            coh2var = coh2var, add_resid = False,  rampit=True, subtract_gacos = False,
            extweights = extweights, keep_coh_debug = keep_coh_debug, keep_coh_px = keep_coh_px,
            tmpdir = tmpdir, use_gamma = use_gamma, spatialmask_km = spatialmask_km)
        ifg_ml = process_ifg_core(ifg, 
            ml = ml, fillby = fillby, thres = thres, smooth = smooth, lowpass = lowpass, goldstein = goldstein, specmag = specmag,
            defomax = defomax, hgtcorr = False, gacoscorr = gacoscorr, pre_detrend = pre_detrend,
            cliparea_geo = cliparea_geo, outtif = outtif, prevest = prevest, prev_ramp = ifg_ml10['unw'],
            coh2var = coh2var, add_resid = True,  rampit=rampit, subtract_gacos = subtract_gacos,
            extweights = extweights, keep_coh_debug = keep_coh_debug, keep_coh_px = keep_coh_px,
            tmpdir = tmpdir, use_gamma = use_gamma, spatialmask_km = spatialmask_km, use_tophu = use_tophu)
        ifg_ml10 = 0
    return ifg_ml


def process_ifg_core(ifg, tmpdir = os.getcwd(), 
        ml = 10, fillby = 'nearest', thres = 0.35, smooth = False, lowpass = False,
        goldstein = True, specmag = True,
        defomax = 0.6, hgtcorr = False, gacoscorr = True, pre_detrend = True,
        cliparea_geo = None, outtif = None, prevest = None, prev_ramp = None,
        coh2var = False, add_resid = True,  rampit=False, subtract_gacos = False,
        extweights = None, extweights_mask_threshold = 0.25, keep_coh_debug = True,
        use_gamma = False, keep_coh_px = 0.25,
        spatialmask_km = 2.0, snaphu_init = 'MCF', use_tophu = False):
    """Core ifg unwrapping procedure
    Note: tmpdir should be place for unneeded products (please keep unique per pair)
    """
    if use_tophu and not goldstein:
        print('WARNING: tophu is currently integrated with the goldstein/ADF filter path (LiCSBAS default: --filter gold or adf). Falling back to snaphu for this pair.')
        use_tophu = False
    #if goldstein:
    #    # let's check and replace goldstein for the gamma's version if available
    #    use_gamma = True
    # gauss_seidel is too slow, thus use only with some multilooking, e.g. 5 at least:
    use_pyinterp = HAS_PYINTERP and ml >= 5
    if use_gamma and goldstein:
        # check for gamma commands
        if os.system('which adf2 >/dev/null 2>/dev/null') != 0:
            print('Warning: GAMMA SW not found, not using GAMMA ADF for filtering')
            use_gamma = False
        else:
            if thres == 0.35:
                thres = 0.5  # just setting different default threshold for ADF2 outputs
    if (type(extweights) == type(None)):
        extweights_mask_threshold = None
    # masking by coherence if we do not use multilooking - here the coherence corresponds to reality
    tmpunwdir = os.path.join(tmpdir,'temp_unw') # do not create this as it will be done in unwrap_np
    if not os.path.exists(tmpdir):
        os.mkdir(tmpdir)
    if ml == 1:
        cohthres = 0.15
    else:
        # if multilooked, we may get some signal also in low coh areas. thus:
        cohthres = 0.05
    ifg['mask'] = ifg['mask'] * ifg['mask'].where(ifg['coh'] < cohthres).fillna(1)
    if hgtcorr:
        if not 'hgt' in ifg:
            print('ERROR in importing heights!')
            hgtcorr = False
    # now doing multilooking, using coh as mag...
    #make complex from coh and pha
    ifg['cpx'] = ifg.coh.copy()
    if coh2var:
        coh = ifg['coh']
        if type(extweights) != type(None):
            # use extweights for better weights - and calculate variance out of this
            coh.values = extweights # extweights must be np.ndarray, not xr.DataArray!
        #
        # if this is better, i will change it and have it fixed
        extweights = (2*coh.values**2)/(1-coh.values**2)
    if type(extweights) != type(None):
        print('applying external weights - experimental.')
        ifg['cpx'].values = magpha2RI_array(extweights, ifg.pha.values)
        if type(extweights_mask_threshold) != type(None):
            print('masking using the ext. weights threshold of '+str(extweights_mask_threshold))
            ifg['mask'] = ifg['mask'] * ifg['mask'].where(extweights > extweights_mask_threshold).fillna(0)  # extweights should be np.ndarray or with same coords as ifg.mask
    else:
        if 'mag' in ifg:
            ifg['cpx'].values = magpha2RI_array(ifg.mag.values, ifg.pha.values)
        else:
            print('magnitude not found, using coherence for weighting during multilook')
            ifg['cpx'].values = magpha2RI_array(ifg.coh.values, ifg.pha.values)
    #fixing difference in xarray version...
    if 'lat' not in ifg.coords:
        print('warning - perhaps old xarray version - trying anyway')
        ifg = ifg.rename_dims({'x':'lon','y':'lat'})
    # now crop if needed:
    if cliparea_geo:
        '''
        minclipx, maxclipx, minclipy, maxclipy = cliparea_geo.split('/')
        minclipx, maxclipx, minclipy, maxclipy = float(minclipx), float(maxclipx), float(minclipy), float(maxclipy)
        if minclipy > maxclipy:
            print('you switched min max in crop coordinates (latitude). fixing')
            tmpcl = minclipy
            minclipy=maxclipy
            maxclipy=tmpcl
        if minclipx > maxclipx:
            print('you switched min max in crop coordinates (longitude). fixing')
            tmpcl = minclipx
            minclipx=maxclipx
            maxclipx=tmpcl
        # now will clip it - lat is opposite-sorted, so need to slice from max to min in y ... plus 10 (or just.. ml factor) pixels on all sides
        resdeg = get_resolution(ifg, in_m=False)
        ifg = ifg.sel(lon=slice(minclipx-ml*resdeg, maxclipx+ml*resdeg), lat=slice(maxclipy+ml*resdeg, minclipy-ml*resdeg))
        '''
        ifg = clip_xr(ifg, cliparea_geo, pxborder=ml)
        # not the best here, as pixels might get slightly shifted, but perhaps not that big deal (anyway prev_ramp is 'blurred')
        if not type(prev_ramp) == type(None):
            prev_ramp = clip_xr(prev_ramp, cliparea_geo, pxborder=ml)
            #prev_ramp = prev_ramp.sel(lon=slice(minclipx-ml*resdeg, maxclipx+ml*resdeg), lat=slice(maxclipy+ml*resdeg, minclipy-ml*resdeg))
    #WARNING - ONLY THIS FUNCTION HAS GACOS INCLUDED NOW! (and heights fix!!!)
    # resultant 'pha' is after the removal of the 'toremove' (unw) phase
    if type(prevest) != type(None):
        if goldstein:
            print('experimental - prevest will be first removed, not directly sent to snaphu - results might differ')
            if type(prev_ramp) != type(None):
                print('WARNING: prev_ramp is also set. will NOT use prevest at all')
            else:
                prev_ramp = prevest
    if extweights_mask_threshold:
        # good trick for masking the multilooked data. tested on ML=5
        thres_pxcount = ml
    else:
        thres_pxcount = None
    ifg_ml = multilook_normalised(ifg, ml, tmpdir = tmpdir, hgtcorr = hgtcorr,
                                  thres_pxcount = thres_pxcount, pre_detrend = pre_detrend, prev_ramp = prev_ramp, keep_coh_debug = keep_coh_debug)
    width = len(ifg_ml.lon)
    length = len(ifg_ml.lat)
    if lowpass:
        # let's do longwave filtering:
        ifg_ml = lowpass_gauss(ifg_ml, thres=0.35, use_gold = False, procdir = tmpdir)
    #update the origpha to keep state before filtering
    ifg_ml['origpha'] = ifg_ml.pha.copy(deep=True)
    if goldstein:
        # this line waits for super-truper improvement - as the spectral magnitude could be used as quality measure! i think..
        # but i have to skip it for now
        #ifg_ml['filtpha'], specmag = goldstein_filter_xr(ifg_ml.pha, blocklen=16, alpha=0.8, nproc=1, returncoh=False)
        #get mask from specmag:
        # sp=np.log10(specmag.values)
        # sp[sp<0]=0
        # sp[sp>1]=1
        # spmask=sp>thres # try 0.25
        if use_gamma:
            print('filtering by gammas ADF')
            try:
                tmpadfdir = os.path.join(tmpdir, 'temp_adf')  # do not create this as it will be done in unwrap_np
                if not os.path.exists(tmpadfdir):
                    os.mkdir(tmpadfdir)
                #ifg_ml['filtpha'] = ifg_ml['pha']
                print('debug: trying adf with blocklen 32, alpha 0.5 - previous attempt with blocklen 16 was TERRIBLE')
                ifg_ml['filtpha'], sp = adf_filter_xr(ifg_ml.pha, ifg_ml.coh, tempadfdir = tmpadfdir, blocklen=32) #, alpha=0.8)
                try:
                    shutil.rmtree(tmpadfdir)
                except:
                    print('WARNING, could not clean following temporary folder:')
                    print(tmpadfdir)
            except:
                print('this did not work')
                use_gamma = False
        if not use_gamma:
            print('filtering by custom-written goldstein filter (needs optimizing)')
            ifg_ml['filtpha'], sp = goldstein_filter_xr(ifg_ml.pha, blocklen=16, alpha=0.8, nproc=1, returncoh=False) #(not specmag))
        #if ml == 1:
        #    print('with ML1, we need to use original coherence for masking')
        #    ifg_ml['gold_coh'] = ifg_ml['coh']
        #    sp = ifg_ml['coh']
        #else:
        #    ifg_ml['gold_coh']=sp
        ifg_ml['gold_coh'] = ifg_ml['coh'].copy()
        sp=sp.values
        sp[sp > 1] = 1  # should not happen, but just in case...
        sp[sp < 0] = 0
        ifg_ml['gold_coh'].values = sp
        #sp=sp.fillna(0).values
        '''
        if specmag:
            #sp = np.log10(sp)
            sp[sp > 1] = 1
            sp[sp < 0] = 0
            # now improve the corr weights with using the coh from phasediff
            phadiff = A.origpha.copy()
            phadiff.values = wrap2phase(A.origpha - B[0])
            phadiff.values = coh_from_phadiff(phadiff.values)
            phadiff = phadiff.fillna(0)
            phadiff = phadiff * B[1]
        ifg_ml['gold_coh'].values=sp
        '''
        # this is just to have the masked pixels zeroes...
        ifg_ml['gold_coh']=ifg_ml['gold_coh']*ifg_ml['mask']
        if specmag:
            sp=ifg_ml['gold_coh'].values
        else:
            sp = ifg_ml['coh'].values
        spmask=sp>thres
        if spatialmask_km > 0:
            # and remove islands - let's keep the 2x2 km islands...
            npa=spmask*1.0
            npa[npa==0]=np.nan
            # lenthres = 2000  # m
            lenthres = spatialmask_km * 1000
            mlres = get_resolution(ifg_ml, in_m=True)
            # ok, but we can trust clusters of maxpx pixels..
            maxpx = 16 * 16
            pixels = int(round(lenthres / mlres))
            pixelsno = min(pixels ** 2, maxpx)
            if type(extweights) == type(None):
                spmask=remove_islands(npa, pixelsno)
        #delta = np.angle(np.exp(1j*(ifg_ml['filtpha'] - ifg_ml['pha'])))
        #mask = np.abs(delta<1)*1
        ifg_ml['mask_filt'] = ifg_ml['mask_extent']
        #ifg_ml['mask_filt'].values=mask
        ifg_ml['mask_filt'].values=spmask.astype(np.int8)
        ifg_ml['mask_full']=ifg_ml['mask_filt']*ifg_ml['mask_extent']*ifg_ml['mask']
        # need to properly assess variance (or coherence-like measure) - but cannot use gaussian!
        #tofillpha = ifg_ml.filtpha.where(ifg_ml.mask_filt.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
        #ifg_ml['pha'].values = interpolate_nans(tofillpha.values, method='nearest')
        # no gapfilling here! but then it gets wrong... so.. gapfilling:
        print('gapfilling')
        tofillpha = ifg_ml.filtpha.where(ifg_ml.mask_full.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
        if fillby == 'gauss':
            if use_pyinterp:
                pha2unw = interpolate_nans_pyinterp_phase(tofillpha)
            else:
                pha2unw = gaussfill(tofillpha, postfilter = False)
            cpx = pha2cpx(pha2unw.values)
        elif fillby == 'nearest':
            if 'lat' not in tofillpha.dims:
                pha2unw = interpolate_nans(tofillpha.values, method='nearest')   # this takes 2 min 24 s for ml1 -- but will keep it anyway, as rio needs coord sys
                cpx = pha2cpx(pha2unw)
            else:
                #pha2unw = interpolate_nans(tofillpha.values, method='nearest')
                # just some extra prep, for rioxarray (makes things bit faster!):
                tofillpha = tofillpha.rio.write_nodata(np.nan)
                tofillpha = tofillpha.rio.set_spatial_dims(x_dim='lon', y_dim='lat')
                try:
                    pha2unw = tofillpha.rio.interpolate_na(method='nearest')  # this takes 2 min 3 s for ml1 - UPDATED rio: now we can choose value of nan
                    cpx = pha2cpx(pha2unw.values)
                except:
                    print('error in rio interpolate - maybe no coord sys set? doing the bit longer way')
                    pha2unw = interpolate_nans(tofillpha.values, method='nearest')   # this takes 2 min 24 s for ml1 -- but will keep it anyway, as rio needs coord sys
                    cpx = pha2cpx(pha2unw)
        else:
            # assuming fillby='none'
            print('filling phase nans by zeroes')
            cpx = pha2cpx((pha2unw-pha2unw.median()).fillna(0).values)
        #coh = sp  # actually ,let's use the phasediff if we use specmag...
        if not specmag:
            #phadiff=wrap2phase((ifg_ml['filtpha']-ifg_ml['pha']).values)
            #coh = coh_from_phadiff(phadiff, 3)
            coh = ifg_ml['coh'].values
            coh[np.isnan(coh)] = 0
        else:
            coh = sp
        mask=ifg_ml['mask_full'].fillna(0).values
        print('unwrapping filtered phase')
        #print('debug:')
        #print(type(cpx))
        #print(type(coh))
        #print(type(mask))
        print('2025/08: avoiding use of mask in snaphu - results in real bad estimates..')
        #unw,conncomp =unwrap_np(cpx,coh,defomax=defomax,tmpdir=tmpunwdir,mask=mask,conncomp=True, deltemp=True)
        if use_tophu:
            # cascade/unwrapper: tophu (Caltech multi-scale framework, https://tophu.readthedocs.io),
            # operating on the fully prepared (clipped, GACOS-corrected, filtered, gap-filled) phase
            print('unwrapping by tophu (multi-scale framework)')
            tophuout = unwrap_with_tophu(cpx, coh, ifg_ml.lon, ifg_ml.lat, nlooks = ml*ml, tmpdir = tmpdir)
            if tophuout is None:
                print('tophu unwrapping failed - no result for this pair (see message above)')
                return False
            unw, conncomp = tophuout
        else:
            unw, conncomp = unwrap_np(cpx, coh, defomax=defomax, tmpdir=tmpunwdir, conncomp=True, deltemp=True)
        ifg_ml['unw']=ifg_ml['pha']
        ifg_ml['conncomp'] = ifg_ml['pha']
        ifg_ml['conncomp'].values = conncomp
        ifg_ml.unw.values=unw
        #ifg_ml['pha']=ifg_ml['filtpha']
        if (not rampit) and add_resid and not use_tophu:  # 2026-07: tophu performs its own coarse->fine refinement; the extra snaphu residual pass would double-count
            # add residuals, using orig coh
            print('unwrapping residuals')
            cpx=pha2cpx(wrap2phase((ifg_ml['origpha'] - ifg_ml['filtpha']).fillna(0).values)) # fillna probably not needed
            coh=ifg_ml.coh.fillna(0.001).values
            # unw=unwrap_np(cpx,coh,defomax=0,tmpdir=tmpunwdir,mask=mask,deltemp=True)
            unw = unwrap_np(cpx, coh, defomax=1.2, tmpdir=tmpunwdir, deltemp=True)
            unw = unw * ifg_ml.mask_full.values
            unw[unw == 0] = np.nan
            # 2022-07-28: seems not good idea to correct by median...
            #nanmed = np.nanmedian(unw)
            #unw = unw - nanmed
            ifg_ml.unw.values=ifg_ml.unw.values+unw
        ifg_ml['unw'] = ifg_ml['unw'] * ifg_ml['mask_full']
        # so now we have it all done - let's return origpha from pre-filt state
        ifg_ml['pha']=ifg_ml['origpha']
    else:
        if smooth:
            # now let's do the old way (not really recommended anymore, as the gaussian would not follow the phase gradient as fine as goldstein filter..
            # if not, do the original 'smooth' approach, just to get proper mask
            #print('finally, filter using (adapted) gauss filter')
            if ml > 2 and not extweights_mask_threshold:
                calc_coh_from_delta = True  # we don't really want to mask too much if we use ampstab for masking
            else:
                # that part takes ages and it is not that big improvement..
                calc_coh_from_delta = False
            # testing - let's just skip this attempt...
            calc_coh_from_delta = False
            # calculate gauss_coh, as a measure of spatial consistence
            # ok, but let's have the radius of Gaussian kernel tightier - just 10x10 pixels, i.e.
            radius = 5*get_resolution(ifg_ml)
            ifg_ml = filter_ifg_ml(ifg_ml, calc_coh_from_delta = calc_coh_from_delta, radius = radius)
            ifg_ml['consistence'] = ifg_ml['gauss_coh'].copy()
        else:
            ifg_ml['consistence'] = ifg_ml['coh']
        # mask_gauss = (ifg_ml.consistence > thres)*1
        # but the consistence is still not desirable noise measure... reverting to the coherence estimate - also not perfect - TODO ....
        mask_gauss = (ifg_ml.coh > thres) * 1
        if keep_coh_px:
            #return (unmask) pixels that have coh > keep_coh_px (default=0.25)
            mask_gauss.values[mask_gauss.values == 0] = 1*(ifg_ml.coh > keep_coh_px).values[mask_gauss.values == 0]
        ifg_ml['mask_coh'] = mask_gauss.fillna(0)
        ifg_ml['mask_full'] = ifg_ml['mask_coh']
        if type(extweights) == type(None):
            if spatialmask_km > 0:
                # additionally remove islands of size smaller than... 
                #lenthres = 2000 # m
                lenthres = spatialmask_km*1000
                mlres = get_resolution(ifg_ml, in_m=True)
                maxpx = 8*8
                pixels = int(round(lenthres / mlres))
                pixelsno = min(pixels ** 2, maxpx)
                # or scale it just in pixels, so 7x7 px^2 area
                #pixelsno = 7*7
                npa = ifg_ml['mask_coh'].where(ifg_ml['mask_coh']==1).where(ifg_ml['mask']==1).values
                ifg_ml['mask_full'].values = remove_islands(npa, pixelsno)
        ifg_ml['mask_full'] = ifg_ml['mask_full'].fillna(0).astype(np.int8)
        #ifg_ml['mask_coh'] = ifg_ml['mask'].where(ifg_ml.gauss_coh > thres).where(ifg_ml.coh > thres).fillna(0)
    #if lowpass:
        # let's do longwave filtering also:
        #ifg_ml = lowpass_gauss(ifg_ml)
    #try without modal filter..
    #ifg_ml = filter_mask_modal(ifg_ml, 'mask_coh', 'mask_coh', 8)
    print('interpolate coh-based masked areas of gauss pha')
    #tofillpha = ifg_ml.pha.fillna(0).where(ifg_ml.mask_coh.where(ifg_ml.mask == 1).fillna(1) == 1)
    if fillby == 'gauss':
        # keep smooth always on - much better...
        if smooth and not lowpass:
            ifg_ml['pha'] = ifg_ml.gauss_pha
        tofillpha = ifg_ml.pha.where(ifg_ml.mask_full.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
        if use_pyinterp:
            pha2unw = interpolate_nans_pyinterp_phase(tofillpha)
        else:
            pha2unw = gaussfill(tofillpha, postfilter = False)
        ifg_ml['pha'] = pha2unw
        '''
        #cpx = pha2cpx(pha2unw.values)
        #trying astropy approach now:
        print('filling through Gaussian kernel')
        kernel = Gaussian2DKernel(x_stddev=2)
        # create a "fixed" image with NaNs replaced by interpolated values
        #tempar_mag1 = np.ones_like(ifg_ml.pha)
        #cpxarr = magpha2RI_array(tempar_mag1, ifg_ml.pha.fillna(0).values)
        #cpxarr = magpha2RI_array(tempar_mag1, ifg_ml.pha.values)
        #ifg_ml['cpx_tofill'] = ifg['cpx']
        #ifg_ml['cpx_tofill'].values = cpxarr
        ifg_ml['cpx_tofill'] = pha2cpx(ifg_ml['pha'])
        # using only extent - avoiding landmask as rivers would have problems
        #tofill = ifg_ml['cpx_tofill'].where(ifg_ml.mask_coh.where(ifg_ml.mask == 1).fillna(1) == 1)
        #tofill = ifg_ml['cpx_tofill'].where(ifg_ml.mask_coh.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
        # or not... let's mask fully
        i = 1
        tofill = ifg_ml['cpx_tofill'].where(ifg_ml.mask_full.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
        tofillR = np.real(tofill)
        tofillI = np.imag(tofill)
        filledR = interpolate_replace_nans(tofillR.values, kernel)
        filledI = interpolate_replace_nans(tofillI.values, kernel)
        ifg_ml['pha'].values = np.angle(filledR + 1j*filledI)
        print('gapfilling')
        tofillpha = ifg_ml.pha.where(ifg_ml.mask_full.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
        
        #sometimes the whole area is not within gauss kernel
        while np.max(np.isnan(ifg_ml['pha'].values)):
            i = i+1
            print('gapfilling iteration '+str(i))
            if i>3:
                # no need to add more heavy iterations
                print('filling by nearest neighbours')
                #tofillpha = ifg_ml.pha.where(ifg_ml.mask_coh.where(ifg_ml.mask == 1).fillna(1) == 1)
                #tofillpha = ifg_ml.pha.where(ifg_ml.mask_full.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
                ifg_ml['pha'].values = interpolate_nans(ifg_ml['pha'].values, method='nearest')
            else:
                #cpxarr = magpha2RI_array(tempar_mag1, ifg_ml.pha.values)
                ifg_ml['cpx_tofill'] = pha2cpx(ifg_ml['pha']) #.values = cpxarr
                tofill = ifg_ml['cpx_tofill']
                tofillR = np.real(tofill)
                tofillI = np.imag(tofill)
                filledR = interpolate_replace_nans(tofillR.values, kernel)
                filledI = interpolate_replace_nans(tofillI.values, kernel)
                ifg_ml['pha'].values = np.angle(filledR + 1j*filledI)
        '''
        #sometimes the whole area is not within gauss kernel - use NN for that:
        #if np.max(np.isnan(ifg_ml['pha'].values)):
        #    # no, this would be too far. using only filling by zero
        #    ifg_ml['pha'] = ifg_ml['pha'].fillna(0)
        #    #ifg_ml['pha'].values = interpolate_nans(ifg_ml['pha'].values, method='nearest')
        #ifg_ml.pha.fillna(0).where(ifg_ml.mask_coh.where(ifg_ml.mask == 1).fillna(1) == 1)
        #ifg_ml['pha'].values = interpolate_replace_nans(tofillpha.values, kernel)
    elif fillby == 'none':
        print('skipping any nan filling')
        if smooth and not lowpass:
            ifg_ml['pha'] = ifg_ml.gauss_pha
    else:
        print('filling by nearest neighbours')
        if smooth and not lowpass:
            ifg_ml['pha'] = ifg_ml.gauss_pha
        #tofillpha = ifg_ml.pha.fillna(0).where(ifg_ml.mask_coh.where(ifg_ml.mask == 1).fillna(1) == 1)
        #tofillpha = ifg_ml.pha.fillna(0).where(ifg_ml.mask_coh.where(ifg_ml.mask == 1).fillna(1) == 1)
        tofillpha = ifg_ml.pha.where(ifg_ml.mask_full.where(ifg_ml.mask_extent == 1).fillna(1) == 1)
        ifg_ml['pha'].values = interpolate_nans(tofillpha.values, method='nearest')
        #ifg_ml['gauss_pha'] = ifg_ml['gauss_pha'].fillna(0)
    #print('debug: now pha is fine-filled layer but with some noise at edges - why is that? not resolved. so adding one extra gauss filter')
    # ok, i see some high freq signal is still there.. so filtering once more (should also help after the nan filling)
    if smooth and fillby == 'gauss':
        #ifg_ml = filter_ifg_ml(ifg_ml)
        # 2022/07: adding strong filter, say radius 1.5 km ... or... rather 15 pixels - this way it should be relatively long-wave signal
        # actually i prepared 'low-pass' solution, so keep it calm... and also change it to Goldstein!
        #radius = 15*get_resolution(ifg_ml)
        radius = 5*get_resolution(ifg_ml)
        print('an extra Gaussian smoothing here, of '+str(int(radius))+' m radius')
        #ifg_ml = filter_ifg_ml(ifg_ml, radius = 1500)
        ifg_ml = filter_ifg_ml(ifg_ml, radius = radius)
        ifg_ml['pha'] = ifg_ml['gauss_pha']
    #
    # i did unw before...
    if not goldstein:
        #exporting for snaphu
        #normalise mag from the final pha
        #tempar_mag1 = np.ones_like(ifg_ml.pha)
        #cpxarr = magpha2RI_array(tempar_mag1, ifg_ml.pha.fillna(0).values) #no need to fillna, but just in case...
        ifg_ml['gauss_cpx'] = pha2cpx(ifg_ml['pha'])
        #ifg_ml['gauss_cpx'].values = cpxarr
        print('unwrapping by snaphu')
        binmask= os.path.join(tmpdir,'gaussmask.bin')
        #bincoh = os.path.join(tmpdir,'gausscoh.bin')
        bincoh = os.path.join(tmpdir,'coh.bin')
        #binR = os.path.join(tmpdir,'gaussR.bin')
        #binI = os.path.join(tmpdir,'gaussI.bin')
        binCPX = os.path.join(tmpdir,'cpxgaussifg.bin')
        outunwbin = os.path.join(tmpdir,'gaussunwrapped.bin')
        #print('exporting to bin files')
        #ifg_ml.mask_coh.fillna(0).values.astype(np.byte).tofile(binmask)
        # full masking may be too much for snaphu here:
        #ifg_ml.mask_full.fillna(0).values.astype(np.byte).tofile(binmask)
        ifg_ml.mask.fillna(0).values.astype(np.byte).tofile(binmask)
        #ifg_ml.gauss_coh.fillna(0.001).values.astype(np.float32).tofile(bincoh)
        # we should use the orig coh for weights... and perhaps very low coh values instead of 0
        ifg_ml.coh.fillna(0.001).values.astype(np.float32).tofile(bincoh)
        r = np.real(ifg_ml.gauss_cpx).astype(np.float32).fillna(0).values #.tofile(binR)
        i = np.imag(ifg_ml.gauss_cpx).astype(np.float32).fillna(0).values #.tofile(binI)
        RI2cpx(r, i, binCPX)
        #unwrapping itself
        if type(prevest) != type(None):
            #resizing previous ML step and using to unwrap
            bin_pre = os.path.join(tmpdir,'prevest.bin')
            bin_est = os.path.join(tmpdir,'prevest.rescaled.bin')
            bin_pre_remove = os.path.join(tmpdir,'prevest.rescaled.remove.bin')
            #binI_pre = os.path.join(tmpdir,'prevest.I.bin')
            # that is not the best we can do - need to change it
            ######## oh and actually, i will NOT FILTER PREVEST! (do it before if needed)
            print('using prevest. not filtering prevest.')
            #kernel = Gaussian2DKernel(x_stddev=2)
            #prevest.values = interpolate_replace_nans(prevest.where(prevest != 0).values, kernel)
            #prevest.values = interpolate_replace_nans(prevest.values, kernel)
            # let's interpolate the (smaller?) prevest to ifg_ml shape
            prevest = prevest.interp_like(ifg_ml, method='linear')
            # in some cases it might still contain nans, so just.. interpolate them... how?:
            if np.max(np.isnan(prevest)):
                #method = 'linear'
                method = 'nearest'
                prevest.values = interpolate_nans(prevest.values, method=method)
            #filling other nans to 0 - this can happen if null regions are too large (larger than the kernel accepts)
            #prevest.astype(np.float32).fillna(0).values.tofile(bin_pre)
            prevest.astype(np.float32).fillna(0).values.tofile(bin_est)
            #width_pre = len(prevest.lon)
            #length_pre = len(prevest.lat)
            #resize_bin(bin_pre, width_pre, length_pre, bin_est, width, length, dtype = np.float32, intertype = cv2.INTER_CUBIC)
            #resize_bin(bin_pre, width_pre, length_pre, bin_est, width, length, dtype = np.float32, intertype = cv2.INTER_LINEAR)
            ifg_ml['toremove'].astype(np.float32).fillna(0).values.tofile(bin_pre_remove)
            # 2023: adding conn comp, but TODO: check if cascade will work ok (rewrite will happen?)
            main_unwrap(binCPX, bincoh, binmask, outunwbin, width, bin_est, bin_pre_remove = bin_pre_remove, defomax = defomax, conncomp=True)
        else:
            #print('unwrapping')
            #main_unwrap(binCPX, bincoh, binmask, outunwbin, width, defomax = defomax, printout=False)
            # 2022-01-14 - avoiding mask here - it does only worse
            #main_unwrap(binCPX, bincoh, None, outunwbin, width, defomax = defomax, printout=False)
            # 2022-04-04 - returning the mask! result is really bad with it, at least at islands!
            # 2023: TODO - see above 'else'
            main_unwrap(binCPX, bincoh, binmask, outunwbin, width, defomax = defomax, conncomp=True, printout=False)
        print('importing snaphu result to ifg_ml')
        binfile = outunwbin
        #toxr = ifg_ml
        daname = 'unw'
        dtype = np.float32
        unw1 = np.fromfile(binfile,dtype=dtype)
        unw1 = unw1.reshape(ifg_ml.pha.shape)
        #unw1 = np.flip(unw1,axis=0)
        ifg_ml[daname] = ifg_ml['pha'] #.copy(deep=True)
        ifg_ml[daname].values = unw1
        # 2023: add also conn comp:
        ccomfile = binfile + '.conncomp'
        if os.path.exists(ccomfile):
            ccom = np.fromfile(ccomfile, dtype=np.uint8)
            ccom = ccom.reshape(ifg_ml.pha.shape)
            ifg_ml['conncomp'] = ifg_ml['pha']
            ifg_ml['conncomp'].values = ccom
        else:
            print('WARNING, connected components file does not exist, but it should')
        #ok, so the gauss-based coh mask is not the best to do... so exporting 'all pixels'
        #ifg_ml[daname] = ifg_ml[daname]*ifg_ml['mask']
        #print('20210722 - testing now - using gauss-based coh mask, ignore the next message:')
        #ifg_ml[daname] = ifg_ml[daname]*ifg_ml['mask_coh']
        #this would do median correction, not doing it now:
        #ifg_ml[daname].values = ifg_ml[daname].values - np.nanmedian(ifg_ml[daname].where(ifg_ml.mask_coh>0).values)
        #ifg_ml[daname] = ifg_ml[daname]*ifg_ml.mask_coh
        #ifg_ml[daname] = ifg_ml[daname]*ifg_ml.mask
        #ifg_ml[daname] = ifg_ml[daname]*ifg_ml['mask_coh']
        ifg_ml[daname] = ifg_ml[daname]*ifg_ml['mask_full']
        #print('unwrap also residuals from the filtered cpx, and add to the final unw - mask only waters..')
        #cpxarr = magpha2RI_array(tempar_mag1, ifg_ml.origpha.fillna(0).where(ifg_ml.mask == 1).values)
        ifg_ml['origcpx'] = pha2cpx(ifg_ml.origpha.fillna(0).where(ifg_ml.mask == 1))
        #ifg_ml['origcpx'] = ifg_ml['gauss_cpx'] #.copy(deep=True)
        #ifg_ml['origcpx'].values = cpxarr
        if add_resid:
            print('unwrapping residuals and adding back to the final unw output')
            # maybe can use this somehow? by yma. i checked and it is correct
            # delta = np.angle(np.exp(np.complex(0+1j)*( np.angle(ifg_filt) - np.angle(ifg_unfilt))))
            # delta = np.angle(np.exp(0+1j)*( np.angle(ifg_filt) - np.angle(ifg_unfilt)))
            # delta = np.angle(np.exp(0+1j)*( pha_filt - pha_unfilt ) )
            # ifg_unw_unfilt = ifg_unw_filt - delta
            ifg_ml['resid_cpx'] = ifg_ml.origcpx * ifg_ml.gauss_cpx.conjugate() #* ifg_ml.mask_full
            incpx = 'resid_cpx'
            #binR = os.path.join(tmpdir,incpx+'.R.bin')
            #binI = os.path.join(tmpdir,incpx+'.I.bin')
            binCPX = os.path.join(tmpdir,incpx+'.cpx.bin')
            outunwbin = os.path.join(tmpdir,incpx+'.unw.bin')
            binfile = outunwbin
            daname = incpx+'.unw'
            #
            r = np.real(ifg_ml[incpx]).astype(np.float32).fillna(0).values #.tofile(binR)
            i = np.imag(ifg_ml[incpx]).astype(np.float32).fillna(0).values #.tofile(binI)
            RI2cpx(r, i, binCPX)
            #main_unwrap(binCPX, bincoh, binmask, outunwbin, width, defomax = defomax/2)
            # ok, just hold the defomax low - discontinuities are not wanted or expected here..or not?
            main_unwrap(binCPX, bincoh, binmask, outunwbin, width, defomax = 0.3, printout = False, snaphu_init = snaphu_init)
            unw1 = np.fromfile(binfile,dtype=dtype)
            unw1 = unw1.reshape(ifg_ml.pha.shape)
            ifg_ml[daname] = ifg_ml['pha'] #.copy()
            ifg_ml[daname].values = unw1
            #ifg_ml[daname] = ifg_ml[daname]*ifg_ml['mask']
            #ifg_ml[daname] = ifg_ml[daname]*ifg_ml['mask_coh']
            # ensure values are correctly surrounded by zeroes - i.e. shifting by points masked away
            # 2022/02 - actually seems weird to me. skipping. also, i added mask binary to update snaphu cost solution..
            #ifg_ml[daname] = ifg_ml[daname] - np.nanmedian(ifg_ml[daname].where(ifg_ml.mask_extent==0).values)
            #ifg_ml[daname] = ifg_ml[daname]*ifg_ml['mask_full']
            #ifg_ml[daname] = ifg_ml[daname] - np.nanmedian(ifg_ml[daname].where(ifg_ml.mask_extent==1).values)
            #ifg_ml[daname] = ifg_ml[daname]*ifg_ml['mask_full']
            #nanmed = np.nanmedian(ifg_ml[daname].where(ifg_ml.mask_coh>0).values)
            nanmed = np.nanmedian(ifg_ml[daname].where(ifg_ml.mask_full>0).values)
            ifg_ml[daname].values = ifg_ml[daname].values - nanmed
            ifg_ml[daname] = ifg_ml[daname]*ifg_ml['mask_full']
            #print('debug - avoiding median correction now, although maybe ok for add_resid: median was {} rad'.format(str(nanmed)))
            #ifg_ml[daname].values = ifg_ml[daname].values - np.nanmedian(ifg_ml[daname].where(ifg_ml.mask_coh>0).values)
            #print('again, masking the final product by gauss coh threshold')
            #ifg_ml[daname] = ifg_ml[daname]*ifg_ml.mask_coh
            #
            #
            #ifg_ml['resid_'].plot()
            #now the unw will have the residual phase added back
            ifg_ml['unw'] = ifg_ml['unw'] + ifg_ml[daname]
    #if gacoscorr:
    #    #we have removed GACOS estimate from unw, now time to add it back!
    #    ifg_ml['unw'] = ifg_ml['unw'] + ifg_ml['gacos']
    # add back what we have removed before..
    ifg_ml['unw'] = ifg_ml['unw'] + ifg_ml['toremove']
    #mask it
    #ifg_ml['unw'] = ifg_ml['unw'].where(ifg_ml.mask>0)
    # ok ok.... let's mask by the gauss mask.. although, can be quite missing lot of areas
    #ifg_ml['unw'] = ifg_ml['unw'].where(ifg_ml.mask_coh>0)
    # hmmm... just to make it nicer...
    #ifg_ml['unw'] = ifg_ml['unw'].where(ifg_ml.mask>0)
    ifg_ml['unw'] = ifg_ml['unw'].where(ifg_ml.mask_full>0)
    # but this may be wrong!
    # 2022-04-04 - ok, but gacos and some other corrections based on model would bring full shift,
    # including the one already inside range offsets during coreg. so we should indeed shift by median:
    # 2022-07-28: seems not good idea to correct by median...
    #ifg_ml['unw'] = ifg_ml['unw'] - ifg_ml['unw'].median()
    if rampit:
        ifg_ml['unw_orig'] = ifg_ml['unw'].copy()
        if HAS_PYINTERP:
            # much better solution!
            ifg_ml['unw'] = interpolate_nans_pyinterp(ifg_ml['unw'])
            ifg_ml['unw'] = ifg_ml['unw'].fillna(0).where(ifg_ml.mask_extent > 0)
        else:
            print('interpolating nans with Gaussian kernel, not using pyinterp that is (much) better..')
            kernel = Gaussian2DKernel(x_stddev=1.5)
            ifg_ml['unw'].values= interpolate_replace_nans(ifg_ml['unw'].values, kernel)
            ifg_ml['unw'].values = filter_nan_gaussian_conserving(ifg_ml['unw'].values, sigma=2, trunc=4)
            ifg_ml['unw'] = ifg_ml['unw'].fillna(0).where(ifg_ml.mask_extent>0)
    #else:
    #    ifg_ml['unw'] = ifg_ml['unw'].where(ifg_ml.mask_full>0)
    # finally clip again, without border pixels:
    if cliparea_geo:
        #ifg_ml = ifg_ml.sel(lon=slice(minclipx, maxclipx), lat=slice(maxclipy, minclipy))
        ifg_ml = clip_xr(ifg_ml, cliparea_geo, pxborder=0)
    if add_resid:
        # 2022-04-04 - fixing for final residuals - without unwrapping them - in case the unw had some spatially propagating error
        # BUT ALSO the 'weird vertical lines' sometimes induced after snaphu unwrapping. those lines have, however, values very close to 0, but not 0
        # it generally should not be needed though!
        if 'origpha_noremovals' in ifg_ml:
            residpha = wrap2phase(wrap2phase(ifg_ml['unw'].fillna(0).values) - ifg_ml.origpha_noremovals)
        else:
            #tempar_mag1 = np.ones_like(ifg_ml.pha)
            #cpxarr = magpha2RI_array(tempar_mag1, wrap2phase(ifg_ml['unw'].fillna(0).values))
            #ifg_ml['unwcpx'] = ifg_ml['gauss_cpx']
            #ifg_ml['unwcpx'].values = cpxarr
            ifg_ml['unwcpx'] = pha2cpx(ifg_ml['unw'].fillna(0))
            ifg_ml['resid_final'] = ifg_ml.unwcpx * ifg_ml.origcpx.conjugate() #* ifg_ml.mask_full
            # but ignoring the overall shift as we do the median shifting before
            residpha = np.angle(ifg_ml['resid_final'].where(ifg_ml.mask_full>0))
        # 2022-07-28: seems not good idea to correct by median...
        #medres = np.nanmedian(residpha)
        #residpha = residpha - medres
        # ifg_ml['resid_final'].values = residpha; ifg_ml['resid_final'].plot(); plt.show()
        #print('final check for residuals: their std is '+str(np.nanstd(residpha)))
        # ok, so i assume that unwrapping them would not help anymore, so just adding (actually subtracting due to sign convention) to unw as it is
        ifg_ml['unw'] = ifg_ml['unw'] - residpha
        ifg_ml['unw'] = ifg_ml['unw'].where(ifg_ml.mask_full > 0)
    # now, we may need to save without gacos itself:
    if subtract_gacos:    # so even if we did not use gacos to support unwrapping, we should remove it if subtract_gacos is on. and that's just for loop closures!
        if 'gacos' in ifg_ml:
            ifg_ml['unw'] = ifg_ml['unw'] - ifg_ml['gacos']   # (ifg_ml['gacos'] - ifg_ml['gacos'].median())    # better not remove median
            ifg_ml['unw'] = ifg_ml['unw'].where(ifg_ml.mask_full>0)
    if outtif:
        #ifg_ml.pha.fillna(0).where(ifg_ml.mask_coh.where(ifg_ml.mask == 1).fillna(1) == 1)
        #ifg_ml['unw'].to_netcdf(outtif+'.nc')
        toexp = ifg_ml['unw'].copy(deep=True)
        export_xr2tif(toexp, outtif)
        #toexp.values = np.flipud(toexp.values)
        # this does not work, probably due to multilooking... yikes
        #ifg_ml['unw'].to_netcdf(outtif+'.nc')
        #rc = os.system('gmt grdconvert -G{0}=gd:GTiff -R{1} {0}.nc'.format(outtif, ifg_pha_file))
        #rc = os.system('source {0}/lib/LiCSAR_bash_lib.sh; create_preview_unwrapped {1} {2}'.format(os.environ['LiCSARpath'], outtif, frame))
        try:
            rc = os.system('source {0}/lib/LiCSAR_bash_lib.sh; create_preview_unwrapped {1}'.format(os.environ['LiCSARpath'], outtif))
        except:
            print('unw.png preview not generated')
        #try:
        #    os.remove(outtif+'.nc')
        #except:
        #    print('ERROR removing the nc file - something wrong with export')
    # just to fix the wrong long_name var:
    for x in ifg_ml:
        ifg_ml[x].attrs['long_name'] = x
    return ifg_ml


def process_frame(frame = 'dummy', ml = 10, thres = 0.3,
            smooth = False, cascade=False,
            hgtcorr = True, gacoscorr = True, only10 = True,
            lowpass = False, goldstein = True, use_gamma = False, pre_detrend = False,
            cliparea_geo = None, pairsetfile = None, 
            export_to_tif = False, subtract_gacos = False,
            nproc = 1, dolocal = False, specmag = False, defomax = 0.3,
            use_amp_stab = False, use_coh_stab = False, use_amp_coh = False, keep_coh_debug = True,
            freq=5405000000, gacosdir = '../GACOS', do_landmask = True, prefer_unfiltered = True,
            fillby = 'nearest', use_rg_offs = False, use_tophu = False):
    """Main function to process whole LiCSAR frame (i.e. unwrap all available interferograms within the frame). Works only at JASMIN.

    Args:
        frame (string): LiCSAR frame ID
        ml (int): multilooking factor used to reduce the interferogram in lon/lat
        thres (float): threshold between 0-1 for gaussian-based coherence-like measure (spatial phase consistence?); higher number - more is masked prior to unwrapping
        smooth (boolean): switch to use extra Gaussian filtering for 2-pass unwrapping, can be wrong - not preferred anymore.
        lowpass (boolean): switch to use lowpass filter (Gaussian-based, with masking high gradients and interpolating inbetween), preferred option
        goldstein (boolean): switch to use extra Goldstein filter - would cause longer run, but it is very recommended option to use
        use_gamma (boolean): in combination to Goldstein=ON, it will use ADF2 if GAMMA software is available.
        cascade (boolean): switch to perform cascade unwrapping
        
        hgtcorr (boolean): switch to perform correction for height-phase correlation
        gacoscorr (boolean): switch to apply GACOS corrections (if detected)
        
        cliparea_geo (string or None): use GMT/LiCSBAS string to identify area to clip, in geo-coordinates: e.g. ``'lon1/lon2/lat1/lat2'``
        pairsetfile (string or None): path to file containing list of pairs to unwrap
        export_to_tif (boolean): switch to export unwrapped data to geotiffs (default: False, generate only binaries, as used by LiCSBAS)
        subtract_gacos (boolean): switch whether to return the interferograms with GACOS being subtracted (by default, GACOS is used only to support unwrapping and would be added back)
        nproc (int): use multiprocessing (one core per interferogram), not well tested, uses pathos
        dolocal (boolean): switch to use local directory to find interferograms, rather than search for LiCSAR_public directory in JASMIN
        do_landmask (boolean): if True, we will use GMT to prepare and use landmask if it does not exist

        use_rg_offs (boolean): if True, it will try find and use range offsets to support unwrapping
        use_tophu (boolean): if True, the PRIMARY unwrapping is performed by the tophu multi-scale
            framework (Caltech, https://tophu.readthedocs.io) instead of a direct snaphu call. It operates on
            the fully prepared phase (after optional clipping, GACOS correction/removal, filtering and
            gap-filling), in the goldstein/ADF path (the LiCSBAS default). Requires tophu to be installed -
            otherwise processing is cancelled with installation instructions. Default: False (snaphu).
        use_amp_stab (boolean): apply amplitude stability index instead of coherence-per-interferogram for unwrapping
        use_coh_stab (boolean): apply (experimental) coherence stability index. not recommended (seems not logical to me) - worth investigating though (maybe helps against loop closure errors)
        use_amp_coh (boolean): another experiment, using avg amp multiplied by avg coh (of 12-day combinations, hardcoded now) as weights
        keep_coh_debug (boolean): only in combination with use_coh_stab - whether or not to keep original (downsampled) ifg coherence after using the coh_stab to weight the phase during multilooking
        gacosdir (str): path to directory with *pair*.sltd.geo.tif files
        freq (float): SAR carrier frequency (used only for metadata, i.e. later steps in LiCSBAS). default: Sentinel-1 carrier frequency
    """
    # tophu and cascade are ALTERNATIVE multi-scale strategies (tophu itself performs a
    # coarse->fine cascade). If both are requested, tophu takes precedence: cascade is
    # disabled (running both would double-cascade, which is not recommended/tested).
    if cascade and use_tophu:
        print('=' * 76, flush=True)
        print('WARNING: both --cascade and --tophu were requested. tophu takes precedence', flush=True)
        print('(it is itself a multi-scale / cascaded unwrapper - an alternative to LiCSAS cascade),', flush=True)
        print('so CASCADE IS DISABLED: running a single tophu multi-scale pass instead.', flush=True)
        print('(Running both would perform double cascading, which is not recommended/tested.)', flush=True)
        print('=' * 76, flush=True)
        cascade = False
        only10 = True

    #if cascade and ml>9:
    #    only10 = False
    #if cascade and ml==1:
    #    # use 'more' steps if this is ml1
    #    only10 = False
    if use_gamma and goldstein:
        # check for gamma commands
        if os.system('which adf2 >/dev/null 2>/dev/null') != 0:
            print('Warning: GAMMA SW not found, not using GAMMA ADF for filtering, setting Goldstein instead')
            use_gamma = False
        else:
            if thres == 0.35:
                thres = 0.5  # just setting different default threshold for ADF2 outputs
    #if cascade and ml>1:
    #    print('error - the cascade approach is ready only for ML1')
    #    return False
    #the best to run in directory named by the frame id
    try:
        pubdir = os.environ['LiCSAR_public']
        track=int(frame[:3])
        geoframedir = os.path.join(pubdir,str(track),frame)
    except:
        if dolocal:
            print('using fake frame id, continuing (local proc.)')
            geoframedir=frame
        else:
            print('provided wrong frame id')
            return False
    if gacoscorr:
        # check directory
        if not os.path.exists(gacosdir):
            print('wrong gacosdir path, checking other options')
            if os.path.exists('GACOS'):
                gacosdir = 'GACOS'
            elif os.path.exists('../GACOS'):
                gacosdir = '../GACOS'
            else:
                print('no gacos folder exists - turning GACOS support OFF')
                gacoscorr = False
    if dolocal:
        geoifgdir = 'GEOC'
        if not os.path.exists(geoifgdir):
            geoifgdir = '../GEOC'
            if not os.path.exists(geoifgdir):
                print('ERROR: the GEOC directory does not exist, cancelling')
                return False
        hgtfile = glob.glob(geoifgdir+'/*.geo.hgt.tif')
        try:
            hgtfile=hgtfile[0]
        except:
            print('ERROR: GEOC/*.geo.hgt.tif is not existing, cancelling (although might just avoid it?)')
            print('please generate this file first - tip: use gdal2warp.py $anydem.tif $anygoodfile.tif GEOC/any.geo.hgt.tif')
            return False
        efile = glob.glob(geoifgdir+'/*.geo.E.tif')
        nfile = glob.glob(geoifgdir+'/*.geo.N.tif')
        ufile = glob.glob(geoifgdir+'/*.geo.U.tif')
        try:
            efile=efile[0]
            ufile=ufile[0]
            nfile=nfile[0]
        except:
            efile=None
            nfile=None
            ufile=None
    else:
        geoifgdir = os.path.join(geoframedir,'interferograms')
        hgtfile = os.path.join(geoframedir,'metadata', frame+'.geo.hgt.tif')
        efile = os.path.join(geoframedir,'metadata', frame+'.geo.E.tif')
        nfile = os.path.join(geoframedir,'metadata', frame+'.geo.N.tif')
        ufile = os.path.join(geoframedir,'metadata', frame+'.geo.U.tif')
    inputifgdir = geoifgdir
    raster = gdal.Open(hgtfile)
    framewid = raster.RasterXSize
    framelen = raster.RasterYSize
    landmask_tif = None
    
    if dolocal and do_landmask:
        # this is to generate the landmask tif file in the local directory...
        landmask_file = os.path.join(geoifgdir,frame+'.geo.landmask.tif')
        if not os.path.exists(landmask_file):
            print('preparing land mask clip')
            landmask_frame = os.path.join(geoframedir,'metadata',frame+'.geo.landmask.tif')
            if not os.path.exists(landmask_frame):
                print('WARNING: landmask does not exist for this frame, will continue without it')
            else:
                landmask_frame = load_tif2xr(landmask_frame)
                hgt = load_tif2xr(hgtfile)
                landmask = landmask_frame.interp_like(hgt,method='nearest')
                export_xr2tif(landmask, landmask_file, dogdal=False)
        # setting the landmask tif for the process_ifg_pair function
        if os.path.exists(landmask_file):
            landmask_tif = landmask_file
        else:
            landmask_tif = None
    #if cliparea_geo:
    #    import rioxarray as rio
    #    hgt = xr.open_dataarray(hgtfile)
    extweights = None
    if use_amp_coh:
        ampcohfile = frame + '_ampcoh.nc'
        if os.path.exists(ampcohfile):
            ampcoh = xr.open_dataarray(ampcohfile)
            use_coh_stab = False
            use_amp_stab = False
        else:
            #calculate it
            use_coh_stab = True
            use_amp_stab = True
    if use_amp_stab:
        print('calculating amplitude stability')
        try:
            ampstabfile = frame+'_ampstab.nc'
            if (use_amp_coh == False) and os.path.exists(ampstabfile):
                print('using existing ampstabfile')
                ampstab = xr.open_dataarray(ampstabfile)
            else:
                ampavg, ampstd = build_amp_avg_std(frame)
                # using as weights directly = high values have higher weights (hi values must be more stable)
                #ampstab = 1 - ampstd/ampavg
                ampstab = ampavg / (ampstd**2)
                ampstab.values[ampstab<=0] = 0.00001 # probably never happens..
                #ampstab = 1 - ampstab  # need to calc here as for use_amp_coh we need the avgs..
                if not os.path.exists(ampstabfile):
                    ampstab.to_netcdf(ampstabfile)
            extweights = ampstab
        except:
            print('some error happened, disabling use of amplitude stability')
            use_amp_stab = False
    if use_coh_stab:
        if use_amp_stab:
            print('warning, you just computed amplitude stability but you flagged to use coh_stab that will then be applied instead of ampstab. perhaps you want turn this off?')
        cohstabdays = 12 # TODO: needs auto-identify max here!!!!
        print('calculating coherence stability, using only {} days coherences'.format(str(cohstabdays)))
        try:
            cohratiofile = frame+'_cohratio.nc'
            if (use_amp_coh == False) and os.path.exists(cohratiofile):
                print('using existing cohratiofile')
                cohratio = xr.open_dataarray(cohratiofile)
            else:
                cohavg, cohstd = build_coh_avg_std(frame, days = cohstabdays, monthly = False)
                if not use_amp_coh:
                    # ok, original coh_stab = 1 - coh_dispersion, i.e.:
                    cohratio = 1 - cohstd/cohavg
                    cohratio.values[cohratio<=0] = 0.00001
                    if not os.path.exists(cohratiofile):
                        print('storing DQ=1-cohstd/cohavg to '+cohratiofile)
                        cohratio.to_netcdf(cohratiofile)
                    # but i want now to have it logarithmic, so:
                    #cohratio = cohavg/cohstd
                    #hmm... not really any difference. so using the orig way
                    extweights = cohratio
        except:
            print('some error happened, disabling use of coh stability')
            use_coh_stab = False
            use_amp_coh = False
    if use_amp_coh:
        if not os.path.exists(ampcohfile):
            # calculate it (if so, it would have been already loaded)
            ampcoh = cohavg * ampavg
            #ampcohfile = frame + '_ampcoh.nc'
            ampcoh.to_netcdf(ampcohfile)
        extweights = ampcoh
        cohratio = None
        cohstd = None
        cohavg = None
        ampstab = None
        ampstd = None
        ampavg = None
        use_coh_stab = False
        use_amp_stab = False
    # TODO(?): nullifying ext weights based on some well-defined treshold (aka GMTSAR's PS-SB approach....)
    # currently hardcoded as extraweights_* param in process_ifg_core - in dev.
    if not type(extweights) == type(None):
        try:
            extweights = extweights.values # make it just ndarray
        except:
            print('some problem with ext weights...')
            pass
    pairset = None
    if pairsetfile:
        try:
            pairset = pd.read_csv(pairsetfile, header = None)
            pairset = list(pairset[0].values)
        except:
            print('error loading pairset, doing all')
            pairset = None
    if not pairset:
        pairset = os.listdir(inputifgdir)
    # clean the pairset
    r = re.compile('[1,2]...[0,1].[0-3]._[1,2]...[0,1].[0-3].')
    pairset = [pair for pair in pairset if r.match(pair)]
    if len(pairset) == 0:
        print('ERROR, there are no pair folders in '+inputifgdir+'. Cancelling')
        return False
    # check for existence of GACOS corrections. if there is only for one epoch, skip that pair.
    # (this way we ensure that we keep also epochs with no gacos data, but will not cause phase loop closure errors with the GACOS-corrected pairs)
    if gacoscorr:
        if not os.path.exists(gacosdir):
            print('WARNING, '+gacosdir+' directory does not exist - continuing without gacos... later i can add direct check in LiCSAR_public, not now')
            gacoscorr = False
        else:
            pairsetok = []
            print('checking existing GACOS data')
            if subtract_gacos:
                for pair in pairset:
                    epoch1 = pair.split('_')[0]
                    epoch2 = pair.split('_')[1]
                    if os.path.exists(os.path.join(gacosdir,epoch1+'.sltd.geo.tif')) and os.path.exists(os.path.join(gacosdir,epoch2+'.sltd.geo.tif')):
                        pairsetok.append(pair)
                    else:
                        print('skipping pair '+pair)
                if len(pairsetok)>0:
                    pairset = pairsetok
                else:
                    print('WARNING, no GACOS corrections found in the '+gacosdir+' folder. Cancelling, please run without GACOS')
                    #gacoscorr = False
                    return False
    # functions for multiprocessing
    def check_and_process_ifg(pair):
        if os.path.exists(os.path.join(geoifgdir, pair, pair+'.geo.diff_unfiltered_pha.tif')):
            ext = 'diff_unfiltered_pha'
        else:
            ext = 'diff_pha'
        if not os.path.exists(os.path.join(geoifgdir, pair, pair+'.geo.'+ext+'.tif')):
            return False
        else:
            if not os.path.exists(pair):
                os.mkdir(pair)
            #check its dimensions..
            '''
            raster = gdal.Open(os.path.join(geoifgdir, pair, pair+'.geo.diff_pha.tif'))
            if (framewid != raster.RasterXSize) or (framelen != raster.RasterYSize):
                #use tolerance of max pixels
                maxpixels = 4
                if ((abs(framewid - raster.RasterXSize) > maxpixels) or (abs(framelen - raster.RasterYSize) > maxpixels)):
                    print('ERROR - the file {} has unexpected dimensions, skipping'.format(os.path.join(geoifgdir, pair, pair+'.geo.diff_pha.tif')))
                    return False
                else:
                    print('ERROR - the file {} has unexpected dimensions, trying to fix'.format(os.path.join(geoifgdir, pair, pair+'.geo.diff_pha.tif')))
                    for tif in glob.glob(os.path.join(geoifgdir, pair, pair+'.geo.*.tif')):
                        outfile = tif+'.tmp.tif'
                        try:
                            filedone = reproject_to_match(tif, hgtfile, outfile)
                            if os.path.exists(outfile):
                                shutil.move(outfile, tif)
                        except:
                            print('something wrong during reprojection, skipping')
                            #continue
                            return False
                    #os.system('gmt grdsample {0} -G{1}')
            '''
            try:
                raster = gdal.Open(os.path.join(geoifgdir, pair, pair+'.geo.'+ext+'.tif'))
                if (framewid != raster.RasterXSize) or (framelen != raster.RasterYSize):
                    print('ERROR - the file {} has unexpected dimensions, skipping'.format(os.path.join(geoifgdir, pair, pair+'.geo.'+ext+'.tif')))
                    #continue
                    return False
            except:
                print('some error processing file {}'.format(os.path.join(geoifgdir, pair, pair+'.geo.'+ext+'.tif')))
                #continue
                return False
            if not os.path.exists(os.path.join(pair,pair+'.unw')):
                print('processing pair '+pair)
                if export_to_tif:
                    outtif = os.path.join(pair,pair+'.geo.unw.tif')
                else:
                    outtif = None
                try:
                    procdir = os.path.join(os.getcwd()) #, pair)
                    if not dolocal:
                        if cascade:
                            ifg_ml = cascade_unwrap(frame, pair, downtoml = ml, procdir = procdir, only10 = only10, finalfillby = fillby,
                                outtif = outtif, subtract_gacos = subtract_gacos, smooth = smooth, use_gamma = use_gamma, hgtcorr = hgtcorr,
                                cliparea_geo = cliparea_geo, thres = thres, finalgoldstein=goldstein, dolocal=dolocal, do_landmask=do_landmask)
                        else:
                            print('debug - all ok')
                            ifg_ml = process_ifg(frame, pair, procdir = procdir, ml = ml, hgtcorr = hgtcorr, fillby = fillby,   # nov 2022, orig was gauss
                                thres = thres, defomax = defomax, add_resid = True, outtif = outtif, extweights = extweights,
                                smooth = smooth, use_gamma = use_gamma,
                                lowpass=lowpass, goldstein=goldstein, specmag = specmag, pre_detrend = pre_detrend,
                                keep_coh_debug = keep_coh_debug, gacoscorr = gacoscorr, cliparea_geo = cliparea_geo,
                                subtract_gacos = subtract_gacos, dolocal=dolocal, do_landmask = do_landmask,
                                prefer_unfiltered = prefer_unfiltered, use_rg_offs = use_rg_offs, use_tophu = use_tophu)
                    else:
                        phatif=os.path.join(geoifgdir, pair, pair+'.geo.'+ext+'.tif')
                        # let's use filt cc if exists...
                        #cohtif = os.path.join(geoifgdir, pair, pair + '.geo.filt.cc.tif')
                        #if not os.path.exists(cohtif):
                        cohtif=os.path.join(geoifgdir, pair, pair+'.geo.cc.tif')
                        #else:
                        #    thres=0.45
                        #    print('filt.cc file found - using it for masking (setting thres to '+str(thres)+')')
                        magtif=os.path.join(geoifgdir, pair, pair+'.geo.mag_cc.tif')
                        if not os.path.exists(magtif):
                            magtif = None
                        #
                        print('debug - local here')
                        prevest = None
                        if use_rg_offs:
                            rngtif = os.path.join(geoifgdir, pair, pair+'.geo.rng.tif')
                            if os.path.exists(rngtif):
                                print('filtering range offsets for pair '+pair)
                                prevest = filter_gold_float(rngtif)
                                prevest = mm2rad_s1(prevest * 1000)
                                if export_to_tif:
                                    outtif = os.path.join(pair, pair + '.geo.rngunw.tif')
                            else:
                                print('WARNING: range offsets do not exist for pair '+pair)
                        ifg_ml = process_ifg_pair(phatif, cohtif, magtif = magtif, procpairdir = os.path.join(procdir,pair), ml = ml, hgtcorr = hgtcorr, fillby = fillby,
                                                 thres = thres, defomax = defomax, add_resid = True, outtif = outtif, extweights = extweights, smooth = smooth,
                                                 lowpass=lowpass, goldstein=goldstein, specmag = specmag, pre_detrend = pre_detrend, landmask_tif = landmask_tif,
                                                 keep_coh_debug = keep_coh_debug, gacoscorr = gacoscorr, cliparea_geo = cliparea_geo,
                                                 subtract_gacos = subtract_gacos, cascade = cascade, use_gamma = use_gamma, prevest = prevest, use_tophu = use_tophu)
                    (ifg_ml.unw.where(ifg_ml.mask_full > 0).values).astype(np.float32).tofile(pair+'/'+pair+'.unw')
                    ((ifg_ml.coh.where(ifg_ml.mask > 0)*255).astype(np.byte).fillna(0).values).tofile(pair+'/'+pair+'.cc')
                    if 'conncomp' in ifg_ml:
                        ifg_ml.conncomp.values.tofile(pair+'/'+pair+'.conncomp')
                    # export 
                    width = len(ifg_ml.lon)
                    try:
                        # use LiCSBAS preview generator
                        import SCM
                        import LiCSBAS_plot_lib as plot_lib
                        unwpngfile = os.path.join(pair+'/'+pair+'.unw.png')
                        cmap_wrap = SCM.romaO
                        cycle = 3
                        plot_lib.make_im_png(np.angle(np.exp(1j * ifg_ml.unw.values / cycle) * cycle), unwpngfile, cmap_wrap,
                                             pair + '.unw', vmin=-np.pi, vmax=np.pi, cbar=False)
                    except:
                        print('error with LiCSBAS preview, doing old way (cpxfiddle needed)')
                        create_preview_bin(pair+'/'+pair+'.unw', width, ftype = 'unw')
                    #os.system('rm '+pair+'/'+pair+'.unw.ras')
                    os.system('rm -r '+pair+'/'+'temp_'+str(ml)+' 2>/dev/null')
                    os.system('rm -r '+pair+'/'+'temp_gen'+' 2>/dev/null')
                except Exception as e:
                    print(f'ERROR processing of pair {pair}: {e}')
                    #print('ERROR processing of pair '+pair)
                    os.system('rm -r '+pair)
            if not os.path.exists(os.path.join(pair,pair+'.unw')):
                print('some error occured and the unw was not processed')
                os.system('rm -r '+pair)
                return False
            else:
                return True
    def fix_additionals():
        hgt = get_ml_hgt(hgtfile, ml=ml, cliparea_geo = cliparea_geo)
        framewid=len(hgt.lon)
        framelen=len(hgt.lat)
        mlipar = 'slc.mli.par'
        if not os.path.exists(mlipar):
            f = open(mlipar, 'w')
            f.write('range_samples: '+str(framewid)+'\n')
            f.write('azimuth_lines: '+str(framelen)+'\n')
            f.write('radar_frequency: '+str(freq)+' Hz\n')  # freq=5405000000 for S1. It would be 9650000000.0 Hz for TSX
            f.close()
        if not os.path.exists('hgt'):
            hgt.fillna(0).astype(np.float32).values.tofile('hgt')  # should work but i didn't test it (blind fix)
        # export also E,N,U files
        if not os.path.exists('E'):
            if efile:
                enu = get_ml_hgt(efile, ml=ml, cliparea_geo = cliparea_geo)
                enu.fillna(0).astype(np.float32).values.tofile('E')
                enu = get_ml_hgt(nfile, ml=ml, cliparea_geo = cliparea_geo)
                enu.fillna(0).astype(np.float32).values.tofile('N')
                enu = get_ml_hgt(ufile, ml=ml, cliparea_geo = cliparea_geo)
                enu.fillna(0).astype(np.float32).values.tofile('U')
                enu = None # free the memory
            #np.array(raster).astype(np.float32).tofile('hgt')
            #if 'hgt' in ifg_ml:
            #    ifg_ml['hgt'].astype(np.float32).values.tofile('hgt')
        if not os.path.exists('EQA.dem_par'):
            post_lon=np.round(float(hgt.lon[1] - hgt.lon[0]),6)
            post_lat=np.round(float(hgt.lat[1] - hgt.lat[0]),6)
            cor_lat = np.round(float(hgt.lat[0]),6)
            cor_lon = np.round(float(hgt.lon[0]),6)
            create_eqa_file('EQA.dem_par',framewid,framelen,cor_lat,cor_lon,post_lat,post_lon)
    if nproc>1:
        try:
            from pathos.multiprocessing import ProcessingPool as Pool
        except:
            print('pathos not installed - no parallelism')
            nproc = 1
    if nproc>1:
        try:
            p = Pool(nproc)
            outs = p.map(check_and_process_ifg, pairset)  # out is one output per pair -> list
            p.close()  # or not?
            #fix_additionals()
        except:
            print('some error appeared - please try manually (debug). now, just returning to no parallelism')
            nproc = 1
    if nproc == 1:
        for pair in pairset:
            check_and_process_ifg(pair)
    try:
        fix_additionals()
    except:
        print('debug - function fix_additionals() failed')


def get_ml_hgt(hgtfile, ml=1, cliparea_geo = None):
    """Support function to load DEM of frame, incl. multilook (downsample) and clipping
    """
    #pubdir = os.environ['LiCSAR_public']
    #geoframedir = os.path.join(pubdir, str(int(frame[:3])), frame)
    #hgtfile = os.path.join(geoframedir, 'metadata', frame + '.geo.hgt.tif')
    hgt = load_tif2xr(hgtfile)
    hgt = hgt.where(hgt != 0)
    if ml>1:
        if cliparea_geo:
            hgt = clip_xr(hgt, cliparea_geo, pxborder=ml) # debug, to match exactly the ifg
        hgt = hgt.coarsen({'lat': ml, 'lon': ml}, boundary='trim').mean()
    if cliparea_geo:
        #minclipx, maxclipx, minclipy, maxclipy = cliparea_geo2coords(cliparea_geo)
        #hgt = hgt.sel(lon=slice(minclipx, maxclipx), lat=slice(maxclipy, minclipy))
        hgt = clip_xr(hgt, cliparea_geo, pxborder=0) # debug, to match exactly the ifg
    return hgt


def multilook_xrda(xrda_cpx, ml = 10, coords = ('lon', 'lat')):
    bagcpx = xrda_cpx.where(xrda_cpx != 0).coarsen({coords[0]: ml, coords[1]: ml}, boundary='trim')
    return bagcpx.sum() / bagcpx.count()


def multilook_normalised(ifg, ml = 10, tmpdir = os.getcwd(), hgtcorr = True,
        pre_detrend = True, prev_ramp = None, thres_pxcount = None, keep_coh_debug = True):
    """Multilooking function that does much more.
    
    This function is normally called by process_ifg. It would use coherence as weights to multilook interferometric phase, and downsample other layers if available to a final datacube.
    It will apply mask, including based on number of valid pixels in the multilooking window.
    It will also apply Gaussian filter, mainly to get the Gaussian-based coherence-like measure (used no matter if smooth is ON).

    Args:
        ifg (xarray.Dataset): xarray dataset containing interferogram layers, mainly cpx for complex numbers interferogram
        ml (int): multilooking factor used to reduce the interferogram in both x/y or lon/lat
        tmpdir (string): path to temporary directory
        hgtcorr (boolean): switch to perform correction for height-phase correlation
        pre_detrend (boolean): switch to perform detrending of phase
        prev_ramp (xarray.DataArray): a previous (ramp) estimate. it can be of different dimensions as it would get interpolated
        thres_pxcount (int or None): by default, we nullify multilooked pixel that has less than 4/5 non-nan input values. You may change this, e.g. if ml=10, apply thres_pxcount=90 for keeping only pixel with over 9/10 values
        keep_coh_debug (boolean): for experiments, this would keep the original interferogram coherence instead of use average coherence or amplitude stability etc. for weighting

    Returns:
        xarray.Dataset: multilooked interferogram with additional layers
    """
    #landmask it and multilook it
    if ml > 1:
        # that's for multilooking - in case of extweights, we want to only weight phases based on that, and then return to coh
        bagcpx = ifg[['cpx']].where(ifg.mask>0).coarsen({'lat': ml, 'lon': ml}, boundary='trim')
        ifg_ml = bagcpx.sum() / bagcpx.count()   # this really equals np.nanmean, or, bagcpx.mean() - same result
        bagamp = np.abs(ifg['cpx'].where(ifg.mask>0)).coarsen({'lat': ml, 'lon': ml}, boundary='trim')
        cohlike = np.abs(bagcpx.sum()) / bagamp.sum()
        # but for m
        # if we use coh instead of amplitude, it may get underestimated after ML (as found by Jack McG.), so just averaging it here:
        #if type(ml_weights) != type(None):
        bagcoh = ifg[['coh']].where(ifg.mask>0).coarsen({'lat': ml, 'lon': ml}, boundary='trim')
        #coh_ml = bagcoh.sum() / bagcoh.count()
        coh_ml = bagcoh.mean()
        ifg_ml['coh'] = ifg_ml.cpx
        if ml > 9:
            # if there is quite a number of pixels, we can just use the cohlike measure instead of coh! not standard but makes sense to me (ML)
            ifg_ml['coh'] = ifg_ml.coh
            ifg_ml['coh'].values = cohlike.cpx.values
        else:
            ifg_ml['coh'].values = coh_ml.coh.values
            # just store cohlike for further investigation
            ifg_ml['cohlike'] = ifg_ml.coh
            ifg_ml['cohlike'].values = cohlike.cpx.values
        cohlike = None
        # non-nan px count per window
        ifg_ml['pxcount'] = ifg_ml.cpx
        ifg_ml['pxcount'].values = bagcpx.count().cpx.values.astype(np.uint16)    # to use later - evaluate bad ML data, e.g. mask those pxls
    else:
        ifg_ml = ifg[['cpx']].where(ifg.mask>0)
        ifg_ml['coh'] = ifg_ml.cpx
        ifg_ml['coh'].values = ifg.coh.values
    #downsample mask
    if ml > 1:
        ifg_ml['mask'] = ifg.mask.coarsen({'lat': ml, 'lon': ml}, boundary='trim').max().astype(np.int8)
        ifg_ml['mask_extent'] = ifg.mask_extent.coarsen({'lat': ml, 'lon': ml}, boundary='trim').max().astype(np.int8)
        for othervar in ['gacos','U','mag','hgt']:
            if othervar in ifg.variables:
                ifg_ml[othervar] = ifg[othervar].coarsen({'lat': ml, 'lon': ml}, boundary='trim').mean()  # or median?
    else:
        ifg_ml['mask'] = ifg.mask
        ifg_ml['mask_extent'] = ifg.mask_extent
        for othervar in ['gacos','U','hgt']:  # removing 'mag' as not needed for ML1
            if othervar in ifg.variables:
                ifg_ml[othervar] = ifg[othervar]
    #keep the original original pha values
    ifg_ml['origpha_noremovals'] = ifg_ml.cpx #.copy(deep=True)
    ifg_ml['origpha_noremovals'].values = np.angle(ifg_ml.cpx) #.copy(deep=True)
    #prepare 'toremove' layer
    ifg_ml['toremove'] = ifg_ml.cpx
    ifg_ml['toremove'].values = 0*np.angle(ifg_ml.cpx) # just make them zeroes
    #if keep_coh_debug:
    #    #ok, return coh, phase back to cpx
    #    cpxa = magpha2RI_array(ifg_ml.coh.values, ifg_ml.origpha_noremovals.values)
    #    ifg_ml['cpx'].values = cpxa
    #else:
    if not keep_coh_debug:
        #print('debug: trying to use the extweights rather than current coh. maybe wrong?')
        ifg_ml['orig_coh'] = ifg_ml.coh.copy(deep=True)
        ifg_ml.coh.values = np.abs(ifg_ml['cpx'])
    #remove previous estimates
    if not type(prev_ramp) == type(None):
        width = len(ifg_ml.lon)
        length = len(ifg_ml.lat)
        #prev_width = len(prev_ramp.lon)
        #prev_length = len(prev_ramp.lat)
        #prev_ramp = prev_ramp.fillna(0)
        #12/2022:
        # let's interpolate the (smaller?) prevest to ifg_ml shape
        prev_ramp = prev_ramp.interp_like(ifg_ml, method='linear')
        # in some cases it might still contain nans, so just.. interpolate them... how?:
        if np.max(np.isnan(prev_ramp)):
            method = 'linear'
            #method = 'nearest'
            prev_ramp.values = interpolate_nans(prev_ramp.values, method=method)
        if np.max(np.isnan(prev_ramp)):
            prev_ramp.values = interpolate_nans(prev_ramp.values, method='nearest')
        
        resized = prev_ramp.values
        #resized = cv2.resize(prev_ramp.values,dsize=(width,length), interpolation=cv2.INTER_LINEAR) #or INTER_CUBIC ?
        #prev_ramp = prev_ramp.interp_like(ifg_ml, method='linear')
        # if gacos is to be applied, need to remove its effect first here:
        if 'gacos' in ifg_ml.variables:
            resized = resized - ifg_ml['gacos'].values
        ifg_ml['toremove'] = ifg_ml['toremove'] + resized
        # apply the correction - wrapping it and conjugate in complex realm
        mag = np.ones(resized.shape)
        correction = wrap2phase(resized)
        cpx_corr = magpha2RI_array(mag, correction)
        #a trick to apply the correction only to non-nan values.. 'other'
        #da = da.where(xrda.isnull(), other=da.values * np.conjugate(cpx_corr))
        ifg_ml['cpx'].values = ifg_ml['cpx'].values * np.conjugate(cpx_corr)
        resized = ''
        if pre_detrend:
            print('no need to detrend if prev_ramp is here, cancelling to avoid extra noise')
            pre_detrend = False
    ifg_ml['pha'] = ifg_ml.cpx
    ifg_ml['pha'].values = np.angle(ifg_ml.cpx)
    #if type(ml_weights) == type(None):
    #    #have the orig coh here:
    #    ifg_ml['coh'] = ifg_ml['pha']
    #    ifg_ml.coh.values = np.abs(ifg_ml.cpx)
    #have gacos removed first, prior to doing height corr:
    if 'gacos' in ifg_ml.variables:
        ''' removing this check, because we want to FORCE-apply GACOS.. otherwise we get loop closure errors...
        pha_no_gacos = wrap2phase(ifg_ml['pha'] - ifg_ml['gacos'])
        #if np.nanstd(pha_no_gacos) >= np.nanstd(ifg_ml.pha.values):
        if get_fft_std(pha_no_gacos) >= get_fft_std(ifg_ml['pha'].values):
            print('GACOS correction would increase overall phase std - dropping')
            #ifg_ml = ifg_ml.drop('gacos')
        else:
            ifg_ml['pha'].values = pha_no_gacos
        '''
        origphanp = ifg_ml.pha.where(ifg_ml.mask > 0).values  # keep
        cpx = magpha2RI_array(ifg_ml.coh.where(ifg_ml.mask>0).values, ifg_ml.pha.where(ifg_ml.mask>0).values) #del
        stdbeforegacos = np.nanstd(cpx) #del
        #stdbeforegacos = np.nanstd(ifg_ml.pha.where(ifg_ml.mask>0).values)
        ifg_ml['pha'].values = wrap2phase(ifg_ml['pha'] - ifg_ml['gacos'])
        cpx = magpha2RI_array(ifg_ml.coh.where(ifg_ml.mask > 0).values, ifg_ml.pha.where(ifg_ml.mask > 0).values) #del
        #stdaftergacos = np.nanstd(ifg_ml.pha.where(ifg_ml.mask>0).values)
        stdaftergacos = np.nanstd(cpx) #del
        if stdaftergacos > stdbeforegacos:
            print('WARNING, GACOS increases stddev here, from {0:.3} to {1:.3} rad.'.format(str(stdbeforegacos), str(stdaftergacos)))
        # 2023/05: use just coh diff:
        # 2023/08: but only for ml>9 since this takes time..
        if ml>9:
            cohchange = coh_change(origphanp, ifg_ml.pha.where(ifg_ml.mask > 0).values)
            cohchangeval = np.nanmean(cohchange)
            #print('WARNING, GACOS increases stddev here, from {0:.3} to {1:.3} rad. But we do not trust cpxstd, so anyway using GACOS to help unwrapping'.format(str(stdbeforegacos), str(stdaftergacos)))
            if cohchangeval<0:
                print('GACOS decreases avg coh by '+str(cohchangeval)+'. Skipping use of GACOS to support unwrapping')
                # just .. returning it back..
                ifg_ml['pha'].values = wrap2phase(ifg_ml['pha'] + ifg_ml['gacos'])
                print('instead, trying hgtcorr...')
                hgtcorr = True
            else:
                ifg_ml['toremove'] = ifg_ml['toremove'] + ifg_ml['gacos']
        else:
            # skipping coh-based check to save some processing time
            ifg_ml['toremove'] = ifg_ml['toremove'] + ifg_ml['gacos']
        #ifg_ml['toremove'] = ifg_ml['toremove'] + ifg_ml['gacos']
        ifg_ml['pha'] = ifg_ml['pha'].where(ifg_ml.mask > 0)
        ifg_ml['gacos'] = ifg_ml['gacos'].where(ifg_ml.mask>0)
        #ok, return coh, phase back to cpx
        cpxa = magpha2RI_array(ifg_ml.coh.values, ifg_ml.pha.values)
        ifg_ml['cpx'].values = cpxa
    #
    if pre_detrend:
        ifg_ml['cpx'], correction = detrend_ifg_xr(ifg_ml['cpx'], isphase=False, return_correction = True)
        ifg_ml['pha'].values = np.angle(ifg_ml.cpx)
        #ifg_ml['pha'] = ifg_ml['pha'].where(ifg_ml.mask>0)
        ifg_ml['toremove'] = ifg_ml['toremove'] + correction
    #
    # just mask it
    ifg_ml['pha'] = ifg_ml['pha'].where(ifg_ml.mask>0)
    ifg_ml['coh'] = ifg_ml['coh'].where(ifg_ml.mask>0)
    #
    if 'hgt' in ifg.variables:
        ifg_ml['hgt'] = ifg_ml['hgt'].where(ifg_ml.mask>0)
    else:
        hgtcorr = False
    # perform Gaussian filtering
    #ifg_ml = filter_ifg_ml(ifg_ml)
    #now fix the correlation with heights:
    if hgtcorr:
        #ifg_ml['toremove'] = ifg_ml['toremove'] + 
        # dounw=False may be faster!
        print('calculating correlation with DEM')
        try:
            toremove_hgt = remove_height_corr(ifg_ml, tmpdir = tmpdir, dounw = True, nonlinear=False)
            if toremove_hgt.min() == 0:
                # in this case there was some error (output full of zeroes)
                print('hgt correlation was skipped')
            else:
                pha_no_hgt = wrap2phase(ifg_ml['pha'] - toremove_hgt)
                cpx_no_hgt = magpha2RI_array(np.abs(ifg_ml.cpx.values), pha_no_hgt) #del
                #if np.nanstd(pha_no_hgt) >= np.nanstd(ifg_ml.pha.values):
                #    print('but the correction would increase overall phase std - dropping')
                #    hgtcorr = False
                if np.nanstd(cpx_no_hgt) >= np.nanstd(ifg_ml.cpx.values):
                    #print('but the correction would increase overall complex std - dropping')
                    print('warning, the heights correction would increase overall complex std by '+str(np.nanstd(cpx_no_hgt)-np.nanstd(ifg_ml.cpx.values))+' - might be worse then? (checking with coh change)') #nanstd is really bad for this
                    #hgtcorr = False
                ###
                origphanp = ifg_ml.pha.where(ifg_ml.mask > 0).values  # keep
                # 2023/05: use just coh diff:
                cohchange = coh_change(origphanp, pha_no_hgt)
                cohchangeval = np.nanmean(cohchange)
                if cohchangeval < 0:
                    print('the heights correction would decrease avg coh by ' + str(cohchangeval) + '. Skipping.')
                else:
                    ifg_ml['toremove'] = ifg_ml['toremove'] + toremove_hgt
                    # need to remove hgt only here, as the 'toremove' was already removed before..
                    ifg_ml['pha'].values = pha_no_hgt
                    ifg_ml['pha'] = ifg_ml['pha'].where(ifg_ml.mask>0)
                    #ok, return coh, phase back to cpx
                    cpxa = magpha2RI_array(ifg_ml.coh.values, ifg_ml.pha.values)
                    ifg_ml['cpx'].values = cpxa
                if pre_detrend:
                    ifg_ml['cpx'], correction = detrend_ifg_xr(ifg_ml['cpx'], isphase=False, return_correction = True)
                    ifg_ml['pha'].values = np.angle(ifg_ml.cpx)
                    ifg_ml['pha'] = ifg_ml['pha'].where(ifg_ml.mask>0)
                    ifg_ml['toremove'] = ifg_ml['toremove'] + correction
        except:
            print('some error trying correlate with DEM. continuing without it')
    # maybe not the best, but have gacos correction inside the toremove variable
    ifg_ml['toremove'] = ifg_ml['toremove'].where(ifg_ml.mask>0)
    # oh, ok, also masking pixels with small number of pre-multilooked points (landmasked)
    if 'pxcount' in ifg_ml.data_vars:
        # try setting to something like 90 if ML10
        if not thres_pxcount:
            #thres_pxcount = int(round((ml**2)/2))
            # if not set, we will auto-set it to mask multilooked pixels with less than 80% input (non-nan) pixels
            thres_pxcount = int(round((ml**2)*4/5))
        ifg_ml['mask'] = ifg_ml.mask * (ifg_ml.pxcount >= thres_pxcount)
        ifg_ml['pha'] = ifg_ml['pha'].where(ifg_ml.mask>0)
        ifg_ml['cpx'] = ifg_ml['cpx'].where(ifg_ml.mask>0)
        ifg_ml['coh'] = ifg_ml['coh'].where(ifg_ml.mask>0)
    if not keep_coh_debug:
        ifg_ml['coh'] = ifg_ml['orig_coh']
        ifg_ml['coh'] = ifg_ml['coh'].where(ifg_ml.mask>0)
    return ifg_ml


################################################################################
# Helping functions
################################################################################


def load_tif(frame,pair,dtype='unw',cliparea_geo=None):
    """
    Loads geotiff from the LiCSAR database
    Args:
        frame: str
        pair: srt --- can be also epoch!!
        dtype: 'unw', 'diff_pha', 'coh',... and also 'mli' etc.
        cliparea_geo: str

    Returns:
        xr.DataArray
    """
    pubdir = os.environ['LiCSAR_public']
    geoframedir = os.path.join(pubdir,str(int(frame[:3])),frame)
    if '_' not in pair:
        # it is an epoch!
        geoepochsdir = os.path.join(geoframedir, 'epochs', pair)
        infile = os.path.join(geoepochsdir, pair + '.geo.' + dtype + '.tif')
    else:
        geoifgdir = os.path.join(geoframedir,'interferograms',pair)
        infile = os.path.join(geoifgdir,pair+'.geo.'+dtype+'.tif')
    return load_tif2xr(infile,cliparea_geo=cliparea_geo)


def get_resolution(ifg, in_m=True):
    """Gets resolution of the xr.dataset (or dataarray), either in metres or degrees
    """
    resdeg = (np.abs(ifg.lat[1]-ifg.lat[0])+np.abs(ifg.lon[1]-ifg.lon[0]))/2
    if in_m:
        latres = 111.32 * np.cos(np.radians(ifg.lat.mean())) * 1000 # in m
        return float(latres * resdeg)
    else:
        return float(resdeg)


def load_from_nparrays(inpha,incoh,maskthres = 0.05):
    ''' Function to load from pha, coh in numpy.ndarray.
    Note: should not contain nans, and 0 will be masked

    Args:
        inpha: np.ndarray
        incoh: np.ndarray (can be either 0-1 or 0-255)
        maskthres: float - threshold for coherence (0-1) for masking
    Returns:
        xr.Dataset
    '''
    if incoh.max() > 2:
        incoh = incoh/255
    if inpha.max() > 4:
        #inpha = inpha.where(inpha != 0)
        #inpha = (inpha - 1)/254 * 2 * np.pi - np.pi
        inpha = np.pi * ((inpha-1)/127 - 1)
    inmask = incoh.copy()
    inmask = np.byte(incoh > maskthres) # this will mask coh=0 that we consider 'nan'
    ifg = xr.Dataset()
    ifgpha=xr.DataArray(inpha)
    ifgpha = xr.DataArray(
        data=ifgpha.values,
        dims=["y", "x"],
        coords={"y": ifgpha.dim_0.values, "x": ifgpha.dim_1.values},
    )
    ifg['pha'] = ifgpha.astype(np.float32)
    ifg['pha'] = ifg['pha'].fillna(0)
    ifg['coh'] = ifg['pha']
    ifg['coh'].values = incoh.astype(np.float32)
    ifg['coh'] = ifg['coh'].fillna(0)
    ifg['mask'] = ifg['pha']
    ifg['mask'].values = inmask
    ifg['cpx'] = ifg.coh.copy()
    print('WARNING, using coherence to form cpx')
    ifg['cpx'].values = magpha2RI_array(ifg.coh.values, ifg.pha.values)
    ifg['mask_extent'] = ifg['pha'].where(ifg['pha'] == 0).fillna(1) # 1 means 'what is to be kept - not masked away'
    ifg['mask'] = ifg['mask']*ifg['mask_extent']
    #ifg['mask'] = ifg['mask_extent']
    return ifg

def load_from_xrs(phaxr, cohxr, cliparea_geo = None):
    ''' Loads pha, coh xr.DataArrays to datacube, optionally with (same size) mask'''
    ifg = load_from_tifs(phaxr, cohxr, checkfiltcoh=False, inputs_are_xrs = True, cliparea_geo = cliparea_geo)
    return ifg

def load_from_tifs(phatif, cohtif, magtif = None, landmask_tif = None, cliparea_geo = None, checkfiltcoh=True, inputs_are_xrs = False):
    if inputs_are_xrs:
        inpha = phatif
        incoh = cohtif
    else:
        inpha = load_tif2xr(phatif, fixnanzero=True)
        incoh = load_tif2xr(cohtif)
    if incoh.max() > 2:
        incoh.values = incoh.values/255
    if inpha.max() > 4:
        inpha = inpha.where(inpha != 0)
        inpha.values = (inpha.values - 1)/254 * 2 * np.pi - np.pi
    inmask = incoh.copy(deep=True)
    inmask.values = np.byte(incoh > 0)
    if landmask_tif:
        if os.path.exists(landmask_tif):
            landmask = load_tif2xr(landmask_tif)
            inmask.values = landmask.values * inmask.values
    if checkfiltcoh:
        filtcoh = cohtif.replace('geo.cc.tif', 'geo.filt.cc.tif')
        if os.path.exists(filtcoh) and filtcoh.endswith('filt.cc.tif'):
            filtcoh = load_tif2xr(filtcoh)
            filtcoh_thres=0.45
            print('filt.cc file found - using it for masking (using thres of ' + str(filtcoh_thres) + ')')
            if filtcoh.max() > 2:
                filtcoh.values = filtcoh.values/255
            fcmask=(filtcoh>filtcoh_thres)*1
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
    # just to clean from memory
    inpha=''
    incoh=''
    #ifg['mask_extent'] = ifg['pha'].where(ifg['pha'] == 0).fillna(1)
    # but we convert 0 to nan, so...:
    ifg['mask_extent'] = ~np.isnan(ifg['pha'])*1 # .where(ifg['pha'] == 0).fillna(1)
    if cliparea_geo:
        minclipx, maxclipx, minclipy, maxclipy = cliparea_geo.split('/')
        minclipx, maxclipx, minclipy, maxclipy = float(minclipx), float(maxclipx), float(minclipy), float(maxclipy)
        if minclipy > maxclipy:
            print('you switched min max in crop coordinates (latitude). fixing')
            tmpcl = minclipy
            minclipy=maxclipy
            maxclipy=tmpcl
        if minclipx > maxclipx:
            print('you switched min max in crop coordinates (longitude). fixing')
            tmpcl = minclipx
            minclipx=maxclipx
            maxclipx=tmpcl
        # now will clip it - lat is opposite-sorted, so need to slice from max to min in y
        ifg = ifg.sel(lon=slice(minclipx, maxclipx), lat=slice(maxclipy, minclipy))
    ifg['cpx'] = ifg.coh.copy()
    if not magtif:
        print('WARNING, using coherence to form cpx')
        ifg['cpx'].values = magpha2RI_array(ifg.coh.values, ifg.pha.values)
    else:
        ifg['cpx'].values = magpha2RI_array(ifg.mag.values, ifg.pha.values)
    return ifg


def load_ifg(frame, pair, unw=True, dolocal=False, mag=True,
             cliparea_geo = None, prefer_unfiltered = True, do_landmask = True,
             stdout = True):
    if dolocal:
        geoframedir = 'GEOC'
        if not os.path.exists(geoframedir):
            geoframedir = '../GEOC'
            if not os.path.exists(geoframedir):
                print('ERROR: the GEOC directory does not exist, cancelling')
                return False
        geoifgdir = os.path.join(geoframedir,pair)
        geoepochsdir = geoframedir+'.MLI'
        try:
            hgtfile = glob.glob(geoframedir+'/*.geo.hgt.tif')[0]
        except:
            hgtfile = 'noex'
        try:
            Ufile = glob.glob(geoframedir+'/*.geo.U.tif')[0]
        except:
            Ufile = 'noex'
        landmask_file = os.path.join(geoframedir,frame+'.geo.landmask.tif')
        if not os.path.exists(landmask_file):
            try:
                landmask_file = glob.glob(geoframedir+'/*.geo.landmask.tif')[0]
            except:
                landmask_file = 'dummy'
            #print('debug l 1662: using U')
    else:
        pubdir = os.environ['LiCSAR_public']
        geoframedir = os.path.join(pubdir, str(int(frame[:3])), frame)
        geoifgdir = os.path.join(geoframedir,'interferograms',pair)
        geoepochsdir = os.path.join(geoframedir, 'epochs')
        hgtfile = os.path.join(geoframedir,'metadata',frame+'.geo.hgt.tif')
        Ufile = os.path.join(geoframedir,'metadata',frame+'.geo.U.tif')
        #print('debug l 1667: using U')
        landmask_file = os.path.join(geoframedir,'metadata',frame+'.geo.landmask.tif')
    if prefer_unfiltered:
        #orig files
        ext = 'diff_unfiltered_pha'
        ifg_pha_file = os.path.join(geoifgdir, pair + '.geo.' + ext + '.tif')
        if not os.path.exists(ifg_pha_file):
            #if stdout:
            print('WARNING: no unfiltered ifg exists here - loading the filtered diff_pha instead')
            ext = 'diff_pha'
            # will use only the filtered ifgs now..
            ifg_pha_file = os.path.join(geoifgdir,pair+'.geo.'+ext+'.tif')
        else:
            if stdout:
                print('loading the unfiltered ifg')
    else:
        ext = 'diff_pha'
        # will use only the filtered ifgs now..
        if stdout:
            print('loading the filtered diff_pha')
        ifg_pha_file = os.path.join(geoifgdir, pair + '.geo.' + ext + '.tif')
    coh_file = os.path.join(geoifgdir,pair+'.geo.cc.tif')
    #landmask_file = os.path.join(geoframedir,'metadata',frame+'.geo.landmask.tif')
    # load the files
    inpha = load_tif2xr(ifg_pha_file, fixnanzero=True)
    incoh = load_tif2xr(coh_file)
    if incoh.max() > 2:
        incoh.values = incoh.values/255
    if inpha.max() > 4:
        # in case we compressed this, stretching the 2 pi to 1-255 (0 for NaN)
        inpha = inpha.where(inpha != 0)
        inpha.values = (inpha.values - 1)/254 * 2 * np.pi - np.pi
    inmask = incoh.copy(deep=True)
    inmask.values = np.byte(incoh > 0)
    if do_landmask and os.path.exists(landmask_file):
        landmask = load_tif2xr(landmask_file)
        #landmask = xr.open_dataset(landmasknc)
        inmask.values = landmask.values * inmask.values
    else:
        landmask = None
    # create datacube
    ifg = xr.Dataset()
    ifg['pha'] = inpha
    ifg['coh'] = ifg['pha']
    ifg['coh'].values = incoh.values
    ifg['mask'] = ifg['pha']
    ifg['mask'].values = inmask.values
    # just to clean from memory
    inpha=''
    incoh=''
    # to load orig unw_file
    if unw:
        unw_file = os.path.join(geoifgdir,pair+'.geo.unw.tif')
        inunw = load_tif2xr(unw_file)
        ifg['unw'] = ifg['pha']
        ifg['unw'].values = inunw.values
    if mag:
        inmag = False
        for epoch in pair.split('_'):
            epochmli = os.path.join(geoepochsdir, epoch, epoch+'.geo.mli.tif' )
            if os.path.exists(epochmli):
                #print('debug: using mli of epoch '+str(epoch))
                if type(inmag) == type(False):
                    inmag = load_tif2xr(epochmli)
                else:
                    # ifg magnitude should be complex conjugate, i.e. intensity 'squared'
                    # but we will use only average here, for practical purposes - should be ok
                    inmag = (load_tif2xr(epochmli)+inmag)/2
        if type(inmag) == type(False):
            if stdout:
                print('no epoch mlis found, not using magnitude for pair '+pair)
        else:
            ifg['mag'] = ifg['pha']
            ifg['mag'].values = inmag.values
    ifg['mask_extent'] = ifg['pha'].where(ifg['pha'] == 0).fillna(1)
    # including hgt anyway - would be useful later
    if os.path.exists(hgtfile):
        try:
            inhgt = load_tif2xr(hgtfile)
            ifg['hgt'] = ifg['pha']
            ifg['hgt'].values = inhgt.values
            if os.path.exists(Ufile):
                inU = load_tif2xr(Ufile)
                ifg['U'] = ifg['pha']
                ifg['U'].values = inU.values
                #print('debug l 1730: using U')
        except:
            if stdout:
                print('ERROR in importing heights!')
                #hgtcorr = False
    if cliparea_geo:
        minclipx, maxclipx, minclipy, maxclipy = cliparea_geo.split('/')
        minclipx, maxclipx, minclipy, maxclipy = float(minclipx), float(maxclipx), float(minclipy), float(maxclipy)
        if minclipy > maxclipy:
            if stdout:
                print('you switched min max in crop coordinates (latitude). fixing')
            tmpcl = minclipy
            minclipy=maxclipy
            maxclipy=tmpcl
        if minclipx > maxclipx:
            if stdout:
                print('you switched min max in crop coordinates (longitude). fixing')
            tmpcl = minclipx
            minclipx=maxclipx
            maxclipx=tmpcl
        # now will clip it - lat is opposite-sorted, so need to slice from max to min in y
        ifg = ifg.sel(lon=slice(minclipx, maxclipx), lat=slice(maxclipy, minclipy))
    return ifg


def gaussfill(dapha, sigma=2, postfilter = False):
    #tempar_mag1 = np.ones_like(dapha)
    kernel = Gaussian2DKernel(x_stddev=sigma)
    #cpxarr = magpha2RI_array(tempar_mag1, dapha.values)
    i=1
    while np.max(np.isnan(dapha.values)):
        i = i+1
        print('gapfilling iteration '+str(i))
        if i>3:
            # no need to add more heavy iterations
            print('filling by nearest neighbours')
            dapha.values = interpolate_nans(dapha.values, method='nearest')
        else:
            #tofill = magpha2RI_array(tempar_mag1, dapha.values)
            tofill = pha2cpx(dapha.values)
            tofillR = np.real(tofill)
            tofillI = np.imag(tofill)
            filledR = interpolate_replace_nans(tofillR, kernel)
            filledI = interpolate_replace_nans(tofillI, kernel)
            dapha.values = np.angle(filledR + 1j*filledI)
    # but i need to finally smooth it a bit
    #cpxarr = magpha2RI_array(tempar_mag1, dapha.values)
    cpxarr = pha2cpx(dapha.values)
    if postfilter:
        cpxarr = filter_nan_gaussian_conserving(cpxarr, sigma=sigma*1.5, trunc=4)
    dapha.values = np.angle(cpxarr)
    return dapha


def gaussfill_nopha(da, sigma=2):
    kernel = Gaussian2DKernel(x_stddev=sigma)
    i=1
    while np.max(np.isnan(da.values)):
        i = i+1
        print('gapfilling iteration '+str(i))
        if i>5:
            # no need to add more heavy iterations
            print('filling by nearest neighbours')
            da.values = interpolate_nans(da.values, method='nearest')
        else:
            da.values = interpolate_replace_nans(da.values, kernel)
    return da


def interpolate_nans_pyinterp_phase(xrda):
    tofill = pha2cpx(xrda)
    tofillR = np.real(tofill)
    tofillI = np.imag(tofill)
    filledR = interpolate_nans_pyinterp(tofillR)
    filledI = interpolate_nans_pyinterp(tofillI)
    xrda.values = np.angle(filledR.values + 1j * filledI.values)
    return xrda


def interpolate_nans_pyinterp(xrda):
    try:
        # older version of pyinterp
        grid = pyinterp.backends.xarray.Grid2D(xrda, geodetic=False) #, increasing_axes=True)
        has_converged, filled = pyinterp.fill.gauss_seidel(grid)
        xrda.values=filled.T
    except:
        # pyinterp > 2026.06
        iterations, residual = pyinterp.fill.gauss_seidel(xrda.values) # this will directly fill the xrda.values!
    return xrda


def interpolate_nans_bivariate(xrda):
    xrdaa=xrda.sortby('lat').copy()
    i=1
    while np.max(np.isnan(xrdaa.values)):
        i = i + 1
        if i>3:
            xrdaa.values = interpolate_nans(xrdaa.values, method='nearest')
        else:
            inlon = xrdaa.interpolate_na(dim="lon", method="linear", fill_value="extrapolate")
            # inlat=xrda.sortby('lat')
            inlat = xrdaa.interpolate_na(dim="lat", method="linear", fill_value="extrapolate")
            count = (~inlon.isnull() * 1) + (~inlat.isnull() * 1)
            xrdaa = (inlon + inlat) / count
    return xrdaa


def lowpass_gauss(ifg_ml, thres=0.35, defomax=0, use_gold = True, goldwin=16, procdir = os.getcwd()):
    tmpdirunw = os.path.join(procdir, 'tmpunw')
    ifg_ml['origpha'] = ifg_ml['pha']
    if use_gold:
        print('warning, switched fully from Gaussian filtering to Goldstein fashion, also for lowpass')
        # change gauss filter to goldstein - takes longer but should be better
        mask = ifg_ml.mask.values
        dapha = ifg_ml.pha.where(mask != 0)
        ifg_ml['pha'].values = interpolate_nans(dapha.values, method='nearest')
        dd,cc = goldstein_filter_xr(ifg_ml['pha'], blocklen=goldwin)
        ifg_ml['pha'].values = dd.values
        mask = (cc>thres).fillna(0).values
        mask = ifg_ml.mask.fillna(0).values*mask
    else:
        radius = 15*get_resolution(ifg_ml)  #in 30x30 window.. should be ok to do
        ifg_ml = filter_ifg_ml(ifg_ml, radius = radius)
        ifg_ml['pha'] = ifg_ml['gauss_pha']  # pha is to unwrap
        mask = (ifg_ml.gauss_coh>thres).fillna(0).values
    
    # additionally remove islands that are smaller than 2x2 km
    lenthres = 2000 # m
    # resolution of orig ifg is expected 0.1 km
    mlres = get_resolution(ifg_ml, in_m=True)
    pixels = int(round(lenthres/mlres))
    maxpx = 16 * 16
    pixelsno = min(pixels ** 2, maxpx)
    #pixelsno = 7*7 # let's just have it in pixels
    npa=mask*1.0
    npa[npa==0]=np.nan
    mask=remove_islands(npa, pixelsno)
    mask=mask.astype(np.int8)
    
    #dapha = ifg_ml.pha.where(mask*ifg_ml.mask_full != 0)
    dapha = ifg_ml.pha.where(mask != 0)
    cpx = pha2cpx(dapha)
    real = np.real(cpx)
    imag = np.imag(cpx)
    # linearly interpolate in both real and imag - better than nearest but not perfect (gaussian fill would do better job)
    real = interpolate_nans(real, method='linear')
    imag = interpolate_nans(imag, method='linear')
    cpx = real + 1j * imag
    ifg_ml['pha'].values = np.angle(cpx)
    #ifg_ml['pha'].values = interpolate_nans(dapha.values, method='nearest')
    #ifg_ml['pha'].values = interpolate_nans(dapha.values, method='linear') # should be better here..
    #if not use_gold:
    #    # second filter
    #    ifg_ml = filter_ifg_ml(ifg_ml, radius = radius)
    #    ifg_ml['pha'] = ifg_ml['gauss_pha']  # pha is to unwrap
    #ifg_ml['pha'].values = gaussfill(dapha, sigma=2)   # low pass filter   # gives ugly results
    # unwrap and reduce that
    coh = ifg_ml.coh.fillna(0).values
    #tempar_mag1 = np.ones_like(ifg_ml.pha)
    #cpxarr = magpha2RI_array(tempar_mag1, ifg_ml.pha.values)
    #cpx = np.complex64(magpha2RI_array(tempar_mag1, ifg_ml.pha.fillna(0).values))
    cpx = np.complex64(pha2cpx(ifg_ml.pha.fillna(0).values))
    #unw = unwrap_np(cpx, coh, mask = mask, defomax = defomax, deltemp=True)      # it doesn't work well with mask!
    unw = unwrap_np(cpx, coh, defomax = 0, deltemp=True, tmpdir=tmpdirunw)
    unw = filter_nan_gaussian_conserving(unw, sigma=4, trunc=4) # a stronger filter should help...
    if 'toremove' in ifg_ml:
        ifg_ml['toremove'] = ifg_ml['toremove'] + unw # adding the lowpass to 'toremove' layer
    else:
        ifg_ml['toremove'] = ifg_ml['pha']
        ifg_ml.toremove.values = unw
    if 'origpha' in ifg_ml:
        ifg_ml['origpha'].values = wrap2phase(ifg_ml['origpha']-unw)
        ifg_ml['pha'].values = ifg_ml['origpha'].values  # needed in later stage
    if 'cpx' in ifg_ml:
        ifg_ml['cpx'].values = magpha2RI_array(ifg_ml.coh.values, ifg_ml.origpha.values)
    ifg_ml['unwlow'] = ifg_ml['pha']
    ifg_ml['unwlow'].values = unw
    return ifg_ml


def interpolate_nans(array, method='cubic'):
    """Interpolation of NaN values in a grid

    Args:
        array (np.array): numpy array with nans to interpolate
        method (string): interpolation method for griddata function, e.g. cubic

    Returns:
        np.array: interpolated grid
    """
    array = np.ma.masked_invalid(array)
    x = np.arange(0, array.shape[1])
    y = np.arange(0, array.shape[0])
    xx, yy = np.meshgrid(x, y)
    x1 = xx[~array.mask]
    y1 = yy[~array.mask]
    newarr = array[~array.mask]
    GD1 = interpolate.griddata((x1, y1), newarr.ravel(),(xx, yy),method=method)
    GD1 = np.array(GD1)
    return GD1


def runcmd(cmd, printcmd = True):
    """Runs command through os.system

    Args:
        cmd (string): command to run
        printcmd (boolean): if True, will do verbose
    """
    if printcmd:
        print(cmd)
        rc = os.system(cmd)
    else:
        #with nostdout():
        rc = os.system(cmd+' >/dev/null 2>/dev/null')
    if not rc == 0:
        print('WARNING - command did not exit as OK')


def magpha2RI_array(mag, pha):
    """Converts arrays of magnitude and phase to complex number array (real and imaginary)

    Args:
        mag (np.array): numpy array with magnitude values
        pha (np.array): numpy array with phase values

    Returns:
        np.array: complex number array
    """
    R = np.cos(pha) * mag
    I = np.sin(pha) * mag
    out = R + 1j*I
    return out

'''
def coh_from_phadiff(phadiff, winsize = 3):
    """Calculates coherence based on variance of interferogram, computed in window with given size

    Args:
        phadiff (np.array): interferogram
        winsize (int): window size

    Returns:
        np.array: coherence based on the variance
        
    """
    variance = ndimage.generic_filter(phadiff, np.var, size=winsize)
    outcoh = 1/np.sqrt(1+winsize*winsize*variance)
    return outcoh
'''

def coh_change(pre, post, winsize=8):
    """Calculates change of coherence from pre to post phase.

    Args:
        pre (np.ndarray): phase (interferogram) before the change
        post (np.ndarray): phase (interferogram) after the change
        winsize (int): as in coh_from_phadiff

    Returns:
        change coherence map (nd.array)
    """
    precoh = coh_from_phadiff(pre, winsize)
    postcoh = coh_from_phadiff(post, winsize)
    return postcoh - precoh

'''
# that would be cool, but ndimage.generic_filter does not support cpx :(
def coh_from_cpx(cpx, winsize=5):
    """Calculates the coherence in the way it should.

    Args:
        cpx (np.ndarray): interferogram
        winsize (int): window size

    Returns:
        np.ndarray: coherence
    """
    def getcoh(cpxpatch):
        amp = np.abs(cpxpatch)
        return np.abs(cpxpatch.sum()) / amp.sum()
    coh = ndimage.generic_filter(cpx, getcoh, size=winsize)
    return coh
'''

def coh_from_phadiff(phadiff, winsize=3):
    """Calculates coherence based on variance of interferogram, computed in window with given size

    Args:
        phadiff (np.ndarray): interferogram
        winsize (int): window size

    Returns:
        np.ndarray: coherence based on the variance

    """
    cpxdiff = pha2cpx(phadiff)
    variance = ndimage.generic_filter(np.real(cpxdiff), np.var, size=winsize)
    outcohr = 1 / np.sqrt(1 + 2*winsize * winsize * variance)
    variance = ndimage.generic_filter(np.imag(cpxdiff), np.var, size=winsize)
    outcohi = 1 / np.sqrt(1 + 2*winsize * winsize * variance)
    return (outcohr + outcohi) / 2


def filter_cpx_gauss(ifg_ml, sigma = 2, trunc = 4):
    """Gaussian-based spatial filter on complex numbers (interferogram)

    Args:
        ifg_ml (xr.Dataset): xarray dataset of the interferogram, must contain 'cpx' dataarray
        sigma (int): sigma parameter to gaussian filter
        trunc (int): trunc parameter to gaussian filter

    Returns:
        xr.Dataarray: filtered complex numbers dataarray
    """
    # tried with R, I separately --- EXACT same result as if using cpx numbers...
    R = np.real(ifg_ml.cpx.values)
    I = np.imag(ifg_ml.cpx.values)
    #
    gR = filter_nan_gaussian_conserving(R, sigma=sigma, trunc=trunc)
    gI = filter_nan_gaussian_conserving(I, sigma=sigma, trunc=trunc)
    #
    gauss_cpx = gR + 1j*gI
    # ok, but this is possible only with new numpy:
    #gauss_cpx = filter_nan_gaussian_conserving(ifg_ml.cpx.values, sigma=sigma, trunc=trunc)
    gauss_xr = ifg_ml['cpx'].copy(deep=True)
    #
    gauss_xr.values = gauss_cpx
    return gauss_xr


def filter_nan_gaussian_conserving(arr, sigma, trunc):
    """Apply a gaussian filter to an array with nans.
    
    based on:
    https://stackoverflow.com/questions/18697532/gaussian-filtering-a-image-with-nan-in-python
    
    Intensity is only shifted between not-nan pixels and is hence conserved.
    The intensity redistribution with respect to each single point
    is done by the weights of available pixels according
    to a gaussian distribution.
    All nans in arr, stay nans in gauss.
    
    Args:
        arr (np.array): array of real numbers to filter by Gaussian kernel
        sigma (int): sigma parameter to gaussian filter
        trunc (int): trunc parameter to gaussian filter

    Returns:
        np.array: filtered real numbers array
    """
    nan_msk = np.isnan(arr)
    loss = np.zeros(arr.shape)
    loss[nan_msk] = 1
    loss = ndimage.gaussian_filter(
            loss, sigma=sigma, truncate=trunc, mode='constant', cval=1)
    gauss = arr.copy()
    gauss[nan_msk] = 0
    gauss = ndimage.gaussian_filter(
            gauss, sigma=sigma, truncate=trunc, mode='constant', cval=0)
    gauss[nan_msk] = np.nan
    gauss += loss * arr
    return gauss


def create_preview_bin(binfile, width, ftype = 'unw'):
    """Use of cpxfiddle to create simple preview PNG rasters from binary files

    Args:
        binfile (string): path to the binary file to generate preview from
        width (int): width of the binary file
        ftype (string): filetype. Supported types: unw, pha, coh, mag

    Returns:
        string: filename of the generated preview png file
    """
    r=''
    if ftype == 'unw':
        q='normal'
        f='r4'
        c='jet'
        r='-r -20,20'
    elif ftype == 'pha':
        q='phase'
        f='cr4'
        c='jet'
    elif ftype == 'coh':
        q='normal'
        f='r4'
        c='gray'
        r='-r 0,1'
    elif ftype == 'mag':
        q='mag'
        f='cr4'
        c='gray'
    else:
        print('wrong ftype - choose one of: unw,pha,coh,mag')
        return
    outfile = binfile+'.png'
    runcmd('cpxfiddle -w {0} -o sunraster -q {1} -f {2} -c {3} {4} {5} > {6} 2>/dev/null'.format(str(width), q, f, c, r, binfile, binfile+'.ras'))
    runcmd('convert -resize 700x {0} {1}'.format(binfile+'.ras',outfile))
    rc = os.system('rm {0}'.format(binfile+'.ras'))
    return outfile

'''
try:
    def resize_bin(inbin, inwid, inlen, outbin, outwid, outlen, dtype = np.byte, intertype = cv2.INTER_NEAREST):
        """Use of cv2 to interpolate/resize binary file to new dimensions

        Args:
            inbin (string): path to the binary file
            inwid (int): width of the input binary file
            inlen (int): length of the input binary file
            outbin (string): path to the output binary file
            outwid (int): target width of the output binary file
            outlen (int): target length of the output binary file
            dtype (string): data type of the binary, e.g. np.byte
            intertype (string): type of interpolation for cv2, e.g. cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC
        """
        a = np.fromfile(inbin, dtype=dtype).reshape(inlen, inwid)
        #use cv2.INTER_CUBIC for upsample np.float32 data ...
        #a = a - np.nanmedian(a)
        out = cv2.resize(a,dsize=(outwid,outlen), interpolation=intertype)
        out.astype(dtype).tofile(outbin)
        return
except:
    print('error loading resize_bin function - cascade will not work (install cv2)')
'''


def RI2cpx(R, I, cpxfile):
    """Convert real and imaginary binary files to a complex number binary file. Obsolete function.
    
    Args:
        R (string): path to the binary file with real values
        I (string): path to the binary file with imaginary values
        cpxfile (string): path to the binary file for complex output
    """
    # we may either load R, I from file:
    if type(R) == type('str'):
        r = np.fromfile(R, dtype=np.float32)
        i = np.fromfile(I, dtype=np.float32)
    else:
        r = R.astype(np.float32).ravel()
        i = I.astype(np.float32).ravel()
    cpx = np.zeros(len(r)+len(i))
    cpx[0::2] = r
    cpx[1::2] = i
    cpx.astype(np.float32).tofile(cpxfile)


def remove_islands(npa, pixelsno = 50):
    """Removes isolated clusters of pixels from numpy array npa having less than pixelsno pixels.
    
    Args:
        npa (np.array): (unwrapped) interferogram with NaNs
        pixelsno (int): minimum number of pixels in isolated clusters (connected components)
    
    Returns:
        np.array: array after removing islands
    """
    #check the mask - should be 1 for islands and 0 for nans
    print('removing clusters of size below '+str(pixelsno)+' pixels.')
    mask = ~np.isnan(npa)
    islands, ncomp = ndimage.label(mask)
    for i in range(ncomp):
        #island = islands == i # need to get this one right
        #island = npa[islands==i]
        numofpixels = len(mask[islands==i])
        if numofpixels < pixelsno:
            npa[islands==i] = np.nan
    return npa

# mask - as just 'mask' seems ok!
'''
# preview using pha_ml that was 3x3-multilooked
from lics_unwrap import *
import shutil
import matplotlib.pyplot as plt

bovltif = 'mai_143A_20230327_20230402_nn.pha_ml.tif'
cohtif = 'mai_143A_20230327_20230402_nn.coh_ml.tif'
ml = 1
maskname = 'mask' # but best to cut conncomps by the faultline....
outname = 'azi_fix_cc_per_bovl'
maskname = 'mask_full' # but best to cut conncomps by the faultline....
outname = 'azi_fix_cc_fullmasked'
azitif = 'azioffs_orig.tif'
azi_is_in_rad = False
ifg = bovl_unwrap(bovltif, cohtif, ml, maskname, azitif, azi_is_in_rad)
ifg = ifg.drop_vars('cpx')
ifg.to_netcdf(outname+'.nc')
export_xr2tif(ifg['unw_azifixed'], outname+'.tif')

# let's try unwrap per conncomp
azioffs = load_tif2xr(azitif)
azioffs = azioffs.where(azioffs != 0)  # maybe helps?
dfDC = 4370
azioffs = mm2rad_azimuth(azioffs * 1000, dfDC=dfDC)
# one more try with prevest:
prevest=azioffs
ifg = process_ifg_pair(
     bovltif,
     cohtif,
     ml=ml,
     fillby='nearest',
     thres=0.2,
     smooth=False,
     lowpass=False,
     goldstein=True,
     specmag=False,
     spatialmask_km=2.0,
     defomax=0.6,
     gacoscorr=False,
     pre_detrend=False,
     add_resid=True, 
     prevest=prevest)


#### proper way:
import shutil
import lics_vis as lv
azioffs = load_tif2xr(azitif, fixnanzero=True)
azioffs = mm2rad_azimuth(azioffs * 1000) #, dfDC=4370)
bovlifg = load_tif2xr(bovltif)
azioffs = azioffs.interp_like(bovlifg, method="nearest") # nearest?
coh = load_tif2xr(cohtif)
coh.values[coh.values>1] = 1 # this was an issue ...
geojsonfile = 'myanmar_simple_fault.geojson'
faultrst = load_vector2grid(geojsonfile, bovlifg) # this is 1 where there is bovl - need to set mask to zero there
# create burst extent mask, and coh-based mask_full as well (not sure what will be better)
mask_full = (coh>0.2)*1
mask_full = (faultrst==0)*1 * mask_full
mask = (coh>0)*1
mask = (faultrst==0)*1 * mask
# ok, now let's calc conncomp:
concompxr = mask != 0
concomp, ncomp = ndimage.label(concompxr)
concompxr.values = concomp  # 78 components
concompxr.attrs['long_name'] = 'connected components'
# now unwrap each component separately, and add result to overall unwxr:
unwxr = bovlifg.copy()*np.nan
unwxr.attrs['long_name'] = 'unwrapped [rad]'
azioffsf = azioffs.copy()*np.nan
for comp in range(1, ncomp):    # 0 should be background (but is it so always?)
    print(f'Component {comp}/{ncomp-1}')
    selazi = azioffs.where(concompxr == comp).copy()
    selpha = bovlifg.where(concompxr == comp).copy()
    selcoh = coh.where(concompxr == comp).copy()
    if selcoh.count() < 5: # drop small areas
        continue
    # clip to small area an unwrap it:
    boundstr = get_valid_bounds(selpha)
    selifg = load_from_xrs(selpha, selcoh, cliparea_geo = boundstr)
    #######
    #mask_cohthre = (selifg['coh']>0.2 * 1).copy()
    #selifg['pha']=interpolate_nans_pyinterp_phase(selifg.pha.where(selifg.coh>0.2))
    #selifg['coh']=interpolate_nans_pyinterp(selifg.coh)
    #selifg['mask'] = selifg['mask']*0+1
    #selifg['mask_extent'] = selifg['mask_extent']*0+1
    #selifg['cpx'].values = magpha2RI_array(selifg.coh.values, selifg.pha.values)
    #######
    selazi = selazi.interp_like(selifg) #.copy() # or no need?
    if selazi.count() < 5: # drop small areas
        print('no azi off values above threshold - skipping')
        continue
    selazif = filter_bovl_global(selazi, method='quadratic') #, mask_back = False) # or
    azioffsf = selazif.where(~np.isnan(selazi)).combine_first(azioffsf)
    # now i can use selazi for prevest, although not sure if this is the best?
    # prevest = None  # or:
    prevest = selazif.copy()
    with nostdout():
        tmpdir='bagr'
        if os.path.exists(tmpdir):
            shutil.rmtree(tmpdir)
        os.mkdir(tmpdir)
        try:
            selifg = process_ifg_core(selifg, ml = 1, fillby = 'gauss', thres = 0.2, tmpdir=tmpdir,
                smooth = False, lowpass = False, goldstein = True, specmag = False,
                defomax = 1.4, hgtcorr = False, gacoscorr = False, pre_detrend = False,
                cliparea_geo = None, outtif = None, prevest = prevest, 
                add_resid = True,  rampit=False, subtract_gacos = False,
                spatialmask_km = 2.0)
            selifg2 = selifg.where(mask_full==1)
        except:
            print('some error')
    if not 'unw' in selifg:
        print('some error in unwrapping')
        continue
    seldif = selifg['unw'] - selazi
    print(f'overall diff: {float(seldif.median())}')
    unwxr = (selifg['unw']-seldif.median()).combine_first(unwxr)


export_xr2tif(unwxr, 'unwsep.mask.02.tif')
export_xr2tif(unwxr, 'unwsep.mask.02.bck.tif')
# selazi = filter_savgol2d_xr(selazi, window_length=51, polyorder=2)


########## TEST FOR A COMP

comp=40
selazi = azioffs.where(concompxr == comp).copy()
selpha = bovlifg.where(concompxr == comp).copy()
selcoh = coh.where(concompxr == comp).copy()
# clip to small area an unwrap it:
boundstr = get_valid_bounds(selpha)
selifg = load_from_xrs(selpha, selcoh, cliparea_geo = boundstr)
#######
cohthre = 0.35
# mask_cohthre = (selifg['coh']>cohthre * 1).copy()
mask_extent = (~np.isnan(selifg['coh']) * 1).copy()
origpha = (selifg.pha*mask_extent).copy()
phadis = selifg.pha.where(selifg.coh>cohthre).copy()
phadis.values = remove_islands(phadis.values, 7)
mask_cohthre = (~np.isnan(phadis) * 1).copy()
selifg['pha']=interpolate_nans_pyinterp_phase(phadis) # yes, takes time, but useful
#selifg['coh']=interpolate_nans_pyinterp(selifg.coh)
selifg['coh']=selifg['coh'].fillna(0.01)
selifg['mask'] = selifg['mask']*0+1
selifg['mask_extent'] = selifg['mask_extent']*0+1
selifg['cpx'].values = magpha2RI_array(selifg.coh.values, selifg.pha.values)
# lv.plot3(selifg.pha, selifg.coh, selifg0.unw.where(selifg.coh>0.35))
#######
selazi = azioffs.interp_like(selifg) #.copy() # or no need?
selazif = filter_bovl_global(selazi, method='quadratic') #, mask_back = False) # or
# now i can use selazi for prevest, although not sure if this is the best?
# prevest = None  # or:
prevest = selazif.copy()

tmpdir='bagr'
if os.path.exists(tmpdir):
    shutil.rmtree(tmpdir)

os.mkdir(tmpdir)
try:
    selifg = process_ifg_core(selifg, ml = 1, fillby = 'gauss', thres = 0, tmpdir=tmpdir,
        smooth = False, lowpass = False, goldstein = True, specmag = False,
        defomax = 1.2, hgtcorr = False, gacoscorr = False, pre_detrend = False,
        cliparea_geo = None, outtif = None, prevest = prevest, 
        add_resid = False,  rampit=False, subtract_gacos = False,
        spatialmask_km = 0)
    selifg = selifg.where(mask_extent==1)
    selifg2 = selifg.where(mask_cohthre==1)
except:
    print('some error')

seldif = selifg2['unw'] - selazi  # these are good values..
print(f'overall diff: {float(seldif.median())}')
# add resids (unwrap it?):
cpx=pha2cpx(wrap2phase((origpha - wrap2phase(selifg['unw'])).fillna(0).values))
coh = selifg.coh.fillna(0).values
unwresid = unwrap_np(cpx, coh, defomax=0, deltemp=True)

unwfull = selifg['unw']-seldif.median()
unw = selifg2['unw']-seldif.median()
unwfullresid = unwfull + unwresid # *mask_extent

unwfullxr = (unwfull).combine_first(unwfullxr)
unwfullresidxr = (unwfull).combine_first(unwfullresidxr)
unwxr = (unw).combine_first(unwxr)



ha = selifg['unw']-seldif.median()
haa = selifg2['unw']-seldif.median()
haaa = selazi
lv.plot3(ha, haa, haaa)
    
lv.plot3(selifg.filtpha, selifg.unw, selifg.pha)
lv.plot3(selifg0.filtpha, selifg0.unw, selifg0.pha)
lv.plot3(selifg0.filtpha, selifg0.unw, selifg2.unw)
'''
def get_valid_bounds(gridxr, return_string = True):
    ''' This will return either lon1/lon2/lat1/lat2 string or min/max lon/lat numbers'''
    mask = gridxr.notnull()
    lons = gridxr['lon'].where(mask.any("lat"), drop=True)
    lats = gridxr['lat'].where(mask.any("lon"), drop=True)
    minlon, maxlon = lons.min().item(), lons.max().item()
    minlat, maxlat = lats.min().item(), lats.max().item()
    if return_string:
        return f"{minlon}/{maxlon}/{minlat}/{maxlat}"
    else:
        return minlon, maxlon, minlat, maxlat



def aos_bovl_unwrap(azitif = '021D_azi.tif', bovltif = 'mai_021D_20230105_20230306_nn.pha.tif',
             cohtif = 'mai_021D_20230105_20230306_nn.coh.tif', geojsonfile = 'fault_tr/simple_fault_2023-2-14.shp',
             outstr = '021D_aos_unw_03_ml8',
             preml = 8, use_cohlike = True, cohthre = 0.5):
    '''

    Args:
        azitif:
        bovltif:
        cohtif:
        geojsonfile:
        outstr:
        preml: multilook before processing (use factor 5 or so.. no ml will take ages)
        use_cohlike: cohlike is coherence re-estimate (something like filtered coh - but will work only if multilooking)
        cohthre: 0.5 is fine for cohlike

    Returns:

    '''
    # from lics_unwrap import *
    '''
    azitif = '021D_azi.tif'
    bovltif = 'mai_021D_20230105_20230306_nn.pha.tif'
    cohtif = 'mai_021D_20230105_20230306_nn.coh.tif'
    geojsonfile = 'myanmar_simple_fault.geojson'
    geojsonfile = 'fault_tr/simple_fault_2023-2-14.shp'  # both shp and geojson work ok
    outstr = '021D_aos_unw_03_ml8'
    concomp_use_fullmask = False # not best idea to enable this..
    preml = None
    preml = 5
    preml = 8
    use_cohlike = True
    cohthre = 0.2
    cohthre = 0.3 #5
    cohthre = 0.5 # for cohlike.. (or 0.6 if preml==5)
    '''
    if preml == 1:
        preml = None
    concomp_use_fullmask = False  # not best idea to enable this..
    #### proper way:
    import shutil
    # import lics_vis as lv
    azioffs = load_tif2xr(azitif, fixnanzero=True)
    azioffs = mm2rad_azimuth(azioffs * 1000)  # , dfDC=4370)
    bovlifg = load_tif2xr(bovltif)
    coh = load_tif2xr(cohtif)
    if coh.max() > 10:  # means this is probably in 0-255
        coh = coh/255
    coh.values[coh.values > 1] = 1  # this was an issue ...
    if preml:
        ifg = load_from_xrs(bovlifg, coh)
        ifg = multilook_normalised(ifg, ml=preml, hgtcorr=False, pre_detrend=False)
        if use_cohlike:
            coh = ifg['cohlike'].copy()
        else:
            coh = ifg['coh'].copy()
        bovlifg = ifg['pha'].copy()
        ifg = None
        #
    azioffs = azioffs.interp_like(bovlifg, method="nearest")  # nearest?
    faultrst = load_vector2grid(geojsonfile, bovlifg)  # this is 1 where there is bovl - need to set mask to zero there
    if concomp_use_fullmask:
        # create burst extent mask, and coh-based mask_full as well (not sure what will be better)
        mask = (coh > cohthre) * 1
        mask = (faultrst == 0) * 1 * mask
    else:
        # ok, but i prefer using only mask_extent, so:
        mask = (coh > 0) * 1
        mask = (faultrst == 0) * 1 * mask
    #
    # ok, now let's calc conncomp:
    concompxr = mask != 0
    concomp, ncomp = ndimage.label(concompxr)
    concompxr.values = concomp  # 78 components
    concompxr.attrs['long_name'] = 'connected components'
    # now unwrap each component separately, and add result to overall unwxr:
    unwxr = bovlifg.copy() * np.nan
    unwxr.attrs['long_name'] = 'unwrapped [rad]'
    unwfullresidxr = unwxr.copy()
    unwfullxr = unwxr.copy()
    azioffsf = azioffs.copy() * np.nan
    for comp in range(1, ncomp):  # 0 should be background (but is it so always?)
        try:
            print(f'Component {comp}/{ncomp - 1}')
            selazi = azioffs.where(concompxr == comp).copy()
            selpha = bovlifg.where(concompxr == comp).copy()
            selcoh = coh.where(concompxr == comp).copy()
            # clip to small area an unwrap it:
            boundstr = get_valid_bounds(selpha)
            selifg = load_from_xrs(selpha, selcoh, cliparea_geo=boundstr)
            # selazi = azioffs.interp_like(selifg)  # .copy() #?  #i want full rectangle of values for better fitting
            selazi = selazi.interp_like(selifg)  # .copy() #?  #i want full rectangle of values for better fitting
            if np.isnan(selazi.max()):
                print('full nans - skipping this component')
                continue
            #######
            # mask_cohthre = (selifg['coh']>cohthre * 1).copy()
            mask_extent = (~np.isnan(selifg['coh']) * 1).copy()
            origpha = (selifg.pha * mask_extent).copy()
            phadis = selifg.pha.where(selifg.coh > cohthre).copy()
            phadis.values = remove_islands(phadis.values, 7)
            mask_cohthre = (~np.isnan(phadis) * 1).copy()
            print('Gauss-Seidel nanfilling (slow but useful)')
            selifg['pha'] = interpolate_nans_pyinterp_phase(phadis)  # yes, takes time, but useful
            # selifg['coh']=interpolate_nans_pyinterp(selifg.coh)
            selifg['coh'] = selifg['coh'].fillna(0.01)
            selifg['mask'] = selifg['mask'] * 0 + 1
            selifg['mask_extent'] = selifg['mask_extent'] * 0 + 1
            selifg['cpx'].values = magpha2RI_array(selifg.coh.values, selifg.pha.values)
            # lv.plot3(selifg.pha, selifg.coh, selifg0.unw.where(selifg.coh>0.35))
            # lv.plot3(selpha, selcoh, selazi)
            #######
            print('Filtering azi offsets - quadratic function')
            selazif = filter_bovl_global(selazi, method='quadratic')  # , mask_back = False) # or
            azioffsf = selazif.where(mask_extent==1).combine_first(azioffsf)
            #
            #
            # now i can use selazi for prevest, although not sure if this is the best?
            # prevest = None  # or:
            prevest = selazif.copy()
            # tmpdir = 'bagr'
            folder_name = azitif.split('/')[-1].split('.')[0]
            tmpdir = f'bagr_{folder_name}'
            if os.path.exists(tmpdir):
                shutil.rmtree(tmpdir)
            #
            os.mkdir(tmpdir)
            try:
                selifg = process_ifg_core(selifg, ml=1, fillby='gauss', thres=0, tmpdir=tmpdir,
                                          smooth=False, lowpass=False, goldstein=True, specmag=False,
                                          defomax=1.2, hgtcorr=False, gacoscorr=False, pre_detrend=False,
                                          cliparea_geo=None, outtif=None, prevest=prevest,
                                          add_resid=False, rampit=False, subtract_gacos=False,
                                          spatialmask_km=0, snaphu_init = 'MCF')
                selifg = selifg.where(mask_extent == 1)
                # selifg2 = selifg.where(mask_cohthre == 1)
            except:
                print('some error')
            # seldif = selifg['unw'] - selazi  # these are good values, so let's use unfiltered azis..
            seldif = selifg['unw'] - selazif
            seldif = float(seldif.median())
            print(f'overall diff unw from azioffs: {seldif} rad')
            # add resids (unwrap it?) -> unwfullresid
            residpha = wrap2phase((origpha - wrap2phase(selifg['unw'])).fillna(0).values)
            cpx = pha2cpx(residpha)
            cohx = selifg.coh.fillna(0).values
            unwresid = unwrap_np(cpx, cohx, defomax=1.2, deltemp=True)
            unwfull = selifg['unw'] - seldif
            unwfullresid = unwfull + unwresid - np.nanmedian(unwresid) # I assume resids should be around 0, if not, it is unw error
            seldif = unwfullresid - selazif
            seldif = float(seldif.median())
            print(f'overall diff unw+unwresids from azioffs: {seldif} rad')
            unwfullresid = unwfullresid - seldif
            # try without unwrapping them -> unw
            unw = selifg['unw'] + residpha  # - seldif
            seldif = unw - selazif
            seldif = float(seldif.median())
            print(f'overall diff unw+resids from azioffs: {seldif} rad')
            unw = unw - seldif
            # just add to xrs:
            unwfullxr = (unwfull).combine_first(unwfullxr)
            unwfullresidxr = (unwfullresid).combine_first(unwfullresidxr)
            unwxr = (unw).combine_first(unwxr)
            #
            # unw = unwfullresid_masked_xr.interp_like(selifg, method='nearest') # this is just a clip
            # unw = unw.where(mask_extent==1)
            # seldif = unw - azioffsf
            # print(f'overall diff: {float(seldif.median())}')
            # unw = unw - seldif.median() # near it to the azioffsf
            # unwfullresid_masked_xr = unw.combine_first(unwfullresid_masked_xr)
        except:
            print('error ')
            continue
    #
    #
    export_xr2tif(coh, outstr + '.coh_ml.tif')
    export_xr2tif(azioffsf, outstr+'.azioffs_filt.tif')
    resid = unwfullresidxr.copy()
    resid.values = wrap2phase(unwfullresidxr - unwfullresidxr.median() - bovlifg)  # .fillna(0).values))
    resid.values = wrap2phase(resid - resid.median())
    export_xr2tif(resid, outstr+'.unwfullres.residpha.tif')
    unwfullresidxr = unwfullresidxr - resid
    unwfullresid_masked_xr = unwfullresidxr.where(coh>cohthre)
    export_xr2tif(unwfullresid_masked_xr, outstr+'.unwfullres.masked.tif')
    unwfullresid_masked_xr.values = remove_islands(unwfullresid_masked_xr.values, 9)
    export_xr2tif(unwfullresid_masked_xr, outstr+'.unwfullres.masked.b.tif')
    resid = unwxr.copy()
    resid.values = wrap2phase(unwxr - unwxr.median() - bovlifg)  # .fillna(0).values))
    resid.values = wrap2phase(resid - resid.median())
    export_xr2tif(resid, outstr + '.unw.residpha.tif')
    unwxr = unwxr - resid
    export_xr2tif(unwxr, outstr+'.unw.tif') #unwsep.mask.02.tif')
    export_xr2tif(unwfullxr, outstr+'.unwfull.tif')  # unwsep.mask.02.tif')
    export_xr2tif(unwfullresidxr, outstr+'.unwfullres.tif')  # unwsep.mask.02.tif')
    export_xr2tif(unwfullxr.where(coh>cohthre), outstr + '.unwfull.masked.tif')
    export_xr2tif(unwxr.where(coh>cohthre), outstr + '.unw.masked.tif')
    # export_xr2tif(unwxr, 'unwsep.mask.02.bck.tif')

'''
for relorb in ['014A', '021D', '116A', '123D']:
    print(relorb)
    unwmtif=relorb+'.unw.m.tif'
    rngtif=relorb+'_rng_filtered.tif'
    unwxr = load_tif2xr(unwmtif)
    offxr = load_tif2xr(rngtif)
    offxr = offxr.interp_like(unwxr, method='nearest')
    unwxr = align_unw_with_offsets_conncomp(unwxr, offxr)
    export_xr2tif(unwxr, relorb+'.unw.m.rngaligned.tif')
'''
def align_unw_with_offsets_conncomp(unwxr, offxr):
    ''' Aligns unwrapped interferogram with offsets, using connected components (conncomp)'''
    concompxr = ~np.isnan(unwxr)
    concomp, ncomp = ndimage.label(concompxr)
    concompxr = unwxr.fillna(0)*0
    concompxr.values = concomp
    outxr = unwxr.fillna(0)*0
    for comp in range(ncomp):
        seloff = offxr.where(concompxr == comp)
        selunw = unwxr.where(concompxr == comp)
        seldif = selunw - seloff
        if np.isnan(seldif.median()):
            continue
        outxr = outxr.fillna(0)+(selunw-seldif.median()).fillna(0)
    return outxr.where(outxr != 0)


def clip2valid(gridxr):
    ''' Helper function to clip to smaller region'''
    mask = gridxr.notnull()
    lons = gridxr['lon'].where(mask.any("lat"), drop=True)
    lats = gridxr['lat'].where(mask.any("lon"), drop=True)
    #
    clipped = gridxr.sel(
        lon=slice(lons.min().item(), lons.max().item()),
        lat=slice(lats.max().item(), lats.min().item())
    )
    return clipped


def bovl_unwrap(bovltif, cohtif, ml=1, maskname = 'mask_full', azitif = 'azis/inrad.tif', azi_is_in_rad = True):
    if azitif:
        azioffs = load_tif2xr(azitif)
    # print('WARNING - TEMPORARY SIGN CHANGE - CHANGE IT BACK PLS!!!')
    # azioffs = azioffs*(-1)
    if not azi_is_in_rad:
        azioffs = azioffs.where(azioffs != 0)  # maybe helps?
        # recalculate to radians
        print('WARNING, using default dfDC - best to set yours')
        dfDC = 4370
        azioffs = mm2rad_azimuth(azioffs * 1000, dfDC=dfDC)
    ifg = process_ifg_pair(
     bovltif,
     cohtif,
     ml=ml,
     fillby='nearest',
     thres=0.2,
     smooth=False,
     lowpass=False,
     goldstein=True,
     specmag=False,
     spatialmask_km=2.0,
     defomax=0.6,
     gacoscorr=False,
     pre_detrend=False,
     add_resid=False )
    azioffs = azioffs.interp_like(ifg.pha) # just in case..
    concomask = ifg[maskname] != 0
    concomp, ncomp = ndimage.label(concomask)
    ifg['concomp'] = ifg.conncomp.copy()
    ifg.concomp.values = concomp
    ifg['unw_azifixed'] = ifg['unw'].fillna(0)*0
    for comp in range(ncomp):
        selazi = azioffs.where(ifg.concomp == comp)
        selunw = ifg.unw.where(ifg.concomp == comp)
        seldif = selunw - selazi
        # print('Shifting by ...seldif.mean())
        ifg['unw_azifixed'] = ifg['unw_azifixed'].fillna(0)+(selunw-seldif.median()).fillna(0)
    # print('WARNING 2: changed also unw - please remove this after the GAFA text')
    # ifg['unw_azifixed'] = ifg['unw_azifixed']*(-1)
    # ifg['unw'] = ifg['unw'] * (-1)
    return ifg


# FILTERING - experiments with rubber-sheet resampling - the filter below is better than median as it keeps 'edges' (e.g. faults)
# perhaps winsize=64 and bins=10 is ... 'optimal', but must be better tested (i check few options now)

from scipy.ndimage import generic_filter
'''
def filterhistmed(block, amin, amax, bins=20): #, medbin=True):
    """Support function to be used with generic_filter (where only 1D array is passed, expecting one output->using median here only)
    """
    if np.isnan(block).all():
        return np.nan
    histc, histe = np.histogram(block,range=(amin,amax), bins=bins)
    histmax=np.argmax(histc)
    minval=histe[histmax]
    maxval=histe[histmax+1]
    #
    bb=block[block>minval]
    bb=bb[bb<maxval]
    return np.nanmedian(bb)


def filter_histmed_ndarray(ndarr, winsize=32, bins=20):
    """Main filtering function, works with both numpy.ndarray and xr.DataArray
    """
    #footprint=disk(winsize)
    amin=np.nanmin(ndarr)
    amax=np.nanmax(ndarr)
    footprint=unit_circle(int(winsize/2))
    return generic_filter(ndarr, filterhistmed, footprint=footprint, mode='constant', cval=np.nan,
                      extra_keywords= {'amin': amin, 'amax':amax, 'bins':bins})
'''


def get_disk_ones(block):
    mask=np.zeros(block.shape) #should be square
    #nyquistlen=int(mask.shape[0]/2+0.5) + 1 #+ extrapx
    circle=unit_circle(int(mask.shape[0]/2+0.5)-1) #will contain +1 px for zero
    i=int((mask.shape[0]-circle.shape[0])/2+0.5)
    j=int((mask.shape[1]-circle.shape[1])/2+0.5)
    mask[i:i+circle.shape[0],j:j+circle.shape[1]]=circle
    mask[mask==0]=np.nan
    return mask


def filterhistmed(block, amin, amax, bins=20, medbin=True, circleblock = False):
    """Support function to be used with generic_filter (where only 1D array is passed, expecting one output->using median here only
    """
    if np.isnan(block).all():
        return np.nan
    if circleblock:
        try:
            block=get_disk_ones(block)*block
        except:
            print('warning: conversion to circle block did not work')
            pass
    histc, histe = np.histogram(block,range=(amin,amax), bins=bins)
    histmax=np.argmax(histc)
    #minval=histe[histmax]
    #maxval=histe[histmax+1]
    # tiny update
    if histmax == 0:
        histmax=1
    elif histmax == bins-1:
        histmax = bins-2
    minval=histe[histmax-1]
    maxval=histe[histmax+2]
    # add median or interpolate:
    if medbin:
        bb=block[block>minval]
        bb=bb[bb<maxval]
        outval = np.nanmedian(bb)
    else:
        try:
            blockxr=xr.DataArray(block)
            blockxr.values=interpolate_nans(blockxr.where(blockxr>minval).where(blockxr<maxval).values, method='linear')
            blockxr.values=interpolate_nans(blockxr.values, method='nearest') # just to be sure..
            outval = float(blockxr.values[int(block.shape[0]/2),int(block.shape[1]/2)])
        except:
            outval = np.nan
    return outval


def filter_histmed_ndarray(ndarr, winsize=32, bins=20, medbin=True):
    """Main filtering function, works with both numpy.ndarray and xr.DataArray
    Args:
        medbin (boolean): if False, it will interpolate (fit) the central value from the bin subset. otherwise returns its median
    """
    #footprint=disk(winsize)
    amin=np.nanmin(ndarr)
    amax=np.nanmax(ndarr)
    footprint=unit_circle(int(winsize/2))
    return generic_filter(ndarr, filterhistmed, footprint=footprint, mode='constant', cval=np.nan,
                      extra_keywords= {'amin': amin, 'amax':amax, 'bins':bins, 'medbin':medbin})


# main_unwrap(binCPX, bincoh, binmask, outunwbin, width, bin_est
def main_unwrap(cpxbin, cohbin, maskbin = None, outunwbin = 'unwrapped.bin',
                width = 0, est = None, bin_pre_remove = None, conncomp=False, defomax = 0.6, printout = True, snaphu_init = 'MCF'):
    '''Main function to perform unwrapping with snaphu.
    
    Args:
        cpxbin (string): path to cpxfloat32 binary interferogram to unwrap
        cohbin (string): path to float32 binary for coherence
        maskbin (string or None): path to mask binary
        outunwbin (string): path to output unwrapped binary
        width (int): width of binary raster
        est (string or None): path to coarse estimate binary (float32)
        bin_pre_remove (string or None): path to float32 binary to remove from est, prior to unwrapping
        conncomp (boolean): whether to save connected components
        defomax (float): max defo cycles
        printout (boolean): controls verbosity of text output
    '''
    #print('WARNING - we skip using mask here, as snaphu -M really does not do good job. need to change for AH+KS solution soon')
    #maskbin = None
    # TODO: make_snaphu_costs(mask, costsfile = ''
    if width == 0:
        print('error - width is zero')
        return False
    if bin_pre_remove and est:
        # we will remove phase from the est, prior to processing
        est_np = np.fromfile(est, dtype=np.float32)
        est_rem = np.fromfile(bin_pre_remove, dtype=np.float32)
        est_np = est_np - est_rem
        est_np.tofile(est)
        est_np = ''
        est_rem = ''
    if printout:
        print('processing by snaphu')
    prefix = os.path.dirname(cpxbin)+'/'
    snaphuconffile = make_snaphu_conf(prefix, defomax, initmethod=snaphu_init)
    extracmd = ''
    if est:
        extracmd = "-e {}".format(est)
    if conncomp:
        conncompfile=outunwbin+'.conncomp'
        extracmd = extracmd+' -g {}'.format(conncompfile)
    starttime = time.time()
    if not maskbin:
        snaphucmd = 'snaphu -f {0} -o {1} -c {2} {3} {4} {5}'.format(snaphuconffile, outunwbin, cohbin, extracmd, cpxbin, str(width))
    else:
        snaphucmd = 'snaphu -f {0} -M {1} -o {2} -c {3} {4} {5} {6}'.format(snaphuconffile, maskbin, outunwbin, cohbin, extracmd, cpxbin, str(width))
    runcmd(snaphucmd, printout) #True)
    if printout:
        elapsed_time = time.time()-starttime
        hour = int(elapsed_time/3600)
        minite = int(np.mod((elapsed_time/60),60))
        sec = int(np.mod(elapsed_time,60))
        print("\nElapsed time: {0:02}h {1:02}m {2:02}s".format(hour,minite,sec))
    return



def create_preview(infile, ftype = 'unwrapped'):
    """Creates preview of interferogram (wrapped or unwrapped) - works only with licsar_proc
    
    Args:
        infile (string): path to input tif to generate preview
        ftype (string): type of the input file. can be: 'wrapped', 'unwrapped'
    """
    if 'wrapped' not in ftype:
        print('wrong ftype')
        return False
    if ftype == 'wrapped':
        extra = '0'
    else:
        extra = ''
    tosource = os.path.join(os.environ['LiCSARpath'],'lib','LiCSAR_bash_lib.sh')
    command = 'create_preview_'+ftype
    os.system('source {0}; {1} {2} {3}'.format(tosource, command, infile, extra))


def make_snaphu_conf(sdir, defomax = 1.2, initmethod='MCF'):
    """Creates snaphu configuration file
    
    Args:
        sdir (string): directory where to generate snaphu.conf
        defomax (float): DEFOMAX parameter to snaphu
    
    Returns:
        string: path to generated snaphu.conf
    """
    snaphuconf = ('STATCOSTMODE  DEFO\n',
            'INFILEFORMAT  COMPLEX_DATA\n',
            'CORRFILEFORMAT  FLOAT_DATA\n'
            'OUTFILEFORMAT FLOAT_DATA\n',
            'ESTFILEFORMAT FLOAT_DATA\n',
            'DEFOMAX_CYCLE '+str(defomax)+'\n',
            'INITMETHOD	'+initmethod+'\n',
            'RMTMPTILE TRUE\n')
    snaphuconffile = os.path.join(sdir,'snaphu.conf')
    with open(snaphuconffile,'w') as f:
        for l in snaphuconf:
            f.write(l)
    return snaphuconffile


def make_gacos_correction(frame, pair, dolocal = False):
    """Creates GACOS correction for the interferogram. works only at JASMIN
    
    Args:
        frame (string): frame ID
        pair (string): pair ID (e.g. '20201001_20201201')
        dolocal (boolean): if True, it checks local GACOS dir
    
    Returns:
        xr.DataArray (GACOS correction), or False
    """
    print('preparing GACOS correction')
    epoch1 = pair.split('_')[0]
    epoch2 = pair.split('_')[1]
    if dolocal:
        gacosdir = 'GACOS'
        if not os.path.exists(gacosdir):
            gacosdir = '../GACOS'
            if not os.path.exists(gacosdir):
                print('ERROR: the GACOS directory does not exist in local folder. trying find in LiCSAR db')
                dolocal = False
        gacos1 = os.path.join(gacosdir,epoch1+'.sltd.geo.tif')
        gacos2 = os.path.join(gacosdir,epoch2+'.sltd.geo.tif')
    if not dolocal:
        pubdir = os.environ['LiCSAR_public']
        geoframedir = os.path.join(pubdir,str(int(frame[:3])),frame)
        gacos1 = os.path.join(geoframedir,'epochs',epoch1,epoch1+'.sltd.geo.tif')
        gacos2 = os.path.join(geoframedir,'epochs',epoch2,epoch2+'.sltd.geo.tif')
    if os.path.exists(gacos1) and os.path.exists(gacos2):
        try:
            gacos1 = load_tif2xr(gacos1)
            gacos2 = load_tif2xr(gacos2)
        except:
            print('error loading gacos data for '+pair)
            return False
        try:
            gacoscorr = gacos2 - gacos1
            return gacoscorr #.values
        except:
            print('error with gacos corrections for pair '+pair+'. probably wrong dimensions there')
            return False
    else:
        return False


def make_gacos_ifg(frame, pair, outfile):
    """Creates GACOS correction for the interferogram. works only at JASMIN
    
    Args:
        frame (string): frame ID
        pair (string): pair ID (e.g. '20201001_20201201')
        outfile (string): where to save the correction
    Returns:
        string: path to generated GACOS correction, or False
    """
    print('preparing GACOS correction')
    pubdir = os.environ['LiCSAR_public']
    geoframedir = os.path.join(pubdir,str(int(frame[:3])),frame)
    #for epoch in pair.split('_'):
    #    epochgacos = os.path.join(geoframedir,'epochs',epoch,epoch+'.sltd.geo.tif')
    #    if not os.path.exists(epochgacos):
    #        return False
    epoch1 = pair.split('_')[0]
    epoch2 = pair.split('_')[1]
    gacos1 = os.path.join(geoframedir,'epochs',epoch1,epoch1+'.sltd.geo.tif')
    gacos2 = os.path.join(geoframedir,'epochs',epoch2,epoch2+'.sltd.geo.tif')
    if os.path.exists(gacos1) and os.path.exists(gacos2):
        cmd = 'gmt grdmath {0} {1} SUB = {2}=gd:GTiff'.format(gacos2, gacos1, outfile)
        rc = os.system(cmd)
        if os.path.exists(outfile):
            return outfile
        else:
            print('error in GACOS processing of pair '+pair)
            return False
    # this below is a good attempt to avoid loop closure errors, but troposphere can cause STRONG ramps
    #elif os.path.exists(gacos1):
    #    # if only one exists, need to multiply by -1
    #    cmd = 'gmt grdmath {0} NEG = {1}=gd:GTiff'.format(gacos1, outfile)
    #    rc = os.system(cmd)
    #    if os.path.exists(outfile):
    #        return outfile
    #    else:
    #        print('error in GACOS processing of pair '+pair)
    #        return False
    #elif os.path.exists(gacos2):
    #    # if only S correction exists, we just use M=0, so:
    #    return gacos2
    else:
        return False
    #print(cmd)
    


def remove_height_corr(ifg_ml, corr_thres = 0.5, tmpdir = os.getcwd(), dounw = True, nonlinear=False):
    '''Removes height-correlated signal.
     First, correlate ```ifg_ml['pha']``` and ```ifg_ml['hgt']``` in blocks
      - better to keep dounw=True that unwraps each block by snaphu. but it can be slow
     get coefficient for correction of correlating areas
     interpolate the coefficient throughout whole raster
     multiply by hgt = 'to_remove'

     2023/05: in case of having inc. angle, we would better estimate, similar to 'ZTD'<->'SLTD'

     Args:
        ifg_ml (xarray.Dataset): input dataset
        corr_thres (float): threshold of correlation within window to keep
        tmpdir (string): path to temp directory
        dounw (boolean): whether to unwrap the small windows, or try correlate with wrapped phase
        nonlinear (boolean): pass nonlinear parameter to correct_hgt
    
    Returns:
        xarray.Dataarray: dataarray of height correlation corrections
    '''
    ifg_mlc = ifg_ml.copy(deep=True)
    ifg_mlc = filter_ifg_ml(ifg_mlc)
    ifg_mlc['toremove'] = 0*ifg_mlc['coh']
    t = time.process_time()
    minheight=float(ifg_ml.hgt.quantile(0.25)+200)
    if 'U' in ifg_mlc:
        print('using U to improve hgt corr')
        hgt = ifg_mlc['hgt'].copy()
        ifg_mlc['hgt'] = ifg_mlc['hgt'] / ifg_mlc['U'] #np.cos(ifg_mlc['inc']) # U=cos(inc) a trick - instead of ratio to phase (that is wrapped), multiply with heights, to get rad/mm in vertical
    thisisit, thistype = correct_hgt(ifg_mlc, blocklen = 40, tmpdir = tmpdir, dounw = dounw, nonlinear=nonlinear, minheight=minheight)
    if 'U' in ifg_mlc:
        ifg_mlc.hgt.values = hgt.values
        hgt = None
    elapsed_time = time.process_time() - t
    print('Elapsed time for hgt correction: {:f}'.format(elapsed_time))
    #thisisit can be either False, xr.DataArray, or np.float - ok, adding 'thistype' that can be bool, float, xr
    if not thistype == 'bool':
        if thistype == 'float':
            print('we use average value of {:.4} rad/km'.format(str(thisisit*1000)))
            if 'U' in ifg_mlc:
                # returning the values back to slant look
                thisisit = thisisit / ifg_mlc['U'] #np.cos(ifg_mlc['inc'])  # return to LOS from 'vertical'
            ifg_mlc['toremove'].values = thisisit * ifg_mlc['hgt']
        else:
            if nonlinear:
                print('using hgt correlation grid to reduce hgt component')
                # should be then already in LOS...
                ifg_mlc['toremove'].values = thisisit*ifg_mlc['hgt']
            else:
                print('an error occurred during hgt corr - perhaps not enough good pixels to derive the hgt x pha slope')
                ifg_mlc['toremove'].values = 0
    return ifg_mlc['toremove']


def block_hgtcorr(cpx, coh, hgt, procdir = os.getcwd(), dounw = True, block_id=None):
    # first unwrap the block if conditions are ok
    toret = None
    try:
        hgt=hgt.values
    except:
        print('ok, hgt was already np')
    if hgt[hgt != 0].size == 0:
        toret = np.nan
    if not toret:
        if np.max(hgt[hgt!=0]) - np.min(hgt[hgt!=0]) < 100:
            toret = np.nan
    if not toret:
        # too small coherence... although it may work anyway..
        if np.max(coh)<0.1:
            toret = np.nan
    #if not toret:
    #    if np.mean(coh)<0.05:
    #        toret = np.nan
    if not toret:
        if not dounw:
        #ok, let's do it without the unwrapping first....
            try:
                x = np.ravel(hgt)
                y = np.ravel(np.angle(cpx))
                y = y[x!=0]
                x = x[x!=0]
                if x.size == 0:
                    toret = np.nan
                else:
                    if abs(np.corrcoef(x, y)[0,1]) > 0.3:
                        huber = HuberRegressor()
                        rc = huber.fit(x.reshape(-1,1), y)
                        slope = huber.coef_[0]
                        #slope = np.polyfit(np.ravel(hgt), np.ravel(np.angle(cpx)), deg=1)[0]
                        toret = slope
                    else:
                        toret = np.nan
            except:
                print('error during pha x hgt corr')
                toret = np.nan
        else:
            tmpdir = os.path.join(procdir, str(block_id[0])+'_'+str(block_id[1]))
            #if not os.path.exists(tmpdir):  # done inside unwrap_np with deltemp=True
            #    os.mkdir(tmpdir)
            unwr = unwrap_np(cpx.values, coh.values, defomax = 0.3, tmpdir=tmpdir)
            # ok, then correlate - and if higher then 0.4, do linear regression to get rad/m
            try:
                x = np.ravel(hgt)
                y = np.ravel(unwr)
                y = y[x!=0]
                x = x[x!=0]
                if x.size == 0:
                    toret = np.nan
                else:
                    if abs(np.corrcoef(x, y)[0,1]) > 0.4:
                        huber = HuberRegressor()
                        rc = huber.fit(x.reshape(-1,1), y)
                        slope = huber.coef_[0]
                        #slope = np.polyfit(x, y, deg=1)[0]
                        toret = slope
                    else:
                        toret = np.nan
            except:
                print('error during unw x hgt corr')
                toret = np.nan
    return np.array([[toret]])


def unwrap_xr(ifg, mask=True, defomax = 0.3, tmpdir=os.path.join(os.getcwd(),'tmpunwnp')):
    """Quite direct unwrapping of the xarray Dataset of ifg
    
    Args:
        ifg (xarray.Dataset): ifg dataset
        mask (boolean): whether to use mask (it will then return unw after masking)
        defomax (float): DEFOMAX to snaphu
        tmpdir (string): temp dir
    
    Returns:
        xarray.Dataset: ifg dataset now with unwrapped result
    """
    coh = ifg.coh.values
    cpx = ifg.cpx.fillna(0).astype(np.complex64).values
    maskback = False
    if mask:
        maskback = True
        mask = ifg.mask.fillna(0).values
    unw = unwrap_np(cpx, coh, mask = mask, defomax = defomax, tmpdir=tmpdir, deltemp=False)
    ifg['unw']=ifg.pha.copy(deep=True)
    ifg['unw'].values = unw
    if maskback:
        ifg['unw'] = ifg.unw.where(ifg['mask']==1)
    return ifg


def unwrap_np(cpx, coh, defomax = 0.3, tmpdir=os.path.join(os.getcwd(),'tmpunwnp'), mask = False, conncomp=False, deltemp = True):
    '''unwraps given numpy array
    
    Args:
        cpx (numpy.ndarray): array of complex interferogram
        coh (numpy.ndarray): array of coherence
        defomax (float): DEFOMAX to snaphu
        tmpdir (string): temp dir
        mask (boolean): whether to try use binary mask (if exists)
        conncomp (boolean): whether to export connected components
        deltemp (boolean): clean temp dir after processing
    
    Returns:
        numpy.ndarray: unwrapped array
        or + numpy.ndarray: connected components (if requested)
    '''
    if not os.path.exists(tmpdir):
        os.mkdir(tmpdir)
    elif deltemp:
        print('error, tmpdir '+tmpdir+' already exists! this should not happen. setting the folder to: ')
        import random, string
        chars = string.ascii_letters + string.digits
        rndnm = ''.join(random.choices(chars, k=8))
        tmpdir = os.path.join(tmpdir, rndnm)
        print(tmpdir)
        os.mkdir(tmpdir)
    if type(mask) != type(False):
        try:
            binmask= os.path.join(tmpdir,'mask.bin')
            mask.astype(np.byte).tofile(binmask)
        except:
            binmask=None
    else:
        binmask=None
    bincoh = os.path.join(tmpdir,'coh.bin')
    #binR = os.path.join(tmpdir,'R.bin')
    #binI = os.path.join(tmpdir,'I.bin')
    binCPX = os.path.join(tmpdir,'cpxifg.bin')
    unwbin = os.path.join(tmpdir,'unw.bin')
    # create R, I -> CPX as expected by snaphu
    r = np.real(cpx) #.tofile(binR)
    i = np.imag(cpx) #.tofile(binI)
    #RI2cpx(binR, binI, binCPX)
    RI2cpx(r, i, binCPX)
    #and coh
    coh.astype(np.float32).tofile(bincoh)
    # unwrap it
    width = coh.shape[1]
    #with nostdout():
    main_unwrap(binCPX, bincoh, maskbin = binmask, outunwbin = unwbin, width = width, conncomp = conncomp, defomax = defomax, printout = False)
    # and load it back
    unw1 = np.fromfile(unwbin,dtype=np.float32)
    unw1 = unw1.reshape(coh.shape)
    if conncomp:
        ccom = np.fromfile(unwbin+'.conncomp', dtype=np.uint8)
        ccom = ccom.reshape(coh.shape)
    if deltemp:
        #shutil - delete tmpdir!!!!!
        shutil.rmtree(tmpdir)
    if conncomp:
        return unw1, ccom
    else:
        return unw1


def calculate_gradient(xar, deramp=False):
    """Calculates gradient of continuous data (not tested for phase)
    
    Args:
        xar (xr.DataArray): e.g. ifg['unw']
        deramp (bool): if True, it will remove overall ramp
    
    Returns:
        xr.DataArray
    """
    gradis=xar.copy()
    vgrad = np.gradient(gradis.values)
    gradis.values = np.sqrt(vgrad[0]**2 + vgrad[1]**2)
    if deramp:
        gradis=deramp_unw(gradis)
    return gradis


def correct_hgt(ifg_mlc, blocklen = 20, tmpdir = os.getcwd(), dounw = True, num_workers = 1, nonlinear=False, minheight=200, mingausscoh=0.4):
    #ifg_ml['hgtcorr'] = ifg_ml['pha']
    winsize = (blocklen, blocklen)
    if USE_DASK:
        cohb = da.from_array(ifg_mlc['coh'].where(ifg_mlc.gauss_coh>mingausscoh).where(ifg_mlc.hgt>minheight).astype(np.float32).fillna(0.001), chunks=winsize)
        #phab = da.from_array(ifg_ml['pha'].astype(np.float32).fillna(0), chunks=winsize)
        cpxb = da.from_array(ifg_mlc['cpx'].where(ifg_mlc.gauss_coh>mingausscoh).where(ifg_mlc.hgt>minheight).astype(np.complex64).fillna(0), chunks=winsize)
        hgtb = da.from_array(ifg_mlc['hgt'].where(ifg_mlc.gauss_coh>mingausscoh).where(ifg_mlc.hgt>minheight).astype(np.float32).fillna(0), chunks=winsize)
        f = da.map_blocks(block_hgtcorr, cpxb, cohb, hgtb, procdir = tmpdir, dounw = dounw, meta=np.array(()), chunks = (1,1))
        try:
            #with nostdout():
            hgtcorr =  f.compute(num_workers=num_workers)
        except:
            print('error in computing hgt correlation grid')
            return False, 'bool'
    else:
        mask = (ifg_mlc.gauss_coh > mingausscoh) & (ifg_mlc.hgt > minheight)
        coh = (
            ifg_mlc['coh']
            .where(mask)
            .astype(np.float32)
            .fillna(0.001)
            .values
        )
        cpx = (
            ifg_mlc['cpx']
            .where(mask)
            .astype(np.complex64)
            .fillna(0)
            .values
        )
        hgt = (
            ifg_mlc['hgt']
            .where(mask)
            .astype(np.float32)
            .fillna(0)
            .values
        )
        ny, nx = coh.shape
        tile_values = []  # this replaces the lazy dask array
        for y in range(0, ny, blocklen):
            for x in range(0, nx, blocklen):
                ys = slice(y, min(y + blocklen, ny))
                xs = slice(x, min(x + blocklen, nx))
                # block_hgtcorr returns np.array([[toret]])
                val = block_hgtcorr(
                    cpx[ys, xs],
                    coh[ys, xs],
                    hgt[ys, xs],
                    procdir=tmpdir,
                    dounw=dounw
                )
                # extract scalar safely
                tile_values.append(val.item())
        hgtcorr = np.array(tile_values)
    # make it to xr:
    aaa = xr.Dataset()
    aaa['coh'] = ifg_mlc['coh'].fillna(0).coarsen({'lat': blocklen, 'lon': blocklen}, boundary='pad').mean()
    aaa['hgtcorr'] = aaa['coh']
    aaa.hgtcorr.values = hgtcorr
    #count means - number of non-nan data..!
    if aaa.hgtcorr.count() > 50 and nonlinear:
        kernel = Gaussian2DKernel(x_stddev=1)
        #interpolate nans using gaussian 2d kernel.. lower stddev, and iterate till all nans are replaced!
        while aaa.hgtcorr.isnull().max() == True:
            aaa.hgtcorr.values = interpolate_replace_nans(aaa.hgtcorr.values, kernel)
        #interpolate it to the higher resolution
        out = aaa.hgtcorr.interp_like(ifg_mlc, method='linear')
        # but here edges are again nans!
        kernel = Gaussian2DKernel(x_stddev=1.5)
        while out.isnull().max() == True:
            out.values = interpolate_replace_nans(out.values, kernel)
        outype = 'xr'
    else:
        #so this will take only median, to perform only linear heights correction
        out = np.nanmedian(hgtcorr)
        outype = 'float'
        if np.isnan(out):
            print('all NaNs in hgt corr')
            return False, 'bool'
        if np.abs(out) < 0.001:
            print('almost nothing to reduce for hgt')
            print('the estimate was: '+str(out))
            return False, 'bool'
    #if we got here, means, now it is up to splining it to the full (ml) resolution... but --- at this moment, i will just use average value
    return out, outype


def export_xr2tif(xrda, tif, lonlat = True, debug = True, dogdal = True, refto = None, set_to_pixel_registration = False):
    """Exports xarray dataarray to a geotiff
    
     Args:
        xrda (xarray.Dataarray): dataarray to export
        tif (string): path to output tif file
        lonlat (boolean): are the dimensions named as lon, lat?
        debug (boolean): just load it as float32
        dogdal (boolean): after exporting, perform gdalwarp (fix for potential issues in output geotiff) and gdal_translate to better compress
        refto (str): path to the (usually hgt) file to apply gdalwarp2match.py to. If None, it will not apply
        set_to_pixel_registration (boolean):  will rewrite header to assume Pixel Registration - that's by default in LiCSAR data (but not in rasterio...)
    """
    import rioxarray
    #coordsys = xrda.crs.split('=')[1]
    coordsys = "epsg:4326"
    if set_to_pixel_registration:
        dogdal = True # pixel reg works correctly only through GDAL!
    if debug:
        xrda = xrda.astype(np.float32)
        # reset original spatial_ref
        if 'spatial_ref' in xrda:
            xrda = xrda.drop('spatial_ref')
        # remove attributes
        xrda.attrs = {}
    if lonlat:
        xrda = xrda.rename({'lon': 'x', 'lat': 'y'})
        # xrda = xrda.transpose('y', 'x')
    if xrda.y[1] > xrda.y[0]:
        xrda = xrda.sortby('y',ascending=False)
    xrda = xrda.rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=True)
    #
    # Get pixel size
    dx = float(xrda['x'][1] - xrda['x'][0])
    dy = float(xrda['y'][0] - xrda['y'][1])
    # Get origin (top-left corner)
    x0 = xrda['x'][0].item() - dx / 2
    y0 = xrda['y'][0].item() - dy / 2
    # Build affine transform
    transform = Affine(dx, 0.0, x0, 0.0, -dy, y0)  # Note: dy is negative for north-up
    # Apply transform
    xrda.rio.write_transform(transform, inplace=True)
    #
    xrda = xrda.rio.write_crs(coordsys, inplace=True)
    if 'grid_mapping' in xrda.attrs:
        xrda.attrs.pop('grid_mapping', None)
    if dogdal:
        xrda.rio.to_raster(tif+'tmp.tif')
        if refto:
            cmd = 'gdalwarp2match.py {0} {1} {2}; mv {2} {0}'.format(tif+'tmp.tif', refto, tif)
            runcmd(cmd, printcmd=False)
        else:
            cmd = 'gdalwarp -t_srs EPSG:4326 {0} {1}'.format(tif + 'tmp.tif', tif)  # will fix some issues
            runcmd(cmd, printcmd=False)
        if set_to_pixel_registration:
            cmd = 'gdal_edit.py -mo AREA_OR_POINT=Point '+tif
            runcmd(cmd, printcmd=False)
        cmd = 'mv {0} {1} 2>/dev/null; gdal_translate -of GTiff -co COMPRESS=DEFLATE -co PREDICTOR=3 {1} {0}'.format(tif, tif+'tmp.tif') # will compress better
        runcmd(cmd, printcmd = False)
        if os.path.exists(tif+'tmp.tif'):
            os.remove(tif+'tmp.tif')
        if os.path.exists(tif+'tmp2.tif'):
            os.remove(tif + 'tmp2.tif')
    else:
        xrda.rio.to_raster(tif, compress='deflate')
        if set_to_pixel_registration:
            cmd = 'gdal_edit.py -mo AREA_OR_POINT=Point '+tif
            runcmd(cmd, printcmd=False)



def create_eqa_file(eqafile,wid,nlines,cor_lat,cor_lon,post_lat,post_lon):
    f = open(eqafile, 'w')
    f.write('data_format:        REAL*4\n')
    f.write('DEM_hgt_offset:          0.00000\n')
    f.write('DEM_scale:               1.00000\n')
    f.write('width: '+str(wid)+'\n')
    f.write('nlines: '+str(nlines)+'\n')
    f.write('corner_lat: '+str(cor_lat)+'  decimal degrees\n')
    f.write('corner_lon: '+str(cor_lon)+'  decimal degrees\n')
    f.write('post_lat: '+str(post_lat)+' decimal degrees\n')
    f.write('post_lon: '+str(post_lon)+' decimal degrees\n')
    f.write('ellipsoid_name: WGS 84\n')
    f.write('ellipsoid_ra:        6378137.000   m\n')
    f.write('ellipsoid_reciprocal_flattening:  298.2572236\n')
    f.write('datum_name: WGS 1984\n')
    f.close()


def get_fft_std(inarr):
    '''
    a is numpy array
    improvised way, not reading much about it... pure intuition (knowing this is only first step to do it right)
    '''
    a=inarr.copy()
    a[np.isnan(a)]=0
    f = np.fft.fft2(a)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20*np.log(np.abs(fshift))
    return magnitude_spectrum.mean()


def load_tif2xr(tif, cliparea_geo=None, tolonlat=True, fixnanzero = False):
    """loads geotiff to xarray.DataArray
    
    Args:
        tif (string): path to geotiff
        cliparea_geo (string): use GMT/LiCSBAS string to identify area to clip, in geo-coordinates, as ``'lon1/lon2/lat1/lat2'``
        tolonlat (boolean): if True, return as lon lat coordinates
        fixnanzero (boolean): if True, it will set nan instead of zero

    Returns:
        xr.DataArray: loaded contents
    """
    xrpha = rioxarray.open_rasterio(tif)
    xrpha = xrpha.squeeze('band')
    xrpha = xrpha.drop('band')
    #
    if cliparea_geo:
        minclipx, maxclipx, minclipy, maxclipy = cliparea_geo2coords(cliparea_geo)
        xrpha = xrpha.sel(x=slice(minclipx, maxclipx), y=slice(maxclipy, minclipy))
    if tolonlat:
        xrpha = xrpha.rename({'x': 'lon','y': 'lat'})
    if fixnanzero:
        xrpha.values[xrpha.values==0]=np.nan
    return xrpha


def cliparea_geo2coords(cliparea_geo):
    """Exports the string to min/max clip values

    Args:
        cliparea_geo (str): clip boundaries, e.g. 'lon1/lon2/lat1/lat2'

    Returns:
        float, float, float, float: minclipx, maxclipx, minclipy, maxclipy
    """
    minclipx, maxclipx, minclipy, maxclipy = cliparea_geo.split('/')
    minclipx, maxclipx, minclipy, maxclipy = float(minclipx), float(maxclipx), float(minclipy), float(maxclipy)
    if minclipy > maxclipy:
        print('you switched min max in crop coordinates (latitude). fixing')
        tmpcl = minclipy
        minclipy = maxclipy
        maxclipy = tmpcl
    if minclipx > maxclipx:
        print('you switched min max in crop coordinates (longitude). fixing')
        tmpcl = minclipx
        minclipx = maxclipx
        maxclipx = tmpcl
    return minclipx, maxclipx, minclipy, maxclipy


'''
def detrend_block(phablock, maxfringes=4):
    #if isphase:
    cpx=pha2cpx(phablock)
    #else:
    #block=inblock
    fftt = np.fft.fft2(cpx)
    fftt = np.abs(fftt)
    #remove zero line and column - often has too much of zeroes there..
    fftt[0] = fftt[0]*0
    fftt = fftt.transpose()
    fftt[0] = fftt[0]*0
    fftt = fftt.transpose()
    numfringesx = np.argmax(np.sum(fftt,axis=0))
    numfringesy = np.argmax(np.sum(fftt,axis=1))
    [Y,X]=fftt.shape
    if numfringesx > X/2:
        numfringesx = numfringesx - X
    if numfringesy > Y/2:
        numfringesy = numfringesy - Y
    if (abs(numfringesx) > maxfringes) or (abs(numfringesy) > maxfringes):
        return phablock*0
    trendx = np.linspace(0,2*np.pi,X) * numfringesx
    trendy = np.linspace(0,2*np.pi,Y) * numfringesy
    trendx = np.tile(trendx, (Y,1))
    trendy = np.tile(trendy, (X,1)).transpose()
    correction = trendx + trendy
    return wrap2phase(phablock - correction)
'''

def detrend_ifg_xr(xrda, isphase=True, return_correction = False, maxfringes = 4):
    """Estimates ramp of (wrapped) interferogram and corrects it. Based on Doris InSARMatlab Toolbox
    
    Args:
        xrda (xarray.Dataarray): input data array (interferogram)
        isphase (boolean): input array is phase (if not, expect complex ifg)
        return_correction (boolean): returns also the correction
        maxfringes (int): max amount of fringes to consider as proper correction
    
    Returns:
        xarray.Dataarray: dataarray of corrected ifg
    """
    da = xrda.copy(deep=True).fillna(0)
    if isphase:
        #convert to cpx values first
        mag = np.ones(da.values.shape)
        cpx = magpha2RI_array(mag, da.values)
    else:
        cpx = da.values
    fftt = np.fft.fft2(cpx)
    fftt = np.abs(fftt)
    #remove zero line and column - often has too much of zeroes there..
    fftt[0] = fftt[0]*0
    fftt = fftt.transpose()
    fftt[0] = fftt[0]*0
    fftt = fftt.transpose()
    numfringesx = np.argmax(np.sum(fftt,axis=0))
    numfringesy = np.argmax(np.sum(fftt,axis=1))
    [Y,X]=fftt.shape
    if numfringesx > X/2:
        numfringesx = numfringesx - X
    if numfringesy > Y/2:
        numfringesy = numfringesy - Y
    if (abs(numfringesx) > maxfringes) or (abs(numfringesy) > maxfringes):
        print('too many fringes identified, probably wrong. cancelling detrend')
        if return_correction:
            return da, 0
        else:
            return da
    print('detrending by {0}/{1} fringes in lon/lat'.format(numfringesx, numfringesy))
    trendx = np.linspace(0,2*np.pi,X) * numfringesx
    trendy = np.linspace(0,2*np.pi,Y) * numfringesy
    trendx = np.tile(trendx, (Y,1))
    trendy = np.tile(trendy, (X,1)).transpose()
    correction = trendx + trendy
    if isphase:
        #was phase, return phase
        da.values = wrap2phase(da.values - correction)
    else:
        mag = np.ones(da.values.shape)
        cpx_corr = magpha2RI_array(mag, correction)
        #a trick to apply the correction only to non-nan values.. 'other'
        #da = da.where(xrda.isnull(), other=da.values * np.conjugate(cpx_corr))
        da.values = da.values * np.conjugate(cpx_corr)
        #da.where(xrcpx.isnull()) = 0
    if return_correction:
        corrda = da.copy()
        corrda.values = correction
        return da, corrda
    else:
        return da

    
def filter_ifg_ml(ifg_ml, calc_coh_from_delta = False, radius = 1000, trunc = 4): #, sigma = 1, trunc = 2):  #, rotate = False):
    """Normalises interferogram and performs Gaussian filtering (expects proper structure of the ifg dataset).
    
    Args:
        ifg_ml (xarray.Dataset): input xr dataset (interferogram) - must contain ``pha`` data_var
        calc_coh_from_delta (boolean): will calculate local variance and use to improve ``gauss_coh`` measure
        radius (float): length of the Gaussian window in metres
        trunc (int): truncation of std dev for Gaussian window, by default trunc=4 and this is recommended for the shape
    Returns:
        xarray.Dataset: dataset that includes filtering results (as ``gauss_pha``, ``gauss_coh``, ``gauss_cpx``)
    """
    # get sigma, trunc from radius [m], converted to pixels using resolution
    resolution = get_resolution(ifg_ml, in_m=True)
    radius_px = radius/resolution
    #width_filter = 2*int( trunc*sigma + 0.5) +1  # definition within scipy ndimage filters.py - gaussian_filter1d
    #width_filter = 2*radius_px
    sigma = (radius_px - 1.5)/trunc
    #normalise mag
    #tempar_mag1 = np.ones_like(ifg_ml.pha)
    #if 'cpx' not in ifg_ml:
    #    ifg_ml['cpx'] = ifg_ml['pha'].copy()
    #ifg_ml['cpx'].values = magpha2RI_array(tempar_mag1, ifg_ml.pha.values)
    ifg_ml['cpx'] =  pha2cpx(ifg_ml['pha'])
    print('filter using gauss filter')
    ifg_ml['gauss_cpx'] = filter_cpx_gauss(ifg_ml, sigma = sigma, trunc = trunc)
    ifg_ml['gauss_pha'] = 0*ifg_ml['pha']
    ifg_ml['gauss_pha'].values = np.angle(ifg_ml.gauss_cpx.values)
    #use magnitude after filtering as coherence
    ifg_ml['gauss_coh'] = 0*ifg_ml['pha']
    # that is great but has problems at maxima of cos or sin
    ifg_ml['gauss_coh'].values = np.abs(ifg_ml.gauss_cpx.values)
    if calc_coh_from_delta:
        # if using the coh from the phase residuals (based on variance), it 
        delta = np.angle(np.exp(1j*(ifg_ml['gauss_pha'] - ifg_ml['pha'])))
        #aaa = coh_from_phadiff(delta, winsize=5)
        print('calculating coh from phase diff')
        phacoh = coh_from_phadiff(delta, winsize=3)
        # this should be much better:
        #ifg_ml['gauss_coh'].values = 1-np.abs(delta)/np.pi
        #but it is not actually. so i am using max of gauss_coh and phacoh:
        ifg_ml['gauss_coh'].values=np.maximum(ifg_ml['gauss_coh'].values, phacoh)
    return ifg_ml


# implementation of the Goldstein filter here:
def goldstein_AH(block, alpha=0.8, kernelsigma=0.75):
    kernel = Gaussian2DKernel(x_stddev=kernelsigma) #sigma 1 gives 9x9 gaussian kernel, 0.75 gives 7x7 kernel
    # just in case we use phase directly, should be in cpx already...
    #if not(block.dtype.type == np.complex128 or block.dtype.type == np.complex64):
    #    block=pha2cpx(block)
    cpx_fft = np.fft.fft2(block)
    H=np.abs(cpx_fft)
    H=np.fft.ifftshift(convolve(np.fft.fftshift(H), kernel))
    meanH=np.median(H)
    if meanH != 0:
        H=H/meanH   # ok but it seems there is no real effect on this!
    H=H**alpha
    cpxfilt=np.fft.ifft2(cpx_fft*H)
    return cpxfilt

'''
def goldstein_AHML(block, alpha=0.8, kernelsigma=0.75,mask_nyquist=False):
    kernel = Gaussian2DKernel(x_stddev=kernelsigma) #sigma 1 gives 9x9 gaussian kernel
    cpx_fft = np.fft.fft2(block)
    H=np.abs(cpx_fft)
    H=convolve(np.fft.fftshift(H), kernel)
    if mask_nyquist:
        mask=nyquistmask(block)
        H=H*mask
    H=np.fft.ifftshift(H)
    meanH=np.median(H)
    if meanH != 0:
        H=H/meanH
    H=H**alpha
    cpxfilt=np.fft.ifft2(cpx_fft*H)
    return cpxfilt
'''


def goldstein_AHML(block, alpha=0.8, kernelsigma=0.75, mask_nyquist=False, returnphadiff=True):
    cpx_fft = np.fft.fft2(block)
    # get 2d spectral magnitude of the block
    H = np.abs(cpx_fft)
    #firstfreq = H[0][0]   # useful to get avg coh if /block.shape
    H = np.fft.fftshift(H)
    # mask frequencies above Nyquist frequency
    if mask_nyquist:
        mask = nyquistmask(block)
        H = H*mask
    # phase ramps using masked H (i.e. low pass)
    # cpxm=np.fft.ifft2(cpx_fft*np.fft.fftshift(Hm))
    '''
    if returnphadiff: 
        # this is based on phase difference after convolution within Nyquist freq range - needs improvement, but it works
        phadiff = wrap2phase(np.angle(block) - np.angle(np.fft.ifft2(cpx_fft * np.fft.ifftshift(H))))  # C[0])
        #cc = 1 - coh_from_phadiff(phadiff, 3)
        #cpxfilt = magpha2RI_array(cc, np.angle(cpxfilt))
        return phadiff
    # perform cross-correlation of the original cpx block with the low-pass result
    cc = cpx_fft * np.conj(np.fft.fftshift(Hm))
    cc = cpx_fft * np.conj(np.fft.fftshift(H))
    cc = np.abs(np.fft.ifft2(cc))  # now i need to somehow normalise cc - not solved yet
    #
    # horrible solution, but maybe works?
    gh = wrap2phase(np.angle(block) - np.angle(np.fft.ifft2(cpx_fft * np.fft.ifftshift(Hm))))  # C[0])
    bgr = 1 - coh_from_phadiff(gh, 3)
    # avgcc=np.max(Hm)/32/32
    # avgcc=firstfreq/32/32
    # cc=cc/32/32
    # cc=10*np.log10(cc)*avgcc/32/32
    '''
    # only now convolve with Gaussian kernel to filter (not masking here, although we might consider it)
    kernel = Gaussian2DKernel(x_stddev=kernelsigma)  # sigma 1 gives 9x9 gaussian kernel
    #kernel = Gaussian2DKernel(x_stddev=kernelsigma, x_size = H.shape[1], y_size = H.shape[0] )
    #H = H * kernel.array
    H = convolve(H, kernel)   # but correctly i should only multiply with the gauss window, see above
    H = np.fft.ifftshift(H)
    # centering not needed? but maybe yes for mag/specmag
    #if meanH:
    meanH = np.median(H)
    if meanH != 0:
        H = H / meanH
    H = H ** alpha
    '''
    # try maxx it
    mask = nyquistmask(block)
    Hm = np.fft.ifftshift(H)*mask  # but here i am masking from centre, not from freq that appears most (max H)...
    noisesum = H.sum() - Hm.sum() + 0.001
    snr = Hm.sum()/noisesum
    #nsr = noisesum/Hm.sum()
    maxH = np.max(Hm)
    #maxH = np.max(H)
    #ratioH = block.shape[0]*block.shape[1]/maxH
    ratioH = 1/maxH
    #x = 1024/maxH  * valH
    H = H* ratioH *snr # / 1024)
    '''
    mask = nyquistmask(block)
    Hm = np.fft.ifftshift(H)*mask
    maxH = np.max(Hm)
    ratioH = 1/maxH
    Hr = H* ratioH # not bad try! but then some real dark areas as too bright then
    
    noisesum = H.sum() - Hm.sum() + 0.001
    #snr = Hm.sum()/noisesum
    nsr = 1-noisesum/H.sum()
    #Hs = H *snr
    Hn = H *nsr
    Hb = Hn * Hr #s * H
    H=Hr
    
    cpxfilt = np.fft.ifft2(cpx_fft * H)
    cpxfiltbad = np.fft.ifft2(cpx_fft * Hb)
    #cpxfilt = magpha2RI_array(np.abs(cpxfilt)*(1-nsr), np.angle(cpxfilt))
    cpxfilt = magpha2RI_array(np.abs(cpxfilt)*np.abs(cpxfiltbad), np.angle(cpxfilt))
    if returnphadiff:  # Oct 28, 2022: using the goldstein-filtered ck to get the phadiff (for coh measure, later)
        # this is based on phase difference after convolution within Nyquist freq range - needs improvement, but it works
        # recalc now, from the filtered version
        mask = nyquistmask(block)
        cpx_fft = np.fft.fft2(pha2cpx(np.angle(cpxfilt)))
        H = np.abs(cpx_fft)
        H = np.fft.fftshift(H)
        H = H * mask
        cpxnyquistfilt = np.fft.ifft2(cpx_fft * np.fft.ifftshift(H))
        # nah the phase difference can be done easier, just.. for now this:
        #phadiff = wrap2phase(np.angle(block) - np.angle(cpxnyquistfilt))  # C[0])
        phadiff = wrap2phase(np.angle(cpxfilt) - np.angle(cpxnyquistfilt))  # C[0])
        #cc = 1 - coh_from_phadiff(phadiff, 3) # will calc this only later, to avoid ovlps aliasing
        cpxfilt = magpha2RI_array(phadiff+np.pi, np.angle(cpxfilt))  # can mag be negative? i don't think so
        #return phadiff
    # cc=np.abs(cpxfilt)
    # cc = cpx_fft*np.conj(np.fft.fftshift(Hm))
    # cc = np.abs(np.fft.ifft2(cc))
    # now put cc instead of the filtered spectral magnitude
    return cpxfilt





def extract_with_reflect(arr, ys, xs, pad):
    ''' helper function to replace dask map_overlay reflect'''
    y0, y1 = ys.start, ys.stop
    x0, x1 = xs.start, xs.stop
    #
    ys_pad = slice(max(y0 - pad, 0), min(y1 + pad, arr.shape[0]))
    xs_pad = slice(max(x0 - pad, 0), min(x1 + pad, arr.shape[1]))
    #
    sub = arr[ys_pad, xs_pad]
    #
    pad_y_before = max(pad - y0, 0)
    pad_y_after  = max(y1 + pad - arr.shape[0], 0)
    pad_x_before = max(pad - x0, 0)
    pad_x_after  = max(x1 + pad - arr.shape[1], 0)
    #
    if pad_y_before or pad_y_after or pad_x_before or pad_x_after:
        sub = np.pad(
            sub,
            ((pad_y_before, pad_y_after),
             (pad_x_before, pad_x_after)),
            mode="reflect"
        )
    #
    return sub


def adf_filter_xr(inpha, incoh, tempadfdir = 'tempadfdir', blocklen=32, alpha=0.5):
    """Gamma ADF filter incorporated here

    Args:
        inpha (xr.DataArray): array of phase (the script will create cpx from phase)
        incoh (xr.DataArray): da of coherence

    Returns:
        xr.DataArray,xr.DataArray: filtered phase, coherence (note, coh after adf has peaks at 0.35 and 0.8, good to distinguish noise)
    """
    #inpha = ifg_ml['pha']
    #incoh = ifg_ml['coh']
    if not os.path.exists(tempadfdir):
        os.mkdir(tempadfdir)
    # 1. store it to temp folder
    bincoh = os.path.join(tempadfdir, 'coh.bin')
    binCPX = os.path.join(tempadfdir, 'cpxifg.bin')
    incpx = pha2cpx(inpha.fillna(0).values)
    incoh.values.astype(np.float32).byteswap().tofile(bincoh)
    incpx.astype(np.complex64).byteswap().tofile(binCPX)  # ADF expects FCOMPLEX which is... cpx64? need to check
    # 2. process using:
    # adf2 FCOMPLEXIFG FLOATCOH FCOMPLEX_FILTEREDIFG FLOAT_FILTEREDCOH width
    width = incoh.shape[1]
    boutcoh = bincoh+'.out'
    boutCPX = binCPX+'.out'
    cmd = "adf2 {0} {1} {2} {3} {4} {5} {6} >/dev/null 2>/dev/null".format(binCPX, bincoh, boutCPX, boutcoh, str(width), str(alpha), str(blocklen))
    print('debug - filtering with adf: ')
    print(cmd)
    rc = os.system(cmd)
    # 3. load FILTERED* back and return as xr.DataArrays (or np.arrays)
    filteredpha = np.fromfile(boutCPX,dtype=np.complex64).byteswap()
    filteredcoh = np.fromfile(boutcoh,dtype=np.float32).byteswap()
    filteredpha = np.angle(filteredpha).astype(np.float32)
    filteredpha = filteredpha.reshape(incoh.shape)
    filteredcoh = filteredcoh.reshape(incoh.shape)
    # ok let's return this encapsulated as xr.DataArray:
    outpha = inpha.copy()
    outcoh = incoh.copy()
    outpha.values = filteredpha
    outcoh.values = filteredcoh
    #return filteredpha, filteredcoh
    return outpha, outcoh


def bilateral_filter_2d(data, sigma_spatial=3, sigma_intensity=0.1, kernel_radius=5):
    """
    Apply bilateral filter to a 2D float32 array.
    - sigma_spatial: Controls how far neighboring pixels influence the result
    - sigma_intensity: Controls how much intensity difference is tolerated (lower = stronger edge preservation)
    - kernel_radius: Controls the size of the local window (e.g., 3 → 7×7 kernel)

    Parameters:
        data (np.ndarray): 2D float32 input array
        sigma_spatial (float): spatial Gaussian std deviation
        sigma_intensity (float): intensity similarity std deviation
        kernel_radius (int): radius of the square kernel window

    Returns:
        np.ndarray: filtered array
    """
    padded = np.pad(data, kernel_radius, mode='reflect')
    filtered = np.zeros_like(data)
    # Precompute spatial Gaussian kernel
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
            combined_kernel = spatial_kernel * intensity_kernel
            combined_kernel /= combined_kernel.sum()
            filtered[i, j] = np.sum(patch * combined_kernel)
    return filtered


def goldstein_filter_xr(inpha, blocklen=16, alpha=0.8, ovlpx=None, nproc=1, returncoh=True,
                        mask_nyquist=False):  # ovlwin=8, nproc=1):
    """Goldstein filtering of phase

    Args:
        inpha (xr.DataArray): array of phase (for now, the script will create cpx from phase)
        blocklen (int): size of rectangular window in pixels
        alpha (float): Goldstein alpha parameter
        ovlpx (int): how many pixels should overlap the window (None means automatically blocklen/4)
        nproc (int): number of processors to be used by dask
        returncoh (boolean): return coherence instead of the spectral magnitude

    Returns:
        xr.DataArray,xr.DataArray: filtered phase, magnitude (try np.log to use for masking)
    """
    if ovlpx == None:
        ovlpx = int(blocklen / 4)  # does it make sense? gamma recommends /8 but this might be too much?
    # dask works by adding extra pixels around the block window. thus calculate the central window here:
    block_core = blocklen - ovlpx
    outpha = inpha.copy()
    incpx = pha2cpx(inpha.fillna(0).values)
    winsize = (block_core-ovlpx, block_core-ovlpx)
    if USE_DASK:
        incpxb = da.from_array(incpx, chunks=winsize)
        # f=cpxb.map_overlap(goldstein_AH, alpha=alpha, depth=ovlpx, boundary='reflect', meta=np.array((), dtype=np.complex128), chunks = (1,1))
        f = incpxb.map_overlap(goldstein_AHML, alpha=alpha, mask_nyquist=mask_nyquist, returnphadiff = returncoh,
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
                # extract overlapped tile
                tile = extract_with_reflect(incpx, ys, xs, ovlpx)
                # apply your filter
                tile_out = goldstein_AHML(
                    tile,
                    alpha=alpha,
                    mask_nyquist=mask_nyquist,
                    returnphadiff=returncoh
                )
                # crop back to core region
                yc = slice(ovlpx, ovlpx + (ys.stop - ys.start))
                xc = slice(ovlpx, ovlpx + (xs.stop - xs.start))
                outcpx[ys, xs] = tile_out[yc, xc]
    outpha.values = np.angle(outcpx)
    outmag = outpha.copy()
    outmag.values = np.abs(outcpx)
    outmag.values[outmag.values > 1] = 1 # just in case..
    if returncoh:
        # obsolete, will probably remove it
        print('better use specmag - we will probably remove the returncoh function')
        outmag.values = coh_from_phadiff(outmag.values-np.pi, 3)
    else:
        phadiff = outpha.copy()
        phadiff.values = wrap2phase(np.angle(incpx) - outpha.values)
        phadiff.values = coh_from_phadiff(phadiff.values)
        phadiff.values[np.isnan(phadiff.values)] = 0
        outmag = phadiff * outmag
    return outpha, outmag

'''
def goldstein_AHML(block, alpha=0.8, kernelsigma=0.75, mask_nyquist=False, returnphadiff=True):
    cpx_fft = np.fft.fft2(block)
    # get 2d spectral magnitude of the block
    H = np.abs(cpx_fft)
    #firstfreq = H[0][0]   # useful to get avg coh if /block.shape
    H = np.fft.fftshift(H)
    # mask frequencies above Nyquist frequency
    if mask_nyquist:
        mask = nyquistmask(block)
        H = H*mask
    # phase ramps using masked H (i.e. low pass)
    # cpxm=np.fft.ifft2(cpx_fft*np.fft.fftshift(Hm))
    
    if returnphadiff: 
        # this is based on phase difference after convolution within Nyquist freq range - needs improvement, but it works
        phadiff = wrap2phase(np.angle(block) - np.angle(np.fft.ifft2(cpx_fft * np.fft.ifftshift(H))))  # C[0])
        #cc = 1 - coh_from_phadiff(phadiff, 3)
        #cpxfilt = magpha2RI_array(cc, np.angle(cpxfilt))
        return phadiff
    # perform cross-correlation of the original cpx block with the low-pass result
    cc = cpx_fft * np.conj(np.fft.fftshift(Hm))
    cc = cpx_fft * np.conj(np.fft.fftshift(H))
    cc = np.abs(np.fft.ifft2(cc))  # now i need to somehow normalise cc - not solved yet
    #
    # horrible solution, but maybe works?
    gh = wrap2phase(np.angle(block) - np.angle(np.fft.ifft2(cpx_fft * np.fft.ifftshift(Hm))))  # C[0])
    bgr = 1 - coh_from_phadiff(gh, 3)
    # avgcc=np.max(Hm)/32/32
    # avgcc=firstfreq/32/32
    # cc=cc/32/32
    # cc=10*np.log10(cc)*avgcc/32/32
    
    # only now convolve with Gaussian kernel to filter (not masking here, although we might consider it)
    kernel = Gaussian2DKernel(x_stddev=kernelsigma)  # sigma 1 gives 9x9 gaussian kernel
    H = convolve(H, kernel)
    H = np.fft.ifftshift(H)
    # centering not needed? but maybe yes for mag/specmag
    #if meanH:
    meanH = np.median(H)
    if meanH != 0:
        H = H / meanH
    H = H ** alpha
    cpxfilt = np.fft.ifft2(cpx_fft * H)
    if returnphadiff:  # Oct 28, 2022: using the goldstein-filtered block to get the phadiff (for coh measure, later)
        # this is based on phase difference after convolution within Nyquist freq range - needs improvement, but it works
        # recalc now, from the filtered version
        mask = nyquistmask(block)
        cpx_fft = np.fft.fft2(pha2cpx(np.angle(cpxfilt)))
        H = np.abs(cpx_fft)
        H = np.fft.fftshift(H)
        H = H * mask
        cpxnyquistfilt = np.fft.ifft2(cpx_fft * np.fft.ifftshift(H))
        # nah the phase difference can be done easier, just.. for now this:
        #phadiff = wrap2phase(np.angle(block) - np.angle(cpxnyquistfilt))  # C[0])
        phadiff = wrap2phase(np.angle(cpxfilt) - np.angle(cpxnyquistfilt))  # C[0])
        #cc = 1 - coh_from_phadiff(phadiff, 3) # will calc this only later, to avoid ovlps aliasing
        cpxfilt = magpha2RI_array(phadiff+np.pi, np.angle(cpxfilt))  # can mag be negative? i don't think so
        #return phadiff
    # cc=np.abs(cpxfilt)
    # cc = cpx_fft*np.conj(np.fft.fftshift(Hm))
    # cc = np.abs(np.fft.ifft2(cc))
    # now put cc instead of the filtered spectral magnitude
    return cpxfilt
'''

'''
def goldstein_filter_xr(inpha, blocklen=16, alpha=0.8, ovlpx=None, nproc=1, returncoh=True,
                        mask_nyquist=False):  # ovlwin=8, nproc=1):
    """Goldstein filtering of phase

    Args:
        inpha (xr.DataArray): array of phase (for now, the script will create cpx from phase)
        blocklen (int): size of rectangular window in pixels
        alpha (float): Goldstein alpha parameter
        ovlpx (int): how many pixels should overlap the window
        nproc (int): number of processors to be used by dask
        returncoh (boolean): return coherence instead of the spectral magnitude

    Returns:
        xr.DataArray,xr.DataArray: filtered phase, magnitude (try np.log to use for masking)
    """
    if ovlpx == None:
        ovlpx = int(blocklen / 4)  # does it make sense? gamma recommends /8 but this might be too much?
    # dask works by adding extra pixels around the block window. thus calculate the central window here:
    blocklen = blocklen - ovlpx
    outpha = inpha.copy()
    incpx = pha2cpx(inpha.fillna(0).values)
    winsize = (blocklen, blocklen)
    incpxb = da.from_array(incpx, chunks=winsize)
    # f=cpxb.map_overlap(goldstein_AH, alpha=alpha, depth=ovlpx, boundary='reflect', meta=np.array((), dtype=np.complex128), chunks = (1,1))
    f = incpxb.map_overlap(goldstein_AHML, alpha=alpha, mask_nyquist=mask_nyquist, returnphadiff = returncoh,
                         depth=ovlpx, boundary='reflect',
                         meta=np.array((), dtype=np.complex128), chunks=(1, 1))
    cpxb = f.compute(num_workers=nproc)
    outpha.values = np.angle(cpxb)
    outmag = outpha.copy()
    outmag.values = np.abs(cpxb)
    if returncoh:
        outmag.values = coh_from_phadiff(outmag.values-np.pi, 3)
        
        # calculating the fake coh from freqs below nyquist, proper way (although longer - need to improve it:
        f = incpxb.map_overlap(goldstein_AHML, alpha=alpha, mask_nyquist=True, returnphadiff=True,
                             depth=ovlpx, boundary='reflect',
                             meta=np.array((), dtype=np.float32), chunks=(1, 1))
        phadiff = f.compute(num_workers=nproc)
        outmag.values = 1 - coh_from_phadiff(phadiff, 3)
        
        #outmag[outmag==1]=0
    return outpha, outmag
'''

'''
def goldstein_filter_xr(inpha, blocklen=16, alpha=0.8, ovlpx=None, nproc=1, returncoh=True, mask_nyquist=False): #ovlwin=8, nproc=1):
    """Goldstein filtering of phase
    
    Args:
        inpha (xr.DataArray): array of phase (for now, the script will create cpx from phase)
        blocklen (int): size of rectangular window in pixels
        alpha (float): Goldstein alpha parameter
        ovlpx (int): how many pixels should overlap the window
        nproc (int): number of processors to be used by dask
        returncoh (boolean): return coherence instead of the spectral magnitude
        
    Returns:
        xr.DataArray,xr.DataArray: filtered phase, magnitude (try np.log to use for masking)
    """
    if ovlpx==None:
        ovlpx=int(blocklen/4) # does it make sense? gamma recommends /8 but this might be too much?
    # dask works by adding extra pixels around the block window. thus calculate the central window here:
    blocklen=blocklen-ovlpx
    outpha=inpha.copy()
    incpx=pha2cpx(inpha.fillna(0).values)
    winsize = (blocklen, blocklen)
    cpxb = da.from_array(incpx, chunks=winsize)
    # f=cpxb.map_overlap(goldstein_AH, alpha=alpha, depth=ovlpx, boundary='reflect', meta=np.array((), dtype=np.complex128), chunks = (1,1))
    f = cpxb.map_overlap(goldstein_AHML, alpha=alpha, mask_nyquist=mask_nyquist, depth=ovlpx, boundary='reflect',
                         meta=np.array((), dtype=np.complex128), chunks=(1, 1))
    cpxb=f.compute(num_workers=nproc)
    outpha.values=np.angle(cpxb)
    outmag=outpha.copy()
    if returncoh:
        phadiff = wrap2phase(outpha-inpha)
        outmag.values = coh_from_phadiff(phadiff)
    else:
        outmag.values=np.abs(cpxb)
    return outpha,outmag
'''

def unit_circle(r):
    A = np.arange(-r,r+1)**2
    dists = np.sqrt(A[:,None] + A)
    return np.abs(dists<r).astype(int)
    #return (np.abs(dists-r)<0.5).astype(int) # outline only


def nyquistmask(block):
    mask=np.zeros(block.shape) #should be square
    nyquistlen=int(mask.shape[0]/2+0.5) + 1 #+ extrapx
    circle=unit_circle(int(nyquistlen/2+0.5)) #will contain +1 px for zero
    i=int((mask.shape[0]-circle.shape[0])/2+0.5)
    j=int((mask.shape[1]-circle.shape[1])/2+0.5)
    mask[i:i+circle.shape[0],j:j+circle.shape[1]]=circle
    return mask


def pha2cpx(pha):
    """Creates normalised cpx interferogram from phase.
    (if xr.DataArray, it will again return xr.DataArray)
    """
    return np.exp(1j*pha)


def wrap2phase(A):
    """Wraps array to -pi,pi (or 0,2pi?)
    """
    return np.angle(np.exp(1j*A))


def make_avg_amp(mlitiflist, hgtxr, input_is_intensity=True):
    """Generates average amplitude from list of MLI tiffs
    if input_is_intensity==True, we first convert to amplitude using sqrt
    """
    avgamp = hgtxr*0
    nopixels = avgamp.copy()
    for ampf in mlitiflist:
        try:
            amp = io.read_geotiff(ampf) #/ 255
        except:
            print('error reading '+ampf)
            continue
        amp[np.isnan(amp)] = 0
        nopixels.values[amp>0] += 1
        if input_is_intensity:
            amp=np.sqrt(amp)
        avgamp = avgamp + amp
    avgamp = avgamp/nopixels
    return avgamp


def make_std_amp(mlitiflist, avgamp, input_is_intensity=True):
    """Generates standard deviation of amplitude from list of MLI tiffs
    """
    ddof = 1
    avgvar = avgamp*0
    nopixels = avgvar.copy()
    for ampf in mlitiflist:
        try:
            amp = io.read_geotiff(ampf)
        except:
            print('error reading '+ampf)
            continue
        amp[np.isnan(amp)] = 0
        nopixels.values[amp>0] += 1
        if input_is_intensity:
            amp=np.sqrt(amp)
        avgvar = avgvar + (amp - avgamp)**2
    # correct for ddof
    sumpx = nopixels - ddof
    #sumpx[sumpx<1] = np.nan
    sumpx.values[sumpx<1] = np.nan
    avgstd = np.sqrt(avgvar/sumpx)
    return avgstd


def make_avg_coh(group, hgtxr):
    """Generates average coherence from 'group'
    """
    avgcoh = hgtxr*0
    nopixels = avgcoh.copy()
    for cohf in group['cohf']:
        try:
            coh = io.read_geotiff(cohf) / 255
        except:
            print('error reading '+cohf)
            continue
        coh[np.isnan(coh)] = 0
        nopixels.values[coh>0] += 1
        avgcoh = avgcoh + coh
    avgcoh = avgcoh/nopixels
    return avgcoh


def make_std_coh(group, avgcoh):
    """Generates standard deviation of coherence from 'group'
    """
    ddof = 1
    avgvar = avgcoh*0
    nopixels = avgvar.copy()
    for cohf in group['cohf']:
        try:
            coh = io.read_geotiff(cohf) / 255
        except:
            print('error reading '+cohf)
            continue
        coh[np.isnan(coh)] = 0
        nopixels.values[coh>0] += 1
        avgvar = avgvar + (coh - avgcoh)**2
    # correct for ddof
    sumpx = nopixels - ddof
    #sumpx[sumpx<1] = np.nan
    sumpx.values[sumpx<1] = np.nan
    avgstd = np.sqrt(avgvar/sumpx)
    return avgstd


def get_date_matrix(pairs):
    date_matrix = pd.DataFrame(pairs, columns=['pair'])
    date_matrix['date1'] = pd.to_datetime(date_matrix.pair.str[:8], format='%Y%m%d')
    date_matrix['date2'] = pd.to_datetime(date_matrix.pair.str[9:], format='%Y%m%d')
    date_matrix['btemp'] = date_matrix.date2 - date_matrix.date1
    date_matrix = date_matrix.set_index('pair')
    return date_matrix


def build_amp_avg_std(frame, return_ampstab = False, input_is_intensity = True):    #, input_is_intensity=True):
    """Builds amplitude stability map (or just avg/std amplitude) of a frame
    Args:
        frame (str)
        return_ampstab (bool): if True, returns amplitude stability, otherwise avg amp and std amp
    """
    # TODO: change to use MLIs in local folder (may exist)
    # TODO: check if D_A from mean and std of DIFF AMPLITUDEs would be better than using mean amplitude, i.e. D_A=std(\Delta A)/mean(\Delta A), or as in Hooper, 2008: D_A=std(\Delta A)/mean_A
    # input_is_intensity(bool): if True, will first convert the input work with intensity (amp squared)
    try:
        import framecare as fc
    except:
        print('framecare not loaded - amplitude stability will not work')
        return False
    track=str(int(frame[:3]))
    #epochsdir = os.path.join(os.environ['LiCSAR_public'], track, frame, 'epochs')
    hgtfile = os.path.join(os.environ['LiCSAR_public'], track, frame, 'metadata', frame+'.geo.hgt.tif')
    hgtxr = xr.open_rasterio(hgtfile)
    hgtxr = hgtxr.squeeze('band').drop('band')
    mlitiflist = fc.get_epochs(frame, return_mli_tifs = True)
    print('generating amp average')
    ampavg = make_avg_amp(mlitiflist, hgtxr, input_is_intensity=input_is_intensity)
    print('generating amp std')
    ampstd = make_std_amp(mlitiflist, ampavg, input_is_intensity=input_is_intensity)
    if return_ampstab:
        #ampstab = 1 - ampstd/ampavg
        ampstab = ampavg / (ampstd ** 2)
        ampstab.values[ampstab<=0] = 0.00001
        #ampstab = 1 - ampstab
        return ampstab
    else:
        return ampavg, ampstd


def build_coh_avg_std(frame, ifgdir = None, days = 'all', monthly = False, outnopx = False, do_std = False, do_tif = False):
    """Builds coherence stability map (or just avg/std coherence) of a frame
    
    Args:
        frame (str):  frame id to generate coherence map(s) from
        ifgdir (str): path to directory containing the input interferograms. By default None = set source directory from LiCSAR_public
        days (str or int): for what Btemp to generate mean coherence map. By default 'all' = process all Btemps
        monthly (boolean): if True, generate the coh maps per calendar month (generates 12 geotiff files). By default: False
        outnopx (boolean): if True, outputs also map of number of non-NaN pixels used to generate the mean coh map. By default: False
        do_std (boolean): if True, generates also std dev of coherence in time. By default: False
        do_tif (boolean): if True, exports the output geotiff (as e.g. FRAME.geo.meancoh.all.tif)
    
    Returns:
        xr.DataArray [, xr.DataArray, xr.DataArray]
    """
    track=str(int(frame[:3]))
    if not ifgdir:
        ifgdir = os.path.join(os.environ['LiCSAR_public'], track, frame, 'interferograms')
    try:
        pairs = get_ifgdates(ifgdir)
    except:
        print('error, dropping frame '+frame)
        pairs = None
        return False
    pairsall = get_date_matrix(pairs)
    pairsall['pair'] = list(pairsall.index)
    pairsall['cohf'] = ifgdir + '/' + pairsall.pair + '/' + pairsall.pair + '.geo.cc.tif'
    if days != 'all':
        pairs = pairsall[pairsall.btemp == str(days)+' days']
    #pairs['datetocheck'] = pairs.date1 + pd.Timedelta('6 days')
    #pairs['month'] = pairs['datetocheck'].dt.month
    hgtfile = os.path.join(os.environ['LiCSAR_public'], track, frame, 'metadata', frame+'.geo.hgt.tif')
    hgtxr = xr.open_rasterio(os.path.join(hgtfile))
    hgtxr = hgtxr.squeeze('band').drop('band')
    if not monthly:
        print('generating coh average')
        if days == 'all':
            print('fast written solution, will output xr Dataset of avg cohs')
            coherences = xr.Dataset()
            #ndays = pairsall.btemp.dt.days.unique()
            #ndays.sort()
            daygroups = [(6,6), (12,12), (18,24), (30,42), (48,72), (78,96), (102,156), (162,200), (201,300), (301,400)]
            for daygroup in daygroups:
                print('preparing coh avgs for btemp between {0} and {1} days'.format(daygroup[0],daygroup[1]))
                pairs = pairsall[np.isin(pairsall.btemp.dt.days, np.arange(daygroup[0], daygroup[1]+1))]
                #now, this will select in periods between 1st March and 1st September
                for setX in [([3,4,5,6,7,8], 'summer'), ([9,10,11,12,1,2], 'winter')]:
                    setX_time = setX[0]
                    setX_label = setX[1]
                    center_date = pairs.date1+(pairs.date2-pairs.date1)/2
                    setA = pairs[np.isin(center_date.dt.month,setX_time)]
                    if len(setA) > 1:
                        cohavgA = make_avg_coh(setA, hgtxr)
                        cohavgA.attrs['number of input cohs'] = len(setA)
                        nameA = 'mean coh {0}-{1} days {2}'.format(daygroup[0], daygroup[1], setX_label)
                        coherences[nameA] = cohavgA
                        if do_tif:
                            # ok, export it to current folder
                            outtif = frame+'.geo.meancoh.{0}-{1}days.{2}.tif'.format(daygroup[0], daygroup[1], setX_label)
                            try:
                                cohavgE = cohavgA.rename({'x': 'lon','y': 'lat'}).sortby(['lon','lat'])
                            except:
                                print('debug: cohavgA is already with lon, lat - check it further')
                                cohavgE = cohavgA.sortby(['lon','lat'])
                            export_xr2tif(cohavgE, outtif, dogdal = False, debug = False)
                            print('exported to: ' + outtif)
                # cohavgB.plot(vmin=0,vmax=0.9)
                # plt.show()
                #for ddays in days:
                # 
            return coherences
        else:
            cohavg = make_avg_coh(pairs, hgtxr)
            if do_std:
                print('generating coh std')
                cohstd = make_std_coh(pairs, cohavg)
            else:
                cohstd = 0
    else:
        pairs['month'] = pairs['date1'].dt.month
        for i, group in pairs.groupby('month'):
            print('preparing month '+str(i)+' from {} coh maps'.format(str(len(group))))
            out = make_avg_coh(group, hgtxr)
            outtif = frame+'.avg_coh.month'+str(i)+'.tif'
            print('exporting to '+outtif)
            out.rio.write_crs("epsg:4326", inplace=True).rio.to_raster(outtif)
    if do_tif:
        #outtif = os.path.join(os.environ['LiCSAR_public'], track, frame, 'metadata', frame+'.geo.meancoh.'+str(days)+'.tif')
        outtif = frame+'.geo.meancoh.'+str(days)+'.tif'
        nopx = len(pairs)
        cohavg = (cohavg*255).astype(np.uint8)
        cohavg.attrs['NUMBER_OF_INPUT_FILES'] = nopx
        cohavg = cohavg.rename({'x': 'lon','y': 'lat'}).sortby(['lon','lat'])
        export_xr2tif(cohavg, outtif, dogdal = False, debug = False)
        print('exported to: '+outtif)
    if outnopx:
        nopx = len(pairs)
        return cohavg, cohstd, nopx
    else:
        return cohavg, cohstd



# Solution by Andy and Karsten to recalculate costs for masked (NN-filled) areas - not used here yet

def make_snaphu_costs(mask, costsfile = ''):
    """Creates proper costs file from mask to be used by snaphu.
    Args:
        mask (np.ndarray): expected is: 0 for what is to be masked, 1 for what should remain (hi coh)
        costsfile (str): where to store the costs file
    """
    #parts of the interferogram with low coherence
    #zeroix = coh < gc.coh_unwrap_threshold  #orig value was 0.5
    #mask = .. #must be boolean?
    #zeroix = mask.astype(np.int8)
    zeroix = np.abs(mask - 1) # reversing 0/1 for get_edges
    #get edges
    edges, n_edge, rowix, colix, gridix = get_edges(mask, zeroix)
    #create costs
    rowcost, colcost = get_costs(edges, n_edge, rowix, colix, zeroix)
    #find spots which are not below coherence threshold
    ithis, jthis = np.where(~zeroix)
    # now export to outcostsfile
    with open(costsfile,'w') as f:
        rowcost.tofile(f)
        colcost.tofile(f)
    return costsfile

################################################################################
# Get edges function
################################################################################
#
def get_edges(ph,zeroix):
    import scipy.spatial as spat
    length, width = ph.shape
    i,j = np.where(~zeroix)
    datapoints = np.array((i,j)).T
    ix = np.ones(ph.shape,dtype=bool)
    iq,jq = np.where(ix)
    dq = np.array((iq,jq)).T
    nntree = spat.cKDTree(datapoints,leafsize=10,compact_nodes=False,balanced_tree=False)
    distq, gridix = nntree.query(dq,n_jobs=-1)
    rowedges = np.array((gridix[:-width],
                         gridix[width:])).T
    gridixT = np.reshape(gridix,(length,width)).T.flatten()
    coledges = np.array((gridixT[:-length],
                         gridixT[length:])).T
    grid_edges = np.vstack((rowedges,coledges))
    sortix = np.argsort(grid_edges, axis=1)
    sort_edges = np.sort(grid_edges,axis=1)
    edge_sign = sortix[:,1]-sortix[:,0]
    sort_edges_flat = sort_edges[:,0]+sort_edges[:,1]*sort_edges.shape[0]
    dummy, alledge_ix, inverse_ix = np.unique(sort_edges_flat,
                                              return_index=True, 
                                              return_inverse=True)
    alledges = sort_edges[alledge_ix,:]
    alledges[alledges[:,0] == alledges[:,1]] = -1
    alledges_flat = alledges[:,0]+alledges[:,1]*alledges.shape[0]
    dummy, edge_ix, inverse_ix2 = np.unique(alledges_flat,
                                            return_index=True, 
                                            return_inverse=True)
    edges = alledges[edge_ix,:]
    edges = np.delete(edges,0,axis=0)
    n_edge = edges.shape[0]
    edges = np.hstack((np.arange(n_edge)[:,None]+1,edges))
    gridedgeix = (inverse_ix2[inverse_ix]-1)
    sameixval = gridedgeix.max()+1
    gridedgeix[gridedgeix == -1] = sameixval
    gridedgeix *= edge_sign
    rowix = np.ma.array(np.reshape(gridedgeix[:width*
                                              (length-1)],
                       (length-1,width)))
    rowix = np.ma.masked_where(abs(rowix) == sameixval,rowix)
    colix = np.ma.array(np.reshape(gridedgeix[width*
                                              (length-1):],
                       (width-1,length)).T)
    colix = np.ma.masked_where(abs(colix) == sameixval,colix)
    return edges, n_edge, rowix, colix, gridix


################################################################################
# Get costs
################################################################################
def get_costs(edges, n_edge, rowix, colix, zeroix):
    length, width = zeroix.shape
    maxshort = 32000
    costscale = 40
    nshortcycle = 100
    i,j = np.where(~zeroix)
    grid_edges = np.vstack((rowix.compressed()[:,None],colix.compressed()[:,None]))
    n_edges =  np.histogram(abs(grid_edges),n_edge,(0,n_edge))[0]
    edge_length = np.sqrt(np.diff(i[edges[:,1:]],axis=1)**2+
                          np.diff(j[edges[:,1:]],axis=1)**2)
    sigsq_noise = np.zeros(edge_length.shape,dtype=np.float32)
    aps_range = 20000
    sigsq_aps = (2*np.pi)**2
    sigsq_noise += sigsq_aps*(1-np.exp(-edge_length
                                       * 80
                                       * 3 / aps_range))
    sigsq_noise /= 10
    sigsq = np.int16((sigsq_noise*nshortcycle**2)/costscale*n_edges[:,None])
    sigsq[sigsq<1] = 1
    rowcost = np.zeros((length-1,width*4),dtype=np.int16)
    colcost = np.zeros((length,(width-1)*4),dtype=np.int16)
    rowstdgrid = np.ones(rowix.shape,dtype=np.int16)
    colstdgrid = np.ones(colix.shape,dtype=np.int16)
    rowcost[:,2::4] = maxshort
    colcost[:,2::4] = maxshort
    rowcost[:,3::4] = (-1-maxshort)+1
    colcost[:,3::4] = (-1-maxshort)+1
    if hasattr(rowix.mask,"__len__"):
        rowstdgrid[~rowix.mask] = sigsq[abs(rowix.compressed())].squeeze()
    else:
        mask = np.ones(rowstdgrid.shape,dtype=np.bool_)
        rowstdgrid[mask] = sigsq[abs(rowix.compressed())].squeeze()
    rowcost[:,1::4] = rowstdgrid
    if hasattr(colix.mask,"__len__"):
        colstdgrid[~colix.mask] = sigsq[abs(colix.compressed())].squeeze()
    else:
        mask = np.ones(colstdgrid.shape,dtype=np.bool_)
        colstdgrid[mask] = sigsq[abs(colix.compressed())].squeeze()
    colcost[:,1::4] = colstdgrid
    return rowcost, colcost


def clip_xr(xar, cliparea_geo, pxborder=0):
    if 'lat' not in xar.coords:
        print('warning - perhaps old xarray version - trying anyway')
        xar = xar.rename_dims({'x':'lon','y':'lat'})
    minclipx, maxclipx, minclipy, maxclipy = cliparea_geo.split('/')
    minclipx, maxclipx, minclipy, maxclipy = float(minclipx), float(maxclipx), float(minclipy), float(maxclipy)
    if minclipy > maxclipy:
        print('you switched min max in crop coordinates (latitude). fixing')
        tmpcl = minclipy
        minclipy=maxclipy
        maxclipy=tmpcl
    if minclipx > maxclipx:
        print('you switched min max in crop coordinates (longitude). fixing')
        tmpcl = minclipx
        minclipx=maxclipx
        maxclipx=tmpcl
    resdeg = get_resolution(xar, in_m=False)
    xar=xar.sel(lon=slice(minclipx-pxborder*resdeg, maxclipx+pxborder*resdeg), lat=slice(maxclipy+pxborder*resdeg, minclipy-pxborder*resdeg))
    return xar

#### extra functions (not used in the workflow, but considered useful!)

def deramp_unw(xrda, dim=['lat','lon']):
    """Deramps unwrapped interferogram
    """
    da = xrda.fillna(0).copy(deep=True)
    dt = xr.apply_ufunc(
                    _detrend_2d_ufunc,
                    da,
                    input_core_dims=[dim],
                    output_core_dims=[dim],
                    output_dtypes=[da.dtype],
                    vectorize=True,
                    dask="parallelized",
                )
    return dt


def _detrend_2d_ufunc(arr):
    assert arr.ndim == 2
    N = arr.shape
    col0 = np.ones(N[0] * N[1])
    col1 = np.repeat(np.arange(N[0]), N[1]) + 1
    col2 = np.tile(np.arange(N[1]), N[0]) + 1
    G = np.stack([col0, col1, col2]).transpose()
    d_obs = np.reshape(arr, (N[0] * N[1], 1))
    m_est = np.dot(np.dot(spl.inv(np.dot(G.T, G)), G.T), d_obs)
    d_est = np.dot(G, m_est)
    linear_fit = np.reshape(d_est, N)
    return arr - linear_fit


def deramp_ifg_tif(phatif, unwrap_after = True):
    """Deramps wrapped interferogram geotiff (both diff_pha and diff_unfiltered should work here)
    """
    # works fine if the path is to some diff_pha.tif file inside $LiCSAR_public only!
    phatif = os.path.realpath(phatif)
    ext=phatif.split('.')[-2]
    if not os.path.exists(phatif):
        print('the input tif does not exist, exiting')
        return 0
    xrpha = load_tif2xr(phatif, fixnanzero=True)
    xrpha_detrended = detrend_ifg_xr(xrpha, isphase=True)
    xrpha_detrended = xrpha_detrended.where(xrpha != 0).fillna(0)
    phatif_orig = phatif.replace('.geo.'+ext+'.tif','.geo.'+ext+'.orig.tif')
    rc = os.system('mv {0} {1}'.format(phatif, phatif_orig))
    rc = os.system('mv {0} {1}'.format(phatif.replace('.geo.'+ext+'.tif','.geo.diff.png'), 
       phatif.replace('.geo.'+ext+'.tif','.geo.diff.orig.png')))
    export_xr2tif(xrpha_detrended, phatif)
    # just do also preview
    try:
        create_preview(phatif, 'wrapped')
    except:
        print('preview not generated')
    if unwrap_after:
        # and probably reunwrapping is needed...
        # doing it original way
        frame = phatif.split('/')[-4]
        pair = phatif.split('/')[-2]
        unwtif = phatif.replace('.geo.'+ext+'.tif','.geo.unw.tif')
        unwtif_orig = unwtif.replace('.geo.unw.tif','.geo.unw.orig.tif')
        os.system('mv {0} {1}'.format(unwtif, unwtif_orig))
        os.system('mv {0} {1}'.format(unwtif.replace('.geo.unw.tif','.geo.unw.png'), unwtif.replace('.geo.unw.tif','.geo.unw.orig.png')))
        os.system('unwrap_geo.sh {0} {1}'.format(frame, pair))
        #or using this approach? well... it takes some 5x+ longer!!!, so perhaps not
        #outtif = phatif.replace('.geo.diff_pha.tif','.geo.unw.tif')
        #process_ifg(frame, pair, ml = 1, pre_detrend = False, outtif = outtif)
    
