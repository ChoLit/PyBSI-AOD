"""Small frozen adapter for the exact SciPy 1.9.3 kernels used in this application."""
import sys
import math
import numpy as np

if getattr(sys, "frozen", False):
    import _nd_image, _ni_label, _zeros
else:
    from scipy.ndimage import _nd_image, _ni_label
    from scipy.optimize import _zeros

_REFLECT = 2

def gaussian_filter(a, sigma):
    radius = int(4*sigma+.5)
    x = np.arange(-radius, radius+1)
    weights = np.exp(-.5/(sigma*sigma)*x**2)
    weights /= weights.sum()
    for axis in range(a.ndim):
        out = np.empty_like(a)
        _nd_image.correlate1d(a, weights, axis, out, _REFLECT, 0., 0)
        a = out
    return a

gaussian_filter1d = gaussian_filter

def maximum_filter(a, size):
    for axis in range(a.ndim):
        out = np.empty_like(a)
        _nd_image.min_or_max_filter1d(a, size, axis, out, _REFLECT, 0., 0, 0)
        a = out
    return a

def label(mask, structure):
    out = np.empty(mask.shape, dtype=np.int32)
    count = _ni_label._label(mask, np.asarray(structure,dtype=bool), out)
    return out, count

def find_objects(labels):
    return _nd_image.find_objects(labels, int(labels.max()))

def brentq(f,a,b):
    return _zeros._brentq(f,a,b,2e-12,4*np.finfo(float).eps,100,(),False,True)

def ndtr(x):
    return .5*math.erfc(-x/math.sqrt(2))

def closest_sites(grid, points):
    # Only 1024 sites at most. Bound temporary arrays to 64 rows each.
    coords=np.asarray(grid,dtype=float)
    ids=np.empty(len(points),dtype=np.intp)
    for start in range(0,len(points),64):
        chunk=points[start:start+64]
        d=chunk[:,None,:]-coords
        ids[start:start+64]=np.argmin(np.sum(d*d,axis=2),axis=1)
    return np.linalg.norm(points-coords[ids],axis=1), ids
