"""Per-site square sums and conservative two-population histogram calibration."""
import numpy as np
from PIL import Image
from AAC.compact_math import gaussian_filter1d, ndtr, brentq


# Largest odd side whose maximum 16-bit sum fits the signed threshold editor.
MAX_SIDE = 181


def check_side(width):
    if type(width) is not int or not 1 <= width <= MAX_SIDE or width % 2 == 0:
        raise ValueError(f"ROI 边长必须是 1 至 {MAX_SIDE} 的奇数。")
    return width


def windows(rois, width, shape):
    check_side(width)
    h,w = shape[:2]
    result = []
    for i, pt in enumerate(rois):
        x,y = map(round,pt)
        left, top = x-width//2, y-width//2
        if min(left,top)<0 or left+width>w or top+width>h:
            raise ValueError(f"ROI {i} 越界，请确认相机区域并重新寻峰。")
        result.append((slice(top,top+width),slice(left,left+width)))
    return result


def estimate(samples):
    # Use all counts for display. A single extreme outlier should not define a population.
    a = np.sort(np.asarray(samples,dtype=float))
    if len(a)<12:
        return -1, '样本不足'
    if not np.isfinite(a).all() or a[0]<0:
        return -1, '无效计数'
    trim = max(1,len(a)//100)
    core = a[trim:-trim]
    lo,hi = core[0],core[-1]
    if hi-lo < 2:
        return -1, '单峰'
    bins = min(96,max(12,int(np.sqrt(len(a))*2)),int(hi-lo)+1)
    hist, edges = np.histogram(core,bins=bins)
    centers = (edges[:-1]+edges[1:])/2
    # Otsu between-class variance, followed by independent support and valley checks.
    n = np.cumsum(hist)[:-1]
    mass = np.cumsum(hist*centers)[:-1]
    m = len(core)-n
    score = n*m*(mass/n-(np.dot(hist,centers)-mass)/m)**2
    split = int(np.argmax(score))+1
    lower = core[core<edges[split]]
    upper = core[core>=edges[split]]
    if min(len(lower),len(upper)) < max(3,int(np.ceil(.05*len(a)))):
        return -1, '单侧样本少'
    separation = upper.mean()-lower.mean()
    if separation < 4.0 * np.sqrt((lower.var()+upper.var())/2):
        return -1, '峰重叠'
    smooth = gaussian_filter1d(hist.astype(float),.85)
    left = int(np.argmax(smooth[:split]))
    right = split+int(np.argmax(smooth[split:]))
    if right-left < 3:
        return -1, '峰间距小'
    valley = smooth[left+1:right]
    if valley.min() > .6*min(smooth[left],smooth[right]):
        return -1, '谷不明显'
    candidates = np.flatnonzero(valley <= valley.min()+.03*min(smooth[left],smooth[right]))+left+1
    mid = .5*(lower.mean()+upper.mean())
    j = candidates[np.argmin(abs(centers[candidates]-mid))]
    threshold = int(np.floor(mid if valley.min()==0 and lower[-1] < mid < upper[0] else centers[j]))
    if not 0<=threshold<=2147483647:
        return -1, '计数超限'
    return threshold,'自动'


def calibrate(files, xy, width, shape, gaussian=True):
    bounds = windows(xy,width,shape)
    if len(files)*len(bounds)>8000000:
        raise ValueError('标定数据量过大，请分批选图。')
    # Vectorized gathering uses identical slices to runtime occupancy.
    ys = np.array([y.start for y,x in bounds])[:,None,None]+np.arange(width)[None,:,None]
    xs = np.array([x.start for y,x in bounds])[:,None,None]+np.arange(width)[None,None,:]
    counts = np.empty((len(files),len(bounds)),dtype=np.float64)
    for i,path in enumerate(files):
        with Image.open(path) as im:
            frame=np.asarray(im)
            if frame.shape != shape:
                raise ValueError(f'{path.name} 图像尺寸发生改变')
            # Bound temporary gather memory even for large windows and many sites.
            batch = max(1, 1048576 // (width*width))
            for j in range(0,len(bounds),batch):
                sl = slice(j,j+batch)
                counts[i,sl]=frame[ys[sl],xs[sl]].sum(axis=(1,2),dtype=np.float64)
    fits=np.full((len(bounds),9),np.nan)
    limits,states=[],[]
    for i,column in enumerate(counts.T):
        value,state=estimate(column)
        if gaussian and value>=0:
            try:
                fit=gaussian_estimate(column)
            except (ValueError,ArithmeticError):
                fit=None
            if fit:
                value,fits[i]=fit
                state='双高斯'
            else:
                state='谷底'
        limits.append(value)
        states.append(state)
    return dict(counts=counts,limits=np.array(limits),states=np.array(states),fits=fits)


def gaussian_estimate(samples):
    """Two-component normal EM. Return fitted error estimates only for resolved peaks."""
    x=np.sort(np.asarray(samples,dtype=float))
    if len(x)<32 or not np.isfinite(x).all() or x[0]<0:
        return None
    cut=max(1,len(x)//100)
    core=x[cut:-cut]
    m=np.percentile(core,[20,80])
    if m[1]-m[0]<2:
        return None
    s=np.full(2,max(.5,np.std(core)/2))
    w=np.array([.5,.5])
    for _ in range(70):
        lp=np.log(w/s)-.5*((core[:,None]-m)/s)**2
        resp=np.exp(lp-lp.max(axis=1,keepdims=True))
        resp/=resp.sum(axis=1,keepdims=True)
        mass=resp.sum(axis=0)
        if min(mass)<max(4,.05*len(core)):
            return None
        new=(resp*core[:,None]).sum(axis=0)/mass
        new_s=np.maximum(.5,np.sqrt((resp*(core[:,None]-new)**2).sum(axis=0)/mass))
        delta=max(np.max(abs(new-m)),np.max(abs(new_s-s)))
        m,s,w=new,new_s,mass/len(core)
        if delta<1e-5:
            break
    if m[1]-m[0]<3.5*np.sqrt(np.mean(s*s)):
        return None
    # Weighted density crossing between the two centers.
    def diff(t):
        p=np.log(w/s)-.5*((t-m)/s)**2
        return p[0]-p[1]
    if diff(m[0])<=0 or diff(m[1])>=0:
        return None
    threshold=int(np.floor(brentq(diff,*m)))
    if not 0<=threshold<=2147483647:
        return None
    fp=float(ndtr((m[0]-threshold-.5)/s[0]))
    fn=float(ndtr((threshold+.5-m[1])/s[1]))
    return threshold,[*m,*s,*w,fp,fn,1-(fp+fn)/2]
