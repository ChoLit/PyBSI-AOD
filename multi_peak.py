"""Joint scan-peak fits using bounded damped least squares."""
import numpy as np

MAX_PEAKS=8
FIELDS=['PeakCount']+[f'Peak{i}{key}' for i in range(1,MAX_PEAKS+1)
                      for key in ('Center','FWHM','Amplitude')]

def fit_peaks(x,y,lorentz,n,initial):
    good=np.isfinite(x)&np.isfinite(y)
    x,y=x[good],y[good]
    order=np.argsort(x,kind='stable')
    x,y=x[order],y[order]
    xx,idx,m=np.unique(x,return_index=True,return_counts=True)
    if not 2<=n<=MAX_PEAKS or len(xx)<3*n+2 or not np.ptp(y):
        raise ValueError('有效扫描值不足或数据无变化')
    origin,span=xx[0],np.ptp(xx)
    offset,scale=y.mean(),np.ptp(y)
    t=(xx-origin)/span
    target=np.add.reduceat((y-offset)/scale,idx)/m
    weights=np.sqrt(m)
    gap=np.median(np.diff(t))
    floor=max(1e-8,min(gap*.5,.1/n))
    k=4. if lorentz else 4*np.log(2)
    def basis(v,c,w):
        z=k*((v[:,None]-c)/w)**2
        return 1/(1+z) if lorentz else np.exp(-z)
    def start(c,w):
        a=np.column_stack((np.ones(len(t)),basis(t,c,w)))
        b=np.linalg.lstsq(a*weights[:,None],target*weights,rcond=1e-10)[0]
        return np.r_[b,c,np.log(w)],target-a@b

    def seed(factor):
        # Select peaks in the residual, refitting the background after each addition.
        c,w=[],[]
        residual=target-np.median(target)
        for _ in range(n):
            r=np.abs(residual)
            for center in c:
                r[np.abs(t-center)<gap*.7]=-1
            j=np.argmax(r)
            if r[j]<=0 or t[j] in c:
                j=np.argmax(np.min(abs(t[:,None]-c),axis=1))
            a=b=j
            while a>0 and residual[a-1]*np.sign(residual[j])>r[j]*.5:a-=1
            while b<len(t)-1 and residual[b+1]*np.sign(residual[j])>r[j]*.5:b+=1
            c.append(t[j])
            w.append(np.clip((t[b]-t[a]+gap)*factor,floor,.9))
            p,residual=start(c,w)
        return p

    def solve(p):
        lam=1e-3
        done=False
        def calc(p,jac=False):
            amp,c,lw=np.split(p[1:],3)
            w=np.exp(lw)
            f=basis(t,c,w)
            residual=(target-p[0]-np.sum(f*amp,axis=1))*weights
            if not jac:return residual@residual
            d=t[:,None]-c
            dc=2*k*d/w**2*amp*(f*f if lorentz else f)
            J=np.column_stack((np.ones(len(t)),f,dc,dc*d))*weights[:,None]
            return residual,J
        for _ in range(120):
            r,J=calc(p,True)
            cost=r@r
            if cost<1e-22:
                done=True
                break
            normal=J.T@J
            rhs=J.T@r
            damp=np.diag(np.maximum(normal.diagonal(),1e-8))
            for _ in range(10):
                step=np.linalg.solve(normal+lam*damp,rhs)
                trial=p+step
                trial[1+n:1+2*n]=np.clip(trial[1+n:1+2*n],0,1)
                trial[-n:]=np.clip(trial[-n:],np.log(floor),np.log(2))
                value=calc(trial)
                if value<cost:
                    p=trial
                    lam=max(1e-10,lam/3)
                    done=cost-value<1e-11*cost or np.max(abs(step))<1e-9
                    break
                lam*=6
            else:
                done=np.max(abs(rhs))<1e-7
                break
            if done:break
        return calc(p),p,done

    if initial is not None:
        c=np.sort((np.asarray(initial)-origin)/span)
        if len(c)!=n or not np.all(np.isfinite(c)) or np.any(np.diff(c)<=0) or c[0]<0 or c[-1]>1:
            raise ValueError('请检查中心初值与扫描范围')
        distance=np.diff(c)
        w=np.minimum(np.r_[distance[0],distance],np.r_[distance,distance[-1]])
        starts=[start(c,np.clip(w*f,floor,1))[0] for f in (.35,.85,1.6)]
    else:
        starts=[seed(f) for f in (1.,.5,1.6)]
        c=np.linspace(.1,.9,n)
        starts.append(start(c,np.full(n,.65/n))[0])
    _,p,done=min((solve(s) for s in starts),key=lambda r:r[0])
    amp,c,lw=np.split(p[1:],3)
    ix=np.argsort(c)
    amp,c,w=amp[ix]*scale,c[ix],np.exp(lw[ix])
    base=offset+p[0]*scale
    prediction=base+np.sum(basis((x-origin)/span,c,w)*amp,axis=1)
    r2=1-np.sum((y-prediction)**2)/np.sum((y-offset)**2)
    grid=np.linspace(0,1,max(401,100*n+1))
    parts=basis(grid,c,w)*amp
    curve=base+parts.sum(axis=1)
    status=''
    if not done:status='迭代未收敛'
    elif np.any(np.diff(c)<gap) or np.any(w<gap) or np.any(abs(amp)<1e-4*scale):
        status='峰分辨不足，请核查'
    elif c[0]<1e-6 or c[-1]>1-1e-6 or max(w)>1.999:
        status='参数触及边界'
    values=np.column_stack((origin+span*c,w*span,amp))
    label='  '.join(f'{i+1}: {v:.7g}' for i,v in enumerate(values[:,0]))
    return origin+span*grid,curve,f'峰中心 {label}   R² {r2:.4f}  {status}',base,r2,status,values,base+parts.T
