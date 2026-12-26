"""Models shared with MATLAB fit_atom_count. No SciPy dependency in the EXE."""
import math
from multi_peak import fit_peaks, FIELDS, MAX_PEAKS
import numpy as np

MODELS = ('gaussian','lorentzian','expdecay','exprise','expgrowth','dampedcos',
          'gausscos','raman','doublegaussian','doublepoisson','multigaussian','multilorentzian')
NAMES = ('高斯','洛伦兹','指数衰减','指数上升','指数增长','指数衰减余弦','高斯衰减余弦',
         '拉曼方波 · 两能级','双高斯 · 直方图','双泊松 · 直方图','多高斯 · 扫描','多洛伦兹 · 扫描')
NEED = (5,5,4,4,4,6,6,5,6,4,8,8)
EXTRA = ['Frequency','Phase','RabiFrequency','PulseTime','TimeOrigin',
         'Mu1','Sigma1','Weight1','Mu2','Sigma2','Weight2','ModelKey','FitStatus']+FIELDS

def params(model,r2,status='',**kw):
    return [kw.get(k,'') for k in ['Offset','Amplitude','Center','FWHM','Tau']]+[r2]+[
        kw.get(k,'') for k in EXTRA[:11]]+[MODELS[model],status or 'ok']+[kw.get(k,'') for k in FIELDS]

def minimize(loss,start,step,limit=240):
    """Bounded work per start, with explicit failure if no finite solution."""
    x=np.asarray(start,float)
    simplex=np.vstack([x,x+np.diag(step)])
    scores=np.array([loss(v) for v in simplex],float)
    for _ in range(limit):
        idx=scores.argsort()
        simplex,scores=simplex[idx],scores[idx]
        if not np.isfinite(scores[0]):
            break
        if np.max(np.abs(simplex[1:]-simplex[0]))<1.e-8:
            return scores[0],simplex[0]
        center=simplex[:-1].mean(axis=0)
        r=2*center-simplex[-1]
        val=loss(r)
        if val<scores[0]:
            z=2*r-center
            alt=loss(z)
            if alt<val:
                r,val=z,alt
        elif val>=scores[-2]:
            z=(center+(r if val<scores[-1] else simplex[-1]))/2
            alt=loss(z)
            if alt>=min(val,scores[-1]):
                simplex[1:]=(simplex[0]+simplex[1:])/2
                scores[1:]=[loss(v) for v in simplex[1:]]
                continue
            r,val=z,alt
        simplex[-1]=r
        scores[-1]=val
    return np.inf,None

def fit_curve(x,y,model,T=None,frequency=None,peaks=2,initial=None):
    if model in (10,11):
        grid,curve,label,base,r2,status,values,parts=fit_peaks(
            np.asarray(x,float),np.asarray(y,float),model==11,peaks,initial)
        fields=dict(zip(FIELDS,[peaks]+values.ravel().tolist()))
        return grid,curve,label,params(model,r2,status,Offset=base,**fields),*parts
    x,y=np.asarray(x,float),np.asarray(y,float)
    valid=np.isfinite(x)&np.isfinite(y)
    x,y=x[valid],y[valid]
    unique=np.unique(x)
    if len(unique)<NEED[model] or np.ptp(y)==0:
        raise ValueError('有效扫描值不足或数据为常数')
    lo,span=unique[0],np.ptp(unique)
    gap=np.median(np.diff(unique))/span
    u=(x-lo)/span
    exp=model in (2,3,4)
    osc=model in (5,6)
    centered=y-y.mean()
    if osc and lo<0:
        raise ValueError('振荡模型要求时间非负')
    if model==7 and (not T or T<=0 or not np.isfinite(T)):
        raise ValueError('请输入正的方波时间 T')
    if frequency and (not 0<frequency[0]<frequency[1] or not np.isfinite(frequency).all()):
        raise ValueError('频率范围需满足 0 < 下限 < 上限')
    if osc:
        low,high=np.array(frequency)*span if frequency else (.1,.5/gap)
        centers=np.linspace(low,high,min(2001,max(41,int(8*(high-low))+2)))
        widths=np.log([.1,.35,1,5])
        wmin,wmax=gap/5,100.
    elif exp:
        low,high=0.,1.
        centers=[0.]
        wmin,wmax=max(gap/5,.003 if model==4 else 1e-7),100.
        widths=np.linspace(np.log(wmin),np.log(wmax),45)
    else:
        low,high=0.,1.
        count=min(301,max(41,2*len(unique)+1))
        if model==7:
            wmin,wmax=np.array(frequency)*T if frequency else (.01,1.5)
            widths=np.log(np.linspace(wmin,wmax,min(61,max(17,int((wmax-wmin)*10)+2))))
            count=min(601,max(count,int(span*T*5)+1))
        else:
            wmin,wmax=min(np.diff(unique))/span/5,10.
            widths=np.linspace(np.log(gap),0,9)
        centers=np.unique(np.r_[np.linspace(0,1,count),u[np.argsort(abs(centered))[-8:]]])
    left,right=np.log([wmin,wmax])

    def shape(v,c,w):
        if model==0:
            return np.exp(-4*np.log(2)*((v-c)/w)**2)
        if model==1:
            return 1/(1+4*((v-c)/w)**2)
        if exp:
            if model==4: # Rescale growth to avoid overflow in the normal equations.
                return np.exp((v-1)/w)
            return np.exp(-v/w) if model==2 else -np.expm1(-v/w)
        if osc:
            t=v+lo/span
            envelope=np.exp(-(t/w)**(model-4))
            angle=2*np.pi*c*t
            return envelope*np.cos(angle),envelope*np.sin(angle)
        q=np.hypot((v-c)*span*T,w)
        return (w/q*np.sin(np.pi*q))**2

    def evaluate(z,full=False):
        c,lw=(0,z[0]) if exp else z
        if not low<=c<=high or not left<=lw<=right:
            return np.inf
        w=math.exp(lw)
        a=shape(u,c,w)
        if osc:
            a,b=a
            design=np.column_stack([np.ones_like(x),a,b])
            coef,_,rank,_=np.linalg.lstsq(design,y,rcond=1e-12)
            if rank<3:
                return np.inf
            base,amp,sine=coef
            residual=y-design@coef
        else:
            d=a-a.mean()
            norm=d@d
            if norm<1e-20:
                return np.inf
            amp=(d@centered)/norm
            base=y.mean()-amp*a.mean()
            residual=centered-amp*d
            sine=0.
        return (base,amp,sine,c,w) if full else residual@residual

    trials=[]
    # Bound grid-search costs. Refine and score on the complete observations.
    original=x,y,u,centered
    if len(x)>512:
        sample=np.argsort(x)[np.linspace(0,len(x)-1,512,dtype=int)]
        x,y,u=x[sample],y[sample],u[sample]
        centered=y-y.mean()
    for lw in widths:
        for c in centers:
            z=[lw] if exp else [c,lw]
            trials.append((evaluate(z),z))
    x,y,u,centered=original
    starts=[]
    best=np.inf
    dc=min(.15,(high-low)/20) if osc else .02
    for error,z in sorted(trials,key=lambda r:r[0]):
        if len(starts)>=6 or not np.isfinite(error):
            break
        if any(abs(z[-1]-p[-1])<.3 and (exp or abs(z[0]-p[0])<dc) for p in starts):
            continue
        starts.append(z)
        step=[min(.08,(right-left)/5)*(1 if z[-1]<(left+right)/2 else -1)]
        if not exp:
            step.insert(0,dc*(1 if z[0]<(low+high)/2 else -1))
        cost,result=minimize(evaluate,z,step)
        if cost<best:
            best,opt=cost,result
    rough=not np.isfinite(best)
    if rough:
        for z in starts:
            cost=evaluate(z)
            if cost<best:
                best,opt=cost,z
    if not np.isfinite(best):
        raise ValueError('未收敛，请核对扫描范围或采样间隔')
    base,amp,sine,c,w=evaluate(opt,True)
    grid=np.linspace(0,1,401)
    a=shape(grid,c,w)
    center=lo+c*span
    if osc:
        curve=base+amp*a[0]+sine*a[1]
        phase=math.atan2(-sine,amp)
        amp=math.hypot(amp,sine)
        fields=dict(Frequency=c/span,Tau=w*span,Phase=phase)
        text=f'f {c/span:.6g}   τ {w*span:.5g}   φ {phase:.4f} rad'
    else:
        curve=base+amp*a
        if exp:
            if model==4:
                amp*=np.exp(-1/w)
            fields=dict(Tau=w*span,TimeOrigin=lo)
            text=f'τ {w*span:.6g}   起点 {lo:.6g}'
        elif model==7:
            fields=dict(Center=center,RabiFrequency=w/T,PulseTime=T)
            text=f'中心 {center:.8g}   fR {w/T:.6g}   T {T:g}'
        else:
            fields=dict(Center=center,FWHM=w*span)
            text=f'中心 {center:.8g}   FWHM {w*span:.6g}'
    r2=1-best/(centered@centered)
    edge=min(opt[-1]-left,right-opt[-1])<1e-5 or (not exp and min(c-low,high-c)<1e-6)
    flag='粗略估计，迭代未收敛' if rough else '参数触及边界，请核查' if edge else ''
    return lo+grid*span,curve,f'{text}   R² {r2:.4f}  {flag}',params(model,r2,flag,Offset=base,Amplitude=amp,**fields)

def fit_histogram(edges,y,model):
    """Two-component multinomial likelihood conditional on displayed bins."""
    poisson=model==9
    y=np.asarray(y,float)
    total=y.sum()
    if total<=0 or np.count_nonzero(y)<3 or len(y)<NEED[model]:
        raise ValueError('有效直方图箱不足')
    x=(edges[:-1]+edges[1:])/2
    cuts=np.ceil(edges).clip(0) if poisson else edges
    lo,span=cuts[0],np.ptp(cuts)
    sdmin=np.min(np.diff(cuts))/4
    if poisson and (lo<0 or sdmin<=0):
        raise ValueError('请核对非负整数 count 分箱')
    if poisson and span<=4096:
        k=np.arange(lo,cuts[-1])
        logfact=np.array([math.lgamma(v+1) for v in k])
    def mass(mu,sd):
        if not poisson:
            cdf=np.fromiter((math.erfc(v) for v in (mu-cuts)/(math.sqrt(2)*sd)),float)
            return np.maximum(0,np.diff(cdf)*.5)
        if mu==0:
            return (cuts[:-1]==0).astype(float)
        if span<=4096:
            pmf=np.exp(k*math.log(mu)-mu-logfact)
            return np.add.reduceat(pmf,(cuts[:-1]-lo).astype(int))
        # Sum discrete mass within a conservative tail cutoff for large ROI counts.
        radius=int(12*sd+100)
        if radius>1000000:
            raise ValueError('计数范围太大，请选双高斯')
        start=max(int(lo),int(mu)-radius)
        stop=min(int(cuts[-1]),int(mu)+radius+1)
        vals=np.arange(start,stop,dtype=float)
        lp=start*math.log(mu)-mu-math.lgamma(start+1)
        pmf=np.exp(lp+np.r_[0.,np.cumsum(np.log(mu/vals[1:]))])
        return np.diff(np.r_[0.,np.cumsum(pmf)][np.clip(cuts-start,0,len(pmf)).astype(int)])

    def loss(z,full=False):
        if not 0<=z[0]<z[1]<=1 or abs(z[2])>16:
            return np.inf
        mu=lo+span*z[:2]
        weight=1/(1+math.exp(-z[2]))
        if not poisson and (min(z[3:])<math.log(sdmin/span) or max(z[3:])>0):
            return np.inf
        sd=np.sqrt(mu) if poisson else span*np.exp(z[3:])
        a=weight*mass(mu[0],sd[0])
        b=(1-weight)*mass(mu[1],sd[1])
        norm=(a+b).sum()
        if norm<=0:
            return np.inf
        if full:
            return mu,sd,weight,a*total/norm,b*total/norm
        return -(y@np.log(np.maximum((a+b)/norm,1e-300)))
    prob=y/total
    cw=np.cumsum(prob)
    sep=(np.cumsum(prob*x)-cw*(x@prob))**2/np.maximum(cw*(1-cw),1e-15)
    sep[(cw<=0)|(cw>=1-1e-12)]=0
    best=np.inf
    for j in np.unique(np.r_[sep.argmax(),np.searchsorted(cw,[.2,.5,.8])]):
        alpha=cw[j]
        if not 0<alpha<1-1e-12:
            continue
        z=[]; widths=[]
        for idx in (slice(None,j+1),slice(j+1,None)):
            mean=np.average(x[idx],weights=y[idx])
            z.append((mean-lo)/span)
            widths.append(math.log(max(2*sdmin,np.sqrt(np.average((x[idx]-mean)**2,weights=y[idx])))/span))
        z.append(math.log(alpha/(1-alpha)))
        if not poisson:
            z+=widths
        cost,result=minimize(loss,z,[.05*v if v else .00025 for v in z],limit=1400)
        if cost<best:
            best,opt=cost,result
    if not np.isfinite(best):
        raise ValueError('双峰未收敛')
    mu,sd,weight,a,b=loss(opt,True)
    variance=np.sum((y-y.mean())**2)
    r2=1-np.sum((y-a-b)**2)/variance if variance else float('nan')
    status='参数触及边界' if min(weight,1-weight)<1e-4 or min(opt[0],1-opt[1],opt[1]-opt[0])<1e-5 or (not poisson and min(sd)<1.001*sdmin) else ''
    label=f'μ₁ {mu[0]:.5g}  σ₁ {sd[0]:.4g}  占比 {weight:.1%}    μ₂ {mu[1]:.5g}  σ₂ {sd[1]:.4g}  占比 {1-weight:.1%}   R² {r2:.4f}  {status}'
    return x,a+b,label,params(model,r2,status,Mu1=mu[0],Mu2=mu[1],Sigma1=sd[0],Sigma2=sd[1],Weight1=weight,Weight2=1-weight),a,b

