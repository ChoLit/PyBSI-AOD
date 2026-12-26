"""Site-by-site scan fits and local least-squares standard errors."""
import csv
import numpy as np
from PyQt6 import QtWidgets as Q, QtCore as C, QtGui as G
import pyqtgraph as pg
from realtime_fit import fit_curve, MODELS, EXTRA, NAMES

KEYS=['Offset','Amplitude','Center','FWHM','Tau','R2']+EXTRA
TITLES={'Center':'中心','FWHM':'半高全宽','Tau':'时间常数 τ','Frequency':'频率','Phase':'相位','RabiFrequency':'Rabi 频率','Offset':'背景','Amplitude':'振幅','R2':'R²'}

def derivatives(x,m,p):
    # Columns for free parameters only. Fixed pulse time and time origin are excluded.
    jac={'Offset':np.ones_like(x)}
    if m in (0,1,10,11):
        for i in range(int(p.get('PeakCount') or 1)):
            key=f'Peak{i+1}' if m>=10 else ''
            a,c,w=[p[key+k] for k in ('Amplitude','Center','FWHM')]
            d=(x-c)/w
            if m in (0,10):
                b=np.exp(-4*np.log(2)*d*d)
                dc=a*8*np.log(2)*d*b/w
            else:
                b=1/(1+4*d*d)
                dc=a*8*d*b*b/w
            jac.update({key+'Center':dc,key+'FWHM':d*dc,key+'Amplitude':b})
    elif m in (2,3,4):
        t=(x-p['TimeOrigin'])/p['Tau']
        e=np.exp(t if m==4 else -t)
        jac['Tau']=p['Amplitude']*e*t/p['Tau']*(1 if m==2 else -1)
        jac['Amplitude']=1-e if m==3 else e
    elif m in (5,6):
        z=(x/p['Tau'])**(m-4)
        angle=2*np.pi*x*p['Frequency']+p['Phase']
        b=np.exp(-z)*np.cos(angle)
        phase=-p['Amplitude']*np.exp(-z)*np.sin(angle)
        jac.update(Frequency=2*np.pi*x*phase,Phase=phase,Tau=p['Amplitude']*b*z*(m-4)/p['Tau'],Amplitude=b)
    elif m==7:
        r=p['RabiFrequency']
        d=x-p['Center']
        q=np.hypot(d,r)
        k=np.pi*p['PulseTime']
        b=(r/q*np.sin(k*q))**2
        slope=(r/q)**2*k*np.sin(2*k*q)-2*b/q
        jac.update(Center=-p['Amplitude']*slope*d/q,RabiFrequency=p['Amplitude']*(slope*r/q+2*b/r),Amplitude=b)
    return jac

def site_fit(x,y,m,options):
    use=np.isfinite(x)&np.isfinite(y)
    x,y=x[use],y[use]
    p=dict(zip(KEYS,fit_curve(x,y,m,*options)[3]))
    p={k:v for k,v in p.items() if v!=''}
    if p['FitStatus']!='ok':return p
    try:
        with np.errstate(all='raise',under='ignore'):
            jac=derivatives(x,m,p)
            J=np.column_stack(list(jac.values()))
            scale=np.linalg.norm(J,axis=0)
            dof=len(x)-len(jac)
            if dof<=0 or min(scale)<=0:raise ValueError()
            _,s,V=np.linalg.svd(J/scale,full_matrices=False)
            if s[-1]<s[0]*1e-9:raise ValueError()
            variance=max(0.,1-p['R2'])*np.sum((y-y.mean())**2)/dof
            errors=np.sqrt(variance*np.sum((V.T/s)**2,axis=1))/scale
            p.update({key+'SE':v for key,v in zip(jac,errors)})
    except (ValueError,FloatingPointError,np.linalg.LinAlgError):
        p['FitStatus']='参数相关或采样不足，无法估计误差'
    return p

class FitMap(Q.QDialog):
    def __init__(self,monitor,x,y,mean,points,model,options):
        super().__init__(monitor)
        self.setAttribute(C.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle('逐点拟合 · '+NAMES[model])
        self.resize(910,525)
        self.x,self.y,self.points=x,np.column_stack((y,mean)),points
        self.pool=monitor.pool
        self.m,self.options=model,options
        self.results=[]
        self.job=None
        self.context=dict(Metric=monitor.metric.currentText(),F1=monitor.first.value(),F2=monitor.second.value(),Groups=len(x))
        layout=Q.QVBoxLayout(self)
        bar=Q.QHBoxLayout()
        layout.addLayout(bar)
        self.key=Q.QComboBox()
        self.status=Q.QLabel()
        self.save=Q.QPushButton('导出逐点 CSV')
        self.save.clicked.connect(self.export)
        self.save.setEnabled(False)
        bar.addWidget(self.key)
        bar.addWidget(self.status,1)
        bar.addWidget(self.save)
        body=Q.QHBoxLayout()
        layout.addLayout(body)
        self.plot=pg.PlotWidget(background='w')
        self.plot.setAspectLocked()
        self.plot.invertY(True)
        self.plot.setLabel('bottom','ROI X · px')
        self.plot.setLabel('left','ROI Y · px')
        self.table=Q.QTableWidget(0,4)
        self.table.verticalHeader().hide()
        self.table.setHorizontalHeaderLabels(['ID','参数值','标准误','状态'])
        self.table.setEditTriggers(Q.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setColumnWidth(0,52)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumWidth(390)
        body.addWidget(self.plot,1)
        body.addWidget(self.table,1)
        self.legend=Q.QLabel()
        layout.addWidget(self.legend)
        self.key.currentIndexChanged.connect(self.redraw)
        self.timer=C.QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.timer.start(60)
        self.advance()

    def advance(self):
        if self.job:
            if not self.job.done():return
            try:result=self.job.result()
            except Exception as exc:result={'FitStatus':str(exc),'ModelKey':MODELS[self.m]}
            self.results.append(result)
            self.job=None
        i=len(self.results)
        self.status.setText(f"{self.context['Metric']} · {len(self.x)} 组快照 · 已拟合 {i}/{self.y.shape[1]}（含平均）")
        if i<self.y.shape[1]:
            self.job=self.pool.submit(site_fit,self.x,self.y[:,i],self.m,self.options)
            return
        self.timer.stop()
        keys=set().union(*(r.keys() for r in self.results))
        self.fields=[k for k in KEYS if k in keys]+[k+'SE' for k in KEYS if k+'SE' in keys]
        with C.QSignalBlocker(self.key):
            for key in ['Center','Frequency','RabiFrequency','Tau']+self.fields:
                if key in keys and self.key.findData(key)<0 and key not in ('FitStatus','ModelKey','PulseTime','TimeOrigin','PeakCount'):
                    self.key.addItem(TITLES.get(key,key),key)
        self.save.setEnabled(True)
        if self.m>=10:self.key.setCurrentIndex(self.key.findData('Peak1Center'))
        self.redraw()

    def redraw(self):
        self.plot.clear()
        key=self.key.currentData() or 'R2'
        vals=[r.get(key) for r in self.results[:-1] if r.get(key) is not None and r['FitStatus']=='ok']
        lo,hi=(min(vals),max(vals)) if vals else (0,0)
        self.table.setRowCount(len(self.results))
        for i,r in enumerate(self.results):
            v=r.get(key)
            se=r.get(key+'SE')
            for col,text in enumerate((str(i) if i<len(self.points) else '平均','—' if v is None else f'{v:.8g}','—' if se is None else f'{se:.5g}',r['FitStatus'])):
                item=Q.QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(i,col,item)
            if i==len(self.points):continue
            x,y=self.points[i]
            if v is None or r['FitStatus']!='ok':color='#999999'
            else:
                z=(v-lo)/(hi-lo) if hi>lo else .5
                color=G.QColor.fromHsvF((1-z)*.62,.9,.76)
            self.plot.plot([x],[y],symbol='o',symbolSize=25,symbolPen=None,symbolBrush=color,pen=None)
            label=pg.TextItem(str(i),color='w',anchor=(.5,.5))
            self.plot.addItem(label)
            label.setPos(x,y)
        self.plot.autoRange(padding=.14)
        self.legend.setText((f'蓝 {lo:.6g} → 红 {hi:.6g}' if vals else '无可靠结果')+'    灰色为异常点。标准误为局部最小二乘估计。坐标按 ROI 原始像素排列。')

    def write_csv(self,path):
        with open(path,'w',newline='',encoding='utf-8-sig') as f:
            out=csv.DictWriter(f,fieldnames=['ID','X','Y',*self.context,*self.fields])
            out.writeheader()
            for i,r in enumerate(self.results):
                x,y=self.points[i] if i<len(self.points) else ('','')
                out.writerow(dict(ID=i if i<len(self.points) else 'Mean',X=x,Y=y,**self.context,**r))

    def export(self):
        path,_=Q.QFileDialog.getSaveFileName(self,'导出逐点拟合','site_fits.csv','CSV (*.csv)')
        if path:
            try:self.write_csv(path)
            except OSError as exc:Q.QMessageBox.warning(self,'导出失败',str(exc))

    def done(self,code):
        self.timer.stop()
        if self.job:self.job.cancel()
        super().done(code)
