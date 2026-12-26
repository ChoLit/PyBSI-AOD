"""Read-only checks of VarList groups, matched by plan and original row."""
import csv, json, math, re
from pathlib import Path
from PIL import Image
import numpy as np
from calibration import windows
from experiment import recorded_cycle, calibration_matches, Integrator
from contextlib import ExitStack
from PyQt6 import QtCore as C, QtWidgets as Q
from scpi_panel import VisaJob

def check(folder,m,j,p):
    f=p['frames']
    g=json.loads((folder/'group.json').read_text('utf8'))
    source=m['source_rows'][j]
    if (g.get('source_row',source)!=source or g['var_value']!=p['table'][source][0]
            or g.get('first_only',p['first_only'])!=p['first_only']):
        raise ValueError('原始行号、变量值或分析帧设置不匹配')
    if (g['run']!=m['run_id'] or g['var_index']!=j or g['var_value']!=m['variables'][j]
        or any(g[k]!=m[k] for k in ('outputs','width','cycle','analysis'))):
        raise ValueError('组信息不匹配')
    if g['roi']!=p['points'] or g['threshold']!=p['thresholds']:
        raise ValueError('ROI 或阈值不同')
    raw,counts,bits=p['outputs']
    expected=g.get('image_shape')
    geometry=p.get('geometry')
    if geometry:
        shape=[geometry[5],geometry[4]]
        if expected and expected!=shape:raise ValueError('图像与相机区域尺寸不符')
        expected=shape
    dtype=g.get('image_dtype')
    count_max=None
    if counts and dtype and np.dtype(dtype).kind=='u':
        count_max=int(np.iinfo(dtype).max)*p['width']**2
    if raw and sum(1 for _ in folder.glob('frame*.tif'))!=f:
        raise ValueError('图像数不符')
    for name in ['frames','performance']+['roi_counts']*counts+['occupancy']*bits:
        analysis=name in ('roi_counts','occupancy')
        stride=p['cycle'] if analysis and p['first_only'] else 1
        with ExitStack() as files:
            def table(key):
                return files.enter_context((folder/(key+'.csv')).open(encoding='utf-8-sig',newline=''))
            stream=table(name)
            reference=None
            integrator=None
            if name=='frames' and raw and (counts or bits):
                reference=csv.DictReader(table('roi_counts' if counts else 'occupancy'))
            rows=csv.DictReader(stream)
            prev=0
            for i in range(1,f+1,stride):
                if C.QThread.currentThread().isInterruptionRequested():raise InterruptedError()
                row=next(rows,None)
                if not row or int(row['local_index'])!=i or int(row['global_index'])!=j*f+i or int(row['var_index'])!=j or float(row['var_value'])!=g['var_value']:
                    raise ValueError(f'{name} 第 {i} 帧缺失或错位')
                if name=='performance' and row['frame_status'] not in ('ok','unknown'):
                    raise ValueError('帧序异常')
                if name=='frames':
                    cam=int(row['camera_frame'])
                    if prev and cam and cam!=prev+1:raise ValueError('相机帧号不连续')
                    prev=cam
                    if raw:
                        if row['filename']!=f'frame{i}.tif':raise ValueError('图像名不符')
                        with Image.open(folder/row['filename']) as im:
                            if im.format!='TIFF' or im.n_frames!=1 or len(im.getbands())!=1:
                                raise ValueError(f'第 {i} 帧不是单帧灰度 TIFF')
                            shape=[im.height,im.width]
                            if expected is None:expected=shape
                            if shape!=expected:raise ValueError(f'第 {i} 帧图像尺寸不符')
                            if i==1 and g['analysis']:windows(p['points'],p['width'],shape)
                            pixels=np.asarray(im)
                            if reference is not None and (not p['first_only'] or (i-1)%p['cycle']==0):
                                if integrator is None:integrator=Integrator(p['points'],p['width'],pixels.shape)
                                saved=next(reference,None)
                                if not saved or int(saved['local_index'])!=i:raise ValueError(f'第 {i} 帧缺少对应分析行')
                                for k,total in enumerate(integrator.sums(pixels)):
                                    expected_value=float(format(total,'.15g')) if counts else int(total>p['thresholds'][k])
                                    if float(saved[f'ID{k}'])!=expected_value:
                                        raise ValueError(f'第 {i} 帧 ID{k} 原图与分析记录不符')
                            actual=str(pixels.dtype)
                            if dtype is None:dtype=actual
                            if actual!=dtype:raise ValueError(f'第 {i} 帧图像位深或类型不符')
                if analysis:
                    for k in range(len(p['points'])):
                        v=row[f'ID{k}']
                        if name=='roi_counts' and count_max is not None and not (0<=float(v)<=count_max and float(v).is_integer()):
                            raise ValueError(f'第 {i} 帧 ID{k} 积分超出图像范围')
                        if not math.isfinite(float(v)) or (name=='occupancy' and v not in ('0','1')):
                            raise ValueError(f'{name} 数据无效')
            if next(rows,None) is not None:raise ValueError(f'{name} 行数过多')
    if counts and bits:
        with (folder/'roi_counts.csv').open(encoding='utf-8-sig',newline='') as a, (folder/'occupancy.csv').open(encoding='utf-8-sig',newline='') as b:
            for sums,states in zip(csv.DictReader(a),csv.DictReader(b)):
                if C.QThread.currentThread().isInterruptionRequested():raise InterruptedError()
                for k,threshold in enumerate(p['thresholds']):
                    key=f'ID{k}'
                    if (float(sums[key])>threshold)!=(states[key]=='1'):
                        raise ValueError(f"第 {sums['local_index']} 帧 {key} 占据与计数、阈值不符")
    return '完整' if f%p['cycle']==0 else '帧齐，末周期不完整'

def inspect(root,plan):
    result=[('未找到匹配组','')]*len(plan['table'])
    for rec in [root]+sorted((root/'runs').glob('[0-9]*'),key=lambda d:int(d.name) if d.name.isdigit() else 0):
        try:
            m=json.loads((rec/'experiment.json').read_text('utf8'))
            if m.get('scan_plan')!=plan or recorded_cycle(m)!=plan['cycle']:continue
            if 'replaces' in m and m.get('status')!='complete' and m.get('images_relative'):
                continue
            rel=m.get('images_relative','')
            sibling=re.fullmatch(r'\.\./([0-9]+)/images',rel)
            if sibling:
                images=root/'runs'/sibling[1]/'images'
            elif rel in ('','../../images'):
                images=(root if rel else rec)/'images'
            else:
                continue
            calibrated=all(calibration_matches(d,plan['points'],plan['thresholds'],plan['width'])
                           for d in {images.parent,rec})
            rows=m['source_rows']
            aligned=(len(rows)==len(m['image_groups'])==len(m['variables']) and
                     all(type(i) is int and 0<=i<len(result) for i in rows) and
                     rows==sorted(set(rows)))
            for j,(i,name) in enumerate(zip(rows,m['image_groups'])):
                if C.QThread.currentThread().isInterruptionRequested():return result
                if type(i) is not int or not 0<=i<len(result) or not isinstance(name,str) or Path(name).name!=name or name in ('.','..',''):continue
                folder=images/name
                if not folder.exists() and m.get('status')!='complete':continue
                try:
                    if not aligned:raise ValueError('原始行号重复、乱序或组数不匹配')
                    if not calibrated:raise ValueError('ROI.csv 或 Threshold.csv 缺失、损坏或与计划不符')
                    state=check(folder,m,j,plan)
                except Exception as e:state='异常 · '+str(e)
                result[i]=(state,str(folder.relative_to(root)))
        except (OSError,ValueError,KeyError,TypeError,AttributeError):continue
    return result

class Review(Q.QDialog):
    def __init__(self,parent,root,plan):
        super().__init__(parent)
        self.setWindowTitle('VarList · 完整性检查与续测')
        self.resize(780,460)
        self.plan=plan
        layout=Q.QVBoxLayout(self)
        self.info=Q.QLabel('正在检查帧序、图像及逐点表…')
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.table=Q.QTableWidget(0,5)
        self.table.verticalHeader().hide()
        self.table.setHorizontalHeaderLabels(['采集','原行','变量','检查结果','目录'])
        self.table.setEditTriggers(Q.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)
        layout.addWidget(Q.QLabel('仅按原顺序追加勾选组，保留旧数据。请同步调整外部时序的变量顺序和触发帧数。'))
        bar=Q.QHBoxLayout()
        layout.addLayout(bar)
        for label,mode in [('仅缺失和异常',None),('全选',True),('清空',False)]:
            button=Q.QPushButton(label)
            button.clicked.connect(lambda _,m=mode:self.choose(m))
            bar.addWidget(button)
        bar.addStretch()
        self.start=Q.QPushButton('开始所选采集')
        self.start.setEnabled(False)
        self.start.clicked.connect(self.accept)
        bar.addWidget(self.start)
        cancel=Q.QPushButton('取消')
        cancel.clicked.connect(self.reject)
        cancel.setDefault(True)
        bar.addWidget(cancel)
        self.table.itemChanged.connect(self.update_total)
        self.cancelled=False
        self.job=VisaJob(self,lambda:inspect(root,plan))
        self.job.finished.connect(self.ready)
        self.job.start()

    def reject(self):
        if self.job:
            self.cancelled=True
            self.job.requestInterruption()
            self.info.setText('正在取消…')
        else:super().reject()

    def ready(self):
        job,self.job=self.job,None
        if self.cancelled:return self.reject()
        if job.error:return self.info.setText(job.error)
        self.results=job.value
        with C.QSignalBlocker(self.table):
            self.table.setRowCount(len(self.results))
            for i,(state,path) in enumerate(self.results):
                for col,text in enumerate(('',str(i+1),str(self.plan['table'][i][0]),state,path)):
                    item=Q.QTableWidgetItem(text)
                    item.setToolTip(text)
                    self.table.setItem(i,col,item)
        self.choose(None)
        for col,w in enumerate((52,60,100,230)):self.table.setColumnWidth(col,w)

    def choose(self,mode):
        if not hasattr(self,'results'):return
        with C.QSignalBlocker(self.table):
            for i,(state,_) in enumerate(self.results):
                take=mode if mode is not None else state.startswith(('未找到','异常'))
                self.table.item(i,0).setCheckState(C.Qt.CheckState.Checked if take else C.Qt.CheckState.Unchecked)
        self.update_total()

    def update_total(self):
        self.rows=[i for i in range(self.table.rowCount()) if self.table.item(i,0).checkState()==C.Qt.CheckState.Checked]
        self.start.setEnabled(bool(self.rows))
        self.info.setText(f"已选 {len(self.rows)} / {len(self.results)} 组，共 {len(self.rows)*self.plan['frames']} 帧。仅自动匹配新版同一计划，旧版或不同设置请手动核对。")
