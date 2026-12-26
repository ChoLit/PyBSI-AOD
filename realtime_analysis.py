"""Current acquisition only. The camera worker never calls Qt here."""
import csv, os, time
from collections import deque
from realtime_fit import fit_curve, fit_histogram, MODELS, NAMES, NEED, EXTRA, MAX_PEAKS
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import numpy as np
import pyqtgraph as pg
from PyQt6 import QtWidgets as Q, QtCore as C


class Group:
    """Accumulate every frame index, independently of what the GUI displays."""
    def __init__(self, cycle, n):
        self.n = n
        self.frames = []
        self.short = cycle <= 32
        if self.short:
            self.bits = np.empty((cycle,n), dtype=bool)

    def add(self, i, states, sums):
        if i == len(self.frames):
            joint = np.zeros((i,self.n), dtype=np.int64) if self.short else bytearray()
            self.frames.append([np.zeros(self.n), np.zeros(self.n), 0, None, joint])
        frame = self.frames[i]
        frame[0] += states
        frame[1] += sums
        frame[2] += 1
        frame[3] = states.copy()
        if self.short:
            self.bits[i] = states
            if i:
                frame[4] += self.bits[:i] & states
        else:
            # Avoid quadratic allocation for very long cycles.
            frame[4].extend(np.packbits(states).tobytes())

    def read(self, a, b):
        row = np.zeros((9,self.n))
        for k,i in enumerate((a,b)):
            if i < len(self.frames):
                record = self.frames[i]
                row[1+k],row[3+k],row[7+k] = record[:3]
        if max(a,b) >= len(self.frames) or a == b:
            return row, None
        first, second = self.frames[a], self.frames[b]
        pairs = min(first[2],second[2])
        row[5] = pairs
        row[6] = first[0]
        if first[2] > pairs:  # Last shot has A but not B yet.
            row[6] -= first[3]
        if self.short:
            row[0] = self.frames[max(a,b)][4][min(a,b)]
            return row, None
        length = pairs*((self.n+7)//8)
        return row, (first[4][:length], second[4][:length])


class Totals:
    def __init__(self, n, cycle, pair, values):
        self.n, self.cycle, self.pair = n, cycle, pair
        self.values = values
        self.lock = Lock()
        self.rows = []
        self.version = 0
        # Immutable completed chunks let the UI bin counts outside the capture lock.
        self.block_size=max(1,min(512,262144//(8*n+8)))
        self.blocks=deque(maxlen=max(2,min(131072//self.block_size,32*1024**2//((8*n+8)*self.block_size))))
        self.used=0
        self.empty_run = 0
        self.baseline = self.latest_count = 0.

    def accept(self, packet, states, sums):
        offset = (packet.local_index-1) % self.cycle
        group = packet.var_index if self.values else 0
        with self.lock:
            if group == len(self.rows):
                self.rows.append(Group(self.cycle,self.n))
            self.rows[group].add(offset,states,sums)
            if offset == 0:
                self.empty_run = 0 if states.any() else self.empty_run+1
                self.latest_count = float(sums.mean())
                if self.rows[group].frames[0][2] == 1:
                    self.baseline = self.latest_count
                elif self.rows[group].frames[0][2] <= 10:
                    self.baseline += (self.latest_count-self.baseline)/self.rows[group].frames[0][2]
            if not self.used:
                self.blocks.append((np.empty(self.block_size,np.int64),np.empty((self.block_size,self.n))))
            phase,obs=self.blocks[-1]
            phase[self.used]=offset
            obs[self.used]=sums
            self.used=(self.used+1)%self.block_size
            self.version += 1

    def observations(self,frame,site):
        with self.lock:
            chunks=list(self.blocks)
            if not chunks:
                return None,False
            length=self.used or self.block_size
            chunks[-1]=tuple(a[:length].copy() for a in chunks[-1])
            truncated=self.version>(len(chunks)-1)*self.block_size+length
        column=slice(None) if site<0 else site
        return np.concatenate([a[f==frame,column].ravel() for f,a in chunks]),truncated

    def snapshot(self):
        a,b = (i-1 for i in self.pair)
        with self.lock:
            if not self.rows:
                return None
            # Only the latest group is mutable.
            groups = self.rows[:-1]
            last = self.rows[-1].read(a,b)
        rows = []
        for row, packed in [g.read(a,b) for g in groups] + [last]:
            if packed is not None:
                bits = np.frombuffer(packed[0],np.uint8) & np.frombuffer(packed[1],np.uint8)
                row[0] = np.unpackbits(bits.reshape(-1,(self.n+7)//8),axis=1)[:,:self.n].sum(axis=0)
            rows.append(row)
        return np.asarray(rows)

    def data(self, metric):
        r = self.snapshot()
        if r is None:
            return None
        count_index = (5,7,8,7,8)[metric]
        usable = np.flatnonzero(r[:,count_index,0])
        if not len(usable):
            return None
        r = r[:usable[-1]+1]
        divisor = r[:,6 if metric == 0 else count_index]
        with np.errstate(invalid='ignore'):
            y = r[:,metric]/divisor * (100 if metric < 3 else 1)
            mean = np.nansum(y,axis=1)/np.isfinite(y).sum(axis=1)
        self.sample_n = divisor[-1]
        return y, mean, r[:,count_index,0]


class Monitor(Q.QDockWidget):
    def __init__(self, parent):
        super().__init__('实时分析  ·  当前实验', parent)
        self.setObjectName('CurrentAnalysis')
        parent.addDockWidget(C.Qt.DockWidgetArea.RightDockWidgetArea, self)
        self.setFloating(True)
        self.hide()
        body = Q.QWidget()
        self.setWidget(body)
        layout = Q.QVBoxLayout(body)
        bar = Q.QHBoxLayout()
        layout.addLayout(bar)
        self.metric = Q.QComboBox()
        self.metric.addItems(['条件存活率','前帧占据率','后帧占据率','前帧平均 count','后帧平均 count'])
        self.first, self.second = Q.QSpinBox(), Q.QSpinBox()
        for box, default in zip((self.first,self.second),(1,2)):
            box.setRange(1, 999999)
            box.setValue(default)
            box.setPrefix('F')
        for item in (Q.QLabel('分析帧'),self.first,Q.QLabel('→'),self.second,self.metric):
            bar.addWidget(item)
        self.status = Q.QLabel('请设置原子位置并开启原子分析。采集开始后自动更新。')
        layout.addWidget(self.status)
        self.points, self.scan = pg.PlotWidget(), pg.PlotWidget()
        for plot in (self.points,self.scan):
            plot.setBackground('w')
            plot.showGrid(x=True,y=True,alpha=.16)
            for side in ('left','bottom'):
                plot.getAxis(side).setTextPen('#29435b')
            layout.addWidget(plot,1)
        self.points.setLabel('bottom','当前组 · 点位 ID')
        self.scan.setLabel('bottom','VarList')
        self.sites = self.points.plot(pen=None,symbol='o',symbolSize=7,symbolBrush='#0078d4')
        self.avg = self.points.plot(pen=pg.mkPen('#db6900',width=2))
        self.cloud = self.scan.plot(pen=None,symbol='o',symbolSize=4,symbolBrush='#98bdd8',symbolPen=None)
        self.trace = self.scan.plot(pen=pg.mkPen('#0078d4',width=2),symbol='o',symbolSize=6,symbolBrush='#0078d4',connect='finite')
        self.curve = self.scan.plot(pen=pg.mkPen('#db6900',width=2))
        row = Q.QHBoxLayout()
        layout.addLayout(row)
        self.site, self.model = Q.QComboBox(), Q.QComboBox()
        self.model.addItems(NAMES)
        for i,key in enumerate(MODELS):
            self.model.setItemData(i,key,C.Qt.ItemDataRole.ToolTipRole)
        self.components=[self.scan.plot(pen=pg.mkPen(c,width=1.5,style=C.Qt.PenStyle.DashLine))
                         for c in ('#168670','#8356ac')]
        self.fit = Q.QPushButton('拟合当前数据')
        self.fit.setEnabled(False)
        self.saved_fit = None
        self.export = Q.QPushButton('导出 CSV')
        self.export.clicked.connect(self.choose_csv)
        for w in (self.site,self.model,self.fit,self.export):
            row.addWidget(w)
        self.inputs=Q.QWidget()
        options=Q.QHBoxLayout(self.inputs)
        options.setContentsMargins(0,0,0,0)
        self.pulse,self.low,self.high=Q.QLineEdit(),Q.QLineEdit(),Q.QLineEdit()
        self.bins=Q.QSpinBox()
        self.bins.setRange(0,512)
        self.bins.setSpecialValueText('自动')
        self.bins.setKeyboardTracking(False)
        self.t_label=Q.QLabel('脉冲 T')
        self.freq_label=Q.QLabel('普通频率')
        self.bin_label=Q.QLabel('直方图箱数')
        for field,hint in zip((self.pulse,self.low,self.high),('必填','下限·自动','上限·自动')):
            field.setMaximumWidth(110)
            field.setPlaceholderText(hint)
            field.textChanged.connect(self.reset_plot)
        for widget in (self.t_label,self.pulse,self.freq_label,self.low,self.high,self.bin_label,self.bins):
            options.addWidget(widget)
        self.peaks=Q.QSpinBox()
        self.peaks.setRange(2,MAX_PEAKS)
        self.peaks.setPrefix('峰数 ')
        self.centers=Q.QLineEdit()
        self.centers.setMinimumWidth(220)
        self.centers.setPlaceholderText('中心初值，逗号分隔，留空自动')
        self.centers.setToolTip('使用 VarList 单位，例如 -1.2, 0, 1.2。拟合时中心可自由移动。')
        self.peaks.valueChanged.connect(self.reset_plot)
        self.centers.textChanged.connect(self.reset_plot)
        options.addWidget(self.peaks)
        options.addWidget(self.centers)
        options.addStretch()
        self.bins.valueChanged.connect(self.reset_plot)
        self.inputs.setToolTip('时间与普通频率互为倒数单位，如 μs 和 MHz。范围留空自动选择，拉曼时限制 Rabi 频率。')
        layout.addWidget(self.inputs)
        self.inputs.hide()
        self.note = Q.QLabel('浅蓝为各点，蓝线为平均或选定点。')
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.resize(640,620)
        self.stats = None
        self.state = ''
        self.last = -1
        self.timer = C.QTimer(self)
        self.timer.setInterval(400)
        self.timer.timeout.connect(self.update_plot)
        self.visibilityChanged.connect(self.visible_changed)
        for field in (self.metric,self.site,self.model):
            field.currentIndexChanged.connect(self.reset_plot)
        for box in (self.first,self.second):
            box.setKeyboardTracking(False)
            box.valueChanged.connect(self.change_pair)
        controls=Q.QHBoxLayout()
        layout.insertLayout(1,controls)
        self.refresh=Q.QSpinBox()
        self.refresh.setRange(100,10000)
        self.refresh.setSingleStep(100)
        self.refresh.setSuffix(' ms')
        self.refresh.setValue(400)
        self.refresh.valueChanged.connect(self.timer.setInterval)
        self.freeze=Q.QCheckBox('锁定纵轴')
        self.freeze.toggled.connect(self.lock_range)
        self.automatic=Q.QCheckBox('自动拟合')
        self.minimum=Q.QSpinBox()
        self.minimum.setRange(4,10000)
        self.minimum.setValue(8)
        self.minimum.setSuffix(' 个扫描值')
        for w in (Q.QLabel('刷新'),self.refresh,self.freeze,self.automatic,self.minimum):
            controls.addWidget(w)
        self.map_button=Q.QPushButton('逐点拟合与分布图')
        self.map_button.setToolTip('以当前扫描数据为快照，分别拟合各 ID 和平均值。')
        self.map_button.clicked.connect(self.open_map)
        controls.addWidget(self.map_button)
        self.info=Q.QLabel()
        layout.insertWidget(3,self.info)
        self.info.setStyleSheet('color:#005a9e')
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.job=None
        self.last_auto=None
        self.epoch=0
        self.next_auto=0.
        self.fit_timer=C.QTimer(self)
        self.fit_timer.setInterval(80)
        self.fit_timer.timeout.connect(self.collect_fit)
        self.fit.clicked.connect(self.fit_selected)
        self.automatic.toggled.connect(self.schedule)
        self.minimum.valueChanged.connect(self.schedule)
        self.epoch += 1
        self.histo=None
        self.previous_metric=None
        self.frequency_ranges={}
        self.frequency_kind=None
        self.prefs=None
        if os.environ.get('QT_QPA_PLATFORM')!='offscreen':
            self.prefs=C.QSettings('PyBSI','Monitor')
            if self.prefs.contains('geometry'):
                self.restoreGeometry(self.prefs.value('geometry'))
            for name,widget in self.remembered():
                v=self.prefs.value(name,widget.value(),type=int)
                widget.setValue(v)
            self.metric.setCurrentIndex(self.prefs.value('metric',0,type=int))
            self.model.setCurrentIndex(self.prefs.value('model',0,type=int))
            self.bins.setValue(self.prefs.value('bins',0,type=int))
            Q.QApplication.instance().aboutToQuit.connect(self.persist)
        self.reset_plot()

    def remembered(self):
        return [('refresh',self.refresh),('minimum',self.minimum),('peaks',self.peaks),('first',self.first),('second',self.second)]

    def persist(self):
        if self.prefs is not None:
            if self.isFloating():
                self.prefs.setValue('geometry',self.saveGeometry())
            for name,widget in self.remembered():
                self.prefs.setValue(name,widget.value())
            self.prefs.setValue('bins',self.bins.value())
            self.prefs.setValue('metric',self.metric.currentIndex())
            self.prefs.setValue('model',self.model.currentIndex())

    def lock_range(self,locked):
        for plot in (self.points,self.scan):
            plot.getViewBox().enableAutoRange(axis=pg.ViewBox.YAxis,enable=not locked)

    def schedule(self,*args):
        if not self.automatic.isChecked() or not self.fit.isEnabled() or not self.isVisible():
            return
        if self.job or self.last_auto==(self.epoch,self.last):
            return
        x,y=self.trace.getData()
        count=self.hist_n if self.hist_mode() else (0 if x is None else len(np.unique(x[np.isfinite(x)&np.isfinite(y)])))
        if count < self.minimum.value():
            return
        if time.monotonic()>=self.next_auto or self.state=='已完成':
            self.fit_selected()

    def change_pair(self):
        if self.stats is None:
            return
        self.stats.pair = self.first.value(),self.second.value()
        self.reset_plot()

    def visible_changed(self, visible):
        if visible:
            self.timer.start()
            self.update_plot()
        else:
            self.timer.stop()

    def open_map(self):
        from site_fits import FitMap
        data=self.stats.data(self.metric.currentIndex())
        if data is None:return
        y,mean,_=data
        x=np.asarray(self.stats.values[:len(y)],float)
        try:options=self.options()
        except ValueError as exc:
            self.note.setText(str(exc))
            return
        self.map_dialog=FitMap(self,x,y,mean,self.coordinates,self.model.currentIndex(),options)
        self.map_dialog.show()

    def begin(self, pipeline, values):
        self.coordinates=np.array(pipeline.rois,copy=True) if pipeline.rois is not None else None
        self.stats = None
        self.fit.setEnabled(False)
        self.site.blockSignals(True)
        self.site.clear()
        self.site.addItem('逐点平均')
        self.state = '采集中'
        for box in (self.first,self.second):
            box.setMaximum(pipeline.cycle if pipeline.rois is not None else 999999)
        if pipeline.rois is not None:
            n = len(pipeline.rois)
            pair = getattr(pipeline,'pair',(self.first.value(),self.second.value()))
            if pair[0] == pair[1]:
                pair = 1, min(2,pipeline.cycle)
            self.first.setValue(pair[0])
            self.second.setValue(pair[1])
            self.stats = Totals(n,pipeline.cycle,pair,values)
            pipeline.monitor = self.stats
            self.site.addItems([f'ID {i}' for i in range(n)])
            self.scan.setVisible(bool(values))
            if pipeline.cycle == 1 and self.metric.currentIndex()==0:
                self.metric.setCurrentIndex(1)
        self.site.blockSignals(False)
        self.reset_plot()

    def finish(self, complete):
        self.state = '已完成' if complete else '已停止或异常'
        for box in (self.first,self.second):
            box.setEnabled(True)
        self.fit.setEnabled(False)
        self.last = -1
        self.update_plot()

    def hist_mode(self):
        return self.model.currentIndex() in (8,9)

    def options(self):
        i=self.model.currentIndex()
        if i in (10,11):
            n=self.peaks.value()
            text=self.centers.text().strip()
            centers=None
            if text:
                try:
                    centers=[float(v) for v in text.replace('，',' ').replace(',',' ').split()]
                    if len(set(centers))!=n or len(centers)!=n or not np.isfinite(centers).all():
                        raise ValueError
                except ValueError:
                    raise ValueError(f'需 {n} 个不同中心')
                x,y=self.trace.getData()
                good=x[np.isfinite(x)&np.isfinite(y)]
                if min(centers)<good.min() or max(centers)>good.max():
                    raise ValueError('中心超出扫描范围')
            return None,None,n,centers
        pulse=None
        freq=None
        if i==7:
            try:
                pulse=float(self.pulse.text())
                if not np.isfinite(pulse) or pulse<=0:
                    raise ValueError
            except ValueError:
                raise ValueError('请填写正的脉冲时间 T')
        if i in (5,6,7) and (self.low.text().strip() or self.high.text().strip()):
            try:
                freq=float(self.low.text()),float(self.high.text())
                if not 0<freq[0]<freq[1] or not np.isfinite(freq).all():
                    raise ValueError
            except ValueError:
                raise ValueError('请填写正的频率上下限')
        return pulse,freq

    def update_histogram(self):
        s=self.stats
        site=self.site.currentIndex()-1
        frame=s.pair[self.metric.currentIndex()-3]
        raw,truncated=s.observations(frame-1,site)
        self.hist_n=0
        self.histo=None
        self.fit.setEnabled(False)
        self.fit.setText('等待积分数据')
        if raw is None or not len(raw):
            self.status.setText(f'{self.state}   等待 F{frame} 积分')
            self.trace.clear()
            return
        self.hist_n=len(raw)//(s.n if site<0 else 1)
        self.snapshot=f'F{frame} · {self.hist_n} 帧/点'+(' · 最近缓存' if truncated else '')
        self.status.setText(f'{self.state}   {self.snapshot}   合并本轮各变量组')
        self.info.setText('双峰按均值从小到大编号。逐点平均使用各点直方图的平均频数。')
        self.info.setStyleSheet('color:#005a9e')
        poisson=self.model.currentIndex()==9
        integer=np.all(raw==np.floor(raw))
        if poisson or (integer and not self.bins.value()):
            if poisson and (raw.min()<0 or not integer):
                self.fit.setText('需要非负整数 count')
                self.trace.clear()
                return
            step=max(1,np.ceil((np.ptp(raw)+1)/(self.bins.value() or (256 if poisson else 80))))
            edges=np.arange(raw.min()-.5,raw.max()+step-.5,step)
            count,edges=np.histogram(raw,edges)
        else:
            count,edges=np.histogram(raw,self.bins.value() or 50)
        count=count.astype(float)/(s.n if site<0 else 1)
        self.trace.setData((edges[1:]+edges[:-1])/2,count)
        self.histo=(edges,count)
        self.check_fit()

    def check_fit(self):
        self.map_button.setEnabled(False)
        self.fit.setEnabled(False)
        s = self.stats
        reason = '需要 VarList'
        if self.hist_mode():
            if self.state=='已停止或异常':
                self.fit.setText('采集未完成')
            elif self.histo is not None:
                y=self.histo[1]
                ok=len(y)>=NEED[self.model.currentIndex()] and np.count_nonzero(y)>=3
                self.fit.setEnabled(ok)
                self.fit.setText('拟合当前数据' if ok else '有效箱不足')
            else:
                self.fit.setText('等待积分数据')
            return
        if s and s.values:
            reason = '等待数据'
            enough=3*self.peaks.value()+2 if self.model.currentIndex()>=10 else NEED[self.model.currentIndex()]
            self.map_button.setEnabled(self.state in ('采集中','已完成') and self.coordinates.shape==(s.n,2)
                                       and len(s.rows)>=enough and len(np.unique(s.values[:len(s.rows)]))>=enough)
            x,y = self.trace.getData()
            if self.state not in ('采集中','已完成'):
                reason = '采集未完成'
            elif x is not None:
                good = np.isfinite(x) & np.isfinite(y)
                need = NEED[self.model.currentIndex()]
                if self.model.currentIndex() in (10,11):
                    need=3*self.peaks.value()+2
                count = len(np.unique(x[good]))
                if count < need:
                    reason = f'还需 {need-count} 个扫描值'
                elif np.ptp(y[good]) == 0:
                    reason = '数据无变化'
                else:
                    try:
                        self.options()
                        if self.model.currentIndex() in (5,6) and x[good].min()<0:
                            raise ValueError('请使用非负时间')
                        reason = '拟合当前数据'
                        self.fit.setEnabled(True)
                    except ValueError as exc:
                        reason=str(exc)
        self.fit.setText(reason)

    def reset_plot(self):
        self.epoch+=1
        i=self.model.currentIndex()
        hist=self.hist_mode()
        self.hist_n=0
        self.histo=None
        kind='raman' if i==7 else 'osc' if i in (5,6) else None
        if kind!=self.frequency_kind:
            self.frequency_ranges[self.frequency_kind]=(self.low.text(),self.high.text())
            self.frequency_kind=kind
            with C.QSignalBlocker(self.low), C.QSignalBlocker(self.high):
                low,high=self.frequency_ranges.get(kind,('',''))
                self.low.setText(low)
                self.high.setText(high)
        multi=i in (10,11)
        self.peaks.setVisible(multi)
        self.centers.setVisible(multi)
        self.inputs.setVisible(i>=5)
        self.freq_label.setText('Rabi 频率' if i==7 else '普通频率')
        for widget in (self.t_label,self.pulse):
            widget.setVisible(i==7)
        for widget in (self.freq_label,self.low,self.high):
            widget.setVisible(i in (5,6,7))
        for widget in (self.bin_label,self.bins):
            widget.setVisible(hist)
        self.minimum.setSuffix(' 帧/点' if hist else ' 个扫描值')
        with C.QSignalBlocker(self.metric):
            for j in range(3):
                self.metric.model().item(j).setEnabled(not hist)
            if not hist and self.previous_metric is not None:
                previous=self.previous_metric
                self.previous_metric=None
                self.metric.setCurrentIndex(1 if previous==0 and self.stats and self.stats.cycle==1 else previous)
            if hist and self.metric.currentIndex()<3:
                self.previous_metric=self.metric.currentIndex()
                self.metric.setCurrentIndex(4 if self.metric.currentIndex()==2 else 3)
        self.scan.setVisible(hist or bool(self.stats and self.stats.values))
        self.scan.setLabel('bottom','ROI 积分 count' if hist else 'VarList')
        for line in self.components:
            line.clear()
        self.info.clear()
        self.saved_fit = None
        self.last = -1
        for line in (self.sites,self.avg,self.cloud,self.trace,self.curve):
            line.clear()
        self.check_fit()
        self.note.setText('上图橙线为平均。扫描图浅蓝为各点，蓝线为平均或选定点。')
        if hist:
            self.note.setText('上图为当前组逐点平均积分，下图为本轮所选帧位的积分分布。')
        self.update_plot()

    def update_plot(self):
        if not self.isVisible():
            return
        s = self.stats
        if s is None:
            self.status.setText('请设置原子位置并开启原子分析。')
            return
        if s.version == self.last:
            self.schedule()
            return
        self.last = s.version
        a,b = s.pair
        msg = f'{self.state}   F{a} → F{b}'
        metric = self.metric.currentIndex()
        if metric == 0 and a == b:
            self.status.setText('计算存活率需选择不同帧。单帧可查看占据率或 count。')
            return
        sample = '对' if metric==0 else '帧'
        if metric:
            msg = f'{self.state}   F{s.pair[(metric-1)%2]}'
        data = s.data(metric)
        if data is None:
            self.status.setText(msg+'   等待所选帧')
            return
        y, mean, counts = data
        unit = '%' if metric < 3 else ' count'
        for plot in (self.points,self.scan):
            plot.setLabel('left',unit)
        if self.hist_mode():
            self.scan.setLabel('left','频数')
        elif s.values:
            x = np.array(s.values[:len(y)],float)
            msg += f'   变量 {x[-1]:g}   第 {len(x)} 组'
            self.cloud.setData(np.repeat(x,s.n),y.ravel())
            # Keep acquisition, current-group statistics and CSV in original order.
            order=np.argsort(x,kind='stable')
            series=mean if not self.site.currentIndex() else y[:,self.site.currentIndex()-1]
            self.trace.setData(x[order],series[order])
        self.check_fit()
        self.snapshot = f'{len(y)} 组 · 共 {int(counts.sum())} {sample}'
        self.sites.setData(np.arange(s.n),y[-1])
        self.avg.setData([-.5,s.n-.5],[mean[-1]]*2)
        value = f'{mean[-1]:.3f}{unit}' if np.isfinite(mean[-1]) else '—'
        self.status.setText(msg+f'   {int(counts[-1])} {sample}   平均 {value}')

        index=self.site.currentIndex()-1
        detail=''
        if metric<3:
            n=s.sample_n
            if index>=0 and n[index]:
                p=y[-1,index]/100
                se=100*np.sqrt(p*(1-p)/n[index])
                detail=f'ID {index}   有效 {int(n[index])}   {100*p:.2f}% ± {se:.2f} 百分点'
            elif index<0:
                valid=(n>0)&np.isfinite(y[-1])
                if valid.any():
                    prob=y[-1,valid]/100
                    se=100*np.sqrt(np.sum(prob*(1-prob)/n[valid]))/valid.sum()
                    detail=f'平均标准误 {se:.2f} 百分点   有效样本/点 {int(n.min())}–{int(n.max())}'
                else:
                    detail='暂无有效样本'
            else:
                detail='当前点无有效样本'
        else:
            detail=f'有效样本/点 {int(counts[-1])}'
        warning=''
        if s.empty_run>=5:
            warning=f'连续 {s.empty_run} 次 F1 零装载'
        elif s.baseline>0 and abs(s.latest_count/s.baseline-1)>.5:
            warning='F1 平均 count 偏离组初值超过 50%'
        self.info.setText(detail+'    '+warning)
        self.info.setStyleSheet('color:#b04200' if warning else 'color:#005a9e')
        if self.hist_mode():
            self.update_histogram()
            if warning:
                self.info.setText(warning)
                self.info.setStyleSheet('color:#b04200')
        self.schedule()

    def fit_selected(self):
        if not self.fit.isEnabled() or self.job:
            return
        x,y=self.trace.getData()
        if x is None:
            return
        self.last_auto=(self.epoch,self.last)
        self.next_auto=time.monotonic()+2
        self.fit_epoch=self.epoch
        self.fit_tags=[self.model.currentText(),self.site.currentText(),self.metric.currentText(),self.snapshot]
        if self.hist_mode():
            self.job=self.pool.submit(fit_histogram,*self.histo,self.model.currentIndex())
        else:
            self.job=self.pool.submit(fit_curve,x.copy(),y.copy(),self.model.currentIndex(),*self.options())
        self.fit_timer.start()

    def collect_fit(self):
        if not self.job or not self.job.done():
            return
        self.fit_timer.stop()
        job,self.job=self.job,None
        if self.fit_epoch!=self.epoch:
            self.schedule()
            return
        try:
            grid,curve,text,params,*parts=job.result()
            colors=('#168670','#8356ac','#b35921','#89721d','#4170b3','#bb5083','#38999d','#697346')
            while len(self.components)<len(parts):
                pen=pg.mkPen(colors[len(self.components)],width=1.5,style=C.Qt.PenStyle.DashLine)
                self.components.append(self.scan.plot(pen=pen))
            for line,values in zip(self.components,parts):
                line.setData(grid,values)
            self.saved_fit=self.fit_tags+params
            self.curve.setData(grid,curve)
            self.note.setText('拟合时 '+self.fit_tags[3]+'   '+text)
        except Exception as exc:
            self.note.setText('拟合失败 '+str(exc))
            self.saved_fit=None
            self.curve.clear()
            for line in self.components:
                line.clear()
        self.schedule()

    def choose_csv(self):
        if not self.stats or not self.stats.version:
            Q.QMessageBox.information(self,'导出','尚无有效数据。')
            return
        path,_ = Q.QFileDialog.getSaveFileName(self,'导出本轮统计','analysis.csv','CSV (*.csv)')
        if path:
            try:
                self.write_csv(path)
            except (OSError, ValueError) as error:
                Q.QMessageBox.warning(self,'导出失败',str(error))

    def write_csv(self,path):
        s = self.stats
        raw = s.snapshot() if s else None
        if raw is None:
            raise ValueError('尚无有效数据')
        fit = self.saved_fit or ['']*(10+len(EXTRA))
        with open(path,'w',encoding='utf-8-sig',newline='') as f:
            out = csv.writer(f)
            out.writerow(['Group','VarList','FirstFrame','SecondFrame','Pairs','ID',
                          'Survival_pct','First_pct','Second_pct','First_count','Second_count',
                          'FitModel','FitSite','FitMetric','FitSnapshot','Offset','Amplitude','Center','FWHM','Tau','R2','FirstSamples','SecondSamples']+EXTRA)
            for k,r in enumerate(raw):
                prefix = [k+1,s.values[k] if s.values else '',*s.pair,int(r[5,0])]
                with np.errstate(invalid='ignore'):
                    vals = np.stack([100*r[0]/r[6],100*r[1]/r[7],100*r[2]/r[8],r[3]/r[7],r[4]/r[8]])
                    if s.cycle==1:
                        vals[0]=np.nan
                    avg = np.nansum(vals,axis=1)/np.isfinite(vals).sum(axis=1)
                for i,row in enumerate(np.vstack((vals.T,avg))):
                    out.writerow(prefix+[i if i<s.n else 'Mean']+
                                 [v if np.isfinite(v) else '' for v in row]+(fit[:10] if i==s.n else ['']*10)+[int(r[7,0]),int(r[8,0])]+(fit[10:] if i==s.n else ['']*len(EXTRA)))

