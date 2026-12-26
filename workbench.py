"""Run options and lightweight overlays."""
from PyQt6.QtWidgets import (QWidget,QFormLayout,QLineEdit,QCheckBox,QSpinBox,QComboBox,
                             QLabel,QPushButton,QFileDialog,QHBoxLayout,QMessageBox)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
import pyqtgraph as pg
from pathlib import Path
from configparser import ConfigParser
import scpi_profiles
import numpy as np


class Options(QWidget):
    def __init__(self,main):
        super().__init__()
        self.main=main
        layout=QFormLayout(self)
        layout.setContentsMargins(6,6,6,6)
        layout.setVerticalSpacing(4)
        self.name=QLineEdit()
        self.name.setPlaceholderText('如 Raman，同名实验保存到同一目录')
        self.name.setToolTip('不添加时间戳。已存在的变量目录追加 _2 等后缀。无变量或标定不兼容时在同名目录的 runs 下分次保存。')
        layout.addRow('实验名',self.name)
        self.target=QLineEdit()
        self.target.setPlaceholderText('例如 9-15 或 1,3,5')
        layout.addRow('目标 ID',self.target)
        pair=QHBoxLayout()
        self.before,self.after=QSpinBox(),QSpinBox()
        for box,value in ((self.before,1),(self.after,2)):
            box.setRange(1,999999)
            box.setPrefix('F')
            box.setValue(value)
            box.setToolTip('按前帧有原子的点计算后帧原位存活率。目标全满看后帧。单帧跳过配对，AOD 固定 F1 → F2。')
        pair.addWidget(self.before)
        pair.addWidget(QLabel('→'))
        pair.addWidget(self.after)
        layout.addRow('统计帧',pair)
        self.overlay=QCheckBox('图像叠加 ROI 与占据')
        self.overlay.setChecked(True)
        layout.addRow(self.overlay)
        self.continuous=QCheckBox('跨变量连续采集（不重启相机）')
        self.continuous.setToolTip('仅适用于 VarList 与 SCPI 联动。外部时序必须在组间暂停触发，等设备回读通过后再继续。')
        layout.addRow(self.continuous)
        self.settle=QSpinBox()
        self.settle.setRange(0,60000)
        self.settle.setSuffix(' ms')
        layout.addRow('SCPI 稳定等待',self.settle)
        self.retry=QSpinBox()
        self.retry.setRange(0,10)
        layout.addRow('回读不符重试',self.retry)
        self.restore=QCheckBox('结束或中止后恢复仪器初值')
        self.multi=QCheckBox('允许多设备 VarList 表')
        layout.addRow(self.restore)
        layout.addRow(self.multi)
        self.save=QPushButton('另存方案')
        self.load=QPushButton('载入方案')
        row=QHBoxLayout()
        row.addWidget(self.save)
        row.addWidget(self.load)
        self.save.clicked.connect(self.export)
        self.load.clicked.connect(main.import_settings)
        layout.addRow(row)
        self.open=QPushButton('打开最近实验目录')
        self.open.setEnabled(False)
        self.review=QPushButton('检查与续测…')
        self.review.clicked.connect(lambda:main.start_capture(False,review=True))
        layout.addRow(self.open,self.review)
        self.info=QLabel('首帧判定耗时、装载率和帧序统计将在采集时显示。')
        self.info.setToolTip('装载按 F1 统计。原位存活按全实验前帧有原子的总次数加权。实时分析可独立切换帧，显示当前组有效点的算术平均。')
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addRow(self.info)
        self.fields={'stats_before':self.before,'stats_after':self.after,'name':self.name,'target':self.target,'overlay':self.overlay,'show_shot':main.image_display.show_shot,'settle_ms':self.settle,
                     'retries':self.retry,'restore':self.restore,'multi':self.multi,'continuous':self.continuous,
                     'capture_mode':main.capture_mode,'ring_size':main.ring_size,
                     'sequence_edge':main.sequence_edge,'frame_wait':main.frame_wait,
                     'exposure':main.expo_lineEdit,'frames':main.acqno_lineEdit,'cycle':main.acqpercycle_lineEdit,
                     'threshold':main.photon_count_threshold_lineEdit,'raw':main.raw_output,'counts':main.count_output,
                     'bits':main.bit_output,'first_only':main.analysis_only_first,'rotate':main.image_display.swap_xy,
                     'flip_x':main.image_display.flip_x,'flip_y':main.image_display.flip_y,
                     'stride':main.image_display.stride_spin,
                     'colors':main.image_display.color_combo,'auto_contrast':main.image_display.auto_levels_check,'auto_levels':main.image_display.auto_levels_check}

    def values(self):
        result={}
        for key,w in self.fields.items():
            if isinstance(w,QCheckBox): value=w.isChecked()
            elif isinstance(w,QComboBox): value=w.currentText()
            elif isinstance(w,QSpinBox): value=w.value()
            else:value=w.text().strip()
            result[key]=value
        return result

    def targets(self,n):
        result=set()
        if self.target.text().strip():
            for part in self.target.text().replace('，',',').split(','):
                pair=part.split('-')
                a,b=int(pair[0]),int(pair[-1])
                if len(pair)>2 or not 0<=a<=b<n:
                    raise ValueError('目标 ID 超出当前 ROI 范围')
                result.update(range(a,b+1))
        return sorted(result)

    def apply(self):
        main=self.main
        main._applying_outputs=True
        try:
            if main._pending_outputs is not None:
                for box,value in zip(main.outputs,main._pending_outputs):
                    box.setChecked(value)
                main._pending_outputs=None
            self._apply_profile()
        finally:
            main._applying_outputs=False
            main.sync_outputs()

    def _apply_profile(self):
        cfg=self.main.ConfigFile
        if 'RunOptions' not in cfg:
            return
        for key,w in self.fields.items():
            if key not in cfg['RunOptions']:
                if key in ('stats_before','stats_after'):
                    w.setValue(1 if key=='stats_before' else 2)
                if key in ('flip_x','flip_y','rotate'):
                    w.setChecked(False)
                continue
            v=cfg['RunOptions'][key]
            if isinstance(w,QCheckBox):w.setChecked(v.lower()=='true')
            elif isinstance(w,QComboBox):w.setCurrentText(v)
            elif isinstance(w,QSpinBox):
                if v.isdigit():w.setValue(int(v))
            else:w.setText(v)

    def snapshot(self):
        main=self.main
        main.ConfigFile['RunOptions']={k:str(v) for k,v in self.values().items()}
        if main._pending_outputs is not None:
            for key,value in zip(('raw','counts','bits'),main._pending_outputs):
                main.ConfigFile['RunOptions'][key]=str(value)
        main.ConfigFile['Camera_Default_Settings']['last_save_folder']=main.savepath_lineEdit.text()

    def export(self):
        path,_=QFileDialog.getSaveFileName(self,'保存实验方案','','INI (*.ini)')
        if path:
            try:
                self.snapshot()
                scpi_profiles.save(self.main.ConfigFile,Path(path),backup=True)
            except Exception as exc:
                QMessageBox.warning(self,'保存失败',str(exc))


def draw(display,rois,width,bits):
    display.overlay_data = None if bits is None else (rois,width,bits)
    if not hasattr(display,'markers'):
        display.markers=pg.ScatterPlotItem(symbol='s',pxMode=False,brush=None)
        display.view.addItem(display.markers,ignoreBounds=True)
        display.ids={}
    for label in display.ids.values():
        label.hide()
    if rois is None or bits is None:
        display.markers.clear()
        return
    points=np.rint(rois)+.5
    matrix=display.image_item.transform()
    points=points @ np.array([[matrix.m11(),matrix.m12()],[matrix.m21(),matrix.m22()]])
    points += (matrix.dx(),matrix.dy())
    pens=[pg.mkPen('#38dc89' if bit=='1' else '#ff8055' if bit=='0' else '#a7acb8',width=1.4) for bit in bits]
    display.markers.setData(pos=points,size=width,pen=pens,brush=pg.mkBrush(0,0,0,0))
    center=points.mean(axis=0)
    for i in display.landmarks:
        x,y=points[i]
        if i not in display.ids:
            text=pg.TextItem(str(i),color='#fff',fill=(0,0,0,170))
            display.view.addItem(text,ignoreBounds=True)
            display.ids[i]=text
        label=display.ids[i]
        left,top=bool(x<center[0]),bool(y<center[1])
        label.setAnchor((int(left),int(top)))
        label.setPos(x+(-1 if left else 1)*width/2,y+(-1 if top else 1)*width/2)
        label.show()
