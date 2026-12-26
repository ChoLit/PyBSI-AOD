"""Read-only view of the current shot. No image or driver access."""
import numpy as np
from PyQt6.QtCore import Qt, QRect, QTimer
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QAbstractScrollArea,
                             QFrame, QToolTip)

class Map(QAbstractScrollArea):
    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.viewport().setMouseTracking(True)
        self.data=None
        self.order=None
        self.n=self.cycle=1
        self.hits=[]
        self.pitch=15
        self.block=30
        self.fit()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.fit()

    def fit(self):
        w,h=self.viewport().width(),self.viewport().height()
        if self.order is None:
            self.pitch=max(14,min(24,(h-43)//self.n))
            self.col=max(36,min(78,(w-40)//self.cycle))
            x,y=40+self.cycle*self.col,43+self.pitch*self.n
        else:
            nr,nc=self.order.shape
            self.pitch=max(9,min(32,(w-12)//nc,max(12,(h//self.cycle-30)//nr)))
            self.block=nr*self.pitch+30
            x,y=nc*self.pitch+12,self.block*self.cycle
        for bar,total,area in ((self.horizontalScrollBar(),x,w),(self.verticalScrollBar(),y,h)):
            bar.setPageStep(max(1,area))
            bar.setRange(0,min(2147483647,max(0,total-area)))
        self.viewport().update()

    def mouseMoveEvent(self,event):
        pt=event.position().toPoint()
        for rect,row,idx,bit in self.hits:
            if rect.contains(pt):
                state={'1':'有原子','0':'空阱',None:'未采集'}[bit]
                QToolTip.showText(event.globalPosition().toPoint(),f'第 {row+1} 帧 · ID {idx} · {state}',self.viewport())
                return
        QToolTip.hideText()

    def paintEvent(self,event):
        p=QPainter(self.viewport())
        w,h=self.viewport().width(),self.viewport().height()
        p.fillRect(self.viewport().rect(),QColor('#101b2a'))
        self.hits=[]
        def text(x,y,dx,dy,label,color='#d1deeb'):
            p.setPen(QColor(color))
            p.drawText(QRect(x,y,dx,dy),Qt.AlignmentFlag.AlignCenter,label)
        if self.data is None:
            text(0,0,w,h,'等待原子判定')
            return
        _,_,series,done=self.data
        px=self.pitch
        left=self.horizontalScrollBar().value()
        top=self.verticalScrollBar().value()
        bright,empty,waiting=map(QColor,('#58efd0','#394d67','#253549'))
        def cell(x,y,size,j,i,bits):
            rect=QRect(x+1,y+1,size-2,size-2)
            bit=bits[i] if bits is not None else None
            if bit is None:
                p.setPen(waiting)
                p.drawRect(rect.adjusted(0,0,-1,-1))
            else:
                p.fillRect(rect,bright if bit=='1' else empty)
            self.hits.append((rect,j,i,bit))
        if self.order is None:
            first=top//px
            end=min(self.n,first+h//px+2)
            text(0,0,38,22,'ID')
            for i in range(first,end):
                y=42+i*px-top
                if y>=40:text(0,y,38,px,str(i))
            col=self.col
            for j in range(left//col,min(self.cycle,(left+w)//col+1)):
                bits=series[j] if j<done else None
                x=38+j*col-left
                if x<35:continue
                text(x,0,col,21,f'F{j+1}')
                text(x,20,col,19,str(bits.count('1')) if bits else '–','#58efd0')
                for i in range(first,end):
                    y=42+i*px-top
                    if y>=40:cell(x+(col-px)//2,y,px,j,i,bits)
        else:
            nr,nc=self.order.shape
            x0=max(6,(w-nc*px)//2)-left
            for j in range(top//self.block,min(self.cycle,(top+h)//self.block+1)):
                bits=series[j] if j<done else None
                y=j*self.block-top
                title=f'{bits.count("1")}/{self.n}' if bits else '等待'
                text(0,y,w,25,f'第 {j+1} 帧    {title}')
                for r in range(max(0,(-y-25)//px),min(nr,(h-y)//px+1)):
                    for c in range(max(0,-x0//px),min(nc,(w-x0)//px+1)):
                        cell(x0+c*px,y+25+r*px,px,j,int(self.order[r,c]),bits)

class ShotPanel(QWidget):
    def __init__(self,display):
        super().__init__()
        self.display=display
        self.source=None
        self.grid=None
        self.setMinimumWidth(165)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(2,0,0,0)
        layout.setSpacing(4)
        self.heading=QLabel('当前 Shot')
        self.heading.setStyleSheet('font-weight:bold;color:#17466c')
        self.chart=Map()
        self.legend=QLabel('<span style="color:#00a589">■</span> 有原子　<span style="color:#394d67">■</span> 空阱　□ 等待')
        layout.addWidget(self.heading)
        layout.addWidget(self.chart,1)
        layout.addWidget(self.legend)
        self.timer=QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.refresh)
        self.hide()

    def begin(self,source,cells):
        self.timer.stop()
        self.source=source
        self.chart.data=None
        self.grid=None
        self.chart.hits=[]
        self.heading.setText('当前 Shot')
        self.chart.horizontalScrollBar().setValue(0)
        self.chart.verticalScrollBar().setValue(0)
        if source is not None:
            self.chart.n=len(source.rois)
            self.chart.cycle=source.cycle
            if cells:
                self.grid=np.empty((1+max(r for r,c in cells),1+max(c for r,c in cells)),dtype=int)
                for i,cell in enumerate(cells):
                    self.grid[cell]=i
            self.timer.start()
        self.orient()
        self.toggle()

    def toggle(self):
        self.setVisible(self.source is not None and self.display.show_shot.isChecked())
        self.refresh()

    def orient(self):
        order=self.grid
        if order is not None:
            if self.display.swap_xy.isChecked():order=order.T
            if self.display.flip_x.isChecked():order=order[:,::-1]
            if self.display.flip_y.isChecked():order=order[::-1,:]
        self.chart.order=order
        self.chart.fit()

    def refresh(self):
        if self.source is None:return
        snap=self.source.shot
        if snap is None or self.chart.data is snap:return
        group,shot,series,done=snap
        self.chart.data=snap
        self.heading.setText(f'组 {group+1} · Shot {shot} · {done}/{self.chart.cycle}')
        self.heading.setToolTip(f'本组第 {(shot-1)*self.chart.cycle+done} 帧。占据图按采集进度刷新，主图按显示间隔刷新。')
        self.chart.viewport().update()

    def finish(self):
        self.timer.stop()
        self.refresh()
