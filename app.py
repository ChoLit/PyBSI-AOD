import os
import sys
if __name__ == "__main__" and sys.argv[1:2] == ["--peak-job"]:
    from peak_job import run
    run(sys.argv[2])
    sys.exit(0)
from aod_link import Publisher, DEFAULT
import site_thresholds as st
from calibration import windows, check_side
import json
from PyQt6.QtWidgets import QLineEdit
import queue, time
import re
import shutil
from dataclasses import dataclass
from configparser import ConfigParser
from datetime import datetime
from pathlib import Path
from typing import Optional

if getattr(sys, "frozen", False):
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera_adapters import scan_camera_settings, acquisition_plan, CameraAdapterError, create_camera_adapter
from main_gui import Ui_MainWindow
from setting_panel import Ui_Form
from roi_dialog import findatom_win
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSizePolicy,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtGui import QTransform, QAction, QIcon, QDoubleValidator, QIntValidator
from PyQt6.QtCore import pyqtSignal, QThread, QTimer
from PyQt6 import QtCore

import pyqtgraph as pg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import experiment, workbench, scan_run, shot_view, scan_link
import scpi_profiles as scpi
import scpi_panel
from PyQt6.QtWidgets import QTabWidget
from copy import deepcopy

pvc = None
const = None

pg.setConfigOption("background", "w")
pg.setConfigOption("foreground", "k")
pg.setConfigOptions(antialias=False)
pg.setConfigOption("useOpenGL", False)
pg.setConfigOption("leftButtonPan", False)
pg.setConfigOptions(imageAxisOrder="row-major")

def config_path() -> Path:
    return PROJECT_ROOT / "CONFIG.ini"


def resource_path(name: str) -> str:
    return str(PROJECT_ROOT / "resource" / name)


@dataclass
class FramePacket:
    image: np.ndarray
    global_index: int
    local_index: int
    total_frames: Optional[int]
    var_index: int
    var_value: Optional[float]
    timestamp: str
    analysis: Optional[tuple] = None


def camera_temperature(cam):
    """Return a timestamped Celsius reading. Unsupported sensors are optional."""
    try:
        value=float(cam.temperature_c)
        if np.isfinite(value):
            return time.monotonic(),value
    except Exception:
        pass
    return time.monotonic(),None


class AcquisitionThread(QThread):
    frame_ready = pyqtSignal(object)

    acquisition_error = pyqtSignal(str)
    verified = pyqtSignal(int,str,str)

    def __init__(self, cam, total_frames: Optional[int], frames_per_setting: int, var_values=None):
        super().__init__()
        self.cam = cam
        self.total_frames = total_frames
        self.frames_per_setting = max(1, frames_per_setting)
        self.var_values = var_values or []
        self._abort = False
        self.aod_armed=False
        self.edge=None
        self.manual_edge=None
        self.frame_timeout=0
        self.waiting=None
        self.trigger_label=''
        self.timeout_count=0
        self.longest_wait=0.
        self.link_announced=False
        self.sweep = None
        self.writer = None
        self.pipeline = None
        self.plan=dict(mode="sequence",buffer_frames=16)
        self.started_camera = False
        self.stride = 1
        self.latest = None
        self.group_state=(0,"准备中","")
        self.last_display = 0
        self.display_slot = QtCore.QSemaphore(1)

    def summary(self):
        stats=self.pipeline.stats() if self.pipeline else {}
        if self.trigger_label:
            stats.update(sequence_trigger=self.trigger_label,frame_wait_timeouts=self.timeout_count,
                         longest_frame_wait_s=round(self.longest_wait,3))
        if self.writer:
            stats.update(writer_peak=self.writer.peak,written_frames=self.writer.written,
                         writer_fps=self.writer.rate())
        return stats

    def deliver(self,packet,frame_id,poll_us):
        if self._abort:
            return
        self.pipeline.process(packet,frame_id,poll_us)
        if self.writer:
            self.writer.enqueue(packet)
        self.latest=packet
        # Only display updates may be skipped. Neither capture nor AOD waits for Qt.
        now=time.monotonic()
        if packet.global_index==1 or (packet.global_index%self.stride==0 and now-self.last_display>=1/30):
            if self.display_slot.tryAcquire(1):
                self.last_display=now
                self.frame_ready.emit(packet)

    def next_frame(self,index):
        start=time.monotonic()
        self.waiting=(index,start)
        poll=getattr(self.cam,'poll_sequence_frame',None)
        try:
            if poll is None:
                return self.cam.poll_frame()
            while not self._abort:
                item=poll()
                if item is not None:return item
                self.timeout_count+=1
                elapsed=time.monotonic()-start
                if index>1 and self.frame_timeout and elapsed>=self.frame_timeout:
                    self.cam.abort()
                    raise TimeoutError(f'第 {index} 帧等待 {elapsed:.1f} 秒超时 · {self.trigger_label} · 请检查相机触发输入和曝光间隔')
                if not self._abort:self.msleep(1)
        finally:
            self.longest_wait=max(self.longest_wait,time.monotonic()-start)
            self.waiting=None

    def stop(self):
        self._abort = True
        if not self.started_camera:
            return
        try:
            self.cam.abort()
        except Exception:
            pass

    def run(self):
        saved_mode = None
        try:
            if self._abort:
                return
            requested=self.edge if self.edge is not None else self.manual_edge
            if requested is not None:
                camera=self.cam.raw_camera
                current=camera.exp_mode
                if current!=requested:saved_mode=current
                if current!=requested or self.manual_edge is not None:
                    camera.exp_mode=requested
                if camera.exp_mode!=requested:
                    raise RuntimeError("PVCAM Edge Trigger 回读不符，未启动采集")
                if self._abort:return
            if self.total_frames is not None and getattr(self.cam,'is_pvcam',False):
                mode=getattr(self.cam.raw_camera,'exp_mode',None)
                self.trigger_label={2304:'Edge Trigger',1792:'内触发',2048:'Trigger First'}.get(mode,str(mode))
            if self.total_frames is None:
                self.started_camera = True
                self.cam.start_live(exp_time=int(self.cam.exp_time), buffer_frame_count=self.plan["buffer_frames"])
                acq_count = 0
                while not self._abort:
                    acq_count += 1
                    poll_start=time.perf_counter_ns()
                    frame, _fps, _frame_count = self.cam.poll_frame()
                    if getattr(self.cam,'is_pvcam',False):
                        self.cam.last_frame_id=int(_frame_count or 0)
                    poll_us=(time.perf_counter_ns()-poll_start)/1000
                    image = np.asarray(frame["pixel_data"]) if getattr(self.cam,"owned_frames",False) else np.array(frame["pixel_data"], copy=True)
                    packet = FramePacket(
                        image=image,
                        global_index=acq_count,
                        local_index=acq_count,
                        total_frames=None,
                        var_index=0,
                        var_value=None,
                        timestamp=datetime.now().isoformat(timespec="milliseconds"),
                    )
                    self.deliver(packet,_frame_count,poll_us)
                return

            if self.sweep:
                self.sweep.prepare()
            for acq_count in range(1,self.total_frames+1):
                if self._abort:
                    break
                var_index,within=divmod(acq_count-1,self.frames_per_setting)
                local_index=within+1
                if within==0:
                    self.group_state=(var_index,"设置中" if self.sweep else "准备中","")
                    result=""
                if acq_count==1 or (self.sweep and within==0):
                    grouped=self.sweep and not self.sweep.options['continuous']
                    if self.started_camera and grouped:
                        self.cam.finish()
                        self.started_camera=False
                    if self.sweep:
                        result=self.sweep.apply(var_index,lambda:self._abort)
                        if self._abort:
                            break
                        self.group_state=(var_index,"已回读",result)
                        self.verified.emit(var_index,str(self.var_values[var_index]),result)
                    if not self.started_camera and not self._abort:
                        self.started_camera=True
                        self.pipeline.previous=None
                        if self.plan["mode"]=="ring":
                            # PyVCAM 2.1.5 counts EOF callbacks per open handle, even across arms.
                            self.pipeline.previous=getattr(self.cam,'last_frame_id',0)
                            self.cam.start_live(exp_time=int(self.cam.exp_time),buffer_frame_count=self.plan["buffer_frames"])
                        else:
                            self.cam.start_seq(exp_time=int(self.cam.exp_time),num_frames=self.frames_per_setting if grouped else self.total_frames)
                        self.aod_armed=True
                if within==0:
                    self.group_state=(var_index,"等待帧",result)
                if self._abort:
                    break
                poll_start=time.perf_counter_ns()
                item=self.next_frame(acq_count)
                if item is not None and getattr(self.cam,'is_pvcam',False):
                    self.cam.last_frame_id=int(item[2] or 0)
                if self._abort:break
                frame,_fps,_frame_count=item
                if self.edge and not self.link_announced and not self._abort:
                    raise RuntimeError("相机就绪通知前已收到帧，请停止外部时序并重新准备")
                if self.plan["mode"]=="ring" and int(_frame_count or 0)<=0:
                    raise RuntimeError("循环采集没有可验证的帧号，已停止以免周期错位")
                poll_us=(time.perf_counter_ns()-poll_start)/1000
                image = np.asarray(frame["pixel_data"]) if getattr(self.cam,"owned_frames",False) else np.array(frame["pixel_data"], copy=True)
                var_value = self.var_values[var_index] if var_index < len(self.var_values) else None
                packet = FramePacket(
                    image=image,
                    global_index=acq_count,
                    local_index=local_index,
                    total_frames=self.total_frames,
                    var_index=var_index,
                    var_value=var_value,
                    timestamp=datetime.now().isoformat(timespec="milliseconds"),
                )
                self.deliver(packet,_frame_count,poll_us)
        except Exception as exc:
            if not self._abort:
                self.acquisition_error.emit(str(exc))
        finally:
            try:
                if self.started_camera:
                    self.cam.finish()
            except Exception as exc:
                if not self._abort:
                    self.acquisition_error.emit("结束相机采集失败 "+str(exc))
            self.started_camera=False
            self.aod_armed=False
            if self.sweep:
                try:
                    self.sweep.close()
                except Exception as exc:
                    self.acquisition_error.emit(str(exc))
            if saved_mode is not None:
                try:
                    self.cam.raw_camera.exp_mode = saved_mode
                except Exception as exc:
                    self.acquisition_error.emit("触发模式恢复失败 " + str(exc))


class SaveThread(QThread):
    save_error = pyqtSignal(str)

    def __init__(self,archive,capacity=32):
        super().__init__()
        self.archive=archive
        self.jobs=queue.Queue(maxsize=capacity)
        self.peak=self.written=0
        self.first_write=self.last_write=None
        self._stopping=False
        self.error=""

    def rate(self):
        if self.written<2:
            return 0.0
        return round((self.written-1)/max(1e-6,self.last_write-self.first_write),2)

    def enqueue(self,item):
        if not self.archive:
            return
        if self.error:
            raise RuntimeError(self.error)
        try:
            self.jobs.put_nowait(item)
            self.peak=max(self.peak,self.jobs.qsize())
        except queue.Full:
            raise RuntimeError("保存队列已满，已停止采集。请检查磁盘速度和已保存帧数。")

    def stop_when_empty(self):
        self._stopping=True

    def run(self):
        while not self._stopping or not self.jobs.empty():
            try:
                item=self.jobs.get(timeout=.05)
            except queue.Empty:
                if self.archive and self.archive.logs and time.monotonic()-self.archive.last_flush>=.5:
                    try:
                        self.archive.flush_logs()
                    except Exception as exc:
                        self.error="写入失败 "+str(exc)
                        self.save_error.emit(self.error)
                        break
                continue
            try:
                self.archive.write(item)
                if not isinstance(item,tuple):
                    self.last_write=time.monotonic()
                    if not self.written:
                        self.first_write=self.last_write
                    self.written+=1
            except Exception as exc:
                self.error="写入失败 "+str(exc)
                self.save_error.emit(self.error)
                break
            finally:
                self.jobs.task_done()
        if self.archive:
            try:
                self.archive.flush_logs(close=True)
            except Exception as exc:
                self.error="关闭数据文件失败 "+str(exc)
                self.save_error.emit(self.error)


class RoiOccupancyAnalyzer:
    def __init__(self, rois, width: int, image_shape):
        self.width = check_side(width)
        self.half_width = self.width // 2
        self.roi_slices = []
        self.shape = image_shape
        self.set_rois(rois, image_shape)

    def set_rois(self, rois, image_shape):
        self.roi_slices = windows(rois, self.width, image_shape) if rois is not None else []

    def detect(self, image, threshold):
        if not self.roi_slices:
            return None, None, None
        sums = []
        positions = []
        for ys, xs in self.roi_slices:
            roi_img = image[ys, xs]
            total = roi_img.sum(dtype=np.float64)
            sums.append(total)
            if total > 0:
                yy, xx = np.indices(roi_img.shape)
                cx = float((roi_img * xx).sum() / total + xs.start)
                cy = float((roi_img * yy).sum() / total + ys.start)
            else:
                cx = float((xs.start + xs.stop - 1) / 2)
                cy = float((ys.start + ys.stop - 1) / 2)
            positions.append((cx, cy))
        sums = np.asarray(sums, dtype=np.float64)
        atoms = (sums > st.thresholds(threshold, len(sums))).astype(np.uint8)
        return atoms, sums, positions


class RealtimeImageDisplay(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.levels = None
        self.frames_since_level_update = 0
        self.current_image = None
        self.current_lut = None

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.graphics.setMinimumSize(260, 200)
        self.view = self.graphics.addViewBox(lockAspect=True)
        self.view.setAspectLocked(True)
        self.view.invertY(True)
        self.overlay_data = None
        self.view.setMouseEnabled(x=True, y=True)
        self.image_item = pg.ImageItem()
        self.view.addItem(self.image_item)
        self.gray_map=pg.ColorMap([0.,1.],[(0,0,0),(255,255,255)])
        self.colorbar=pg.ColorBarItem(values=(0,1),width=22,colorMap=self.gray_map,interactive=True,
                                     rounding=1,hoverPen='#ffcf40',hoverBrush=(255,255,255,35))
        self.colorbar.sigLevelsChanged.connect(self._drag_levels)
        self.colorbar.setToolTip('拖动上、下横线调节色标，拖动中间区域平移范围。双击输入数值。')
        self.colorbar.axis.enableAutoSIPrefix(False)
        self.colorbar.axis.setWidth(64)
        self.colorbar.axis.setPen(pg.mkPen('#bbc5ce'))
        self.colorbar.axis.setTextPen(pg.mkPen('#e1e7ee'))
        self.graphics.addItem(self.colorbar,row=0,col=1)
        self.colorbar.hide()
        self.last_overlay=None
        from PyQt6.QtWidgets import QGraphicsRectItem
        self.crop_rect=QGraphicsRectItem(self.image_item)
        self.crop_rect.setPen(pg.mkPen('#ffdc4d',width=2))
        self.crop_rect.setBrush(pg.mkBrush(255,210,30,28))
        self.crop_rect.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self.crop_mode=QPushButton('框选 ROI')
        self.crop_mode.setCheckable(True)
        self.crop_mode.setEnabled(False)
        self.crop_mode.setToolTip('在原图上按住左键拖动，右键取消。应用后请重新确认原子位置。')
        self.crop_mode.toggled.connect(self._toggle_crop)
        self.crop_apply=QPushButton('应用 ROI')
        self.crop_apply.setToolTip('Live 时先停止采集，再应用相机裁剪。仅改变相机范围，不保存为启动默认值。')
        self.clear_crop()
        self.graphics.viewport().installEventFilter(self)
        self.atom_state_label = QLabel()
        self.atom_state_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.atom_state_label.setStyleSheet("color: #123456")
        self.mouse_proxy = pg.SignalProxy(
            self.graphics.scene().sigMouseMoved,
            rateLimit=40,
            slot=self._mouse_moved,
        )

        self.stride_spin = QSpinBox()
        self.stride_spin.setFixedWidth(54)
        self.stride_spin.setRange(1, 100)
        self.stride_spin.setValue(1)
        self.stride_spin.setToolTip("Only display one frame every N acquired frames.")

        self.color_combo = QComboBox()
        self.color_combo.setFixedWidth(92)
        self.color_combo.addItems(["gray", "viridis", "inferno", "magma", "plasma", "cividis", "thermal"])
        self.color_combo.currentTextChanged.connect(self._set_color_map)

        self.auto_levels_check = QCheckBox("自动对比度")
        self.auto_levels_check.setChecked(True)
        self.auto_levels_check.setToolTip("开启后立即调整对比度，此后每 30 个显示帧刷新。关闭后保持当前范围。")
        self.auto_levels_check.toggled.connect(self._auto_contrast)

        self.range_button=QPushButton("色标范围…")
        self.range_button.setToolTip("设置像素显示范围，不改变原图、ROI 积分或占据判定")
        self.range_button.clicked.connect(self.edit_levels)
        self.reset_button = QPushButton("复位视图")
        self.reset_button.clicked.connect(self.auto_range)

        self.pixel_label = QLabel("x: --  y: --  value: --")
        self.pixel_label.setObjectName("PixelReadout")
        self.pixel_label.setMinimumWidth(140)
        self.pixel_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        controls = QGridLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setHorizontalSpacing(6)
        controls.setVerticalSpacing(2)
        controls.addWidget(QLabel("每隔"), 0, 0)
        controls.addWidget(self.stride_spin, 0, 1)
        controls.addWidget(QLabel("帧显示"), 0, 2)
        controls.addWidget(QLabel("色表"), 0, 3)
        controls.addWidget(self.color_combo, 0, 4)
        controls.addWidget(self.auto_levels_check, 0, 5)
        controls.addWidget(self.reset_button, 0, 6)
        controls.addWidget(self.range_button,0,7)
        controls.addWidget(self.pixel_label, 1, 0, 1, 4)
        controls.addWidget(self.crop_mode,1,4)
        controls.addWidget(self.crop_apply,1,5,1,2)
        controls.addWidget(self.atom_state_label, 1, 7)
        controls.setColumnStretch(7, 1)
        self.flip_x = QCheckBox("水平翻转")
        self.flip_y = QCheckBox("垂直翻转")
        self.swap_xy = QCheckBox("交换 X/Y")
        self.direction_boxes = (self.flip_x, self.flip_y, self.swap_xy)
        self.original = QPushButton("原版方向")
        self.original.setToolTip("恢复左上角原点，X 向右、Y 向下。仅改变显示。")
        self.original.clicked.connect(self.reset_direction)
        direction = QHBoxLayout()
        direction.setSpacing(10)
        for box in self.direction_boxes:
            box.setToolTip("先交换 X/Y，再按屏幕方向翻转。读数始终采用原图坐标。")
            box.toggled.connect(self.apply_direction)
            direction.addWidget(box)
        direction.addWidget(self.original)
        self.show_shot=QCheckBox("Shot 占据图")
        self.show_shot.setChecked(True)
        self.show_shot.setToolTip("开启原子分析后，在右侧显示当前周期各帧的判定。")
        self.overlay_check=QCheckBox("ROI 叠加")
        self.overlay_check.setChecked(True)
        self.overlay_check.toggled.connect(self.refresh_overlay)
        direction.addWidget(self.overlay_check)
        direction.addWidget(self.show_shot)
        direction.addStretch()
        controls.addLayout(direction, 2, 0, 1, 8)
        self.pixel_label.setToolTip("裁剪后原始图像的像素坐标，从 0 开始")

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        layout.addLayout(controls)
        self.landmarks=()
        self.shots=shot_view.ShotPanel(self)
        self.show_shot.toggled.connect(self.shots.toggle)
        image_split=QSplitter(QtCore.Qt.Orientation.Horizontal)
        image_split.addWidget(self.graphics)
        image_split.addWidget(self.shots)
        image_split.setChildrenCollapsible(False)
        image_split.setStretchFactor(0,1)
        image_split.setSizes([600,205])
        layout.addWidget(image_split)
        self.setLayout(layout)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.set_atom_state("等待采集")
        self.set_image(self._make_default_image())

    def display_stride(self) -> int:
        return self.stride_spin.value()

    def reset_direction(self):
        for box in self.direction_boxes:
            with QtCore.QSignalBlocker(box):
                box.setChecked(False)
        self.apply_direction()

    def apply_direction(self, *_):
        if self.current_image is None:
            return
        h,w = self.current_image.shape[:2]
        swap = self.swap_xy.isChecked()
        if swap:
            w,h = h,w
        sx = -1 if self.flip_x.isChecked() else 1
        sy = -1 if self.flip_y.isChecked() else 1
        # Transform pixel edges. Pixel centres and ROI markers use the same mapping.
        matrix = (0,sy,sx,0) if swap else (sx,0,0,sy)
        self.image_item.setTransform(QTransform(*matrix, w if sx<0 else 0, h if sy<0 else 0))
        self.pixel_label.setText("原图 x: --  y: --  value: --")
        self.shots.orient()
        if self.overlay_data is not None:
            workbench.draw(self,*self.overlay_data)
        self.auto_range()

    def clear_crop(self):
        self.crop_start=None
        self.crop_bounds=None
        self.crop_rect.hide()
        self.crop_apply.setEnabled(False)
        self.crop_apply.setText('应用 ROI')

    def _toggle_crop(self, checked):
        self.clear_crop()
        self.graphics.viewport().setCursor(QtCore.Qt.CursorShape.CrossCursor if checked else QtCore.Qt.CursorShape.ArrowCursor)

    def eventFilter(self, source, event):
        E=QtCore.QEvent.Type
        if (event.type() in (E.MouseButtonPress,E.MouseButtonDblClick)
                and source is self.graphics.viewport() and self.colorbar.isVisible()
                and self.colorbar.sceneBoundingRect().contains(self.graphics.mapToScene(event.position().toPoint()))):
            if event.type()==E.MouseButtonDblClick and event.button()==QtCore.Qt.MouseButton.LeftButton:
                self.edit_levels()
                return True
            return False
        if (getattr(self,'crop_mode',None) is not None and self.crop_mode.isChecked()
                and source is self.graphics.viewport() and self.current_image is not None):
            kind=event.type()
            E=QtCore.QEvent.Type
            if kind in (E.MouseButtonPress,E.MouseMove,E.MouseButtonRelease):
                if kind==E.MouseButtonPress and event.button()==QtCore.Qt.MouseButton.RightButton:
                    self.crop_mode.setChecked(False)
                    return True
                if kind!=E.MouseMove and event.button()!=QtCore.Qt.MouseButton.LeftButton:
                    return False
                pt=self.image_item.mapFromScene(self.graphics.mapToScene(event.position().toPoint()))
                h,w=self.current_image.shape[:2]
                x,y=int(np.floor(pt.x())),int(np.floor(pt.y()))
                if kind==E.MouseButtonPress:
                    self.clear_crop()
                    if 0<=x<w and 0<=y<h:
                        self.crop_start=(x,y)
                if self.crop_start is None:
                    return kind!=E.MouseMove
                a,b=self.crop_start
                x0,x1=sorted((a,max(0,min(w-1,x))))
                y0,y1=sorted((b,max(0,min(h-1,y))))
                dx,dy=x1-x0+1,y1-y0+1
                self.crop_rect.setRect(x0,y0,dx,dy)
                self.crop_rect.show()
                self.crop_apply.setText(f'应用 ROI {dx}×{dy}')
                if kind==E.MouseButtonRelease:
                    self.crop_start=None
                    if min(dx,dy)>=2:
                        self.crop_bounds=(x0,y0,dx,dy)
                        self.crop_apply.setEnabled(True)
                    else:
                        self.clear_crop()
                return True
        return super().eventFilter(source,event)

    def refresh_overlay(self, *_):
        if self.overlay_check.isChecked() and self.last_overlay is not None:
            workbench.draw(self,*self.last_overlay)
        else:
            workbench.draw(self,None,0,None)

    def _drag_levels(self,bar):
        # Leave the bar's drag anchor intact until the mouse is released.
        self.auto_levels_check.setChecked(False)
        self.levels=tuple(map(float,bar.levels()))
        self.image_item.setLevels(self.levels)

    def edit_levels(self):
        if self.levels is None or self.current_image.ndim!=2:
            return
        from PyQt6.QtWidgets import QFormLayout
        dialog=QDialog(self)
        dialog.setWindowTitle('色标范围 · 像素值')
        form=QFormLayout(dialog)
        low,high=QDoubleSpinBox(),QDoubleSpinBox()
        for title,box,value in zip(('下限','上限'),(low,high),self.levels):
            box.setDecimals(3)
            box.setRange(-1e10,1e10)
            box.setValue(value)
            box.setMinimumWidth(150)
            form.addRow(title,box)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        form.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        def validate(*_):
            buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(high.value()>low.value())
        low.valueChanged.connect(validate)
        high.valueChanged.connect(validate)
        validate()
        low.selectAll()
        if dialog.exec():
            self.colorbar.setLevels((low.value(),high.value()))
            self._drag_levels(self.colorbar)
        dialog.deleteLater()

    def _auto_contrast(self, checked):
        if checked and self.current_image is not None and self.current_image.ndim==2:
            self.levels=self._estimate_levels(self.current_image)
            self.frames_since_level_update=0
            self.image_item.setLevels(self.levels)
            self.colorbar.setLevels(self.levels)

    def set_image(self, image: np.ndarray):
        resized = self.current_image is None or self.current_image.shape != image.shape
        self.current_image = image
        if image.ndim == 3:
            self.colorbar.hide()
            self.range_button.setEnabled(False)
            self.image_item.setLookupTable(None)
            self.image_item.setImage(image, autoLevels=False)
            self.frames_since_level_update += 1
            if resized:
                self.apply_direction()
            return
        if not self.colorbar.isVisible():
            self.colorbar.show()
            self.range_button.setEnabled(True)
        if self.levels is None or (self.auto_levels_check.isChecked() and (resized or self.frames_since_level_update >= 30)):
            self.levels = self._estimate_levels(image)
            self.colorbar.setLevels(self.levels)
            self.frames_since_level_update = 0
        self.frames_since_level_update += 1
        self.image_item.setImage(image, autoLevels=False, levels=self.levels, lut=self.current_lut)
        if resized:
            self.apply_direction()

    def set_atom_state(self, text: str):
        self.atom_state_label.setText(text.splitlines()[0] if text else "")
        self.atom_state_label.setToolTip(text)

    def auto_range(self):
        self.view.autoRange()

    def _set_color_map(self, name: str):
        if name=="gray":
            cmap=self.gray_map
        elif name=="thermal":
            cmap=pg.ColorMap([0.,.25,.5,.75,1.],[(0,0,0),(65,0,128),(210,25,38),(255,167,0),(255,255,240)])
        else:
            cmap=pg.colormap.get(name)
        self.current_lut=None if name=="gray" else cmap.getLookupTable(0.,1.,256)
        self.colorbar.setColorMap(cmap)
        if self.current_image is not None and self.current_image.ndim==2:
            self.image_item.setLookupTable(self.current_lut)
            self.image_item.update()

    def _mouse_moved(self, event):
        if self.current_image is None:
            return
        scene_pos = event[0]
        if not self.image_item.sceneBoundingRect().contains(scene_pos):
            return
        image_pos = self.image_item.mapFromScene(scene_pos)
        x = int(np.floor(image_pos.x()))
        y = int(np.floor(image_pos.y()))
        height, width = self.current_image.shape[:2]
        if 0 <= x < width and 0 <= y < height:
            value = self.current_image[y, x]
            self.pixel_label.setText(f"原图 x: {x}  y: {y}  value: {value}")

    @staticmethod
    def _make_default_image(width=1920, height=1200):
        yy, xx = np.mgrid[0:height, 0:width]
        bg = np.zeros((height, width, 3), dtype=np.float32)
        bg[..., 0] = 18 + 10 * (xx / width) + 5 * (yy / height)
        bg[..., 1] = 24 + 12 * (xx / width) + 7 * (yy / height)
        bg[..., 2] = 31 + 18 * (xx / width) + 12 * (yy / height)

        rng = np.random.default_rng(20260818)
        bg += rng.normal(0, 2.2, bg.shape)
        vignette = np.sqrt(((xx - width * 0.50) / (width * 0.82)) ** 2 + ((yy - height * 0.50) / (height * 0.74)) ** 2)
        bg -= np.clip(vignette - 0.18, 0, 1)[..., None] * 36

        left, top = int(width * 0.18), int(height * 0.15)
        right, bottom = int(width * 0.82), int(height * 0.85)
        panel = (xx > left) & (xx < right) & (yy > top) & (yy < bottom)
        bg[panel] += np.array([5, 11, 16], dtype=np.float32)
        edge = np.minimum.reduce([np.abs(xx - left), np.abs(xx - right), np.abs(yy - top), np.abs(yy - bottom)]).astype(np.float32)
        edge_glow = np.exp(-(np.maximum(edge, 0) ** 2) / 2200) * panel
        bg[..., 0] += edge_glow * 10
        bg[..., 1] += edge_glow * 32
        bg[..., 2] += edge_glow * 46

        grid = ((np.mod(xx - left, 96) < 1.3) & panel) | ((np.mod(yy - top, 96) < 1.3) & panel)
        bg[grid] += np.array([9, 34, 47], dtype=np.float32)

        cross_x, cross_y = width * 0.50, height * 0.50
        cross = ((np.abs(xx - cross_x) < 0.8) & panel) | ((np.abs(yy - cross_y) < 0.8) & panel)
        bg[cross] += np.array([5, 24, 31], dtype=np.float32)

        center_x, center_y = width * 0.50, height * 0.50
        spacing = width * 0.064
        loaded_sites = {
            (0, 0), (0, 1), (0, 3),
            (1, 0), (1, 2), (1, 4),
            (2, 1), (2, 2), (2, 3),
            (3, 0), (3, 2), (3, 4),
            (4, 1), (4, 3), (4, 4),
        }
        for row in range(5):
            for col in range(5):
                x = center_x + (col - 2) * spacing + (row - 2) * 16
                y = center_y + (row - 2) * spacing * 0.78
                active = (row, col) in loaded_sites
                intensity = 1.0 if active else 0.28
                radius = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
                halo = np.exp(-(radius ** 2) / 3900)
                glow = np.exp(-(radius ** 2) / 780)
                core = np.exp(-(radius ** 2) / 72)
                if active:
                    bg[..., 0] += halo * 16 + glow * 55 + core * 210
                    bg[..., 1] += halo * 95 + glow * 170 + core * 245
                    bg[..., 2] += halo * 132 + glow * 230 + core * 165
                else:
                    bg[..., 0] += halo * 5 + glow * 14 + core * 38
                    bg[..., 1] += halo * 14 + glow * 31 + core * 54
                    bg[..., 2] += halo * 22 + glow * 49 + core * 72
                ring = np.abs(radius - 25) < 1.4
                bg[ring] += np.array([28, 80, 100], dtype=np.float32) * intensity

        return np.clip(bg, 0, 255).astype(np.uint8)

    @staticmethod
    def _estimate_levels(image: np.ndarray):
        sample = image[:: max(1, image.shape[0] // 512), :: max(1, image.shape[1] // 512)]
        low, high = np.percentile(sample, (0.5, 99.7))
        if high <= low:
            high = low + 1
        return float(low), float(high)


class MainWin(QMainWindow, Ui_MainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setupUi(self)

        self.bound_geometry=None
        self.cam = None
        self.ConfigFile = ConfigParser(interpolation=None)
        self.ConfigFile.read(config_path(), encoding="utf8")
        self._ensure_config_defaults()
        self.last_folder = ""
        self._pending_outputs = None
        self.rois = None
        self.analyzer = None
        self.acq_thread = None
        self.save_thread = None
        self.sender = Publisher()
        self.site_limits = None
        self.active = False
        self.snap_only = False
        self.error = ""
        self.closing = False
        self.var_values = []
        self.scpi_device = None
        self.scpi_job = None
        self.scpi_manager = None
        self.last_image = None
        self.pending_crop=None
        self.frame_geometry=None

        self.image_display = RealtimeImageDisplay(self)
        self.import_settings_pushButton = QPushButton("导入设置")
        self.live_pushButton = QPushButton("实时预览")
        self.camera_backend_comboBox = QComboBox()
        self.camera_backend_comboBox.addItems(["PVCAM", "Tucsen"])
        self._build_modern_layout()

        self.camsetAct = QAction(QIcon(resource_path("setting.png")), "相机设置", self)
        self.findatomAct = QAction(QIcon(resource_path("pos.png")), "原子寻峰", self)
        self.camsetAct.triggered.connect(self.open_setting_win)
        self.findatomAct.triggered.connect(self.open_find_atom_win)
        self.toolbar = self.addToolBar("tools")
        self.toolbar.addAction(self.camsetAct)
        self.toolbar.addAction(self.findatomAct)
        from PyQt6.QtGui import QPixmap, QPainter, QColor, QPen
        chart=QPixmap(64,64)
        chart.fill(QtCore.Qt.GlobalColor.transparent)
        pen=QPainter(chart)
        pen.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen.setPen(QPen(QColor('#254e79'),5))
        pen.drawLine(7,8,7,55)
        pen.drawLine(7,55,58,55)
        pen.setPen(QPen(QColor('#0078d4'),5))
        for x,y,u,v in [(15,43,28,25),(28,25,40,35),(40,35,55,11)]:
            pen.drawLine(x,y,u,v)
        pen.setPen(QPen(QColor('#008577'),9))
        for x,y in [(15,43),(28,25),(40,35),(55,11)]:
            pen.drawPoint(x,y)
        pen.end()
        self.analysisAct=self.monitor.toggleViewAction()
        self.analysisAct.setText("实时分析")
        self.analysisAct.setIcon(QIcon(chart))
        self.analysisAct.setToolTip("显示或收起当前实验的实时分析")
        self.toolbar.addAction(self.analysisAct)
        self.toolbar.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toolbar.addSeparator()
        self.sharing = QCheckBox("共享内存")
        self.sharing.setToolTip("仅在每个 Shot 的首帧写入 25 位占据并通知 AODStudio，单帧拍照不发布。兼容 X0 和软件事件，不触发板卡。")
        self.address = QLineEdit(self.ConfigFile.get("AOD","address",fallback=DEFAULT))
        self.address.setMaximumWidth(260)
        self.address.setMinimumWidth(145)
        self.offset = QSpinBox()
        self.offset.setRange(0, 16777216)
        self.offset.setValue(self.ConfigFile.getint("AOD","offset",fallback=0))
        self.address.setToolTip("Windows 映射名，修改后点应用")
        self.apply_address = QPushButton("应用地址")
        self.link_state = QLabel("  已关闭")
        for w in (self.sharing, self.address, QLabel("  字节偏移 "), self.offset, self.apply_address, self.link_state):
            self.toolbar.addWidget(w)
        self.sharing.toggled.connect(self.apply_link)
        self.apply_address.clicked.connect(self.apply_link)
        self.address.returnPressed.connect(self.apply_link)
        self.address.textEdited.connect(self.link_edited)
        self.offset.valueChanged.connect(self.link_edited)
        self.rearrange_checkBox.toggled.connect(self.invalidate)
        self.use_sites.toggled.connect(self.toggle_limits)
        self.edit_sites.clicked.connect(self.edit_thresholds)
        self.photon_count_threshold_lineEdit.textChanged.connect(self.invalidate)
        self.acqpercycle_lineEdit.textChanged.connect(self.invalidate)
        self.sharing.setChecked(self.ConfigFile.getboolean("AOD","enabled",fallback=False))

        self.connect_pb.clicked.connect(self.ConnectCamera)
        self.disconnect_pushButton.clicked.connect(self.Disconnect)
        self.resetroi_pushButton.clicked.connect(self.resetroi)
        self.setroi_pushButton.clicked.connect(self.setROI)
        self.image_display.crop_apply.clicked.connect(self.apply_drawn_roi)
        self.snap_pushButton.clicked.connect(self.snap_frame)
        self.seq_pushButton.clicked.connect(self.start_sequence_acquisition)
        self.live_pushButton.clicked.connect(self.start_live_acquisition)
        self.abort_pushButton.clicked.connect(self.abort_acq)
        self.expo_lineEdit.editingFinished.connect(self.setExpoTime)
        self.gap_pushButton.clicked.connect(self.open_find_atom_win)
        self.loadsettings_pushButton.clicked.connect(self.load_default_settings)
        self.browse_toolButton.clicked.connect(self.select_folder)
        self.saveROI_pushButton.clicked.connect(self.saveCameraRoi)
        self.open_varlist_pushButton.clicked.connect(self.open_var_list)
        self.Cfg_pushButton.clicked.connect(self.open_config)
        self.import_settings_pushButton.clicked.connect(self.import_settings)
        self.SCPI_pushButton.clicked.connect(self.ConnectSCPI)
        self.scpi_edit.clicked.connect(self.edit_scpi)
        self.scpi_list.currentIndexChanged.connect(self.select_scpi)
        self.SCPI_checkBox.toggled.connect(self.enable_scpi_scan)
        self.varlist_checkBox.toggled.connect(self.sync_scpi)
        self.camera_backend_comboBox.currentTextChanged.connect(self._save_camera_backend)

        self.initialize()
        self.options.apply()

    def invalidate(self, *_):
        try:
            self.sender.invalidate()
        except (OSError, TimeoutError) as exc:
            self.link_state.setText("  事件异常")
            self.statusbar.showMessage(str(exc))
            return
        if self.sender.mem is not None:
            self.link_state.setText("  等待占据数据" if self.rearrange_checkBox.isChecked() else ("  请开启原子分析" if self.has_sites() else "  仅采图，不发布占据"))

    def auto_link(self,on):
        try:
            self.link.enable(on)
            if not self.active:self._set_acquiring_ui(False)
        except Exception as exc:
            self.auto_aod.blockSignals(True)
            self.auto_aod.setChecked(False)
            self.auto_aod.blockSignals(False)
            self.link.path=None
            if not self.active:self._set_acquiring_ui(False)
            self.auto_status.setText('AOD · '+str(exc))
            self.statusbar.showMessage(str(exc))
    def poll_link(self):
        try:self.link.tick()
        except Exception as exc:
            if self.active:
                self.abort_acq()
                self.report_error("联动通信失败 "+str(exc))
            self.auto_aod.setChecked(False)
            self.statusbar.showMessage('自动联动异常 · '+str(exc))

    def link_edited(self, *_):
        if self.sharing.isChecked():
            self.link_state.setText("  修改未应用")

    def apply_link(self, *_):
        name = self.address.text().strip()
        try:
            if self.sharing.isChecked():
                self.sender.open(name,self.offset.value())
                self.rearrange_checkBox.setChecked(self.has_sites())
                self.invalidate()
            else:
                self.sender.close()
                self.link_state.setText("  已关闭")
            self.ConfigFile["AOD"] = dict(address=name or DEFAULT, offset=str(self.offset.value()), enabled=str(self.sharing.isChecked()))
            with config_path().open("w",encoding="utf8") as f:
                self.ConfigFile.write(f)
        except Exception as exc:
            self.sender.close()
            self.sharing.blockSignals(True)
            self.sharing.setChecked(False)
            self.sharing.blockSignals(False)
            self.link_state.setText("  未连接")
            self.statusbar.showMessage(str(exc))

    def _build_modern_layout(self):
        self.setWindowTitle("PyBSI  |  AOD 工作台")
        self.setStyleSheet("QLabel#AppTitle{font-size:18px; font-weight:600; color:#005a9e} QGroupBox{font-weight:600} QGroupBox QWidget{font-weight:400}")
        self.snap_pushButton.setText("单帧")
        self.expo_label.setText("曝光 (ms)")
        self.label_2.setText("左上角")
        self.label_3.setText("右下角")
        self.setroi_pushButton.setText("设置")
        self.resetroi_pushButton.setText("全幅")
        self.open_varlist_pushButton.setText("VarList.txt")
        self.resize(1180, 720)
        self.setMinimumSize(780, 500)

        old_frames = [self.line, self.line_2, self.verticalLayoutWidget]
        for widget in old_frames:
            widget.hide()

        self.atom_state_label = self.image_display.atom_state_label

        connection_card = self._make_card("相机")
        connection_grid = QGridLayout(connection_card)
        connection_grid.setContentsMargins(5, 10, 5, 4)
        connection_grid.setHorizontalSpacing(6)
        connection_grid.setVerticalSpacing(2)
        self.label.hide()
        self.version_label.hide()
        connection_grid.addWidget(self.camera_backend_comboBox,0,0)
        connection_grid.addWidget(self.connect_pb,0,1)
        connection_grid.addWidget(self.disconnect_pushButton,0,2)
        self.connect_bar.setMaximumHeight(5)
        self.connect_bar.setTextVisible(False)
        connection_grid.addWidget(self.connect_bar,1,0,1,3)

        acquisition_card = self._make_card("采集")
        acquisition_grid = QGridLayout(acquisition_card)
        acquisition_grid.setContentsMargins(5, 10, 5, 4)
        acquisition_grid.setHorizontalSpacing(6)
        acquisition_grid.setVerticalSpacing(2)
        acquisition_grid.addWidget(self.snap_pushButton,0,0,1,2)
        acquisition_grid.addWidget(self.seq_pushButton,0,2,1,2)
        acquisition_grid.addWidget(self.live_pushButton,1,0,1,2)
        acquisition_grid.addWidget(self.abort_pushButton,1,2,1,2)
        acquisition_grid.addWidget(self.expo_label,2,0)
        acquisition_grid.addWidget(self.expo_lineEdit,2,1)
        acquisition_grid.addWidget(self.acqno_label,2,2)
        acquisition_grid.addWidget(self.acqno_lineEdit,2,3)
        self.manual_value=QLineEdit()
        self.manual_value.setPlaceholderText("本次值，如 -2.5")
        self.manual_start=QPushButton("采集此值")
        self.manual_start.setAutoDefault(False)
        self.manual_start.clicked.connect(lambda: self.start_capture(False,manual=True))
        for widget in (self.manual_value,self.manual_start):
            widget.setToolTip("手动调好设备后点击，只采上方指定帧数。跳过 VarList 和 SCPI，沿用当前触发和保存设置。")
        acquisition_grid.addWidget(QLabel("手动变量"),3,0)
        acquisition_grid.addWidget(self.manual_value,3,1,1,2)
        acquisition_grid.addWidget(self.manual_start,3,3)
        self.binning_label.hide()
        self.binning_comboBox.hide()
        self.live_pushButton.setToolTip('沿用相机当前触发模式。外触发时请提供外部时序。')
        self.rotateimg_checkBox.hide()

        self.capture_mode=QComboBox()
        self.capture_mode.addItems(["自动","循环","整组"])
        self.capture_mode.setToolTip("PVCAM 序列：自动按每次启动的帧数和 ROI 大小选择。循环不改变触发方式，检测到跳帧会停止。")
        self.ring_size=QSpinBox()
        self.ring_size.setRange(4,256)
        self.ring_size.setValue(64)
        self.ring_size.setToolTip("PVCAM 循环序列缓冲帧数上限，按 256 MiB 预算自动缩减。驱动可能只返回最新帧。")
        acquisition_grid.addWidget(QLabel("序列模式"),4,0)
        acquisition_grid.addWidget(self.capture_mode,4,1)
        acquisition_grid.addWidget(QLabel("循环帧数"),4,2)
        acquisition_grid.addWidget(self.ring_size,4,3)
        self.sequence_edge=QCheckBox("逐帧外触发")
        self.sequence_edge.setChecked(True)
        self.sequence_edge.setToolTip("PVCAM 手动序列使用 Edge Trigger，每帧一个脉冲。取消后沿用相机设置。单帧、Live 和 AOD 不受此项影响。")
        self.frame_wait=QSpinBox()
        self.frame_wait.setRange(0,86400)
        self.frame_wait.setSuffix(" s")
        self.frame_wait.setSpecialValueText("不限")
        self.frame_wait.setValue(30)
        self.frame_wait.setToolTip("仅 PVCAM 手动序列。首帧不限时，此后从每次开始等帧计时。0 为不限，驱动约每 5 秒检查一次。")
        acquisition_grid.addWidget(self.sequence_edge,5,0,1,2)
        acquisition_grid.addWidget(QLabel("帧间超时"),5,2)
        acquisition_grid.addWidget(self.frame_wait,5,3)

        save_card = self._make_card("数据保存")
        save_grid = QGridLayout(save_card)
        save_grid.setContentsMargins(5, 10, 5, 4)
        save_grid.setHorizontalSpacing(6)
        save_grid.setVerticalSpacing(2)
        self.link=scan_link.CameraLink(self)
        self.auto_aod=QCheckBox('AOD 自动联动')
        self.auto_aod.setToolTip('仅外部边沿触发。允许同机工作台自动设置帧数、启用逐帧保存并启动序列。请等工作台提示再启动时序。')
        self.auto_aod.toggled.connect(self.auto_link)
        save_grid.addWidget(self.auto_aod,0,2)
        self.auto_status=QLabel("AOD · 未启用")
        self.auto_status.setWordWrap(True)
        self.auto_status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        save_grid.addWidget(self.auto_status,5,0,1,3)
        self.link_timer=QTimer(self)
        self.link_timer.timeout.connect(self.poll_link)
        self.link_timer.start(150)
        save_grid.addWidget(self.save_checkBox, 0, 0)
        save_grid.addWidget(self.varlist_checkBox, 0, 1)
        self.raw_output = QCheckBox("原图 TIFF")
        self.raw_output.setChecked(True)
        self.count_output = QCheckBox("ROI 总 count")
        self.bit_output = QCheckBox("占据 0/1")
        self.outputs = (self.raw_output, self.count_output, self.bit_output)
        for col, box in enumerate(self.outputs):
            save_grid.addWidget(box, 1, col)
            box.toggled.connect(self.sync_outputs)
        self.save_checkBox.toggled.connect(self.sync_outputs)
        self.analysis_only_first = QCheckBox("逐点数据仅保存每周期首帧")
        self.analysis_only_first.setChecked(True)
        save_grid.addWidget(self.analysis_only_first, 2, 0, 1, 3)
        self.savepath_label.hide()
        self.savepath_lineEdit.setPlaceholderText("保存目录")
        save_grid.addWidget(self.savepath_lineEdit,3,0,1,2)
        save_grid.addWidget(self.browse_toolButton,3,2)
        save_grid.addWidget(self.open_varlist_pushButton,4,0)
        save_grid.addWidget(self.Cfg_pushButton,4,1)
        save_grid.addWidget(self.import_settings_pushButton,4,2)

        roi_card = self._make_card("相机 ROI")
        roi_grid = QGridLayout(roi_card)
        roi_grid.setContentsMargins(5, 10, 5, 4)
        roi_grid.setHorizontalSpacing(6)
        roi_grid.setVerticalSpacing(2)
        roi_grid.addWidget(self.label_2, 0, 0)
        roi_grid.addWidget(self.roi11_lineEdit, 0, 1)
        roi_grid.addWidget(self.roi12_lineEdit, 0, 2)
        roi_grid.addWidget(self.label_3, 1, 0)
        roi_grid.addWidget(self.roi21_lineEdit, 1, 1)
        roi_grid.addWidget(self.roi22_lineEdit, 1, 2)
        roi_grid.addWidget(self.resetroi_pushButton, 2, 0)
        roi_grid.addWidget(self.setroi_pushButton, 2, 1, 1, 2)
        roi_grid.addWidget(self.saveROI_pushButton, 3, 0)
        roi_grid.addWidget(self.loadsettings_pushButton, 3, 1, 1, 2)

        atom_card = self._make_card("原子分析")
        atom_grid = QGridLayout(atom_card)
        atom_grid.setContentsMargins(5, 10, 5, 4)
        atom_grid.setHorizontalSpacing(6)
        atom_grid.setVerticalSpacing(2)
        atom_grid.addWidget(self.gap_pushButton, 0, 0, 1, 2)
        show_roi = QPushButton("查看坐标")
        show_roi.clicked.connect(self.printrois)
        atom_grid.addWidget(show_roi, 0, 2)
        atom_grid.addWidget(self.rearrange_checkBox, 1, 0, 1, 3)
        atom_grid.addWidget(self.acqpercycle_label, 2, 0, 1, 2)
        atom_grid.addWidget(self.acqpercycle_lineEdit, 2, 2)
        atom_grid.addWidget(self.acqpercycle_label_2, 3, 0, 1, 2)
        atom_grid.addWidget(self.photon_count_threshold_lineEdit, 3, 2)

        atom_grid.addWidget(QLabel("积分窗口"),4,0)
        self.square_label = QLabel()
        self.square_label.setToolTip("在原子寻峰窗口修改积分边长")
        atom_grid.addWidget(self.square_label,4,1,1,2)
        self.use_sites = QCheckBox("逐点阈值")
        self.edit_sites = QPushButton("编辑各点阈值…")
        atom_grid.addWidget(self.use_sites, 5, 0)
        atom_grid.addWidget(self.edit_sites, 5, 1, 1, 2)
        self.limit_info = QLabel("全局阈值")
        self.limit_info.setWordWrap(True)
        atom_grid.addWidget(self.limit_info, 6, 0, 1, 3)

        scpi_card = self._make_card("SCPI")
        scpi_grid = QGridLayout(scpi_card)
        scpi_grid.setContentsMargins(5, 10, 5, 4)
        scpi_grid.setHorizontalSpacing(6)
        scpi_grid.setVerticalSpacing(2)
        self.scpi_list=QComboBox()
        self.scpi_list.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.scpi_list.setMinimumContentsLength(10)
        self.scpi_edit=QPushButton("设备设置…")
        self.scpi_address=QLabel()
        self.scpi_address.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.scpi_address.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.SCPI_pushButton.setText("连接")
        self.SCPI_label.setText("未连接")
        self.SCPIcmd_label.clear()
        for field in (self.SCPI_label,self.SCPIcmd_label):
            field.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            field.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.scpi_channel=QComboBox()
        self.scpi_channel.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.scpi_channel.setMinimumContentsLength(5)
        self.scpi_channel.currentIndexChanged.connect(self.select_channel)
        self.scpi_list.setMinimumContentsLength(5)
        scpi_grid.addWidget(self.scpi_list,0,0)
        scpi_grid.addWidget(self.scpi_channel,0,1)
        scpi_grid.addWidget(self.scpi_edit,0,2)
        scpi_grid.addWidget(self.scpi_address,1,0,1,3)
        scpi_grid.addWidget(self.SCPI_pushButton,2,0)
        scpi_grid.addWidget(self.SCPI_checkBox,2,1,1,2)
        manual=QHBoxLayout()
        manual.setSpacing(3)
        self.scpi_units=QComboBox()
        self.scpi_units.addItems(["仪器值","变量值"])
        self.scpi_units.setToolTip("仪器值直接写入。变量值按 VarList 的倍率和偏移换算。回读始终为仪器值。")
        self.scpi_input=QLineEdit()
        self.scpi_input.setPlaceholderText("设定值")
        self.scpi_input.setMinimumWidth(48)
        self.scpi_input.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.scpi_set=QPushButton("设置")
        self.scpi_query=QPushButton("查询")
        for button in (self.scpi_set,self.scpi_query):
            button.setFixedWidth(button.fontMetrics().horizontalAdvance(button.text())+22)
        self.scpi_set.setToolTip("写入后按设备配置回读校验")
        self.scpi_query.setToolTip("只查询当前仪器值，不写入")
        self.manual_unit=QComboBox()
        self.manual_unit.currentIndexChanged.connect(self.change_manual_unit)
        self.previous_unit=''
        self.last_readback=None
        self.scpi_units.currentIndexChanged.connect(self.change_input_mode)
        self.scpi_set.clicked.connect(lambda:self.manual_scpi(True))
        self.scpi_query.clicked.connect(lambda:self.manual_scpi(False))
        for widget in (self.scpi_input,self.manual_unit,self.scpi_set,self.scpi_query):
            manual.addWidget(widget,1 if widget is self.scpi_input else 0)
        scpi_grid.addLayout(manual,3,0,1,3)
        self.scpi_step=QLineEdit()
        self.scpi_step.setMinimumWidth(48)
        self.scpi_step.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.scpi_step.setToolTip("从当前回读增减。变量值模式按 VarList 单位和倍率换算，负倍率时仪器变化方向相反。")
        self.step_unit=QLabel()
        self.scpi_minus=QPushButton("−")
        self.scpi_plus=QPushButton("+")
        self.scpi_minus.clicked.connect(lambda:self.manual_scpi(True,-1))
        self.scpi_plus.clicked.connect(lambda:self.manual_scpi(True,1))
        stepbar=QHBoxLayout()
        stepbar.setSpacing(3)
        self.scpi_plus.setFixedWidth(34)
        self.scpi_minus.setFixedWidth(34)
        self.scpi_units.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for item in [self.scpi_units,QLabel('步长'),self.scpi_step,self.step_unit,self.scpi_minus,self.scpi_plus]:
            stepbar.addWidget(item,1 if item is self.scpi_step else 0)
        scpi_grid.addLayout(stepbar,4,0,1,3)
        scpi_grid.addWidget(self.SCPI_label,5,0,1,3)
        scpi_grid.addWidget(self.SCPIcmd_label,6,0,1,3)

        self.msg_label.setWordWrap(True)
        self.msg_label.setText("")

        left_panel = QWidget()
        left_panel.setObjectName("LeftPanel")
        left_panel.setMinimumWidth(250)
        left_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(4,2,4,2)
        left_layout.setSpacing(2)
        left_layout.addWidget(connection_card)
        left_layout.addWidget(acquisition_card)
        self.controls_tabs = QTabWidget()
        self.options=workbench.Options(self)
        experiment_card=self._make_card("实验与统计")
        experiment_layout=QVBoxLayout(experiment_card)
        experiment_layout.setContentsMargins(1,10,1,1)
        experiment_layout.addWidget(self.options)
        for name, cards in [("保存与 SCPI",(save_card,scpi_card,experiment_card)),("ROI 与原子",(roi_card,atom_card))]:
            pane = QWidget()
            stack = QVBoxLayout(pane)
            stack.setContentsMargins(3,3,3,3)
            stack.setSpacing(2)
            for card in cards:
                stack.addWidget(card)
            stack.addStretch()
            self.controls_tabs.addTab(pane,name)
        self.controls_tabs.setSizePolicy(QSizePolicy.Policy.Preferred,QSizePolicy.Policy.Minimum)
        self.options.overlay.toggled.connect(self.image_display.overlay_check.setChecked)
        self.image_display.overlay_check.toggled.connect(self.options.overlay.setChecked)
        self.options.open.clicked.connect(lambda:os.startfile(str(self.last_root)))
        self.last_root=None
        left_layout.addWidget(self.controls_tabs)
        left_layout.addWidget(self.msg_label)
        left_layout.addStretch(1)

        left_scroll = QScrollArea()
        left_scroll.setObjectName("LeftScroll")
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setWidget(left_panel)
        left_scroll.setMinimumWidth(324)
        left_scroll.setMaximumWidth(420)
        left_scroll.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        image_card = self._make_card("实时图像")
        image_card.setMinimumSize(360, 280)
        image_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        image_layout = QVBoxLayout(image_card)
        image_layout.setContentsMargins(8, 14, 8, 8)
        from PyQt6.QtWidgets import QProgressBar
        from realtime_analysis import Monitor
        self.monitor = Monitor(self)

        self.sequence_strip=QWidget()
        row=QHBoxLayout(self.sequence_strip)
        row.setContentsMargins(0,0,0,0)
        row.setSpacing(8)
        self.sequence_value=QLabel()
        self.sequence_value.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.sequence_value.setStyleSheet('color:#005a9e;font-weight:600')
        self.sequence_position=QLabel()
        self.sequence_bar=QProgressBar()
        self.sequence_bar.setMinimumWidth(110)
        self.sequence_bar.setFixedHeight(20)
        self.sequence_bar.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.sequence_bar.setStyleSheet('QProgressBar{border:1px solid #a0b2c1;border-radius:3px;background:#f5f8fb;color:#112c41} QProgressBar::chunk{background:#95d1fa}')
        row.addWidget(self.sequence_value)
        row.addWidget(self.sequence_position)
        row.addWidget(self.sequence_bar,1)
        self.sequence_strip.hide()
        self.sequence_timer=QTimer(self)
        self.sequence_timer.setInterval(80)
        self.sequence_timer.timeout.connect(self.refresh_sequence)
        image_layout.addWidget(self.sequence_strip)
        image_layout.addWidget(self.image_display)

        splitter = QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.setObjectName("MainSplitter")
        sidebar=QWidget()
        sidebar.setMinimumWidth(324)
        sidebar.setMaximumWidth(420)
        side_layout=QVBoxLayout(sidebar)
        side_layout.setContentsMargins(0,0,0,0)
        side_layout.setSpacing(2)
        side_layout.addWidget(left_scroll,1)
        self.temperature_label=QLabel("相机温度  ·  未连接")
        self.temperature_label.setStyleSheet("QLabel {background:#eef5fb;color:#145085;border:1px solid #cfdfed;padding:4px 8px;font-weight:600;}")
        side_layout.addWidget(self.temperature_label)
        self.last_temperature=None
        self.temperature_timer=QTimer(self)
        self.temperature_timer.setInterval(60000)
        self.temperature_timer.timeout.connect(self.refresh_temperature)
        splitter.addWidget(sidebar)
        splitter.addWidget(image_card)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([340, 840])

        root_layout = QHBoxLayout(self.centralwidget)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(0)
        root_layout.addWidget(splitter)

        for line_edit in [
            self.expo_lineEdit,
            self.acqno_lineEdit,
            self.roi11_lineEdit,
            self.roi12_lineEdit,
            self.roi21_lineEdit,
            self.roi22_lineEdit,
            self.acqpercycle_lineEdit,
            self.photon_count_threshold_lineEdit,
        ]:
            line_edit.setMinimumHeight(24)
            line_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.savepath_lineEdit.setMinimumHeight(24)
        self.version_label.setWordWrap(True)
        self.SCPI_label.setWordWrap(True)
        self.SCPIcmd_label.setWordWrap(True)
        self.connect_pb.setText("连接")
        self.disconnect_pushButton.setText("断开")
        self.save_checkBox.setText("启用保存")
        self.save_checkBox.setToolTip("勾选后按下方选择写入文件，单帧和 Live 各用独立目录")
        self.varlist_checkBox.setText("VarList")
        self.rearrange_checkBox.setText("开启原子分析")
        self.SCPI_checkBox.setText("启用 VarList 联动")
        self.seq_pushButton.setText("序列采集")
        self.live_pushButton.setText("Live 实时预览")
        self.abort_pushButton.setText("停止")
        self.gap_pushButton.setText("原子寻峰与编号")
        self.saveROI_pushButton.setText("保存 ROI")
        self.loadsettings_pushButton.setText("载入默认设置")
        self.Cfg_pushButton.setText("CONFIG.ini")
        self.import_settings_pushButton.setText("导入设置")
        self.acqno_label.setText("帧数")
        self.acqpercycle_label.setText("每周期帧数")
        self.acqpercycle_label_2.setText("积分阈值")
        self.savepath_label.setText("保存目录")

        for button in [
            self.connect_pb,
            self.disconnect_pushButton,
            self.snap_pushButton,
            self.seq_pushButton,
            self.live_pushButton,
            self.abort_pushButton,
            self.resetroi_pushButton,
            self.setroi_pushButton,
            self.saveROI_pushButton,
            self.loadsettings_pushButton,
            self.gap_pushButton,
            self.open_varlist_pushButton,
            self.Cfg_pushButton,
            self.SCPI_pushButton,
        ]:
            button.setMinimumHeight(24)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def _make_card(self, title: str) -> QGroupBox:
        card = QGroupBox(title)
        card.setObjectName("Card")
        return card

    def initialize(self):
        self.connect_bar.setValue(0)
        self.connect_pb.setEnabled(True)
        self.camera_backend_comboBox.setEnabled(True)
        self.disconnect_pushButton.setEnabled(False)
        self.loadsettings_pushButton.setEnabled(False)
        self.toolbar.setEnabled(True)
        self.camsetAct.setEnabled(False)
        self.findatomAct.setEnabled(True)
        self.snap_pushButton.setEnabled(False)
        self.seq_pushButton.setEnabled(False)
        self.manual_start.setEnabled(False)
        self.live_pushButton.setEnabled(False)
        self.abort_pushButton.setEnabled(False)
        self.resetroi_pushButton.setEnabled(False)
        self.setroi_pushButton.setEnabled(False)
        self.image_display.crop_mode.setChecked(False)
        self.image_display.crop_mode.setEnabled(False)
        self.last_image=None
        self.disconnect_scpi()
        self._load_config_state()
        self.sync_outputs()

    def _ensure_config_defaults(self):
        defaults = {
            "Camera_Default_Settings": {
                "Camera_backend": "PVCAM",
                "Tucsen_SDK_Path": r"C:\Program Files\Tucsen\TUCamSDK V3 Beta",
                "Tucsen_Device_Index": "0",
                "ROIx1": "1",
                "ROIy1": "1",
                "ROIx2": "2048",
                "ROIy2": "2048",
                "Exposure_Time": "23",
                "last_save_folder": str(Path.home() / "PyBSI-Data"),
            },
            "Atom_position": {
                "Last_Data_Folder": "",
                "Number_trap": "20",
                "Number_per_cycle": "3",
                "Atom_ROI": "",
                "Array_mode": "1D list",
                "Array_rows": "5",
                "Array_cols": "5",
                "Numbering_mode": "row-major",
                "Numbering_major": "rows",
                "Row_order": "top-to-bottom",
                "Col_order": "left-to-right",
            },
        }
        upgraded = scpi.migrate(self.ConfigFile)
        changed = upgraded
        for section, values in defaults.items():
            if not self.ConfigFile.has_section(section):
                self.ConfigFile.add_section(section)
                changed = True
            for key, value in values.items():
                if not self.ConfigFile.has_option(section, key):
                    self.ConfigFile.set(section, key, value)
                    changed = True
        if changed:
            scpi.save(self.ConfigFile,config_path(),backup=upgraded)

    def _load_config_state(self):
        self.ConfigFile.read(config_path(), encoding="utf8")
        self._ensure_config_defaults()
        if (getattr(self,"instruments",None)!=scpi.profiles(self.ConfigFile)
                or self.scpi_channel.currentData()!=self.ConfigFile.get("SCPI","selected",fallback="")):
            self.reload_scpi()
        self.analyzer = None
        self.invalidate()
        backend = self.ConfigFile.get("Camera_Default_Settings", "Camera_backend", fallback="PVCAM")
        self.camera_backend_comboBox.blockSignals(True)
        self.camera_backend_comboBox.setCurrentText("Tucsen" if backend.lower() in {"tucsen", "图鑫"} else "PVCAM")
        self.camera_backend_comboBox.blockSignals(False)
        self.last_folder = self.ConfigFile.get("Camera_Default_Settings", "last_save_folder", fallback=str(Path.home() / "PyBSI-Data"))
        self.savepath_lineEdit.setText(self.last_folder)
        roistr = self.ConfigFile.get("Atom_position", "Atom_ROI", fallback="")
        nums = list(map(float, re.findall(r"[-+]?\d*\.?\d+", roistr)))
        if len(nums) >= 2:
            self.rois = [list(t) for t in zip(nums[0::2], nums[1::2])]
            self.statusbar.showMessage("已载入原子坐标")
        else:
            self.rois = None
            self.statusbar.showMessage("未设置原子坐标")

        value = self.ConfigFile.get("Atom_Detect_Threshold","width",fallback="5")
        try:
            width = check_side(int(value))
        except ValueError:
            width = 5
            self.statusbar.showMessage("原积分边长无效，已使用 5 × 5，请重新标定阈值。")
        self.width_px = width
        self.square_label.setText(f"{width} × {width} px")
        self.restore_limits()
        self.sync_outputs()
        if self.cam is not None and self.bound_geometry is not None:
            self.check_camera_region()

    def has_sites(self):
        return self.rois is not None and len(self.rois)>0

    def sync_outputs(self, *_):
        # Loading an old count-only profile must not lock the first calibration run.
        if getattr(self,'_applying_outputs',False):
            return
        ready=self.has_sites()
        for box in (self.count_output,self.bit_output):
            box.setEnabled(ready)
            box.setToolTip('' if ready else '请先在原子寻峰窗口确认原子位置')
        if not ready:
            if getattr(self,'_pending_outputs',None) is None:
                self._pending_outputs=tuple(box.isChecked() for box in self.outputs)
            values=(True,False,False)
            self.rearrange_checkBox.setChecked(False)
            self.rearrange_checkBox.setEnabled(False)
            self.analysis_only_first.setEnabled(False)
            self.raw_output.setEnabled(False)
            self.raw_output.setToolTip('未设置原子位置，启用保存时仅保存原图 TIFF')
            self.image_display.set_atom_state('未设置原子位置 · 仅采图')
            if self.sender.mem is not None:
                self.link_state.setText('  仅采图，不发布占据')
        else:
            self.raw_output.setEnabled(True)
            self.raw_output.setToolTip('')
            values=getattr(self,'_pending_outputs',None)
            self._pending_outputs=None
        if values is not None:
            for box,value in zip(self.outputs,values):
                blocked=box.blockSignals(True)
                box.setChecked(value)
                box.blockSignals(blocked)
        if not ready:
            return
        selected = self.save_checkBox.isChecked() and (self.count_output.isChecked() or self.bit_output.isChecked())
        self.analysis_only_first.setEnabled(selected)
        if selected:
            self.rearrange_checkBox.setChecked(True)
        self.rearrange_checkBox.setEnabled(not selected)

    def restore_limits(self, *_):
        self.site_limits = None
        section = "Atom_Detect_Threshold"
        self.use_sites.blockSignals(True)
        self.use_sites.setChecked(False)
        try:
            key = st.signature(self.ConfigFile, self.rois, self.width_px)
            if self.ConfigFile.get(section, "signature", fallback="") == key:
                values = json.loads(self.ConfigFile.get(section, "values",fallback="[]"))
                if not isinstance(values,list) or len(values)!=len(self.rois) or not all(type(v) is int and 0<=v<=2147483647 for v in values):
                    raise ValueError("逐点阈值无效")
                self.site_limits = np.asarray(values)
                self.use_sites.setChecked(self.ConfigFile.getboolean(section, "active", fallback=False))
        except (ValueError, KeyError, TypeError, AttributeError):
            self.site_limits = None
        finally:
            self.use_sites.blockSignals(False)
        self.update_limit_info()

    def update_limit_info(self):
        enabled = self.use_sites.isChecked()
        self.photon_count_threshold_lineEdit.setEnabled(not enabled)
        if enabled:
            self.limit_info.setText(f"已应用 {len(self.site_limits)} 点阈值   ·   {self.site_limits.min()} – {self.site_limits.max()}")
        elif self.site_limits is None and self.ConfigFile.has_option("Atom_Detect_Threshold","signature"):
            self.limit_info.setText("坐标、编号或窗口与已存阈值不符，当前使用全局阈值。")
        else:
            self.limit_info.setText("使用全局阈值")
        self.invalidate()

    def store_limits(self):
        key = st.signature(self.ConfigFile,self.rois,self.width_px)
        if not self.ConfigFile.has_section("Atom_Detect_Threshold"):
            self.ConfigFile.add_section("Atom_Detect_Threshold")
        section=self.ConfigFile["Atom_Detect_Threshold"]
        if section.get("signature")!=key or json.loads(section.get("values","[]"))!=self.site_limits.tolist():
            section.pop("fits",None)
            section.pop("states",None)
        self.ConfigFile["Atom_Detect_Threshold"].update(dict(signature=key,active=str(self.use_sites.isChecked()),
                width=str(self.width_px), values=json.dumps(self.site_limits.tolist())))
        temp = config_path().with_suffix(".ini.new")
        with temp.open("w",encoding="utf8") as f:
            self.ConfigFile.write(f)
        temp.replace(config_path())

    def toggle_limits(self, enabled):
        if enabled and self.site_limits is None:
            self.use_sites.blockSignals(True)
            self.use_sites.setChecked(False)
            self.use_sites.blockSignals(False)
            self.edit_thresholds()
            return
        self.update_limit_info()
        if self.site_limits is not None:
            try:
                self.store_limits()
            except Exception as exc:
                QMessageBox.warning(self,"保存失败",str(exc))

    def edit_thresholds(self):
        try:
            width = self.width_px
            st.signature(self.ConfigFile,self.rois,width)
            cells = st.layout_of(self.ConfigFile,self.rois)
            values = self.site_limits
            if values is None:
                values = np.full(len(self.rois),int(self.photon_count_threshold_lineEdit.text()))
            counts = None
            if self.last_image is not None:
                try:
                    analyzer = RoiOccupancyAnalyzer(self.rois,width,self.last_image.shape)
                    counts = analyzer.detect(self.last_image,values)[1]
                except ValueError:
                    pass
            dlg = st.ThresholdDialog(self,self.rois,cells,values,width,counts)
            if dlg.exec():
                self.site_limits = np.asarray(dlg.values)
                self.use_sites.blockSignals(True)
                self.use_sites.setChecked(True)
                self.use_sites.blockSignals(False)
                self.update_limit_info()
                self.store_limits()
            dlg.deleteLater()
        except Exception as exc:
            QMessageBox.warning(self,"逐点阈值",str(exc))

    def _save_camera_backend(self, backend):
        # Freeze the legacy calibration before changing the default driver.
        position=self.ConfigFile['Atom_position']
        if position.get('Atom_ROI','').strip() and not position.get('camera_geometry'):
            try:
                position['camera_geometry']=json.dumps(self.calibration_geometry())
            except (ValueError,KeyError):
                position['camera_geometry']='[]'
        self.ConfigFile.set("Camera_Default_Settings", "Camera_backend", backend)
        with open(config_path(), "w", encoding="utf-8") as f:
            self.ConfigFile.write(f)

    def ConnectCamera(self):
        try:
            backend = self.camera_backend_comboBox.currentText()
            sdk_path = self.ConfigFile.get("Camera_Default_Settings", "Tucsen_SDK_Path", fallback=r"C:\Program Files\Tucsen\TUCamSDK V3 Beta")
            index = self.ConfigFile.getint("Camera_Default_Settings", "Tucsen_Device_Index", fallback=0)
            self.cam = create_camera_adapter(backend, sdk_root=sdk_path, index=index)
            self.cam.open()
            self.connect_bar.setValue(40)
            self.version_label.setText(
                "backend: " + self.cam.backend_name
                + "\nmodel: " + self.cam.name
                + "\ndriver: " + self.cam.driver_version
                + "\nfirmware: " + self.cam.cam_fw
            )
            self.updateGUI()
            matched=self.check_camera_region()
            self.connect_bar.setValue(100)
            self.connect_bar.setToolTip(self.version_label.text())
            self.camera_backend_comboBox.setToolTip(self.version_label.text())
            self.connect_pb.setEnabled(False)
            self.camera_backend_comboBox.setEnabled(False)
            self.disconnect_pushButton.setEnabled(True)
            self.loadsettings_pushButton.setEnabled(True)
            self.toolbar.setEnabled(True)
            self.camsetAct.setEnabled(self.cam.supports_settings)
            self.findatomAct.setEnabled(True)
            self.snap_pushButton.setEnabled(True)
            self.seq_pushButton.setEnabled(True)
            self.manual_start.setEnabled(not self.link.path and self.scpi_job is None)
            self.live_pushButton.setEnabled(True)
            self.abort_pushButton.setEnabled(False)
            self.resetroi_pushButton.setEnabled(True)
            self.setroi_pushButton.setEnabled(True)
            if matched:self.statusbar.showMessage("相机已连接")
            self.refresh_temperature()
            self.temperature_timer.start()
        except Exception as exc:
            if self.cam:
                try:
                    self.cam.close()
                except Exception:
                    pass
            self.cam = None
            self.statusbar.showMessage("No available camera found: " + str(exc))

    def refresh_temperature(self):
        if self.cam is None:
            self.temperature_timer.stop()
            self.last_temperature=None
            self.temperature_label.setText("相机温度  ·  未连接")
            return
        if self.active or self.link.path or self.scpi_job is not None or self.closing:
            return
        if self.acq_thread is not None and self.acq_thread.isRunning():
            return
        self.last_temperature=camera_temperature(self.cam)
        value=self.last_temperature[1]
        text="暂不可用" if value is None else f"{value:.1f} °C"
        self.temperature_label.setText("相机温度  ·  "+text+"  ·  空闲采样")
        self.temperature_label.setToolTip("最近空闲读数 "+time.strftime("%H:%M:%S")+"，空闲时每分钟更新")

    def Disconnect(self):
        if self.active:
            self.abort_acq()
            return
        self.auto_aod.setChecked(False)
        try:
            if self.acq_thread and self.acq_thread.isRunning():
                self.abort_acq()
            if self.cam:
                self.cam.close()
                self.cam = None
                self.bound_geometry=None
                self.refresh_temperature()
                self.invalidate()
            self.ConfigFile.set("Camera_Default_Settings", "last_save_folder", self.savepath_lineEdit.text())
            with open(config_path(), "w", encoding="utf-8") as f:
                self.ConfigFile.write(f)
            self.initialize()
            self.version_label.setText("backend: \nmodel: \ndriver: \nfirmware:")
            self.statusbar.showMessage("disconnect")
        except Exception as exc:
            self.statusbar.showMessage("can't disconnect: " + str(exc))

    def updateGUI(self):
        self.expo_lineEdit.setText(str(self.cam.exp_time))
        expo_min, expo_max = self.cam.exposure_limits()
        self.expo_lineEdit.setValidator(QDoubleValidator(expo_min, expo_max, 2))
        hmax, vmax = self.cam.sensor_size
        low=0 if self.cam.is_pvcam else 1
        self.roi11_lineEdit.setValidator(QIntValidator(low, hmax))
        self.roi21_lineEdit.setValidator(QIntValidator(1, hmax+low))
        self.roi12_lineEdit.setValidator(QIntValidator(low, vmax))
        self.roi22_lineEdit.setValidator(QIntValidator(1, vmax+low))
        if getattr(self.cam, "is_pvcam", False):
            for key in self.cam.post_processing_table.keys():
                self.cam.set_post_processing_param(key, "ENABLED", 0)

    def load_default_settings(self):
        try:
            self.invalidate()
            self.apply_defaults()
        except Exception as exc:
            self.statusbar.showMessage("载入失败 " + str(exc))

    def apply_defaults(self):
        self.cam.exp_time = self.ConfigFile.getint("Camera_Default_Settings", "Exposure_Time")
        self.expo_lineEdit.setText(str(self.cam.exp_time))
        x1 = self.ConfigFile.getint("Camera_Default_Settings", "ROIx1")
        y1 = self.ConfigFile.getint("Camera_Default_Settings", "ROIy1")
        x2 = self.ConfigFile.getint("Camera_Default_Settings", "ROIx2")
        y2 = self.ConfigFile.getint("Camera_Default_Settings", "ROIy2")
        self.roi11_lineEdit.setText(str(x1))
        self.roi12_lineEdit.setText(str(y1))
        self.roi21_lineEdit.setText(str(x2))
        self.roi22_lineEdit.setText(str(y2))
        self.write_camera_roi(x1,y1,x2,y2)
        self.cam.load_experiment_defaults()
        self._load_config_state()
        self.invalidate()
        if self.has_sites() or not self.ConfigFile.get('Atom_position','Atom_ROI',fallback='').strip():
            self.statusbar.showMessage("相机默认设置已载入")

    def setExpoTime(self):
        if self.cam and not self.active:
            try:
                self.cam.exp_time = float(self.expo_lineEdit.text())
                self.statusbar.showMessage("曝光已更新")
            except Exception as exc:
                self.expo_lineEdit.setText(str(self.cam.exp_time))
                self.statusbar.showMessage(str(exc))

    def crop_geometry(self):
        if getattr(self.cam,'is_pvcam',False):
            # PyVCAM shape() gives size only. Use the same ROI used by shape().
            regions=getattr(self.cam.raw_camera,'_Camera__rois',None)
            if not regions or len(regions)!=1:
                raise ValueError('无法核对单区相机坐标，请使用手动设置')
            r=regions[0]
            return int(r.s1),int(r.p1),int(r.sbin),int(r.pbin),*map(int,r.shape)
        x=self.cam._feature_int('OffsetX',None)
        y=self.cam._feature_int('OffsetY',None)
        if x is None or y is None:
            raise ValueError('无法读取相机偏移')
        return int(x)+1,int(y)+1,1,1,*map(int,self.cam.sensor_size)

    def apply_drawn_roi(self):
        view=self.image_display
        if not self.cam or self.link.path or not view.crop_bounds or self.last_image is None:
            self.statusbar.showMessage('请先采集图像并框选区域')
            return
        if self.active and self.acq_thread.total_frames is not None:
            self.statusbar.showMessage('请等待序列采集结束')
            return
        self.pending_crop=(self.cam,view.crop_bounds,self.last_image.shape[:2])
        view.crop_mode.setChecked(False)
        if self.active:
            self.abort_acq()
        else:
            self.commit_crop()

    def commit_crop(self):
        task,self.pending_crop=self.pending_crop,None
        if not task or self.active or self.closing or self.link.path or task[0] is not self.cam:
            return
        if self.error:
            self.statusbar.showMessage('未更改 ROI · '+self.error)
            return
        try:
            _,(x,y,w,h),shape=task
            ox,oy,bx,by,nx,ny=self.crop_geometry()
            if shape!=(ny,nx) or self.frame_geometry!=(ox,oy,bx,by,nx,ny):
                raise ValueError('图像与当前相机范围不一致，请重新拍摄')
            x1,y1=ox+x*bx,oy+y*by
            x2,y2=x1+w*bx,y1+h*by
            self.write_camera_roi(x1,y1,x2,y2)
        except Exception as exc:
            self.statusbar.showMessage('框选 ROI 失败 · '+str(exc))

    def calibration_geometry(self):
        section=self.ConfigFile['Atom_position']
        if section.get('camera_geometry'):
            return json.loads(section['camera_geometry'])
        # Legacy positions assumed unbinned pixels in the saved camera rectangle.
        defaults=self.ConfigFile['Camera_Default_Settings']
        x,y,u,v=(int(defaults[k]) for k in ('ROIx1','ROIy1','ROIx2','ROIy2'))
        return [defaults.get('Camera_backend','PVCAM'),x,y,1,1,u-x,v-y]

    def sensor_region(self):
        return [str(self.cam.backend_name),*self.crop_geometry()]

    def check_camera_region(self,refresh=True):
        self.bound_geometry=[]
        if refresh:self.sync_camera_bounds()
        try:
            self.bound_geometry=self.sensor_region()
            if not self.has_sites() or self.calibration_geometry()==self.bound_geometry:
                return True
        except (ValueError,KeyError,TypeError,AttributeError,RuntimeError):
            pass
        self.invalidate()
        self.reset_crop_display()
        self.statusbar.showMessage('相机范围或 Binning 与标定不符，已停用原子分析。请载入匹配的默认设置或重新寻峰。')
        return False

    def sync_camera_bounds(self):
        try:
            x,y,bx,by,nx,ny=self.crop_geometry()
            bounds=(x,y,x+bx*nx,y+by*ny)
        except Exception:
            bounds=('',)*4
        self.show_camera_bounds(bounds)

    def show_camera_bounds(self,bounds):
        for widget,value in zip((self.roi11_lineEdit,self.roi12_lineEdit,self.roi21_lineEdit,self.roi22_lineEdit),bounds):
            widget.setText(str(value))

    def write_camera_roi(self,x1,y1,x2,y2):
        if x1>=x2 or y1>=y2:
            raise ValueError('ROI 右下边界必须大于左上起点')
        self.invalidate()
        self.reset_crop_display()
        try:
            self.cam.reset_rois()
            self.cam.set_roi(x1,y1,x2-x1,y2-y1)
        except Exception:
            self.sync_camera_bounds()
            raise
        if self.bound_geometry is not None:
            self.check_camera_region()
        else:
            self.show_camera_bounds((x1,y1,x2,y2))
        self.statusbar.showMessage(f'相机 ROI 已设置 · 起点 ({x1}, {y1}) · {x2-x1} × {y2-y1} · 请重新采集并确认点位')

    def reset_crop_display(self):
        self.last_image=None
        self.frame_geometry=None
        self.image_display.crop_mode.setChecked(False)
        self.image_display.crop_mode.setEnabled(False)
        self.image_display.last_overlay=None
        self.image_display.refresh_overlay()
        # Clear image-relative calibration before any partial driver change.
        self.rois=None
        self.analyzer=None
        self.restore_limits()
        self.sync_outputs()

    def setROI(self):
        try:
            self.write_camera_roi(*(int(box.text()) for box in
                (self.roi11_lineEdit,self.roi12_lineEdit,self.roi21_lineEdit,self.roi22_lineEdit)))
        except Exception as exc:
            self.statusbar.showMessage('ROI 设置失败，请核对相机范围和原子点位 · '+str(exc))

    def resetroi(self):
        self.invalidate()
        self.reset_crop_display()
        try:
            self.cam.reset_rois()
            width,height=self.cam.sensor_size
            origin=0 if self.cam.is_pvcam else 1
            self.show_camera_bounds((origin,origin,origin+width,origin+height))
            self.statusbar.showMessage('已重置全幅，请重新确认原子点位')
        except Exception as exc:
            self.sync_camera_bounds()
            self.statusbar.showMessage('重置 ROI 失败 · '+str(exc))

    def saveCameraRoi(self):
        try:
            boxes=(self.roi11_lineEdit,self.roi12_lineEdit,self.roi21_lineEdit,self.roi22_lineEdit)
            if not all(box.text().strip().isdecimal() for box in boxes):
                raise ValueError('四个坐标均须填写非负整数')
            bounds=[int(box.text()) for box in boxes]
            x,y,bx,by,nx,ny=self.crop_geometry()
            if bounds!=[x,y,x+bx*nx,y+by*ny] or min(nx,ny,bx,by)<=0:
                raise ValueError('输入与当前相机范围不一致，请先应用 ROI')
            cfg=deepcopy(self.ConfigFile)
            if cfg['Atom_position'].get('Atom_ROI','').strip():
                cfg['Atom_position']['camera_geometry']=json.dumps(self.calibration_geometry())
            for key,value in zip(('ROIx1','ROIy1','ROIx2','ROIy2'),bounds):
                cfg.set('Camera_Default_Settings',key,str(value))
            scpi.save(cfg,config_path())
            self.ConfigFile=cfg
            self.statusbar.showMessage('已保存相机实际 ROI')
        except Exception as exc:
            self.statusbar.showMessage('ROI 未保存，请核对边界 · '+str(exc))

    def snap_frame(self):
        self.start_capture(False, snap=True)

    def start_sequence_acquisition(self):
        self.start_capture(False)

    def start_live_acquisition(self):
        self.start_capture(True)

    def start_capture(self, live, snap=False, automated=False, review=False, manual=False):
        if self.link.path and not automated:
            self.statusbar.showMessage("手动采集前请取消 AOD 自动联动")
            return
        if review and (not self.cam or not self.varlist_checkBox.isChecked() or not self.save_checkBox.isChecked()):
            self.statusbar.showMessage('续测需连接相机、启用保存和 VarList')
            return
        if self.active or not self.cam or self.scpi_job is not None:
            return
        try:
            self.error = ""
            if self.bound_geometry is not None and self.has_sites() and not self.check_camera_region(refresh=False):
                self.sync_camera_bounds()
                raise ValueError('相机区域已改变，旧标定已停用，请重新确认坐标')
            if not self.has_sites():
                if automated:
                    raise ValueError('AOD 自动联动需要先确认 25 个原子位置')
                self.sync_outputs()
            if self.save_checkBox.isChecked():
                if not any(w.isChecked() for w in self.outputs):
                    raise ValueError("请至少选择一项保存内容")
                if not self.savepath_lineEdit.text().strip():
                    raise ValueError("请选择保存目录")
                if self.count_output.isChecked() or self.bit_output.isChecked():
                    if self.rois is None:
                        raise ValueError("请先确认原子坐标")
                    if int(self.acqpercycle_lineEdit.text()) < 1:
                        raise ValueError("每周期帧数必须为正整数")
                    self.current_limits()
            self.snap_only = snap
            frames = 1 if live or snap else int(self.acqno_lineEdit.text())
            if frames < 1:
                raise ValueError("请输入正整数帧数")
            sweep = manual or (not (live or snap) and self.varlist_checkBox.isChecked())
            if manual:
                entry=self.manual_value.text().strip()
                if not re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?',entry) or not np.isfinite(float(entry)):
                    raise ValueError('手动变量请输入单个有限数值，例如 -2.5')
                vartext=entry+'\n'
            else:
                vartext=(PROJECT_ROOT/'VarList.txt').read_text(encoding='utf-8-sig') if sweep else ''
            self.var_values,names,table=scan_run.parse(vartext) if sweep else ([],[],[])
            total=None if live else frames*max(1,len(self.var_values))
            opts=self.options.values()
            with_scpi=sweep and not manual and self.SCPI_checkBox.isChecked()
            if names and (not with_scpi or not opts['multi']):
                raise ValueError('多设备表需要连接 SCPI 并在实验与统计中允许多设备')
            if with_scpi and self.scpi_device is None:
                raise ValueError('请先连接 SCPI 设备')
            if with_scpi and (names or opts['continuous']):
                detail='设备：'+', '.join(names or [scpi.label(self.selected_profile())])
                if opts['continuous']:
                    detail+='\n连续采集时，外部控制器须在每组之间暂停触发，直到所有回读通过。'
                if QMessageBox.question(self,'确认扫描',detail+'\n开始扫描？',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:
                    return
            exposure=float(self.expo_lineEdit.text())
            saving=self.save_checkBox.isChecked()
            outputs=tuple(saving and box.isChecked() for box in self.outputs)
            active=self.has_sites() and self.rearrange_checkBox.isChecked()
            rois=np.array(self.rois,copy=True) if active else None
            n=len(self.rois) if self.rois is not None else 0
            cycle=1 if snap else int(self.acqpercycle_lineEdit.text()) if active or not live else 1
            if cycle<1:
                raise ValueError('每周期帧数必须为正整数')
            limits=np.array([])
            if n and (active or self.use_sites.isChecked() or st.valid_entry(self.photon_count_threshold_lineEdit.text().strip())):
                limits=np.broadcast_to(self.current_limits(),(n,)).copy()
            publisher=self.sender if active and not snap and self.sender.mem is not None else None
            if publisher and n!=25:
                raise ValueError('AOD 发布要求 25 点，请关闭共享内存后单独分析')
            target=self.options.targets(n) if active else []
            cells=st.layout_of(self.ConfigFile,rois) if active else None
            manual_pvcam=not (live or snap or automated) and getattr(self.cam,'is_pvcam',False)
            manual_edge=scan_link.edge_mode(self.cam) if manual_pvcam and self.sequence_edge.isChecked() else None
            pair=(opts['stats_before'],opts['stats_after'])
            if automated or (not active and (max(pair)>cycle or pair[0]==pair[1])):
                pair=(1,2)
            preview=live and not saving and not active and publisher is None
            pipeline=experiment.Pipeline(rois,self.width_px,limits,cycle,outputs,self.analysis_only_first.isChecked(),
                                         publisher,target,pair=pair,preview=preview)
            source_rows=list(range(len(table)))
            scan_plan=None
            if sweep and saving:
                import scan_review
                try:geometry=list(self.crop_geometry())
                except Exception:geometry=None
                devices=[self.selected_profile()] if with_scpi else []
                if names:
                    lookup={scpi.label(p):p for p in self.instruments.values()}
                    devices=[lookup[k] for k in names]
                scan_plan=dict(table=table,devices=devices,frames=frames,cycle=cycle,exposure=exposure,
                    backend=str(getattr(self.cam,'backend_name','')),camera=str(getattr(self.cam,'name','')),
                    camera_settings=scan_camera_settings(self.cam,manual_edge),statistics_frames=list(pipeline.pair),
                    geometry=geometry,outputs=list(outputs),first_only=pipeline.first_only,
                    width=self.width_px,points=np.asarray(self.rois).tolist() if n else [],thresholds=limits.tolist())
                if review:
                    label=experiment.validate_label(opts['name'] or 'Sequence')
                    dlg=scan_review.Review(self,Path(self.savepath_lineEdit.text())/label,scan_plan)
                    accepted=dlg.exec()
                    dlg.deleteLater()
                    if not accepted:return
                    if not dlg.rows:return
                    source_rows=dlg.rows
                    replaced=[dlg.results[i][1] for i in source_rows]
                    table=[table[i] for i in source_rows]
                    self.var_values=[row[0] for row in table]
                    total=frames*len(table)
                    import csv,io
                    out=io.StringIO()
                    writer=csv.writer(out,lineterminator='\n')
                    if names:writer.writerow(['Index']+names)
                    writer.writerows(table)
                    vartext=out.getvalue()
            arm=frames if with_scpi and not opts["continuous"] else total
            plan=acquisition_plan(self.cam,arm,"自动" if live or snap else opts["capture_mode"],opts["ring_size"])
            controller=scan_run.Sweep(self.scpi_device,self.selected_profile(),self.instruments,names,table,opts,None) if with_scpi else None
            self.cam.exp_time=exposure
            self.invalidate()
            self.options.snapshot()
            mode="Live" if live else "Snap" if snap else "Sequence"
            meta=dict(mode=mode,acquisition=plan,outputs=outputs,variables=self.var_values,frames_per_setting=frames,
                      expected_frames=total,cycle=cycle,settings=opts,width=self.width_px,scpi=with_scpi,
                      devices=names or ([scpi.label(self.selected_profile())] if with_scpi else []),
                      threshold_mode="per_site" if self.use_sites.isChecked() else "global",
                      analysis=active,targets=target,exposure_ms=float(self.cam.exp_time),
                      camera=str(getattr(self.cam,'name','')),shared_memory=publisher is not None)
            if scan_plan:
                if manual:
                    scan_plan['manual']=True
                    meta['manual_variable']=self.var_values[0]
                meta.update(scan_plan=scan_plan,source_rows=source_rows)
                if review:
                    meta['replaces']=[Path(name).as_posix() if name else '' for name in replaced]
            if automated:
                if not (cycle==3 and n==25 and publisher and not sweep and all(outputs[1:]) and not pipeline.first_only):
                    raise ValueError("联动参数不完整，请重新启用")
                meta['aod_scan']=dict(job=self.link.job,frames_per_shot=3,
                    frame_roles=['before','after','other'],trigger='Edge Trigger',mode=2304,
                    address=self.link.address[0],offset=self.link.address[1])
            self.archive=None
            if saving:
                self.archive=experiment.Archive(self.savepath_lineEdit.text(),opts['name'] or mode,self.ConfigFile,vartext,meta,self.rois,limits)
                self.last_root=self.archive.root
                self.options.open.setEnabled(True)
            self.save_thread = SaveThread(self.archive,plan["writer_capacity"])
            self.save_thread.save_error.connect(self.disk_error)
            self.save_thread.finished.connect(self.writer_finished)
            self.acq_thread = AcquisitionThread(self.cam, total, frames, self.var_values)
            self.acq_thread.manual_variable=manual
            self.acq_thread.plan=plan
            self.acq_thread.source_rows=source_rows if review else []
            if automated:self.acq_thread.edge=2304
            self.acq_thread.manual_edge=manual_edge
            if manual_pvcam:
                self.acq_thread.frame_timeout=self.frame_wait.value()
            self.acq_thread.pipeline=pipeline
            self.acq_thread.stride=self.image_display.display_stride()
            self.acq_thread.writer=self.save_thread if saving else None
            if controller:
                controller.log=self.save_thread.enqueue
                self.acq_thread.sweep=controller
                self.acq_thread.verified.connect(self.scpi_verified)
                self.last_readback=None
                self.SCPI_label.setText("等待回读确认")
                self.SCPIcmd_label.clear()
            self.image_display.crop_mode.setChecked(False)
            self.image_display.crop_mode.setEnabled(False)
            try:
                self.frame_geometry=self.crop_geometry()
            except Exception:
                self.frame_geometry=None
            self.last_image=None
            self.rendered=0
            self.last_stats=0
            self.msg_label.clear()
            self.image_display.set_atom_state("等待判定" if active else ("原子分析关闭" if n else "未设置原子位置 · 仅采图"))
            self.image_display.last_overlay=None
            workbench.draw(self.image_display,None,0,None)
            self.image_display.landmarks=st.landmark_ids(n,cells)
            self.image_display.shots.begin(pipeline if active else None,cells)
            self.monitor.begin(pipeline,self.var_values)
            self.acq_thread.frame_ready.connect(self.realtime_image_process)
            self.acq_thread.acquisition_error.connect(self.report_error)
            self.acq_thread.finished.connect(self.finish_acquisition)
            self._set_acquiring_ui(True)
            self.temperature_timer.stop()
            self.active = True
            self.started = time.monotonic()
            self.camera_done=self.disk_done=False
            self.mode_label="Live" if live else "单帧" if snap else f"循环 {plan['buffer_frames']} 帧" if plan["mode"]=="ring" else "整组序列"
            self.statusbar.showMessage(self.mode_label+" · 等待首帧")
            self.sequence_strip.setVisible(not (snap or live))
            if not (snap or live):
                self.refresh_sequence()
                self.sequence_timer.start()
            self.save_thread.start()
            self.acq_thread.start()
        except Exception as exc:
            self._set_acquiring_ui(False)
            self.report_error(str(exc))

    def refresh_sequence(self):
        # Read the worker's latest packet without queuing GUI signals per frame.
        worker=self.acq_thread
        if worker is None or not worker.total_frames or self.snap_only:
            return
        idx,phase,reply=worker.group_state
        packet=worker.latest
        done=packet.global_index if packet is not None else 0
        if packet is not None and packet.var_index>idx:
            idx,phase,reply=worker.group_state
        local=packet.local_index if packet is not None and packet.var_index==idx else 0
        total=worker.total_frames
        size=worker.frames_per_setting
        values=worker.var_values
        if self.error:
            phase="异常"
        elif worker._abort:
            phase="停止中" if self.active else "已停止"
        elif not self.active:
            phase="已完成" if done==total else "未完成"
        elif done==total:
            phase="写盘中" if self.archive and self.save_thread.written<total else "收尾中"
        elif worker.waiting:
            index,started=worker.waiting
            age=int(time.monotonic()-started)
            if age>=2:
                phase=f'等待第 {index} 帧 · {age} s'
                if worker.trigger_label:
                    note=' · 请检查后续脉冲和曝光间隔' if age>=5 and worker.trigger_label=='Edge Trigger' else ''
                    self.statusbar.showMessage(f'{self.mode_label} · {worker.trigger_label} · {phase}'+note)
            elif not done and worker.trigger_label:
                phase='已就绪 · 等待帧'
                self.statusbar.showMessage(self.mode_label+' · '+worker.trigger_label+' · 已就绪，等待首帧')
            elif local:phase="采集中"
        elif local:
            phase="采集中"
        if values:
            value=str(values[idx])
            manual=getattr(worker,'manual_variable',False)
            if manual:
                self.sequence_value.setText(f'手动变量 {value}' + ('' if self.archive else ' · 未保存'))
            else:
                self.sequence_value.setText(f'变量 {value}  ·  第 {idx+1}/{len(values)} 组')
            if getattr(worker,'source_rows',None):
                self.sequence_value.setText(self.sequence_value.text()+f' · 原行 {worker.source_rows[idx]+1}')
            self.sequence_position.setText(f'{phase}  ·  组内 {local}/{size} 帧')
        else:
            self.sequence_value.setText('序列采集')
            self.sequence_position.setText(phase)
        self.sequence_bar.setRange(0,10000)
        self.sequence_bar.setValue(done*10000//total)
        self.sequence_bar.setFormat(f'{done}/{total} 帧  %p%')
        lines=[f'总进度 {done}/{total} 帧']
        if worker.trigger_label:
            lines.append(f'{self.mode_label} · {worker.trigger_label} · 最长等帧 {worker.longest_wait:.2f} s')
        if values:
            lines.append(f'手动变量 {value}' if manual else f'VarList 第 {idx+1} 组，变量值 {value}')
        if reply:
            lines.append('SCPI 回读 '+reply)
        if self.archive:
            lines.append(f'已写入 {self.save_thread.written} 帧')
        if self.error:
            lines.append(self.error)
        self.sequence_strip.setToolTip(chr(10).join(lines))

    def disk_error(self,message):
        self.report_error(message)
        self.abort_acq()

    def report_error(self, message):
        if "校验失败" in message:
            self.SCPI_label.setText("回读失败，已停止扫描")
            self.SCPIcmd_label.setText(message)
            self.SCPIcmd_label.setToolTip(message)
        self.error = message
        self.statusbar.showMessage(message)

    def realtime_image_process(self, packet):
        try:
            self.render(packet)
        except Exception as exc:
            self.report_error("显示失败 "+str(exc))
        finally:
            self.acq_thread.display_slot.release()

    def render(self,p):
        if self.last_image is None:
            self.image_display.crop_mode.setEnabled(bool(self.frame_geometry and not self.link.path and self.acq_thread.total_frames is None))
        self.last_image=p.image
        self.rendered=p.global_index
        self.updateGraph(p.image)
        if p.display_state:
            frame,bits=p.display_state
            self.image_display.set_atom_state(f"判定帧 {frame} · {bits.count('1')}/{len(bits)}"+chr(10)+bits)
            self.msg_label.setText("占据  "+(bits[:32]+"…" if len(bits)>32 else bits))
            if p.published:
                self.link_state.setText(f"  首帧已通知 · 帧 {p.published}")
            self.image_display.last_overlay=(self.rois,self.width_px,bits)
            if self.options.overlay.isChecked():
                self.image_display.refresh_overlay()
        elapsed=max(time.monotonic()-self.started,.001)
        if elapsed-self.last_stats>=.25 or p.global_index==1:
            self.last_stats=elapsed
            self.show_statistics(p.stats)
        if not self.error:
            mode=self.mode_label
            if self.archive:
                writer=self.save_thread
                mode+=f" · 写入 {writer.rate():.1f} 帧/s · 队列 {writer.jobs.qsize()}/{writer.jobs.maxsize}"
            end=f' / {p.total_frames}' if p.total_frames else ''
            self.statusbar.showMessage(f"{mode}   {p.global_index/elapsed:.1f} fps   帧 {p.global_index}{end}   {p.image.shape[1]} × {p.image.shape[0]}")

    def show_statistics(self,stats):
        def pct(k):
            v=stats[k]
            return "—" if v is None else f"{v:.1%}"
        def us(k):
            v=stats[k]
            return "—" if v is None else f"{v:.1f}"
        before,after=stats['statistics_frames']
        pair_text=(f"F{before} → F{after}  原位存活 {pct('same_site_survival')}  目标全满 {pct('target_success')}"
                   if before!=after else "单帧")
        self.options.info.setText(
            f"F1 装载 {pct('loading')}  {pair_text}\n"
            f"首帧处理 μs  均值 {us('mean_us')}  P95 {us('p95_us')}  最大 {us('max_us')}\n"
            f"缺帧 {stats['missing']}  重复/倒序 {stats['duplicate_or_reordered']}  上一事件未清 {stats['previous_event_pending']}")

    def current_limits(self):
        if self.use_sites.isChecked():
            return self.site_limits
        return st.thresholds(int(self.photon_count_threshold_lineEdit.text()),len(self.rois))

    def finish_acquisition(self):
        thread=self.acq_thread
        if thread.latest and self.rendered!=thread.latest.global_index:
            try:
                self.render(thread.latest)
            except Exception as exc:
                self.report_error("显示失败 "+str(exc))
        self.image_display.shots.finish()
        self.show_statistics(thread.summary())
        self.camera_done=True
        self.abort_pushButton.setEnabled(False)
        if self.error or self.acq_thread._abort:
            self.invalidate()
        self.save_thread.stop_when_empty()
        if self.disk_done:
            self.writer_finished()

    def writer_finished(self):
        self.disk_done=True
        if not self.camera_done or not self.active:
            return
        self.active = False
        if self.cam and not self.closing:self.temperature_timer.start()
        if self.archive:
            if self.acq_thread.edge and not self.acq_thread._abort and not self.error:
                n=self.acq_thread.total_frames
                if (self.archive.meta["analysis_rows"]!=n or self.archive.meta["frames_logged"]!=n
                        or self.acq_thread.pipeline.published!=n//3):
                    self.report_error("联动归档帧数或首帧发布次数不符")
            try:
                self.archive.finish(self.acq_thread,self.error or self.save_thread.error)
                if self.archive.meta.get('integrity_error') and not self.error:
                    self.report_error(self.archive.meta['integrity_error'])
            except Exception as exc:
                self.report_error("实验摘要写入失败 "+str(exc))
        if self.link.path and not self.auto_aod.isChecked():
            self.auto_link(False)
        self.monitor.finish(bool(not self.error and not self.save_thread.error and not self.acq_thread._abort
                                 and self.acq_thread.total_frames == self.acq_thread.pipeline.n))
        self.sequence_timer.stop()
        self.refresh_sequence()
        self._set_acquiring_ui(False)
        if self.link.path:self.poll_link()
        self.statusbar.showMessage(self.error or ("已停止" if self.acq_thread._abort else "采集已结束")+(" · "+str(self.last_root) if self.archive else ""))
        if getattr(self.acq_thread,'manual_variable',False):
            self.manual_value.selectAll()
            if not self.error:
                result='已停止' if self.acq_thread._abort else '采集完成'
                location=(str(self.archive.data_dir or self.archive.record) if self.archive else '未开启保存')
                self.statusbar.showMessage(f'{result} · 手动变量 {self.var_values[0]} · {location}')
        if self.archive and self.archive.meta.get('partial_cycle') and not self.error:
            self.statusbar.showMessage(self.statusbar.currentMessage()+' · 末周期不完整')
        if self.pending_crop:
            self.commit_crop()
        if self.closing:
            self.close()

    def abort_acq(self):
        if self.active:
            self.invalidate()
            if self.acq_thread.isRunning():
                self.acq_thread.stop()
            self.abort_pushButton.setEnabled(False)
            self.statusbar.showMessage("正在停止采集并写完剩余图像…")

    def _set_acquiring_ui(self, acquiring: bool):
        linked=bool(self.link.path)
        self.auto_aod.setEnabled(not acquiring)
        self.saveROI_pushButton.setEnabled(not acquiring and not linked)
        self.connect_pb.setEnabled(not acquiring and self.cam is None)
        self.disconnect_pushButton.setEnabled(not acquiring and self.cam is not None)
        self.abort_pushButton.setEnabled(acquiring)
        acquiring=acquiring or linked
        self.set_scpi_enabled(not acquiring)
        for field in (self.sharing,self.address,self.offset,self.apply_address,self.rearrange_checkBox,
                      self.image_display.stride_spin,self.options.load,self.options.save,self.options.review,*self.options.fields.values()):
            field.setEnabled(not acquiring or field in self.image_display.direction_boxes or field in (self.image_display.show_shot,self.image_display.color_combo,self.image_display.auto_levels_check,self.options.overlay))
        for widget in (self.setroi_pushButton, self.resetroi_pushButton,
                       self.loadsettings_pushButton, self.camsetAct):
            widget.setEnabled(not acquiring and self.cam is not None)
        for widget in (self.varlist_checkBox, self.expo_lineEdit,
                       self.acqno_lineEdit, self.import_settings_pushButton, self.gap_pushButton,
                       self.findatomAct, self.browse_toolButton, self.savepath_lineEdit):
            widget.setEnabled(not acquiring)
        if not acquiring:
            self.image_display.crop_mode.setEnabled(bool(self.cam and self.last_image is not None and self.frame_geometry))
        elif linked:
            self.image_display.crop_mode.setChecked(False)
            self.image_display.crop_mode.setEnabled(False)
        camera_ready = self.cam is not None
        self.snap_pushButton.setEnabled(camera_ready and not acquiring)
        self.seq_pushButton.setEnabled(camera_ready and not acquiring)
        self.manual_start.setEnabled(camera_ready and not acquiring and self.scpi_job is None)
        self.manual_value.setEnabled(not acquiring)
        self.live_pushButton.setEnabled(camera_ready and not acquiring)
        self.camera_backend_comboBox.setEnabled(not camera_ready)
        for field in (*self.outputs, self.save_checkBox, self.analysis_only_first,
                      self.use_sites, self.edit_sites, self.acqpercycle_lineEdit):
            field.setEnabled(not acquiring)
        self.photon_count_threshold_lineEdit.setEnabled(not acquiring and not self.use_sites.isChecked())
        if not acquiring:
            self.sync_outputs()

    def updateGraph(self, data):
        self.image_display.set_image(data)

    def _load_var_values(self):
        var_path = PROJECT_ROOT / "VarList.txt"
        with open(var_path, encoding="utf-8") as f:
            return [float(line.strip()) for line in f if line.strip()]

    def selected_profile(self):
        return self.instruments.get(self.scpi_channel.currentData())

    def reload_scpi(self):
        self.disconnect_scpi()
        self.instruments=scpi.profiles(self.ConfigFile)
        self.scpi_list.blockSignals(True)
        self.scpi_list.clear()
        for uid,profile in self.instruments.items():
            if self.scpi_list.findText(profile["name"])>=0:continue
            self.scpi_list.addItem(profile["name"],uid)
            self.scpi_list.setItemData(self.scpi_list.count()-1,profile["address"],QtCore.Qt.ItemDataRole.ToolTipRole)
        chosen=self.ConfigFile.get("SCPI","selected",fallback="")
        self.scpi_list.setCurrentIndex(self.scpi_list.findText(self.instruments.get(chosen,{}).get("name","")))
        self.scpi_list.blockSignals(False)
        self.fill_channels(chosen)
        self.update_scpi_info()

    def fill_channels(self,chosen=None):
        with QtCore.QSignalBlocker(self.scpi_channel):
            self.scpi_channel.clear()
            for uid,p in self.instruments.items():
                if p['name']==self.scpi_list.currentText():
                    self.scpi_channel.addItem(p.get('channel') or '默认',uid)
            if chosen:self.scpi_channel.setCurrentIndex(self.scpi_channel.findData(chosen))

    def select_channel(self,*_):
        if self.scpi_device is not None:
            self.SCPI_label.setText("已连接，请查询当前值")
            self.SCPIcmd_label.clear()
            self.SCPIcmd_label.setToolTip("")
        self.update_scpi_info()
        self.save_selection()

    def change_input_mode(self,*_):
        self.scpi_input.clear()
        p=self.selected_profile()
        if p:
            variable=bool(self.scpi_units.currentIndex())
            u=p.get('scan_unit') if variable else self.manual_unit.currentText()
            self.step_unit.setText(u or scpi.standard(p))
            try:
                factor=abs(scpi.number(p['factor'],'倍率'))
                if self.scpi_step.text() and factor:
                    if variable:
                        step=scpi.convert(p,self.scpi_step.text(),self.previous_unit,u)/factor
                    else:
                        step=scpi.convert(p,self.scpi_step.text(),p.get('scan_unit'),u)*factor
                    self.scpi_step.setText(scpi.plain(step))
            except ValueError:self.scpi_step.clear()
        self.scpi_input.setPlaceholderText('VarList 变量值' if self.scpi_units.currentIndex() else '仪器设定值')
        self.manual_unit.setVisible(self.manual_unit.count()>0 and self.scpi_units.currentIndex()==0)
        self.set_scpi_enabled(not self.active and not self.link.path)

    def change_manual_unit(self,*_):
        p=self.selected_profile()
        u=self.manual_unit.currentText()
        if not p or not u:return
        for field in (self.scpi_input,self.scpi_step):
            if not field.text().strip():continue
            try:field.setText(scpi.plain(scpi.convert(p,field.text(),self.previous_unit,u)))
            except ValueError:field.clear()
        self.previous_unit=u
        self.step_unit.setText(u)
        if self.last_readback is not None:self.SCPI_label.setText(self.display_value(p,self.last_readback))

    def display_value(self,p,reply):
        if p.get('kind','legacy')=='legacy':
            scale=scpi.legacy_frequency(p)
            if scale is not None:
                unit=next(u for u,k in scpi.TYPES['frequency'][1].items() if k==scale)
                value=scpi.plain(scpi.actual(p,reply))
                raw=reply.strip()
                if not raw.lower().endswith('hz'):
                    raw+=' '+(p.get('reply_unit') or 'Hz')
                result=value+' '+unit
                return '仪器值 '+result+('  ·  回读 '+raw if raw!=result else '')
            unit=p.get('unit','')
            return '仪器值 '+reply+(' '+unit if unit and not reply.lower().endswith(unit.lower()) else '')
        base=scpi.standard(p)
        value=scpi.actual(p,reply)
        u=self.manual_unit.currentText() or base
        text=scpi.plain(scpi.convert(p,value,base,u))+' '+u
        if u!=base:text+='  ·  '+scpi.plain(value)+' '+base
        return text

    def update_scpi_info(self):
        profile=self.selected_profile()
        self.last_readback=None
        self.scpi_input.clear()
        self.scpi_input.setPlaceholderText("仪器设定值")
        with QtCore.QSignalBlocker(self.scpi_units):
            self.scpi_units.setCurrentIndex(0)
        with QtCore.QSignalBlocker(self.manual_unit):
            self.manual_unit.clear()
            if profile and profile['kind']!='legacy':
                self.manual_unit.addItems(list(scpi.units(profile)))
                self.manual_unit.setCurrentText(profile['input_unit'])
        self.previous_unit=self.manual_unit.currentText()
        self.manual_unit.setVisible(self.manual_unit.count()>0)
        self.step_unit.setText((self.previous_unit or scpi.standard(profile)) if profile else "")
        self.scpi_step.clear()
        if profile:
            try:self.scpi_step.setText(scpi.plain(scpi.convert(profile,profile['step'],scpi.standard(profile),self.previous_unit)))
            except ValueError:pass
            self.scpi_units.setItemText(1,'变量值')
        address=profile["address"] if profile else "请在设备设置中新增配置"
        if profile and profile.get('unit'):
            address=profile['unit']+'  ·  '+address
        self.scpi_address.setText(address)
        self.scpi_address.setToolTip(address)
        self.scpi_list.setToolTip(address)
        self.set_scpi_enabled(not self.active)

    def select_scpi(self,*_):
        self.disconnect_scpi()
        self.fill_channels()
        self.select_channel()

    def save_selection(self):
        self.ConfigFile["SCPI"]["selected"]=self.scpi_channel.currentData() or ""
        try:
            scpi.save(self.ConfigFile,config_path())
        except OSError as exc:
            self.statusbar.showMessage("未保存设备选择 "+str(exc))

    def edit_scpi(self):
        editor=scpi_panel.DeviceEditor(self,self.ConfigFile)
        if editor.exec():
            try:
                updated=deepcopy(self.ConfigFile)
                scpi.replace_profiles(updated,editor.data,editor.uid or "")
                scpi.save(updated,config_path(),backup=True)
                self.ConfigFile=updated
                self.reload_scpi()
                self.statusbar.showMessage("SCPI 配置已保存，请连接所选设备")
            except Exception as exc:
                QMessageBox.warning(self,"保存 SCPI 配置失败",str(exc))
        editor.deleteLater()

    def enable_scpi_scan(self,enabled):
        if enabled:
            self.varlist_checkBox.setChecked(True)

    def sync_scpi(self,*_):
        if not self.varlist_checkBox.isChecked():
            self.SCPI_checkBox.setChecked(False)

    def set_scpi_enabled(self,enabled):
        ready=enabled and self.scpi_job is None
        self.scpi_list.setEnabled(ready)
        self.scpi_channel.setEnabled(ready)
        self.scpi_edit.setEnabled(ready)
        self.SCPI_pushButton.setEnabled(ready and self.scpi_list.currentIndex()>=0)
        connected=ready and self.scpi_device is not None
        self.SCPI_checkBox.setEnabled(connected)
        for widget in (self.scpi_units,self.scpi_input,self.scpi_set,self.scpi_query):
            widget.setEnabled(connected)

        self.manual_unit.setEnabled(connected and self.scpi_units.currentIndex()==0)
        for widget in (self.scpi_step,self.scpi_plus,self.scpi_minus):
            widget.setEnabled(connected)
        for button in (self.scpi_plus,self.scpi_minus):
            button.setToolTip("从当前回读按步长调整，并写入仪器" if connected else
                              "请先连接设备" if self.scpi_device is None else "采集、自动联动及设备通信期间暂停手动控制")

    def manual_scpi(self,setting,direction=0):
        device=self.scpi_device
        if self.active or self.link.path or self.scpi_job is not None or device is None:
            return
        data=self.selected_profile().copy()
        value=self.scpi_input.text().strip()
        try:
            scpi.validate(data)
            if direction:
                variable=bool(self.scpi_units.currentIndex())
                unit=data.get('scan_unit') if variable else self.manual_unit.currentText()
                step=scpi.convert(data,self.scpi_step.text(),unit,scpi.standard(data))
                if step<=0:raise ValueError('步长必须大于零')
                if variable:
                    step*=scpi.number(data['factor'],'倍率')
                    if not step:raise ValueError('倍率为零，无法按变量步进')
                data=scpi.direct(data)
                command=data['query_command']
            elif setting:
                if not self.scpi_units.currentIndex():
                    data=scpi.direct(data,self.manual_unit.currentText())
                scpi.number(value,'手动设定值')
                command,_=scpi.command(data,value)
            else:
                command=data['query_command']
        except ValueError as exc:
            self.statusbar.showMessage(str(exc))
            self.last_readback=None
            self.SCPI_label.setText("输入无效，未发送")
            self.SCPIcmd_label.clear()
            self.SCPIcmd_label.setToolTip("")
            return

        def execute():
            device.timeout=int(data['timeout_ms'])
            if direction:
                current=scpi.actual(data,device.query(command))
                goal=current+direction*step
                _,target=scpi.command(data,goal)
                if not scpi.distance(data,target,current):raise ValueError('步长过小或目标未改变')
                return scpi.set_verified(device,data,goal,current=current)
            if setting:return scpi.set_verified(device,data,value)
            reply=device.query(command).strip()
            scpi.actual(data,reply)
            return command,reply

        self.SCPI_label.setText("设置并回读中…" if setting else "查询中…")
        self.SCPIcmd_label.setText(command)
        self.SCPIcmd_label.setToolTip(command)
        self.scpi_job=scpi_panel.VisaJob(self,execute)
        self.scpi_job.setting=setting
        self.scpi_job.direction=direction
        self.last_readback=None
        self.scpi_job.finished.connect(self.manual_scpi_done)
        self._set_acquiring_ui(True)
        self.abort_pushButton.setEnabled(False)
        self.scpi_job.start()

    def manual_scpi_done(self):
        job=self.scpi_job
        if job.error:
            result="设置未确认，请查询" if job.setting else "查询失败"
            self.statusbar.showMessage(result+" · "+job.error)
            self.SCPIcmd_label.setText(job.error[:120])
            self.SCPIcmd_label.setToolTip(job.error)
        else:
            command,reply=job.value
            self.last_readback=reply
            p=self.selected_profile()
            self.SCPIcmd_label.setText(command)
            self.SCPIcmd_label.setToolTip(command)
            result=("设置已确认" if job.setting else "查询成功")+" · "+self.display_value(p,reply)
            if job.direction:
                actual=scpi.actual(p,reply)
                if self.scpi_units.currentIndex():
                    variable=(actual-scpi.number(p['offset'],'偏移'))/scpi.number(p['factor'],'倍率')
                    shown=scpi.convert(p,variable,scpi.standard(p),p.get('scan_unit'))
                else:
                    shown=scpi.convert(p,actual,scpi.standard(p),self.manual_unit.currentText())
                self.scpi_input.setText(scpi.plain(shown))
            self.statusbar.showMessage(result)
        self.SCPI_label.setText(result)
        self.finish_scpi_job(job)

    def disconnect_scpi(self):
        self.SCPI_checkBox.setChecked(False)
        self.SCPI_checkBox.setEnabled(False)
        if self.scpi_device is not None:
            try:
                self.scpi_device.close()
            except Exception as exc:
                self.statusbar.showMessage(str(exc))
        self.scpi_device=None
        self.last_readback=None
        self.scpi_input.clear()
        self.scpi_units.setCurrentIndex(0)
        self.set_scpi_enabled(not self.active)
        self.SCPI_pushButton.setText("连接")
        self.SCPI_label.setText("未连接")
        self.SCPIcmd_label.clear()
        self.SCPIcmd_label.setToolTip("")

    def ConnectSCPI(self):
        if self.scpi_device is not None:
            self.disconnect_scpi()
            return
        try:
            data=self.selected_profile().copy()
            scpi.validate(data)
        except Exception as exc:
            self.SCPI_label.setText(str(exc))
            return
        self.SCPI_label.setText("正在打开 VISA 会话…")
        self.scpi_job=scpi_panel.VisaJob(self,lambda:scpi_panel.connect(data))
        self.scpi_job.finished.connect(self.scpi_connected)
        self._set_acquiring_ui(True)
        self.abort_pushButton.setEnabled(False)
        self.connect_pb.setEnabled(False)
        self.scpi_job.start()

    def scpi_connected(self):
        job=self.scpi_job
        if job.error:
            self.SCPI_label.setText("连接失败")
            self.statusbar.showMessage(job.error)
        else:
            self.scpi_manager,self.scpi_device=job.value
            self.SCPI_label.setText("已连接，可手动操作或扫描")
            self.SCPI_pushButton.setText("断开")
        self.finish_scpi_job(job)

    def finish_scpi_job(self,job):
        self.scpi_job=None
        self._set_acquiring_ui(False)
        self.connect_pb.setEnabled(self.cam is None)
        job.deleteLater()
        if self.pending_crop:
            self.commit_crop()
        if self.closing:
            self.close()

    def scpi_verified(self,index,write,reply):
        self.SCPI_label.setText(f"第 {index+1} 组回读通过 · {reply}")
        self.SCPIcmd_label.setText(write)
        self.SCPIcmd_label.setToolTip(write)

    def open_setting_win(self):
        try:
            self.show_settings()
        except Exception as exc:
            self.statusbar.showMessage(str(exc))

    def show_settings(self):
        if self.cam is None:
            self.statusbar.showMessage("No camera can be set")
        elif self.acq_thread and self.acq_thread.isRunning():
            self.statusbar.showMessage("stop acquisition before changing camera settings")
        elif getattr(self.cam, "is_pvcam", False):
            self.swin = SettingWin(self.cam.raw_camera)
            self.swin.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
            self.swin.show()
        else:
            self.swin = TucsenSettingWin(self.cam, self)
            self.swin.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
            self.swin.show()

    def open_find_atom_win(self):
        dlg = findatom_win(self)
        if dlg.exec():
            if dlg.pending:
                self.ConfigFile.remove_option('Atom_position','camera_geometry')
            self.ConfigFile.read(config_path(), encoding="utf8")
            if dlg.pending:
                self.rois = dlg.rois
                if self.cam is not None and self.bound_geometry is not None:
                    self.check_camera_region()
            self.width_px = check_side(dlg.width_px)
            self.square_label.setText(f"{self.width_px} × {self.width_px} px")
            self.restore_limits()
            self.sync_outputs()
            self.analyzer = None
            self.invalidate()
            if self.has_sites() and (dlg.pending or dlg.counts is not None):
                self.rearrange_checkBox.setChecked(True)
            self.statusbar.showMessage(f"积分窗口 {self.square_label.text()} · {self.limit_info.text()}")
        if dlg.worker:
            dlg.worker.finished.connect(dlg.deleteLater)
        else:
            dlg.deleteLater()

    def select_folder(self):
        foldername = QFileDialog.getExistingDirectory(self, "Select Directory", self.last_folder)
        if foldername:
            self.savepath_lineEdit.setText(foldername)
            self.ConfigFile.set("Camera_Default_Settings", "last_save_folder", foldername)
            self.last_folder = foldername
            with open(config_path(), "w", encoding="utf-8") as f:
                self.ConfigFile.write(f)

    def printrois(self):
        coords = self.ConfigFile.get("Atom_position", "Atom_ROI", fallback="")
        self.statusbar.showMessage(coords)
        QMessageBox.information(self, "原子坐标", coords or "尚未设置")

    def open_var_list(self):
        os.startfile(str(PROJECT_ROOT / "VarList.txt"))

    def open_config(self):
        os.startfile(str(config_path()))

    def import_settings(self):
        source, _ = QFileDialog.getOpenFileName(
            self,
            "导入设置",
            str(PROJECT_ROOT),
            "INI files (*.ini);;All files (*.*)",
        )
        if not source:
            return
        source_path = Path(source)
        imported = ConfigParser(interpolation=None)
        try:
            read_files = imported.read(source_path, encoding="utf-8")
            if not read_files:
                imported.read(source_path)
            if not imported.sections():
                raise ValueError("No valid settings were found in the selected file.")

            backup_dir = PROJECT_ROOT / "config_backups"
            backup_dir.mkdir(exist_ok=True)
            backup_path = backup_dir / f"CONFIG_{datetime.now().strftime('%Y%m%d_%H%M%S')}.ini"
            if config_path().exists():
                shutil.copy2(config_path(), backup_path)

            current = ConfigParser(interpolation=None)
            current.read(config_path(), encoding="utf-8")
            if any(key.startswith(scpi.PREFIX) or 'dev_add' in imported[key] for key in imported.sections()):
                scpi.migrate(imported)
                for profile in scpi.profiles(imported).values():
                    scpi.validate(profile)
                for key in list(current.sections()):
                    if key=='SCPI' or key.startswith(scpi.PREFIX):
                        current.remove_section(key)
            if imported.has_option('Atom_position','Atom_ROI'):
                current.remove_option('Atom_position','camera_geometry')
            if "Atom_Detect_Threshold" in imported:
                current.remove_section("Atom_Detect_Threshold")
            if 'RunOptions' in imported:
                # Older plans did not store these fields. Do not inherit another run's pair.
                for key,default in [('stats_before','1'),('stats_after','2')]:
                    if key not in imported['RunOptions']:
                        imported['RunOptions'][key]=default
            for section in imported.sections():
                if not current.has_section(section):
                    current.add_section(section)
                for key, value in imported.items(section):
                    current.set(section, key, value)

            self.ConfigFile = current
            self._ensure_config_defaults()
            with open(config_path(), "w", encoding="utf-8") as f:
                self.ConfigFile.write(f)
            self._load_config_state()
            self.options.apply()
            if 'AOD' in imported:
                if self.sharing.isChecked():
                    self.sharing.setChecked(False)
                self.address.setText(imported.get('AOD','address',fallback=DEFAULT))
                self.offset.setValue(imported.getint('AOD','offset',fallback=0))
                self.apply_link()
            self.analyzer = None
            self.statusbar.showMessage(f"settings imported from {source_path.name}")
            QMessageBox.information(
                self,
                "导入设置",
                f"Settings imported.\n\nBackup saved to:\n{backup_path}",
            )
        except Exception as exc:
            self.statusbar.showMessage("import settings failed: " + str(exc))
            QMessageBox.warning(self, "导入设置", str(exc))

    def closeEvent(self, event):
        if self.scpi_job is not None:
            self.closing = True
            event.ignore()
            return
        if self.active:
            self.closing = True
            self.abort_acq()
            event.ignore()
            return
        self.auto_aod.setChecked(False)
        try:
            self.options.snapshot()
            cfg=ConfigParser(interpolation=None)
            cfg.read(config_path(),encoding="utf8")
            if not cfg.sections():
                cfg=self.ConfigFile
            cfg["RunOptions"]=dict(self.ConfigFile["RunOptions"])
            if "Camera_Default_Settings" in cfg:
                cfg["Camera_Default_Settings"]["last_save_folder"]=self.savepath_lineEdit.text()
            scpi.save(cfg,config_path())
        except Exception as exc:
            self.statusbar.showMessage(str(exc))
        self.temperature_timer.stop()
        self.sender.close()
        for device in (self.cam, self.scpi_device):
            if device is not None:
                try:
                    device.close()
                except Exception:
                    pass
        event.accept()


class TucsenSettingWin(QDialog):
    def __init__(self, camobj, parent=None):
        super().__init__(parent)
        self.cam = camobj
        self.setWindowTitle("Tucsen Camera Settings")
        self.resize(500, 460)
        self.setMinimumSize(420, 360)
        self._build_ui()
        self._load_values()

    def _build_ui(self):
        title = QLabel("Tucsen Settings")
        title.setObjectName("DialogTitle")
        subtitle = QLabel("Exposure, trigger, gain, and ROI nodes for TUCamSDK.")
        subtitle.setObjectName("DialogSubtitle")
        subtitle.setWordWrap(True)

        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)

        sensor_card = QGroupBox("Sensor")
        sensor_card.setObjectName("Card")
        sensor_grid = QGridLayout(sensor_card)
        sensor_grid.setContentsMargins(8, 16, 8, 8)
        sensor_grid.setHorizontalSpacing(10)
        sensor_grid.setVerticalSpacing(7)

        self.exposure_spin = QDoubleSpinBox()
        self.exposure_spin.setDecimals(3)
        self.exposure_spin.setSuffix(" ms")
        self.exposure_spin.setKeyboardTracking(False)
        self.auto_exposure_check = QCheckBox("Auto exposure")
        self.gain_spin = QSpinBox()
        self.gain_spin.setRange(0, 2147483647)
        sensor_grid.addWidget(QLabel("Exposure"), 0, 0)
        sensor_grid.addWidget(self.exposure_spin, 0, 1)
        sensor_grid.addWidget(self.auto_exposure_check, 1, 0, 1, 2)
        sensor_grid.addWidget(QLabel("GainDigital"), 2, 0)
        sensor_grid.addWidget(self.gain_spin, 2, 1)

        trigger_card = QGroupBox("Trigger")
        trigger_card.setObjectName("Card")
        trigger_grid = QGridLayout(trigger_card)
        trigger_grid.setContentsMargins(8, 16, 8, 8)
        trigger_grid.setHorizontalSpacing(10)
        trigger_grid.setVerticalSpacing(7)

        self.trigger_combo = QComboBox()
        self.trigger_combo.addItem("Free running", 0)
        self.trigger_combo.addItem("Hardware trigger", 1)
        self.trigger_combo.addItem("Software trigger", 2)
        self.trigger_frames_spin = QSpinBox()
        self.trigger_frames_spin.setRange(1, 65535)
        self.trigger_edge_combo = QComboBox()
        self.trigger_edge_combo.addItem("Rising edge", 0)
        self.trigger_edge_combo.addItem("Falling edge", 1)
        trigger_grid.addWidget(QLabel("Mode"), 0, 0)
        trigger_grid.addWidget(self.trigger_combo, 0, 1)
        trigger_grid.addWidget(QLabel("Images / trigger"), 1, 0)
        trigger_grid.addWidget(self.trigger_frames_spin, 1, 1)
        trigger_grid.addWidget(QLabel("Input edge"), 2, 0)
        trigger_grid.addWidget(self.trigger_edge_combo, 2, 1)

        roi_card = QGroupBox("ROI")
        roi_card.setObjectName("Card")
        roi_grid = QGridLayout(roi_card)
        roi_grid.setContentsMargins(8, 16, 8, 8)
        roi_grid.setHorizontalSpacing(8)
        roi_grid.setVerticalSpacing(7)

        self.roi_apply_check = QCheckBox("Apply ROI values")
        self.offset_x_spin = QSpinBox()
        self.offset_y_spin = QSpinBox()
        self.width_spin = QSpinBox()
        self.height_spin = QSpinBox()
        for spin in [self.offset_x_spin, self.offset_y_spin, self.width_spin, self.height_spin]:
            spin.setRange(0, 2147483647)
        self.width_spin.setMinimum(1)
        self.height_spin.setMinimum(1)
        roi_grid.addWidget(self.roi_apply_check, 0, 0, 1, 2)
        roi_grid.addWidget(QLabel("Offset X"), 1, 0)
        roi_grid.addWidget(self.offset_x_spin, 1, 1)
        roi_grid.addWidget(QLabel("Offset Y"), 2, 0)
        roi_grid.addWidget(self.offset_y_spin, 2, 1)
        roi_grid.addWidget(QLabel("Width"), 3, 0)
        roi_grid.addWidget(self.width_spin, 3, 1)
        roi_grid.addWidget(QLabel("Height"), 4, 0)
        roi_grid.addWidget(self.height_spin, 4, 1)

        self.button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.button_box.accepted.connect(self.ok_action)
        self.button_box.rejected.connect(self.reject)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(7)
        root.addWidget(title)
        root.addWidget(subtitle)
        root.addWidget(sensor_card)
        root.addWidget(trigger_card)
        root.addWidget(roi_card)
        root.addWidget(self.info_label)
        root.addStretch(1)
        root.addWidget(self.button_box)

    def _load_values(self):
        values = self.cam.tucsen_settings_snapshot()
        exp_min, exp_max = self.cam.exposure_limits()
        self.exposure_spin.setRange(exp_min, exp_max)
        self.exposure_spin.setValue(values["exposure_ms"])
        self.auto_exposure_check.setChecked(bool(values["auto_exposure"]))
        self.gain_spin.setValue(max(0, int(values["gain_digital"] or 0)))
        self._set_combo_data(self.trigger_combo, values["trigger_mode"])
        self.trigger_frames_spin.setValue(max(1, int(values["trigger_multiple"] or 1)))
        self._set_combo_data(self.trigger_edge_combo, values["trigger_edge"])
        self.offset_x_spin.setValue(max(0, int(values["offset_x"] or 0)))
        self.offset_y_spin.setValue(max(0, int(values["offset_y"] or 0)))
        self.width_spin.setValue(max(1, int(values["width"] or 1)))
        self.height_spin.setValue(max(1, int(values["height"] or 1)))
        self.info_label.setText("SDK: " + values["sdk_root"])

        self.exposure_spin.setEnabled(self.cam.feature_writable("ExposureTime"))
        self.auto_exposure_check.setEnabled(
            self.cam.feature_writable("AutoExposure") or self.cam.feature_readable("AutoExposure")
        )
        self.gain_spin.setEnabled(self.cam.feature_writable("GainDigital"))
        self.trigger_combo.setEnabled(self.cam.feature_writable("TriggerMode"))
        self.trigger_frames_spin.setEnabled(
            self.cam.feature_writable("TriggerMultipleImages") or self.cam.feature_writable("TriggerFrames")
        )
        self.trigger_edge_combo.setEnabled(
            self.cam.feature_writable("TriggerInputEdge") or self.cam.feature_writable("TriggerActivation")
        )
        roi_supported = all(self.cam.feature_writable(name) for name in ["OffsetX", "OffsetY", "Width", "Height"])
        self.roi_apply_check.setEnabled(roi_supported)
        for widget in [self.offset_x_spin, self.offset_y_spin, self.width_spin, self.height_spin]:
            widget.setEnabled(roi_supported)

    @staticmethod
    def _set_combo_data(combo, value):
        for index in range(combo.count()):
            if combo.itemData(index) == value:
                combo.setCurrentIndex(index)
                return

    def ok_action(self):
        try:
            if self.roi_apply_check.isChecked() and self.parent() is not None:
                self.parent().invalidate()
                self.parent().reset_crop_display()
            self.cam.apply_tucsen_settings(
                {
                    "exposure_ms": self.exposure_spin.value(),
                    "auto_exposure": 1 if self.auto_exposure_check.isChecked() else 0,
                    "gain_enabled": self.gain_spin.isEnabled(),
                    "gain_digital": self.gain_spin.value(),
                    "trigger_enabled": any(
                        widget.isEnabled()
                        for widget in [self.trigger_combo, self.trigger_frames_spin, self.trigger_edge_combo]
                    ),
                    "trigger_mode": self.trigger_combo.currentData(),
                    "trigger_multiple": self.trigger_frames_spin.value(),
                    "trigger_edge": self.trigger_edge_combo.currentData(),
                    "roi_enabled": self.roi_apply_check.isChecked(),
                    "offset_x": self.offset_x_spin.value(),
                    "offset_y": self.offset_y_spin.value(),
                    "width": self.width_spin.value(),
                    "height": self.height_spin.value(),
                }
            )
            self.accept()
        except Exception as exc:
            self.info_label.setText("Apply failed: " + str(exc))
        finally:
            if self.roi_apply_check.isChecked() and self.parent() is not None:
                self.parent().sync_camera_bounds()

class SettingWin(QMainWindow, Ui_Form):
    def __init__(self, camobj):
        super().__init__()
        global pvc, const
        if pvc is None or const is None:
            from pyvcam import pvc as _pvc
            from pyvcam import constants as _const
            pvc = _pvc
            const = _const
        self.setupUi(self)
        self.cam = camobj
        self._build_modern_layout()
        self.initialize()
        self.buttonBox.accepted.connect(self.ok_action)
        self.buttonBox.rejected.connect(self.cancel_action)

    def _build_modern_layout(self):
        self.setWindowTitle("Camera Settings")
        self.resize(520, 420)
        self.setMinimumSize(460, 360)
        self.line.hide()

        central = QWidget()
        self.setCentralWidget(central)

        title = QLabel("Camera Settings")
        title.setObjectName("DialogTitle")
        subtitle = QLabel("Apply temperature, trigger, fan, and readout options.")
        subtitle.setObjectName("DialogSubtitle")
        subtitle.setWordWrap(True)

        sensor_card = QGroupBox("Sensor")
        sensor_card.setObjectName("Card")
        sensor_grid = QGridLayout(sensor_card)
        sensor_grid.setContentsMargins(8, 16, 8, 8)
        sensor_grid.setHorizontalSpacing(10)
        sensor_grid.setVerticalSpacing(6)
        sensor_grid.addWidget(self.tempset_label, 0, 0)
        sensor_grid.addWidget(self.tempset_lineEdit, 0, 1)
        sensor_grid.addWidget(self.tempact_label, 1, 0)
        sensor_grid.addWidget(self.tempdisplay_label, 1, 1)
        sensor_grid.addWidget(self.fan_label, 2, 0)
        sensor_grid.addWidget(self.fan_comboBox, 2, 1)

        timing_card = QGroupBox("Timing and Readout")
        timing_card.setObjectName("Card")
        timing_grid = QGridLayout(timing_card)
        timing_grid.setContentsMargins(8, 16, 8, 8)
        timing_grid.setHorizontalSpacing(10)
        timing_grid.setVerticalSpacing(6)
        timing_grid.addWidget(self.expoout_label, 0, 0)
        timing_grid.addWidget(self.expoout_comboBox, 0, 1)
        timing_grid.addWidget(self.trig_label, 1, 0)
        timing_grid.addWidget(self.trig_comboBox, 1, 1)
        timing_grid.addWidget(self.rate_label, 2, 0)
        timing_grid.addWidget(self.rate_comboBox, 2, 1)

        note_card = QGroupBox("Status")
        note_card.setObjectName("Card")
        note_layout = QVBoxLayout(note_card)
        note_layout.setContentsMargins(8, 16, 8, 8)
        self.label.setWordWrap(True)
        self.info_label.setWordWrap(True)
        self.info_label.setMinimumHeight(26)
        note_layout.addWidget(self.label)
        note_layout.addWidget(self.info_label)

        for widget in [
            self.tempset_lineEdit,
            self.expoout_comboBox,
            self.fan_comboBox,
            self.rate_comboBox,
            self.trig_comboBox,
        ]:
            widget.setMinimumHeight(28)
            widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.buttonBox.setMinimumHeight(30)

        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(6)
        root.addWidget(title)
        root.addWidget(subtitle)
        root.addWidget(sensor_card)
        root.addWidget(timing_card)
        root.addWidget(note_card)
        root.addStretch(1)
        root.addWidget(self.buttonBox)

    def initialize(self):
        self.tempset_lineEdit.setText(str(self.cam.temp_setpoint))
        self.tempdisplay_label.setText(str(self.cam.temp))
        tmax = pvc.get_param(self.cam.handle, const.PARAM_TEMP_SETPOINT, const.ATTR_MAX)
        tmin = pvc.get_param(self.cam.handle, const.PARAM_TEMP_SETPOINT, const.ATTR_MIN)
        self.tempset_lineEdit.setValidator(QDoubleValidator(tmin/100, tmax/100, 2))
        exp_modes = self.cam.exp_modes
        self.trig_comboBox.addItems(exp_modes.keys())
        self.trig_comboBox.setCurrentText(exp_modes[self.cam.exp_mode])
        exp_out_modes = self.cam.exp_out_modes
        self.expoout_comboBox.addItems(exp_out_modes.keys())
        self.expoout_comboBox.setCurrentText(exp_out_modes[self.cam.exp_out_mode])
        fan_list = pvc.read_enum(self.cam.handle, const.PARAM_FAN_SPEED_SETPOINT)
        self.fan_comboBox.addItems(fan_list.keys())
        current_fan = pvc.get_param(self.cam.handle, const.PARAM_FAN_SPEED_SETPOINT, const.ATTR_CURRENT)
        self.fan_comboBox.setCurrentText(next((key for key,val in fan_list.items() if val == current_fan), ""))
        if self.cam.name == "PMUSBCam00":
            self.rate_comboBox.addItems(["200MHz 11bit", "100MHz 16bit"])
            self.rate_comboBox.setCurrentIndex(1 if self.cam.speed_table_index == 1 else 0)
        else:
            self.info_label.setText("Info: NOT Prime BSI. Unsupported camera.")

    def ok_action(self):
        try:
            self.cam.temp_setpoint = round(float(self.tempset_lineEdit.text()) * 100)
            self.cam.exp_out_mode = self.expoout_comboBox.currentText()
            option = self.fan_comboBox.currentText()
            index = pvc.read_enum(self.cam.handle, const.PARAM_FAN_SPEED_SETPOINT)[option]
            pvc.set_param(self.cam.handle, const.PARAM_FAN_SPEED_SETPOINT, index)
            self.cam.exp_mode = self.trig_comboBox.currentText()
            if self.rate_comboBox.currentText() == "100MHz 16bit":
                self.cam.speed_table_index = 1
                self.cam.gain = 1
            else:
                self.cam.speed_table_index = 0
            self.info_label.setText("Info: settings applied")
        except Exception as exc:
            QMessageBox.warning(self,"相机设置",str(exc))
        finally:
            self.close()

    def cancel_action(self):
        self.close()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    from PyQt6.QtWidgets import QStyleFactory
    for style in ("windowsvista", "windows"):
        if style in [k.lower() for k in QStyleFactory.keys()]:
            app.setStyle(style)
            break
    app.setWindowIcon(QIcon(resource_path("aibq1-eo42t-001.ico")))
    if "--verify-auto" in sys.argv:
        import verify_link,traceback
        test_root=PROJECT_ROOT
        try:
            verify_link.run(sys.modules[__name__],app)
        except Exception:
            (test_root/"auto-test-error.txt").write_text(traceback.format_exc(),encoding="utf8")
            sys.exit(1)
        sys.exit(0)
    if "--smoke-test" in sys.argv:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            import roi_dialog
            PROJECT_ROOT = Path(tmp)
            roi_dialog.CONFIG_PATH = config_path()
            ui = MainWin()
            ui.show()
            dlg = findatom_win(ui)
            dlg.show()
            threshold_view = st.ThresholdDialog(ui,[[5,5]],[(0,0)],[190],5,[191])
            threshold_view.show()
            editor=scpi_panel.DeviceEditor(ui,ui.ConfigFile)
            editor.show()
            app.processEvents()
            editor.reject()
            threshold_view.close()
            ui.close()
            dlg.close()
        sys.exit(0)
    ui = MainWin()
    ui.show()
    sys.exit(app.exec())
