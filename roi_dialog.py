import sys
import os
import json, tempfile
from PyQt6.QtGui import QValidator
from calibration import check_side, MAX_SIDE, windows
import site_thresholds as st
from PyQt6.QtWidgets import QCheckBox, QSpinBox, QPushButton
import re
from configparser import ConfigParser
from pathlib import Path
import time

from atom_pos_dialog import Ui_Dialog
from PyQt6 import QtCore
# from PyQt6 import QtGui
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QComboBox,
    QLineEdit,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import numpy as np
from PIL import Image


# from mpl_toolkits.mplot3d import Axes3D
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
import matplotlib
import matplotlib.cbook as cbook


from AAC.array_roi_2d import ArraySite, fit_numbered_array, ordered_indices


if getattr(sys, "frozen", False):
    CONFIG_PATH = Path(sys.executable).resolve().parent / "CONFIG.ini"
else:
    CONFIG_PATH = Path(__file__).resolve().parent / "CONFIG.ini"


class OddSide(QSpinBox):
    def __init__(self):
        super().__init__()
        self.setRange(1,MAX_SIDE)
        self.setSingleStep(2)
        self.setKeyboardTracking(False)
        self.setValue(5)
        self.setToolTip(f"输入 1–{MAX_SIDE} 的奇数。偶数或无效输入会保留上一次有效值。")

    def validate(self, text, pos):
        state, text, pos = super().validate(text,pos)
        if state == QValidator.State.Acceptable and self.valueFromText(text) % 2 == 0:
            state = QValidator.State.Intermediate
        return state, text, pos

    def setValue(self, value):
        super().setValue(check_side(value))


class findatom_win(QDialog, Ui_Dialog):
    def __init__(self, parent=None):
        super(findatom_win, self).__init__(parent)
        self.counts = None

        self.rois = None
        self.sites = []
        self.yc = None
        self.xc = None
        self.mean_img = None
        self.setupUi(self)
        self.setWindowTitle("Find atom ROIs")

        self.ConfigFile = ConfigParser(interpolation=None)
        self.ConfigFile.read(CONFIG_PATH, encoding="utf8")
        self._ensure_config_defaults()
        try:
            self.width_px = check_side(self.ConfigFile.getint("Atom_Detect_Threshold","width",fallback=5))
        except ValueError:
            self.width_px = 5
        self.initial_width = self.width_px

        self.last_data_folder = self.ConfigFile.get("Atom_position", "Last_Data_Folder", fallback="")
        last_no_trap = self.ConfigFile.getint("Atom_position", "Number_trap", fallback=20)
        last_no_cycle = self.ConfigFile.getint("Atom_position", "Number_per_cycle", fallback=3)
        last_rows = self.ConfigFile.getint("Atom_position", "Array_rows", fallback=5)
        last_cols = self.ConfigFile.getint("Atom_position", "Array_cols", fallback=5)
        self.Folder_lineEdit.setText(self.last_data_folder)
        self.no_lineEdit.setText(str(last_no_trap))
        self.Number_lineEdit.setText(str(last_no_cycle))
        self.rows_lineEdit = QLineEdit(str(last_rows))
        self.cols_lineEdit = QLineEdit(str(last_cols))
        self.array_mode_combo = QComboBox()
        self.array_mode_combo.addItems(["2D array", "1D list"])
        self.numbering_combo = QComboBox()
        self.numbering_combo.addItems(["row-major", "snake"])
        self.major_combo = QComboBox()
        self.major_combo.addItems(["rows", "columns"])
        self.row_order_combo = QComboBox()
        self.row_order_combo.addItems(["top-to-bottom", "bottom-to-top"])
        self.col_order_combo = QComboBox()
        self.col_order_combo.addItems(["left-to-right", "right-to-left"])
        self._restore_combo(self.array_mode_combo, self.ConfigFile.get("Atom_position", "Array_mode", fallback="2D array"))
        self._restore_combo(self.numbering_combo, self.ConfigFile.get("Atom_position", "Numbering_mode", fallback="row-major"))
        self._restore_combo(self.major_combo, self.ConfigFile.get("Atom_position", "Numbering_major", fallback="rows"))
        self._restore_combo(self.row_order_combo, self.ConfigFile.get("Atom_position", "Row_order", fallback="top-to-bottom"))
        self._restore_combo(self.col_order_combo, self.ConfigFile.get("Atom_position", "Col_order", fallback="left-to-right"))

        self.Folder_toolButton.clicked.connect(self.select_folder)
        self.Positions_pushButton.clicked.connect(self.find_atom_positions)
        self.ROI_tableWidget.itemSelectionChanged.connect(self.selectatom)
        self.buttonBox.accepted.disconnect()
        self.buttonBox.accepted.connect(self.ok_action)
        self.worker = None
        self.cancelled = False
        self.pending = False
        self.sort_checkBox.setChecked(self.ConfigFile.getboolean("Atom_position","vertical",fallback=True))
        self.reverse_checkBox.setChecked(self.ConfigFile.getboolean("Atom_position","reverse",fallback=False))

        self.ImgFlag = False
        self.prepareImgCanvas()
        self._build_modern_layout()
        self.setWindowTitle("原子寻峰与编号")
        self.Folder_label.setText("图像目录")
        self.sort_checkBox.setText("按纵坐标排序")
        self.reverse_checkBox.setText("反向编号")
        self.ROI_tableWidget.verticalHeader().setVisible(False)
        self.ROI_tableWidget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.buttonBox.button(self.buttonBox.StandardButton.Ok).setText("确定")
        self.buttonBox.button(self.buttonBox.StandardButton.Cancel).setText("取消")
        self._load_saved_roi_preview()
        self.array_mode_combo.currentIndexChanged.connect(self.update_mode)
        self.update_mode()

    def update_mode(self):
        grid = self.array_mode_combo.currentIndex() == 0
        for field in (self.rows_lineEdit, self.cols_lineEdit, self.major_combo, self.numbering_combo,
                      self.row_order_combo, self.col_order_combo):
            field.setEnabled(grid)
        for field in (self.sort_checkBox, self.reverse_checkBox, self.no_lineEdit):
            field.setEnabled(not grid)

    def _ensure_config_defaults(self):
        if not self.ConfigFile.has_section("Atom_position"):
            self.ConfigFile.add_section("Atom_position")
        defaults = {
            "Last_Data_Folder": "",
            "Number_trap": "20",
            "Number_per_cycle": "3",
            "Atom_ROI": "",
            "Array_mode": "2D array",
            "Array_rows": "5",
            "Array_cols": "5",
            "Numbering_mode": "row-major",
            "Numbering_major": "rows",
            "Row_order": "top-to-bottom",
            "Col_order": "left-to-right",
        }
        for key, value in defaults.items():
            if not self.ConfigFile.has_option("Atom_position", key):
                self.ConfigFile.set("Atom_position", key, value)

    @staticmethod
    def _restore_combo(combo, value):
        index = combo.findText(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    @staticmethod
    def _parse_roi_text(roistr):
        nums = list(map(float, re.findall(r"[-+]?\d*\.?\d+", roistr or "")))
        if len(nums) < 2:
            return None
        return np.array(list(zip(nums[0::2], nums[1::2])), dtype=float)

    def _mean_image_path(self):
        return CONFIG_PATH.parent / "AtomROI_mean_image.tif"

    def _save_mean_image_preview(self):
        if self.mean_img is None:
            return
        image = np.asarray(self.mean_img)
        if image.ndim != 2:
            image = image[..., 0]
        out = self._mean_image_path()
        if np.issubdtype(image.dtype, np.floating):
            save_image = image.astype(np.float32)
        else:
            save_image = image
        Image.fromarray(save_image).save(out)

    def _load_saved_roi_preview(self):
        path = self._mean_image_path()
        rois = self._parse_roi_text(self.ConfigFile.get("Atom_position", "Atom_ROI", fallback=""))
        if rois is not None:
            self.rois = rois
            self.xc = rois[:, 0]
            self.yc = rois[:, 1]
            if self.array_mode_combo.currentIndex() == 0:
                self._restore_sites_from_config()
            self._fill_roi_table()
        if path.exists():
            try:
                with Image.open(path) as im:
                    self.mean_img = np.array(im)
            except Exception:
                return
            self._draw_roi_preview("Saved mean image")

    def _restore_sites_from_config(self):
        self.sites = []
        if self.rois is None:
            return
        rows = self.ConfigFile.getint("Atom_position", "Array_rows", fallback=0)
        cols = self.ConfigFile.getint("Atom_position", "Array_cols", fallback=0)
        if rows * cols != len(self.rois):
            return
        mode = self.ConfigFile.get("Atom_position", "Numbering_mode", fallback="row-major")
        row_order = self.ConfigFile.get("Atom_position", "Row_order", fallback="top-to-bottom")
        col_order = self.ConfigFile.get("Atom_position", "Col_order", fallback="left-to-right")
        major = self.ConfigFile.get("Atom_position", "Numbering_major", fallback="rows")
        cells = ordered_indices(rows, cols, mode, row_order, col_order, major)
        self.sites = [
            ArraySite(site_id, row, col, float(self.rois[site_id, 0]), float(self.rois[site_id, 1]))
            for site_id, (row, col) in enumerate(cells)
        ]

    def _fill_roi_table(self):
        if self.rois is None:
            self.ROI_tableWidget.setRowCount(0)
            return
        if self.sites:
            self.ROI_tableWidget.setColumnCount(5)
            self.ROI_tableWidget.setHorizontalHeaderLabels(["ID", "Row", "Col", "X", "Y"])
            self.ROI_tableWidget.setRowCount(len(self.sites))
            for row_index, site in enumerate(self.sites):
                values = [str(site.site_id), str(site.row), str(site.col), f"{site.x:.2f}", f"{site.y:.2f}"]
                for col_index, value in enumerate(values):
                    self.ROI_tableWidget.setItem(row_index, col_index, QTableWidgetItem(value))
        else:
            self.ROI_tableWidget.setColumnCount(3)
            self.ROI_tableWidget.setHorizontalHeaderLabels(["ID", "X", "Y"])
            self.ROI_tableWidget.setRowCount(len(self.rois))
            for row_index, (x, y) in enumerate(self.rois):
                self.ROI_tableWidget.setItem(row_index, 0, QTableWidgetItem(str(row_index)))
                self.ROI_tableWidget.setItem(row_index, 1, QTableWidgetItem(f"{x:.2f}"))
                self.ROI_tableWidget.setItem(row_index, 2, QTableWidgetItem(f"{y:.2f}"))

    def _draw_roi_preview(self, title=None, selected_index=None):
        self.ImgFigure.ax.cla()
        if self.mean_img is not None:
            self.ImgFigure.ax.imshow(self.mean_img)
        if self.xc is not None and self.yc is not None:
            half = self.width_px / 2
            boxes = []
            landmarks=st.landmark_ids(len(self.xc),[(site.row,site.col) for site in self.sites])
            for i,(x,y) in enumerate(zip(self.xc,self.yc)):
                x0,y0 = round(x)-half, round(y)-half
                x1,y1 = x0+self.width_px,y0+self.width_px
                boxes.append([(x0,y0),(x0,y1),(x1,y1),(x1,y0),(x0,y0)])
                if i in landmarks:
                    self.ImgFigure.ax.text(x1,y0,str(i),color="cyan",fontsize=7)
            self.ImgFigure.ax.add_collection(LineCollection(boxes,colors="#ff573f",linewidths=1),autolim=False)
            if selected_index is not None and 0 <= selected_index < len(boxes):
                self.ImgFigure.ax.add_collection(LineCollection([boxes[selected_index]],colors="yellow",linewidths=2),autolim=False)
        if title:
            self.ImgFigure.ax.set_title(title)
        self.ImgFlag = self.mean_img is not None and self.xc is not None and self.yc is not None
        self.ImgFigure.draw_idle()

    def _build_modern_layout(self):
        self.setWindowTitle("原子寻峰与编号")
        self.resize(1240, 740)
        self.setMinimumSize(900, 560)

        title = QLabel("原子寻峰与编号")
        title.setObjectName("DialogTitle")
        subtitle = QLabel("从首帧开始，每隔一个周期取一帧求平均。")
        subtitle.setObjectName("DialogSubtitle")
        subtitle.setWordWrap(True)

        source_card = self._make_card("图像来源")
        source_grid = QGridLayout(source_card)
        source_grid.setContentsMargins(8, 16, 8, 8)
        source_grid.setHorizontalSpacing(8)
        source_grid.setVerticalSpacing(6)
        source_grid.addWidget(self.Folder_label, 0, 0)
        source_grid.addWidget(self.Folder_lineEdit, 1, 0)
        source_grid.addWidget(self.Folder_toolButton, 1, 1)

        detect_card = self._make_card("寻峰设置")
        detect_grid = QGridLayout(detect_card)
        detect_grid.setContentsMargins(8, 16, 8, 8)
        detect_grid.setHorizontalSpacing(8)
        detect_grid.setVerticalSpacing(6)
        detect_grid.addWidget(self.Number_label, 0, 0)
        detect_grid.addWidget(self.Number_lineEdit, 0, 1)
        detect_grid.addWidget(self.no_label, 1, 0)
        detect_grid.addWidget(self.no_lineEdit, 1, 1)
        detect_grid.addWidget(QLabel("模式"), 2, 0)
        detect_grid.addWidget(self.array_mode_combo, 2, 1)
        detect_grid.addWidget(QLabel("行数"), 3, 0)
        detect_grid.addWidget(self.rows_lineEdit, 3, 1)
        detect_grid.addWidget(QLabel("列数"), 4, 0)
        detect_grid.addWidget(self.cols_lineEdit, 4, 1)
        detect_grid.addWidget(QLabel("编号方式"), 5, 0)
        detect_grid.addWidget(self.numbering_combo, 5, 1)
        detect_grid.addWidget(QLabel("优先方向"), 6, 0)
        detect_grid.addWidget(self.major_combo, 6, 1)
        detect_grid.addWidget(QLabel("行方向"), 7, 0)
        detect_grid.addWidget(self.row_order_combo, 7, 1)
        detect_grid.addWidget(QLabel("列方向"), 8, 0)
        detect_grid.addWidget(self.col_order_combo, 8, 1)
        detect_grid.addWidget(self.sort_checkBox, 9, 0, 1, 2)
        detect_grid.addWidget(self.reverse_checkBox, 10, 0, 1, 2)
        detect_grid.addWidget(self.Positions_pushButton, 11, 0, 1, 2)

        action_card = self._make_card("确认坐标")
        action_layout = QVBoxLayout(action_card)
        action_layout.setContentsMargins(8, 16, 8, 8)
        self.buttonBox.setOrientation(QtCore.Qt.Orientation.Horizontal)
        self.feedback = QLabel("确认后才会保存坐标。")
        self.feedback.setWordWrap(True)
        action_layout.addWidget(self.feedback)
        action_layout.addWidget(self.buttonBox)
        self.controls = (source_card, detect_card)

        left_panel = QWidget()
        left_panel.setObjectName("LeftPanel")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 8, 10, 8)
        left_layout.setSpacing(6)
        left_layout.addWidget(title)
        left_layout.addWidget(subtitle)
        left_layout.addWidget(source_card)
        left_layout.addWidget(detect_card)
        left_layout.addWidget(action_card)
        left_layout.addStretch(1)

        image_card = self._make_card("图像与 count 直方图")
        image_layout = QVBoxLayout(image_card)
        image_layout.setContentsMargins(8, 16, 8, 8)
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("方形 ROI 积分边长（奇数）"))
        self.window_size = OddSide()
        self.window_size.setValue(self.width_px)
        self.window_size.setMinimumWidth(76)
        size_row.addWidget(self.window_size)
        self.square_label = QLabel(f"{self.width_px} × {self.width_px} 像素")
        size_row.addWidget(self.square_label)
        size_row.addStretch()
        image_layout.addLayout(size_row)
        self.window_size.valueChanged.connect(self.change_side)
        self.auto_calibrate = QCheckBox("寻峰时按各点 count 直方图自动标定重排列阈值")
        fitbar=QHBoxLayout()
        self.auto_calibrate.setText("自动标定逐点阈值")
        self.fitmode=QComboBox()
        self.fitmode.addItems(["双高斯（失败回退谷底）","直方图谷底"])
        fitbar.addWidget(self.auto_calibrate)
        fitbar.addWidget(self.fitmode)
        image_layout.addLayout(fitbar)
        self.fit_info=QLabel()
        self.fit_info.setWordWrap(True)
        image_layout.addWidget(self.fit_info)
        self.hist_tools = QWidget()
        tools = QHBoxLayout(self.hist_tools)
        tools.setContentsMargins(0,0,0,0)
        self.show_hist = QCheckBox("显示直方图")
        self.show_hist.toggled.connect(self.selectatom)
        self.limit_label = QLabel()
        self.limit_box = QSpinBox()
        self.limit_box.setRange(0,2147483647)
        self.limit_box.setKeyboardTracking(False)
        self.limit_box.valueChanged.connect(self.set_limit)
        retry = QPushButton("下一待核点")
        retry.clicked.connect(self.next_uncertain)
        for widget in (self.show_hist,self.limit_label,self.limit_box,retry):
            tools.addWidget(widget)
        image_layout.addWidget(self.hist_tools)
        self.fit_info.clear()
        self.hist_tools.hide()
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        image_layout.addWidget(self.summary)
        image_layout.addWidget(self.verticalLayoutWidget)

        table_card = self._make_card("原子位置")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(8, 16, 8, 8)
        self.ROI_tableWidget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.ROI_tableWidget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.ROI_tableWidget.horizontalHeader().setMinimumSectionSize(54)
        self.ROI_tableWidget.setAlternatingRowColors(True)
        table_layout.addWidget(self.ROI_tableWidget)

        right_splitter = QSplitter(QtCore.Qt.Orientation.Horizontal)
        right_splitter.addWidget(image_card)
        right_splitter.addWidget(table_card)
        right_splitter.setStretchFactor(0, 1)
        right_splitter.setStretchFactor(1, 0)
        right_splitter.setSizes([570, 355])

        main_splitter = QSplitter(QtCore.Qt.Orientation.Horizontal)
        main_splitter.addWidget(left_panel)
        main_splitter.addWidget(right_splitter)
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)
        main_splitter.setChildrenCollapsible(False)
        main_splitter.setSizes([300, 800])

        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.addWidget(main_splitter)

        left_panel.setMinimumWidth(280)
        left_panel.setMaximumWidth(360)
        image_card.setMinimumSize(460, 360)
        table_card.setMinimumWidth(220)
        self.verticalLayoutWidget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.ImgFigure.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.Folder_lineEdit.setMinimumHeight(28)
        self.Number_lineEdit.setMinimumHeight(28)
        self.no_lineEdit.setMinimumHeight(28)
        self.rows_lineEdit.setMinimumHeight(28)
        self.cols_lineEdit.setMinimumHeight(28)
        for combo in [self.array_mode_combo, self.numbering_combo, self.major_combo, self.row_order_combo, self.col_order_combo]:
            combo.setMinimumHeight(28)
        self.Folder_toolButton.setMinimumHeight(28)
        self.Positions_pushButton.setMinimumHeight(30)
        self.Positions_pushButton.setText("开始寻峰")
        self.Number_label.setText("每周期帧数")
        self.no_label.setText("光阱数")

    def _make_card(self, title):
        card = QGroupBox(title)
        card.setObjectName("Card")
        return card

    def select_folder(self):
        foldername = QFileDialog.getExistingDirectory(self, "Select Directory", self.last_data_folder)
        if foldername:
            self.Folder_lineEdit.setText(foldername)

    def find_atom_positions(self):
        if self.worker:
            return
        try:
            grid = None
            if self.array_mode_combo.currentIndex() == 0:
                grid = dict(rows=int(self.rows_lineEdit.text()), cols=int(self.cols_lineEdit.text()),
                            mode=self.numbering_combo.currentText(), major=self.major_combo.currentText(),
                            row_order=self.row_order_combo.currentText(), col_order=self.col_order_combo.currentText())
            self.options = dict(gaussian=self.fitmode.currentIndex()==0,calibration_width=self.width_px if self.auto_calibrate.isChecked() else 0,folder=self.Folder_lineEdit.text(), step=int(self.Number_lineEdit.text()),
                                count=0 if grid else int(self.no_lineEdit.text()), grid=grid,
                                vertical=self.sort_checkBox.isChecked(), reverse=self.reverse_checkBox.isChecked())
            self.tmp = tempfile.TemporaryDirectory()
            self.root = Path(self.tmp.name)
            (self.root/'input.json').write_text(json.dumps(self.options), encoding='utf8')
        except Exception as exc:
            self.feedback.setText(str(exc))
            return
        self.cancelled = False
        self.pending = False
        self.counts = None
        self.fit_info.clear()
        self.hist_tools.hide()
        self.summary.clear()
        self.set_busy(True)
        self.feedback.setText("正在寻峰，取消可中止（60 秒超时）")
        proc = self.worker = QtCore.QProcess(self)
        proc.finished.connect(self.completed)
        proc.errorOccurred.connect(self.process_error)
        self.timer = QtCore.QTimer(proc)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.timeout)
        self.timer.start(60000)
        self.timed_out = False
        args = [] if getattr(sys, 'frozen', False) else [str(Path(__file__).with_name('app.py'))]
        proc.start(sys.executable, args + ['--peak-job', self.tmp.name])

    def change_side(self, width):
        self.width_px = check_side(width)
        self.square_label.setText(f"{width} × {width} 像素")
        if self.counts is not None:
            self.counts = None
            self.fit_info.clear()
            self.hist_tools.hide()
            self.summary.clear()
            self._fill_roi_table()
        if self.mean_img is not None:
            self._draw_roi_preview("Mean image", self.ROI_tableWidget.currentRow())
        if self.auto_calibrate.isChecked():
            self.feedback.setText("边长已改变，请重新寻峰标定或取消自动标定。")
        else:
            self.feedback.setText("确定后应用边长。请核对积分阈值。")

    def set_busy(self, busy):
        self.window_size.setEnabled(not busy)
        self.auto_calibrate.setEnabled(not busy)
        self.fitmode.setEnabled(not busy)
        for card in self.controls:
            card.setEnabled(not busy)
        self.buttonBox.button(self.buttonBox.StandardButton.Ok).setEnabled(not busy)

    def timeout(self):
        self.timed_out = True
        self.worker.kill()

    def process_error(self, error):
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self.completed(-1)

    def completed(self, code, status=None):
        proc = self.worker
        if proc is None:
            return
        self.timer.stop()
        self.worker = None
        self.set_busy(False)
        try:
            if self.cancelled:
                return
            if self.timed_out:
                raise ValueError("寻峰超时，请减少图像数量后重试。")
            if code:
                raise ValueError("寻峰进程异常退出，请检查运行环境。")
            if (self.root/'error.txt').exists():
                raise ValueError((self.root/'error.txt').read_text(encoding='utf8'))
            with np.load(self.root/'result.npz', allow_pickle=False) as result:
                self.rois, self.mean_img = result['xy'], result['mean']
                title = str(result['title'])
                if 'counts' in result:
                    counts,limits,states = result['counts'],result['limits'],result['states']
                    self.fits=result['fits']
            self.xc, self.yc = self.rois.T
            self.no_lineEdit.setText(str(len(self.rois)))
            self.sites = []
            opt = self.options
            settings = dict(Last_Data_Folder=opt['folder'], Number_trap=len(self.rois),
                            Number_per_cycle=opt['step'], Array_mode=self.array_mode_combo.currentText(),
                            vertical=opt['vertical'], reverse=opt['reverse'],
                            Atom_ROI="".join(str(list(map(float, pt))) for pt in self.rois))
            if opt['grid']:
                settings.update(Array_rows=opt['grid']['rows'], Array_cols=opt['grid']['cols'],
                                Numbering_mode=opt['grid']['mode'], Numbering_major=opt['grid']['major'],
                                Row_order=opt['grid']['row_order'], Col_order=opt['grid']['col_order'])
            for k,v in settings.items():
                self.ConfigFile.set('Atom_position', k, str(v))
            if opt['grid']:
                self._restore_sites_from_config()
            self._fill_roi_table()
            self._draw_roi_preview(title)
            self.feedback.setText("请核对编号与静态表行序，再按确定。")
            if opt["calibration_width"]:
                self.prepare_calibration(counts,limits,states)
            self.pending = True
        except Exception as exc:
            self.feedback.setText(str(exc))
            self.buttonBox.button(self.buttonBox.StandardButton.Ok).setEnabled(False)
        finally:
            proc.deleteLater()
            self.tmp.cleanup()

    def reject(self):
        if self.worker:
            self.cancelled = True
            self.worker.kill()
        super().reject()

    def prepareImgCanvas(self):
        self.ImgFigure = Figure_Canvas()
        self.verticalLayout.addWidget(self.ImgFigure)

    def prepare_calibration(self,counts,limits,states):
        self.counts = counts
        self.states = list(states)
        self.limits = limits.copy()
        parent = self.parent()
        current = st.signature(self.ConfigFile,self.rois,self.width_px)
        old = self.ConfigFile.get("Atom_Detect_Threshold","signature",fallback="")
        previous = getattr(parent,"site_limits",None)
        use_old = (current == old and previous is not None and len(previous)==len(limits)
                   and parent.use_sites.isChecked())
        base = parent.photon_count_threshold_lineEdit.text().strip() if hasattr(parent,"photon_count_threshold_lineEdit") else "190"
        if not st.valid_entry(base):
            raise ValueError("请先输入有效全局阈值。")
        self.fallback = "原逐点值" if use_old else f"全局值 {base}"
        self.uncertain = set(np.flatnonzero(limits<0).tolist())
        for i in self.uncertain:
            self.limits[i] = previous[i] if use_old else int(base)
        table=self.ROI_tableWidget
        self.limit_column=table.columnCount()
        table.setColumnCount(self.limit_column+1)
        table.setHorizontalHeaderItem(self.limit_column,QTableWidgetItem("阈值"))
        for i in range(len(limits)):
            self.mark_row(i)
        self.hist_tools.show()
        self.show_hist.setChecked(True)
        self.update_summary()
        table.selectRow(min(self.uncertain,default=0))
        self.selectatom()
        self.feedback.setText("在右表选择点位核对阈值。确定后用于重排列。")

    def mark_row(self,i):
        item=QTableWidgetItem(str(self.limits[i]))
        if i in self.uncertain:
            item.setBackground(QtCore.Qt.GlobalColor.yellow)
        item.setToolTip(self.states[i])
        self.ROI_tableWidget.setItem(i,self.limit_column,item)

    def update_summary(self):
        msg = f"{len(self.counts)} 帧   ·   自动 {sum(x in ('自动','谷底','双高斯') for x in self.states)} 点   ·   手动 {self.states.count('手动')} 点"
        if self.uncertain:
            msg += f"   ·   黄色 {len(self.uncertain)} 点待核，暂用{self.fallback}"
        self.summary.setText(msg)

    def next_uncertain(self):
        if self.uncertain:
            index = self.ROI_tableWidget.currentRow()
            self.ROI_tableWidget.selectRow(next((i for i in sorted(self.uncertain) if i>index),min(self.uncertain)))
            self.show_hist.setChecked(True)

    def set_limit(self,value):
        row=self.ROI_tableWidget.currentRow()
        if self.counts is None or not 0<=row<len(self.limits):
            return
        self.limits[row]=value
        self.uncertain.discard(row)
        self.states[row]="手动"
        self.fits[row]=np.nan
        self.mark_row(row)
        self.update_summary()
        self.selectatom()

    def selectatom(self,*_):
        if self.ImgFlag and self.xc is not None and self.yc is not None:
            row = self.ROI_tableWidget.currentRow()
            if row < 0 or row >= len(self.xc):
                return
            if self.counts is not None:
                self.limit_box.blockSignals(True)
                self.limit_box.setValue(int(self.limits[row]))
                self.limit_box.blockSignals(False)
                self.limit_label.setText(f"ID {row} · {self.states[row]} · 阈值")
                if self.show_hist.isChecked():
                    ax=self.ImgFigure.ax
                    ax.clear()
                    ax.set_aspect("auto")
                    data=self.counts[:,row]
                    heights,edges,_=ax.hist(data,bins=min(96,max(12,int(np.sqrt(len(data))*2))),color="#2779bb")
                    self.fit_info.clear()
                    if np.isfinite(self.fits[row]).all():
                        m0,m1,s0,s1,w0,w1,fp,fn,fid=self.fits[row]
                        x=np.linspace(edges[0],edges[-1],450)
                        for mu,sigma,weight,color in [(m0,s0,w0,'#13406c'),(m1,s1,w1,'#009050')]:
                            scale=len(data)*(edges[1]-edges[0])*weight/(sigma*np.sqrt(2*np.pi))
                            ax.plot(x,scale*np.exp(-.5*((x-mu)/sigma)**2),color=color)
                        self.fit_info.setText(f"空阱 {m0:.1f} ± {s0:.1f}   有原子 {m1:.1f} ± {s1:.1f}   拟合占比 {w1:.1%}"+chr(10)+
                            f"估计误报 {fp:.2%}   漏报 {fn:.2%}   平衡保真度 {fid:.2%}")
                    ax.axvline(self.limits[row],color="#b04020",lw=2,label=f"Threshold {self.limits[row]}")
                    ax.set_title(f"ID {row}   |   {np.sum(data>self.limits[row])} / {len(data)} loaded")
                    ax.set_xlabel("ROI total count")
                    ax.set_ylabel("Frames")
                    ax.set_ylim(0,ax.get_ylim()[1]*1.18)
                    ax.legend()
                    self.ImgFigure.draw_idle()
                    return
            self.fit_info.clear()
            self._draw_roi_preview("Mean image", selected_index=row)

    def ok_action(self):
        if self.worker:
            return
        if not self.pending and self.width_px == self.initial_width and self.ConfigFile.get("Atom_Detect_Threshold","width",fallback="5")==str(self.width_px):
            return self.reject()
        if self.auto_calibrate.isChecked() and self.counts is None:
            self.feedback.setText("请点击开始寻峰，计算逐点直方图。")
            return
        try:
            if self.pending and self.mean_img is not None:
                windows(self.rois,self.width_px,self.mean_img.shape)
            if self.pending:
                owner=self.parent()
                if getattr(owner,'bound_geometry',None) is not None:
                    geometry=owner.sensor_region()
                    if self.mean_img is not None and list(self.mean_img.shape[:2])!=geometry[-2:][::-1]:
                        raise ValueError('标定图与当前相机区域尺寸不同，请核对 ROI 后再确认')
                    self.ConfigFile['Atom_position']['camera_geometry']=json.dumps(geometry)
                else:
                    self.ConfigFile.remove_option('Atom_position','camera_geometry')
            section="Atom_Detect_Threshold"
            if not self.ConfigFile.has_section(section):
                self.ConfigFile.add_section(section)
            self.ConfigFile.set(section,"width",str(check_side(self.width_px)))
            if self.counts is not None and self.auto_calibrate.isChecked():
                if self.uncertain:
                    answer = QMessageBox.question(self,"核对未分离点",
                        f"{len(self.uncertain)} 个点未可靠分离。确认对这些点使用{self.fallback}并应用其余阈值？",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
                    if answer != QMessageBox.StandardButton.Yes:
                        return
                self.ConfigFile[section].update(dict(active="True",width=str(self.width_px),
                    signature=st.signature(self.ConfigFile,self.rois,self.width_px),
                    states=json.dumps(list(map(str,self.states)),ensure_ascii=False),
                    fits=json.dumps([r.tolist() if np.isfinite(r).all() else None for r in self.fits]),
                    values=json.dumps(self.limits.tolist())))
            elif self.counts is not None:
                self.counts = None
            tmp = CONFIG_PATH.with_suffix('.ini.new')
            with tmp.open('w', encoding='utf8') as f:
                self.ConfigFile.write(f)
            if self.pending:
                self._save_mean_image_preview()
            tmp.replace(CONFIG_PATH)
            self.accept()
        except Exception as exc:
            self.feedback.setText(str(exc))


class Figure_Canvas(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(dpi=100)
        super(Figure_Canvas, self).__init__(self.fig)
        self.ax = self.fig.add_subplot(111)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    ui = findatom_win()
    ui.show()
    sys.exit(app.exec())
