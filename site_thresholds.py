"""Threshold vectors are always stored in confirmed ROI / AOD order."""
import csv
import hashlib
import json
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QFileDialog, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
    QPushButton, QSpinBox, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QVBoxLayout, QMessageBox)
from AAC.array_roi_2d import ordered_indices


def layout_of(config, rois):
    pos = config['Atom_position']
    if pos.get('array_mode') != '2D array':
        return None
    rows, cols = pos.getint('array_rows'), pos.getint('array_cols')
    if min(rows, cols) < 1 or rows * cols != len(rois):
        raise ValueError('二维阵列行列与 ROI 数量不一致，请重新确认编号。')
    return ordered_indices(rows, cols, pos['numbering_mode'], pos['row_order'],
                           pos['col_order'], pos['numbering_major'])


def landmark_ids(count,cells):
    if not count:
        return ()
    if not cells:
        return (0,count-1) if count>1 else (0,)
    last_r=max(r for r,c in cells)
    last_c=max(c for r,c in cells)
    return tuple(i for i,(r,c) in enumerate(cells) if r in (0,last_r) and c in (0,last_c))


def signature(config, rois, width):
    if rois is None or not len(rois):
        raise ValueError('请先寻峰并确认原子坐标。')
    data = [width, np.asarray(rois, dtype=float).tolist(), layout_of(config, rois)]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def thresholds(values, count):
    limits = np.asarray(values, dtype=float)
    if limits.shape not in ((), (count,)) or not np.isfinite(limits).all() or np.any(limits < 0):
        raise ValueError('阈值须为非负数，逐点阈值数量须与 ROI 数量一致。')
    return limits


def valid_entry(txt):
    return txt.isascii() and txt.isdigit() and len(txt)<=10 and int(txt)<=2147483647


class MatrixDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        from PyQt6.QtWidgets import QStyle, QStyleOptionViewItem
        from PyQt6.QtGui import QColor
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt,index)
        opt.text = ""
        opt.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem,opt,painter,opt.widget)
        painter.save()
        painter.setClipRect(opt.rect)
        selected = opt.state & QStyle.StateFlag.State_Selected
        painter.setPen(opt.palette.highlightedText().color() if selected else QColor("#3a4755"))
        rect = opt.rect.adjusted(6, 4, -4, -4)
        painter.drawText(rect, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                         index.data(Qt.ItemDataRole.UserRole + 1) or "")
        painter.setPen(opt.palette.highlightedText().color() if selected else QColor("#005aad"))
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(rect,Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,"阈值  " + index.data())
        painter.restore()


def read_calibration(path, rois, width):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(rois) or not rows:
        raise ValueError("点位数量与当前 ROI 不一致。")
    values = [None] * len(rois)
    frames = set()
    for row in rows:
        i = int(row["id"])
        if not 0 <= i < len(values) or values[i] is not None:
            raise ValueError("点位编号重复或越界。")
        if int(row["width_px"]) != width or not np.allclose(
                [float(row["x"]), float(row["y"])], rois[i], atol=1e-5, rtol=0):
            raise ValueError(f"ID {i} 的坐标或 ROI 边长不匹配，请核对实验。")
        if not valid_entry(row["threshold"]):
            raise ValueError(f"ID {i} 的阈值无效。")
        frames.add(int(row["frame"]))
        values[i] = int(row["threshold"])
    if len(frames) != 1 or min(frames) < 1:
        raise ValueError("标定帧编号无效或混合了不同帧。")
    return values, frames.pop()


class ThresholdDialog(QDialog):
    def __init__(self, parent, rois, cells, values, width, counts=None):
        super().__init__(parent)
        self.setWindowTitle('逐点阈值')
        self.resize(760, 550)
        self.items = []
        self.values = None
        self.counts = counts
        self.rois, self.width_px = rois, width
        main = QVBoxLayout(self)
        main.addWidget(QLabel(f'{len(rois)} 个点    ·    {width} × {width} 像素    ·    ROI 总 count 严格大于阈值时记为 1'))
        if cells is not None and counts is not None:
            main.addWidget(QLabel("每格上行显示 ID 和最近帧 count → 判定，下行为可编辑阈值。"))
        top = QHBoxLayout()
        self.uniform = QSpinBox()
        self.uniform.setRange(0, 2147483647)
        self.uniform.setValue(int(values[0]))
        top.addWidget(QLabel('批量阈值'))
        top.addWidget(self.uniform)
        for selected, text in [(True,'填入选中点'), (False,'填入全部')]:
            button = QPushButton(text)
            button.clicked.connect(lambda _, sel=selected: self.fill(sel))
            top.addWidget(button)
        load = QPushButton("导入标定 CSV")
        load.clicked.connect(self.import_calibration)
        top.addWidget(load)
        top.addStretch()
        main.addLayout(top)
        self.table = t = QTableWidget()
        main.addWidget(t)
        t.setAlternatingRowColors(True)
        if cells is None:
            t.setColumnCount(6)
            t.setRowCount(len(rois))
            t.setHorizontalHeaderLabels(['ID', 'X', 'Y', '阈值', '最近帧 count', '判定'])
            t.verticalHeader().hide()
        else:
            t.setItemDelegate(MatrixDelegate(t))
            t.setRowCount(max(r for r,c in cells)+1)
            t.setColumnCount(max(c for r,c in cells)+1)
            t.setVerticalHeaderLabels([f'行 {i}' for i in range(t.rowCount())])
            t.setHorizontalHeaderLabels([f'列 {i}' for i in range(t.columnCount())])
            t.verticalHeader().setDefaultSectionSize(max(54,t.fontMetrics().height()*2+16))
            t.horizontalHeader().setDefaultSectionSize(140)
        for i, (x,y) in enumerate(rois):
            if cells is None:
                r,c = i,3
                for col, text in enumerate([str(i), f'{x:.2f}', f'{y:.2f}', '', '—' if counts is None else f'{counts[i]:g}', '—']):
                    if col == 3:
                        continue
                    fixed = QTableWidgetItem(text)
                    fixed.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    t.setItem(i,col,fixed)
            else:
                r,c = cells[i]
            item = QTableWidgetItem(str(int(values[i])))
            item.setData(Qt.ItemDataRole.UserRole,i)
            item.setToolTip(f'ID {i}    X {x:.2f}    Y {y:.2f}')
            item.setForeground(Qt.GlobalColor.darkBlue)
            t.setItem(r,c,item)
            self.items.append(item)
        self.cells = cells
        t.itemChanged.connect(self.refresh)
        self.hint = QLabel()
        main.addWidget(self.hint)
        t.itemSelectionChanged.connect(self.describe)
        t.setCurrentItem(self.items[0])
        self.describe()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("保存并应用")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        main.addWidget(buttons)
        for item in self.items:
            self.refresh(item)

    def import_calibration(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入逐点标定", "", "CSV (*.csv)")
        if not path:
            return
        try:
            values, frame = read_calibration(path, self.rois, self.width_px)
        except (ValueError, TypeError, KeyError, OSError, csv.Error) as exc:
            QMessageBox.warning(self, "无法导入阈值", str(exc))
            return
        for item, value in zip(self.items, values):
            item.setText(str(value))
        self.hint.setText(f"已载入 F{frame} 标定值，保存后用于所有帧。请核对后应用。")

    def describe(self):
        item = self.table.currentItem()
        if item is None:
            return
        idx = item.row() if self.cells is None else item.data(Qt.ItemDataRole.UserRole)
        self.hint.setText(self.items[idx].toolTip() + '    ·    双击蓝色数字修改阈值')

    def refresh(self, item):
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is None:
            return
        txt = item.text().strip()
        valid = valid_entry(txt)
        count = self.counts[idx] if self.counts is not None else None
        bit = str(int(count > int(txt))) if valid and count is not None else '—'
        self.table.blockSignals(True)
        item.setBackground(Qt.GlobalColor.white if valid else Qt.GlobalColor.yellow)
        if self.cells is None:
            self.table.item(idx,5).setText(bit)
        else:
            label = f'ID {idx}' + (f'   {count:g} → {bit}' if count is not None else '')
            item.setData(Qt.ItemDataRole.UserRole + 1, label)
        self.table.blockSignals(False)

    def fill(self, selected):
        rows = {item.row() for item in self.table.selectedItems()} if self.cells is None else set()
        for item in self.items:
            if not selected or item.isSelected() or item.row() in rows:
                item.setText(str(self.uniform.value()))

    def accept(self):
        for i,item in enumerate(self.items):
            if not valid_entry(item.text().strip()):
                self.table.setCurrentItem(item)
                QMessageBox.warning(self,'阈值无效',f'ID {i} 请输入 0 至 2147483647 的整数。')
                return
        self.values = [int(item.text()) for item in self.items]
        super().accept()
