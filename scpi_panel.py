"""SCPI device editor. Saving edits never sends device commands."""
from uuid import uuid4
from PyQt6.QtCore import QThread, Qt
from PyQt6.QtWidgets import (QComboBox,QDialog,QFormLayout,QGridLayout,QHBoxLayout,
    QLabel,QLineEdit,QMessageBox,QPushButton,QVBoxLayout,QGroupBox)
import pyvisa
import scpi_profiles as profiles


class VisaJob(QThread):
    def __init__(self,parent,fn):
        super().__init__(parent)
        self.fn=fn
        self.value=None
        self.error=''

    def run(self):
        try:
            self.value=self.fn()
        except Exception as exc:
            self.error=str(exc) or type(exc).__name__


def connect(profile):
    manager=pyvisa.ResourceManager()
    ms=int(profile['timeout_ms'])
    device=manager.open_resource(profile['address'],open_timeout=ms)
    try:
        device.timeout=ms
    except Exception:
        device.close()
        raise
    return manager,device


class DeviceEditor(QDialog):
    def __init__(self,parent,config):
        super().__init__(parent)
        self.setWindowTitle("SCPI 设备与命令")
        self.resize(690,550)
        self.data=profiles.profiles(config)
        self.job=None
        self.uid=None
        root=QVBoxLayout(self)
        root.setContentsMargins(8,8,8,8)
        root.setSpacing(4)
        bar=QHBoxLayout()
        bar.addWidget(QLabel("设备配置"))
        self.list=QComboBox()
        bar.addWidget(self.list,1)
        for label,slot in [('新增设备',self.add),('新增通道',self.add_channel),('复制设备',self.clone),('删除本项',self.remove)]:
            b=QPushButton(label)
            b.clicked.connect(slot)
            bar.addWidget(b)
        root.addLayout(bar)
        self.settings=QGroupBox("设备与 VISA 地址")
        form=QFormLayout(self.settings)
        self.fields={k:QLineEdit() for k in profiles.DEFAULTS}
        identity=QHBoxLayout()
        identity.addWidget(self.fields['name'])
        identity.addWidget(QLabel('参数通道'))
        identity.addWidget(self.fields['channel'])
        self.fields['channel'].setPlaceholderText('如 CH1 频率')
        form.addRow("设备名称",identity)
        self.address=QComboBox()
        self.address.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.address.setMinimumContentsLength(18)
        self.address.setEditable(True)
        self.address.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.address.addItems(list(dict.fromkeys(p['address'] for p in self.data.values())))
        self.fields['address']=self.address.lineEdit()
        self.fields['address'].setPlaceholderText('TCPIP0::192.0.2.1::inst0::INSTR')
        row=QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.address,1)
        self.discover=QPushButton('枚举 VISA 地址')
        self.discover.clicked.connect(self.find_addresses)
        row.addWidget(self.discover)
        form.addRow('VISA 地址',row)
        root.addWidget(self.settings)
        self.commands=QGroupBox("设置与回读")
        form=QFormLayout(self.commands)
        self.fields['set_command'].setPlaceholderText('SOUR1:FREQ:CW {value}')
        self.fields['query_command'].setPlaceholderText('SOUR1:FREQ:CW?')
        form.addRow('设置命令',self.fields['set_command'])
        form.addRow('回读命令',self.fields['query_command'])
        self.kind=QComboBox()
        self.style=QComboBox()
        self.wrap=QComboBox()
        for k,v in profiles.TYPES.items():self.kind.addItem(v[0],k)
        for k,v in profiles.FORMATS.items():self.style.addItem(v,k)
        for k,v in profiles.PHASES.items():self.wrap.addItem(v,k)
        self.selectors={k:QComboBox() for k in ('input_unit','scan_unit','reply_unit')}
        self.selectors.update(kind=self.kind,style=self.style,wrap=self.wrap)
        self.loading=False
        self.kind.currentIndexChanged.connect(self.type_changed)
        for key,box in self.selectors.items():
            if key!='kind':box.currentIndexChanged.connect(self.selection_changed)
        self.hint=QLabel()
        self.hint.setWordWrap(True)
        form.addRow(self.hint)
        grid=QGridLayout()
        grid.setHorizontalSpacing(7)
        grid.setVerticalSpacing(3)
        specs=[('kind','参数类型'),('unit','标准单位'),('wrap','相位范围'),
               ('input_unit','手动单位'),('scan_unit','VarList 单位'),('reply_unit','回读单位'),
               ('style','数值格式'),('digits','位数'),('resolution','分辨率'),
               ('factor','扫描倍率'),('offset','偏移'),('tolerance','回读容差'),
               ('minimum','下限'),('maximum','上限'),('max_step','最大步进'),
               ('step','手动步长'),('timeout_ms','超时 (ms)')]
        for i,(key,label) in enumerate(specs):
            grid.addWidget(QLabel(label),i//3,2*(i%3))
            grid.addWidget(self.selectors.get(key,self.fields[key]),i//3,2*(i%3)+1)
        self.fields['resolution'].setPlaceholderText('可留空')
        self.fields['step'].setToolTip('按标准单位保存，主界面随输入单位换算')
        for key in ('minimum','maximum','max_step'):
            self.fields[key].setPlaceholderText('留空不限')
        self.fields['unit'].setPlaceholderText('自定义单位')
        self.fields['digits'].setToolTip('科学计数法的位数是有效数字总数')
        self.fields['channel'].setToolTip('多通道 VarList 表头用 设备名称/参数通道')
        form.addRow(grid)
        root.addWidget(self.commands)
        self.preview_box=QGroupBox("命令预览   ·   VarList 先转标准单位，再乘倍率、加偏移")
        form=QFormLayout(self.preview_box)
        self.variable=QLineEdit("0")
        form.addRow("示例变量",self.variable)
        self.preview=QLabel()
        self.preview.setTextFormat(Qt.TextFormat.PlainText)
        self.preview.setWordWrap(True)
        self.preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow(self.preview)
        root.addWidget(self.preview_box)
        self.info=QLabel("保存配置不会向设备发送命令。")
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setWordWrap(True)
        root.addWidget(self.info)
        footer=QHBoxLayout()
        footer.addStretch()
        self.save_button=QPushButton('保存并选用')
        self.save_button.clicked.connect(self.accept)
        cancel=QPushButton('取消')
        cancel.clicked.connect(self.reject)
        footer.addWidget(self.save_button)
        footer.addWidget(cancel)
        root.addLayout(footer)
        for group in (self.settings,self.commands,self.preview_box):
            group.layout().setContentsMargins(8,10,8,6)
            group.layout().setVerticalSpacing(3)
        self.list.currentIndexChanged.connect(self.select_device)
        for edit in [*self.fields.values(),self.variable]:
            edit.textChanged.connect(self.update_preview)
        self.refresh(config.get('SCPI','selected',fallback=''))
        if not self.data:
            self.add()

    def refresh(self,uid):
        self.list.blockSignals(True)
        self.list.clear()
        for k,p in self.data.items():
            self.list.addItem(profiles.label(p) or '新设备', k)
        self.list.setCurrentIndex(self.list.findData(uid) if uid in self.data else 0)
        self.list.blockSignals(False)
        self.uid=None
        self.select_device()

    def select_device(self,*_):
        self.uid=self.list.currentData()
        for box in (self.settings,self.commands,self.preview_box):
            box.setEnabled(bool(self.uid))
        if not self.uid:
            return
        self.loading=True
        for k,edit in self.fields.items():
            edit.blockSignals(True)
            edit.setText(self.data[self.uid][k])
            edit.blockSignals(False)
        self.set_selectors(self.data[self.uid])
        self.loading=False
        self.update_preview()

    def set_selectors(self,p):
        for key,box in self.selectors.items():
            if key.endswith('_unit'):
                box.clear()
                if key=='reply_unit' and p['kind']=='legacy':
                    box.addItem('未指定','')
                    for unit in profiles.TYPES['frequency'][1]:box.addItem(unit,unit)
                    if p.get(key) and box.findData(p[key])<0:box.addItem(p[key],p[key])
                else:
                    for unit in profiles.units(p):box.addItem(unit,unit)
            box.setCurrentIndex(max(0,box.findData(p.get(key))))
        self.enable_fields()

    def enable_fields(self):
        kind=self.kind.currentData()
        old=kind=='legacy'
        for key in ('input_unit','scan_unit','reply_unit'):
            self.selectors[key].setEnabled((not old or key=='reply_unit') and kind!='custom')
        self.fields['step'].setEnabled(True)
        self.fields['unit'].setReadOnly(kind not in ('legacy','custom'))
        self.style.setEnabled(kind not in ('legacy','frequency','switch'))
        self.wrap.setEnabled(kind=='phase')
        self.fields['digits'].setEnabled(self.style.currentData() in ('fixed','significant','scientific'))
        self.fields['resolution'].setEnabled(not old and kind!='switch')
        self.hint.setText('旧版频率命令请指定回读单位。若 80 MHz 回读为 80000000，请选 Hz。其他参数保留原设置。' if old else
            '用 {value} 插入标准单位数值。偏移、容差、分辨率及步进均按标准单位填写。')

    def selection_changed(self,*_):
        if self.loading or not self.uid:return
        self.loading=True
        for key,box in self.selectors.items():
            self.fields[key].setText(box.currentData() or '')
        self.enable_fields()
        self.loading=False
        self.update_preview()

    def type_changed(self,*_):
        if self.loading or not self.uid:return
        kind=self.kind.currentData()
        self.loading=True
        defaults=profiles.defaults_for(kind)
        for key,v in defaults.items():self.fields[key].setText(v)
        self.set_selectors(defaults)
        self.loading=False
        self.update_preview()

    def update_preview(self,*_):
        if self.loading or not self.uid:
            return
        profile=self.data[self.uid]
        profile.update({k:edit.text().strip() for k,edit in self.fields.items()})
        if profile['kind']=='custom':
            for key in ('input_unit','scan_unit','reply_unit'):profile[key]=profile['unit']
        self.list.setItemText(self.list.currentIndex(),profiles.label(profile) or '新设备')
        try:
            write,target=profiles.command(profile,self.variable.text())
            self.preview.setText(f"写入    {write}\n回读    {profile['query_command']}      期望 {target} ± {profile['tolerance']} {profiles.standard(profile)}")
        except ValueError as exc:
            self.preview.setText(str(exc))

    def add(self,checked=False,original=None):
        uid=uuid4().hex[:12]
        p=dict(original or profiles.DEFAULTS)
        if original:
            p['name']+=' 副本'
        self.data[uid]=p
        self.refresh(uid)
        self.fields['name'].setFocus()

    def add_channel(self):
        if not self.uid:return
        src=self.data[self.uid]
        uid=uuid4().hex[:12]
        self.data[uid]=dict(profiles.DEFAULTS,name=src['name'],address=src['address'],
                            channel='新通道',timeout_ms=src['timeout_ms'])
        self.refresh(uid)
        self.fields['channel'].selectAll()
        self.fields['channel'].setFocus()

    def clone(self):
        if self.uid:
            self.add(original=self.data[self.uid])

    def remove(self):
        if self.uid:
            del self.data[self.uid]
            self.refresh(next(iter(self.data),''))

    def find_addresses(self):
        self.discover.setEnabled(False)
        self.save_button.setEnabled(False)
        self.info.setText("正在枚举 VISA 资源…")
        self.job=VisaJob(self,lambda: pyvisa.ResourceManager().list_resources('?*'))
        self.job.finished.connect(self.found)
        self.job.start()

    def found(self):
        job=self.job
        self.job=None
        self.discover.setEnabled(True)
        self.save_button.setEnabled(True)
        if job.error:
            self.info.setText('枚举失败，可手动输入。'+job.error)
        else:
            before=self.address.currentText()
            self.address.blockSignals(True)
            self.fields['address'].blockSignals(True)
            for addr in job.value:
                if self.address.findText(addr)<0:
                    self.address.addItem(addr)
            self.address.setEditText(before)
            self.fields['address'].blockSignals(False)
            self.address.blockSignals(False)
            self.info.setText(f"发现 {len(job.value)} 个 VISA 地址，可下拉选择或手动输入。")
        job.deleteLater()

    def reject(self):
        if self.job is None:
            super().reject()

    def accept(self):
        if self.job is not None:
            return
        names=set()
        addresses={}
        for uid,p in self.data.items():
            try:
                profiles.validate(p)
                key=profiles.label(p).casefold()
                if key in names:raise ValueError('设备与通道组合重复，请修改通道名称')
                if addresses.setdefault(p['name'],p['address'])!=p['address']:
                    raise ValueError('同名设备的各通道应使用同一 VISA 地址')
                names.add(key)
            except ValueError as exc:
                self.list.setCurrentIndex(self.list.findData(uid))
                self.info.setText(str(exc))
                return
        super().accept()
