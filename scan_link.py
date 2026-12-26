"""Local single-camera handshake. No network, executable commands or remote save paths."""
import hashlib,json,os,time,uuid
from pathlib import Path

def location(address):
    key=hashlib.sha256(json.dumps(list(address),ensure_ascii=False).encode()).hexdigest()
    path=Path(os.environ['LOCALAPPDATA'])/'PyBSI_AOD'/'sync-v1'/key
    path.mkdir(parents=True,exist_ok=True)
    return path

def send(path,**msg):
    tmp=path.with_suffix('.'+uuid.uuid4().hex)
    try:
        tmp.write_text(json.dumps(dict(msg,stamp=time.time()),ensure_ascii=False),encoding='utf8')
        for attempt in range(4):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                if attempt==3:raise
                time.sleep(.005)
    finally:tmp.unlink(missing_ok=True)

def recv(path):
    try:
        data=json.loads(path.read_text(encoding='utf8'))
        return data if isinstance(data,dict) else {}
    except (FileNotFoundError,PermissionError,ValueError):return {}

def fresh(msg,seconds=5):
    stamp=msg.get('stamp')
    return type(stamp) in (float,int) and abs(time.time()-stamp)<seconds


def edge_mode(cam):
    if not cam or not getattr(cam,'is_pvcam',False):
        raise ValueError('自动联动仅支持 PVCAM，请先连接相机')
    raw=cam.raw_camera
    edge=getattr(getattr(cam,'_const',None),'EXT_TRIG_EDGE_RISING',2304)
    modes=getattr(raw,'exp_modes',None)
    if modes is not None and edge in modes.values():
        return edge
    if modes is None and raw.exp_mode==edge:
        return edge
    raise ValueError('相机未提供逐帧 Edge Trigger（2304），不能用 Trigger First 代替')


class CameraLink:
    def __init__(self,w):
        self.w=w
        self.path=self.job=self.worker=None
        self.state='offline'
        self.saved=None
        self.last=0

    def publish(self,state,reason=''):
        send(self.path/'camera.json',token=self.token,job=self.job,state=state,
             reason=reason,root=self.root)
        if state=='armed':self.worker.link_announced=True
        self.state=state
        self.reason=reason
        self.last=time.monotonic()
        names={'offline':'未启用','idle':'等待计划 · F1 前 / F2 后 / F3 其他','starting':'正在准备，请勿触发',
               'armed':'相机已就绪，等工作台确认','complete':'保存完成，等待下一轮','error':'停止 · '+reason}
        label=self.w.auto_status
        label.setText('AOD · '+names[state])
        label.setToolTip(reason or self.root or '同机工作台须使用相同的共享名和偏移')
        label.setStyleSheet('color:'+('#ba3030' if state=='error' else '#006847' if state in ('armed','complete') else '#155782'))

    def validate(self):
        from calibration import windows
        w=self.w
        edge_mode(w.cam)
        if w.rois is None or len(w.rois)!=25:
            raise ValueError('请先确认 25 个原子位置')
        x,y=w.cam.raw_camera.shape()
        windows(w.rois,w.width_px,(y,x))
        w.current_limits()
        if not w.savepath_lineEdit.text().strip():
            raise ValueError('请先选择保存目录')

    def restore(self):
        from PyQt6.QtCore import QSignalBlocker
        w=self.w
        if self.saved is None:return
        boxes,frames,cycle,mode,target,was_shared,before,after=self.saved
        self.saved=None
        for box,value in boxes:
            with QSignalBlocker(box):box.setChecked(value)
        w.acqno_lineEdit.setText(frames)
        w.acqpercycle_lineEdit.setText(cycle)
        w.capture_mode.setCurrentText(mode)
        w.options.target.setText(target)
        w.options.before.setValue(before)
        w.options.after.setValue(after)
        w.sync_outputs()
        if not was_shared:
            with QSignalBlocker(w.sharing):w.sharing.setChecked(False)
            w.sender.close()
            w.link_state.setText('  已关闭')
        else:w.invalidate()

    def enable(self,on):
        from PyQt6.QtCore import QSignalBlocker
        w=self.w
        if not on:
            if w.active and self.path:
                w.abort_acq()
                return
            try:
                if self.path:self.publish('offline')
            finally:
                self.path=None
                self.worker=None
                self.state='offline'
                self.restore()
            return
        if w.active or w.closing or w.scpi_job is not None:
            raise ValueError('请先停止其他采集或等待 SCPI 操作完成')
        self.validate()
        addr=(w.address.text().strip(),w.offset.value())
        if w.sharing.isChecked() and (w.sender.name,getattr(w.sender,'offset',None))!=addr:
            raise ValueError('请先应用共享内存地址')
        boxes=(w.save_checkBox,w.bit_output,w.count_output,w.analysis_only_first,
               w.SCPI_checkBox,w.varlist_checkBox,w.rearrange_checkBox)
        self.saved=([(b,b.isChecked()) for b in boxes],w.acqno_lineEdit.text(),
                    w.acqpercycle_lineEdit.text(),w.capture_mode.currentText(),
                    w.options.target.text(),w.sharing.isChecked(),w.options.before.value(),w.options.after.value())
        try:
            w.sender.open(*addr)
            w.sender.invalidate()
            with QSignalBlocker(w.sharing):w.sharing.setChecked(True)
            w.link_state.setText('  等待占据数据')
            w.SCPI_checkBox.setChecked(False)
            w.varlist_checkBox.setChecked(False)
            w.save_checkBox.setChecked(True)
            w.bit_output.setChecked(True)
            w.count_output.setChecked(True)
            w.rearrange_checkBox.setChecked(True)
            w.analysis_only_first.setChecked(False)
            w.acqpercycle_lineEdit.setText('3')
            w.options.before.setValue(1)
            w.options.after.setValue(2)
            w.acqno_lineEdit.clear()
            w.capture_mode.setCurrentText('自动')
            try:w.options.targets(25)
            except ValueError:w.options.target.clear()
            self.address=addr
            self.path=location(addr)
            self.job=self.worker=None
            self.root=''
            self.seen=set()
            self.token=uuid.uuid4().hex
            self.publish('idle')
        except Exception:
            self.path=None
            self.restore()
            raise
        w.statusbar.showMessage('等待 AOD 扫描计划 · 外部时序请保持停止')

    def start(self,msg):
        w=self.w
        self.job=msg['job']
        self.seen.add(self.job)
        self.worker=None
        self.root=''
        try:
            # Invalidate both the previous payload and its ready event before validating the job.
            w.sender.invalidate()
            self.publish('starting')
            if w.active or w.closing or w.scpi_job is not None:raise ValueError('相机或 SCPI 正忙')
            self.validate()
            if w.sender.mem is None or (w.sender.name,w.sender.offset)!=self.address:
                raise ValueError('共享内存已改变，请重新启用联动')
            n=msg.get('frames')
            if type(n)!=int or n%3 or not 3<=n<=300000:raise ValueError('计划帧数须为 3 的倍数，范围 3 到 300000')
            w.acqno_lineEdit.setText(str(n))
            w.start_capture(False,automated=True)
            if not w.active:raise ValueError(w.error or '序列启动失败')
            self.worker=w.acq_thread
            self.root=str(w.archive.root.resolve())
            self.last_peer=msg['stamp']
        except Exception as exc:
            w.invalidate()
            self.publish('error',str(exc))

    def tick(self):
        if not self.path:return
        w=self.w
        cmd=recv(self.path/'aod.json')
        valid=cmd.get('token')==self.token and fresh(cmd,12)
        job=cmd.get('job')
        if self.state in ('starting','armed'):
            if not w.active:
                failed=w.error or w.save_thread.error or ('采集中断' if self.worker._abort else '')
                if not failed and (self.state!='armed' or w.archive.meta.get('status')!='complete'):
                    failed='未完成联动采集'
                if failed:w.invalidate()
                self.publish('error' if failed else 'complete',failed)
                return
            if valid and job==self.job and cmd.get('action')=='prepare':
                self.last_peer=cmd['stamp']
            # Atomic replace may temporarily deny read access on Windows.
            if (cmd and (not valid or job!=self.job or cmd.get('action')!='prepare')) or abs(time.time()-self.last_peer)>=12:
                if not self.worker._abort:
                    w.abort_acq()
                    w.report_error('联动取消或失去工作台应答')
                return
            if self.worker._abort or w.error or w.save_thread.error:
                return
            if self.state=='starting' and self.worker.aod_armed and self.worker.isRunning():
                self.publish('armed')
        elif (valid and isinstance(job,str) and 0<len(job)<=128 and job not in self.seen
              and cmd.get('action')=='prepare'):
            self.start(cmd)
        if time.monotonic()-self.last>.8:self.publish(self.state,self.reason)

class Client:
    def __init__(self,address,frames):
        self.path=location(address)
        m=recv(self.path/'camera.json')
        if not fresh(m) or m.get('state') not in ('idle','complete','error'):
            raise ValueError('请在同机 PyBSI 开启 AOD 自动联动，检查共享地址及相机空闲状态')
        self.frames=frames
        self.token=m['token']
        self.job=uuid.uuid4().hex
        self.started=time.monotonic()
        self.last=0
        self.cancelled=False
        self.command('prepare')
    def command(self,action):
        if self.cancelled and action!='cancel':
            raise ValueError('任务已取消，请新建任务')
        if action=='cancel':self.cancelled=True
        send(self.path/'aod.json',action=action,token=self.token,job=self.job,frames=self.frames)
        self.last=time.monotonic()
    def poll(self):
        m=recv(self.path/'camera.json')
        if not m and time.monotonic()-self.last<.8:return {}
        if not fresh(m,12) or m.get('token')!=self.token:raise ValueError('PyBSI 已断开')
        if self.cancelled:
            if m.get('job')==self.job and m.get('state')=='error':
                raise ValueError(m.get('reason') or '任务已取消')
            return {}
        if time.monotonic()-self.last>.8:self.command('prepare')
        if m.get('job')!=self.job or m.get('state')=='starting':
            if time.monotonic()-self.started>30:raise ValueError('等待相机启动超时')
            return {}
        if m['state'] not in ('armed','complete'):raise ValueError(m.get('reason') or '相机已停止')
        return m
