"""Offline-only GUI and protocol check, with a private address and temporary files."""
import os,time,uuid,json,threading,csv,tempfile,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scan_link

class FakeCamera:
    is_pvcam=owned_frames=True
    exp_time=23
    def __init__(self):
        self.raw_camera=SimpleNamespace(shape=lambda:(50,50),bit_depth=16,exp_mode=1792,
             exp_modes={'Internal Trigger':1792,'Trigger First':2048,'Edge Trigger':2304})
        self.gate=threading.Event()
        self.ready=threading.Event()
        self.entered=threading.Event()
        self.starts=[]
        self.fail=False
        self.closed=False
    def start_seq(self,exp_time,num_frames):
        assert self.raw_camera.exp_mode==2304
        self.entered.set()
        if not self.ready.wait(8):raise TimeoutError('driver setup')
        if self.fail:raise RuntimeError('simulated camera failure')
        self.i=0
        self.starts.append(num_frames)
    def start_live(self,exp_time,buffer_frame_count):
        self.start_seq(exp_time,-buffer_frame_count)
    def poll_frame(self):
        if not self.gate.wait(10):raise TimeoutError('external clock missing')
        self.i+=1
        return {'pixel_data':np.full((50,50),10 if self.i%3!=0 else 0,dtype='uint16')},0,self.i
    def finish(self):pass
    def close(self):self.closed=True
    def abort(self):
        self.ready.set()
        self.gate.set()

def run(app,q,preview=False):
    from PyQt6.QtGui import QFontDatabase,QFont
    QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
    q.setFont(QFont('Microsoft YaHei',9))
    import roi_dialog
    with tempfile.TemporaryDirectory() as tmp:
        root=app.PROJECT_ROOT=Path(tmp)
        roi_dialog.CONFIG_PATH=root/'CONFIG.ini'
        os.environ['LOCALAPPDATA']=tmp
        (root/'CONFIG.ini').write_text('[RunOptions]\ncycle=7\nframes=91\nfirst_only=True\nbits=False\ncounts=False\nraw=False\ntarget=100\ncapture_mode=整组\ninternal=True\n',encoding='utf8')
        w=app.MainWin()
        w.show()
        w.auto_aod.click()
        assert not w.auto_aod.isChecked() and w.link.path is None
        cam=w.cam=FakeCamera()
        w._set_acquiring_ui(False)
        w.rois=[[5+10*i,5+10*j] for j in range(5) for i in range(5)]
        w.savepath_lineEdit.setText(tmp)
        w.photon_count_threshold_lineEdit.setText('190')
        w.expo_lineEdit.setText('23')
        w.address.setText('cam_test_'+uuid.uuid4().hex)
        w.offset.setValue(31)
        w.varlist_checkBox.setChecked(True)
        w.options.before.setValue(2)
        w.options.after.setValue(3)
        modes=cam.raw_camera.exp_modes
        del modes['Edge Trigger']
        w.auto_aod.click()
        assert not w.auto_aod.isChecked() and not w.sender.mem
        modes['Edge Trigger']=2304
        w.auto_aod.click()
        assert w.auto_aod.isChecked(),w.statusbar.currentMessage()
        assert w.sharing.isChecked() and not w.seq_pushButton.isEnabled()
        assert not w.varlist_checkBox.isChecked() and not w.analysis_only_first.isChecked()
        address=w.link.address
        assert address==(w.address.text(),31)
        path=w.link.path
        def wait(predicate):
            deadline=time.monotonic()+8
            while time.monotonic()<deadline:
                q.processEvents()
                value=predicate()
                if value:return value
                time.sleep(.01)
            raise AssertionError((w.link.state,w.statusbar.currentMessage(),w.auto_status.text()))
        def state(key):
            def check():
                m=client.poll()
                if m.get('state')==key:return Path(m['root'])
            return wait(check)
        def failed():
            wait(lambda:not w.active and w.link.state=='error' and w.link.job==client.job)
            try:client.poll()
            except ValueError:return
            raise AssertionError('client accepted failure')
        try:
            scan_link.send(path/'aod.json',token='stale',action='prepare',job='old',frames=3)
            w.link.tick()
            assert w.link.state=='idle'
            client=scan_link.Client(address,4)
            failed()
            assert not cam.starts
            prior=None
            for n in (6,9):
                cam.gate.clear()
                cam.entered.clear()
                cam.ready.clear()
                client=scan_link.Client(address,n)
                wait(cam.entered.is_set)
                assert w.link.state=='starting' and client.poll()=={}
                cam.ready.set()
                folder=state('armed')
                assert folder.is_dir() and cam.starts[-1]==n and not cam.i
                assert cam.raw_camera.exp_mode==2304 and w.archive.meta['outputs']==(False,True,True)
                assert bytes(w.sender.mem[31:56])==b'?'*25
                assert not w.disconnect_pushButton.isEnabled()
                if preview and n==6:
                    q.processEvents()
                    w.grab().save('../bsi_auto_armed.png')
                assert prior!=folder
                prior=folder
                cam.gate.set()
                assert state('complete')==folder
                assert not w.active and cam.raw_camera.exp_mode==1792
                m=json.loads((folder/'experiment.json').read_text(encoding='utf8'))
                assert m['aod_scan']['job']==client.job and m['aod_scan']['frame_roles']==['before','after','other']
                assert m['cycle']==3 and m['notifications']==n//3 and m['shared_memory'] and m['status']=='complete'
                assert m['statistics_frames']==[1,2] and m['statistics_pairs']==n//3
                assert m['same_site_survival']==1 and w.monitor.stats.pair==(1,2)
                assert np.all(w.monitor.stats.data(0)[1]==100)
                for file,high in [('occupancy.csv','1'),('roi_counts.csv','250')]:
                    with (folder/file).open(encoding='utf8') as stream:rows=list(csv.reader(stream))
                    assert len(rows)==n+1 and rows[0][5:]==[f'ID{i}' for i in range(25)]
                    for i,row in enumerate(rows[1:]):assert row[5:]==([high]*25 if i%3!=2 else ['0']*25)
                assert bytes(w.sender.mem[31:56])==b'1'*25
                client.command('prepare')
                w.link.tick()
                assert w.link.state=='complete'
            client=scan_link.Client(address,4)
            failed()
            assert bytes(w.sender.mem[31:56])==b'?'*25 and not w.sender.event.wait(0)
            # Premature external edges must never appear as successful shots.
            cam.gate.set()
            client=scan_link.Client(address,3)
            failed()
            assert '就绪通知前' in w.link.reason
            cam.fail=True
            client=scan_link.Client(address,3)
            failed()
            assert cam.raw_camera.exp_mode==1792
            cam.fail=False
            cam.raw_camera.exp_mode=2048
            for how in ('cancel','lost','stop','disk'):
                cam.gate.clear()
                client=scan_link.Client(address,3)
                folder=state('armed')
                assert cam.raw_camera.exp_mode==2304
                if how=='cancel':
                    client.command('cancel')
                    client.last-=1
                    assert client.poll()=={}
                    assert scan_link.recv(path/'aod.json')['action']=='cancel'
                if how=='lost':
                    (path/'aod.json').unlink()
                    w.link.last_peer-=15
                if how=='stop':w.abort_pushButton.click()
                if how=='disk':
                    def full(item):raise OSError('disk full')
                    w.archive.write=full
                    cam.gate.set()
                failed()
                assert cam.raw_camera.exp_mode==2048
                assert json.loads((folder/'experiment.json').read_text(encoding='utf8'))['status']!='complete'
                assert bytes(w.sender.mem[31:56])==b'?'*25
            cam.gate.clear()
            client=scan_link.Client(address,90000)
            state('armed')
            assert cam.starts[-1]<0
            client.command('cancel')
            failed()
            w.auto_aod.click()
            assert w.sender.mem is None and w.seq_pushButton.isEnabled()
            assert (w.options.before.value(),w.options.after.value())==(2,3)
            assert w.acqpercycle_lineEdit.text()=='7' and w.acqno_lineEdit.text()=='91'
            assert w.varlist_checkBox.isChecked() and w.options.target.text()=='100'
            w.auto_aod.click()
            assert w.link.token!=client.token
            w.link.tick()
            assert w.link.state=='idle'
            w.disconnect_pushButton.click()
            assert cam.closed and not w.auto_aod.isChecked() and w.sender.mem is None
            assert scan_link.recv(path/'camera.json')['state']=='offline'
            print('PASS startup, 2304 readback, armed timing, two jobs, F1 only, F1/F2/F3 CSV, cancel, stale, disk, ring, restore, disconnect')
        finally:
            if w.active:
                w.abort_acq()
                wait(lambda:not w.active)
            w.close()
            q.processEvents()

if __name__=='__main__':
    os.environ['QT_QPA_PLATFORM']='offscreen'
    import app
    run(app,app.QApplication([]),'--preview' in sys.argv)
