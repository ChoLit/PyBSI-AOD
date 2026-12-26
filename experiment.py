"""Per-run storage and frame processing. No widget or camera access here."""
import csv, json, re, time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image
from calibration import windows


def now():
    return datetime.now().astimezone().isoformat(timespec='microseconds')


def validate_label(label):
    """Reuse the experiment directory, never truncate an existing run."""
    name=label.strip() or 'Run'
    if (re.search(r'[<>:"/\\|?*\x00-\x1f]',name) or name.endswith('.')
            or Path(name).is_reserved() or name in ('.','..')):
        raise ValueError('实验名必须是有效的 Windows 文件夹名，不能包含路径或保留名称')
    return name


def allocate(base,label):
    name=validate_label(label)
    root=Path(base)/name
    try:
        root.mkdir(parents=True,exist_ok=False)
        return root,root
    except FileExistsError:
        if not root.is_dir():
            raise ValueError('实验名与已有文件重名，请更换名称')
    if not any(root.iterdir()):
        return root,root
    # Claim an exclusive subdirectory for each later settings snapshot and log.
    runs=root/'runs'
    runs.mkdir(exist_ok=True)
    n=max((int(f.name) for f in runs.iterdir() if f.name.isdigit()),default=1)+1
    while True:
        record=runs/f'{n:04d}'
        try:
            record.mkdir()
            return root,record
        except FileExistsError:
            n+=1


def recorded_cycle(meta):
    # Earlier raw-only runs stored cycle=1 even when the operator selected a longer shot.
    if not meta.get('analysis'):
        value=str(meta.get('settings',{}).get('cycle','')).strip()
        if value.isdecimal() and int(value)>0:
            return int(value)
    return meta.get('cycle')


def calibration_matches(root,rois,limits,width):
    try:
        def records(name,columns):
            with (root/name).open(encoding='utf-8-sig',newline='') as stream:
                reader=csv.DictReader(stream)
                if not set(columns).issubset(reader.fieldnames or []):
                    raise ValueError('缺少标定列')
                rows=list(reader)
                if any(int(r['id'])!=i for i,r in enumerate(rows)):
                    raise ValueError('标定编号不连续')
                return rows
        coords=records('ROI.csv',('id','x','y','width_px'))
        values=records('Threshold.csv',('id','threshold'))
        points=[[float(r['x']),float(r['y'])] for r in coords]
        return (all(int(r['width_px'])==width for r in coords)
                and np.array_equal(points,[] if rois is None else rois)
                and np.array_equal([float(r['threshold']) for r in values],limits))
    except (OSError,ValueError,KeyError,TypeError,csv.Error):
        return False


def compatible(root,meta,rois,limits):
    """Compare the acquisition fields needed to interpret a shared images tree."""
    file=root/'experiment.json'
    if not file.is_file():
        return False
    old=json.loads(file.read_text(encoding='utf8'))
    if recorded_cycle(old)!=recorded_cycle(meta) or old.get('storage_layout')!='variable-folders-v1':
        return False
    if any(old.get(k)!=meta.get(k) for k in ('cycle','analysis','width')):
        return False
    previous=old.get('scan_plan') or {}
    current=meta.get('scan_plan') or {}
    if any(previous.get(k)!=current.get(k) for k in
           ('backend','camera','geometry','camera_settings','exposure','statistics_frames')):
        return False
    return calibration_matches(root,rois,limits,meta['width'])


def folders(values,existing=()):
    used=set(existing)
    seen=Counter()
    names=[]
    for value in values:
        name=str(value)
        if not np.isfinite(float(value)):
            raise ValueError('VarList 含无效变量值')
        seen[name]+=1
        candidate=name if seen[name]==1 else f'{name}_{seen[name]}'
        while candidate in used:
            seen[name]+=1
            candidate=f'{name}_{seen[name]}'
        names.append(candidate)
        used.add(candidate)
    return names


class Archive:
    def __init__(self,base,label,config,vartext,meta,rois,limits):
        collection,self.record=allocate(base,label)
        self.root=self.record
        if meta['variables'] and collection!=self.record:
            try:
                owner=collection
                for name in meta.get('replaces',[]):
                    match=re.fullmatch(r'runs/([0-9]+)/images/[^/]+',name)
                    if match:
                        owner=collection/'runs'/match[1]
                        break
                if compatible(owner,meta,rois,limits):
                    self.root=owner
                elif 'manual_variable' in meta:
                    # A snap or a different calibration may already own the top-level directory.
                    runs=(p for p in (collection/'runs').iterdir() if p.name.isdigit())
                    for previous in sorted(runs,key=lambda p:int(p.name),reverse=True):
                        if (previous/'images').is_dir() and compatible(previous,meta,rois,limits):
                            self.root=previous
                            break
            except (OSError,ValueError,TypeError,AttributeError):
                # Keep an unreadable earlier experiment intact and isolate the new run.
                pass
        self.run_id=self.record.relative_to(collection.parent).as_posix()
        self.run_meta=self.record/'experiment.json'
        images=self.root/'images'
        existing=[p.name for p in images.iterdir()] if meta['variables'] and images.is_dir() else []
        self.names=folders(meta['variables'],existing)
        self.data_dir=None
        self.group_index=None
        self.integrator=None
        self.logs={}
        self.last_flush=time.monotonic()
        self.meta=dict(meta,run_id=self.run_id,started=now(),status='running',image_groups=self.names,
                       images_written=0,frames_logged=0,analysis_rows=0)
        if self.names:
            self.meta['storage_layout']='variable-folders-v1'
        if self.record!=self.root:
            self.meta['images_relative']='../../images' if self.root==collection else '../'+self.root.name+'/images'
        self.flush()
        with (self.record/'CONFIG.ini').open('x',encoding='utf8') as f:
            config.write(f)
        (self.record/'VarList.txt').write_text(vartext,encoding='utf8')
        self.rois=[] if rois is None else rois
        self.limits=np.asarray(limits).tolist()
        self.cols=[f'ID{i}' for i in range(len(self.rois))]
        for file,header,rows in [
            ('ROI.csv',['id','x','y','width_px'],[(i,x,y,meta['width']) for i,(x,y) in enumerate(self.rois)]),
            ('Threshold.csv',['id','threshold','source'],[(i,t,meta['threshold_mode']) for i,t in enumerate(limits)])]:
            with (self.record/file).open('x',encoding='utf8',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(header)
                writer.writerows(rows)
        rawfit=config.get("Atom_Detect_Threshold","fits",fallback="")
        if rawfit and meta["threshold_mode"]=="per_site":
            rows=json.loads(rawfit)
            states=json.loads(config.get("Atom_Detect_Threshold","states"))
            if len(rows)==len(self.rois)==len(states):
                for i,(state,fit) in enumerate(zip(states,rows)):
                    self.row("Calibration.csv",["id","method","mu0","mu1","sigma0","sigma1","p0","p1","false_positive","false_negative","balanced_fidelity"],
                             [i,state]+(fit or [""]*9))
        if self.names or meta['outputs'][0]:
            (self.root/'images').mkdir(exist_ok=True)
        if meta['scpi']:
            self.row('SCPI_log.csv',SCAN_HEADER,None)

    def flush(self):
        tmp=self.record/'experiment.json.tmp'
        tmp.write_text(json.dumps(self.meta,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        tmp.replace(self.run_meta)

    def row(self,name,header,values):
        path=(self.record if name in ('SCPI_log.csv','Calibration.csv') else self.data_dir)/name
        # Only frame logs are cached. SCPI commands and calibration are committed immediately.
        if name in ("SCPI_log.csv","Calibration.csv"):
            new=not path.exists()
            with path.open("a",encoding="utf8",newline="") as f:
                w=csv.writer(f)
                if new and header:
                    w.writerow(header)
                if values is not None:
                    w.writerow(values)
            return
        if name not in self.logs:
            f=path.open("x",encoding="utf8",newline="")
            w=csv.writer(f)
            self.logs[name]=(f,w)
            if header:
                w.writerow(header)
        self.logs[name][1].writerow(values)

    def flush_logs(self,close=False):
        for f,_ in self.logs.values():
            if close:
                f.close()
            else:
                f.flush()
        if close:
            self.logs.clear()
        self.last_flush=time.monotonic()

    def select_group(self,p):
        if self.group_index==p.var_index:
            return
        self.flush_logs(close=True)
        self.group_index=p.var_index
        self.data_dir=self.root
        if not self.names:
            return
        # Only one group's file handles are open, independent of scan length.
        if 'manual_variable' in self.meta:
            self.data_dir=self.record/'partial_images'
        else:
            self.data_dir=self.root/'images'/self.names[p.var_index]
        self.data_dir.mkdir()
        settings=dict(layout='variable-folders-v1',run=self.run_id,
                      var_index=p.var_index,var_value=p.var_value,
                      source_row=self.meta['source_rows'][p.var_index] if 'source_rows' in self.meta else p.var_index,
                      first_only=self.meta.get('settings',{}).get('first_only',False),
                      cycle=self.meta['cycle'],width=self.meta['width'],
                      analysis=self.meta['analysis'],outputs=self.meta['outputs'],
                      image_shape=list(p.image.shape),image_dtype=str(p.image.dtype),
                      roi=np.asarray(self.rois).tolist(),threshold=self.limits)
        (self.data_dir/'group.json').write_text(
            json.dumps(settings,ensure_ascii=False,allow_nan=False),encoding='utf8')

    def write(self,p):
        if isinstance(p,tuple):
            self.row('SCPI_log.csv',SCAN_HEADER,p)
            return
        self.select_group(p)
        raw,counts,bits=self.meta['outputs']
        prefix=[p.timestamp,p.global_index,p.local_index,p.var_index,p.var_value]
        header=['timestamp','global_index','local_index','var_index','var_value']
        rel=''
        if raw:
            folder=self.data_dir if self.names else self.root/'images'
            path=folder/f'frame{p.local_index}.tif'
            with path.open('xb') as f:
                Image.fromarray(p.image).save(f,format='TIFF')
            rel=path.relative_to(self.data_dir).as_posix()
            self.meta['images_written']+=1
        self.row('frames.csv',header+['camera_frame','filename'],prefix+[p.camera_frame,rel])
        self.row('performance.csv',header+['camera_frame','poll_us','sum_us','decision_us','publish_us','processing_us','frame_status','previous_event'],
                 prefix+[p.camera_frame,*p.timing,p.sequence_status,p.event_state])
        if p.analysis is not None and p.save_analysis and (counts or bits):
            payload,sums,positions=p.analysis
            if counts:
                self.row('roi_counts.csv',header+self.cols,prefix+[format(x,'.15g') for x in sums])
            if bits:
                self.row('occupancy.csv',header+self.cols,prefix+list(payload))
                self.row('arraylog.txt',None,list(payload))
            if counts and bits:
                if self.integrator is None:
                    self.integrator=Integrator(self.rois,self.meta['width'],p.image.shape)
                positions=self.integrator.centroids(p.image,sums)
                self.row('arraylog.csv',header[:3]+['occupancy','roi_sums','centroids_xy'],
                         prefix[:3]+[payload,';'.join(map(str,sums)),';'.join(f'{x:.3f}:{y:.3f}' for x,y in positions)])
            self.meta['analysis_rows']+=1
        self.meta['frames_logged']+=1
        if self.meta['frames_logged']%64==0 or time.monotonic()-self.last_flush>=.5:
            self.flush_logs()

    def finish(self,worker,error):
        m=self.meta
        if m.get('mode')=='Sequence' and m.get('frames_per_setting'):
            n=m['frames_logged']
            k=m['frames_per_setting']
            cycle=m['cycle']
            expected_rows=(k+cycle-1)//cycle if m.get('settings',{}).get('first_only') else k
            m['partial_cycle']=bool(k%cycle or n%cycle)
            if not error and not worker._abort and (n!=m['expected_frames'] or
                    (m['outputs'][0] and m['images_written']!=n) or
                    (any(m['outputs'][1:]) and m['analysis_rows']!=expected_rows*(n//k))):
                error=m['integrity_error']='归档帧数或分析行数不符，请检查数据'
        if 'manual_variable' in m:
            if self.data_dir is not None and not error and not worker._abort:
                destination=self.root/'images'/self.names[0]
                try:
                    if destination.exists():
                        raise FileExistsError(str(destination))
                    self.data_dir.rename(destination)
                    self.data_dir=destination
                except OSError as exc:
                    error=m['integrity_error']=f'无法提交本组，已保留在 {self.data_dir}：{exc}'
            if error or worker._abort:
                m['image_groups']=[]
                if self.data_dir is not None:
                    m['partial_images']='partial_images'
        self.meta.update(worker.summary(),ended=now(),error=error,
                         status='failed' if error else ('aborted' if worker._abort else 'complete'))
        self.flush()


SCAN_HEADER=['timestamp','var_index','device','address','phase','write','query','target','reply','attempt','status']


class Integrator:
    def __init__(self,rois,width,shape):
        if not len(rois):
            raise ValueError('请先设置原子位置')
        self.shape=shape
        self.width=width
        self.slices=windows(rois,width,shape)
        self.x=np.array([x.start for y,x in self.slices])
        self.y=np.array([y.start for y,x in self.slices])
        if len(rois)*width*width<=1048576:
            self.iy=self.y[:,None,None]+np.arange(width)[None,:,None]
            self.ix=self.x[:,None,None]+np.arange(width)[None,None,:]
        else:
            self.iy=None

    def sums(self,image):
        if image.ndim!=2 or image.shape!=self.shape:
            raise ValueError('相机图像尺寸已改变')
        if self.iy is not None:
            return image[self.iy,self.ix].sum(axis=(1,2),dtype=np.float64)
        return np.array([image[y,x].sum(dtype=np.float64) for y,x in self.slices])

    def centroids(self,image,sums):
        # Called after publishing. Use the same windows as the count calculation.
        points=[]
        axis=np.arange(self.width,dtype=float)
        for (ys,xs),total in zip(self.slices,sums):
            patch=image[ys,xs]
            if total>0:
                x=patch.sum(axis=0,dtype=float)@axis/total
                y=patch.sum(axis=1,dtype=float)@axis/total
            else:
                x=y=self.width//2
            points.append((xs.start+x,ys.start+y))
        return points


class Pipeline:
    def __init__(self,rois,width,limits,cycle,outputs,first_only,publisher,target=(),pair=None,preview=False):
        self.rois=rois
        self.width=width
        self.limits=limits
        self.cycle=cycle
        self.outputs=outputs
        self.first_only=first_only
        self.publisher=publisher
        self.target=list(target)
        self.preview=preview
        self.pair=(1,1) if cycle==1 else tuple(pair or (1,2))
        if cycle>1 and (min(self.pair)<1 or max(self.pair)>cycle or self.pair[0]==self.pair[1]):
            raise ValueError('统计前后帧须在周期范围内且不能相同')
        self.pairs=0
        self.integrator=None
        self.previous=None
        self.last_analysis=None
        self.last_group=None
        self.times=deque(maxlen=4096)
        self.n=self.published=self.gaps=self.duplicates=self.unread=0
        self.loaded=self.samples=self.complete=self.success=0
        self.survivors=self.initial=0
        self.baseline=None
        self.maximum=self.elapsed=0.
        self.last_publish=0
        self.shot=None
        self.monitor=None

    def process(self,p,frame_id,poll_us):
        p.camera_frame=int(frame_id or 0)
        p.event_state=''
        p.sequence_status='unknown' if p.camera_frame<=0 else 'ok'
        if p.camera_frame>0 and self.previous is not None:
            diff=p.camera_frame-self.previous
            if diff!=1:
                if diff>1:
                    self.gaps+=diff-1
                    p.sequence_status=f'gap:{diff-1}'
                else:
                    self.duplicates+=1
                    p.sequence_status='duplicate' if not diff else 'out_of_order'
        self.previous=p.camera_frame if p.camera_frame>0 else None
        step=(p.local_index-1)%self.cycle
        first=step==0
        p.save_analysis=first or not self.first_only
        t=time.perf_counter_ns
        p.timing=(round(poll_us,2),'','','','')
        if p.sequence_status not in ('unknown','ok') and not (self.preview and p.sequence_status.startswith('gap:')):
            raise RuntimeError(f'相机帧序异常 {p.camera_frame} · {p.sequence_status}，停止以免周期错位')
        self.n+=1
        if self.last_group!=p.var_index:
            self.last_analysis=self.baseline=None
            self.last_group=p.var_index
        if self.rois is not None:
            if self.integrator is None:
                self.integrator=Integrator(self.rois,self.width,p.image.shape)
            start=t()
            sums=self.integrator.sums(p.image)
            a=t()
            if not np.isfinite(sums).all():
                raise ValueError('ROI 计数无效')
            states=sums>self.limits
            payload=(states.astype(np.uint8)+48).tobytes().decode('ascii')
            b=t()
            if first and self.publisher is not None:
                consumed=self.publisher.send(payload,p.global_index)
                if self.published:
                    p.event_state='cleared' if consumed else 'pending'
                    self.unread+=int(not consumed)
                self.published+=1
                self.last_publish=p.global_index
            c=t()
            p.timing=tuple(round(x,2) for x in (poll_us,(a-start)/1000,(b-a)/1000,(c-b)/1000,(c-start)/1000))
            if first:
                self.times.append(p.timing[-1])
                self.maximum=max(self.maximum,p.timing[-1])
                self.elapsed+=p.timing[-1]
                self.samples+=1
                self.loaded+=int(states.sum())
                self.baseline=None
            # Pair only frames from this shot. The requested direction can be reversed.
            a_frame,b_frame=self.pair
            if step+1==min(a_frame,b_frame):
                self.baseline=states
            elif step+1==max(a_frame,b_frame) and self.baseline is not None:
                before,after=(self.baseline,states) if a_frame<b_frame else (states,self.baseline)
                self.initial+=int(before.sum())
                self.survivors+=int((before & after).sum())
                self.pairs+=1
                if self.target:
                    self.success+=int(after[self.target].all())
            p.analysis=(payload,sums,None)
            self.last_analysis=(p.global_index,payload)
            # Single producer, append only. Publish length with the reference. A new
            # shot gets a fresh list so the GUI never sees its previous rows replaced.
            shot_index=(p.local_index-1)//self.cycle+1
            rows=[] if first or self.shot is None or self.shot[:2]!=(p.var_index,shot_index) else self.shot[2]
            rows.append(payload)
            self.shot=(p.var_index,shot_index,rows,len(rows))
            if self.monitor is not None:
                self.monitor.accept(p, states, sums)
        if step==self.cycle-1:
            self.complete+=1
        p.display_state=self.last_analysis
        p.published=self.last_publish
        p.stats=self.stats(False)
        if self.times and (self.samples==1 or (first and self.samples%128==0)):
            self.cached_p95=float(np.percentile(self.times,95)) if len(self.times)>1 else self.times[0]
        p.stats["p95_us"]=getattr(self,"cached_p95",None)

    def stats(self,full=True):
        return dict(acquired=self.n,missing=self.gaps,duplicate_or_reordered=self.duplicates,
                    notifications=self.published,previous_event_pending=self.unread,cycles=self.complete,
                    statistics_frames=list(self.pair),statistics_pairs=self.pairs,
                    loading=self.loaded/(self.samples*len(self.rois)) if self.samples else None,
                    same_site_survival=self.survivors/self.initial if self.initial else None,
                    target_success=self.success/self.pairs if self.pairs and self.target else None,
                    mean_us=self.elapsed/self.samples if self.samples else None,
                    p95_us=float(np.percentile(self.times,95)) if self.times and full else None,
                    max_us=self.maximum if self.samples else None)

