"""Validated VarList plan. No hardware access until acquisition starts."""
import csv,io,time,math
import scpi_profiles as scpi
import scpi_panel
from experiment import now


def parse(text):
    rows=[row for row in csv.reader(io.StringIO(text.lstrip('\ufeff'))) if row and any(x.strip() for x in row)]
    if not rows:
        raise ValueError('VarList 为空')
    multi=len(rows[0])>1
    names=[]
    if multi:
        header=[s.strip() for s in rows.pop(0)]
        names=header[1:]
        if header[0].lower()!='index' or len(set(names))!=len(names) or not all(names):
            raise ValueError('多设备 VarList 首行应为 Index,设备名1,设备名2，名称须唯一')
    if not rows or any(len(r)!=len(names)+1 for r in rows):
        raise ValueError('VarList 行列不完整')
    table=[[float(cell) for cell in row] for row in rows]
    if not all(math.isfinite(x) for row in table for x in row):
        raise ValueError('扫描变量须为有限数值')
    return [r[0] for r in table],names,table


class Sweep:
    def __init__(self,device,selected,profiles,names,table,options,log):
        self.table=table
        self.options=options
        self.log=log
        self.profiles=[selected]
        if names:
            if scpi.label(selected) not in names:
                raise ValueError('请先连接表头中列出的一个设备')
            available={scpi.label(p):p for p in profiles.values()}
            if any(name not in available for name in names):
                raise ValueError('VarList 设备名与 SCPI 配置不符')
            self.profiles=[available[name] for name in names]
        for profile in self.profiles:
            scpi.check_reply_unit(profile)
        self.devices={selected['address']:device}
        self.opened=[]
        self.saved=[]
        self.changed=set()
        self.start_timeout=device.timeout if hasattr(device,'timeout') else None
        self.primary=device
        previous={}
        for row in table:
            for profile,value in zip(self.profiles,row[1:] if names else row):
                _,target=scpi.command(profile,value)
                if scpi.label(profile) in previous:
                    scpi.check_step(profile,previous[scpi.label(profile)],target)
                previous[scpi.label(profile)]=target

    def prepare(self):
        for profile in self.profiles:
            address=profile['address']
            if address not in self.devices:
                manager,device=scpi_panel.connect(profile)
                self.devices[address]=device
                self.opened.append((manager,device))
            device=self.devices[address]
            device.timeout=int(profile['timeout_ms'])
            if self.options['restore']:
                reply=device.query(profile['query_command']).strip()
                initial=scpi.actual(profile,reply)
                _,restored=scpi.command(scpi.direct(profile),initial)
                if scpi.distance(profile,restored,initial)>scpi.number(profile['tolerance'],'容差'):
                    raise ValueError('初值无法按当前精度恢复，请调整输出精度或容差')
                self.saved.append((profile,initial))
                self.log((now(),-1,scpi.label(profile),address,'initial','',profile['query_command'],'',reply,0,'ok'))

    def _apply(self,idx,p,value,phase,cancel):
        device=self.devices[p['address']]
        device.timeout=int(p['timeout_ms'])
        write,target=scpi.command(p,value)
        query=p['query_command']
        for attempt in range(1,self.options['retries']+2):
            reply=''
            if cancel():
                return ''
            written=attempt>1
            try:
                if attempt==1:
                    scpi.check_current(device,p,target)
                    if phase=='scan' and p.get('max_step') and self.options['restore']:
                        initial=next(v for profile,v in self.saved if profile is p)
                        scpi.check_step(p,target,initial)
                    # check_current may block on a VISA query while Stop is pressed.
                    if cancel():
                        return ''
                    self.changed.add(scpi.label(p))
                    device.write(write)
                    written=True
                delay=self.options['settle_ms']/1000
                if attempt>1:
                    delay=max(.02,delay)
                until=time.monotonic()+delay
                while time.monotonic()<until:
                    if cancel():
                        return ''
                    time.sleep(min(.02,max(0,until-time.monotonic())))
                if cancel():
                    return ''
                reply=device.query(query).strip()
                actual=scpi.actual(p,reply)
                if scpi.distance(p,actual,target)>scpi.number(p['tolerance'],'允许绝对误差'):
                    raise ValueError(f'目标 {target}，回读 {reply}，超出允许误差')
            except Exception as exc:
                self.log((now(),idx,scpi.label(p),p['address'],phase,write,query,str(target),reply,attempt,str(exc)))
                if not written or not isinstance(exc,ValueError) or attempt>self.options['retries']:
                    raise RuntimeError(f"{scpi.label(p)} 校验失败 · {write} · {exc}") from exc
                continue
            self.log((now(),idx,scpi.label(p),p['address'],phase,write,query,str(target),reply,attempt,'ok'))
            return f"{scpi.label(p)} {reply}"

    def apply(self,index,cancel):
        row=self.table[index]
        result=[]
        for p,value in zip(self.profiles,row[1:] if len(row)>1 else row):
            if cancel():
                break
            result.append(self._apply(index,p,value,'scan',cancel))
        return ' / '.join(result)

    def close(self):
        errors=[]
        for p,value in reversed(self.saved):
            if scpi.label(p) in self.changed:
                try:
                    self._apply(-1,scpi.direct(p),value,'restore',lambda:False)
                except Exception as exc:
                    errors.append(str(exc))
        for manager,device in self.opened:
            try:
                device.close()
            except Exception as exc:
                errors.append(str(exc))
        if self.start_timeout is not None:
            self.primary.timeout=self.start_timeout
        if errors:
            raise RuntimeError('恢复设备失败 '+' / '.join(errors))

