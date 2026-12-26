"""Versioned per-instrument SCPI configuration and numeric set/readback."""
from configparser import ConfigParser
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
import re
import shutil
from datetime import datetime

PREFIX = 'SCPI.device.'
DEFAULTS = dict(name='', address='', set_command='', query_command='',
                factor='1', offset='0', unit='', minimum='', maximum='', max_step='', tolerance='0', timeout_ms='3000')


from decimal import ROUND_HALF_UP
from math import pi

# Unit factors convert to the first (wire) unit of each parameter family.
TYPES={
    'legacy':('兼容旧版',{},'raw',0,''),
    'frequency':('频率',{'Hz':1,'kHz':1000,'MHz':1000000,'GHz':1000000000},'integer',0,'1'),
    'power':('功率',{'dBm':1},'fixed',2,'0.01'),
    'voltage':('电压',{'V':1,'mV':'.001','µV':'.000001'},'fixed',6,'0.000001'),
    'vpp':('峰峰值',{'Vpp':1,'mVpp':'.001','µVpp':'.000001'},'fixed',6,'0.000001'),
    'vrms':('有效值',{'Vrms':1,'mVrms':'.001','µVrms':'.000001'},'fixed',6,'0.000001'),
    'vpeak':('峰值',{'Vpeak':1,'mVpeak':'.001','µVpeak':'.000001'},'fixed',6,'0.000001'),
    'phase':('相位',{'°':1,'rad':str(180/pi)},'fixed',2,'0.01'),
    'time':('时间',{'s':1,'ms':'.001','µs':'.000001','ns':'.000000001'},'fixed',9,'0.000000001'),
    'switch':('开关 0/1',{'0/1':1},'integer',0,'1'),
    'custom':('自定义',{},'fixed',3,'')
}
FORMATS={'raw':'原值','integer':'整数','fixed':'小数位','significant':'有效数字','scientific':'科学计数'}
PHASES={'none':'不归一化','positive':'[0, 360)','signed':'[−180, 180)'}
DEFAULTS.update(channel='',kind='legacy',input_unit='',scan_unit='',reply_unit='',style='raw',digits='0',resolution='',wrap='none',step='1')

def label(p):
    return p['name']+('/'+p['channel'] if p.get('channel') else '')

def units(p):
    return TYPES[p.get('kind','legacy')][1] or {p.get('unit',''):1}

def standard(p):
    return next(iter(units(p)))

def defaults_for(kind):
    _,choices,style,n,res=TYPES[kind]
    u=next(iter(choices),'')
    return dict(kind=kind,unit=u,input_unit=u,scan_unit=u,reply_unit=u,style=style,digits=str(n),resolution=res,wrap='none')

def multiplier(p,unit):
    if not unit:return Decimal(1)
    u=unit.strip().replace('μ','µ').replace('°','deg').replace('º','deg')
    if p.get('kind')=='phase' and u.lower() in ('deg','degree','degrees'):return Decimal(1)
    for key,scale in units(p).items():
        if u=='mHz' and key=='MHz':continue
        if u==key or u.replace('u','µ')==key or (u.lower()==key.lower() and (not key.startswith('m') or not u.startswith('M'))):
            return Decimal(str(scale))
    raise ValueError(f'单位 {unit} 与 {standard(p)} 不兼容')

def plain(v):
    return format(v.normalize(),'f') if v else '0'

def convert(p,v,src,dst):
    return number(v,'数值')*multiplier(p,src)/multiplier(p,dst)

def direct(p,unit=None):
    return dict(p,factor='1',offset='0',scan_unit=unit or standard(p))

def legacy_frequency(p):
    if p.get('kind','legacy')!='legacy':return None
    suffix=re.search(r'\{value\}\s*([kmg]?hz)\b',p['set_command'],re.I)
    label=p.get('unit','').strip()
    unit=suffix[1] if suffix else label
    if not re.fullmatch('[kmg]?hz',unit,re.I):return None
    freq={'kind':'frequency'}
    scale=multiplier(freq,unit)
    if suffix and label and multiplier(freq,label)!=scale:
        raise ValueError('频率命令与标准单位不一致，请检查旧版配置')
    return scale

def check_reply_unit(p):
    scale=legacy_frequency(p)
    if scale is not None:
        if scale!=1 and not p.get('reply_unit'):
            raise ValueError('旧版频率配置请先选择回读单位，例如仪器返回 80000000 表示 80 MHz 时选 Hz')
        multiplier({'kind':'frequency'},p.get('reply_unit'))

def actual(p,reply):
    text=reply.strip()
    if p.get('kind')=='switch' and text.upper() in ('ON','OFF'):
        return Decimal(int(text.upper()=='ON'))
    m=re.fullmatch(r'([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?)\s*(.*)',text)
    if not m:raise ValueError('无法识别回读 '+text[:80])
    scale=legacy_frequency(p)
    if scale is not None:
        if not m[2]:check_reply_unit(p)
        value=number(m[1],'回读值')*multiplier({'kind':'frequency'},m[2] or p.get('reply_unit'))/scale
    else:
        value=number(m[1],'回读值')*multiplier(p,m[2] or p.get('reply_unit'))
    return number(value,'回读值')

def wrap(p,v):
    if p.get('kind')!='phase' or p.get('wrap','none')=='none':return v
    return normalize_angle(v,p['wrap']=='signed')

def normalize_angle(v,signed):
    angle=(v%360+360)%360
    return angle-360 if signed and angle>=180 else angle

def distance(p,a,b):
    delta=a-b
    if p.get('kind')=='phase':delta=normalize_angle(delta,True)
    return abs(delta)

def validate_units(p):
    kind=p.get('kind','legacy')
    if kind not in TYPES:raise ValueError('未知参数类型')
    if kind=='legacy':return
    if p.get('style') not in FORMATS or p.get('wrap') not in PHASES:raise ValueError('未知数值格式或相位范围')
    if not p['digits'].isdigit() or not 0<=int(p['digits'])<=15:raise ValueError('位数须为 0–15')
    if p['style'] in ('significant','scientific') and not int(p['digits']):raise ValueError('有效数字至少为 1')
    if p.get('unit')!=standard(p):raise ValueError('标准单位与参数类型不一致')
    for key in ('input_unit','reply_unit','scan_unit'):multiplier(p,p.get(key))
    if number(p.get('step',1),'步长')<=0:raise ValueError('步长必须大于 0')
    if p.get('resolution'):
        res=number(p['resolution'],'分辨率')
        if res<=0:raise ValueError('分辨率必须为正')
        if kind=='frequency' and res!=res.to_integral_value():raise ValueError('频率分辨率须为整数 Hz')
    if kind in ('frequency','switch') and p['style']!='integer':raise ValueError('频率和开关仅支持整数')
    if kind=='switch' and p.get('resolution') not in ('1',''):raise ValueError('开关分辨率应为 1')
    template=p['set_command'].strip()
    if '{value}' in template and kind!='custom':
        suffix=template.split('{value}')[1].strip()
        if suffix and (suffix[0].isalpha() or suffix[0] in '°µμ'):
            unit=re.split(r'[,;\s]',suffix)[0]
            if multiplier(p,unit)!=1:raise ValueError('命令只可附加标准单位 '+standard(p))

def formatted(p,v):
    kind=p.get('kind','legacy')
    if kind=='legacy':return plain(v)
    if kind=='switch' and v not in (0,1):raise ValueError('开关只允许 0 或 1')
    style=p['style']
    n=int(p['digits'])
    v=wrap(p,v)
    res=number(p.get('resolution') or 0,'分辨率')
    if res:v=(v/res).to_integral_value(rounding=ROUND_HALF_UP)*res
    if style in ('fixed','integer'):v=v.quantize(Decimal(1).scaleb(-n if style=='fixed' else 0))
    elif style in ('significant','scientific') and v:
        v=v.quantize(Decimal(1).scaleb(v.adjusted()-n+1))
    v=wrap(p,v)
    if res and v%res:raise ValueError('精度与分辨率冲突，请增加输出位数')
    if not v:v=Decimal(0)
    if style=='fixed':return format(v,f'.{n}f')
    if style=='scientific':
        mantissa,exp=format(v if v else Decimal(1),f'.{n-1}E').split('E')
        return (mantissa if v else format(v,f'.{n-1}f'))+f'E{int(exp):+03d}'
    if style=='significant':return format(v,f'.{max(0,n-1-v.adjusted())}f')
    return plain(v)


def migrate(cfg):
    """Preserve legacy presets, including secondary offsets and date suffixes."""
    changed = False
    for key in list(cfg.sections()):
        old = dict(cfg[key])
        if key.startswith(PREFIX) or 'dev_add' not in old or 'scpi_commond1' not in old:
            continue
        uid = re.sub(r'[^a-zA-Z0-9_-]', '_',key)
        while PREFIX+uid in cfg:
            uid += '_2'
        data = DEFAULTS.copy()
        data.update(old)
        data.update(name=key,address=data.pop('dev_add'),set_command=data.pop('scpi_commond1'),
                    query_command=data.pop('scpi_commond2',''))
        if data['set_command'] and '{value}' not in data['set_command']:
            data['set_command'] += ' {value}'
        cfg.remove_section(key)
        if any(data[k] for k in ('address','set_command','query_command')):
            cfg[PREFIX+uid]=data
        changed=True
    if 'SCPI' not in cfg:
        cfg['SCPI']={}
        changed=True
    ids=list(profiles(cfg))
    for uid in ids:
        for key,value in DEFAULTS.items():
            if key not in cfg[PREFIX+uid]:
                cfg[PREFIX+uid][key]=value
                changed=True
    if cfg.get('SCPI','version',fallback='') != '3':
        cfg['SCPI']['version']='3'
        changed=True
    selected=cfg.get('SCPI','selected',fallback=None)
    if selected is None or (selected and selected not in ids):
        cfg['SCPI']['selected']='SCPI' if 'SCPI' in ids else next(iter(ids),'')
        changed=True
    return changed


def profiles(cfg):
    return {section[len(PREFIX):]: {**DEFAULTS,**dict(cfg[section])}
            for section in cfg.sections() if section.startswith(PREFIX)}


def replace_profiles(cfg, data, selected):
    for key in list(cfg.sections()):
        if key.startswith(PREFIX):
            cfg.remove_section(key)
    cfg['SCPI']=dict(version='3', selected=selected)
    for uid,profile in data.items():
        cfg[PREFIX+uid]=profile


def save(cfg,path,backup=False):
    path=Path(path)
    if backup and path.exists():
        target=path.parent/'config_backups'
        target.mkdir(exist_ok=True)
        shutil.copy2(path,target/datetime.now().strftime('before_scpi_%Y%m%d_%H%M%S_%f.ini'))
    temp=path.with_suffix('.scpi.tmp')
    with temp.open('w',encoding='utf8') as f:
        cfg.write(f)
    temp.replace(path)


def number(value, label):
    try:
        result=Decimal(str(value).strip())
    except InvalidOperation:
        raise ValueError(f'{label}需要数值，收到 {str(value)[:100]!r}') from None
    if not result.is_finite() or abs(result.adjusted())>300:
        raise ValueError(f'{label}超出有效范围')
    return result


def validate(data):
    for key,label in [('name','名称'),('address','VISA 地址'),('set_command','设置命令'),('query_command','回读命令')]:
        if not data[key].strip() or any(c in data[key] for c in '\r\n\0'):
            raise ValueError(f'请填写单行{label}')
    validate_units(data)
    bounds=[number(data[key],key) if data.get(key) else None for key in ('minimum','maximum','max_step')]
    low,high,step=bounds
    if low is not None and high is not None and low>high:
        raise ValueError('下限不能大于上限')
    if step is not None and step<=0:
        raise ValueError('最大步进必须为正数')
    template=data['set_command']
    rest=template.replace('{value}','')
    if '?' in template or template.count('{value}')>1 or '{' in rest or '}' in rest:
        raise ValueError('设置命令只支持一个 {value} 占位符，不能包含问号')
    query=data['query_command']
    if '?' not in query or '{' in query or '}' in query:
        raise ValueError('回读命令应包含 ?，例如 SOUR1:FREQ:CW?')
    number(data['factor'],'倍率')
    number(data['offset'],'偏移')
    if number(data['tolerance'],'允许绝对误差')<0:
        raise ValueError('允许绝对误差不能为负数')
    if not data['timeout_ms'].isdigit() or not 1<=int(data['timeout_ms'])<=60000:
        raise ValueError('超时请输入 1–60000 毫秒')


def command(data, variable):
    validate(data)
    with localcontext() as ctx:
        ctx.prec=40 if data.get('kind','legacy')=='legacy' else 660
        if data.get('kind','legacy')!='legacy':ctx.rounding=ROUND_HALF_UP
        target=number(data['factor'],'倍率')*number(variable,'扫描变量')*multiplier(data,data.get('scan_unit'))+number(data['offset'],'偏移')
        value=formatted(data,number(target,'设定值'))
    template=data['set_command']
    write=template.replace('{value}',value) if '{value}' in template else template+' '+value
    target=Decimal(value)
    for key in ('minimum','maximum'):
        if not data.get(key):continue
        bound=number(data[key],key)
        if (target<bound if key=='minimum' else target>bound):
            raise ValueError(f"{data['name']} 目标 {target} 超出范围 [{data.get('minimum') or '−∞'}, {data.get('maximum') or '∞'}] {data.get('unit','')}")
    return write,target


def check_step(data,old,target):
    if data.get('max_step') and distance(data,target,old)>number(data['max_step'],'最大步进'):
        raise ValueError(f"{data['name']} 从 {old} 到 {target} 超出最大步进 {data['max_step']} {data.get('unit','')}")


def check_current(device,data,target):
    if data.get('max_step'):
        check_step(data,actual(data,device.query(data['query_command'])),target)


def set_verified(device,data,variable,current=None):
    check_reply_unit(data)
    write,target=command(data,variable)
    if current is None:check_current(device,data,target)
    else:check_step(data,current,target)
    try:
        device.write(write)
        reply=device.query(data['query_command']).strip()
        readback=actual(data,reply)
        if distance(data,readback,target)>number(data['tolerance'],'允许绝对误差'):
            raise ValueError(f"目标 {target}，回读 {reply}，超出允许误差 {data['tolerance']}")
    except Exception as exc:
        raise RuntimeError(f"{data['name']} 校验失败 · {write} · {exc}") from exc
    return write,reply


if __name__=='__main__':
    import sys
    source,destination=map(Path, sys.argv[1:])
    config=ConfigParser(interpolation=None)
    with source.open(encoding='utf-8-sig') as f:
        config.read_file(f)
    migrate(config)
    for profile in profiles(config).values():
        validate(profile)
    save(config,destination)
    print('SCPI v3',list(profiles(config)))
