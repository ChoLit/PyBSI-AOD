"""Windows single-slot notification. The mapping still holds only ASCII occupancy."""
import ctypes as c
import hashlib
from contextlib import contextmanager

def function(kernel,name,result,*args):
    f=getattr(kernel,name)
    f.argtypes=args
    f.restype=result
    return f

class OccupancyEvent:
    def __init__(self,name,offset):
        kernel=c.WinDLL('kernel32',use_last_error=True)
        ptr,num,string=c.c_void_p,c.c_ulong,c.c_wchar_p
        create=function(kernel,'CreateEventW',ptr,ptr,c.c_int,c.c_int,string)
        mutex=function(kernel,'CreateMutexW',ptr,ptr,c.c_int,string)
        self._wait=function(kernel,'WaitForSingleObject',num,ptr,num)
        self._set=function(kernel,'SetEvent',c.c_int,ptr)
        self._reset=function(kernel,'ResetEvent',c.c_int,ptr)
        self._release=function(kernel,'ReleaseMutex',c.c_int,ptr)
        self._close=function(kernel,'CloseHandle',c.c_int,ptr)
        key='Local\\PyBSI_'+hashlib.sha256((name+'|'+str(offset)).encode()).hexdigest()
        self.guard=mutex(None,False,key+'_write')
        if not self.guard:raise c.WinError(c.get_last_error())
        self.ready=create(None,True,False,key+'_ready')
        if not self.ready:
            error=c.WinError(c.get_last_error())
            self.close()
            raise error
    @contextmanager
    def locked(self):
        result=self._wait(self.guard,250)
        if result==258:raise TimeoutError('等待原子状态写入超时')
        if result not in (0,128):raise c.WinError(c.get_last_error())
        try:
            if result==128:
                self.clear()
                raise OSError('上次写入异常中止，已丢弃该帧')
            yield
        finally:self._release(self.guard)
    def clear(self):
        if not self._reset(self.ready):raise c.WinError(c.get_last_error())
    def signal(self):
        if not self._set(self.ready):raise c.WinError(c.get_last_error())
    def wait(self,ms):
        status=self._wait(self.ready,ms)
        if status not in (0,258):raise c.WinError(c.get_last_error())
        return status==0
    def take(self,reader):
        with self.locked():
            if not self.wait(0):return None
            self.clear()
            return reader()
    def close(self):
        for attr in ('ready','guard'):
            h=getattr(self,attr,None)
            if h:self._close(h);setattr(self,attr,None)
