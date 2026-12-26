"""Single-producer Windows mapping for AODStudio atom_input.snapshot."""
import ctypes as c
import mmap, struct, time
from occupancy_event import OccupancyEvent

DEFAULT = 'global_share_memory'


class Publisher:
    def __init__(self):
        self.name = None
        self.mem = None

    def open(self, name, offset=0):
        name = name.strip()
        if not name or '\0' in name or len(name) > 259:
            raise ValueError("请输入有效的 Windows 映射名。")
        if not 0 <= offset <= 16777216:
            raise ValueError("字节偏移范围为 0–16777216")
        if self.name == name:
            if self.offset == offset:
                return
            self.close()
        size = max(1000, offset + 49)
        kernel = c.WinDLL('kernel32', use_last_error=True)
        create = kernel.CreateFileMappingW
        create.argtypes = [c.c_void_p, c.c_void_p, c.c_ulong, c.c_ulong, c.c_ulong, c.c_wchar_p]
        create.restype = c.c_void_p
        kernel.CloseHandle.argtypes = [c.c_void_p]
        c.set_last_error(0)
        handle = create(-1, None, 4, 0, size, name)
        if not handle:
            raise c.WinError(c.get_last_error())
        try:
            if c.get_last_error() == 183:
                raise ValueError("此地址已被占用，请关闭旧版或更换地址。")
            mem = mmap.mmap(-1, size, tagname=name)
        finally:
            kernel.CloseHandle(handle)
        self.close()
        try:
            self.event = OccupancyEvent(name, offset)
            self.name, self.mem, self.offset = name, mem, offset
            self.invalidate()
        except Exception:
            if self.mem is not None:
                self.event.close()
                self.mem = self.name = None
            mem.close()
            raise

    def invalidate(self):
        if self.mem is not None:
            with self.event.locked():
                self.event.clear()
                self.mem[self.offset:self.offset+25] = b'?' * 25

    def send(self, bits, frame_id=0):
        if self.mem is None:
            return
        if not isinstance(bits, str) or len(bits) != 25 or set(bits) - set('01'):
            self.invalidate()
            raise ValueError("AOD 工作台要求恰好 25 个阱。")
        # The reader rejects any non-bit. Commit byte zero last.
        with self.event.locked():
            cleared = not self.event.wait(0)
            self.mem[self.offset] = 63
            struct.pack_into('<8sQQ', self.mem, self.offset+25, b'BSI_META',frame_id,time.time_ns())
            self.mem[self.offset+1:self.offset+25] = bits[1:].encode('ascii')
            self.mem[self.offset] = ord(bits[0])
            self.event.signal()
            return cleared

    def close(self):
        if self.mem is not None:
            try:
                self.invalidate()
            finally:
                self.event.close()
                self.mem.close()
                self.mem = self.name = None
