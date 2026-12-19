"""Current working set and OS high water marks from PROCESS_MEMORY_COUNTERS_EX."""
import ctypes as c

class Counters(c.Structure):
    _fields_=[('cb',c.c_uint32),('faults',c.c_uint32)]+[
        (k,c.c_size_t) for k in ('peak_rss','rss','qpp','qp','qnp','qn','pagefile','peak_private','private')]


get=c.WinDLL('kernel32',use_last_error=True).K32GetProcessMemoryInfo
get.argtypes=[c.c_void_p,c.POINTER(Counters),c.c_uint32]
get.restype=c.c_int

def memory(handle=-1):
    m=Counters()
    m.cb=c.sizeof(m)
    if not get(handle,c.byref(m),m.cb):
        raise c.WinError(c.get_last_error())
    return dict(rss=m.rss,peak_rss=m.peak_rss,private=m.private,peak_private=m.peak_private)
