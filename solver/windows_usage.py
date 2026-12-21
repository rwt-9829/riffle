"""Subset of resource.getrusage used by the Windows training driver."""
from ctypes import (Structure, WinDLL, byref, c_size_t, c_ulonglong, c_void_p, c_ulong,
                    sizeof, WinError)
from types import SimpleNamespace
from subprocess import TimeoutExpired

RUSAGE_SELF = 0
kernel = WinDLL('kernel32', use_last_error=True)
psapi = WinDLL('psapi', use_last_error=True)
kernel.GetCurrentProcess.restype = c_void_p


class Counters(Structure):
    _fields_ = [('cb', c_ulong), ('PageFaultCount', c_ulong),
                ('PeakWorkingSetSize', c_size_t), ('WorkingSetSize', c_size_t),
                ('QuotaPeakPagedPoolUsage', c_size_t), ('QuotaPagedPoolUsage', c_size_t),
                ('QuotaPeakNonPagedPoolUsage', c_size_t), ('QuotaNonPagedPoolUsage', c_size_t),
                ('PagefileUsage', c_size_t), ('PeakPagefileUsage', c_size_t)]


def process_usage(handle, *, exited=False):
    # GetProcessTimes returns elapsed CPU in 100 ns units. Keep the
    # non-Darwin ru_maxrss convention used in run.py (KiB).
    times = [c_ulonglong() for _ in range(4)]
    mem = Counters()
    mem.cb = sizeof(mem)
    h = c_void_p(handle)
    if not kernel.GetProcessTimes(h, *map(byref, times)):
        raise WinError()
    if not psapi.GetProcessMemoryInfo(h, byref(mem), sizeof(mem)) and not exited:
        raise WinError()
    return SimpleNamespace(ru_utime=times[3].value / 1e7, ru_stime=times[2].value / 1e7,
                           ru_maxrss=mem.PeakWorkingSetSize // 1024)


def child_usage(child):
    # An exited child may report an empty working set even with its process
    # handle open. Keep the OS high-water mark while the child is live.
    handle = int(child._handle)
    peak = 0
    while True:
        try:
            child.wait(timeout=.025)
            break
        except TimeoutExpired:
            try:
                peak = max(peak, process_usage(handle).ru_maxrss)
            except OSError:
                if child.poll() is None:
                    raise
    usage = process_usage(handle, exited=True)
    usage.ru_maxrss = max(peak, usage.ru_maxrss)
    return usage


def getrusage(who):
    if who != RUSAGE_SELF:
        raise ValueError('Only RUSAGE_SELF is supported')
    return process_usage(kernel.GetCurrentProcess())
