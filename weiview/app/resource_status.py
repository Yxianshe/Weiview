"""Low-frequency background resource sampling; never drives image rendering."""
import ctypes
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import psutil
from PyQt5 import QtCore

GB = 1024**3


class _Utilization(ctypes.Structure):
    _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]


class _Memory(ctypes.Structure):
    _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]


class NvidiaProbe:
    """One owned NVML initialization, device 0; no subprocess or new dependency."""
    def __init__(self, *, library=None):
        if library is None:
            location = str(Path(os.environ.get('SystemRoot', 'C:/Windows'))/'System32'/'nvml.dll') if os.name == 'nt' else 'libnvidia-ml.so.1'
            library = ctypes.CDLL(location)
        self.library = library
        self.active = False
        signatures = {
            'nvmlInit_v2': [], 'nvmlShutdown': [],
            'nvmlDeviceGetHandleByIndex_v2': [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)],
            'nvmlDeviceGetName': [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint],
            'nvmlDeviceGetUtilizationRates': [ctypes.c_void_p, ctypes.POINTER(_Utilization)],
            'nvmlDeviceGetMemoryInfo': [ctypes.c_void_p, ctypes.POINTER(_Memory)],
        }
        for name, arguments in signatures.items():
            function = getattr(library, name)
            function.argtypes = arguments; function.restype = ctypes.c_int
        self._call('nvmlInit_v2'); self.active = True
        try:
            self.handle = ctypes.c_void_p()
            self._call('nvmlDeviceGetHandleByIndex_v2', 0, ctypes.byref(self.handle))
            name = ctypes.create_string_buffer(128)
            self._call('nvmlDeviceGetName', self.handle, name, len(name))
            self.name = name.value.decode('utf-8', errors='replace')
        except (RuntimeError, OSError):
            self.close(); raise

    def _call(self, name, *arguments):
        status = getattr(self.library, name)(*arguments)
        if status:
            raise RuntimeError(f'NVML {name}: {status}')

    def sample(self):
        result = dict(gpu_percent=None, gpu_memory_used=None, gpu_memory_total=None,
                      gpu_name=self.name, gpu_error='')
        errors = []
        try:
            utilization = _Utilization()
            self._call('nvmlDeviceGetUtilizationRates', self.handle, ctypes.byref(utilization))
            result['gpu_percent'] = float(utilization.gpu)
        except (RuntimeError, OSError) as error:
            errors.append(str(error))
        try:
            memory = _Memory()
            self._call('nvmlDeviceGetMemoryInfo', self.handle, ctypes.byref(memory))
            result.update(gpu_memory_used=int(memory.used), gpu_memory_total=int(memory.total))
        except (RuntimeError, OSError) as error:
            errors.append(str(error))
        result['gpu_error'] = '; '.join(errors)
        return result

    def close(self):
        if self.active:
            self.active = False
            self.library.nvmlShutdown()


class ResourceSampler:
    def __init__(self, *, gpu=None):
        self.gpu = gpu
        self._cpu_primed = False

    def sample(self):
        # Reuse one Python worker so psutil's per-thread baseline stays valid.
        cpu = psutil.cpu_percent(interval=None)
        if not self._cpu_primed:
            cpu = None
            self._cpu_primed = True
        memory = psutil.virtual_memory()
        result = dict(cpu_percent=cpu, memory_used=memory.total-memory.available,
                      memory_total=memory.total, memory_percent=memory.percent,
                      process_rss=psutil.Process().memory_info().rss)
        if self.gpu is not None:
            result.update(self.gpu.sample())
        else:
            # Sampling with 3D disabled caused access violations on the user's
            # machine. Do not load NVML in the application while isolating it.
            result.update(gpu_percent=None, gpu_memory_used=None, gpu_memory_total=None,
                          gpu_name='', gpu_error='已暂停GPU监测，正在排查资源采样闪退')
        return result

    def close(self):
        if self.gpu is not None:
            self.gpu.close()


def format_resources(reading):
    def percent(value): return '—' if value is None else f'{value:.0f}%'
    cpu, gpu = percent(reading['cpu_percent']), percent(reading['gpu_percent'])
    if reading['gpu_percent'] is None and '暂停' in reading['gpu_error']:
        gpu = '未监测'
    used, total = reading['memory_used']/GB, reading['memory_total']/GB
    fields = [f'CPU {cpu}', f'GPU {gpu}']
    if reading['gpu_memory_total']:
        fields.append(f"显存 {reading['gpu_memory_used']/GB:.1f}/{reading['gpu_memory_total']/GB:.1f} GB")
    fields.append(f"内存 {used:.1f}/{total:.1f} GB（{percent(reading['memory_percent'])}）")
    tip = (f"CPU与内存为全系统占用；GPU 0为全卡负载，包括其他软件。\n"
           f"维观自身内存：{reading['process_rss']/GB:.2f} GB\n"
           f"显卡：{reading['gpu_name'] or '利用率不可用'}\n容量按1024³字节换算；约每3秒更新。")
    if reading['gpu_error']:
        tip += '\nGPU监测：'+reading['gpu_error']
    if gpu=='未监测':tip+='\n这里只关闭了利用率监测，不代表三维渲染暂停。'
    return '  ·  '.join(fields), tip


class ResourceMonitor(QtCore.QObject):
    updated = QtCore.pyqtSignal(object)

    def __init__(self, parent=None, *, sampler=None):
        super().__init__(parent)
        self.sampler = sampler if sampler is not None else ResourceSampler()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='weiview-resources')
        self._future = None
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self.request)
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(50)
        self._poll_timer.timeout.connect(self._receive_ready)
        self.pending = False; self.closed = False

    def start(self):
        if self.closed: return
        self.timer.start(3000); self.request()

    def request(self):
        if self.closed or self.pending: return
        self.pending = True
        # The worker only runs Python sampling. Qt objects/signals stay on the
        # GUI thread, including completion and shutdown while a sample runs.
        self._future = self._executor.submit(self.sampler.sample)
        self._poll_timer.start()

    def _receive_ready(self):
        if self._future is None or not self._future.done(): return
        future, self._future = self._future, None
        self._poll_timer.stop()
        self.pending = False
        try:
            result = future.result()
        except Exception as error:
            result = dict(error=str(error))
        if not self.closed: self.updated.emit(result)

    def stop(self):
        if self.closed: return
        self.closed = True; self.timer.stop()
        self._poll_timer.stop()
        future, self._future = self._future, None
        self.pending = False
        if future is None:
            self.sampler.close()
        else:
            # Captures only the sampler, never this QObject. A late completion
            # cannot emit into a window that has already been destroyed.
            future.add_done_callback(lambda _, sampler=self.sampler: sampler.close())
        self._executor.shutdown(wait=False, cancel_futures=True)
