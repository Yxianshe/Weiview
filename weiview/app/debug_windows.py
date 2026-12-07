"""Non-activating background windows for automated checks, never normal launch."""
import atexit
import json
import os
import sys
from pathlib import Path
from PyQt5 import QtCore,QtWidgets


class NativeActivationGate:
    """Prevent activation only for this process's GUI thread on Windows."""
    def __init__(self,app):
        import ctypes
        self.blocked=0
        self.api=ctypes.WinDLL('user32',use_last_error=True)
        procedure=ctypes.WINFUNCTYPE(ctypes.c_ssize_t,ctypes.c_int,ctypes.c_size_t,ctypes.c_ssize_t)
        self.api.CallNextHookEx.argtypes=(ctypes.c_void_p,ctypes.c_int,ctypes.c_size_t,ctypes.c_ssize_t)
        self.api.CallNextHookEx.restype=ctypes.c_ssize_t
        self.api.GetWindowThreadProcessId.argtypes=(ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong))
        self.api.SetWindowsHookExW.argtypes=(ctypes.c_int,procedure,ctypes.c_void_p,ctypes.c_ulong)
        self.api.SetWindowsHookExW.restype=ctypes.c_void_p
        self.api.UnhookWindowsHookEx.argtypes=(ctypes.c_void_p,)
        self.api.UnhookWindowsHookEx.restype=ctypes.c_bool
        def gate(code,window,data):
            if code in (5,9) and window:  # HCBT_ACTIVATE / HCBT_SETFOCUS
                process=ctypes.c_ulong()
                self.api.GetWindowThreadProcessId(window,ctypes.byref(process))
                if process.value==os.getpid():self.blocked+=1;return 1
            return self.api.CallNextHookEx(None,code,window,data)
        self.callback=procedure(gate)
        thread=ctypes.windll.kernel32.GetCurrentThreadId()
        self.handle=self.api.SetWindowsHookExW(5,self.callback,None,thread)  # WH_CBT, own thread only
        if not self.handle:raise OSError(ctypes.get_last_error(),'Cannot protect background GUI activation; stopping the debug run.')
        # Tests may end and restart Qt event loops in the same process. Keep
        # the gate until process teardown, including native widget disposal.
        atexit.register(self.close)

    def close(self):
        if self.handle:self.api.UnhookWindowsHookEx(self.handle);self.handle=None


class BackgroundWindows(QtCore.QObject):
    def prepare(self,widget):
        if not isinstance(widget,QtWidgets.QWidget) or not widget.isWindow():return
        if widget.windowType() in (QtCore.Qt.Popup,QtCore.Qt.ToolTip):return
        if widget.property('weiviewBackgroundPreparing'):return
        widget.setAttribute(QtCore.Qt.WA_ShowWithoutActivating,True)
        required=QtCore.Qt.WindowStaysOnBottomHint|QtCore.Qt.WindowDoesNotAcceptFocus
        # Qt rebuilds dock flags when floating/redocking. A marker from the
        # previous native window is not evidence that its flags still apply.
        if widget.windowFlags() & required == required:return
        widget.setProperty('weiviewBackgroundPreparing',True)
        visible=widget.isVisible()
        try:
            widget.setProperty('weiviewBackgroundDebug',True)
            widget.setWindowFlags(widget.windowFlags()|required)
            # setWindowFlags hides a shown native window, including inside its
            # Show event. Restore synchronously, never after a later user close.
            if visible:widget.show()
        finally:widget.setProperty('weiviewBackgroundPreparing',False)

    def eventFilter(self,obj,event):
        if event.type() in (QtCore.QEvent.Polish,QtCore.QEvent.Show):self.prepare(obj)
        return False


def enable_background_debug(app):
    """Verification scripts/fixtures call this before constructing windows."""
    if os.environ.get('WEIVIEW_FOREGROUND_DEBUG')=='1':return False
    if sys.platform=='win32' and not hasattr(app,'_weiview_activation_gate'):
        app._weiview_activation_gate=NativeActivationGate(app)
    if not hasattr(app,'_weiview_background_windows'):
        app.setAttribute(QtCore.Qt.AA_DontUseNativeDialogs,True)
        owner=BackgroundWindows(app);app._weiview_background_windows=owner
        app.installEventFilter(owner)
        for widget in app.topLevelWidgets():owner.prepare(widget)
    return True


def owns_foreground():
    """Read only a process ID, never another app's title, text or pixels."""
    if sys.platform!='win32':return QtWidgets.QApplication.activeWindow() is not None
    import ctypes
    api=ctypes.windll.user32;api.GetForegroundWindow.restype=ctypes.c_void_p
    api.GetWindowThreadProcessId.argtypes=(ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong))
    process=ctypes.c_ulong();api.GetWindowThreadProcessId(api.GetForegroundWindow(),ctypes.byref(process))
    return process.value==os.getpid()


def background_debug_active():
    return hasattr(QtWidgets.QApplication.instance(),'_weiview_background_windows')


def save_debug_snapshot(widget,path):
    """Capture this application's widgets only; never sample the user's desktop.

    Qt grabs can omit native OpenGL children. Save their render separately and
    label the capture kind, rather than presenting a controls grab as a complete
    native screenshot. Foreground verification is an explicit opt-in.
    """
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    app=QtWidgets.QApplication.instance()
    if not background_debug_active():return widget.screen().grabWindow(int(widget.winId())).save(str(path))
    saved=widget.grab().save(str(path))
    metadata=dict(kind='background_qt_controls',foreground_capture=False,native_children_may_be_absent=True)
    view=getattr(widget,'view',None)
    if view is not None and getattr(view,'initialized',False) and view.isVisible():
        render=path.with_name(path.stem+'.render.png');view.capture(render,scale=1);metadata['separate_render']=render.name
    metadata['debug_process_owns_foreground']=owns_foreground()
    gate=getattr(app,'_weiview_activation_gate',None)
    if gate is not None:metadata['blocked_activation_requests']=gate.blocked
    if metadata['debug_process_owns_foreground']:raise RuntimeError('Background debug process unexpectedly owns the foreground.')
    path.with_suffix(path.suffix+'.capture.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return saved
