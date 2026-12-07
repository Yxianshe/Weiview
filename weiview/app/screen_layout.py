"""Logical-pixel window fitting and event-driven screen metrics ownership."""
from PyQt5 import QtCore


def fitted_geometry(current,available,*,margin=(12,24),frame_margins=None):
    frame=frame_margins or QtCore.QMargins()
    # Keep padding valid even for a transient, extremely small screen area.
    left=min(frame.left(),max(0,available.width()-1))
    right=min(frame.right(),max(0,available.width()-left-1))
    top=min(frame.top(),max(0,available.height()-1))
    bottom=min(frame.bottom(),max(0,available.height()-top-1))
    mx=min(margin[0],max(0,(available.width()-left-right-1)//2))
    my=min(margin[1],max(0,(available.height()-top-bottom-1)//2))
    area=available.adjusted(left+mx,top+my,-right-mx,-bottom-my)
    width=min(current.width(),area.width());height=min(current.height(),area.height())
    width=max(1,width);height=max(1,height)
    left=min(max(current.x(),area.left()),area.right()-width+1)
    top=min(max(current.y(),area.top()),area.bottom()-height+1)
    return QtCore.QRect(left,top,width,height)


def window_screen(widget):
    handle=widget.windowHandle()
    return handle.screen() if handle else widget.screen()


def frame_margins(widget):
    handle=widget.windowHandle()
    return handle.frameMargins() if handle else QtCore.QMargins()


class _ScreenFit(QtCore.QObject):
    """One owned timer and current-screen subscription per application window."""
    def __init__(self,widget,callback):
        super().__init__(widget)
        self.widget=widget;self.callback=callback;self.screen=None;self.handle=None
        self.timer=QtCore.QTimer(self);self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.flush);widget.installEventFilter(self)
        self.bind();self.schedule()

    @QtCore.pyqtSlot()
    def schedule(self):
        if not self.timer.isActive():self.timer.start(0)

    @QtCore.pyqtSlot()
    def screen_gone(self):
        self.screen=None;self.schedule()

    @QtCore.pyqtSlot()
    def handle_gone(self):
        self.handle=None;self.schedule()

    def bind(self):
        handle=self.widget.windowHandle()
        if handle is not self.handle:
            if self.handle is not None:
                try:
                    self.handle.screenChanged.disconnect(self.schedule)
                    self.handle.destroyed.disconnect(self.handle_gone)
                except (RuntimeError,TypeError):pass  # Native handle may already be gone.
            self.handle=handle
            if handle is not None:
                handle.screenChanged.connect(self.schedule)
                handle.destroyed.connect(self.handle_gone)
        screen=window_screen(self.widget)
        if screen is self.screen:return
        if self.screen is not None:
            try:
                for name in ('availableGeometryChanged','geometryChanged','logicalDotsPerInchChanged'):
                    getattr(self.screen,name).disconnect(self.schedule)
                self.screen.destroyed.disconnect(self.screen_gone)
            except (RuntimeError,TypeError):pass  # Removed screens disconnect themselves.
        self.screen=screen
        if screen is not None:
            for name in ('availableGeometryChanged','geometryChanged','logicalDotsPerInchChanged'):
                getattr(screen,name).connect(self.schedule)
            screen.destroyed.connect(self.screen_gone)

    @QtCore.pyqtSlot()
    def flush(self):
        if self.widget.isHidden() or not self.widget.isVisible() or self.widget.isMinimized():return
        self.bind();self.callback()

    def eventFilter(self,obj,event):
        if event.type() in (QtCore.QEvent.Show,QtCore.QEvent.WinIdChange,QtCore.QEvent.WindowStateChange):self.schedule()
        return False


def watch_screen(widget,callback):
    watcher=getattr(widget,'_weiview_screen_fit',None)
    if watcher is None:
        watcher=_ScreenFit(widget,callback);widget._weiview_screen_fit=watcher
    else:
        watcher.callback=callback;watcher.schedule()
    return watcher


def _fit_dialog_now(dialog):
    screen=window_screen(dialog)
    if screen is None:return  # Screen removal can precede its replacement.
    available=screen.availableGeometry()
    if not available.isValid():return
    margins=frame_margins(dialog)
    cap=fitted_geometry(QtCore.QRect(available.topLeft(),available.size()),available,
                        margin=(16,32),frame_margins=margins)
    baseline=dialog._weiview_dialog_minimum
    dialog.setMinimumSize(min(baseline.width(),cap.width()),min(baseline.height(),cap.height()))
    if dialog.isMaximized() or dialog.isFullScreen():return
    geometry=fitted_geometry(dialog.geometry(),available,margin=(16,32),frame_margins=margins)
    if geometry!=dialog.geometry():dialog.setGeometry(geometry)


def fit_dialog_size(dialog):
    """Fit now and follow later changes, preserving the declared minimum size."""
    if not hasattr(dialog,'_weiview_dialog_minimum'):
        dialog._weiview_dialog_minimum=QtCore.QSize(dialog.minimumSize())
    watch_screen(dialog,lambda:_fit_dialog_now(dialog))
    _fit_dialog_now(dialog)
