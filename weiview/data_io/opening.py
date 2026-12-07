"""Cancellable image opening; GUI ownership stays outside the reader thread."""
import threading
import time
import traceback
from PyQt5 import QtCore, QtWidgets
from weiview.app.widgets import heading, note, icon


class _OpeningDialog(QtWidgets.QDialog):
    cancelled = QtCore.pyqtSignal()

    def __init__(self, title, source, parent=None):
        super().__init__(parent)
        self.setWindowTitle('维观 · 打开数据')
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.setMinimumWidth(360);self.resize(470,220)
        self._complete=False;self._cancelling=False;self.started=time.monotonic()
        layout=QtWidgets.QVBoxLayout(self);layout.setSpacing(12)
        top=QtWidgets.QHBoxLayout()
        mark=QtWidgets.QLabel();mark.setPixmap(icon('layers',role='accent').pixmap(32,32))
        top.addWidget(mark);top.addWidget(heading(title),1);layout.addLayout(top)
        self.source=heading(source,elide=True)
        self.source.setTextFormat(QtCore.Qt.PlainText);layout.addWidget(self.source)
        self.detail=note('正在准备读取…');self.detail.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(self.detail)
        self.progress=QtWidgets.QProgressBar();self.progress.setRange(0,0)
        self.progress.setTextVisible(False);layout.addWidget(self.progress)
        row=QtWidgets.QHBoxLayout();self.elapsed=note('0.0 s');row.addWidget(self.elapsed,1)
        self.cancel_button=QtWidgets.QPushButton('取消')
        self.cancel_button.setProperty('role','stop')
        self.cancel_button.setAutoDefault(False);self.cancel_button.setDefault(False)
        self.cancel_button.clicked.connect(self.reject);self.cancel_button.installEventFilter(self)
        row.addWidget(self.cancel_button);layout.addLayout(row)
        self.timer=QtCore.QTimer(self);self.timer.setInterval(250)
        self.timer.timeout.connect(lambda:self.elapsed.setText(f'{time.monotonic()-self.started:.1f} s'))
        self.timer.start()

    def update_progress(self,text,current,total):
        if self._cancelling:return
        self.detail.setText(text)
        self.progress.setRange(0,max(0,total));self.progress.setValue(current)

    def finish(self):
        self._complete=True;self.timer.stop();self.done(QtWidgets.QDialog.Accepted)

    def reject(self):
        if self._complete:
            super().reject()
        elif not self._cancelling:
            self._cancelling=True
            self.detail.setText('正在结束当前操作。当前数据和场景会保留。')
            self.progress.setRange(0,0)
            self.cancel_button.setEnabled(False)
            self.cancelled.emit()

    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):return True
        return super().eventFilter(obj,event)

    def keyPressEvent(self,event):
        if event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):event.accept();return
        super().keyPressEvent(event)


class _Signals(QtCore.QObject):
    progress=QtCore.pyqtSignal(str,int,int)
    finished=QtCore.pyqtSignal(object,object)


class _Reader(QtCore.QRunnable):
    def __init__(self,function,token):
        super().__init__();self.function=function;self.token=token;self.signals=_Signals()

    def run(self):
        result,error=None,None
        try:
            if not self.token.is_set():
                result=self.function(self.token.is_set,self.signals.progress.emit)
        except InterruptedError:
            self.token.set()
        except Exception:
            error=traceback.format_exc()
        if self.token.is_set():result=error=None
        self.signals.finished.emit(result,error)


class OpenOperation(QtCore.QObject):
    """One cooperative read, one completion; cancellation never applies a result.

    Readers accept ``(cancel, progress)``. Progress is ``(text, current, total)``;
    total=0 is indeterminate. Noninterruptible native IO is allowed to return
    safely, then its result is discarded. Never terminate a Python/Qt thread.
    """
    finished=QtCore.pyqtSignal(object,object,bool)

    def __init__(self,title,source,function,pool,parent=None):
        super().__init__(parent)
        self.pool=pool;self.token=threading.Event()
        self.dialog=_OpeningDialog(title,str(source),parent)
        self.dialog.cancelled.connect(self.token.set)
        self.worker=_Reader(function,self.token)
        self.worker.signals.progress.connect(self.dialog.update_progress)
        self.worker.signals.finished.connect(self._finished)

    def cancelled(self):return self.token.is_set()

    def start(self):
        self.dialog.show();self.pool.start(self.worker)

    def _finished(self,result,error):
        cancelled=self.cancelled();self.dialog.finish()
        self.finished.emit(None if cancelled else result,None if cancelled else error,cancelled)
        self.dialog.deleteLater()
