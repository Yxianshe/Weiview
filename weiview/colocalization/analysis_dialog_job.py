"""Source-bound analysis jobs for the co-localization and relationship dialogs."""
from threading import Event

from PyQt5 import QtCore


def write_allowed(dialog, check):
    """Run the last pre-writer widget check on its owning GUI thread."""
    if QtCore.QThread.currentThread()==dialog.thread():return bool(check())
    return QtCore.QMetaObject.invokeMethod(dialog,'_validate_write',QtCore.Qt.BlockingQueuedConnection,
                                         QtCore.Q_RETURN_ARG(bool),QtCore.Q_ARG(object,check))


def run_analysis_dialog_job(dialog,title,work,accepted,*,writes=False,valid=None,error_text=str):
    host=dialog.host;dataset=dialog.dataset
    if dialog.running or host.busy or dialog.closed or host.dataset is not dataset:return False
    binding=host.image_processing_binding();revision=dialog.revision
    event=Event();started=Event();dialog.cancel_event=event
    dialog.running=True;dialog.close_after=False;dialog.set_task_enabled(False)

    def current():
        return (not dialog.closed and not event.is_set() and host.image_processing_current(binding)
                and dialog.revision==revision and (valid is None or valid()))

    def calculate():
        try:
            if writes and not event.is_set() and not write_allowed(dialog,current):
                raise ValueError('来源、参数或记录已改变，未写入文件。')
            if event.is_set():raise InterruptedError('已取消。')
            started.set()
            return work(event),None
        except Exception as error:return None,error_text(error)

    def finished():
        if not dialog.closed:
            dialog.running=False
            dialog.set_task_enabled(not host.busy)

    def done(payload):
        if dialog.closed:return
        dialog.running=False
        if dialog.close_after:dialog.discard();return
        value,error=payload
        if event.is_set():
            dialog.message('已请求取消。已写入的文件会保留。' if writes and started.is_set() else '已取消，本次结果未提交。')
        elif not current():
            if dialog.revision==revision:dialog.changed()
            dialog.message('来源或参数已改变，请核对导出文件。' if writes and started.is_set()
                           else '来源或参数已改变，结果已丢弃。')
        elif error:dialog.message(error)
        else:accepted(value)

    if host.run_job(title,calculate,done,on_finished=finished):return True
    finished();dialog.message('当前任务尚未结束，稍后可重试。')
    return False
