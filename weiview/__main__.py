import argparse
import faulthandler
import os
import sys
from pathlib import Path
import time

_startup_log=None


def startup_stage(text):
    if _startup_log:
        _startup_log.write(f'{time.perf_counter():.3f}  {text}\n');_startup_log.flush()

def main():
    parser=argparse.ArgumentParser(description='维观 / Weiview — microscopy and 3D image analysis')
    parser.add_argument('path',nargs='?')
    parser.add_argument('--sample',action='store_true')
    parser.add_argument('--scalar-session',help='Open scalar source-reference JSON settings (or a legacy NPZ session)')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    temp=root/'temp';temp.mkdir(exist_ok=True)
    for key in ('TMP','TEMP','TMPDIR'):os.environ[key]=str(temp)
    from PyQt5 import QtCore,QtGui,QtWidgets
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps)
    app=QtWidgets.QApplication(sys.argv[:1])
    from weiview.app.identity import apply_identity
    apply_identity(app)
    from weiview.app.theme import apply_theme, FONT_FAMILY, FONT_PT, TOKENS
    apply_theme(app)
    splash_image=QtGui.QPixmap(420,180);splash_image.fill(QtGui.QColor(TOKENS['shell']))
    painter=QtGui.QPainter(splash_image)
    painter.drawPixmap(28,42,app.windowIcon().pixmap(66,66))
    painter.setPen(QtGui.QColor(TOKENS['text']));painter.setFont(QtGui.QFont(FONT_FAMILY,20,QtGui.QFont.DemiBold))
    painter.drawText(112,77,'维观 · Weiview')
    painter.setFont(QtGui.QFont(FONT_FAMILY,FONT_PT));painter.setPen(QtGui.QColor(TOKENS['muted']))
    painter.drawText(114,105,'科研图像与三维分析工作站');painter.end()
    splash=QtWidgets.QSplashScreen(splash_image)
    splash.showMessage('正在加载三维引擎与分析组件…',QtCore.Qt.AlignBottom|QtCore.Qt.AlignHCenter,QtGui.QColor(TOKENS['muted']))
    splash.show();app.processEvents();startup_stage('Splash visible')
    from weiview.app.widgets import STYLE, NoWheelEdits
    wheel=NoWheelEdits(app);app.installEventFilter(wheel)
    from weiview.app.window import MainWindow
    startup_stage('3D and analysis imports ready')
    window=MainWindow()
    window.adapt_to_screen()
    window.show()
    splash.finish(window);window.raise_();window.activateWindow();startup_stage('Main window visible')
    if args.scalar_session:
        QtCore.QTimer.singleShot(100,lambda:window.load_scalar_session(args.scalar_session))
    elif args.path:
        QtCore.QTimer.singleShot(100,lambda:window.load_session(args.path) if args.path.endswith('.weiview') else window.load_path(args.path))
    elif args.sample:QtCore.QTimer.singleShot(100,window.open_sample)
    exit_code=app.exec_()
    # Destroy the native VTK/Qt widget tree while QApplication is still alive.
    # Letting Python's finalizer order destroy the app first can crash on exit.
    window.deleteLater()
    app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete)
    sys.exit(exit_code)

def run(entry=None,log_path=None,show_error=True):
    """pythonw has no console: retain real startup exceptions instead of losing them."""
    global _startup_log
    path=Path(log_path) if log_path else Path(__file__).resolve().parents[1]/'temp'/'startup.log'
    path.parent.mkdir(parents=True,exist_ok=True)
    stdout,stderr=sys.stdout,sys.stderr
    with path.open('a',encoding='utf-8',buffering=1) as log:
        _startup_log=log
        if sys.stdout is None:sys.stdout=log
        if sys.stderr is None:sys.stderr=log
        startup_stage(f'Start PID {os.getpid()} · {sys.executable}')
        owns_fault_handler = not faulthandler.is_enabled()
        if owns_fault_handler: faulthandler.enable(file=log, all_threads=True)
        try:
            (entry or main)()
            return 0
        except Exception:
            import traceback
            traceback.print_exc(file=log)
            if show_error and sys.platform=='win32':
                import ctypes
                ctypes.windll.user32.MessageBoxW(None,f'维观启动未完成。错误已保存到：\n{path}\n\n'+traceback.format_exc().strip().splitlines()[-1],'维观 · 启动错误',0x10)
            return 1
        finally:
            if owns_fault_handler: faulthandler.disable()
            sys.stdout,sys.stderr=stdout,stderr;_startup_log=None


if __name__=='__main__':sys.exit(run())
