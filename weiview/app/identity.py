"""One application mark; scientific controls retain their own icon vocabulary."""
from pathlib import Path
from PyQt5 import QtCore, QtGui

ICON_STEM='weiview-cube-cell-v2'
ICON_PATH=Path(__file__).parents[1]/'icons'/f'{ICON_STEM}.ico'
APP_ID='Weiview.Volume.Workstation'


def app_icon():return QtGui.QIcon(str(ICON_PATH))


class _ChineseQtTranslator(QtCore.QTranslator):
    def translate(self, context, source, disambiguation=None, n=-1):
        if context in ('QPlatformTheme', 'QDialogButtonBox'):
            buttons = {'Cancel': '取消', 'OK': '确定', 'Save': '保存',
                       '&Yes': '是(&Y)', '&No': '否(&N)'}
            if source in buttons:
                return buttons[source]
        return super().translate(context, source, disambiguation, n)


def apply_qt_chinese(app):
    if hasattr(app, '_weiview_qt_translator'):
        return
    translator = _ChineseQtTranslator(app)
    translator.load('qt_zh_CN', QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.TranslationsPath))
    app.installTranslator(translator)
    app._weiview_qt_translator = translator


def apply_identity(app):
    import sys
    if sys.platform=='win32':
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    app.setApplicationName('Weiview');app.setOrganizationName('Weiview');app.setWindowIcon(app_icon())
    apply_qt_chinese(app)
