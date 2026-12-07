"""Reusable Agent dock with accessible, DPI-aware window controls."""
from PyQt5 import QtCore, QtWidgets
from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import icon


TITLE_BUTTON_SIZE = 32
TITLE_ICON_SIZE = 20


class AgentDock(QtWidgets.QDockWidget):
    def __init__(self, host, panel):
        super().__init__('Agent · 提问与操作', host)
        self.setObjectName('AgentDock')
        # Closing the dock only hides it: the connection, task and draft survive.
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, False)
        self.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.setWidget(panel)
        self._floating_size_set = False

        title = QtWidgets.QWidget(self)
        title.setObjectName('AgentDockTitle')
        row = QtWidgets.QHBoxLayout(title)
        row.setContentsMargins(10, 4, 6, 4)
        row.setSpacing(6)
        label = QtWidgets.QLabel(self.windowTitle(), title)
        # Leave title mouse events to QDockWidget for dragging/double-clicking.
        label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        row.addWidget(label, 1)
        self.float_button = self._title_button(title, 'AgentFloatButton')
        self.float_button.clicked.connect(self._toggle_floating)
        row.addWidget(self.float_button)
        self.close_button = self._title_button(title, 'AgentCloseButton')
        self.close_button.setIcon(icon('x'))
        self.close_button.setToolTip('关闭助手（保留对话，可点击 Agent 重新打开）')
        self.close_button.setStatusTip(self.close_button.toolTip())
        self.close_button.setAccessibleName('关闭助手')
        self.close_button.clicked.connect(self.close)
        row.addWidget(self.close_button)
        self.setTitleBarWidget(title)
        self.topLevelChanged.connect(self._floating_changed)
        self._floating_changed(False)

    @staticmethod
    def _title_button(parent, name):
        button = QtWidgets.QToolButton(parent)
        button.setObjectName(name)
        button.setFixedSize(TITLE_BUTTON_SIZE, TITLE_BUTTON_SIZE)
        button.setIconSize(QtCore.QSize(TITLE_ICON_SIZE, TITLE_ICON_SIZE))
        button.setFocusPolicy(QtCore.Qt.StrongFocus)
        button.setCursor(QtCore.Qt.PointingHandCursor)
        return button

    def _floating_changed(self, floating):
        text = '停靠到主窗口' if floating else '悬浮助手窗口'
        self.float_button.setIcon(icon('panel-right' if floating else 'external-link'))
        self.float_button.setToolTip(text)
        self.float_button.setStatusTip(text)
        self.float_button.setAccessibleName(text)

    def _toggle_floating(self):
        visible = self.isVisible()
        self.setFloating(not self.isFloating())
        if visible:
            self.show_panel()

    def show_panel(self):
        if self.isFloating():
            if not self._floating_size_set:
                self.resize(420, 620)
                self._floating_size_set = True
            # show() alone does not restore a minimized native floating dock.
            self.showNormal()
            fit_dialog_size(self)
        else:
            self.show()
