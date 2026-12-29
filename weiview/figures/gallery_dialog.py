"""科研画廊入口。Open reference galleries only on explicit request."""

from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import icon, note
from .gallery import gallery_links


class GalleryDialog(QtWidgets.QDialog):
    """列出本机与在线资料。不会传送当前图像或工程参数。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('科研画廊')
        self.resize(560, 548)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        title = QtWidgets.QLabel('科研画廊')
        title.setProperty('pageTitle', True)
        layout.addWidget(title)
        layout.addWidget(note('在浏览器中查看参考案例，当前数据留在维观。'))
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        body = QtWidgets.QWidget()
        entries = QtWidgets.QVBoxLayout(body)
        entries.setContentsMargins(0, 0, 8, 0)
        entries.setSpacing(4)
        for link in gallery_links():
            url = QtCore.QUrl(link.url)
            button = QtWidgets.QPushButton(icon('folder-open' if url.isLocalFile() else 'external-link'), link.title)
            button.setProperty('galleryLink', True)
            button.setToolTip(url.toDisplayString())
            button.setAccessibleDescription(link.description)
            button.setAutoDefault(False)
            button.clicked.connect(lambda checked, target=url: self.visit(target))
            entries.addWidget(button)
            description = note(link.description)
            description.setWordWrap(True)
            entries.addWidget(description)
            entries.addSpacing(3)
        entries.addStretch()
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        footer = QtWidgets.QHBoxLayout()
        self.message = note('')
        self.message.setWordWrap(True)
        footer.addWidget(self.message, 1)
        close = QtWidgets.QPushButton('关闭')
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)
        fit_dialog_size(self)

    def visit(self, url):
        if QtGui.QDesktopServices.openUrl(url):
            self.message.setText('已请求打开本机画廊。' if url.isLocalFile() else '已请求打开 ' + url.host())
        else:
            self.message.setText('无法打开。可复制地址到浏览器。')
            self.message.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self.message.setText(self.message.text() + '\n' + url.toDisplayString())
