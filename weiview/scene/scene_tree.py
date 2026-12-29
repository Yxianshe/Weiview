"""Scene tree direct manipulation of channel decoration swatches."""
from PyQt5 import QtCore,QtWidgets


class ScenePanel(QtWidgets.QWidget):
    """Give the tree an extra row on short displays without changing split sizes."""
    def __init__(self):
        super().__init__()
        from weiview.app.widgets import heading
        self.setObjectName('ScenePanel')
        self.title = heading('场景与对象')

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.title.setVisible(self.height() >= 245)


class SceneTree(QtWidgets.QTreeWidget):
    colorRequested=QtCore.pyqtSignal(int)

    def keyPressEvent(self, event):
        item = self.currentItem()
        key = item.data(0, QtCore.Qt.UserRole) if item is not None else None
        if key and key[0] == 'source' and event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.itemActivated.emit(item, 0)
            event.accept()
            return
        super().keyPressEvent(event)

    def decoration_rect(self,item):
        index=self.indexFromItem(item)
        option=self.viewOptions();option.rect=self.visualRect(index)
        self.itemDelegate(index).initStyleOption(option,index)
        return self.style().subElementRect(QtWidgets.QStyle.SE_ItemViewItemDecoration,option,self)

    def mouseReleaseEvent(self,event):
        item=self.itemAt(event.pos())
        target=None
        if item is not None and event.button()==QtCore.Qt.LeftButton:
            key=item.data(0,QtCore.Qt.UserRole)
            if key and key[0]=='channel' and self.decoration_rect(item).contains(event.pos()):target=key[1]
        super().mouseReleaseEvent(event)
        if target is not None:self.colorRequested.emit(target)
