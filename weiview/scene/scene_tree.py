"""Scene tree direct manipulation of channel decoration swatches."""
from PyQt5 import QtCore,QtWidgets


class SceneTree(QtWidgets.QTreeWidget):
    colorRequested=QtCore.pyqtSignal(int)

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
