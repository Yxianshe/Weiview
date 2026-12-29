"""同一体积的多选区管理。Named inclusive XYZ regions for one volume."""

from dataclasses import replace

from PyQt5 import QtCore, QtWidgets

from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import note


class RegionDialog(QtWidgets.QDialog):
    """添加和移除只改变列表，应用才切换显示及分析范围。"""

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.dataset = host.dataset
        self.setWindowTitle('ROI 列表')
        self.resize(580, 390)
        layout = QtWidgets.QVBoxLayout(self)
        current = note('当前范围以 XYZ 体素坐标表示，包含两端。')
        current.setWordWrap(True)
        layout.addWidget(current)
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText('选区名称')
        self.name.setAccessibleName('选区名称')
        self.add = QtWidgets.QPushButton('添加当前范围')
        self.add.clicked.connect(self.store)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.name, 1)
        row.addWidget(self.add)
        layout.addLayout(row)
        self.table = QtWidgets.QTreeWidget()
        self.table.setHeaderLabels(['选区名称', 'X', 'Y', 'Z'])
        self.table.setRootIsDecorated(False)
        self.table.setAccessibleName('已保存的 ROI')
        header = self.table.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, header.Stretch)
        for col in (1, 2, 3):
            header.setSectionResizeMode(col, header.ResizeToContents)
        self.table.itemActivated.connect(self.apply)
        self.table.itemSelectionChanged.connect(self.update_actions)
        layout.addWidget(self.table, 1)
        self.status = note('双击一行应用到当前体积的所有时间帧。分析使用该范围，保留原始坐标。')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        footer = QtWidgets.QHBoxLayout()
        self.remove = QtWidgets.QPushButton('从列表移除')
        self.remove.clicked.connect(self.drop)
        footer.addWidget(self.remove)
        footer.addStretch()
        close = QtWidgets.QPushButton('关闭')
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        self.use = QtWidgets.QPushButton('应用选区')
        self.use.setProperty('role', 'primary')
        self.use.clicked.connect(self.apply)
        footer.addWidget(self.use)
        layout.addLayout(footer)
        for button in (self.add, self.remove, close, self.use):
            button.setAutoDefault(False)
        self.name.returnPressed.connect(self.store)
        self.rebuild()
        fit_dialog_size(self)

    def update_actions(self):
        selected = bool(self.table.selectedItems())
        self.remove.setEnabled(selected)
        self.use.setEnabled(selected)

    def rebuild(self, selected=None):
        self.table.clear()
        names = set()
        for name, bounds in self.host.saved_regions:
            names.add(name)
            item = QtWidgets.QTreeWidgetItem(self.table, [name, *(f'{a} – {b}' for a, b in bounds)])
            item.setToolTip(0, name)
            item.setData(0, QtCore.Qt.UserRole, (name, bounds))
            if name == selected:
                self.table.setCurrentItem(item)
        index = 1
        while f'ROI {index}' in names:
            index += 1
        self.name.setText(f'ROI {index}')
        self.name.selectAll()
        self.update_actions()

    def current(self):
        if self.dataset is not self.host.dataset or self.host.busy:
            self.reject()
            return False
        return True

    def commit(self, regions):
        previous = self.host.roi_state()
        self.host.saved_regions = regions
        self.host.edit_history.record_roi(previous, self.host.sections.indices)

    def store(self):
        if not self.current():
            return
        name = self.name.text().strip()
        if not name or any(name == key for key, _ in self.host.saved_regions):
            self.status.setText('请填写不重复的选区名称。')
            return
        try:
            bounds = tuple(self.host.roi_bounds())
        except ValueError as error:
            self.status.setText(str(error))
            return
        self.commit((*self.host.saved_regions, (name, bounds)))
        self.rebuild(name)
        self.status.setText('已添加。关闭后可继续框选其他区域，Ctrl+S 随工程保存。')

    def drop(self):
        if not self.current() or not self.table.selectedItems():
            return
        name = self.table.currentItem().text(0)
        self.commit(tuple(row for row in self.host.saved_regions if row[0] != name))
        self.rebuild()
        self.status.setText('已从列表移除，当前画面保持原范围。可在主窗口撤销。')

    def apply(self):
        if not self.current() or not self.table.selectedItems():
            return
        name, bounds = self.table.currentItem().data(0, QtCore.Qt.UserRole)
        host = self.host
        before = host.roi_state()
        position = tuple(host.sections.indices)
        state = replace(before, bounds=bounds, clipped=True, analysis_scope=True, full_image_final=False)
        if state != before:
            host.restore_roi(state)
            host.edit_history.record_roi(before, position)
        self.accept()
        host.return_to_workspace()
        host.statusBar().showMessage(f'已应用 {name}，分析范围为当前 ROI。', 6000)
