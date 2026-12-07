"""Arena New Folder, using the shared scrolling dialog shell."""
from PyQt5 import QtWidgets

from weiview.library.arena_folders import create_folder, validate_folder_name
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label


class NewFolderDialog(ImageProcessWindow):
    def __init__(self, parent_path, parent=None):
        super().__init__(parent)
        self.parent_path = parent_path
        self.created_path = None
        self._shell('新建文件夹', (500, 340))
        self.content.addWidget(_label('上级目录'))
        self.parent_label = _label(str(parent_path))
        self.content.addWidget(self.parent_label)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel('文件夹名称'))
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.setPlaceholderText('例如：实验 01')
        self.name_edit.setAccessibleName('新文件夹名称')
        row.addWidget(self.name_edit, 1)
        self.content.addLayout(row)
        self.error_label = _label('')
        self.content.addWidget(self.error_label)
        self.content.addWidget(_label('点击创建后在上述位置建立文件夹，并加入 Arena 文件夹引用。'))
        self.content.addStretch()
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.create_button = QtWidgets.QPushButton('创建')
        self.create_button.setProperty('role', 'primary')
        self.footer.addStretch()
        self.footer.addWidget(self.cancel_button)
        self.footer.addWidget(self.create_button)
        self.cancel_button.clicked.connect(self.reject)
        self.create_button.clicked.connect(self._create)
        self.name_edit.textChanged.connect(self._validate)
        self._validate()
        self._finish()

    def _validate(self):
        try:
            validate_folder_name(self.name_edit.text())
        except ValueError as error:
            self.create_button.setEnabled(False)
            self.error_label.setText(str(error) if self.name_edit.text() else '')
        else:
            self.create_button.setEnabled(True)
            self.error_label.clear()

    def _create(self):
        try:
            path = create_folder(self.parent_path, self.name_edit.text())
        except (ValueError, OSError) as error:
            self.error_label.setText('无法创建文件夹：'+str(error))
            return
        self.created_path = path
        self.accept()
