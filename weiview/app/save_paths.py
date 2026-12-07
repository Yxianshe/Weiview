"""Save destinations for project, FLIM and animation output."""
from pathlib import Path

from PyQt5 import QtWidgets

from weiview.app.identity import apply_qt_chinese


def choose_save_path(parent, title, suggested, name_filter, suffix, allowed_suffixes):
    return choose_export_path(parent, title, suggested, ((name_filter, suffix, allowed_suffixes),))


def choose_export_path(parent, title, suggested, formats):
    """Pick a destination, using the active format to complete an omitted extension."""
    apply_qt_chinese(QtWidgets.QApplication.instance())
    dialog = _ExportDialog(parent, title, tuple(formats))
    suggested = Path(suggested)
    dialog.setDirectory(str(suggested.parent))
    dialog.selectFile(suggested.name)
    try:
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            return Path(dialog.selectedFiles()[0])
        return None
    finally:
        dialog.deleteLater()


class _ExportDialog(QtWidgets.QFileDialog):
    def __init__(self, parent, title, formats):
        super().__init__(parent, title)
        # The writer reports the actual filesystem error on Windows.
        self.setOption(self.DontUseNativeDialog)
        self.setAcceptMode(self.AcceptSave)
        self.setFileMode(self.AnyFile)
        self.setLabelText(self.LookIn, '保存到')
        self.setLabelText(self.FileName, '文件名')
        self.setLabelText(self.FileType, '文件类型')
        self.setLabelText(self.Accept, '保存')
        self.setLabelText(self.Reject, '取消')
        self._suffixes = {name_filter: suffix for name_filter, suffix, _ in formats}
        self._allowed_suffixes = tuple(dict.fromkeys(ext for _, _, extensions in formats for ext in extensions))
        compounds = {suffix[:suffix.rfind('.')] + ext for _, suffix, extensions in formats for ext in extensions}
        self._known_suffixes = sorted(compounds.union(self._allowed_suffixes), key=len, reverse=True)
        self.setNameFilters(list(self._suffixes))
        self.setDefaultSuffix(self._suffixes[self.selectedNameFilter()].lstrip('.'))

        self._name_field = self.findChild(QtWidgets.QLineEdit, 'fileNameEdit')
        format_box = self.findChild(QtWidgets.QComboBox, 'fileTypeCombo')
        self._name_before_filter = None
        if self._name_field is not None and format_box is not None:
            format_box.currentIndexChanged.connect(self._remember_file_name)
        self.filterSelected.connect(self._format_selected)

    def _remember_file_name(self):
        # Qt rewrites the last extension just before it emits filterSelected.
        self._name_before_filter = self._name_field.text()

    def _format_selected(self, name_filter):
        suffix = self._suffixes[name_filter]
        self.setDefaultSuffix(suffix.lstrip('.'))
        name = self._name_before_filter
        self._name_before_filter = None
        if name:
            previous_suffix = next((ext for ext in self._known_suffixes if name.lower().endswith(ext)), None)
            if previous_suffix:
                name = name[:-len(previous_suffix)] + suffix
            self._name_field.setText(name)

    def accept(self):
        self.setDefaultSuffix(self._suffixes[self.selectedNameFilter()].lstrip('.'))
        files = self.selectedFiles()
        if files:
            path = Path(files[0])
            if path.suffix.lower() not in self._allowed_suffixes and not path.is_dir():
                extensions = ' 或 '.join(self._allowed_suffixes)
                QtWidgets.QMessageBox.warning(self, self.windowTitle(), f'文件后缀应为 {extensions}。')
                return
        super().accept()


def save_error(path, error):
    failed_path = getattr(error, 'filename2', None) or getattr(error, 'filename', None)
    detail = f'（失败位置 {failed_path}）' if failed_path and Path(failed_path) != Path(path) else ''
    return f'无法保存到 {path}。{error}{detail}'
