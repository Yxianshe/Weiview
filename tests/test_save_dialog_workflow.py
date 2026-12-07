from PyQt5 import QtCore, QtTest, QtWidgets

from test_multiple_flim_ui import app
from weiview.app.save_paths import choose_export_path


FORMATS = (
    ('OME TIFF (*.ome.tif *.ome.tiff)', '.ome.tif', ('.tif', '.tiff')),
    ('NPZ (*.npz)', '.npz', ('.npz',)),
)


def drive_picker(parent, path, action):
    errors = []

    def drive():
        picker = parent.findChild(QtWidgets.QFileDialog)
        try:
            action(picker)
        except Exception as error:
            errors.append(error)
            picker.reject()

    QtCore.QTimer.singleShot(0, drive)
    selected = choose_export_path(parent, '导出测试', path, FORMATS)
    assert not errors, errors
    return selected


def test_save_format_switch_replaces_the_complete_known_suffix(app, tmp_path):
    parent = QtWidgets.QWidget()

    def act(picker):
        name = picker.findChild(QtWidgets.QLineEdit, 'fileNameEdit')
        types = picker.findChild(QtWidgets.QComboBox, 'fileTypeCombo')
        picker.selectFile('结果.v2.OME.TIFF')
        QtTest.QTest.keyClick(types, QtCore.Qt.Key_End)
        assert name.text() == '结果.v2.npz'
        QtTest.QTest.keyClick(types, QtCore.Qt.Key_Home)
        assert name.text() == '结果.v2.ome.tif'
        picker.accept()

    assert drive_picker(parent, tmp_path / 'volume.ome.tif', act) == tmp_path / '结果.v2.ome.tif'


def test_invalid_extension_keeps_the_save_dialog_open_for_correction(app, tmp_path, monkeypatch):
    parent = QtWidgets.QWidget()
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *args: warnings.append(args))

    def act(picker):
        picker.selectFile('对象.txt')
        picker.accept()
        assert picker.isVisible() and '对象.txt' in picker.selectedFiles()[0]
        assert len(warnings) == 1
        picker.selectFile('对象.ome.tiff')
        picker.accept()

    assert drive_picker(parent, tmp_path / 'volume.ome.tif', act) == tmp_path / '对象.ome.tiff'


def test_declining_overwrite_checks_the_completed_filename_and_keeps_the_draft(app, tmp_path):
    parent = QtWidgets.QWidget()
    existing = tmp_path / '已有内容.npz'
    existing.write_bytes(b'previous content')
    observed = []

    def act(picker):
        assert picker.labelText(QtWidgets.QFileDialog.FileName) == '文件名'
        assert picker.labelText(QtWidgets.QFileDialog.Reject) == '取消'
        types = picker.findChild(QtWidgets.QComboBox, 'fileTypeCombo')
        QtTest.QTest.keyClick(types, QtCore.Qt.Key_End)
        picker.selectFile('已有内容')

        def refuse():
            prompt = next((box for box in picker.findChildren(QtWidgets.QMessageBox) if box.isVisible()), None)
            if prompt is not None:
                yes, no = (prompt.button(button) for button in (QtWidgets.QMessageBox.Yes, QtWidgets.QMessageBox.No))
                observed.append((prompt.text(), yes.text(), no.text()))
                no.click()

        QtCore.QTimer.singleShot(0, refuse)
        picker.accept()
        assert picker.isVisible() and picker.selectedFiles()[0].endswith('已有内容.npz')
        picker.selectFile('新文件')
        picker.accept()

    assert drive_picker(parent, tmp_path / 'volume.ome.tif', act) == tmp_path / '新文件.npz'
    assert len(observed) == 1
    prompt, yes, no = observed[0]
    assert '已有内容.npz' in prompt and '存在' in prompt and '是' in yes and '否' in no
    assert existing.read_bytes() == b'previous content'
