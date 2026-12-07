"""Read-only image metadata; never inspect voxel values or resolve source paths."""
from PyQt5 import QtGui, QtWidgets

from weiview.app.screen_layout import fit_dialog_size


def metadata_rows(dataset) -> list[tuple[str, str]]:
    """Return display rows for a VolumeDataset, using metadata only.

    ``dataset.data`` has canonical TCZYX axes; ``dataset.spacing`` is XYZ.
    nbytes is the logical array payload, including every T and C, not file
    size or resident memory. Coverage includes whole voxels (N * spacing).
    """
    t, c, z, y, x = dataset.data.shape
    sx, sy, sz = dataset.spacing
    unit = dataset.unit
    names = dataset.channel_names
    return [
        ('数据集名称', str(dataset.name) if dataset.name else '未命名'),
        ('来源', str(dataset.source) if dataset.source else '未提供'),
        ('形状 (TCZYX)', f'T={t}, C={c}, Z={z}, Y={y}, X={x}'),
        ('维度 (XYZ / T / C)', f'X={x}, Y={y}, Z={z}; T={t}; C={c}'),
        ('数据类型', str(dataset.data.dtype)),
        ('数据大小 (nbytes)', f'{dataset.data.nbytes} bytes'),
        ('大小定义', '全部 T/C 的逻辑数组字节数；不表示源文件大小或驻留内存。'),
        ('体素间距 (XYZ)', f'X={sx:.12g}, Y={sy:.12g}, Z={sz:.12g}'),
        ('空间单位', str(unit)),
        ('完整体素覆盖 (N × spacing)',
         f'X={x * sx:.12g}, Y={y * sy:.12g}, Z={z * sz:.12g} {unit}'),
        ('覆盖定义', '每轴体素数 N × 对应轴间距；不是首末体素中心间距 (N − 1) × spacing。'),
        ('通道名称', '\n'.join(
            f'C{index + 1}: {names[index] if names and names[index] else "未命名"}'
            for index in range(c)
        )),
    ]


class ImagePropertiesDialog(QtWidgets.QDialog):
    """A metadata snapshot with explicit clipboard copy and no calibration edits."""

    def __init__(self, dataset, parent=None):
        super().__init__(parent)
        self.setWindowTitle('图像属性')
        self.resize(620, 560)
        self.setMinimumSize(300, 220)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        header = QtWidgets.QFrame()
        header.setObjectName('DialogHeader')
        header_layout = QtWidgets.QVBoxLayout(header)
        header_layout.setContentsMargins(10, 6, 10, 6)
        title = QtWidgets.QLabel('图像属性')
        title.setProperty('dialogTitle', True)
        header_layout.addWidget(title)
        layout.addWidget(header)

        self._info = QtWidgets.QPlainTextEdit()
        self._info.setObjectName('ImagePropertiesText')
        self._info.setAccessibleName('只读图像元数据')
        self._info.setReadOnly(True)
        self._info.setMinimumSize(0, 0)
        self._info.setLineWrapMode(QtWidgets.QPlainTextEdit.WidgetWidth)
        self._info.setWordWrapMode(QtGui.QTextOption.WrapAtWordBoundaryOrAnywhere)
        self._info.setPlainText('\n\n'.join(
            f'{label}\n{value}' for label, value in metadata_rows(dataset)
        ))
        layout.addWidget(self._info, 1)

        footer = QtWidgets.QFrame()
        footer.setObjectName('DialogActions')
        actions = QtWidgets.QHBoxLayout(footer)
        actions.setContentsMargins(10, 6, 10, 6)
        actions.setSpacing(6)
        copy = QtWidgets.QPushButton('复制信息')
        copy.setObjectName('CopyInfo')
        copy.setAccessibleName('复制图像属性信息')
        copy.setToolTip('将全部图像属性复制到剪贴板')
        close = QtWidgets.QPushButton('关闭')
        close.setObjectName('CloseProperties')
        for button in (copy, close):
            button.setAutoDefault(False)
            button.setDefault(False)
        copy.clicked.connect(self._copy_info)
        close.clicked.connect(self.reject)
        actions.addWidget(copy)
        actions.addStretch(1)
        actions.addWidget(close)
        layout.addWidget(footer)
        QtWidgets.QWidget.setTabOrder(self._info, copy)
        QtWidgets.QWidget.setTabOrder(copy, close)
        fit_dialog_size(self)

    def _copy_info(self):
        QtWidgets.QApplication.clipboard().setText(self._info.toPlainText())

