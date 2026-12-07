"""Metadata-only morphology export summary, using shared flat dialog controls."""
from PyQt5 import QtCore,QtWidgets
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label


class SWCExportDialog(ImageProcessWindow):
    def __init__(self,summary,parent=None):
        super().__init__(parent);self._shell('导出神经形态 SWC',(580,550))
        self.content.addWidget(_label(f"{summary['nodes']} 个节点 · {summary['edges']} 条边 · {summary['components']} 个独立组件"))
        self.content.addWidget(_label(f"当前坐标单位：{summary['source_unit']}；输出：µm。XYZ和半径是物理量，不再乘体素间距。"))
        self.content.addWidget(_label('每个组件单独保存为SWC，父节点先于子节点，输出ID从1连续编号。manifest.json保存输出ID到原节点ID的精确映射及来源通道／时间。'))
        self.content.addWidget(_label('根节点优先使用仍存在的原SWC根，其次已有图起点，最后使用组件内原数组首节点；不推断解剖学方向。保留原SWC类型，新节点类型为0。'))
        for warning in summary['warnings']:self.content.addWidget(_label(warning))
        self.include_native=QtWidgets.QCheckBox('同时保存完整维观形态（NPZ、元信息和统计）');self.include_native.setChecked(True);self.content.addWidget(self.include_native)
        self.content.addWidget(_label('关闭原生副本后，SWC不包含胞体掩膜、种子／棘突头、边注释及全部科学统计。原场景保持不变。'))
        self.content.addStretch()
        self.cancel_button=QtWidgets.QPushButton('取消');self.cancel_button.clicked.connect(self.reject)
        self.export_button=QtWidgets.QPushButton('选择位置并导出');self.export_button.setProperty('primary',True);self.export_button.clicked.connect(self.accept)
        self.footer.addStretch();self.footer.addWidget(self.cancel_button);self.footer.addWidget(self.export_button);self._finish()

    def parameters(self):return dict(include_native=self.include_native.isChecked())
