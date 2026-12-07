"""Bounded morphology preview/configuration; metadata only, no image/file IO."""
from copy import deepcopy
from html import escape
from pathlib import Path
from PyQt5 import QtCore,QtWidgets
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.app.widgets import ParameterNumber
from weiview.data_io.swc_import import normalize_parameters


class SWCImportDialog(ImageProcessWindow):
    def __init__(self,preview,target_metadata,channel=0,frame=0,parent=None):
        super().__init__(parent)
        self._preview=deepcopy(preview);self._target=deepcopy(target_metadata)
        self._shell('导入神经形态 SWC',(660,740))
        self.content.addWidget(_label('来源：'+preview['path']))
        shape=target_metadata['shape'];unit=target_metadata['unit']
        self.content.addWidget(_label(f'目标：{target_metadata.get("name","")}\nTCZYX：{shape}；XYZ间距：{target_metadata["spacing"]} {unit}'))
        self.content.addWidget(_label('最多预览12个节点；完整连接在导入时校验。SWC标准使用微米XYZ及半径，父ID=-1表示根。保留原始ID和类型，不自动修复、重排或拟合。'))
        self.preview_table=QtWidgets.QTableWidget(len(preview['rows']),7)
        self.preview_table.setHorizontalHeaderLabels(['节点ID','SWC类型','X','Y','Z','半径','父ID'])
        self.preview_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.preview_table.setFixedHeight(155);self.preview_table.setMinimumWidth(0)
        self.preview_table.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Fixed)
        self.preview_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Fixed)
        self.preview_table.horizontalHeader().setDefaultSectionSize(105)
        for i,row in enumerate(preview['rows']):
            for j,value in enumerate(row[:7]):
                item=QtWidgets.QTableWidgetItem(value);item.setToolTip('<pre>'+escape(value)+'</pre>');self.preview_table.setItem(i,j,item)
        self.content.addWidget(self.preview_table)
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows);self.content.addLayout(form)
        self.name=QtWidgets.QLineEdit(Path(preview['path']).stem or 'SWC');form.addRow(_label('对象名称'),self.name)
        self.source_unit=QtWidgets.QComboBox();self.source_unit.setEditable(True);self.source_unit.addItems(list(dict.fromkeys(['µm','nm','mm','cm','m',unit])))
        self.source_unit.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon);self.source_unit.setMinimumContentsLength(6)
        self.source_unit.setCurrentText('µm');self.source_unit.setMinimumWidth(0);form.addRow(_label('来源XYZ及半径单位'),self.source_unit)
        self.offset_fields=[]
        for axis in 'XYZ':
            field=ParameterNumber(0.);self.offset_fields.append(field);form.addRow(_label(f'{axis}平移（目标单位 {unit}）'),field);field.textChanged.connect(self._validate)
        self.channel=QtWidgets.QComboBox();names=target_metadata.get('channel_names',[])
        self.channel.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon);self.channel.setMinimumContentsLength(6)
        for i in range(shape[1]):
            title=f'{i+1} · {names[i] if i<len(names) else "通道"}';self.channel.addItem(title,i)
            self.channel.setItemData(i,'<pre>'+escape(title)+'</pre>',QtCore.Qt.ToolTipRole)
        self.channel.setMinimumWidth(0);self.channel.setCurrentIndex(channel);form.addRow(_label('目标通道（仅绑定）'),self.channel)
        self.frame_spin=QtWidgets.QSpinBox();self.frame_spin.setRange(1,shape[0]);self.frame_spin.setValue(frame+1);form.addRow(_label('目标时间T（从1开始）'),self.frame_spin)
        self.allow_outside=QtWidgets.QCheckBox('允许图像外节点');self.content.addWidget(self.allow_outside)
        self.content.addWidget(_label('坐标先换算到目标长度单位，再加XYZ平移。默认检查节点中心位于图像体素盒范围；半径可超出边界，不自动裁剪。不会从显示画面推断配准。'))
        self.content.addWidget(_label('SWC类型作为来源注释保留，轴突／树突不映射成棘突类型。胞体节点保留为图节点及半径，不生成胞体分割。导入只计算图几何统计，不测量图像强度；后续图编辑可按现有工具重新采样当前图像。'))
        self.content.addWidget(_label('导入前请核对坐标原点、方向、XYZ平移及目标时间；下方确认后才可导入。'))
        self.alignment_check=QtWidgets.QCheckBox('确认坐标与时间已对齐')
        self.alignment_check.setMinimumWidth(0);self.content.addWidget(self.alignment_check)
        self.error=_label('');self.content.addWidget(self.error);self.content.addStretch()
        self.import_button=QtWidgets.QPushButton('导入');self.import_button.setProperty('role','primary');self.import_button.clicked.connect(self._import)
        self.cancel_button=QtWidgets.QPushButton('取消');self.cancel_button.clicked.connect(self.reject)
        self.footer.addStretch();self.footer.addWidget(self.import_button);self.footer.addWidget(self.cancel_button)
        # Form labels need a preferred column width; free-standing notes may
        # ignore horizontal size hints, but a zero-width form column cannot.
        for row in range(form.rowCount()):
            form.itemAt(row,QtWidgets.QFormLayout.LabelRole).widget().setSizePolicy(QtWidgets.QSizePolicy.Preferred,QtWidgets.QSizePolicy.Preferred)
        self.name.textChanged.connect(self._validate);self.source_unit.currentTextChanged.connect(self._validate)
        self.channel.currentIndexChanged.connect(self._validate);self.frame_spin.valueChanged.connect(self._validate)
        self.allow_outside.toggled.connect(self._validate);self.alignment_check.toggled.connect(self._validate)
        self._finish();self._validate()

    def parameters(self):
        return normalize_parameters(dict(source_unit=self.source_unit.currentText(),offset_xyz=[f.text() for f in self.offset_fields],channel=self.channel.currentData(),
            frame=self.frame_spin.value()-1,name=self.name.text(),alignment_confirmed=self.alignment_check.isChecked(),allow_outside=self.allow_outside.isChecked()),self._target)

    def _validate(self,*_):
        # Signals may arrive while form controls are still being constructed.
        if not hasattr(self,'import_button'):return
        try:
            if not self._preview['rows']:raise ValueError('SWC没有节点。')
            if any(len(row)!=7 for row in self._preview['rows']):raise ValueError('预览行不是七列SWC，请检查文件。')
            self.parameters()
        except (ValueError,TypeError,OverflowError) as exc:self.error.setText(str(exc));self.import_button.setEnabled(False)
        else:self.error.clear();self.import_button.setEnabled(True)

    def _import(self):
        self._validate()
        if self.import_button.isEnabled():self.accept()
