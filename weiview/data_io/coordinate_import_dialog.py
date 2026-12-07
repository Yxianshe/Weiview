"""Metadata-only mapping of a bounded preview; host owns all CSV and scene IO."""
from copy import deepcopy
from html import escape
from pathlib import Path
from PyQt5 import QtCore,QtWidgets
from weiview.data_io.coordinate_import import normalize_parameters
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.app.widgets import ParameterNumber


class CoordinateImportDialog(ImageProcessWindow):
    def __init__(self,preview,target_metadata,channel=0,frame=0,parent=None):
        super().__init__(parent)
        self._preview=deepcopy(preview);self._target=deepcopy(target_metadata);self._frame=frame
        self._shell('导入斑点 / 轨迹坐标表',(640,740))
        self.content.addWidget(_label('来源：'+preview['path']))
        shape=target_metadata['shape'];unit=target_metadata['unit']
        self.content.addWidget(_label(f'目标：{target_metadata.get("name","")}\nTCZYX：{shape}；XYZ间距：{target_metadata["spacing"]} {unit}\n'
            f'未映射时间列时使用当前T={frame+1}。不进行图像配准、不重新测量原始强度。'))
        delimiter={',':'逗号',';':'分号','\t':'制表符'}[preview['delimiter']]
        self.content.addWidget(_label(f'分隔符：{delimiter}；最多预览12条记录，完整文件在导入时校验。'))
        self.preview_table=QtWidgets.QTableWidget(len(preview['rows']),len(preview['headers']))
        self.preview_table.setHorizontalHeaderLabels(preview['headers'])
        self.preview_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.preview_table.setFixedHeight(160);self.preview_table.setMinimumWidth(0)
        self.preview_table.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Fixed)
        self.preview_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Fixed)
        self.preview_table.horizontalHeader().setDefaultSectionSize(110)
        for i,row in enumerate(preview['rows']):
            for j,value in enumerate(row):
                item=QtWidgets.QTableWidgetItem(value);item.setToolTip('<pre>'+escape(value)+'</pre>')
                self.preview_table.setItem(i,j,item)
        self.content.addWidget(self.preview_table)
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows);self.content.addLayout(form)
        self.name=QtWidgets.QLineEdit(Path(preview['path']).stem or '导入坐标');form.addRow('对象名称',self.name)
        self.kind=self._combo([('斑点：按时间帧分组','spots'),('轨迹：相同轨迹ID依时间连接','tracks')]);form.addRow('导入类型',self.kind)
        self.columns={}
        for key,title in [('x','X坐标'),('y','Y坐标'),('z','Z坐标'),('id','观察ID（可选）'),('frame','时间帧'),('track_id','轨迹ID（轨迹必需）'),('radius','半径（可选）'),('label','文字标签（可选）')]:
            combo=self._combo([('不使用',None)]+[(h,h) for h in preview['headers']]);self.columns[key]=combo
            matches=[h for h in preview['headers'] if h.casefold()==key]
            if len(matches)==1:combo.setCurrentIndex(combo.findData(matches[0]))
            form.addRow(title+'列',combo)
        self.coordinate_units=self._combo([('物理XYZ（长度单位）','physical'),('XYZ体素中心索引','voxel')]);form.addRow('坐标含义',self.coordinate_units)
        self.source_unit=QtWidgets.QComboBox();self.source_unit.setEditable(True);self.source_unit.addItems(list(dict.fromkeys([unit,'µm','nm','mm','cm','m'])))
        self.source_unit.setCurrentText(unit);form.addRow('来源长度单位',self.source_unit)
        self.coordinate_base=self._combo([('从0开始',0),('从1开始',1)]);form.addRow('体素起始编号',self.coordinate_base)
        self.frame_base=self._combo([('从0开始',0),('从1开始',1)]);form.addRow('CSV时间起始编号',self.frame_base)
        names=target_metadata.get('channel_names',[])
        self.channel=self._combo([(f'{i+1} · {names[i] if i<len(names) else "通道"}',i) for i in range(shape[1])]);self.channel.setCurrentIndex(channel)
        form.addRow('目标通道（仅绑定）',self.channel)
        self.radius=ParameterNumber(1.);self.radius_label=QtWidgets.QLabel();self.radius_label.setWordWrap(True)
        form.addRow(self.radius_label,self.radius)
        self.content.addWidget(_label('半径表示物理球半径，只有斑点使用。物理坐标模式下半径列和默认半径使用来源长度单位；体素坐标模式下半径仍使用目标图像长度单位，不能按XYZ不同间距理解为各向异性半径。'))
        self.content.addWidget(_label('轨迹必须有时间帧和轨迹ID。同一轨迹按时间连接相邻观察，可跨缺失帧；不推断分支／谱系。同轨同帧重复观察会拒绝。观察ID须为正十进制整数，不能写成小数或科学计数法。'))
        self.content.addWidget(_label('只有确认来源与目标使用相同坐标原点、XYZ方向及时间对应关系后才能导入。数值落在图像范围内不能证明已经对齐。'))
        self.alignment_check=QtWidgets.QCheckBox('确认坐标与时间对齐')
        self.alignment_check.setMinimumWidth(0)
        self.content.addWidget(self.alignment_check)
        self.error=_label('');self.content.addWidget(self.error);self.content.addStretch()
        self.import_button=QtWidgets.QPushButton('导入');self.import_button.setProperty('role','primary')
        self.cancel_button=QtWidgets.QPushButton('取消');self.cancel_button.clicked.connect(self.reject)
        self.import_button.clicked.connect(self._import)
        self.footer.addStretch();self.footer.addWidget(self.import_button);self.footer.addWidget(self.cancel_button)
        for combo in [self.kind,self.coordinate_units,self.coordinate_base,self.frame_base,self.channel,*self.columns.values()]:combo.currentIndexChanged.connect(self._validate)
        self.source_unit.currentTextChanged.connect(self._validate)
        self.name.textChanged.connect(self._validate);self.radius.textChanged.connect(self._validate);self.alignment_check.toggled.connect(self._validate)
        self._finish();self._validate()

    @staticmethod
    def _combo(items):
        combo=QtWidgets.QComboBox();combo.setMinimumWidth(0);combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(6)
        for text,value in items:combo.addItem(text,value)
        return combo

    def parameters(self):
        return normalize_parameters(dict(kind=self.kind.currentData(),columns={key:c.currentData() for key,c in self.columns.items()},
            coordinate_units=self.coordinate_units.currentData(),source_unit=self.source_unit.currentText(),coordinate_base=self.coordinate_base.currentData(),
            frame_base=self.frame_base.currentData(),frame=self._frame,channel=self.channel.currentData(),name=self.name.text(),radius=self.radius.text(),
            alignment_confirmed=self.alignment_check.isChecked(),delimiter=self._preview['delimiter']),self._preview['headers'],self._target)

    def _validate(self,*_):
        physical=self.coordinate_units.currentData()=='physical';spots=self.kind.currentData()=='spots'
        self.coordinate_base.setEnabled(not physical);self.source_unit.setEnabled(physical)
        self.columns['track_id'].setEnabled(not spots);self.columns['radius'].setEnabled(spots);self.radius.setEnabled(spots)
        unit=self.source_unit.currentText() if physical else self._target['unit']
        self.radius_label.setText(f'无半径列时默认球半径（{unit}）')
        try:
            if not self._preview['rows']:raise ValueError('坐标表没有数据行。')
            self.parameters()
        except (ValueError,TypeError,OverflowError) as exc:self.error.setText(str(exc));self.import_button.setEnabled(False)
        else:self.error.clear();self.import_button.setEnabled(True)

    def _import(self):
        self._validate()
        if self.import_button.isEnabled():self.accept()
