"""Metadata-only full cell recipe fields shared by ordered workflow editing."""
from copy import deepcopy
from PyQt5 import QtCore,QtWidgets
from weiview.cells.cell_recipe import validate_cell_recipe
from weiview.preprocessing.image_processing_ui import _label
from weiview.app.widgets import ParameterNumber, NoWheelEdits


class CellRecipeEditor(QtWidgets.QWidget):
    changed=QtCore.pyqtSignal()

    def __init__(self,recipe,parent=None):
        super().__init__(parent);self._loading=True;self._wheel=NoWheelEdits(self);recipe=deepcopy(recipe)
        self._nucleus_present=recipe.get('nuclei') is not None;self.vesicle_fields=[]
        self.setMinimumWidth(0);self.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred)
        root=QtWidgets.QVBoxLayout(self);root.setContentsMargins(0,0,0,0);root.setSpacing(8)
        form=self._form();root.addLayout(form)
        self.unit=self._watch(QtWidgets.QLineEdit(recipe['unit']))
        self.mode=self._combo([('仅胞体','body'),('胞体 + 核','body_nuclei'),('胞体 + 囊泡','body_vesicles'),('胞体 + 核 + 囊泡','all')],recipe['mode'])
        self._row(form,'参数长度单位',self.unit);self._row(form,'组合类型',self.mode)
        root.addWidget(_label('全部时间帧 · 强度阈值使用原始数值，长度使用以上单位；仅核对单位，不自动换算参数。通道名称优先，留空时按从1开始的序号。'))
        body=QtWidgets.QGroupBox('01 · 胞体');root.addWidget(body);form=self._form(body)
        self.body_fields=self._channels(form,recipe['body']['channel']);self._source(form,self.body_fields,recipe['body'].get('import_object'),nuclear=True)
        self.body_fields['mode']=self._combo([('胞质强度','cytoplasm'),('膜边界','membrane')],recipe['body']['mode'])
        self._row(form,'输入类型',self.body_fields['mode'])
        self._numbers(form,self.body_fields,recipe['body'],[('threshold','强度阈值 >'),('sigma','平滑尺度'),('background_sigma','背景尺度'),('seed_distance','无核种子间距'),('min_voxels','最小体素数')])
        self.nuclei_group=QtWidgets.QGroupBox('02 · 细胞核');root.addWidget(self.nuclei_group);form=self._form(self.nuclei_group)
        nucleus=recipe.get('nuclei') or dict(channel=dict(index=0,name=None),threshold=0.,sigma=0.,background_sigma=0.,split_distance=0.,min_voxels=20,import_object=None)
        self.nuclei_fields=self._channels(form,nucleus['channel']);self._source(form,self.nuclei_fields,nucleus.get('import_object'),nuclear=True)
        self._numbers(form,self.nuclei_fields,nucleus,[('threshold','检测阈值 >'),('sigma','平滑尺度'),('background_sigma','背景尺度'),('split_distance','拆分间距（0关闭）'),('min_voxels','最小体素数')])
        self.vesicle_group=QtWidgets.QGroupBox('03 · 囊泡类型');root.addWidget(self.vesicle_group);self._vesicle_layout=QtWidgets.QVBoxLayout(self.vesicle_group)
        self.add_vesicle_button=self._watch(QtWidgets.QPushButton('添加囊泡类型'));self.add_vesicle_button.clicked.connect(lambda checked=False:self.add_vesicle());self._vesicle_layout.addWidget(self.add_vesicle_button)
        for values in recipe.get('vesicles',[]):self.add_vesicle(values)
        roi=QtWidgets.QGroupBox('保存的XYZ范围');root.addWidget(roi);form=self._form(roi)
        self.roi_record=self._watch(QtWidgets.QCheckBox('保存范围'));self.roi_record.setChecked(recipe.get('roi') is not None);form.addRow(self.roi_record)
        self.roi_fields=[];bounds=recipe['roi']['bounds'] if recipe.get('roi') else [(0,0)]*3
        for axis,pair in zip('XYZ',bounds):
            widget=QtWidgets.QWidget();row=QtWidgets.QHBoxLayout(widget);row.setContentsMargins(0,0,0,0)
            lo=self._number(pair[0],True);hi=self._number(pair[1],True);row.addWidget(lo);row.addWidget(QtWidgets.QLabel('至'));row.addWidget(hi)
            self.roi_fields.append((lo,hi));self._row(form,axis,widget)
        root.addWidget(_label('保存范围不自动应用；批步骤需另行勾选ROI。胞体／核／囊泡“前步对象名称”留空时重新检测；填写时仅按此前步骤的名称、类型、通道及当前帧借用，缺失会报错。不会借用主窗口对象。'))
        self.error=_label('');root.addWidget(self.error);self._loading=False;self._refresh(emit=False)

    @staticmethod
    def _form(parent=None):
        form=QtWidgets.QFormLayout(parent);form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows);form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow);return form

    @staticmethod
    def _row(form,title,control):
        label=_label(title);label.setSizePolicy(QtWidgets.QSizePolicy.Preferred,QtWidgets.QSizePolicy.Preferred);form.addRow(label,control)

    def _watch(self,control):
        control.installEventFilter(self);control.installEventFilter(self._wheel);control.setMinimumWidth(0)
        if isinstance(control,QtWidgets.QLineEdit):control.textChanged.connect(self._refresh)
        elif isinstance(control,QtWidgets.QComboBox):control.currentIndexChanged.connect(self._refresh)
        elif isinstance(control,QtWidgets.QCheckBox):control.toggled.connect(self._refresh)
        elif isinstance(control,QtWidgets.QPushButton):control.setDefault(False);control.setAutoDefault(False)
        return control

    def _number(self,value,integer=False):return self._watch(ParameterNumber(value,integer=integer))

    def _combo(self,items,value):
        control=QtWidgets.QComboBox();control.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon);control.setMinimumContentsLength(6)
        for title,data in items:control.addItem(title,data)
        control.setCurrentIndex(control.findData(value));return self._watch(control)

    def _channels(self,form,source):
        fields=dict(channel_name=self._watch(QtWidgets.QLineEdit(source.get('name') or '')),
            channel_index=self._number(source['index']+1 if type(source['index']) is int else source['index'],True))
        self._row(form,'原始通道名称',fields['channel_name']);self._row(form,'通道序号（从1开始）',fields['channel_index']);return fields

    def _source(self,form,fields,reference,nuclear=False):
        fields['source_name']=self._watch(QtWidgets.QLineEdit(reference['name'] if reference else ''));fields['source_name'].setPlaceholderText('留空：重新检测')
        self._row(form,'前步对象名称',fields['source_name'])
        if nuclear:
            fields['source_kind']=self._combo([('Surface','surface'),('Cells','cells')],reference['kind'] if reference else 'surface');self._row(form,'前步对象类型',fields['source_kind'])

    def _numbers(self,form,fields,values,items):
        for key,title in items:fields[key]=self._number(values[key],key=='min_voxels');self._row(form,title,fields[key])

    def add_vesicle(self,values=None):
        if values is None:
            names={f['name'].text() for f in self.vesicle_fields};index=1
            while f'囊泡 {index}' in names:index+=1
            values=dict(name=f'囊泡 {index}',channel=dict(index=0,name=None),diameter=1.,threshold=0.,background_sigma=0.,import_object=None)
        group=QtWidgets.QGroupBox('囊泡类型');form=self._form(group);fields=dict(group=group,name=self._watch(QtWidgets.QLineEdit(values['name'])))
        self._row(form,'类型名称',fields['name']);fields.update(self._channels(form,values['channel']));self._source(form,fields,values.get('import_object'))
        self._numbers(form,fields,values,[('diameter','物理直径'),('threshold','原始中心阈值 >'),('background_sigma','背景尺度')])
        remove=self._watch(QtWidgets.QPushButton('移除此类型'));remove.clicked.connect(lambda checked=False:self.remove_vesicle(self.vesicle_fields.index(fields)));form.addRow(remove)
        self.vesicle_fields.append(fields);self._vesicle_layout.insertWidget(self._vesicle_layout.count()-1,group);self._refresh()

    def remove_vesicle(self,index):
        fields=self.vesicle_fields.pop(index);self._vesicle_layout.removeWidget(fields['group']);fields['group'].hide();fields['group'].deleteLater();self._refresh()

    @staticmethod
    def _value(control,offset=0):
        try:return control.value()-offset
        except ValueError:return control.text()

    def _channel(self,fields):return dict(name=fields['channel_name'].text() or None,index=self._value(fields['channel_index'],1))

    @staticmethod
    def _reference(fields,nuclear=False):
        name=fields['source_name'].text()
        return dict(name=name,kind=fields['source_kind'].currentData() if nuclear else 'spots') if name else None

    def draft(self):
        body=dict(channel=self._channel(self.body_fields),mode=self.body_fields['mode'].currentData(),**{key:self._value(self.body_fields[key]) for key in ('threshold','sigma','background_sigma','seed_distance','min_voxels')})
        reference=self._reference(self.body_fields,True)
        if reference is not None:body['import_object']=reference
        nucleus=None
        if self._nucleus_present:
            nucleus=dict(channel=self._channel(self.nuclei_fields),import_object=self._reference(self.nuclei_fields,True),**{key:self._value(self.nuclei_fields[key]) for key in ('threshold','sigma','background_sigma','split_distance','min_voxels')})
        vesicles=[dict(name=f['name'].text(),channel=self._channel(f),import_object=self._reference(f),**{key:self._value(f[key]) for key in ('diameter','threshold','background_sigma')}) for f in self.vesicle_fields]
        roi=dict(bounds=[[self._value(lo),self._value(hi)] for lo,hi in self.roi_fields],apply=False) if self.roi_record.isChecked() else None
        return dict(version=1,unit=self.unit.text(),mode=self.mode.currentData(),body=body,nuclei=nucleus,vesicles=vesicles,roi=roi)

    def parameters(self):return validate_cell_recipe(self.draft())

    def _refresh(self,*_,emit=True):
        if self._loading:return
        nuclear=self.mode.currentData() in ('body_nuclei','all')
        if nuclear:self._nucleus_present=True
        self.nuclei_group.setEnabled(nuclear);self.vesicle_group.setEnabled(self.mode.currentData() in ('body_vesicles','all'))
        for pair in self.roi_fields:
            for field in pair:field.setEnabled(self.roi_record.isChecked())
        try:self.parameters()
        except (ValueError,TypeError,OverflowError) as exc:self.error.setText(str(exc))
        else:self.error.clear()
        if emit:self.changed.emit()

    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):event.accept();return True
        return super().eventFilter(obj,event)
