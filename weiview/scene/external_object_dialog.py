"""Compact External import/position drafts; no image or native viewport access."""
from copy import deepcopy
import math
from PyQt5 import QtCore,QtWidgets
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.app.widgets import ParameterNumber
from weiview.scene.external_objects import normalize_placement, resolve_unit_scale, source_unit_hint


class _Number(ParameterNumber):
    """Short passive display with an exact untouched value and full editing."""
    def __init__(self,value):
        super().__init__(value);self._exact=None;self._baseline=None;self.setValue(value)
        self.textEdited.connect(self._edited)

    def _edited(self,*_):self._exact=None;self._baseline=None

    def setText(self,text):
        self._edited();super().setText(text)

    def value(self):
        if self._exact is not None and self.text()==self._baseline:return self._exact
        return super().value()

    def setValue(self,value):
        value=float(value)
        if not math.isfinite(value):self.setText(str(value));return
        self._exact=value;self._baseline=format(value,'.5g')
        QtWidgets.QLineEdit.setText(self,self._baseline);self.setToolTip(repr(value));self.setCursorPosition(0)

    def focusInEvent(self,event):
        try:value=self.value()
        except ValueError:pass
        else:
            if math.isfinite(value):
                self._exact=value;self._baseline=repr(value);QtWidgets.QLineEdit.setText(self,self._baseline)
        super().focusInEvent(event)

    def focusOutEvent(self,event):
        try:value=self.value()
        except ValueError:pass
        else:
            if math.isfinite(value):self.setValue(value)
        super().focusOutEvent(event)


class ExternalObjectDialog(ImageProcessWindow):
    applied=QtCore.pyqtSignal(dict)
    loadRequested=QtCore.pyqtSignal()
    appearanceResetRequested=QtCore.pyqtSignal()
    toolsChanged=QtCore.pyqtSignal(bool,bool)
    undoRequested=QtCore.pyqtSignal()
    fitRequested=QtCore.pyqtSignal()

    def __init__(self,scene,target_unit,*,metadata=None,name='',editing=False,parent=None):
        super().__init__(parent);self.scene=scene;self.target_unit=target_unit;self.editing=editing;self._busy=False
        self._shell('外部对象设置' if editing else '导入外部对象',(570,650))
        self.path_label=_label('来源：'+str(scene.get('source','')));self.content.addWidget(self.path_label)
        faces=sum(len(obj['offsets'])-1 for obj in scene['objects'])
        self.summary_label=_label(f'{len(scene["objects"])} 个来源部件 · {faces} 个多边形 · 静态显示于全部时间帧');self.content.addWidget(self.summary_label)
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapLongRows);self.content.addLayout(form)
        self.name_edit=QtWidgets.QLineEdit(name or '外部对象');self.name_edit.setMinimumWidth(0);form.addRow('名称',self.name_edit)
        self.coordinate_unit=QtWidgets.QComboBox();self.coordinate_unit.setEditable(True)
        self.coordinate_unit.addItems(list(dict.fromkeys(['m','cm','mm','µm','um','nm','px',target_unit])))
        self.coordinate_unit.setMinimumContentsLength(4);self.coordinate_unit.setSizeAdjustPolicy(self.coordinate_unit.AdjustToMinimumContentsLengthWithIcon)
        form.addRow('来源坐标单位',self.coordinate_unit)
        form.addRow('当前图像单位',_label(target_unit))
        self.manual_scale=QtWidgets.QCheckBox('手动指定坐标比例');form.addRow(self.manual_scale)
        self.unit_scale=_Number(1.);self.unit_scale.setMinimumWidth(0);form.addRow('1 个来源坐标对应',self.unit_scale)
        self.unit_note=_label('');self.content.addWidget(self.unit_note)
        grid=QtWidgets.QGridLayout();self.content.addLayout(grid)
        for index,axis in enumerate(('X','Y','Z'),1):grid.addWidget(_label(axis),0,index);grid.setColumnStretch(index,1)
        for row,key,title,initial in ((1,'translation','平移',[0.,0.,0.]),(2,'rotation','旋转 °',[0.,0.,0.]),(3,'scale','缩放',[1.,1.,1.])):
            fields=[];label=_label(title);label.setWordWrap(False);label.setSizePolicy(QtWidgets.QSizePolicy.Minimum,QtWidgets.QSizePolicy.Preferred);grid.addWidget(label,row,0)
            for axis,value in enumerate(initial,1):
                field=_Number(value);field.setMinimumWidth(0);field.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Fixed)
                grid.addWidget(field,row,axis);fields.append(field)
            setattr(self,key,tuple(fields))
        self.fix_ratio=QtWidgets.QCheckBox('缩放保持比例');self.content.addWidget(self.fix_ratio)
        self.content.addWidget(_label('平移使用当前图像单位；旋转、缩放围绕原始对象中心。单位选择只影响外部模型。'))
        self.box_handle=QtWidgets.QCheckBox('Box Handle · 框手柄');self.box_handle.setVisible(editing);self.content.addWidget(self.box_handle)
        self.trackball=QtWidgets.QCheckBox('Trackball · 旋转球');self.trackball.setVisible(editing);self.content.addWidget(self.trackball)
        self.manipulation_hint=_label('白框角点等比例、面手柄沿单轴缩放；中心点平移。Ctrl 从对角缩放；Shift 拖旋转球固定旋转轴。\n松手保留一次变换，Esc取消本次拖动。保持比例只约束上方数值输入。')
        self.manipulation_hint.setVisible(editing);self.content.addWidget(self.manipulation_hint)
        self.fit_button=QtWidgets.QPushButton('适应外部对象');self.fit_button.setVisible(editing)
        self.fit_button.clicked.connect(self.fitRequested);self.content.addWidget(self.fit_button)
        self.undo_transform=QtWidgets.QPushButton('撤销上次外部对象变换');self.undo_transform.setVisible(editing)
        self.undo_transform.clicked.connect(self.undoRequested);self.content.addWidget(self.undo_transform)
        for option in (self.box_handle,self.trackball):option.toggled.connect(lambda:self.toolsChanged.emit(self.box_handle.isChecked(),self.trackball.isChecked()))
        self.load_button=QtWidgets.QPushButton('载入其它外部文件…',self);self.load_button.setVisible(editing)
        self.load_button.clicked.connect(lambda:self.loadRequested.emit());self.content.addWidget(self.load_button)
        self.appearance_button=QtWidgets.QPushButton('恢复来源外观',self);self.appearance_button.setVisible(editing)
        self.appearance_button.clicked.connect(lambda:self.appearanceResetRequested.emit());self.content.addWidget(self.appearance_button)
        self.error=_label('');self.content.addWidget(self.error);self.content.addStretch()
        self.reset_button=QtWidgets.QPushButton('重置位置与尺寸');self.reset_button.clicked.connect(self._reset)
        self.cancel_button=QtWidgets.QPushButton('关闭' if editing else '取消');self.cancel_button.clicked.connect(self.reject)
        self.apply_button=QtWidgets.QPushButton('应用' if editing else '导入');self.apply_button.setProperty('role','primary');self.apply_button.clicked.connect(self._apply)
        self.footer.addWidget(self.reset_button);self.footer.addStretch();self.footer.addWidget(self.cancel_button);self.footer.addWidget(self.apply_button)
        self.set_state(metadata or dict(coordinate_unit=source_unit_hint(scene['source_text']) or 'm',placement={}))
        self.name_edit.textChanged.connect(self._validate);self.coordinate_unit.currentTextChanged.connect(self._validate)
        self.manual_scale.toggled.connect(self._manual_toggled);self.unit_scale.textChanged.connect(self._validate)
        self.fix_ratio.toggled.connect(self._validate)
        for field in (*self.translation,*self.rotation,*self.scale):field.textChanged.connect(self._validate)
        for axis,field in enumerate(self.scale):field.editingFinished.connect(lambda axis=axis:self._scale_committed(axis))
        self._validate();self._finish()

    def set_scene(self,scene,metadata,name=None):
        self.scene=scene;self.path_label.setText('来源：'+str(scene.get('source','')))
        faces=sum(len(obj['offsets'])-1 for obj in scene['objects'])
        self.summary_label.setText(f'{len(scene["objects"])} 个来源部件 · {faces} 个多边形 · 静态显示于全部时间帧')
        self.set_state(metadata,name)

    def set_state(self,metadata,name=None):
        value=deepcopy(metadata);placement=normalize_placement(value.get('placement',{}))
        controls=[self.coordinate_unit,self.manual_scale,self.unit_scale,self.fix_ratio,*self.translation,*self.rotation,*self.scale]
        blockers=[QtCore.QSignalBlocker(control) for control in controls]
        coordinate=value.get('coordinate_unit','m');factor=value.get('unit_scale')
        self.coordinate_unit.setCurrentText(coordinate)
        try:auto=resolve_unit_scale(coordinate,self.target_unit)
        except ValueError:auto=None
        self.manual_scale.setChecked(factor is not None and (auto is None or factor!=auto))
        self.unit_scale.setValue(factor if factor is not None else auto if auto is not None else 1.)
        for key in ('translation','rotation','scale'):
            for field,item in zip(getattr(self,key),placement[key]):field.setValue(item)
        self.fix_ratio.setChecked(placement['fix_ratio']);self._scale_baseline=placement['scale']
        self._manual_draft=None
        if name is not None:self.name_edit.setText(name)
        del blockers
        self._validate()

    def parameters(self):
        name=self.name_edit.text().strip()
        if not name:raise ValueError('请输入对象名称。')
        coordinate=self.coordinate_unit.currentText().strip()
        factor=resolve_unit_scale(coordinate,self.target_unit,self.unit_scale.value() if self.manual_scale.isChecked() else None)
        placement=normalize_placement(dict(translation=[f.value() for f in self.translation],rotation=[f.value() for f in self.rotation],
            scale=[f.value() for f in self.scale],fix_ratio=self.fix_ratio.isChecked()))
        return dict(name=name,coordinate_unit=coordinate,unit_scale=factor,placement=placement)

    def _scale_committed(self,axis):
        try:
            current=normalize_placement(dict(scale=[field.value() for field in self.scale]))['scale']
            if self.fix_ratio.isChecked() and current[axis]!=self._scale_baseline[axis]:
                ratio=current[axis]/self._scale_baseline[axis]
                current=normalize_placement(dict(scale=[value*ratio for value in self._scale_baseline]))['scale']
                for field,value in zip(self.scale,current):field.setValue(value)
            self._scale_baseline=current
        except (ValueError,OverflowError):pass
        self._validate()

    def _reset(self):
        for key,values in (('translation',[0.,0.,0.]),('rotation',[0.,0.,0.]),('scale',[1.,1.,1.])):
            for field,value in zip(getattr(self,key),values):field.setValue(value)
        self._scale_baseline=[1.,1.,1.];self._validate()

    def _manual_toggled(self,checked):
        if checked and self._manual_draft is not None:
            text,value=self._manual_draft;blocker=QtCore.QSignalBlocker(self.unit_scale)
            if value is None:self.unit_scale.setText(text)
            else:self.unit_scale.setValue(value)
            del blocker
        elif not checked:
            try:value=self.unit_scale.value()
            except ValueError:value=None
            self._manual_draft=(self.unit_scale.text(),value)
        self._validate()

    def _validate(self,*_):
        self.unit_scale.setEnabled(self.manual_scale.isChecked() and not self._busy)
        try:p=self.parameters()
        except (ValueError,OverflowError) as exc:self.error.setText(str(exc));self.apply_button.setEnabled(False)
        else:
            self.error.clear();self.apply_button.setEnabled(not self._busy)
            if not self.manual_scale.isChecked():
                blocker=QtCore.QSignalBlocker(self.unit_scale);self.unit_scale.setValue(p['unit_scale']);del blocker
                self.unit_note.setText(f'1 {p["coordinate_unit"]} = {p["unit_scale"]:.6g} {self.target_unit}。请确认与来源文件的实际尺度一致。')
            else:self.unit_note.setText(f'手动映射：来源坐标数值 × {p["unit_scale"]:.6g} → {self.target_unit}，不使用单位自动换算。')

    def set_busy(self,value):
        self._busy=bool(value);self.scroll.widget().setEnabled(not self._busy);self.reset_button.setEnabled(not self._busy)
        self.load_button.setEnabled(not self._busy);self._validate()

    def _apply(self):
        self._validate()
        if not self.apply_button.isEnabled():return
        if self.editing:self.applied.emit(self.parameters())
        else:self.accept()
