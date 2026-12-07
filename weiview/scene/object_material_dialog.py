"""Metadata-only material drafts; explicit Apply, shared flat/scrolling shell."""
from PyQt5 import QtCore,QtWidgets
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.app.widgets import ParameterNumber
from weiview.scene.object_materials import validate_style, material_preset, MATERIAL_PRESETS


class ObjectMaterialDialog(ImageProcessWindow):
    def __init__(self,style,kind,*,name='',parent=None):
        super().__init__(parent);style=validate_style(style);self.kind=kind;self._loading=True
        self._shell('对象材质与光照',(560,660));self.content.addWidget(_label('对象：'+name))
        self.content.addWidget(_label('仅改变分析对象显示，不改变图像、几何或统计。预设为维观独立参数，不代表厂商材质的数值等价。'))
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapLongRows);self.content.addLayout(form)
        self.preset=QtWidgets.QComboBox();self.preset.addItem('自定义／当前',None)
        for key,title in MATERIAL_PRESETS:self.preset.addItem(title,key)
        self.preset.setSizeAdjustPolicy(self.preset.AdjustToMinimumContentsLengthWithIcon);self.preset.setMinimumContentsLength(8);form.addRow('材质预设',self.preset)
        self.numbers={};self.numbers['opacity']=ParameterNumber(style['opacity']);form.addRow('不透明度（0–1）',self.numbers['opacity'])
        self.lighting=QtWidgets.QCheckBox('启用对象光照');self.content.addWidget(self.lighting)
        self.light_group=QtWidgets.QGroupBox('明暗与高光');self.content.addWidget(self.light_group);light=QtWidgets.QFormLayout(self.light_group);light.setRowWrapPolicy(light.WrapLongRows)
        for key,title in [('ambient','环境光'),('diffuse','漫反射'),('specular','高光强度'),('specular_power','高光集中度（0–128）')]:
            self.numbers[key]=ParameterNumber(style['material'][key]);light.addRow(title,self.numbers[key])
        self.interpolation=QtWidgets.QComboBox()
        for title,key in [('平面 · Flat','flat'),('平滑 · Gouraud','gouraud'),('逐像素 · Phong','phong')]:self.interpolation.addItem(title,key)
        light.addRow('着色插值',self.interpolation)
        self.representation=QtWidgets.QComboBox()
        for title,key in [('实体','surface'),('线框','wireframe'),('顶点','points')]:self.representation.addItem(title,key)
        form2=QtWidgets.QFormLayout();form2.addRow('几何显示',self.representation);self.content.addLayout(form2)
        self.content.addWidget(_label('环境光、漫反射和高光独立设置，不自动归一化。透明预设中的百分数表示不透明度。关闭光照会保留当前参数。'))
        self.content.addWidget(_label('材质随工程保存；应用后可在动画窗口记录或替换关键帧。光照系数按数值过渡，光照开关、着色方式和实体／线框在关键帧处切换；旧关键帧沿用开始时的材质。'))
        self.error=_label('');self.content.addWidget(self.error);self.content.addStretch()
        self.reset_button=QtWidgets.QPushButton('恢复默认草稿');self.reset_button.clicked.connect(lambda:self._set(material_preset('default',kind),'default'))
        self.cancel_button=QtWidgets.QPushButton('取消');self.cancel_button.clicked.connect(self.reject)
        self.apply_button=QtWidgets.QPushButton('应用');self.apply_button.setProperty('role','primary');self.apply_button.clicked.connect(self._apply)
        self.footer.addWidget(self.reset_button);self.footer.addStretch();self.footer.addWidget(self.cancel_button);self.footer.addWidget(self.apply_button)
        for field in self.numbers.values():field.textChanged.connect(self._changed)
        self.lighting.toggled.connect(self._changed);self.interpolation.currentIndexChanged.connect(self._changed);self.representation.currentIndexChanged.connect(self._changed)
        self.preset.currentIndexChanged.connect(self._preset_changed);self._set(style,None);self._finish()

    def _set(self,style,preset):
        self._loading=True
        for key,control in self.numbers.items():control.setText(repr(style['opacity'] if key=='opacity' else style['material'][key]))
        self.lighting.setChecked(style['material']['lighting'])
        self.interpolation.setCurrentIndex(self.interpolation.findData(style['material']['interpolation']))
        self.representation.setCurrentIndex(self.representation.findData(style['material']['representation']))
        self.preset.setCurrentIndex(self.preset.findData(preset));self._loading=False;self._validate()

    def _preset_changed(self,*_):
        if not self._loading and self.preset.currentData() is not None:self._set(material_preset(self.preset.currentData(),self.kind),self.preset.currentData())

    def parameters(self):
        return validate_style(dict(material=dict(**{key:self.numbers[key].value() for key in ('ambient','diffuse','specular','specular_power')},
            lighting=self.lighting.isChecked(),interpolation=self.interpolation.currentData(),representation=self.representation.currentData()),opacity=self.numbers['opacity'].value()))

    def _changed(self,*_):
        if self._loading:return
        with QtCore.QSignalBlocker(self.preset):self.preset.setCurrentIndex(0)
        self._validate()

    def _validate(self):
        self.light_group.setEnabled(self.lighting.isChecked())
        try:self.parameters()
        except (ValueError,TypeError,OverflowError) as exc:self.error.setText(str(exc));self.apply_button.setEnabled(False)
        else:self.error.clear();self.apply_button.setEnabled(True)

    def _apply(self):
        self._validate()
        if self.apply_button.isEnabled():self.accept()
