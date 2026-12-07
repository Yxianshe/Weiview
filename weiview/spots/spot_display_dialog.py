"""Metadata-only Spots sphere or center-point display drafts."""
from PyQt5 import QtWidgets
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.app.widgets import ParameterNumber
from weiview.spots.spot_display import validate_spot_scale


class SpotDisplayDialog(ImageProcessWindow):
    def __init__(self,scale=1,*,mode='spheres',point_size=5,name='',parent=None):
        from weiview.spots.spot_display import validate_spot_display
        super().__init__(parent);self._initial_scale=validate_spot_scale(scale)
        style=validate_spot_display(dict(mode=mode,point_size=point_size));self._initial_point_size=style['point_size']
        self._shell('斑点显示',(500,460));self.content.addWidget(_label('对象：'+name))
        self.content.addWidget(_label('选择球体或中心点显示；保留检测半径、坐标、强度和统计。黄色高亮与点击选择按当前显示模式匹配。'))
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapLongRows);self.content.addLayout(form)
        self.mode=QtWidgets.QComboBox()
        self.mode.addItem('球体 · Spheres','spheres');self.mode.addItem('中心点 · Points','points')
        self.mode.setSizeAdjustPolicy(self.mode.AdjustToMinimumContentsLengthWithIcon);self.mode.setMinimumContentsLength(8)
        self.mode.setCurrentIndex(self.mode.findData(style['mode']));form.addRow('显示模式',self.mode)
        self.factor=ParameterNumber(self._initial_scale);form.addRow('球体直径倍数（1 = 100%）',self.factor)
        self.point_size=ParameterNumber(self._initial_point_size);form.addRow('中心点大小（渲染像素）',self.point_size)
        self.content.addWidget(_label('球体倍数范围0.01–100，即1%–10000%。中心点大小范围1–64渲染像素，不随相机缩放或球体倍数改变。'))
        self.content.addWidget(_label('只应用当前模式的大小。切换模式会保留未启用字段的输入草稿；恢复默认将两种大小一起重置。'))
        self.content.addWidget(_label('此设置随工程和对象导入保存；动画期间保持静态比例，不作为检测参数或关键帧插值。'))
        self.error=_label('');self.content.addWidget(self.error);self.content.addStretch()
        self.reset_button=QtWidgets.QPushButton('恢复默认草稿');self.reset_button.clicked.connect(self._reset)
        self.cancel_button=QtWidgets.QPushButton('取消');self.cancel_button.clicked.connect(self.reject)
        self.apply_button=QtWidgets.QPushButton('应用');self.apply_button.setProperty('role','primary');self.apply_button.clicked.connect(self._apply)
        self.footer.addWidget(self.reset_button);self.footer.addStretch();self.footer.addWidget(self.cancel_button);self.footer.addWidget(self.apply_button)
        self.factor.textChanged.connect(self._validate);self.point_size.textChanged.connect(self._validate)
        self.mode.currentIndexChanged.connect(self._validate);self._validate();self._finish()
        for child in self.mode.findChildren(QtWidgets.QWidget):child.installEventFilter(self._wheel_guard)

    def parameters(self):
        if self.mode.currentData()=='points':return self._initial_scale
        return validate_spot_scale(self.factor.value())

    def display_parameters(self):
        from weiview.spots.spot_display import validate_spot_display
        mode=self.mode.currentData()
        size=self.point_size.value() if mode=='points' else self._initial_point_size
        return validate_spot_display(dict(mode=mode,point_size=size))

    def _reset(self):
        self._initial_scale=1.;self._initial_point_size=5.
        self.factor.setValue(1.);self.point_size.setValue(5.)
        self.mode.setCurrentIndex(self.mode.findData('spheres'));self._validate()

    def _validate(self,*_):
        points=self.mode.currentData()=='points'
        self.factor.setEnabled(not points);self.point_size.setEnabled(points)
        try:self.parameters();self.display_parameters()
        except (ValueError,OverflowError) as exc:self.error.setText(str(exc));self.apply_button.setEnabled(False)
        else:self.error.clear();self.apply_button.setEnabled(True)

    def _apply(self):
        self._validate()
        if self.apply_button.isEnabled():self.accept()
