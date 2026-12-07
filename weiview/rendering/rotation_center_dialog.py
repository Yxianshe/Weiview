"""Metadata-only world-coordinate pivot drafts, using the shared dialog shell."""
from PyQt5 import QtWidgets
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.rendering.orbit_core import validate_center
from weiview.app.widgets import ParameterNumber


class RotationCenterDialog(ImageProcessWindow):
    def __init__(self,center,focal,unit='px',parent=None):
        super().__init__(parent);center=validate_center(center);self._focal=validate_center(focal)
        if self._focal is None:raise ValueError('相机焦点须为三个有限坐标。')
        self._shell('旋转中心坐标',(500,460))
        self.content.addWidget(_label('固定旋转中心只改变后续旋转的基准，不移动相机、不适应窗口，也不改变原始数据或选区。'))
        self.unit_note=_label('XYZ 使用当前图像坐标单位：'+str(unit)+'。可在图像范围外设置，不自动截断。');self.content.addWidget(self.unit_note)
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapLongRows)
        self.mode=QtWidgets.QComboBox();self.mode.addItem('自动 · 随相机焦点',False);self.mode.addItem('固定 · 世界 XYZ',True);form.addRow('旋转模式',self.mode);self.content.addLayout(form)
        self.coordinate_box=QtWidgets.QWidget();coordinates=QtWidgets.QFormLayout(self.coordinate_box);coordinates.setContentsMargins(0,0,0,0);coordinates.setRowWrapPolicy(coordinates.WrapLongRows)
        self.coordinates={}
        for axis,value in zip('XYZ',center if center is not None else self._focal):
            field=ParameterNumber(value);field.setAccessibleName('固定旋转中心 '+axis);self.coordinates[axis]=field;coordinates.addRow(axis,field)
        self.content.addWidget(self.coordinate_box)
        self.focal_button=QtWidgets.QPushButton('使用当前焦点');self.focal_button.setToolTip('将打开此窗口时的相机焦点复制到固定 XYZ 草稿；点击应用后生效。');self.focal_button.clicked.connect(self._use_focal);self.content.addWidget(self.focal_button)
        self.content.addWidget(_label('自动模式随相机焦点旋转；固定中心不随选区、时间或相机平移自动跟随。取消保留原设置。'))
        self.error=_label('');self.content.addWidget(self.error);self.content.addStretch()
        self.cancel_button=QtWidgets.QPushButton('取消');self.cancel_button.clicked.connect(self.reject)
        self.apply_button=QtWidgets.QPushButton('应用');self.apply_button.setProperty('role','primary');self.apply_button.clicked.connect(self._apply)
        self.footer.addStretch();self.footer.addWidget(self.cancel_button);self.footer.addWidget(self.apply_button)
        for field in self.coordinates.values():field.textChanged.connect(self._validate)
        self.mode.currentIndexChanged.connect(self._mode_changed);self.mode.setCurrentIndex(self.mode.findData(center is not None));self._mode_changed();self._finish()

    def center(self):
        return validate_center([field.value() for field in self.coordinates.values()]) if self.mode.currentData() else None

    def _mode_changed(self,*_):
        self.coordinate_box.setEnabled(bool(self.mode.currentData()));self._validate()

    def _use_focal(self):
        for field,value in zip(self.coordinates.values(),self._focal):field.setText(repr(value))
        self.mode.setCurrentIndex(1);self._validate()

    def _validate(self,*_):
        try:self.center()
        except (ValueError,OverflowError):self.error.setText('请输入三个有限的 XYZ 数值，可使用科学计数法。');self.apply_button.setEnabled(False)
        else:self.error.clear();self.apply_button.setEnabled(True)

    def _apply(self):
        self._validate()
        if self.apply_button.isEnabled():self.accept()
