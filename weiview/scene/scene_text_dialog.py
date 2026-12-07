"""Small display-only drafts using the application's shared dialog contract."""
from PyQt5 import QtWidgets
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.scene.scene_text_core import normalize_settings


class SceneTextDialog(ImageProcessWindow):
    def __init__(self,settings=None,*,parent=None):
        super().__init__(parent);p=normalize_settings(settings);self._shell('三维文字标记',(500,530))
        self.content.addWidget(_label('将已有文字或精确ID显示在三维锚点旁；不会改写文字、统计或图像。默认关闭。'))
        self.enabled=QtWidgets.QCheckBox('在三维视图显示文字');self.content.addWidget(self.enabled)
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapLongRows);self.content.addLayout(form)
        self.mode=QtWidgets.QComboBox()
        for title,key in [('自定义文字','custom'),('实例ID','id'),('文字与ID','both')]:self.mode.addItem(title,key)
        form.addRow('文字内容',self.mode)
        self.scope=QtWidgets.QComboBox();self.scope.addItem('仅选中实例','selected');self.scope.addItem('所有可见对象','all');form.addRow('显示范围',self.scope)
        self.maximum=QtWidgets.QSpinBox();self.maximum.setRange(1,2000);form.addRow('最多候选数',self.maximum)
        self.font_size=QtWidgets.QSpinBox();self.font_size.setRange(8,32);form.addRow('字号 · 逻辑像素',self.font_size)
        self.content.addWidget(_label('图对象使用当前选择层级。只显示有有限物理坐标的锚点；自定义文字模式跳过空文字，Keep/Discard数值不当作文字。整轨文字仅在所有观察点文字相同时显示。'))
        self.content.addWidget(_label('文字自动避让重叠，实际可见数量可能少于候选数。显示截取不影响完整统计／导出；文字叠加显示，不进行体数据遮挡判断。关闭或隐藏对象会移除相应文字。'))
        self.content.addStretch()
        self.reset_button=QtWidgets.QPushButton('恢复默认草稿');self.cancel_button=QtWidgets.QPushButton('取消');self.apply_button=QtWidgets.QPushButton('应用');self.apply_button.setProperty('role','primary')
        self.footer.addWidget(self.reset_button);self.footer.addStretch();self.footer.addWidget(self.cancel_button);self.footer.addWidget(self.apply_button)
        self.reset_button.clicked.connect(lambda:self._set(normalize_settings()));self.cancel_button.clicked.connect(self.reject);self.apply_button.clicked.connect(self.accept)
        self._set(p);self._finish()

    def _set(self,p):
        self.enabled.setChecked(p['enabled']);self.mode.setCurrentIndex(self.mode.findData(p['mode']));self.scope.setCurrentIndex(self.scope.findData(p['scope']))
        self.maximum.setValue(p['maximum']);self.font_size.setValue(p['font_size'])

    def parameters(self):
        return normalize_settings(dict(enabled=self.enabled.isChecked(),mode=self.mode.currentData(),scope=self.scope.currentData(),maximum=self.maximum.value(),font_size=self.font_size.value()))
