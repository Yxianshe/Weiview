"""Borrowed statistic metadata, local display drafts and explicit application."""
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.app.widgets import ParameterNumber
from weiview.scene.object_scalar_colors import PALETTES, normalize_settings, numeric_fields, color_summary


class ObjectScalarColorDialog(ImageProcessWindow):
    def __init__(self,rows,field=None,settings=None,*,name='',parent=None):
        super().__init__(parent);self.rows=rows;self._summaries={};self._ramp_key=None;self._loading=True;p=normalize_settings(settings)
        self._shell('对象统计着色',(560,600));self.content.addWidget(_label('对象：'+name))
        self.content.addWidget(_label('按统计值映射颜色；原始数值、对象ID和几何保持不变。固定范围便于不同对象比较，请使用相同字段和单位。'))
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapLongRows);self.content.addLayout(form)
        self.field=QtWidgets.QComboBox()
        for key in numeric_fields(rows):self.field.addItem(key,key)
        requested_index=self.field.findData(field)
        self.field.setCurrentIndex(max(0,requested_index));form.addRow('统计字段',self.field)
        if requested_index<0:p=normalize_settings(dict(palette=p['palette'],reverse=p['reverse']))
        self.palette=QtWidgets.QComboBox()
        for key in PALETTES:self.palette.addItem(key.title(),key)
        form.addRow('连续色带',self.palette)
        self.reverse=QtWidgets.QCheckBox('反向色带');self.content.addWidget(self.reverse)
        self.ramp=QtWidgets.QLabel();self.ramp.setScaledContents(True);self.ramp.setFixedHeight(20)
        self.ramp.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Fixed);self.content.addWidget(self.ramp)
        self.range_mode=QtWidgets.QComboBox();self.range_mode.addItem('自动 · 当前对象有限数值','auto');self.range_mode.addItem('固定 · 手动指定范围','fixed');form.addRow('数值范围',self.range_mode)
        limits=QtWidgets.QFormLayout();limits.setRowWrapPolicy(limits.WrapLongRows);self.content.addLayout(limits)
        self.minimum=ParameterNumber(0.);self.maximum=ParameterNumber(1.);limits.addRow('最小值',self.minimum);limits.addRow('最大值',self.maximum)
        self.summary=_label('');self.content.addWidget(self.summary)
        self.content.addWidget(_label('色带左端表示最小值，右端表示最大值。范围外的值使用端点颜色；缺失或非有限数值为灰色。自动范围为常数时使用色带中点。数值显示映射采用float64，不改变原始精确ID或统计。'))
        self.content.addWidget(_label('应用后可记录动画关键帧。同字段固定范围可平滑过渡；字段、色带和方向在关键帧处切换。'))
        self.error=_label('');self.content.addWidget(self.error);self.content.addStretch()
        self.reset_button=QtWidgets.QPushButton('恢复默认草稿');self.cancel_button=QtWidgets.QPushButton('取消');self.apply_button=QtWidgets.QPushButton('应用');self.apply_button.setProperty('role','primary')
        self.footer.addWidget(self.reset_button);self.footer.addStretch();self.footer.addWidget(self.cancel_button);self.footer.addWidget(self.apply_button)
        self.cancel_button.clicked.connect(self.reject);self.apply_button.clicked.connect(self._apply);self.reset_button.clicked.connect(lambda:self._set(normalize_settings()))
        self.field.currentIndexChanged.connect(self._field_changed)
        for c in (self.palette,self.range_mode):c.currentIndexChanged.connect(self._validate)
        self.reverse.toggled.connect(self._validate)
        self.minimum.textChanged.connect(self._validate);self.maximum.textChanged.connect(self._validate)
        self._set(p);self._finish()

    def _set(self,p):
        self._loading=True
        self.palette.setCurrentIndex(self.palette.findData(p['palette']));self.reverse.setChecked(p['reverse'])
        self.range_mode.setCurrentIndex(self.range_mode.findData(p['range_mode']))
        bounds=self._summary(p)
        self.minimum.setText(repr(bounds['minimum'] if bounds['minimum'] is not None else 0.))
        self.maximum.setText(repr(bounds['maximum'] if bounds['maximum'] is not None else 1.))
        self._loading=False;self._validate()

    def _field_changed(self,*_):
        if not self._loading:self._set(normalize_settings(dict(palette=self.palette.currentData(),reverse=self.reverse.isChecked())))

    def _summary(self,p):
        field=self.field.currentData()
        if field not in self._summaries:self._summaries[field]=color_summary(self.rows,field)
        info=dict(self._summaries[field])
        if p['range_mode']=='fixed':info.update(minimum=p['minimum'],maximum=p['maximum'])
        return info

    def parameters(self):
        field=self.field.currentData()
        if field is None:raise ValueError('当前对象没有可用的数值统计字段。')
        fixed=self.range_mode.currentData()=='fixed'
        return dict(field=field,settings=normalize_settings(dict(palette=self.palette.currentData(),reverse=self.reverse.isChecked(),range_mode=self.range_mode.currentData(),
            minimum=self.minimum.value() if fixed else None,maximum=self.maximum.value() if fixed else None)))

    def _validate(self,*_):
        if self._loading:return
        fixed=self.range_mode.currentData()=='fixed';self.minimum.setEnabled(fixed);self.maximum.setEnabled(fixed)
        ramp_key=(self.palette.currentData(),self.reverse.isChecked())
        if ramp_key!=self._ramp_key:
            from matplotlib import colormaps
            rgb=(colormaps[ramp_key[0]+('_r' if ramp_key[1] else '')](np.linspace(0,1,256))[:,:3]*255).astype(np.uint8)
            image=QtGui.QImage(rgb.data,256,1,256*3,QtGui.QImage.Format_RGB888).copy();self.ramp.setPixmap(QtGui.QPixmap.fromImage(image));self._ramp_key=ramp_key
        try:p=self.parameters()
        except (ValueError,TypeError,OverflowError) as exc:self.error.setText(str(exc));self.apply_button.setEnabled(False);self.summary.clear()
        else:
            info=self._summary(p['settings']);lo,hi=info['minimum'],info['maximum']
            text=f'{lo:.6g} → {hi:.6g}' if lo is not None else '没有有限数值'
            self.summary.setText(text+f'\n有限值 {info["finite_count"]} · 缺失值 {info["missing_count"]}')
            self.summary.setToolTip(f'{lo!r} → {hi!r}');self.error.clear();self.apply_button.setEnabled(True)

    def _apply(self):
        self._validate()
        if self.apply_button.isEnabled():self.accept()
