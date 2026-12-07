"""Paired lifetime/intensity volume, quantitative depth slabs and portable sessions."""
import json
from pathlib import Path
import math
import numpy as np
from PyQt5 import QtCore,QtWidgets
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib import colormaps
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.font_manager import FontProperties
from weiview.scalar.lifetime_rendering import LifetimeVolumeView
from weiview.app.widgets import Job, NoWheelEdits, heading, note
from weiview.data_io.data import sample_range, histogram
from weiview.app.screen_layout import fit_dialog_size
from weiview.scalar.scalar_controls import PaletteCombo, RangeBar, IntensityHistogram, ScalarHistogram
from weiview.app.color_palettes import SCALAR_PALETTES
from weiview.scalar.scalar_mask import ScalarExclusion, normalize_regions
from weiview.rendering.render_modes import DEFAULT_RENDER_MODE, scalar_volume_mode


DEFAULT_PERCENTILES=(.3,99.7)
PROJECTION_PARAMETERS=('z_range','threshold','positive_only','method','excluded_regions')
DEFAULT_FLIM_OPACITY=1.0
SCALAR_PREVIEW_MAX_VOXELS=6_000_000
FLIM_RENDER_PRESETS = {
    'detail': ('峰值细节 · MIP', 'brightest', 1., DEFAULT_FLIM_OPACITY),
    'faint': ('弱信号增强 · MIP', 'brightest', 1.6, DEFAULT_FLIM_OPACITY),
    'blend': ('通透叠加 · Blend', 'composite', 1., DEFAULT_FLIM_OPACITY),
}


def _validate_percentiles(values):
    try:low,high=map(float,values)
    except (TypeError,ValueError):raise ValueError('自动范围需要两个有效百分位。') from None
    if not math.isfinite(low) or not math.isfinite(high) or not 0<=low<high<=100:
        raise ValueError('自动范围百分位必须为有限数，且满足 0 ≤ 下限 < 上限 ≤ 100。')
    return low,high


def validate_config(c,n_z):
    c=dict(c)
    c['excluded_regions']=normalize_regions(c.get('excluded_regions',()),n_z)
    c.setdefault('color_mode','scalar')
    c.setdefault('depth_range',(0.,float(max(n_z-1,1))))
    if c['color_mode'] not in ('scalar','scalar_depth'):raise ValueError('不支持的颜色映射模式。')
    if c['color_mode']=='scalar_depth':
        if c['method']!='brightest':raise ValueError('二维配色需要最亮体素投影，以保持数值与深度对应。')
        c['brightness_rgb']=False
    c.setdefault('show_colorbar',True)
    if not isinstance(c['show_colorbar'],bool):raise ValueError('色条显示设置需要布尔值。')
    for key in ('lifetime_range','intensity_range','depth_range'):
        try:low,high=map(float,c[key])
        except (ValueError,TypeError):raise ValueError('范围需要两个有效数值。') from None
        if not np.isfinite(low) or not np.isfinite(high) or high<=low:raise ValueError('上下限必须为有限数，且上限大于下限。')
        c[key]=(low,high)
    for key in ('threshold','gamma','opacity'):
        c[key]=float(c[key])
        if not np.isfinite(c[key]):raise ValueError('显示参数必须为有限数。')
    if c['threshold']<0 or c['gamma']<=0 or not 0<=c['opacity']<=1:raise ValueError('阈值≥0、Gamma>0、不透明度在0至1。')
    if c['palette'] not in SCALAR_PALETTES or c['method'] not in ('brightest','weighted'):raise ValueError('不支持的伪彩或投影方法。')
    from weiview.rendering.render_modes import scalar_render_mode
    scalar_render_mode(c['volume_mode'])
    if not isinstance(c['reverse'],bool):raise ValueError('反转设置需要布尔值。')
    if not isinstance(c['positive_only'],bool) or not isinstance(c['brightness_rgb'],bool):raise ValueError('显示筛选需要布尔值。')
    c['range_percentiles']=_validate_percentiles(c['range_percentiles'])
    if not isinstance(c['value_name'],str) or not c['value_name'].strip() or not isinstance(c['value_unit'],str):raise ValueError('请输入数值名称，单位可为空。')
    if len(c['axis_names'])!=3 or any(not isinstance(n,str) or not n.strip() for n in c['axis_names']):raise ValueError('请输入三个空间轴显示名称。')
    c['axis_names']=tuple(c['axis_names'])
    try:first,last=c['z_range']
    except (TypeError,ValueError):raise ValueError('Z范围需要起止层。') from None
    if any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) for v in (first,last)) or not 0<=first<last<=n_z:raise ValueError('Z层范围无效。')
    c['z_range']=(int(first),int(last))
    return c


def sampled_lifetime(data, threshold, positive_only, *, regions=(), bounds=None, z_range=None):
    """Sample the displayed spatial scope in source coordinates."""
    shape = data['lifetime'].shape
    bounds_zyx = list(bounds[::-1]) if bounds is not None else [(0, size - 1) for size in shape]
    if z_range is not None:
        lower, upper = bounds_zyx[0]
        bounds_zyx[0] = max(lower, z_range[0]), min(upper, z_range[1] - 1)
    cropped_shape = tuple(upper - lower + 1 for lower, upper in bounds_zyx)
    if min(cropped_shape) <= 0:
        return np.empty(0)
    size = math.prod(cropped_shape)
    step = max(1, math.ceil(size / 262144))
    local = np.unravel_index(np.arange(0, size, step), cropped_shape)
    z, y, x = (axis + interval[0] for axis, interval in zip(local, bounds_zyx))
    scalar = data['lifetime'][z, y, x]
    intensity = data['intensity'][z, y, x]
    valid = np.isfinite(scalar) & np.isfinite(intensity) & (intensity > threshold)
    if positive_only:
        valid &= scalar > 0
    if regions:
        exclusion = ScalarExclusion(shape, regions, data.get('mask_frame', 0))
        for first, last, mask in exclusion.planes:
            valid &= ~((z >= first) & (z < last) & mask[y, x])
    return scalar[valid]


def auto_scalar_range(data,threshold=0,positive_only=False,percentiles=DEFAULT_PERCENTILES,*,regions=(),bounds=None,z_range=None):
    percentiles=_validate_percentiles(percentiles)
    values = sampled_lifetime(data, threshold, positive_only, regions=regions, bounds=bounds, z_range=z_range)
    if not values.size:raise ValueError('当前阈值下没有有效数值，请降低强度阈值或检查数据。')
    low,high=map(float,np.percentile(values,percentiles))
    if high<=low:
        delta=max(abs(low)*.01,.01);low-=delta;high+=delta
    return low,high


def value_title(config):
    return config['value_name']+(f' ({config["value_unit"]})' if config['value_unit'] else '')


def display_config(data,settings=None):
    try:lo,hi=auto_scalar_range(data)
    except ValueError:lo,hi=0.,1.
    _,white=sample_range(data['intensity']);white=max(float(white),1.)
    c=dict(lifetime_range=(float(lo),float(hi)),intensity_range=(0.,white),threshold=0.,gamma=1.,opacity=DEFAULT_FLIM_OPACITY,
        palette='turbo',reverse=False,z_range=(0,data['intensity'].shape[0]),method='brightest',positive_only=False,
        value_name=data['scalar_name'],value_unit=data['scalar_unit'],axis_names=('X','Y','Z'),brightness_rgb=True,range_percentiles=DEFAULT_PERCENTILES,volume_mode=scalar_volume_mode(DEFAULT_RENDER_MODE),show_colorbar=True)
    c.update(color_mode='scalar',depth_range=(0.,max((data['intensity'].shape[0]-1)*data['spacing'][2],data['spacing'][2])))
    if settings:c.update(settings)
    if c['value_name']=='寿命' and c['value_unit']=='ns':c['value_name']='Lifetime'
    return validate_config(c,data['intensity'].shape[0])


def draw_projection(figure,result):
    figure.clear();figure.set_facecolor('#11111b')
    ax=figure.add_subplot(111);ax.set_facecolor('#11111b')
    p=result['projection'];c=result['config'];x,y,_=result['source_spacing']
    h,w=p['lifetime'].shape
    ax.imshow(result['projection_rgba'],origin='upper',interpolation='nearest',
        extent=(-x/2,(w-.5)*x,(h-.5)*y,-y/2))
    font=FontProperties(family=['Microsoft YaHei','DejaVu Sans'])
    ax.set_xlabel(c['axis_names'][0]+' ('+result['unit']+')',color='white',fontproperties=font)
    ax.set_ylabel(c['axis_names'][1]+' ('+result['unit']+')',color='white',fontproperties=font)
    ax.tick_params(colors='white')
    for spine in ax.spines.values():spine.set_color('#585b70')
    if c.get('show_colorbar',True) and c.get('color_mode')=='scalar_depth':
        from weiview.scalar.scalar_depth import scalar_depth_legend
        legend_ax=figure.add_axes([.70,.28,.29,.30]);legend_ax.imshow(scalar_depth_legend(c,result['unit']));legend_ax.axis('off')
    elif c.get('show_colorbar',True):
        cmap=colormaps[c['palette']+('_r' if c['reverse'] else '')]
        bar=figure.colorbar(ScalarMappable(norm=Normalize(*c['lifetime_range']),cmap=cmap),ax=ax,fraction=.025,pad=.04)
        bar.set_label(value_title(c),color='white',fontproperties=font);bar.ax.tick_params(colors='white')
    first,last=c['z_range'];z=result['source_spacing'][2]
    mode='Brightest-voxel value' if c['method']=='brightest' else 'Intensity-weighted value'
    ax.set_title(f'{mode}\n{c["axis_names"][2]} {first+1}-{last} : {first*z:.3g}-{(last-1)*z:.3g} {result["unit"]}',color='white',fontsize=10,fontproperties=font)
    figure.subplots_adjust(left=.12,right=.68 if c.get('color_mode')=='scalar_depth' else .85,bottom=.12,top=.85)


class LifetimeDialog(QtWidgets.QDialog):
    pairChanged=QtCore.pyqtSignal()
    jobFinished=QtCore.pyqtSignal()
    def __init__(self,reference,parent=None,*,frame=0,channel=0,view=None):
        super().__init__(parent)
        self.setWindowFlags((self.windowFlags()|QtCore.Qt.WindowMinMaxButtonsHint)&~QtCore.Qt.WindowContextHelpButtonHint)
        self.setWindowTitle('维观 · 三维标量伪彩与投影');self.resize(1180,780);self.setMinimumSize(540,360)
        self.reference=reference;self.reference_frame=frame;self.reference_channel=channel
        self.data=None;self.result=None;self.running=False;self._closed=False;self.job=None;self._number_baselines={}
        self.excluded_regions=()
        self.host_busy=lambda:False
        self.prepare_display=lambda config:config
        self._loading=True;self._rendering=False;self._pending_refresh=False;self._pending_auto_range=False;self._sliders={};self._projection_cache=None
        self._preset_opacity_mode = None
        self._preset_comparison = None
        self._live_timer=QtCore.QTimer(self);self._live_timer.setSingleShot(True);self._live_timer.setInterval(180)
        self._live_timer.timeout.connect(self._refresh_due)
        self._histogram_timer = QtCore.QTimer(self)
        self._histogram_timer.setSingleShot(True)
        self._histogram_timer.timeout.connect(self.refresh_lifetime_histogram)
        self._histogram_scope = None
        self.lifetime_roi = lambda: None
        self.pool=QtCore.QThreadPool(self);self.pool.setMaxThreadCount(1)
        outer=QtWidgets.QVBoxLayout(self);outer.addWidget(heading('三维标量 · 强度调制伪彩'))
        self.summary=note('选择与当前强度逐层对应的数值图；名称、单位和轴标题可自定义。');self.summary.setWordWrap(True)
        self.summary.setTextFormat(QtCore.Qt.PlainText);outer.addWidget(self.summary)
        split=QtWidgets.QSplitter();self.split=split;split.setChildrenCollapsible(False);outer.addWidget(split,1)
        controls=QtWidgets.QWidget();self.settings_widget=controls;controls.setMinimumWidth(0);body=QtWidgets.QVBoxLayout(controls)
        self.settings_tabs=QtWidgets.QTabWidget();self.settings_tabs.setMinimumWidth(0);body.addWidget(self.settings_tabs)
        def page(title):
            widget=QtWidgets.QWidget();layout=QtWidgets.QVBoxLayout(widget)
            form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapLongRows)
            self.settings_tabs.addTab(widget,title)
            return layout,form
        data_layout,data_form=page('数据');color_layout,color_form=page('颜色');depth_layout,depth_form=page('深度')
        self.open_folder=QtWidgets.QPushButton('选择数值切片文件夹…');data_layout.addWidget(self.open_folder)
        self.open_file=QtWidgets.QPushButton('选择数值体文件…');data_layout.addWidget(self.open_file)
        data_layout.addLayout(data_form)
        self.value_name=QtWidgets.QLineEdit('数值');self.value_unit=QtWidgets.QLineEdit('')
        self.axis_x=QtWidgets.QLineEdit('X');self.axis_y=QtWidgets.QLineEdit('Y');self.axis_z=QtWidgets.QLineEdit('Z')
        for label,w in [('数值名称',self.value_name),('数值单位',self.value_unit),('X轴显示名称',self.axis_x),('Y轴显示名称',self.axis_y),('Z轴显示名称',self.axis_z)]:
            w.setMinimumWidth(0);data_form.addRow(label,w)
        data_hint=note('名称和单位用于色条。轴改名只改显示标题，不会调换XYZ数据。');data_hint.setWordWrap(True);data_layout.addWidget(data_hint);data_layout.addStretch()
        depth_layout.addLayout(depth_form)
        preset_form = QtWidgets.QFormLayout()
        preset_form.setRowWrapPolicy(preset_form.WrapLongRows)
        self.render_preset = QtWidgets.QComboBox()
        self.render_preset.setAccessibleName('FLIM 渲染预设')
        self.render_preset.addItem('自定义', None)
        for key, (title, *_values) in FLIM_RENDER_PRESETS.items():
            self.render_preset.addItem(title, key)
        self.render_preset.setToolTip('套用三维方式、Gamma 和不透明度。保留当前强度范围、寿命色阶、色表和阈值。')
        self.compare_preset = QtWidgets.QPushButton('切换对比')
        self.compare_preset.setToolTip('在套用预设前后的强度范围、寿命色阶、Gamma、不透明度和三维方式之间切换。')
        preset_row = QtWidgets.QWidget()
        preset_row_layout = QtWidgets.QHBoxLayout(preset_row)
        preset_row_layout.setContentsMargins(0, 0, 0, 0)
        preset_row_layout.addWidget(self.render_preset, 1)
        preset_row_layout.addWidget(self.compare_preset)
        preset_form.addRow('渲染预设', preset_row)
        color_layout.addLayout(preset_form)
        color_group=QtWidgets.QGroupBox('色彩映射');color_form=QtWidgets.QFormLayout(color_group)
        color_form.setRowWrapPolicy(color_form.WrapLongRows);color_layout.addWidget(color_group)
        signal_group=QtWidgets.QGroupBox('信号与透明度');signal_form=QtWidgets.QFormLayout(signal_group)
        signal_form.setRowWrapPolicy(signal_form.WrapLongRows);color_layout.addWidget(signal_group)
        self.lifetime_low=QtWidgets.QLineEdit('1');self.lifetime_high=QtWidgets.QLineEdit('4')
        self.percentile_low=QtWidgets.QLineEdit('0.3');self.percentile_high=QtWidgets.QLineEdit('99.7')
        self.intensity_low=QtWidgets.QLineEdit('0');self.intensity_high=QtWidgets.QLineEdit('100')
        self.threshold=QtWidgets.QLineEdit('0');self.gamma=QtWidgets.QLineEdit('1');self.opacity=QtWidgets.QLineEdit(str(DEFAULT_FLIM_OPACITY))
        for label,w in [('下限',self.lifetime_low),('上限',self.lifetime_high),('强度黑场',self.intensity_low),('强度白场',self.intensity_high),('强度阈值',self.threshold),('Gamma',self.gamma),('体不透明度',self.opacity)]:
            w.setMinimumWidth(0);w.setAccessibleName(label)
        for label,w in (('自动范围下百分位',self.percentile_low),('自动范围上百分位',self.percentile_high)):
            w.setMinimumWidth(0);w.setAccessibleName(label)
            w.setToolTip('输入有效信号百分位，0 ≤ 下限 < 上限 ≤ 100；点击“自动”应用。')
        def pair_fields(first,second,separator=True):
            row=QtWidgets.QWidget();row.setObjectName('ScalarControlRow')
            row.setStyleSheet('QWidget#ScalarControlRow {background:transparent;}')
            layout=QtWidgets.QHBoxLayout(row);layout.setContentsMargins(0,0,0,0)
            layout.addWidget(first)
            if separator:layout.addWidget(QtWidgets.QLabel('—'))
            layout.addWidget(second);return row
        self.color_mode=QtWidgets.QComboBox();self.color_mode.addItem('单变量伪彩','scalar');self.color_mode.addItem('数值 × Depth · 二维','scalar_depth')
        color_form.addRow('映射模式',self.color_mode)
        self.depth_low=QtWidgets.QLineEdit('0');self.depth_high=QtWidgets.QLineEdit('1')
        self.depth_low.setAccessibleName('Depth 下限');self.depth_high.setAccessibleName('Depth 上限')
        depth_form.addRow('Depth 色阶范围',pair_fields(self.depth_low,self.depth_high))
        self.depth_hint=note('Depth 使用源数据 Z 标定和空间单位；首层为 0。二维模式提取所选色表的色相并保持鲜亮饱和，深度决定明暗，强度只调透明度。');self.depth_hint.setWordWrap(True);depth_layout.addWidget(self.depth_hint)
        self.palette=PaletteCombo()
        color_form.addRow('伪彩',self.palette)
        self.reverse=QtWidgets.QCheckBox('反转色条')
        self.show_colorbar=QtWidgets.QCheckBox('显示色条');self.show_colorbar.setChecked(True)
        self.show_colorbar.setToolTip('显示或隐藏三维与投影的数值色条；原始数值不变。')
        color_form.addRow(pair_fields(self.reverse,self.show_colorbar,False))
        self.range_mode=QtWidgets.QComboBox()
        for label,percentiles in [('宽范围 · 2–98%',(2,98)),('增强 · 10–90%',(10,90)),('局部 · 20–80%',(20,80))]:self.range_mode.addItem(label,percentiles)
        self.range_mode.addItem('默认 · 0.3–99.7%',DEFAULT_PERCENTILES);self.range_mode.addItem('自定义',None)
        self.range_mode.setCurrentIndex(3)
        self.auto_button=QtWidgets.QPushButton('自动');self.auto_button.setToolTip('按有效信号分位数设置范围；双击范围条也可自动缩放。')
        color_form.addRow('对比度',pair_fields(self.range_mode,self.auto_button,False))
        color_form.addRow('百分位（%）',pair_fields(self.percentile_low,self.percentile_high))
        color_form.addRow('寿命 / 数值色阶',pair_fields(self.lifetime_low,self.lifetime_high))
        self.scalar_range = ScalarHistogram()
        color_form.addRow(self.scalar_range)
        self.volume_mode=QtWidgets.QComboBox();self.volume_mode.addItem('最亮信号预览 · MIP','brightest');self.volume_mode.addItem('透明叠加 · Blend','composite')
        self.volume_mode.addItem('光照体渲染','shaded');self.volume_mode.addItem('体内阴影 · 实验','shadow')
        self.volume_mode.setToolTip('MIP 沿视线按原始强度选最亮的有效体素，并使用同一体素的寿命着色。\n三维方式与主工作区同步。')
        signal_form.addRow('三维显示',self.volume_mode)
        self.brightness_rgb=QtWidgets.QCheckBox('强度同时调亮度');self.brightness_rgb.setToolTip('关闭时保留纯伪彩，强度只调透明度，颜色更清晰。')
        signal_form.addRow('强度范围',pair_fields(self.intensity_low,self.intensity_high))
        self.intensity_range=RangeBar(signal_group);self.intensity_range.setAccessibleName('强度范围拖动条');self.intensity_range.hide()
        self.intensity_histogram=IntensityHistogram();signal_form.addRow(self.intensity_histogram)
        for name,field,limits in (('强度阈值',self.threshold,(0.,100.)),('Gamma',self.gamma,(.1,5.)),('不透明度',self.opacity,(0.,1.))):
            row=QtWidgets.QWidget();row.setObjectName('ScalarControlRow')
            row.setStyleSheet('QWidget#ScalarControlRow {background:transparent;}')
            layout=QtWidgets.QHBoxLayout(row);layout.setContentsMargins(0,0,0,0)
            slider=QtWidgets.QSlider(QtCore.Qt.Horizontal);slider.setRange(0,10000);slider.setAccessibleName(name+'拖动条')
            slider.setStyleSheet('QSlider {background:transparent;}')
            slider._domain=limits;layout.addWidget(slider,1);layout.addWidget(field)
            field.setMaximumWidth(72);self._sliders[field]=slider
            slider.valueChanged.connect(lambda value,field=field:self._slider_changed(field,value))
            signal_form.addRow(name,row)
        self.threshold_slider=self._sliders[self.threshold];self.gamma_slider=self._sliders[self.gamma];self.opacity_slider=self._sliders[self.opacity]
        signal_form.addRow(self.brightness_rgb)
        self.positive_only=QtWidgets.QCheckBox('仅显示正值');signal_form.addRow(self.positive_only)
        color_hint=note('拖动两端缩放色阶；输入框可精确填写。范围外使用端点颜色，原始数值不变。')
        color_hint.setWordWrap(True);color_layout.addWidget(color_hint);color_layout.addStretch()
        self.z_first=QtWidgets.QSpinBox();self.z_last=QtWidgets.QSpinBox()
        for w in (self.z_first,self.z_last):w.setRange(1,reference.shape[-3]);w.setKeyboardTracking(False)
        self.z_last.setValue(reference.shape[-3]);depth_form.addRow('起始 Z 层',self.z_first);depth_form.addRow('结束 Z 层',self.z_last)
        self.projection_method=QtWidgets.QComboBox();self.projection_method.addItem('最亮体素对应数值','brightest')
        self.projection_method.addItem('强度加权平均数值','weighted');depth_form.addRow('XY 投影',self.projection_method)
        projection_hint=note('投影限定所选Z层。最亮法取同一个体素的强度与数值；平均法只统计有效体素。三维颜色叠加仅作定性观察。轴改名不会更改数据的XYZ顺序。')
        projection_hint.setWordWrap(True);depth_layout.addWidget(projection_hint);depth_layout.addStretch()
        self.settings_tabs.setCurrentIndex(1)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(controls);scroll.setMinimumSize(0,0)
        split.addWidget(scroll)
        self.tabs=QtWidgets.QTabWidget();self.tabs.setMinimumSize(0,0);split.addWidget(self.tabs);split.setSizes([350,830])
        volume_page=QtWidgets.QWidget();v=QtWidgets.QVBoxLayout(volume_page);v.setContentsMargins(0,0,0,0)
        nav=QtWidgets.QHBoxLayout()
        self.view=view if view is not None else LifetimeVolumeView()
        self.zoom_in=QtWidgets.QPushButton('+');self.zoom_out=QtWidgets.QPushButton('−')
        for button,factor,title in ((self.zoom_in,1.25,'放大三维画面'),(self.zoom_out,.8,'缩小三维画面')):
            button.setFixedWidth(34);button.setAccessibleName(title);button.setToolTip(title+'；也可使用滚轮缩放。')
            button.clicked.connect(lambda _,value=factor:self.view.zoom(value));nav.addWidget(button)
        for label,fn in [('适应',lambda:self.view.fit()),('重置',lambda:self.view.fit(isometric=True)),
            ('XY',lambda:self.view.orient('XY')),('XZ',lambda:self.view.orient('XZ')),('YZ',lambda:self.view.orient('YZ'))]:
            b=QtWidgets.QPushButton(label);b.clicked.connect(fn);nav.addWidget(b)
        v.addLayout(nav);v.addWidget(self.view,1);self.tabs.addTab(volume_page,'三维体')
        self.figure=Figure(figsize=(6,5));self.canvas=FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(0,0);self.canvas.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Ignored)
        self.tabs.addTab(self.canvas,'XY 数值投影')
        status_row=QtWidgets.QHBoxLayout();outer.addLayout(status_row)
        self.status=note('');self.status.setWordWrap(True);self.status.setTextFormat(QtCore.Qt.PlainText);status_row.addWidget(self.status,1)
        self.live_preview=QtWidgets.QCheckBox('即时刷新');self.live_preview.setChecked(True);status_row.addWidget(self.live_preview)
        self.live_preview.setToolTip('选择和拖动自动刷新；数值输入完成后按回车或离开输入框。关闭后使用立即刷新。')
        self.footer_widget=QtWidgets.QWidget();footer=QtWidgets.QGridLayout(self.footer_widget);footer.setContentsMargins(0,0,0,0)
        self.apply_button=QtWidgets.QPushButton('立即刷新');self.apply_button.setProperty('role','primary')
        self.export_button=QtWidgets.QPushButton('导出图片…');self.numeric_button=QtWidgets.QPushButton('导出投影数值…')
        self.save_button=QtWidgets.QPushButton('保存路径与设置…');self.load_button=QtWidgets.QPushButton('打开显示设置…')
        self.save_button.setToolTip('只保存源文件地址、标定与显示设置；再次打开时重新读取文件，不复制强度或标量数组。')
        close=QtWidgets.QPushButton('关闭')
        for n,b in enumerate((self.apply_button,self.export_button,self.numeric_button,self.save_button,self.load_button,close)):
            footer.addWidget(b,n//3,n%3)
        outer.addWidget(self.footer_widget)
        self.open_folder.clicked.connect(lambda:self.choose_source(True));self.open_file.clicked.connect(lambda:self.choose_source(False))
        self.auto_button.clicked.connect(self.auto_range)
        self.apply_button.clicked.connect(self.apply_display);self.export_button.clicked.connect(self.export_image)
        self.numeric_button.clicked.connect(self.export_numeric);self.save_button.clicked.connect(self.save_session)
        self.load_button.clicked.connect(self.open_session);close.clicked.connect(self.close)
        self.guard=NoWheelEdits(self)
        for child in self.findChildren(QtWidgets.QWidget):
            child.installEventFilter(self)
            if isinstance(child,(QtWidgets.QLineEdit,QtWidgets.QAbstractSpinBox,QtWidgets.QComboBox,QtWidgets.QSlider)):child.installEventFilter(self.guard)
        for b in self.findChildren(QtWidgets.QPushButton):b.setAutoDefault(False);b.setDefault(False)
        self._commit_fields=(self.depth_low,self.depth_high,self.lifetime_low,self.lifetime_high,self.percentile_low,self.percentile_high,self.intensity_low,self.intensity_high,self.threshold,self.gamma,self.opacity,self.value_name,self.value_unit,self.axis_x,self.axis_y,self.axis_z)
        for w in self._commit_fields:w.textChanged.connect(self.draft_changed);w.editingFinished.connect(self._commit_edit)
        for w in (self.lifetime_low,self.lifetime_high,self.percentile_low,self.percentile_high,self.intensity_low,self.intensity_high,self.threshold,self.gamma,self.opacity):
            w.textEdited.connect(lambda _,field=w:self._number_baselines.pop(field,None))
        for w in (self.z_first,self.z_last):w.valueChanged.connect(self._commit_edit)
        self.color_mode.currentIndexChanged.connect(self._depth_mode_changed)
        self.palette.currentIndexChanged.connect(self._commit_edit);self.projection_method.currentIndexChanged.connect(self._commit_edit)
        self.range_mode.currentIndexChanged.connect(self._preset_changed)
        self.render_preset.activated.connect(self._select_render_preset)
        self.compare_preset.clicked.connect(self._compare_render_preset)
        self.brightness_rgb.toggled.connect(self._commit_edit);self.volume_mode.currentIndexChanged.connect(self._commit_edit)
        self.reverse.toggled.connect(self._commit_edit);self.positive_only.toggled.connect(self._commit_edit)
        self.show_colorbar.toggled.connect(self._colorbar_changed)
        self.live_preview.toggled.connect(self._live_toggled)
        self.range_mode.activated.connect(lambda _:self.auto_range())
        self.scalar_range.valuesChanged.connect(lambda low,high:self._range_changed(low,high,self.lifetime_low,self.lifetime_high))
        self.intensity_range.valuesChanged.connect(lambda low,high:self._range_changed(low,high,self.intensity_low,self.intensity_high))
        self.intensity_histogram.rangeChanged.connect(self._histogram_changed)
        self.intensity_histogram.autoRangeRequested.connect(self._auto_intensity_range)
        self.scalar_range.autoRequested.connect(self.auto_range)
        self._loading=False;self._enable();fit_dialog_size(self)

    def _depth_mode_changed(self,*_):
        dual=self.color_mode.currentData()=='scalar_depth'
        self.brightness_rgb.setEnabled(not dual);self.projection_method.setEnabled(not dual)
        self.depth_low.setEnabled(dual);self.depth_high.setEnabled(dual)
        if dual:
            with QtCore.QSignalBlocker(self.brightness_rgb):self.brightness_rgb.setChecked(False)
            self.projection_method.setCurrentIndex(self.projection_method.findData('brightest'))
        self._commit_edit()

    def draft_changed(self,*_):
        if self._loading:return
        self._sync_render_preset()
        self._live_timer.stop();self._pending_refresh=False
        if self.result is not None:self.status.setText('参数已更改；确认输入后自动应用。' if self.live_preview.isChecked() else '参数已更改；点击“立即刷新”应用。')
        self.export_button.setEnabled(False);self.numeric_button.setEnabled(False)

    def _commit_edit(self,*_):
        if self._loading:return
        if self.running and not self._rendering:return
        self.draft_changed()
        try:self.parameters();self._sync_controls()
        except ValueError as error:self.status.setText(str(error));return
        if self.live_preview.isChecked() and self.data is not None:self._live_timer.start(180)

    def _live_toggled(self,enabled):
        if enabled:self._commit_edit()
        else:self._live_timer.stop();self._pending_refresh=False

    def _refresh_due(self):
        if self._closed or not self.live_preview.isChecked() or self.data is None:return
        if self.host_busy():self._live_timer.start(180);return
        if self.running:self._pending_refresh=True
        else:self.apply_display()

    def _sync_controls(self):
        self._sync_render_preset()
        self.scalar_range.set_values(self._read_number(self.lifetime_low),self._read_number(self.lifetime_high))
        self.intensity_range.set_values(self._read_number(self.intensity_low),self._read_number(self.intensity_high))
        self.intensity_histogram.set_range(*self.intensity_range.values(),self._read_number(self.gamma))
        percentiles=(self._read_number(self.percentile_low),self._read_number(self.percentile_high))
        index=next((i for i in range(self.range_mode.count()) if self.range_mode.itemData(i) is not None and tuple(self.range_mode.itemData(i))==percentiles),self.range_mode.count()-1)
        blocker=QtCore.QSignalBlocker(self.range_mode);self.range_mode.setCurrentIndex(index);del blocker
        self.scalar_range.set_palette(self.palette.currentData(),self.reverse.isChecked());self.palette.set_reverse(self.reverse.isChecked())
        for field,slider in self._sliders.items():
            value=self._read_number(field);low,high=slider._domain
            slider._domain=(min(low,value),max(high,value))
            low,high=slider._domain
            blocker=QtCore.QSignalBlocker(slider);slider.setValue(round((value-low)/(high-low)*10000));del blocker

    def _slider_changed(self,field,position):
        if self._loading:return
        low,high=self._sliders[field]._domain;self._set_number(field,low+(high-low)*position/10000);self._commit_edit()

    def _range_changed(self,low,high,first,last):
        self._set_number(first,low);self._set_number(last,high);self._commit_edit()

    def _preset_changed(self,*_):
        if self._loading:return
        percentiles=self.range_mode.currentData()
        if percentiles is not None:
            self._set_number(self.percentile_low,percentiles[0]);self._set_number(self.percentile_high,percentiles[1])
        self.draft_changed()

    def _sync_render_preset(self):
        try:
            current = self.volume_mode.currentData(), self._read_number(self.gamma), self._read_number(self.opacity)
        except ValueError:
            current = None
        key = next((key for key, values in FLIM_RENDER_PRESETS.items() if values[1:] == current), None)
        with QtCore.QSignalBlocker(self.render_preset):
            self.render_preset.setCurrentIndex(self.render_preset.findData(key))

    def _select_render_preset(self, index):
        values = FLIM_RENDER_PRESETS.get(self.render_preset.itemData(index))
        if values is None:
            return
        if self.data is None or self.host_busy() or (self.running and not self._rendering):
            self._sync_render_preset()
            return
        try:
            self._preset_comparison = self.parameters()
        except ValueError:
            self._preset_comparison = dict(self.result['config']) if self.result is not None else None
        _, mode, gamma, opacity = values
        self._loading = True
        try:
            self.volume_mode.setCurrentIndex(self.volume_mode.findData(mode))
            self._set_number(self.gamma, gamma)
            self._set_number(self.opacity, opacity)
            self._preset_opacity_mode = mode
        finally:
            self._loading = False
        self._commit_edit()
        self._enable()

    def _compare_render_preset(self):
        if self._preset_comparison is None or self.data is None or self.running or self.host_busy():
            return
        previous = self._preset_comparison
        try:
            self._preset_comparison = self.parameters()
        except ValueError as error:
            self.status.setText(str(error))
            return
        mode = previous['volume_mode']
        fields = (self.intensity_low, self.intensity_high, self.lifetime_low, self.lifetime_high,
                  self.gamma, self.opacity)
        values = (*previous['intensity_range'], *previous['lifetime_range'],
                  previous['gamma'], previous['opacity'])
        self._loading = True
        try:
            self.volume_mode.setCurrentIndex(self.volume_mode.findData(mode))
            for field, value in zip(fields, values):
                self._set_number(field, value)
            self._preset_opacity_mode = mode
        finally:
            self._loading = False
        self._commit_edit()
        self.apply_display()

    def _colorbar_changed(self,visible):
        if hasattr(self.view,'set_colorbar_visible'):self.view.set_colorbar_visible(visible)
        self._commit_edit()

    def _histogram_changed(self,low,high,gamma):
        for field,value in zip((self.intensity_low,self.intensity_high,self.gamma),(low,high,gamma)):
            self._set_number(field,value)
        self._commit_edit()

    def _auto_intensity_range(self):
        if self.data is None:return
        _,white=sample_range(self.data['intensity'])
        self._range_changed(0.,max(float(white),1.),self.intensity_low,self.intensity_high)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'split'):
            orientation=QtCore.Qt.Vertical if self.width()<850 else QtCore.Qt.Horizontal
            if self.split.orientation()!=orientation:
                self.split.setOrientation(orientation)
                self.split.setSizes([120,220] if orientation==QtCore.Qt.Vertical else [350,830])

    def _enable(self):
        self.settings_widget.setEnabled(not self.running or self._rendering)
        for b in (self.open_folder,self.open_file,self.load_button):b.setEnabled(not self.running)
        self.apply_button.setEnabled(self.data is not None and not self.running)
        self.save_button.setEnabled(self.data is not None and not self.running)
        self.auto_button.setEnabled(self.data is not None and not self.running)
        self.render_preset.setEnabled(self.data is not None and (not self.running or self._rendering))
        self.compare_preset.setEnabled(self.data is not None and self._preset_comparison is not None and not self.running)
        try:current=self.result is not None and self.parameters()==self.result['config']
        except ValueError:current=False
        for b in (self.export_button,self.numeric_button):b.setEnabled(current and not self.running)

    def _read_number(self,field):
        baseline=self._number_baselines.get(field)
        value=baseline[1] if baseline and baseline[0]==field.text() else float(field.text())
        if not np.isfinite(value):raise ValueError('所有范围与参数都必须为有限数。')
        return value

    def parameters(self):
        value=self._read_number
        c=dict(color_mode=self.color_mode.currentData(),depth_range=(value(self.depth_low),value(self.depth_high)),lifetime_range=(value(self.lifetime_low),value(self.lifetime_high)),
            intensity_range=(value(self.intensity_low),value(self.intensity_high)),threshold=value(self.threshold),
            gamma=value(self.gamma),opacity=value(self.opacity),palette=self.palette.currentData(),reverse=self.reverse.isChecked(),
            z_range=(self.z_first.value()-1,self.z_last.value()),method=self.projection_method.currentData(),
            value_name=self.value_name.text(),value_unit=self.value_unit.text(),positive_only=self.positive_only.isChecked(),
            brightness_rgb=self.brightness_rgb.isChecked(),range_percentiles=(value(self.percentile_low),value(self.percentile_high)),
            volume_mode=self.volume_mode.currentData(),show_colorbar=self.show_colorbar.isChecked(),
            axis_names=(self.axis_x.text(),self.axis_y.text(),self.axis_z.text()),excluded_regions=self.excluded_regions)
        return validate_config(c,self.z_last.maximum())

    def _set_number(self,field,value):
        value=float(value);text=format(value,'.4g')
        self._number_baselines[field]=(text,value)
        field.setText(text);field.setCursorPosition(0);field.setToolTip('完整数值：'+repr(value))

    def set_pair(self,data,settings=None,*,prepared_result=None):
        from weiview.scalar.lifetime_data import _validate
        data=_validate(data)
        self._histogram_scope = None
        data['mask_frame']=self.reference_frame if data.get('time_series') else 0
        c=display_config(data,settings) if prepared_result is None else prepared_result['config']
        self.excluded_regions=c['excluded_regions']
        self.pair_config=dict(c)
        self._preset_opacity_mode = None
        self._preset_comparison = None
        self._live_timer.stop();self._pending_refresh=False;self._pending_auto_range=False;self._loading=True
        self.data=data;self.result=None;self._projection_cache=None
        self.value_name.setText(c['value_name']);self.value_unit.setText(c['value_unit']);self.positive_only.setChecked(c['positive_only'])
        self.brightness_rgb.setChecked(c['brightness_rgb'])
        self.color_mode.setCurrentIndex(self.color_mode.findData(c['color_mode']))
        self._set_number(self.depth_low,c['depth_range'][0]);self._set_number(self.depth_high,c['depth_range'][1])
        self._depth_mode_changed()
        blocker=QtCore.QSignalBlocker(self.show_colorbar);self.show_colorbar.setChecked(c['show_colorbar']);del blocker
        self._set_number(self.percentile_low,c['range_percentiles'][0]);self._set_number(self.percentile_high,c['range_percentiles'][1])
        self.volume_mode.setCurrentIndex(self.volume_mode.findData(c['volume_mode']))
        for w,name in zip((self.axis_x,self.axis_y,self.axis_z),c['axis_names']):w.setText(name)
        for w,x in zip((self.lifetime_low,self.lifetime_high,self.intensity_low,self.intensity_high,self.threshold,self.gamma,self.opacity),
            (*c['lifetime_range'],*c['intensity_range'],c['threshold'],c['gamma'],c['opacity'])):self._set_number(w,x)
        self.palette.setCurrentIndex(self.palette.findData(c['palette']));self.reverse.setChecked(c['reverse'])
        self.projection_method.setCurrentIndex(self.projection_method.findData(c['method']))
        for w in (self.z_first,self.z_last):w.setRange(1,data['intensity'].shape[0])
        self.z_first.setValue(c['z_range'][0]+1);self.z_last.setValue(c['z_range'][1]);self.parameters()
        try:low,high=auto_scalar_range(data,c['threshold'],c['positive_only'],c['range_percentiles'],regions=self.excluded_regions)
        except ValueError:low,high=c['lifetime_range']
        pad=(high-low)*.15
        self.scalar_range.set_domain(low-pad,high+pad)
        _,white=sample_range(data['intensity']);white=max(white,c['intensity_range'][1],1.)
        self.intensity_range.set_domain(min(0.,c['intensity_range'][0]),white*1.1)
        counts,edges=histogram(data['intensity'])
        self.intensity_histogram.set_counts(counts,(1.,1.,1.),edges)
        self.threshold_slider._domain=(0.,max(white,c['threshold'],1.))
        self.gamma_slider._domain=(.1,max(5.,c['gamma']))
        self._sync_controls();self._colorbar_changed(c['show_colorbar']);self._loading=False
        self.summary.setText(f'ZYX {data["intensity"].shape} · XYZ间距 '+', '.join(format(x,'.6g') for x in data['spacing'])+
            f' {data["unit"]} · {value_title(c)}')
        self.summary.setToolTip(data['lifetime_source']);self.status.setText('已读取数值；修改参数即时刷新，也可点击“立即刷新”。');self.pairChanged.emit()
        if prepared_result is not None:
            scope=tuple(c[key] for key in PROJECTION_PARAMETERS)
            self._projection_cache=(data,scope,prepared_result['projection'])
            self._present_result(prepared_result)
        self._enable()

    def auto_range(self):
        if self.data is None:return
        if self.running:
            if self._rendering:self._pending_auto_range=True
            return
        self._live_timer.stop();self._pending_refresh=False
        try:
            threshold=self._read_number(self.threshold)
            percentiles=_validate_percentiles((self._read_number(self.percentile_low),self._read_number(self.percentile_high)))
        except ValueError as error:self.status.setText(str(error));return
        if not np.isfinite(threshold) or threshold<0:self.status.setText('强度阈值需要为有限非负数。');return
        data=self.data;positive=self.positive_only.isChecked();regions=self.excluded_regions
        roi = self.lifetime_roi()
        z_range = (self.z_first.value() - 1, self.z_last.value())
        def present(bounds):
            if self.data is not data or self.lifetime_roi() != roi:return
            self._set_number(self.lifetime_low,bounds[0]);self._set_number(self.lifetime_high,bounds[1])
            self._sync_controls();self._pending_refresh=self.live_preview.isChecked()
            self.status.setText(f'有效信号 {percentiles[0]}%–{percentiles[1]}% 色阶；原始数值保留。')
        self._run('计算有效信号数值范围…',
                  lambda:auto_scalar_range(data,threshold,positive,percentiles,regions=regions,bounds=roi,z_range=z_range),present)

    @classmethod
    def prepare_first_display(cls,data,settings=None,*,cancel,progress):
        if cancel():raise InterruptedError('已取消配对。')
        progress('正在计算首张伪彩图…',0,0)
        return cls.calculate(data,display_config(data,settings))

    @staticmethod
    def calculate(data,config,*,projection=None):
        from weiview.scalar.lifetime_display import map_rgba, map_volume_rgba, project_lifetime
        from weiview.scalar.scalar_mip import mip_volume_input, mip_xy_step

        first,last=config['z_range'];shape=data['intensity'].shape
        step=max(1,math.ceil(math.sqrt((last-first)*shape[1]*shape[2]/SCALAR_PREVIEW_MAX_VOXELS)))
        kwargs={k:config[k] for k in ('lifetime_range','intensity_range','threshold','gamma','opacity','palette','reverse','positive_only')}
        kwargs['brightness_rgb']=config['brightness_rgb']
        dual=config.get('color_mode')=='scalar_depth'
        regions=config.get('excluded_regions',())
        exclusion=ScalarExclusion(shape,regions,data.get('mask_frame',0)) if regions else None
        x,y,z=data['spacing']
        rgba=map_volume_rgba(data['intensity'],data['lifetime'],config,z,step,exclusion)
        p=projection if projection is not None else project_lifetime(data['intensity'],data['lifetime'],method=config['method'],z_range=config['z_range'],threshold=config['threshold'],positive_only=config['positive_only'],exclusion=exclusion)
        if dual:
            from weiview.scalar.scalar_depth import scalar_depth_rgba
            projection_rgba=scalar_depth_rgba(p['intensity'],p['lifetime'],p['source_z']*data['spacing'][2],depth_range=config['depth_range'],**dict(kwargs,opacity=1.))
        else:projection_rgba=map_rgba(p['intensity'],p['lifetime'],**dict(kwargs,opacity=1.))
        # 2D brightness is modulated once in RGB; avoid a second alpha darkening.
        if not dual:projection_rgba[...,3]=np.where(p['valid'],255,0)
        result=dict(rgba=rgba,mip_source=(data['intensity'],data['lifetime']),spacing=(x*step,y*step,z),origin=(0,0,first*z),
            bounds=(0,(shape[2]-1)*x,0,(shape[1]-1)*y,first*z,(last-1)*z),
            projection=p,projection_rgba=projection_rgba,config=config,source_spacing=data['spacing'],unit=data['unit'],
            step_xy=step,mip_step_xy=mip_xy_step((last-first,*shape[1:])),exclusion=exclusion)
        if config['volume_mode']=='brightest':
            mip_volume_input(result)
        return result

    def _run(self,title,fn,accept):
        if self.running:return
        self.running=True;self.status.setText(title);self._enable()
        job=Job(fn);self.job=job
        def result(value):
            if not self._closed:
                try:accept(value)
                except Exception as error:self.status.setText(str(error))
        job.signals.result.connect(result)
        job.signals.error.connect(lambda text:self.status.setText(text.splitlines()[-1]) if not self._closed else None)
        job.signals.finished.connect(self._finished);self.pool.start(job)

    def _finished(self):
        self.running=False;self.job=None;self._rendering=False
        if not self._closed:
            self._enable()
            if self._pending_auto_range:
                self._pending_auto_range=False;self.auto_range()
            elif self._pending_refresh:
                self._pending_refresh=False
                if self.live_preview.isChecked():self._live_timer.start(0)
            self.jobFinished.emit()

    def choose_source(self,folder):
        if self.reference is None:return
        path=(QtWidgets.QFileDialog.getExistingDirectory(self,'选择单通道数值切片文件夹') if folder else
            QtWidgets.QFileDialog.getOpenFileName(self,'选择三维数值数据','','体数据 (*.tif *.tiff *.npy *.npz)')[0])
        if not path:return
        from weiview.scalar.lifetime_data import load_for_reference
        ref=self.reference;array=ref.volume(self.reference_frame,self.reference_channel)
        def loaded(data):
            self.set_pair(data);self._pending_refresh=self.live_preview.isChecked()
        self._run('读取数值与检查层对应…',lambda:load_for_reference(path,array,ref.spacing,ref.unit,ref.source),loaded)

    def apply_display(self):
        if self.data is None or self.running:return
        self._live_timer.stop();self._pending_refresh=False
        try:c=self.prepare_display(self.parameters())
        except ValueError as error:self.status.setText(str(error));return
        self._preset_opacity_mode = None
        if self.result is not None and all(c[key]==value for key,value in self.result['config'].items() if key!='volume_mode'):
            result=dict(self.result,config=c)
            self.view.set_display(result);self.result=result
            self.show_render_grid(result);self._enable();return
        data=self.data;projection=None
        scope=tuple(c[key] for key in PROJECTION_PARAMETERS)
        cached=self._projection_cache
        if cached is not None and cached[0] is data and cached[1]==scope:
            projection=cached[2]
        elif self.result is not None and all(c[key]==self.result['config'][key] for key in PROJECTION_PARAMETERS):
            projection=self.result['projection']
        def present(result):
            if self.data is not data:return
            self._projection_cache=(data,scope,result['projection'])
            try:current=self.parameters()
            except ValueError:return
            if any(current[key]!=value for key,value in c.items() if key!='volume_mode'):return
            if current['volume_mode']!=c['volume_mode']:
                result=dict(result,config=dict(result['config'],volume_mode=current['volume_mode']))
            self._present_result(result)
        self._rendering=True
        self._run('正在刷新伪彩…',lambda:self.calculate(data,c,projection=projection),present)

    def _present_result(self,result):
        self.view.set_display(result,reset=self.result is None);self.result=result
        draw_projection(self.figure,result);self.canvas.draw_idle()
        self.show_render_grid(result)
        self.schedule_lifetime_histogram()

    def schedule_lifetime_histogram(self):
        if not self._closed:
            self._histogram_timer.start(120)

    def refresh_lifetime_histogram(self):
        if self.data is None or self.result is None:
            return
        c = self.result['config']
        bounds = self.lifetime_roi()
        scope = (id(self.data), bounds, c['threshold'], c['positive_only'], c['z_range'], c.get('excluded_regions', ()))
        if scope == self._histogram_scope:
            return
        self._histogram_scope = scope
        values = sampled_lifetime(self.data, c['threshold'], c['positive_only'], bounds=bounds,
                                  z_range=c['z_range'], regions=c.get('excluded_regions', ()))
        if values.size:
            counts, edges = np.histogram(values.astype(float), bins=80)
        else:
            counts, edges = np.zeros(1), np.asarray(c['lifetime_range'])
        self.scalar_range.set_histogram(counts, edges)

    def show_render_grid(self,result,*,frame=None):
        mip=result['config']['volume_mode']=='brightest'
        step=result['mip_step_xy'] if mip else result['step_xy']
        label='三维 MIP' if mip else '三维预览'
        grid='原始体素' if step==1 else f'XY 步长 {step}'
        prefix=f'T {frame+1} · ' if frame is not None else ''
        self.status.setText(f'{prefix}{label} · {grid}')

    def open_session(self):
        path=QtWidgets.QFileDialog.getOpenFileName(self,'打开源路径显示设置','','显示设置与旧会话 (*.json *.npz)')[0]
        if path:
            from weiview.scalar.lifetime_data import load_bundle
            self._run('读取标量会话…',lambda:load_bundle(path),lambda pair:self.set_pair(*pair))

    def save_session(self,checked=False,*,suggested=None,enabled=True):
        if self.data is None:return
        try:c=self.parameters()
        except ValueError as error:self.status.setText(str(error));return
        from weiview.app.save_paths import choose_save_path, save_error
        path=choose_save_path(self.parentWidget() or self,'保存 FLIM 配置',suggested or Path.cwd()/'FLIM.json',
                              '显示设置 (*.json)','.json',('.json',))
        if path:
            from weiview.scalar.lifetime_data import save_reference
            data=self.data
            provenance=self.reference.spatial_provenance if self.reference is not None else None
            def write():
                try:return save_reference(path,data,c,overwrite=True,spatial_provenance=provenance,enabled=enabled)
                except OSError as error:raise OSError(save_error(path,error)) from error
            self._run('保存路径与设置…',write,lambda saved:self.status.setText('已保存路径与设置：'+str(saved)))

    def export_image(self,*,projection=False):
        if self.result is None:return
        path=QtWidgets.QFileDialog.getSaveFileName(self,'导出带色条的当前视图','','PNG (*.png)')[0]
        if not path:return
        result=self.result
        if not projection and self.tabs.currentIndex()==0:
            from PIL import Image
            pixels=self.view.capture()
            self._run('导出三维视图…',lambda:Image.fromarray(pixels).save(path),lambda _:self.status.setText('已导出三维显示图片：'+path))
        else:
            def write():
                figure=Figure(figsize=(8,7),dpi=180);FigureCanvasAgg(figure);draw_projection(figure,result);figure.savefig(path)
            self._run('导出数值投影…',write,lambda _:self.status.setText('已导出含数值色条的投影：'+path))

    def export_numeric(self):
        if self.result is None:return
        path=QtWidgets.QFileDialog.getSaveFileName(self,'导出原始分辨率投影数值','','NPZ (*.npz)')[0]
        if path:
            r=self.result
            def write():
                p=r['projection']
                with Path(path).open('xb') as f:np.savez_compressed(f,scalar=p['lifetime'],intensity=p['intensity'],valid=p['valid'],source_z=p['source_z'],metadata=json.dumps(dict(config=r['config'],spacing=r['source_spacing'],unit=r['unit'],scalar_name=r['config']['value_name'],scalar_unit=r['config']['value_unit']),ensure_ascii=False))
            self._run('保存投影数值…',write,lambda _:self.status.setText('已保存投影数值：'+path))

    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):
            if obj in self._commit_fields:self._commit_edit();return True
            elif isinstance(obj,QtWidgets.QLineEdit) and isinstance(obj.parentWidget(),QtWidgets.QAbstractSpinBox):
                obj.parentWidget().interpretText();self._commit_edit();return True
        return super().eventFilter(obj,event)

    def closeEvent(self,event):
        if self.running:
            self.status.setText('任务正在完成，结束后可关闭；当前结果保留。');event.ignore();return
        self._dispose();super().closeEvent(event)

    def _dispose(self):
        if not self._closed:
            self._closed=True;self._live_timer.stop();self._histogram_timer.stop();self._pending_refresh=False;self._pending_auto_range=False;self._projection_cache=None;self.view.close_renderer()

    def reject(self):
        if self.running:
            self.status.setText('任务正在完成，结束后可关闭；当前结果保留。');return
        self._dispose();super().reject()
