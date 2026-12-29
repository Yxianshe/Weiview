"""Nonmodal timeline editing and bounded GUI-render/worker-write animation."""
from copy import deepcopy
from collections.abc import Mapping
from math import atan2, degrees, hypot
from pathlib import Path
import shutil
from PyQt5 import QtCore,QtWidgets
from weiview.app.widgets import Job, action_button, note, spin, icon, NoWheelEdits
from weiview.app.snapshot import capture_view, captured_spatial_metadata
from weiview.animation.animation_markers import KeyframeMarkers
from weiview.animation.animation_core import camera_at, rotate_camera, FrameWriter, object_visibility


def flush_display(host):
    if host.display_timer.isActive():
        host.display_timer.stop();host.apply_display()


def capture_roi_state(host):
    if host._roi_edit_timer.isActive():
        host._roi_edits_changed(remember=True)
    return host.roi_state()


def scene_binding(host):
    d=host.dataset
    return (d,d.data,tuple(d.spacing),d.unit,tuple(d.channel_names),
            tuple((id(o),id(o.get('result')),id(o.get('result',{}).get('rows')),o['id'],o['frame'],o.get('channel'),o.get('scene_uid'),
                id(host.view.objects.get(o['id'])),id(getattr(host.view.objects.get(o['id']),'_instance_ids',None))) for o in host.objects))


def binding_current(host,binding):
    if host.dataset is None:return False
    current=scene_binding(host)
    return current[0] is binding[0] and current[1] is binding[1] and current[2:]==binding[2:]


def object_appearance(host):
    from weiview.animation.animation_materials import normalize_appearance
    from weiview.scene.object_materials import material_from_actor, default_material
    styles={}
    for obj in host.objects:
        actor=host.view.objects.get(obj['id']);prop=actor.GetProperty() if actor is not None else None
        styles[obj['scene_uid']]=dict(color=list(prop.GetDiffuseColor()) if prop else list(obj['color']),
            opacity=prop.GetOpacity() if prop else obj.get('opacity',.85 if obj['kind'] in ('surface','cells') else 1.),
            material=material_from_actor(actor) if prop else obj.get('material',default_material(obj['kind'])))
        if obj['kind'] in ('spots','surface','cells'):
            from weiview.animation.animation_coloring import effective_coloring
            styles[obj['scene_uid']]['coloring']=effective_coloring(obj,actor)
        elif obj['kind']=='external':
            from weiview.scene.external_rendering import get_external_style
            styles[obj['scene_uid']]['external_style']=get_external_style(actor) if actor is not None else obj.get('external_style')
        else:
            from weiview.scene.graph_coloring import effective_graph_coloring
            mode=effective_graph_coloring(obj,actor)
            if mode is not None:styles[obj['scene_uid']]['graph_coloring']=mode
    return normalize_appearance(styles)


def scene_pose(host):
    from weiview.animation.animation_display import normalize_channels
    flush_display(host)
    pose=dict(host.view.camera_state(),source_frame=host.current_frame,
                channels=normalize_channels(host.channels,count=host.dataset.n_channels),
                object_appearance=object_appearance(host),scene_text=host.view.scene_text.parameters(),
                visibility={str(obj['id']):bool(obj.get('visible',True)) for obj in host.objects})
    blends={obj['scene_uid']:dict(blend) for obj in host.objects
        if (blend:=getattr(host.view.objects.get(obj['id']),'_instance_palette_blend',None)) is not None}
    if blends:pose['object_palette_blends']=blends
    return pose


def apply_pose(host,pose,*,persist_object_style=True,color_context=None):
    if color_context is None:
        from weiview.animation.animation_coloring import AnimationColorContext
        with AnimationColorContext() as context:return _apply_pose(host,pose,persist_object_style,context)
    return _apply_pose(host,pose,persist_object_style,color_context)


def _apply_pose(host,pose,persist_object_style,color_context):
    from weiview.animation.animation_display import normalize_channels
    frame=int(pose.get('source_frame',host.current_frame))
    if not 0<=frame<host.dataset.n_frames:raise ValueError('关键帧的数据时间超出当前数据范围')
    channels=normalize_channels(pose['channels'],count=host.dataset.n_channels) if 'channels' in pose else None
    from weiview.animation.animation_materials import normalize_appearance
    styles=normalize_appearance(pose['object_appearance']) if 'object_appearance' in pose else {}
    from weiview.scene.scene_text_core import normalize_settings as normalize_text
    text=normalize_text(pose['scene_text']) if 'scene_text' in pose else None
    from weiview.scene.object_scalar_colors import normalize_palette_blend
    raw_blends=pose.get('object_palette_blends',{})
    if not isinstance(raw_blends,Mapping):raise ValueError('临时色带过渡须为UID映射。')
    blends={uid:normalize_palette_blend(value) for uid,value in raw_blends.items()}
    if blends and persist_object_style:raise ValueError('中间混合色带仅用于临时预览和导出；永久外观请使用关键帧端点。')
    current={obj['scene_uid']:obj for obj in host.objects}
    for uid,blend in blends.items():
        coloring=styles.get(uid,{}).get('coloring')
        if blend is None or uid not in current or coloring is None or coloring['field'] in ('uniform','id','classification'):
            raise ValueError('临时色带过渡需要当前对象的数值着色状态。')
    for obj in host.objects:
        style=styles.get(obj.get('scene_uid'))
        if style is not None and 'external_style' in style and obj['kind']!='external':raise ValueError('来源外观只能用于外部对象。')
        if style is not None and 'coloring' in style:color_context.validate(obj,style['coloring'],host.view.objects.get(obj['id']))
        if style is not None and 'graph_coloring' in style:color_context.validate_graph(obj,style['graph_coloring'],host.view.objects.get(obj['id']))
    previous_frame=host.current_frame;previous_ids=host.sections.channel_ids
    changed=channels is not None and channels!=host.channels
    host.display_timer.stop()
    if changed:host.channels[:]=channels
    host.sections.states=host.channels
    for obj in host.objects:
        if str(obj['id']) in pose.get('visibility',{}):obj['visible']=bool(pose['visibility'][str(obj['id'])])
    if host.current_frame!=frame:host.set_frame(frame,refresh_selection=False)
    host.time_slider.setValue(frame)
    if previous_frame==frame and changed:
        if previous_ids!=host.render_ids():host.render_data()
        else:
            host.view.update_transfer([host.channels[i] for i in host.render_ids()]);host.view.request_render()
        host.sections.channel_ids=host.render_ids();host.sections.refresh()
    if changed or previous_frame!=frame:
        host.channel_selected(max(0,host.channel_combo.currentIndex()),reset_thresholds=False,refresh_histogram=False)
    for key,enabled in object_visibility(host.objects,frame).items():host.view.set_object_visible(key,enabled,refresh_selection=False)
    for obj in host.objects:
        style=styles.get(obj.get('scene_uid'))
        if style is None:continue
        actor=host.view.objects.get(obj['id'])
        if obj['kind']=='external':
            from weiview.scene.external_rendering import apply_external_style, get_external_style
            from weiview.scene.external_styles import normalize_external_style
            chosen=normalize_external_style(style.get('external_style',get_external_style(actor)))
            apply_external_style(actor,chosen,color=style['color'],opacity=style['opacity'])
            if persist_object_style:obj.update(color=list(style['color']),opacity=style['opacity'],external_style=chosen)
            continue
        if actor is not None:
            if 'coloring' in style:color_context.apply(obj,actor,style['coloring'],palette_blend=blends.get(obj['scene_uid']))
            if 'graph_coloring' in style:color_context.apply_graph(obj,actor,style['graph_coloring'],style['color'])
            else:
                from weiview.scene.graph_coloring import effective_graph_coloring
                mode=effective_graph_coloring(obj,actor)
                if mode is not None:color_context.apply_graph(obj,actor,mode,style['color'])
            actor.GetProperty().SetColor(*style['color']);actor.GetProperty().SetOpacity(style['opacity'])
            if 'material' in style:
                from weiview.scene.object_materials import apply_material
                apply_material(actor,style['material'])
        if persist_object_style:obj.update(color=list(style['color']),opacity=style['opacity'])
        if persist_object_style and 'material' in style:obj['material']=dict(style['material'])
        if persist_object_style and 'coloring' in style:
            coloring=style['coloring']
            if 'color_by' in obj or coloring['field']!='uniform':obj['color_by']=coloring['field']
            if coloring['settings'] is None:obj.pop('scalar_colors',None)
            else:obj['scalar_colors']=dict(coloring['settings'])
        if persist_object_style and 'graph_coloring' in style:
            from weiview.scene.graph_coloring import persist_graph_coloring
            persist_graph_coloring(obj,style['graph_coloring'])
    host.view.selection.refresh_visibility()
    if text is not None:host.view.scene_text.configure(text)
    host.view.restore_camera(pose)
    host.parallel.blockSignals(True);host.parallel.setChecked(pose.get('parallel',False));host.parallel.blockSignals(False)


def _camera_label(key):
    """Identify a recorded view by its direction from the focal point."""
    if 'position' not in key or 'focal' not in key:
        return '当前视角'
    x, y, z = (a - b for a, b in zip(key['position'], key['focal']))
    radius = hypot(x, y, z)
    if not radius:
        return '当前视角'
    for axis, plane, component in zip('XYZ', ('YZ', 'XZ', 'XY'), (x, y, z)):
        if abs(component) >= radius * (1 - 1e-9):
            return f'{plane} 面（{"+" if component > 0 else "−"}{axis}）'
    return f'方位 {degrees(atan2(y, x)):.0f}° / 仰角 {degrees(atan2(z, hypot(x, y))):.0f}°'


class AnimationDialog(QtWidgets.QDialog):
    @staticmethod
    def _default_size(with_keys):
        return QtCore.QSize(820, 800 if with_keys else 536)

    def __init__(self,host):
        super().__init__(host);self.host=host
        self._wheel_guard=NoWheelEdits(self)
        self.closed=False;self.finished.connect(lambda *_:setattr(self,'closed',True))
        self.preview_session=None;self.finished.connect(lambda *_:self.stop_preview())
        self._preview_restored=False;self._delete_undo=None;self._restore_failure_binding=None
        self.setWindowTitle('三维动画 · 关键帧与导出')
        self.setMinimumSize(540, 440)
        self._with_keys = bool(host.keyframes)
        self.resize(self._default_size(self._with_keys))
        if host.isVisible():
            self.move(host.mapToGlobal(QtCore.QPoint(12, 72)))
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(10,10,10,10);layout.setSpacing(6)
        self.guidance = note('')
        self.guidance.setToolTip('记录相机、数据时间 T、通道、对象外观与三维文字。位置百分比决定关键帧间隔，显示变化不修改原始像素。')
        layout.addWidget(self.guidance)
        self.table=QtWidgets.QTableWidget(0,3);self.table.setHorizontalHeaderLabels(['位置 %','数据 T','视角与显示记录'])
        self.table.setAccessibleName('动画关键帧');self.table.setToolTip('选中行后可删除或按 Delete；数值框中的 Delete 只编辑数值。预览中删除会先停止并恢复场景。')
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection);self.table.setMinimumHeight(90);self.table.setMaximumHeight(160)
        self.table.setAlternatingRowColors(True);self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        header=self.table.horizontalHeader()
        for column in (0,1):header.setSectionResizeMode(column,QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2,QtWidgets.QHeaderView.Stretch);layout.addWidget(self.table,2)
        self.table.verticalHeader().hide();self.table.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.installEventFilter(self);self.table.viewport().installEventFilter(self)
        actions=QtWidgets.QGridLayout();actions.setSpacing(6);layout.addLayout(actions);self.selection_buttons=[];self.edit_buttons=[]
        for i, (title, symbol, fn) in enumerate([
                ('记录当前状态', 'diamond-plus', self.record),
                ('替换选中状态', 'replace', self.replace),
                ('预览选中', 'eye', self.preview),
                ('删除选中', 'trash-2', self.remove),
                ('撤销删除', 'undo-2', self.undo_delete)]):
            button=action_button(title, symbol);button.clicked.connect(fn);actions.addWidget(button,i//3,i%3)
            self.edit_buttons.append(button)
            if i in (1,2,3):self.selection_buttons.append(button)
            if i==3:self.delete_button=button;button.setToolTip('删除选中行；若正在预览，先停止并恢复场景。')
            if i==4:self.undo_delete_button=button;button.setToolTip('撤销最近一次删除或清空；其他关键帧编辑会结束这次撤销。')
        for column in range(3):actions.setColumnStretch(column,1)
        self.sync_toggle=action_button('同步与清空…', 'settings-2');self.sync_toggle.setCheckable(True);actions.addWidget(self.sync_toggle,1,2)
        self.table.itemSelectionChanged.connect(self.update_selection)
        body=QtWidgets.QWidget();body_layout=QtWidgets.QVBoxLayout(body);body_layout.setContentsMargins(0,0,0,0);body_layout.setSpacing(8)
        self.sync_group=QtWidgets.QGroupBox('批量操作');sync_layout=QtWidgets.QGridLayout(self.sync_group)
        for i, (title, symbol, fn) in enumerate([
                ('当前通道 → 全部帧', 'layers', self.sync_channels),
                ('当前对象外观 → 全部帧', 'palette', self.sync_objects),
                ('当前三维文字 → 全部帧', 'type', self.sync_text),
                ('清空', 'trash-2', self.clear)]):
            button=action_button(title, symbol);button.clicked.connect(fn);sync_layout.addWidget(button,i//2,i%2);self.edit_buttons.append(button)
            if i==3:self.clear_button=button
        body_layout.addWidget(self.sync_group);self.sync_group.hide()
        self.sync_toggle.toggled.connect(self.sync_group.setVisible)
        self.options_layout = QtWidgets.QBoxLayout(QtWidgets.QBoxLayout.LeftToRight)
        body_layout.addLayout(self.options_layout)
        self.motion_group = QtWidgets.QGroupBox('运动与播放')
        self.options_layout.addWidget(self.motion_group, 1)
        form=QtWidgets.QFormLayout(self.motion_group);form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows);form.setVerticalSpacing(6)
        self.mode=QtWidgets.QComboBox()
        self.mode.addItem(icon('clapperboard'), '关键帧插值', 'keyframes')
        self.mode.addItem(icon('orbit'), '围绕焦点旋转', 'rotate')
        self.mode.setCurrentIndex(0 if len(host.keyframes)>=2 else 1);form.addRow('方式',self.mode)
        self.axis=QtWidgets.QComboBox();self.axis.addItems(['Z','Y','X']);self.degrees=spin(360,-3600,3600,1)
        self.rotation_label = QtWidgets.QLabel('旋转轴 / 角度')
        rotation = QtWidgets.QHBoxLayout()
        rotation.addWidget(self.axis)
        rotation.addWidget(self.degrees)
        form.addRow(self.rotation_label, rotation)
        self.count=QtWidgets.QSpinBox();self.count.setRange(1,100000);self.count.setValue(60)
        self.fps=QtWidgets.QSpinBox();self.fps.setRange(1,120);self.fps.setValue(24)
        timing=QtWidgets.QHBoxLayout();timing.addWidget(self.count);timing.addWidget(self.fps);form.addRow('帧数 / 帧率',timing)
        self.duration=QtWidgets.QLabel();form.addRow('播放时长',self.duration)
        self.smooth=QtWidgets.QCheckBox('相机使用平滑起止过渡');form.addRow(self.smooth)
        self.animate_channels=QtWidgets.QCheckBox('关键帧包含通道显示过渡');self.animate_channels.setChecked(True);form.addRow(self.animate_channels)
        self.animate_objects=QtWidgets.QCheckBox('对象颜色、统计着色与材质过渡');self.animate_objects.setChecked(True);self.animate_objects.setToolTip('包含颜色、不透明度、材质与统计着色。同字段固定范围插值；默认字段、色带和方向在关键帧处切换，可另外开启统计色带连续过渡。');form.addRow(self.animate_objects)
        self.blend_palettes=QtWidgets.QCheckBox('统计色带连续过渡');self.blend_palettes.setToolTip('同一数值字段且两端范围模式相同时，按当前范围混合两端显示RGB；不改变统计数值。默认关闭，字段或范围模式变化仍在关键帧切换。');form.addRow(self.blend_palettes)
        self.animate_objects.toggled.connect(self.update_mode)
        self.animate_text=QtWidgets.QCheckBox('关键帧包含三维文字显示');self.animate_text.setChecked(True);self.animate_text.setToolTip('字号连续变化，开关、内容模式、显示范围和数量上限在关键帧切换。旧关键帧沿用开始状态；文字内容、所选实例及图层级保持原功能管理。');form.addRow(self.animate_text)
        interpolation=note('显示插值规则')
        interpolation.setToolTip('黑白场、Gamma、基色、不透明度及材质数值按线性／可选平滑起止过渡。对象 ID／统计／分类配色保持。光照、着色方式、实体／线框、显隐和投影在关键帧处切换，T 取最近整数。旧关键帧缺失项沿用开始时的显示。');form.addRow(interpolation)
        self.interpolation_note = interpolation
        self.output_group = QtWidgets.QGroupBox('导出设置')
        self.options_layout.addWidget(self.output_group, 1)
        form=QtWidgets.QFormLayout(self.output_group);form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows);form.setVerticalSpacing(6)
        self.width_px=QtWidgets.QSpinBox();self.height_px=QtWidgets.QSpinBox()
        for field,value in ((self.width_px,960),(self.height_px,720)):field.setRange(1,16384);field.setValue(value)
        size=QtWidgets.QHBoxLayout();size.addWidget(self.width_px, 1);size.addWidget(QtWidgets.QLabel('×'));size.addWidget(self.height_px, 1);form.addRow('尺寸 / px',size)
        self.format=QtWidgets.QComboBox()
        for label,suffix in [('GIF 动画','.gif'),('MP4 · H.264','.mp4'),('AVI · MJPEG','.avi'),('TIFF 多页帧序列','.tif'),('PNG 文件序列','.png')]:self.format.addItem(label,suffix)
        form.addRow('输出格式',self.format)
        self.color_label = QtWidgets.QLabel('视频色彩')
        self.video_color = QtWidgets.QComboBox()
        self.color_label.setBuddy(self.video_color)
        self.video_color.addItem('兼容播放 · 4:2:0', 'compatible')
        self.video_color.addItem('高保真 · 4:4:4', 'fidelity')
        self.video_color.addItem('RGB 无损', 'rgb')
        self.video_color.setToolTip('RGB 无损保存渲染画面的 8 位颜色。原始强度和寿命数据请另存项目或 TIFF。')
        self.video_color.currentIndexChanged.connect(self.update_format)
        form.addRow(self.color_label, self.video_color)
        self.loop=QtWidgets.QCheckBox('GIF 循环播放');self.loop.setChecked(True);form.addRow(self.loop)
        self.transparent=QtWidgets.QCheckBox('透明背景 · PNG / TIFF');form.addRow(self.transparent)
        self.output_hint = note('')
        form.addRow(self.output_hint)
        self.format.setToolTip('视频需 FFmpeg 且宽高为偶数；PNG 序列写入“名称_frames”新目录。')
        self.transparent.setToolTip('透明背景仅用于 PNG / TIFF。')
        self.format.currentIndexChanged.connect(self.update_format);self.transparent.toggled.connect(self.update_format)
        if not shutil.which('ffmpeg'):
            for i in (1,2):self.format.model().item(i).setEnabled(False)
        body_layout.addStretch()
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumHeight(48);scroll.setWidget(body);layout.addWidget(scroll,1);self.options_scroll=scroll
        self.sync_toggle.toggled.connect(lambda expanded:scroll.ensureWidgetVisible(self.sync_group) if expanded else None)
        footer_widget=QtWidgets.QWidget();footer_widget.setObjectName('DialogActions');footer_layout=QtWidgets.QVBoxLayout(footer_widget);footer_layout.setContentsMargins(0,4,0,0);footer_layout.setSpacing(6);layout.addWidget(footer_widget)
        timeline = QtWidgets.QGridLayout()
        timeline.setColumnStretch(0, 1)
        timeline.setVerticalSpacing(1)
        footer_layout.addLayout(timeline)
        self.marker_position = QtWidgets.QLabel()
        self.marker_position.setMinimumWidth(self.fontMetrics().horizontalAdvance('100.000%'))
        self.markers = KeyframeMarkers(self.table, self.marker_position)
        timeline.addWidget(self.markers, 0, 0)
        timeline.addWidget(self.marker_position, 0, 1)
        self.preview_slider=QtWidgets.QSlider(QtCore.Qt.Horizontal);self.preview_slider.setRange(0,self.count.value()-1);self.preview_slider.setAccessibleName('动画预览帧');timeline.addWidget(self.preview_slider, 1, 0)
        self.preview_slider.setToolTip('预览输出动画帧；不同于主窗口的数据时间 T 播放。停止后恢复场景。')
        self.preview_position = QtWidgets.QSpinBox()
        self.preview_position.setAccessibleName('转到输出帧')
        self.preview_position.setToolTip('输入帧号后按回车，暂停在对应输出帧。')
        self.preview_position.setKeyboardTracking(False)
        self.preview_position.lineEdit().textEdited.connect(self._pause_for_seek)
        self.update_preview_range()
        self.preview_position.valueChanged.connect(lambda number: self.seek_preview(number - 1))
        timeline.addWidget(self.preview_position, 1, 1)
        preview = QtWidgets.QHBoxLayout()
        preview.setSpacing(4)
        footer_layout.addLayout(preview)
        self.preview_play=action_button('播放预览', 'play');preview.addWidget(self.preview_play)
        self.preview_stop=action_button('停止并恢复', 'square');self.preview_stop.setEnabled(False);preview.addWidget(self.preview_stop)
        self.preview_stop.setToolTip('停止预览并恢复开始前的场景与视角。')
        self.preview_keep=action_button('保留视角', 'camera');self.preview_keep.setEnabled(False);preview.addWidget(self.preview_keep)
        self.preview_keep.setToolTip('结束预览并保留当前相机视角，可继续记录关键帧或导出。')
        self.preview_keep.clicked.connect(self.keep_preview_camera)
        self.preview_loop=QtWidgets.QCheckBox('预览循环');preview.addWidget(self.preview_loop)
        self.frame_buttons = []
        for title, symbol, target in (
                ('首帧', 'skip-back', lambda: 0),
                ('上一帧', 'chevron-left', lambda: self.preview_slider.value() - 1),
                ('下一帧', 'chevron-right', lambda: self.preview_slider.value() + 1),
                ('末帧', 'skip-forward', self.preview_slider.maximum)):
            button = QtWidgets.QToolButton()
            button.setIcon(icon(symbol))
            button.setIconSize(QtCore.QSize(18, 18))
            button.setToolTip(title)
            button.setAccessibleName(title)
            button.clicked.connect(lambda _, index=target: self.seek_preview(
                max(0, min(self.preview_slider.maximum(), index()))))
            self.frame_buttons.append(button)
        for i, button in enumerate(self.frame_buttons):
            preview.insertWidget(i if i < 2 else i + 1, button)
        preview.addStretch()
        self.preview_status=note('停止后恢复场景')
        self.preview_status.setTextFormat(QtCore.Qt.PlainText);footer_layout.addWidget(self.preview_status)
        self.preview_play.clicked.connect(self.toggle_preview);self.preview_stop.clicked.connect(self.stop_preview);self.preview_slider.valueChanged.connect(self.seek_preview)
        self.preview_loop.toggled.connect(lambda enabled:setattr(self.preview_session,'loop',enabled) if self.preview_session else None)
        footer=QtWidgets.QHBoxLayout();footer_layout.addLayout(footer)
        self.sample_button = action_button('查看导出小样…', 'columns-2')
        self.sample_button.setToolTip('暂停在一帧，按输出尺寸和编码设置预览成片效果。')
        self.sample_button.clicked.connect(self.show_export_sample)
        footer.addWidget(self.sample_button)
        self.export_button=action_button('导出动画…', 'video', role='primary');self.export_button.clicked.connect(self.export);footer.addWidget(self.export_button,1)
        self.export_button.setToolTip('可从暂停预览直接导出完整序列。如需采用拖动后的镜头，请先保留视角。')
        close=QtWidgets.QPushButton('关闭');close.clicked.connect(self.close);footer.addWidget(close)
        self.count.valueChanged.connect(self.update_duration);self.fps.valueChanged.connect(self.update_duration)
        self.count.valueChanged.connect(self.update_preview_range)
        self.mode.currentIndexChanged.connect(self.update_mode);self.update_mode();self.update_duration();self.update_format()
        self.normalize();self.refresh()
        self._guard_controls()
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def _guard_controls(self):
        for field in self.findChildren(QtWidgets.QWidget):
            if isinstance(field,(QtWidgets.QAbstractSpinBox,QtWidgets.QComboBox,QtWidgets.QSlider,QtWidgets.QLineEdit)):
                field.installEventFilter(self._wheel_guard);field.installEventFilter(self)
            elif isinstance(field,QtWidgets.QPushButton):field.installEventFilter(self)
            if isinstance(field,QtWidgets.QPushButton):field.setAutoDefault(False);field.setDefault(False)

    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):
            field=obj.parentWidget() if isinstance(obj,QtWidgets.QLineEdit) else obj
            if field is self.preview_position:
                # 首帧与当前帧的值可能相同，此时也要启动或暂停预览。
                previous = field.value()
                field.interpretText()
                if field.value() == previous:
                    self.seek_preview(previous - 1)
            elif isinstance(field, QtWidgets.QAbstractSpinBox) and self._idle():
                field.interpretText()
            event.accept();return True
        if (event.type()==QtCore.QEvent.KeyPress and event.key()==QtCore.Qt.Key_Delete and
                obj in (self.table,self.table.viewport()) and
                not isinstance(QtWidgets.QApplication.focusWidget(),(QtWidgets.QLineEdit,QtWidgets.QAbstractSpinBox))):
            self.remove();event.accept();return True
        return super().eventFilter(obj,event)

    def keyPressEvent(self,event):
        if event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):event.accept();return
        super().keyPressEvent(event)

    def showEvent(self,event):
        super().showEvent(event);self._guard_controls()

    def normalize(self):
        count=len(self.host.keyframes)
        for i,key in enumerate(self.host.keyframes):key.setdefault('at',i/max(1,count-1))

    def refresh(self):
        count = len(self.host.keyframes)
        self.markers.drag = None
        self.table.setRowCount(count)
        for i,key in enumerate(self.host.keyframes):
            at=spin(key['at']*100,0,100,3);self.table.setCellWidget(i,0,at)
            at.valueChanged.connect(lambda value, row=i: self._position_changed(row, value))
            source=QtWidgets.QSpinBox();source.setRange(1,self.host.dataset.n_frames);source.setValue(key.get('source_frame',self.host.current_frame)+1)
            self.table.setCellWidget(i,1,source);source.valueChanged.connect(lambda value,k=key:k.update(source_frame=value-1))
            source.valueChanged.connect(self._forget_delete)
            flags=key.get('visibility',{})
            channels=key.get('channels')
            display=f'通道 {sum(bool(c.get("visible")) for c in channels)}/{len(channels)}' if channels is not None else '通道沿用当前'
            materials=key.get('object_appearance')
            text=key.get('scene_text')
            parts = [_camera_label(key), display]
            if flags:
                parts.append(f'对象 {sum(bool(v) for v in flags.values())}/{len(flags)}')
            elif self.host.objects:
                parts.append('对象沿用当前')
            if materials:
                parts.append(f'外观 {len(materials)} 项')
            if isinstance(text, dict) and text.get('enabled') and 'font_size' in text:
                parts.append(f'文字 {text["font_size"]} px')
            summary = QtWidgets.QTableWidgetItem('   ·   '.join(parts))
            summary.setFlags(summary.flags() & ~QtCore.Qt.ItemIsEditable)
            material_note=f'材质记录 {sum("material" in style for style in materials.values())} 项；旧外观沿用当前材质。' if isinstance(materials,dict) else ''
            summary.setToolTip(summary.text()+'\n'+material_note+'在主场景调整显示，再替换选中状态。通道数量改变后可用“当前通道 → 全部帧”同步；相机、时间和对象记录保留。');self.table.setItem(i,2,summary)
        self.markers.setVisible(count > 0)
        self.marker_position.setVisible(count > 0)
        self.markers.sync()
        # 先刷新嵌套底栏，删除最后一个关键帧时立即归还标记行的高度。
        self.markers.parentWidget().layout().activate()
        self.table.setVisible(count > 0)
        if self._with_keys != bool(count):
            # Reclaim the empty table area only at the original window size.
            # Keep a user's custom dimensions and small-screen layout intact.
            if self.size() == self._default_size(self._with_keys):
                from weiview.app.screen_layout import fit_dialog_size
                self.resize(self._default_size(count))
                fit_dialog_size(self)
            self._with_keys = bool(count)
        self._marker_hint()
        self.update_selection()
        enough=count>=2;self.mode.model().item(0).setEnabled(enough)
        if not enough and self.mode.currentData()=='keyframes':self.mode.setCurrentIndex(1)
        self._guard_controls()

    def _position_changed(self, row, percent):
        self.host.keyframes[row]['at'] = percent / 100
        if self.table.currentRow() != row:
            self.table.selectRow(row)
        self.markers.sync()
        self._forget_delete()

    def update_selection(self):
        selected=bool(self._selected_rows());idle=self._idle()
        can_delete=not self.closed and not self._external_busy() and not self._restore_blocked()
        active=self.preview_session is not None and self.preview_session.state!='stopped'
        paused=active and self.preview_session.state=='paused'
        for control in (self.table,self.markers,self.motion_group):control.setEnabled(can_delete and not active)
        self.export_button.setEnabled(can_delete and (not active or paused))
        self.output_group.setEnabled(can_delete)
        self.sample_button.setEnabled(can_delete and paused)
        self.options_scroll.setEnabled(can_delete)
        for control in (self.preview_play,self.preview_slider,self.preview_position,self.preview_loop,*self.frame_buttons):control.setEnabled(can_delete)
        for button in self.edit_buttons:button.setEnabled(idle)
        for button in self.selection_buttons:button.setEnabled(idle and selected)
        self.delete_button.setEnabled(can_delete and selected)
        self.clear_button.setEnabled(can_delete and bool(self.host.keyframes))
        self.undo_delete_button.setEnabled(can_delete and self._delete_undo is not None)
        self.sync_toggle.setEnabled(can_delete)

    def _selected_rows(self):
        return sorted(index.row() for index in self.table.selectionModel().selectedRows() if 0<=index.row()<len(self.host.keyframes))

    def _external_busy(self):
        owned=self.preview_session is not None and self.preview_session.state!='stopped'
        return self.host.animation_export is not None or (self.host.busy and not owned)

    def _restore_blocked(self):
        if self._restore_failure_binding is None:return False
        if binding_current(self.host,self._restore_failure_binding):return True
        self._restore_failure_binding=None;return False

    def _idle(self):
        idle=not self.closed and not self.host.busy and self.host.animation_export is None and self.preview_session is None and not self._restore_blocked()
        pane=getattr(self.host,'scalar_workspace',None)
        return idle and (pane is None or pane.ready_for_capture())

    def _prepare_edit(self):
        if self.closed or self._external_busy() or self._restore_blocked():return False
        if self.preview_session is not None:
            self._preview_restored=False;self.stop_preview()
            if not self._preview_restored:return False
        return self._idle()

    def _forget_delete(self,*_):
        self._delete_undo=None;self.undo_delete_button.setEnabled(False)

    def record(self):
        if not self._idle():return
        keys=self.host.keyframes
        if not keys:at=0
        elif len(keys)==1:at=1 if keys[0]['at']<1 else 0
        else:
            values=sorted(k['at'] for k in keys);a,b=max(zip(values[:-1],values[1:]),key=lambda pair:pair[1]-pair[0]);at=(a+b)/2
        key=dict(scene_pose(self.host),at=at);self._forget_delete();keys.append(key);keys.sort(key=lambda k:k['at']);self.refresh();self.table.selectRow(keys.index(key))

    def replace(self):
        if not self._idle():return
        i=self.table.currentRow()
        if i<0:return
        self.host.keyframes[i]=dict(scene_pose(self.host),at=self.host.keyframes[i]['at']);self._forget_delete();self.refresh();self.table.selectRow(i)

    def preview(self):
        i=self.table.currentRow()
        if not self._prepare_edit():return
        if i>=0:
            try:
                self.host.view.navigation.stop();apply_pose(self.host,self.host.keyframes[i]);self.host.rebuild_tree()
            except ValueError as exc:self.host.error(str(exc)+'；通道数量改变时请同步当前通道到全部帧。')

    def sync_channels(self):
        if not self._idle():return
        channels=scene_pose(self.host)['channels']
        self._forget_delete()
        for key in self.host.keyframes:key['channels']=deepcopy(channels)
        self.refresh()

    def sync_objects(self):
        if not self._idle():return
        styles=object_appearance(self.host)
        self._forget_delete()
        for key in self.host.keyframes:key['object_appearance']=deepcopy(styles)
        self.refresh()

    def sync_text(self):
        if not self._idle():return
        settings=self.host.view.scene_text.parameters()
        self._forget_delete()
        for key in self.host.keyframes:key['scene_text']=dict(settings)
        self.refresh()

    def remove(self):
        rows=self._selected_rows()
        if not rows or not self._prepare_edit():return
        self._delete_rows(rows)

    def clear(self):
        rows=list(range(len(self.host.keyframes)))
        if not rows or not self._prepare_edit():return
        self._delete_rows(rows)

    def _delete_rows(self,rows):
        self._delete_undo=(scene_binding(self.host),[(i,deepcopy(self.host.keyframes[i])) for i in rows],self.mode.currentData())
        for i in reversed(rows):self.host.keyframes.pop(i)
        self.refresh()
        if self.host.keyframes:self.table.selectRow(min(rows[0],len(self.host.keyframes)-1))

    def undo_delete(self):
        if self._delete_undo is None or not self._prepare_edit():return
        binding,deleted,mode=self._delete_undo
        if not binding_current(self.host,binding):
            self._forget_delete();self.preview_status.setText('来源已改变，无法撤销旧删除。');return
        for i,key in deleted:self.host.keyframes.insert(i,key)
        self._forget_delete();self.refresh();self.mode.setCurrentIndex(self.mode.findData(mode))
        self.table.clearSelection()
        selection=self.table.selectionModel()
        for i,_ in deleted:
            selection.select(self.table.model().index(i,2),QtCore.QItemSelectionModel.Select|QtCore.QItemSelectionModel.Rows)
        selection.setCurrentIndex(self.table.model().index(deleted[-1][0],2),QtCore.QItemSelectionModel.NoUpdate)

    def _marker_hint(self):
        if self.table.rowCount() < 2:
            text = '旋转动画可直接预览。自定义镜头请在三维画布调整视角，记录至少两个关键帧。'
        elif self.mode.currentData() == 'rotate':
            text = '当前按旋转播放。选择“关键帧插值”后，拖动菱形调整转场间距。'
        else:
            text = '拖动菱形调整关键帧间距。Ctrl / Shift 可多选表格行。'
        self.guidance.setText(text)
        self.guidance.setVisible(self.height() >= 500 or self.mode.currentData() == 'rotate')

    def resizeEvent(self, event):
        super().resizeEvent(event)
        direction = QtWidgets.QBoxLayout.LeftToRight if self.width() >= 740 else QtWidgets.QBoxLayout.TopToBottom
        self.options_layout.setDirection(direction)
        compact = self.width() < 600
        self.preview_stop.setText('停止' if compact else '停止并恢复')
        self.preview_stop.setAccessibleName('停止并恢复')
        self.preview_loop.setText('循环' if compact else '预览循环')
        self._marker_hint()

    def update_mode(self,*_):
        self._marker_hint()
        enabled=self.mode.currentData()=='rotate';self.axis.setEnabled(enabled);self.degrees.setEnabled(enabled)
        for option in (self.axis, self.degrees, self.rotation_label):
            option.setVisible(enabled)
        for option in (self.animate_channels, self.animate_objects, self.blend_palettes,
                       self.animate_text, self.interpolation_note):
            option.setVisible(not enabled)
        self.animate_channels.setEnabled(not enabled)
        self.animate_objects.setEnabled(not enabled)
        self.blend_palettes.setEnabled(not enabled and self.animate_objects.isChecked())
        self.animate_text.setEnabled(not enabled)

    def update_format(self,*_):
        alpha=self.transparent.isChecked();supported=self.format.currentData() in ('.png','.tif','.tiff')
        color_hint = {
            'compatible': '适合常用播放器。相邻像素共享色度，细小伪彩可能变化。',
            'fidelity': '保留每像素的色度采样，仍有压缩损失。播放需支持 H.264 4:4:4。',
            'rgb': '逐像素保留渲染画面，文件较大。编码需 libx264rgb，播放需支持 H.264 RGB 无损。',
        }
        hints = {
            '.mp4': color_hint[self.video_color.currentData()],
            '.avi': 'MJPEG 视频需要偶数宽高。可暂停预览，检查编码后的小样。',
            '.gif': 'GIF 使用有限色表。检查伪彩细节时，建议先查看导出小样。',
            '.png': '每帧保存为一张 PNG，按顺序写入新的 _frames 文件夹。',
            '.tif': '按播放顺序将所有帧保存至一个多页 TIFF 文件。',
        }
        self.output_hint.setText(hints[self.format.currentData()])
        self.loop.setVisible(self.format.currentData() == '.gif')
        self.transparent.setVisible(supported or alpha)
        self.transparent.setEnabled(supported or alpha)
        for widget in (self.color_label, self.video_color):
            widget.setVisible(self.format.currentData() == '.mp4')
        for i in range(self.format.count()):
            suffix=self.format.itemData(i)
            enabled=(not alpha or suffix in ('.png','.tif','.tiff')) and (suffix not in ('.mp4','.avi') or bool(shutil.which('ffmpeg')))
            self.format.model().item(i).setEnabled(enabled)

    def update_duration(self,*_):self.duration.setText(f'{self.count.value()/self.fps.value():.3f} s')

    def _start_preview(self,index,playing):
        if not self._idle():return
        try:
            from weiview.animation.animation_preview import AnimationPreview
            session=AnimationPreview(self.host,count=self.count.value(),fps=self.fps.value(),mode=self.mode.currentData(),axis=self.axis.currentText().lower(),degrees=self.degrees.value(),smooth=self.smooth.isChecked(),animate_channels=self.animate_channels.isChecked(),animate_objects=self.animate_objects.isChecked(),blend_palettes=self.blend_palettes.isChecked(),animate_text=self.animate_text.isChecked(),loop=self.preview_loop.isChecked())
            self.preview_session=session;session.stateChanged.connect(self._preview_state);session.positionChanged.connect(self._preview_position);session.failed.connect(self._preview_failed)
            session.finished.connect(lambda restored:self._preview_finished(session,restored));session.start(index=index,playing=playing)
        except (ValueError,TypeError,OverflowError) as exc:
            self.stop_preview();self.preview_status.setText(str(exc))

    def _preview_state(self,state):
        active=state!='stopped';external=self._external_busy()
        self.setEnabled(not external);self.update_selection()
        self.preview_stop.setEnabled(active and not external);self.preview_play.setText('暂停' if state=='playing' else '继续播放' if active else '播放预览')
        self.preview_keep.setEnabled(state=='paused' and not external)
        if state=='paused':self.preview_status.setText('已暂停，可拖动画布调整视角。')
        elif state=='playing':self.preview_status.setText('拖动画布可暂停并调整视角。')
        self.preview_play.setIcon(icon('pause' if state=='playing' else 'play'))

    def _pause_for_seek(self):
        # 手动输入期间，播放时钟不能覆盖尚未提交的帧号。
        if self.preview_session is not None:
            self.preview_session.pause()

    def _preview_position(self,index,count):
        block=QtCore.QSignalBlocker(self.preview_slider);self.preview_slider.setValue(index);del block
        with QtCore.QSignalBlocker(self.preview_position):
            self.preview_position.setValue(index + 1)

    def update_preview_range(self,*_):
        if self.preview_session is not None:return
        block=QtCore.QSignalBlocker(self.preview_slider);self.preview_slider.setRange(0,self.count.value()-1);self.preview_slider.setValue(0);del block
        with QtCore.QSignalBlocker(self.preview_position):
            self.preview_position.setRange(1, self.count.value())
            self.preview_position.setSuffix(f' / {self.count.value()}')
            self.preview_position.setValue(1)

    def _preview_finished(self,session,restored):
        if self.preview_session is session:
            self.preview_session=None;self._preview_restored=restored
            self._restore_failure_binding=session.binding if not restored and binding_current(self.host,session.binding) else None
        session.deleteLater();self._preview_state('stopped');self.update_preview_range()
        self.preview_status.setText('恢复场景失败；请确认场景后关闭并重新打开动画编辑器。' if self._restore_blocked() else
                                   '预览结束，场景已恢复。' if restored else '来源已改变，旧预览停止。')

    def _preview_failed(self,message):
        if self._restore_blocked():message+='；请确认场景后关闭并重新打开动画编辑器。'
        self.preview_status.setText(message)

    def toggle_preview(self):
        if self.closed or self._external_busy():return
        if self.preview_session:
            if self.preview_session.state=='playing':self.preview_session.pause()
            else:self.preview_session.play()
        else:self._start_preview(0,True)

    def seek_preview(self,value):
        if self.closed or self._external_busy():return
        index=value
        if self.preview_session:self.preview_session.seek(index)
        else:self._start_preview(index,False)

    def stop_preview(self):
        if self.preview_session and not self._external_busy():self.preview_session.stop()

    def keep_preview_camera(self):
        if self.preview_session and self.preview_session.state=='paused' and not self._external_busy():
            self.preview_session.stop(keep_camera=True)
            if self._preview_restored:self.preview_status.setText('已保留当前视角。')

    def settings(self):
        settings=dict(count=self.count.value(),fps=self.fps.value(),width=self.width_px.value(),height=self.height_px.value(),
            mode=self.mode.currentData(),axis=self.axis.currentText().lower(),degrees=self.degrees.value(),smooth=self.smooth.isChecked(),loop=self.loop.isChecked(),
            animate_channels=self.animate_channels.isChecked(),animate_objects=self.animate_objects.isChecked(),blend_palettes=self.blend_palettes.isChecked(),animate_text=self.animate_text.isChecked(),transparent=self.transparent.isChecked())
        if settings['mode']=='keyframes':
            camera_at(self.host.keyframes,0)
            if settings['animate_channels']:
                from weiview.animation.animation_display import channels_at
                channels_at(self.host.keyframes,0,self.host.channels)
            if settings['animate_objects']:
                from weiview.animation.animation_materials import MaterialTimeline
                MaterialTimeline(self.host.keyframes,object_appearance(self.host))
            if settings['animate_text']:
                from weiview.animation.animation_text import TextTimeline
                TextTimeline(self.host.keyframes,self.host.view.scene_text.parameters())
        suffix=self.format.currentData()
        settings['high_fidelity_color'] = suffix == '.mp4' and self.video_color.currentData() == 'fidelity'
        settings['lossless_rgb'] = suffix == '.mp4' and self.video_color.currentData() == 'rgb'
        if settings['transparent'] and suffix not in ('.png','.tif','.tiff'):raise ValueError('透明背景只支持 PNG / TIFF')
        if suffix in ('.mp4','.avi') and (settings['width']%2 or settings['height']%2):raise ValueError('MP4 / AVI 像素宽高必须为偶数')
        if suffix=='.gif' and settings['fps']>100:raise ValueError('GIF 帧率不能超过 100')
        return settings

    def show_export_sample(self):
        session = self.preview_session
        if not self.sample_button.isEnabled() or not session.current():
            return
        from weiview.animation.animation_sample import AnimationExportSample

        try:
            settings = self.settings()
            view = self.host.view
            view.navigation.stop()
            saved = view.camera_state()
            try:
                view.restore_camera(session.sequence.at(session.index))
                view._settled()
                pixels = capture_view(view, settings['width'], settings['height'], settings['transparent'])
            finally:
                view.restore_camera(saved)
        except (ValueError, RuntimeError) as error:
            self.preview_status.setText(str(error))
            return
        sample = AnimationExportSample(self, session.index + 1, pixels, self.format.currentData(),
                                       settings['fps'], settings['high_fidelity_color'], settings['lossless_rgb'])
        sample.open()

    def export(self):
        preview = self.preview_session
        def ready():
            if preview is None:
                return self._idle()
            return (not self.closed and not self._external_busy() and not self._restore_blocked()
                    and self.preview_session is preview and preview.state == 'paused' and preview.current())

        def display_binding():
            pane = self.host.scalar_workspace
            return (self.host.channel_combo.currentIndex(), self.host.view.legend.visible,
                    deepcopy(pane.binding_record()) if pane is not None else None)

        if not ready():
            return
        try:
            self.host.view.navigation.stop();settings=self.settings();pose=scene_pose(self.host)
            binding=scene_binding(self.host);keys=deepcopy(self.host.keyframes)
            roi = capture_roi_state(self.host)
            appearance=deepcopy(self.host.view.scene_appearance);render_mode=self.host.view.mode
            display = display_binding()
            index = preview.index if preview is not None else None
        except ValueError as error:
            self.host.error(str(error))
            return
        suffix=self.format.currentData()
        from weiview.app.save_paths import choose_save_path
        path=choose_save_path(self,'导出三维动画',self.host.save_destination('animation'+suffix),
                              f'动画 (*{suffix})',suffix,(suffix,))
        if not path or self.closed or self._external_busy():
            return
        try:
            if (not ready() or (preview is not None and preview.index != index)
                    or not binding_current(self.host,binding) or self.host.keyframes!=keys
                    or self.settings()!=settings or self.format.currentData()!=suffix or scene_pose(self.host)!=pose
                    or self.host.view.scene_appearance!=appearance or self.host.view.mode!=render_mode
                    or self.host.roi_state() != roi or display_binding() != display):
                raise ValueError('来源、预览帧、ROI、关键帧或显示设置已改变，请重新导出。')
        except ValueError as error:
            if preview is not None and self.preview_session is preview:
                self.preview_status.setText(str(error))
            else:
                self.host.error(str(error))
            return
        if self._prepare_edit():
            self.accept()
            self.host.export_animation(path, **settings)


class AnimationExport(QtCore.QObject):
    def __init__(self,host,path,count=60,*,width=960,height=720,fps=24,mode=None,axis='z',degrees=360,smooth=False,loop=True,animate_channels=True,animate_objects=True,blend_palettes=False,animate_text=True,transparent=False,high_fidelity_color=False,lossless_rgb=False):
        super().__init__(host);self.host=host;self.path=Path(path)
        pane=getattr(host,'scalar_workspace',None)
        if pane is not None and not pane.ready_for_capture():raise ValueError('伪彩参数尚未完成刷新，请完成后再导出动画。')
        if not isinstance(animate_channels,bool) or not isinstance(animate_objects,bool) or not isinstance(transparent,bool):raise ValueError('动画与透明选项必须为布尔值')
        if transparent and self.path.suffix.lower() not in ('.png','.tif','.tiff'):raise ValueError('透明背景只支持 PNG / TIFF')
        self.saved=scene_pose(host);self.playing=host.play_timer.isActive();self.play_interval=host.play_timer.interval()
        self.roi = capture_roi_state(host)
        self.roi_drawing=host.sections.roi_drawing
        self.scene_selection=host.view.selection.selection()
        self.binding=scene_binding(host)
        self.display_state=dict(initial_scene=deepcopy(self.saved),channels=deepcopy(host.channels),render_mode=host.view.mode,
                                scene_appearance=deepcopy(host.view.scene_appearance))
        grid = host.view.volume_grid_info()
        if grid is not None:
            self.display_state['display_grid'] = grid
        if pane is not None:
            flim = pane.animation_metadata()
            if flim is not None:
                self.display_state['flim'] = flim
        # Task controls hide the interactive handles while the volume crop remains active.
        self.display_state.update(deepcopy(captured_spatial_metadata(host.dataset, self.roi, handles_visible=False)))
        selected=host.selected_object();self.selected_id=selected['id'] if selected else None
        self.keys=deepcopy(host.keyframes);mode=mode or ('keyframes' if len(self.keys)>=2 else 'rotate')
        if mode not in ('keyframes','rotate'):raise ValueError('无效的动画方式')
        if mode=='keyframes' and animate_objects:
            from weiview.animation.animation_coloring import validate_keyframe_colorings
            validate_keyframe_colorings(host.objects,self.keys)
        self.options=dict(count=count,width=width,height=height,fps=fps,mode=mode,axis=axis,degrees=degrees,smooth=smooth,loop=loop,animate_channels=animate_channels,animate_objects=animate_objects,blend_palettes=blend_palettes,animate_text=animate_text,transparent=transparent,high_fidelity_color=high_fidelity_color,lossless_rgb=lossless_rgb)
        from weiview.animation.animation_coloring import AnimationColorContext
        self.color_context=AnimationColorContext()
        from weiview.animation.animation_sequence import AnimationSequence, SEQUENCE_FIELDS
        self.sequence=AnimationSequence(self.keys,self.saved,**{key:self.options[key] for key in SEQUENCE_FIELDS})
        self.camera_timeline=self.sequence.camera_timeline;self.channel_timeline=self.sequence.channel_timeline;self.material_timeline=self.sequence.material_timeline
        self.index=0;self.max_in_flight=0;self.in_flight=0;self.writer=None;self.cancelled=False;self.completed=False;self.error=None
        self.phase='init';self.job=None;self.result=None
        self.pool=QtCore.QThreadPool(self);self.pool.setMaxThreadCount(1)
        self.timer=QtCore.QTimer(self);self.timer.setSingleShot(True);self.timer.timeout.connect(self.capture_next)
        self.progress=QtWidgets.QProgressDialog('正在准备动画输出…','取消导出',0,count,host)
        self.progress.setWindowTitle('动画导出');self.progress.setWindowModality(QtCore.Qt.WindowModal)
        self.progress.setMinimumDuration(0);self.progress.setAutoClose(False);self.progress.setAutoReset(False)
        self.progress.canceled.connect(self.cancel)

    def start(self):
        h=self.host;h.busy=True;h.stop_time_playback();h.set_job_controls(False);h.progress.show()
        h.view.navigation.stop();h.view._settled();self.progress.show()
        o=self.options
        self.launch(lambda:FrameWriter(self.path,o['width'],o['height'],o['count'],o['fps'],loop=o['loop'],transparent=o['transparent'],
                                      high_fidelity_color=o['high_fidelity_color'],lossless_rgb=o['lossless_rgb']),'init')

    def source_current(self):
        return (binding_current(self.host, self.binding) and self.host.roi_state() == self.roi
                and self.host.view.scene_appearance == self.display_state['scene_appearance']
                and self.host.view.mode == self.display_state['render_mode'])

    def launch(self,fn,phase):
        self.phase=phase;self.result=None;self.job=Job(fn)
        self.job.signals.result.connect(self.accept_result);self.job.signals.error.connect(self.failed);self.job.signals.finished.connect(self.work_finished)
        self.pool.start(self.job)

    @QtCore.pyqtSlot(object)
    def accept_result(self,value):self.result=value

    @QtCore.pyqtSlot(str)
    def failed(self,message):self.error=message.rstrip()+f'\n动画导出失败，目标：{self.path}。{message.strip().splitlines()[-1]}'

    @QtCore.pyqtSlot()
    def work_finished(self):
        phase=self.phase;self.job=None
        if phase!='commit' and not self.source_current():self.cancelled=True
        if phase=='init' and self.result is not None:self.writer=self.result
        if phase=='write':self.in_flight-=1
        if phase=='abort':self.finish(False);return
        if phase=='commit':
            if self.error:self.launch(self.writer.abort,'abort')
            else:self.finish(True)
            return
        if self.error or self.cancelled:
            if self.writer:self.launch(self.writer.abort,'abort')
            else:self.finish(False)
        elif phase=='finish':
            self.progress.setLabelText('正在提交完成的动画…');self.progress.setCancelButton(None)
            source=self.binding[0]
            metadata=dict(self.display_state,options=self.options,keyframes=self.keys,source=source.source,spacing=self.binding[2],
                          unit=self.binding[3],display_step=self.host.view.step)
            self.launch(lambda:self.writer.commit(metadata),'commit')
        elif self.index>=self.options['count']:
            self.progress.setLabelText('正在完成编码…');self.launch(self.writer.finish,'finish')
        else:self.timer.start(1)

    @QtCore.pyqtSlot()
    def capture_next(self):
        if not self.source_current():self.cancelled=True
        if self.error or self.cancelled:
            self.launch(self.writer.abort,'abort');return
        try:
            o=self.options;i=self.index
            pose=self.sequence.at(i)
            apply_pose(self.host,pose,persist_object_style=False,color_context=self.color_context);self.host.view._settled();self.host.view.render_timer.stop()
            pixels=capture_view(self.host.view,o['width'],o['height'],o['transparent'])
            self.index+=1;self.in_flight+=1;self.max_in_flight=max(self.max_in_flight,self.in_flight)
            self.progress.setLabelText(f'渲染 / 写出 {self.index} / {o["count"]}');self.progress.setValue(self.index)
            self.launch(lambda:self.writer.write(pixels),'write')
        except Exception as e:
            self.error=str(e);self.launch(self.writer.abort,'abort')

    @QtCore.pyqtSlot()
    def cancel(self):
        if self.cancelled or self.phase in ('done','commit'):return
        self.cancelled=True
        self.host.statusBar().showMessage('正在取消动画导出，等待清理临时输出并恢复场景…',12000)
        if self.writer:self.writer.interrupt()

    def finish(self,success):
        self.phase='done';self.completed=bool(success);self.timer.stop()
        h=self.host;current=not getattr(h,'_window_closed',False) and binding_current(h,self.binding);restored=False;restore_error=False
        try:
            if current:
                apply_pose(h,self.saved,persist_object_style=False,color_context=self.color_context);h.view._settled();h.rebuild_tree(self.selected_id);restored=True
        except Exception as exc:
            restore_error=True;self.error=(self.error+'；' if self.error else '')+'恢复场景失败：'+str(exc)
        finally:self.color_context.close()
        h.busy=False;h.animation_export=None;h.set_job_controls(True);h.progress.hide()
        if restored:
            h.view.selection.set_selection(self.scene_selection,emit=True)
            if h.pages.currentWidget() is h.sections:h.sections.set_roi_drawing(self.roi_drawing)
        self.progress.hide();self.progress.deleteLater()
        if self.playing and restored:h.play_timer.start(self.play_interval);h.play.setIcon(icon('pause'))
        if self.error and (not self.cancelled or restore_error):h.error(self.error)
        else:h.statusBar().showMessage('动画导出完成' if success else ('动画导出已取消，场景已恢复' if restored else '来源已改变，旧动画已取消；保留当前场景'),12000)
        self.deleteLater()
