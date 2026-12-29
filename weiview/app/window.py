"""维观科研图像工作站。Microscopy workspace and scientific analysis tools."""
from collections import Counter
from pathlib import Path
import csv
import copy
import json
import time
from uuid import uuid4
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from weiview import __version__
from weiview.data_io.data import VolumeDataset, load_dataset, save_dataset, load_project, sample_range, histogram
from weiview.analysis import analysis
from weiview.rendering.rendering import VolumeView, COLORS, color_instances
from weiview.rendering.render_modes import DEFAULT_RENDER_MODE
from weiview.filaments.filament_io import ARRAY_KEYS as FILAMENT_ARRAY_KEYS, RECORD_KEYS as FILAMENT_RECORD_KEYS
from weiview.filaments.filament_io import OPTIONAL_ARRAY_KEYS as FILAMENT_OPTIONAL_ARRAY_KEYS, OPTIONAL_RECORD_KEYS as FILAMENT_OPTIONAL_RECORD_KEYS
from weiview.filaments.filament_io import SEED_ARRAY_KEYS as FILAMENT_SEED_ARRAY_KEYS
from weiview.filaments.filament_io import SPINE_ARRAY_KEYS as FILAMENT_SPINE_ARRAY_KEYS
from weiview.scene.external_host import ExternalObjectsMixin
from weiview.analysis.creation_preview import CreationPreviewMixin, OBJECT_KINDS
from weiview.scene.scene_management import SceneManagementMixin
from weiview.surfaces.surface_mesh import is_mesh_result
from weiview.app.widgets import icon, heading, note, spin, settings_card, Sections, Job, action_button

ROOT = Path(__file__).resolve().parents[2]
KINDS = [('spots','斑点 · Spots','spots'),('surface','表面 · Surfaces','surface'),
         ('cells','细胞 · Cells','cells'),('filaments','丝状结构 · Filaments','filaments'),
         ('coloc','共定位 · Coloc','blend'),('process','图像处理 · Image Proc','sliders-horizontal'),
         ('crop','空间裁剪 · ROI','roi'),('tracks','轨迹 · Tracks','orbit')]


class MainWindow(ExternalObjectsMixin,CreationPreviewMixin,SceneManagementMixin,QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f'维观  Weiview  {__version__}  |  科研图像与三维分析工作站')
        from weiview.app.identity import app_icon
        self.setWindowIcon(app_icon())
        self.resize(1460,930)
        self.setMinimumSize(840,540)
        self.dataset = None
        self.saved_regions = ()
        self.original = None
        self.channels = []
        self.objects = []
        self._next_scene_id=1
        self._pending_creation=None
        self._creation_preview_actor=None
        self._creation_preview_key=None
        self.object_history = {}
        self.object_dialog = None
        self.navigation_dialog = None
        self.lifetime_dialog = None
        self.scalar_workspace = None
        self.external_dialog = None
        self.external_manipulator=None
        self.light_manipulator=None
        self.label_dialog = None
        self.surface_cut_dialog = None
        self.classification_dialog = None
        self.mask_channel_dialog = None
        self.flatfield_dialog = None
        self.flatfield_parameters = None
        self.image_process_dialog = None
        self.resample_preview = None
        self.image_process_parameters = None
        self.measured_psf_dialog = None
        self.measured_psf_parameters = None
        self._window_closed = False
        self.measurement_records = []
        self.measurement_dialog = None
        self._next_measurement_id = 1
        self._measurement_undo = None
        self.mask_channel_records = []
        self.classification_profiles = {}
        self.classification_enabled_kinds = set()
        self.threshold_dialog = None
        self.spot_dialog = None
        self.spot_edit_dialog = None
        self.spot_recenter_dialog = None
        self._selection_sync = False
        self._inspected_object_uid = None
        self.agent_dock=None
        self._statistics_object_id = None
        self._statistics_level = None
        self._statistics_id_to_row = {}
        self._instance_id_cache = {}
        self._statistics_reset_stack = []
        self._statistics_view_revision = 0
        self.pixel_dialog = None
        self.cell_dialog = None
        self.filament_dialog = None
        self.track_dialog = None
        self.coloc_dialog = None
        self.coloc_records = []
        self.relation_dialog = None
        self.spot_coloc_dialog = None
        self.relation_records = []
        self.contact_dialog = None
        self.contact_records = []
        self.vantage_dialog = None
        self.vantage_records = []
        self.pipeline_dialog = None
        self.stitch_dialog = None
        self.converter_dialog = None
        self.stitch_records = []
        self.batch_history_dialogs = []
        self._arena_config_loaded = False
        self._arena_split_sizes = None
        self.tracking_cancel = None
        self.rows = []
        self.current_frame = 0
        self.busy = False
        self.job = None
        self.open_operation = None
        self.project_path = None
        self._project_checkpoint = None
        self._project_objects_file = None
        from weiview.app.edit_history import EditHistory
        self.edit_history = EditHistory(self)
        self.keyframes = []
        self.animation_editor=None
        self.animation_export=None
        self.clip_enabled = False
        self._building = False
        self._display_channel = None
        self._opacity_mode = DEFAULT_RENDER_MODE
        self._opacity_dirty = False
        self._histogram_binding = None
        self.volume_transfer_dialog = None
        self._dataset_actions = []
        self._workspace_view = '3d'
        self.started = time.perf_counter()
        self.pool = QtCore.QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.play_timer = QtCore.QTimer(self)
        self.play_timer.timeout.connect(self.next_frame)
        self._build_menu()
        self._build_tools()
        self._build_workspace()
        self._build_status()
        self.edit_history.refresh()
        self.update_time_controls()
        self.display_timer = QtCore.QTimer(self)
        self.display_timer.setSingleShot(True)
        self.display_timer.timeout.connect(self.apply_display)
        self.pages.currentChanged.connect(self._display_view_changed)
        self.setAcceptDrops(True)
        self.settings = QtCore.QSettings('Weiview','Weiview')
        self.arena_browser.set_history_store(self.settings)
        self.arena_browser.recentOpenRequested.connect(self.open_recent_source)
        from weiview.library.arena_host import ArenaSession
        self.arena_session=ArenaSession(self)
        from weiview.app.theme import theme_events
        theme_events().changed.connect(self.refresh_appearance)
        self.refresh_appearance()
        self.inertia_action.setChecked(self.settings.value('inertial_rotation',True,type=bool))
        geometry=self.settings.value('geometry')
        if geometry:self.restoreGeometry(geometry)

    def _action(self,menu,text,fn,shortcut=None,ico=None,*,requires_data=False):
        a=QtWidgets.QAction(icon(ico) if ico else QtGui.QIcon(),text,self)
        a.triggered.connect(fn)
        if shortcut:
            from weiview.app.shortcuts import bind_shortcut
            bind_shortcut(a, shortcut)
        if requires_data:
            self._dataset_actions.append(a);a.setEnabled(self.dataset is not None)
        menu.addAction(a)
        return a

    def _build_menu(self):
        file=self.menuBar().addMenu('文件')
        self.open_volume_action=self._action(file,'打开体数据…',self.open_file,'open','folder-open')
        self._action(file,'导入图像文件夹…',self.open_folder,'folder','folder-stack')
        self.flim_action = self._action(file, 'FLIM模式…', self.open_lifetime, 'flim', 'flim')
        from weiview.scalar.scalar_time_import import open_time_folders
        self.flim_time_action=self._action(file,'FLIM · 配对时间文件夹…',lambda:open_time_folders(self),'flim_time','folder-time')
        self._action(file,'文件转换 · 多序列 / IMS…',self.open_converter,ico='file-down')
        self._action(file,'打开内置快速示例',self.open_sample)
        self._action(file,'打开完整细胞数据',self.open_full_sample)
        self._action(file,'打开项目…',self.open_project,'project','layers')
        self._action(file,'导入分析对象 / 场景…',self.import_analysis_objects,ico='folder-open',requires_data=True)
        self._action(file,'导入斑点 / 轨迹坐标表…',self.import_coordinate_table,ico='folder-open',requires_data=True)
        self._action(file,'导入神经形态 SWC…',self.import_swc,ico='filaments',requires_data=True)
        self._action(file,'导入细胞组合 bundle…',lambda:self.import_cell_bundle(),ico='folder-open')
        file.addSeparator()
        self.save_project_action=self._action(file,'保存项目',self.save_current_project,'save','save',requires_data=True)
        self._action(file,'项目另存为…',self.save_project_as,'save_as','save',requires_data=True)
        self._action(file,'导出完整体数据…',self.export_data,'export_data','file-down',requires_data=True)
        self._action(file,'导出 ROI 体数据…',lambda:self.export_data(roi_only=True),'export_roi','roi',requires_data=True)
        self._action(file,'导出统计表…',self.export_csv,'export_csv',requires_data=True)
        geometry_action=self._action(file,'导出所选几何对象…',self.export_geometry,ico='file-down',requires_data=True)
        geometry_action.setToolTip('在场景树用 Ctrl 或 Shift 多选表面、细胞、外部模型或文件夹。导出包含所选范围内的隐藏对象和其他时间帧。完整材质、纹理和统计可保存在维观工程中。')
        self.blender_export_action=self._action(file,'导出到 Blender…',self.export_blender_scene,ico='file-down',requires_data=True)
        self.blender_export_action.setToolTip('将可见表面、细胞、丝状管体、材质、相机和启用的光源导出到 GLB。\nBlender 导入后选用 Weiview Camera，按导出提示设置输出尺寸。')
        self._action(file,'导出神经形态 SWC…',self.export_swc,ico='filaments',requires_data=True)
        self._action(file,'导出细胞组合 bundle…',lambda:self.export_cell_bundle(),ico='file-down',requires_data=True)
        self.snapshot_action=self._action(file,'导出当前视图快照…',self.snapshot,'snapshot','camera',requires_data=True)
        self._action(file,'复制当前视图到剪贴板…',lambda:self.export_snapshot(to_clipboard=True),'copy_view',requires_data=True)
        self.animation_action=self._action(file,'三维动画与导出…',self.animation_dialog,'animation','clapperboard',requires_data=True)
        edit=self.menuBar().addMenu('编辑')
        self.undo_action=self._action(edit,'撤销',self.undo_process,'undo','undo-2')
        self.redo_action=self._action(edit,'重做',lambda:self.edit_history.step(forward=True),'redo','redo-2')
        edit.addSeparator()
        self.clear_roi_action=self._action(edit,'清除 ROI',self.clear_roi,'clear_roi','roi-clear')
        self.clear_roi_action.setToolTip('清除 ROI 选框并恢复完整图像（' + self.clear_roi_action.shortcut().toString() + '）')
        self.clear_flim_mask_action=self._action(edit,'清除当前帧 FLIM 遮罩',lambda:self.scalar_workspace.clear_frame_mask(),ico='x')
        view=self.menuBar().addMenu('视图')
        self.home_action = self._action(view, '返回主页', self.show_home, 'home')
        self.view_actions = {}
        for label, mode, glyph in [('三维视图', '3d', 'volume'), ('切片', 'slice', 'section-slice'),
                                    ('正交截面', 'section', 'section-ortho')]:
            self.view_actions[mode] = self._action(view, label, lambda checked=False, m=mode: self.set_view(m),
                                                   mode, glyph, requires_data=True)
        self.stats_action = self._action(view, '统计视图', self.show_statistics, 'stats', 'statistics', requires_data=True)
        self.arena_action = self._action(view, '图像库', self.show_arena, 'arena', 'library-images')
        self.gallery_action = self._action(view, '科研画廊', self.open_figure_gallery, 'gallery', 'palette')
        view.addSeparator()
        planes=view.addMenu('单切片方向')
        self.slice_plane_group=QtWidgets.QActionGroup(self);self.slice_plane_group.setExclusive(True)
        self.slice_plane_actions={}
        for plane in ('XY','XZ','YZ'):
            action=self._action(planes,plane,lambda checked=False,p=plane:self.show_slice_plane(p),plane,'view-'+plane.lower(),requires_data=True)
            action.setCheckable(True);self.slice_plane_group.addAction(action);self.slice_plane_actions[plane]=action
        planes.aboutToShow.connect(self.refresh_slice_plane_menu)
        self._action(view,'显示调整…',self.show_display_controls,'display','sliders-horizontal',requires_data=True)
        self.auto_range_all_action=self._action(view,'全部通道自动色阶',self.auto_range_all,'auto_range',requires_data=True)
        self._action(view,'标尺工具',self.toggle_ruler,'ruler','ruler',requires_data=True)
        self._action(view,'切片测量记录…',self.open_measurements,'measurements','ruler',requires_data=True)
        self.slice_roi_action = self._action(view, '矩形选区 / 切片 ROI', self.toggle_slice_roi,
                                             'slice_roi', 'roi', requires_data=True)
        self.regions_action = self._action(view, 'ROI 列表…', self.open_regions,
                                           ico='table', requires_data=True)
        self.roi_action=self._action(view,'三维 ROI 拖拽框',self.set_roi_visible,ico='roi',requires_data=True)
        self.roi_action.setCheckable(True)
        self._action(view,'三维相机设置…',self.configure_camera,ico='camera',requires_data=True)
        self._action(view,'对象材质与光照…',self.configure_object_material,ico='sun',requires_data=True)
        self._action(view,'光源设置…',self.configure_scene_lights,ico='sun',requires_data=True)
        self.light_handles_action=QtWidgets.QAction('显示光源操作手柄',self)
        self.light_handles_action.setCheckable(True);self.light_handles_action.setChecked(True)
        self.light_handles_action.setToolTip('选择场景树中的光源，在点选模式拖锥体／线改方向、拖圆柱改强度；松开提交，Esc取消。')
        self.light_handles_action.toggled.connect(self.toggle_light_handles);view.addAction(self.light_handles_action)
        self._action(view,'对象统计着色…',self.configure_object_scalar_colors,ico='palette',requires_data=True)
        self._action(view,'三维文字标记…',self.configure_scene_text,ico='eye',requires_data=True)
        self._action(view,'外部对象…',lambda:self.import_external(),ico='box',requires_data=True)
        self._action(view,'外部对象设置…',self.edit_external,ico='box',requires_data=True)
        self._action(view,'斑点显示直径…',self.configure_spot_display,ico='spots',requires_data=True)
        rotation=view.addMenu('旋转中心')
        self.rotation_center_action=self._action(rotation,'以当前选区为旋转中心',self.set_rotation_center_from_selection,requires_data=True)
        self.rotation_center_coordinates_action=self._action(rotation,'旋转中心坐标…',self.configure_rotation_center,requires_data=True)
        self.rotation_center_reset_action=self._action(rotation,'恢复随相机焦点旋转',self.reset_rotation_center,requires_data=True)
        self.rotation_center_reset_action.setCheckable(True)
        rotation.aboutToShow.connect(self.refresh_rotation_center_menu)
        self.navigation_action=self._action(view,'导航窗口',self.toggle_navigation,'navigation','scan',requires_data=True)
        self.navigation_action.setCheckable(True)
        self._action(view,'适应窗口',self.fit_current,'fit','focus',requires_data=True)
        self._action(view,'重置相机',lambda:self.fit_current(True),'reset','view-reset',requires_data=True)
        self._action(view,'全屏',self.fullscreen,'fullscreen','maximize')
        self._action(view,'适应当前屏幕',lambda:self.adapt_to_screen(True),'screen')
        from weiview.app.theme import THEME_OPTIONS
        appearance=view.addMenu('主题')
        self.theme_group=QtWidgets.QActionGroup(self);self.theme_group.setExclusive(True);self.theme_actions={}
        for theme_id,label in THEME_OPTIONS.items():
            action=QtWidgets.QAction(label,self);action.setCheckable(True);action.setData(theme_id)
            self.theme_group.addAction(action);appearance.addAction(action);self.theme_actions[theme_id]=action
            action.triggered.connect(lambda checked=False,key=theme_id:self.set_appearance(key))
        self.inertia_action=QtWidgets.QAction('惯性旋转（快速拖动后延续）',self)
        self.inertia_action.setCheckable(True);self.inertia_action.setChecked(True)
        self.inertia_action.toggled.connect(lambda enabled:self.view.navigation.set_enabled(enabled))
        view.addAction(self.inertia_action)
        analyze=self.menuBar().addMenu('分析')
        self.analysis_menu=analyze;analyze.setEnabled(False)
        for kind,label,ico in KINDS:
            fn=self.open_image_processing if kind=='process' else lambda checked=False,k=kind:self.choose_analysis(k)
            action = self._action(analyze, label, fn, 'process' if kind == 'process' else None, ico, requires_data=True)
            if kind=='process':self.image_process_action=action
        self._action(analyze,'平场校正 · 参考图…',self.open_flatfield,ico='sliders-horizontal')
        self._action(analyze,'实测 PSF 反卷积…',self.open_measured_psf,ico='scan',requires_data=True)
        self._action(analyze,'细胞组合 · 胞体 / 核 / 囊泡…',lambda:self.open_cell_workflow(),ico='cells')
        self._action(analyze,'Filaments · 路径/分支编辑…',lambda:self.open_filament_editor(),ico='filaments')
        self._action(analyze,'Tracks · 新建 / 编辑观察点与谱系…',lambda:self.open_track_editor(),ico='orbit')
        self.coloc_action=self._action(analyze,'共定位 · 选区、阈值与结果通道…',self.open_coloc,'coloc','blend',requires_data=True)
        self._action(analyze,'对象关系 · 距离、重叠与接触…',lambda:self.open_relations(),ico='network')
        self._action(analyze,'斑点共定位 · 两组 / 三组…',lambda:self.open_spot_colocalization(),ico='blend')
        self._action(analyze,'表面时序关系…',lambda:self.open_contact_analysis(),ico='orbit')
        self._action(analyze,'Spots 邻近 Filaments…',self.open_filament_proximity,ico='filaments')
        self._action(analyze,'掩膜 / 距离变换通道…',self.open_mask_channel,ico='layers')
        self.vantage_action=self._action(analyze,'Vantage · 多维 / 时间 / 空间统计…',lambda:self.open_vantage(),
                                         'vantage','chart-scatter',requires_data=True)
        self._action(analyze,'前景 / 背景训练分割…',lambda:self.open_pixel_classifier(),ico='scan')
        self._action(analyze,'三维交互切割表面…',lambda:self.open_surface_cut(),ico='scissors')
        self._action(analyze,'对象分类 / 标签分组…',lambda:self.open_classifications(),ico='filter')
        self._action(analyze,'计算体素形态统计',self.calculate_voxel_morphology,ico='statistics',requires_data=True)
        self._action(analyze,'计算当前预览',self.preview_analysis,'preview')
        self._action(analyze,'保存分析参数…',self.save_parameters)
        self._action(analyze,'载入分析参数…',self.load_parameters)
        data=self.menuBar().addMenu('数据')
        self._action(data,'图像属性…',self.show_image_properties,'properties','circle-help',requires_data=True)
        self._action(data,'体素尺寸与单位…',self.calibrate,requires_data=True)
        self.resample_action=self._action(data,'三维重采样…',self.open_resample,requires_data=True)
        self.add_channels_action=self._action(data,'添加通道…',self.open_add_channels,'add_channels',requires_data=True)
        self.delete_channels_action=self._action(data,'删除通道…',self.open_delete_channels,'delete_channels',requires_data=True)
        from weiview.time.time_host import open_add_time, open_time_selection, open_time_information
        self.time_information_action=self._action(data,'时间信息…',lambda:open_time_information(self),requires_data=True)
        self.add_time_action=self._action(data,'添加时间点…',lambda:open_add_time(self),requires_data=True)
        self.delete_time_action=self._action(data,'删除时间点…',lambda:open_time_selection(self,'delete'),requires_data=True)
        self.crop_time_action=self._action(data,'裁剪时间范围…',lambda:open_time_selection(self,'crop'),requires_data=True)
        self.resample_time_action=self._action(data,'时间重采样…',lambda:open_time_selection(self,'resample'),requires_data=True)
        self._action(data,'导入分割标签…',self.import_labels,requires_data=True)
        self._action(data,'批量分析文件夹…',self.batch,requires_data=True)
        self._action(data,'组合批处理与历史…',self.open_batch_pipeline,ico='layout-grid')
        self._action(data,'图像拼接 · Stitcher…',self.open_stitcher,ico='layout-grid')
        helpmenu=self.menuBar().addMenu('帮助')
        from weiview.app.shortcuts import show_shortcuts
        self.shortcuts_action = self._action(helpmenu, '快捷工具与快捷键…', lambda: show_shortcuts(self),
                                             'shortcuts', 'circle-help')
        self._action(helpmenu,'操作说明与复现范围',self.show_help,'help','circle-help')
        self.agent_action=self._action(helpmenu,'Agent 助手',self.toggle_agent,'agent','agent-chat')
        self.agent_action.setCheckable(True)
        self._action(helpmenu,'打开项目目录',lambda:QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(ROOT))))

    def _tool(self,bar,text,ico,fn,checkable=False):
        button=QtWidgets.QToolButton()
        button.setText(text)
        if ico:button.setIcon(icon(ico))
        button.setIconSize(QtCore.QSize(20,20))
        button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        button.setMinimumSize(48,36)
        button.setObjectName('CommandButton')
        button.setCheckable(checkable)
        button.setProperty('navigation',checkable)
        button.setToolTip(text);button.setAccessibleName(text)
        if fn is not None:button.clicked.connect(fn)
        bar.addWidget(button)
        return button

    def _command_tool(self,bar,action,text):
        action.setIconText(text)
        button=self._tool(bar,text,None,None)
        button.setDefaultAction(action)
        return button

    def _build_tools(self):
        from weiview.app.command_bar import ResponsiveCommandBar
        bar=ResponsiveCommandBar('主工具栏')
        bar.setObjectName('CommandBar')
        bar.setMovable(False)
        self.addToolBar(bar)
        # Match the series application's leading brand, before workspace navigation.
        self.brand_header=QtWidgets.QPushButton()
        self.brand_header.setCheckable(True);self.brand_header.setAutoDefault(False)
        self.brand_header.setAccessibleName('返回主页');self.brand_header.setToolTip(self.home_action.toolTip() + '，保留当前数据与场景')
        self.brand_header.clicked.connect(self.show_home)
        self.brand_header.setObjectName('brandHeader')
        self.brand_header.setText('维观 · Weiview')
        self.brand_header.setIcon(self.windowIcon());self.brand_header.setIconSize(QtCore.QSize(32,32))
        self.brand_header.setSizePolicy(QtWidgets.QSizePolicy.Fixed,QtWidgets.QSizePolicy.Preferred)
        bar.addWidget(self.brand_header)
        bar.addSeparator()
        self.arena_button=self._tool(bar,'图像库','library-images',self.show_arena,checkable=True)
        self.surpass_button=self._tool(bar,'三维工作区','volume',self.return_to_workspace,checkable=True)
        self.surpass_button.setToolTip('返回工作区并保留当前视图。Ctrl+1 切换到三维视图。')
        self.stats_button=self._tool(bar,'统计视图','statistics',self.show_statistics,checkable=True)
        self.arena_button.setToolTip(self.arena_action.toolTip())
        self.stats_button.setToolTip(self.stats_action.toolTip())
        self._workspace_buttons=dict(home=self.brand_header,arena=self.arena_button,surpass=self.surpass_button,stats=self.stats_button)
        self._workspace_group=QtWidgets.QButtonGroup(self)
        for button in self._workspace_buttons.values():self._workspace_group.addButton(button)
        self.brand_header.setChecked(True)
        gallery_tool = self._command_tool(bar, self.gallery_action, '科研画廊')
        self._command_tool(bar,self.vantage_action,'Vantage')
        bar.addSeparator()
        for action in (self.undo_action,self.redo_action,self.clear_roi_action):
            button=self._command_tool(bar,action,action.text())
            button.setObjectName('EditCommandButton')
            button.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)
            button.setMinimumSize(36,36)
        bar.addSeparator()
        open_tool=self._command_tool(bar,self.open_volume_action,'打开')
        save_tool=self._command_tool(bar,self.save_project_action,'保存')
        slice_tool=self._command_tool(bar,self.view_actions['slice'],'切片')
        section_tool=self._command_tool(bar,self.view_actions['section'],'正交截面')
        bar.addSeparator()
        process_tool=self._command_tool(bar,self.image_process_action,'图像处理')
        coloc_tool=self._command_tool(bar,self.coloc_action,'共定位')
        animation_tool=self._command_tool(bar,self.animation_action,'动画')
        snapshot_tool=self._command_tool(bar,self.snapshot_action,'快照')
        self.agent_action.setToolTip('打开 / 关闭 ' + self.agent_action.toolTip())
        self.agent_button=self._command_tool(bar,self.agent_action,'Agent')
        spacer=QtWidgets.QWidget();spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Preferred)
        bar.addWidget(spacer)
        bar.bind_commands(self.brand_header,bar.findChildren(QtWidgets.QToolButton,'CommandButton'),
                          label_groups=(
                              ('navigation', (self.arena_button, self.surpass_button, self.stats_button)),
                              ('core', (gallery_tool, open_tool, save_tool)),
                              ('views', (slice_tool, section_tool)),
                              ('analysis', (process_tool, coloc_tool)),
                              ('capture', (animation_tool, snapshot_tool)),
                          ))

    def set_appearance(self,theme_id):
        from weiview.app.theme import apply_theme, THEME_OPTIONS
        apply_theme(QtWidgets.QApplication.instance(),theme_id,persist=True,settings=self.settings)
        self.statusBar().showMessage('主题已切换：'+THEME_OPTIONS[theme_id],6000)

    def refresh_appearance(self):
        from weiview.app.theme import current_theme
        for key,action in self.theme_actions.items():action.setChecked(key==current_theme())

    def _build_workspace(self):
        self.splitter=QtWidgets.QSplitter()
        self.setCentralWidget(self.splitter)
        left=QtWidgets.QWidget();left.setObjectName('InspectorPanel');self.scene_sidebar=left
        ll=QtWidgets.QVBoxLayout(left);ll.setContentsMargins(0,0,0,0);ll.setSpacing(2)
        left.setMinimumWidth(316)
        left.setMaximumWidth(440)
        self.left_split=QtWidgets.QSplitter(QtCore.Qt.Vertical)
        from weiview.scene.scene_tree import ScenePanel, SceneTree
        tree_panel=ScenePanel()
        tl=QtWidgets.QVBoxLayout(tree_panel);tl.setContentsMargins(0,0,0,0);tl.setSpacing(0)
        tl.addWidget(tree_panel.title)
        scene_tools=QtWidgets.QFrame();scene_tools.setObjectName('SceneTools')
        row=QtWidgets.QHBoxLayout(scene_tools);row.setContentsMargins(8,4,8,4);row.setSpacing(4)
        for kind,label,ico in KINDS[:4]:
            b=QtWidgets.QToolButton();b.setIcon(icon(ico));b.setToolTip('创建'+label);b.setAccessibleName(label)
            b.setIconSize(QtCore.QSize(22,22));b.clicked.connect(lambda checked=False,k=kind:self.choose_analysis(k));row.addWidget(b)
        self.scene_flim_button=QtWidgets.QToolButton();self.scene_flim_button.setIcon(self.flim_action.icon())
        self.scene_flim_button.setIconSize(QtCore.QSize(22,22))
        self.scene_flim_button.setText('FLIM模式');self.scene_flim_button.setAccessibleName('FLIM模式')
        self.scene_flim_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.scene_flim_button.setToolTip(self.flim_action.toolTip() + '\n从场景数据列表选择强度和寿命，使用三维标量伪彩渲染。')
        self.scene_flim_button.clicked.connect(self.open_lifetime);row.addWidget(self.scene_flim_button)
        row.addStretch()
        b=QtWidgets.QToolButton();b.setIcon(icon('trash-2'));b.setToolTip('移除选中的体积、FLIM 来源或分析对象');b.clicked.connect(self.remove_selected);row.addWidget(b)
        tl.addWidget(scene_tools)
        self.tree=SceneTree();self.tree.setObjectName('SceneTree')
        self.tree.setAccessibleName('场景与对象')
        self.tree.setIndentation(17)
        self.tree.colorRequested.connect(self.choose_channel_color)
        self.tree.setHeaderHidden(True);self.tree.setMinimumHeight(56)
        self.tree.itemChanged.connect(self.tree_changed)
        self.tree.itemSelectionChanged.connect(self.object_selected)
        self.tree.itemActivated.connect(self.open_volume_item)
        tl.addWidget(self.tree)
        self.build_scene_management(tl)
        self.left_split.addWidget(tree_panel)
        self.editor_tabs=QtWidgets.QTabWidget();self.editor_tabs.setObjectName('InspectorTabs')
        self.editor_tabs.addTab(self._display_panel(),'显示')
        self.editor_tabs.addTab(self._analysis_panel(),'创建 / 编辑')
        self.editor_tabs.addTab(self._object_panel(),'对象')
        self.left_split.addWidget(self.editor_tabs)
        self.left_split.setSizes([340,480])
        self.left_split.setHandleWidth(7)
        self.left_split.setChildrenCollapsible(False)
        ll.addWidget(self.left_split)
        self.splitter.addWidget(left)
        right=QtWidgets.QWidget()
        rl=QtWidgets.QVBoxLayout(right);rl.setContentsMargins(0,0,0,0);rl.setSpacing(0)
        self.dataset_label=heading('三维工作区  /  Surpass',elide=True)
        self.dataset_label.setObjectName('DatasetHeading')
        self.view_header=QtWidgets.QWidget();self.view_header.setObjectName('DatasetHeader');header=QtWidgets.QHBoxLayout(self.view_header);header.setContentsMargins(0,0,8,0)
        header.addWidget(self.dataset_label,1)
        rl.addWidget(self.view_header)
        viewrow=QtWidgets.QHBoxLayout();viewrow.setSpacing(0)
        self.pages=QtWidgets.QStackedWidget()
        self.pages.currentChanged.connect(self.external_view_changed)
        self.view=VolumeView()
        self.view.volumeGridChanged.connect(self._volume_grid_changed)
        self._roi_drag_position=None
        self.view.roi.boundsChanged.connect(self._preview_roi_bounds)
        self.view.roi.boundsCommitted.connect(self._record_roi_bounds)
        self.view.roi.interactionStarted.connect(self._capture_roi_drag_position)
        self.view.roi.visibilityChanged.connect(self._roi_visibility_changed)
        self.sections=Sections()
        self.sections.roiDrawn.connect(self._apply_slice_roi)
        self.sections.roiDrawingChanged.connect(self._sync_slice_roi_button)
        self.slice_roi_button=QtWidgets.QToolButton()
        self.slice_roi_button.setText('矩形选区');self.slice_roi_button.setIcon(self.slice_roi_action.icon())
        self.slice_roi_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.slice_roi_button.setCheckable(True)
        self.slice_roi_button.setToolTip(self.slice_roi_action.toolTip() + '\n在切片上左键拖动，松开后仅显示选区。第三条轴沿用当前 ROI 范围，可在正交截面补选。')
        self.slice_roi_button.toggled.connect(self._set_slice_roi_drawing)
        header.addWidget(self.slice_roi_button)
        self.slice_clear_roi_button=QtWidgets.QToolButton()
        self.slice_clear_roi_button.setDefaultAction(self.clear_roi_action)
        self.slice_clear_roi_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        header.addWidget(self.slice_clear_roi_button)
        self.regions_button = QtWidgets.QToolButton()
        self.regions_button.setDefaultAction(self.regions_action)
        self.regions_button.setToolTip('ROI 列表 · 添加、移除或应用当前体积的选区')
        header.addWidget(self.regions_button)
        self.regions_button.hide()
        self.slice_roi_button.hide();self.slice_clear_roi_button.hide()
        self.sections.cursorChanged.connect(self.refresh_navigation)
        self.sections.measured.connect(lambda d:self.statusBar().showMessage(f'测量距离：{d:.5g} {self.dataset.unit}',10000))
        self.sections.measurementCreated.connect(self.record_measurement)
        self.pages.addWidget(self.view);self.pages.addWidget(self.sections)
        self.empty=self._empty_page();self.pages.addWidget(self.empty)
        self.arena=self._arena_page();self.pages.addWidget(self.arena)
        self.empty.bind_recents(self.arena_browser)
        self.stats=self._stats_page();self.pages.addWidget(self.stats)
        self.pages.setCurrentWidget(self.empty)
        viewrow.addWidget(self.pages,1)
        camera=QtWidgets.QWidget();camera.setObjectName('ViewTools');camera.setFixedWidth(42);self.camera_tools=camera
        cl=QtWidgets.QVBoxLayout(camera);cl.setContentsMargins(3,6,3,6);cl.setSpacing(5)
        self.scene_mode=QtWidgets.QToolButton()
        self.scene_mode.setIconSize(QtCore.QSize(22,22));self.scene_mode.setFixedSize(34,34)
        self.scene_mode.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.scene_mode.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.scene_mode.setStyleSheet('QToolButton::menu-indicator { image: none; width: 0px; }')
        mode_menu=QtWidgets.QMenu(self.scene_mode)
        mode_group=QtWidgets.QActionGroup(mode_menu)
        self.scene_mode_actions={}
        for label,key,glyph in [('导航','navigate','move-3d'),('点选','point','crosshair'),('圆选','circle','circle-dot')]:
            action=mode_menu.addAction(icon(glyph),label)
            action.setData(glyph)
            action.setCheckable(True)
            action.triggered.connect(lambda checked=False,mode=key:self.view.selection.set_mode(mode))
            mode_group.addAction(action)
            self.scene_mode_actions[key]=action
        self.scene_mode.setMenu(mode_menu)
        cl.addWidget(self.scene_mode)
        self.plane_tools = {}
        for name,ico,callback in [('适应窗口','focus',lambda:self.fit_current()),('重置相机','view-reset',lambda:self.fit_current(True)),
                                  ('XY 视角','view-xy',lambda:self.orient_workspace('XY')),('XZ 视角','view-xz',lambda:self.orient_workspace('XZ')),
                                  ('YZ 视角','view-yz',lambda:self.orient_workspace('YZ')),('ROI 选框','roi',self.toggle_view_roi),
                                  ('标尺','ruler',self.toggle_ruler),('全屏','maximize',self.fullscreen)]:
            b=QtWidgets.QToolButton();b.setIcon(icon(ico));b.setToolTip(name);b.setAccessibleName(name)
            if name.endswith(' 视角'):
                self.plane_tools[name[:2]] = b
            elif name=='适应窗口':b.setToolTip('适应当前视图 · F：让当前图像完整居中显示')
            elif name=='重置相机':b.setToolTip('重置视图 / Reset Zoom · R：截面恢复缩放和平移，三维恢复默认相机')
            elif name=='ROI 选框':
                self.view_roi_button=b
                b.setCheckable(True)
                b.setToolTip('ROI 选框：拖动六面手柄调整范围，中心手柄平移。')
            b.setIconSize(QtCore.QSize(22,22));b.setFixedSize(34,34);b.clicked.connect(callback);cl.addWidget(b)
        cl.addStretch()
        viewrow.addWidget(camera)
        rl.addLayout(viewrow,1)
        self.progress=QtWidgets.QProgressBar();self.progress.setRange(0,0);self.progress.hide()
        rl.addWidget(self.progress)
        self.time_controls=QtWidgets.QWidget();self.time_controls.setObjectName('TimelineBar')
        footer=QtWidgets.QHBoxLayout(self.time_controls);footer.setContentsMargins(9,5,9,5)
        self.play=QtWidgets.QToolButton();self.play.setIcon(icon('play'));self.play.clicked.connect(self.toggle_play)
        self.play.setToolTip('播放 / 暂停时间序列。伪彩计算完成后继续播放。')
        self.play.setAccessibleName('播放或暂停时间序列')
        footer.addWidget(self.play)
        from weiview.time.time_controls import FrameSlider
        self.time_slider=FrameSlider();self.time_slider.setRange(0,0);self.time_slider.frameRequested.connect(self.set_frame)
        self.time_slider.previewRequested.connect(self.preview_frame)
        self.time_slider.setToolTip('时间帧（T）');self.time_slider.setAccessibleName('时间帧')
        footer.addWidget(self.time_slider,1)
        self.time_label=QtWidgets.QLabel('T  1 / 1');footer.addWidget(self.time_label)
        from weiview.app.widgets import ElidedHeading
        self.voxel_label=ElidedHeading('')
        self.voxel_label.setAlignment(QtCore.Qt.AlignCenter)
        footer.addWidget(self.voxel_label,1)
        self.sections.sectionRefreshed.connect(self._update_voxel_readout)
        fit=action_button('适应', 'maximize');fit.clicked.connect(self.fit_current);footer.addWidget(fit)
        self.parallel=QtWidgets.QCheckBox('正交相机');self.parallel.toggled.connect(self.view.set_parallel);footer.addWidget(self.parallel)
        self.colorbar_toggle=QtWidgets.QCheckBox('色条');self.colorbar_toggle.setAccessibleName('显示色条')
        self.colorbar_toggle.setToolTip('显示或隐藏当前标量或所选强度通道的色条；截图和动画同步使用。')
        self.colorbar_toggle.toggled.connect(self.view.set_colorbar_visible);footer.addWidget(self.colorbar_toggle)
        self.quality=QtWidgets.QCheckBox('自适应分辨率');self.quality.setChecked(True);self.quality.toggled.connect(self.view.set_optimized)
        self.quality.setToolTip('按实测帧耗时调整交互采样，停止后恢复清晰显示；分析仍使用完整数据。');footer.addWidget(self.quality)
        rl.addWidget(self.time_controls)
        self.splitter.addWidget(right)
        self.splitter.setSizes([360,1100]);self.splitter.setChildrenCollapsible(False)
        self.view.frameRendered.connect(self.rendered)
        self.view.picked.connect(self.add_manual_spot)
        from weiview.spots.spot_size_wheel import SpotSizeWheel
        self._manual_spot_wheel=SpotSizeWheel(self.view.vtk_widget,self.adjust_manual_spot_size,self.manual_spot_size_enabled)
        self.view.selection.selectionChanged.connect(self.scene_selection_changed)
        self.view.selection.modeChanged.connect(self._scene_mode_changed)
        self.view.selection.set_mode('point')
        self.view.vtk_widget.setToolTip('1 点选，2 圆选，Esc 返回点选并停止惯性；仅在三维视口内生效。\n'
            '点选 / 圆选：Ctrl 加选，Alt 减选；图结构可在对象页切换选择层级。\n'
            '左键拖动旋转，右键平移，滚轮缩放；圆选时 Ctrl+滚轮调圆选半径。\n'
            '点选下手动添加斑点：Ctrl+滚轮调物理直径，Shift+点击添加；有当前斑点对象时加入该组。')
        self.set_workspace_active('home')
        self._arena_split_sizes=[360,1100]

    def _scroll(self,body):
        body.setObjectName('InspectorBody')
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(body);return scroll

    def _settings_card(self,title):
        return settings_card(title)

    def _display_panel(self):
        from weiview.app.channel_controls import channel_panel
        self.display_tabs = QtWidgets.QTabWidget()
        self.display_tabs.setObjectName('DisplayTabs')
        self.display_tabs.addTab(self._scroll(channel_panel(self)), '直方图')
        render_card,render_layout=self._settings_card('渲染方式')
        self.show_volume_button = action_button('重新显示体数据', 'layers')
        self.show_volume_button.setToolTip('保留场景对象，并按原来的通道设置显示图像。')
        self.show_volume_button.clicked.connect(self._show_volume)
        self.show_volume_button.hide()
        render_layout.addWidget(self.show_volume_button)
        from weiview.rendering.render_modes import RENDER_MODES, RENDER_MODE_LABELS
        self.render_combo=QtWidgets.QComboBox()
        for label,mode in zip(RENDER_MODE_LABELS,RENDER_MODES):self.render_combo.addItem(label,mode)
        self.render_combo.currentIndexChanged.connect(lambda i:self.set_render_mode(self.render_combo.itemData(i)) if i>=0 else None);render_layout.addWidget(self.render_combo)
        self.render_combo.setToolTip('MIP：最大强度；Blend：透明合成；Normal Shading：梯度光照。\nShadow：实验性体内阴影，可能明显变暗且更慢；拖动时暂用普通光照预览，停止后恢复阴影。\n日常旋转建议普通光照＋均衡；精细适合停下观察或导出。')
        self.volume_preset_button = action_button('体渲染预设…', 'volume')
        self.volume_preset_button.setToolTip('选择普通体数据的渲染预设，可预览和微调光照、阴影参数。')
        self.volume_preset_button.setEnabled(False)
        self.volume_preset_button.clicked.connect(self.configure_volume_preset)
        render_layout.addWidget(self.volume_preset_button)
        self.volume_transfer_button=action_button('体不透明度曲线…', 'chart-spline')
        self.volume_transfer_button.setToolTip('当前通道、当前体渲染模式的曲线；Blend可使用Peak。只改变显示，先预览再应用。')
        self.volume_transfer_button.setEnabled(False)
        self.volume_transfer_button.clicked.connect(self.configure_volume_transfer);render_layout.addWidget(self.volume_transfer_button)
        self.volume_quality=QtWidgets.QComboBox();self.volume_quality.setAccessibleName('体渲染质量')
        for label,key in [('快速','fast'),('均衡','balanced'),('精细','fine')]:self.volume_quality.addItem(label,key)
        self.volume_quality.setCurrentIndex(1)
        self.volume_quality.setToolTip('普通体数据按通道数和像素类型分配纹理。快速和均衡使用 96 MB，精细使用 192 MiB。\n超出预算时可框选 ROI，松手后优先显示区域内的原始体素。')
        self.volume_grid_hint = note('')
        self.volume_grid_hint.hide()
        render_layout.addWidget(self.volume_grid_hint)
        self.scene_light_intensity=spin(1,0,5,2);self.scene_light_intensity.setAccessibleName('场景光源强度')
        self.scene_light_intensity.setToolTip('相机随动光源强度；在光照体渲染和有光照的表面上生效。场景树中可开关光源。')
        self.scene_frame_style=QtWidgets.QComboBox();self.scene_frame_style.setAccessibleName('边框样式')
        for label,key in [('外框','box'),('刻度与单位','ticks'),('刻度与网格','grid')]:self.scene_frame_style.addItem(label,key)
        self.scene_frame_style.setToolTip('刻度表示原始数据的体素中心坐标和当前物理单位；网格位于远侧，显示降采样不改变边框范围。')
        self.scene_background=QtWidgets.QComboBox();self.scene_background.setAccessibleName('三维场景背景')
        self.scene_background.addItem('深色渐变','gradient');self.scene_background.addItem('纯黑','black')
        from weiview.scene.scene_appearance import LABEL_SHADING, SCENE_RENDERING_MODES
        self.scene_rendering=QtWidgets.QComboBox();self.scene_rendering.setAccessibleName('场景渲染')
        for key,label in SCENE_RENDERING_MODES:self.scene_rendering.addItem(label,key)
        self.scene_rendering.setToolTip('结构增强按深度叠加半透明表面，在默认光照下使用随相机转动的主光与补光。\n也支持与透明或光照体渲染叠加，适合观察组织外壳与内部结构。')
        form=QtWidgets.QFormLayout();form.addRow('场景渲染',self.scene_rendering)
        self.label_shading = QtWidgets.QComboBox()
        self.label_shading.setAccessibleName('标签表面着色')
        for key, label in LABEL_SHADING:
            self.label_shading.addItem(label, key)
        self.label_shading.setToolTip('调整标签生成的表面和细胞如何受光。保留原网格、对象编号和测量结果。\n手工构建的曲面和外部模型保留自身法线。')
        form.addRow('标签表面', self.label_shading)
        self.surface_shadow = QtWidgets.QCheckBox('接触阴影')
        self.surface_shadow_size = spin(8., 1., 20., 1)
        self.surface_shadow_size.setSuffix(' %')
        self.surface_shadow_size.setAccessibleName('接触阴影半径占数据对角线的百分比')
        for control in (self.surface_shadow, self.surface_shadow_size):
            control.setToolTip('在不透明表面的接触处和凹陷处添加阴影。半径按完整数据的物理对角线计算。\n拖动和显示体数据时暂停。只影响画面，不能据此判断真实接触。')
            control.hide()
        self.surface_shadow.toggled.connect(self.scene_display_edited)
        self.surface_shadow_size.valueChanged.connect(self.scene_display_edited)
        form.addRow(self.surface_shadow, self.surface_shadow_size)
        form.addRow('渲染质量',self.volume_quality);form.addRow('光源强度',self.scene_light_intensity)
        self.volume_controls = (self.render_combo, self.volume_preset_button, self.volume_transfer_button,
                                self.volume_quality, form.labelForField(self.volume_quality))
        form.addRow('边框样式',self.scene_frame_style)
        form.addRow('背景',self.scene_background)
        render_layout.addLayout(form)
        self.scene_light_settings_button=action_button('光源设置…', 'sun')
        self.scene_light_settings_button.setToolTip('可添加、删除和配置光源。场景树选中光源后，点选模式可直接拖动三维手柄；Esc取消。')
        self.scene_light_settings_button.clicked.connect(self.configure_scene_lights);render_layout.addWidget(self.scene_light_settings_button)
        for widget in (self.scene_rendering,self.label_shading,self.volume_quality,self.scene_frame_style,self.scene_background):widget.currentIndexChanged.connect(self.scene_display_edited)
        self.scene_light_intensity.valueChanged.connect(lambda *_:self.scene_display_edited(light_changed=True))
        from weiview.app.widgets import NoWheelEdits
        self._scene_no_wheel=NoWheelEdits(self)
        self.surface_shadow_size.installEventFilter(self._scene_no_wheel)
        self.surface_shadow_size.lineEdit().installEventFilter(self._scene_no_wheel)
        for widget in (self.render_combo,self.scene_rendering,self.label_shading,self.volume_quality,self.scene_light_intensity,self.scene_light_intensity.lineEdit(),self.scene_frame_style,self.scene_background):widget.installEventFilter(self._scene_no_wheel)
        render_layout.addStretch()
        self.display_tabs.addTab(self._scroll(render_card), '三维渲染')
        data_card,data_layout=self._settings_card('数据属性')
        cal=action_button('体素尺寸与单位…', 'ruler');cal.clicked.connect(self.calibrate);data_layout.addWidget(cal)
        self.metadata=note('未加载数据');self.metadata.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse);data_layout.addWidget(self.metadata)
        self.coloc_record_button=action_button('查看此通道的共定位统计…', 'blend');self.coloc_record_button.clicked.connect(self.open_coloc);self.coloc_record_button.hide();data_layout.addWidget(self.coloc_record_button)
        data_layout.addStretch()
        self.display_tabs.addTab(self._scroll(data_card), '标定与属性')
        for w in (self.low,self.high,self.gamma):w.valueChanged.connect(self.queue_display)
        self.opacity.valueChanged.connect(self._opacity_edited)
        self.opacity.lineEdit().textEdited.connect(self._opacity_edited)
        self.channel_on.toggled.connect(self.queue_display)
        return self.display_tabs

    def _analysis_panel(self):
        panel=QtWidgets.QWidget();layout=QtWidgets.QVBoxLayout(panel);layout.setContentsMargins(0,0,0,0)
        body=QtWidgets.QWidget();bl=QtWidgets.QVBoxLayout(body);bl.setContentsMargins(10,12,10,10)
        cells=QtWidgets.QPushButton(icon('cells'),'细胞组合 · 胞体 / 核 / 囊泡…')
        cells.clicked.connect(lambda:self.open_cell_workflow());bl.addWidget(cells)
        self.kind_combo=QtWidgets.QComboBox()
        for k,label,ico in KINDS:self.kind_combo.addItem(icon(ico),label,k)
        self.kind_combo.currentIndexChanged.connect(self.analysis_changed);bl.addWidget(self.kind_combo)
        parameter_card,parameter_layout=self._settings_card('创建设置')
        self.algorithm_hint=note('');parameter_layout.addWidget(self.algorithm_hint)
        self.params=QtWidgets.QFormLayout();self.params.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.threshold=spin(500,-1e12,1e12)
        self.auto_threshold=QtWidgets.QCheckBox('逐帧自动估计斑点阈值');self.auto_threshold.toggled.connect(self.analysis_changed)
        self.sigma=spin(0.7,0,30,2)
        self.background_sigma=spin(0,0,1e6,3)
        self.background_sigma.setToolTip('0 关闭；减去大尺度高斯背景。σ 为物理单位，阈值作用于背景扣除后的响应。')
        self.split_distance=spin(0,0,1e6,3)
        self.split_distance.setToolTip('0 不拆分；大于 0 时按物理距离变换种子做分水岭拆分。')
        self.min_voxels=QtWidgets.QSpinBox();self.min_voxels.setRange(1,100000000);self.min_voxels.setValue(30)
        self.allow_loops = QtWidgets.QCheckBox('允许骨架成环')
        self.allow_loops.setChecked(True)
        self.allow_loops.setToolTip('关闭后按物理边长保留每个连通分量的最小生成树，去除环路后重新统计长度。')
        self.measure_morphology=QtWidgets.QCheckBox('计算体素盒面积、等效直径与球形度')
        self.measure_morphology.setToolTip('完整标签边界的暴露体素面面积，包含孔洞；不是平滑网格面积。新增统计不改写已有体积和强度。')
        self.diameter=spin(5,0.001,1e6,3)
        self.spot_diameter_z=spin(0,0,1e6,3);self.spot_diameter_z.setSpecialValueText('与 XY 相同')
        from weiview.spots.spot_preview import Z_MODEL_TIP, Z_DIAMETER_TIP
        self.spot_diameter_z.setToolTip(Z_DIAMETER_TIP)
        self.spot_ellipsoid=QtWidgets.QCheckBox('使用独立 Z 尺寸的椭球')
        self.spot_ellipsoid.setToolTip(Z_MODEL_TIP);self.spot_ellipsoid.toggled.connect(self.analysis_changed)
        self.spot_background_sigma=spin(0,0,1e6,3)
        self.spot_background_sigma.setToolTip('0 关闭；大尺度高斯背景 σ，物理单位。质量和区域拟合使用扣除后的响应。')
        self.spot_fit_method=QtWidgets.QComboBox()
        for label,key in [('名义直径（不拟合）','nominal'),('区域体积 → 等效球','volume'),('区域边界 → 内切球','border')]:self.spot_fit_method.addItem(label,key)
        self.spot_fit_method.currentIndexChanged.connect(self.analysis_changed)
        self.spot_region_threshold=spin(500,-1e12,1e12,3)
        self.spot_region_threshold.setToolTip('严格 > 此值的平滑/背景校正响应构成拟合区域；多个候选用分水岭划分。统计仍测原始强度。')
        from weiview.spots.spot_preview import QualityLimit
        self.spot_quality_min=QualityLimit(-1e12);self.spot_quality_max=QualityLimit(1e12,upper=True)
        for field in (self.spot_quality_min,self.spot_quality_max):field.setToolTip('本实现的质量 = 平滑/背景校正后的中心峰值；上下限包含。可在斑点预览中拖动直方图筛选。')
        self.seed_distance=spin(6,0.001,1e6)
        self.channel_b=QtWidgets.QComboBox()
        self.channel_b.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon);self.channel_b.setMinimumContentsLength(10)
        self.channel_b.currentTextChanged.connect(self.channel_b.setToolTip)
        self.threshold_b=spin(500,-1e12,1e12)
        self.process_method=QtWidgets.QComboBox()
        for label,key in [('高斯平滑','gaussian'),('中值滤波','median'),('背景扣除','background'),('归一化（派生数据）','normalize'),('Richardson–Lucy 反卷积','deconvolution')]:
            self.process_method.addItem(label,key)
        self.iterations=QtWidgets.QSpinBox();self.iterations.setRange(1,100);self.iterations.setValue(10)
        self.track_distance=spin(10,0,1e6)
        self.track_gap=QtWidgets.QSpinBox();self.track_gap.setRange(0,100);self.track_gap.setValue(0)
        self.track_min_length=QtWidgets.QSpinBox();self.track_min_length.setRange(1,100000);self.track_min_length.setValue(1)
        self.track_motion=QtWidgets.QComboBox()
        self.track_motion.addItem('布朗 / 上次位置','brownian');self.track_motion.addItem('恒速预测','constant_velocity')
        self.track_motion.addItem('专家 · 恒速 + 原始强度','expert')
        self.track_motion.addItem('谱系 · 恒速 + 第二女点候选','lineage');self.track_motion.addItem('细胞标签 · 最大重叠','overlap')
        self.track_motion.addItem('连通分量 · 实体重叠','connected_components')
        self.track_motion.currentIndexChanged.connect(self.analysis_changed)
        self.track_min_duration=QtWidgets.QSpinBox();self.track_min_duration.setRange(0,1000000)
        self.track_intensity_weight=spin(.5,0,1,3)
        self.track_intensity_weight.setSingleStep(.05)
        self.track_intensity_weight.setToolTip('0：仅恒速预测距离；0.5：距离与原始平均强度等权；1：门内仅比较强度。\n最大关联距离始终生效；强度来自检测区域的原始图像，不受显示范围影响。')
        self.track_overlap_min=spin(.5,0,1,3);self.track_divisions=QtWidgets.QCheckBox('允许每个母点关联两个女点');self.track_divisions.setChecked(True)
        self.track_label_source=QtWidgets.QComboBox();self.track_label_source.addItem('逐帧重新检测细胞','detect');self.track_label_source.addItem('场景可见标签 · 同通道每帧一个','scene')
        self.track_label_source.currentIndexChanged.connect(self.analysis_changed)
        self.param_rows={}
        for key,label,w in [('threshold','强度阈值',self.threshold),('auto_threshold','自动阈值',self.auto_threshold),('sigma','平滑 σ（体素）',self.sigma),
                            ('allow_loops', '自动骨架', self.allow_loops),
                            ('background_sigma','背景 σ（物理单位）',self.background_sigma),('split_distance','拆分种子间距',self.split_distance),
                            ('min_voxels','最小体素数',self.min_voxels),('measure_morphology','体素形态统计',self.measure_morphology),('diameter','斑点直径（物理单位）',self.diameter),
                            ('spot_ellipsoid','Z 椭球模型',self.spot_ellipsoid),('spot_diameter_z','Z 估计直径',self.spot_diameter_z),('spot_background_sigma','局部背景 σ',self.spot_background_sigma),
                            ('spot_fit_method','球径估计',self.spot_fit_method),('spot_region_threshold','拟合区域阈值',self.spot_region_threshold),
                            ('spot_quality_min','质量下限 ≥',self.spot_quality_min),('spot_quality_max','质量上限 ≤',self.spot_quality_max),
                            ('seed_distance','种子间距（物理单位）',self.seed_distance),('channel_b','第二通道',self.channel_b),
                            ('threshold_b','第二通道阈值',self.threshold_b),('method','处理方法',self.process_method),
                            ('iterations','迭代次数',self.iterations),('track_distance','最大关联距离（物理单位）',self.track_distance),
                            ('track_gap','最多缺失帧数',self.track_gap),('track_min_length','最短轨迹（观测数）',self.track_min_length),
                            ('track_motion','关联模型',self.track_motion),('track_min_duration','最短历时（帧间隔）',self.track_min_duration),
                            ('track_intensity_weight','强度权重（0–1）',self.track_intensity_weight),
                            ('track_overlap_min','重叠比例下限 ≥',self.track_overlap_min),('track_divisions','候选分裂',self.track_divisions),
                            ('track_label_source','标签来源',self.track_label_source)]:
            labelw=QtWidgets.QLabel(label);self.params.addRow(labelw,w);self.param_rows[key]=(labelw,w)
        from weiview.surfaces.surface_detail import install_detail_button
        self.surface_detail_button = install_detail_button(self)
        parameter_layout.addLayout(self.params);bl.addWidget(parameter_card)
        classification_card,classification_layout=self._settings_card('创建后的对象分类')
        self.classification_enabled_checkbox=QtWidgets.QCheckBox('按保存的属性规则分类')
        self.classification_enabled_checkbox.toggled.connect(self.toggle_classification_profile)
        classification_layout.addWidget(self.classification_enabled_checkbox)
        self.classification_profile_button=action_button('设置分类分组…', 'layers')
        self.classification_profile_button.clicked.connect(self.open_classification_profile);classification_layout.addWidget(self.classification_profile_button)
        self.classification_profile_note=note('尚未设置分类；可随创建参数保存并用于批处理。');classification_layout.addWidget(self.classification_profile_note)
        bl.addWidget(classification_card)
        self.kind_combo.currentIndexChanged.connect(self.update_classification_profile_controls)
        self.preview_button=QtWidgets.QPushButton(icon('eye'),'阈值预览…')
        self.preview_button.clicked.connect(self.preview_threshold);bl.addWidget(self.preview_button)
        preset_row=QtWidgets.QHBoxLayout()
        save=QtWidgets.QPushButton(icon('save'),'保存参数');save.clicked.connect(self.save_parameters);preset_row.addWidget(save)
        load=QtWidgets.QPushButton(icon('folder-open'),'载入参数');load.clicked.connect(self.load_parameters);preset_row.addWidget(load)
        bl.addLayout(preset_row)
        from weiview.time.creation_time_widget import CreationTimeScope
        self.creation_time_scope=CreationTimeScope();bl.addWidget(self.creation_time_scope)
        self.roi_box=QtWidgets.QGroupBox('ROI · 体素坐标，端点包含')
        rg=QtWidgets.QGridLayout(self.roi_box)
        self._roi_edit_timer=QtCore.QTimer(self);self._roi_edit_timer.setSingleShot(True)
        self._roi_edit_timer.timeout.connect(lambda:self._roi_edits_changed(remember=True))
        self.roi_fields=[]
        for a,label in enumerate('XYZ'):
            low=QtWidgets.QSpinBox();high=QtWidgets.QSpinBox()
            for w in (low,high):w.setRange(0,1000000);w.setKeyboardTracking(False)
            for w in (low,high):w.valueChanged.connect(lambda _=0:self._roi_edit_timer.start(0))
            rg.addWidget(QtWidgets.QLabel(label),a,0);rg.addWidget(low,a,1);rg.addWidget(high,a,2)
            self.roi_fields.append((low,high))
        self.roi_draft_warning=note('ROI 下限不能超过上限。画布保留上次有效范围。')
        rg.addWidget(self.roi_draft_warning,3,0,1,3);self.roi_draft_warning.hide()
        self.roi_handles=QtWidgets.QCheckBox('在三维视图拖拽 ROI')
        self.roi_handles.setToolTip('拖动六面手柄调整范围，中心手柄平移；运行后才应用显示裁剪。')
        self.roi_handles.toggled.connect(self.set_roi_visible);rg.addWidget(self.roi_handles,4,0,1,3)
        self.crop_scope=QtWidgets.QCheckBox('分析使用此 ROI（结果保留原坐标）');rg.addWidget(self.crop_scope,5,0,1,3)
        self.creation_full_image_final=QtWidgets.QCheckBox('在 ROI 调参，完成时应用到全图')
        self.creation_full_image_final.setToolTip('预览仍限定在 ROI；正式创建对所选时间帧的完整图像执行。自动强度阈值按完整帧重新估计；固定阈值请使用手工值。')
        rg.addWidget(self.creation_full_image_final,6,0,1,3)
        self.crop_scope.toggled.connect(self.creation_spatial_controls)
        self.crop_scope.toggled.connect(self.edit_history.refresh)
        reset=action_button('清除 ROI', 'roi-clear');reset.clicked.connect(self.clear_roi);rg.addWidget(reset,7,0,1,2)
        regions = action_button('ROI 列表…', 'table')
        regions.clicked.connect(self.regions_action.trigger)
        rg.addWidget(regions, 7, 2)
        bl.addWidget(self.roi_box)
        self.pixel_button=action_button('前景 / 背景训练分割…', 'surface')
        self.pixel_button.clicked.connect(lambda:self.open_pixel_classifier());bl.addWidget(self.pixel_button)
        self.filament_button=action_button('Filaments · 路径/分支编辑…', 'filaments')
        self.filament_button.clicked.connect(lambda:self.open_filament_editor());bl.addWidget(self.filament_button)
        self.track_button=action_button('手工追踪 / 编辑所选轨迹…', 'network');self.track_button.clicked.connect(lambda:self.open_track_editor());bl.addWidget(self.track_button)
        self.coloc_button=action_button('共定位选区 / 阈值预览 / 结果通道…', 'blend');self.coloc_button.clicked.connect(self.open_coloc);bl.addWidget(self.coloc_button)
        bl.addWidget(note('选择通道和时间范围 → 计算预览 → 应用保留。\n反复计算只替换预览，Ctrl+S 保存已应用对象。'))
        bl.addStretch()
        layout.addWidget(self._scroll(body),1)
        self.build_creation_footer(layout,bl)
        self.run_button=QtWidgets.QPushButton('计算预览')
        self.run_button.setProperty('role','run');self.run_button.clicked.connect(self.preview_analysis)
        layout.addWidget(self.run_button)
        QtCore.QTimer.singleShot(0,self.analysis_changed)
        return panel

    def _object_panel(self):
        body=QtWidgets.QWidget();outer=QtWidgets.QVBoxLayout(body);outer.setContentsMargins(10,12,10,10);outer.setSpacing(10)
        self.workflow_help=note('先在场景树选对象，再调外观或查看统计。新建对象：创建页计算预览 → 应用；Ctrl+S 保存。')
        outer.addWidget(self.workflow_help)
        row=QtWidgets.QHBoxLayout()
        self.workflow_help_button=action_button('怎么用？', 'circle-help');self.workflow_help_button.clicked.connect(self.show_help);row.addWidget(self.workflow_help_button)
        ask=action_button('问 Agent', 'agent-chat');ask.clicked.connect(self.open_agent);row.addWidget(ask);outer.addLayout(row)
        selection,l=self._settings_card('三维实例选择')
        self.scene_selection_info=note('在三维图中点选实例；选中以黄色边线显示。');l.addWidget(self.scene_selection_info)
        self.scene_scope=QtWidgets.QComboBox();self.scene_scope.addItem('全部可见对象',False);self.scene_scope.addItem('仅当前场景对象',True)
        self.scene_scope.currentIndexChanged.connect(self.update_scene_selection_scope);l.addWidget(self.scene_scope)
        self.scene_level_row=QtWidgets.QWidget();level_layout=QtWidgets.QHBoxLayout(self.scene_level_row);level_layout.setContentsMargins(0,0,0,0)
        level_layout.addWidget(QtWidgets.QLabel('选择层级'))
        self.scene_level=QtWidgets.QComboBox();self.scene_level.setAccessibleName('图结构选择层级')
        self.scene_level.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon);self.scene_level.setMinimumContentsLength(8)
        self.scene_level.currentTextChanged.connect(self.scene_level.setToolTip)
        self.scene_level.currentIndexChanged.connect(self.set_scene_level);level_layout.addWidget(self.scene_level,1)
        l.addWidget(self.scene_level_row);self.scene_level_row.hide()
        hint=note('Ctrl 加选 · Alt 减选 · 圆选可穿透')
        hint.setToolTip('实例按中心投影圆选；图结构按已显示的点/连接与圆相交，再展开当前层级。\nCtrl+滚轮调半径；左键拖动仍可旋转。');l.addWidget(hint)
        row=QtWidgets.QHBoxLayout()
        for text,fn in [('清空',self.clear_scene_selection),('居中',lambda:self.view.selection.center_selection()),('适应选区',lambda:self.view.selection.center_selection(fit=True))]:
            b=QtWidgets.QPushButton(text);b.clicked.connect(fn);b.setAutoDefault(False);row.addWidget(b)
        l.addLayout(row)
        row=QtWidgets.QHBoxLayout()
        self.scene_edit_button=action_button('编辑实例…', 'settings-2');self.scene_edit_button.setToolTip('编辑当前场景对象的选中实例')
        self.scene_edit_button.clicked.connect(self.edit_selected_instance);row.addWidget(self.scene_edit_button)
        self.scene_recenter_button=action_button('强度重定位…', 'crosshair');self.scene_recenter_button.setToolTip('Recenter：预览并应用选中斑点的原始强度重心')
        self.scene_recenter_button.clicked.connect(self.recenter_selected);row.addWidget(self.scene_recenter_button);l.addLayout(row)
        self.scene_delete_button=QtWidgets.QPushButton('删除所选');self.scene_delete_button.setToolTip('删除当前对象的选中实例，可撤销')
        self.scene_delete_button.clicked.connect(self.delete_selected_instances)
        row=QtWidgets.QHBoxLayout();row.addWidget(self.scene_delete_button)
        for text,fn in [('选中统计',self.show_selected_statistics),('撤销',lambda:self.undo_object(self.selected_object()) if self.selected_object() else None)]:
            b=QtWidgets.QPushButton(text);b.clicked.connect(fn);b.setAutoDefault(False);row.addWidget(b)
        l.addLayout(row)
        self.scene_instance_label=QtWidgets.QLineEdit();self.scene_instance_label.setPlaceholderText('选中实例的分类 / 标签；留空可清除')
        row=QtWidgets.QHBoxLayout();row.addWidget(self.scene_instance_label,1)
        self.scene_label_button=action_button('标记', 'type');self.scene_label_button.setToolTip('将标签应用到当前对象的选中实例，留空可清除')
        self.scene_label_button.clicked.connect(self.label_selected_instances);row.addWidget(self.scene_label_button)
        l.addLayout(row);outer.addWidget(selection)
        for b in (self.scene_edit_button,self.scene_recenter_button,self.scene_delete_button,self.scene_label_button):b.setEnabled(False)
        appearance,l=self._settings_card('对象外观')
        self.object_info=note('选择场景中的分析对象，查看统计或调整显示。');l.addWidget(self.object_info)
        self.object_opacity=spin(0.85,0,1,2)
        l.addWidget(QtWidgets.QLabel('对象不透明度'));l.addWidget(self.object_opacity)
        self.object_opacity.valueChanged.connect(self.object_style)
        color=action_button('对象颜色…', 'palette');color.clicked.connect(self.object_color);l.addWidget(color)
        self.object_material_button=action_button('对象材质与光照…', 'sun');self.object_material_button.clicked.connect(self.configure_object_material);l.addWidget(self.object_material_button)
        self.object_scalar_color_button=action_button('对象统计着色…', 'statistics');self.object_scalar_color_button.clicked.connect(self.configure_object_scalar_colors);l.addWidget(self.object_scalar_color_button)
        self.spot_display_button=action_button('斑点显示直径…', 'spots');self.spot_display_button.clicked.connect(self.configure_spot_display);l.addWidget(self.spot_display_button)
        self.object_coloring=QtWidgets.QComboBox()
        self.object_coloring.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon);self.object_coloring.setMinimumContentsLength(10)
        self.object_coloring.currentTextChanged.connect(self.object_coloring.setToolTip)
        self.object_coloring.addItem('统一颜色','uniform');self.object_coloring.addItem('按实例 ID 着色','id')
        self.object_coloring.setPlaceholderText('选择对象后调整着色')
        self.object_coloring.setEnabled(False)
        self.object_coloring.currentIndexChanged.connect(self.object_color_mode);l.addWidget(self.object_coloring)
        self.object_filament_tubes=QtWidgets.QCheckBox('按物理半径显示管体')
        self.object_filament_tubes.setToolTip('使用图节点已保存的半径显示管体。')
        self.object_filament_tubes.toggled.connect(self.set_filament_tubes)
        self.object_filament_tubes.hide();l.addWidget(self.object_filament_tubes)
        self.object_color_legend=note('');l.addWidget(self.object_color_legend)
        self.object_label=QtWidgets.QLineEdit();self.object_label.setPlaceholderText('自定义对象标签');l.addWidget(self.object_label)
        label=action_button('应用标签', 'check');label.clicked.connect(self.label_object);l.addWidget(label)
        self._object_appearance_controls = (
            self.object_opacity, color, self.object_material_button, self.object_label, label,
        )
        for control in self._object_appearance_controls:
            control.setEnabled(False)
        self.scene_text_button=QtWidgets.QPushButton('三维文字标记…');self.scene_text_button.clicked.connect(self.configure_scene_text);l.addWidget(self.scene_text_button)
        outer.addWidget(appearance)
        operations,l=self._settings_card('对象操作')
        stats=QtWidgets.QPushButton('查看 / 筛选统计');stats.clicked.connect(self.show_statistics);l.addWidget(stats)
        reuse=QtWidgets.QPushButton('复用此对象的创建参数');reuse.clicked.connect(self.reuse_object_parameters);l.addWidget(reuse)
        export=QtWidgets.QPushButton('导出分割标签 / 坐标…');export.clicked.connect(self.export_object);l.addWidget(export)
        self.advanced_object_toggle=QtWidgets.QToolButton();self.advanced_object_toggle.setText('更多分析与编辑')
        self.advanced_object_toggle.setCheckable(True);self.advanced_object_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.advanced_object_toggle.setArrowType(QtCore.Qt.RightArrow);l.addWidget(self.advanced_object_toggle)
        self.advanced_object_body=QtWidgets.QWidget();advanced_layout=QtWidgets.QVBoxLayout(self.advanced_object_body);advanced_layout.setContentsMargins(0,0,0,0)
        l.addWidget(self.advanced_object_body);self.advanced_object_body.hide()
        def expanded(checked):
            self.advanced_object_body.setVisible(checked)
            self.advanced_object_toggle.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        self.advanced_object_toggle.toggled.connect(expanded)
        l=advanced_layout
        self.morphology_button=QtWidgets.QPushButton('计算体素形态统计');self.morphology_button.clicked.connect(self.calculate_voxel_morphology);l.addWidget(self.morphology_button)
        relations=QtWidgets.QPushButton('对象关系 · 距离 / 重叠 / 接触…');relations.clicked.connect(lambda:self.open_relations());l.addWidget(relations)
        spot_coloc=QtWidgets.QPushButton('斑点共定位 · 两组 / 三组…');spot_coloc.clicked.connect(lambda:self.open_spot_colocalization());l.addWidget(spot_coloc)
        contacts=QtWidgets.QPushButton('表面时序关系…');contacts.clicked.connect(lambda:self.open_contact_analysis());l.addWidget(contacts)
        self.classification_button=QtWidgets.QPushButton('分类 / 自定义标签分组…')
        self.classification_button.clicked.connect(lambda:self.open_classifications());l.addWidget(self.classification_button)
        edit=QtWidgets.QPushButton('实例编辑 / 组合过滤…');edit.clicked.connect(self.edit_instances);l.addWidget(edit)
        self.instance_edit_button=edit
        draw=QtWidgets.QPushButton('新建手绘表面…');draw.clicked.connect(lambda:self.draw_surface());l.addWidget(draw)
        convert=QtWidgets.QPushButton(icon('layers'),'复制为独立 Surface / Spots')
        convert.clicked.connect(self.convert_cell_component);l.addWidget(convert)
        self.cell_convert_button=convert;convert.setEnabled(False)
        bundle=QtWidgets.QPushButton(icon('file-down'),'导出整个细胞组合…')
        bundle.clicked.connect(lambda:self.export_cell_bundle());l.addWidget(bundle)
        self.cell_export_button=bundle;bundle.setEnabled(False)
        outer.addWidget(operations);outer.addStretch()
        return self._scroll(body)

    def open_figure_gallery(self):
        from weiview.figures.gallery_dialog import GalleryDialog
        dialog = GalleryDialog(self)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        dialog.open()

    def _empty_page(self):
        from weiview.app.welcome_page import WelcomePage
        return WelcomePage(on_open=self.open_file,on_folder=self.open_folder,on_project=self.open_project,
                           on_sample=self.open_sample,on_help=self.show_help,
                           gallery=self.gallery_action, shortcuts=self.shortcuts_action,
                           library=self.arena_action)

    def _arena_page(self):
        w=QtWidgets.QWidget();l=QtWidgets.QVBoxLayout(w)
        l.setContentsMargins(16,12,16,12);l.setSpacing(4)
        tools=QtWidgets.QFrame();tools.setObjectName('PageToolbar');row=QtWidgets.QHBoxLayout(tools);row.setContentsMargins(12,7,10,7)
        title=QtWidgets.QLabel('图像库');title.setProperty('cardTitle',True);row.addWidget(title,1)
        batch=QtWidgets.QPushButton('批处理与历史…');batch.setIcon(icon('clapperboard'));batch.clicked.connect(self.open_batch_pipeline);row.addWidget(batch)
        stitch=QtWidgets.QPushButton('图像拼接…');stitch.setIcon(icon('layout-grid'));stitch.clicked.connect(self.open_stitcher);row.addWidget(stitch);l.addWidget(tools)
        from weiview.library.arena_browser import ArenaBrowser
        self.arena_browser=ArenaBrowser();l.addWidget(self.arena_browser,1)
        from weiview.data_io.multiple_open import open_paths
        from weiview.library.arena_host import open_project_plot
        self.arena_browser.plotRequested.connect(lambda path: open_project_plot(self, path))
        self.arena_browser.openRequested.connect(lambda path:open_paths(self,[path]))
        self.arena_browser.openBatchRequested.connect(lambda paths:open_paths(self,paths))
        self.arena_browser.stackRequested.connect(self.inspect_folder)
        self.arena_browser.filesChanged.connect(lambda _:self.save_arena_config())
        self.file_list=self.arena_browser.file_list
        return w

    def _stats_page(self):
        from weiview.measurements.statistics_overview import StatisticsOverview, ObjectTableModel, ObjectTableView
        w=QtWidgets.QWidget();l=QtWidgets.QVBoxLayout(w)
        l.setContentsMargins(10,8,10,8);l.setSpacing(6)
        split=QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.setHandleWidth(6)
        split.setChildrenCollapsible(False)
        l.addWidget(split)
        lower=QtWidgets.QWidget()
        tools=QtWidgets.QFrame();tools.setObjectName('PageToolbar')
        tool_layout=QtWidgets.QVBoxLayout(lower);tool_layout.setContentsMargins(0,0,0,0);tool_layout.setSpacing(5)
        self.stats_summary=note('运行分析后显示对象统计。')
        self.stats_summary.setTextFormat(QtCore.Qt.PlainText)
        summary=QtWidgets.QHBoxLayout()
        tool_layout.addLayout(summary)
        self.stats_source = QtWidgets.QComboBox()
        self.stats_source.setAccessibleName('统计来源')
        self.stats_source.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.stats_source.setMinimumContentsLength(12)
        self.stats_source.activated.connect(self.change_statistics_source)
        summary.addWidget(self.stats_source)
        summary.addWidget(self.stats_summary,1)
        row=QtWidgets.QHBoxLayout()
        self.stats_filter=QtWidgets.QLineEdit();self.stats_filter.setPlaceholderText('搜索 ID、标签或数值…');self.stats_filter.setClearButtonEnabled(True);self.stats_filter.textChanged.connect(self.filter_stats)
        summary.addWidget(self.stats_filter,1)
        self.stats_export_all=QtWidgets.QPushButton(icon('file-down'),'导出完整表…')
        self.stats_export_all.setToolTip('CSV / XLS / XLSX / XML')
        self.stats_export_all.clicked.connect(self.export_csv)
        self.stats_plot=QtWidgets.QPushButton(icon('statistics'),'分布图')
        self.stats_plot.setToolTip('按当前筛选结果绘制数值分布')
        self.stats_plot.clicked.connect(self.plot_stats)
        self.stats_vantage=QtWidgets.QPushButton(self.vantage_action.icon(),'Vantage…')
        self.stats_vantage.clicked.connect(lambda:self.open_vantage())
        self.stats_export_filtered=QtWidgets.QPushButton(icon('filter'),'导出筛选…')
        self.stats_export_filtered.clicked.connect(self.export_filtered_csv)
        self.stats_export_selection=QtWidgets.QPushButton(icon('table'),'导出选中…')
        for button in (self.stats_export_all, self.stats_plot, self.stats_vantage, self.stats_export_filtered):
            button.setEnabled(False)
            row.addWidget(button)
        self.stats_export_selection.setEnabled(False)
        self.stats_export_selection.clicked.connect(lambda: self.export_statistics_table(selected=True))
        row.addWidget(self.stats_export_selection);row.addStretch()
        row.setContentsMargins(8,4,8,4)
        tools.setLayout(row)
        l.insertWidget(0,tools)
        from weiview.measurements.statistics_model import StatisticsProxy
        self.stats_model=ObjectTableModel(self);self.stats_proxy=StatisticsProxy(self)
        self.stats_proxy.setSourceModel(self.stats_model)
        self.table=ObjectTableView()
        self.stats_proxy.modelAboutToBeReset.connect(self.statistics_reset_begin)
        self.table.setModel(self.stats_proxy)
        self.stats_proxy.modelReset.connect(self.statistics_reset_end)
        self.table.setObjectName('StatisticsTable');self.table.setShowGrid(False)
        self.table.setSortingEnabled(True);self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        self.table.horizontalHeader().setDefaultSectionSize(130)
        self.table.doubleClicked.connect(self.focus_statistic)
        self.table.selectionModel().selectionChanged.connect(self.statistics_selection_changed)
        tool_layout.addWidget(self.table,1)
        self.stats_overview = StatisticsOverview(self)
        split.addWidget(self.stats_overview)
        split.addWidget(lower)
        split.setSizes([450,290])
        toggle=QtWidgets.QPushButton('图像与图表')
        toggle.setCheckable(True)
        toggle.setChecked(True)
        toggle.toggled.connect(self.stats_overview.setVisible)
        row.addWidget(toggle)
        return w

    def change_statistics_source(self, index):
        key = self.stats_source.itemData(index)
        obj = next((obj for obj in self.objects if obj['id'] == key), None)
        if obj is not None:
            item = self._scene_item_for_key(('object', key))
            if item is not None:
                self.tree.setCurrentItem(item)
            self.set_statistics(self.scene_rows(obj), obj['name'], source_object=obj)

    def _build_status(self):
        self.statusBar().showMessage('Ctrl+Shift+P  搜索工具与快捷键')
        from weiview.rendering.render_status import RenderTimeLabel
        self.render_label=RenderTimeLabel(self);self.statusBar().addPermanentWidget(self.render_label)
        from weiview.app.resource_status import ResourceMonitor
        self.memory_label=QtWidgets.QLabel('CPU —  ·  GPU —  ·  内存 —/— GB')
        self.memory_label.setTextFormat(QtCore.Qt.PlainText)
        self.memory_label.setAlignment(QtCore.Qt.AlignRight|QtCore.Qt.AlignVCenter)
        self.statusBar().addPermanentWidget(self.memory_label)
        self.cancel_tracking_button=QtWidgets.QPushButton('取消任务');self.cancel_tracking_button.setProperty('compact',True)
        self.cancel_tracking_button.clicked.connect(lambda:self.tracking_cancel.set() if self.tracking_cancel is not None else None)
        self.cancel_tracking_button.hide();self.statusBar().addPermanentWidget(self.cancel_tracking_button)
        self.resource_monitor=ResourceMonitor(self);self.resource_monitor.updated.connect(self.resource_update)
        self.memory_timer=self.resource_monitor.timer
        self.resource_monitor.start()

    def memory_update(self):
        self.resource_monitor.request()

    def resource_update(self,reading):
        if 'error' in reading:
            self.memory_label.setText('CPU —  ·  GPU —  ·  内存 —/— GB')
            self.memory_label.setToolTip('资源监测暂不可用：'+reading['error']);return
        from weiview.app.resource_status import format_resources
        text,tip=format_resources(reading)
        self.memory_label.setText(text);self.memory_label.setToolTip(tip)

    def rendered(self,ms):
        self.render_label.submit(ms)

    def error(self,text):
        if self.agent_dock and self.agent_dock.widget().capture_error(text):return
        self.statusBar().showMessage('操作未完成，原数据与已有结果保留')
        message=QtWidgets.QMessageBox(self);message.setWindowTitle('维观 · 操作未完成')
        detail=str(text).strip() or '操作未能完成，请检查输入与参数后重试。'
        message.setTextFormat(QtCore.Qt.PlainText);message.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        message.setText(detail.splitlines()[-1]);message.setDetailedText(detail);message.setIcon(QtWidgets.QMessageBox.Warning)
        message.setStandardButtons(QtWidgets.QMessageBox.Close);message.button(QtWidgets.QMessageBox.Close).setText('关闭');message.exec_();message.deleteLater()

    def run_job(self,title,fn,done,*,on_finished=None):
        if self.busy:
            self.statusBar().showMessage('当前任务尚未结束，请稍候');return False
        if self.lifetime_dialog and self.lifetime_dialog.running:
            self.statusBar().showMessage('伪彩任务尚未结束，请稍后再'+title+'。',6000);return False
        self.busy=True;self.set_job_controls(False);self.progress.show()
        self.statusBar().showMessage(title+'…')
        started=time.perf_counter()
        self.job=Job(fn)
        completed=[]
        def accept(value):
            completed.append(value)
        self.job.signals.result.connect(accept)
        self.job.signals.error.connect(self.error)
        def finish():
            self.busy=False;self.set_job_controls(True);self.progress.hide()
            self.job=None
            try:
                if completed:
                    self.statusBar().showMessage(f'{title} · 完成 · {time.perf_counter()-started:.2f} s',12000)
                    done(completed[0])
            except Exception:
                import traceback
                self.error(traceback.format_exc())
            finally:
                if on_finished is not None:on_finished()
        self.job.signals.finished.connect(finish)
        self.pool.start(self.job)
        return True

    def run_open_job(self,title,source,fn,done,*,on_finished=None):
        """Keep the current scene until a cooperative image read succeeds."""
        if self.busy or (self.lifetime_dialog and self.lifetime_dialog.running):
            self.statusBar().showMessage('当前任务尚未结束，请稍候');return False
        from weiview.data_io.opening import OpenOperation
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        self.busy=True;self.set_job_controls(False)
        operation=OpenOperation(title,source,fn,self.pool,self);self.open_operation=operation
        started=time.perf_counter()
        def finish(result,error,cancelled):
            self.open_operation=None;self.busy=False;self.set_job_controls(True)
            try:
                if cancelled:self.statusBar().showMessage('已取消，当前数据和场景保留。',6000)
                elif error:self.error(error)
                else:
                    accepted=done(result)
                    if accepted is not False and not self.busy:
                        self.statusBar().showMessage(f'{title} · 完成 · {time.perf_counter()-started:.2f} s',12000)
            except Exception:
                import traceback
                self.error(traceback.format_exc())
            finally:
                if on_finished is not None:on_finished()
                operation.deleteLater()
        operation.finished.connect(finish)
        operation.dialog.cancelled.connect(lambda:self.statusBar().showMessage('正在取消，请稍候…',6000))
        operation.start();return True

    def set_job_controls(self,enabled):
        if not enabled:self.time_slider.cancel_pending(self.current_frame)
        if not enabled and self.volume_transfer_dialog:self.volume_transfer_dialog.reject()
        self.scene_rendering.setEnabled(enabled)
        self.show_volume_button.setEnabled(enabled)
        self.label_shading.setEnabled(enabled)
        self.surface_shadow.setEnabled(enabled)
        self.surface_shadow_size.setEnabled(enabled and self.surface_shadow.isChecked())
        self.volume_quality.setEnabled(enabled)
        self.auto_range_all_button.setEnabled(enabled and self.dataset is not None)
        self.volume_transfer_button.setEnabled(enabled and self.dataset is not None and self.pages.currentWidget() is self.view and self.view.mode!='mip')
        self.volume_preset_button.setEnabled(enabled and self._volume_preset_available())
        if not enabled:self.stop_external_tools()
        if self.external_dialog:self.external_dialog.set_busy(not enabled)
        if self.measurement_dialog:self.measurement_dialog.set_task_enabled(enabled)
        if self.navigation_dialog:self.navigation_dialog.set_task_enabled(enabled)
        if self.flatfield_dialog:self.flatfield_dialog.set_task_enabled(enabled)
        if self.image_process_dialog:self.image_process_dialog.set_task_enabled(enabled)
        if self.resample_preview:self.resample_preview.set_task_enabled(enabled)
        if self.measured_psf_dialog:self.measured_psf_dialog.set_task_enabled(enabled)
        self.view.roi.set_task_enabled(enabled)
        if not enabled:self.sections.set_roi_drawing(False)
        self.slice_roi_button.setEnabled(enabled and self.dataset is not None)
        self.edit_history.refresh()
        self.view.selection.set_enabled(enabled and not self.view.roi.requested_visible)
        self.scene_mode.setEnabled(enabled and not self.view.roi.requested_visible)
        if self.light_manipulator:self.light_manipulator.sync()
        self.run_button.setEnabled(enabled)
        self.update_creation_controls()
        self.update_scene_commands()
        self.editor_tabs.setEnabled(enabled);self.tree.setEnabled(enabled)
        self.update_time_controls(enabled)
        self.colorbar_toggle.setEnabled(enabled)
        self.menuBar().setEnabled(enabled)
        self.empty.setEnabled(enabled)
        for bar in self.findChildren(QtWidgets.QToolBar):bar.setEnabled(enabled)
        if self.object_dialog:self.object_dialog.setEnabled(enabled)
        if self.label_dialog:self.label_dialog.set_task_enabled(enabled)
        if self.surface_cut_dialog:self.surface_cut_dialog.set_task_enabled(enabled)
        if self.classification_dialog:self.classification_dialog.set_task_enabled(enabled)
        if self.mask_channel_dialog:self.mask_channel_dialog.set_task_enabled(enabled)
        if self.spot_edit_dialog:self.spot_edit_dialog.setEnabled(enabled)
        if self.spot_recenter_dialog:self.spot_recenter_dialog.set_task_enabled(enabled)
        if self.pixel_dialog:self.pixel_dialog.set_busy(not enabled)
        if self.filament_dialog:self.filament_dialog.set_task_enabled(enabled)
        if self.track_dialog:self.track_dialog.set_task_enabled(enabled)
        if self.coloc_dialog:self.coloc_dialog.set_task_enabled(enabled)
        if self.relation_dialog:self.relation_dialog.set_task_enabled(enabled)
        if self.spot_coloc_dialog:self.spot_coloc_dialog.set_task_enabled(enabled)
        if self.contact_dialog:self.contact_dialog.set_task_enabled(enabled)
        if self.vantage_dialog:self.vantage_dialog.set_task_enabled(enabled)
        self.arena_browser.set_busy(not enabled)
        if self.pipeline_dialog:self.pipeline_dialog.set_task_enabled(enabled)
        for history in self.batch_history_dialogs:history.set_retry_available(enabled)
        if self.stitch_dialog:self.stitch_dialog.set_task_enabled(enabled)
        if self.converter_dialog:self.converter_dialog.set_task_enabled(enabled)
        self.cancel_tracking_button.setVisible(not enabled and self.tracking_cancel is not None)
        if enabled:self.tracking_cancel=None
        if self.cell_dialog:
            self.cell_dialog.setEnabled(enabled)
            if enabled:self.cell_dialog.refresh()
        if self.animation_editor:self.animation_editor.setEnabled(enabled)
        for dialog in (self.threshold_dialog,self.spot_dialog):
            if dialog:
                if enabled:dialog.refresh()
                else:dialog.create_button.setEnabled(False)
        self.update_scene_selection_controls()

    def open_file(self):
        if self.busy:return
        from weiview.data_io.format_dialog import FILE_FILTER
        image_filter,all_filter=FILE_FILTER.split(';;',1)
        filters=f'{image_filter};;维观项目与 FLIM 设置 (*.weiview *.json);;{all_filter}'
        paths,_=QtWidgets.QFileDialog.getOpenFileNames(self,'打开数据或项目',self.settings.value('last_open_directory',str(ROOT/'samples')),filters)
        from weiview.data_io.multiple_open import open_paths
        open_paths(self,paths)

    def open_folder(self):
        if self.busy:return
        path=QtWidgets.QFileDialog.getExistingDirectory(self,'选择切片图像文件夹',self.settings.value('last_open_directory',str(ROOT)))
        if path:self.inspect_folder(path)

    def open_lifetime(self):
        if self.busy:return
        if self.dataset is None:
            from weiview.data_io.multiple_open import open_paths
            paths,_=QtWidgets.QFileDialog.getOpenFileNames(self,'FLIM模式 · 添加场景体数据','','体数据 (*.tif *.tiff *.npy *.npz *.ims)')
            if paths:open_paths(self,paths,from_flim=True)
            return
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        if self.scalar_workspace is None:
            from weiview.scalar.scalar_workspace import ScalarWorkspace
            self.scalar_workspace=ScalarWorkspace(self)
            self.lifetime_dialog=self.scalar_workspace.controller
            self.editor_tabs.addTab(self.scalar_workspace,'FLIM模式')
        self.return_to_workspace();self.editor_tabs.setCurrentWidget(self.scalar_workspace)

    def load_scalar_session(self,path,*,display=None):
        if self.busy or (self.lifetime_dialog and self.lifetime_dialog.running):return
        from weiview.library.arena_host import restore_recent_calibration
        from weiview.scalar.lifetime_data import load_bundle
        from weiview.scalar.lifetime_dialog import LifetimeDialog

        binding=(display or {}).get('scalar_display')

        def read(cancel,progress):
            pair,config=load_bundle(path,cancel=cancel)
            if binding:config=binding['settings']
            time_dataset=pair.pop('time_dataset',None)
            dataset=time_dataset if time_dataset is not None else VolumeDataset(
                pair['intensity'],spacing=pair['spacing'],unit=pair['unit'],source=pair['intensity_source'],
                name=Path(pair['intensity_source']).name or 'Intensity',spatial_provenance=pair.get('spatial_provenance',{}))
            dataset=restore_recent_calibration(dataset,display)
            pair.update(spacing=dataset.spacing,unit=dataset.unit)
            if time_dataset is not None and binding:
                from weiview.scalar.scalar_time_import import time_pair_at_frame
                pair=time_pair_at_frame(dataset,pair,binding['frame'])
            result=LifetimeDialog.prepare_first_display(pair,config,cancel=cancel,progress=progress)
            return dataset,pair,result,time_dataset is not None

        def accept(loaded):
            dataset,pair,result,is_time=loaded
            enabled=binding['enabled'] if binding else pair.get('display_enabled',True)
            if is_time:
                from weiview.scalar.scalar_time_import import install_time_pair
                install_time_pair(self,dataset,pair,frame=pair.get('mask_frame',0),enabled=enabled,
                                  prepared_result=result,configuration_path=path)
                return False  # Keep the frame pairing summary in the status bar.
            channels=display.get('channels') if display and display.get('shape')==list(dataset.shape) else None
            self.set_dataset(dataset,channels)
            self.open_lifetime();pane=self.scalar_workspace
            with QtCore.QSignalBlocker(pane.enabled):pane.enabled.setChecked(enabled)
            pane.controller.set_pair(pair,prepared_result=result)
            self.colorbar_toggle.setChecked(result['config']['show_colorbar'])
            self.arena_session.remember(path,scalar_session=True)
        self.run_open_job('打开三维标量会话',path,read,accept)

    def inspect_folder(self,path,*,display=None):
        if self.busy:return
        from weiview.data_io.data import inspect_slice_folder
        from weiview.data_io.multiple_data import volume_files_in_folder
        from weiview.data_io.multiple_open import open_paths
        self.play_timer.stop();self.play.setIcon(icon('play'))
        def read(cancel,progress):
            report=inspect_slice_folder(path,cancel=cancel)
            volumes=volume_files_in_folder(report) if display is None and not report['compatible'] else []
            return report,volumes
        def show(result):
            report,volumes=result
            if volumes:open_paths(self,volumes)
            else:self.show_folder_report(report,display=display)
        self.run_open_job('检查图像文件夹',path,read,
            lambda result:QtCore.QTimer.singleShot(0,lambda:show(result)))

    def show_folder_report(self,report,*,display=None):
        from weiview.data_io.folder_import import FolderImportDialog
        dialog=FolderImportDialog(report,self,append=display is None and bool(self.dataset))
        try:
            if dialog.exec_()!=QtWidgets.QDialog.Accepted or not report['compatible']:
                title='已取消导入' if report['compatible'] else '文件夹检查未通过'
                self.statusBar().showMessage(f'{title}，当前场景保留。',8000)
                return
        finally:dialog.deleteLater()
        if display is None:
            from weiview.data_io.multiple_open import import_scene
            import_scene(self,[[report['folder']]],show_flim=False)
            return
        from weiview.library.arena_host import accept_source, prepare_recent_source
        def read(cancel,progress):
            ds=load_dataset(report['folder'],cancel=cancel,progress=progress)
            return prepare_recent_source(ds,display,cancel=cancel,progress=progress)
        self.run_open_job('打开图像序列',report['folder'],read,
            lambda payload:accept_source(self,payload[0],report['folder'],metadata=display,scalar=payload[1]))

    def open_sample(self):
        quick=ROOT/'samples'/'cells3d_quick.npy'
        if quick.exists():self.load_path(quick)
        else:self.open_full_sample()

    def open_full_sample(self):
        candidates=list((ROOT/'samples').glob('*.ome.tif'))+list((ROOT/'samples').glob('*.tif'))
        if candidates:self.load_path(candidates[0])
        else:self.error('未找到示例。请先运行 tools/download_sample.py。')

    def load_path(self,path):
        if self.busy:return
        source=Path(path)
        if source.is_dir():
            self.inspect_folder(path);return
        suffix=source.suffix.lower()
        if suffix in ('.iv','.vrml','.wrl'):
            self.import_external(path);return
        if suffix=='.weiview':self.request_open_project(path);return
        if suffix=='.json':
            from weiview.data_io.project_io import read_document_kind
            def open_document(kind):
                loader=self.request_open_project if kind=='project' else self.load_scalar_session
                loader(path)
            self.run_open_job('识别项目或 FLIM 设置',path,lambda cancel,progress:read_document_kind(path),open_document)
            return
        from weiview.data_io.format_dialog import backend_for, reader_preferences
        backend=backend_for(path,reader_preferences(self.settings))
        self.inspect_image_series(path,backend)

    def open_recent_source(self,path,metadata):
        if self.busy:return
        if metadata.get('kind')=='project':self.request_open_project(path);return
        if metadata.get('scalar_session'):self.load_scalar_session(path,display=metadata);return
        record=metadata.get('scalar_display')
        if record and record.get('time_series'):
            from weiview.scalar.scalar_time_import import open_recent_time_pair
            open_recent_time_pair(self,path,metadata)
            return
        if metadata.get('open_sources'):
            from weiview.library.arena_host import open_recent_sources
            open_recent_sources(self,path,metadata);return
        if metadata.get('kind')=='folder':self.inspect_folder(path,display=metadata)
        elif Path(path).suffix.lower()=='.json':
            self.load_path(path)
        else:
            from weiview.data_io.format_dialog import backend_for, reader_preferences
            self.inspect_image_series(path,backend_for(path,reader_preferences(self.settings)),
                series_index=metadata.get('series_key') or None,display=metadata)

    def inspect_image_series(self,path,backend,*,series_index=None,display=None):
        from weiview.data_io.format_dialog import reader_cache, reader_options
        from weiview.data_io.format_conversion import inspect_input, load_input
        try:
            cache = reader_cache(ROOT / 'temp', 'import-live-')
        except OSError as error:self.error('无法创建图像导入缓存：'+str(error));return
        options=reader_options(self.settings);workdir=Path(cache.name)
        handed_off=False
        def inspect(cancel,progress):
            return dict(series=inspect_input(path,workdir,backend=backend,backend_options=options,cancel=cancel))
        def choose(result):
            nonlocal handed_off
            if 'error' in result:
                cache.cleanup();self.error(result['error']);return
            series=result['series']
            if not series:
                cache.cleanup();self.error('文件没有可读取的图像序列。');return
            index=series[0]['index'] if series_index is None else int(series_index)
            if len(series)>1 and series_index is None:
                from weiview.data_io.format_dialog import SeriesDialog
                dialog=SeriesDialog(series,self)
                accepted=dialog.exec_()==QtWidgets.QDialog.Accepted
                if accepted:index=dialog.selected_index()
                dialog.deleteLater()
                if not accepted:cache.cleanup();return
            selected=next(row for row in series if row['index']==index)
            from weiview.library.arena_host import accept_source, prepare_recent_source
            def loaded(payload):
                dataset,scalar=payload
                accept_source(self,dataset,path,index,display,scalar)
                if selected.get('warnings'):
                    self.statusBar().showMessage('图像已打开 · '+'；'.join(selected['warnings']),20000)
            def read(cancel,progress):
                dataset=load_input(path,index,workdir,backend=backend,backend_options=options,
                    cancel=cancel,progress=lambda done,total,message:progress(message,done,total))
                return prepare_recent_source(dataset,display,cancel=cancel,progress=progress)
            handed_off=self.run_open_job('打开图像',path,
                read,
                loaded,on_finished=cache.cleanup)
        self.run_open_job('检查图像',path,inspect,choose,
            on_finished=lambda:None if handed_off else cache.cleanup())

    def close_flim_workspace(self):
        pane=self.scalar_workspace
        if pane is None:return
        pane.dispose()
        self.editor_tabs.removeTab(self.editor_tabs.indexOf(pane));pane.deleteLater()
        self.scalar_workspace=None;self.lifetime_dialog=None
        self.edit_history.forget_masks(pane)

    def set_dataset(self,dataset,channels=None,*,project_path=None,preserve_measurements=False,initial_frame=0,initial_channel=0,appearance=None,reset_view=True,preserve_sources=False,preserve_edit_history=False):
        if dataset is not None:
            for value,limit in ((initial_frame,dataset.n_frames),(initial_channel,dataset.n_channels)):
                if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or not 0<=value<limit:
                    raise ValueError('初始时间帧或通道超出图像范围。')
        if self.lifetime_dialog and self.lifetime_dialog.running:
            self.statusBar().showMessage('伪彩刷新正在完成，请稍后打开新数据。');return
        initial_frame=int(initial_frame);initial_channel=int(initial_channel)
        if appearance is not None:
            from weiview.scene.scene_appearance import normalize_scene_appearance
            appearance=normalize_scene_appearance(appearance)
        from weiview.rendering.volume_transfer import profile_for
        for channel in channels or ():profile_for(channel,self.view.mode)
        self.time_slider.cancel_pending(self.current_frame)
        self.arena_session.detach()
        self.close_flim_workspace()
        self.stop_external_tools()
        if self.external_dialog:self.external_dialog.close();self.external_dialog=None
        from weiview.measurements.measurement_core import validate_records
        retain_measurements=preserve_measurements and dataset is not None
        measurements=validate_records(self.measurement_records,shape=dataset.shape,spacing=dataset.spacing,unit=dataset.unit) if retain_measurements else []
        measurement_next=self._next_measurement_id if retain_measurements else 1
        if self.flatfield_dialog:self.flatfield_dialog.reject();self.flatfield_dialog=None
        if self.image_process_dialog:self.image_process_dialog.reject();self.image_process_dialog=None
        if self.resample_preview:self.resample_preview.reject();self.resample_preview=None
        if self.measured_psf_dialog:self.measured_psf_dialog.reject();self.measured_psf_dialog=None
        self._instance_id_cache.clear()
        self._statistics_object_id=None;self._statistics_id_to_row={}
        self._statistics_level=None
        if self.spot_recenter_dialog:
            if self.spot_recenter_dialog.running:self.spot_recenter_dialog.cancel_job()
            else:self.spot_recenter_dialog.close()
        self.stitch_records=[]
        if self.vantage_dialog:self.vantage_dialog.discard();self.vantage_dialog=None
        if self.relation_dialog:self.relation_dialog.discard();self.relation_dialog=None
        if self.spot_coloc_dialog:self.spot_coloc_dialog.discard();self.spot_coloc_dialog=None
        if self.contact_dialog:self.contact_dialog.discard();self.contact_dialog=None
        if self.coloc_dialog:self.coloc_dialog.discard();self.coloc_dialog=None
        if self.track_dialog:self.track_dialog.discard();self.track_dialog=None
        if self.pixel_dialog:self.pixel_dialog.done(QtWidgets.QDialog.Rejected)
        if self.cell_dialog:
            if self.busy or self.cell_dialog.running:return
            self.cell_dialog.reject();self.cell_dialog=None
        if self.filament_dialog:self.filament_dialog.discard();self.filament_dialog=None
        if self.animation_editor:self.animation_editor.close()
        if self.spot_edit_dialog:self.spot_edit_dialog.done(QtWidgets.QDialog.Rejected)
        if self.spot_dialog:self.spot_dialog.reject();self.spot_dialog=None
        if self.threshold_dialog:self.threshold_dialog.reject();self.threshold_dialog=None
        if self.label_dialog:self.label_dialog.done(QtWidgets.QDialog.Rejected)
        if self.surface_cut_dialog:self.surface_cut_dialog.done(QtWidgets.QDialog.Rejected)
        if self.classification_dialog:self.classification_dialog.done(QtWidgets.QDialog.Rejected)
        if self.mask_channel_dialog:self.mask_channel_dialog.discard();self.mask_channel_dialog=None
        if self.object_dialog:self.object_dialog.done(QtWidgets.QDialog.Rejected)
        self.object_history={}
        self.play_timer.stop();self.play.setIcon(icon('play'))
        self.coloc_records=[]
        self.relation_records=[]
        self.contact_records=[]
        self.mask_channel_records=[]
        self.vantage_records=[]
        if self.volume_transfer_dialog:self.volume_transfer_dialog.reject()
        self.display_timer.stop();self._display_channel=None;self._opacity_dirty=False;self._histogram_binding=None
        objects_file=self._project_objects_file if project_path is not None and project_path==self.project_path else None
        if (not preserve_edit_history or self.dataset is None or dataset is None
                or self.dataset.shape[-3:] != dataset.shape[-3:]):
            self.saved_regions = ()
        self.dataset=dataset;self.original=dataset;self.project_path=project_path;self._project_objects_file=objects_file
        if not preserve_edit_history:
            self.edit_history.clear()
            self.view.scene_text.configure(None)
            self.colorbar_toggle.setChecked(False)
            with QtCore.QSignalBlocker(self.scene_scope):
                self.scene_scope.setCurrentIndex(0)
        if not preserve_sources:
            from weiview.data_io.multiple_data import source_entry
            self._volume_sources=[source_entry(dataset)] if dataset is not None else []
            self._render_source_groups=[[str(dataset.source)]] if dataset is not None and dataset.source else []
        self.measurement_records=measurements;self._next_measurement_id=measurement_next;self._measurement_undo=None
        self.classification_profiles={};self.classification_enabled_kinds=set();self.update_classification_profile_controls()
        self.current_frame=initial_frame;self.objects=[];self.rows=[];self.keyframes=[]
        self._inspected_object_uid = None
        with QtCore.QSignalBlocker(self.stats_filter):
            self.stats_filter.clear()
        self.set_statistics(self.rows, show=False)
        self.table.sortByColumn(-1, QtCore.Qt.AscendingOrder)
        self._next_scene_id=1
        self.cancel_creation_preview()
        self.view.clear_objects()
        if dataset is None:
            self._show_empty_scene()
            return
        if appearance is None and channels is None and project_path is None and not preserve_measurements:
            from weiview.rendering.volume_style import new_volume_appearance
            appearance = new_volume_appearance()
        self.apply_scene_appearance(appearance)
        self.channels=channels or []
        if channels is None and not preserve_measurements:
            self.set_render_mode(DEFAULT_RENDER_MODE)
        if not channels:
            from weiview.channels.channel_colors import channel_color
            for c in range(dataset.n_channels):
                lo,hi=sample_range(dataset.volume(initial_frame,c))
                name=dataset.channel_names[c] if c<len(dataset.channel_names) else ''
                color=channel_color(name,COLORS[c%4])
                self.channels.append(dict(low=float(lo),high=float(hi),gamma=1.0,opacity=0.65,color=list(color),visible=c<4))
        self._building=True
        self.channel_combo.clear();self.channel_b.clear()
        for c in range(dataset.n_channels):
            name=dataset.channel_names[c] if c<len(dataset.channel_names) else f'Channel {c+1}'
            self.channel_combo.addItem(f'{c+1} · {name}')
            self.channel_b.addItem(f'{c+1} · {name}')
        self.channel_b.setCurrentIndex(min(1,dataset.n_channels-1))
        self.channel_combo.setCurrentIndex(initial_channel)
        self.time_slider.setRange(0,dataset.n_frames-1);self.time_slider.setValue(initial_frame)
        self.creation_time_scope.set_state(dataset.n_frames)
        self.creation_full_image_final.setChecked(False)
        self._building=False
        shape=dataset.data.shape
        self.refresh_dataset_heading()
        self.metadata.setText(f'XYZ  {shape[-1]} × {shape[-2]} × {shape[-3]}\n类型  {dataset.data.dtype}  ·  {dataset.data.nbytes/1024**2:.1f} MB\n体素  {dataset.spacing} {dataset.unit}\n轴序  TCZYX\n体渲染最多同时显示 4 通道')
        self.channel_selected(initial_channel)
        self.view.roi.set_grid(dataset.shape[-3:],dataset.spacing)
        self.reset_crop()
        self.rebuild_tree()
        self.object_selected()
        self.render_data(reset=reset_view)
        self.sections.set_dataset(dataset,self.channels,initial_frame)
        self.refresh_measurements()
        self.sections.channel_ids=self.render_ids()
        self.sections.refresh(True,force=False)
        self.show_dataset_view()
        self.update_time_controls()
        self.memory_update()

        for action in self._dataset_actions:action.setEnabled(True)
        self.analysis_menu.setEnabled(True)
        self.auto_range_all_button.setEnabled(not self.busy)
        self.slice_roi_button.setEnabled(not self.busy)
        self.edit_history.refresh()
        self.refresh_navigation()

    def _show_empty_scene(self):
        self._render_source_groups=[]
        self.channels=[]
        self.clip_enabled=False
        self.view.clear_data()
        self.colorbar_toggle.setChecked(False)
        self.apply_scene_appearance()
        self.sections.set_dataset(None,[])
        if self.navigation_dialog is not None:
            self.navigation_dialog.reject();self.navigation_dialog.deleteLater();self.navigation_dialog=None
        if self.measurement_dialog is not None:
            self.measurement_dialog.close();self.measurement_dialog.deleteLater();self.measurement_dialog=None
        self.channel_combo.clear();self.channel_b.clear()
        self.hist.set_counts([], (0.5,0.5,0.5))
        self.metadata.setText('未载入数据')
        self.dataset_label.setText('三维工作区  /  Surpass')
        for action in self._dataset_actions:action.setEnabled(False)
        self.analysis_menu.setEnabled(False)
        self.auto_range_all_button.setEnabled(False)
        self.volume_transfer_button.setEnabled(False)
        self.volume_preset_button.setEnabled(False)
        self.slice_roi_button.setEnabled(False)
        self.edit_history.refresh()
        self.update_time_controls()
        self.rebuild_tree()
        self.object_selected()
        self.set_view('3d')

    def render_ids(self):
        ids=[c for c,s in enumerate(self.channels) if s.get('visible',True)]
        return ids[:4] or [max(0,self.channel_combo.currentIndex())]

    def refresh_dataset_heading(self):
        if self.dataset is None:return
        d=self.dataset;z,y,x=d.shape[-3:]
        suffix='    ·    单层图像' if z==1 else ''
        if self.scalar_workspace and self.scalar_workspace.source_info:
            suffix+='    ·    Intensity + '+self.scalar_workspace.source_info['name']
        compact=f'{x}×{y}×{z}  ·  C{d.n_channels}  T{d.n_frames}'
        if self.scalar_workspace and self.scalar_workspace.source_info:compact+='  ·  FLIM'
        name=d.name or Path(d.source).name or '未命名体积'
        self.dataset_label.setText(f'{name}    ·    {x} × {y} × {z}    ·    C {d.n_channels}   T {d.n_frames}'+suffix,
                                   compact=(f'{name}  ·  {compact}',compact,f'{x}×{y}×{z}'))

    def _volume_grid_changed(self):
        info = self.view.volume_grid_info()
        show = info is not None and self.view.scene_appearance['volume_visible'] and (info['cropped'] or self.view.step > 1)
        self.volume_grid_hint.setVisible(show)
        if show:
            size = ' × '.join(map(str, info['stride_xyz']))
            text = {'block_max': f'{size} 块内最亮', 'block_mean': f'{size} 块内均值',
                    'native': '原始体素'}[info['sampling']]
            self.volume_grid_hint.setText(('ROI · ' if info['cropped'] else '预览 · ') + text)
            self.volume_grid_hint.setToolTip('按 X、Y、Z 显示每块大小。仅影响三维预览、快照和动画。测量和原始数据不变。')

    def render_data(self,reset=False,*,preview_frame=False):
        ids=self.render_ids()
        self.sections.channel_ids=ids
        scalar=self.scalar_workspace
        if scalar is None or not scalar.render(reset,preview_frame=preview_frame):
            self.view.set_data([self.dataset.volume(self.current_frame,c) for c in ids],self.dataset.spacing,
                               [self.channels[c] for c in ids],reset,unit=self.dataset.unit,crop=self._crop_planes())
        if self.clip_enabled:self._update_roi_display()
        if self.view.step > 1 and not self.volume_grid_hint.isHidden():
            self.statusBar().showMessage(self.volume_grid_hint.text()+'。框选较小 ROI 可查看细节。', 6000)

    def channel_selected(self,c,*,reset_thresholds=True,refresh_histogram=True):
        if self._building or self.dataset is None or c<0:return
        # The combo already points at the new channel; the editors still
        # represent the old one until the pending display edit is committed.
        if self.display_timer.isActive():self.apply_display()
        self._display_channel=c
        self._building=True
        self.refresh_coloc_record_button()
        s=self.channels[c]
        ids=self.render_ids()
        if c in ids:self.view.colorbar_component=ids.index(c)
        legend_channel=c if c in ids else ids[min(self.view.colorbar_component,len(ids)-1)]
        name=self.dataset.channel_names[legend_channel] if legend_channel<len(self.dataset.channel_names) else f'Channel {legend_channel+1}'
        self.view.colorbar_title='Intensity' if name=='Intensity' else name+' · Intensity'
        self.view.update_colorbar()
        self.low.setValue(s['low']);self.high.setValue(s['high']);self.gamma.setValue(s['gamma']);self._refresh_opacity_editor();self.channel_on.setChecked(s['visible'])
        swatch=QtGui.QPixmap(14,14);swatch.fill(QtGui.QColor.fromRgbF(*s['color']))
        self.color_button.setIcon(QtGui.QIcon(swatch))
        if refresh_histogram:
            counts,edges=histogram(self.dataset.volume(self.current_frame,c))
            self.hist.set_counts(counts,s['color'],edges)
            self._histogram_binding=self._histogram_key(c)
        else:self.hist.color=QtGui.QColor.fromRgbF(*s['color'])
        self.hist.set_range(s['low'],s['high'],s.get('gamma',1))
        self.hist.refresh_curves()
        self.sync_gamma_slider()
        if reset_thresholds:
            self.threshold.setValue(s['low']+0.28*(s['high']-s['low']))
            b=max(0,self.channel_b.currentIndex())
            self.threshold_b.setValue(self.channels[b]['low']+0.28*(self.channels[b]['high']-self.channels[b]['low']))
        self._building=False
        self.refresh_channel_metadata()

    def queue_display(self,*_):
        if not self._building and self.dataset is not None:
            if self.high.value()>self.low.value():self.hist.set_range(self.low.value(),self.high.value(),self.gamma.value())
            if not self.display_timer.isActive():self.display_timer.start(40)

    def _opacity_edited(self,*_):
        if not self._building:
            self._opacity_dirty=True;self.queue_display()

    def _refresh_opacity_editor(self):
        if not hasattr(self,'opacity'):return
        from weiview.rendering.volume_transfer import effective_opacity
        self._opacity_mode=self.view.mode if self.pages.currentWidget() is self.view else 'mip'
        c=self._display_channel
        if self.dataset is not None and c is not None and 0<=c<len(self.channels):
            with QtCore.QSignalBlocker(self.opacity):self.opacity.setValue(effective_opacity(self.channels[c],self._opacity_mode))
            self.sync_opacity_slider()
            from weiview.rendering.volume_transfer import profile_for
            self.opacity.setToolTip('当前通道、当前体渲染模式的曲线最大不透明度。' if profile_for(self.channels[c],self._opacity_mode) else '当前通道的基础不透明度；原始像素保持不变。')
        self._opacity_dirty=False
        self.volume_transfer_button.setEnabled(not self.busy and self.dataset is not None and self.pages.currentWidget() is self.view and self.view.mode!='mip')
        self.volume_preset_button.setEnabled(self._volume_preset_available())

    def _display_view_changed(self,*_):
        page=self.pages.currentWidget()
        in_slices=page is self.sections
        self._update_voxel_readout()
        self.slice_roi_button.setVisible(in_slices);self.slice_clear_roi_button.setVisible(in_slices)
        self.regions_button.setVisible(in_slices)
        for control in (self.view_roi_button, self.parallel, self.colorbar_toggle, self.quality):
            control.setVisible(page is self.view)
        for plane, button in self.plane_tools.items():
            title = plane + (' 切片' if in_slices else ' 视角')
            button.setText(plane if in_slices else '')
            button.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly if in_slices else QtCore.Qt.ToolButtonIconOnly)
            button.setAccessibleName(title)
            button.setToolTip(self.slice_plane_actions[plane].toolTip() if in_slices else title)
        if not in_slices:self.sections.set_roi_drawing(False,refresh=False)
        if page is self.view or page is self.sections:name='surpass'
        elif page is self.empty:name='home'
        elif page is self.arena:name='arena'
        elif page is self.stats:name='stats'
        else:name=None
        if name is not None:self.set_workspace_active(name)
        if not hasattr(self,'opacity'):return
        if self.display_timer.isActive():self.apply_display()
        self._refresh_opacity_editor()

    def set_render_mode(self,mode):
        from weiview.rendering.render_modes import validate_render_mode
        mode=validate_render_mode(mode)
        if self.display_timer.isActive():self.apply_display()
        scalar=self.scalar_workspace
        if scalar is None or not scalar.set_render_mode(mode):self.view.set_mode(mode)
        with QtCore.QSignalBlocker(self.render_combo):self.render_combo.setCurrentIndex(self.render_combo.findData(mode))
        self._refresh_opacity_editor()

    def _volume_preset_available(self):
        return (not self.busy and self.dataset is not None and self.pages.currentWidget() is self.view
                and self.view.scalar_result is None)

    def configure_volume_preset(self):
        if self._volume_preset_available():
            from weiview.rendering.volume_preview import edit_volume_preset
            edit_volume_preset(self)

    def apply_volume_transfer(self,channel,mode,profile):
        from weiview.rendering.volume_transfer import with_profile
        if self.dataset is None or self.busy:raise ValueError('请先打开数据并等待当前任务结束。')
        if type(channel) is not int or not 0<=channel<len(self.channels):raise ValueError('通道超出范围。')
        updated=with_profile(self.channels[channel],mode,profile)
        if self.display_timer.isActive():
            self.apply_display();updated=with_profile(self.channels[channel],mode,profile)
        self.channels[channel]=updated
        self.view.update_transfer([self.channels[i] for i in self.render_ids()])
        self._refresh_opacity_editor()

    def configure_volume_transfer(self):
        from weiview.rendering.volume_transfer import profile_for, with_profile, effective_opacity
        if self.dataset is None or self.busy or self.pages.currentWidget() is not self.view or self.view.mode=='mip':return
        if self.display_timer.isActive():self.apply_display()
        from weiview.rendering.volume_transfer_dialog import VolumeTransferDialog
        ds=self.dataset;pixels=ds.data;metadata=(tuple(ds.shape),tuple(ds.spacing),ds.unit,tuple(ds.channel_names))
        c=self.channel_combo.currentIndex();mode=self.view.mode;frame=self.current_frame
        ids=self.render_ids();image=self.view.image;before=copy.deepcopy(self.channels)
        dialog=VolumeTransferDialog(mode,profile_for(before[c],mode),opacity=effective_opacity(before[c],mode),color=before[c]['color'],histogram=self._volume_display_histogram(c),parent=self)
        self.volume_transfer_dialog=dialog
        previewed=False;committed=False
        def current():
            return (not self._window_closed and not self.busy and self.dataset is ds and ds.data is pixels
                    and (tuple(ds.shape),tuple(ds.spacing),ds.unit,tuple(ds.channel_names))==metadata
                    and self.current_frame==frame and self.view.mode==mode and self.channel_combo.currentIndex()==c
                    and self.pages.currentWidget() is self.view and self.render_ids()==ids and self.view.image is image
                    and self.channels==before)
        def preview(profile):
            nonlocal previewed
            if not current():dialog.reject();return
            states=copy.deepcopy(before);states[c]=with_profile(states[c],mode,profile)
            previewed=True
            self.view.update_transfer([states[i] for i in ids])
        dialog.previewChanged.connect(preview)
        try:
            accepted=dialog.exec_()==QtWidgets.QDialog.Accepted
            if accepted and current():
                self.apply_volume_transfer(c,mode,dialog.parameters());committed=True
            elif accepted:self.statusBar().showMessage('显示状态已改变，曲线草稿未应用。')
        finally:
            if previewed and not committed and self.dataset is ds and ds.data is pixels and self.view.image is image and self.render_ids()==ids:
                self.view.update_transfer([self.channels[i] for i in ids])
            self.volume_transfer_dialog=None;dialog.deleteLater()

    def _histogram_key(self,channel):
        if self.dataset is None:return None
        data=self.dataset.data
        return (id(self.dataset),id(data),tuple(data.shape),str(data.dtype),tuple(data.strides),self.current_frame,channel)

    def _volume_display_histogram(self,channel):
        if self.dataset is None or self._histogram_binding!=self._histogram_key(channel):return None
        from weiview.rendering.volume_transfer import display_histogram
        state=self.channels[channel];low=float(state['low'])
        high=max(float(state['high']),low+max(abs(low)*1e-6,1e-6))
        return display_histogram(self.hist.raw_counts,self.hist.edges,low,high,max(float(state.get('gamma',1)),.05))

    def histogram_range_changed(self,low,high,gamma):
        if self.dataset is None:return
        for field,value in ((self.low,low),(self.high,high),(self.gamma,gamma)):
            field.blockSignals(True);field.setValue(value);field.blockSignals(False)
        self.sync_gamma_slider()
        self.queue_display()

    def apply_display(self):
        self.display_timer.stop()
        c=self._display_channel
        if c is None or self.dataset is None:return
        if self.high.value()<=self.low.value():
            self.statusBar().showMessage('白场必须大于黑场');return
        # Use the actual uploaded channels. The all-hidden fallback follows
        # the combo, which may have changed without uploading a new volume.
        old_ids=self.sections.channel_ids
        s=self.channels[c]
        if self._opacity_dirty:
            from weiview.rendering.volume_transfer import with_opacity
            s=with_opacity(s,self._opacity_mode,self.opacity.value());self.channels[c]=s;self._opacity_dirty=False
        s.update(low=self.low.value(),high=self.high.value(),gamma=self.gamma.value(),visible=self.channel_on.isChecked())
        if sum(x['visible'] for x in self.channels)>4:
            s['visible']=False
            with QtCore.QSignalBlocker(self.channel_on):self.channel_on.setChecked(False)
            self.refresh_channel_tree(c)
            self.statusBar().showMessage('最多同时渲染 4 个通道，请先隐藏一个通道');return
        if self.render_ids()!=old_ids:self.render_data()
        else:self.view.update_transfer([self.channels[i] for i in self.render_ids()])
        self.sections.states=self.channels
        if self.pages.currentWidget() is self.sections:self.sections.refresh(force=False)
        self.refresh_channel_tree(c)
        self.hist.refresh_curves()
        for dialog in (self.threshold_dialog,self.spot_dialog):
            if dialog:dialog.refresh()
        self.arena_session.queue()

    def auto_range(self):
        if self.dataset is None:return
        lo,hi=sample_range(self.dataset.volume(self.current_frame,self.channel_combo.currentIndex()))
        self.low.setValue(lo);self.high.setValue(hi)

    def open_add_channels(self):
        from weiview.channels.channel_host import open_add_channels
        open_add_channels(self)

    def open_delete_channels(self):
        from weiview.channels.channel_host import open_delete_channels
        open_delete_channels(self)

    def open_resample(self):
        from weiview.preprocessing.resample_host import open_resample
        open_resample(self)

    def auto_range_all(self):
        if self.dataset is None or self.busy:return
        if self.display_timer.isActive() or self._opacity_dirty:self.apply_display()
        from weiview.data_io.data import sample_channel_ranges
        dataset=self.dataset;frame=self.current_frame;binding=self._creation_binding()
        before=copy.deepcopy(self.channels)
        def done(ranges):
            if (not self._creation_current(binding) or self.current_frame!=frame or self.channels!=before
                    or self.display_timer.isActive() or self._opacity_dirty):
                self.statusBar().showMessage('数据或显示已改变，未应用旧的自动色阶结果。',10000);return
            updated=copy.deepcopy(before)
            for state,(low,high) in zip(updated,ranges):state.update(low=low,high=high)
            self.channels[:]=updated
            # With all channels hidden, the combo may differ from the actual
            # uploaded fallback volume. Keep its transfer bound to those voxels.
            self.view.update_transfer([self.channels[i] for i in self.sections.channel_ids])
            self.sections.states=self.channels
            if self.pages.currentWidget() is self.sections:self.sections.refresh(force=False)
            self.channel_selected(self.channel_combo.currentIndex(),reset_thresholds=False,refresh_histogram=False)
            for dialog in (self.threshold_dialog,self.spot_dialog):
                if dialog:dialog.refresh()
        self.run_job('自动调整全部通道色阶',lambda:sample_channel_ranges(dataset,frame),done)

    def change_color(self):
        if self.dataset is None:return
        self.choose_channel_color(self.channel_combo.currentIndex())

    def choose_channel_color(self,c):
        if self.dataset is None or self.busy or not 0<=c<len(self.channels):return
        self.channel_combo.setCurrentIndex(c)
        s=self.channels[c]
        color=QtWidgets.QColorDialog.getColor(QtGui.QColor.fromRgbF(*s['color']),self,'通道颜色',QtWidgets.QColorDialog.DontUseNativeDialog)
        if color.isValid():
            s['color']=[color.redF(),color.greenF(),color.blueF()];self.apply_display();self.channel_selected(c,reset_thresholds=False,refresh_histogram=False)

    def show_dataset_view(self):
        """Open a single Z plane as an image rather than ray casting zero depth."""
        if self.dataset is not None and self.dataset.shape[-3]==1:
            self.sections.set_slice_plane('XY')
            self.set_view('slice')
        else:
            self.set_view('3d')

    def return_to_workspace(self):
        if self.pages.currentWidget() not in (self.view,self.sections):
            self.set_view(self._workspace_view)

    def workspace_view_state(self):
        return dict(mode=self._workspace_view,plane=self.sections.slice_plane,
                    indices=list(self.sections.indices),viewports=self.sections.viewport_states())

    def restore_workspace_view(self,state):
        self.sections.set_position(state['indices'],refresh=False)
        self.sections.set_slice_plane(state['plane'])
        self.set_view(state['mode'])
        self.sections.restore_viewports(state.get('viewports',{}))

    def replace_workspace_image(self,dataset,channels,*,frame,channel,preserve_measurements=False,
                                preserve_edit_history=True):
        from weiview.data_io.multiple_data import active_source_entry, scene_sources, source_entry

        active=active_source_entry(self)
        self.set_dataset(dataset,channels,project_path=self.project_path,preserve_edit_history=preserve_edit_history,
                         preserve_sources=True,preserve_measurements=preserve_measurements,
                         initial_frame=frame,initial_channel=channel)
        if self.dataset is not dataset:return False
        if active is None:scene_sources(self).append(source_entry(dataset))
        else:active['dataset']=dataset
        self.rebuild_tree()
        return True

    def set_view(self,mode,*,remember=True):
        if self.dataset is None:
            if getattr(self,'_volume_sources',None):
                self.pages.setCurrentWidget(self.empty)
                self.set_workspace_active('surpass')
            else:self.show_home()
            return
        if remember:self._workspace_view=mode
        self.set_workspace_active('surpass')
        if mode=='3d':self.pages.setCurrentWidget(self.view);self.view.request_render()
        else:self.pages.setCurrentWidget(self.sections);self.sections.set_mode(mode=='section')
        for plane, button in self.plane_tools.items():
            button.setCheckable(mode == 'slice')
            button.setChecked(mode == 'slice' and self.sections.slice_plane == plane)

    def orient_workspace(self, plane):
        """切片页切换实际截面，三维页只改变相机方向。"""
        if self.pages.currentWidget() is self.sections:
            self.show_slice_plane(plane)
        elif self.pages.currentWidget() is self.view:
            self.view.orient(plane)

    def show_slice_plane(self,plane):
        if self.dataset is None or self.busy:return
        self.sections.set_slice_plane(plane)
        self.set_view('slice')

    def refresh_slice_plane_menu(self):
        for plane,action in self.slice_plane_actions.items():
            action.setChecked(plane==self.sections.slice_plane)

    def show_display_controls(self):
        if self.dataset is None or self.busy:return
        if self.pages.currentWidget() not in (self.view,self.sections):self.return_to_workspace()
        else:self.set_workspace_active('surpass')
        self.editor_tabs.setCurrentIndex(0)
        self.display_tabs.setCurrentIndex(0)
        self.channel_combo.setFocus(QtCore.Qt.ShortcutFocusReason)

    def show_image_properties(self):
        if self.dataset is None or self.busy:return
        from weiview.data_io.image_properties import ImagePropertiesDialog
        dialog=ImagePropertiesDialog(self.dataset,self);dialog.exec_();dialog.deleteLater()

    def configure_camera(self):
        if self.dataset is None or self.busy:return
        from weiview.rendering.camera_settings import CameraSettingsDialog
        dataset=self.dataset;data=dataset.data;spacing=tuple(dataset.spacing);unit=dataset.unit
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        dialog=CameraSettingsDialog(self.view.camera_state(),unit=unit,parent=self)
        accepted=dialog.exec_()==QtWidgets.QDialog.Accepted
        state=dialog.state() if accepted else None;dialog.deleteLater()
        if not accepted:return
        if self.dataset is not dataset or dataset.data is not data or tuple(dataset.spacing)!=spacing or dataset.unit!=unit:
            self.statusBar().showMessage('当前图像或标定已变化，本次相机设置未应用。',12000);return
        self.view.restore_camera(state)
        with QtCore.QSignalBlocker(self.parallel):self.parallel.setChecked(state.get('parallel',False))
        self.set_view('3d')
        self.statusBar().showMessage('三维相机设置已应用；原始图像数据保持。',12000)

    def refresh_rotation_center_menu(self):
        available=self.dataset is not None and not self.busy
        selected=available and bool(self.view.selection.selection())
        center=self.view.rotation_center
        self.rotation_center_coordinates_action.setEnabled(available)
        self.rotation_center_action.setEnabled(selected)
        self.rotation_center_action.setToolTip('以当前可见选区的几何包围盒中点作为固定旋转中心；保持相机和当前视图。'
            if selected else '请先载入数据并选择可见实例；任务运行时不可更改旋转中心。')
        self.rotation_center_reset_action.setEnabled(available)
        self.rotation_center_reset_action.setChecked(center is None)
        detail='当前随相机焦点旋转。' if center is None else '当前固定中心：'+', '.join(f'{v:.6g}' for v in center)+f' {self.dataset.unit if self.dataset is not None else ""}。'
        self.rotation_center_reset_action.setToolTip(detail+'恢复后随相机焦点旋转；不移动相机或改变选区。')

    def configure_rotation_center(self):
        if self.dataset is None or self.busy:return
        from weiview.rendering.rotation_center_dialog import RotationCenterDialog
        dataset=self.dataset;data=dataset.data;spacing=tuple(dataset.spacing);unit=dataset.unit
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        camera=self.view.camera_state()
        dialog=RotationCenterDialog(self.view.rotation_center,camera['focal'],unit,parent=self)
        accepted=dialog.exec_()==QtWidgets.QDialog.Accepted
        center=dialog.center() if accepted else None;dialog.deleteLater()
        if not accepted:return
        if (self.dataset is not dataset or dataset.data is not data or tuple(dataset.spacing)!=spacing or dataset.unit!=unit
                or self.busy or self._window_closed or self.view.camera_state()!=camera):
            self.statusBar().showMessage('当前图像、标定或相机已变化，本次旋转中心未应用。',12000);return
        if center==self.view.rotation_center:
            self.statusBar().showMessage('旋转中心未变化；当前视图保持。',12000);return
        self.view.set_rotation_center(center);self.refresh_rotation_center_menu()
        detail='随相机焦点' if center is None else ', '.join(f'{v:.6g}' for v in center)+' '+unit
        self.statusBar().showMessage('旋转中心已更新：'+detail+'；相机与当前视图保持。',12000)

    def set_rotation_center_from_selection(self):
        if self.dataset is None or self.busy:return
        bounds=self.view.selection.selected_bounds()
        if bounds is None:
            self.statusBar().showMessage('当前选区没有可用的可见几何；旋转中心保持。',12000);return
        center=tuple((bounds[i]+bounds[i+1])*.5 for i in (0,2,4))
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        self.view.set_rotation_center(center)
        self.refresh_rotation_center_menu()
        coordinates=', '.join(f'{v:.6g}' for v in center)
        self.statusBar().showMessage(f'旋转中心已设为选区包围盒中点：{coordinates} {self.dataset.unit}；相机与当前视图保持。',12000)

    def reset_rotation_center(self):
        if self.dataset is None or self.busy:return
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        self.view.set_rotation_center(None)
        self.refresh_rotation_center_menu()
        self.statusBar().showMessage('已恢复随相机焦点旋转；相机与当前视图保持。',12000)

    def toggle_navigation(self):
        if self.dataset is None or self.busy:return
        if self.navigation_dialog is None:
            from weiview.rendering.navigation_dialog import NavigationDialog
            dialog=NavigationDialog(self)
            dialog.locateRequested.connect(self.navigate_to_position)
            dialog.cameraRequested.connect(self.navigate_camera)
            dialog.finished.connect(lambda _:self.navigation_action.setChecked(False))
            self.navigation_dialog=dialog
        dialog=self.navigation_dialog
        if dialog.isVisible():dialog.reject()
        else:
            self.refresh_navigation();dialog.show();self.navigation_action.setChecked(True)

    def refresh_navigation(self):
        if self.navigation_dialog is not None and self.dataset is not None:
            self.navigation_dialog.set_state(self.dataset,self.sections.indices,self.current_frame)
            self.navigation_dialog.set_task_enabled(not self.busy)

    def navigate_to_position(self,indices,frame):
        dialog=self.navigation_dialog
        if self.busy or self.dataset is None or dialog is None or dialog.dataset is not self.dataset:return
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        self.sections.set_position(indices,refresh=False)
        frame=min(self.dataset.n_frames-1,max(0,int(frame)))
        with QtCore.QSignalBlocker(self.time_slider):self.time_slider.setValue(frame)
        self.set_frame(frame,refresh_sections=False)
        self.set_view('section')
        self.refresh_navigation()

    def navigate_camera(self,command):
        dialog=self.navigation_dialog
        if self.busy or self.dataset is None or dialog is None or dialog.dataset is not self.dataset:return
        if command in ('XY','XZ','YZ'):
            self.set_view('3d');self.view.orient(command)
        elif command in ('fit','reset'):self.fit_current(command=='reset')

    def fit_current(self,reset=False):
        if self.dataset is None or self.busy:return
        if self.pages.currentWidget()==self.sections:
            if reset:self.sections.fit_canvases()
            else:self.sections.fit_visible()
        else:self.view.fit(reset)

    def fullscreen(self):
        if self.isFullScreen():self.showNormal()
        else:self.showFullScreen()

    def set_workspace_active(self,name):
        self._workspace_buttons[name].setChecked(True)
        hidden=name in ('arena','home','stats');canvas=name=='surpass'
        if not canvas:
            self.stop_time_playback()
            self.time_slider.cancel_pending(self.current_frame)
            self.time_slider.setSliderDown(False)
            self.view.navigation.stop()
        if hidden and not self.scene_sidebar.isHidden():self._arena_split_sizes=self.splitter.sizes()
        self.scene_sidebar.setVisible(not hidden);self.camera_tools.setVisible(canvas);self.time_controls.setVisible(canvas)
        self.scene_mode.setVisible(canvas and self.pages.currentWidget() is self.view)
        self.view_header.setVisible(canvas)
        self.dataset_label.setVisible(canvas)
        if not hidden and self._arena_split_sizes is not None:
            self.splitter.setSizes(self._arena_split_sizes);self._arena_split_sizes=None

    def show_home(self):
        if self.busy:
            self.brand_header.setChecked(self.pages.currentWidget() is self.empty)
            self.statusBar().showMessage('任务正在进行，完成后可返回主页。',5000);return
        self.set_workspace_active('home');self.pages.setCurrentWidget(self.empty)

    def adapt_to_screen(self,fill=False):
        from weiview.app.screen_layout import fitted_geometry, window_screen, frame_margins
        screen=window_screen(self)
        if screen is None:return
        available=screen.availableGeometry()
        if not available.isValid():return
        margins=frame_margins(self)
        cap=fitted_geometry(QtCore.QRect(available.topLeft(),available.size()),available,frame_margins=margins)
        self.setMinimumSize(min(840,cap.width()),min(540,cap.height()))
        if self.isMaximized() or self.isFullScreen():return
        current=self.geometry()
        if fill:current=QtCore.QRect(available.x()+12,available.y()+24,min(1460,available.width()-24),min(930,available.height()-48))
        geometry=fitted_geometry(current,available,frame_margins=margins)
        if geometry!=self.geometry():self.setGeometry(geometry)

    def showEvent(self,event):
        super().showEvent(event)
        from weiview.app.screen_layout import watch_screen
        watch_screen(self,self.adapt_to_screen)

    def toggle_ruler(self):
        if self.dataset is None or self.busy:
            return
        self.return_to_workspace()
        if self.pages.currentWidget()==self.sections:
            enabled=not self.sections.canvases['XY'].measuring
            self.sections.set_measuring(enabled)
            self.statusBar().showMessage('在切片上依次点击两个端点测量距离' if enabled else '已关闭切片标尺')
        else:
            enabled=not (self.view.distance and self.view.distance.GetEnabled())
            self.view.set_ruler(enabled);self.statusBar().showMessage(f'标尺单位：{self.dataset.unit}；在三维空间中设置两个端点')

    def refresh_measurements(self):
        self.sections.set_measurement_records(self.measurement_records)
        if self.measurement_dialog:
            self.measurement_dialog.set_records(self.measurement_records,can_undo=self._measurement_undo is not None,source=self.dataset)

    def record_measurement(self,payload):
        ds=self.dataset
        if self.busy or self._window_closed or ds is None:return
        if (payload['dataset'] is not ds or payload['data'] is not ds.data or payload['shape']!=tuple(ds.shape)
                or payload['spacing']!=tuple(ds.spacing) or payload['unit']!=ds.unit or payload['frame']!=self.current_frame
                or payload['channels']!=list(self.sections.channel_ids or [0])):return
        from weiview.measurements.measurement_core import make_measurement
        try:
            record=make_measurement(id=self._next_measurement_id,plane=payload['plane'],frame=payload['frame'],channels=payload['channels'],
                slice_index=payload['slice_index'],points_uv=payload['points_uv'],shape=ds.shape,spacing=ds.spacing,unit=ds.unit,source=str(ds.source))
        except ValueError as exc:self.statusBar().showMessage(str(exc),12000);return
        self._measurement_undo=self.measurement_records;self.measurement_records=[*self.measurement_records,record];self._next_measurement_id+=1
        self.refresh_measurements();self.sections.canvases[record['plane']].clear_pending_measurement()

    def open_measurements(self):
        if self.dataset is None or self.busy or self._window_closed:return
        if self.measurement_dialog:self.measurement_dialog.show();return
        from weiview.measurements.measurement_dialog import MeasurementDialog
        dialog=MeasurementDialog(self);self.measurement_dialog=dialog
        dialog.set_records(self.measurement_records,can_undo=self._measurement_undo is not None,source=self.dataset)
        dialog.locateRequested.connect(self.locate_measurement)
        dialog.renameRequested.connect(self.rename_measurement)
        dialog.deleteRequested.connect(self.delete_measurements)
        dialog.undoRequested.connect(self.undo_measurement)
        dialog.exportRequested.connect(self.export_measurements)
        dialog.exportSelectedRequested.connect(self.export_measurements)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose,True)
        dialog.finished.connect(lambda _:setattr(self,'measurement_dialog',None));dialog.show()

    def rename_measurement(self,identity,name):
        if self.busy or self._window_closed:return
        if not isinstance(name,str) or not name.strip():raise ValueError('测量名称不能为空。')
        if not any(r['id']==identity for r in self.measurement_records):return
        self._measurement_undo=self.measurement_records
        self.measurement_records=[dict(r,name=name.strip()) if r['id']==identity else r for r in self.measurement_records];self.refresh_measurements()

    def delete_measurements(self,identities):
        if self.busy or self._window_closed:return
        selected=set(identities)
        if not any(r['id'] in selected for r in self.measurement_records):return
        self._measurement_undo=self.measurement_records
        self.measurement_records=[r for r in self.measurement_records if r['id'] not in selected];self.refresh_measurements()

    def undo_measurement(self):
        if self.busy or self._window_closed or self._measurement_undo is None:return
        self.measurement_records=self._measurement_undo;self._measurement_undo=None;self.refresh_measurements()

    def locate_measurement(self,identity):
        if self.busy or self._window_closed or self.dataset is None:return
        record=next((r for r in self.measurement_records if r['id']==identity),None)
        if record is None:return
        points=record['points_xyz'];spacing=record['spacing_xyz'];bounds=self.sections.display_roi
        if bounds and any(not (lo-.5)*step<=value<=(hi+.5)*step
                          for point in points for value,(lo,hi),step in zip(point,bounds,spacing)):
            self.statusBar().showMessage('测量端点超出当前 ROI。请扩大或清除 ROI 后再定位。',10000)
            return
        center=[(a+b)/2/step for a,b,step in zip(points[0],points[1],spacing)]
        self.stop_time_playback()
        self.set_frame(record['frame'])
        self.set_view('section')
        self.sections.set_position(center)
        self.sections.canvases[record['plane']].fit()

    def export_measurements(self, identities=None):
        if self.busy or self._window_closed or self.dataset is None or not self.measurement_records:
            return
        from weiview.app.save_paths import choose_save_path, save_error
        from weiview.data_io.project_io import staged_file_bundle
        from weiview.measurements.measurement_core import export_csv

        binding = self.image_processing_binding()
        source = self.measurement_records
        dialog = self.measurement_dialog if identities is not None else None
        if identities is None:
            title, name = '导出全部切片测量记录', 'measurements.csv'
            records = copy.deepcopy(source)
        else:
            identities = tuple(identities)
            by_id = {record['id']: record for record in source}
            records = copy.deepcopy([by_id[key] for key in identities if key in by_id])
            title, name = '导出选中切片测量记录', 'selected_measurements.csv'
        if not records:
            return
        path = choose_save_path(self, title, self.save_destination(name), 'CSV (*.csv)', '.csv', ('.csv',))
        if not path:
            return
        if (self._window_closed or self.measurement_records is not source or not self.image_processing_current(binding)
                or (dialog is not None and (self.measurement_dialog is not dialog or tuple(dialog.selected_ids()) != identities))):
            self.statusBar().showMessage('测量来源或选区已改变，请重新导出。', 12000)
            return

        def write():
            try:
                with staged_file_bundle((path,), prefix='measurement-save-') as staging:
                    export_csv(staging / path.name, records)
            except OSError as error:
                raise OSError(save_error(path, error)) from error
            return path

        def saved(result):
            self.settings.setValue('last_save_directory', str(result.parent))
            self.statusBar().showMessage(f'已导出 {len(records)} 条测量记录 · {result}', 12000)

        self.run_job(title, write, saved)

    def preview_frame(self,t):
        self.set_frame(t,preview_frame=True)

    def set_frame(self,t,*,refresh_sections=True,refresh_selection=True,preview_frame=False):
        self.time_slider.cancel_pending(t)
        if self._building or self.dataset is None or t==self.current_frame:return
        self.current_frame=t;self.sections.t=t;self.update_time_label()
        self.render_data(preview_frame=preview_frame)
        self.edit_history.refresh()
        if refresh_sections and self.pages.currentWidget() is self.sections:self.sections.refresh(force=False)
        for obj in self.objects:self.view.set_object_visible(obj['id'],self.object_visible(obj),refresh_selection=False)
        if self._pending_creation:self.refresh_creation_preview()
        if refresh_selection:self.view.selection.refresh_visibility()
        c=max(0,self.channel_combo.currentIndex())
        counts,edges=histogram(self.dataset.volume(t,c));self.hist.set_counts(counts,self.channels[c]['color'],edges)
        self.hist.refresh_curves()
        self._histogram_binding=self._histogram_key(c)
        self.refresh_navigation()
        if self.animation_export is None:
            if self.threshold_dialog:self.threshold_dialog.schedule()
            if self.spot_dialog:self.spot_dialog.schedule()

    def _update_voxel_readout(self):
        from weiview.app.workbench_ui import update_voxel_readout
        in_slices = self.pages.currentWidget() is self.sections
        self.voxel_label.setVisible(in_slices or self.dataset is None or self.dataset.n_frames == 1)
        if in_slices:
            update_voxel_readout(self.voxel_label, self.sections)
        else:
            self.voxel_label.setText('')

    def update_time_controls(self,enabled=None):
        count=self.dataset.n_frames if self.dataset is not None else 0
        multiple=count>1
        available=not self.busy if enabled is None else enabled
        self.play.setVisible(multiple);self.time_slider.setVisible(multiple)
        self.play.setEnabled(multiple and available);self.time_slider.setEnabled(multiple and available)
        self._update_voxel_readout()
        self.update_time_label()

    def update_time_label(self):
        count=self.dataset.n_frames if self.dataset is not None else 0
        text=f'T  {self.current_frame+1} / {count}' if count>1 else '单帧数据' if count else '未载入数据'
        controller=self.lifetime_dialog
        series=controller.data.get('time_series') if controller and controller.data else None
        if series and self.current_frame<len(series['names']):
            text+=' · '+series['names'][self.current_frame]
        times=self.dataset.frame_times if self.dataset is not None else None
        if times is not None:
            value=times[self.current_frame];text+=f' · {value:.6g} s'
            self.time_label.setToolTip(f'帧时间：{value:.17g} s\n时间参考：{self.dataset.time_origin or "相对时间"}')
        else:self.time_label.setToolTip('帧时间未知；不将帧编号推定为秒。' if count else '')
        self.time_label.setText(text)

    def stop_time_playback(self):
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.play.setIcon(icon('play'))

    def toggle_play(self):
        if self.play_timer.isActive():self.stop_time_playback()
        elif not self.busy and not self.time_controls.isHidden() and self.dataset and self.dataset.n_frames>1:
            self.play_timer.start(200);self.play.setIcon(icon('pause'))

    def next_frame(self):
        if self.busy or self.dataset is None or (self.lifetime_dialog and self.lifetime_dialog.running):return
        self.preview_frame((self.current_frame+1)%self.dataset.n_frames)

    def choose_analysis(self,kind):
        self.kind_combo.setCurrentIndex(self.kind_combo.findData(kind))
        self.editor_tabs.setCurrentIndex(1)
        if self.dataset:self.set_view('3d')

    def analysis_changed(self,*_):
        kind=self.kind_combo.currentData()
        visible={
            'surface':{'threshold','sigma','min_voxels','background_sigma','split_distance','measure_morphology'},
            'spots':{'threshold','diameter','spot_ellipsoid','spot_diameter_z','spot_background_sigma','spot_fit_method','spot_quality_min','spot_quality_max'},
            'cells':{'threshold','seed_distance','min_voxels','measure_morphology'},
            'filaments':{'threshold','min_voxels','allow_loops'},
            'coloc':{'threshold','threshold_b','channel_b'},
            'process':{'sigma','method','iterations'},
            'crop':set(),
            'tracks':{'threshold','diameter','spot_ellipsoid','spot_diameter_z','spot_background_sigma','spot_quality_min','spot_quality_max','track_distance','track_gap','track_min_length','track_motion','track_min_duration'},
        }.get(kind,set())
        if kind=='spots' and self.spot_fit_method.currentData()!='nominal':visible.add('spot_region_threshold')
        if kind=='spots' or (kind=='tracks' and self.track_motion.currentData()!='overlap'):visible.add('auto_threshold')
        if kind=='tracks' and self.track_motion.currentData()=='expert':visible.add('track_intensity_weight')
        if kind=='tracks' and self.track_motion.currentData()=='connected_components':
            visible.difference_update(('track_distance','track_gap'))
            visible.add('spot_fit_method')
            if self.spot_fit_method.currentData()!='nominal':visible.add('spot_region_threshold')
        if kind=='tracks' and self.track_motion.currentData()=='overlap':
            visible={'track_motion','track_min_length','track_min_duration','track_overlap_min','track_divisions','track_label_source'}
            if self.track_label_source.currentData()=='detect':visible.update(('threshold','seed_distance','min_voxels'))
        for key,(label,w) in self.param_rows.items():
            label.setVisible(key in visible);w.setVisible(key in visible)
        from weiview.spots.spot_preview import spot_fit_choices
        with QtCore.QSignalBlocker(self.spot_fit_method):
            for key,title in spot_fit_choices(self.spot_ellipsoid.isChecked()):self.spot_fit_method.setItemText(self.spot_fit_method.findData(key),title)
        self.param_rows['spot_fit_method'][0].setText('尺寸估计' if self.spot_ellipsoid.isChecked() else '球径估计')
        self.threshold.setEnabled(not ((kind=='spots' or (kind=='tracks' and self.track_motion.currentData()!='overlap')) and self.auto_threshold.isChecked()))
        self.roi_box.setVisible(kind!='tracks')
        self.creation_time_scope.setVisible(kind in ('spots','surface','cells','filaments'))
        self.creation_spatial_controls()
        self.preview_button.setVisible(kind in ('surface','spots'))
        self.preview_button.setText('斑点预览 / 质量筛选…' if kind=='spots' else '阈值预览…')
        self.param_rows['sigma'][0].setText('平滑 σ（物理单位）' if kind=='surface' else '平滑 σ（体素）')
        hints={
            'surface':'选择源通道 → 预览阈值 → 创建表面。\n可选局部背景扣除和粘连对象拆分；统计使用原始强度。',
            'spots':'设置检测直径与原始强度阈值，再预览质量区间。\n可选局部背景与区域拟合。等效球/内切球径不代表真实形态。',
            'cells':'阈值掩膜 → 物理距离变换 → 种子分水岭。\n本版本实现强度分割，不等同于专有机器学习分类器。',
            'filaments':'阈值分割 → 三维骨架 → 图连接与长度统计。\n适合连续细丝；不是专有 Autopath 算法。',
            'coloc':'计算 Pearson 与阈值化 Manders 系数。\n请先确认两个通道空间配准；低信号相关性需谨慎解释。',
            'process':'打开处理预览，比较原图和结果后，可应用到工作区或导出。',
            'crop':'ROI 坐标对应原始体素。应用后，切片与三维体渲染显示选区。勾选后，分析也限定在此区域。',
            'tracks':'逐帧检测与关联；对象页可编辑观察点和母女连接。\n谱系采用恒速预测与第二女点候选；需检查误关联。\n速度单位为物理距离 / 帧，历时与观测数分开。'
        }
        self.algorithm_hint.setText(hints.get(kind,''))
        if kind=='tracks' and self.track_motion.currentData()=='expert':
            self.algorithm_hint.setText('恒速预测 + 原始平均强度；默认两项等权，距离门始终生效。\n强度变化大时请降低权重；本模式不推断分裂。\n使用维观公开定义的代价函数，不等同于厂商专有算法。')
        if kind=='tracks' and self.track_motion.currentData()=='overlap':
            self.algorithm_hint.setText('仅相邻帧标签关联：交集 / 两对象较小体素数 ≥ 下限。\n每个女点最多一个母点；可允许两个女点。\n场景来源须为同通道每帧恰好一个可见Surface/Cells；不跨空帧补连。')
        if kind=='tracks' and self.track_motion.currentData()=='connected_components':
            shape='椭球' if self.spot_ellipsoid.isChecked() else '球体'
            self.algorithm_hint.setText(f'相邻帧物理{shape}正体积相交即连接，纯相切不连；不跨空帧。\n保留全部分叉和汇合；最少观察点／历时按整个连通组筛选。\n轨迹段ID与连通组（谱系）ID分开；默认同组同色，不推定生物学相互作用。')
        if self.spot_ellipsoid.isChecked() and (kind=='spots' or kind=='tracks' and self.track_motion.currentData()!='overlap'):
            if kind=='spots':self.algorithm_hint.setText('设置 XY/Z 估计直径与原始强度阈值，再预览质量区间。\n可选局部背景与区域拟合；椭球是形态近似，不代表真实边界。')
            self.algorithm_hint.setText(self.algorithm_hint.text()+'\nZ 椭球模型：XY/Z 尺寸参与检测、拟合与统计；不是实测 PSF 反卷积。')
        self.pixel_button.setVisible(kind=='surface')
        self.filament_button.setVisible(kind=='filaments')
        self.track_button.setVisible(kind=='tracks')
        self.coloc_button.setVisible(kind=='coloc')
        self.run_button.setText('应用显示裁剪' if kind=='crop' else '打开图像处理…' if kind=='process'
                                else '计算预览' if kind in OBJECT_KINDS else '运行计算')
        symbol = {'crop': 'roi', 'process': 'sliders-horizontal'}.get(kind, 'eye' if kind in OBJECT_KINDS else 'play')
        self.run_button.setIcon(icon(symbol, role='on_accent'))
        self.creation_inputs_changed()
        self.update_creation_controls()

    def creation_spatial_controls(self,*_):
        supported=self.kind_combo.currentData() in ('spots','surface','cells','filaments')
        self.creation_full_image_final.setVisible(supported)
        self.creation_full_image_final.setEnabled(supported and self.crop_scope.isChecked())

    def creation_final_enabled(self):
        return (self.kind_combo.currentData() in ('spots','surface','cells','filaments')
                and self.crop_scope.isChecked() and self.creation_full_image_final.isChecked())

    def open_regions(self):
        if self.dataset is None or self.busy:
            return
        from weiview.scene.roi_list import RegionDialog
        if self._roi_edit_timer.isActive():
            self._roi_edits_changed(remember=True)
        dialog = RegionDialog(self)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        dialog.open()

    def roi_bounds(self):
        self.view.roi.flush()
        ranges=[(a.value(),b.value()) for a,b in self.roi_fields]
        if any(b<a for a,b in ranges):raise ValueError('ROI 上限必须大于等于下限。')
        return ranges

    def verify_roi_export_bounds(self,bounds):
        if bounds is None:return True
        try:current=self.roi_bounds()
        except ValueError:current=None
        if current==bounds:return True
        self.statusBar().showMessage('选择文件期间 ROI 选区已改变，请重新导出。',8000)
        return False

    def _full_roi_bounds(self):
        return tuple((0,n-1) for n in self.dataset.shape[-3:][::-1])

    def roi_state(self, bounds=None):
        from weiview.app.edit_history import RoiState
        self.view.roi.flush()
        return RoiState(tuple(bounds if bounds is not None else self.view.roi.bounds),self.clip_enabled,
                        self.view.roi.requested_visible,self.crop_scope.isChecked(),
                        self.creation_full_image_final.isChecked(),self.saved_regions)

    def roi_can_clear(self):
        return (self.clip_enabled or self.view.roi.requested_visible or self.sections.roi_drawing
                or self.crop_scope.isChecked()
                or tuple((a.value(),b.value()) for a,b in self.roi_fields)!=self._full_roi_bounds())

    def restore_roi(self,state,*,position=None):
        self.saved_regions = state.saved_regions
        self.sections.set_roi_drawing(False)
        self.view.roi.set_bounds(state.bounds)
        self.clip_enabled=state.clipped
        self.view.roi.set_visible(state.visible)
        self.crop_scope.setChecked(state.analysis_scope)
        self.creation_full_image_final.setChecked(state.full_image_final)
        self._roi_from_box(state.bounds,position=position)
        self.edit_history.refresh()

    def clear_roi(self):
        if self.dataset is None or self.busy:return
        if self._roi_edit_timer.isActive():self._roi_edits_changed(remember=True)
        from weiview.app.edit_history import RoiState
        previous=self.roi_state()
        indices=tuple(self.sections.indices)
        cleared=RoiState(self._full_roi_bounds(),False,False,False,False,self.saved_regions)
        self.restore_roi(cleared)
        if previous!=cleared:self.edit_history.record_roi(previous,indices)
        self.statusBar().showMessage('已清除 ROI，恢复完整图像。',5000)

    def toggle_slice_roi(self):
        """保留当前切面，从其他页面进入时恢复上次的切片布局。"""
        if self.dataset is None or self.busy:
            return
        if self.pages.currentWidget() is not self.sections:
            self.set_view('section' if self._workspace_view == 'section' else 'slice')
        self.slice_roi_button.click()

    def _set_slice_roi_drawing(self, enabled):
        self.sections.set_roi_drawing(enabled and not self.busy and self.pages.currentWidget() is self.sections)
        self._sync_slice_roi_button(self.sections.roi_drawing)
        if self.sections.roi_drawing:
            hint = ('虚线标出当前选区。左键拖出新矩形，按 Esc 取消。' if self.sections.display_roi
                    else '左键拖出矩形，松开后仅显示选区。按 Esc 取消框选。')
            self.statusBar().showMessage(hint,8000)

    def _sync_slice_roi_button(self, enabled):
        with QtCore.QSignalBlocker(self.slice_roi_button):self.slice_roi_button.setChecked(enabled)
        self.edit_history.refresh()

    def _apply_slice_roi(self, axes, pairs):
        if self.dataset is None or self.busy:return
        if self._roi_edit_timer.isActive():self._roi_edits_changed(remember=True)
        from dataclasses import replace
        previous=self.roi_state()
        indices=tuple(self.sections.indices)
        bounds=list(previous.bounds)
        for axis,pair in zip(axes,pairs):bounds[axis]=pair
        current=replace(previous,bounds=tuple(bounds),clipped=True)
        self.restore_roi(current)
        if current!=previous:self.edit_history.record_roi(previous,indices)
        self.statusBar().showMessage('已固定显示 ROI，可在正交截面继续调整其他轴。',6000)

    def _capture_roi_drag_position(self):
        self._roi_drag_position=tuple(self.sections.indices)

    def _preview_roi_bounds(self,bounds):
        # Clamp from the drag's starting cursor so preview motion does not accumulate.
        self._roi_from_box(bounds,position=self._roi_drag_position)

    def _record_roi_bounds(self, previous):
        if self.dataset is not None:
            self.edit_history.record_roi(self.roi_state(previous),self._roi_drag_position)

    def _crop_planes(self):
        from weiview.scene.roi_box_core import world_edges
        if self.clip_enabled and self.view.roi.bounds:
            return world_edges(self.view.roi.bounds, self.dataset.shape[-3:], self.dataset.spacing)

    def _update_roi_display(self,*,position=None):
        bounds=self.view.roi.bounds if self.clip_enabled else None
        self.view.set_crop(self._crop_planes())
        self.sections.set_display_roi(bounds,refresh=self.pages.currentWidget() is self.sections,position=position)
        if self.scalar_workspace is not None:
            self.scalar_workspace.controller.schedule_lifetime_histogram()

    def set_roi_visible(self,enabled):
        if self.dataset is None or self.busy:
            self._roi_visibility_changed(self.view.roi.requested_visible);return
        if enabled:
            if self._roi_edit_timer.isActive():self._roi_edits_changed(remember=True)
            try:self.view.roi.set_bounds(self.roi_bounds())
            except ValueError as exc:
                self._roi_visibility_changed(False);self.error(str(exc));return
            self.set_view('3d')
        self.view.roi.set_visible(enabled)

    def toggle_view_roi(self,enabled):
        if enabled and self.dataset is not None and not self.busy:
            self.choose_analysis('crop')
        self.set_roi_visible(enabled)

    def _roi_visibility_changed(self,visible):
        if visible:self.stop_external_tools()
        buttons=(self.roi_action,self.roi_handles,self.view_roi_button)
        blockers=[QtCore.QSignalBlocker(w) for w in buttons]
        for button in buttons:button.setChecked(visible)
        del blockers
        enabled=not self.busy and not visible
        self.view.selection.set_enabled(enabled);self.scene_mode.setEnabled(enabled)
        self.edit_history.refresh()

    def _roi_from_box(self,bounds,*,position=None):
        self._roi_edit_timer.stop()
        self.roi_draft_warning.hide()
        blockers=[QtCore.QSignalBlocker(w) for pair in self.roi_fields for w in pair]
        for fields,pair in zip(self.roi_fields,bounds):
            for field,value in zip(fields,pair):field.setValue(value)
        del blockers
        self.creation_inputs_changed()
        self._update_roi_display(position=position)
        self.edit_history.refresh()

    def _roi_edits_changed(self, *, remember=False):
        if self.dataset is None:return
        self._roi_edit_timer.stop()
        bounds=[(a.value(),b.value()) for a,b in self.roi_fields]
        self.creation_inputs_changed()
        previous=self.roi_state() if remember else None
        indices=tuple(self.sections.indices)
        try:self.view.roi.set_bounds(bounds)
        except ValueError:
            self.roi_draft_warning.show()
            self.edit_history.refresh()
            return # keep last valid box while a numeric draft is reversed
        self.roi_draft_warning.hide()
        self._update_roi_display()
        if previous is not None and previous.bounds!=self.view.roi.bounds:
            self.edit_history.record_roi(previous,indices)
        else:self.edit_history.refresh()

    def reset_crop(self):
        if self.dataset is None:return
        self.roi_draft_warning.hide()
        for (lo,hi),n in zip(self.roi_fields,self.dataset.data.shape[-3:][::-1]):
            lo.setRange(0,n-1);hi.setRange(0,n-1);lo.setValue(0);hi.setValue(n-1)
        self.view.set_crop(None);self.clip_enabled=False
        self._roi_edit_timer.stop()
        self.view.roi.set_bounds(self._full_roi_bounds())
        self.sections.set_roi_drawing(False)
        self.sections.set_display_roi(None,refresh=False)

    def _analysis_call(self,kind,volume,params,spacing):
        from weiview.analysis.analysis_dispatch import analyze
        return analyze(kind,volume,params,spacing)

    def current_params(self):
        automatic=self.auto_threshold.isChecked() and (self.kind_combo.currentData()=='spots' or (self.kind_combo.currentData()=='tracks' and self.track_motion.currentData()!='overlap'))
        params=dict(threshold=None if automatic else self.threshold.value(),sigma=self.sigma.value(),min_voxels=self.min_voxels.value(),
                    background_sigma=self.background_sigma.value(),split_distance=self.split_distance.value(),
                    diameter=self.diameter.value(),seed_distance=self.seed_distance.value(),
                    track_distance=self.track_distance.value(),track_gap=self.track_gap.value(),
                    track_min_length=self.track_min_length.value(),track_motion=self.track_motion.currentData(),
                    track_min_duration=self.track_min_duration.value(),track_overlap_min=self.track_overlap_min.value(),
                    track_intensity_weight=self.track_intensity_weight.value(),
                    track_divisions=self.track_divisions.isChecked(),track_label_source=self.track_label_source.currentData(),
                    method=self.process_method.currentData(),iterations=self.iterations.value(),
                    spot_diameter_z=self.spot_diameter_z.value(),spot_ellipsoid=self.spot_ellipsoid.isChecked(),spot_background_sigma=self.spot_background_sigma.value(),
                    spot_fit_method=self.spot_fit_method.currentData(),spot_region_threshold=self.spot_region_threshold.value(),
                    spot_quality_min=self.spot_quality_min.value(),spot_quality_max=self.spot_quality_max.value(),
                    threshold_b=self.threshold_b.value())
        kind=self.kind_combo.currentData()
        if kind == 'filaments':
            params['allow_loops'] = self.allow_loops.isChecked()
        if kind in ('surface','cells') and self.measure_morphology.isChecked():params['measure_morphology']=True
        if kind in self.classification_enabled_kinds:
            params['classifications']=copy.deepcopy(self.classification_profiles[kind])
        return params

    def set_classification_profile(self,kind,configuration,*,enabled=True):
        if kind not in ('spots','surface','cells'):raise ValueError('此类型不支持创建分类。')
        from weiview.classification.classifications import normalize_config
        config=normalize_config(configuration,portable=True)
        self.classification_profiles[kind]=config
        if enabled:self.classification_enabled_kinds.add(kind)
        else:self.classification_enabled_kinds.discard(kind)
        self.update_classification_profile_controls()

    def toggle_classification_profile(self,enabled):
        kind=self.kind_combo.currentData()
        if kind not in ('spots','surface','cells'):return
        if enabled:
            if kind not in self.classification_profiles:
                from weiview.classification.classifications import normalize_config
                self.classification_profiles[kind]=normalize_config(None)
            self.classification_enabled_kinds.add(kind)
        else:self.classification_enabled_kinds.discard(kind)
        self.update_classification_profile_controls()

    def update_classification_profile_controls(self,*_):
        if not hasattr(self,'classification_enabled_checkbox'):return
        kind=self.kind_combo.currentData();supported=kind in ('spots','surface','cells') and self.dataset is not None
        self.classification_enabled_checkbox.blockSignals(True)
        self.classification_enabled_checkbox.setChecked(kind in self.classification_enabled_kinds)
        self.classification_enabled_checkbox.blockSignals(False)
        self.classification_enabled_checkbox.setEnabled(supported)
        self.classification_profile_button.setEnabled(supported)
        count=len(self.classification_profiles.get(kind,{}).get('groups',[]))
        self.classification_profile_note.setText(f'{count} 个属性分类组；随创建参数保存。' if count else '尚未设置分类；可随创建参数保存并用于批处理。')
        self.creation_inputs_changed()

    def open_classification_profile(self):
        if self.busy or self.dataset is None:return
        kind=self.kind_combo.currentData()
        if kind not in ('spots','surface','cells'):return
        self.open_classifications(profile_kind=kind)

    def open_classifications(self,obj=None,*,profile_kind=None):
        if self.busy or self.dataset is None:return
        if profile_kind is None:
            obj=obj or self.selected_object()
            if obj is None or obj['kind'] not in ('spots','surface','cells'):
                self.statusBar().showMessage('请先选择斑点、表面或细胞组件。',12000);return
        if self.label_dialog or self.surface_cut_dialog:
            self.statusBar().showMessage('绘制或切割草稿仍打开，请先处理并关闭该草稿。',15000);return
        if self.classification_dialog:
            dialog=self.classification_dialog
            if dialog.obj is obj and dialog.profile_kind==profile_kind:dialog.show()
            else:self.statusBar().showMessage('另一分类草稿仍打开，请先处理并关闭。',15000)
            return
        from weiview.classification.classification_dialog import ClassificationDialog
        config=self.classification_profiles.get(profile_kind) if profile_kind else obj['params'].get('classifications')
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        dialog=ClassificationDialog(self,obj,profile_kind=profile_kind,configuration=config);self.classification_dialog=dialog
        def finished(_):
            if self.classification_dialog is dialog:self.classification_dialog=None
            dialog.deleteLater()
        dialog.finished.connect(finished);dialog.show()

    def classify_object(self,obj,configuration,*,prepared=None,colorize=True,on_done=None,on_discard=None,cancel_event=None,on_finished=None,accept_if=None):
        if self.busy or not any(o is obj for o in self.objects) or obj['kind'] not in ('spots','surface','cells'):return False
        from threading import Event
        from weiview.classification.classifications import normalize_config
        from weiview.analysis.analysis_dispatch import apply_classifications
        config=normalize_config(configuration);dataset=self.dataset;data=dataset.data;spacing=tuple(dataset.spacing);unit=dataset.unit
        prior=obj['result'];frame,channel=obj['frame'],obj['channel'];prior_config=copy.deepcopy(obj['params'].get('classifications'))
        event=cancel_event if cancel_event is not None else Event()
        def calculate():
            if prepared is not None:return prepared
            try:return apply_classifications(prior,dict(classifications=config),spacing=spacing,cancel=event.is_set)
            except InterruptedError:return None
        def done(result):
            if event.is_set() or result is None:
                self.statusBar().showMessage('分类已取消，原对象未改变。',10000)
                if on_discard:on_discard()
                return
            if (self.dataset is not dataset or dataset.data is not data or tuple(dataset.spacing)!=spacing or dataset.unit!=unit
                    or not any(o is obj for o in self.objects) or obj['result'] is not prior or obj['frame']!=frame or obj['channel']!=channel
                    or obj['params'].get('classifications')!=prior_config or (accept_if is not None and not accept_if())):
                self.statusBar().showMessage('分类来源已改变，迟到结果已丢弃。',12000)
                if on_discard:on_discard()
                return
            history=self.object_history.setdefault(obj['id'],[])
            history.append(dict(kind='classification',result=prior,params=copy.deepcopy(obj['params']),color_by=obj.get('color_by','uniform'),scalar_colors=copy.deepcopy(obj.get('scalar_colors'))))
            del history[:-2]
            obj['params']={**obj['params'],'classifications':copy.deepcopy(config),'classification_report':copy.deepcopy(result['classification_report'])}
            if colorize:obj['color_by']='classification'
            self.replace_object_annotations(obj,result)
            if on_done:on_done()
        return self.run_job('应用对象分类',calculate,done,on_finished=on_finished)

    def annotation_colors_changed(self,obj,prior,result):
        key=obj.get('color_by','uniform')
        if key in ('uniform','id'):return False
        field='classification_color' if key=='classification' else key
        before,after=prior.get('rows',[]),result.get('rows',[])
        if len(before)!=len(after):return True
        for a,b in zip(before,after):
            if a.get('id')!=b.get('id'):return True
            old,new=a.get(field),b.get(field)
            if old is new or old==new:continue
            if isinstance(old,(float,np.floating)) and isinstance(new,(float,np.floating)) and np.isnan(old) and np.isnan(new):continue
            return True
        return False

    def replace_object_annotations(self,obj,result,*,refresh_colors=True):
        """Metadata-only refresh; frozen Cell components retain their geometry actors."""
        selected=self.view.selection.selection();obj['result']=result;self._instance_id_cache.pop(obj['id'],None)
        actor=self.view.objects[obj['id']]
        if not self.view.selection.update_annotations(obj['id'],result):
            self.view.selection.register(obj['id'],obj['kind'],result,self.dataset.spacing,actor)
        self.view.selection.set_selection(selected,emit=True)
        key=obj.get('color_by','uniform')
        if refresh_colors:color_instances(actor,result.get('rows',[]),key if key in ('uniform','id','classification') else 'statistic',key,settings=obj.get('scalar_colors'))
        self.view.request_render();self.rows=result.get('rows',[]);self.rebuild_tree(obj['id']);self.object_selected()
        if self.object_dialog and self.object_dialog.obj is obj:self.object_dialog.refresh()
        if self.spot_edit_dialog and self.spot_edit_dialog.obj is obj:self.spot_edit_dialog.refresh()
        if self._statistics_object_id==obj['id']:
            self.set_statistics(self.scene_rows(obj),obj['name'],source_object=obj,show=self.pages.currentWidget()==self.stats)

    def preview_threshold(self):
        if self.kind_combo.currentData()=='spots':self.preview_spots();return
        if self.dataset is None:self.open_file();return
        if self.busy:return
        if self.threshold_dialog and not self.threshold_dialog.closed:
            self.threshold_dialog.show();self.threshold_dialog.raise_();return
        from weiview.analysis.threshold_preview import ThresholdPreview
        self.play_timer.stop();self.play.setIcon(icon('play'))
        dialog=ThresholdPreview(self);self.threshold_dialog=dialog
        dialog.finished.connect(lambda _:setattr(self,'threshold_dialog',None))
        dialog.show()

    def preview_spots(self):
        if self.dataset is None:self.open_file();return
        if self.busy:return
        if self.spot_dialog and not self.spot_dialog.closed:
            self.spot_dialog.show();self.spot_dialog.raise_();return
        from weiview.spots.spot_preview import SpotPreview
        self.play_timer.stop();self.play.setIcon(icon('play'))
        dialog=SpotPreview(self);self.spot_dialog=dialog
        dialog.finished.connect(lambda _:setattr(self,'spot_dialog',None));dialog.show()

    def capture_parameter_preset(self):
        from weiview.analysis.presets import build_preset
        if self.dataset is None:raise ValueError('请先打开数据。')
        kind=self.kind_combo.currentData()
        return build_preset(kind,self.current_params(),self.dataset,max(0,self.channel_combo.currentIndex()),
            self.channel_b.currentIndex() if kind=='coloc' else None,
            self.roi_bounds() if self.crop_scope.isChecked() else None,
            time_scope=self.creation_time_scope.options() if kind in ('spots','surface','cells','filaments') else None,
            final_full_image=True if kind in ('spots','surface','cells','filaments') and self.creation_full_image_final.isChecked() else None)

    def restore_parameter_fields(self,params):
        if self.kind_combo.currentData() == 'filaments':
            self.allow_loops.setChecked(params.get('allow_loops', True))
        self.measure_morphology.setChecked(params.get('measure_morphology',False))
        kind=self.kind_combo.currentData()
        if kind in ('spots','surface','cells'):
            if 'classifications' in params:self.set_classification_profile(kind,params['classifications'],enabled=True)
            else:self.classification_enabled_kinds.discard(kind);self.update_classification_profile_controls()
        if 'threshold' in params:self.auto_threshold.setChecked(params['threshold'] is None)
        for key,value in params.items():
            if key not in self.param_rows:continue
            field=self.param_rows[key][1]
            if isinstance(field,QtWidgets.QComboBox):field.setCurrentIndex(field.findData(value))
            elif isinstance(field,QtWidgets.QCheckBox):field.setChecked(value)
            elif value is not None:field.setValue(value)

    def apply_parameter_preset(self,payload):
        from weiview.analysis.presets import validate_preset, resolve_channels
        if self.dataset is None:raise ValueError('请先打开数据。')
        preset=validate_preset(payload);c,b=resolve_channels(preset,self.dataset)
        # Validate all controls before changing a channel (which sets automatic thresholds).
        for key,value in preset['params'].items():
            if key not in self.param_rows:continue
            field=self.param_rows[key][1]
            if isinstance(field,QtWidgets.QComboBox):
                if field.findData(value)<0:raise ValueError(f'参数 {key} 没有可用选项。')
            elif isinstance(field,QtWidgets.QCheckBox):
                if not isinstance(value,bool):raise ValueError(f'参数 {key} 必须为布尔值。')
            elif key=='threshold' and value is None and preset['kind'] in ('spots','tracks'):continue
            elif value is None or not field.minimum()<=value<=field.maximum():
                raise ValueError(f'参数 {key} 超出界面支持的范围，请先调整预设。')
        self.channel_combo.setCurrentIndex(c)
        if b is not None:self.channel_b.setCurrentIndex(b)
        self.kind_combo.setCurrentIndex(self.kind_combo.findData(preset['kind']))
        if preset['kind']=='tracks':
            self.restore_parameter_fields(dict(track_min_duration=0,track_intensity_weight=.5,track_overlap_min=.5,track_divisions=True,track_label_source='detect'))
        self.restore_parameter_fields(preset['params'])
        self.creation_time_scope.set_state(self.dataset.n_frames)
        self.crop_scope.setChecked(False)
        self.creation_full_image_final.setChecked(False)
        self.editor_tabs.setCurrentIndex(1)
        if self.threshold_dialog:self.threshold_dialog.schedule()
        if self.spot_dialog:self.spot_dialog.schedule()
        self.statusBar().showMessage('分析参数已载入；ROI 和完成时全图均未启用，时间使用当前帧。来源范围仅作记录，请明确重新选择。',12000)

    def save_parameters(self):
        if self.dataset is None:return
        try:preset=self.capture_parameter_preset()
        except ValueError as e:self.error(str(e));return
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'保存分析参数',str(ROOT/'results'/f'{preset["kind"]}_parameters.json'),'分析参数 (*.json)')
        if path:
            try:
                from weiview.analysis.presets import save_preset
                save_preset(path,preset);self.statusBar().showMessage('已保存分析参数，可在其他数据和批处理中复用。')
            except Exception as e:self.error(str(e))

    def load_parameters(self):
        if self.dataset is None:return
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'载入分析参数',str(ROOT/'results'),'分析参数 (*.json)')
        if path:
            try:
                from weiview.analysis.presets import load_preset
                self.apply_parameter_preset(load_preset(path))
            except Exception as e:self.error(str(e))

    def reuse_object_parameters(self):
        obj=self.selected_object()
        if not obj or self.dataset is None:return
        if obj['kind']=='filaments' and 'filament_meta' in obj['result']:
            if self.filament_dialog:
                self.open_filament_editor();return
            if self.busy:return
            self.time_slider.setValue(obj['frame']);self.channel_combo.setCurrentIndex(obj['channel'])
            meta=obj['result']['filament_meta']
            self.open_filament_editor(parameters=copy.deepcopy(meta.get('editor_parameters',meta.get('parameters',{}))));return
        root=self.cell_root(obj)
        if root is not None:
            self.open_cell_workflow(copy.deepcopy(root['cell_recipe']));return
        if 'classifier_model' in obj['result']:
            self.open_pixel_classifier(obj);return
        try:
            from weiview.analysis.presets import build_preset
            params=obj['result'].get('track_meta',{}).get('parameters',obj['params']) if obj['kind']=='tracks' else obj['params']
            self.apply_parameter_preset(build_preset(obj['kind'],params,self.dataset,obj['channel'],
                time_scope=obj.get('creation_scope',{}).get('scope')))
        except ValueError as e:self.error('此对象的参数不能直接复用：'+str(e))

    def run_analysis(self,*,prepared_spots=None,preview=False,final_preview=None):
        if self.dataset is None:self.open_file();return
        if self.busy:return
        kind=self.kind_combo.currentData()
        if kind=='spots' and self.spot_dialog is not None and not self.spot_dialog.closed and not self.spot_dialog.fit_ready():
            self.statusBar().showMessage(self.spot_dialog.fit_error.text(),12000);return
        dataset=self.dataset;t=final_preview['source_frame'] if final_preview is not None else self.current_frame
        c=max(0,self.channel_combo.currentIndex())
        params=self.current_params();spacing=dataset.spacing
        if kind=='process':
            defaults=dict(method=self.process_method.currentData(),sigma_xyz=[params['sigma']]*3,
                sigma_units='voxel',iterations=self.iterations.value(),channels='current',frames='current',
                use_roi=self.crop_scope.isChecked())
            self.open_image_processing(defaults=defaults)
            return
        scoped=self.crop_scope.isChecked() and kind!='tracks'
        try:bounds=self.roi_bounds() if scoped or kind=='crop' else None
        except ValueError as e:self.error(str(e));return
        if kind=='crop':
            if self._roi_edit_timer.isActive():self._roi_edits_changed(remember=True)
            previous=self.roi_state()
            indices=tuple(self.sections.indices)
            self.clip_enabled=True;self._update_roi_display()
            if not previous.clipped:self.edit_history.record_roi(previous,indices)
            self.statusBar().showMessage('已固定切片和三维体渲染的显示范围。');return
        if kind=='coloc':
            slices=tuple(slice(lo,hi+1) for lo,hi in bounds[::-1]) if scoped else (slice(None),)*3
            volume=dataset.volume(t,c)[slices]
            b=self.channel_b.currentIndex()
            if b==c:self.error('请选择两个不同的通道。');return
            thb=self.threshold_b.value()
            self.run_job('计算共定位',lambda:analysis.colocalization(volume,dataset.volume(t,b)[slices],params['threshold'],thb),
                         lambda result:self.set_statistics([dict(metric=k,value=v) for k,v in result.items() if np.isscalar(v) or v is None],'共定位 · 当前通道与第二通道'))
            return
        creation_inputs=self.creation_inputs() if preview else None
        replacing=preview and self.creation_target.currentData()=='replace'
        replacement=self.selected_object() if replacing else None
        replacement_source=replacement['result'] if replacement is not None else None
        binding=self._creation_binding()

        def valid_target(frames):
            if not replacing:return True
            if (len(frames)==1 and replacement is not None and self.cell_root(replacement) is None
                    and (replacement['kind'],replacement['channel'],replacement['frame'])==(kind,c,frames[0])):return True
            self.preview_status.setText('替换需选中同类型、同通道、同帧的独立对象。多帧批次请选择新建。')
            return False

        def preview_current():
            if creation_inputs!=self.creation_inputs() or replacing!=(self.creation_target.currentData()=='replace'):
                self.preview_status.setText('创建设置已改变，请重新计算预览。');return False
            if replacing and (self.selected_object() is not replacement or not any(obj is replacement for obj in self.objects)
                    or replacement['result'] is not replacement_source):
                self.preview_status.setText('替换对象已改变，请重新计算预览。');return False
            return True

        if kind=='tracks':
            if dataset.n_frames<2:self.error('轨迹分析需要至少两个时间帧（T ≥ 2）。');return
            if not valid_target([-1]):return
            from weiview.tracking.tracking_workflow import build_tracks, scene_label_frames
            import threading
            inputs=None
            if params['track_motion']=='overlap' and params['track_label_source']=='scene':
                try:inputs=scene_label_frames(dataset,c,self.objects)
                except ValueError as exc:self.error(str(exc));return
            event=threading.Event();self.tracking_cancel=event
            def tracks():
                try:return build_tracks(dataset,c,params,self._analysis_call,label_inputs=inputs,cancel=event.is_set),False
                except InterruptedError:return None,True
            def accepted(payload):
                result,canceled=payload
                if canceled or event.is_set():self.statusBar().showMessage('追踪已取消，已有对象保持不变。',10000);return
                if not self._creation_current(binding) or (inputs and any(not any(o is obj for o in self.objects) or obj['result'].get('labels') is not labels for obj,labels in inputs)):
                    self.statusBar().showMessage('追踪来源已改变，结果已丢弃。',10000);return
                if preview:
                    if preview_current():self.stage_creation_preview([dict(kind='tracks',result=result,channel=c,frame=-1,params=params)],
                                                                      creation_inputs,t,replacement,replacement_source)
                else:self.accept_result('tracks',result,c,-1,params)
            self.run_job('检测并关联时间序列',tracks,accepted)
            return
        from weiview.time.temporal_creation import create_objects, resolve_frames
        from threading import Event
        try:
            scope=self.creation_time_scope.options();frames=resolve_frames(scope,dataset.n_frames,t)
        except ValueError as exc:self.error(str(exc));return
        if not valid_target(frames):return
        event=Event();self.tracking_cancel=event
        final_full_image=self.creation_final_enabled() and (not preview or final_preview is not None)
        replacement_recipe=copy.deepcopy(replacement_source.get('surface_construction')) if replacement_source else None
        def calculate():
            try:
                prepared=create_objects(dataset,kind,params,channel=c,current_frame=t,scope=scope,bounds=bounds if scoped else None,
                    cancel=event.is_set,analyze=self._analysis_call,prepared_spots=prepared_spots,final_full_image=final_full_image)
                if (replacement_recipe and len(prepared)==1 and all(replacement[key]==prepared[0][key] for key in ('kind','channel','frame'))):
                    from weiview.surfaces.surface_construction import construct_surface
                    record=prepared[0]
                    record['result']=construct_surface(record['result'],spacing,replacement_recipe['settings'],
                        contour_step=replacement_recipe.get('contour_step'),cancel=event.is_set)
                    record['params']=dict(record['params'],surface_construction=copy.deepcopy(replacement_recipe['settings']))
                return prepared
            except InterruptedError:return None
        def accepted(prepared):
            if prepared is None or event.is_set():
                self.statusBar().showMessage('对象创建已取消，已有对象保持不变。',12000);return
            if self._window_closed or not self._creation_current(binding):
                self.statusBar().showMessage('创建来源或校准已改变，迟到结果已丢弃。',12000);return
            if not preview and scope['mode']=='current' and not prepared[0]['result'].get('rows'):
                self.accept_result(kind,prepared[0]['result'],c,t,params);return
            if scope['mode']!='current':
                label=dict((k,l) for k,l,_ in KINDS)[kind].split(' ·')[0]
                for record in prepared:record['name']=f'{label} · T{record["frame"]+1}'
            if preview:
                if not preview_current():return
                if final_preview is None:self.stage_creation_preview(prepared,creation_inputs,t,replacement,replacement_source)
                elif self._pending_creation is final_preview:self.commit_creation_preview(final_preview,prepared)
                return
            created=self._append_scene_objects(prepared,refresh_ui=False)
            selected=next((obj for obj in created if obj['frame']==t),created[0])
            self.time_slider.setValue(selected['frame']);self._show_accepted_object(selected)
            self.statusBar().showMessage(f'已独立创建 {len(created)} 个时间帧对象；未进行轨迹关联。',12000)
        operation='创建全图' if final_full_image else '计算预览' if preview else '创建'
        self.run_job(f'{operation} {dict((x[0],x[1]) for x in KINDS)[kind]} · {len(frames)} 帧',calculate,accepted)

    def accept_result(self,kind,result,channel,frame,params,name=None,color=None,allow_empty=False,scene_uid=None,*,refresh_ui=True):
        params=dict(params)
        if kind=='external' and 'classifications' in params:raise ValueError('外部对象不进行实例分类。')
        if 'classifications' in params:
            if 'classification_report' not in result:
                if 'classification_report' in params:result={**result,'classification_report':copy.deepcopy(params['classification_report'])}
                else:
                    from weiview.analysis.analysis_dispatch import apply_classifications
                    result=apply_classifications(result,params,spacing=self.dataset.spacing)
            params['classification_report']=copy.deepcopy(result['classification_report'])
        if not allow_empty and not result.get('rows') and ('points' not in result or len(result['points'])==0):
            self.statusBar().showMessage('未检测到对象。请降低阈值或调整尺寸。',15000)
            self.set_statistics([], '未检测到对象');return
        key=max(self._next_scene_id,max([obj['id'] for obj in self.objects],default=0)+1)
        color=color or ((1.,1.,1.) if kind=='external' else self.next_object_color())
        obj=self._register_scene_result(key,kind,result,channel,frame,params,name,color,scene_uid)
        return self._show_accepted_object(obj) if refresh_ui else obj

    def next_object_color(self):
        return [(0.99,0.73,0.30),(0.43,0.81,0.91),(0.78,0.55,0.91),(0.91,0.51,0.57)][len(self.objects)%4]

    def _register_scene_result(self,key,kind,result,channel,frame,params,name,color,scene_uid=None):
        from weiview.surfaces.surface_construction import constructed_mesh
        if constructed_mesh(result,self.dataset.spacing) is not None and kind not in ('surface','cells'):
            raise ValueError('构建曲面仅适用于表面或细胞标签。')
        self._next_scene_id=max(self._next_scene_id,key+1)
        if is_mesh_result(result) or kind=='external' or 'external_source' in result or 'external_meta' in result:
            from weiview.data_io.object_import import _validate_result, dataset_metadata
            _validate_result(dict(kind=kind,channel=channel,frame=frame),result,dataset_metadata(self.dataset))
        for row in result.get('rows',[]):
            if kind!='tracks':row['frame']=frame
            row['channel']=channel;row['unit']=self.dataset.unit
        obj=dict(id=key,scene_uid=scene_uid or uuid4().hex,kind=kind,result=result,channel=channel,frame=frame,params=params,
                 name=name or (f'外部对象 {key}' if kind=='external' else f'{dict((k,l) for k,l,_ in KINDS)[kind].split(" ·")[0]} {key}'),color=list(color),visible=True,label='')
        if kind=='external':
            self.view.add_object(key,kind,result,self.dataset.spacing,color)
            obj['external_style']=dict(color_mode='source',material={});self.objects.append(obj)
        else:
            self.objects.append(obj)
            self.view.add_object(key,kind,result,self.dataset.spacing,color)
        if 'classifications' in params:
            obj['color_by']='classification'
            color_instances(self.view.objects[key],result['rows'],'classification')
        self.view.set_object_visible(key,frame in (-1,self.current_frame))
        return obj

    def _show_accepted_object(self,obj):
        self.rebuild_tree(obj['id'])
        self.set_view('3d')
        self.object_selected(activate_tab=obj['kind'] in ('external','filaments'))
        return obj

    def show_surface_construction_info(self,result):
        meta=result.get('surface_construction')
        if meta is None:return
        text=f'\n曲面：{len(result["surface_triangles"])} 三角形 · {meta["resolution"]:g}%'
        if meta['missing_ids']:text+=f'\n{len(meta["missing_ids"])} 个实例未形成曲面；标签保留，可改为100%重建。'
        self.object_info.setText(self.object_info.text()+text)

    def accept_spot_partitions(self,prepared,source):
        """Register one detached subset batch, with one final tree/UI refresh."""
        return self._accept_spot_subset_batch([dict(entry,source_index=0) for entry in prepared],(source,))

    def accept_spot_colocalization(self,prepared,sources):
        return self._accept_spot_subset_batch(prepared,tuple(sources))

    def accept_contact_tracks(self,prepared,sources):
        """Register detached whole-track groups atomically with one UI refresh."""
        if not sources or any(not any(obj is source for obj in self.objects)
                or source['kind'] not in ('surface','cells') for source in sources):
            raise ValueError('表面来源已改变，未创建轨迹副本。')
        if not prepared:return []
        source=sources[0];start=len(self.objects);next_id=max((obj['id'] for obj in self.objects),default=0)+1
        try:
            for offset,entry in enumerate(prepared):
                result=entry['result'];tag=result.get('track_meta',{}).get('contact_analysis',{})
                if entry.get('category') not in ('matched','unmatched') or tag.get('category')!=entry['category']:
                    raise ValueError('接触轨迹副本分类无效。')
                self._register_scene_result(next_id+offset,'tracks',result,source['channel'],-1,
                    copy.deepcopy(result.get('track_meta',{}).get('parameters',{})),entry['name'],source['color'])
        except Exception:
            for obj in self.objects[start:]:
                if obj['id'] in self.view.objects:self.view.remove_object(obj['id'])
            del self.objects[start:]
            raise
        created=self.objects[start:];self._show_accepted_object(created[-1]);return created

    def _accept_spot_subset_batch(self,prepared,sources):
        if not sources or any(not any(obj is source for obj in self.objects) or source['kind']!='spots' for source in sources):
            raise ValueError('斑点来源已改变，未创建分组。')
        if not prepared:return []
        start=len(self.objects);next_id=max((obj['id'] for obj in self.objects),default=0)+1
        try:
            for offset,entry in enumerate(prepared):
                index=entry['source_index']
                if isinstance(index,(bool,np.bool_)) or not isinstance(index,(int,np.integer)) or not 0<=index<len(sources):
                    raise ValueError('分组来源索引无效。')
                source=sources[index]
                self._register_scene_result(next_id+offset,'spots',entry['result'],source['channel'],source['frame'],
                    copy.deepcopy(source['params']),entry['name'],source['color'])
        except Exception:
            # Only this batch has been added; pre-existing source objects/actors stay.
            for obj in self.objects[start:]:
                if obj['id'] in self.view.objects:self.view.remove_object(obj['id'])
            del self.objects[start:]
            raise
        created=self.objects[start:]
        self._show_accepted_object(created[-1])
        return created

    def accept_cell_model(self,prepared):
        """Accept an already measured model as a detached, frozen scene snapshot."""
        from weiview.cells.cell_scene import component_specs
        prepared=self.prepare_cell_snapshot(prepared)
        display={item['cell_component']:item for item in prepared.get('scene_components',[])}
        from weiview.scene.object_materials import validate_material
        for item in display.values():
            if 'material' in item:validate_material(item['material'])
            if 'scalar_colors' in item:
                from weiview.scene.object_scalar_colors import normalize_settings
                normalize_settings(item['scalar_colors'])
            if 'spot_display_scale' in item:
                from weiview.spots.spot_display import validate_spot_scale
                if item.get('kind')!='spots':raise ValueError('显示直径比例仅适用于斑点。')
                validate_spot_scale(item['spot_display_scale'])
            if 'spot_display' in item:
                from weiview.spots.spot_display import validate_spot_display
                if item.get('kind')!='spots':raise ValueError('斑点显示模式仅适用于斑点。')
                validate_spot_display(item['spot_display'])
        root=None
        for spec in component_specs(prepared):
            result=copy.deepcopy(spec['result'])
            rgb=(35,191,157) if spec['role']=='body' else (179,117,236) if spec['role']=='nuclei' else (230,149,42)
            obj=self.accept_result(spec['kind'],result,spec['channel'],prepared['frame'],{},
                                   name='细胞组合 · 胞体' if root is None else spec['name'],color=tuple(v/255 for v in rgb),allow_empty=True)
            obj['cell_component']=spec['role']
            if root is None:
                root=obj;root['cell_model']=True
                root['cell_recipe']=copy.deepcopy(prepared['recipe'])
                root['cell_metadata']={k:copy.deepcopy(prepared[k]) for k in
                    ('body_channel','nucleus_channel','vesicle_channels','frame','source','spacing','unit','shape','bounds')}
                root['result']['summary']=copy.deepcopy(prepared['model'].get('summary',{}))
            else:
                obj['cell_parent']=root['id']
                if spec['role'].startswith('vesicles:'):obj['cell_type']=spec['name']
            style=display.get(spec['role'],{})
            obj.update({key:copy.deepcopy(style[key]) for key in
                ('name','label','color','visible','opacity','color_by','material','spot_display_scale','spot_display','scalar_colors') if key in style})
            actor=self.view.objects[obj['id']]
            actor.GetProperty().SetColor(*obj['color'])
            actor.GetProperty().SetOpacity(obj.get('opacity',.85 if obj['kind'] in ('cells','surface') else 1.))
            self.restore_object_display(obj)
            key=obj.get('color_by','uniform')
            color_instances(actor,result.get('rows',[]),key if key in ('uniform','id','classification') else 'statistic',key,settings=obj.get('scalar_colors'))
        for obj in self.objects:
            if obj is root or obj.get('cell_parent')==root['id']:
                self.view.set_object_visible(obj['id'],self.object_visible(obj))
        self.rebuild_tree(root['id']);self.object_selected()
        return root

    def open_cell_workflow(self,recipe=None):
        if self.busy or self.dataset is None:return
        if self.cell_dialog:
            if recipe is None:
                self.cell_dialog.raise_();self.cell_dialog.activateWindow();return
            self.cell_dialog.reject()
        from weiview.cells.cell_workflow import CellWorkflow
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        dialog=CellWorkflow(self,recipe);self.cell_dialog=dialog
        def finished(_):
            if self.cell_dialog is dialog:self.cell_dialog=None
        dialog.finished.connect(finished);dialog.show()

    def prepare_cell_snapshot(self,prepared):
        """Check placement and resolve portable channels without requiring old imports."""
        from weiview.cells.cell_recipe import resolve_cell_recipe
        dataset=self.dataset
        if dataset is None or ('dataset' in prepared and prepared['dataset'] is not dataset):
            raise ValueError('细胞组合的原始数据已改变，请重新计算。')
        if tuple(prepared['shape'])!=tuple(dataset.shape[-3:]):raise ValueError('细胞组合尺寸与当前数据不一致。')
        if not np.allclose(prepared['spacing'],dataset.spacing,rtol=1e-9,atol=0):raise ValueError('细胞组合体素尺寸与当前数据不一致。')
        aliases={'um':'µm','μm':'µm','pixel':'px','pixels':'px'}
        if aliases.get(prepared['unit'],prepared['unit'])!=aliases.get(dataset.unit,dataset.unit):
            raise ValueError('细胞组合单位与当前数据不一致。')
        recipe=copy.deepcopy(prepared['recipe'])
        if recipe['body'].get('import_object') is not None:recipe['body'].pop('import_object')
        if recipe.get('nuclei'):recipe['nuclei']['import_object']=None
        for entry in recipe.get('vesicles',[]):entry['import_object']=None
        resolved=resolve_cell_recipe(recipe,dataset,frame=prepared['frame'])
        channels=dict(body_channel=resolved['body_channel'],nucleus_channel=resolved['nucleus_channel'],
                      vesicle_channels=[entry['channel'] for entry in resolved['vesicles']])
        if 'dataset' in prepared and any(prepared[key]!=value for key,value in channels.items()):
            raise ValueError('细胞组合通道与当前数据不一致。')
        model=prepared['model']
        if ((model.get('nuclei') is not None)!=(channels['nucleus_channel'] is not None)
                or [v['name'] for v in model.get('vesicles',[])]!=[v['name'] for v in resolved['vesicles']]):
            raise ValueError('细胞组合组件与配方不一致。')
        for result in (model['cells'],model.get('nuclei')):
            if result is not None and result['labels'].shape!=tuple(dataset.shape[-3:]):
                raise ValueError('细胞组合标签尺寸与当前数据不一致。')
        from weiview.spots.spot_geometry import axes_for_spots
        for item in model.get('vesicles',[]):
            if 'radii_xyz' in item['result']:axes_for_spots(item['result'])
        return dict(prepared,**channels)

    def collect_cell_model(self,obj=None):
        root=self.cell_root(obj if obj is not None else self.selected_object())
        if root is None:raise ValueError('请先选择细胞组合的胞体或任一组件。')
        members=[o for o in self.objects if o is root or o.get('cell_parent')==root['id']]
        components={o['cell_component']:o for o in members}
        nuclei=components.get('nuclei')
        vesicles=sorted((o for o in members if o['cell_component'].startswith('vesicles:')),
                        key=lambda o:int(o['cell_component'].split(':')[1]))
        prepared=copy.deepcopy(root['cell_metadata'])
        prepared.update(recipe=copy.deepcopy(root['cell_recipe']),body_channel=root['channel'],frame=root['frame'],
            nucleus_channel=nuclei['channel'] if nuclei else None,vesicle_channels=[o['channel'] for o in vesicles],
            model=dict(cells=copy.deepcopy(root['result']),nuclei=copy.deepcopy(nuclei['result']) if nuclei else None,
                vesicles=[dict(name=o['cell_type'],result=copy.deepcopy(o['result'])) for o in vesicles],
                summary=copy.deepcopy(root['result'].get('summary',{}))),
            scene_components=[copy.deepcopy({k:v for k,v in o.items() if k!='result'}) for o in members])
        return prepared

    def export_cell_bundle(self,path=None):
        if self.busy:return
        try:prepared=self.collect_cell_model()
        except ValueError as exc:self.statusBar().showMessage(str(exc),10000);return
        title='导出整个细胞组合'
        if path is None:
            from weiview.app.save_paths import choose_save_path
            path=choose_save_path(self,title,self.save_destination('cells.npz'),'Cells 组合 (*.npz)','.npz',('.npz',))
        if path:
            from weiview.cells.cell_scene import export_cell_model_bundle
            self._write_object_export(title,path,lambda output:export_cell_model_bundle(output,prepared)[0])

    def import_cell_bundle(self,path=None):
        if self.busy or self.dataset is None or self._window_closed:return
        from threading import Event
        from weiview.cells.cell_scene import load_cell_model_bundle
        binding=self._creation_binding();event=Event()
        def current():return not self._window_closed and self._creation_current(binding)
        def discarded():self.statusBar().showMessage('细胞组合导入已取消或目标图像已改变；未添加对象。',12000)
        if path is None:
            path,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入细胞组合',str(self.save_destination('cells.npz').parent),'Cells 组合 (*.npz)')
        if not path:return
        if not current():discarded();return
        def read():
            if event.is_set():return None
            return load_cell_model_bundle(path)
        def imported(prepared):
            if prepared is None or not current() or event.is_set():discarded();return
            self.accept_cell_model(prepared)
        self._run_cancellable_scene_job('导入细胞组合',read,imported,event)

    def cell_root(self,obj):
        if obj is None:return None
        if obj.get('cell_model'):return obj
        return next((o for o in self.objects if o['id']==obj.get('cell_parent') and o.get('cell_model')),None)

    def object_visible(self,obj):
        if self._creation_preview_actor is not None and self.preview_only.isChecked():return False
        root=self.cell_root(obj)
        return (obj.get('visible',True) and obj['frame'] in (-1,self.current_frame)
                and (root is None or root.get('visible',True)))

    def cell_edit_blocked(self,obj):
        if obj.get('cell_model') or 'cell_parent' in obj:
            self.statusBar().showMessage('细胞组合是冻结统计快照；请先复制为独立 Surface / Spots 再编辑。',15000)
            return True
        return False

    def convert_cell_component(self):
        obj=self.selected_object()
        if self.busy or self.dataset is None or self.cell_root(obj) is None:return
        from weiview.cells.cell_scene import independent_component_result
        dataset=self.dataset
        kind='surface' if 'labels' in obj['result'] else 'spots'
        style={key:copy.deepcopy(obj[key]) for key in ('color_by','scalar_colors') if key in obj}
        def done(result):
            from weiview.scene.object_scalar_colors import numeric_fields, normalize_settings
            field=style.get('color_by','uniform')
            if field not in ('uniform','id') and field not in numeric_fields(result.get('rows',[])):
                style['color_by']='uniform'
                if 'scalar_colors' in style:style['scalar_colors']=normalize_settings(dict(palette=style['scalar_colors']['palette'],reverse=style['scalar_colors']['reverse']))
            record=dict(kind=kind,result=result,channel=obj['channel'],frame=obj['frame'],params={},name=obj['name']+' · 独立副本',color=obj['color'],**style)
            self._append_scene_objects([record])
            if style.get('color_by','uniform')!=field:self.statusBar().showMessage('独立副本不含原着色字段，已使用统一颜色。',10000)
        self.run_job('复制为独立 '+kind,lambda:independent_component_result(obj,dataset),
            done)

    def accept_processed(self,result,dataset,t,c,slices,method,*,binding=None):
        # Keep a short undo history; a derived dataset never aliases its input.
        binding=binding or self.image_processing_binding(dataset)
        if not self.image_processing_current(binding):
            self.statusBar().showMessage('来源或标定已变化，本次处理结果未应用。',10000);return
        from weiview.preprocessing.mask_channel_core import lossless_cast
        from weiview.preprocessing.processing_preview_host import apply_processed_dataset
        result=np.asanyarray(result)
        if result.shape!=dataset.volume(t,c)[slices].shape:raise ValueError('处理结果尺寸必须与目标区域完全一致。')
        result=lossless_cast(result,np.float64)
        data=lossless_cast(dataset.data,np.float64)
        data[t,c][slices]=result
        derived=VolumeDataset(data,spacing=dataset.spacing,unit=dataset.unit,channel_names=dataset.channel_names.copy(),
                              source=dataset.source,name=(dataset.name or 'Volume')+' · '+method,
                              frame_times=dataset.frame_times,time_origin=dataset.time_origin,
                              spatial_provenance=dataset.spatial_provenance)
        apply_processed_dataset(self,derived,dict(channels=[c],frames=[t]),'图像处理',show_channel=c)

    def undo_process(self):
        self.edit_history.step()

    def rebuild_tree(self,select=None):
        previous={};active=None;selected_keys=set()
        iterator=QtWidgets.QTreeWidgetItemIterator(self.tree)
        while iterator.value():
            old=iterator.value();key=old.data(0,QtCore.Qt.UserRole)
            if key:
                key=tuple(key);previous[key]=old.isExpanded()
                if old is self.tree.currentItem():active=key
                if old.isSelected():selected_keys.add(key)
            iterator+=1
        scroll=self.tree.verticalScrollBar().value()
        self.channel_tree_items=[]
        self.scalar_tree_item=None
        self.tree.blockSignals(True);self.tree.clear()
        root=QtWidgets.QTreeWidgetItem(['场景'])
        root.setData(0,QtCore.Qt.UserRole,('scene','root'))
        root.setIcon(0,icon('volume'));self.tree.addTopLevelItem(root)
        appearance=self.view.scene_appearance
        from html import escape
        from weiview.scene.scene_lights import lights_from_appearance
        lights=lights_from_appearance(appearance);self.light_tree_items={}
        if 'lights' not in appearance:lights=lights[:1]  # one toggle for the automatic lighting
        for slot,light in enumerate(lights):
            label=light['name'] if 'lights' in appearance else '光源 · Light'
            item=QtWidgets.QTreeWidgetItem([label]);item.setData(0,QtCore.Qt.UserRole,('scene','light') if slot==0 else ('light',light['id']))
            item.setIcon(0,icon('sun'));item.setCheckState(0,QtCore.Qt.Checked if light['enabled'] else QtCore.Qt.Unchecked)
            item.setToolTip(0,'<span style="white-space: pre-wrap">'+escape(light['name'])+'</span> · '
                +('跟随相机' if light['space']=='camera' else '固定于数据')+'；在光源设置中修改。')
            root.addChild(item);self.light_tree_items[light['id']]=item
        for key,label,ico in [('frame','边框 · Frame','box')]:
            item=QtWidgets.QTreeWidgetItem([label]);item.setData(0,QtCore.Qt.UserRole,('scene',key))
            item.setIcon(0,icon(ico));item.setCheckState(0,QtCore.Qt.Checked if appearance[key+'_visible'] else QtCore.Qt.Unchecked)
            item.setToolTip(0,'相机随动光源；强度在显示页调节。' if key=='light' else '显示数据的三维包围边框。')
            root.addChild(item)
        if self.dataset:
            pane=self.scalar_workspace
            paired=pane.source_info if pane else None
            volume=QtWidgets.QTreeWidgetItem([self.dataset.name or 'Volume'])
            volume.setData(0,QtCore.Qt.UserRole,('scene','volume'))
            volume.setCheckState(0,QtCore.Qt.Checked if appearance['volume_visible'] else QtCore.Qt.Unchecked)
            volume.setToolTip(0,'隐藏体数据后保留各通道的选择和颜色。可在「显示 → 三维渲染」为表面开启接触阴影。')
            volume.setIcon(0,icon('layers'));root.insertChild(0,volume)
            for c,s in enumerate(self.channels):
                item=QtWidgets.QTreeWidgetItem([self.channel_combo.itemText(c)])
                if paired and c==pane.channel:
                    role='亮度与透明度' if paired['brightness_rgb'] else '透明度'
                    item.setText(0,self.channel_combo.itemText(c)+' · '+role)
                    item.setToolTip(0,'<span style="white-space: pre-wrap">'+escape(paired['intensity_source'])+'</span>\nIntensity · '+role)
                item.setData(0,QtCore.Qt.UserRole,('channel',c));item.setCheckState(0,QtCore.Qt.Checked if s['visible'] else QtCore.Qt.Unchecked)
                swatch=QtGui.QPixmap(12,12);swatch.fill(QtGui.QColor.fromRgbF(*s['color']))
                item.setIcon(0,QtGui.QIcon(swatch));volume.addChild(item)
                self.channel_tree_items.append(item)
            if paired:
                title=paired['name']+(f" ({paired['unit']})" if paired['unit'] else '')
                scalar=QtWidgets.QTreeWidgetItem([title+' · 伪彩'])
                scalar.setData(0,QtCore.Qt.UserRole,('scalar','value'));scalar.setIcon(0,icon('flim'))
                scalar.setCheckState(0,QtCore.Qt.Checked if pane.enabled.isChecked() else QtCore.Qt.Unchecked)
                scalar.setToolTip(0,'<span style="white-space: pre-wrap">'+escape(paired['value_source'])+'</span>\n'
                    +escape(title)+f' · 为 Intensity C {pane.channel+1} / T {pane.frame+1} 赋色；取消勾选恢复强度显示。')
                volume.addChild(scalar);self.scalar_tree_item=scalar
        from weiview.data_io.data import same_name_source_parents
        from weiview.data_io.multiple_data import scene_sources, source_display_name, time_pair_source_paths
        sources=scene_sources(self)
        if sources:
            pairs = {entry['id']: pair for entry in sources if (pair := time_pair_source_paths(self, entry))}
            source_parents = same_name_source_parents(
                (entry['name'], entry['paths'][0]) for entry in sources if entry['paths'] and entry['id'] not in pairs)
            intensity_labels = same_name_source_parents((Path(path).name, path) for path, _ in pairs.values())
            lifetime_labels = same_name_source_parents((Path(path).name, path) for _, path in pairs.values())
            lifetime_counts = Counter(path for _, path in pairs.values())
            folder=QtWidgets.QTreeWidgetItem([f'体积列表（{len(sources)}）· 双击切换']);folder.setData(0,QtCore.Qt.UserRole,('sources','root'))
            folder.setToolTip(0, '用方向键选择体积，Enter 打开，Delete 从工作区移除。')
            folder.setIcon(0,icon('folder-open'));root.insertChild(1 if self.dataset else 0,folder)
            for entry in sources:
                ds = entry['dataset']
                issue = entry.get('overlay_issue')
                label = source_display_name(entry, name_first=bool(issue))
                details='\n'.join(entry['paths']) or '内存中的场景'
                pair = pairs.get(entry['id'])
                if pair:
                    intensity, lifetime = pair
                    lifetime_name = lifetime_labels.get(lifetime) or Path(lifetime).name or lifetime
                    label = f'FLIM · 寿命 {lifetime_name}'
                    if lifetime_counts[lifetime] > 1:
                        intensity_name = intensity_labels.get(intensity) or Path(intensity).name or intensity
                        label += f' · {intensity_name}'
                    details = f'强度：{intensity}\n寿命：{lifetime}'
                elif entry['paths'] and (directory := source_parents.get(entry['paths'][0])):
                    path = Path(entry['paths'][0])
                    name = path.name if path.stem == entry['name'] else entry['name']
                    label = f'{name} · {directory}'
                if ds is not None:
                    z,y,x=ds.shape[-3:];details=f'{x} × {y} × {z} · C {ds.n_channels} · T {ds.n_frames}\n'+details
                if issue:
                    label = f'未叠加 · {label}'
                current=ds is not None and ds is self.dataset
                if current:label+=' · 当前'
                child=QtWidgets.QTreeWidgetItem([label]);child.setData(0,QtCore.Qt.UserRole,('source',entry['id']))
                if current:
                    font = self.tree.font()
                    font.setBold(True)
                    child.setFont(0, font)
                description='当前体积' if current else '双击打开工程快照' if entry.get('project_snapshot') else '双击独立查看'
                if issue:
                    description += f'\n未叠加原因：{issue}'
                child.setData(0, QtCore.Qt.AccessibleDescriptionRole, description)
                child.setIcon(0,icon('layers'));child.setToolTip(0,description+'\n'+details)
                folder.addChild(child)
            folder.setExpanded(True)
        items={}
        for obj in self.objects:
            counts=str(len(obj['result'].get('rows',[])))
            if obj['kind']=='external':
                parts=obj['result']['external_scene']['objects'];counts=f'外部模型 · {len(parts)} 部件 / {sum(len(p["offsets"])-1 for p in parts)} 面'
            if obj['kind']=='filaments' and 'somas' in obj['result']:counts+=f' 图分量 · {len(obj["result"]["somas"])} 胞体'
            if obj['kind']=='filaments' and 'seed_ids' in obj['result']:counts+=(' 图分量' if 'somas' not in obj['result'] else '')+f' · {len(obj["result"]["seed_ids"])} 种子'
            if obj['kind']=='filaments' and 'spine_seed_ids' in obj['result']:counts+=(' 图分量' if 'somas' not in obj['result'] and 'seed_ids' not in obj['result'] else '')+f' · {len(obj["result"]["spine_seed_ids"])} 棘突候选'
            item=QtWidgets.QTreeWidgetItem([f'{obj["name"]}  ·  {counts}'])
            item.setData(0,QtCore.Qt.UserRole,('object',obj['id']))
            item.setCheckState(0,QtCore.Qt.Checked if obj.get('visible',True) else QtCore.Qt.Unchecked)
            item.setIcon(0,icon(dict((k,i) for k,_,i in KINDS).get(obj['kind'],'box')))
            items[obj['id']]=item
        partition_folders={}
        for obj in self.objects:
            item=items[obj['id']]
            metadata=obj['result'].get('spot_colocalization',obj['result'].get('spot_partition',{}))
            if not metadata:metadata=obj['result'].get('track_meta',{}).get('contact_analysis',{})
            group_uid=metadata.get('group_uid') if isinstance(metadata,dict) else None
            if group_uid:
                if group_uid not in partition_folders:
                    folder=QtWidgets.QTreeWidgetItem([metadata.get('group_name','按表面分组的斑点')])
                    folder.setData(0,QtCore.Qt.UserRole,('folder',group_uid))
                    folder.setIcon(0,icon('layers'));folder.setFlags(folder.flags()|QtCore.Qt.ItemIsAutoTristate|QtCore.Qt.ItemIsUserCheckable)
                    folder.setCheckState(0,QtCore.Qt.Checked);root.addChild(folder);partition_folders[group_uid]=folder
                parent=partition_folders[group_uid]
            else:parent=items.get(obj.get('cell_parent'),root)
            parent.addChild(item)
            if obj['id']==select:self.tree.setCurrentItem(item)
        iterator=QtWidgets.QTreeWidgetItemIterator(self.tree)
        while iterator.value():
            item=iterator.value();key=item.data(0,QtCore.Qt.UserRole)
            key=tuple(key) if key else None
            item.setExpanded(previous.get(key,True))
            if select is None:
                if active is not None and key==active:self.tree.setCurrentItem(item,0,QtCore.QItemSelectionModel.NoUpdate)
                item.setSelected(key in selected_keys)
            iterator+=1
        if select is not None and select in items:
            item=items[select];self.tree.setCurrentItem(item)
            parent=item.parent()
            while parent:parent.setExpanded(True);parent=parent.parent()
        self.tree.verticalScrollBar().setValue(scroll)
        if select in items:
            self.tree.scrollToItem(items[select])
        self.tree.blockSignals(False)
        self.update_scene_commands()
        self._sync_light_handles()

    def _show_volume(self):
        if self.dataset is not None and self.channel_tree_items:
            self.channel_tree_items[0].parent().setCheckState(0, QtCore.Qt.Checked)

    def apply_scene_appearance(self,state=None):
        self.view.set_scene_appearance(state)
        state=self.view.scene_appearance
        with (QtCore.QSignalBlocker(self.volume_quality),QtCore.QSignalBlocker(self.scene_light_intensity),
              QtCore.QSignalBlocker(self.scene_frame_style),QtCore.QSignalBlocker(self.scene_background),
              QtCore.QSignalBlocker(self.scene_rendering), QtCore.QSignalBlocker(self.label_shading)):
            self.scene_rendering.setCurrentIndex(self.scene_rendering.findData(state['scene_rendering']))
            self.label_shading.setCurrentIndex(self.label_shading.findData(state.get('label_shading', 'facets')))
            self.volume_quality.setCurrentIndex(self.volume_quality.findData(state['volume_quality']))
            self.scene_light_intensity.setValue(state['light_intensity'])
            self.scene_frame_style.setCurrentIndex(self.scene_frame_style.findData(state['frame_style']))
            self.scene_background.setCurrentIndex(self.scene_background.findData(state['background']))
        with QtCore.QSignalBlocker(self.surface_shadow), QtCore.QSignalBlocker(self.surface_shadow_size):
            self.surface_shadow.setChecked('surface_shadow_percent' in state)
            self.surface_shadow_size.setValue(state.get('surface_shadow_percent', 8.))
        self.surface_shadow_size.setEnabled(not self.busy and self.surface_shadow.isChecked())
        for control in (self.show_volume_button, self.surface_shadow, self.surface_shadow_size):
            control.setVisible(not state['volume_visible'])
        for control in self.volume_controls:
            control.setVisible(state['volume_visible'])
        self._volume_grid_changed()
        self.scene_light_intensity.setEnabled(self.dataset is not None and ('lights' not in state or bool(state['lights'])))
        self.scene_light_intensity.setToolTip('默认光照或首个自定义光源的强度。对光照体渲染和启用光照的对象生效。')
        if self.light_manipulator:self.light_manipulator.sync()

    def scene_display_edited(self,*_,light_changed=False):
        before=self.view.scene_appearance
        state=dict(before,volume_quality=self.volume_quality.currentData(),scene_rendering=self.scene_rendering.currentData(),
                   frame_style=self.scene_frame_style.currentData(),background=self.scene_background.currentData())
        if 'label_shading' in before or self.label_shading.currentData() != 'facets':
            state['label_shading'] = self.label_shading.currentData()
        self.surface_shadow_size.setEnabled(not self.busy and self.surface_shadow.isChecked())
        if self.surface_shadow.isChecked():
            state['surface_shadow_percent'] = self.surface_shadow_size.value()
        else:
            state.pop('surface_shadow_percent', None)
        if light_changed:
            from weiview.scene.scene_lights import edit_first_light
            state=edit_first_light(state,intensity=self.scene_light_intensity.value())
        self.view.set_scene_appearance(state)
        if (self.dataset is not None and self.view.scalar_result is None
                and (state['volume_quality']=='fine') != (before['volume_quality']=='fine')):
            self.render_data()
        if state['scene_rendering']!=before['scene_rendering']:self.rebuild_tree()

    def refresh_channel_tree(self,c):
        """Keep scene selection, expansion and scroll intact for display edits."""
        state=self.channels[c];item=self.channel_tree_items[c]
        with QtCore.QSignalBlocker(self.tree):
            item.setCheckState(0,QtCore.Qt.Checked if state['visible'] else QtCore.Qt.Unchecked)
            swatch=QtGui.QPixmap(12,12);swatch.fill(QtGui.QColor.fromRgbF(*state['color']))
            item.setIcon(0,QtGui.QIcon(swatch))

    def open_volume_item(self,item,column):
        data=item.data(0,QtCore.Qt.UserRole)
        if data and data[0]=='source':
            from weiview.data_io.multiple_open import open_scene_volume
            open_scene_volume(self,data[1])

    def tree_changed(self,item,column):
        data=item.data(0,QtCore.Qt.UserRole)
        if not data:return
        kind,key=data;enabled=item.checkState(0)==QtCore.Qt.Checked
        if kind=='scene':
            if key in ('light','frame','volume'):
                state=dict(self.view.scene_appearance,**{key+'_visible':enabled})
                if key=='light':
                    from weiview.scene.scene_lights import edit_first_light
                    state=edit_first_light(self.view.scene_appearance,enabled=enabled)
                self.apply_scene_appearance(state)
                if self.pages.currentWidget() is self.sections:self.sections.refresh(force=False)
        elif kind=='light':
            from weiview.scene.scene_lights import appearance_with_lights, lights_from_appearance
            values=lights_from_appearance(self.view.scene_appearance)
            for light in values:
                if light['id']==key:light['enabled']=enabled
            self.view.set_scene_appearance(appearance_with_lights(self.view.scene_appearance,values))
        elif kind=='channel':
            self.channel_combo.setCurrentIndex(key);self.channel_on.setChecked(enabled)
        elif kind=='scalar' and self.scalar_workspace:
            self.scalar_workspace.enabled.setChecked(enabled)
        elif kind=='object':
            obj=next(o for o in self.objects if o['id']==key)
            obj['visible']=enabled
            for member in self.objects:
                if member is obj or member.get('cell_parent')==key:
                    self.view.set_object_visible(member['id'],self.object_visible(member))

    def selected_object(self):
        item=self.tree.currentItem()
        if item:
            data=item.data(0,QtCore.Qt.UserRole)
            if data and data[0]=='object':return next((o for o in self.objects if o['id']==data[1]),None)
        return None

    def _scene_mode_changed(self,mode):
        action=self.scene_mode_actions[mode]
        action.setChecked(True)
        self.scene_mode.setIcon(icon(action.data()))
        name='三维鼠标模式 · '+action.text()
        self.scene_mode.setAccessibleName(name)
        self.scene_mode.setToolTip(name+'\n1 点选，2 圆选，Esc 返回点选并停止惯性。')

    def update_scene_selection_scope(self,*_):
        if not hasattr(self,'view'):return
        obj=self.selected_object()
        self.view.selection.set_scope(obj['id'] if self.scene_scope.currentData() and obj else None)

    def selected_scene_ids(self,obj=None):
        obj=obj or self.selected_object()
        if obj is None:return []
        selected=self.view.selection.selection().get(obj['id'],())
        if not selected:return []
        index=self.view.selection.index_for(obj['id'])
        if index is not None:
            level=self.view.selection.level(obj['kind']);cached=self._instance_id_cache.get(obj['id'])
            if cached is None or len(cached)!=3 or cached[0] is not obj['result'] or cached[1]!=level:
                cached=(obj['result'],level,frozenset(index.level_ids(level)));self._instance_id_cache[obj['id']]=cached
            return [int(value) for value in selected if int(value) in cached[2]]
        cached=self._instance_id_cache.get(obj['id'])
        if cached is None or cached[0] is not obj['result']:
            cached=(obj['result'],{int(r['id']) for r in obj['result'].get('rows',[]) if 'id' in r})
            self._instance_id_cache[obj['id']]=cached
        available=cached[1]
        return [int(value) for value in selected if int(value) in available]

    def scene_rows(self,obj):
        index=self.view.selection.index_for(obj['id'])
        return index.rows(self.view.selection.level(obj['kind'])) if index is not None else obj['result'].get('rows',[])

    def refresh_scene_level(self,obj):
        index=self.view.selection.index_for(obj['id']) if obj else None
        blocker=QtCore.QSignalBlocker(self.scene_level)
        if index is not None:
            if self.scene_level.property('selectionKind')!=obj['kind']:
                self.scene_level.clear()
                labels={'node':'点 · Node','edge':'单边 · Segment','branch':'分支 · Branch','filament':'整丝状体 · Filament',
                        'soma':'胞体 · Soma','seed':'种子候选 · Seed','spine_head':'棘突头候选 · Head',
                        'observation':'观察点 · Object','track':'整条轨迹 · Full Track'}
                for key in index.levels:self.scene_level.addItem(labels[key],key)
                self.scene_level.setProperty('selectionKind',obj['kind'])
            self.scene_level.setCurrentIndex(self.scene_level.findData(self.view.selection.level(obj['kind'])))
        self.scene_level_row.setVisible(index is not None)
        del blocker

    def set_scene_level(self,*_):
        if not hasattr(self,'view'):return
        if self.busy:self.refresh_scene_level(self.selected_object());return
        obj=self.selected_object()
        if obj is None or self.view.selection.index_for(obj['id']) is None:return
        self.view.selection.set_level(obj['kind'],self.scene_level.currentData())
        self.update_scene_selection_controls()
        if self._statistics_object_id==obj['id']:
            self.set_statistics(self.scene_rows(obj),obj['name'],source_object=obj)

    def update_scene_selection_controls(self):
        if not hasattr(self,'view'):return
        mapping=self.view.selection.selection();count=sum(len(ids) for ids in mapping.values())
        obj=self.selected_object();ids=self.selected_scene_ids(obj)
        self.refresh_scene_level(obj)
        index=self.view.selection.index_for(obj['id']) if obj else None
        level=self.view.selection.level(obj['kind']) if index is not None else None
        level_text=self.scene_level.currentText() if index is not None else '实例'
        self.scene_selection_info.setText(f'场景选中 {count} 个实例 / {len(mapping)} 组对象\n'+
            (f'当前 {obj["name"]}：{len(ids)} 个{level_text}选中。' if obj else '点击三维实例，或先选择场景对象。'))
        if level in ('soma','seed','spine_head'):
            extra='圆选按中心选取；点选可拾取可见表面。'
            if not index.level_ids(level):extra='当前对象没有此类附件；可在编辑器中检测或添加。'
            if level in ('seed','spine_head'):extra+=' 删除候选不会删除已生长路径。'
            self.scene_selection_info.setText(self.scene_selection_info.text()+'\n'+extra)
        supported=bool(obj and (obj['kind'] in ('spots','surface','cells') or index is not None) and self.cell_root(obj) is None and ids and not self.busy)
        self.scene_edit_button.setEnabled(supported);self.scene_delete_button.setEnabled(supported)
        label_supported=supported and (obj['kind']!='filaments' or level in ('node','edge','branch','filament','soma','seed','spine_head'))
        self.scene_label_button.setEnabled(label_supported)
        self.scene_label_button.setToolTip('写入当前层级的独立文字；清空输入可移除。分支拆分或合并后原文字失效，不改附件Keep/Discard；整轨模式标记全部成员观察点。')
        self.scene_recenter_button.setEnabled(supported and obj['kind']=='spots')
        self.spot_display_button.setEnabled(bool(obj and obj['kind']=='spots' and not self.busy))
        self.morphology_button.setEnabled(bool(obj and obj['kind'] in ('surface','cells') and 'labels' in obj['result'] and not self.busy))

    def scene_selection_changed(self,mapping):
        if self._selection_sync:return
        if mapping:self.play_timer.stop();self.play.setIcon(icon('play'))
        self._selection_sync=True
        try:
            obj=self.selected_object()
            if mapping and (obj is None or obj['id'] not in mapping):
                key=next(iter(mapping));iterator=QtWidgets.QTreeWidgetItemIterator(self.tree)
                while iterator.value():
                    item=iterator.value()
                    if item.data(0,QtCore.Qt.UserRole)==('object',key):self.tree.setCurrentItem(item);break
                    iterator+=1
            self.update_scene_selection_controls();self.sync_statistics_selection()
        finally:self._selection_sync=False

    def clear_scene_selection(self):self.view.selection.set_selection({},emit=True)

    def sync_statistics_selection(self):
        if not hasattr(self, 'table'):
            return
        objkey = self._statistics_object_id
        if objkey is not None:
            index = self.view.selection.index_for(objkey)
            compatible = index is None or self._statistics_level == self.view.selection.level(index.kind)
            identities = self.view.selection.selection().get(objkey, ()) if compatible else ()
            rows = (self._statistics_id_to_row[int(value)] for value in identities if int(value) in self._statistics_id_to_row)
            self.stats_proxy.restore_selection(self.table.selectionModel(), rows)
        self._refresh_statistics_actions()

    def _refresh_statistics_actions(self):
        self.stats_export_selection.setEnabled(self.table.selectionModel().hasSelection())
        if hasattr(self, 'stats_overview'):
            self.stats_overview.sync_selection()

    def statistics_selection_changed(self,*_):
        self._refresh_statistics_actions()
        if self._selection_sync or self._statistics_object_id is None:return
        obj=next((o for o in self.objects if o['id']==self._statistics_object_id),None)
        if obj is None:return
        index=self.view.selection.index_for(obj['id'])
        if obj['kind'] not in ('spots','surface','cells') and index is None:return
        if index is not None and self._statistics_level!=self.view.selection.level(obj['kind']):return
        ids=[int(self.stats_model.row_record(self.stats_proxy.mapToSource(index).row())['id'])
             for index in self.table.selectionModel().selectedRows()]
        mapping=self.view.selection.selection()
        if ids:mapping[obj['id']]=tuple(ids)
        else:mapping.pop(obj['id'],None)
        self.view.selection.set_selection(mapping,emit=True)

    def statistics_reset_begin(self):
        source = self.stats_model.source_rows()
        rows = ()
        if self._statistics_object_id is None and self.table.selectionModel() is not None:
            rows = self.stats_proxy.selected_source_rows(self.table.selectionModel())
        self._statistics_reset_stack.append((self._selection_sync, source, rows))
        self._selection_sync = True

    def statistics_reset_end(self):
        prior, source, rows = self._statistics_reset_stack.pop()
        if rows and self._statistics_object_id is None and source is self.stats_model.source_rows():
            self.stats_proxy.restore_selection(self.table.selectionModel(), rows)
        self._selection_sync = prior
        self._statistics_view_revision += 1
        self.sync_statistics_selection()

    def show_selected_statistics(self):
        obj=self.selected_object();ids=set(self.selected_scene_ids(obj))
        if obj and ids:
            rows=[row for row in self.scene_rows(obj) if int(row['id']) in ids]
            self.set_statistics(rows,obj['name']+' · 选中实例',source_object=obj)

    def edit_selected_instance(self):
        obj=self.selected_object();ids=self.selected_scene_ids(obj)
        if self.busy or obj is None or not ids or self.cell_edit_blocked(obj):return
        index=self.view.selection.index_for(obj['id'])
        if index is not None:
            attr,opener=('filament_dialog',self.open_filament_editor) if obj['kind']=='filaments' else ('track_dialog',self.open_track_editor)
            dialog=getattr(self,attr)
            if dialog is not None and dialog.obj is not obj:
                self.statusBar().showMessage('另一对象的编辑草稿仍然打开；请先处理并关闭该窗口。',15000);return
            if dialog is None:opener(obj);dialog=getattr(self,attr)
            if dialog is not None:dialog.select_from_scene(self.view.selection.level(obj['kind']),ids);dialog.show()
            return
        if obj['kind']=='spots' and len(ids)==1:self.edit_spots(obj,ids[0]);return
        dialog=self.edit_instances()
        if dialog is not None:dialog.ids.setText(','.join(map(str,ids)))

    def delete_selected_instances(self):
        obj=self.selected_object();ids=self.selected_scene_ids(obj)
        if self.busy or obj is None or not ids or self.cell_edit_blocked(obj):return
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        index=self.view.selection.index_for(obj['id'])
        if index is not None:
            from weiview.scene.graph_selection import delete_selection
            level=self.view.selection.level(obj['kind']);spacing=self.dataset.spacing
            volume=None if obj['kind']=='tracks' else self.dataset.volume(obj['frame'],obj['channel'])
            self.run_object_operation(obj,'删除选中图结构',lambda:delete_selection(index,level,ids,spacing=spacing,volume=volume))
            return
        if obj['kind'] not in ('spots','surface','cells'):return
        from weiview.scene.object_ops import select_result
        result=obj['result']
        self.run_object_operation(obj,'删除选中实例',lambda:select_result(result,ids,keep=False))

    def label_selected_instances(self):
        obj=self.selected_object();ids=set(self.selected_scene_ids(obj))
        if self.busy or obj is None or not ids or self.cell_edit_blocked(obj):return
        index=self.view.selection.index_for(obj['id'])
        level=self.view.selection.level(obj['kind']) if index is not None else None
        if index is not None:
            if obj['kind']=='filaments' and level not in ('node','edge','branch','filament','soma','seed','spine_head'):return
            if obj['kind']=='tracks':ids=set(index.members(level,ids)['node_ids'])
        elif obj['kind'] not in ('spots','surface','cells'):return
        label=self.scene_instance_label.text();result=obj['result']
        def calculate():
            if obj['kind']=='filaments' and level in ('node','edge','branch','soma','seed','spine_head'):
                from weiview.filaments.filament_annotations import annotate_filament
                return annotate_filament(result,level,ids,label)
            rows=[dict(row,label=label) if int(row['id']) in ids else row for row in result['rows']]
            return {**result,'rows':rows}
        self.run_object_operation(obj,'标记选中实例',calculate,dict(instance_labels=dict(ids=sorted(ids),label=label,level=level)),metadata_only=True)

    def recenter_selected(self):
        obj=self.selected_object();ids=self.selected_scene_ids(obj)
        if self.busy or obj is None or obj['kind']!='spots' or not ids or self.cell_edit_blocked(obj):return
        if self.spot_recenter_dialog:
            if self.spot_recenter_dialog.obj is obj and tuple(self.spot_recenter_dialog.ids)==tuple(ids):
                self.spot_recenter_dialog.show();return
            self.spot_recenter_dialog.close()
        from weiview.spots.spot_recenter_dialog import SpotRecenterDialog
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        dialog=SpotRecenterDialog(self,obj,ids);self.spot_recenter_dialog=dialog
        def finished(_):
            if self.spot_recenter_dialog is dialog:self.spot_recenter_dialog=None
            dialog.deleteLater()
        dialog.finished.connect(finished);dialog.show()

    def object_selected(self, *, activate_tab=True):
        obj=self.selected_object()
        pending=self._pending_creation
        if pending is not None and not self._preview_target_current(pending):
            self.cancel_creation_preview(message='替换对象已改变，请重新计算预览。')
        if self.external_manipulator and self.external_manipulator.obj is not obj:self.stop_external_tools()
        frozen=self.cell_root(obj) is not None
        for control in self._object_appearance_controls:
            control.setEnabled(obj is not None)
        self.instance_edit_button.setEnabled(obj is not None and not frozen and obj['kind']!='external')
        self.classification_button.setEnabled(obj is not None and obj['kind'] in ('surface','cells','spots'))
        self.object_scalar_color_button.setEnabled(obj is not None and obj['kind'] in ('surface','cells','spots'))
        filament=bool(obj and obj['kind']=='filaments' and 'filament_meta' in obj['result'])
        self.object_filament_tubes.setVisible(filament)
        if filament:
            with QtCore.QSignalBlocker(self.object_filament_tubes):
                self.object_filament_tubes.setChecked(obj['result']['filament_meta'].get('display',{}).get('tubes',False))
        self.instance_edit_button.setToolTip('组合统计快照；先复制为独立 Surface / Spots 再编辑。' if frozen else '')
        self.cell_convert_button.setEnabled(frozen);self.cell_export_button.setEnabled(frozen)
        if obj:
            self._inspected_object_uid = obj['scene_uid']
            self.rows=obj['result'].get('rows',[])
            self.object_info.setText(f'{obj["name"]}\n记录数：{len(self.rows)}\n通道 {obj["channel"]+1} · T {obj["frame"]+1 if obj["frame"]>=0 else "全部"}\n单位：{self.dataset.unit}')
            self.show_surface_construction_info(obj['result'])
            if obj['kind']=='external':
                self.object_info.setTextFormat(QtCore.Qt.PlainText)
                self.object_info.setText(f'{obj["name"]}\n静态外部模型 · 全部时间帧 · 不绑定图像通道\n单位：{self.dataset.unit}')
            if obj['kind']=='filaments' and 'somas' in obj['result']:
                self.object_info.setText(self.object_info.text()+f'\n胞体：{len(obj["result"]["somas"])} · 在路径/分支编辑中查看胞体统计')
            if obj['kind']=='filaments' and 'seed_ids' in obj['result']:
                self.object_info.setText(self.object_info.text()+f'\n种子：{len(obj["result"]["seed_ids"])} · 在种子/分类窗口查看 Keep/Discard')
            if obj['kind']=='filaments' and 'spine_seed_ids' in obj['result']:
                self.object_info.setText(self.object_info.text()+f'\n棘突候选：{len(obj["result"]["spine_seed_ids"])} · 在棘突窗口检查独立来源与连接')
            if obj['kind']=='tracks':
                divisions=len({r['parent_observation_id'] for r in obj['result'].get('lineage',[])})
                self.object_info.setText(self.object_info.text()+f'\n轨迹段：{len(obj["result"].get("summary",[]))} · 候选分裂：{divisions}')
            if frozen:self.object_info.setText(self.object_info.text()+'\n组合快照 · 复制组件后可编辑')
            self.object_label.setText(obj.get('label',''))
            self.object_opacity.blockSignals(True)
            self.object_opacity.setValue(obj.get('opacity',0.85 if obj['kind'] in ('surface','cells') else 1.0))
            self.object_opacity.blockSignals(False)
            self.object_coloring.blockSignals(True)
            self.object_coloring.clear();self.object_coloring.addItem('统一颜色','uniform');self.object_coloring.addItem('按实例 ID 着色','id')
            if 'classifications' in obj['params']:self.object_coloring.addItem('按分类分组着色','classification')
            from weiview.scene.object_scalar_colors import numeric_fields
            for key in numeric_fields(self.rows):
                self.object_coloring.addItem('按 '+key+' 着色',key)
            self.object_coloring.setCurrentIndex(max(0,self.object_coloring.findData(obj.get('color_by','uniform'))))
            if obj['kind']=='tracks':
                self.object_coloring.clear()
                for text,key in (('统一颜色','uniform'),('按轨迹段着色','track'),('按谱系着色','lineage'),('按连接类型着色','type')):self.object_coloring.addItem(text,key)
                mode=obj['result'].get('track_meta',{}).get('display',{}).get('color_by','track');self.object_coloring.setCurrentIndex(max(0,self.object_coloring.findData(mode)))
            if obj['kind']=='filaments' and 'filament_meta' in obj['result']:
                from weiview.scene.graph_coloring import effective_graph_coloring
                self.object_coloring.clear()
                for text,key in (('统一颜色','uniform'),('按图类型着色','type'),('按分支 ID 着色','branch'),('按局部直径着色','diameter')):
                    self.object_coloring.addItem(text,key)
                self.object_coloring.setCurrentIndex(max(0,self.object_coloring.findData(effective_graph_coloring(obj,self.view.objects.get(obj['id'])))))
            if obj['kind']=='external':
                self.object_coloring.clear();self.object_coloring.addItem('来源颜色','source');self.object_coloring.addItem('统一颜色','uniform')
                mode=obj.get('external_style',{}).get('color_mode','source');self.object_coloring.setCurrentIndex(max(0,self.object_coloring.findData(mode)))
            self.object_coloring.setEnabled(obj['kind'] in ('surface','cells','spots','tracks','external') or (obj['kind']=='filaments' and 'filament_meta' in obj['result']))
            self.object_coloring.blockSignals(False)
            self.update_object_color_legend(obj)
            if activate_tab:
                self.editor_tabs.setCurrentIndex(2)
        else:
            self.object_info.setText('选择场景中的分析对象，查看统计或调整显示。')
            self.object_label.clear()
            self.object_color_legend.clear()
            self.object_coloring.setEnabled(False)
            self.object_coloring.clear()
            with QtCore.QSignalBlocker(self.object_opacity):
                self.object_opacity.setValue(.85)
            item=self.tree.currentItem()
            data=item.data(0,QtCore.Qt.UserRole) if item else None
            if not data or data[0] not in ('source', 'sources'):
                self._inspected_object_uid = None
            if data and data[0]=='channel':
                self.channel_combo.setCurrentIndex(data[1])
                self.editor_tabs.setCurrentIndex(0)
                self.display_tabs.setCurrentIndex(0)
            elif data and data[0]=='scalar' and self.scalar_workspace:
                self.editor_tabs.setCurrentWidget(self.scalar_workspace)
                self.lifetime_dialog.settings_tabs.setCurrentIndex(1)
            elif data and data[0] in ('scene', 'light'):
                self.editor_tabs.setCurrentIndex(0)
                control = self.scene_light_settings_button if data[0]=='light' else {
                    'light':self.scene_light_intensity, 'frame':self.scene_frame_style,
                    'volume':self.show_volume_button if self.render_combo.isHidden() else self.render_combo}.get(data[1])
                if control is not None:
                    self.display_tabs.setCurrentIndex(1)
                    self.display_tabs.currentWidget().ensureWidgetVisible(control)
            elif self.editor_tabs.currentIndex() == 2:
                self.editor_tabs.setCurrentIndex(0)
        self.update_scene_selection_scope();self.update_scene_selection_controls()
        self._sync_light_handles()

    def restore_object_display(self,obj):
        if obj['kind']=='external':
            from weiview.scene.external_rendering import apply_external_style
            apply_external_style(self.view.objects[obj['id']],obj.get('external_style'),color=obj['color'],opacity=obj.get('opacity',1.));return
        if 'scalar_colors' in obj:
            from weiview.scene.object_scalar_colors import normalize_settings
            if obj['kind'] not in ('surface','cells','spots'):raise ValueError('统计色带仅适用于Surface、Cells或Spots。')
            obj['scalar_colors']=normalize_settings(obj['scalar_colors'])
        if 'material' in obj:
            from weiview.scene.object_materials import apply_material
            apply_material(self.view.objects[obj['id']],obj['material'])
        if 'spot_display_scale' in obj:
            from weiview.spots.spot_display import apply_spot_scale
            if obj['kind']!='spots':raise ValueError('显示直径比例仅适用于斑点。')
            apply_spot_scale(self.view.objects[obj['id']],obj['spot_display_scale'])
        if 'spot_display' in obj:
            from weiview.spots.spot_display import apply_spot_display_style
            if obj['kind']!='spots':raise ValueError('斑点显示模式仅适用于斑点。')
            apply_spot_display_style(self.view.objects[obj['id']],obj['spot_display'])

    def apply_spot_display(self,obj,factor,options=None):
        from weiview.spots.spot_display import validate_spot_scale, apply_spot_scale, validate_spot_display, apply_spot_display_style
        factor=validate_spot_scale(factor)
        parameters=validate_spot_display(obj.get('spot_display') if options is None else options)
        if self.busy or self._window_closed or self.dataset is None or obj['kind']!='spots' or not any(item is obj for item in self.objects):return False
        actor=self.view.objects.get(obj['id'])
        if actor is None:return False
        styled=apply_spot_display_style(actor,parameters);scaled=apply_spot_scale(actor,factor)
        if not styled and not scaled:return False
        if scaled:obj['spot_display_scale']=factor
        if styled:obj['spot_display']=parameters
        self.view.selection.refresh_visibility();self.view.request_render();return True

    def configure_spot_display(self):
        if self.busy or self._window_closed or self.dataset is None:return
        obj=self.selected_object()
        if obj is None or obj['kind']!='spots':self.statusBar().showMessage('请先选择一个斑点对象。',10000);return
        actor=self.view.objects.get(obj['id'])
        if actor is None:return
        from weiview.data_io.object_import import dataset_metadata
        from weiview.spots.spot_display_dialog import SpotDisplayDialog
        source=self.dataset;pixels=source.data;metadata=dataset_metadata(source);result=obj['result']
        from weiview.spots.spot_display import validate_spot_display
        style=validate_spot_display(obj.get('spot_display'))
        dialog=SpotDisplayDialog(actor.GetMapper().GetScaleFactor(),**style,name=obj['name'],parent=self)
        try:
            accepted=dialog.exec_();factor=dialog.parameters() if accepted else None
            options=dialog.display_parameters() if accepted else None
        finally:dialog.deleteLater()
        current=(not self._window_closed and not self.busy and self.dataset is source and source.data is pixels and dataset_metadata(source)==metadata
            and any(item is obj for item in self.objects) and obj['result'] is result and self.view.objects.get(obj['id']) is actor)
        if accepted and current:self.apply_spot_display(obj,factor,options)

    def apply_object_material(self,obj,parameters):
        from weiview.scene.object_materials import validate_style, apply_material
        p=validate_style(parameters)
        if self.busy or self._window_closed or self.dataset is None or not any(item is obj for item in self.objects):return False
        actor=self.view.objects.get(obj['id'])
        if actor is None:return False
        if obj['kind']=='external':
            from weiview.scene.object_materials import material_from_actor
            from weiview.scene.external_rendering import get_external_style
            before=material_from_actor(actor);changed={key:value for key,value in p['material'].items() if value!=before[key]}
            if not changed and actor.GetProperty().GetOpacity()==p['opacity']:return False
            material={**get_external_style(actor)['material'],**changed}
            self.apply_external_material(obj,material,opacity=p['opacity'])
            if self.selected_object() is obj:
                with QtCore.QSignalBlocker(self.object_opacity):self.object_opacity.setValue(p['opacity'])
            return True
        opacity_changed=actor.GetProperty().GetOpacity()!=p['opacity']
        changed=apply_material(actor,p['material'])
        if not changed and not opacity_changed:return False
        actor.GetProperty().SetOpacity(p['opacity']);obj.update(material=p['material'],opacity=p['opacity'])
        if self.selected_object() is obj:
            with QtCore.QSignalBlocker(self.object_opacity):self.object_opacity.setValue(p['opacity'])
        if opacity_changed:self.view.selection.refresh_visibility()
        self.view.request_render();return True

    def configure_object_material(self):
        if self.busy or self.dataset is None or self._window_closed:
            return
        obj = self.selected_object()
        actor = self.view.objects.get(obj['id']) if obj is not None else None
        if actor is None:
            self.statusBar().showMessage('请先选择一个分析对象。', 10000)
            return
        from weiview.data_io.object_import import dataset_metadata
        from weiview.scene.object_materials import apply_material, material_from_actor
        from weiview.scene.object_material_dialog import ObjectMaterialDialog

        source, pixels, result = self.dataset, self.dataset.data, obj['result']
        metadata = dataset_metadata(source)
        original = actor.GetProperty()
        style = dict(material=material_from_actor(actor), opacity=original.GetOpacity())
        dialog = ObjectMaterialDialog(style, obj['kind'], name=obj['name'], parent=self)
        # An external assembly owns multiple materials. It uses its existing
        # per-part commit path. A regular actor can preview on a detached copy.
        draft = None
        if obj['kind'] != 'external':
            draft = original.NewInstance()
            draft.DeepCopy(original)

        def current():
            return (not self._window_closed and not self.busy and self.dataset is source and source.data is pixels
                    and any(item is obj for item in self.objects) and obj['result'] is result
                    and self.view.objects.get(obj['id']) is actor)

        def preview(parameters):
            if draft is None or not current():
                return
            if parameters is None:
                actor.SetProperty(original)
            else:
                actor.SetProperty(draft)
                apply_material(actor, parameters['material'])
                draft.SetOpacity(parameters['opacity'])
            self.view.request_render()

        dialog.previewRequested.connect(preview)
        try:
            parameters = dialog.parameters() if dialog.exec_() else None
        finally:
            if draft is not None and actor.GetProperty() is draft:
                actor.SetProperty(original)
                if current():
                    self.view.request_render()
            dialog.deleteLater()
        if parameters is not None and current() and dataset_metadata(source) == metadata:
            self.apply_object_material(obj, parameters)

    def apply_object_scalar_colors(self,obj,field,settings):
        from weiview.scene.object_scalar_colors import normalize_settings, numeric_fields
        p=normalize_settings(settings)
        if self.busy or self._window_closed or self.dataset is None or obj['kind'] not in ('surface','cells','spots') or not any(item is obj for item in self.objects):return False
        actor=self.view.objects.get(obj['id'])
        if actor is None:return False
        if obj.get('color_by','uniform')==field and normalize_settings(obj.get('scalar_colors'))==p:return False
        rows=obj['result'].get('rows',[])
        if field not in numeric_fields(rows):raise ValueError('请选择当前对象的数值统计字段。')
        color_instances(actor,rows,'statistic',field,settings=p)
        obj.update(color_by=field,scalar_colors=p)
        if self.selected_object() is obj:
            with QtCore.QSignalBlocker(self.object_coloring):self.object_coloring.setCurrentIndex(self.object_coloring.findData(field))
            self.update_object_color_legend(obj)
        self.view.request_render();return True

    def configure_object_scalar_colors(self):
        if self.busy or self.dataset is None or self._window_closed:return
        obj=self.selected_object()
        if obj is None or obj['kind'] not in ('surface','cells','spots'):
            self.statusBar().showMessage('请先选择Surface、Cells或Spots对象。',10000);return
        actor=self.view.objects.get(obj['id'])
        if actor is None:return
        from weiview.data_io.object_import import dataset_metadata
        from weiview.scene.object_scalar_color_dialog import ObjectScalarColorDialog
        source=self.dataset;pixels=source.data;metadata=dataset_metadata(source);result=obj['result']
        dialog=ObjectScalarColorDialog(result.get('rows',[]),obj.get('color_by'),obj.get('scalar_colors'),name=obj['name'],parent=self)
        try:accepted=dialog.exec_();p=dialog.parameters() if accepted else None
        finally:dialog.deleteLater()
        current=(not self._window_closed and not self.busy and self.dataset is source and source.data is pixels and dataset_metadata(source)==metadata
            and any(item is obj for item in self.objects) and obj['result'] is result and self.view.objects.get(obj['id']) is actor)
        if accepted and current:self.apply_object_scalar_colors(obj,p['field'],p['settings'])

    def configure_scene_text(self):
        if self.busy or self.dataset is None or self._window_closed:return
        from weiview.data_io.object_import import dataset_metadata
        from weiview.scene.scene_text_dialog import SceneTextDialog
        source=self.dataset;pixels=source.data;metadata=dataset_metadata(source)
        dialog=SceneTextDialog(self.view.scene_text.parameters(),parent=self)
        try:accepted=dialog.exec_();p=dialog.parameters() if accepted else None
        finally:dialog.deleteLater()
        if accepted and not self.busy and not self._window_closed and self.dataset is source and source.data is pixels and dataset_metadata(source)==metadata:
            self.view.scene_text.configure(p)

    def configure_scene_lights(self):
        if self.busy or self.dataset is None or self._window_closed:return
        if self.light_manipulator:self.light_manipulator.finish(False)
        from weiview.scene.scene_lights import lights_from_appearance, appearance_with_lights
        from weiview.rendering.light_settings_dialog import LightSettingsDialog
        source=self.dataset;pixels=source.data;before=copy.deepcopy(self.view.scene_appearance)
        values=lights_from_appearance(before);item=self.tree.currentItem();data=item.data(0,QtCore.Qt.UserRole) if item else None
        selected_id=data[1] if data and data[0]=='light' else (values[0]['id'] if values else None)
        dialog=LightSettingsDialog(values,parent=self,selected_id=selected_id)
        try:accepted=dialog.exec_();draft=dialog.light_specs() if accepted else None
        finally:dialog.deleteLater()
        if (accepted and draft!=values and not self._window_closed and not self.busy and self.dataset is source and source.data is pixels
                and self.view.scene_appearance==before):
            self.apply_scene_appearance(appearance_with_lights(before,draft));self.rebuild_tree()

    def toggle_light_handles(self,*_):
        self._sync_light_handles()

    def _sync_light_handles(self):
        identity=None
        if self.dataset is not None and not self._window_closed:
            item=self.tree.currentItem();data=item.data(0,QtCore.Qt.UserRole) if item else None
            if data and data[0]=='light':identity=data[1]
            elif data==('scene','light'):
                from weiview.scene.scene_lights import lights_from_appearance
                values=lights_from_appearance(self.view.scene_appearance)
                if values:identity=values[0]['id']
        if self.light_manipulator is None:
            if identity is None:return
            from weiview.rendering.light_handle_ui import LightManipulator
            self.light_manipulator=LightManipulator(self)
        self.light_manipulator.set_enabled(self.light_handles_action.isChecked())
        self.light_manipulator.set_light(identity)

    def object_style(self,value):
        obj=self.selected_object()
        if obj:
            self.view.objects[obj['id']].GetProperty().SetOpacity(value);obj['opacity']=value;self.view.request_render()
            self.view.selection.refresh_visibility()

    def object_color(self):
        obj=self.selected_object()
        if not obj:return
        color=QtWidgets.QColorDialog.getColor(QtGui.QColor.fromRgbF(*obj['color']),self,'对象颜色',QtWidgets.QColorDialog.DontUseNativeDialog)
        if color.isValid():
            obj['color']=[color.redF(),color.greenF(),color.blueF()]
            if obj['kind']=='external':
                self.set_external_color_mode(obj,'uniform',color=obj['color']);self.object_selected();return
            if obj['kind']=='tracks':self.restyle_track(obj,'uniform')
            if obj['kind']=='filaments' and 'filament_meta' in obj['result']:
                self.restyle_graph(obj,'uniform')
            self.object_coloring.setCurrentIndex(0)
            self.view.objects[obj['id']].GetProperty().SetColor(*obj['color']);self.view.request_render()

    def object_color_mode(self):
        obj=self.selected_object()
        if obj is None:return
        if obj['kind']=='external':self.set_external_color_mode(obj,self.object_coloring.currentData() or 'source');return
        if obj['kind']=='filaments':
            if 'filament_meta' in obj['result']:self.restyle_graph(obj,self.object_coloring.currentData() or 'uniform')
            return
        if obj['kind']=='tracks':self.restyle_track(obj,self.object_coloring.currentData() or 'uniform');return
        key=self.object_coloring.currentData() or 'uniform'
        if key not in ('uniform','id','classification') and key!=obj.get('color_by') and 'scalar_colors' in obj:
            from weiview.scene.object_scalar_colors import normalize_settings
            obj['scalar_colors']=normalize_settings(dict(palette=obj['scalar_colors']['palette'],reverse=obj['scalar_colors']['reverse']))
        obj['color_by']=key
        color_instances(self.view.objects[obj['id']],obj['result'].get('rows',[]),
                        mode=key if key in ('uniform','id','classification') else 'statistic',field=key,settings=obj.get('scalar_colors'))
        self.update_object_color_legend(obj)
        self.view.request_render()

    def restyle_track(self,obj,mode):
        if 'track_meta' in obj['result']:return self.restyle_graph(obj,mode)
        from weiview.tracking.tracking_graph import normalize_tracks
        result=normalize_tracks(obj['result']);result['track_meta']['display']['color_by']=mode;obj['color_by']=mode
        self.replace_object_result(obj,result)

    def set_filament_tubes(self,enabled):
        obj=self.selected_object()
        if self.busy or not obj or obj['kind']!='filaments':return
        result=obj['result'];meta=result.get('filament_meta')
        if meta is None:return
        display=meta.get('display',{})
        if bool(display.get('tubes',False))!=enabled:
            self.replace_object_result(obj,dict(result,filament_meta=dict(meta,display=dict(display,tubes=enabled))))

    def restyle_graph(self,obj,mode):
        from weiview.scene.graph_coloring import PreparedGraphColors, persist_graph_coloring, supports_graph_coloring
        if self.busy or self._window_closed or self.dataset is None or not any(o is obj for o in self.objects):return False
        actor=self.view.objects.get(obj['id'])
        if actor is None or not supports_graph_coloring(obj):return False
        changed=PreparedGraphColors(actor,obj['kind']).apply(mode,obj['color'])
        opacity=obj.get('opacity',1);visible=self.object_visible(obj)
        if actor.GetProperty().GetOpacity()!=opacity or bool(actor.GetVisibility())!=visible:
            actor.GetProperty().SetOpacity(opacity);actor.SetVisibility(visible)
            self.view.selection.refresh_visibility();changed=True
        persist_graph_coloring(obj,mode);self.update_object_color_legend(obj)
        if changed:self.view.request_render()
        return changed

    def update_object_color_legend(self,obj):
        if obj['kind']=='tracks':
            mode=obj['result'].get('track_meta',{}).get('display',{}).get('color_by','track')
            text={'uniform':'统一对象颜色。','track':'颜色区分非分支轨迹段。','lineage':'同一母系及其后代使用同色。','type':'点、连续连接和候选分裂使用不同颜色。'}[mode]
            self.object_color_legend.setText(text+'\n分裂关系是候选，需在追踪编辑中检查。');return
        if obj['kind']=='filaments':
            if 'filament_meta' not in obj['result']:self.object_color_legend.setText('旧式线图使用统一对象颜色。');return
            from weiview.scene.graph_coloring import effective_graph_coloring
            actor=self.view.objects.get(obj['id']);mode=effective_graph_coloring(obj,actor)
            if mode=='diameter':
                bounds=getattr(actor,'_graph_diameter_range',None)
                text='没有可着色的正直径。'
                if bounds is not None:
                    lo,hi=bounds
                    text=f'局部直径 {lo:.6g}–{hi:.6g} {self.dataset.unit}\nViridis · 深紫到黄 · 当前对象范围'
            else:
                text={'uniform':'图连接使用统一对象颜色。','type':'图连接按线段／棘突类型着色。','branch':'图连接按稳定分支ID循环着色。'}[mode]
            self.object_color_legend.setText(text+'\n胞体、种子和棘突头保留独立颜色。');return
        key=obj.get('color_by','uniform')
        if key=='id':text='ID 使用循环分类色；颜色不表示大小。'
        elif key=='uniform':text=''
        elif key=='classification':
            groups=obj['params'].get('classification_report',{}).get('groups',[])
            text='分类可重叠；优先显示首个匹配组的颜色，未分类为灰色。\n'+' · '.join(f'{g["name"]} {g["count"]}' for g in groups)
        else:
            from weiview.scene.object_scalar_colors import normalize_settings, color_summary
            p=normalize_settings(obj.get('scalar_colors'));info=color_summary(obj['result'].get('rows',[]),key,p)
            lo,hi=info['minimum'],info['maximum'];bounds=f'{lo:.6g} → {hi:.6g}' if lo is not None else '没有有限数值'
            text=f'{key}：{bounds}\n{p["palette"].title()} · '+('反向 · ' if p['reverse'] else '')+('固定范围' if p['range_mode']=='fixed' else '自动范围')+'；缺失值为灰色。'
        self.object_color_legend.setText(text)

    def label_object(self):
        obj=self.selected_object()
        if obj:
            obj['label']=self.object_label.text()
            result={**obj['result'],'rows':[dict(row,label=obj['label']) for row in obj['result'].get('rows',[])]}
            # 注释不改科学数据；冻结 Cell 组合也允许。新结果引用使旧预览失效。
            obj['result']=result;self._instance_id_cache.pop(obj['id'],None)
            selected=self.view.selection.selection()
            self.view.selection.register(obj['id'],obj['kind'],result,self.dataset.spacing,self.view.objects[obj['id']])
            self.view.selection.set_selection(selected,emit=True)
            self.rows=result['rows'];self.rebuild_tree(obj['id']);self.object_selected()
            if self.object_dialog and self.object_dialog.obj is obj:self.object_dialog.refresh()
            if self.spot_edit_dialog and self.spot_edit_dialog.obj is obj:self.spot_edit_dialog.refresh()
            if self.pages.currentWidget()==self.stats:self.set_statistics(self.scene_rows(obj),obj['name'],source_object=obj)
            self.statusBar().showMessage('对象标签已更新，将随统计表导出')

    def remove_selected(self):
        if self.busy:return
        if self.selected_workspace_rows():
            self.delete_scene_selection()
            return
        obj=self.selected_object()
        if obj:
            root=self.cell_root(obj)
            if root is not None and obj is not root:
                self.stop_external_tools()
                obj['visible']=False;self.view.set_object_visible(obj['id'],False);self.rebuild_tree(obj['id'])
                self.statusBar().showMessage('组件已隐藏；要保留其他组件，请取消勾选。删除整个组合请选胞体根。',15000);return
            members=[o for o in self.objects if o is obj or (root and (o is root or o.get('cell_parent')==root['id']))]
            self.record_scene_deletion({member['id'] for member in members})
        else:
            self.stop_external_tools()

    def manual_spot_size_enabled(self):
        if self.dataset is None or self.busy or self.view.selection.mode!='point' or not self.view.selection.enabled:return False
        if self.view.roi.requested_visible or (self.view.distance and self.view.distance.GetEnabled()):return False
        obj=self.selected_object()
        if obj and obj['kind']=='spots' and obj['frame']==self.current_frame:
            return not (obj.get('cell_model') or 'cell_parent' in obj)
        return self.kind_combo.currentData()=='spots'

    def adjust_manual_spot_size(self,factor):
        self.view.navigation.stop()
        if not self.diameter.hasAcceptableInput():return
        self.diameter.interpretText()
        before=self.diameter.value();self.diameter.setValue(before*factor)
        if self.diameter.value()==before:
            quantum=10**-self.diameter.decimals()
            self.diameter.setValue(before+(quantum if factor>1 else -quantum))

    def add_manual_spot(self,x,y,z):
        if self.dataset is None or self.busy:return
        obj=self.selected_object();point=np.array([x,y,z],dtype=float)
        radius=self.diameter.value()/2
        from weiview.spots.spot_edit import edit_spot
        if obj and obj['kind']=='spots' and obj['frame']==self.current_frame:
            if self.cell_edit_blocked(obj):return
            result=obj['result'];volume=self.dataset.volume(obj['frame'],obj['channel']);spacing=self.dataset.spacing
            self.play_timer.stop();self.play.setIcon(icon('play'))
            self.run_object_operation(obj,'添加斑点',lambda:edit_spot(result,volume,spacing,None,point=point,radius=radius),dict(manual_spot_edit=True))
            return
        if self.kind_combo.currentData()!='spots':return
        channel=max(0,self.channel_combo.currentIndex());dataset=self.dataset;frame=self.current_frame
        empty=dict(points=np.empty((0,3)),radii=np.empty(0),rows=[])
        self.run_job('创建手动斑点',lambda:edit_spot(empty,dataset.volume(frame,channel),dataset.spacing,None,point=point,radius=radius),
            lambda result:self.accept_result('spots',result,channel,frame,dict(manual=True),name='手动斑点') if self.dataset is dataset else None)

    def set_statistics(self,rows,title='对象统计',*,source_object=None,show=True):
        from weiview.measurements.vantage_workflow import eligible
        if show:self.set_workspace_active('stats')
        self.rows=rows
        self.stats_title=title
        obj=source_object or self.selected_object()
        bound=bool(obj and (source_object is not None or rows is obj['result'].get('rows')))
        self._statistics_object_id=obj['id'] if bound else None
        with QtCore.QSignalBlocker(self.stats_source):
            self.stats_source.clear()
            if not bound:
                self.stats_source.addItem(title, None)
            for source in self.objects:
                self.stats_source.addItem(source['name'], source['id'])
            if bound:
                self.stats_source.setCurrentIndex(self.stats_source.findData(obj['id']))
        index=self.view.selection.index_for(obj['id']) if bound else None
        self._statistics_level=self.view.selection.level(obj['kind']) if index is not None else None
        self._statistics_id_to_row={int(row['id']):i for i,row in enumerate(rows) if 'id' in row} if bound else {}
        prior=self._selection_sync;self._selection_sync=True
        try:self.stats_model.set_rows(rows)
        finally:self._selection_sync=prior
        self.stats_vantage.setEnabled(bool(self.vantage_records) or any(eligible(o) for o in self.objects))
        self.stats_export_all.setEnabled(bool(self.stats_model.rowCount()))
        for col, key in enumerate(self.stats_model.columns):
            width = 76 if key in ('id','x','y','z','frame') else 110
            self.table.setColumnWidth(col, width)
        if show:self.pages.setCurrentWidget(self.stats)
        self.filter_stats()

    def show_statistics(self):
        obj=self.selected_object()
        self.set_statistics(self.scene_rows(obj) if obj else self.rows,obj['name'] if obj else '分析统计',source_object=obj)

    def filter_stats(self):
        prior=self._selection_sync;self._selection_sync=True
        try:self.stats_proxy.set_query(self.stats_filter.text())
        finally:self._selection_sync=prior
        self.sync_statistics_selection()
        visible, total = self.stats_proxy.rowCount(), self.stats_model.rowCount()
        self.stats_filter.setEnabled(bool(total or self.stats_filter.text()))
        self.stats_export_filtered.setEnabled(bool(visible))
        self.stats_plot.setEnabled(bool(visible))
        self.stats_summary.setText(f'{visible} / {total} 行 · 双击坐标行定位切片' if total else '暂无统计结果')

    def export_filtered_csv(self):
        self.export_statistics_table(filtered=True)

    def statistic_location(self,row):
        if row is None or self.dataset is None or not all(k in row for k in ('x','y','z')):return
        location=row
        graph_index=self.view.selection.index_for(self._statistics_object_id) if self._statistics_object_id is not None else None
        if graph_index is not None and graph_index.kind=='tracks' and self._statistics_level=='track':
            members=set(graph_index.members('track',(row['id'],))['node_ids'])
            location=min((r for r in graph_index.rows('observation') if r['id'] in members),
                         key=lambda r:(r['frame'],r['id']),default=row)
        source = next((o for o in self.objects if o['id'] == self._statistics_object_id), None)
        base = source['frame'] if source and source['frame'] >= 0 else self.current_frame
        try:
            position = [float(location[k])/step for k,step in zip(('x','y','z'),self.dataset.spacing)]
            frame = float(location.get('frame', base))
        except (TypeError, ValueError):
            return
        if not frame.is_integer() or not 0 <= frame < self.dataset.n_frames:
            return
        if all(-.5 <= v < n-.5 for v,n in zip(position,self.dataset.shape[-3:][::-1])):
            return position, int(frame)

    def focus_statistic(self,index):
        row=self.stats_model.row_record(self.stats_proxy.mapToSource(index).row())
        location = self.statistic_location(row)
        if location is None:return
        position, frame = location
        # Use the same nearest voxel as the statistics preview, including half steps.
        position = [int(np.floor(v + .5)) for v in position]
        roi=self.sections.display_roi
        if roi and any(not lo<=value<=hi for value,(lo,hi) in zip(position,roi)):
            self.statusBar().showMessage('对象坐标在当前 ROI 外。扩大或清除 ROI 后可定位。',10000)
            return
        if 0<=frame<self.dataset.n_frames:self.time_slider.setValue(frame)
        if self._statistics_object_id is not None and 'id' in row:
            self.view.selection.set_selection({self._statistics_object_id:(int(row['id']),)},emit=True)
        self.set_view('section')
        self.sections.set_position(position)

    def open_filament_editor(self,obj=None,parameters=None):
        if self.busy or self.dataset is None:return
        if self.filament_dialog:
            if self.filament_dialog.obj is obj:self.filament_dialog.show()
            else:self.statusBar().showMessage('另一对象的丝状图草稿仍打开，请先处理并关闭。',12000)
            return
        from weiview.filaments.filament_editor import FilamentEditor
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        dialog=FilamentEditor(self,obj,parameters=parameters);self.filament_dialog=dialog
        def finished(_):
            if self.filament_dialog is dialog:self.filament_dialog=None
            dialog.deleteLater()
        dialog.finished.connect(finished);dialog.show()

    def edit_instances(self):
        if self.busy or self.dataset is None:return
        obj=self.selected_object()
        if obj is None:self.statusBar().showMessage('请先选择场景中的分析对象');return
        if self.cell_edit_blocked(obj):return
        if obj['kind']=='filaments':self.open_filament_editor(obj);return
        if obj['kind']=='tracks':self.open_track_editor(obj);return
        if obj['kind'] not in ('surface','cells','spots'):
            self.statusBar().showMessage('实例编辑目前用于表面、细胞与斑点');return
        if self.object_dialog:
            if self.object_dialog.obj is obj:
                self.object_dialog.show();return self.object_dialog
            self.statusBar().showMessage('另一对象的实例编辑仍打开，请先处理并关闭。',12000);return
        from weiview.scene.object_editor import ObjectEditor
        dialog=ObjectEditor(self,obj);self.object_dialog=dialog
        def finished(_):
            if self.object_dialog is dialog:self.object_dialog=None
            dialog.deleteLater()
        dialog.finished.connect(finished);dialog.show()
        return dialog

    def open_track_editor(self,obj=None):
        if self.busy or self.dataset is None:return
        obj=obj or self.selected_object()
        if obj is not None and obj['kind']!='tracks':obj=None
        if self.track_dialog:
            if self.track_dialog.obj is obj:self.track_dialog.show()
            else:self.statusBar().showMessage('另一条轨迹的草稿仍打开，请先处理并关闭。',12000)
            return
        from weiview.tracking.track_editor import TrackEditor
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        try:dialog=TrackEditor(self,obj)
        except ValueError as exc:self.error(str(exc));return
        self.track_dialog=dialog
        def finished(_):
            if self.track_dialog is dialog:self.track_dialog=None
            dialog.deleteLater()
        dialog.finished.connect(finished);dialog.show()

    def draw_surface(self,obj=None):
        if self.busy or self.dataset is None:return
        if self.surface_cut_dialog:
            self.statusBar().showMessage('三维切割草稿仍然打开；请先处理并关闭该窗口。',15000);return
        if obj is not None and self.cell_edit_blocked(obj):return
        if obj is not None and 'labels' not in obj['result']:return
        if self.label_dialog:
            if self.label_dialog.obj is not obj:
                self.statusBar().showMessage('另一表面草稿仍然打开；请先处理并关闭该窗口。',15000);return
            self.label_dialog.show();return
        from weiview.scene.label_editor import LabelEditor
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        dialog=LabelEditor(self,obj);self.label_dialog=dialog
        def finished(_):
            if self.label_dialog is dialog:self.label_dialog=None
            dialog.deleteLater()
        dialog.finished.connect(finished)
        dialog.show()

    def edit_spots(self,obj,instance_id=None):
        if self.busy or self.dataset is None or obj['kind']!='spots':return
        if self.cell_edit_blocked(obj):return
        if self.spot_edit_dialog:
            if self.spot_edit_dialog.obj is obj:
                if instance_id is not None:self.spot_edit_dialog.select(instance_id)
                self.spot_edit_dialog.show();return
            self.statusBar().showMessage('另一对象的斑点编辑仍打开，请先处理并关闭。',12000);return
        from weiview.spots.spot_editor import SpotEditor
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        dialog=SpotEditor(self,obj,instance_id);self.spot_edit_dialog=dialog
        def finished(_):
            if self.spot_edit_dialog is dialog:self.spot_edit_dialog=None
            dialog.deleteLater()
        dialog.finished.connect(finished);dialog.show()

    def open_surface_cut(self,obj=None,ids=None):
        if self.busy or self.dataset is None:return
        obj=obj or self.selected_object()
        if obj is None or 'labels' not in obj['result']:
            self.statusBar().showMessage('请先选择要切割的表面或独立标签对象。',15000);return
        if self.cell_edit_blocked(obj):return
        if self.label_dialog:
            self.statusBar().showMessage('切片绘制草稿仍然打开；请先处理并关闭该窗口。',15000);return
        if self.surface_cut_dialog:
            if self.surface_cut_dialog.obj is not obj:
                self.statusBar().showMessage('另一三维切割草稿仍然打开；请先处理并关闭该窗口。',15000);return
            self.surface_cut_dialog.show();return
        if ids is None:
            ids=self.view.selection.selection().get(obj['id'],())
            if not ids:ids=[row['id'] for row in obj['result']['rows'][:1]]
        if not ids:
            self.statusBar().showMessage('当前对象没有可切割的实例。',15000);return
        from weiview.surfaces.surface_cut_dialog import SurfaceCutDialog
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        dialog=SurfaceCutDialog(self,obj,ids);self.surface_cut_dialog=dialog
        def finished(_):
            if self.surface_cut_dialog is dialog:self.surface_cut_dialog=None
            dialog.deleteLater()
        dialog.finished.connect(finished);dialog.show()

    def open_pixel_classifier(self,obj=None):
        if self.busy or self.dataset is None:return
        if self.pixel_dialog:self.pixel_dialog.raise_();self.pixel_dialog.activateWindow();return
        from weiview.classification.pixel_workflow import PixelClassifierDialog
        try:dialog=PixelClassifierDialog(self,obj)
        except ValueError as e:self.error(str(e));return
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        self.pixel_dialog=dialog
        def finished(_):
            if self.pixel_dialog is dialog:self.pixel_dialog=None
            dialog.deleteLater()
        dialog.finished.connect(finished);dialog.show()

    def calculate_voxel_morphology(self):
        if self.busy or self.dataset is None:return
        obj=self.selected_object()
        if obj is None or obj['kind'] not in ('surface','cells') or 'labels' not in obj['result']:
            self.statusBar().showMessage('请先选择带标签的表面或细胞组件。',12000);return
        prior=obj['result']
        from threading import Event
        event=Event();self.tracking_cancel=event
        self.run_object_operation(obj,'计算体素形态统计',lambda:prior,dict(measure_morphology=True),cancel_event=event,metadata_only=True)

    def run_object_operation(self,obj,title,calculate,parameters=None,on_done=None,on_discard=None,cancel_event=None,on_finished=None,*,metadata_only=False):
        if self.busy or self.dataset is None or not any(o is obj for o in self.objects):return False
        if not metadata_only and self.cell_edit_blocked(obj):return False
        dataset=self.dataset;prior=obj['result']
        data=dataset.data;spacing=tuple(dataset.spacing);unit=dataset.unit
        source_frame,source_channel=obj['frame'],obj['channel']
        prior_classifications=copy.deepcopy(obj['params'].get('classifications'))
        requested={**obj['params'],**(parameters or {})}
        if (not metadata_only and 'surface_construction' in prior
                and 'surface_construction' not in (parameters or {})):
            original_surface_calculate=calculate
            recipe=copy.deepcopy(prior['surface_construction'])
            def calculate():
                result=original_surface_calculate()
                if result is None or 'labels' not in result:return result
                from weiview.surfaces.surface_construction import construct_surface
                return construct_surface(result,spacing,recipe['settings'],contour_step=recipe.get('contour_step'),
                    cancel=cancel_event.is_set if cancel_event is not None else None)
        from weiview.surfaces.voxel_morphology import morphology_requested
        if 'classifications' in requested or morphology_requested(requested):
            original_calculate=calculate;requested=copy.deepcopy(requested);configuration=requested.get('classifications')
            def calculate():
                try:
                    result=original_calculate()
                    if result is None or (cancel_event is not None and cancel_event.is_set()):return None
                    structural=any(rule['field'] in ('frame','channel') for group in (configuration or {}).get('groups',[]) for rule in group.get('rules',[]))
                    if structural:result={**result,'rows':[dict(row,frame=source_frame,channel=source_channel,unit=unit) for row in result['rows']]}
                    from weiview.analysis.analysis_dispatch import apply_classifications
                    return apply_classifications(result,requested,spacing=spacing,cancel=cancel_event.is_set if cancel_event is not None else None)
                except InterruptedError:
                    if cancel_event is not None and cancel_event.is_set():return None
                    raise
        if cancel_event is not None:
            cancellable_calculate=calculate
            def calculate():
                if cancel_event.is_set():return None
                try:return cancellable_calculate()
                except InterruptedError:
                    if cancel_event.is_set():return None
                    raise
        def done(result):
            if result is None or (cancel_event is not None and cancel_event.is_set()):
                self.statusBar().showMessage('场景未采用本次结果。',10000)
                if on_discard:on_discard()
                return
            if (self.dataset is not dataset or not any(o is obj for o in self.objects) or obj['result'] is not prior
                    or dataset.data is not data or tuple(dataset.spacing)!=spacing or dataset.unit!=unit
                    or obj['frame']!=source_frame or obj['channel']!=source_channel or obj['params'].get('classifications')!=prior_classifications):
                self.statusBar().showMessage('源对象已改变，计算结果已丢弃。',10000)
                if on_discard:on_discard()
                return
            unchanged=result is prior or (metadata_only and result.get('rows')==prior.get('rows') and result.get('classification_report')==prior.get('classification_report') and result.get('filament_meta') is prior.get('filament_meta'))
            text_noop=metadata_only and result is prior and 'instance_labels' in (parameters or {})
            if text_noop or (metadata_only and unchanged and all(obj['params'].get(k)==v for k,v in (parameters or {}).items())):
                if on_done:on_done()
                return
            history=self.object_history.setdefault(obj['id'],[])
            if metadata_only:history.append(dict(kind='statistics',result=prior,params=copy.deepcopy(obj['params']),color_by=obj.get('color_by','uniform'),scalar_colors=copy.deepcopy(obj.get('scalar_colors'))))
            else:history.append((obj['result'],copy.deepcopy(obj['params'])))
            del history[:-2]
            obj['params']={**obj['params'],**(parameters or {})}
            if 'classification_report' in result:obj['params']['classification_report']=copy.deepcopy(result['classification_report'])
            if metadata_only:self.replace_object_annotations(obj,result,refresh_colors=self.annotation_colors_changed(obj,prior,result))
            else:self.replace_object_result(obj,result)
            if on_done:on_done()
        return self.run_job(title,calculate,done,on_finished=on_finished)

    def replace_object_result(self,obj,result):
        from weiview.surfaces.surface_construction import constructed_mesh
        constructed_mesh(result,self.dataset.spacing)
        if obj['kind']=='external':return self.apply_external_result(obj,result,remember=False)
        if is_mesh_result(result):
            from weiview.data_io.object_import import _validate_result, dataset_metadata
            _validate_result(obj,result,dataset_metadata(self.dataset))
        selected_ids=self.view.selection.selection().get(obj['id'],())
        self._instance_id_cache.pop(obj['id'],None)
        assets={key:obj['result'][key] for key in ('classifier_model','classifier_annotations') if key in obj['result'] and key not in result}
        if assets:result={**result,**assets}
        if self.cell_edit_blocked(obj):return
        for row in result.get('rows',[]):
            if obj['kind']!='tracks':row['frame']=obj['frame']
            row.update(channel=obj['channel'],unit=self.dataset.unit)
        obj['result']=result
        self.view.remove_object(obj['id'])
        actor=self.view.add_object(obj['id'],obj['kind'],result,self.dataset.spacing,obj['color'])
        actor.GetProperty().SetOpacity(obj.get('opacity',.85 if obj['kind'] in ('surface','cells') else 1))
        self.restore_object_display(obj)
        key=obj.get('color_by','uniform')
        if obj['kind']!='tracks' and not (obj['kind']=='filaments' and 'filament_meta' in result):
            color_instances(actor,result.get('rows',[]),key if key in ('uniform','id','classification') else 'statistic',key,settings=obj.get('scalar_colors'))
        self.view.set_object_visible(obj['id'],self.object_visible(obj))
        if selected_ids:
            selection=self.view.selection.selection();selection[obj['id']]=selected_ids
            self.view.selection.set_selection(selection,emit=True)
        self.rows=result.get('rows',[]);self.rebuild_tree(obj['id']);self.object_selected()
        if self.object_dialog and self.object_dialog.obj is obj:self.object_dialog.refresh()
        if self.spot_edit_dialog and self.spot_edit_dialog.obj is obj:self.spot_edit_dialog.refresh()
        if self._statistics_object_id==obj['id']:
            self.set_statistics(self.scene_rows(obj),obj['name'],source_object=obj,show=self.pages.currentWidget()==self.stats)

    def undo_object(self,obj):
        if self.busy or obj is None:return
        if obj['kind']=='external':self.undo_external(obj);return
        history=self.object_history.get(obj['id'],[])
        if history:
            entry=history[-1];annotation=isinstance(entry,dict) and entry.get('kind') in ('classification','statistics')
            if not annotation and self.cell_edit_blocked(obj):return
            history.pop()
            previous_color=obj.get('color_by','uniform')
            previous_scale=obj.get('scalar_colors')
            if annotation:
                result,parameters=entry['result'],entry['params'];obj['color_by']=entry['color_by']
                if entry.get('scalar_colors') is None:obj.pop('scalar_colors',None)
                else:obj['scalar_colors']=copy.deepcopy(entry['scalar_colors'])
            else:result,parameters=entry
            parameters=dict(parameters)
            if '_previous_creation_scope' in parameters:
                scope=parameters.pop('_previous_creation_scope')
                if scope is None:obj.pop('creation_scope',None)
                else:obj['creation_scope']=scope
            for key in ('surface_box_max_id','surface_cut_max_id'):
                if key in parameters or key in obj['params']:
                    parameters[key]=max(int(parameters.get(key,0)),int(obj['params'].get(key,0)))
            obj['params']=parameters
            if annotation:self.replace_object_annotations(obj,result,refresh_colors=entry['kind']!='statistics' or previous_color!=obj.get('color_by','uniform') or previous_scale!=obj.get('scalar_colors') or self.annotation_colors_changed(obj,obj['result'],result))
            else:self.replace_object_result(obj,result)

    def create_mask_channel(self,obj,ids=None,inside=True):
        p=dict(mode='intensity',inside_mode='keep' if inside else 'constant',outside_mode='constant' if inside else 'keep',source_channel=obj['channel'])
        self.create_object_channel(obj,ids,parameters=p)

    def object_channel_binding(self,obj):
        dataset=self.dataset
        if dataset is None or not any(o is obj for o in self.objects):raise ValueError('请选择当前场景的标签或 Spots 对象。')
        result=obj.get('result',{})
        if 'labels' in result:geometry=result['labels']
        elif obj.get('kind')=='spots' and all(key in result for key in ('points','radii','rows')):
            geometry={key:result[key] for key in ('points','radii','radii_xyz','rows') if key in result}
            geometry['_row_ids']=tuple(row['id'] for row in result['rows'])
        else:raise ValueError('请选择当前场景的标签或 Spots 对象。')
        if not 0<=obj['frame']<dataset.n_frames or not 0<=obj['channel']<dataset.n_channels:raise ValueError('对象时间帧或通道无效。')
        return (dataset,dataset.data,tuple(dataset.spacing),dataset.unit,tuple(dataset.channel_names),obj,result,geometry,obj['frame'],obj['channel'])

    def object_channel_binding_valid(self,binding):
        if not binding:return False
        dataset,data,spacing,unit,names,obj,result,labels,frame,channel=binding
        geometry_valid=(all(result.get(key) is labels.get(key) for key in ('points','radii','radii_xyz','rows')) and tuple(row['id'] for row in result['rows'])==labels['_row_ids'] if isinstance(labels,dict) else result.get('labels') is labels)
        return self.dataset is dataset and dataset.data is data and tuple(dataset.spacing)==spacing and dataset.unit==unit and tuple(dataset.channel_names)==names and any(o is obj for o in self.objects) and obj['result'] is result and geometry_valid and obj['frame']==frame and obj['channel']==channel

    def image_processing_binding(self,dataset=None):
        ds=dataset if dataset is not None else self.dataset
        return (ds,ds.data,tuple(ds.shape),tuple(ds.spacing),ds.unit,tuple(ds.channel_names))

    def image_processing_current(self,binding):
        ds,data,shape,spacing,unit,names=binding
        return self.dataset is ds and ds.data is data and tuple(ds.shape)==shape and tuple(ds.spacing)==spacing and ds.unit==unit and tuple(ds.channel_names)==names

    def open_image_processing(self,*,defaults=None):
        if self.busy or self.dataset is None:return
        if self.image_process_dialog:self.image_process_dialog.show();return
        from weiview.preprocessing.image_process_dialog import ImageProcessDialog, ImageProcessPreviewDialog
        from weiview.preprocessing.image_process_core import normalize_parameters
        from weiview.preprocessing.image_process_workflow import process_dataset
        import threading
        binding=self.image_processing_binding();dataset=binding[0]
        channel=self.channel_combo.currentIndex();frame=self.current_frame
        def current():return self.image_processing_current(binding)
        self.play_timer.stop();self.play.setIcon(icon('play'))
        parameters=self.image_process_parameters if defaults is None else defaults
        config=ImageProcessDialog(dataset,channel,frame,parameters=parameters,parent=self)
        try:
            if not config.exec_():return
            if not current():self.statusBar().showMessage('来源已变化，请重新打开图像处理。',10000);return
            p=normalize_parameters(config.parameters());bounds=self.roi_bounds() if p['use_roi'] else None
        except ValueError as exc:self.error(str(exc));return
        finally:config.deleteLater()
        event=threading.Event();self.tracking_cancel=event
        def calculate():
            try:
                if event.is_set() or not current():return None
                return process_dataset(dataset,p,channel=channel,frame=frame,bounds=bounds,cancel=event.is_set)
            except InterruptedError:return None
        def done(result):
            if result is None or event.is_set() or not current():return
            self.image_process_parameters=copy.deepcopy(p)
            from weiview.preprocessing.processing_preview_host import show_processing_preview
            derived=result['dataset'];summary=result['summary']
            dialog=ImageProcessPreviewDialog(dataset,derived,summary,channel,frame,parent=self)
            show_processing_preview(self,dialog,'image_process_dialog',binding,summary,'图像处理',show_channel=channel)
        self.run_job('图像处理',calculate,done)

    def open_measured_psf(self):
        if self.busy or self.dataset is None or self._window_closed:return
        if self.measured_psf_dialog:self.measured_psf_dialog.show();return
        from weiview.preprocessing.measured_psf_dialog import MeasuredPSFDialog, MeasuredPSFPreviewDialog
        from weiview.preprocessing.measured_psf_workflow import normalize_parameters, process_dataset
        from threading import Event
        binding=self.image_processing_binding();dataset=binding[0]
        channel=self.channel_combo.currentIndex();frame=self.current_frame
        def current():return not self._window_closed and self.image_processing_current(binding)
        self.play_timer.stop();self.play.setIcon(icon('play'))
        config=MeasuredPSFDialog(dataset,channel,frame,parameters=self.measured_psf_parameters,parent=self)
        try:
            if not config.exec_() or not current():return
            p=normalize_parameters(config.parameters());bounds=self.roi_bounds() if p['use_roi'] else None
        except ValueError as exc:self.error(str(exc));return
        finally:config.deleteLater()
        event=Event();self.tracking_cancel=event
        def calculate():
            try:
                if event.is_set() or not current():return None
                reference=load_dataset(p['psf_path'])
                if event.is_set() or not current():return None
                return process_dataset(dataset,reference,p,channel=channel,frame=frame,bounds=bounds,cancel=event.is_set)
            except InterruptedError:return None
        def done(result):
            if result is None or event.is_set() or not current():return
            self.measured_psf_parameters=copy.deepcopy(p)
            from weiview.preprocessing.processing_preview_host import show_processing_preview
            derived=result['dataset'];summary=result['summary']
            dialog=MeasuredPSFPreviewDialog(dataset,derived,summary,channel,frame,parent=self)
            show_processing_preview(self,dialog,'measured_psf_dialog',binding,summary,'实测 PSF',show_channel=channel)
        self.run_job('实测PSF反卷积',calculate,done)

    def open_flatfield(self):
        if self.busy or self.dataset is None:return
        if self.flatfield_dialog:self.flatfield_dialog.show();return
        from weiview.preprocessing.flatfield_dialog import FlatFieldDialog, FlatFieldPreviewDialog
        from weiview.preprocessing.flatfield_workflow import normalize_parameters, correction
        import threading
        binding=self.image_processing_binding();dataset=binding[0]
        channel=self.channel_combo.currentIndex();frame=self.current_frame
        def current():return self.image_processing_current(binding)
        self.play_timer.stop();self.play.setIcon(icon('play'))
        config=FlatFieldDialog(dataset,channel,frame,parameters=self.flatfield_parameters,parent=self)
        try:
            if not config.exec_():return
            if not current():self.statusBar().showMessage('来源已变化，请重新打开平场校正。',10000);return
            p=normalize_parameters(config.parameters());bounds=self.roi_bounds() if p['use_roi'] else None
        except ValueError as exc:self.error(str(exc));return
        finally:config.deleteLater()
        event=threading.Event();self.tracking_cancel=event
        def calculate():
            try:
                if event.is_set() or not current():return None
                flat=load_dataset(p['flat_path'])
                if event.is_set():return None
                dark=load_dataset(p['dark_path']) if p['dark_path'] else None
                if event.is_set() or not current():return None
                return correction(dataset,flat,dark,p,channel=channel,frame=frame,bounds=bounds,cancel=event.is_set)
            except InterruptedError:return None
        def done(result):
            if result is None or event.is_set() or not current():return
            self.flatfield_parameters=copy.deepcopy(p)
            from weiview.preprocessing.processing_preview_host import show_processing_preview
            derived=result['dataset'];summary=result['summary']
            dialog=FlatFieldPreviewDialog(dataset,derived,summary,channel,frame,parent=self)
            show_processing_preview(self,dialog,'flatfield_dialog',binding,summary,'平场校正')
        self.run_job('平场校正',calculate,done)

    def open_mask_channel(self,obj=None,ids=None,parameters=None):
        if self.busy or self.dataset is None:return
        obj=obj or self.selected_object()
        try:self.object_channel_binding(obj)
        except (ValueError,TypeError):self.statusBar().showMessage('请先选择 Surface / Cells 标签组件或 Spots 对象。',10000);return
        if self.mask_channel_dialog:
            if self.mask_channel_dialog.obj is obj:self.mask_channel_dialog.show();return
            self.mask_channel_dialog.discard()
        from weiview.preprocessing.mask_channel_dialog import MaskChannelDialog
        self.play_timer.stop();self.play.setIcon(icon('play'))
        dialog=MaskChannelDialog(self,obj,ids=ids,parameters=parameters);self.mask_channel_dialog=dialog
        def finished(_):
            if self.mask_channel_dialog is dialog:self.mask_channel_dialog=None
        dialog.finished.connect(finished);dialog.show()

    def create_object_channel(self,obj,ids=None,*,parameters=None,prepared=None,cancel_event=None,accept_if=None,on_done=None,on_error=None,on_finished=None):
        if self.busy:return
        import threading
        from weiview.preprocessing.mask_channel_core import normalize_parameters
        from weiview.preprocessing.mask_channel_workflow import build_channel
        try:binding=self.object_channel_binding(obj);p=normalize_parameters(parameters or dict(source_channel=obj['channel']))
        except (ValueError,TypeError) as exc:
            (on_error or self.error)(str(exc));return
        dataset=binding[0];labels=binding[7];frame=binding[8];event=cancel_event or threading.Event()
        modes=dict(intensity='掩膜',outside_distance='外部距离',inside_distance='内部距离',signed_distance='有符号距离')
        name=f'{obj["name"]} · {modes[p["mode"]]}';chosen=None if ids is None else tuple(ids)
        source={k:copy.deepcopy(obj[k]) for k in ('id','scene_uid','name','kind','frame','channel') if k in obj}
        def calculate():
            try:
                if event.is_set():raise InterruptedError()
                return build_channel(dataset,labels,p,frame=frame,ids=chosen,name=name,prepared=prepared,append=True,cancel=event.is_set),None
            except InterruptedError:return None,None
            except (ValueError,TypeError) as exc:return None,str(exc)
        def done(payload):
            result,error=payload
            if event.is_set() or not self.object_channel_binding_valid(binding) or accept_if is not None and not accept_if():
                self.statusBar().showMessage('来源或参数已变化，本次通道未追加。',10000);return
            if error:(on_error or self.error)(error);return
            if result is None:return
            camera=self.view.camera_state();selection=self.view.selection.selection();derived=result['dataset'];index=derived.n_channels-1
            record=copy.deepcopy(result['record']);record.update(channel=index,source_object=source)
            if p['mode']!='intensity':record['value_unit']=dataset.unit
            self.dataset=derived;self.mask_channel_records.append(record)
            low,high=sample_range(derived.volume(frame,index));visible=sum(bool(s['visible']) for s in self.channels)<4
            self.channels.append(dict(low=low,high=high,gamma=1.,opacity=.65,color=[1.,.8,.26],visible=visible))
            self._building=True
            self.channel_combo.addItem(f'{index+1} · {name}');self.channel_b.addItem(f'{index+1} · {name}');self._building=False
            self.sections.dataset=derived;self.sections.states=self.channels
            self.channel_combo.setCurrentIndex(index);self.render_data();self.sections.channel_ids=self.render_ids();self.sections.refresh()
            self.refresh_dataset_heading()
            self.rebuild_tree(obj['id']);self.view.restore_camera(camera);self.view.selection.set_selection(selection,emit=True);self.refresh_channel_metadata()
            self.refresh_navigation()
            if not visible:self.statusBar().showMessage('通道已追加；已有4个显示通道，请先隐藏一个再显示新通道。',15000)
            if on_done:on_done(result)
        kwargs={'on_finished':on_finished} if on_finished is not None else {}
        self.run_job('生成掩膜 / 距离通道',calculate,done,**kwargs)

    def refresh_channel_metadata(self):
        if self.dataset is None:return
        dataset=self.dataset;channel=self.channel_combo.currentIndex()
        text=f'XYZ {dataset.shape[-1]} × {dataset.shape[-2]} × {dataset.shape[-3]}\n{dataset.data.dtype} · {dataset.data.nbytes/1024**2:.1f} MB\n体素 {dataset.spacing} {dataset.unit}'
        record=next((r for r in reversed(self.mask_channel_records) if r.get('channel')==channel),None)
        if record:
            mode=record['parameters']['mode'];scope='同一几何用于全部T' if record['parameters']['frames']=='all' else f'仅 T{record["source_object"]["frame"]+1}，其余为0'
            text+='\n'+('距离值单位 '+record.get('value_unit',dataset.unit) if mode!='intensity' else '掩膜强度通道')+' · '+scope
        elif any(r.get('channel')==channel for r in self.coloc_records):text+='\n共定位0/1通道；未计算的时间帧为0'
        self.metadata.setText(text)

    def refresh_coloc_record_button(self):
        if hasattr(self,'coloc_record_button'):
            self.coloc_record_button.setVisible(any(r.get('channel')==self.channel_combo.currentIndex() for r in self.coloc_records))

    def open_coloc(self):
        if self.dataset is None:self.open_file();return
        if self.busy:return
        if self.dataset.n_channels<2:self.error('共定位需要两个不同的原始通道。');return
        if self.coloc_dialog and not self.coloc_dialog.closed:self.coloc_dialog.show();return
        from weiview.colocalization.coloc_dialog import ColocDialog
        record=next((r for r in reversed(self.coloc_records) if r.get('channel')==self.channel_combo.currentIndex()),None)
        self.play_timer.stop();self.play.setIcon(icon('play'))
        try:dialog=ColocDialog(self,record)
        except ValueError as error:self.error(str(error));return
        self.coloc_dialog=dialog
        def finished(_):
            if self.coloc_dialog is dialog:self.coloc_dialog=None
        dialog.finished.connect(finished);dialog.show()

    def open_vantage(self,record=None):
        if self.dataset is None:self.open_file();return
        if self.busy:return
        from weiview.measurements.vantage_workflow import eligible
        if not any(eligible(o) for o in self.objects) and not self.vantage_records:self.error('请先创建分析对象，再选择Vantage来源。');return
        if self.vantage_dialog and not self.vantage_dialog.closed:
            if record is not None:self.vantage_dialog.load_record(record)
            self.vantage_dialog.show();return
        from weiview.measurements.vantage_dialog import VantageDialog
        self.play_timer.stop();self.play.setIcon(icon('play'));dialog=VantageDialog(self,record);self.vantage_dialog=dialog
        def finished(_):
            if self.vantage_dialog is dialog:self.vantage_dialog=None
        dialog.finished.connect(finished);dialog.show()

    def open_filament_proximity(self):
        if self.busy or self.dataset is None:return
        selected=self.selected_object()
        spots=[o for o in self.objects if o['kind']=='spots']
        if selected is not None and selected['kind']=='spots':spots=[selected]+[o for o in spots if o is not selected]
        pair=next(((a,b) for a in spots for b in self.objects if b['kind']=='filaments' and b['frame']==a['frame']),None)
        if pair is None:self.statusBar().showMessage('请先创建同一时间帧的 Spots 与 Filament 主图。',10000);return
        self.open_relations();dialog=self.relation_dialog
        if dialog is None:return
        dialog.loading=True
        dialog.source_a.setCurrentIndex(dialog.source_a.findData(pair[0]['id']));dialog.source_b.setCurrentIndex(dialog.source_b.findData(pair[1]['id']))
        dialog.mode.setCurrentIndex(dialog.mode.findData('filament_centerline'));dialog.loading=False;dialog.changed()

    def open_relations(self,record=None):
        if record is not None and record.get('kind')=='spot_colocalization':
            self.open_spot_colocalization(record);return
        if self.dataset is None:self.open_file();return
        if self.busy:return
        from weiview.colocalization.relation_workflow import eligible
        if not any(eligible(o) for o in self.objects) and not self.relation_records:
            self.error('请先创建 Spots、Surface、Cells 标签组件或 Filament 主图，再选择对象关系来源。');return
        if self.relation_dialog and not self.relation_dialog.closed:
            if record is not None:self.relation_dialog.load_record(record)
            self.relation_dialog.show();return
        from weiview.colocalization.relation_dialog import RelationDialog
        self.play_timer.stop();self.play.setIcon(icon('play'))
        dialog=RelationDialog(self,record);self.relation_dialog=dialog
        def finished(_):
            if self.relation_dialog is dialog:self.relation_dialog=None
        dialog.finished.connect(finished);dialog.show()

    def open_spot_colocalization(self,record=None):
        if self.dataset is None:self.open_file();return
        if self.busy:return
        if sum(obj.get('kind')=='spots' for obj in self.objects)<2 and not any(item.get('kind')=='spot_colocalization' for item in self.relation_records):
            self.error('请先创建至少两组Spots，再选择斑点共定位。');return
        if self.spot_coloc_dialog and not self.spot_coloc_dialog.closed:
            if record is not None:self.spot_coloc_dialog.load_record(record)
            self.spot_coloc_dialog.show();return
        from weiview.colocalization.spot_coloc_dialog import SpotColocDialog
        self.play_timer.stop();self.play.setIcon(icon('play'))
        dialog=SpotColocDialog(self,record);self.spot_coloc_dialog=dialog
        def finished(_):
            if self.spot_coloc_dialog is dialog:self.spot_coloc_dialog=None
        dialog.finished.connect(finished);dialog.show()

    def open_contact_analysis(self,record=None):
        if self.dataset is None:self.open_file();return
        if self.busy:return
        if not any(o['kind'] in ('surface','cells') and 'labels' in o['result'] for o in self.objects) and not self.contact_records:
            self.error('请先创建逐帧 Surface 或 Cells 标签对象，再选择表面接触事件。');return
        if self.contact_dialog and not self.contact_dialog.closed:
            if record is not None:self.contact_dialog.load_record(record)
            self.contact_dialog.show();return
        from weiview.colocalization.contact_dialog import ContactAnalysisDialog
        self.play_timer.stop();self.play.setIcon(icon('play'))
        dialog=ContactAnalysisDialog(self,record);self.contact_dialog=dialog
        def finished(_):
            if self.contact_dialog is dialog:self.contact_dialog=None
        dialog.finished.connect(finished);dialog.show()

    def accept_coloc_channel(self,source,derived,record):
        if self.dataset is not source:return False
        from weiview.channels.channel_scene_host import apply_channel_scene, plan_scene
        from weiview.data_io.object_import import dataset_metadata
        if self.display_timer.isActive():self.apply_display()
        previous=self.edit_history.image_state(capture_scene=True)
        visible=sum(bool(s['visible']) for s in self.channels)<4
        channel=derived.n_channels-1
        added=dict(low=0.,high=1.,gamma=1.,opacity=.8,color=[1.,1.,1.],visible=False)
        scene=plan_scene(previous.image.scene,{index:index for index in range(source.n_channels)},dataset_metadata(derived),[added])
        scene['coloc_records'].append(dict(copy.deepcopy(record),channel=channel))
        states=[*copy.deepcopy(self.channels),dict(added,visible=visible)]
        apply_channel_scene(self,derived,states,channel,self.current_frame,scene)
        self.edit_history.record(previous)
        if not visible:self.statusBar().showMessage('结果通道已创建；已有4通道显示，请先隐藏一个再勾选结果通道。',10000)
        return True

    @staticmethod
    def write_csv(path,rows):
        columns=list(dict.fromkeys(k for row in rows for k in row))
        with open(path,'w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)

    def export_geometry(self):
        if self.dataset is None or self.busy or self._window_closed:return
        chosen=[obj for obj in self.selected_scene_objects() if obj['kind'] in ('surface','cells','external')]
        if not chosen:
            self.statusBar().showMessage('请选择场景树中的表面、细胞、外部模型或包含这些对象的文件夹。',12000);return
        dataset=self.dataset;binding=self._creation_binding()
        sources=[(obj,obj['result'],self.view.objects[obj['id']]) for obj in chosen]
        def current():
            if self._window_closed or not self._creation_current(binding):return False
            present={id(obj) for obj in self.objects}
            return all(id(obj) in present and obj['result'] is result and self.view.objects.get(obj['id']) is actor
                       for obj,result,actor in sources)
        from weiview.app.save_paths import choose_export_path, save_error
        formats=(('VRML2 (*.wrl *.vrml)','.wrl',('.wrl','.vrml')),('Inventor (*.iv)','.iv',('.iv',)))
        path=choose_export_path(self,'导出所选完整几何',self.save_destination('selected_geometry.wrl'),formats)
        if not path:return
        if self.busy:self.statusBar().showMessage('当前任务尚未结束，请稍后再导出。',12000);return
        if not current():self.statusBar().showMessage('几何导出来源已改变，请重新选择对象。',12000);return
        try:
            from weiview.scene.geometry_export_vtk import snapshot_surface, snapshot_external
            snapshots=[]
            for obj,_,actor in sources:
                if obj['kind']=='external':snapshots.extend(snapshot_external(obj,actor,dataset.unit))
                else:snapshots.append(snapshot_surface(obj,actor,dataset.unit))
        except (ValueError,TypeError) as exc:self.error(str(exc));return
        from threading import Event
        from weiview.scene.geometry_export import write_geometry
        cancelled=Event()
        def calculate():
            if not current() or cancelled.is_set():return None
            try:return write_geometry(path,snapshots,cancel=lambda:cancelled.is_set() or not current())
            except InterruptedError:return None
            except OSError as error:raise OSError(save_error(path,error)) from error
        def saved(result):
            if result is not None:
                self.settings.setValue('last_save_directory',str(result.parent))
                self.statusBar().showMessage(f'已导出 {len(chosen)} 个对象的完整几何 · {result}',15000)
            elif not self._window_closed:self.statusBar().showMessage('几何导出已取消或来源已改变。',12000)
        self._run_cancellable_scene_job('导出所选几何对象',calculate,saved,cancelled)

    def export_csv(self):
        self.export_statistics_table()

    def export_blender_scene(self):
        if self.dataset is None or self.busy or self._window_closed:
            return
        from threading import Event
        from weiview.app.save_paths import choose_export_path, save_error
        from weiview.scene.geometry_export_glb import write_blender_scene
        from weiview.scene.geometry_export_vtk import snapshot_blender_camera, snapshot_blender_mesh

        chosen = [obj for obj in self.objects if obj['kind'] in ('surface', 'cells', 'filaments') and self.object_visible(obj)]
        if not chosen:
            self.statusBar().showMessage('场景中需要先显示表面、细胞或丝状管体。', 12000)
            return
        binding = self._creation_binding()
        sources = [(obj, obj['result'], self.view.objects[obj['id']]) for obj in chosen]

        def current():
            if self._window_closed or not self._creation_current(binding):
                return False
            present = {id(obj) for obj in self.objects}
            return all(id(obj) in present and obj['result'] is result and self.view.objects.get(obj['id']) is actor
                       for obj, result, actor in sources)

        path = choose_export_path(self, '导出到 Blender', self.save_destination('weiview_scene.glb'),
                                  (('Blender · glTF 二进制 (*.glb)', '.glb', ('.glb',)),))
        if not path or self.busy or not current():
            return
        unit = self.dataset.unit
        try:
            camera = snapshot_blender_camera(self.view)
            meshes = []
            for obj, result, actor in sources:
                if obj['kind'] == 'filaments' and actor.GetMapper().GetInput().GetNumberOfLines():
                    meta = result.get('filament_meta')
                    if meta is None:
                        raise ValueError(f'{obj["name"]}缺少构建管体所需的物理半径。')
                    display = dict(meta.get('display', {}), tubes=True, color_by=getattr(actor, '_graph_coloring', 'uniform'))
                    detached = dict(result, filament_meta=dict(meta, display=display))
                    tube = self.view.make_actor('filaments', detached, self.dataset.spacing, actor.GetProperty().GetDiffuseColor())
                    tube.GetProperty().SetOpacity(actor.GetProperty().GetOpacity())
                    tube.SetUserMatrix(actor.GetMatrix())
                    actor = tube
                meshes.append(snapshot_blender_mesh(obj, actor, unit))
        except (ValueError, TypeError) as exc:
            self.error(str(exc))
            return
        cancelled = Event()

        def calculate():
            try:
                return write_blender_scene(path, meshes, camera, unit, cancel=lambda: cancelled.is_set() or not current())
            except InterruptedError:
                return None
            except OSError as exc:
                raise OSError(save_error(path, exc)) from exc

        def saved(result):
            if result is not None:
                self.settings.setValue('last_save_directory', str(result.parent))
                width, height = camera['size']
                self.statusBar().showMessage(
                    f'Blender 选用 Weiview Camera · 输出 {width} × {height} px · '
                    f'{len(meshes)} 个对象 · {len(camera["lights"])} 盏灯 · {result}', 20000)

        self._run_cancellable_scene_job('导出到 Blender', calculate, saved, cancelled)

    def _statistics_rows_snapshot(self, *, filtered=False, selected=False):
        from_table = filtered or selected or self.pages.currentWidget() is self.stats
        source = self.stats_model.source_rows() if from_table else self.rows
        dataset = self.dataset
        binding = self.image_processing_binding(dataset) if dataset is not None else None
        revision = self._statistics_view_revision
        selection = self.stats_proxy.selected_source_rows(self.table.selectionModel()) if selected else ()
        if selected:
            rows = [source[index] for index in selection]
        elif filtered:
            rows = list(self.stats_proxy.visible_rows())
        else:
            rows = list(source)

        def current():
            current_source = self.stats_model.source_rows() if from_table else self.rows
            return (not self._window_closed and current_source is source and self.dataset is dataset
                    and (binding is None or self.image_processing_current(binding))
                    and (not (filtered or selected) or self._statistics_view_revision == revision)
                    and (not selected or self.stats_proxy.selected_source_rows(self.table.selectionModel()) == selection))

        return rows, current

    def export_statistics_table(self, *, filtered=False, selected=False):
        if self.busy:
            self.statusBar().showMessage('当前任务尚未结束，请稍候')
            return
        rows, current = self._statistics_rows_snapshot(filtered=filtered, selected=selected)
        if selected:
            title, name = '导出当前选中行', 'selected_statistics.csv'
        elif filtered:
            title, name = '导出当前筛选与排序', 'filtered_statistics.csv'
        else:
            title, name = '导出完整统计表', 'statistics.csv'
        self._export_statistics_rows(rows, title, name, current=current)

    def _export_statistics_rows(self,rows,title,name,*,current=None):
        if not rows:self.statusBar().showMessage('没有可导出的统计结果');return
        from weiview.app.save_paths import choose_export_path, save_error
        formats=(('CSV (*.csv)','.csv',('.csv',)),('Excel XLS (*.xls)','.xls',('.xls',)),
                 ('Excel XLSX (*.xlsx)','.xlsx',('.xlsx',)),('维观 XML (*.xml)','.xml',('.xml',)))
        path=choose_export_path(self,title,self.save_destination(name),formats)
        if not path:return
        if current is not None and not current():
            self.statusBar().showMessage('导出来源或范围已改变，请重新选择后导出。',12000);return
        from weiview.measurements.statistics_export import export_statistics
        def write():
            try:return export_statistics(path,rows,format=path.suffix.lower()[1:])
            except OSError as error:raise OSError(save_error(path,error)) from error
        def saved(output):
            self.settings.setValue('last_save_directory',str(path.parent))
            self.statusBar().showMessage(f'已导出 {len(rows)} 行：{output}',15000)
        self.run_job(title,write,saved)

    def plot_stats(self):
        if self.busy:
            return
        rows, current = self._statistics_rows_snapshot(filtered=self.pages.currentWidget() is self.stats)
        if not rows:
            self.statusBar().showMessage('当前没有可绘制的统计行。', 12000)
            return
        numeric=list(dict.fromkeys(k for row in rows for k,v in row.items() if isinstance(v,(int,float,np.number))))
        if not numeric:return
        select=QtWidgets.QInputDialog(self);select.setWindowTitle('统计分布');select.setLabelText(f'选择数值列 · {len(rows)} 行')
        select.setComboBoxItems(numeric);select.setComboBoxEditable(False);select.setOkButtonText('查看分布');select.setCancelButtonText('取消')
        accepted=select.exec_()==QtWidgets.QDialog.Accepted;key=select.textValue();select.deleteLater()
        if not accepted:return
        if not current():
            self.statusBar().showMessage('统计来源或筛选已改变，请重新打开分布图。', 12000)
            return
        from weiview.measurements.statistics_plot import StatisticsPlotDialog
        dialog=StatisticsPlotDialog(rows,key,self)
        try:dialog.exec_()
        finally:dialog.deleteLater()

    def show_arena(self):
        self.arena_session.ensure_current()
        self.arena_session.save_preview()
        if not self._arena_config_loaded:
            self._arena_config_loaded=True
            try:config=json.loads(self.settings.value('arena/config','{}'))
            except (ValueError,TypeError):config={}
            self.arena_browser.set_config(config)
        self.set_workspace_active('arena');self.pages.setCurrentWidget(self.arena)

    def arena_add(self):
        folder=QtWidgets.QFileDialog.getExistingDirectory(self,'添加图像文件夹',str(ROOT/'samples'))
        if folder:
            self.show_arena();self.arena_browser.add_folder(folder);self.save_arena_config()

    def save_arena_config(self):
        if self._arena_config_loaded:self.settings.setValue('arena/config',json.dumps(self.arena_browser.get_config(),ensure_ascii=False))

    def open_batch_pipeline(self):
        if self.busy:return
        if self.pipeline_dialog:
            self.pipeline_dialog.show();return
        from weiview.batch.pipeline_dialog import PipelineDialog
        self.play_timer.stop();self.play.setIcon(icon('play'))
        dialog=PipelineDialog(self);self.pipeline_dialog=dialog
        dialog.show()
        paths=self.arena_browser.selected_paths()
        if paths:dialog.set_inputs(paths)

    def open_batch_history(self,path):
        from weiview.batch.batch_history import BatchHistoryDialog
        dialog=BatchHistoryDialog(Path(path),self);self.batch_history_dialogs.append(dialog)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose,True)
        dialog.openProjectRequested.connect(self.load_path)
        dialog.retryRequested.connect(self.retry_batch_history)
        dialog.set_retry_available(not self.busy)
        dialog.finished.connect(lambda _:self.batch_history_dialogs.remove(dialog) if dialog in self.batch_history_dialogs else None)
        dialog.show()

    def retry_batch_history(self, manifest):
        if self.busy:
            return
        self.open_batch_pipeline()
        self.pipeline_dialog.start_retry(manifest)

    def open_stitcher(self):
        if self.busy:return
        if self.stitch_dialog:self.stitch_dialog.show();return
        from weiview.preprocessing.stitch_dialog import StitchDialog
        self.play_timer.stop();self.play.setIcon(icon('play'))
        dialog=StitchDialog(self);self.stitch_dialog=dialog;dialog.show()

    def open_converter(self):
        if self.busy:return
        if self.converter_dialog:self.converter_dialog.show();return
        from weiview.data_io.format_dialog import ConverterDialog
        self.play_timer.stop();self.play.setIcon(icon('play'))
        dialog=ConverterDialog(self);self.converter_dialog=dialog
        dialog.openRequested.connect(self.load_path)
        dialog.show()

    def calibrate(self):
        if self.dataset is None or self.busy:return
        from dataclasses import replace
        from weiview.data_io.data import calibration_metadata
        from weiview.measurements.calibration import CalibrationDialog
        from weiview.measurements.calibration_core import can_convert_units, convert_spacing

        source=self.image_processing_binding()
        dataset,_,_,spacing,unit,_=source
        dialog=CalibrationDialog(spacing,unit,self)
        accepted=bool(dialog.exec_())
        values=tuple(dialog.values) if accepted else None
        target_unit=(dialog.unit.currentText().strip() or 'px') if accepted else None
        dialog.deleteLater()
        if not accepted:return
        if not self.image_processing_current(source):
            self.statusBar().showMessage('当前图像或标定已变化，本次校准未应用。',12000);return
        if values==spacing and target_unit==unit:
            self.statusBar().showMessage('标定未变化，保留现有对象、视图和分析历史。',12000);return

        before=calibration_metadata(dataset)
        axes=list('XYZ') if target_unit!='px' else []
        if can_convert_units(unit,target_unit):
            try:converted=convert_spacing(spacing,unit,target_unit)
            except ValueError:converted=None
            if values==converted:axes=before['calibrated_axes'].copy()
        provenance=dict(dataset.spatial_provenance,calibration_before=before,calibrated_axes=axes)
        calibrated=replace(dataset,spacing=values,unit=target_unit,spatial_provenance=provenance)
        if self._roi_edit_timer.isActive():self._roi_edits_changed(remember=True)
        roi=self.roi_state()
        workspace=self.workspace_view_state()
        ratios=dict(zip('XYZ',(new/old for new,old in zip(values,spacing))))
        for plane,viewport in workspace['viewports'].items():
            horizontal,vertical=(ratios[axis] for axis in plane)
            x,y=viewport['center']
            viewport.update(center=(x*horizontal,y*vertical),scale=viewport['scale']/horizontal)

        frame=self.current_frame;channel=self.channel_combo.currentIndex()
        pane=self.scalar_workspace;binding=pane.binding_record() if pane else None

        def accept(result=None):
            if self._window_closed or not self.image_processing_current(source):return False
            recent=self.arena_session.current_binding()
            if not self.replace_workspace_image(calibrated,self.channels,frame=frame,channel=channel,
                                                preserve_edit_history=False):
                self.statusBar().showMessage('当前工具尚未结束，校准未应用。',12000);return False
            self.restore_roi(roi)
            if binding:
                self.open_lifetime();pane=self.scalar_workspace
                pane.frame=binding['frame'];pane.channel=binding['channel']
                pane.controller.reference_frame=pane.frame;pane.controller.reference_channel=pane.channel
                with QtCore.QSignalBlocker(pane.enabled):pane.enabled.setChecked(binding['enabled'])
                pane.controller.set_pair(pair,prepared_result=result)
            self.restore_workspace_view(workspace)
            self.arena_session.restore_binding(recent)

        if not binding:
            accept()
            return
        from weiview.scalar.lifetime_dialog import LifetimeDialog
        pair=dict(pane.controller.data,spacing=calibrated.spacing,unit=calibrated.unit)
        config=binding['settings']
        config['depth_range']=tuple(z*ratios['Z'] for z in config['depth_range'])

        def prepare(cancel,progress):
            return LifetimeDialog.prepare_first_display(pair,config,cancel=cancel,progress=progress)

        self.run_open_job('应用空间校准',dataset.name,prepare,accept)

    def export_data(self,*,roi_only=False):
        if self.dataset is None or self.busy:return
        from weiview.app.save_paths import choose_export_path, choose_save_path, save_error
        from weiview.data_io.project_io import staged_file_bundle

        dataset=self.dataset
        binding=self.image_processing_binding(dataset)
        bounds=None
        if roi_only:
            try:bounds=self.roi_bounds()
            except ValueError as error:self.error(str(error));return
            title='导出 ROI 体数据'
            path=choose_save_path(self,title,self.save_destination('ROI.ome.tif'),
                                  'OME-TIFF (*.tif *.tiff)','.ome.tif',('.tif','.tiff'))
        else:
            title='导出完整体数据'
            formats=(('OME-TIFF (*.tif *.tiff)','.ome.tif',('.tif','.tiff')),
                     ('IMS 体数据 (*.ims)','.ims',('.ims',)),
                     ('NPZ (*.npz)','.npz',('.npz',)),
                     ('NPY + 校准文件 (*.npy)','.npy',('.npy',)))
            path=choose_export_path(self,title,self.save_destination('volume.ome.tif'),formats)
        if path is None:return
        if not self.image_processing_current(binding):
            self.statusBar().showMessage('选择文件期间数据已改变，请重新导出。',8000);return
        if not self.verify_roi_export_bounds(bounds):return

        def write():
            suffix=path.suffix.lower()
            destinations=(path,)
            try:
                if suffix=='.npy':
                    sidecar=path.with_suffix(path.suffix+'.json')
                    if not path.exists() and sidecar.exists():
                        raise FileExistsError('已有同名的校准文件，请另选文件名。')
                    destinations+=(sidecar,)
                output=dataset
                if bounds is not None:
                    from weiview.data_io.data import crop_volume
                    output=crop_volume(dataset,bounds)
                with staged_file_bundle(destinations,prefix='volume-export-') as pending:
                    staged=pending/path.name
                    if suffix=='.ims':
                        from weiview.data_io.ims_writer import write_ims
                        write_ims(staged,output)
                    else:save_dataset(staged,output)
            except OSError as error:
                raise OSError(save_error(path,error)) from error
            return path

        def saved(output):
            self.settings.setValue('last_save_directory',str(output.parent))
            self.statusBar().showMessage(f'{title}完成 · {output}',12000)
        self.run_job(title,write,saved)

    def export_object(self):
        if self.dataset is None or self.busy or self._window_closed:return
        obj=self.selected_object()
        if not obj:return
        dataset=self.dataset;binding=self._creation_binding();result=obj['result']
        frame,channel=obj['frame'],obj['channel']
        def current():
            return (not self._window_closed and self._creation_current(binding)
                    and any(item is obj for item in self.objects) and obj['result'] is result
                    and (obj['frame'],obj['channel'])==(frame,channel))
        if obj['kind']=='filaments' and 'filament_meta' in result:
            from weiview.filaments.filament_io import save_filament
            title='导出丝状图与统计';name='filaments.npz'
            formats=(('丝状图 (*.npz)','.npz',('.npz',)),)
            context=dict(shape=list(dataset.shape[-3:]),spacing=list(dataset.spacing),unit=dataset.unit,frame=frame,
                channel=dict(index=channel,name=dataset.channel_names[channel] if dataset.channel_names else None),
                source=dataset.source,name=obj['name'])
            def write(path):return save_filament(path,result,context)[0]
        elif 'labels' in result:
            labels=result['labels']
            title='导出分割标签';name='labels.npz'
            formats=(('NPZ (*.npz)','.npz',('.npz',)),('NPY (*.npy)','.npy',('.npy',)))
            if labels.dtype.name in ('int8','uint8','int16','uint16','int32','uint32','float32','float64'):
                formats=(('OME TIFF (*.ome.tif *.ome.tiff)','.ome.tif',('.tif','.tiff')), *formats)
                name='labels.ome.tif'
            times=None if dataset.frame_times is None else (dataset.frame_times[frame],)
            output=VolumeDataset(labels[None,None],spacing=dataset.spacing,unit=dataset.unit,channel_names=['Labels'],
                name=obj['name'],frame_times=times,time_origin=dataset.time_origin,
                spatial_provenance=copy.deepcopy(dataset.spatial_provenance))
            def write(path):save_dataset(path,output)
        else:
            self._export_statistics_rows(list(result.get('rows',[])),'导出选中对象统计','object_statistics.csv',current=current)
            return
        from weiview.app.save_paths import choose_export_path
        path=choose_export_path(self,title,self.save_destination(name),formats)
        if not path:return
        if not current():self.statusBar().showMessage('导出来源已改变，请重新选择对象。',12000);return
        self._write_object_export(title,path,write)

    def _write_object_export(self,title,path,write):
        from weiview.app.save_paths import save_error
        path=Path(path)
        def calculate():
            try:return Path(write(path) or path)
            except OSError as error:raise OSError(save_error(path,error)) from error
        def saved(output):
            self.settings.setValue('last_save_directory',str(output.parent))
            self.statusBar().showMessage(f'已导出：{output}',15000)
        self.run_job(title,calculate,saved)

    def import_labels(self):
        if self.dataset is None or self.busy or self._window_closed:return
        from threading import Event
        from weiview.data_io.object_import import dataset_metadata
        dataset=self.dataset;data=dataset.data;metadata=dataset_metadata(dataset)
        t=self.current_frame;c=max(0,self.channel_combo.currentIndex())
        def valid():
            return not self._window_closed and self.dataset is dataset and dataset.data is data and dataset_metadata(dataset)==metadata
        def stale():self.statusBar().showMessage('当前图像或标定已变化，本次标签未导入。',12000)
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入标签图像',str(ROOT),'标签 (*.tif *.tiff *.npy *.npz)')
        if not path:return
        if not valid():stale();return
        event=Event();self.tracking_cancel=event
        def discarded():
            if not valid():stale()
            else:self.statusBar().showMessage('标签导入已取消；原图与对象保持。',12000)
        def read():
            if event.is_set() or not valid():return None
            try:source=load_dataset(path)
            except InterruptedError:return None
            return source if not event.is_set() and valid() else None
        def loaded(source):
            if source is None or event.is_set():discarded();return
            if not valid():stale();return
            from weiview.data_io.label_import_dialog import LabelImportDialog
            dialog=LabelImportDialog(source,dataset,target_channel=c,target_frame=t,parent=self)
            accepted=dialog.exec_()==QtWidgets.QDialog.Accepted
            options=dialog.options() if accepted else None;dialog.deleteLater()
            if not accepted or event.is_set():return
            if not valid():stale();return
            from weiview.data_io.label_import import measure_import
            def calculate():
                if event.is_set() or not valid():return None
                try:prepared=measure_import(source,dataset,target_channel=c,target_frame=t,cancel=lambda:event.is_set() or not valid(),**options)
                except InterruptedError:return None
                return prepared if not event.is_set() and valid() else None
            def committed(prepared):
                if event.is_set() or prepared is None:discarded();return
                if not valid():stale();return
                self.accept_label_import(prepared)
            self.tracking_cancel=event
            self.run_job('测量导入标签',calculate,committed)
        self.run_job('读取标签图像',read,loaded)

    def accept_label_import(self,prepared):
        """Register the complete measured batch; retain the current view and data."""
        if not prepared:return []
        start=len(self.objects);next_id=max((o['id'] for o in self.objects),default=0)+1
        # This batch only appends root-level objects, so every existing tree path
        # remains stable, including channels, volume and grouping folders.
        path=[];item=self.tree.currentItem()
        while item is not None:
            parent=item.parent()
            path.append(parent.indexOfChild(item) if parent is not None else self.tree.indexOfTopLevelItem(item))
            item=parent
        try:
            for offset,entry in enumerate(prepared):
                self._register_scene_result(next_id+offset,'surface',entry['result'],entry['channel'],entry['frame'],
                    entry['params'],entry['name'],[(.99,.73,.30),(.43,.81,.91),(.78,.55,.91)][offset%3])
        except Exception:
            for obj in self.objects[start:]:
                if obj['id'] in self.view.objects:self.view.remove_object(obj['id'])
            del self.objects[start:]
            raise
        created=self.objects[start:]
        self.rebuild_tree()
        if path:
            item=self.tree.topLevelItem(path[-1])
            for index in reversed(path[:-1]):item=item.child(index)
            with QtCore.QSignalBlocker(self.tree):self.tree.setCurrentItem(item)
        self.update_scene_selection_controls()
        self.statusBar().showMessage(f'已导入 {len(created)} 个时间帧标签对象；当前图像与显示参数保持。',15000)
        return created

    def project_state(self, *, for_volume_switch=False):
        # Store the committed crop. A reversed numeric draft has never been applied.
        if self._roi_edit_timer.isActive():self._roi_edits_changed(remember=True)
        roi=self.roi_state()
        try:creation_scope=self.creation_time_scope.options()
        except ValueError:
            # An unfinished draft must never prevent saving existing pixels and objects.
            # Leave the editor/error visible; reopening uses single-frame mode.
            creation_scope=dict(mode='current',first=0,last=self.dataset.n_frames-1)
        scene_selection = self.scene_selection_state()
        if for_volume_switch and scene_selection['active_scene_uid'] is None:
            item = self.tree.currentItem()
            key = item.data(0, QtCore.Qt.UserRole) if item else None
            if key and key[0] in ('source', 'sources'):
                scene_selection['active_scene_uid'] = self._inspected_object_uid
        state=dict(channels=self.channels,frame=self.current_frame,camera=self.view.camera_state(),scene_text=self.view.scene_text.parameters(),measurement_records=copy.deepcopy(self.measurement_records),measurement_next_id=self._next_measurement_id,
                    render_mode=self.view.mode,scene_appearance=dict(self.view.scene_appearance),objects=[{k:v for k,v in o.items() if k!='result'} for o in self.objects],
                    roi=roi.bounds,saved_regions=roi.saved_regions,roi_box_visible=roi.visible,
                    clip_enabled=roi.clipped,keyframes=self.keyframes,table_rows=self.rows,
                    selected_channel=self.channel_combo.currentIndex(),analysis_kind=self.kind_combo.currentData(),
                    analysis_params=self.current_params(),analysis_second_channel=self.channel_b.currentIndex(),
                    roi_scope=roi.analysis_scope,creation_full_image_final=roi.full_image_final,creation_time_scope=creation_scope,coloc_records=copy.deepcopy(self.coloc_records),relation_records=copy.deepcopy(self.relation_records),contact_records=copy.deepcopy(self.contact_records),vantage_records=copy.deepcopy(self.vantage_records),stitch_records=copy.deepcopy(self.stitch_records),
                    classification_profiles=copy.deepcopy(self.classification_profiles),classification_enabled_kinds=sorted(self.classification_enabled_kinds),mask_channel_records=copy.deepcopy(self.mask_channel_records),flatfield_parameters=copy.deepcopy(self.flatfield_parameters),image_process_parameters=copy.deepcopy(self.image_process_parameters),measured_psf_parameters=copy.deepcopy(self.measured_psf_parameters),scene_selection=scene_selection)
        state['colorbar_visible']=self.colorbar_toggle.isChecked()
        state['workspace_view']=self.workspace_view_state()
        from weiview.data_io.multiple_data import active_source_entry, scene_sources
        state['volume_sources']=[dict(id=entry['id'],name=entry['name'],paths=list(entry['paths']))
            for entry in scene_sources(self) if entry['paths'] or entry.get('scene') or
            entry.get('project_snapshot') or entry['dataset'] is self.dataset]
        active=active_source_entry(self)
        state['active_volume_id']=active['id'] if active else None
        if self.scalar_workspace:
            binding=self.scalar_workspace.binding_record()
            if binding is not None:state['scalar_display']=binding
        return state

    def scene_selection_state(self):
        selected=self.view.selection.selection();active=self.selected_object()
        return dict(levels={kind:self.view.selection.level(kind) for kind in ('filaments','tracks')},
                    objects=[dict(scene_uid=o['scene_uid'],ids=list(selected[o['id']])) for o in self.objects if o['id'] in selected],
                    active_scene_uid=active['scene_uid'] if active else None,current_only=bool(self.scene_scope.currentData()))

    def restore_scene_selection(self,state):
        """Optional UI state uses persistent UIDs, never previous runtime IDs."""
        if not isinstance(state,dict):
            self.update_scene_selection_scope();return
        from weiview.scene.graph_selection import FILAMENT_LEVELS
        levels=state.get('levels',{});typed_kinds=set()
        if isinstance(levels,dict):
            for kind,available in (('filaments',FILAMENT_LEVELS),('tracks',('observation','track'))):
                level=levels.get(kind)
                if level in available:
                    self.view.selection.set_level(kind,level);typed_kinds.add(kind)
        def lookup(uid):
            matches=[o for o in self.objects if uid and o.get('scene_uid')==uid]
            return matches[0] if len(matches)==1 else None
        active=lookup(state.get('active_scene_uid'))
        self.rebuild_tree(active['id'] if active else None)
        if active is None and self.selected_object() is not None:
            with QtCore.QSignalBlocker(self.tree):
                self.tree.clearSelection()
                self.tree.setCurrentItem(None)
        with QtCore.QSignalBlocker(self.scene_scope):
            self.scene_scope.setCurrentIndex(1 if state.get('current_only') is True else 0)
        self.view.selection.set_scope(active['id'] if active and self.scene_scope.currentData() else None)
        mapping={};records=state.get('objects',[])
        for record in records if isinstance(records,list) else ():
            if not isinstance(record,dict):continue
            obj=lookup(record.get('scene_uid'));ids=record.get('ids')
            if obj is None or (obj['kind'] in ('filaments','tracks') and obj['kind'] not in typed_kinds):continue
            if isinstance(ids,list) and all(type(i) is int and i>0 for i in ids):mapping[obj['id']]=ids
        self.view.selection.set_selection(mapping)
        self.update_scene_selection_controls();self.sync_statistics_selection()

    def save_to(self,path,prepared=None,*,objects_name=None):
        """Write reproducible session plus lossless analysis arrays beside the project."""
        dataset,state,arrays=prepared if prepared is not None else self.prepare_session()
        from weiview.data_io.project_io import write_project_bundle
        return write_project_bundle(path,dataset,state,arrays,objects_name=objects_name)

    def prepare_session(self):
        # Capture Qt/VTK state on the GUI thread; the worker only writes this snapshot.
        if self.display_timer.isActive():self.apply_display()
        from weiview.data_io.multiple_data import scene_sources
        from weiview.data_io.project_scene import encode_project_scene
        from weiview.data_io.project_volumes import encode_retained_volumes
        pair=self.scalar_workspace.controller.data if self.scalar_workspace else None
        state,arrays=encode_project_scene(self.dataset,self.project_state(),(obj['result'] for obj in self.objects),pair)
        encode_retained_volumes(state,arrays,scene_sources(self),self.dataset)
        return self.dataset,state,arrays

    def save_current_project(self):
        if self.dataset is None or self.busy:return
        if self.project_path:self._save_project_to(Path(self.project_path))
        else:self.save_project_as()

    def save_project_as(self):
        if self.dataset is None or self.busy:return
        from weiview.app.save_paths import choose_save_path
        source=self.dataset;pixels=source.data
        suggested=Path(self.project_path) if self.project_path else self.save_destination('session.weiview')
        path=choose_save_path(self,'项目另存为',suggested,'维观项目 (*.weiview *.json)',
                              '.weiview',('.weiview','.json'))
        if not path:return
        if self.dataset is not source or source.data is not pixels:
            self.statusBar().showMessage('选择文件期间数据已改变，请重新保存。');return
        self._save_project_to(path)

    def save_destination(self, name):
        directory=Path(self.settings.value('last_save_directory',str(ROOT)))
        return (directory if directory.is_dir() else ROOT)/name

    def _project_archive_name(self,path):
        previous=Path(self.project_path) if self.project_path else None
        current=self._project_objects_file
        legacy=previous.with_suffix('.objects.npz').name if previous else None
        # Reuse this document's new archive; migrate legacy shared-stem names.
        if previous==path and current and Path(current).name==current and current!=legacy:return current
        protected=previous.parent/(current or legacy) if previous else None
        name=path.name+'.objects.npz'
        while (path.parent/name).exists() or (previous!=path and path.parent/name==protected):
            name=path.name+'.objects-'+uuid4().hex[:12]+'.npz'
        return name

    def _project_signature(self):
        """记录已应用的项目状态，无需扫描像素或重写工程。"""
        if self.display_timer.isActive():
            self.apply_display()
        dataset = self.dataset
        state = self.project_state()
        state.pop('table_rows', None)
        state.pop('scene_selection', None)
        state['dataset_metadata'] = (dataset.name, dataset.spacing, dataset.unit, dataset.channel_names,
                                     dataset.frame_times, dataset.time_origin, dataset.spatial_provenance)
        results = tuple((obj['scene_uid'], id(obj['result'])) for obj in self.objects)
        return id(dataset.data), results, json.dumps(state, ensure_ascii=False, separators=(',', ':'))

    def _save_project_to(self,path,*,on_saved=None):
        source=self.dataset;pixels=source.data
        try:
            prepared = self.prepare_session()
            checkpoint = self._project_signature()
        except ValueError as exc:self.error(str(exc));return
        objects_name=self._project_archive_name(path)
        def current():return self.dataset is source and source.data is pixels
        def write():
            if not current():return None
            try:return self.save_to(path,prepared,objects_name=objects_name)
            except OSError as error:
                from weiview.app.save_paths import save_error
                raise OSError(save_error(path,error)) from error
        def saved(result):
            if result is None:self.statusBar().showMessage('数据已改变，未写入旧项目。');return
            if not current():self.statusBar().showMessage('已保存之前的数据快照；当前数据尚未保存。');return
            self.project_path=Path(result);self._project_objects_file=objects_name
            from weiview.data_io.multiple_data import scene_sources
            from weiview.data_io.project_volumes import rebase_retained_volumes
            project=self.project_path.resolve()
            rebase_retained_volumes(scene_sources(self),prepared[1],project,project.parent/objects_name)
            self._project_checkpoint = checkpoint
            self.arena_session.remember(project,update_open_directory=False)
            self.settings.setValue('last_save_directory',str(path.parent))
            self.statusBar().showMessage(f'项目已保存 · {project}',12000)
            if on_saved is not None:
                on_saved()
        self.run_job('保存项目',write,saved)

    def open_project(self):
        directory=Path(self.project_path).parent if self.project_path else self.save_destination('session.weiview').parent
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'打开维观项目',str(directory),'维观项目 (*.weiview *.json)')
        if path:self.request_open_project(path)

    def request_open_project(self, path):
        if self._window_closed or self.busy or (self.lifetime_dialog and self.lifetime_dialog.running):
            return
        if self.dataset is None or not self.project_path or self._project_signature() == self._project_checkpoint:
            self.load_session(path)
            return

        active_project = self.project_path
        dialog = QtWidgets.QMessageBox(self)
        dialog.setWindowTitle('工程有未保存的修改')
        dialog.setText('打开另一个工程前，是否保存当前修改？')
        dialog.setInformativeText(Path(active_project).name)
        dialog.setIcon(QtWidgets.QMessageBox.Warning)
        save, discard, cancel = (QtWidgets.QMessageBox.Save, QtWidgets.QMessageBox.Discard,
                                 QtWidgets.QMessageBox.Cancel)
        dialog.setStandardButtons(save | discard | cancel)
        for button, text in ((save, '保存并打开'), (discard, '不保存并打开'), (cancel, '取消')):
            dialog.button(button).setText(text)
        dialog.setDefaultButton(save)
        dialog.setEscapeButton(cancel)
        answer = dialog.exec_()
        dialog.deleteLater()
        if self._window_closed or self.project_path != active_project:
            return

        def after_save():
            if self._project_signature() == self._project_checkpoint:
                self.load_session(path)
            else:
                self.statusBar().showMessage('保存期间又有修改，已保留当前工程。', 10000)

        if answer == save:
            self.stop_time_playback()
            self._save_project_to(Path(active_project), on_saved=after_save)
        elif answer == discard:
            self.load_session(path)

    def import_coordinate_table(self):
        """Preview a bounded external table, then validate fully before one append."""
        if self.busy or self.dataset is None or self._window_closed:return
        from threading import Event
        from weiview.data_io.object_import import dataset_metadata
        from weiview.data_io.coordinate_import import read_preview, prepare_import
        from weiview.data_io.coordinate_import_dialog import CoordinateImportDialog
        source=self.dataset;pixels=source.data;target=dataset_metadata(source)
        channel=self.channel_combo.currentIndex();frame=self.current_frame
        def current():
            return not self._window_closed and self.dataset is source and source.data is pixels and dataset_metadata(source)==target
        path,selected=QtWidgets.QFileDialog.getOpenFileName(self,'导入斑点 / 轨迹坐标表',str(ROOT/'results'),
            'CSV 逗号 (*.csv);;TSV 制表符 (*.tsv *.txt);;CSV 分号 (*.csv)')
        if not path or not current():return
        delimiter='\t' if 'TSV' in selected else ';' if '分号' in selected else ','
        event=Event();self.tracking_cancel=event
        def discarded():self.statusBar().showMessage('坐标表导入已取消或目标图像已改变；未添加对象。',12000)
        def read():
            if event.is_set() or not current():return None
            try:preview=read_preview(path,delimiter=delimiter,cancel=event.is_set)
            except InterruptedError:return None
            return preview if not event.is_set() and current() else None
        def imported(prepared):
            if prepared is None or not current() or event.is_set():discarded();return
            created=self._append_scene_objects(prepared)
            count=sum(len(obj['result']['rows']) for obj in created)
            self.statusBar().showMessage(f'已导入{len(created)}个对象、{count}条坐标；未重新测量图像强度。',15000)
        def preview_ready(preview):
            if preview is None or not current() or event.is_set():discarded();return
            dialog=CoordinateImportDialog(preview,target,channel,frame,self)
            try:
                accepted=dialog.exec_()
                parameters=dialog.parameters() if accepted else None
            finally:dialog.deleteLater()
            if not accepted or not current() or event.is_set():return
            self.tracking_cancel=event
            def calculate():
                if event.is_set() or not current():return None
                try:prepared=prepare_import(path,parameters,target,cancel=event.is_set)
                except InterruptedError:return None
                return prepared if not event.is_set() and current() else None
            self.run_job('校验并导入坐标表',calculate,imported)
        self.run_job('读取坐标表预览',read,preview_ready)

    def export_swc(self):
        """Export the selected immutable graph snapshot, never image intensities."""
        if self.busy or self.dataset is None or self._window_closed:return
        obj=self.selected_object()
        if obj is None or obj['kind']!='filaments' or 'filament_meta' not in obj['result']:
            self.statusBar().showMessage('请先选择要导出的Filaments形态对象。',10000);return
        from threading import Event
        from uuid import uuid4
        from weiview.data_io.object_import import dataset_metadata
        from weiview.data_io.swc_export import prepare_swc, write_swc_bundle
        from weiview.data_io.swc_export_dialog import SWCExportDialog
        source=self.dataset;pixels=source.data;metadata=dataset_metadata(source);graph=obj['result']
        context=dict(shape=list(source.shape[-3:]),spacing=list(source.spacing),unit=source.unit,frame=obj['frame'],
            channel=dict(index=obj['channel'],name=source.channel_names[obj['channel']] if source.channel_names else None),source=source.source,name=obj['name'])
        def current():
            return (not self._window_closed and self.dataset is source and source.data is pixels and dataset_metadata(source)==metadata
                and any(item is obj for item in self.objects) and obj['result'] is graph and obj['frame']==context['frame']
                and obj['channel']==context['channel']['index'] and obj['name']==context['name'])
        event=Event();self.tracking_cancel=event
        def prepare():
            if not current() or event.is_set():return None
            try:return prepare_swc(graph,context,cancel=event.is_set)['summary']
            except InterruptedError:return None
        def ready(summary):
            if summary is None or not current() or event.is_set():return
            dialog=SWCExportDialog(summary,self)
            try:accepted=dialog.exec_();parameters=dialog.parameters() if accepted else None
            finally:dialog.deleteLater()
            if not accepted or not current() or event.is_set():return
            parent=QtWidgets.QFileDialog.getExistingDirectory(self,'选择SWC输出父文件夹（创建独立子目录）',str(ROOT/'results'))
            if not parent or not current() or event.is_set():return
            directory=Path(parent)/('swc-export-'+uuid4().hex[:12]);self.tracking_cancel=event
            def write():
                if not current() or event.is_set():return None
                try:return write_swc_bundle(directory,graph,context,**parameters,cancel=event.is_set,guard=current)
                except InterruptedError:return None
            def done(manifest):
                if manifest is not None:self.statusBar().showMessage(f'已导出{len(manifest["components"])}个SWC及ID映射：{directory}',20000)
            self.run_job('导出SWC形态',write,done)
        self.run_job('检查SWC拓扑与标定',prepare,ready)

    def import_swc(self):
        """Append a validated external morphology through the scene owner."""
        if self.busy or self.dataset is None or self._window_closed:return
        from threading import Event
        from weiview.data_io.object_import import dataset_metadata
        from weiview.data_io.swc_import import read_preview, prepare_import
        from weiview.data_io.swc_import_dialog import SWCImportDialog
        source=self.dataset;pixels=source.data;target=dataset_metadata(source)
        channel=self.channel_combo.currentIndex();frame=self.current_frame
        def current():
            return not self._window_closed and self.dataset is source and source.data is pixels and dataset_metadata(source)==target
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入神经形态 SWC',str(ROOT/'results'),'SWC神经形态 (*.swc)')
        if not path or not current():return
        event=Event();self.tracking_cancel=event
        def preview_work():
            try:return read_preview(path,cancel=event.is_set)
            except InterruptedError:return None
        def imported(prepared):
            if prepared is None or not current() or event.is_set():return
            created=self._append_scene_objects(prepared)
            result=created[0]['result'];warnings=result['filament_meta']['swc_import']['warnings']
            self.statusBar().showMessage(f'已导入SWC：{len(result["points"])}节点、{len(result["edges"])}边；未测量图像强度。'+(' '.join(warnings)),15000)
        def preview_ready(preview):
            if preview is None or not current() or event.is_set():return
            dialog=SWCImportDialog(preview,target,channel,frame,self)
            try:
                accepted=dialog.exec_();parameters=dialog.parameters() if accepted else None
            finally:dialog.deleteLater()
            if not accepted or not current() or event.is_set():return
            self.tracking_cancel=event
            def prepare_work():
                try:return prepare_import(path,parameters,target,cancel=event.is_set)
                except InterruptedError:return None
            self.run_job('校验并导入SWC',prepare_work,imported)
        self.run_job('读取SWC预览',preview_work,preview_ready)

    def import_analysis_objects(self):
        """Append selected source snapshots; never load or replace source pixels."""
        if self.busy or self.dataset is None or self._window_closed:return
        from threading import Event
        from weiview.data_io.object_import import dataset_metadata, read_catalog, load_objects
        from weiview.data_io.object_import_dialog import ObjectImportDialog
        source=self.dataset;pixels=source.data;target=dataset_metadata(source)
        def current():
            return (not self._window_closed and self.dataset is source
                    and source.data is pixels and dataset_metadata(source)==target)
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入分析对象：选择来源工程或场景',str(ROOT/'results'),'支持的工程与场景 (*.weiview *.json *.ims);;维观项目 (*.weiview *.json);;Imaris 场景 (*.ims)')
        if not path or not current():return
        if Path(path).suffix.lower()=='.ims':
            self._import_imaris_scene(path,target,current)
            return
        event=Event()
        def discarded():self.statusBar().showMessage('对象导入已取消或目标图像已改变；未添加对象。',12000)
        def read():
            if event.is_set() or not current():return None
            try:catalog=read_catalog(path)
            except InterruptedError:return None
            return catalog if not event.is_set() and current() else None
        def imported(prepared):
            if prepared is None or not current() or event.is_set():discarded();return
            self._commit_imported_objects(prepared)
            self.statusBar().showMessage(f'已导入 {len(prepared)} 个对象，保留来源统计。Ctrl+Z 可撤销整批。',15000)
        def catalog_ready(catalog):
            if catalog is None or not current() or event.is_set():discarded();return
            dialog=ObjectImportDialog(catalog,target,self)
            try:
                if dialog.exec_()!=QtWidgets.QDialog.Accepted:return
                ids=dialog.selected_ids()
            finally:dialog.deleteLater()
            if not ids:return
            if not current() or event.is_set():discarded();return
            def calculate():
                if event.is_set() or not current():return None
                try:prepared=load_objects(catalog,ids,target,cancel=event.is_set)
                except InterruptedError:return None
                return prepared if not event.is_set() and current() else None
            self._run_cancellable_scene_job('导入所选分析对象',calculate,imported,event)
        self._run_cancellable_scene_job('读取工程对象目录',read,catalog_ready,event)

    def _run_cancellable_scene_job(self,title,work,done,event,*,on_finished=None):
        previous=self.tracking_cancel
        self.tracking_cancel=event
        started=self.run_job(title,work,done,on_finished=on_finished)
        if not started:self.tracking_cancel=previous
        return started

    def _import_imaris_scene(self,path,target,current):
        """Source-bound Scene8 selection, then one existing atomic append batch."""
        from threading import Event
        from weiview.data_io.imaris_scene_workflow import inspect_import_scene, prepare_selection
        from weiview.data_io.imaris_import_dialog import ImarisSceneImportDialog
        channel=self.channel_combo.currentIndex();frame=self.current_frame
        event=Event()
        def discarded():self.statusBar().showMessage('场景导入已取消或目标图像已改变；未添加对象。',12000)
        def inspect():
            if event.is_set() or not current():return None
            try:catalog=inspect_import_scene(path,cancel=event.is_set)
            except InterruptedError:return None
            return catalog if not event.is_set() and current() else None
        def imported(prepared):
            if prepared is None or not current() or event.is_set():discarded();return
            self._commit_imported_objects(prepared)
            self.statusBar().showMessage(f'已导入 {len(prepared)} 个 Imaris 场景对象，保留来源统计。Ctrl+Z 可撤销整批。',15000)
        def catalog_ready(catalog):
            if catalog is None or not current() or event.is_set():discarded();return
            dialog=ImarisSceneImportDialog(catalog,target,channel,frame,self)
            try:
                if dialog.exec_()!=QtWidgets.QDialog.Accepted:return
                paths=dialog.selected_paths();parameters=dialog.parameters()
            finally:dialog.deleteLater()
            if not paths:return
            if not current() or event.is_set():discarded();return
            def calculate():
                if event.is_set() or not current():return None
                try:prepared=prepare_selection(catalog,paths,parameters,target,cancel=event.is_set)
                except InterruptedError:return None
                return prepared if not event.is_set() and current() else None
            self._run_cancellable_scene_job('导入所选 Imaris 场景对象',calculate,imported,event)
        self._run_cancellable_scene_job('读取 Imaris 场景对象目录',inspect,catalog_ready,event)

    def _commit_imported_objects(self,prepared):
        if self._roi_edit_timer.isActive():
            self._roi_edits_changed(remember=True)
        created = self._append_scene_objects(prepared)
        self.record_scene_import(created)
        return created

    def _append_scene_objects(self,prepared,*,refresh_ui=True):
        """One append batch; rollback new actors and records before refreshing UI."""
        start=len(self.objects);active=self.selected_object();selection=self.view.selection.selection()
        remap={};created=[];group_uids={}
        try:
            for record in prepared:
                obj=self.accept_result(record['kind'],record['result'],record['channel'],record['frame'],record.get('params',{}),
                    record.get('name'),record.get('color'),allow_empty=True,refresh_ui=False)
                created.append(obj)
                if 'id' in record:remap[record['id']]=obj['id']
                for key in ('cell_model','cell_component','cell_type','cell_recipe','cell_metadata','creation_scope','label','visible','opacity','color_by','material','spot_display_scale','spot_display','scalar_colors','external_style'):
                    if key in record:obj[key]=copy.deepcopy(record[key])
                # Group identities are runtime grouping handles, not source provenance.
                for metadata in (obj['result'].get('spot_partition'),obj['result'].get('spot_colocalization'),obj['result'].get('track_meta',{}).get('contact_analysis')):
                    if isinstance(metadata,dict) and metadata.get('group_uid'):
                        old=metadata['group_uid'];metadata['group_uid']=group_uids.setdefault(old,uuid4().hex)
                actor=self.view.objects[obj['id']]
                actor.GetProperty().SetOpacity(obj.get('opacity',.85 if obj['kind'] in ('surface','cells') else 1.))
                self.restore_object_display(obj)
                color_by=obj.get('color_by','uniform')
                if obj['kind'] not in ('tracks','filaments','external'):
                    color_instances(actor,obj['result']['rows'],color_by if color_by in ('uniform','id','classification') else 'statistic',color_by,settings=obj.get('scalar_colors'))
            for record,obj in zip(prepared,created):
                if 'cell_parent' in record:obj['cell_parent']=remap[record['cell_parent']]
            for obj in created:self.view.set_object_visible(obj['id'],self.object_visible(obj))
        except Exception:
            for obj in self.objects[start:]:self.view.remove_object(obj['id'])
            del self.objects[start:]
            self.view.selection.set_selection(selection)
            raise
        if refresh_ui:self.rebuild_tree(active['id'] if active else None)
        self.view.selection.set_selection(selection)
        return created

    def load_session(self,path):
        from weiview.data_io.project_scene import decode_project_scene, prepare_project_scalar

        def read(cancel, progress):
            ds,state=load_project(path,cancel=cancel)
            directory=Path(path).parent
            archive=directory/state.get('objects_file','missing')
            if archive.is_file():
                with np.load(archive,allow_pickle=False) as arrays:
                    payload=decode_project_scene(ds,state,arrays,directory,cancel=cancel)
            else:
                payload=decode_project_scene(ds,state,{},directory,cancel=cancel)
            _,state,_,scalar=payload
            return payload,prepare_project_scalar(state,scalar,cancel=cancel,progress=progress)

        def accept(loaded):
            payload,result=loaded
            self.apply_session(payload,path,prepared_scalar=result)

        self.run_open_job('打开项目',path,read,accept)

    def apply_session(self,payload,path=None,*,preserve_sources=False,prepared_scalar=None):
        """Apply validated project state or a retained in-memory volume scene."""
        ds,state,prepared,scalar=payload
        project=self.project_path if preserve_sources else Path(path)
        self.set_dataset(ds,state.get('channels'),project_path=project,preserve_sources=preserve_sources,
                         appearance=state.get('scene_appearance'))
        if not preserve_sources:self._project_objects_file=state.get('objects_file')
        self.measurement_records=state['measurement_records'];self._next_measurement_id=state['measurement_next_id'];self.refresh_measurements()
        self.creation_time_scope.set_state(ds.n_frames,state['creation_time_scope'])
        self.flatfield_parameters=copy.deepcopy(state['flatfield_parameters'])
        self.image_process_parameters=copy.deepcopy(state['image_process_parameters'])
        self.measured_psf_parameters=copy.deepcopy(state['measured_psf_parameters'])
        remap={};linked=[]
        for obj,result in prepared:
            if 'labels' in result or 'points' in result or is_mesh_result(result) or obj['kind']=='external':
                if obj['kind']=='tracks':
                    from weiview.tracking.tracking_workflow import bind_tracks, dataset_context
                    result=bind_tracks(result,dataset_context(ds,obj['channel']))
                self.accept_result(obj['kind'],result,obj['channel'],obj['frame'],obj.get('params',{}),obj['name'],obj['color'],allow_empty=True,scene_uid=obj.get('scene_uid'),refresh_ui=False)
                restored=self.objects[-1];remap[obj['id']]=restored['id']
                restored.update({key:copy.deepcopy(obj[key]) for key in
                    ('cell_model','cell_component','cell_type','cell_recipe','cell_metadata','creation_scope','material','spot_display_scale','spot_display','scalar_colors','external_style') if key in obj})
                if 'cell_parent' in obj:linked.append((restored,obj['cell_parent']))
                self.objects[-1].update(label=obj.get('label',''),visible=obj.get('visible',True))
                opacity=obj.get('opacity',0.85 if obj['kind'] in ('surface','cells') else 1.0)
                self.objects[-1]['opacity']=opacity
                self.view.objects[self.objects[-1]['id']].GetProperty().SetOpacity(opacity)
                self.restore_object_display(restored)
                color_by=obj.get('color_by','uniform');self.objects[-1]['color_by']=color_by
                if obj['kind'] not in ('tracks','external') and not (obj['kind']=='filaments' and 'filament_meta' in result):
                    color_instances(self.view.objects[self.objects[-1]['id']],result['rows'],
                                    color_by if color_by in ('uniform','id','classification') else 'statistic',color_by,settings=restored.get('scalar_colors'))
        for obj,parent in linked:
            obj['cell_parent']=remap[parent]
        self.coloc_records=copy.deepcopy(state.get('coloc_records',[]))
        self.stitch_records=copy.deepcopy(state.get('stitch_records',[]))
        for record in self.coloc_records:
            identity=record.get('parameters',{}).get('mask_object_id')
            if identity in remap:record['parameters']['mask_object_id']=remap[identity]
        self.relation_records=copy.deepcopy(state.get('relation_records',[]))
        self.contact_records=copy.deepcopy(state.get('contact_records',[]))
        self.mask_channel_records=copy.deepcopy(state.get('mask_channel_records',[]))
        for record in self.mask_channel_records:
            source=record['source_object'];matches=[o for o in self.objects if source.get('scene_uid') and o.get('scene_uid')==source['scene_uid']]
            source['id']=matches[0]['id'] if len(matches)==1 else None
        self.vantage_records=copy.deepcopy(state.get('vantage_records',[]))
        from weiview.colocalization.relation_workflow import record_source
        for record in self.contact_records:
            context=record['context']
            saved_sources=[*context['a'],*context['b']]
            if context.get('track_source'):saved_sources.append(context['track_source'])
            for saved in saved_sources:
                source=record_source(self.objects,saved);saved['id']=source['id'] if source else None
        for record in self.relation_records:
            for side in ('a','b','c'):
                if side not in record['context']:continue
                context=record['context'][side];source=record_source(self.objects,context);context['id']=source['id'] if source else None
        self.time_slider.setValue(min(state.get('frame',0),ds.n_frames-1))
        if 'camera' in state:self.view.restore_camera(state['camera'])
        with QtCore.QSignalBlocker(self.render_combo):self.render_combo.setCurrentIndex(self.render_combo.findData(state['render_mode']))
        self.view.set_mode(state['render_mode'])
        self._refresh_opacity_editor()
        self.apply_scene_appearance(state.get('scene_appearance'))
        self.keyframes=copy.deepcopy(state.get('keyframes',[]))
        for keyframe in self.keyframes:
            if 'visibility' in keyframe:
                flags=keyframe['visibility']
                keyframe['visibility']={str(new):flags[str(old)] for old,new in remap.items() if str(old) in flags}
        self.saved_regions = state.get('saved_regions', ())
        for fields,pair in zip(self.roi_fields,state.get('roi',[])):
            for field,value in zip(fields,pair):field.setValue(value)
        self._roi_edit_timer.stop();self._roi_edits_changed()
        self.view.roi.set_visible(bool(state.get('roi_box_visible',False)))
        if state.get('clip_enabled'):
            self.clip_enabled=True;self._update_roi_display();self.edit_history.refresh()
        for obj in self.objects:self.view.set_object_visible(obj['id'],self.object_visible(obj))
        self.channel_combo.setCurrentIndex(min(state.get('selected_channel',0),ds.n_channels-1))
        self.kind_combo.setCurrentIndex(self.kind_combo.findData(state.get('analysis_kind','spots')))
        self.channel_b.setCurrentIndex(min(state.get('analysis_second_channel',1),ds.n_channels-1))
        params=dict(spot_diameter_z=0,spot_ellipsoid=False,spot_background_sigma=0,spot_fit_method='nominal',
                    spot_region_threshold=500,spot_quality_min=-1e12,spot_quality_max=1e12,
                    track_min_duration=0,track_intensity_weight=.5,track_overlap_min=.5,track_divisions=True,track_label_source='detect')
        params.update(state.get('analysis_params',{}))
        self.classification_profiles=copy.deepcopy(state.get('classification_profiles',{}))
        self.classification_enabled_kinds=set(state.get('classification_enabled_kinds',[]))
        self.restore_parameter_fields(params)
        self.crop_scope.setChecked(state.get('roi_scope',False))
        self.creation_full_image_final.setChecked(state.get('creation_full_image_final',False))
        self.creation_spatial_controls()
        self.parallel.setChecked(state.get('camera',{}).get('parallel',False))
        selection = state.get('scene_selection')
        if not isinstance(selection, dict):
            self.rebuild_tree(self.objects[-1]['id'] if self.objects else None)
        self.restore_scene_selection(selection)
        self.object_selected()
        self.rows = state.get('table_rows', self.rows)
        self.view.scene_text.configure(state['scene_text']);self.view.scene_text.refresh();self.refresh_coloc_record_button()
        self.colorbar_toggle.setChecked(state.get('colorbar_visible',False))
        if not preserve_sources and state.get('volume_sources'):
            from weiview.data_io.multiple_data import active_source_entry, restore_source_catalog
            self._volume_sources=restore_source_catalog(ds,state,project.parent,project=project)
            active=active_source_entry(self)
            if active:self._render_source_groups=[list(active['paths'])] if active['paths'] else []
            self.rebuild_tree()
        if scalar is not None:
            self.open_lifetime();pane=self.scalar_workspace;record=state['scalar_display'];d=pane.controller
            pane.frame=record['frame'];pane.channel=record['channel'];pane.preserve_camera=True
            d.reference_frame=pane.frame;d.reference_channel=pane.channel
            with QtCore.QSignalBlocker(pane.enabled):pane.enabled.setChecked(record['enabled'])
            d.set_pair(*scalar,prepared_result=prepared_scalar)
            if prepared_scalar is None:d.apply_display()
        view_state=state.get('workspace_view')
        if view_state is not None:
            self.restore_workspace_view(view_state)
        elif ds.shape[-3]==1 and scalar is None:
            self.show_dataset_view()
        if not preserve_sources:
            self._project_checkpoint = self._project_signature()
            self.arena_session.remember(project)

    def snapshot(self):
        self.export_snapshot()

    def export_snapshot(self,to_clipboard=False,*,tiff_only=False):
        if self.dataset is None or self.busy or self._window_closed:return
        if self.scalar_workspace and not self.scalar_workspace.ready_for_capture():return
        from weiview.app.snapshot import (SnapshotDialog, capture_view, captured_spatial_metadata, save_snapshot_bundle,
            snapshot_scale_context, snapshot_scale_regions, paint_snapshot_scale_bars)
        from weiview.app.snapshot_preferences import normalize_preferences
        page=self.pages.currentWidget()
        if page not in (self.view,self.sections):
            self.statusBar().showMessage('请先切换到三维或切片视图后导出快照。');return
        if self.display_timer.isActive():self.apply_display()
        if self._roi_edit_timer.isActive():self._roi_edits_changed(remember=True)
        playing=self.play_timer.isActive();interval=self.play_timer.interval()
        self.play_timer.stop();self.play.setIcon(icon('play'));self.view.navigation.stop()
        section=self.pages.currentWidget()==self.sections
        target=self.sections if section else self.view
        def window_size():
            if not section:return tuple(self.view.window.GetSize())
            ratio=target.devicePixelRatioF()
            return tuple(max(1,int(value*ratio+.5)) for value in (target.width(),target.height()))
        def section_viewport_state():
            planes = []
            for plane in self.sections.visible_planes():
                canvas = self.sections.canvases[plane]
                viewport = canvas.viewport()
                planes.append((plane, canvas.viewportTransform(), viewport.size(),
                               viewport.mapTo(target, QtCore.QPoint(0, 0))))
            return self.sections.roi_drawing, tuple(planes)
        dimensions=window_size();binding=self.image_processing_binding()
        frame=self.current_frame;indices=tuple(self.sections.indices);mode=getattr(self.sections,'section_mode',True)
        plane=self.sections.slice_plane if section and not mode else None
        roi_state = self.roi_state()
        viewports = section_viewport_state() if section else None
        channels=copy.deepcopy(self.channels);camera=self.view.camera_state();step=1 if section else self.view.step;render_mode=self.view.mode
        display_grid = None if section else self.view.volume_grid_info()
        scene_appearance=copy.deepcopy(self.view.scene_appearance)
        channel = self.channel_combo.currentIndex()
        colorbar_visible = not section and self.view.legend.visible
        def displayed_flim_result():
            pane = self.scalar_workspace
            if pane is not None and pane.matches() and (section or self.view.scalar_result is not None):
                return pane.controller.result
            return None
        flim_pane = self.scalar_workspace
        flim_result = displayed_flim_result()
        flim_source = flim_pane.controller.data if flim_result is not None else None
        flim = flim_pane.animation_metadata() if flim_result is not None else None
        if flim is not None:
            flim['settings']['show_colorbar'] = colorbar_visible
            if section:
                flim['xy_step'] = 1  # Sections sample the original voxel grid.
                flim['xy_sampling'] = 'native'
                flim.pop('grid_roi_xyz_inclusive', None)
        def current():
            return (not self._window_closed and not self.busy and self.image_processing_current(binding)
                and self.current_frame==frame and self.pages.currentWidget() is page
                and tuple(self.sections.indices)==indices and getattr(self.sections,'section_mode',True)==mode
                and (plane is None or self.sections.slice_plane==plane)
                and self.roi_state() == roi_state
                and (not section or section_viewport_state() == viewports)
                and self.view.scene_appearance == scene_appearance
                and self.channel_combo.currentIndex() == channel
                and (section or self.view.legend.visible == colorbar_visible)
                and displayed_flim_result() is flim_result
                and (flim_result is None or (self.scalar_workspace is flim_pane
                     and flim_pane.controller.data is flim_source and flim_pane.channel == flim['channel']
                     and flim_pane.ready_for_capture()))
                and self.channels==channels and self.view.camera_state()==camera and self.view.mode==render_mode and window_size()==dimensions)
        def unchanged():
            valid=current()
            if not valid and not self._window_closed:self.statusBar().showMessage('图像或视图已改变，请重新导出快照。',10000)
            return valid
        dialog=None
        path=None
        try:
            try:profile=normalize_preferences(json.loads(self.settings.value('snapshot/preferences','')))
            except (ValueError,TypeError):profile=normalize_preferences()
            dialog=SnapshotDialog(self,*dimensions)
            try:dialog.set_preferences(profile)
            except ValueError:dialog.set_preferences({}) # incompatible saved editor size; keep export usable
            if tiff_only:dialog.format.setCurrentIndex(dialog.format.findData('tiff'))
            dialog.set_transparency_available(not section);dialog.set_clipboard_mode(to_clipboard)
            scale_unit,scale_planes,scale_hint=snapshot_scale_context(self,section)
            def scale_regions(width, height):
                fitted = QtCore.QSize(*dimensions).scaled(width, height, QtCore.Qt.KeepAspectRatio) if section else None
                size = (fitted.width(), fitted.height()) if fitted is not None else None
                return snapshot_scale_regions(self, width, height, scale_planes, size)
            dialog.set_scale_bar_context(scale_unit, scale_hint, scale_regions)

            def capture_output(settings, requested_scale):
                if not unchanged():
                    return None
                width, height = settings['width'], settings['height']
                section_size = None
                if section:
                    image = QtGui.QImage(width, height, QtGui.QImage.Format_RGB888)
                    from weiview.app.theme import TOKENS
                    image.fill(QtGui.QColor(TOKENS['window']))
                    pix = self.sections.grab_for_export().scaled(width, height, QtCore.Qt.KeepAspectRatio,
                                                       QtCore.Qt.SmoothTransformation)
                    pix.setDevicePixelRatio(1)
                    section_size = pix.width(), pix.height()
                    painter = QtGui.QPainter(image)
                    painter.drawPixmap((width-pix.width())//2, (height-pix.height())//2, pix)
                    painter.end()
                    ptr = image.bits()
                    ptr.setsize(image.byteCount())
                    pixels = np.frombuffer(ptr, np.uint8).reshape(height, image.bytesPerLine())
                    pixels = pixels[:, :width*3].reshape(height, width, 3).copy()
                else:
                    self.view._settled()
                    pixels = capture_view(self.view, width, height, settings['transparent'])
                if not unchanged():
                    return None
                bars = []
                if requested_scale is not None:
                    regions = snapshot_scale_regions(self, width, height, scale_planes, section_size)
                    pixels, bars = paint_snapshot_scale_bars(pixels, regions, scale_unit, requested_scale)
                return pixels, bars

            dialog.set_preview_renderer(capture_output)
            if tiff_only:dialog.format.setEnabled(False)
            if dialog.exec_()!=QtWidgets.QDialog.Accepted or not unchanged():return
            settings=dialog.settings();profile=dialog.preferences();path=None
            requested_scale=dialog.requested_scale_bar()
            if not to_clipboard:
                from weiview.app.save_paths import choose_export_path, choose_save_path
                directory=Path(profile['directory']) if profile['remember_directory'] else None
                formats={'tiff':('TIFF (*.tif *.tiff)','.tif',('.tif','.tiff')),
                         'png':('PNG (*.png)','.png',('.png',)),
                         'jpeg':('JPEG (*.jpg *.jpeg)','.jpg',('.jpg','.jpeg'))}
                fmt=profile['format']
                name='snapshot'+formats[fmt][1]
                suggested=directory/name if directory is not None and directory.is_dir() else self.save_destination(name)
                if tiff_only:
                    output=choose_save_path(self,'保存当前画面',suggested,*formats['tiff'])
                else:
                    filters=[formats[fmt]]+[value for key,value in formats.items() if key!=fmt]
                    output=choose_export_path(self,'导出当前视图',suggested,filters)
                if not output or not unchanged():return
                path=str(output)
                suffix=Path(path).suffix.lower()
                if suffix in ('.tif','.tiff','.png','.jpg','.jpeg'):
                    profile['format']='tiff' if suffix in ('.tif','.tiff') else 'jpeg' if suffix in ('.jpg','.jpeg') else 'png'
            captured = capture_output(settings, requested_scale)
            if captured is None:
                return
            pixels, bars = captured
            if to_clipboard:
                pixels=np.ascontiguousarray(pixels)
                fmt=QtGui.QImage.Format_RGBA8888 if pixels.shape[2]==4 else QtGui.QImage.Format_RGB888
                image=QtGui.QImage(pixels.data,pixels.shape[1],pixels.shape[0],pixels.strides[0],fmt).copy()
                image.setDotsPerMeterX(round(settings['dpi']/0.0254));image.setDotsPerMeterY(round(settings['dpi']/0.0254))
                QtWidgets.QApplication.clipboard().setImage(image)
                self.statusBar().showMessage('已复制快照到剪贴板。')
            else:
                exported = dict(settings, format=profile['format'])
                if profile['format'] == 'jpeg' and exported['transparent']:
                    exported.update(transparent=False, background='white')
                metadata=dict(source=binding[0].source,spacing=binding[3],unit=binding[4],frame=frame,
                    channels=channels,display_step=step,camera=camera,render_mode=render_mode,section_indices=list(indices) if section else None,
                    section_mode=mode if section else None,section_plane=plane,export=exported,preferences=profile,
                    colorbar_visible=colorbar_visible, selected_channel=channel,
                    view='sections' if section else '3d',kind='rendered view, not raw voxels')
                metadata.update(captured_spatial_metadata(binding[0], roi_state, handles_visible=False),
                                scale_bars=bars)
                if not section:metadata['scene_appearance']=scene_appearance
                if display_grid is not None:metadata['display_grid']=display_grid
                if flim is not None:metadata['flim']=flim
                save_snapshot_bundle(path, pixels, settings['dpi'], metadata)
                self.statusBar().showMessage('已导出快照及显示参数 JSON。')
            saved_profile=dict(profile,auto_open=False)
            self.settings.setValue('snapshot/preferences',json.dumps(saved_profile,ensure_ascii=False))
            from weiview.app.debug_windows import background_debug_active
            if not to_clipboard and profile['auto_open'] and not background_debug_active():
                if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(Path(path).resolve()))):
                    self.statusBar().showMessage('快照已导出，系统查看器未能打开。',10000)
        except OSError as e:
            from weiview.app.save_paths import save_error
            self.error(save_error(path,e) if path else str(e))
        except Exception as e:self.error(str(e))
        finally:
            if dialog:dialog.deleteLater()
            if not self._window_closed:
                self.view.request_render()
                if playing and current():self.play_timer.start(interval);self.play.setIcon(icon('pause'))

    def animation_dialog(self):
        if self.dataset is None or self.busy:return
        if self.scalar_workspace and not self.scalar_workspace.ready_for_capture():return
        if self.animation_editor:self.animation_editor.raise_();return
        from weiview.animation.animation import AnimationDialog
        dialog=AnimationDialog(self);self.animation_editor=dialog
        def finished(_):
            if self.animation_editor is dialog:self.animation_editor=None
            dialog.deleteLater()
        dialog.finished.connect(finished);dialog.show()

    def export_animation(self,path,count=60,**settings):
        if self.busy or self.dataset is None:return
        if self.scalar_workspace and not self.scalar_workspace.ready_for_capture():return
        from weiview.animation.animation import AnimationExport
        try:runner=AnimationExport(self,path,count,**settings)
        except ValueError as e:self.error(str(e));return
        self.animation_export=runner;runner.start();return runner

    def batch(self):
        if self.busy:return
        kind=self.kind_combo.currentData()
        if kind not in ('surface','spots','cells','filaments','tracks'):
            self.error('请先选择表面、斑点、细胞、丝状结构或轨迹分析，并设置参数。');return
        if kind=='tracks' and self.track_motion.currentData()=='overlap' and self.track_label_source.currentData()=='scene':
            self.error('批量追踪请选择重新检测细胞；场景标签只属于当前工程。');return
        try:preset=self.capture_parameter_preset()
        except ValueError as e:self.error('请先打开代表性数据并设置批量参数：'+str(e));return
        folder=QtWidgets.QFileDialog.getExistingDirectory(self,'选择批量输入文件夹',str(ROOT/'samples'))
        if not folder:return
        output=QtWidgets.QFileDialog.getExistingDirectory(self,'选择批量输出文件夹',str(ROOT/'results'))
        if not output:return
        params=self.current_params();channel=max(0,self.channel_combo.currentIndex())
        files=sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in ('.tif','.tiff','.npy','.npz','.ims'))
        if not files:self.error('文件夹中没有可识别的体数据。');return
        def work():
            summary=[]
            for p in files:
                try:
                    ds=load_dataset(p)
                    from weiview.analysis.presets import resolve_channels
                    source_channel,_=resolve_channels(preset,ds)
                    rows=[]
                    if kind=='tracks':
                        from weiview.tracking.tracking_workflow import build_tracks, dataset_context
                        from weiview.tracking.tracking_io import save_tracks
                        result=build_tracks(ds,source_channel,params,self._analysis_call)
                        save_tracks(Path(output)/(p.stem+'_tracks.npz'),result,dataset_context(ds,source_channel))
                        rows=[dict(row,source=p.name) for row in result['rows']]
                    else:
                        for t in range(ds.n_frames):
                            result=self._analysis_call(kind,ds.volume(t,source_channel),params,ds.spacing)
                            rows.extend(dict(row,frame=t,channel=source_channel,unit=ds.unit,source=p.name) for row in result['rows'])
                    self.write_csv(Path(output)/(p.stem+'_'+kind+'.csv'),rows)
                    summary.append(dict(file=p.name,status='ok',objects=len(rows)))
                except Exception as e:summary.append(dict(file=p.name,status=str(e),objects=0))
            self.write_csv(Path(output)/'batch_summary.csv',summary)
            (Path(output)/'batch_parameters.json').write_text(json.dumps(dict(kind=kind,channel=channel,params=params,preset=preset),ensure_ascii=False,indent=2),encoding='utf-8')
            return summary
        self.run_job('批量分析',work,lambda rows:self.set_statistics(rows,'批量结果'))

    def toggle_agent(self):
        dock=self.agent_dock
        if dock is not None and dock.isVisible() and not dock.isMinimized():
            dock.hide()
        else:
            self.open_agent()

    def _agent_visibility_changed(self,visible):
        self.agent_button.setChecked(visible)
        self.agent_action.setChecked(visible)

    def open_agent(self):
        # Explicit "open" callers (e.g. the guide) stay idempotent; only the
        # toolbar/menu/shortcut toggle. Keep one panel, connection and draft.
        if self.agent_dock is None:
            from weiview.agent.agent_panel import AgentPanel
            from weiview.agent.agent_dock import AgentDock
            self.agent_dock=AgentDock(self,AgentPanel(self))
            self.agent_dock.visibilityChanged.connect(self._agent_visibility_changed)
            self.addDockWidget(QtCore.Qt.RightDockWidgetArea,self.agent_dock)
            self.resizeDocks([self.agent_dock],[390],QtCore.Qt.Horizontal)
            if self.width()<1150:self.agent_dock.setFloating(True)
        self.agent_dock.show_panel()

    def show_help(self):
        from weiview.app.guide import GuideDialog
        guide = self.findChild(GuideDialog)
        if guide is None:
            guide = GuideDialog(self)
        guide.show()

    def dragEnterEvent(self,event):
        if event.mimeData().hasUrls():event.acceptProposedAction()

    def dropEvent(self,event):
        urls=event.mimeData().urls()
        from weiview.data_io.multiple_open import open_paths
        paths=[url.toLocalFile() for url in urls if url.isLocalFile()]
        if paths:open_paths(self,paths);event.acceptProposedAction()

    def closeEvent(self,event):
        if self.lifetime_dialog and self.lifetime_dialog.running:
            self.statusBar().showMessage('寿命视图任务正在完成，请稍后关闭。');event.ignore();return
        if self.animation_editor and self.animation_editor.preview_session:self.animation_editor.stop_preview()
        if self.busy:
            self.statusBar().showMessage('任务正在运行，结束后可关闭窗口。');event.ignore();return
        if self.converter_dialog and self.converter_dialog.running:
            self.statusBar().showMessage('文件转换队列仍在运行，请停止队列或等待转换结束。',8000);event.ignore();return
        self.stop_external_tools()
        self._window_closed=True
        self.time_slider.cancel_pending(self.current_frame)
        if self.volume_transfer_dialog:self.volume_transfer_dialog.reject()
        if self.agent_dock and not self.agent_dock.widget().shutdown():
            self._window_closed=False;event.ignore();self.statusBar().showMessage('正在停止 Agent，请稍候再关闭。');return
        self.cancel_creation_preview()
        if self.light_manipulator:self.light_manipulator.close();self.light_manipulator=None
        if self.external_dialog:self.external_dialog.close();self.external_dialog=None
        self.resource_monitor.stop()
        if self.object_dialog:self.object_dialog.reject()
        if self.spot_edit_dialog:self.spot_edit_dialog.reject()
        if self.label_dialog:self.label_dialog.reject();self.label_dialog=None
        if self.measurement_dialog:self.measurement_dialog.close();self.measurement_dialog=None
        if self.navigation_dialog:self.navigation_dialog.close()
        if self.lifetime_dialog:self.lifetime_dialog.close()
        if self.flatfield_dialog:self.flatfield_dialog.reject();self.flatfield_dialog=None
        if self.image_process_dialog:self.image_process_dialog.reject();self.image_process_dialog=None
        if self.resample_preview:self.resample_preview.reject();self.resample_preview=None
        if self.measured_psf_dialog:self.measured_psf_dialog.reject();self.measured_psf_dialog=None
        if self.surface_cut_dialog:self.surface_cut_dialog.reject();self.surface_cut_dialog=None
        if self.classification_dialog:self.classification_dialog.reject();self.classification_dialog=None
        if self.mask_channel_dialog:self.mask_channel_dialog.discard();self.mask_channel_dialog=None
        if self.vantage_dialog:self.vantage_dialog.discard();self.vantage_dialog=None
        if self.relation_dialog:self.relation_dialog.discard();self.relation_dialog=None
        if self.spot_coloc_dialog:self.spot_coloc_dialog.discard();self.spot_coloc_dialog=None
        if self.contact_dialog:self.contact_dialog.discard();self.contact_dialog=None
        if self.filament_dialog:self.filament_dialog.discard();self.filament_dialog=None
        if self.track_dialog:self.track_dialog.discard();self.track_dialog=None
        if self.coloc_dialog:self.coloc_dialog.discard();self.coloc_dialog=None
        if self.cell_dialog:self.cell_dialog.reject();self.cell_dialog=None
        if self.threshold_dialog:self.threshold_dialog.reject();self.threshold_dialog=None
        if self.spot_dialog:self.spot_dialog.reject();self.spot_dialog=None
        if self.spot_recenter_dialog:self.spot_recenter_dialog.close();self.spot_recenter_dialog=None
        if self.animation_editor:self.animation_editor.close()
        if self.pixel_dialog:self.pixel_dialog.close()
        if self.pipeline_dialog:self.pipeline_dialog.close();self.pipeline_dialog=None
        if self.stitch_dialog:self.stitch_dialog.close();self.stitch_dialog=None
        if self.converter_dialog:self.converter_dialog.close();self.converter_dialog=None
        for dialog in list(self.batch_history_dialogs):dialog.close()
        self.arena_session.save_preview();self.save_arena_config();self.arena_browser.shutdown()
        self.settings.setValue('geometry',self.saveGeometry())
        self.settings.setValue('inertial_rotation',self.inertia_action.isChecked())
        self.play_timer.stop();self.view.close_renderer()
        event.accept()
