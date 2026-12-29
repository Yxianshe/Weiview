"""Ordered pipeline drafts and background batch execution; host stays unchanged."""
from collections import Counter, deque
import copy
import json
from pathlib import Path
from threading import Event
from uuid import uuid4
from PyQt5 import QtCore, QtGui, QtWidgets
from weiview.app.widgets import heading, note, ParameterNumber, NoWheelEdits
from weiview.analysis.presets import build_preset, validate_preset
from weiview.batch.pipeline_core import validate_pipeline
from weiview.data_io.data import same_name_source_parents
from weiview.spots.spot_preview import spot_fit_choices, Z_MODEL_TIP, Z_DIAMETER_TIP

KINDS = dict(process='预处理', surface='表面', spots='斑点', cells='基础细胞',
             filaments='基础骨架', tracks='轨迹', coloc='共定位')
LABELS = dict(threshold='阈值',threshold_b='B 阈值',sigma='平滑 σ（体素）',min_voxels='最小体素数',
              background_sigma='背景 σ（体素）',split_distance='分裂距离',diameter='斑点直径',
              seed_distance='种子间距',iterations='迭代次数',method='处理方法',track_distance='追踪距离',
              track_gap='允许缺帧',track_min_length='最少观察点',track_motion='运动模型',
              track_min_duration='最短持续帧',track_overlap_min='最小重叠',track_divisions='候选分裂',track_intensity_weight='专家强度权重（0–1）',
              track_label_source='标签来源',spot_ellipsoid='Z 椭球模型',spot_diameter_z='Z 直径（0 使用 XY）',
              spot_background_sigma='斑点背景 σ',spot_fit_method='球径估计',spot_region_threshold='区域阈值',
              spot_quality_min='质量下限',spot_quality_max='质量上限',allow_loops='允许骨架成环')
ENUMS = dict(method=[('gaussian','高斯平滑'),('median','中值滤波'),('background','背景扣除'),
                    ('normalize','归一化'),('deconvolution','高斯 PSF 反卷积')],
             track_motion=[('brownian','布朗'),('constant_velocity','恒速'),('expert','专家 · 恒速 + 原始强度'),('lineage','候选谱系'),('overlap','标签重叠'),('connected_components','连通分量 · 实体重叠')],
             track_label_source=[('detect','逐帧检测'),('scene','场景来源草稿（标签重叠批处理不可用）')],spot_fit_method=[('nominal','指定直径'),('volume','体积'),('border','边界')])
INTS={'min_voxels','iterations','track_gap','track_min_length','track_min_duration'}
FIELDS = dict(process={'method','sigma','iterations'}, surface={'threshold','sigma','min_voxels','background_sigma','split_distance'},
              spots={'threshold','diameter','spot_ellipsoid','spot_diameter_z','spot_background_sigma','spot_fit_method','spot_region_threshold','spot_quality_min','spot_quality_max'},
              cells={'threshold','seed_distance','min_voxels'},filaments={'threshold','min_voxels','allow_loops'},
              tracks={'threshold','diameter','seed_distance','min_voxels','spot_ellipsoid','spot_diameter_z','spot_background_sigma','spot_quality_min','spot_quality_max',
                      'track_distance','track_gap','track_min_length','track_motion','track_min_duration','track_overlap_min','track_divisions','track_label_source','spot_fit_method','spot_region_threshold','track_intensity_weight'},
              coloc={'threshold','threshold_b'})


def _read_list(settings, key):
    try:
        value=json.loads(settings.value(key,'[]'))
        return value if isinstance(value,list) else []
    except (ValueError,TypeError): return []


class PipelineDialog(QtWidgets.QDialog):
    def __init__(self, host):
        super().__init__(host);self.host=host;self.running=False;self.last_manifest=None
        self._loading=False;self._editing=None;self._fields={};self._cancel=None;self._inputs=[]
        self._pipeline_version=1
        self._wheel_guard=NoWheelEdits(self)
        self.setWindowTitle('维观 · 组合批处理');self.resize(1000,730);self.setMinimumSize(700,500)
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(14,12,14,12);layout.setSpacing(10)
        layout.addWidget(heading('组合批处理'))
        layout.addWidget(note('预处理 → 检测 → 统计。全部时间帧按顺序执行，参数按通道名称和单位核对。'))
        self.tabs=QtWidgets.QTabWidget();layout.addWidget(self.tabs,1)
        self._build_editor();self._build_run();self._build_history()
        layout.addWidget(self.log)
        self.log.hide()
        self.tabs.currentChanged.connect(self._update_log_visibility)
        self.log.textChanged.connect(self._update_log_visibility)
        self.status=note('先加入当前分析参数或载入参数文件。基础细胞与骨架不包含交互编辑和人工种子。')
        layout.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();self.run_button=QtWidgets.QPushButton('运行流程');self.run_button.setProperty('primary',True)
        self.run_button.clicked.connect(self.start_run);footer.addWidget(self.run_button)
        self.cancel_button=QtWidgets.QPushButton('取消运行');self.cancel_button.setEnabled(False);self.cancel_button.clicked.connect(self.cancel_run)
        footer.addWidget(self.cancel_button);footer.addStretch()
        close=QtWidgets.QPushButton('关闭');close.clicked.connect(self.close);footer.addWidget(close);layout.addLayout(footer)
        self._configure_controls()
        self.events=deque(maxlen=128);self.event_timer=QtCore.QTimer(self);self.event_timer.setInterval(80);self.event_timer.timeout.connect(self.drain_progress)
        self.reload_favorites();self.reload_history()
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def _button(self, layout, text, fn):
        button=QtWidgets.QPushButton(text);button.setAutoDefault(False);button.setDefault(False)
        button.clicked.connect(fn);layout.addWidget(button);return button

    def _configure_controls(self):
        for control in self.findChildren(QtWidgets.QWidget):
            if isinstance(control,(QtWidgets.QAbstractSpinBox,QtWidgets.QComboBox,QtWidgets.QSlider,QtWidgets.QLineEdit)):
                control.installEventFilter(self._wheel_guard)
            if isinstance(control,QtWidgets.QPushButton):
                control.setAutoDefault(False);control.setDefault(False)

    def showEvent(self,event):
        super().showEvent(event);self._configure_controls()

    def keyPressEvent(self,event):
        if event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):event.accept();return
        super().keyPressEvent(event)

    def _scroll_page(self,body,title):
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True)
        scroll.setWidget(body);scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.tabs.addTab(scroll,title);return scroll

    def _build_editor(self):
        body=QtWidgets.QWidget();root=QtWidgets.QVBoxLayout(body);root.setContentsMargins(10,10,10,10)
        row=QtWidgets.QHBoxLayout();row.addWidget(QtWidgets.QLabel('流程名称'))
        self.name_edit=QtWidgets.QLineEdit('新建流程');row.addWidget(self.name_edit,1)
        self._button(row,'载入流程…',self.import_pipeline);self._button(row,'导出流程…',self.export_pipeline);root.addLayout(row)
        row=QtWidgets.QHBoxLayout();self.favorites=QtWidgets.QComboBox();self.favorites.setMinimumContentsLength(12)
        self.favorites.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon);row.addWidget(self.favorites,1)
        self._button(row,'载入收藏',self.load_favorite);self._button(row,'收藏此流程',self.save_favorite)
        self._button(row,'移除收藏',self.remove_favorite);root.addLayout(row)
        row=QtWidgets.QHBoxLayout();self._button(row,'加入当前分析参数',self.add_current);self._button(row,'加入预处理',self.add_process)
        self._button(row,'载入参数文件…',self.add_preset_file);row.addStretch();root.addLayout(row)
        row=QtWidgets.QHBoxLayout()
        self.add_xyz_button=self._button(row,'加入 XYZ 图像处理',self.add_image_process)
        self.reuse_image_process_button=self._button(row,'复用最近图像处理',lambda:self.add_image_process(use_current=True))
        row.addStretch();root.addLayout(row)
        row=QtWidgets.QHBoxLayout()
        self.add_flatfield_button=self._button(row,'加入平场校正…',self.add_flatfield)
        self.reuse_flatfield_button=self._button(row,'复用最近平场校正',lambda:self.add_flatfield(use_current=True))
        row.addStretch();root.addLayout(row)
        row=QtWidgets.QHBoxLayout()
        self.add_psf_button=self._button(row,'加入实测 PSF…',self.add_measured_psf)
        self.reuse_psf_button=self._button(row,'复用最近实测 PSF',lambda:self.add_measured_psf(use_current=True))
        row.addStretch();root.addLayout(row)
        row=QtWidgets.QHBoxLayout()
        self.add_cell_button=self._button(row,'加入细胞组合配方…',self.add_cell_recipe)
        self.reuse_cell_button=self._button(row,'复用所选细胞组合',lambda:self.add_cell_recipe(use_current=True))
        row.addStretch();root.addLayout(row)
        split=QtWidgets.QSplitter();self.steps=QtWidgets.QListWidget();self.steps.setMinimumWidth(170)
        self.steps.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        self.steps.currentItemChanged.connect(self.edit_step);self.steps.itemChanged.connect(self.item_changed)
        split.addWidget(self.steps)
        self.editor=QtWidgets.QWidget();self.editor_layout=QtWidgets.QFormLayout(self.editor)
        self.editor_layout.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows);self.editor_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(self.editor);split.addWidget(scroll)
        split.setSizes([240,650]);root.addWidget(split,1)
        row=QtWidgets.QHBoxLayout();self._button(row,'上移',lambda:self.move_step(-1));self._button(row,'下移',lambda:self.move_step(1))
        self._button(row,'移除步骤',self.remove_step);row.addStretch();row.addWidget(note('勾选执行 · 拖动排序'));root.addLayout(row)
        # The growing command rows must not impose their minimum height on
        # every tab or on the dialog's fixed Run/Cancel/Close footer.
        self.editor_scroll=self._scroll_page(body,'流程与参数');self.editor_page=self.editor_scroll

    def _build_run(self):
        body=QtWidgets.QWidget();root=QtWidgets.QVBoxLayout(body);root.setContentsMargins(10,10,10,10)
        row=QtWidgets.QHBoxLayout();self._button(row,'加入图像库选中项',self.use_selection)
        self._button(row,'加入图像库全部项',self.use_all);self._button(row,'从文件夹加入…',self.choose_input)
        self.recursive=QtWidgets.QCheckBox('包含子文件夹');row.addWidget(self.recursive);row.addStretch();root.addLayout(row)
        self.inputs=QtWidgets.QListWidget();self.inputs.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.inputs.setAccessibleName('批处理输入文件')
        self.inputs.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Ignored)
        self.inputs.setMinimumHeight(96)
        input_actions=QtWidgets.QHBoxLayout();root.addLayout(input_actions)
        self.remove_input_button=self._button(input_actions,'移除选中',self.remove_selected_inputs)
        self.clear_input_button=self._button(input_actions,'清空列表',self.clear_inputs)
        self.remove_input_button.setToolTip('从输入列表移除选中文件。列表获得焦点时可按 Delete。')
        self.clear_input_button.setToolTip('清空本次批处理输入列表。')
        input_actions.addStretch()
        self.input_count=note('尚未选择输入');input_actions.addWidget(self.input_count)
        root.addWidget(self.inputs,1)
        self.inputs.itemSelectionChanged.connect(self._refresh_input_actions)
        self._remove_input_shortcut=QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Delete),self.inputs)
        self._remove_input_shortcut.setContext(QtCore.Qt.WidgetShortcut)
        self._remove_input_shortcut.activated.connect(self.remove_selected_inputs)
        self._refresh_input_actions()
        row=QtWidgets.QHBoxLayout();self.output_edit=QtWidgets.QLineEdit();self.output_edit.setPlaceholderText('选择独立输出文件夹')
        row.addWidget(QtWidgets.QLabel('输出'));row.addWidget(self.output_edit,1);self._button(row,'浏览…',self.choose_output);root.addLayout(row)
        row=QtWidgets.QHBoxLayout();self.save_project=QtWidgets.QCheckBox('保存可重新打开的项目（含派生像素）');self.save_project.setChecked(True)
        self.stop_on_error=QtWidgets.QCheckBox('文件失败后停止');row.addWidget(self.save_project);row.addWidget(self.stop_on_error);row.addStretch();root.addLayout(row)
        root.addWidget(note('每次运行创建独立目录。仅统计模式保存表格和对象数组。取消后，已完成的结果仍可从历史查看。'))
        self.log=QtWidgets.QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(300)
        self.log.setAccessibleName('批处理运行日志');self.log.setFixedHeight(96)
        self.run_draft = body
        self.run_scope = QtWidgets.QStackedWidget()
        self.run_scope.addWidget(body)
        self.retry_scope = QtWidgets.QWidget()
        details = QtWidgets.QVBoxLayout(self.retry_scope)
        details.setContentsMargins(10, 10, 10, 10)
        self.retry_title = note('')
        self.retry_title.setTextFormat(QtCore.Qt.PlainText)
        details.addWidget(self.retry_title)
        self.retry_output = QtWidgets.QLineEdit()
        self.retry_output.setReadOnly(True)
        self.retry_output.setAccessibleName('重试输出位置')
        details.addWidget(self.retry_output)
        self.retry_inputs = QtWidgets.QListWidget()
        self.retry_inputs.setAccessibleName('本次重试输入')
        details.addWidget(self.retry_inputs, 1)
        self.run_scope.addWidget(self.retry_scope)
        self.run_page = self._scroll_page(self.run_scope, '输入与运行')

    def _update_log_visibility(self,*_):
        has_log=self.running or not self.log.document().isEmpty()
        self.log.setVisible(self.tabs.currentWidget() is self.run_page and has_log)

    def _build_history(self):
        body=QtWidgets.QWidget();root=QtWidgets.QVBoxLayout(body);self.history_list=QtWidgets.QListWidget();root.addWidget(self.history_list,1)
        self.history_list.itemDoubleClicked.connect(lambda _:self.open_selected_history())
        row=QtWidgets.QHBoxLayout();self._button(row,'查看选中结果',self.open_selected_history)
        self._button(row,'打开历史文件…',self.browse_history);self._button(row,'刷新',self.reload_history);row.addStretch();root.addLayout(row)
        root.addWidget(note('这里保留最近 50 次运行。更早的结果或已移动的运行目录，可直接打开其中的 batch_manifest.json。'))
        self.tabs.addTab(body,'结果历史');self.history_page=body

    def _show_error(self, error): self.host.error(str(error))

    def add_preset(self,preset):
        if self.running:return
        title=KINDS.get(preset.get('kind'),'步骤') if isinstance(preset,dict) else '步骤'
        spec=dict(id=uuid4().hex,name=title,enabled=True,roi_enabled=False,preset=preset)
        self._append_step(spec)

    def _append_step(self,spec):
        # The core decides portability before a draft enters the list.
        version=max(self._pipeline_version,5 if 'cell_recipe' in spec else 4 if 'measured_psf_parameters' in spec else 3 if 'flatfield_parameters' in spec else 2 if 'process_parameters' in spec else 1)
        spec=validate_pipeline(dict(version=version,kind='weiview_pipeline',name='验证',steps=[spec],save_project=True))['steps'][0]
        self._pipeline_version=version
        item=QtWidgets.QListWidgetItem(spec['name']);item.setData(QtCore.Qt.UserRole,spec)
        item.setFlags(item.flags()|QtCore.Qt.ItemIsUserCheckable|QtCore.Qt.ItemIsDragEnabled)
        item.setCheckState(QtCore.Qt.Checked);self.steps.addItem(item);self.steps.setCurrentItem(item)

    def add_current(self):
        try:self.add_preset(self.host.capture_parameter_preset())
        except (ValueError,TypeError) as error:self._show_error(error)

    def add_process(self):
        params=dict(method='gaussian',sigma=1,iterations=10)
        if self.host.dataset is not None:
            preset=build_preset('process',params,self.host.dataset,max(0,self.host.channel_combo.currentIndex()))
        else:
            preset=dict(version=1,kind='process',params=params,unit='px',channel=dict(index=0,name=None),channel_b=None,roi=None)
        self.add_preset(preset)

    def add_image_process(self,use_current=False):
        if self.running:return
        from weiview.preprocessing.image_process_core import normalize_parameters
        try:
            previous=self.host.image_process_parameters if use_current else {}
            if previous is None:raise ValueError('尚无最近图像处理配置，请先在图像处理窗口完成一次计算。')
            parameters=normalize_parameters(previous)
            # Batch scope is explicitly all T; a recorded ROI remains opt-in.
            parameters.update(frames='all',use_roi=False)
            params=dict(method=parameters['method'],sigma=1,iterations=parameters['iterations'])
            if self.host.dataset is not None:
                bounds=self.host.roi_bounds()
                if parameters['channels']=='all':
                    preset=validate_preset(dict(version=1,kind='process',params=params,unit=self.host.dataset.unit,
                        channel=dict(index=0,name=None),channel_b=None,roi=dict(bounds=bounds,apply=False)))
                else:
                    preset=build_preset('process',params,self.host.dataset,max(0,self.host.channel_combo.currentIndex()),roi=bounds)
            else:
                preset=dict(version=1,kind='process',params=params,unit='px',channel=dict(index=0,name=None),channel_b=None,roi=None)
            self._append_step(dict(id=uuid4().hex,name='图像处理 · XYZ',enabled=True,roi_enabled=False,preset=preset,process_parameters=parameters))
            self.status.setText('图像处理步骤使用全部时间帧；ROI 默认关闭，请按每份输入明确确认范围。')
        except (ValueError,TypeError) as error:self._show_error(error)

    def add_flatfield(self,use_current=False):
        if self.running or self.host.busy:return
        from weiview.preprocessing.flatfield_workflow import normalize_parameters
        try:
            if use_current:
                previous=copy.deepcopy(self.host.flatfield_parameters)
                if previous is None:raise ValueError('尚无最近平场校正配置，请先完成一次平场校正计算。')
            else:
                path,_=QtWidgets.QFileDialog.getOpenFileName(self,'选择亮场参考图','',
                    '参考图像 (*.tif *.tiff *.npy *.npz *.ims)')
                if not path:return
                previous=dict(flat_path=str(Path(path).resolve()))
            parameters=normalize_parameters(previous)
            parameters.update(frames='all',use_roi=False)
            params=dict(method='gaussian',sigma=1,iterations=10)
            if self.host.dataset is None:
                preset=dict(version=1,kind='process',params=params,unit='px',
                            channel=dict(index=0,name=None),channel_b=None,roi=None)
            else:
                bounds=self.host.roi_bounds()
                if parameters['channels']=='all':
                    preset=validate_preset(dict(version=1,kind='process',params=params,unit=self.host.dataset.unit,
                        channel=dict(index=0,name=None),channel_b=None,roi=dict(bounds=bounds,apply=False)))
                else:
                    preset=build_preset('process',params,self.host.dataset,max(0,self.host.channel_combo.currentIndex()),roi=bounds)
            self._append_step(dict(id=uuid4().hex,name='平场校正',enabled=True,roi_enabled=False,
                                   preset=preset,flatfield_parameters=parameters))
            self.status.setText('平场校正使用全部时间帧；ROI 默认关闭，归一化使用完整参考场。')
        except (ValueError,TypeError,OSError) as error:self._show_error(error)

    def add_measured_psf(self,use_current=False):
        if self.running or self.host.busy:return
        from weiview.preprocessing.measured_psf_workflow import normalize_parameters
        try:
            if use_current:
                previous=copy.deepcopy(self.host.measured_psf_parameters)
                if previous is None:raise ValueError('尚无最近实测PSF配置，请先完成一次单图计算。')
            else:
                path,_=QtWidgets.QFileDialog.getOpenFileName(self,'选择PSF文件','','PSF体数据 (*.tif *.tiff *.npy *.npz)')
                if not path:return
                previous=dict(psf_path=str(Path(path).resolve()))
            parameters=normalize_parameters(previous);parameters.update(frames='all',use_roi=False)
            params=dict(method='gaussian',sigma=1,iterations=10)
            if self.host.dataset is None:
                preset=dict(version=1,kind='process',params=params,unit='px',channel=dict(index=0,name=None),channel_b=None,roi=None)
            else:
                bounds=self.host.roi_bounds()
                if parameters['channels']=='all':
                    preset=validate_preset(dict(version=1,kind='process',params=params,unit=self.host.dataset.unit,channel=dict(index=0,name=None),channel_b=None,roi=dict(bounds=bounds,apply=False)))
                else:preset=build_preset('process',params,self.host.dataset,max(0,self.host.channel_combo.currentIndex()),roi=bounds)
            self._append_step(dict(id=uuid4().hex,name='实测 PSF 反卷积',enabled=True,roi_enabled=False,preset=preset,measured_psf_parameters=parameters))
            self.status.setText('实测PSF批步骤使用全部时间帧；ROI默认关闭。PSF通道/原点/采样在步骤中编辑，不改动主图。')
        except (ValueError,TypeError,OSError) as error:self._show_error(error)

    def add_cell_recipe(self,use_current=False):
        if self.running or self.host.busy:return
        try:
            if use_current:
                root=self.host.cell_root(self.host.selected_object())
                if root is None:raise ValueError('请先选择一个已有细胞组合或其组件。')
                recipe=copy.deepcopy(root['cell_recipe'])
            else:
                from weiview.cells.cell_recipe import load_cell_recipe
                path,_=QtWidgets.QFileDialog.getOpenFileName(self,'选择细胞组合配方','','细胞配方 JSON (*.json)')
                if not path:return
                recipe=load_cell_recipe(path)
            self._append_step(dict(id=uuid4().hex,name='细胞组合',enabled=True,roi_enabled=False,cell_recipe=recipe))
            self.status.setText('细胞组合按全部时间帧执行；ROI默认关闭，导入组件只引用此前批步骤的同帧对象。')
        except (ValueError,TypeError,OSError,KeyError) as error:self._show_error(error)

    def _browse_flatfield(self,editor):
        if self.running or self.host.busy:return
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,editor.accessibleName(),editor.text(),
            '参考图像 (*.tif *.tiff *.npy *.npz *.ims)')
        if path:
            try:editor.setText(str(Path(path).resolve()))
            except (ValueError,OSError) as error:self._show_error(error)

    def add_preset_file(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'载入分析参数','','参数 JSON (*.json)')
        if path:
            try:self.add_preset(json.loads(Path(path).read_text(encoding='utf-8-sig')))
            except (ValueError,OSError) as error:self._show_error(error)

    def item_changed(self,item):
        if self._loading:return
        spec=item.data(QtCore.Qt.UserRole)
        if self.running:
            self._loading=True;item.setCheckState(QtCore.Qt.Checked if spec['enabled'] else QtCore.Qt.Unchecked);self._loading=False;return
        spec['enabled']=item.checkState()==QtCore.Qt.Checked
        self._loading=True;item.setData(QtCore.Qt.UserRole,spec);self._loading=False

    def edit_step(self,item,previous=None):
        self._loading=True;self._editing=item;self._fields={}
        while self.editor_layout.rowCount():self.editor_layout.removeRow(0)
        if item is None:self._loading=False;return
        spec=item.data(QtCore.Qt.UserRole)
        title=QtWidgets.QLineEdit(spec['name']);title.textChanged.connect(self.update_step);self._fields['name']=title
        self.editor_layout.addRow('步骤名称',title)
        if 'cell_recipe' in spec:
            from weiview.cells.cell_recipe_editor import CellRecipeEditor
            self.roi_check=QtWidgets.QCheckBox('明确应用配方的XYZ范围');self.roi_check.setChecked(spec['roi_enabled'])
            self.roi_check.setEnabled(spec['cell_recipe'].get('roi') is not None);self.roi_check.toggled.connect(self.update_step);self.editor_layout.addRow('ROI',self.roi_check)
            editor=CellRecipeEditor(spec['cell_recipe']);self._fields['cell_editor']=editor;self.editor_layout.addRow(editor)
            editor.changed.connect(self.update_step);editor.changed.connect(self._configure_controls)
            self._loading=False;self._configure_controls();return
        preset=spec['preset']
        unit=QtWidgets.QLineEdit(preset['unit']);unit.textChanged.connect(self.update_step);self._fields['unit']=unit;self.editor_layout.addRow('物理单位',unit)
        for key,label in [('channel','输入通道'),('channel_b','B 通道')]:
            if preset.get(key) is None:continue
            w=QtWidgets.QWidget();row=QtWidgets.QHBoxLayout(w);row.setContentsMargins(0,0,0,0)
            name=QtWidgets.QLineEdit(preset[key]['name'] or '');name.setPlaceholderText('名称为空时按序号');name.textChanged.connect(self.update_step)
            index=QtWidgets.QSpinBox();index.setRange(1,65536);index.setValue(preset[key]['index']+1);index.valueChanged.connect(self.update_step)
            index.setPrefix('序号 ');row.addWidget(name,1);row.addWidget(index);self._fields[key]=(name,index);self.editor_layout.addRow(label,w)
        self.roi_check=QtWidgets.QCheckBox('明确应用保存的 XYZ 范围');self.roi_check.setChecked(spec['roi_enabled'])
        self.roi_check.setEnabled(preset.get('roi') is not None);self.roi_check.toggled.connect(self.update_step);self.editor_layout.addRow('ROI',self.roi_check)
        if preset.get('roi'):self.editor_layout.addRow(note('范围：'+str(preset['roi']['bounds'])))
        params=dict(preset['params'])
        if 'measured_psf_parameters' in spec:
            self._psf_fields(spec['measured_psf_parameters'])
            self._loading=False;self._update_conditions();self._configure_controls();return
        if 'flatfield_parameters' in spec:
            self._flatfield_fields(spec['flatfield_parameters'])
            self._loading=False;self._update_conditions();self._configure_controls();return
        if 'process_parameters' in spec:
            self._image_process_fields(spec['process_parameters'])
            self._loading=False;self._update_conditions();self._configure_controls();return
        if preset['kind']=='tracks':
            cells=validate_preset(dict(preset,kind='cells',params=dict(threshold=0)))['params']
            for key in ('seed_distance','min_voxels'):params.setdefault(key,cells[key])
            params.setdefault('spot_fit_method','nominal');params.setdefault('spot_region_threshold',500)
            params.setdefault('track_distance',10);params.setdefault('track_intensity_weight',.5)
        for key,value in params.items():
            if key not in FIELDS[preset['kind']]:continue
            if key in ENUMS:
                field=QtWidgets.QComboBox()
                for data,label in ENUMS[key]:field.addItem(label,data)
                field.setCurrentIndex(field.findData(value));field.currentIndexChanged.connect(self.update_step)
            elif isinstance(value,bool):
                field=QtWidgets.QCheckBox();field.setChecked(value);field.toggled.connect(self.update_step)
            elif key=='threshold' and preset['kind'] in ('spots','tracks'):
                field=QtWidgets.QWidget();row=QtWidgets.QHBoxLayout(field);row.setContentsMargins(0,0,0,0)
                auto=QtWidgets.QCheckBox('自动');auto.setChecked(value is None)
                number=ParameterNumber(0 if value is None else value);number.setEnabled(value is not None)
                row.addWidget(auto);row.addWidget(number,1);field.auto=auto;field.number=number
                auto.toggled.connect(lambda on,n=number:n.setEnabled(not on));auto.toggled.connect(self.update_step);number.textChanged.connect(self.update_step)
            else:
                field=ParameterNumber(value,integer=key in INTS);field.textChanged.connect(self.update_step)
            label=LABELS.get(key,key)
            if preset['kind']=='surface' and key in ('sigma','background_sigma'):
                label=('平滑 σ' if key=='sigma' else '背景 σ')+f"（{preset['unit']}）"
            self._fields['param:'+key]=field;self.editor_layout.addRow(label,field)
        self._loading=False
        self._update_conditions();self._configure_controls()

    def _image_process_fields(self,parameters):
        choices=dict(method=ENUMS['method'],sigma_units=[('voxel','体素'),('physical','物理单位')],
                     channels=[('current','指定通道'),('all','全部通道')])
        for key,title in [('method','处理方法'),('sigma_units','参数单位'),('channels','处理通道')]:
            field=QtWidgets.QComboBox()
            for value,label in choices[key]:field.addItem(label,value)
            field.setCurrentIndex(field.findData(parameters[key]));field.currentIndexChanged.connect(self.update_step)
            self._fields['process:'+key]=field;self.editor_layout.addRow(title,field)
        for axis,value in zip('xyz',parameters['sigma_xyz']):
            field=ParameterNumber(value);field.textChanged.connect(self.update_step)
            self._fields['process:sigma_'+axis]=field;self.editor_layout.addRow(axis.upper(),field)
        field=ParameterNumber(parameters['iterations'],integer=True);field.textChanged.connect(self.update_step)
        self._fields['process:iterations']=field;self.editor_layout.addRow('迭代次数',field)
        self.editor_layout.addRow('时间范围',note('全部时间帧 · 每份输入分别执行'))
        self._fields['unit'].setToolTip('与每份输入的单位核对，仅 um／µm／μm 等拼写别名视为相同，不自动换算数值。')

    def _psf_fields(self,parameters):
        container=QtWidgets.QWidget();row=QtWidgets.QHBoxLayout(container);row.setContentsMargins(0,0,0,0)
        path=QtWidgets.QLineEdit(parameters['psf_path']);path.setMinimumWidth(0);path.setToolTip(path.text())
        path.textChanged.connect(path.setToolTip);path.textChanged.connect(self.update_step);row.addWidget(path,1)
        self._button(row,'浏览…',lambda checked=False:self._browse_flatfield(path));self._fields['psf:psf_path']=path;self.editor_layout.addRow('PSF文件',container)
        for key,title in [('psf_channel','PSF通道C（从1开始）'),('psf_frame','PSF时间T（从1开始）'),('iterations','每体积迭代次数')]:
            value=parameters[key]
            if key!='iterations' and isinstance(value,int) and not isinstance(value,bool):value+=1
            field=ParameterNumber(value,integer=True);field.setMinimumWidth(0);field.setAccessibleName(title)
            field.textChanged.connect(self.update_step);self._fields['psf:'+key]=field;self.editor_layout.addRow(title,field)
        field=QtWidgets.QCheckBox('使用PSF数组中心（各轴尺寸//2）');field.setChecked(parameters['origin_xyz'] is None)
        field.toggled.connect(self.update_step);self._fields['psf:origin_auto']=field;self.editor_layout.addRow('原点',field)
        for axis,value in zip('xyz',parameters['origin_xyz'] or [0,0,0]):
            field=ParameterNumber(value,integer=True);field.setMinimumWidth(0);field.textChanged.connect(self.update_step)
            self._fields['psf:origin_'+axis]=field;self.editor_layout.addRow(f'原点{axis.upper()}（从0开始）',field)
        field=QtWidgets.QComboBox();field.addItem('严格核对PSF标定','match');field.addItem('人工确认PSF已按当前网格采样','image')
        field.setCurrentIndex(field.findData(parameters['sampling']));field.currentIndexChanged.connect(self.update_step)
        self._fields['psf:sampling']=field;self.editor_layout.addRow('PSF采样',field)
        field=QtWidgets.QComboBox();field.addItem('指定通道','current');field.addItem('全部通道','all');field.setCurrentIndex(field.findData(parameters['channels']))
        field.currentIndexChanged.connect(self.update_step);self._fields['psf:channels']=field;self.editor_layout.addRow('图像处理通道',field)
        for title,text in [('时间范围','全部时间帧；所选单个PSF在该步骤的全部C/T复用。'),
                           ('数值','零外场线性卷积／转置及边界灵敏度归一化；负观测与非有限观测置0。PSF须有限非负且有正权重，不自动裁切或重定位。'),
                           ('采样声明','默认核对PSF与每份输入的XYZ采样。选择人工确认表示PSF已经按图像网格采样；不重采样、不改文件。'),
                           ('路径','批处理要求绝对PSF路径；配置不读取像素。结果工程重开不依赖PSF，重新运行仍需参考文件。')]:
            label=note(text);label.setTextFormat(QtCore.Qt.PlainText);label.setMinimumWidth(0);label.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred)
            self.editor_layout.addRow(title,label)

    def _psf_draft(self):
        def number(key,offset=0):
            field=self._fields['psf:'+key]
            try:return field.value()-offset
            except ValueError:return field.text()
        return dict(psf_path=self._fields['psf:psf_path'].text(),psf_channel=number('psf_channel',1),psf_frame=number('psf_frame',1),
            iterations=number('iterations'),origin_xyz=None if self._fields['psf:origin_auto'].isChecked() else [number('origin_'+axis) for axis in 'xyz'],
            sampling=self._fields['psf:sampling'].currentData(),channels=self._fields['psf:channels'].currentData(),frames='all',use_roi=self.roi_check.isChecked())

    def _flatfield_fields(self,parameters):
        for key,title in [('flat_path','亮场参考图'),('dark_path','暗场参考图（可选）')]:
            container=QtWidgets.QWidget();row=QtWidgets.QHBoxLayout(container);row.setContentsMargins(0,0,0,0);row.setSpacing(6)
            field=QtWidgets.QLineEdit(parameters[key]);field.setMinimumWidth(0);field.setAccessibleName(title)
            field.setToolTip(field.text());field.textChanged.connect(field.setToolTip);field.textChanged.connect(self.update_step)
            field.setPlaceholderText('绝对路径 · 计算时读取' if key=='flat_path' else '留空使用常量暗场偏置')
            row.addWidget(field,1)
            browse=self._button(row,'浏览…',lambda checked=False,target=field:self._browse_flatfield(target))
            browse.setAccessibleName('浏览'+title)
            self._fields['flat:'+key]=field;self.editor_layout.addRow(title,container)
        for key,title in [('dark_offset','常量暗场偏置'),('minimum_reference','最小参考响应 >')]:
            field=ParameterNumber(parameters[key]);field.setMinimumWidth(0)
            field.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Fixed);field.setAccessibleName(title)
            field.setToolTip('有限常量；选择暗场文件后忽略此值并保留草稿。' if key=='dark_offset' else
                             '有限非负阈值；flat-dark 须为正且严格大于此值。支持科学计数法。')
            field.textChanged.connect(self.update_step);self._fields['flat:'+key]=field;self.editor_layout.addRow(title,field)
        field=QtWidgets.QComboBox();field.addItem('指定通道','current');field.addItem('全部通道','all')
        field.setCurrentIndex(field.findData(parameters['channels']));field.currentIndexChanged.connect(self.update_step)
        self._fields['flat:channels']=field;self.editor_layout.addRow('处理通道',field)
        field=QtWidgets.QCheckBox('明确允许参考 T/C/Z 单维重复（XY 不重复）')
        field.setChecked(parameters['broadcast']);field.toggled.connect(self.update_step)
        self._fields['flat:broadcast']=field;self.editor_layout.addRow('参考维度',field)
        for title,text in [('时间范围','全部时间帧 · 每份输入分别执行'),
                           ('参考对应','按像素索引对应，XY 必须相同；不配准或重采样。参考 T/C/Z 必须相同，除非明确允许单维重复。'),
                           ('归一化','(raw-dark)*mu/(flat-dark)；mu 在完整参考场内计算，ROI 不改变归一化。无效像素为 NaN，负值保留。'),
                           ('路径','浏览保存绝对路径；手动输入与载入的路径保留原文，批处理要求绝对路径。配置期间不读取图像。')]:
            label=note(text);label.setMinimumWidth(0);label.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred)
            self.editor_layout.addRow(title,label)
        self._fields['unit'].setToolTip('核对每份输入的单位；全部通道时仍核对单位。参考图的间距和单位不参与像素索引匹配。')

    def _flatfield_draft(self):
        def number(key):
            field=self._fields['flat:'+key]
            try:value=field.value()
            except ValueError:return field.text()
            return field.text() if key=='minimum_reference' and value<0 else value
        return dict(flat_path=self._fields['flat:flat_path'].text(),dark_path=self._fields['flat:dark_path'].text(),
                    dark_offset=number('dark_offset'),minimum_reference=number('minimum_reference'),
                    channels=self._fields['flat:channels'].currentData(),frames='all',
                    broadcast=self._fields['flat:broadcast'].isChecked(),use_roi=self.roi_check.isChecked())

    def _image_process_draft(self):
        def number(key):
            field=self._fields['process:'+key]
            try:return field.value()
            except ValueError:return field.text()
        return dict(method=self._fields['process:method'].currentData(),
                    sigma_xyz=[number('sigma_'+axis) for axis in 'xyz'],
                    sigma_units=self._fields['process:sigma_units'].currentData(),
                    iterations=number('iterations'),channels=self._fields['process:channels'].currentData(),
                    frames='all',use_roi=self.roi_check.isChecked())

    def _update_conditions(self):
        if 'cell_editor' in self._fields:return
        psf_channels=self._fields.get('psf:channels')
        if psf_channels is not None:
            for field in self._fields['channel']:field.setEnabled(psf_channels.currentData()=='current')
            for axis in 'xyz':self._fields['psf:origin_'+axis].setEnabled(not self._fields['psf:origin_auto'].isChecked())
        flat_channels=self._fields.get('flat:channels')
        if flat_channels is not None:
            self._fields['flat:dark_offset'].setEnabled(not self._fields['flat:dark_path'].text().strip())
            for field in self._fields['channel']:field.setEnabled(flat_channels.currentData()=='current')
        processing=self._fields.get('process:method')
        if processing is not None:
            method=processing.currentData()
            unit='体素' if self._fields['process:sigma_units'].currentData()=='voxel' else self._fields['unit'].text().strip()
            for axis in 'xyz':
                field=self._fields['process:sigma_'+axis];field.setEnabled(method!='normalize')
                title='半径' if method=='median' else 'σ'
                self.editor_layout.labelForField(field).setText(f'{title} {axis.upper()}（{unit}）')
            self._fields['process:iterations'].setEnabled(method=='deconvolution')
            for field in self._fields['channel']:field.setEnabled(self._fields['process:channels'].currentData()=='current')
        method=self._fields.get('param:method')
        if method is not None:
            for key,enabled in [('sigma',method.currentData()!='normalize'),('iterations',method.currentData()=='deconvolution')]:
                field=self._fields.get('param:'+key)
                if field is not None:field.setEnabled(enabled)
        motion=self._fields.get('param:track_motion')
        if motion is not None:
            overlap=motion.currentData()=='overlap'
            connected=motion.currentData()=='connected_components'
            weight=self._fields.get('param:track_intensity_weight')
            if weight is not None:
                weight.setVisible(motion.currentData()=='expert');self.editor_layout.labelForField(weight).setVisible(motion.currentData()=='expert')
            for key in ('seed_distance','min_voxels','track_overlap_min','track_divisions','track_label_source'):
                field=self._fields.get('param:'+key)
                if field is not None:
                    field.setVisible(overlap);self.editor_layout.labelForField(field).setVisible(overlap)
            for key in ('diameter','spot_ellipsoid','spot_diameter_z','spot_background_sigma','spot_quality_min','spot_quality_max','track_distance','track_gap'):
                field=self._fields.get('param:'+key)
                if field is not None:
                    visible=not overlap and not (connected and key in ('track_distance','track_gap'))
                    field.setVisible(visible);self.editor_layout.labelForField(field).setVisible(visible)
            for key in ('spot_fit_method','spot_region_threshold'):
                field=self._fields.get('param:'+key)
                if field is not None:
                    visible=connected and (key=='spot_fit_method' or self._fields['param:spot_fit_method'].currentData()!='nominal')
                    field.setVisible(visible);self.editor_layout.labelForField(field).setVisible(visible)
            threshold=self._fields.get('param:threshold')
            if threshold is not None:threshold.auto.setText('自动（重叠追踪须取消）' if overlap else '自动')
        if self._editing is not None and self._editing.data(QtCore.Qt.UserRole)['preset']['kind']=='surface':
            unit=self._fields['unit'].text().strip()
            for key,title in [('sigma','平滑 σ'),('background_sigma','背景 σ')]:
                self.editor_layout.labelForField(self._fields['param:'+key]).setText(f'{title}（{unit}）')
        model=self._fields.get('param:spot_ellipsoid')
        if model is not None:
            model.setToolTip(Z_MODEL_TIP)
            z=self._fields.get('param:spot_diameter_z')
            if z is not None:z.setToolTip(Z_DIAMETER_TIP)
            fit=self._fields.get('param:spot_fit_method')
            if fit is not None:
                with QtCore.QSignalBlocker(fit):
                    for key,title in spot_fit_choices(model.isChecked()):fit.setItemText(fit.findData(key),title)
                self.editor_layout.labelForField(fit).setText('尺寸估计' if model.isChecked() else '球径估计')

    def update_step(self,*_):
        if self._loading or self.running or self._editing is None:return
        item=self._editing;spec=item.data(QtCore.Qt.UserRole)
        if 'cell_recipe' in spec:
            spec['name']=self._fields['name'].text().strip();spec['cell_recipe']=self._fields['cell_editor'].draft()
            has_roi=spec['cell_recipe']['roi'] is not None
            self.roi_check.setEnabled(has_roi)
            if not has_roi:
                with QtCore.QSignalBlocker(self.roi_check):self.roi_check.setChecked(False)
            spec['roi_enabled']=self.roi_check.isChecked()
            self._loading=True;item.setData(QtCore.Qt.UserRole,spec);item.setText(spec['name'] or '未命名步骤');self._loading=False
            return
        preset=spec['preset']
        spec['name']=self._fields['name'].text().strip();preset['unit']=self._fields['unit'].text().strip()
        for key in ('channel','channel_b'):
            if key in self._fields:
                name,index=self._fields[key];preset[key]=dict(name=name.text().strip() or None,index=index.value()-1)
        spec['roi_enabled']=self.roi_check.isChecked()
        if 'process_parameters' in spec:spec['process_parameters']=self._image_process_draft()
        if 'flatfield_parameters' in spec:spec['flatfield_parameters']=self._flatfield_draft()
        if 'measured_psf_parameters' in spec:spec['measured_psf_parameters']=self._psf_draft()
        for key,field in self._fields.items():
            if not key.startswith('param:'):continue
            if isinstance(field,QtWidgets.QComboBox):value=field.currentData()
            elif isinstance(field,QtWidgets.QCheckBox):value=field.isChecked()
            else:
                number=field.number if hasattr(field,'auto') else field
                try:value=None if hasattr(field,'auto') and field.auto.isChecked() else number.value()
                except ValueError:value=number.text() # Validation blocks an invalid draft, also after changing selection.
            preset['params'][key[6:]]=value
        self._loading=True;item.setData(QtCore.Qt.UserRole,spec);item.setText(spec['name'] or '未命名步骤');self._loading=False
        self._update_conditions()

    def move_step(self,offset):
        if self.running:return
        row=self.steps.currentRow();target=row+offset
        if 0<=row<self.steps.count() and 0<=target<self.steps.count():
            item=self.steps.takeItem(row);self.steps.insertItem(target,item);self.steps.setCurrentItem(item)

    def remove_step(self):
        if self.running:return
        if self.steps.currentRow()>=0:self.steps.takeItem(self.steps.currentRow())

    def pipeline(self):
        payload=validate_pipeline(dict(version=self._pipeline_version,kind='weiview_pipeline',name=self.name_edit.text().strip(),
            steps=[self.steps.item(i).data(QtCore.Qt.UserRole) for i in range(self.steps.count())],save_project=self.save_project.isChecked()))
        for step in payload['steps']:
            if 'cell_recipe' in step:continue
            p=step['preset']['params']
            if step['enabled'] and step['preset']['kind']=='tracks' and p['track_motion']=='overlap' and p['threshold'] is None:
                raise ValueError('重叠追踪需要明确的细胞强度阈值，请关闭自动阈值并填写数值。')
        return payload

    def set_pipeline(self,payload):
        if self.running:return
        payload=validate_pipeline(payload);self._pipeline_version=payload['version'];self.steps.clear();self.name_edit.setText(payload['name']);self.save_project.setChecked(payload['save_project'])
        for spec in payload['steps']:
            item=QtWidgets.QListWidgetItem(spec['name']);item.setData(QtCore.Qt.UserRole,spec)
            item.setFlags(item.flags()|QtCore.Qt.ItemIsUserCheckable|QtCore.Qt.ItemIsDragEnabled)
            item.setCheckState(QtCore.Qt.Checked if spec['enabled'] else QtCore.Qt.Unchecked);self.steps.addItem(item)
        if self.steps.count():self.steps.setCurrentRow(0)

    def save_to(self,path):Path(path).write_text(json.dumps(self.pipeline(),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    def load_from(self,path):self.set_pipeline(json.loads(Path(path).read_text(encoding='utf-8-sig')))

    def import_pipeline(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'载入组合流程','','流程 JSON (*.json)')
        if path:
            try:self.load_from(path)
            except (ValueError,OSError) as error:self._show_error(error)

    def export_pipeline(self):
        try:self.pipeline()
        except ValueError as error:self._show_error(error);return
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'导出组合流程','pipeline.json','流程 JSON (*.json)')
        if path:
            try:self.save_to(path)
            except OSError as error:self._show_error(error)

    def reload_favorites(self,select=None):
        self.favorites.clear()
        for payload in _read_list(self.host.settings,'arena/favorites'):
            try:payload=validate_pipeline(payload)
            except (ValueError,TypeError):continue
            self.favorites.addItem(payload['name'],payload)
        if select is not None:self.favorites.setCurrentIndex(self.favorites.findText(select))

    def save_favorite(self):
        try:payload=self.pipeline()
        except ValueError as error:self._show_error(error);return
        saved=[self.favorites.itemData(i) for i in range(self.favorites.count()) if self.favorites.itemText(i)!=payload['name']]
        saved.append(payload);self.host.settings.setValue('arena/favorites',json.dumps(saved,ensure_ascii=False,allow_nan=False))
        self.reload_favorites(payload['name']);self.status.setText('已收藏：'+payload['name'])

    def load_favorite(self):
        if self.favorites.currentData() is not None:self.set_pipeline(copy.deepcopy(self.favorites.currentData()))

    def remove_favorite(self):
        index=self.favorites.currentIndex()
        if index<0:return
        self.favorites.removeItem(index)
        self.host.settings.setValue('arena/favorites',json.dumps([self.favorites.itemData(i) for i in range(self.favorites.count())],ensure_ascii=False))

    def _refresh_input_actions(self):
        editable=not self.running and not self.host.busy
        selected=editable and bool(self.inputs.selectedItems())
        self.remove_input_button.setEnabled(selected)
        self._remove_input_shortcut.setEnabled(selected)
        self.clear_input_button.setEnabled(editable and bool(self._inputs))
        self.input_count.setText(f'{len(self._inputs)} 个输入文件' if self._inputs else '尚未选择输入')

    def set_inputs(self,paths):
        self._inputs=list(dict.fromkeys(str(Path(path).resolve()) for path in paths))
        self.inputs.clear()
        self._append_input_rows(self._inputs)
        self._refresh_input_actions()

    def _append_input_rows(self,paths):
        for path in paths:
            item=QtWidgets.QListWidgetItem(Path(path).name)
            item.setToolTip(path)
            self.inputs.addItem(item)
        self._refresh_input_names()

    def _refresh_input_names(self):
        pairs=[(Path(path).name,path) for path in self._inputs]
        sources=same_name_source_parents(pairs)
        for row,(name,path) in enumerate(pairs):
            if path in sources:name+=' · '+sources[path]
            self.inputs.item(row).setText(name)

    def _add_inputs(self,paths,empty_message):
        if not paths:
            self.status.setText(empty_message)
            return
        existing=set(self._inputs)
        # The library and directory scanner already return canonical paths.
        additions=list(dict.fromkeys(path for path in paths if path not in existing))
        if additions:
            self._inputs.extend(additions)
            self._append_input_rows(additions)
            self._refresh_input_actions()
        self.status.setText(f'已加入 {len(additions)} 个文件。' if additions else '这些文件已在输入列表中。')

    def remove_selected_inputs(self):
        if self.running or self.host.busy:return
        rows=sorted((index.row() for index in self.inputs.selectedIndexes()),reverse=True)
        for row in rows:
            self._inputs.pop(row)
            self.inputs.takeItem(row)
        self._refresh_input_actions()
        if rows:
            self._refresh_input_names()
            self.status.setText(f'已从输入列表移除 {len(rows)} 个文件。')

    def clear_inputs(self):
        self.set_inputs(())
        self.status.setText('已清空输入列表。')

    def use_selection(self):
        self._add_inputs(self.host.arena_browser.selected_paths(),'图像库没有选中文件。')

    def use_all(self):
        self._add_inputs(self.host.arena_browser.all_paths(),'图像库没有可加入的文件。')

    def choose_input(self):
        path=QtWidgets.QFileDialog.getExistingDirectory(self,'从文件夹加入批处理输入')
        if not path:return
        from weiview.library.arena_index import scan_library
        recursive=self.recursive.isChecked();exclude=[self.output_edit.text().strip()] if self.output_edit.text().strip() else []
        def read(cancel,progress):
            progress('正在扫描目录…',0,0)
            return scan_library([path],recursive=recursive,exclude=exclude,cancel=cancel)
        if self.host.run_open_job('扫描批处理输入',path,read,self._input_report):
            self.status.setText('正在扫描输入文件夹…')
            self.host.open_operation.finished.connect(self._input_scan_finished)

    def _input_scan_finished(self, result, error, cancelled):
        if cancelled:
            self.status.setText('已取消扫描，已有输入保留。')
        elif error:
            self.status.setText('扫描失败，已有输入保留。')

    def _input_report(self,report):
        self._add_inputs([f['path'] for f in report['files']],'文件夹中没有找到支持的图像或工程。')
        if report['errors']:
            self.status.setText(self.status.text()+f" {len(report['errors'])} 个路径无法读取，详情见运行记录。")
        for row in report['errors']:self.log.appendPlainText(f"{row['path']} · {row['error']}")

    def choose_output(self):
        path=QtWidgets.QFileDialog.getExistingDirectory(self,'选择批量输出文件夹')
        if path:self.output_edit.setText(path)

    def start_run(self):
        if self.running or self.host.busy:return
        try:
            pipeline=self.pipeline()
            if not self._inputs:raise ValueError('请选择输入文件。')
            if not self.output_edit.text().strip():raise ValueError('请选择输出文件夹。')
            output=Path(self.output_edit.text().strip()).resolve()
            inputs=tuple(self._inputs);stop=self.stop_on_error.isChecked()
        except (ValueError,OSError) as error:self._show_error(error);return
        self._start_batch(inputs, output, pipeline, stop)

    def start_retry(self, manifest):
        """Run the history's unfinished inputs without replacing the editor draft."""
        if self.running or self.host.busy:
            return
        from weiview.batch.batch_runner import retry_batch_sources
        try:
            inputs = retry_batch_sources(manifest)
            if not inputs:
                raise ValueError('此运行记录没有可重试的输入。')
            pipeline = validate_pipeline(manifest['pipeline'])
            directory = Path(manifest['run_dir'])
            if not directory.is_absolute():
                raise ValueError('历史记录的输出路径无效。')
            stop = manifest.get('stop_on_error', any(item.get('reason') == 'stop_on_error' for item in manifest['files']))
        except (ValueError, TypeError, OSError) as error:
            self._show_error(error)
            return
        self._start_batch(inputs, directory.parent, pipeline, stop, retry_of=manifest['run_id'])

    def _start_batch(self, inputs, output, pipeline, stop, *, retry_of=None):
        from weiview.batch.batch_runner import run_batch
        self.events.clear()
        cancel=Event()
        previous_manifest=self.last_manifest
        title = '重试未完成' if retry_of is not None else '组合批处理'
        started=self.host.run_job(title,
            lambda:run_batch(inputs,output,pipeline,cancel=cancel.is_set,progress=self.events.append,
                             stop_on_error=stop,retry_of=retry_of),
            self.accept_manifest,on_finished=lambda:self.job_finished(previous_manifest))
        if not started:
            self.status.setText('当前任务尚未结束，稍后可重试。')
            return
        self._cancel=cancel;self.running=True
        if retry_of is not None:
            self.retry_title.setText(f'{pipeline["name"]} · 重试 {len(inputs)} 个未完成文件')
            self.retry_output.setText(str(output))
            self.retry_output.setToolTip('新运行目录将建在此位置')
            self.retry_output.setCursorPosition(0)
            self.retry_inputs.clear()
            names = [(Path(path).name, path) for path in inputs]
            parents = same_name_source_parents(names)
            for name, path in names:
                item = QtWidgets.QListWidgetItem(f'{name} · {parents[path]}' if path in parents else name)
                item.setToolTip(path)
                self.retry_inputs.addItem(item)
            self.run_scope.setCurrentWidget(self.retry_scope)
        self.tabs.setCurrentWidget(self.run_page);self.log.clear()
        self.status.setText(f'准备重试 {len(inputs)} 个未完成文件…' if retry_of is not None else '准备运行…')
        self.event_timer.start()
        self._update_log_visibility()
        self.set_task_enabled(False)

    def set_task_enabled(self,enabled):
        self.editor_page.setEnabled(enabled);self.run_draft.setEnabled(enabled);self.history_page.setEnabled(enabled)
        self.run_button.setEnabled(enabled)
        self.cancel_button.setEnabled(not enabled and self._cancel is not None and not self._cancel.is_set())
        self._refresh_input_actions()

    def cancel_run(self):
        if self._cancel is not None:
            self._cancel.set();self.cancel_button.setEnabled(False)
            self.status.setText('正在取消，等待当前读取、计算或写入结束…')

    def drain_progress(self):
        while self.events:
            event=self.events.popleft()
            file_part=f"文件 {event['file_index']+1}/{event['file_count']}" if 'file_index' in event else ''
            stages=dict(batch_started='开始批量',file_started='读取文件',file_finished='文件结束',batch_finished='批量结束',
                        step='执行步骤',step_start='执行步骤',step_started='执行步骤',step_done='步骤完成',step_skipped='步骤停用',frame_done='时间帧完成',writing='保存结果',read='读取')
            stage=stages.get(event.get('stage'),event.get('stage',''))
            if event.get('stage')=='file_finished':
                stage={'ok':'文件完成','error':'文件失败','cancelled':'文件已取消'}.get(event.get('file_status'),stage)
            if event.get('stage')=='frame_done' and 'channel' in event:stage='通道帧完成'
            frame=f"T {event['frame']+1}" if 'frame' in event else ''
            channel=f"C {event['channel']+1}" if 'channel' in event else ''
            text=' · '.join(str(v) for v in (file_part,Path(event.get('source','')).name,event.get('name',''),stage,frame,channel) if v!='')
            self.log.appendPlainText(text)
            if self._cancel is None or not self._cancel.is_set():self.status.setText(text)

    def accept_manifest(self,manifest):
        self.drain_progress();self.last_manifest=manifest
        path=Path(manifest['run_dir'])/'batch_manifest.json'
        if path.is_file():
            saved=[p for p in _read_list(self.host.settings,'arena/history') if p!=str(path)]
            self.host.settings.setValue('arena/history',json.dumps([str(path)]+saved[:49],ensure_ascii=False))
        self.reload_history();self.tabs.setCurrentWidget(self.history_page)
        labels=dict(ok='完成',cancelled='已取消',error='失败',partial='部分完成',completed='完成',partial_error='部分失败')
        counts=Counter(item['status'] for item in manifest['files'])
        summary=labels.get(manifest['status'],manifest['status'])
        if manifest['status']=='error' and counts['ok']:
            summary='部分失败'
        names=dict(ok='完成',error='失败',cancelled='取消',not_started='未执行')
        details=' · '.join(f'{label} {counts[status]}' for status,label in names.items() if counts[status])
        self.status.setText(f'批处理{summary} · {details}')

    def job_finished(self,previous_manifest):
        self.running=False;self._cancel=None;self.event_timer.stop();self.drain_progress();self.set_task_enabled(not self.host.busy)
        self.run_scope.setCurrentWidget(self.run_draft)
        self._update_log_visibility()
        if self.last_manifest is previous_manifest:
            self.status.setText('任务未完成，详情见主窗口错误提示；可检查参数后重试。')

    def reload_history(self):
        self.history_list.clear()
        for path in _read_list(self.host.settings,'arena/history'):
            item=QtWidgets.QListWidgetItem(str(path));item.setData(QtCore.Qt.UserRole,str(path));self.history_list.addItem(item)
        if self.history_list.count():self.history_list.setCurrentRow(0)

    def open_selected_history(self):
        item=self.history_list.currentItem()
        if item:self.host.open_batch_history(item.data(QtCore.Qt.UserRole))

    def browse_history(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'打开批处理历史','','批处理记录 (*.json)')
        if path:self.host.open_batch_history(path)

    def reject(self):
        if not self.running and not self.host.busy:super().reject()

    def closeEvent(self,event):
        if self.running or self.host.busy:
            self.status.setText('任务运行中，请等待结束；组合运行可使用“取消运行”。');event.ignore();return
        self.event_timer.stop();super().closeEvent(event)
