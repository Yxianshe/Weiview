"""Stitcher host adapter: immutable staged pixels, editable physical placement."""
from collections import deque
import copy,json,tempfile
from pathlib import Path
from threading import Event
import numpy as np
from PyQt5 import QtCore,QtWidgets
from weiview.app.widgets import heading, note, ParameterNumber
from weiview.preprocessing.stitch_preview import StitchPreview
from weiview.preprocessing.stitch_layout import grid_positions, mosaic_geometry

ROOT=Path(__file__).resolve().parents[2]
_PROGRESS_TEXT={
    'stage_loading':'读取图块 {file_index}/{total} · {filename}',
    'stage_cached':'图块已就绪 {completed}/{total}',
    'registration_started':'开始平移配准',
    'registration':'已检查配对 {completed}/{total}',
    'fusion_started':'开始融合图块',
    'fusion':'已融合工作块 {completed_blocks}/{total_blocks}',
    'project_writing':'正在写入结果工程',
}


class StitchDialog(QtWidgets.QDialog):
    def __init__(self,host,*,cache_parent=None):
        super().__init__(host);self.host=host;self.running=False;self.tileset=dict(tiles=[],datasets=[])
        self.positions=np.empty((0,3));self._images=[];self._cache=None;self._pending_cache=None
        self.cache_parent=Path(cache_parent) if cache_parent is not None else ROOT/'temp'
        self._loading=False;self.result=None;self._cancel=None;self._accepted=False;self.cleanup_leftovers=[]
        self._result_settings=None
        self.events=deque(maxlen=128)
        self.setWindowTitle('维观 · 图像拼接 Stitcher');self.resize(1240,850);self.setMinimumSize(800,580)
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(14,12,14,12);layout.setSpacing(8)
        layout.addWidget(heading('图像拼接  /  Stitcher'))
        layout.addWidget(note('按物理位置或采集顺序排列，检查重叠后融合。原图保留；平移校正是独立方法。'))
        self.tabs=QtWidgets.QTabWidget();layout.addWidget(self.tabs,1)
        self._build_sources();self._build_output();self._build_report()
        self.status=note('添加图块开始。已有位置可直接使用；缺少位置时明确设置行列和重叠。');layout.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();self.run_button=self._button(footer,'运行拼接',self.start_run)
        self.run_button.setProperty('primary',True);self.cancel_button=self._button(footer,'取消',self.cancel_job);self.cancel_button.setEnabled(False)
        self.open_button=self._button(footer,'打开结果',self.open_result);self.open_button.setEnabled(False);footer.addStretch()
        self._button(footer,'关闭',self.close);layout.addLayout(footer)
        for b in self.findChildren(QtWidgets.QPushButton):b.setDefault(False);b.setAutoDefault(False)
        self.timer=QtCore.QTimer(self);self.timer.setInterval(80);self.timer.timeout.connect(self.drain_progress)
        for field in (self.channel,self.blend,self.interpolation):
            field.currentIndexChanged.connect(self.refresh_result_context)
        self.dtype.currentIndexChanged.connect(self.update_geometry)
        for field in (self.register,self.allow_z):field.toggled.connect(self.refresh_result_context)
        for field in (self.frame,self.downsample):field.valueChanged.connect(self.refresh_result_context)
        for field in (self.max_shift,self.min_score,self.fill,*self.block):field.textChanged.connect(self.refresh_result_context)
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def _button(self,layout,text,fn):
        b=QtWidgets.QPushButton(text);b.clicked.connect(fn);layout.addWidget(b);return b

    def _scroll_page(self,page,title):
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True)
        scroll.setWidget(page);scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.tabs.addTab(scroll,title);return scroll

    def _combo(self,items):
        w=QtWidgets.QComboBox();w.setMinimumContentsLength(8);w.setSizeAdjustPolicy(w.AdjustToMinimumContentsLengthWithIcon)
        for text,data in items:w.addItem(text,data)
        w.currentTextChanged.connect(w.setToolTip);return w

    def _build_sources(self):
        page=QtWidgets.QWidget();root=QtWidgets.QVBoxLayout(page);root.setContentsMargins(8,8,8,8)
        row=QtWidgets.QHBoxLayout();self._button(row,'添加图块…',self.add_files);self._button(row,'使用图像库选中',self.use_arena)
        self.remove_tile_button=self._button(row,'移除',self.remove_tiles)
        self.move_tile_up=self._button(row,'上移',lambda:self.move_tile(-1))
        self.move_tile_down=self._button(row,'下移',lambda:self.move_tile(1))
        row.addStretch();self.clear_tiles_button=self._button(row,'清空',self.clear_tiles);root.addLayout(row)
        split=QtWidgets.QSplitter();left=QtWidgets.QWidget();leftlayout=QtWidgets.QVBoxLayout(left);leftlayout.setContentsMargins(0,0,0,0)
        self.tile_split=QtWidgets.QSplitter(QtCore.Qt.Vertical);leftlayout.addWidget(self.tile_split,1)
        self.preview=StitchPreview();self.tile_split.addWidget(self.preview)
        self.table=QtWidgets.QTableWidget(0,5);self.table.setMinimumHeight(64)
        self.table.setHorizontalHeaderLabels(['图块','X','Y','Z','XYZ 尺寸'])
        self.table.setSelectionBehavior(self.table.SelectRows);self.table.setSelectionMode(self.table.SingleSelection)
        self.table.verticalHeader().setVisible(False);self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0,145)
        for col in (1,2,3):self.table.setColumnWidth(col,85)
        self.table.cellChanged.connect(self.table_changed);self.table.itemSelectionChanged.connect(self.table_selected)
        self.tile_split.addWidget(self.table);self.tile_split.setChildrenCollapsible(False);self.tile_split.setSizes([500,96]);split.addWidget(left)
        body=QtWidgets.QWidget();bl=QtWidgets.QVBoxLayout(body);bl.setContentsMargins(8,6,8,6)
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapAllRows);bl.addLayout(form)
        self.rows=QtWidgets.QSpinBox();self.rows.setRange(1,100000);self.rows.setValue(1)
        self.columns=QtWidgets.QSpinBox();self.columns.setRange(1,100000);self.columns.setValue(1)
        form.addRow('行数',self.rows);form.addRow('列数',self.columns)
        self.pattern=self._combo([('逐行蛇形','snake_rows'),('逐列蛇形','snake_columns'),('逐行','rows'),('逐列','columns')])
        self.direction=self._combo([('向右、向下','right_down'),('向左、向下','left_down'),('向右、向上','right_up'),('向左、向上','left_up')])
        self.overlap_x=ParameterNumber(10);self.overlap_y=ParameterNumber(10)
        form.addRow('采集顺序',self.pattern);form.addRow('起始方向',self.direction)
        form.addRow('X 重叠 / %',self.overlap_x);form.addRow('Y 重叠 / %',self.overlap_y)
        self._button(bl,'按网格排列',self.apply_grid);self._button(bl,'使用文件中的位置',self.use_metadata)
        self._button(bl,'适应预览',self.fit_preview)
        self.geometry_note=note('位置单位随图块校准；坐标表示第一体素中心。');bl.addWidget(self.geometry_note)
        bl.addWidget(note('可拖动或编辑 XYZ。方向键移动 1 像素，Shift 为 10 像素。Z 由坐标表设置。'))
        row=QtWidgets.QHBoxLayout();self._button(row,'载入布局…',self.import_recipe);self._button(row,'保存布局…',self.export_recipe);bl.addLayout(row);bl.addStretch()
        self.source_scroll=QtWidgets.QScrollArea();self.source_scroll.setWidgetResizable(True);self.source_scroll.setWidget(body)
        self.source_scroll.setMinimumWidth(230);self.source_scroll.setMaximumWidth(330);split.addWidget(self.source_scroll);split.setSizes([800,300]);root.addWidget(split,1)
        self.preview.selectionChanged.connect(self.preview_selected);self.preview.positionsChanged.connect(self.set_positions)
        self.source_page_scroll=self._scroll_page(page,'图块与布局');self.source_page=self.source_page_scroll
        self._refresh_tile_actions()

    def _build_output(self):
        page=QtWidgets.QWidget();outer=QtWidgets.QVBoxLayout(page);outer.setContentsMargins(8,8,8,8)
        self.output_scroll=QtWidgets.QScrollArea();self.output_scroll.setWidgetResizable(True)
        body=QtWidgets.QWidget();bl=QtWidgets.QVBoxLayout(body);form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapLongRows);bl.addLayout(form)
        self.register=QtWidgets.QCheckBox('根据重叠纹理校正初始位置');self.register.toggled.connect(self.update_conditions);form.addRow('平移配准',self.register)
        self.channel=QtWidgets.QComboBox();self.channel.setMinimumContentsLength(8);self.channel.setSizeAdjustPolicy(self.channel.AdjustToMinimumContentsLengthWithIcon)
        self.frame=QtWidgets.QSpinBox();self.frame.setRange(1,1)
        self.max_shift=ParameterNumber(8);self.downsample=QtWidgets.QSpinBox();self.downsample.setRange(1,64);self.downsample.setValue(1)
        self.min_score=ParameterNumber(.3);self.allow_z=QtWidgets.QCheckBox('允许 Z 平移校正')
        for title,w in [('参照通道',self.channel),('参照 T',self.frame),('最大每轴校正 / 体素',self.max_shift),('相关采样步长',self.downsample),('最低 NCC 相关分数',self.min_score),('Z 方向',self.allow_z)]:form.addRow(title,w)
        self.registration_fields=[self.channel,self.frame,self.max_shift,self.downsample,self.min_score,self.allow_z]
        bl.addWidget(note('参照帧/通道的同一校正应用于所有 T/C。未连接或低分配对会记录原因；这不是逐帧漂移校正。'))
        self.blend=self._combo([('边缘羽化加权','feather'),('平均','mean'),('第一个有限值','first'),('最大有限值','max')])
        self.interpolation=self._combo([('线性','linear'),('最近邻','nearest')]);self.dtype=self._combo([('Float64 · 完整双精度派生图','float64'),('Float32 · 减少输出大小','float32')])
        self.fill=ParameterNumber(0)
        self.block=[ParameterNumber(v,integer=True) for v in (8,256,256)]
        block=QtWidgets.QWidget();blockrow=QtWidgets.QHBoxLayout(block);blockrow.setContentsMargins(0,0,0,0)
        for field in self.block:blockrow.addWidget(field)
        form.addRow('重叠融合',self.blend);form.addRow('插值',self.interpolation);form.addRow('输出数据类型',self.dtype);form.addRow('无有效贡献时填充值',self.fill)
        form.addRow('工作块 Z / Y / X',block)
        self.output=QtWidgets.QLineEdit();self.output.setPlaceholderText('选择输出文件夹，每次运行创建独立目录')
        row=QtWidgets.QHBoxLayout();row.addWidget(self.output,1);self._button(row,'浏览…',self.choose_output);form.addRow('输出目录',row)
        bl.addWidget(note('分块写入像素、几何 coverage、完整参数和配准边，保存可重新打开的项目。coverage 是图块几何覆盖数，不代表所有通道强度有效。'))
        bl.addStretch();self.output_scroll.setWidget(body);outer.addWidget(self.output_scroll,1)
        self.tabs.addTab(page,'校正与输出');self.output_page=page;self.update_conditions()

    def _build_report(self):
        page=QtWidgets.QWidget();outer=QtWidgets.QVBoxLayout(page);outer.setContentsMargins(8,8,8,8)
        self.result_scroll=QtWidgets.QScrollArea();self.result_scroll.setWidgetResizable(True)
        body=QtWidgets.QWidget();layout=QtWidgets.QVBoxLayout(body);outer.addWidget(self.result_scroll);self.result_scroll.setWidget(body)
        self.result_summary=note('尚无拼接结果。完成后可核对覆盖、配对分数和未采用原因。');layout.addWidget(self.result_summary)
        self.result_context=note('图块或输出设置已变更。这里显示上次运行的结果。')
        self.result_context.hide();layout.addWidget(self.result_context)
        self.result_path=QtWidgets.QLineEdit();self.result_path.setReadOnly(True);self.result_path.setPlaceholderText('完成后的独立输出目录');layout.addWidget(self.result_path)
        self.edge_table=QtWidgets.QTableWidget(0,7);self.edge_table.setHorizontalHeaderLabels(['图块配对','状态','NCC','采样数','XYZ 校正','XYZ 残差','说明'])
        self.edge_table.setEditTriggers(self.edge_table.NoEditTriggers);self.edge_table.setSelectionBehavior(self.edge_table.SelectRows)
        self.edge_table.verticalHeader().hide();self.edge_table.setAlternatingRowColors(True);self.edge_table.horizontalHeader().setStretchLastSection(True)
        self.edge_table.setColumnWidth(0,100);self.edge_table.setColumnWidth(1,85)
        for col in (2,3):self.edge_table.setColumnWidth(col,75)
        for col in (4,5):self.edge_table.setColumnWidth(col,150)
        self.edge_table.hide();layout.addWidget(self.edge_table,1)
        self.report=QtWidgets.QPlainTextEdit();self.report.setReadOnly(True);self.report.setPlaceholderText('完成后显示输出路径、变换、覆盖与配准报告。')
        self.details=QtWidgets.QToolButton();self.details.setText('完整参数与运行记录');self.details.setCheckable(True)
        self.details.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon);self.details.setArrowType(QtCore.Qt.RightArrow)
        self.report.setMaximumHeight(200);self.report.hide();self.details.toggled.connect(self.report.setVisible)
        self.details.toggled.connect(lambda checked:self.details.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow))
        layout.addWidget(self.details,0,QtCore.Qt.AlignLeft);layout.addWidget(self.report)
        self.log=QtWidgets.QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(250);self.log.setMaximumHeight(90)
        self.log_group=QtWidgets.QToolButton();self.log_group.setText('步骤日志');self.log_group.setCheckable(True)
        self.log_group.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon);self.log_group.setArrowType(QtCore.Qt.RightArrow)
        self.log.hide();self.log_group.toggled.connect(self.log.setVisible)
        self.log_group.toggled.connect(lambda checked:self.log_group.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow))
        layout.addWidget(self.log_group,0,QtCore.Qt.AlignLeft);layout.addWidget(self.log);layout.addStretch()
        self.tabs.addTab(page,'结果与记录');self.report_page=page

    def update_conditions(self):
        if not hasattr(self,'registration_fields'):return
        for field in self.registration_fields:field.setEnabled(self.register.isChecked())

    def _error(self,error):self.host.error(str(error))

    def add_files(self):
        paths,_=QtWidgets.QFileDialog.getOpenFileNames(self,'选择拼接图块','','体数据 / 项目 (*.ims *.tif *.tiff *.npy *.npz *.weiview)')
        if paths:self.import_paths([t['path'] for t in self.tileset['tiles']]+paths,preserve_existing=True)

    def use_arena(self):
        paths=self.host.arena_browser.selected_paths()
        if paths:self.import_paths([t['path'] for t in self.tileset['tiles']]+paths,preserve_existing=True)
        else:self.status.setText('请先在图像库选择图块。')

    def import_paths(self,paths,recipe=None,*,preserve_existing=False):
        if self.running or self.host.busy:return
        if not paths:self._error('请选择图块。');return
        from weiview.preprocessing.stitch_io import stage_tiles
        from weiview.library.arena_index import thumbnail
        previous={}
        selected_path=None
        if preserve_existing:
            try:
                current=self._table_positions();self._validate_geometry(current)
                previous={Path(tile['path']):(current[i].copy(),copy.deepcopy(tile['input_files'])) for i,tile in enumerate(self.tileset['tiles'])}
                row=self._selected_tile_row()
                if row>=0:selected_path=self.tileset['tiles'][row]['path']
            except ValueError as error:self._error(error);return
        self.cache_parent.mkdir(parents=True,exist_ok=True)
        cache=tempfile.TemporaryDirectory(prefix='stitcher-live-',dir=self.cache_parent);self._pending_cache=cache
        paths=tuple(map(str,paths));restored=copy.deepcopy(recipe)
        reference_channel=self.channel.currentData() if previous else None
        canonical_names=(restored.get('channel_names') if restored is not None else
                         list(self.tileset['tiles'][0]['channel_names']) if previous else None)
        def work(cancel,progress):
            options=dict(cancel=cancel,progress=progress)
            if canonical_names is not None:options['channel_names']=canonical_names
            staged=stage_tiles(paths,cache.name,**options);images=[];warnings=[]
            try:
                for tile in staged['tiles']:
                    if cancel():raise InterruptedError('导入已取消')
                    try:images.append(thumbnail(tile['cache_path'],max_edge=192,cancel=cancel)['rgb'])
                    except InterruptedError:raise
                    except Exception as error:images.append(None);warnings.append(f"{tile['name']}: {error}")
            except Exception:self._release_maps(staged);raise
            return staged,images,warnings
        def accept(payload):
            staged,images,warnings=payload
            for tile in staged['tiles']:
                old=previous.get(Path(tile['path']))
                if old is not None and old[1]!=tile['input_files']:
                    self._release_maps(staged);raise ValueError('已有源文件发生变化，请重新导入后再添加图块。')
            if restored is not None:
                reg=restored['params'].get('registration');ds=staged['datasets'][0]
                if (len(restored['positions_xyz'])!=len(staged['tiles']) or
                    reg is not None and (not 0<=reg['channel']<ds.n_channels or not 0<=reg['frame']<ds.n_frames or reg['downsample']>self.downsample.maximum())):
                    self._release_maps(staged);raise ValueError('布局的图块数量或配准参照 T/C/采样步长超出当前输入范围。')
            ds=staged['datasets'][0]
            metadata=[t.get('position_xyz') for t in staged['tiles']]
            candidate=np.zeros((len(metadata),3));known=[]
            if restored is not None:candidate=np.asarray(restored['positions_xyz'],float)
            elif previous:
                for i,tile in enumerate(staged['tiles']):
                    old=previous.get(Path(tile['path']))
                    if old is not None:candidate[i]=old[0];known.append(i)
                right=max(candidate[i,0]+staged['tiles'][i]['shape'][-1]*ds.spacing[0] for i in known)
                top=min(candidate[i,1] for i in known);z=min(candidate[i,2] for i in known)
                for i,tile in enumerate(staged['tiles']):
                    if i in known:continue
                    if tile.get('position_xyz') is not None:candidate[i]=tile['position_xyz']
                    else:candidate[i]=[right,top,z];right+=tile['shape'][-1]*ds.spacing[0]
            elif all(p is not None for p in metadata):candidate=np.asarray(metadata,float)
            else:
                right=0.
                for i,tile in enumerate(staged['tiles']):candidate[i,0]=right;right+=tile['shape'][-1]*ds.spacing[0]
            try:mosaic_geometry([tile['shape'][-3:] for tile in staged['tiles']],candidate,ds.spacing)
            except ValueError:self._release_maps(staged);raise
            old=self.tileset;oldcache=self._cache
            self.tileset=staged;self._images=images;self._cache=cache;self._pending_cache=None;self.positions=candidate.copy()
            self._release_maps(old);self._dispose_cache(oldcache)
            if not previous:
                self.rows.setValue(1);self.columns.setValue(len(staged['tiles']))
            self.refresh_tiles();self.channel.clear()
            for i in range(ds.n_channels):self.channel.addItem(f'C{i+1} · {ds.channel_names[i] if ds.channel_names else "未命名"}',i)
            if reference_channel is not None:self.channel.setCurrentIndex(self.channel.findData(reference_channel))
            self.frame.setMaximum(ds.n_frames)
            if restored is not None:self.restore_recipe(restored)
            if selected_path is not None:
                selected=next((i for i,tile in enumerate(staged['tiles']) if tile['path']==selected_path),-1)
                if selected>=0:self.table.selectRow(selected)
            self.fit_preview();self.status.setText(f'已导入 {len(metadata)} 个图块 · {ds.unit}'+('；已保留原位置，无位置的新块放在右侧。' if previous else '')+('；缺少部分预览，详见记录。' if warnings else ''))
            for text in warnings:self.log.appendPlainText(text)
        self._run_job('导入拼接图块',work,accept,discard=lambda payload:self._release_maps(payload[0]))

    @staticmethod
    def _release_maps(tileset):
        for ds in tileset.get('datasets',[]):
            if isinstance(ds.data,np.memmap):ds.data._mmap.close()

    def _release_staged(self):
        self._release_maps(self.tileset)
        self.tileset['datasets']=[]
        for tile in self.tileset['tiles']:
            tile.pop('cache_path',None)
        cache=self._cache;self._cache=None
        self._dispose_cache(cache)

    def _dispose_cache(self,cache):
        if cache is None:return
        try:cache.cleanup()
        except OSError as error:
            path=Path(cache.name);self.cleanup_leftovers.append(str(path))
            self.host.statusBar().showMessage(f'拼接缓存未清理：{path} · {error}',15000)
            # Only this TemporaryDirectory's known owned path can enter the queue.
            try:
                relative=path.relative_to(ROOT).as_posix()
                if relative.split('/')[0] not in ('temp','tmp'):return
                queue=ROOT/'待删除文件.txt';text=queue.read_text(encoding='utf-8-sig') if queue.exists() else ''
                if relative not in text.splitlines():queue.write_text(text.rstrip()+'\n\n# Stitcher 自有缓存清理失败\n'+relative+'\n',encoding='utf-8-sig')
            except (OSError,ValueError):pass

    def _run_job(self,title,work,done,*,discard=None):
        self.events.clear()
        cancel=Event();events=self.events;self._cancel=cancel;self.running=True;self._accepted=False;self._was_cancelled=False
        self.timer.start();self.set_task_enabled(False);self.status.setText(title+'…')
        def execute():
            try:return dict(value=work(cancel.is_set,events.append))
            except InterruptedError:return dict(cancelled=True)
        def accept(payload):
            if payload.get('cancelled') or (discard is not None and cancel.is_set()):
                if 'value' in payload and discard is not None:discard(payload['value'])
                self._was_cancelled=True;self.status.setText('已取消。已有图块和上次结果可继续使用。');return
            done(payload['value']);self._accepted=True
        if not self.host.run_job(title,execute,accept,on_finished=self._job_finished):
            self._job_finished()
            self.status.setText('当前任务尚未结束，稍后可重试。')

    def _job_finished(self):
        self.running=False;self._cancel=None;self.timer.stop();self.drain_progress();self.set_task_enabled(not self.host.busy)
        if self._pending_cache is not None:
            cache=self._pending_cache;self._pending_cache=None;self._dispose_cache(cache)
        if not self._accepted and not self._was_cancelled:self.status.setText('操作未完成，已有图块与上次结果保留；详情见错误提示。')

    def set_task_enabled(self,enabled):
        self.source_page.setEnabled(enabled);self.output_page.setEnabled(enabled);self.run_button.setEnabled(enabled)
        self.cancel_button.setEnabled(not enabled and self._cancel is not None and not self._cancel.is_set())
        self.open_button.setEnabled(enabled and self.result is not None)
        try:self._validate_geometry(self._table_positions());valid=True
        except ValueError:valid=False
        self.preview.set_editable(enabled and valid)

    def cancel_job(self):
        if self._cancel is not None:self._cancel.set();self.cancel_button.setEnabled(False);self.status.setText('等待当前操作结束后取消…')

    def drain_progress(self):
        while self.events:
            event=self.events.popleft()
            template=_PROGRESS_TEXT.get(event.get('stage'))
            if template:
                self.log.appendPlainText(template.format(file_index=event.get('index',0)+1,
                    filename=Path(event.get('path','')).name,**event))
            else:
                self.log.appendPlainText(json.dumps(event,ensure_ascii=False,default=str))

    def refresh_tiles(self):
        self._loading=True;self.table.clearSelection();self.table.setRowCount(len(self.tileset['tiles']))
        for row,tile in enumerate(self.tileset['tiles']):
            values=[tile['name'],*(str(v) for v in self.positions[row]),' × '.join(map(str,tile['shape'][-3:][::-1]))]
            for col,value in enumerate(values):
                item=QtWidgets.QTableWidgetItem(str(value))
                if col not in (1,2,3):item.setFlags(item.flags()&~QtCore.Qt.ItemIsEditable)
                item.setToolTip(str(tile['path']) if col==0 else str(value));self.table.setItem(row,col,item)
        self._loading=False;self.preview.set_tiles(self.tileset['tiles'],self.positions);self.preview.set_images(self._images);self.update_geometry()
        self._refresh_tile_actions()

    def _table_positions(self):
        result=np.asarray([[float(self.table.item(r,c).text()) for c in (1,2,3)] for r in range(self.table.rowCount())],float).reshape(-1,3)
        if not np.all(np.isfinite(result)):raise ValueError('XYZ 位置必须是有限数值。')
        return result

    def table_changed(self,row,column):
        if self._loading or column not in (1,2,3):return
        try:
            candidate=self._table_positions();self._validate_geometry(candidate)
            self.positions=candidate;self.preview.set_positions(self.positions);self.update_geometry()
            self.preview.set_editable(not self.running and not self.host.busy)
        except ValueError:
            self.geometry_note.setText('位置含未完成或无效数值，请修正后再运行。');self.preview.set_editable(False)
            self.refresh_result_context()

    def set_positions(self,positions):
        pos=np.asarray(positions,float)
        if pos.shape!=(len(self.tileset['tiles']),3) or not np.all(np.isfinite(pos)):raise ValueError('XYZ 位置与图块数不匹配。')
        self._validate_geometry(pos)
        self.positions=pos.copy();self._loading=True
        for r in range(len(pos)):
            for c in range(3):self.table.item(r,c+1).setText(str(pos[r,c]))
        self._loading=False;self.preview.set_positions(self.positions);self.update_geometry();self.preview.set_editable(not self.running and not self.host.busy)

    def _validate_geometry(self,positions):
        tiles=self.tileset['tiles']
        if tiles:mosaic_geometry([tile['shape'][-3:] for tile in tiles],positions,tiles[0]['spacing'])

    def update_geometry(self,*_):
        self.refresh_result_context()
        if not self.tileset['tiles']:self.geometry_note.setText('尚无图块。');return
        tile=self.tileset['tiles'][0]
        try:
            geo=mosaic_geometry([t['shape'][-3:] for t in self.tileset['tiles']],self._table_positions(),tile['spacing'])
        except ValueError:
            self.geometry_note.setText('位置含未完成或无效数值，请修正后再运行。');return
        n_frames,n_channels=tile['shape'][:2]
        voxels=int(np.prod(geo['shape_zyx'],dtype=object))*n_frames*n_channels
        dtype=np.dtype(self.dtype.currentData())
        self.geometry_note.setText(f"输出 XYZ：{' × '.join(map(str,geo['shape_zyx'][::-1]))}\n单位：{tile['unit']} · T {n_frames} / C {n_channels}\n{dtype.name.capitalize()} 像素约 {voxels*dtype.itemsize/1024**2:.1f} MiB，另需覆盖与项目快照。")

    def result_settings(self,recipe):
        params={key:value for key,value in recipe['params'].items() if key!='layout'}
        inputs=[tile['input_files'] for tile in self.tileset['tiles']]
        return (recipe['paths'],recipe['positions_xyz'],recipe['channel_names'],params,inputs)

    def refresh_result_context(self,*_):
        if self.result is None:return
        try:
            stale=self.result_settings(self.recipe())!=self._result_settings
        except ValueError:
            stale=True
        self.result_context.setVisible(stale)
        self.open_button.setText('打开旧结果' if stale else '打开结果')
        self.open_button.setToolTip(self.result_context.text() if stale else '打开当前布局的拼接工程')

    def _selected_tile_row(self):
        selected=self.table.selectionModel().selectedRows()
        return selected[0].row() if selected else -1

    def _refresh_tile_actions(self):
        row=self._selected_tile_row()
        count=self.table.rowCount()
        self.remove_tile_button.setEnabled(row>=0)
        self.move_tile_up.setEnabled(row>0)
        self.move_tile_down.setEnabled(0<=row<count-1)
        self.clear_tiles_button.setEnabled(count>0)

    def table_selected(self):
        if not self._loading:
            row=self._selected_tile_row()
            self.preview.set_selected(row)
            if row>=0:self.table.scrollToItem(self.table.item(row,0))
            self._refresh_tile_actions()

    def preview_selected(self,index):
        if index<0:self.table.clearSelection()
        elif index<self.table.rowCount():self.table.selectRow(index)

    def fit_preview(self):
        if hasattr(self.preview,'fit'):self.preview.fit()

    def apply_grid(self):
        if not self.tileset['tiles']:return
        try:
            tiles=self.tileset['tiles']
            pos=grid_positions([tile['shape'][-3:] for tile in tiles],tiles[0]['spacing'],self.rows.value(),self.columns.value(),
                pattern=self.pattern.currentData(),direction=self.direction.currentData(),overlap=(self.overlap_x.value()/100,self.overlap_y.value()/100))
            self.set_positions(pos);self.fit_preview();self.status.setText('已按采集顺序排列；可继续拖动或编辑坐标。')
        except (ValueError,OverflowError) as error:self._error(error)

    def use_metadata(self):
        pos=[t.get('position_xyz') for t in self.tileset['tiles']]
        if not pos or any(p is None for p in pos):self._error('部分图块没有明确的首体素物理位置，请手动排列。');return
        self.set_positions(pos);self.fit_preview()

    def remove_tiles(self):
        row=self._selected_tile_row()
        if row<0:return
        try:
            candidate=self._table_positions();self._validate_geometry(candidate);self.positions=candidate
        except ValueError as error:self._error(error);return
        if len(self.tileset['tiles'])==1:self.clear_tiles();return
        keep=[i for i in range(len(self.positions)) if i!=row]
        self.tileset['tiles']=[self.tileset['tiles'][i] for i in keep]
        datasets=self.tileset['datasets']
        if datasets:
            self._release_maps(dict(datasets=[datasets[row]]))
            self.tileset['datasets']=[datasets[i] for i in keep]
        self.positions=self.positions[keep];self._images=[self._images[i] for i in keep];self.refresh_tiles()

    def move_tile(self,offset):
        row=self._selected_tile_row();target=row+offset
        if not 0<=row<len(self.positions) or not 0<=target<len(self.positions):return
        try:
            candidate=self._table_positions();self._validate_geometry(candidate);self.positions=candidate
        except ValueError as error:self._error(error);return
        order=list(range(len(self.positions)));order[row],order[target]=order[target],order[row]
        for key in ('tiles','datasets'):
            if self.tileset[key]:self.tileset[key]=[self.tileset[key][i] for i in order]
        self.positions=self.positions[order];self._images=[self._images[i] for i in order];self.refresh_tiles();self.table.selectRow(target)

    def clear_tiles(self):
        if self.running or self.host.busy:return
        self._release_staged()
        self.tileset=dict(tiles=[],datasets=[]);self.positions=np.empty((0,3));self._images=[];self.refresh_tiles()

    def recipe(self):
        if not self.tileset['tiles']:raise ValueError('请先添加拼接图块。')
        pos=self._table_positions();self._validate_geometry(pos);fill=self.fill.value();block=[field.value() for field in self.block]
        if any(v<1 for v in block):raise ValueError('工作块 Z/Y/X 必须为正整数。')
        overlap=[self.overlap_x.value()/100,self.overlap_y.value()/100]
        if not np.isfinite(fill) or not all(np.isfinite(v) and 0<=v<1 for v in overlap):raise ValueError('填充值须有限，重叠须在0%到100%之间。')
        registration=None
        if self.register.isChecked():
            max_shift=self.max_shift.value();score=self.min_score.value()
            if not np.isfinite(max_shift) or max_shift<0 or not np.isfinite(score) or not 0<=score<=1:raise ValueError('校正幅度须非负，NCC 分数须在0到1之间。')
            registration=dict(channel=self.channel.currentIndex(),frame=self.frame.value()-1,max_shift=max_shift,
                downsample=self.downsample.value(),min_score=score,allow_z=self.allow_z.isChecked())
        return dict(version=1,kind='weiview_stitch_recipe',paths=[t['path'] for t in self.tileset['tiles']],positions_xyz=pos.tolist(),channel_names=list(self.tileset['tiles'][0]['channel_names']),
            params=dict(layout=dict(rows=self.rows.value(),columns=self.columns.value(),pattern=self.pattern.currentData(),direction=self.direction.currentData(),overlap=overlap),
                registration=registration,blend=self.blend.currentData(),interpolation=self.interpolation.currentData(),dtype=self.dtype.currentData(),fill_value=fill,block_shape=block))

    def restore_recipe(self,recipe):
        params=recipe['params'];layout=params.get('layout',{})
        self.rows.setValue(layout.get('rows',1));self.columns.setValue(layout.get('columns',len(self.positions)))
        for field,key in ((self.pattern,'pattern'),(self.direction,'direction')):
            if key in layout:field.setCurrentIndex(field.findData(layout[key]))
        if 'overlap' in layout:self.overlap_x.setValue(layout['overlap'][0]*100);self.overlap_y.setValue(layout['overlap'][1]*100)
        self.set_positions(recipe['positions_xyz'])
        for field,key in ((self.blend,'blend'),(self.interpolation,'interpolation'),(self.dtype,'dtype')):field.setCurrentIndex(field.findData(params[key]))
        self.fill.setValue(params['fill_value']);reg=params.get('registration');self.register.setChecked(reg is not None)
        for field,value in zip(self.block,params.get('block_shape',(8,256,256))):field.setValue(value)
        if reg is not None:
            if not 0<=reg['channel']<self.channel.count() or not 0<=reg['frame']<self.frame.maximum():raise ValueError('配准参照 T/C 超出图块范围。')
            self.channel.setCurrentIndex(reg['channel']);self.frame.setValue(reg['frame']+1);self.max_shift.setValue(reg['max_shift'])
            self.downsample.setValue(reg['downsample']);self.min_score.setValue(reg['min_score']);self.allow_z.setChecked(reg['allow_z'])
        self.update_conditions()

    def save_to(self,path):
        from weiview.preprocessing.stitch_io import save_recipe
        save_recipe(path,self.recipe())

    def load_from(self,path):
        from weiview.preprocessing.stitch_io import load_recipe
        recipe=load_recipe(path);self.import_paths(recipe['paths'],recipe=recipe)

    def import_recipe(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'载入拼接布局','','布局 JSON (*.json)')
        if path:
            try:self.load_from(path)
            except (ValueError,OSError) as error:self._error(error)

    def export_recipe(self):
        try:self.recipe()
        except ValueError as error:self._error(error);return
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'保存拼接布局','stitch-layout.json','布局 JSON (*.json)')
        if path:
            try:self.save_to(path)
            except (ValueError,OSError) as error:self._error(error)

    def choose_output(self):
        path=QtWidgets.QFileDialog.getExistingDirectory(self,'选择拼接输出文件夹')
        if path:self.output.setText(path)

    def start_run(self):
        if self.running or self.host.busy:return
        cache=None
        try:
            recipe=self.recipe()
            if not self.output.text().strip():raise ValueError('请选择拼接输出目录。')
            output=Path(self.output.text().strip()).resolve();params=recipe['params'];tileset=self.tileset;positions=np.asarray(recipe['positions_xyz'],float)
            settings=copy.deepcopy(self.result_settings(recipe))
            if not tileset['datasets']:
                self.cache_parent.mkdir(parents=True,exist_ok=True)
                cache=tempfile.TemporaryDirectory(prefix='stitcher-live-',dir=self.cache_parent)
                self._pending_cache=cache
        except (ValueError,OSError) as error:self._error(error);return
        from weiview.preprocessing.stitch_io import run_stitch, stage_tiles, _unchanged
        def work(cancel,progress):
            staged=tileset
            if cache is not None:
                for tile in tileset['tiles']:
                    try:_unchanged(tile)
                    except (OSError,RuntimeError) as error:
                        raise ValueError(f"图块源文件发生变化或不可访问，请重新导入：{tile['path']}") from error
                staged=stage_tiles(recipe['paths'],cache.name,channel_names=recipe['channel_names'],
                                   cancel=cancel,progress=progress)
            try:
                if cache is not None and [tile['input_files'] for tile in staged['tiles']]!=settings[-1]:
                    raise ValueError('图块源文件发生变化，请重新导入后再运行。')
                result=run_stitch(staged,positions,output,registration=params['registration'],
                    blend=params['blend'],interpolation=params['interpolation'],dtype=params['dtype'],
                    fill_value=params['fill_value'],block_shape=tuple(params['block_shape']),cancel=cancel,progress=progress)
                self._release_maps(dict(datasets=[result.pop('dataset')]))
                return result
            finally:
                if cache is not None:self._release_maps(staged)
        def accept(result):
            self.result=result;self._result_settings=settings;self.display_result(result);self.refresh_result_context()
            self.tabs.setCurrentWidget(self.report_page);self.result_scroll.verticalScrollBar().setValue(0)
            self.status.setText('拼接已完成，可在此打开已保存的结果。')
        # run_stitch returns only after the result and its success record are saved.
        self._run_job('拼接图块',work,accept)
        if self.running:
            self.tabs.setCurrentWidget(self.report_page);self.log_group.setChecked(True)

    def display_result(self,result):
        record=result['record'];report=record.get('report',{});registration=record.get('registration',{});edges=registration.get('edges',[])
        accepted=sum(bool(edge['accepted']) for edge in edges);groups=len(registration.get('components',[]))
        covered=report.get('geometrically_covered_voxels');uncovered=report.get('uncovered_voxels')
        n_frames,n_channels,*zyx=record['shape']
        dimensions=' × '.join(map(str,zyx[::-1]))
        text=f"XYZ {dimensions} · T {n_frames} / C {n_channels} · {record['unit']} · {record['dtype']}"
        if covered is not None:text+=f'\n几何覆盖 {covered:,} 体素 · 未覆盖 {uncovered:,} 体素'
        if registration.get('method')=='disabled':text+='\n按给定位置融合，未启用平移校正。'
        else:text+=f'\n采用 {accepted}/{len(edges)} 个配对 · {groups} 个连通组；组间位置保持初始值。NCC 是相关分数。'
        self.result_summary.setText(text);self.result_path.setText(str(result['run_dir']))
        self.edge_table.setRowCount(len(edges));self.edge_table.setVisible(bool(edges))
        reasons=dict(accepted='采用',insufficient_overlap='有效重叠不足',nonfinite='重叠含无效值',low_texture='纹理不足',low_score='相关分数不足',shift_limit='超出校正范围',ambiguous_peak='存在近似相关峰')
        def vector(values):return '—' if values is None else ', '.join(f'{v:.5g}' for v in values)
        for r,edge in enumerate(edges):
            score=edge.get('score');values=[f"{edge['i']+1} ↔ {edge['j']+1}",'已采用' if edge['accepted'] else '未采用',
                '—' if score is None else f'{score:.5g}',str(edge.get('n_samples',0)),vector(edge.get('correction_xyz')),vector(edge.get('residual_xyz')),reasons.get(edge.get('reason'),str(edge.get('reason','')))]
            for c,value in enumerate(values):
                item=QtWidgets.QTableWidgetItem(value);item.setToolTip(value);self.edge_table.setItem(r,c,item)
            tiles=record.get('tiles',[])
            if len(tiles)>max(edge['i'],edge['j']):self.edge_table.item(r,0).setToolTip(str(tiles[edge['i']]['path'])+'\n↔\n'+str(tiles[edge['j']]['path']))
        for c in (4,5):self.edge_table.horizontalHeaderItem(c).setToolTip(f"物理单位：{record['unit']}；完整精度见运行记录。")
        self.report.setPlainText(json.dumps(record,ensure_ascii=False,indent=2,default=str))

    def open_result(self):
        if self.result is not None and not self.host.busy:self.host.load_path(self.result['project'])

    def reject(self):
        if self.running or self.host.busy:return
        self._release_staged();self.timer.stop();super().reject()

    def closeEvent(self,event):
        if self.running or self.host.busy:self.status.setText('任务运行中；请先取消并等待结束。');event.ignore();return
        self._release_staged();self.timer.stop()
        super().closeEvent(event)
