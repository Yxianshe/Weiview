"""Source-bound observation/lineage draft editor with explicit scene application."""
import copy
import threading
import time
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.tracking import tracking_graph as graph_ops
from weiview.tracking.tracking_io import load_tracks, save_tracks, track_export_paths
from weiview.tracking.tracking_workflow import dataset_context, validate_context, validate_geometry, bind_tracks
from weiview.measurements.statistics_model import StatisticsModel, StatisticsProxy
from weiview.app.widgets import ElidedHeading, SliceCanvas, composite_slice, heading, note, spin
from weiview.filaments.filament_slice import AXES, clipped_edges
from weiview.app.theme import TOKENS, theme_events
from weiview.app.screen_layout import fit_dialog_size
from weiview.filaments.filament_editor import GraphStatus, prepare_graph_dialog


def integer(value,low,high):
    field=QtWidgets.QSpinBox();field.setRange(low,high);field.setValue(value);field.setKeyboardTracking(False);return field


def group(title,layout):
    box=QtWidgets.QGroupBox(title);form=QtWidgets.QFormLayout(box);form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows);layout.addWidget(box);return form


class TrackTableModel(StatisticsModel):
    labels=dict(id='观察点 ID',track_id='轨迹段 ID',frame='T',start_frame='起始 T',end_frame='结束 T',length='观测数',duration='历时 / 帧',
        x='X',y='Y',z='Z',channel='通道',unit='单位',
        distance='路程',displacement='位移',speed='速度 / 帧',parent_track_id='母段 ID',child_track_id='女段 ID',lineage_id='谱系 ID',
        parent_observation_id='母点 ID',child_observation_id='女点 ID',daughter_count='女段数',point_index='原检测索引',missing='缺失帧',label_id='源标签 ID')
    def headerData(self,section,orientation,role=QtCore.Qt.DisplayRole):
        if orientation==QtCore.Qt.Horizontal and role==QtCore.Qt.DisplayRole:return self.labels.get(self.columns[section],self.columns[section])
        return super().headerData(section,orientation,role)
    def data(self,index,role=QtCore.Qt.DisplayRole):
        if index.isValid() and role==QtCore.Qt.TextAlignmentRole and isinstance(super().data(index,QtCore.Qt.UserRole),(int,float,np.number)):
            return int(QtCore.Qt.AlignRight|QtCore.Qt.AlignVCenter)
        if index.isValid() and role==QtCore.Qt.DisplayRole and self.columns[index.column()] in ('frame','start_frame','end_frame'):
            value=super().data(index,QtCore.Qt.UserRole);return str(value+1) if value is not None else ''
        return super().data(index,role)


class TrackEditor(QtWidgets.QDialog):
    def __init__(self,host,obj=None):
        super().__init__(host);self.host=host;self.obj=obj;self.dataset=host.dataset;self.channel=obj['channel'] if obj else max(0,host.channel_combo.currentIndex());self.spacing=np.asarray(self.dataset.spacing)
        self.binding=host.image_processing_binding();self.bound_context=dataset_context(self.dataset,self.channel)
        self.bound_time=(self.dataset.frame_times,self.dataset.time_origin)
        self.base_result=obj['result'] if obj else None;initial=self.base_result if obj else dict(rows=[],points=[],edges=[])
        self.draft=bind_tracks(initial,self.context());self.applied_draft=self.draft
        self.history=[];self.redo_history=[];self.dirty=False;self.running=False;self.closed=False;self.loading=True
        self.cancel_event=threading.Event();self.current_id=None;self.visible=np.empty(0,np.intp)
        self._observation_selection_before_reset=None
        self.scene_selection_level=None;self.scene_selection_ids=()
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose);self.setWindowModality(QtCore.Qt.WindowModal);self.setWindowTitle('Tracks · 观察点、连接与谱系编辑');self.resize(1200,850);self.setMinimumSize(730,520)
        outer=QtWidgets.QVBoxLayout(self);outer.addWidget(heading('Tracks · 检查观察点 → 修正连接 → 应用场景'))
        outer.addWidget(note(f'{obj["name"] if obj else "新建手工追踪"} · 通道 {self.channel+1} · {self.dataset.unit}。T 从1起显示；ID稳定，数组行号不代表ID。分裂是待核对的候选关系。'))
        split=QtWidgets.QSplitter();outer.addWidget(split,1);scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(260)
        self.controls=QtWidgets.QWidget();left=QtWidgets.QVBoxLayout(self.controls);left.setContentsMargins(2,0,8,4);left.setSpacing(8);scroll.setWidget(self.controls)
        form=group('01 · 观察点与位置修正',left);self.current=QtWidgets.QLineEdit();self.current.setPlaceholderText('观察点 ID');form.addRow('当前点 ID',self.current)
        choose=QtWidgets.QPushButton('定位此 ID');choose.clicked.connect(self.select_current);form.addRow(choose)
        self.current.returnPressed.connect(self.select_current)
        self.edit_frame=integer(host.current_frame+1,1,self.dataset.n_frames);form.addRow('编辑时间 T',self.edit_frame);self.coordinates=[]
        for axis,extent in zip('XYZ',(np.asarray(self.dataset.shape[-3:][::-1])-1)*self.spacing):
            field=spin(0,0,float(extent),9);self.coordinates.append(field);form.addRow(axis+' / '+self.dataset.unit,field)
        row=QtWidgets.QHBoxLayout();self.move_button=QtWidgets.QPushButton('更新位置 / T');self.move_button.clicked.connect(self.move);row.addWidget(self.move_button)
        self.add_button=QtWidgets.QPushButton('新增观察点');self.add_button.clicked.connect(self.add);row.addWidget(self.add_button);form.addRow(row)
        self.remove_button=QtWidgets.QPushButton('删除选中观察点');self.remove_button.clicked.connect(self.remove);form.addRow(self.remove_button)
        form.addRow(note('新增点保持独立；删除不跨点补连。移动原标签中心只修正坐标，保留源标签记录，不移动分割标签。'))
        form=group('02 · 连接与分裂',left);self.source_id=QtWidgets.QLineEdit();self.target_id=QtWidgets.QLineEdit()
        self.point_assignment_buttons=[]
        for title,field,action in (('起点 ID',self.source_id,'作为起点'),('终点 ID',self.target_id,'作为终点')):
            form.addRow(title,field);button=QtWidgets.QPushButton('当前点'+action)
            button.clicked.connect(lambda _,f=field:f.setText(str(self.current_id)))
            form.addRow(button);self.point_assignment_buttons.append(button)
        self.link_button=QtWidgets.QPushButton('连接（不替换已有连接）');self.link_button.clicked.connect(lambda:self.link(False));form.addRow(self.link_button)
        self.division_button=QtWidgets.QPushButton('添加第二女点 / 分裂');self.division_button.clicked.connect(lambda:self.link(True));form.addRow(self.division_button)
        self.merge_button=QtWidgets.QPushButton('添加汇合 / 分叉连接');self.merge_button.clicked.connect(lambda:self.link(True,merge=True));form.addRow(self.merge_button)
        self.merge_button.setToolTip('明确采用网络拓扑，可同时添加后继和前驱；保留已有连接，不推定真实细胞融合。')
        self.unlink_button=QtWidgets.QPushButton('断开指定连接');self.unlink_button.clicked.connect(self.unlink);form.addRow(self.unlink_button)
        form.addRow(note('只允许时间向前。普通树每点最多一个前驱、两个后继；“汇合 / 分叉”明确转为网络规则。已有连接保留，不自动抢占。'))
        form=group('03 · 轨迹段筛选',left);self.min_observations=integer(1,1,100000000);self.min_duration=integer(0,0,100000000)
        form.addRow('最少观测数',self.min_observations);form.addRow('最短历时 / 帧',self.min_duration)
        self.filter_button=QtWidgets.QPushButton('按两个条件保留轨迹段');self.filter_button.clicked.connect(self.filter_segments);form.addRow(self.filter_button)
        form.addRow(note('历时 = 结束T − 起始T，区别于观测数。筛选后按剩余连接重建谱系，不补点或重新关联。'))
        form=group('04 · 三维显示与文件',left);self.color_by=QtWidgets.QComboBox()
        for label,key in (('按轨迹段','track'),('按谱系 / 连通组','lineage'),('按连接类型','type'),('统一颜色','uniform')):self.color_by.addItem(label,key)
        form.addRow('三维着色',self.color_by);self.show_points=QtWidgets.QCheckBox('显示观察点');self.show_links=QtWidgets.QCheckBox('显示连续连接');self.show_divisions=QtWidgets.QCheckBox('显示分裂连接')
        for field in (self.show_points,self.show_links,self.show_divisions):field.setChecked(True);form.addRow(field)
        self.show_merges=QtWidgets.QCheckBox('显示汇合连接');self.show_merges.setChecked(True);form.addRow(self.show_merges)
        for text,fn in (('导出轨迹图 / CSV…',self.export_dialog),('导入轨迹图…',self.import_dialog)):
            button=QtWidgets.QPushButton(text);button.clicked.connect(fn);form.addRow(button)
        from weiview.app.workbench_ui import section_navigation
        section_navigation(split, scroll, ('观察点', '连接与分裂', '筛选', '显示与文件'))
        left.addStretch();right_widget=QtWidgets.QWidget();right=QtWidgets.QVBoxLayout(right_widget);right.setContentsMargins(6,0,0,0)
        self.content_scroll=QtWidgets.QScrollArea();self.content_scroll.setWidgetResizable(True);self.content_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.content_scroll.setMinimumWidth(0);self.content_scroll.setWidget(right_widget);split.addWidget(self.content_scroll)
        nav=QtWidgets.QHBoxLayout();self.time=integer(host.current_frame+1,1,self.dataset.n_frames);self.plane=QtWidgets.QComboBox();self.plane.addItems(list(AXES));self.index=integer(host.sections.indices[2],0,self.dataset.shape[-3]-1)
        for title,field in (('T',self.time),('平面',self.plane),('切片',self.index)):nav.addWidget(QtWidgets.QLabel(title));nav.addWidget(field)
        self.fit_button=QtWidgets.QPushButton('适应');self.fit_button.clicked.connect(self.fit_views);nav.addWidget(self.fit_button);right.addLayout(nav)
        self.views=QtWidgets.QTabWidget();self.canvas=SliceCanvas('XY');self.views.addTab(self.canvas,'切片选择 / 坐标')
        from weiview.tracking.track_timeline import TrackTimeline
        self.timeline=TrackTimeline();self.views.addTab(self.timeline,'时间与谱系');right.addWidget(self.views,3)
        self.line_item=self.canvas.scene_.addPath(QtGui.QPainterPath());self.point_items=[self.canvas.scene_.addPath(QtGui.QPainterPath()) for _ in range(2)]
        self.line_item.setZValue(1)
        for layer,item in enumerate(self.point_items,2):item.setZValue(layer)
        self.info=ElidedHeading('');self.info.setProperty('muted',True);right.addWidget(self.info)
        self.tables=QtWidgets.QTabWidget();self.models={};self.proxies={};self.table_views={};self.queries={}
        for key,title in (('rows','观察点'),('summary','轨迹段'),('lineage','母女关系')):
            page=QtWidgets.QWidget();layout=QtWidgets.QVBoxLayout(page);layout.setContentsMargins(0,0,0,0);query=QtWidgets.QLineEdit();query.setPlaceholderText('筛选当前表（不删除数据）');layout.addWidget(query)
            query.setClearButtonEnabled(True)
            model=TrackTableModel(self);proxy=StatisticsProxy(self);proxy.setSourceModel(model);query.textChanged.connect(proxy.set_query)
            table=QtWidgets.QTableView();table.setModel(proxy);table.setSortingEnabled(True);table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows);table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
            table.setAlternatingRowColors(True);table.setShowGrid(False);table.verticalHeader().hide();table.horizontalHeader().setDefaultSectionSize(105);layout.addWidget(table)
            selection=table.selectionModel()
            if key=='rows':
                selection.currentRowChanged.connect(self.observation_selection_changed)
                selection.selectionChanged.connect(self.observation_selection_changed)
                proxy.modelAboutToBeReset.connect(self.remember_observation_selection)
                proxy.modelReset.connect(self.restore_observation_selection)
            else:
                selection.currentRowChanged.connect(lambda index,previous,k=key:self.table_clicked(k,index))
            self.queries[key]=query
            self.models[key]=model;self.proxies[key]=proxy;self.table_views[key]=table;self.tables.addTab(page,title)
        right.addWidget(self.tables,2);split.setSizes([320,850]);split.setStretchFactor(1,1)
        self.views.setMinimumHeight(224)
        self.views.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Ignored)
        # The filter, tab bar and headers must leave two complete data rows.
        row_height=next(iter(self.table_views.values())).verticalHeader().defaultSectionSize()
        self.tables.setMinimumHeight(2*row_height+135)
        self.tables.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Ignored)
        self.status=GraphStatus('图草稿与场景分开；检查后应用。');outer.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout()
        self.undo_button=QtWidgets.QPushButton('撤销草稿')
        self.redo_button=QtWidgets.QPushButton('重做草稿')
        self.undo_action=self.draft_action(self.undo_button,['Ctrl+Z'],self.undo)
        self.redo_action=self.draft_action(self.redo_button,['Ctrl+Y','Ctrl+Shift+Z'],self.redo)
        footer.addWidget(self.undo_button);footer.addWidget(self.redo_button)
        self.undo_scene_button=QtWidgets.QPushButton('撤销场景编辑');self.undo_scene_button.clicked.connect(self.undo_scene);footer.addWidget(self.undo_scene_button)
        self.cancel_button=QtWidgets.QPushButton('取消计算');self.cancel_button.clicked.connect(self.cancel);footer.addWidget(self.cancel_button);footer.addStretch()
        self.apply_button=QtWidgets.QPushButton('应用到场景');self.apply_button.setProperty('role','primary');self.apply_button.clicked.connect(self.apply);footer.addWidget(self.apply_button)
        self.close_button=QtWidgets.QPushButton('关闭');self.close_button.clicked.connect(lambda:self.done(self.Rejected));footer.addWidget(self.close_button);outer.addLayout(footer)
        self.time.valueChanged.connect(self.refresh_image);self.index.valueChanged.connect(self.refresh_image);self.plane.currentTextChanged.connect(self.plane_changed)
        self.canvas.clicked.connect(self.canvas_clicked);self.timeline.observationPicked.connect(self.select)
        self.color_by.currentIndexChanged.connect(self.style_changed)
        for field in (self.show_points,self.show_links,self.show_divisions,self.show_merges):field.toggled.connect(self.style_changed)
        theme_events().changed.connect(self.refresh_image)
        prepare_graph_dialog(self)
        for field,title in ((self.time,'预览时间 T'),(self.plane,'切片平面'),(self.index,'切片索引')):field.setAccessibleName(title)
        self.loading=False;self.restore_display();self.restore_editor_parameters();self.refresh();fit_dialog_size(self);self.fit_views()

    def context(self):return self.bound_context
    def source_valid(self):
        return (not self.closed and self.host.image_processing_current(self.binding)
                and dataset_context(self.dataset,self.channel)==self.bound_context
                and (self.dataset.frame_times,self.dataset.time_origin)==self.bound_time
                and (self.obj is None or (any(o is self.obj for o in self.host.objects)
                     and self.obj['result'] is self.base_result and self.obj['channel']==self.channel)))
    def display(self):
        result=dict(color_by=self.color_by.currentData(),show_points=self.show_points.isChecked(),show_links=self.show_links.isChecked(),show_divisions=self.show_divisions.isChecked())
        if self.draft['track_meta'].get('topology')=='overlap_network':result['show_merges']=self.show_merges.isChecked()
        return result
    def restore_display(self):
        self.loading=True;p=self.draft['track_meta'].get('display',{});self.color_by.setCurrentIndex(max(0,self.color_by.findData(p.get('color_by','track'))))
        for name in ('show_points','show_links','show_divisions'):getattr(self,name).setChecked(p.get(name,True))
        network=self.draft['track_meta'].get('topology')=='overlap_network'
        self.show_merges.setChecked(p.get('show_merges',True));self.show_merges.setVisible(network)
        self.division_button.setText('添加后继 / 分叉' if network else '添加第二女点 / 分裂')
        self.loading=False
    def restore_editor_parameters(self):
        filters=self.draft['track_meta'].get('editor_parameters',{})
        self.min_observations.setValue(filters.get('min_observations',1));self.min_duration.setValue(filters.get('min_duration',0))
    def persisted_graph(self):
        result=bind_tracks(self.draft,self.context());result['track_meta']['display']=self.display();result['track_meta']['editor_parameters']=dict(min_observations=self.min_observations.value(),min_duration=self.min_duration.value());return result

    def draft_action(self,button,shortcuts,callback):
        action=QtWidgets.QAction(button.text(),self)
        action.setShortcutContext(QtCore.Qt.WidgetWithChildrenShortcut)
        action.setShortcuts(shortcuts)
        action.triggered.connect(callback)
        self.addAction(action)
        button.clicked.connect(action.trigger)
        button.setToolTip(' / '.join(shortcuts))
        return action

    def draft_state(self):
        return self.draft,self.selected_ids(),self.current_id

    def remember_draft(self):
        self.history.append(self.draft_state())
        del self.history[:-2]
        self.redo_history.clear()

    def refresh(self,selection=None):
        if self.closed:return
        selected,current=(self.selected_ids(),self.current_id) if selection is None else selection
        rows=self.draft['rows'];self.row_lookup={r['id']:i for i,r in enumerate(rows)};self.frame_rows={};self.frame_edges={};self.first_by_track={}
        for i,row in enumerate(rows):
            self.frame_rows.setdefault(row['frame'],[]).append(i);tid=row['track_id'];first=self.first_by_track.get(tid)
            if first is None or (row['frame'],row['id'])<(rows[first]['frame'],rows[first]['id']):self.first_by_track[tid]=i
        for i,(a,b) in enumerate(self.draft['edges']):
            self.frame_edges.setdefault(rows[a]['frame'],[]).append(i);self.frame_edges.setdefault(rows[b]['frame'],[]).append(i)
        for key,model in self.models.items():
            with QtCore.QSignalBlocker(self.table_views[key].selectionModel()):model.set_rows(self.draft[key])
        self.timeline.set_graph(self.draft)
        self.select_observation_rows(selected,current,reveal=False)
        self.observation_selection_changed(reposition=True);self.set_task_enabled(not self.host.busy)
    def refresh_image(self,*_):
        if self.loading or self.closed:return
        plane=self.plane.currentText();u,v,normal=AXES[plane];frame=self.time.value()-1;index=self.index.value();volume=self.dataset.volume(frame,self.channel)
        image=volume[index] if plane=='XY' else volume[:,index,:] if plane=='XZ' else volume[:,:,index]
        state=dict(self.host.channels[self.channel],visible=True)
        image_key=(plane,frame,index,tuple(state['color']),*(state.get(k) for k in ('low','high','gamma','opacity')))
        if getattr(self,'image_key',None)!=image_key:
            self.canvas.set_image(composite_slice([image],[state]),self.spacing[[u,v]],(-100,-100),self.dataset.unit);self.image_key=image_key
            for item in self.canvas.crosshair:item.hide()
        rows=self.draft['rows'];points=self.draft['points'];current_rows=np.asarray(self.frame_rows.get(frame,[]),dtype=np.intp)
        self.visible=current_rows[np.abs(points[current_rows,normal]-index*self.spacing[normal])<=self.spacing[normal]*.501]
        lines=self.draft['edges'][np.asarray(self.frame_edges.get(frame,[]),dtype=np.intp)]
        clipped,_=clipped_edges(points,lines,plane,index,self.spacing);path=QtGui.QPainterPath()
        for first,last in clipped:
            path.moveTo(float(first[0]+self.spacing[u]*.5),float(first[1]+self.spacing[v]*.5));path.lineTo(float(last[0]+self.spacing[u]*.5),float(last[1]+self.spacing[v]*.5))
        pen=QtGui.QPen(QtGui.QColor(TOKENS['muted']),1.4);pen.setCosmetic(True);self.line_item.setPen(pen);self.line_item.setPath(path)
        paths=[QtGui.QPainterPath(),QtGui.QPainterPath()];radius=4/max(abs(self.canvas.transform().m11()),1e-12);selected_ids=set(self.selected_ids())
        for i in self.visible:
            point=points[i,[u,v]]+self.spacing[[u,v]]*.5;selected=int(rows[i]['id'] in selected_ids);paths[selected].addEllipse(QtCore.QPointF(*map(float,point)),radius*(1.4 if selected else 1),radius*(1.4 if selected else 1))
        for item,path,color in zip(self.point_items,paths,(state['color'],None)):
            qcolor=QtGui.QColor.fromRgbF(*color) if color is not None else QtGui.QColor(TOKENS['science_interaction']);pen=QtGui.QPen(qcolor,1.8);pen.setCosmetic(True);item.setPen(pen);item.setPath(path)
        self.timeline.set_current_frame(frame)
        times=self.bound_time[0];time_label=f'T {frame+1}'
        if times is not None:time_label+=f' · {times[frame]:.6g} s'
        self.info.setText(f'{time_label} · {plane} {index} · 切面 {len(self.visible)} / 全部 {len(rows)} 点 · {len(self.draft["summary"])} 段 · {len(self.draft["lineage"])} 条母女关系')
    def plane_changed(self,*_):
        normal=AXES[self.plane.currentText()][2];self.index.setMaximum(self.dataset.shape[-3:][2-normal]-1);self.refresh_image();self.canvas.fit()
    def fit_views(self):self.canvas.fit();self.timeline.fit();self.refresh_image()

    def parsed_id(self,field):
        try:value=int(field.text().strip())
        except ValueError:raise ValueError('请输入明确的观察点 ID。')
        if value<=0:raise ValueError('观察点 ID 必须为正整数。')
        return value
    def select_current(self):
        try:self.select(self.parsed_id(self.current))
        except ValueError as exc:self.status.setText(str(exc))
    def select(self,identity):
        if self.running or self.closed:return
        if identity not in self.row_lookup:self.status.setText('此观察点 ID 不在当前草稿中。');return
        self.select_observation_rows((identity,),identity)
        self.observation_selection_changed(reposition=True)

    def position_on_observation(self,identity):
        found=self.row_lookup[identity]
        self.current_id=int(identity);row=self.draft['rows'][found];point=self.draft['points'][found];self.current.setText(str(identity));self.edit_frame.setValue(row['frame']+1)
        for field,value in zip(self.coordinates,point):field.setValue(float(value))
        normal=AXES[self.plane.currentText()][2]
        with QtCore.QSignalBlocker(self.time),QtCore.QSignalBlocker(self.index):
            self.time.setValue(row['frame']+1);self.index.setValue(int(np.floor(point[normal]/self.spacing[normal]+.5)))

    def select_observation_rows(self,identities,current,*,reveal=True):
        """Select visible stable IDs, optionally revealing an explicitly located point."""
        model=self.models['rows'];proxy=self.proxies['rows'];table=self.table_views['rows']
        source={identity:model.index(self.row_lookup[identity],0) for identity in identities if identity in self.row_lookup}
        selection=table.selectionModel()
        with QtCore.QSignalBlocker(selection):
            if reveal and any(not proxy.mapFromSource(index).isValid() for index in source.values()):
                self.queries['rows'].clear()
            chosen=QtCore.QItemSelection()
            visible={}
            for identity,index in source.items():
                cell=proxy.mapFromSource(index)
                if cell.isValid():
                    chosen.select(cell,cell);visible[identity]=cell
            current_index=visible.get(current,next(iter(visible.values()),QtCore.QModelIndex()))
            selection.select(chosen,QtCore.QItemSelectionModel.ClearAndSelect|QtCore.QItemSelectionModel.Rows)
            selection.setCurrentIndex(current_index,QtCore.QItemSelectionModel.NoUpdate)
        if current_index.isValid():table.scrollTo(current_index)

    def remember_observation_selection(self):
        if not self.table_views['rows'].selectionModel().signalsBlocked():
            self._observation_selection_before_reset=(self.selected_ids(),self.current_id)

    def restore_observation_selection(self):
        snapshot=self._observation_selection_before_reset
        if snapshot is None:return
        self._observation_selection_before_reset=None
        self.select_observation_rows(*snapshot,reveal=False)
        self.observation_selection_changed()

    def observation_selection_changed(self,*_,reposition=False):
        if self._observation_selection_before_reset is not None:return
        selected=self.selected_ids()
        view=self.table_views['rows']
        source=self.proxies['rows'].mapToSource(view.currentIndex())
        current=self.models['rows'].row_record(source.row()).get('id') if source.isValid() else None
        if current not in selected:
            current=self.current_id if self.current_id in selected else next(iter(selected),None)
        if current is None and self.current_id is not None:
            self.current_id=None;self.current.clear()
        elif current is not None and (reposition or current!=self.current_id):
            self.position_on_observation(current)
        self.move_button.setEnabled(current is not None)
        self.remove_button.setEnabled(bool(selected))
        self.remove_button.setText(f'删除选中观察点（{len(selected)}）' if selected else '删除选中观察点')
        for button in self.point_assignment_buttons:button.setEnabled(current is not None)
        self.timeline.set_selected_ids(selected);self.refresh_image()

    def select_from_scene(self,level,ids):
        """Expand scene IDs into a complete observation selection, UI only."""
        if self.closed or self.running or self.host.busy:
            self.status.setText('追踪编辑器已关闭或正在计算，无法接收场景选择。');return False
        if self.obj is None or not self.source_valid():
            self.status.setText('场景对象或源数据已改变，请重新打开追踪编辑。');return False
        from weiview.scene.graph_selection import GraphSelectionIndex
        index=getattr(self,'_scene_selection_index',None)
        if index is None or index.result is not self.draft:
            index=GraphSelectionIndex('tracks',self.draft);self._scene_selection_index=index
        try:
            requested=tuple(ids)
            if not requested:raise ValueError('场景选择为空。')
            members=index.members(level,requested)
        except (TypeError,ValueError) as exc:
            self.status.setText(f'无法定位场景选择：{exc}');return False
        identities=tuple(dict.fromkeys(map(int,requested)));observations=members['node_ids']
        first=identities[0] if level=='observation' else min(observations,key=lambda identity:(self.draft['rows'][self.row_lookup[identity]]['frame'],identity))
        self.scene_selection_level=level;self.scene_selection_ids=identities
        self.tables.setCurrentIndex(0)
        self.select_observation_rows(observations,first);self.observation_selection_changed(reposition=True)
        label='观察点' if level=='observation' else '轨迹'
        self.status.setText(f'场景选择 · {label} ID {", ".join(map(str,identities))} · {len(observations)} 观察点；草稿未修改。')
        return True
    def table_clicked(self,key,index):
        if not index.isValid():return
        row=self.models[key].row_record(self.proxies[key].mapToSource(index).row())
        if key=='lineage':self.select(row['child_observation_id'])
        else:
            first=self.first_by_track.get(row['track_id'])
            if first is not None:self.select(self.draft['rows'][first]['id'])
    def canvas_clicked(self,x,y):
        if self.running or not len(self.visible):return
        u,v,_=AXES[self.plane.currentText()];point=np.array([(x-.5)*self.spacing[u],(y-.5)*self.spacing[v]])
        distances=np.linalg.norm(self.draft['points'][self.visible][:,[u,v]]-point,axis=1);i=int(np.argmin(distances));tolerance=8/max(abs(self.canvas.transform().m11()),1e-12)
        if distances[i]<=tolerance:self.select(self.draft['rows'][int(self.visible[i])]['id'])
    def selected_ids(self):
        table=self.table_views['rows'];model=self.models['rows'];proxy=self.proxies['rows']
        return [model.row_record(proxy.mapToSource(index).row())['id'] for index in table.selectionModel().selectedRows()]

    def job(self,title,calculate,*,changed=False,accepted=None):
        if self.running or self.host.busy:return
        if not self.source_valid():self.status.setText('场景对象或源数据已改变，请重新打开追踪编辑。');return
        self.running=True;self.cancel_event.clear();event=self.cancel_event;prior=self.draft;self.set_task_enabled(False);self.status.setText(title+'…')
        def work():
            start=time.perf_counter()
            try:
                if event.is_set():raise InterruptedError('已取消。')
                value=calculate()
                if event.is_set():raise InterruptedError('已取消。')
                return value,None,time.perf_counter()-start
            except Exception as exc:return None,str(exc),time.perf_counter()-start
        def done(payload):
            self.running=False
            if self.closed:return
            value,error,seconds=payload
            if event.is_set() or error:self.status.setText('计算已取消，草稿未改变。' if event.is_set() else error)
            elif not self.source_valid() or (changed and self.draft is not prior):self.status.setText('源对象或草稿已改变，结果已丢弃。')
            else:
                if changed:
                    self.remember_draft();self.draft=value;self.dirty=True;self.restore_display();self.refresh()
                if accepted:accepted(value)
                self.status.setText(f'{title} · {seconds*1000:.1f} ms'+(' · 草稿，尚未应用' if changed else ''))
            self.set_task_enabled(True)
        if not self.host.run_job(title,work,done,on_finished=self.finish_job):self.job_not_started()

    def finish_job(self):
        if self.closed:return
        self.running=False;self.set_task_enabled(not self.host.busy)

    def job_not_started(self):
        self.finish_job()
        self.status.setText('当前任务尚未结束，稍后可重试。')
    def edit(self,title,operation):
        prior=self.draft;context=self.context()
        def calculate():
            result=operation(prior);validate_geometry(result,context);return result
        self.job(title,calculate,changed=True)
    def link(self,division=False,*,merge=False):
        try:a,b=self.parsed_id(self.source_id),self.parsed_id(self.target_id)
        except ValueError as exc:self.status.setText(str(exc));return
        self.edit('添加汇合 / 分叉连接' if merge else '添加分裂连接' if division else '连接观察点',lambda graph:graph_ops.link_observations(graph,a,b,division=division,merge=merge))
    def unlink(self):
        try:a,b=self.parsed_id(self.source_id),self.parsed_id(self.target_id)
        except ValueError as exc:self.status.setText(str(exc));return
        self.edit('断开观察点',lambda graph:graph_ops.unlink_observations(graph,a,b))
    def point(self):return [field.value() for field in self.coordinates]
    def add(self):
        frame=self.edit_frame.value()-1;point=self.point();self.edit('新增观察点',lambda graph:graph_ops.add_observation(graph,frame,point))
    def move(self):
        if self.current_id is None:self.status.setText('请先选择观察点。');return
        identity=self.current_id;frame=self.edit_frame.value()-1;point=self.point();self.edit('修正观察位置 / 时间',lambda graph:graph_ops.move_observation(graph,identity,point,frame=frame))
    def remove(self):
        ids=self.selected_ids()
        if not ids:self.status.setText('请先选择需要删除的观察点。');return
        self.edit('删除观察点（不桥接）',lambda graph:graph_ops.delete_observations(graph,ids))
    def filter_segments(self):
        length,duration=self.min_observations.value(),self.min_duration.value()
        def operation(graph):
            result=graph_ops.filter_track_segments(graph,min_observations=length,min_duration=duration)
            result['track_meta']['editor_parameters']=dict(min_observations=length,min_duration=duration);return result
        self.edit('筛选轨迹段',operation)
    def style_changed(self,*_):
        if self.loading or self.running:return
        self.remember_draft()
        self.draft=dict(self.draft,track_meta=copy.deepcopy(self.draft['track_meta']))
        self.draft['track_meta']['display']=self.display();self.dirty=True;self.set_task_enabled(True)
    def undo(self):
        self.step_draft(self.history,self.redo_history,'已撤销上一步草稿。')
    def redo(self):
        self.step_draft(self.redo_history,self.history,'已重做上一步草稿。')
    def step_draft(self,source,destination,message):
        if self.running or self.host.busy or not source:return
        destination.append(self.draft_state())
        self.draft,identities,current=source.pop()
        self.dirty=self.draft is not self.applied_draft
        self.restore_display();self.restore_editor_parameters();self.refresh((identities,current))
        self.status.setText(message)
    def cancel(self):self.cancel_event.set()
    def apply(self):
        if self.running or self.host.busy or not self.dirty:return
        if not self.source_valid():self.status.setText('源对象已改变，请重新打开编辑器。');return
        result=self.persisted_graph();self.cancel_event=threading.Event();event=self.cancel_event;self.running=True;self.set_task_enabled(False)
        def accepted():
            self.running=False
            if self.closed:return
            self.base_result=self.obj['result'];self.draft=bind_tracks(self.base_result,self.context());self.applied_draft=self.draft
            self.history.clear();self.redo_history.clear();self.dirty=False;self.refresh();self.status.setText('已应用到场景。')
        def discarded():
            self.running=False
            if not self.closed:self.status.setText('已取消应用，草稿保留。' if event.is_set() else '源对象已改变，未应用草稿。');self.set_task_enabled(True)
        if self.obj is None:
            result['track_meta']['creation']='manual'
            self.obj=self.host.accept_result('tracks',result,self.channel,-1,{},name='手工追踪',allow_empty=True);accepted()
        elif not self.host.run_object_operation(self.obj,'应用追踪草稿',lambda:result,on_done=accepted,
                                                on_discard=discarded,cancel_event=event,on_finished=self.finish_job):
            self.job_not_started()
    def undo_scene(self):
        if self.running or self.host.busy:return
        if self.obj is None:return
        if self.dirty:self.status.setText('请先应用或撤销当前草稿，再撤销场景操作。');return
        if not self.source_valid() or not self.host.object_history.get(self.obj['id']):return
        self.host.undo_object(self.obj);self.base_result=self.obj['result'];self.draft=bind_tracks(self.base_result,self.context())
        self.applied_draft=self.draft;self.history.clear();self.redo_history.clear();self.restore_display();self.restore_editor_parameters();self.refresh()
        self.status.setText('已撤销场景编辑，轨迹与统计已恢复。')
    def export_to(self,path):
        from weiview.app.save_paths import save_error
        result=self.persisted_graph();context=self.context()
        def write():
            try:return save_tracks(path,result,context)
            except OSError as error:raise OSError(save_error(path,error)) from error
        def saved(files):self.host.settings.setValue('last_save_directory',str(files[0].parent))
        self.job('导出轨迹图与统计',write,accepted=saved)
    def import_from(self,path):
        context=self.context()
        def calculate():
            payload=load_tracks(path);validate_context(payload['context'],context);return bind_tracks(payload['result'],context)
        self.job('导入轨迹图',calculate,changed=True,accepted=lambda _:self.restore_editor_parameters())
    def export_dialog(self):
        from weiview.app.save_paths import choose_save_path
        path=choose_save_path(self,'导出轨迹图与 CSV',self.host.save_destination('tracks.npz'),
                              '轨迹图 (*.npz)','.npz',('.npz',))
        if not path:return
        companions=[file.name for file in track_export_paths(path)[1:] if file.exists()]
        if companions and QtWidgets.QMessageBox.question(self,'覆盖轨迹配套文件',
                '以下配套文件已存在。是否覆盖？\n'+'\n'.join(companions),
                QtWidgets.QMessageBox.Yes|QtWidgets.QMessageBox.No,QtWidgets.QMessageBox.No)!=QtWidgets.QMessageBox.Yes:return
        self.export_to(path)
    def import_dialog(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入轨迹图','','轨迹图 (*.npz)')
        if path:self.import_from(path)
    def set_task_enabled(self,enabled):
        idle=enabled and not self.running and not self.closed;self.controls.setEnabled(idle);self.apply_button.setEnabled(idle and self.dirty);self.close_button.setEnabled(idle);self.cancel_button.setEnabled(self.running)
        for button,action,entries in ((self.undo_button,self.undo_action,self.history),
                                     (self.redo_button,self.redo_action,self.redo_history)):
            button.setEnabled(idle and bool(entries));action.setEnabled(button.isEnabled())
        self.undo_scene_button.setEnabled(bool(idle and not self.dirty and self.obj and self.host.object_history.get(self.obj['id'])))
        self.close_button.setText('放弃草稿' if self.dirty else '关闭');self.cancel_button.setVisible(self.running)
        self.views.setEnabled(idle);self.tables.setEnabled(idle)
        for field in (self.time,self.plane,self.index,self.fit_button):field.setEnabled(idle)
    def done(self,value):
        if self.running or self.host.busy:return
        self.closed=True;super().done(value)
    def approve_close(self):
        if self.running:
            self.cancel()
            return False
        if self.host.busy:return False
        if not self.dirty:return True
        prompt=QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning,'放弃轨迹草稿？',
                                    '轨迹草稿有未应用的修改。关闭后会丢失这些修改。',parent=self)
        keep=prompt.addButton('继续编辑',QtWidgets.QMessageBox.RejectRole)
        discard=prompt.addButton('放弃草稿',QtWidgets.QMessageBox.DestructiveRole)
        prompt.setDefaultButton(keep)
        prompt.setEscapeButton(keep)
        prompt.exec_()
        confirmed=prompt.clickedButton() is discard
        prompt.deleteLater()
        return confirmed
    def reject(self):
        if self.approve_close():self.done(self.Rejected)
    def closeEvent(self,event):
        if self.approve_close():self.done(self.Rejected);event.accept()
        else:event.ignore()
    def discard(self):self.cancel();self.closed=True;QtWidgets.QDialog.done(self,QtWidgets.QDialog.Rejected)
