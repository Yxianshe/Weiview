"""Independent spine-head source, prepared connections and explicit draft apply."""
import copy
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.filaments.filament_editor import Number, NUMBER_MAX, POSITIVE_MIN, integer, combo, group, GraphStatisticsModel, GraphStatus, prepare_graph_dialog
from weiview.filaments.filament_seed_editor import SeedTableModel, updated
from weiview.filaments.filament_slice import AXES, clipped_edges
from weiview.app.widgets import SliceCanvas, composite_slice, heading, note
from weiview.app.screen_layout import fit_dialog_size

HEAD_FIELDS=('seed_points','seed_radii','seed_ids','seed_scores','seed_manual','seed_labels','seed_predictions','seed_features')
STATUS={0:'未准备',1:'可加入',2:'附近无主干',3:'超过最大长度',4:'无可用路径',5:'已加入'}


class SpineTableModel(SeedTableModel):
    columns=('id','label','prediction','path_status','path_length','root_edge_id','x','y','z','score','radius','manual',
        'raw_intensity','response','diameter','local_mean','local_std','gradient_magnitude')
    def set_graph(self,graph):
        self.spines=graph
        super().set_graph({key:graph['spine_'+key] for key in HEAD_FIELDS if 'spine_'+key in graph})
    def data(self,index,role=QtCore.Qt.DisplayRole):
        if not index.isValid() or role not in (QtCore.Qt.DisplayRole,QtCore.Qt.UserRole):return None
        key=self.columns[index.column()];r=index.row()
        if key not in ('path_status','path_length','root_edge_id'):return super().data(index,role)
        value=self.spines[{'path_status':'spine_status','path_length':'spine_lengths','root_edge_id':'spine_root_edge_ids'}[key]][r].item()
        if role==QtCore.Qt.UserRole:return value
        if key=='path_status':
            if value==4 and self.spines['filament_meta']['spines'].get('failures',{}).get(str(int(self.spines['spine_seed_ids'][r])))=='budget':return '超出搜索上限'
            return '需更新连接' if value==1 and self.spines['filament_meta']['spines'].get('stale',False) else STATUS.get(value,str(value))
        if key=='path_length':return '—' if value<0 else f'{value:.6g}'
        return str(value) if value else '—'
    def headerData(self,section,orientation,role=QtCore.Qt.DisplayRole):
        if role==QtCore.Qt.DisplayRole and orientation==QtCore.Qt.Horizontal:
            key=self.columns[section];return dict(path_status='连接状态',path_length='路径长度',root_edge_id='主干边 ID').get(key,GraphStatisticsModel.labels.get(key,key))
        return super().headerData(section,orientation,role)


class FilamentSpineEditor(QtWidgets.QDialog):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.loading=True;self.closed=False
        self._image_state=None;self._image_source=None
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose);self.setWindowModality(QtCore.Qt.WindowModal)
        self.setWindowTitle('Filaments · 棘突候选与连接');self.resize(1180,820);self.setMinimumSize(730,510)
        outer=QtWidgets.QVBoxLayout(self);outer.addWidget(heading('Spines · 独立来源 → 连接检查 → 分类 → 加入草稿'))
        outer.addWidget(note(f'T {owner.frame+1} · {owner.dataset.unit}。候选/路径与主干分别记录来源；应用主编辑器后才更新场景。'))
        split=QtWidgets.QSplitter();outer.addWidget(split,1);scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(270)
        self.controls=QtWidgets.QWidget();left=QtWidgets.QVBoxLayout(self.controls);left.setContentsMargins(2,0,8,4);left.setSpacing(8);scroll.setWidget(self.controls);split.addWidget(scroll)
        form=group('01 · 棘突来源与尺寸',left);names=owner.dataset.channel_names;scale=float(min(owner.spacing))
        self.channel=combo([(f'{c+1} · {names[c] if names else "通道"}',c) for c in range(owner.dataset.n_channels)]);self.channel.setCurrentIndex(owner.channel)
        self.diameter=Number(2*scale,POSITIVE_MIN);self.threshold=Number(owner.threshold.value(),-NUMBER_MAX)
        self.max_length=Number(10*scale,POSITIVE_MIN);self.separation=Number(scale,POSITIVE_MIN);self.max_candidates=integer(1000,1,100000)
        self.branched=QtWidgets.QCheckBox('允许多头 / 共享棘突颈部')
        for title,field in (('棘突源通道',self.channel),('最细头部直径',self.diameter),('原始强度 >',self.threshold),('最大路径长度',self.max_length),('候选点间距',self.separation),('候选数上限',self.max_candidates)):form.addRow(title,field)
        self.measure_diameter=QtWidgets.QCheckBox('画布直径测量 · Ctrl滚轮');form.addRow(self.measure_diameter)
        self.measure_length=QtWidgets.QCheckBox('切片量取最大长度');form.addRow(self.measure_length)
        self.measured_length=note('');self.measured_length.setTextFormat(QtCore.Qt.PlainText);form.addRow(self.measured_length)
        self.use_measured_length=QtWidgets.QPushButton('采用本切片最长值');form.addRow(self.use_measured_length)
        form.addRow(self.branched);self.detect_button=QtWidgets.QPushButton('检测头部并计算连接');self.detect_button.setProperty('role','run');self.detect_button.clicked.connect(self.detect);form.addRow(self.detect_button)
        form.addRow(note('独立 LoG 候选与三维路径，不保证真实棘突。最大长度按实际物理折线；根连接主干线段，必要时插入节点。'))
        form=group('02 · 连接与人工补点',left)
        self.weight=Number(8);self.max_expansions=integer(200000,1,100000000);self.strict=QtWidgets.QCheckBox('路径只穿过高于原始阈值的体素')
        self.use_roi=QtWidgets.QCheckBox('使用主编辑器的 ROI 范围');self.response=Number(0)
        for title,field in (('强度代价权重',self.weight),('每条搜索上限',self.max_expansions),('候选响应显示 ≥',self.response)):form.addRow(title,field)
        form.addRow(self.strict);form.addRow(self.use_roi)
        self.prepare_button=QtWidgets.QPushButton('更新现有候选的连接');self.prepare_button.clicked.connect(self.prepare);form.addRow(self.prepare_button)
        self.click_mode=combo([('选择头部','select'),('手动补充头部','add')]);form.addRow('切片点击',self.click_mode)
        self.ids=QtWidgets.QLineEdit();self.ids.setPlaceholderText('稳定头部 ID，逗号或空格分隔');form.addRow('已选 ID',self.ids)
        self.gesture_radius=integer(24,4,128);form.addRow('拖选半径 · 像素',self.gesture_radius)
        form.addRow(note('预览／表格内 K＝Keep、D＝Discard。Ctrl＋左键拖选；Shift＋左键补头部。输入框不执行快捷命令。'))
        remove=QtWidgets.QPushButton('删除所选候选');remove.clicked.connect(self.remove);form.addRow(remove)
        form.addRow(note('主干图改变后连接会过期，需要更新。失败候选保留状态，不猜测连接。独立通道缺少颈部信号时，严格阈值可能无路径。'))
        form=group('03 · Keep / Discard 与加入',left);row=QtWidgets.QHBoxLayout()
        for title,value in (('Keep',1),('Discard',2),('清除标注',0)):
            b=QtWidgets.QPushButton(title);b.clicked.connect(lambda _=False,v=value:self.label(v));row.addWidget(b)
        form.addRow(row);self.depth=integer(5,1,20);self.probability=Number(.5,0,1)
        form.addRow('树最大深度',self.depth);form.addRow('Keep 评分 ≥',self.probability)
        self.only_kept=QtWidgets.QCheckBox('仅显示有效 Keep');form.addRow(self.only_kept)
        self.train_button=QtWidgets.QPushButton('Train / Predict · 棘突头部');self.train_button.setProperty('role','run');self.train_button.clicked.connect(self.train);form.addRow(self.train_button)
        reuse=QtWidgets.QPushButton('使用已存棘突模型预测');reuse.clicked.connect(self.predict_stored);form.addRow(reuse)
        self.model_info=note('至少各标注一个 Keep/Discard；评分不是准确率。');form.addRow(self.model_info)
        select=QtWidgets.QPushButton('选择当前可加入的 Keep');select.clicked.connect(self.select_ready);form.addRow(select)
        self.append_button=QtWidgets.QPushButton('所选 Keep 加入图草稿');self.append_button.setProperty('role','primary');self.append_button.clicked.connect(self.append_selected);form.addRow(self.append_button)
        form.addRow(note('多头选项只共享同一主干根的公共路径前缀。保留主干半径；新棘突半径为设置直径的一半，并非自动亚体素管径。'))
        left.addStretch();panel=QtWidgets.QWidget();self.preview_panel=panel;right=QtWidgets.QVBoxLayout(panel);right.setContentsMargins(6,0,0,0);split.addWidget(panel)
        row=QtWidgets.QHBoxLayout();self.plane=combo([(p,p) for p in AXES]);self.index=integer(0);row.addWidget(self.plane);row.addWidget(self.index)
        fit=QtWidgets.QPushButton('适应');fit.clicked.connect(lambda:self.canvas.fit());row.addWidget(fit);right.addLayout(row)
        self.canvas=SliceCanvas('XY');self.canvas.clicked.connect(self.pick);right.addWidget(self.canvas,3)
        self.overlays=[self.canvas.scene_.addPath(QtGui.QPainterPath()) for _ in range(5)]
        for i,item in enumerate(self.overlays):item.setZValue(3+i)
        from weiview.analysis.candidate_preview import CandidatePreview
        self.preview_geometry=CandidatePreview(self,'spine')
        self.slider=QtWidgets.QSlider(QtCore.Qt.Horizontal);right.addWidget(self.slider);self.counts=note('先准备 Segment 主干，再检测头部。');right.addWidget(self.counts)
        self.table=QtWidgets.QTableView();self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows);self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection);self.table.setAlternatingRowColors(True)
        self.model=SpineTableModel(self);self.model.set_graph(owner.draft);self.table.setModel(self.model);self.table.horizontalHeader().setDefaultSectionSize(110)
        right.addWidget(self.table,2);self.table.selectionModel().selectionChanged.connect(self.selection_changed);self.table.clicked.connect(self.table_clicked)
        split.setSizes([340,820]);split.setStretchFactor(1,1);self.status=GraphStatus('结果保存在主编辑器草稿。');outer.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();self.undo_button=QtWidgets.QPushButton('撤销草稿');self.undo_button.clicked.connect(owner.undo);footer.addWidget(self.undo_button)
        self.cancel_button=QtWidgets.QPushButton('取消计算');self.cancel_button.clicked.connect(owner.cancel);footer.addWidget(self.cancel_button);footer.addStretch()
        self.close_button=QtWidgets.QPushButton('返回路径编辑');self.close_button.clicked.connect(self.close);footer.addWidget(self.close_button);outer.addLayout(footer)
        self.plane.currentTextChanged.connect(self.plane_changed);self.index.valueChanged.connect(self.slider.setValue);self.slider.valueChanged.connect(self.index.setValue);self.index.valueChanged.connect(self.render_image)
        self.ids.textChanged.connect(self.render_image);self.channel.currentIndexChanged.connect(self.channel_changed)
        for field in (self.diameter,self.threshold,self.max_length,self.separation,self.max_candidates,self.weight,self.max_expansions,self.response,self.depth,self.probability):field.valueChanged.connect(self.tools_changed)
        for field in (self.branched,self.strict,self.use_roi,self.only_kept):field.toggled.connect(self.tools_changed)
        from weiview.classification.classification_gestures import ClassificationGestures
        self.classification_gestures=ClassificationGestures(self)
        from weiview.filaments.filament_diameter_measure import DiameterMeasure
        self.diameter_measure=DiameterMeasure(self,self.measure_diameter,[(self.diameter,'头部直径')])
        from weiview.filaments.filament_length_measure import SpineLengthMeasure
        self.length_measure=SpineLengthMeasure(self)
        prepare_graph_dialog(self);self.plane.setAccessibleName('切片平面');self.index.setAccessibleName('切片索引')
        self.defaults=self.parameters();self.restore_tools();self.loading=False;self.plane_changed();self.refresh();fit_dialog_size(self)

    def parameters(self):
        index=self.channel.currentData();names=self.owner.dataset.channel_names
        result={name:getattr(self,name).value() for name in ('diameter','threshold','max_length','separation','max_candidates','weight','max_expansions','response','depth','probability')}
        result.update(channel_index=index,channel_name=names[index] if index is not None and names else None,
            **{name:getattr(self,name).isChecked() for name in ('branched','strict','use_roi','only_kept')});return result

    def restore_tools(self):
        prior=self.loading;self.loading=True;p=self.owner.spine_tool_parameters;names=self.owner.dataset.channel_names
        if not p:
            meta=self.owner.draft['filament_meta'].get('spines',{});prepared=meta.get('preparation',{});source=meta.get('source',{});channel=source.get('channel',{})
            p={key:meta[key] for key in ('diameter','threshold','max_length','max_candidates') if key in meta}
            if 'min_distance' in meta:p['separation']=meta['min_distance']
            for field,key in (('weight','intensity_weight'),('max_expansions','max_expansions')):
                if key in prepared:p[field]=prepared[key]
            if 'threshold' in prepared:
                p['strict']=prepared['threshold'] is not None
                if p['strict']:p['threshold']=prepared['threshold']
            if channel:p.update(channel_index=channel.get('index'),channel_name=channel.get('name'))
        name=p.get('channel_name');index=names.index(name) if name is not None and names.count(name)==1 else p.get('channel_index',self.owner.channel)
        if index is None or not 0<=index<self.owner.dataset.n_channels or (name is not None and (not names or names[index]!=name)):
            self.channel.addItem(f'不可用 · {name or "原棘突通道"}',None);index=None
        self.channel.setCurrentIndex(self.channel.findData(index))
        for key in ('diameter','threshold','max_length','separation','max_candidates','weight','max_expansions','response','depth','probability'):getattr(self,key).setValue(p.get(key,self.defaults[key]))
        for key in ('branched','strict','only_kept'):getattr(self,key).setChecked(p.get(key,self.defaults[key]))
        self.use_roi.setChecked(False);self.loading=prior
        if not self.owner.spine_tool_parameters:self.owner.spine_tool_parameters=self.parameters()

    def tools_changed(self,*_):
        if self.loading:return
        self.owner.spine_tool_parameters=self.parameters();self.owner.settings_changed()
        if self.sender() not in (self.diameter,self.max_length):self.render_image();self.update_counts()

    def channel_changed(self,*_):
        if self.loading:return
        from weiview.data_io.data import sample_range
        index=self.channel.currentData()
        if index is not None:
            low,high=sample_range(self.owner.dataset.volume(self.owner.frame,index));self.threshold.setValue(low*.5+high*.5)
        self.tools_changed()

    def source(self):
        index=self.channel.currentData();d=self.owner
        if index is None:raise ValueError('棘突源通道不可用，请选择有效通道。')
        names=d.dataset.channel_names
        return dict(frame=d.frame,channel=dict(index=index,name=names[index] if names else None),unit=d.dataset.unit,
            spacing=list(map(float,d.spacing)),shape=list(d.volume.shape),source=d.dataset.source)

    def source_matches(self):
        try:source=self.source()
        except ValueError as exc:self.status.setText(str(exc));return False
        old=self.owner.draft['filament_meta'].get('spines',{}).get('source')
        if old is not None and old!=source:self.status.setText('候选来源或通道与当前选择不同，请重新检测；原始来源不改写。');return False
        return True

    def selected(self):
        try:ids=list(dict.fromkeys(int(v) for v in self.ids.text().replace(',',' ').replace('，',' ').split()))
        except ValueError:raise ValueError('头部 ID 必须为正整数，逗号或空格分隔。')
        if not ids or min(ids)<=0 or not np.isin(ids,self.owner.draft.get('spine_seed_ids',[])).all():raise ValueError('请先选择有效的头部 ID。')
        return ids

    def bounds(self):return np.asarray([[a.value(),b.value()] for a,b in self.owner.roi_fields],np.int64).T if self.use_roi.isChecked() else None

    def detect(self):
        try:source=self.source()
        except ValueError as exc:self.status.setText(str(exc));return
        graph=self.owner.draft;volume=self.owner.dataset.volume(self.owner.frame,self.channel.currentData());p=self.parameters();spacing=self.owner.spacing.copy();bounds=self.bounds();event=self.owner.cancel_event
        def calculate():
            from weiview.filaments.filament_spines import detect_spines
            return detect_spines(graph,volume,spacing=spacing,diameter=p['diameter'],threshold=p['threshold'],
                min_distance=p['separation'],max_length=p['max_length'],max_candidates=p['max_candidates'],source=source,bounds=bounds,
                intensity_weight=p['weight'],path_threshold=p['threshold'] if p['strict'] else None,max_expansions=p['max_expansions'],cancel=event.is_set)
        self.owner.run_task('检测棘突头部与连接',calculate)

    def prepare(self):
        if 'spine_seed_ids' not in self.owner.draft:self.status.setText('请先检测或补充头部候选。');return
        if not self.source_matches():return
        graph=self.owner.draft;volume=self.owner.dataset.volume(self.owner.frame,self.channel.currentData());spacing=self.owner.spacing.copy();p=self.parameters();bounds=self.bounds();event=self.owner.cancel_event
        def calculate():
            from weiview.filaments.filament_spines import prepare_spines
            return prepare_spines(graph,volume,spacing=spacing,max_length=p['max_length'],intensity_weight=p['weight'],
                threshold=p['threshold'] if p['strict'] else None,max_expansions=p['max_expansions'],bounds=bounds,cancel=event.is_set)
        self.owner.run_task('更新棘突连接',calculate)

    def add_point(self,point):
        if not self.source_matches():return
        graph=self.owner.draft;source=self.source();volume=self.owner.dataset.volume(self.owner.frame,self.channel.currentData());spacing=self.owner.spacing.copy();radius=self.diameter.value()/2
        def calculate():
            from weiview.filaments.filament_spines import add_spine_head
            return add_spine_head(graph,point,volume,spacing=spacing,radius=radius,source=source)
        self.owner.run_task('手动补充棘突头部',calculate)

    def edit_heads(self,title,operation,*extra):
        try:ids=self.selected()
        except ValueError as exc:self.status.setText(str(exc));return
        graph=self.owner.draft
        def calculate():
            from weiview.filaments import filament_spines
            return getattr(filament_spines,operation)(graph,ids,*extra)
        self.owner.run_task(title,calculate)
    def remove(self):self.edit_heads('删除棘突候选','remove_spine_heads')
    def label(self,value):self.edit_heads('标注棘突头部','label_spine_heads',value)

    def train(self):
        graph=self.owner.draft
        if 'spine_seed_features' not in graph:self.status.setText('请先检测或补充头部候选。');return
        meta=graph['filament_meta']['spines'];features=graph['spine_seed_features'];labels=graph['spine_seed_labels'];names=meta['feature_names'];depth=self.depth.value();event=self.owner.cancel_event;source=copy.deepcopy(meta.get('source',{}));unit=source.get('unit',self.owner.dataset.unit)
        def calculate():
            from weiview.classification.object_classifier import train_classifier, predict_classifier
            model=train_classifier(features,labels,feature_names=names,max_depth=depth,cancel=event.is_set)
            model['metadata'].update(kind='spines',unit=unit,source=source)
            scores=predict_classifier(model,features,feature_names=names,cancel=event.is_set)
            result=updated(graph,spine_seed_predictions=np.asarray(scores,np.float64));result['filament_meta']['spines']['classifier']=model;return result
        self.owner.run_task('Train / Predict · 棘突头部',calculate,on_accept=lambda g:setattr(self.owner,'reusable_spine_model',copy.deepcopy(g['filament_meta']['spines']['classifier'])))

    def predict_stored(self):
        graph=self.owner.draft;model=self.owner.reusable_spine_model
        if model is None or 'spine_seed_features' not in graph:self.status.setText('需要已存棘突模型和当前头部候选。');return
        meta=model['metadata'];units={'um':'µm','μm':'µm','microns':'µm'};unit=self.owner.dataset.unit
        if meta.get('kind')!='spines' or units.get(meta.get('unit'),meta.get('unit'))!=units.get(unit,unit):self.status.setText('模型类型或长度单位不同，不能直接复用。');return
        features=graph['spine_seed_features'];names=graph['filament_meta']['spines']['feature_names'];event=self.owner.cancel_event
        def calculate():
            from weiview.classification.object_classifier import predict_classifier
            scores=predict_classifier(model,features,feature_names=names,cancel=event.is_set);result=updated(graph,spine_seed_predictions=np.asarray(scores,np.float64));result['filament_meta']['spines']['classifier']=copy.deepcopy(model);return result
        self.owner.run_task('已存模型预测 · 棘突',calculate)

    def keep(self):
        g=self.owner.draft;labels=g.get('spine_seed_labels',np.empty(0,np.uint8));scores=g.get('spine_seed_predictions',np.empty(0))
        return (labels==1)|((labels==0)&(scores>=self.probability.value()))

    def visible(self):
        g=self.owner.draft;mask=g.get('spine_seed_scores',np.empty(0))>=self.response.value()
        if self.only_kept.isChecked():mask &= self.keep()
        return mask

    def select_ready(self):
        g=self.owner.draft
        if g['filament_meta'].get('spines',{}).get('stale',False):self.status.setText('主干或候选已改变，请先更新连接。');return
        ready=self.keep()&self.visible()&(g.get('spine_status',np.empty(0))==1);self.ids.setText(','.join(map(str,g.get('spine_seed_ids',np.empty(0,np.int64))[ready])))

    def append_selected(self):
        try:ids=self.selected()
        except ValueError as exc:self.status.setText(str(exc));return
        g=self.owner.draft;selected=np.isin(g['spine_seed_ids'],ids)
        if not (self.keep()&self.visible())[selected].all():self.status.setText('所选候选包含非 Keep 或显示阈值以下的头部。');return
        if not self.source_matches():return
        prepared=g['filament_meta']['spines'].get('preparation',{});bounds=self.bounds()
        current_bounds=bounds.tolist() if bounds is not None else [[0,0,0],list(map(int,np.array(self.owner.volume.shape[::-1])-1))]
        desired=dict(max_length=self.max_length.value(),intensity_weight=self.weight.value(),threshold=self.threshold.value() if self.strict.isChecked() else None,
            max_expansions=self.max_expansions.value(),bounds=current_bounds)
        if any(prepared.get(key)!=value for key,value in desired.items()):
            self.status.setText('连接约束已改变，请先更新连接，再加入草稿。');return
        graph=g;spacing=self.owner.spacing.copy();volume=self.owner.volume;branched=self.branched.isChecked();radius=self.diameter.value()/2;event=self.owner.cancel_event
        def calculate():
            from weiview.filaments.filament_spines import append_spines
            return append_spines(graph,ids,allow_branched=branched,radius=radius,spacing=spacing,volume=volume,cancel=event.is_set)
        self.owner.run_task('棘突加入图草稿',calculate)

    def selection_changed(self,*_):
        if not self.loading:self.ids.setText(','.join(str(int(self.owner.draft['spine_seed_ids'][i.row()])) for i in self.table.selectionModel().selectedRows()))

    def table_clicked(self,index):
        if index.isValid():
            point=self.owner.draft['spine_seed_points'][index.row()];normal=AXES[self.plane.currentText()][2]
            self.index.setValue(int(np.clip(np.floor(point[normal]/self.owner.spacing[normal]+.5),0,self.index.maximum())))

    def plane_changed(self,*_):
        normal=AXES[self.plane.currentText()][2];size=self.owner.volume.shape[2-normal]
        for field in (self.index,self.slider):field.blockSignals(True);field.setRange(0,size-1);field.setValue(size//2);field.blockSignals(False)
        self.render_image();self.canvas.fit()

    def pick(self,x,y):
        if self.owner.running or self.owner.host.busy:return
        g=self.owner.draft;a,b,normal=AXES[self.plane.currentText()];spacing=self.owner.spacing;shape=self.owner.volume.shape[::-1]
        if self.click_mode.currentData()=='add':
            self.add_click(x,y)
            return
        if 'spine_seed_points' not in g:return
        point=np.zeros(3);point[a]=(x-.5)*spacing[a];point[b]=(y-.5)*spacing[b];point[normal]=self.index.value()*spacing[normal]
        indices=np.flatnonzero(self.visible()&(abs(g['spine_seed_points'][:,normal]-point[normal])<=spacing[normal]*.5))
        if len(indices):
            distances=np.linalg.norm(g['spine_seed_points'][indices][:,[a,b]]-point[[a,b]],axis=1);nearest=int(np.argmin(distances))
            if distances[nearest]<=8/max(abs(self.canvas.transform().m11()),1e-12):self.ids.setText(str(int(g['spine_seed_ids'][indices[nearest]])))

    def add_click(self,x,y):
        a,b,normal=AXES[self.plane.currentText()];shape=self.owner.volume.shape[::-1]
        if 0<=x<shape[a] and 0<=y<shape[b]:
            voxel=np.zeros(3);voxel[a]=np.floor(x);voxel[b]=np.floor(y);voxel[normal]=self.index.value()
            self.add_point(voxel*self.owner.spacing)

    def gesture_geometry(self):
        g=self.owner.draft;a,b,normal=AXES[self.plane.currentText()];spacing=self.owner.spacing
        if 'spine_seed_points' not in g:return np.empty((0,2)),np.empty(0,np.int64)
        visible=self.visible()&(abs(g['spine_seed_points'][:,normal]-self.index.value()*spacing[normal])<=spacing[normal]*.5)
        return g['spine_seed_points'][visible][:,[a,b]]+spacing[[a,b]]*.5,g['spine_seed_ids'][visible]

    def render_image(self,*_):
        if self.closed or not hasattr(self,'canvas'):return
        d=self.owner;g=d.draft;a,b,normal=AXES[self.plane.currentText()];channel=self.channel.currentData();channel=d.channel if channel is None else channel
        state=dict(d.host.channels[channel],visible=True)
        image_state=(d.frame,channel,self.plane.currentText(),self.index.value(),tuple(d.spacing),d.dataset.unit,state)
        if self._image_source is not d.dataset.data or self._image_state!=image_state:
            image=composite_slice([np.take(d.dataset.volume(d.frame,channel),self.index.value(),axis=2-normal)],[state])
            self.canvas.set_image(image,d.spacing[[a,b]],(-100,-100),d.dataset.unit)
            self._image_source=d.dataset.data;self._image_state=copy.deepcopy(image_state)
        for item in self.canvas.crosshair:item.hide()
        self.preview_geometry.render()

    def update_counts(self):
        g=self.owner.draft;n=len(g.get('spine_seed_ids',[]));meta=g['filament_meta'].get('spines',{});stale=meta.get('stale',False)
        ready=np.count_nonzero(g.get('spine_status',np.empty(0))==1) if not stale else 0
        self.counts.setText(f'{n} 个候选 · 可用连接 {ready} · 当前 Keep {np.count_nonzero(self.keep())}'+(' · 未加入候选需更新连接' if stale and np.any(g.get('spine_status',np.empty(0))!=5) else ''))

    def refresh(self):
        if self.closed:return
        self.loading=True;self.model.set_graph(self.owner.draft);self.loading=False;self.update_counts();self.render_image()
        model=self.owner.draft['filament_meta'].get('spines',{}).get('classifier')
        if model:
            names=model['metadata']['feature_names'];self.model_info.setText('特征贡献：'+' · '.join(f'{GraphStatisticsModel.labels.get(k,k)} {v:.2f}' for k,v in zip(names,model['importance']))+'\n评分不是准确率；人工标注优先。')
        else:self.model_info.setText('至少各标注一个 Keep/Discard；评分不是准确率。')
        self.set_task_enabled(not self.owner.host.busy)

    def set_task_enabled(self,enabled):
        self.preview_panel.setEnabled(enabled and not self.owner.running and not self.owner.closed)
        idle=enabled and not self.owner.running and not self.owner.closed;self.controls.setEnabled(idle);self.undo_button.setEnabled(idle and bool(self.owner.history));self.close_button.setEnabled(idle);self.cancel_button.setEnabled(self.owner.running);self.status.setText(self.owner.status.text());self.length_measure.set_task_enabled(idle)
    def done(self,value):
        if self.owner.running or self.owner.host.busy:return
        self.closed=True;super().done(value)
    def closeEvent(self,event):
        if self.owner.running:self.owner.cancel();event.ignore()
        elif self.owner.host.busy:event.ignore()
        else:self.done(QtWidgets.QDialog.Rejected);event.accept()
    def discard(self):self.closed=True;QtWidgets.QDialog.done(self,QtWidgets.QDialog.Rejected)
