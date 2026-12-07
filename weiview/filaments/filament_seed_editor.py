"""Source-bound seed and branch classification adapter for filament drafts."""
import copy
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.filaments.filament_editor import Number, NUMBER_MAX, POSITIVE_MIN, integer, combo, group, GraphStatisticsModel, GraphStatus, prepare_graph_dialog, enable_form_field
from weiview.filaments.filament_slice import AXES, clipped_edges
from weiview.app.widgets import SliceCanvas, composite_slice, heading, note
from weiview.app.screen_layout import fit_dialog_size


def updated(graph,**arrays):
    result=dict(graph,filament_meta=copy.deepcopy(graph['filament_meta']),**arrays)
    for value in arrays.values():
        if isinstance(value,np.ndarray):value.setflags(write=False)
    return result


class SeedTableModel(QtCore.QAbstractTableModel):
    """Borrow immutable cloud arrays; build display text only for visible cells."""
    columns=('id','x','y','z','label','prediction','score','radius','manual',
        'raw_intensity','response','diameter','local_mean','local_std','gradient_magnitude')
    def __init__(self,parent=None):super().__init__(parent);self.graph={}
    def set_graph(self,graph):self.beginResetModel();self.graph=graph;self.endResetModel()
    def rowCount(self,parent=QtCore.QModelIndex()):return 0 if parent.isValid() else len(self.graph.get('seed_ids',[]))
    def columnCount(self,parent=QtCore.QModelIndex()):return 0 if parent.isValid() else len(self.columns)
    def data(self,index,role=QtCore.Qt.DisplayRole):
        if not index.isValid() or role not in (QtCore.Qt.DisplayRole,QtCore.Qt.UserRole):return None
        r,c=index.row(),index.column();key=self.columns[c];g=self.graph
        if key=='id':value=int(g['seed_ids'][r])
        elif key in ('x','y','z'):value=float(g['seed_points'][r,('x','y','z').index(key)])
        elif key in ('label','prediction','score','radius','manual'):value=g[{'label':'seed_labels','prediction':'seed_predictions','score':'seed_scores','radius':'seed_radii','manual':'seed_manual'}[key]][r].item()
        else:
            features=('raw_intensity','response','diameter','local_mean','local_std','gradient_magnitude')
            if key not in features:return None
            value=float(g['seed_features'][r,features.index(key)])
        if role==QtCore.Qt.UserRole:return value
        if key=='label':return {0:'未标注',1:'Keep',2:'Discard'}[value]
        if key=='prediction' and value<0:return '未预测'
        if key=='manual':return '是' if value else '否'
        return f'{value:.6g}' if isinstance(value,float) else str(value)
    def headerData(self,section,orientation,role=QtCore.Qt.DisplayRole):
        if role!=QtCore.Qt.DisplayRole:return None
        return GraphStatisticsModel.labels.get(self.columns[section],self.columns[section]) if orientation==QtCore.Qt.Horizontal else str(section+1)


class FilamentSeedEditor(QtWidgets.QDialog):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.loading=True;self.closed=False;self.rows=[]
        self._image_state=None;self._image_volume=None
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose);self.setWindowModality(QtCore.Qt.WindowModal)
        self.setWindowTitle('Filaments · 种子与 Keep / Discard');self.resize(1160,820);self.setMinimumSize(730,510)
        outer=QtWidgets.QVBoxLayout(self);outer.addWidget(heading('种子 / 分支 · 标注 → 训练 → 检查'))
        outer.addWidget(note(f'T {owner.frame+1} · 通道 {owner.channel+1} · {owner.dataset.unit}。结果进入主编辑器草稿，应用到场景后保存。'))
        split=QtWidgets.QSplitter();outer.addWidget(split,1)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(270)
        self.controls=QtWidgets.QWidget();left=QtWidgets.QVBoxLayout(self.controls);left.setContentsMargins(2,0,8,4);left.setSpacing(8);scroll.setWidget(self.controls);split.addWidget(scroll)
        form=group('01 · 多尺度候选点',left);scale=min(owner.spacing)
        self.thinnest=Number(2*scale,POSITIVE_MIN);self.largest=Number(8*scale,POSITIVE_MIN);self.scales=integer(4,2,12)
        self.multiscale=QtWidgets.QCheckBox('多尺度点');self.multiscale.setChecked(True)
        self.raw_threshold=Number(owner.threshold.value(),-NUMBER_MAX);self.response=Number(0)
        self.separation=Number(scale,POSITIVE_MIN);self.max_candidates=integer(100000,1,1000000)
        for title,field in (('最细直径',self.thinnest),('最大直径',self.largest),('尺度数',self.scales),('原始强度 >',self.raw_threshold),
            ('最小点间距',self.separation),('候选数上限',self.max_candidates)):form.addRow(title,field)
        form.addRow(self.multiscale)
        self.measure_diameter=QtWidgets.QCheckBox('画布直径测量 · Ctrl滚轮');form.addRow(self.measure_diameter)
        self.detect_button=QtWidgets.QPushButton('生成种子候选');self.detect_button.setProperty('role','run');self.detect_button.clicked.connect(self.detect);form.addRow(self.detect_button)
        form.addRow(note('独立物理 LoG 峰值；不是神经末端真值。重算会替换候选并清除原训练标注，可撤销；超过上限报错，不静默截断。'))
        form=group('02 · 选择与标注',left)
        self.mode=combo([('种子点','seeds'),('图分支','branches')]);form.addRow('分类对象',self.mode)
        self.ids=QtWidgets.QLineEdit();self.ids.setPlaceholderText('稳定 ID，逗号或空格分隔');form.addRow('已选 ID',self.ids)
        self.gesture_radius=integer(24,4,128);form.addRow('拖选半径 · 像素',self.gesture_radius)
        form.addRow(note('预览／表格内 K＝Keep、D＝Discard。Ctrl＋左键拖选；Shift＋左键补点。输入框不执行快捷命令。'))
        self.click_mode=combo([('选择点 / 分支','select'),('手动添加种子','add')]);form.addRow('切片点击',self.click_mode)
        form.addRow('种子响应显示 ≥',self.response)
        labels=QtWidgets.QHBoxLayout()
        for text,value in (('Keep',1),('Discard',2),('清除标注',0)):
            b=QtWidgets.QPushButton(text);b.clicked.connect(lambda _=False,v=value:self.label(v));labels.addWidget(b)
        form.addRow(labels)
        delete=QtWidgets.QPushButton('删除所选种子');delete.clicked.connect(self.delete_selected);form.addRow(delete)
        form.addRow(note('表格可多选。Keep/Discard 只标注，不删除数据；修改标注后需重新训练。手动添加使用当前切片的最近体素中心。'))
        form=group('03 · 训练与检查',left)
        self.depth=integer(5,1,20);self.probability=Number(.5,0,1);form.addRow('决策树最大深度',self.depth);form.addRow('Keep 评分 ≥',self.probability)
        self.only_kept=QtWidgets.QCheckBox('仅显示有效 Keep');form.addRow(self.only_kept)
        self.train_button=QtWidgets.QPushButton('Train / Predict');self.train_button.setProperty('role','run');self.train_button.clicked.connect(self.train);form.addRow(self.train_button)
        reuse=QtWidgets.QPushButton('使用已存模型预测');reuse.clicked.connect(self.predict_reusable);form.addRow(reuse)
        self.contributions=note('至少各标注一个 Keep 和 Discard。评分不是准确率，也不是校准概率。');form.addRow(self.contributions)
        remove=QtWidgets.QPushButton('删除当前 Discard 分支');remove.clicked.connect(self.remove_discarded);form.addRow(remove)
        form.addRow(note('种子和分支分别训练。图几何修改后分支分类失效，需重新标注；预测不会自动删边。'))
        form=group('04 · 使用种子寻路',left)
        for title,key in (('所选种子设为路径起点','start'),('所选种子设为路径终点','end')):
            b=QtWidgets.QPushButton(title);b.clicked.connect(lambda _=False,k=key:self.set_endpoint(k));form.addRow(b)
        self.trace_button=QtWidgets.QPushButton('从当前起点追踪所选 Keep');self.trace_button.clicked.connect(self.trace_selected);form.addRow(self.trace_button)
        form.addRow(note('使用主编辑器的 ROI、阈值和搜索预算；共享明确起点，不隐式吸附其他分支。任一路径失败或取消，整批草稿不写入。'))
        left.addStretch()
        right_widget=QtWidgets.QWidget();self.preview_panel=right_widget;right=QtWidgets.QVBoxLayout(right_widget);right.setContentsMargins(6,0,0,0);split.addWidget(right_widget)
        self.plane=combo([(p,p) for p in AXES]);self.index=integer(0);row=QtWidgets.QHBoxLayout();row.addWidget(self.plane);row.addWidget(self.index)
        fit=QtWidgets.QPushButton('适应');fit.clicked.connect(lambda:self.canvas.fit());row.addWidget(fit);right.addLayout(row)
        self.canvas=SliceCanvas('XY');self.canvas.clicked.connect(self.pick);right.addWidget(self.canvas,3)
        self.overlays=[self.canvas.scene_.addPath(QtGui.QPainterPath()) for _ in range(4)]
        for item in self.overlays:item.setZValue(4)
        from weiview.analysis.candidate_preview import CandidatePreview
        self.preview_geometry=CandidatePreview(self,'seed')
        self.slider=QtWidgets.QSlider(QtCore.Qt.Horizontal);right.addWidget(self.slider)
        self.counts=note('尚无种子。');right.addWidget(self.counts)
        self.table=QtWidgets.QTableView();self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection);self.table.setAlternatingRowColors(True)
        self.model=GraphStatisticsModel(self);self.seed_model=SeedTableModel(self);self.table.setModel(self.seed_model);self.table.horizontalHeader().setDefaultSectionSize(110)
        right.addWidget(self.table,2);self.table.selectionModel().selectionChanged.connect(self.selection_changed)
        split.setSizes([325,810]);split.setStretchFactor(1,1)
        self.status=GraphStatus('标注结果进入主编辑器草稿。');outer.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();self.undo_button=QtWidgets.QPushButton('撤销草稿');self.undo_button.clicked.connect(owner.undo);footer.addWidget(self.undo_button)
        self.cancel_button=QtWidgets.QPushButton('取消计算');self.cancel_button.clicked.connect(owner.cancel);footer.addWidget(self.cancel_button);footer.addStretch()
        self.close_button=QtWidgets.QPushButton('返回路径编辑');self.close_button.clicked.connect(self.close);footer.addWidget(self.close_button);outer.addLayout(footer)
        self.plane.currentTextChanged.connect(self.plane_changed);self.index.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.index.setValue);self.index.valueChanged.connect(self.render_image)
        self.mode.currentIndexChanged.connect(self.mode_changed);self.ids.textChanged.connect(self.render_image)
        for field in (self.thinnest,self.largest,self.scales,self.raw_threshold,self.response,self.separation,self.max_candidates,self.depth,self.probability):field.valueChanged.connect(self.tools_changed)
        for field in (self.multiscale,self.only_kept):field.toggled.connect(self.tools_changed)
        self.defaults=self.parameters();self.restore_tools()
        from weiview.classification.classification_gestures import ClassificationGestures
        self.classification_gestures=ClassificationGestures(self)
        from weiview.filaments.filament_cut_gesture import FilamentCutGesture
        self.cut_gesture=FilamentCutGesture(self)
        from weiview.filaments.filament_diameter_measure import DiameterMeasure
        self.diameter_measure=DiameterMeasure(self,self.measure_diameter,[(self.thinnest,'最细直径'),(self.largest,'最大直径')])
        self.canvas.setToolTip('K Keep／D Discard；Ctrl左键拖选；Shift左键补种子；分支模式按住X＋左键切割。')
        prepare_graph_dialog(self);self.plane.setAccessibleName('切片平面');self.index.setAccessibleName('切片索引')
        self.loading=False;self.update_method_fields();self.plane_changed();self.refresh();fit_dialog_size(self)

    def restore_tools(self):
        previous=self.loading;self.loading=True;params=self.owner.seed_tool_parameters
        for name in ('thinnest','largest','scales','raw_threshold','response','separation','max_candidates','depth','probability'):
            getattr(self,name).setValue(params.get(name,self.defaults[name]))
        for name in ('multiscale','only_kept'):
            getattr(self,name).setChecked(params.get(name,self.defaults[name]))
        self.loading=previous;self.update_method_fields()

    def parameters(self):
        result={name:getattr(self,name).value() for name in ('thinnest','largest','scales','raw_threshold','response','separation','max_candidates','depth','probability')}
        result.update(multiscale=self.multiscale.isChecked(),only_kept=self.only_kept.isChecked());return result

    def tools_changed(self,*_):
        if self.loading:return
        self.update_method_fields()
        self.owner.seed_tool_parameters=self.parameters();self.owner.settings_changed()
        if self.sender() not in (self.thinnest,self.largest):self.render_image();self.update_counts()

    def update_method_fields(self):
        for field in (self.largest,self.scales):enable_form_field(field,self.multiscale.isChecked())

    def source(self):
        d=self.owner;names=d.dataset.channel_names
        return dict(frame=d.frame,channel=dict(index=d.channel,name=names[d.channel] if names else None),
            unit=d.dataset.unit,spacing=list(map(float,d.spacing)),shape=list(d.volume.shape),source=d.dataset.source)

    def source_matches(self):
        meta=self.owner.draft['filament_meta'];source=meta.get('seeds',{}).get('source',meta.get('imported_context'));current=self.source()
        def different(key):
            if key not in source:return False
            if key=='channel':
                a,b=source[key],current[key]
                return a.get('name')!=b.get('name') if a.get('name') is not None and b.get('name') is not None else a.get('index')!=b.get('index')
            return source[key]!=current[key]
        if source is not None and any(different(key) for key in ('frame','channel','unit','source','shape','spacing')):
            self.status.setText('种子来源与当前图像不同，请重新检测后再添加或追踪。原始来源保持不变。');return False
        return True

    def selected(self):
        try:ids=list(dict.fromkeys(int(x) for x in self.ids.text().replace(',',' ').replace('，',' ').split()))
        except ValueError:raise ValueError('ID 需为逗号或空格分隔的正整数。')
        if not ids or min(ids)<=0:raise ValueError('请先选择有效 ID。')
        available=self.owner.draft.get('seed_ids',[]) if self.mode.currentData()=='seeds' else [row['id'] for row in self.rows]
        if not np.isin(ids,available).all():raise ValueError('选择中包含不存在的 ID。')
        return ids

    def execute(self,title,calculate,on_accept=None):self.owner.run_task(title,calculate,on_accept=on_accept)

    def detect(self):
        p=self.parameters();graph=self.owner.draft;volume=self.owner.volume;spacing=self.owner.spacing.copy();source=self.source();event=self.owner.cancel_event
        if p['multiscale'] and p['largest']<p['thinnest']:self.status.setText('最大直径不能小于最细直径。');return
        diameters=np.unique(np.geomspace(p['thinnest'],p['largest'],p['scales'])) if p['multiscale'] else (p['thinnest'],)
        def calculate():
            from weiview.filaments.filament_seeds import detect_seeds, attach_seeds
            seeds=detect_seeds(volume,spacing=spacing,diameters=diameters,threshold=p['raw_threshold'],min_distance=p['separation'],
                max_candidates=p['max_candidates'],first_id=graph['filament_meta'].get('seeds',{}).get('next_seed_id',1),cancel=event.is_set)
            return attach_seeds(graph,seeds,source=source)
        self.execute('多尺度种子候选',calculate)

    def add_point(self,point):
        if not self.source_matches():return
        graph=self.owner.draft;volume=self.owner.volume;spacing=self.owner.spacing.copy();radius=self.thinnest.value()/2;source=self.source()
        def calculate():
            from weiview.filaments.filament_seeds import add_seed
            result=add_seed(graph,point,volume,spacing=spacing,radius=radius)
            result['filament_meta']['seeds']['source']=source;return result
        self.execute('手动添加种子',calculate)

    def label(self,value):
        try:ids=self.selected()
        except ValueError as exc:self.status.setText(str(exc));return
        graph=self.owner.draft;mode=self.mode.currentData();state=self.branch_state() if mode=='branches' else None
        def calculate():
            if mode=='seeds':
                from weiview.filaments.filament_seeds import label_seeds
                return label_seeds(graph,ids,value)
            result=updated(graph);positions={int(i):n for n,i in enumerate(state['ids'])}
            for identity in ids:state['labels'][positions[identity]]=value
            state.pop('model',None);state['predictions']=[-1.]*len(state['ids']);result['filament_meta']['branch_classification']=state;return result
        self.execute('标注 Keep / Discard',calculate)

    def delete_selected(self):
        if self.mode.currentData()!='seeds':self.status.setText('分支删除请使用明确的 Discard 筛选操作。');return
        try:ids=self.selected()
        except ValueError as exc:self.status.setText(str(exc));return
        graph=self.owner.draft
        def calculate():
            from weiview.filaments.filament_seeds import remove_seeds
            return remove_seeds(graph,ids)
        self.execute('删除所选种子',calculate)

    def branch_state(self):
        graph=self.owner.draft;ids=[int(row['id']) for row in graph['branches']]
        state=graph['filament_meta'].get('branch_classification',{})
        return copy.deepcopy(state) if state.get('ids')==ids else dict(ids=ids,labels=[0]*len(ids),predictions=[-1.]*len(ids))

    def train(self):
        graph=self.owner.draft;mode=self.mode.currentData();depth=self.depth.value();event=self.owner.cancel_event;source=self.source();unit=self.owner.dataset.unit
        if mode=='seeds':
            if 'seed_features' not in graph:self.status.setText('请先生成或手动添加种子。');return
            features=graph['seed_features'];labels=graph['seed_labels'];names=graph['filament_meta']['seeds']['feature_names'];state=None
            source=copy.deepcopy(graph['filament_meta']['seeds'].get('source',graph['filament_meta'].get('imported_context',source)));unit=source.get('unit',unit)
        else:
            from weiview.classification.object_classifier import branch_features
            _,features,names=branch_features(graph);state=self.branch_state();labels=np.asarray(state['labels'],np.uint8)
        def calculate():
            from weiview.classification.object_classifier import train_classifier, predict_classifier
            model=train_classifier(features,labels,feature_names=names,max_depth=depth,cancel=event.is_set)
            model['metadata'].update(kind=mode,unit=unit,source=source)
            scores=predict_classifier(model,features,feature_names=names,cancel=event.is_set);result=updated(graph)
            if mode=='seeds':
                result=updated(result,seed_predictions=np.asarray(scores,np.float64));result['filament_meta']['seeds']['classifier']=model
            else:
                state.update(model=model,predictions=list(map(float,scores)));result['filament_meta']['branch_classification']=state
            return result
        def accepted(result):
            model=result['filament_meta']['seeds']['classifier'] if mode=='seeds' else result['filament_meta']['branch_classification']['model']
            self.owner.reusable_seed_models[mode]=copy.deepcopy(model)
        self.execute('Train / Predict · '+('种子' if mode=='seeds' else '分支'),calculate,on_accept=accepted)

    def predict_reusable(self):
        from weiview.classification.object_classifier import branch_features
        graph=self.owner.draft;mode=self.mode.currentData();model=self.owner.reusable_seed_models.get(mode);event=self.owner.cancel_event
        if model is None:self.status.setText('当前没有已存模型；先训练，或复用已训练对象的参数。');return
        units={'um':'µm','μm':'µm','microns':'µm'};unit=model['metadata'].get('unit')
        if units.get(unit,unit)!=units.get(self.owner.dataset.unit,self.owner.dataset.unit):self.status.setText('模型的长度单位不同，不能直接预测。');return
        if model['metadata'].get('kind')!=mode:self.status.setText('种子与分支模型不能互换。');return
        if mode=='seeds':
            if 'seed_features' not in graph:self.status.setText('请先生成当前数据的种子候选。');return
            features=graph['seed_features'];names=graph['filament_meta']['seeds']['feature_names'];state=None
        else:_,features,names=branch_features(graph);state=self.branch_state()
        def calculate():
            from weiview.classification.object_classifier import predict_classifier
            scores=predict_classifier(model,features,feature_names=names,cancel=event.is_set);result=updated(graph)
            if mode=='seeds':result=updated(result,seed_predictions=np.asarray(scores,np.float64));result['filament_meta']['seeds']['classifier']=copy.deepcopy(model)
            else:state.update(model=copy.deepcopy(model),predictions=list(map(float,scores)));result['filament_meta']['branch_classification']=state
            return result
        self.execute('使用已存模型预测 · '+mode,calculate)

    def effective_keep(self,labels,predictions):
        labels=np.asarray(labels);predictions=np.asarray(predictions)
        return (labels==1)|((labels==0)&(predictions>=self.probability.value()))

    def remove_discarded(self):
        if self.mode.currentData()!='branches':self.status.setText('切换到图分支模式，检查 Discard 后再删除。');return
        graph=self.owner.draft;state=self.branch_state();labels=np.asarray(state['labels']);scores=np.asarray(state['predictions'])
        discarded=(labels==2)|((labels==0)&(scores>=0)&(scores<self.probability.value()))
        ids=np.asarray(state['ids'])[discarded];edges=graph['edge_ids'][np.isin(graph['segment_ids'],ids)]
        if not len(edges):self.status.setText('当前没有 Discard 分支。');return
        spacing=self.owner.spacing.copy();volume=self.owner.volume
        def calculate():
            from weiview.filaments.filament_graph import delete_edges
            return delete_edges(graph,edges,spacing=spacing,volume=volume)
        self.execute(f'删除 {len(ids)} 个 Discard 分支',calculate)

    def set_endpoint(self,key):
        if self.mode.currentData()!='seeds':self.status.setText('请切换到种子点模式。');return
        try:ids=self.selected()
        except ValueError as exc:self.status.setText(str(exc));return
        graph=self.owner.draft;point=graph['seed_points'][np.flatnonzero(graph['seed_ids']==ids[0])[0]];d=self.owner;d.loading=True
        getattr(d,key+'_id').clear()
        for field,value in zip(d.coordinate_fields[key],point):field.setValue(float(value))
        d.loading=False;d.plane.setCurrentText(self.plane.currentText());d.select_endpoint(key)
        self.status.setText(f'种子 {ids[0]} 已设为{ "起点" if key=="start" else "终点"}，尚未连线。')

    def trace_selected(self):
        if self.mode.currentData()!='seeds' or not self.source_matches():return
        try:ids=self.selected();start=self.owner.endpoint('start');start_id=self.owner.endpoint_id('start')
        except ValueError as exc:self.status.setText(str(exc));return
        graph=self.owner.draft;positions=np.flatnonzero(np.isin(graph['seed_ids'],ids));keep=self.effective_keep(graph['seed_labels'],graph['seed_predictions'])
        if not keep[positions].all() or np.any(graph['seed_scores'][positions]<self.response.value()):self.status.setText('所选种子包含非 Keep 或响应阈值以下的点；请先检查标注/评分。');return
        targets=graph['seed_points'][positions];params=self.owner.parameters();spacing=self.owner.spacing.copy();volume=self.owner.volume;event=self.owner.cancel_event
        def calculate():
            from weiview.filaments.filament_path import trace_path
            from weiview.filaments.filament_graph import append_path
            result=graph;common=start_id
            for identity,end in zip(graph['seed_ids'][positions],targets):
                if event.is_set():raise InterruptedError('已取消整批寻路。')
                route=trace_path(volume,start,end,spacing=spacing,threshold=params['threshold'] if params['strict_threshold'] else None,
                    intensity_weight=params['intensity_weight'],bounds=np.asarray(params['roi']).T if params['roi'] is not None else None,
                    max_expansions=params['max_expansions'],cancel=event.is_set)
                points=route['points'].copy()
                if common is not None:points[0]=start
                new_start=result['filament_meta']['next_node_id'] if common is None else common
                result=append_path(result,points,start_id=common,radius=params['radius'],edge_type=params['edge_type'],spacing=spacing,volume=volume)
                common=new_start
            result['filament_meta']['last_seed_paths']=dict(seed_ids=list(map(int,graph['seed_ids'][positions])),start=list(map(float,start)),parameters=params)
            return result
        self.execute(f'追踪 {len(targets)} 个 Keep 种子',calculate)

    def mode_changed(self,*_):self.ids.clear();self.refresh()

    def selection_changed(self,*_):
        if self.loading:return
        identities=self.owner.draft.get('seed_ids',[]) if self.mode.currentData()=='seeds' else [row['id'] for row in self.rows]
        ids=[str(identities[index.row()]) for index in self.table.selectionModel().selectedRows()]
        self.ids.setText(','.join(ids))

    def plane_changed(self,*_):
        normal=AXES[self.plane.currentText()][2];size=self.owner.volume.shape[2-normal]
        for field in (self.index,self.slider):field.blockSignals(True);field.setRange(0,size-1);field.setValue(size//2);field.blockSignals(False)
        self.render_image();self.canvas.fit()

    def pick(self,x,y):
        if self.owner.running or self.owner.host.busy:return
        a,b,normal=AXES[self.plane.currentText()];point=np.zeros(3);point[a]=(x-.5)*self.owner.spacing[a];point[b]=(y-.5)*self.owner.spacing[b];point[normal]=self.index.value()*self.owner.spacing[normal]
        if self.click_mode.currentData()=='add':
            self.add_click(x,y)
            return
        graph=self.owner.draft;tolerance=8/max(abs(self.canvas.transform().m11()),1e-12)
        if self.mode.currentData()=='seeds':
            if 'seed_points' not in graph:return
            points=graph['seed_points'];mask=abs(points[:,normal]-point[normal])<=self.owner.spacing[normal]*.5
            mask &= self.seed_visible()
            indices=np.flatnonzero(mask)
            if not len(indices):return
            distances=np.linalg.norm(points[indices][:,[a,b]]-point[[a,b]],axis=1);nearest=int(np.argmin(distances))
            if distances[nearest]<=tolerance:self.ids.setText(str(int(graph['seed_ids'][indices[nearest]])))
        else:
            from weiview.filaments.filament_slice import nearest_edge
            lines,indices=clipped_edges(graph['points'],graph['edges'],self.plane.currentText(),self.index.value(),self.owner.spacing)
            if self.only_kept.isChecked():
                state=self.branch_state();kept=np.asarray(state['ids'])[self.effective_keep(state['labels'],state['predictions'])]
                visible=np.isin(graph['segment_ids'][indices],kept);lines,indices=lines[visible],indices[visible]
            index=nearest_edge(lines,indices,point[[a,b]],tolerance)
            if index is not None:self.ids.setText(str(int(graph['segment_ids'][index])))

    def add_click(self,x,y):
        if self.mode.currentData()!='seeds':return
        a,b,normal=AXES[self.plane.currentText()]
        if 0<=x<self.owner.volume.shape[2-a] and 0<=y<self.owner.volume.shape[2-b]:
            voxel=np.zeros(3);voxel[a]=np.floor(x);voxel[b]=np.floor(y);voxel[normal]=self.index.value()
            self.add_point(voxel*self.owner.spacing)

    def gesture_geometry(self):
        graph=self.owner.draft;a,b,normal=AXES[self.plane.currentText()];offset=self.owner.spacing[[a,b]]*.5
        if self.mode.currentData()=='seeds':
            if 'seed_points' not in graph:return np.empty((0,2)),np.empty(0,np.int64)
            visible=self.seed_visible()&(abs(graph['seed_points'][:,normal]-self.index.value()*self.owner.spacing[normal])<=self.owner.spacing[normal]*.5)
            return graph['seed_points'][visible][:,[a,b]]+offset,graph['seed_ids'][visible]
        lines,indices=clipped_edges(graph['points'],graph['edges'],self.plane.currentText(),self.index.value(),self.owner.spacing)
        if self.only_kept.isChecked():
            state=self.branch_state();kept=np.asarray(state['ids'])[self.effective_keep(state['labels'],state['predictions'])]
            visible=np.isin(graph['segment_ids'][indices],kept);lines,indices=lines[visible],indices[visible]
        return lines+offset,graph['segment_ids'][indices]

    def cut_candidates(self):
        graph=self.owner.draft;lines,indices=clipped_edges(graph['points'],graph['edges'],self.plane.currentText(),self.index.value(),self.owner.spacing)
        if self.only_kept.isChecked():
            state=self.branch_state();kept=np.asarray(state['ids'])[self.effective_keep(state['labels'],state['predictions'])]
            visible=np.isin(graph['segment_ids'][indices],kept);lines,indices=lines[visible],indices[visible]
        return lines,indices

    def seed_visible(self):
        graph=self.owner.draft;visible=graph['seed_scores']>=self.response.value()
        if self.only_kept.isChecked():visible &= self.effective_keep(graph['seed_labels'],graph['seed_predictions'])
        return visible

    def render_image(self,*_):
        if self.closed or not hasattr(self,'canvas'):return
        d=self.owner;a,b,normal=AXES[self.plane.currentText()];state=dict(d.host.channels[d.channel],visible=True)
        image_state=(self.plane.currentText(),self.index.value(),tuple(d.spacing),d.dataset.unit,state)
        if self._image_volume is not d.volume or self._image_state!=image_state:
            image=composite_slice([np.take(d.volume,self.index.value(),axis=2-normal)],[state]);self.canvas.set_image(image,d.spacing[[a,b]],(-100,-100),d.dataset.unit)
            self._image_volume=d.volume;self._image_state=copy.deepcopy(image_state)
        for line in self.canvas.crosshair:line.hide()
        self.preview_geometry.render()

    def refresh(self):
        if self.closed:return
        graph=self.owner.draft;self.loading=True
        if self.mode.currentData()=='seeds':
            self.rows=[];self.seed_model.set_graph(graph);model=self.seed_model
            labels=graph.get('seed_labels',np.empty(0,np.uint8));count=len(labels)
            classifier=graph['filament_meta'].get('seeds',{}).get('classifier')
        else:
            state=self.branch_state();self.rows=[dict(row,label=label,keep_score=score) for row,label,score in zip(graph['branches'],state['labels'],state['predictions'])];classifier=state.get('model')
            self.model.set_rows(self.rows);model=self.model;labels=np.asarray(state['labels']);count=len(labels)
        if self.table.model() is not model:self.table.setModel(model);self.table.selectionModel().selectionChanged.connect(self.selection_changed)
        self.loading=False
        self.update_counts()
        if classifier:
            names=classifier.get('feature_names',classifier.get('metadata',{}).get('feature_names',[]));importance=classifier.get('feature_importance',classifier.get('importance',[]))
            self.contributions.setText('特征贡献：'+ ' · '.join(f'{GraphStatisticsModel.labels.get(n,n)} {float(v):.2f}' for n,v in zip(names,importance))+'\n评分不是准确率；模型只基于当前标注。')
        else:self.contributions.setText('至少各标注一个 Keep 和 Discard。评分不是准确率，也不是校准概率。')
        self.status.setText(self.owner.status.text());self.render_image();self.set_task_enabled(not self.owner.host.busy)

    def update_counts(self):
        graph=self.owner.draft
        if self.mode.currentData()=='seeds':labels=graph.get('seed_labels',np.empty(0,np.uint8));scores=graph.get('seed_predictions',np.empty(0))
        else:state=self.branch_state();labels=np.asarray(state['labels']);scores=np.asarray(state['predictions'])
        keep=self.effective_keep(labels,scores);known=(labels>0)|(scores>=0)
        self.counts.setText(f'{len(labels)} 项 · 人工 Keep {np.count_nonzero(labels==1)} / Discard {np.count_nonzero(labels==2)}\n'
            f'当前判定 Keep {np.count_nonzero(keep)} · Discard {np.count_nonzero(known&~keep)} · 未判定 {np.count_nonzero(~known)}')

    def set_task_enabled(self,enabled):
        idle=enabled and not self.owner.running and not self.owner.closed
        self.cut_gesture.set_preview_enabled(idle);self.undo_button.setEnabled(idle and bool(self.owner.history))
        self.controls.setEnabled(idle);self.close_button.setEnabled(idle);self.cancel_button.setEnabled(self.owner.running)
        self.status.setText(self.owner.status.text())

    def done(self,value):
        if self.owner.running or self.owner.host.busy:return
        self.closed=True;super().done(value)

    def closeEvent(self,event):
        if self.owner.running:self.owner.cancel();event.ignore()
        else:self.closed=True;event.accept()

    def discard(self):self.closed=True;QtWidgets.QDialog.done(self,QtWidgets.QDialog.Rejected)
