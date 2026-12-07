"""Foreground/background annotation, Train/Predict, and surface creation adapter."""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.classification import pixel_classifier as classifier; from weiview.analysis import analysis; from weiview.scene import object_ops
from weiview.scene.label_editor import DrawingCanvas
from weiview.scene.label_drawing import plane_selection, stroke_plane
from weiview.app.theme import TOKENS, theme_events
from weiview.app.widgets import composite_slice, note, spin, settings_card, icon


class PixelClassifierDialog(QtWidgets.QDialog):
    def __init__(self,host,obj=None):
        super().__init__(host);self.host=host;self.dataset=host.dataset
        self.frame=obj['frame'] if obj else host.current_frame
        self.channel=obj['channel'] if obj else max(0,host.channel_combo.currentIndex())
        self.volume=self.dataset.volume(self.frame,self.channel)
        self.channel_name=self.dataset.channel_names[self.channel] if self.dataset.channel_names else ''
        source=obj['result'].get('classifier_annotations') if obj else None
        self.annotations=np.zeros(self.volume.shape,np.uint8) if source is None else np.array(source,copy=True)
        if self.annotations.shape!=self.volume.shape or self.annotations.dtype.kind not in 'ui' or self.annotations.min()<0 or self.annotations.max()>2:raise ValueError('分类标注与当前图像不匹配')
        self.annotations=self.annotations.astype(np.uint8,copy=False)
        self.model=None;self.prediction=None;self.revision=0;self.model_revision=-1;self.trained_config=None
        self.history=[];self.before=None;self.last_point=None;self.running=False;self.cancellable=False
        self.cancel_requested=False;self.close_after_work=False;self.loading=False
        self.counts=np.array([0,np.count_nonzero(self.annotations==1),np.count_nonzero(self.annotations==2)],np.int64)
        self.setWindowTitle('机器学习分割 · 前景 / 背景');self.resize(1160,840);self.setMinimumSize(680,500)
        self.setWindowModality(QtCore.Qt.WindowModal)
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(12,12,12,12);layout.setSpacing(10)
        header=QtWidgets.QFrame();header.setObjectName('DialogHeader');hl=QtWidgets.QHBoxLayout(header);hl.setContentsMargins(14,10,14,10)
        mark=QtWidgets.QLabel();mark.setPixmap(host.windowIcon().pixmap(36,36));hl.addWidget(mark)
        titles=QtWidgets.QVBoxLayout();titles.setSpacing(2)
        title=QtWidgets.QLabel('前景 / 背景分割');title.setProperty('dialogTitle',True);titles.addWidget(title)
        titles.addWidget(note('先标注，再训练，检查预测后创建三维表面'));hl.addLayout(titles,1)
        source_label=note(f'T {self.frame+1}  ·  {self.channel_name or "通道 "+str(self.channel+1)}\n物理单位 {self.dataset.unit}')
        source_label.setAlignment(QtCore.Qt.AlignRight|QtCore.Qt.AlignVCenter);hl.addWidget(source_label);layout.addWidget(header)
        steps=QtWidgets.QHBoxLayout();steps.setSpacing(8);self.steps=[]
        for text in ('01  标注样本','02  训练分类器','03  检查结果'):
            label=QtWidgets.QLabel(text);label.setProperty('workflowStep',True);steps.addWidget(label,1);self.steps.append(label)
        layout.addLayout(steps)
        split=QtWidgets.QSplitter();split.setChildrenCollapsible(False);split.setHandleWidth(6);layout.addWidget(split,1)
        image=QtWidgets.QFrame();image.setObjectName('ImageWell');il=QtWidgets.QVBoxLayout(image);il.setContentsMargins(1,1,1,1);il.setSpacing(0)
        image_bar=QtWidgets.QFrame();image_bar.setObjectName('ImageToolbar');ibl=QtWidgets.QHBoxLayout(image_bar);ibl.setContentsMargins(12,7,12,7)
        ibl.addWidget(QtWidgets.QLabel('标注画布'),1);self.plane_caption=QtWidgets.QLabel();ibl.addWidget(self.plane_caption);il.addWidget(image_bar)
        self.canvas=DrawingCanvas();self.canvas.setToolTip('左键刷当前类别；Ctrl+滚轮调整画笔半径；浏览模式平移；滚轮缩放画布。');il.addWidget(self.canvas,1)
        hint=QtWidgets.QLabel('左键标注  ·  Ctrl+滚轮调半径  ·  滚轮缩放');hint.setObjectName('ImageHint');hint.setProperty('small',True);il.addWidget(hint)
        navigation=QtWidgets.QFrame();navigation.setObjectName('ImageToolbar');nav=QtWidgets.QHBoxLayout(navigation);nav.setContentsMargins(9,8,9,8);nav.setSpacing(8);il.addWidget(navigation)
        self.plane=QtWidgets.QComboBox();self.plane.addItems(['XY','XZ','YZ']);nav.addWidget(self.plane)
        self.slice=QtWidgets.QSlider(QtCore.Qt.Horizontal);nav.addWidget(self.slice,1)
        self.index=QtWidgets.QSpinBox();self.index.setMaximumWidth(80);self.index.setToolTip('切片索引（从 0 开始）');nav.addWidget(self.index)
        fit=QtWidgets.QPushButton(icon('maximize'),'');fit.setAccessibleName('适合窗口');fit.setToolTip('适合窗口');fit.clicked.connect(self.canvas.fit);nav.addWidget(fit);split.addWidget(image)
        self.file_buttons=[]
        for title,fn,ico in [('保存分类器',self.save_model,'save'),('载入分类器',self.load_model,'folder-open'),('保存标注',self.save_annotations,'save'),('载入标注',self.load_annotations,'folder-open')]:
            button=QtWidgets.QPushButton(icon(ico),'');button.setProperty('compact',True);button.setAccessibleName(title);button.setToolTip(title);button.clicked.connect(lambda _,f=fn:f());self.file_buttons.append(button)
        self.body=QtWidgets.QWidget();self.body.setObjectName('InspectorBody');form=QtWidgets.QVBoxLayout(self.body);form.setContentsMargins(7,0,3,0);form.setSpacing(10)
        card,cl=settings_card('01  标注样本',self.file_buttons[2:]);form.addWidget(card)
        self.mode=QtWidgets.QComboBox();self.mode.addItems(['前景 · 青绿','背景 · 紫色','橡皮 · 清除标注','浏览 / 平移']);cl.addWidget(self.mode)
        brush=QtWidgets.QHBoxLayout();brush.addWidget(QtWidgets.QLabel('半径 · 体素'))
        self.radius=spin(4,1,100,1);brush.addWidget(self.radius,1)
        self.undo_button=QtWidgets.QPushButton('撤销');self.undo_button.setToolTip('撤销上一笔标注');self.undo_button.clicked.connect(self.undo);brush.addWidget(self.undo_button);cl.addLayout(brush)
        self.legend=QtWidgets.QLabel();self.legend.setProperty('small',True);cl.addWidget(self.legend)
        theme_events().changed.connect(self.update_legend)
        card,cl=settings_card('02  训练分类器',self.file_buttons[:2]);form.addWidget(card)
        parameters=QtWidgets.QFormLayout();parameters.setSpacing(7);parameters.setRowWrapPolicy(parameters.WrapLongRows);cl.addLayout(parameters)
        base=min(self.dataset.spacing);self.scales=QtWidgets.QLineEdit(', '.join(repr(float(base*s)) for s in (1,2,4)))
        self.scales.setToolTip('三个递增的高斯 σ，以逗号分隔；使用数据的物理单位。');parameters.addRow(f'尺度 σ · {self.dataset.unit}',self.scales)
        self.n_trees=QtWidgets.QSpinBox();self.n_trees.setRange(1,256);self.n_trees.setValue(32);self.n_trees.setToolTip('更多树需要更长的训练和预测时间。');parameters.addRow('决策树数',self.n_trees)
        actions=QtWidgets.QHBoxLayout();actions.setSpacing(6);cl.addLayout(actions)
        self.train_button=QtWidgets.QPushButton('训练');self.train_button.setToolTip('仅训练分类器（Train）');self.train_button.clicked.connect(lambda:self.train());actions.addWidget(self.train_button)
        self.predict_button=QtWidgets.QPushButton('预测');self.predict_button.setToolTip('使用当前分类器预测（Predict）');self.predict_button.clicked.connect(self.predict);actions.addWidget(self.predict_button)
        self.both_button=QtWidgets.QPushButton('训练并预测');self.both_button.setProperty('role','run');self.both_button.clicked.connect(lambda:self.train(True));actions.addWidget(self.both_button,1)
        self.model_summary=note('在前景、背景各画几笔，即可开始训练');self.model_summary.setProperty('small',True);cl.addWidget(self.model_summary)
        details=QtWidgets.QToolButton();details.setText('模型详情 / 特征贡献');details.setProperty('disclosure',True);details.setCheckable(True);details.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon);details.setArrowType(QtCore.Qt.RightArrow);cl.addWidget(details)
        self.info=note('多尺度强度、物理梯度和拉普拉斯特征 + 随机森林。');self.info.setProperty('small',True);self.info.hide();cl.addWidget(self.info)
        details.toggled.connect(self.info.setVisible);details.toggled.connect(lambda checked:details.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow))
        card,cl=settings_card('03  检查结果');form.addWidget(card)
        self.view_mode=QtWidgets.QComboBox();self.view_mode.addItems(['原图 + 标注','原图 + 预测前景','前景评分 · Viridis 0 → 1']);cl.addWidget(self.view_mode)
        parameters=QtWidgets.QFormLayout();parameters.setSpacing(7);parameters.setRowWrapPolicy(parameters.WrapLongRows);cl.addLayout(parameters)
        self.score=spin(obj['params'].get('score_threshold',.5) if obj else .5,0,1,3);parameters.addRow('前景阈值 >',self.score)
        self.min_voxels=QtWidgets.QSpinBox();self.min_voxels.setRange(1,100000000);self.min_voxels.setValue(obj['params'].get('min_voxels',30) if obj else 30);parameters.addRow('最小体素数',self.min_voxels)
        caution=note('前景分数为模型输出，未经概率校准。\n阈值调整即时预览，无需重新预测。');caution.setProperty('small',True);cl.addWidget(caution)
        form.addStretch();self.scroll=QtWidgets.QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setMinimumWidth(310);self.scroll.setMaximumWidth(420);self.scroll.setWidget(self.body);split.addWidget(self.scroll);split.setStretchFactor(0,1);split.setSizes([790,340])
        action_bar=QtWidgets.QFrame();action_bar.setObjectName('DialogActions');footer=QtWidgets.QHBoxLayout(action_bar);footer.setContentsMargins(12,9,12,9);footer.setSpacing(8);layout.addWidget(action_bar)
        self.status=QtWidgets.QLabel();self.status.setWordWrap(True);footer.addWidget(self.status,1)
        self.cancel_button=QtWidgets.QPushButton('取消计算');self.cancel_button.clicked.connect(self.cancel_compute);footer.addWidget(self.cancel_button)
        self.create_button=QtWidgets.QPushButton('创建表面');self.create_button.setProperty('role','primary');self.create_button.clicked.connect(self.create_surface);footer.addWidget(self.create_button)
        close=QtWidgets.QPushButton('关闭');close.clicked.connect(self.reject);footer.addWidget(close)
        self.plane.currentTextChanged.connect(self.change_plane);self.slice.valueChanged.connect(self.index.setValue)
        self.index.valueChanged.connect(self.slice.setValue);self.index.valueChanged.connect(self.refresh_image)
        self.mode.currentIndexChanged.connect(self.change_mode);self.radius.valueChanged.connect(self.change_radius)
        self.canvas.brushSizeRequested.connect(self.radius.stepBy)
        self.scales.textChanged.connect(self.settings_changed);self.n_trees.valueChanged.connect(self.settings_changed)
        self.view_mode.currentIndexChanged.connect(self.refresh_overlay);self.score.valueChanged.connect(self.refresh_overlay)
        self.canvas.started.connect(self.begin_stroke);self.canvas.moved.connect(self.move_stroke);self.canvas.ended.connect(self.end_stroke)
        self.change_plane();self.change_mode();self.update_actions()
        for button in self.findChildren(QtWidgets.QPushButton):button.setAutoDefault(False)
        if obj and 'classifier_model' in obj['result']:self.adopt_model(obj['result']['classifier_model'])
        self.status.setText(self.annotation_summary())
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)
        self.fit_timer=QtCore.QTimer(self);self.fit_timer.setSingleShot(True);self.fit_timer.timeout.connect(self.canvas.fit);self.fit_timer.start(0)

    def annotation_summary(self):return f'标注：前景 {self.counts[1]} · 背景 {self.counts[2]}'

    def config(self):
        scales=tuple(float(v.strip()) for v in self.scales.text().replace('，',',').split(','))
        if len(scales)!=3 or not np.isfinite(scales).all() or min(scales)<=0 or any(a>=b for a,b in zip(scales,scales[1:])):raise ValueError('σ 需为三个递增正数')
        return scales,self.n_trees.value()

    def fresh_model(self):
        try:return self.model is not None and self.model_revision==self.revision and self.trained_config==self.config()
        except ValueError:return False

    def update_actions(self):
        busy=self.host.busy;valid=self.fresh_model()
        self.train_button.setEnabled(bool(not busy and min(self.counts[1:])>=2))
        self.both_button.setEnabled(self.train_button.isEnabled());self.predict_button.setEnabled(not busy and valid)
        self.create_button.setEnabled(not busy and valid and self.prediction is not None)
        self.undo_button.setEnabled(not busy and bool(self.history));self.cancel_button.setEnabled(busy and self.running and self.cancellable)
        self.file_buttons[0].setEnabled(not busy and valid)
        self.file_buttons[2].setEnabled(not busy and bool(sum(self.counts[1:])))
        self.update_legend()
        step=2 if valid and self.prediction is not None else 1 if min(self.counts[1:])>=2 else 0
        for i,label in enumerate(self.steps):
            active=i==step
            if label.property('active')!=active:
                label.setProperty('active',active);label.style().unpolish(label);label.style().polish(label)
        self.model_summary.setText(f'已训练 {len(self.model["offsets"])-1} 棵树' if valid else '标注或参数已变化，请重新训练' if self.model is not None else '在前景、背景各画几笔，即可开始训练')

    def update_legend(self):
        # Label contrast follows the surface; scientific overlay RGBs stay fixed.
        dark=QtGui.QColor(TOKENS['panel']).lightnessF()<.5
        foreground,background=('#a6e3a1','#cba6f7') if dark else ('#14816b','#8054b1')
        self.legend.setText(f'<span style="color:{foreground}">● 前景 {self.counts[1]}</span>　<span style="color:{background}">● 背景 {self.counts[2]}</span>')

    def set_busy(self,busy):
        self.body.setEnabled(not busy);self.canvas.setEnabled(not busy);self.plane.setEnabled(not busy);self.index.setEnabled(not busy);self.slice.setEnabled(not busy)
        if not busy:
            if self.running:self.status.setText('计算已结束；可继续修改或检查结果。')
            self.running=False
        self.update_actions()

    def change_mode(self,*_):self.canvas.mode='pan' if self.mode.currentIndex()==3 else 'brush'
    def change_radius(self,value):self.canvas.brush_radius=value;self.canvas.viewport().update()
    def selection(self):return plane_selection(self.plane.currentText(),self.index.value())

    def change_plane(self,*_):
        axis={'XY':0,'XZ':1,'YZ':2}[self.plane.currentText()]
        for field in (self.index,self.slice):
            field.blockSignals(True);field.setRange(0,self.volume.shape[axis]-1);field.setValue(self.volume.shape[axis]//2);field.blockSignals(False)
        self.refresh_image(fit=True)

    def refresh_image(self,*_,fit=False):
        self.plane_caption.setText(f'{self.plane.currentText()}  ·  切片 {self.index.value()} / {self.index.maximum()}')
        state={**self.host.channels[self.channel],'visible':True,'opacity':1.}
        self.background=composite_slice([self.volume[self.selection()]],[state]);self.refresh_overlay(fit=fit)

    def refresh_overlay(self,*_,fit=False):
        rgb=self.background.copy();mode=self.view_mode.currentIndex()
        if self.prediction is not None and self.fresh_model() and mode:
            scores=self.prediction[self.selection()]
            if mode==1:
                mask=scores>self.score.value();rgb[mask]=(rgb[mask]*.45+np.array([70,216,158])*.55).astype(np.uint8)
            else:
                from matplotlib import colormaps
                rgb=(colormaps['viridis'](scores)[...,:3]*255).astype(np.uint8)
        else:
            labels=self.annotations[self.selection()]
            for label,color in [(1,[55,213,145]),(2,[177,113,225])]:
                mask=labels==label;rgb[mask]=(rgb[mask]*.35+np.asarray(color)*.65).astype(np.uint8)
        sx,sy,sz=self.dataset.spacing;spacing={'XY':(sx,sy),'XZ':(sx,sz),'YZ':(sy,sz)}[self.plane.currentText()]
        self.canvas.set_image(rgb,spacing,(-10,-10),self.dataset.unit,fit)
        for item in self.canvas.crosshair:item.hide()

    def invalidate(self):
        self.revision+=1;self.prediction=None;self.view_mode.setCurrentIndex(0)
        self.status.setText(self.annotation_summary()+' · 标注已变化，请重新 Train。');self.update_actions();self.refresh_overlay()

    def settings_changed(self,*_):
        if self.loading:return
        self.prediction=None;self.status.setText('训练设置已变化，请重新 Train。');self.update_actions();self.refresh_overlay()

    def begin_stroke(self,point):
        if self.host.busy or self.mode.currentIndex()==3:return
        self.view_mode.setCurrentIndex(0)
        self.stroke_selection=self.selection();self.before=self.annotations[self.stroke_selection].copy()
        self.stroke_mode=self.mode.currentIndex();self.last_point=None;self.move_stroke(point)

    def move_stroke(self,point):
        if self.before is None:return
        if point is None:self.last_point=None;return
        points=[point] if self.last_point is None else [self.last_point,point];plane=self.annotations[self.stroke_selection]
        if self.stroke_mode==2:
            mask=stroke_plane(np.zeros(plane.shape,np.uint8),points,self.radius.value(),1,protect=False)!=0
            plane[mask]=0
        else:self.annotations[self.stroke_selection]=stroke_plane(plane,points,self.radius.value(),self.stroke_mode+1,protect=False)
        self.last_point=point;self.refresh_overlay()

    def end_stroke(self):
        if self.before is None:return
        after=self.annotations[self.stroke_selection]
        if not np.array_equal(self.before,after):
            self.counts+=np.bincount(after.ravel(),minlength=3)-np.bincount(self.before.ravel(),minlength=3)
            self.history.append((self.stroke_selection,self.before));del self.history[:-2];self.invalidate()
        self.before=None;self.last_point=None

    def undo(self):
        if self.host.busy or not self.history:return
        selection,before=self.history.pop();after=self.annotations[selection]
        self.counts+=np.bincount(before.ravel(),minlength=3)-np.bincount(after.ravel(),minlength=3)
        self.annotations[selection]=before;self.invalidate()

    def run(self,title,calculate,accept,cancellable=False):
        if self.host.busy:return
        self.running=True;self.cancellable=cancellable;self.cancel_requested=False;self.close_after_work=False
        def compute():
            try:return calculate()
            except classifier.ClassificationCancelled:return None
        def done(value):
            self.running=False;self.cancellable=False
            if value is None and self.cancel_requested:self.status.setText('已取消，现有标注和已确认结果保留。')
            else:accept(value)
            self.update_actions()
            if self.close_after_work:self.reject()
        self.host.run_job(title,compute,done)

    def cancel_compute(self):
        if self.running and self.cancellable:self.cancel_requested=True;self.status.setText('正在取消，完成当前特征块或森林拟合后停止…')

    def adopt_model(self,model):
        metadata=model['metadata']
        if metadata['unit']!=str(self.dataset.unit).replace('μ','µ'):raise ValueError('分类器单位与当前数据不一致')
        if metadata.get('channel_name','')!=self.channel_name:raise ValueError('分类器源通道名称与当前选择不一致')
        self.loading=True
        self.scales.setText(', '.join(repr(float(v)) for v in metadata['scales']))
        trees=len(model['offsets'])-1;self.n_trees.setMaximum(max(256,trees));self.n_trees.setValue(trees)
        self.loading=False;self.model=model;self.model_revision=self.revision;self.trained_config=self.config();self.prediction=None
        counts=metadata.get('used_samples',{});lines=[f'已训练 {trees} 棵树',
            f'有限训练样本：前景 {counts.get("foreground",0)} · 背景 {counts.get("background",0)}','特征分裂贡献（非准确率）：']
        names=['原始强度',*[f'高斯 σ={v:g}' for v in metadata['scales']],f'物理梯度 σ={metadata["scales"][1]:g}',f'物理拉普拉斯 σ={metadata["scales"][1]:g}']
        lines += [f'{name}：{value:.3f}' for name,value in sorted(zip(names,model['importance']),key=lambda pair:-pair[1])]
        lines.append('前景分数未校准为准确率或生物学概率。');self.info.setText('\n'.join(lines));self.update_actions();self.refresh_overlay()

    def train(self,then_predict=False):
        try:scales,trees=self.config()
        except ValueError as e:self.host.error(str(e));return
        annotations=self.annotations.copy();revision=self.revision
        def calculate():
            model=classifier.train_classifier(self.volume,annotations,self.dataset.spacing,scales=scales,n_trees=trees,
                unit=self.dataset.unit,channel_name=self.channel_name,cancelled=lambda:self.cancel_requested)
            model['metadata']['training_context']=self.provenance();return model
        def accept(model):
            self.adopt_model(model);self.model_revision=revision;self.status.setText('训练完成，可 Predict 或继续添加标注。')
            if then_predict:self.predict()
        self.run('训练像素分类器',calculate,accept,True)

    def predict(self):
        if not self.fresh_model():self.status.setText('请先 Train 或载入匹配的分类器');return
        model=self.model
        def accept(scores):
            self.prediction=scores;self.view_mode.setCurrentIndex(1);self.refresh_overlay();self.status.setText('预测完成；阈值调整复用当前评分，无需重新预测。')
        self.run('分块预测前景',lambda:classifier.predict_classifier(model,self.volume,self.dataset.spacing,unit=self.dataset.unit,cancelled=lambda:self.cancel_requested),accept,True)

    def create_surface(self):
        if self.prediction is None or not self.fresh_model() or self.host.busy:return
        scores=self.prediction;threshold=self.score.value();minimum=self.min_voxels.value();model=self.model;annotations=self.annotations.copy()
        def calculate():
            labels,_=ndi.label(scores>threshold,structure=np.ones((3,3,3),bool),output=np.uint32)
            result=analysis.measure_labels(labels,self.volume,self.dataset.spacing)
            if minimum>1:result=object_ops.filter_result(result,[dict(field='voxel_count',min=minimum)])
            result.update(classifier_model=model,classifier_annotations=annotations);return result
        def accept(result):
            if not result['rows']:self.status.setText('没有通过评分阈值与最小体素过滤的前景');return
            self.host.accept_result('surface',result,self.channel,self.frame,dict(method='pixel_classifier',score_threshold=threshold,min_voxels=minimum),name='分类前景表面')
            self.status.setText(f'已创建 {len(result["rows"])} 个表面；模型和标注随工程保存。')
        self.run('创建分类前景表面',calculate,accept)

    def file_path(self,path,save,title,filter):
        if path is not None:return Path(path)
        from weiview.app.window import ROOT
        dialog=QtWidgets.QFileDialog.getSaveFileName if save else QtWidgets.QFileDialog.getOpenFileName
        value,_=dialog(self,title,str(ROOT/'results'),filter)
        if not value:return None
        result=Path(value)
        return result.with_suffix('.npz') if save and not result.suffix else result

    def save_model(self,path=None):
        if not self.fresh_model():return
        path=self.file_path(path,True,'保存分类器','分类器 (*.npz)')
        if path is None:return
        model=self.model
        self.run('保存分类器',lambda:(classifier.save_classifier(path,model),path)[1],lambda _:self.status.setText('分类器已保存'))

    def load_model(self,path=None):
        path=self.file_path(path,False,'载入分类器','分类器 (*.npz)')
        if path is None:return
        self.run('载入分类器',lambda:classifier.load_classifier(path),lambda model:(self.adopt_model(model),self.status.setText('分类器已载入，可直接 Predict')))

    def provenance(self):
        return dict(format='weiview-pixel-annotations-v1',shape=list(self.volume.shape),spacing=list(self.dataset.spacing),
                    unit=str(self.dataset.unit).replace('μ','µ'),frame=self.frame,channel=self.channel,channel_name=self.channel_name,source_name=Path(self.dataset.source).name)

    def save_annotations(self,path=None):
        path=self.file_path(path,True,'保存标注','标注 (*.npz)')
        if path is None:return
        annotations=self.annotations.copy();metadata=np.asarray(json.dumps(self.provenance(),ensure_ascii=False))
        def save():
            with path.open('wb') as stream:np.savez_compressed(stream,annotations=annotations,metadata=metadata)
            return path
        self.run('保存前景背景标注',save,lambda _:self.status.setText('标注已保存'))

    def load_annotations(self,path=None):
        path=self.file_path(path,False,'载入标注','标注 (*.npz)')
        if path is None:return
        expected=self.provenance()
        def read():
            with np.load(path,allow_pickle=False) as data:
                metadata=json.loads(str(data['metadata'].item()));annotations=data['annotations'].copy()
            if metadata!=expected or annotations.shape!=self.volume.shape or annotations.dtype.kind not in 'ui' or annotations.min()<0 or annotations.max()>2:
                raise ValueError('标注来源、通道、时间或几何与当前图像不一致')
            return annotations.astype(np.uint8,copy=False)
        def accept(annotations):
            self.annotations=annotations;self.history=[];self.counts=np.array([0,np.count_nonzero(annotations==1),np.count_nonzero(annotations==2)])
            self.invalidate()
        self.run('载入前景背景标注',read,accept)

    def reject(self):
        if self.host.busy:
            self.close_after_work=True;self.cancel_compute();return
        super().reject()

    def closeEvent(self,event):
        if self.host.busy:self.close_after_work=True;self.cancel_compute();event.ignore()
        else:super().closeEvent(event)
