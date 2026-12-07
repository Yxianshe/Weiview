"""Scene-bound full-volume mask/distance preview and derived channel actions."""
import copy
from pathlib import Path
import re
import threading
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.data_io.data import VolumeDataset, sample_range
from weiview.preprocessing.mask_channel_core import normalize_parameters, compute_channel
from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import Sections, heading, note
from weiview.app.theme import TOKENS, theme_events


def choice(items):
    widget=QtWidgets.QComboBox();widget.setMinimumContentsLength(8)
    widget.setSizeAdjustPolicy(widget.AdjustToMinimumContentsLengthWithIcon)
    for title,value in items:widget.addItem(title,value)
    widget.setToolTip(widget.currentText());widget.currentTextChanged.connect(widget.setToolTip)
    return widget


def number(text):
    value=text.strip()
    return int(value) if re.fullmatch(r'[+-]?\d+',value) else float(value)


class SpotMaskSections(Sections):
    """A borrowed 3D mask with only per-visible-plane RGBA overlays."""
    def __init__(self):
        super().__init__();self.overlay_mask=None;self.overlays={};self._overlay_keys={}
        theme_events().changed.connect(self._mask_theme)

    def _mask_theme(self):
        self._overlay_keys.clear();self.refresh(force=False)

    def set_overlay(self,mask):
        self.overlay_mask=mask
        if mask is None:
            self._overlay_keys.clear()
            for item in self.overlays.values():item.hide()
        else:self.refresh(force=False)

    def refresh(self,*args,**kwargs):
        super().refresh(*args,**kwargs)
        if self.dataset is None or self.overlay_mask is None:return
        x,y,z=self.indices;sx,sy,sz=self.dataset.spacing
        color=QtGui.QColor(TOKENS['science_interaction']);rgb=[color.red(),color.green(),color.blue()]
        planes={'XY':(self.overlay_mask[z],(sx,sy),z),'XZ':(self.overlay_mask[:,y,:],(sx,sz),y),'YZ':(self.overlay_mask[:,:,x],(sy,sz),x)}
        for plane,(mask,spacing,index) in planes.items():
            if plane not in self.visible_planes():continue
            key=(id(self.overlay_mask),index,spacing,color.name())
            canvas=self.canvases[plane];item=self.overlays.get(plane)
            if item is None:
                item=canvas.scene_.addPixmap(QtGui.QPixmap());item.setZValue(.1);self.overlays[plane]=item
            if self._overlay_keys.get(plane)!=key:
                rgba=np.zeros((*mask.shape,4),np.uint8);rgba[mask]=[*rgb,88]
                image=QtGui.QImage(rgba.data,rgba.shape[1],rgba.shape[0],rgba.strides[0],QtGui.QImage.Format_RGBA8888).copy()
                item.setPixmap(QtGui.QPixmap.fromImage(image));item.setTransform(QtGui.QTransform.fromScale(*spacing));self._overlay_keys[plane]=key
            item.show()
            for line in canvas.crosshair:line.setZValue(1)


class MaskChannelDialog(QtWidgets.QDialog):
    def __init__(self,host,obj,*,ids=None,parameters=None):
        super().__init__(host)
        self.host,self.obj,self.dataset=host,obj,host.dataset
        self.spot_source=obj.get('kind')=='spots' and 'labels' not in obj.get('result',{})
        self.closed=False;self.running=False;self.loading=True;self.revision=0
        self.cancel_event=threading.Event();self.prepared=None;self.binding=None
        self.cache_parameters=None;self.cache_ids=None;self.cache_revision=None
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.finished.connect(self.finished_dialog)
        self.setWindowTitle('掩膜 / 距离变换通道 · '+obj['name']);self.resize(1050,760);self.setMinimumSize(780,580)
        outer=QtWidgets.QVBoxLayout(self);outer.addWidget(heading('掩膜 / 距离通道 · 完整三维预览 → 追加或独立导出'))
        outer.addWidget(note(f'{obj["name"]} · T{obj["frame"]+1} · 体素XYZ {self.dataset.spacing} {self.dataset.unit}；生成新通道，源图像与对象保持。'))
        split=QtWidgets.QSplitter();split.setChildrenCollapsible(False);outer.addWidget(split,1)
        self.controls=QtWidgets.QWidget();left=QtWidgets.QVBoxLayout(self.controls);left.setContentsMargins(4,2,8,4);left.setSpacing(10)
        self.scroll=QtWidgets.QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setMinimumWidth(300);self.scroll.setMaximumWidth(380);self.scroll.setWidget(self.controls);split.addWidget(self.scroll)
        source=QtWidgets.QGroupBox('01 · 来源与范围');form=QtWidgets.QFormLayout(source);form.setRowWrapPolicy(form.WrapLongRows);left.addWidget(source)
        names=self.dataset.channel_names or [f'Channel {i+1}' for i in range(self.dataset.n_channels)]
        self.source_channel=choice([(f'{i+1} · {name}',i) for i,name in enumerate(names)]);form.addRow('强度来源',self.source_channel)
        self.ids=QtWidgets.QLineEdit('' if ids is None else ', '.join(map(str,ids)));self.ids.setPlaceholderText('留空使用全部非零实例');form.addRow('对象 ID',self.ids)
        self.frames=choice([('仅对象所属T，其余为0','object'),('同一几何用于全部T','all')]);form.addRow('时间范围',self.frames)
        form.addRow(note('全部T使用同一对象几何；强度来自各T，不自动重新检测对象。预览为对象所属T的完整3D计算。'))
        if self.spot_source:form.addRow(note('先选择实例ID，再合并真实球 / 椭球内的体素中心。无采样体素的实例与缺失ID分开记录；距离模式为体素中心EDT。'))
        settings=QtWidgets.QGroupBox('02 · 数值定义');form=QtWidgets.QFormLayout(settings);form.setRowWrapPolicy(form.WrapLongRows);left.addWidget(settings)
        self.mode=choice([('内外强度 / 常数填充','intensity'),('外部距离：内部为0','outside_distance'),('内部距离：外部为0','inside_distance'),('有符号：内部负 / 外部正','signed_distance')]);form.addRow('模式',self.mode)
        self.inside_mode=choice([('保留原强度','keep'),('填常数','constant')]);self.outside_mode=choice([('保留原强度','keep'),('填常数','constant')])
        self.inside_value=QtWidgets.QLineEdit('0');self.outside_value=QtWidgets.QLineEdit('0')
        for field in (self.inside_value,self.outside_value):field.textChanged.connect(field.setToolTip)
        form.addRow('内部',self.inside_mode);form.addRow('内部值',self.inside_value);form.addRow('外部',self.outside_mode);form.addRow('外部值',self.outside_value)
        self.distance_dtype=choice([('单精度 float32','float32'),('双精度 float64','float64')]);form.addRow('距离精度',self.distance_dtype)
        self.definition=note('');form.addRow(self.definition)
        left.addWidget(note('追加采用无损共同数据类型；大整数无法与浮点距离值无损合并时，请独立导出距离场。原通道不静默舍入。'))
        left.addStretch()
        right=QtWidgets.QWidget();right_layout=QtWidgets.QVBoxLayout(right);right_layout.setContentsMargins(6,0,0,0)
        self.preview_scroll=QtWidgets.QScrollArea();self.preview_scroll.setWidgetResizable(True)
        self.preview_scroll.setFrameShape(QtWidgets.QFrame.NoFrame);self.preview_scroll.setWidget(right);split.addWidget(self.preview_scroll)
        row=QtWidgets.QHBoxLayout();row.addWidget(heading('完整3D结果的正交切片'),1)
        views=[('结果','result'),('原始强度来源','source')]
        if self.spot_source:views.extend([('掩膜','mask'),('原图 + 掩膜','merge')])
        self.view_mode=choice(views);row.addWidget(self.view_mode);right_layout.addLayout(row)
        self.stack=QtWidgets.QStackedWidget();right_layout.addWidget(self.stack,1)
        placeholder=note('设置参数后计算预览。XY / XZ / YZ 使用同一完整3D结果，不是分别做二维距离变换。');placeholder.setAlignment(QtCore.Qt.AlignCenter);self.stack.addWidget(placeholder)
        self.sections=SpotMaskSections() if self.spot_source else Sections();self.sections.set_mode(True);self.stack.addWidget(self.sections)
        self.range_label=note('');right_layout.addWidget(self.range_label)
        split.setStretchFactor(1,1);split.setSizes([330,700])
        self.status=note('预览不会改变主场景。');self.status.setMaximumHeight(64);outer.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();outer.addLayout(footer)
        self.preview_button=QtWidgets.QPushButton('计算预览');self.preview_button.setProperty('role','run')
        self.apply_button=QtWidgets.QPushButton('追加新通道');self.apply_button.setProperty('role','primary')
        self.export_button=QtWidgets.QPushButton('独立导出…');self.cancel_button=QtWidgets.QPushButton('取消计算');self.close_button=QtWidgets.QPushButton('关闭')
        for button in (self.preview_button,self.apply_button,self.export_button,self.cancel_button):footer.addWidget(button)
        footer.addStretch();footer.addWidget(self.close_button)
        for field in (self.source_channel,self.frames,self.mode,self.inside_mode,self.outside_mode,self.distance_dtype):field.currentIndexChanged.connect(self.changed)
        for field in (self.ids,self.inside_value,self.outside_value):field.textChanged.connect(self.changed)
        self.preview_button.clicked.connect(self.preview);self.apply_button.clicked.connect(self.apply);self.export_button.clicked.connect(self.export_channel)
        self.cancel_button.clicked.connect(lambda:self.cancel_event.set());self.close_button.clicked.connect(self.discard);self.view_mode.currentIndexChanged.connect(self.show_preview)
        for button in self.findChildren(QtWidgets.QPushButton):button.setAutoDefault(False)
        self.set_configuration(parameters or dict(source_channel=obj['channel']),emit=False)
        self.loading=False;self.changed();fit_dialog_size(self)

    def configuration(self):
        mode=self.mode.currentData()
        def value(editor,kind):
            try:return number(editor.text())
            except ValueError:
                if mode!='intensity' or kind!='constant':return 0
                raise ValueError('请输入有效的常数值。') from None
        return normalize_parameters(dict(mode=mode,source_channel=self.source_channel.currentData(),frames=self.frames.currentData(),
            inside_mode=self.inside_mode.currentData(),outside_mode=self.outside_mode.currentData(),
            inside_value=value(self.inside_value,self.inside_mode.currentData()),outside_value=value(self.outside_value,self.outside_mode.currentData()),distance_dtype=self.distance_dtype.currentData()))

    def selected_ids(self):
        text=self.ids.text().strip()
        if not text:return None
        try:
            values=tuple(int(v) for v in re.split(r'[,，;；\s]+',text) if v)
        except ValueError:raise ValueError('对象 ID 须为正整数，以逗号或空格分隔。') from None
        if any(v<=0 or v>2**64-1 for v in values):raise ValueError('对象 ID 须为1至uint64上限的整数。')
        return tuple(sorted(set(values)))

    def set_configuration(self,p,*,emit=False):
        p=normalize_parameters(p);prior=self.loading;self.loading=True
        for key in ('mode','source_channel','frames','inside_mode','outside_mode','distance_dtype'):
            field=getattr(self,key);field.setCurrentIndex(field.findData(p[key]))
        self.inside_value.setText(str(p['inside_value']));self.outside_value.setText(str(p['outside_value']))
        self.inside_value.setCursorPosition(0);self.outside_value.setCursorPosition(0)
        self.loading=prior;self.update_parameters()
        # No public signal is emitted; silent setters still invalidate the UI cache.
        if not prior:self.changed()

    def update_parameters(self):
        intensity=self.mode.currentData()=='intensity'
        for field in (self.inside_mode,self.outside_mode):field.setEnabled(intensity)
        self.inside_value.setEnabled(intensity and self.inside_mode.currentData()=='constant');self.outside_value.setEnabled(intensity and self.outside_mode.currentData()=='constant')
        self.distance_dtype.setEnabled(not intensity)
        text='内部与外部独立选择保留原始强度或填入常数。'
        if not intensity:text=f'距离值单位 {self.dataset.unit}，按物理体素中心计算。内部距离把图像外侧邻接中心当背景；有符号时内部为负。空选区的外部 / 有符号距离未定义。'
        self.definition.setText(text)

    def message(self,text):self.status.setText(text);self.status.setToolTip(text)

    def changed(self,*_):
        if self.loading or self.closed:return
        self.revision+=1;self.prepared=None;self.binding=None;self.cache_parameters=None;self.cache_ids=None
        self.cancel_event.set();self.stack.setCurrentIndex(0);self.range_label.clear();self.update_parameters()
        if self.spot_source:
            self.sections.set_overlay(None);self.sections.dataset=None
        self.message('来源或参数已变化，请计算预览。');self.set_task_enabled(not self.host.busy)

    def cache_current(self,prepared=None):
        if self.closed or self.prepared is None or prepared is not None and self.prepared is not prepared:return False
        try:return self.host.object_channel_binding_valid(self.binding) and self.configuration()==self.cache_parameters and self.selected_ids()==self.cache_ids and self.revision==self.cache_revision
        except (ValueError,TypeError):return False

    def fresh(self):
        if self.cache_current():return True
        if not self.closed:self.changed();self.message('预览已失效，请重新计算后应用或导出。')
        return False

    def job(self,title,work,accepted,*,valid=None,writes=False):
        if self.running or self.host.busy or self.closed:return
        binding=self.host.object_channel_binding(self.obj);revision=self.revision
        self.running=True;event=threading.Event();self.cancel_event=event;self.set_task_enabled(False)
        def calculate():
            try:
                if event.is_set():raise InterruptedError()
                return work(event),None
            except InterruptedError:return None,None
            except (ValueError,TypeError,OSError) as exc:return None,str(exc)
        def done(payload):
            self.running=False
            if self.closed:return
            result,error=payload
            if event.is_set():self.message('已取消；已开始的文件发布可能已完成。' if writes else '已取消，结果未应用。')
            elif not self.host.object_channel_binding_valid(binding) or self.revision!=revision or valid is not None and not valid():self.changed();self.message('来源或参数已改变，迟到结果未应用。')
            elif error:self.message(error)
            elif result is not None:accepted(result)
            self.set_task_enabled(True)
        self.host.run_job(title,calculate,done)

    def preview(self):
        try:p=self.configuration();ids=self.selected_ids();binding=self.host.object_channel_binding(self.obj)
        except (ValueError,TypeError) as exc:self.message(str(exc));return
        dataset=self.dataset;frame=self.obj['frame'];labels=binding[7];revision=self.revision
        def accepted(prepared):
            self.prepared=prepared;self.binding=binding;self.cache_parameters=p;self.cache_ids=ids;self.cache_revision=revision
            self.show_preview();summary=prepared['result']['summary'];self.message(f'完整3D预览完成 · 选区 {summary["selected_voxel_count"]:,} 体素；尚未追加通道。')
        def valid():
            try:return self.configuration()==p and self.selected_ids()==ids
            except (ValueError,TypeError):return False
        def calculate(event):
            volume=dataset.volume(frame,p['source_channel'])
            if volume.dtype.kind=='b':volume=volume.astype(np.uint8) if p['mode']=='intensity' else volume.view(np.uint8)
            if self.spot_source:
                from weiview.spots.spot_mask import prepare_spot_channel
                return prepare_spot_channel(volume,labels,dataset.spacing,p,frame=frame,ids=ids,cancel=event.is_set)
            return dict(frame=frame,result=compute_channel(volume,labels,dataset.spacing,p,ids=ids,cancel=event.is_set))
        self.job('计算掩膜 / 距离预览',calculate,accepted,valid=valid)

    def show_preview(self,*_):
        if self.closed or self.prepared is None:return
        if self.spot_source and not self.cache_current():self.changed();return
        summary=self.prepared['result']['summary'];data=self.prepared['result']['data'];p=self.cache_parameters
        positions=list(self.sections.indices)
        if self.spot_source:self.sections.set_overlay(None)
        if self.view_mode.currentData() in ('source','merge'):
            dataset=self.dataset;states=[dict(low=0,high=1,gamma=1,color=[1,1,1],visible=False) for _ in range(dataset.n_channels)]
            low,high=sample_range(dataset.volume(self.obj['frame'],p['source_channel']));states[p['source_channel']].update(low=low,high=high,visible=True);frame=self.obj['frame']
        elif self.view_mode.currentData()=='mask':
            mask=self.prepared['spot_mask']['mask']
            dataset=VolumeDataset(mask.view(np.uint8)[None,None],spacing=self.dataset.spacing,unit=self.dataset.unit,channel_names=['掩膜'])
            states=[dict(low=0,high=1,gamma=1,color=[1,1,1],visible=True)];frame=0
        else:
            dataset=VolumeDataset(data[None,None],spacing=self.dataset.spacing,unit=self.dataset.unit,channel_names=['预览'])
            low,high=sample_range(data);states=[dict(low=low,high=high,gamma=1,color=[1,1,1],visible=True)];frame=0
        self.sections.set_dataset(dataset,states,frame)
        if self.view_mode.currentData()=='merge':self.sections.set_overlay(self.prepared['spot_mask']['mask'])
        if self.stack.currentIndex()==1:
            self.sections.set_cursor('XY',positions[0],positions[1]);self.sections.set_cursor('XZ',positions[0],positions[2])
        self.stack.setCurrentIndex(1)
        unit=self.dataset.unit if p['mode']!='intensity' else '原始强度值'
        value_range='无有限值' if summary['finite_min'] is None else f'{summary["finite_min"]:.6g} … {summary["finite_max"]:.6g}'
        self.range_label.setText(f'结果 {data.dtype} · 范围 {value_range} · {unit} · 非有限 {summary["nonfinite_count"]}')
        self.range_label.setToolTip(f'完整有限范围：{summary["finite_min"]} … {summary["finite_max"]}；显示范围经过格式化，数据未修改。')

    def finish_job(self):
        self.running=False
        if not self.closed:self.set_task_enabled(True)

    def apply(self):
        if self.running or self.host.busy or not self.fresh():return
        prepared=self.prepared;event=threading.Event();self.cancel_event=event;self.running=True;self.set_task_enabled(False)
        def accepted(_):
            if self.closed:return
            self.closed=True;super(MaskChannelDialog,self).done(QtWidgets.QDialog.Accepted)
        self.host.create_object_channel(self.obj,self.cache_ids,parameters=self.cache_parameters,prepared=prepared,cancel_event=event,
            accept_if=lambda:self.cache_current(prepared),on_done=accepted,on_error=self.message,on_finished=self.finish_job)

    def export_channel(self):
        if self.running or self.host.busy or not self.fresh():return
        prepared=self.prepared;p=dict(self.cache_parameters);ids=self.cache_ids;dataset=self.dataset;labels=self.binding[7];frame=self.obj['frame']
        source={k:copy.deepcopy(self.obj[k]) for k in ('id','scene_uid','name','kind','frame','channel') if k in self.obj}
        path,selected=QtWidgets.QFileDialog.getSaveFileName(self,'独立导出掩膜 / 距离通道',str(Path(__file__).resolve().parents[2]/'results'/'mask_channel.npy'),'NPY (*.npy);;NPZ (*.npz);;OME TIFF (*.ome.tif)')
        if not path or self.closed:return
        extension=next((ext for ext in ('.npy','.npz','.ome.tif') if '*'+ext in selected.lower()),None)
        if extension and not path.lower().endswith(extension):
            base=next((path[:-len(ext)] for ext in ('.ome.tiff','.ome.tif','.npy','.npz','.tiff','.tif') if path.lower().endswith(ext)),path)
            path=base+extension
        if not self.cache_current(prepared):self.changed();self.message('选择文件期间来源或参数已变化，未启动导出。');return
        from weiview.preprocessing.mask_channel_workflow import build_channel, export_channel
        def write(event):
            result=build_channel(dataset,labels,p,frame=frame,ids=ids,name=self.obj['name']+' · 通道',prepared=prepared,append=False,cancel=event.is_set)
            record=copy.deepcopy(result['record']);record['source_object']=source
            return export_channel(path,result['dataset'],record,cancel=event.is_set)
        self.job('导出独立通道',write,lambda files:self.message('已导出通道与标定 / 参数记录：'+str(files[0])),valid=lambda:self.cache_current(prepared),writes=True)

    def set_task_enabled(self,enabled):
        idle=enabled and not self.running and not self.closed
        self.controls.setEnabled(idle);self.view_mode.setEnabled(idle);self.preview_button.setEnabled(idle)
        ready=idle and self.cache_current();self.apply_button.setEnabled(ready);self.export_button.setEnabled(ready)
        self.cancel_button.setEnabled(self.running);self.close_button.setEnabled(True)

    def discard(self):
        if self.closed:return
        self.cancel_event.set();self.closed=True;super().done(QtWidgets.QDialog.Rejected)

    def finished_dialog(self,*_):
        self.closed=True;self.cancel_event.set()

    def reject(self):self.discard()

    def closeEvent(self,event):
        self.cancel_event.set();self.closed=True;super().closeEvent(event)
