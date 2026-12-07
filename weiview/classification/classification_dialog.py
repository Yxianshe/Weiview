"""Named object classifications: immutable preview, metadata apply and profiles."""
from copy import deepcopy
from threading import Event

from PyQt5 import QtCore, QtWidgets

from weiview.classification.classification_controls import ClassificationControls
from weiview.classification.classifications import normalize_config, classify_rows, annotate_result
from weiview.rendering.rendering import VolumeView, color_instances
from weiview.measurements.statistics_model import StatisticsModel, StatisticsProxy
from weiview.app.widgets import note


class _MemberProxy(StatisticsProxy):
    def __init__(self, parent=None):
        super().__init__(parent); self._ids=None

    def set_ids(self, ids):
        ids=None if ids is None else frozenset(ids)
        if ids==self._ids:return
        self.beginResetModel();self._ids=ids;self._filter_rows();self.endResetModel()

    def _filter_rows(self):
        super()._filter_rows()
        source=self.sourceModel()
        if self._ids is None or source is None:return
        self._row_map=[row for row in self._row_map if int(source._rows[row]['id']) in self._ids]
        self._reverse_map=[-1]*len(source._rows)
        for proxy_row,source_row in enumerate(self._row_map):self._reverse_map[source_row]=proxy_row


class ClassificationDialog(QtWidgets.QDialog):
    def __init__(self,host,obj=None,*,profile_kind=None,configuration=None):
        super().__init__(host)
        self.host,self.obj,self.profile_kind=host,obj,profile_kind
        self.dataset=host.dataset;self.data_source=self.dataset.data;self.spacing=tuple(self.dataset.spacing);self.unit=self.dataset.unit
        self.base_result=obj['result'] if obj else None
        self.frame=obj['frame'] if obj else host.current_frame;self.channel=obj['channel'] if obj else max(0,host.channel_combo.currentIndex())
        self.base_configuration=deepcopy(obj['params'].get('classifications') if obj else host.classification_profiles.get(profile_kind))
        self.rows=self.base_result.get('rows',[]) if obj else []
        self._closed=False;self.running=False;self.cancel_event=Event();self._revision=0;self._context=None
        self.classified=None;self.preview_result=None;self.member_statistics_rows=None
        self.base_color_by=obj.get('color_by','uniform') if obj else 'uniform'
        self.base_scalar_colors=deepcopy(obj.get('scalar_colors')) if obj else None
        title='创建分类规则 · '+host.kind_combo.itemText(host.kind_combo.findData(profile_kind)) if profile_kind else '分类 / 标签分组 · '+obj['name']
        self.setWindowTitle(title);self.resize(1200,800);self.setMinimumSize(760,560)
        layout=QtWidgets.QVBoxLayout(self)
        self.header=note(('属性规则可随创建参数保存并用于批处理；不使用当前对象的手工ID。' if profile_kind else
                          f'T {self.frame+1} · 通道 {self.channel+1} · {self.unit}。各组可重叠；原始图像、几何和已有自由标签保持。'))
        layout.addWidget(self.header)
        split=QtWidgets.QSplitter();layout.addWidget(split,1)
        left=QtWidgets.QWidget();ll=QtWidgets.QVBoxLayout(left);ll.setContentsMargins(0,0,0,0);split.addWidget(left)
        self.view=None
        if obj:
            inner=QtWidgets.QSplitter(QtCore.Qt.Vertical);ll.addWidget(inner,1)
            self.view=VolumeView();inner.addWidget(self.view)
            lower=QtWidgets.QWidget();tl=QtWidgets.QVBoxLayout(lower);tl.setContentsMargins(0,0,0,0);inner.addWidget(lower)
            inner.setSizes([430,200])
            bar=QtWidgets.QHBoxLayout();ll.addLayout(bar)
            self.fit_button=QtWidgets.QPushButton('适应视图');self.fit_button.clicked.connect(lambda:self.view.fit(True));bar.addWidget(self.fit_button)
            self.parallel=QtWidgets.QCheckBox('正交相机');self.parallel.setChecked(True);self.parallel.toggled.connect(self.view.set_parallel);bar.addWidget(self.parallel)
            self.select_button=QtWidgets.QPushButton('在主视图选择成员');self.select_button.clicked.connect(self.select_in_scene);bar.addWidget(self.select_button)
            self.statistics_button=QtWidgets.QPushButton('成员统计…');self.statistics_button.clicked.connect(self.show_group_statistics);bar.addWidget(self.statistics_button)
        else:
            tl=ll
            tl.addWidget(note('此页配置后续检测结果的分类。没有检测结果时可设置属性名称和数值范围；预览仅验证规则格式。手工ID组不能用于新数据。'))
        self.model=StatisticsModel(self);self.model.set_rows(self.rows)
        self.proxy=_MemberProxy(self);self.proxy.setSourceModel(self.model)
        self.table=QtWidgets.QTableView();self.table.setModel(self.proxy);self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows);self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True);self.table.horizontalHeader().setDefaultSectionSize(105)
        self.table.setMinimumHeight(108);tl.addWidget(self.table,1)
        self.filter_group=QtWidgets.QCheckBox('表格只显示当前分组成员');self.filter_group.toggled.connect(self.current_group_changed);tl.addWidget(self.filter_group)
        self.member_note=note('选择分类组后，预览成员以黄色高亮；修改分组不会直接改写对象。');tl.addWidget(self.member_note)
        common=['x','y','z','volume','voxel_count','mean_intensity']
        fields=common+(['radius','diameter','quality','peak_intensity'] if profile_kind=='spots' else ['max_intensity','sum_intensity'])
        if profile_kind in ('surface','cells'):
            from weiview.surfaces.voxel_morphology import MORPHOLOGY_FIELDS
            fields+=list(MORPHOLOGY_FIELDS)
        self.controls=ClassificationControls(self.rows,configuration,fields=fields if profile_kind else None)
        if profile_kind and hasattr(self.controls,'set_portable'):self.controls.set_portable(True)
        self.scroll=QtWidgets.QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setWidget(self.controls);self.scroll.setMinimumWidth(350)
        split.addWidget(self.scroll);split.setSizes([785,380])
        self.status=note('先预览，再应用。');layout.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();layout.addLayout(footer)
        self.colorize=QtWidgets.QCheckBox('按分类着色',self);self.colorize.setChecked(True);self.colorize.setVisible(obj is not None);footer.addWidget(self.colorize)
        self.colorize.toggled.connect(self.refresh_preview_colors)
        footer.addStretch()
        footer.addWidget(self.controls.preview_button)
        self.cancel_button=QtWidgets.QPushButton('取消任务');self.cancel_button.clicked.connect(self.cancel_job);footer.addWidget(self.cancel_button)
        self.apply_button=QtWidgets.QPushButton('保存创建规则' if profile_kind else '应用分类');self.apply_button.setProperty('role','primary');self.apply_button.clicked.connect(self.apply);footer.addWidget(self.apply_button)
        self.discard_button=QtWidgets.QPushButton('放弃并关闭');self.discard_button.clicked.connect(self.reject);footer.addWidget(self.discard_button)
        self.controls.configurationChanged.connect(self.invalidate)
        self.controls.previewRequested.connect(self.preview)
        self.controls.currentGroupChanged.connect(self.current_group_changed)
        self.controls.manualSelectionRequested.connect(self.use_selected_ids)
        self.finished.connect(self._finished)
        for button in self.findChildren(QtWidgets.QPushButton):button.setAutoDefault(False)
        if self.view:
            channel={**host.channels[self.channel],'visible':True,'opacity':.3}
            self.view.set_data([self.dataset.volume(self.frame,self.channel)],self.spacing,[channel],unit=self.unit);self.view.volume.SetVisibility(False)
            self.view.add_object('classification-preview',obj['kind'],self.base_result,self.spacing,obj['color'])
            self.view.set_parallel(True);self.view.fit(True)
            self.refresh_preview_colors()
        self.set_task_enabled(True)
        if profile_kind:
            left.hide();self.controls.histogram.hide()
            self.setMinimumSize(620,520);self.resize(760,760)
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def source_valid(self):
        if (self._closed or self.host.dataset is not self.dataset or self.dataset.data is not self.data_source
                or tuple(self.dataset.spacing)!=self.spacing or self.dataset.unit!=self.unit):return False
        if self.obj:
            return (any(o is self.obj for o in self.host.objects) and self.obj['result'] is self.base_result
                    and self.obj['frame']==self.frame and self.obj['channel']==self.channel
                    and self.obj['params'].get('classifications')==self.base_configuration)
        return self.host.classification_profiles.get(self.profile_kind)==self.base_configuration

    def ready(self):
        if self._closed or self.running or self.host.busy:return False
        if not self.source_valid():self.status.setText('原数据、对象或已保存规则已改变，请关闭后重新打开。');return False
        return True

    def configuration(self):
        return normalize_config(self.controls.configuration(),portable=bool(self.profile_kind))

    def invalidate(self,*_):
        if self._closed:return
        had_preview=self.preview_result is not None
        self._revision+=1;self.classified=None;self._context=None;self.preview_result=None
        self.controls.set_counts(None)
        self.proxy.set_ids(None)
        if had_preview:
            self.model.set_rows(self.rows)
            self.refresh_preview_colors()
        self.current_group_changed()
        self._clear_member_statistics()
        self.set_task_enabled(not self.host.busy)
        self.status.setText('规则已改变，请重新预览。')

    def refresh_preview_colors(self,*_):
        if self._closed or not self.view:return
        colorized=self.preview_result is not None and self.colorize.isChecked()
        key='classification' if colorized else self.base_color_by
        rows=self.preview_result['rows'] if colorized else self.rows
        mode=key if key in ('uniform','id','classification') else 'statistic'
        color_instances(self.view.objects['classification-preview'],rows,mode,key,
                        settings=None if colorized else self.base_scalar_colors)
        self.view.request_render()

    def set_task_enabled(self,enabled):
        if self._closed:return
        idle=bool(enabled and not self.running and self.source_valid())
        self.controls.set_busy(not idle);self.table.setEnabled(idle);self.filter_group.setEnabled(idle)
        self.apply_button.setEnabled(idle and self.classified is not None)
        self.discard_button.setEnabled(bool(enabled and not self.running));self.cancel_button.setEnabled(self.running and not self.cancel_event.is_set())
        self.cancel_button.setVisible(self.running)
        self.colorize.setEnabled(idle)
        if self.view:
            self.view.setEnabled(idle)
            for field in (self.fit_button,self.parallel):field.setEnabled(idle)
            for field in (self.select_button,self.statistics_button):field.setEnabled(idle and self.classified is not None)

    def preview(self):
        if not self.ready():return
        self.invalidate()
        try:config=self.configuration()
        except (ValueError,TypeError,OverflowError) as exc:self.status.setText(str(exc));return
        revision=self._revision
        self.running=True;self.cancel_event=Event();event=self.cancel_event;self.set_task_enabled(False)
        def calculate():
            try:
                classified=classify_rows(self.rows,config,cancel=event.is_set)
                result=annotate_result(self.base_result,classified,cancel=event.is_set) if self.obj else None
                return dict(value=classified,result=result)
            except InterruptedError:return dict(cancelled=True)
            except (ValueError,TypeError,OverflowError) as exc:return dict(error=str(exc))
        def done(payload):
            if self._closed:return
            if event.is_set() or payload.get('cancelled'):self.status.setText('已取消，原对象保持。');return
            try:same=self.configuration()==config
            except (ValueError,TypeError,OverflowError):same=False
            if not self.source_valid() or revision!=self._revision or not same:self.status.setText('来源或规则已改变，迟到预览已丢弃。');return
            if payload.get('error'):self.status.setText(payload['error']);return
            self.classified=payload['value'];self._context=(revision,config);self.preview_result=payload['result']
            if self.preview_result is not None:
                self.model.set_rows(self.preview_result['rows'])
                self.refresh_preview_colors()
            self.controls.set_counts(self.classified['report']);self.current_group_changed()
            report=self.classified['report'];missing=sum(len(ids) for ids in report['unknown_manual_ids'].values())
            self.status.setText('规则格式有效，保存后用于后续检测。' if self.profile_kind else
                                f'预览：{report["classified_count"]}/{report["row_count"]} 个实例归类，{report["assignment_count"]} 次成员关系。'+(f' {missing} 个不存在的手工ID未匹配。' if missing else '')+' 尚未应用。')
        if not self.host.run_job('预览分类规则',calculate,done,on_finished=self.task_finished):self.task_not_started()

    def task_not_started(self):
        self.task_finished()
        self.status.setText('任务尚未结束，稍后可重试。')

    def task_finished(self):
        if self._closed:return
        self.running=False;self.set_task_enabled(not self.host.busy)

    def cancel_job(self):
        if not self.running:return
        self.cancel_event.set();self.invalidate();self.cancel_button.setEnabled(False);self.status.setText('正在取消；完成后丢弃结果。')

    def _group_ids(self):
        if self.classified is not None and not self.preview_is_current():
            self.invalidate();return ()
        key=self.controls.current_group_id()
        group=next((g for g in self.classified['groups'] if g['id']==key),None) if self.classified else None
        return tuple(group['ids']) if group else ()

    def current_group_changed(self,*_):
        if self._closed:return
        ids=self._group_ids();self.proxy.set_ids(ids if self.filter_group.isChecked() and self.classified else None)
        if self.view:self.view.selection.set_selection({'classification-preview':ids})
        self.member_note.setText(f'当前分组 {len(ids)} 个成员，黄色高亮。' if self.classified else '预览后查看分组成员。')
        if self.classified and self._showing_member_statistics():self.show_group_statistics(show=False)

    def select_in_scene(self):
        if not self.ready() or self.classified is None or not self.obj:return
        if not self.require_current_preview():return
        self.host.view.selection.set_selection({self.obj['id']:self._group_ids()},emit=True)

    def show_group_statistics(self,*,show=True):
        if self.classified is None or not self.obj or (show and not self.ready()):return
        if not self.require_current_preview():return
        ids=set(self._group_ids())
        self.member_statistics_rows=[row for row in self.preview_result['rows'] if int(row['id']) in ids]
        self.host.set_statistics(self.member_statistics_rows,'分类预览 · 尚未应用 · '+self.obj['name'],source_object=self.obj,show=show)

    def _showing_member_statistics(self):
        return self.member_statistics_rows is not None and self.host.stats_model.source_rows() is self.member_statistics_rows

    def _clear_member_statistics(self):
        if self._showing_member_statistics():
            if any(obj is self.obj for obj in self.host.objects):
                self.host.set_statistics(self.host.scene_rows(self.obj),self.obj['name'],source_object=self.obj,show=False)
            else:self.host.set_statistics([],'对象统计',show=False)
        self.member_statistics_rows=None

    def use_selected_ids(self):
        if not self.ready() or not self.obj:return
        ids=[int(self.model.row_record(self.proxy.mapToSource(i).row())['id']) for i in self.table.selectionModel().selectedRows()]
        if not ids:ids=self.host.selected_scene_ids(self.obj)
        try:self.controls.use_selected_ids(ids)
        except (ValueError,TypeError) as exc:self.status.setText(str(exc))

    def apply(self):
        if not self.ready() or self.classified is None or self._context is None:return
        if not self.require_current_preview():return
        try:config=self.configuration()
        except (ValueError,TypeError,OverflowError) as exc:self.status.setText(str(exc));return
        if self._context!=(self._revision,config):self.invalidate();self.status.setText('预览已失效，请重新预览。');return
        if self.profile_kind:
            self.host.set_classification_profile(self.profile_kind,config,enabled=True);self.accept();return
        self.running=True;self.cancel_event=Event();self.set_task_enabled(False)
        if not self.host.classify_object(self.obj,config,prepared=self.preview_result,colorize=self.colorize.isChecked(),
                                        on_done=self.accept,on_discard=self.application_discarded,cancel_event=self.cancel_event,
                                        on_finished=self.task_finished,accept_if=self.preview_is_current):self.task_not_started()

    def application_discarded(self):
        if not self._closed:self.status.setText('已取消或来源/规则改变；分类未应用。')

    def preview_is_current(self):
        if self.classified is None or self._context is None or not self.source_valid():return False
        try:return self._context==(self._revision,self.configuration())
        except (ValueError,TypeError,OverflowError):return False

    def require_current_preview(self):
        if self.preview_is_current():return True
        self.invalidate();self.status.setText('预览已失效，请重新预览。');return False

    def _finished(self,*_):
        if self._closed:return
        self._closed=True;self.cancel_event.set()
        self._clear_member_statistics()
        if self.view:self.view.close_renderer()

    def reject(self):
        if not self.running and not self.host.busy:super().reject()

    def closeEvent(self,event):
        if self.running or self.host.busy:event.ignore()
        else:super().closeEvent(event)
