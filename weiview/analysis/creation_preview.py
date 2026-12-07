"""One unapplied creation batch; the normal actor/result owners remain authoritative."""
from copy import deepcopy
from PyQt5 import QtCore,QtWidgets
from weiview.app.widgets import note

OBJECT_KINDS=('spots','surface','cells','filaments','tracks')
PREVIEW_GUIDANCE='计算预览后，可应用结果或调整参数重新计算。'


class CreationPreviewMixin:
    def build_creation_footer(self,layout,options_layout):
        self.creation_footer=QtWidgets.QWidget()
        box=QtWidgets.QVBoxLayout(self.creation_footer);box.setContentsMargins(8,4,8,4);box.setSpacing(4)
        self.preview_status=note(PREVIEW_GUIDANCE)
        box.addWidget(self.preview_status)
        options,options_box=self._settings_card('结果应用方式')
        self.creation_target=QtWidgets.QComboBox()
        self.creation_target.addItem('应用为新对象','new');self.creation_target.addItem('替换选中对象（可撤销）','replace')
        options_box.addWidget(self.creation_target)
        self.preview_only=QtWidgets.QCheckBox('预览时暂时隐藏已有对象');self.preview_only.setChecked(True)
        self.preview_only.toggled.connect(self.refresh_creation_preview);options_box.addWidget(self.preview_only)
        self.creation_hide_previous=QtWidgets.QCheckBox('应用后隐藏同类旧结果');self.creation_hide_previous.setChecked(True)
        options_box.addWidget(self.creation_hide_previous)
        options_layout.insertWidget(options_layout.count()-1,options)
        self.creation_options=options
        row=QtWidgets.QHBoxLayout()
        self.apply_creation_button=QtWidgets.QPushButton('应用预览')
        self.apply_creation_button.setProperty('role','primary');self.apply_creation_button.clicked.connect(self.apply_creation_preview)
        self.cancel_creation_button=QtWidgets.QPushButton('取消预览');self.cancel_creation_button.clicked.connect(self.cancel_creation_preview)
        row.addWidget(self.apply_creation_button);row.addWidget(self.cancel_creation_button);box.addLayout(row)
        from weiview.app.widgets import NoWheelEdits
        self._creation_no_wheel=NoWheelEdits(self.creation_footer);self.creation_target.installEventFilter(self._creation_no_wheel)
        layout.addWidget(self.creation_footer)
        scope=self.creation_time_scope
        editors=[widget for _,widget in self.param_rows.values()]
        editors.extend((self.channel_combo,self.crop_scope,scope.modeCombo,scope.firstSpin,scope.lastSpin))
        for editor in editors:
            if isinstance(editor,QtWidgets.QComboBox):signal=editor.currentIndexChanged
            elif isinstance(editor,QtWidgets.QCheckBox):signal=editor.toggled
            else:signal=editor.valueChanged
            signal.connect(self.creation_inputs_changed)
        self.creation_full_image_final.toggled.connect(self.update_creation_controls)
        self.update_creation_controls()

    def preview_analysis(self):
        self.run_analysis(preview=self.kind_combo.currentData() in OBJECT_KINDS)

    def _creation_binding(self):
        ds=self.dataset
        return (ds,ds.data,tuple(ds.shape),tuple(ds.spacing),ds.unit,tuple(ds.channel_names))

    def _creation_current(self,binding):
        return (self.dataset is binding[0] and self.dataset.data is binding[1]
                and self._creation_binding()[2:]==binding[2:])

    def creation_inputs(self):
        kind=self.kind_combo.currentData()
        scope=self.creation_time_scope;mode=scope.modeCombo.currentData()
        time_scope=(mode,scope.firstSpin.value(),scope.lastSpin.value()) if mode=='range' else (mode,)
        bounds=tuple((lo.value(),hi.value()) for lo,hi in self.roi_fields) if self.crop_scope.isChecked() else None
        return (kind,self.channel_combo.currentIndex(),self.current_params(),
                time_scope if kind!='tracks' else None,bounds if kind!='tracks' else None)

    def creation_inputs_changed(self,*_):
        pending=self._pending_creation
        if pending is not None and pending['inputs']!=self.creation_inputs():
            self.cancel_creation_preview(message='创建参数、通道或范围已改变，请重新计算预览。')

    def _preview_target_current(self,pending):
        target=pending['target']
        return target is None or (self.selected_object() is target and any(obj is target for obj in self.objects)
                                  and target['result'] is pending['original'])

    def stage_creation_preview(self,records,inputs,source_frame,target,original):
        previous=self._pending_creation
        pending=dict(records=records,binding=self._creation_binding(),target=target,
                     original=original,inputs=inputs,source_frame=source_frame,
                     color=target['color'] if target else self.next_object_color(),
                     count=sum(len(record['result'].get('rows',[])) for record in records))
        self._pending_creation=pending
        try:self.refresh_creation_preview(force=True)
        except Exception:
            self._pending_creation=previous;self.refresh_creation_preview(force=True);raise
        self.update_creation_controls();self.pages.setCurrentWidget(self.view)

    def refresh_creation_preview(self,*_,force=False):
        pending=self._pending_creation;record=None
        if pending:
            record=next((r for r in pending['records'] if r['frame'] in (-1,self.current_frame) and r['result'].get('rows')),None)
        key=id(record) if record else None
        if force or key!=self._creation_preview_key:
            actor=None
            if record:
                actor=self.view.make_actor(record['kind'],record['result'],self.dataset.spacing,pending['color'])
                actor.PickableOff()
            if self._creation_preview_actor is not None:self.view.renderer.RemoveActor(self._creation_preview_actor)
            self._creation_preview_actor=actor;self._creation_preview_key=key
            if actor is not None:self.view.renderer.AddActor(actor)
        for obj in self.objects:self.view.set_object_visible(obj['id'],self.object_visible(obj),refresh_selection=False)
        self.view.selection.refresh_visibility();self.view.scene_text.invalidate();self.view.request_render()
        if pending is not None:
            frames=[r['frame']+1 for r in pending['records'] if r['frame']>=0]
            title=f'T {frames[0]}' if len(frames)==1 else f'T {frames[0]}–{frames[-1]}' if frames else '全部时间帧'
            status=f'C {pending["records"][0]["channel"]+1} · {title} · {pending["count"]} 个预览结果'
            if frames and self.current_frame+1 not in frames:status+='。当前帧在预览范围外。'
            elif record is None and pending['count']:status+='。当前帧无检测结果。'
            self.preview_status.setText(status)

    def cancel_creation_preview(self,*,message=PREVIEW_GUIDANCE):
        restore=self._pending_creation is not None or self._creation_preview_actor is not None
        if self._creation_preview_actor is not None:self.view.renderer.RemoveActor(self._creation_preview_actor)
        self._creation_preview_actor=None;self._creation_preview_key=None;self._pending_creation=None
        if restore:self.refresh_creation_preview()
        self.preview_status.setText(message);self.update_creation_controls()

    def update_creation_controls(self):
        pending=self._pending_creation;ready=not self.busy
        full_image=self.creation_final_enabled()
        self.apply_creation_button.setText('创建全图' if full_image else '应用预览')
        self.apply_creation_button.setEnabled(ready and bool(pending and (pending['count'] or full_image)))
        self.cancel_creation_button.setEnabled(ready and pending is not None)
        self.creation_target.setEnabled(ready and pending is None)
        self.creation_footer.setVisible(self.kind_combo.currentData() in OBJECT_KINDS)
        self.creation_options.setVisible(self.kind_combo.currentData() in OBJECT_KINDS)

    def apply_creation_preview(self):
        pending=self._pending_creation
        if self.busy or not pending:return
        if not self._creation_current(pending['binding']) or pending['inputs']!=self.creation_inputs():
            self.cancel_creation_preview(message='来源或创建设置已改变，请重新计算预览。');return
        if not self._preview_target_current(pending):
            self.cancel_creation_preview(message='替换对象已改变，请重新计算预览。');return
        if self.creation_final_enabled():
            self.run_analysis(preview=True,final_preview=pending)
        else:
            self.commit_creation_preview(pending,pending['records'])

    def commit_creation_preview(self,pending,records):
        if not any(r['result'].get('rows') for r in records):
            self.preview_status.setText('未检测到对象，请调整阈值或尺寸后重新计算。');return
        target=pending['target']
        if target is not None:
            old=target['result'];params=deepcopy(target['params'])
            params['_previous_creation_scope']=deepcopy(target.get('creation_scope'))
            self.replace_object_result(target,records[0]['result'])
            self.object_history.setdefault(target['id'],[]).append((old,params));self.object_history[target['id']]=self.object_history[target['id']][-2:]
            target['params']=deepcopy(records[0]['params'])
            if 'creation_scope' in records[0]:target['creation_scope']=deepcopy(records[0]['creation_scope'])
            created=[target]
        else:
            previous=list(self.objects);created=self._append_scene_objects(records,refresh_ui=False)
            if self.creation_hide_previous.isChecked():
                scopes={(o['kind'],o['channel'],o['frame']) for o in created}
                for old in previous:
                    if (old['kind'],old['channel'],old['frame']) in scopes:old['visible']=False
        self.cancel_creation_preview()
        selected=next((o for o in created if o['frame'] in (-1,self.current_frame)),created[0])
        if selected['frame']>=0:self.time_slider.setValue(selected['frame'])
        self._show_accepted_object(selected)
        message='已替换对象。可在对象页撤销。' if target is not None else '已创建对象。Ctrl+S 保存完整项目。'
        self.statusBar().showMessage(message,10000)
