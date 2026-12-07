"""Current-label boundary sessions in the existing Board and label job owner."""
from copy import deepcopy
from PyQt5 import QtCore,QtWidgets


class ContourBoundaryController(QtCore.QObject):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.board=owner.contour_board;self.session=None
        self._idle_status=self.board.status.text()
        row=QtWidgets.QHBoxLayout()
        self.begin_button=self.board._button('提取当前实例边界',self.begin)
        self.begin_button.setToolTip('从当前标签提取本层边界（含孔洞）；编辑后替换此ID在本层的区域，不重放旧绘制历史。')
        self.cancel_button=self.board._button('取消边界编辑',self.cancel)
        row.addWidget(self.begin_button,1);row.addWidget(self.cancel_button,1)
        self.board.controls.layout().insertLayout(1,row)
        self.board._connect(owner.mode.currentIndexChanged,self.mode_changed)
        self.sync()

    @property
    def active(self):return self.session is not None

    def sync(self):
        o=self.owner;ready=not o._closed and not o.host.busy and not o.running and o.source_valid()
        self.begin_button.setEnabled(ready and not self.active and not self.board.records)
        self.cancel_button.setVisible(self.active);self.cancel_button.setEnabled(ready and self.active)
        self.board.capture.setEnabled(ready and not self.active)
        if self.active:
            scope=self.session['scope']
            self.board.status.setText(f"边界编辑 · {scope['plane']} {scope['index']} · ID{scope['label_id']}\n只替换当前层；清空轮廓后替换可删除本层。")
            for field in (o.plane,o.slice,o.index,o.instance,o.new_id_button,o.start_slice,o.end_slice,o.interpolate_button):field.setEnabled(False)
            o.apply_button.setEnabled(False);o.undo_button.setEnabled(False)
        self.board.commit_button.setText('替换当前切片' if self.active else '加入标签草稿')
        self.board.commit_button.setEnabled(ready and self.board.capture_enabled() and (bool(self.board.records) or self.active))
        self.board.commit_button.setToolTip('空轮廓会删除此实例在当前切片的区域；其他切片保留。' if self.active else '')

    def begin(self,*_):
        o=self.owner
        if not o._ready() or self.active:return
        if self.board.records or o.canvas.vertices or o._autofit_pending is not None or o.image_contour.pinned is not None:
            o.status.setText('请先使用或取消待处理轮廓，再提取当前边界。');return
        if o.mode.currentData()!='contour':return
        try:scope=dict(plane=o.plane.currentText(),index=o.index.value(),label_id=o.target_id())
        except ValueError as exc:o.status.setText(str(exc));return
        labels=o.labels
        def calculate(event):
            from weiview.contours.contour_boundary import extract_boundary
            try:return extract_boundary(labels,**scope,cancel=event.is_set)
            except ValueError as exc:return dict(error=str(exc))
        def done(value):
            if 'error' in value:o.status.setText(value['error']);return
            self.resume(scope,[value['record']],value['baseline'])
        o._run_draft_job('提取当前切片边界',calculate,done)

    def resume(self,scope,records,baseline=None):
        o=self.owner
        o.mode.setCurrentIndex(o.mode.findData('contour'));o.plane.setCurrentText(scope['plane'])
        o.index.setValue(scope['index']);o.instance.setText(str(scope['label_id']))
        if baseline is None:
            baseline=o.labels[o.selection()].copy();baseline.flags.writeable=False
        self.session=dict(scope=deepcopy(scope),baseline=baseline)
        o.image_contour.invalidate();o.canvas.clear_contour();self.board.capture.setChecked(True)
        self.board.restore_records(records);self.board.draw.setChecked(False)
        o.status.setText(f"编辑当前边界：{scope['plane']} · 切片{scope['index']} · ID{scope['label_id']}；检查后替换，或取消。")
        o.set_task_enabled(not o.host.busy);o.update_state()

    def cancel(self,*_):
        if not self.active:return
        self.owner.canvas.clear_contour();self.owner.image_contour.invalidate();self.owner.cancel_autofit()
        self.finish();self.board.reset_pending()
        if not self.owner._closed:
            self.owner.set_task_enabled(not self.owner.host.busy);self.owner.update_state()
            self.owner.status.setText('边界编辑已取消，标签保持。')

    def mode_changed(self,*_):
        if self.active and self.owner.mode.currentData()!='contour':self.cancel()

    def finish(self):
        self.session=None;self.board.status.setText(self._idle_status)

    def commit(self):
        o=self.owner
        if not self.active or not o._ready():return
        if o.canvas.vertices:
            o.status.setText('请先闭合或取消未完成轮廓，再替换当前切片。');return
        if o._autofit_pending is not None or o.image_contour.pinned is not None:
            o.status.setText('请先使用或取消待处理轮廓，再替换边界。');return
        session=self.session;scope=deepcopy(session['scope']);records=deepcopy(self.board.records)
        labels=o.labels;protect=o.protect.isChecked()
        def calculate(event):
            from weiview.contours.contour_boundary import prepare_replacement
            try:return prepare_replacement(labels,session['baseline'],records,**scope,protect=protect,cancel=event.is_set)
            except (ValueError,OverflowError) as exc:return dict(error=str(exc))
        def done(patch):
            if self.session is not session or self.board.records!=records or o.protect.isChecked()!=protect:
                o.status.setText('边界或保护选项已改变，请重新提交。');return
            if 'error' in patch:o.status.setText(patch['error']);return
            from weiview.surfaces.surface_box import apply_surface_box_patch
            try:apply_surface_box_patch(o.labels,patch,inplace=True)
            except ValueError as exc:o.status.setText(str(exc));return
            self.finish()
            if len(patch['indices']):o.record_board_patch(patch,records,protect,boundary_scope=scope)
            else:
                self.board.reset_pending();o.set_task_enabled(not o.host.busy);o.update_state()
                o.status.setText('边界未改变，无需替换标签。')
        o._run_draft_job('替换当前切片边界',calculate,done)
