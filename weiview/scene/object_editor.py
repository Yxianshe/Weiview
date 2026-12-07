"""Instance edits and intersected property filters, sharing the main scene."""
from PyQt5 import QtCore, QtWidgets
from weiview.app.widgets import note
from weiview.measurements.statistics_model import StatisticsModel
from weiview.classification.classification_dialog import _MemberProxy
from weiview.classification.classification_controls import _number as parse_bound, _finite as finite_value
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.scene import object_ops; from weiview.analysis import analysis


class ObjectEditor(ImageProcessWindow):
    def __init__(self, host, obj):
        super().__init__(host)
        self.host,self.obj=host,obj
        self.binding=host._creation_binding()
        self.frame,self.channel=obj['frame'],obj['channel']
        self._preview_selection=None
        self.finished.connect(lambda _:self.restore_preview_selection())
        self._shell('实例编辑 · '+obj['name'],(1000,660))
        layout=self.content
        layout.addWidget(note('多选统计行，或输入逗号分隔的 ID。修改仅作用于分析对象；原始图像保持不变。'))
        split=QtWidgets.QSplitter();split.setMinimumSize(0,160);layout.addWidget(split,1)
        self.model=StatisticsModel(self);self.proxy=_MemberProxy(self);self.proxy.setSourceModel(self.model)
        self.table=QtWidgets.QTableView();self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True);self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True);split.addWidget(self.table)
        self.table.setMinimumWidth(0)
        body=QtWidgets.QWidget();form=QtWidgets.QVBoxLayout(body)
        self.ids=QtWidgets.QLineEdit();self.ids.setPlaceholderText('例如 1, 3, 8；留空使用选中的行')
        form.addWidget(QtWidgets.QLabel('实例 ID'));form.addWidget(self.ids)
        self.edit_error=_label('');form.addWidget(self.edit_error)
        self.ids.textChanged.connect(self.edit_error.clear)
        grid=QtWidgets.QGridLayout();form.addLayout(grid)
        for i,(text,operation) in enumerate([('删除选中','remove'),('仅保留选中','keep'),('合并选中','merge')]):
            b=QtWidgets.QPushButton(text);b.clicked.connect(lambda _,op=operation:self.edit(op));grid.addWidget(b,i//2,i%2)
            if operation=='merge':b.setEnabled('labels' in obj['result'])
        cut=QtWidgets.QHBoxLayout();form.addLayout(cut)
        self.axis=QtWidgets.QComboBox();self.axis.addItems(['X','Y','Z']);cut.addWidget(self.axis)
        self.cut_index=QtWidgets.QSpinBox();cut.addWidget(self.cut_index)
        self.cut_button=QtWidgets.QPushButton('按平面切割');self.cut_button.clicked.connect(lambda:self.edit('cut'));cut.addWidget(self.cut_button)
        self.cut_button.setToolTip('切割坐标为体素索引；分割面上的体素归入新 ID。')
        self.axis.currentIndexChanged.connect(self.update_cut_range)
        self.rule_table=QtWidgets.QTableWidget(0,3)
        self.rule_table.setHorizontalHeaderLabels(['属性','下限 ≥','上限 ≤'])
        self.rule_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.rule_table.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.rule_table.setMinimumHeight(90);self.rule_table.setMaximumHeight(150)
        form.addWidget(QtWidgets.QLabel('所有条件同时满足（AND）'));form.addWidget(self.rule_table)
        row=QtWidgets.QHBoxLayout();form.addLayout(row)
        for text,fn in [('添加条件',self.add_rule),('移除条件',self.remove_rule)]:
            b=QtWidgets.QPushButton(text);b.clicked.connect(fn);row.addWidget(b)
        self.filter_error=_label('');form.addWidget(self.filter_error)
        self.preview_button=QtWidgets.QPushButton('预览过滤 · 不修改对象');self.preview_button.setProperty('role','primary')
        self.preview_button.clicked.connect(self.preview_filter);form.addWidget(self.preview_button)
        self.clear_preview_button=QtWidgets.QPushButton('清除过滤预览');self.clear_preview_button.clicked.connect(self.clear_preview);form.addWidget(self.clear_preview_button)
        self.filter_button=QtWidgets.QPushButton('应用过滤 · 仅保留匹配实例');self.filter_button.clicked.connect(self.apply_filter);form.addWidget(self.filter_button)
        form.addWidget(_label('整数阈值保留完整精度；空白表示不限制该端。预览只筛表和高亮，应用才修改对象，可撤销。'))
        self.cut_surface_button=QtWidgets.QPushButton('三维交互切割表面…')
        self.cut_surface_button.setEnabled('labels' in obj['result'])
        self.cut_surface_button.clicked.connect(self.cut_surface);form.addWidget(self.cut_surface_button)
        self.classification_button=QtWidgets.QPushButton('分类 / 自定义标签分组…')
        self.classification_button.clicked.connect(lambda:host.open_classifications(obj));form.addWidget(self.classification_button)
        self.mask_side=QtWidgets.QComboBox();self.mask_side.addItems(['保留对象内部强度','保留对象外部强度'])
        form.addWidget(self.mask_side)
        b=QtWidgets.QPushButton('生成掩膜通道');b.clicked.connect(self.mask);form.addWidget(b)
        b.setEnabled('labels' in obj['result'])
        form.addWidget(note('掩膜通道只填充对象所属时间帧，其余时间帧为 0。ID 留空且未选行时使用全部实例。'))
        self.mask_channel_button=QtWidgets.QPushButton('掩膜 / 距离通道…');self.mask_channel_button.setEnabled('labels' in obj['result'])
        self.mask_channel_button.clicked.connect(self.open_mask_channel);form.addWidget(self.mask_channel_button)
        draw=QtWidgets.QPushButton('切片绘制 / 魔棒…')
        draw.setEnabled('labels' in obj['result'])
        draw.clicked.connect(lambda:host.draw_surface(obj));form.addWidget(draw)
        if obj['kind']=='spots':
            edit_spot=QtWidgets.QPushButton('斑点选择 / 位置 / 尺寸…');edit_spot.clicked.connect(self.edit_spot);form.addWidget(edit_spot)
        form.addStretch()
        body.setMinimumWidth(0)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(0);scroll.setWidget(body);split.addWidget(scroll)
        split.setSizes([580,400])
        footer=self.footer
        self.count=_label('');footer.addWidget(self.count,1)
        undo=QtWidgets.QPushButton('撤销对象编辑');undo.clicked.connect(lambda:host.undo_object(obj));footer.addWidget(undo)
        self.close_button=QtWidgets.QPushButton('关闭');self.close_button.clicked.connect(self.close);footer.addWidget(self.close_button)
        self.refresh()
        self._finish()

    def refresh(self):
        self._result_source=self.obj['result'];self._field_summary={}
        self._instance_ids={int(row['id']) for row in self._result_source.get('rows',[])}
        self.edit_error.clear()
        self.proxy.set_ids(None)
        self.model.set_rows(self.obj['result'].get('rows',[]))
        self.count.setText(f'{self.model.rowCount()} 个实例 · 撤销保留最近两步')
        self.table.horizontalHeader().setDefaultSectionSize(110)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        self.update_cut_range()
        self.rules_changed()

    def update_cut_range(self,*_):
        labels=self.obj['result'].get('labels')
        self.axis.setEnabled(labels is not None)
        length=labels.shape[2-self.axis.currentIndex()] if labels is not None else 0
        self.cut_index.setRange(1,max(1,length-1))
        self.cut_index.setEnabled(length>1)
        self.cut_button.setEnabled(length>1)

    def selected_ids(self, allow_empty=False):
        if self.ids.text().strip():
            ids=[int(v.strip()) for v in self.ids.text().replace('，',',').split(',') if v.strip()]
            if not ids:raise ValueError('请输入有效的实例 ID，或清空输入框。')
        else:
            ids=[int(self.model.row_record(self.proxy.mapToSource(i).row())['id'])
                 for i in self.table.selectionModel().selectedRows()]
        if not ids and not allow_empty:raise ValueError('请先选择实例或输入 ID。')
        missing=sorted(set(ids)-self._instance_ids)
        if missing:
            values='、'.join(map(str,missing[:6]))+('…' if len(missing)>6 else '')
            raise ValueError(f'当前对象没有这些实例 ID：{values}')
        return sorted(set(ids))

    def add_rule(self):
        rows=self.obj['result'].get('rows',[])
        keys=list(dict.fromkeys(k for row in rows for k,v in row.items()
                               if finite_value(v) is not None))
        if not keys:return
        i=self.rule_table.rowCount();self.rule_table.insertRow(i)
        field=QtWidgets.QComboBox();field.addItems(keys)
        low=QtWidgets.QLineEdit();high=QtWidgets.QLineEdit()
        for j,w in enumerate((field,low,high)):self.rule_table.setCellWidget(i,j,w)
        def bounds():
            key=field.currentText()
            if key not in self._field_summary:
                minimum=maximum=None
                for row in self._result_source.get('rows',[]):
                    value=finite_value(row.get(key))
                    if value is not None:
                        minimum=value if minimum is None else min(minimum,value)
                        maximum=value if maximum is None else max(maximum,value)
                self._field_summary[key]=(minimum,maximum)
            minimum,maximum=self._field_summary[key]
            low.setText('' if minimum is None else repr(minimum))
            high.setText('' if maximum is None else repr(maximum))
        field.currentTextChanged.connect(bounds);bounds()
        field.currentTextChanged.connect(self.rules_changed)
        for widget in (field,low,high):
            widget.installEventFilter(self);widget.installEventFilter(self._wheel_guard)
        low.textChanged.connect(self.rules_changed);high.textChanged.connect(self.rules_changed)
        self.rules_changed()

    def remove_rule(self):
        i=self.rule_table.currentRow()
        self.rule_table.removeRow(i if i>=0 else self.rule_table.rowCount()-1)
        self.rules_changed()

    def filter_rules(self):
        rules=[]
        for i in range(self.rule_table.rowCount()):
            low=parse_bound(self.rule_table.cellWidget(i,1).text())
            high=parse_bound(self.rule_table.cellWidget(i,2).text())
            if low is None and high is None:raise ValueError('每项条件至少填写一个阈值。')
            if low is not None and high is not None and low>high:raise ValueError('下限不能大于上限。')
            rules.append(dict(field=self.rule_table.cellWidget(i,0).currentText(),min=low,max=high))
        return rules

    def rules_changed(self,*_):
        self.restore_preview_selection()
        self.rule_table.setVisible(self.rule_table.rowCount()>0)
        self.proxy.set_ids(None)
        try:
            rules=self.filter_rules();valid=bool(rules)
            self.filter_error.setText('草稿已改变，点击预览更新表格和高亮。' if rules else '请添加过滤条件。')
        except ValueError as exc:
            valid=False;self.filter_error.setText(str(exc))
        self.preview_button.setEnabled(valid);self.filter_button.setEnabled(valid)

    def ready(self):
        if (self.host.busy or not self.host._creation_current(self.binding)
                or not any(obj is self.obj for obj in self.host.objects)
                or self.obj['result'] is not self._result_source
                or (self.obj['frame'],self.obj['channel'])!=(self.frame,self.channel)):
            self.edit_error.setText('来源已改变或正在计算，请等待或重新打开实例编辑。');return False
        return True

    def preview_filter(self):
        if not self.ready():return
        try:
            rules=self.filter_rules()
            if not rules:return
            ids=object_ops.matching_ids(self._result_source.get('rows',[]),rules)
        except (ValueError,TypeError) as exc:self.filter_error.setText(str(exc));return
        self.proxy.set_ids(ids)
        self.restore_preview_selection()
        selection=self.host.view.selection;mapping=selection.selection();key=self.obj['id']
        before=mapping.get(key,())
        mapping[key]=ids
        selection.set_selection(mapping,emit=True)
        self._preview_selection=(before,selection.selection().get(key,()))
        self.filter_error.setText(f'预览匹配 {len(ids)} / {self.model.rowCount()} 个实例；原对象未修改。非当前T／隐藏对象只筛表，不显示三维高亮。')

    def clear_preview(self):
        self.proxy.set_ids(None)
        self.restore_preview_selection()
        self.filter_error.setText('已清除过滤预览，原对象未修改。')

    def restore_preview_selection(self):
        preview=self._preview_selection;self._preview_selection=None
        if preview is None or self.host.dataset is not self.binding[0]:return
        if not any(obj is self.obj for obj in self.host.objects):return
        before,applied=preview
        selection=self.host.view.selection;mapping=selection.selection();key=self.obj['id']
        if mapping.get(key,())==applied:
            mapping[key]=before
            selection.set_selection(mapping,emit=True)

    def apply_filter(self):
        if not self.ready():return
        try:rules=self.filter_rules()
        except ValueError as exc:self.filter_error.setText(str(exc));return
        if not rules:return
        result=self.obj['result']
        if not self.host.run_object_operation(self.obj,'组合属性过滤',lambda:object_ops.filter_result(result,rules),{'filters':rules}):
            self.filter_error.setText('当前任务尚未结束，稍后可重试。')

    def edit(self, operation):
        if not self.ready():return
        if operation=='cut' and not self.cut_button.isEnabled():
            self.edit_error.setText('所选轴至少需要两层才可切割。');return
        try:ids=self.selected_ids()
        except (ValueError,KeyError) as e:self.edit_error.setText(str(e));return
        obj=self.obj;result=obj['result'];axis=self.axis.currentText().lower();index=self.cut_index.value()
        spacing=self.host.dataset.spacing
        volume=None if operation in ('remove','keep') else self.host.dataset.volume(obj['frame'],obj['channel'])
        def calculate():
            if operation in ('remove','keep'):
                return object_ops.select_result(result,ids,keep=operation=='keep')
            labels=object_ops.edit_labels(result['labels'],operation,ids,axis=axis,index=index)
            measured=analysis.measure_labels(labels,volume,spacing)
            old_labels={row['id']:row.get('label','') for row in result['rows']}
            for row in measured['rows']:row['label']=old_labels.get(row['id'],'')
            return measured
        if not self.host.run_object_operation(obj,'编辑实例',calculate,{'edit':operation,'ids':ids,'axis':axis,'index':index}):
            self.edit_error.setText('当前任务尚未结束，稍后可重试。')

    def mask(self):
        if not self.ready():return
        try:ids=self.selected_ids(allow_empty=True)
        except ValueError as e:self.edit_error.setText(str(e));return
        self.host.create_mask_channel(self.obj,ids or None,self.mask_side.currentIndex()==0)

    def open_mask_channel(self):
        if not self.ready():return
        try:ids=self.selected_ids(allow_empty=True)
        except ValueError as exc:self.edit_error.setText(str(exc));return
        self.host.open_mask_channel(self.obj,ids or None)

    def edit_spot(self):
        if not self.ready():return
        try:ids=self.selected_ids(allow_empty=True)
        except ValueError as e:self.edit_error.setText(str(e));return
        self.host.edit_spots(self.obj,ids[0] if ids else None)

    def cut_surface(self):
        if not self.ready():return
        try:ids=self.selected_ids(allow_empty=True)
        except ValueError as exc:self.edit_error.setText(str(exc));return
        self.host.open_surface_cut(self.obj,ids=ids or None)
