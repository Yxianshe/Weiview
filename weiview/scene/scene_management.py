"""Visible scene commands; selection is independent of display checkboxes."""
from html import escape
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.app.edit_history import SceneDeleteState, SceneImportState


def _scene_name_tooltip(text):
    return '<span style="white-space: pre-wrap">'+escape(text)+'</span>'


def _workspace_row(item):
    key=item.data(0,QtCore.Qt.UserRole) if item is not None else None
    return key if key and (key[0]=='source' or key in (('scene','volume'),('scalar','value'))) else None


class SceneManagementMixin:
    def build_scene_management(self,layout):
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        panel=QtWidgets.QWidget();box=QtWidgets.QVBoxLayout(panel);box.setContentsMargins(8,4,8,6);box.setSpacing(3)
        row=QtWidgets.QHBoxLayout();row.setSpacing(4)
        actions=[('scene_select_all','全选',self.select_all_scene_objects),
                 ('scene_clear_selection','取消选择',self.clear_scene_rows),
                 ('scene_delete','删除',self.delete_scene_selection),
                 ('scene_save','保存',lambda:self.save_current_project())]
        for name,text,callback in actions:
            button=QtWidgets.QPushButton(text);button.clicked.connect(callback);row.addWidget(button);setattr(self,name,button)
        box.addLayout(row)
        self.scene_undo_delete=QtWidgets.QPushButton('撤销上次删除');self.scene_undo_delete.clicked.connect(self.undo_process)
        self.scene_undo_delete.setEnabled(False);box.addWidget(self.scene_undo_delete)
        self.scene_undo_delete.hide()
        self.tree.setToolTip('勾选控制显示；选择行后操作。\nCtrl 多选，Shift 连选；右键或 F2 重命名。')
        self.scene_delete.setToolTip('移除所选体积、FLIM 来源或分析对象。磁盘文件保留。')
        layout.addWidget(panel)
        self.tree.itemSelectionChanged.connect(self.update_scene_commands)
        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_scene_context_menu)
        self._scene_rename_shortcut=QtWidgets.QShortcut(QtGui.QKeySequence('F2'),self.tree)
        self._scene_rename_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        self._scene_rename_shortcut.activated.connect(lambda:self._ask_scene_name(self.tree.currentItem()))
        self._scene_delete_shortcut=QtWidgets.QShortcut(QtGui.QKeySequence('Delete'),self.tree)
        self._scene_delete_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        self._scene_delete_shortcut.activated.connect(self.delete_scene_selection)

    def scene_item_name(self,item):
        """Return the metadata name, without scene counts, numbering or roles."""
        if item is None or self.dataset is None:return None
        data=item.data(0,QtCore.Qt.UserRole)
        if not data or len(data)!=2:return None
        kind,key=data
        if (kind,key)==('scene','volume'):return self.dataset.name or 'Volume'
        if kind=='channel' and isinstance(key,int) and 0<=key<self.dataset.n_channels:
            return self.dataset.channel_names[key] if self.dataset.channel_names else f'Channel {key+1}'
        if kind=='object':
            obj=next((obj for obj in self.objects if obj['id']==key),None)
            return obj['name'] if obj is not None else None
        if (kind,key)==('scalar','value') and self.scalar_workspace is not None:
            controller=self.scalar_workspace.controller
            if controller.data is not None:return self.scalar_workspace.source_info['name'] if self.scalar_workspace.source_info else controller.value_name.text()
        return None

    def apply_scene_name(self,item,name):
        """Rename display metadata in place; return whether a name changed."""
        if self.busy or self.dataset is None or not isinstance(name,str):return False
        old=self.scene_item_name(item);name=name.strip()
        if old is None or not name or name==old:return False
        kind,key=item.data(0,QtCore.Qt.UserRole)
        if (kind,key)==('scalar','value'):
            self.scalar_workspace.rename_value(name)
            return True
        if kind=='channel':
            names=list(self.dataset.channel_names) or [f'Channel {i+1}' for i in range(self.dataset.n_channels)]
            names[key]=name;self.dataset.channel_names=names
            old_prefix=f'{key+1} · {old}';new_prefix=f'{key+1} · {name}'
            for combo in (self.channel_combo,self.channel_b):
                if not getattr(combo,'_scene_name_tooltip_connected',False):
                    combo.currentTextChanged.connect(lambda text,combo=combo:combo.setToolTip(_scene_name_tooltip(text)))
                    combo._scene_name_tooltip_connected=True
                with QtCore.QSignalBlocker(combo):
                    text=combo.itemText(key)
                    combo.setItemText(key,new_prefix+text[len(old_prefix):] if text.startswith(old_prefix) else new_prefix)
                    combo.setItemData(key,_scene_name_tooltip(combo.itemText(key)),QtCore.Qt.ToolTipRole)
                    combo.setToolTip(_scene_name_tooltip(combo.currentText()))
            text=item.text(0)
            label=new_prefix+text[len(old_prefix):] if text.startswith(old_prefix) else new_prefix
        elif kind=='object':
            obj=next(obj for obj in self.objects if obj['id']==key);obj['name']=name
            text=item.text(0);label=name+text[len(old):] if text.startswith(old) else name
            if self.selected_object() is obj:
                text=self.object_info.text()
                self.object_info.setTextFormat(QtCore.Qt.PlainText)
                if text.startswith(old):self.object_info.setText(name+text[len(old):])
            if self._statistics_object_id==key:
                title=getattr(self,'stats_title','')
                if title.startswith(old):self.stats_title=name+title[len(old):]
                text=self.stats_summary.text();self.stats_summary.setTextFormat(QtCore.Qt.PlainText)
                if text.startswith(old):self.stats_summary.setText(name+text[len(old):])
        else:
            self.dataset.name=name;label=name
            self.dataset_label.setTextFormat(QtCore.Qt.PlainText)
            self.refresh_dataset_heading()
            self.dataset_label.setToolTip(_scene_name_tooltip(self.dataset_label.full_text))
        with QtCore.QSignalBlocker(self.tree):item.setText(0,label)
        return True

    def _scene_item_for_key(self,key):
        iterator=QtWidgets.QTreeWidgetItemIterator(self.tree)
        while iterator.value():
            item=iterator.value()
            if item.data(0,QtCore.Qt.UserRole)==key:return item
            iterator+=1
        return None

    def _ask_scene_name(self,item):
        if self.busy or self.dataset is None:return
        name=self.scene_item_name(item)
        if name is None:return
        dataset=self.dataset;key=item.data(0,QtCore.Qt.UserRole)
        name,accepted=QtWidgets.QInputDialog.getText(self,'重命名','名称：',QtWidgets.QLineEdit.Normal,text=name)
        # A live scalar refresh may rebuild the tree while the dialog is open.
        if accepted and self.dataset is dataset:self.apply_scene_name(self._scene_item_for_key(key),name)

    def scene_context_menu(self,item):
        """A small menu for the clicked row, without changing its selection."""
        menu=QtWidgets.QMenu(self.tree);action=menu.addAction('重命名…\tF2')
        action.setEnabled(not self.busy and self.dataset is not None and self.scene_item_name(item) is not None)
        if item is not None:
            dataset=self.dataset;key=item.data(0,QtCore.Qt.UserRole)
            action.triggered.connect(lambda:self._ask_scene_name(self._scene_item_for_key(key)) if self.dataset is dataset else None)
        row=_workspace_row(item)
        if row:
            from weiview.data_io.multiple_open import remove_workspace_rows
            remove=menu.addAction('从工作区移除')
            remove.setEnabled(not self.busy)
            remove.triggered.connect(lambda:remove_workspace_rows(self,{row}) if self.dataset is dataset else None)
        return menu

    def _show_scene_context_menu(self,point):
        menu=self.scene_context_menu(self.tree.itemAt(point))
        menu.exec_(self.tree.viewport().mapToGlobal(point));menu.deleteLater()

    def selected_scene_objects(self):
        keys=set()
        def visit(item):
            key=item.data(0,QtCore.Qt.UserRole)
            if key and key[0]=='object':keys.add(key[1])
            for i in range(item.childCount()):visit(item.child(i))
        for item in self.tree.selectedItems():visit(item)
        return [obj for obj in self.objects if obj['id'] in keys]

    def selected_workspace_rows(self):
        return {key for item in self.tree.selectedItems() if (key:=_workspace_row(item))}

    def select_all_scene_objects(self):
        with QtCore.QSignalBlocker(self.tree):
            self.tree.clearSelection();iterator=QtWidgets.QTreeWidgetItemIterator(self.tree)
            while iterator.value():
                item=iterator.value();key=item.data(0,QtCore.Qt.UserRole)
                if key and key[0]=='object':item.setSelected(True)
                iterator+=1
        self.update_scene_commands()

    def clear_scene_rows(self):
        with QtCore.QSignalBlocker(self.tree):
            self.tree.setCurrentItem(None);self.tree.clearSelection()
        self.object_selected();self.update_scene_commands()

    def update_scene_commands(self):
        ready=not self.busy
        rows=self.selected_workspace_rows()
        self.scene_delete.setText('移除' if rows else '删除')
        self.scene_delete.setEnabled(ready and bool(rows or self.selected_scene_objects()))
        self.scene_select_all.setEnabled(ready and bool(self.objects))
        self.scene_clear_selection.setEnabled(ready and bool(self.tree.selectedItems()))
        self.scene_save.setEnabled(ready and self.dataset is not None)

    def delete_scene_selection(self):
        if self.busy:return
        rows=self.selected_workspace_rows()
        selected=self.selected_scene_objects();ids={o['id'] for o in selected}
        if rows:
            from weiview.data_io.multiple_open import remove_workspace_rows
            dataset=self.dataset
            if not remove_workspace_rows(self,rows) or self.busy or self.dataset is not dataset:return
        for obj in selected:
            root=self.cell_root(obj)
            if root is not None:
                ids.update(o['id'] for o in self.objects if o is root or o.get('cell_parent')==root['id'])
        if not ids:return
        self.record_scene_deletion(ids)

    def record_scene_deletion(self, ids):
        if self._roi_edit_timer.isActive():
            self._roi_edits_changed(remember=True)
        deleted = self._remove_scene_objects(ids)
        self.edit_history.record(deleted)
        self.statusBar().showMessage(f'已删除 {len(deleted.objects)} 个场景对象，Ctrl+Z 可撤销。', 10000)

    def record_scene_import(self, objects):
        if objects:
            self.edit_history.record(SceneImportState(self._scene_object_snapshot({obj['id'] for obj in objects})))

    def _scene_object_snapshot(self, ids):
        records = tuple((i, obj, self.view.objects[obj['id']], self.object_history.get(obj['id']))
                        for i, obj in enumerate(self.objects) if obj['id'] in ids)
        return SceneDeleteState(self._creation_binding(), records)

    def _remove_scene_objects(self, ids, *, keep_selection=False):
        self.stop_external_tools()
        self.cancel_creation_preview()
        snapshot = self._scene_object_snapshot(ids)
        saved = snapshot.objects
        for _,obj,_,_ in saved:
            self.view.remove_object(obj['id']);self.object_history.pop(obj['id'],None);self._instance_id_cache.pop(obj['id'],None)
        self.objects[:]=[o for o in self.objects if o['id'] not in ids]
        if self._statistics_object_id in ids:
            self.set_statistics([], show=False)
        if not keep_selection or any(self.rows is obj['result'].get('rows') for _, obj, _, _ in saved):
            self.rows = []
        self.rebuild_tree()
        if keep_selection:
            self.object_selected(activate_tab=False)
        else:
            self.clear_scene_rows()
        self.update_scene_commands()
        return snapshot

    def reapply_scene_deletion(self, state, *, keep_selection=False):
        current = {obj['id']: obj['scene_uid'] for obj in self.objects}
        if any(current.get(obj['id']) != obj['scene_uid'] for _, obj, _, _ in state.objects):
            self.statusBar().showMessage('场景对象已改变，无法恢复该次场景编辑。', 6000)
            return None
        return self._remove_scene_objects({obj['id'] for _, obj, _, _ in state.objects}, keep_selection=keep_selection)

    def restore_scene_deletion(self, state, *, keep_selection=False):
        saved = state.objects
        current = {obj['id'] for obj in self.objects}
        if any(obj['id'] in current for _, obj, _, _ in saved):
            self.statusBar().showMessage('已有新对象使用原编号，不能恢复本次删除。', 10000)
            return False
        for position,obj,actor,history in saved:
            self.objects.insert(min(position,len(self.objects)),obj)
            self.view.objects[obj['id']]=actor;self.view.renderer.AddActor(actor)
            self.view.selection.register(obj['id'],obj['kind'],obj['result'],self.dataset.spacing,actor)
            if history is not None:self.object_history[obj['id']]=history
        for _,obj,_,_ in saved:self.view.set_object_visible(obj['id'],self.object_visible(obj),refresh_selection=False)
        self.view.selection.refresh_visibility();self.view.scene_text.invalidate();self.view.request_render()
        self.rebuild_tree(None if keep_selection else saved[0][1]['id'])
        self.object_selected(activate_tab=False)
        self.update_scene_commands()
        return True
