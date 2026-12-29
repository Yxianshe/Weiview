"""Import separate volumes or explicitly overlay compatible channels."""
from copy import deepcopy
from pathlib import Path
from PyQt5 import QtCore, QtWidgets
from weiview.data_io.multiple_data import (active_source_entry, combine_datasets, inspect_scene_sources,
    inspect_tiff_sequence, read_source, scene_sources, source_entry)
from weiview.data_io.project_volumes import read_workspace_volume
from weiview.app.widgets import heading, note


_RETAINED_WORK = ('objects', 'measurement_records', 'coloc_records', 'relation_records',
                  'contact_records', 'vantage_records', 'stitch_records', 'keyframes')


def _independent_paths(paths, mode, folders, contained):
    if mode == 'folders':
        paths = [folders[path][0] if path in folders else path for path in paths]
    return list(dict.fromkeys(child for path in paths for child in contained.get(path, [path])))


def _inspect_open_paths(paths, cancel, *, sequence_only=False, from_flim=False):
    descriptions, folders, contained = inspect_scene_sources(paths, cancel=cancel, suggest_folders=not sequence_only)
    issue = ''
    if (sequence_only or (len(paths) > 1 and (not from_flim or folders))) and all(
            descriptions.get(path, '').endswith(' · 单层 TIFF') for path in paths):
        issue = inspect_tiff_sequence(paths, cancel=cancel)
    return descriptions, folders, contained, issue


class MultipleOpenDialog(QtWidgets.QDialog):
    def __init__(self, paths, parent=None, *, sequence_only=False, descriptions=None, folders=None,
                 contained=None, sequence_issue=''):
        super().__init__(parent)
        self.setWindowTitle('导入 TIFF 切片序列' if sequence_only else '打开体数据')
        self.resize(590, 390)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(heading('确认 TIFF 的 Z 顺序' if sequence_only else '选择打开方式'))
        self.mode = QtWidgets.QComboBox()
        self.mode.setAccessibleName('打开方式')
        self.descriptions = descriptions or {}
        self.folders = folders or {}
        self.contained = contained or {}
        invalid = [path for path in paths if not self.descriptions.get(path, '').endswith(' · 单层 TIFF')]
        sequence_candidates = bool(paths) and not invalid
        self.sequence_ready = sequence_candidates and not sequence_issue
        self.sequence_issue = (f'「{Path(invalid[0]).name}」不满足要求。请重新选择单层、单通道、单时间点的 TIFF。'
                               if invalid else sequence_issue or '请选择 TIFF 切片。')
        if not sequence_only:
            if self.folders:
                self.mode.addItem('按所在文件夹导入 · 完整 Z 体积', 'folders')
            separate = '仅打开所选文件 · 独立数据' if self.folders else '独立数据 · 在当前窗口切换'
            for label, mode in [(separate, 'volumes'), ('同一场景 · 通道叠加', 'scene'),
                                ('独立窗口 · 每份数据分别查看', 'windows')]:
                self.mode.addItem(label, mode)
            if len(paths) > 1 and sequence_candidates:
                self.mode.addItem('TIFF 切片序列 · 按列表顺序叠 Z', 'sequence')
            if len(paths) == 1 and getattr(parent, 'dataset', None) is not None:
                self.mode.addItem('替换当前场景', 'replace')
            layout.addWidget(self.mode)
        else:
            self.mode.addItem('TIFF 切片序列', 'sequence')
            self.mode.hide()
        self.hint = note('')
        self.hint.setTextFormat(QtCore.Qt.PlainText)
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.files = QtWidgets.QListWidget()
        self.files.setTextElideMode(QtCore.Qt.ElideMiddle)
        self.files.setAccessibleName('待打开文件与切片顺序')
        self.files.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        for raw in paths:
            item = QtWidgets.QListWidgetItem()
            item.setData(QtCore.Qt.UserRole, raw)
            self.files.addItem(item)
        layout.addWidget(self.files, 1)
        footer = QtWidgets.QHBoxLayout()
        self.move_up = QtWidgets.QPushButton('上移')
        self.move_down = QtWidgets.QPushButton('下移')
        self.move_up.clicked.connect(lambda: self._move(-1))
        self.move_down.clicked.connect(lambda: self._move(1))
        footer.addWidget(self.move_up)
        footer.addWidget(self.move_down)
        footer.addStretch()
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Open | QtWidgets.QDialogButtonBox.Cancel)
        self.open_button = buttons.button(QtWidgets.QDialogButtonBox.Open)
        self.open_button.setProperty('role', 'primary')
        buttons.button(QtWidgets.QDialogButtonBox.Cancel).setText('取消')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        layout.addLayout(footer)
        self.files.setCurrentRow(0)
        self.files.currentRowChanged.connect(self._update_move_buttons)
        self.files.model().rowsMoved.connect(self._update_move_buttons)
        self.mode.currentIndexChanged.connect(self._update_mode)
        self._update_mode()
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def _update_mode(self):
        mode = self.mode.currentData()
        _, paths = self.selection()
        shown_folders = set()
        for index, raw in enumerate(paths):
            path = Path(raw)
            shown_path = path
            kind = self.descriptions.get(raw, '')
            if mode == 'folders' and raw in self.folders:
                folder, layers = self.folders[raw]
                shown_path = Path(folder)
                kind = f'文件夹 · {layers} 层 Z'
            caption = ' · '.join(part for part in (shown_path.name, shown_path.parent.name, kind) if part)
            item = self.files.item(index)
            item.setText(caption)
            item.setToolTip(str(shown_path) + ('\n'+kind if kind else ''))
            item.setHidden(mode == 'folders' and shown_path in shown_folders)
            shown_folders.add(shown_path)
        current = self.files.currentItem()
        if current is not None and current.isHidden():
            self.files.setCurrentRow(0)
        hints = {
            'folders': '按文件夹的自然顺序导入完整 Z 体积。同一文件夹只导入一次。',
            'volumes': '各文件保留自己的 Z 层。从场景「体积列表」双击切换。',
            'scene': '尺寸与空间标定匹配时叠加通道，其他数据会加入体积列表。',
            'windows': '每份数据在单独的维观窗口打开。',
            'replace': '打开所选数据并替换当前工作区。',
            'sequence': '按列表从上到下形成 Z 层。可拖动排序，也可用上移和下移。',
        }
        can_reorder = mode == 'sequence' and self.sequence_ready
        hint = hints.get(mode, '')
        if mode == 'sequence':
            hint = f'{len(paths)} 张切片 → 1 个 Z 体积。{hint}' if can_reorder else self.sequence_issue
        elif mode in ('volumes', 'folders', 'windows', 'scene'):
            count = len(_independent_paths(paths, mode, self.folders, self.contained))
            hint = f'{count} 份输入。{hint}'
        self.hint.setText(hint)
        self.files.setDragDropMode(self.files.InternalMove if can_reorder else self.files.NoDragDrop)
        self.move_up.setVisible(can_reorder)
        self.move_down.setVisible(can_reorder)
        self.open_button.setText('导入序列' if mode == 'sequence' else '打开')
        self.open_button.setEnabled(bool(self.files.count()) and (mode != 'sequence' or can_reorder))
        self._update_move_buttons()

    def _update_move_buttons(self, *_):
        row = self.files.currentRow()
        self.move_up.setEnabled(row > 0)
        self.move_down.setEnabled(0 <= row < self.files.count() - 1)

    def _move(self, step):
        start = self.files.currentRow()
        target = start + step
        if 0 <= start < self.files.count() and 0 <= target < self.files.count():
            self.files.insertItem(target, self.files.takeItem(start))
            self.files.setCurrentRow(target)

    def selection(self):
        return self.mode.currentData(), [self.files.item(i).data(QtCore.Qt.UserRole) for i in range(self.files.count())]

    def accept(self):
        if self.open_button.isEnabled():
            super().accept()


def open_paths(host, paths, *, from_flim=False):
    if host.busy: return
    paths = list(dict.fromkeys(str(Path(p)) for p in paths if p))
    if not paths: return
    if len(paths)>1 and any(Path(path).suffix.lower() in ('.weiview','.json') and not Path(path).is_dir() for path in paths):
        host.statusBar().showMessage('请单独打开维观项目或 FLIM 设置。图像和文件夹可以批量打开。',8000)
        return
    if len(paths) == 1 and (Path(paths[0]).is_dir() or
                           (not from_flim and Path(paths[0]).suffix.lower() not in ('.tif', '.tiff', '.npy', '.npz', '.ims'))):
        host.load_path(paths[0]); return

    def choose(preflight):
        descriptions, folders, contained, sequence_issue = preflight
        if not folders:
            if from_flim:
                import_scene(host, [[p] for p in paths])
                return
            if len(paths)==1 and (host.dataset is None or descriptions.get(paths[0])=='多序列 TIFF'):
                host.load_path(paths[0])
                return
        dialog = MultipleOpenDialog(paths, host, descriptions=descriptions, folders=folders,
                                    contained=contained, sequence_issue=sequence_issue)
        try:
            if dialog.exec_() != QtWidgets.QDialog.Accepted:
                host.statusBar().showMessage('已取消打开，当前场景保留。',6000)
                return False
            mode, selected = dialog.selection()
        finally: dialog.deleteLater()
        if mode == 'replace':
            host.load_path(selected[0])
        elif mode == 'sequence':
            import_scene(host, [selected], show_flim=from_flim)
        else:
            selected = _independent_paths(selected, mode, folders, contained)
            if mode == 'windows':
                open_windows(host, selected)
            else:
                import_scene(host, [[p] for p in selected], overlay=mode=='scene', show_flim=from_flim)

    if any(Path(p).is_dir() or Path(p).suffix.lower() in ('.tif','.tiff') for p in paths):
        host.run_open_job('检查数据来源', f'{len(paths)} 项',
                          lambda cancel, progress: _inspect_open_paths(paths, cancel, from_flim=from_flim), choose)
    else:
        choose(({}, {}, {}, ''))


def open_tiff_sequence(host, paths):
    def choose(preflight):
        descriptions, _, _, issue = preflight
        dialog = MultipleOpenDialog(paths, host, sequence_only=True, descriptions=descriptions, sequence_issue=issue)
        try:
            if dialog.exec_() != QtWidgets.QDialog.Accepted:
                host.statusBar().showMessage('未导入 TIFF 序列，当前场景保留。',6000)
                return False
            _, selected = dialog.selection()
        finally:
            dialog.deleteLater()
        import_scene(host, [selected])
    host.run_open_job('检查 TIFF 切片', f'{len(paths)} 个文件',
                      lambda cancel, progress: _inspect_open_paths(paths, cancel, sequence_only=True), choose)


def open_windows(host, paths):
    app = QtWidgets.QApplication.instance()
    if not hasattr(app, '_weiview_data_windows'): app._weiview_data_windows = []
    opened = []
    for path in paths:
        window = type(host)(); window.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        app._weiview_data_windows.append(window)
        window.destroyed.connect(lambda *_, w=window: app._weiview_data_windows.remove(w) if w in app._weiview_data_windows else None)
        window.adapt_to_screen(); window.show(); window.load_path(path)
        opened.append(window)
    return opened


def activate_volume(host, entry, dataset, *, restore_flim=True, keep_current=True, saved_scene=None, prepared_scalar=None):
    """Keep the active scene in memory when switching to another physical grid."""
    if host.dataset is dataset:
        return
    catalog = scene_sources(host)
    if keep_current and host.dataset is not None:
        if host.display_timer.isActive():
            host.apply_display()
        current = active_source_entry(host)
        if current is None:
            current = source_entry(host.dataset)
            # A derived scene cannot be rebuilt from its primary file alone.
            current.update(name=current['name'] + ' · 场景', paths=())
            catalog.append(current)
        state = deepcopy(host.project_state(for_volume_switch=True))
        prepared = list(zip(state['objects'], (obj['result'] for obj in host.objects)))
        scalar = ((host.lifetime_dialog.data, state['scalar_display']['settings'])
                  if 'scalar_display' in state else None)
        current['scene'] = (state, prepared, scalar, host._render_source_groups)
    entry['dataset'] = dataset
    saved = entry.pop('scene', None) or saved_scene
    if saved is None:
        host.set_dataset(dataset, project_path=host.project_path, preserve_sources=True)
        host._render_source_groups = [list(entry['paths'])] if entry['paths'] else []
    else:
        state, prepared, scalar, groups = saved
        host.apply_session((dataset, state, prepared, scalar if restore_flim else None),
                           preserve_sources=True, prepared_scalar=prepared_scalar)
        host._render_source_groups = groups
    entry.pop('project_snapshot', None)
    # Switching volumes does not replace the saved project's recent preview.
    if not host.project_path and restore_flim:
        if saved and scalar is not None and scalar[0].get('time_series') and dataset.source:
            host.arena_session.remember_time_pair(dataset.source, scalar[0]['lifetime_source'])
        else:
            host.arena_session.remember_scene(label='FLIM模式' if saved and scalar is not None else None)


def _prepare_volume_activation(entry, cancel, progress, *, discard_scalar=None):
    dataset, saved = read_workspace_volume(entry, cancel=cancel, discard_scalar=discard_scalar)
    scene = saved or entry.get('scene')
    result = None
    if scene and scene[2] is not None and not (discard_scalar and discard_scalar(scene[2][0])):
        from weiview.data_io.project_scene import prepare_project_scalar
        result = prepare_project_scalar(scene[0], scene[2], cancel=cancel, progress=progress)
    return dataset, saved, result


def open_scene_volume(host, identity):
    if host.busy or (host.lifetime_dialog and host.lifetime_dialog.running):
        return
    entry = next((item for item in scene_sources(host) if item['id'] == identity), None)
    if entry is None or (host.dataset is not None and entry['dataset'] is host.dataset):
        return
    def ready(payload):
        dataset, saved, result = payload
        activate_volume(host, entry, dataset, saved_scene=saved, prepared_scalar=result)
    host.run_open_job('切换体积', entry['name'],
                      lambda cancel, progress: _prepare_volume_activation(entry, cancel, progress), ready)


def remove_workspace_rows(host, keys):
    """Remove the selected scene data and release bindings to removed FLIM sources."""
    if host.busy or (host.lifetime_dialog and host.lifetime_dialog.running):
        host.statusBar().showMessage('当前任务完成后可移除工作区数据。', 6000)
        return False
    catalog = scene_sources(host)
    active = active_source_entry(host)
    active_id = active['id'] if active else None
    removed_ids = {key for kind, key in keys if kind == 'source'}
    if ('scene', 'volume') in keys and active_id is not None:
        removed_ids.add(active_id)
    remove_active = ('scene', 'volume') in keys or active_id in removed_ids
    removed = [entry for entry in catalog if entry['id'] in removed_ids]
    remaining = [entry for entry in catalog if entry['id'] not in removed_ids]
    loses_results = remove_active and any(getattr(host, key) for key in _RETAINED_WORK)
    for entry in removed:
        if entry.get('scene'):
            state = entry['scene'][0]
        elif entry.get('project_snapshot'):
            state = entry['project_snapshot'][2]['state']
        else:
            continue
        loses_results = loses_results or any(state.get(key) for key in _RETAINED_WORK)
    if loses_results:
        answer = QtWidgets.QMessageBox.question(host, '移除体积',
            '所选体积含有对象、测量、分析记录或动画关键帧。移除会舍弃其工作区状态。仍要移除吗？',
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
        if answer != QtWidgets.QMessageBox.Yes:
            return False

    removed_paths = {entry['paths'] for entry in removed if entry['paths']} - {entry['paths'] for entry in remaining}
    def removed_value(pair):
        if pair is None:
            return False
        identity = pair.get('value_entry_id')
        if identity is not None:
            return identity in removed_ids
        paths = pair.get('value_paths') or [pair.get('lifetime_source') or pair.get('value_source')]
        return tuple(paths) in removed_paths

    replacement = next((entry for entry in remaining if entry['dataset'] is not None), None) if remove_active else None
    if remove_active and replacement is None:
        replacement = next((entry for entry in remaining if entry['paths'] or entry.get('project_snapshot')), None)

    def apply_removal(dataset=None, saved_scene=None, prepared_scalar=None):
        host._volume_sources = remaining
        for entry in remaining:
            saved = entry.get('scene')
            if saved is not None and saved[2] is not None and removed_value(saved[2][0]):
                state, prepared, _, source_groups = saved
                state.pop('scalar_display', None)
                entry['scene'] = (state, prepared, None, source_groups)
            elif entry.get('project_snapshot'):
                snapshot = entry['project_snapshot'][2]
                if removed_value(snapshot['state'].get('scalar_display')):
                    snapshot['state'].pop('scalar_display', None)

        if remove_active:
            if replacement is None:
                host.set_dataset(None, preserve_sources=True)
            else:
                activate_volume(host, replacement, dataset, keep_current=False, saved_scene=saved_scene,
                                prepared_scalar=prepared_scalar)
        elif host.lifetime_dialog and (('scalar', 'value') in keys or removed_value(host.lifetime_dialog.data)):
            host.close_flim_workspace()
            host.render_data()
            host.sections.refresh()
            host.refresh_dataset_heading()
        if host.scalar_workspace is not None:
            host.scalar_workspace.sources_panel.refresh()
        host.rebuild_tree()
        host.clear_scene_rows()
        current = active_source_entry(host)
        if current is not None:
            item = host._scene_item_for_key(('source', current['id']))
            if item is not None:
                host.tree.setCurrentItem(item)
                host.tree.scrollToItem(item)
        host.arena_session.queue()
        host.statusBar().showMessage('已从工作区移除所选数据，原始文件保留。', 10000)

    scene = replacement.get('scene') if replacement is not None else None
    keeps_scalar = scene and scene[2] is not None and not removed_value(scene[2][0])
    if replacement is not None and (replacement['dataset'] is None or keeps_scalar):
        original = host.dataset

        def ready(payload):
            if host.dataset is original and not host._window_closed:
                apply_removal(*payload)
            return False  # Keep the removal message after this read completes.

        return host.run_open_job('移除并切换体积', replacement['name'],
            lambda cancel, progress: _prepare_volume_activation(replacement, cancel, progress,
                                                                 discard_scalar=removed_value), ready)
    apply_removal(replacement['dataset'] if replacement is not None else None)
    return True


def import_scene(host, groups, *, overlay=False, show_flim=True):
    """Stage every read before publishing; failed/cancelled reads preserve the scene."""
    if host.busy: return
    original = host.dataset; catalog = list(scene_sources(host)); entries = []
    previous_groups=list(getattr(host,'_render_source_groups',[]))
    def read(cancel, progress):
        for i, paths in enumerate(groups):
            progress(f'读取 {i+1}/{len(groups)} · {Path(paths[0]).name}', i, len(groups))
            try:
                ds = read_source(paths, cancel=cancel)
            except (OSError, ValueError) as error:
                if len(paths) > 1: raise
                raise ValueError(f'无法打开「{Path(paths[0]).name}」：{error}') from error
            entries.append(source_entry(ds, paths))
        if cancel(): raise InterruptedError('已取消读取。')
        accepted = []
        if overlay:
            from weiview.channels.channel_edit import plan_add_channels
            reference = original
            for entry in entries:
                ds = entry['dataset']
                if reference is not None:
                    try:
                        plan_add_channels(reference, ds)
                    except ValueError as error:
                        entry['overlay_issue'] = str(error)
                        continue
                else:
                    reference = ds
                accepted.append(entry)
        result = combine_datasets([entry['dataset'] for entry in accepted], target=original, cancel=cancel) if accepted else None
        return result, accepted
    def done(payload):
        if host.dataset is not original or host._window_closed: return
        result, accepted = payload
        host._volume_sources = catalog + entries
        separate = [entry for entry in entries if 'overlay_issue' in entry]
        overlay_applied = False

        def report_separate():
            if host._window_closed or not separate or (accepted and not overlay_applied):
                return
            item = host._scene_item_for_key(('source', separate[0]['id']))
            if item is not None:
                host.tree.scrollToItem(item)
            combined = f'已叠加 {len(accepted)} 份，' if accepted else ''
            host.statusBar().showMessage(
                f'{combined}{len(separate)} 份作为独立体积。悬停「未叠加」条目查看原因。', 15000)

        from weiview.library.arena_host import remember_imported_sources
        try:remember_imported_sources(host,entries)
        except (OSError,ValueError,TypeError) as error:
            host.statusBar().showMessage('数据已读取，但最近预览未保存：'+str(error),10000)
        def remember_overlay():
            nonlocal overlay_applied
            overlay_applied = True
            host._render_source_groups=previous_groups+[list(entry['paths']) for entry in accepted]
            host.arena_session.remember_scene()
        if result is not None:
            if original is None:
                host.set_dataset(result['dataset'],preserve_sources=True)
                remember_overlay()
            else:
                # Reuse the established same-grid channel edit/undo owner.
                from weiview.channels.channel_host import _start
                _start(host, lambda cancel: result, adding=True, on_applied=remember_overlay, on_finished=report_separate)
        elif original is None:
            host.set_dataset(entries[0]['dataset'],preserve_sources=True)
            host._render_source_groups=[list(entries[0]['paths'])];host.arena_session.remember_scene()
            if show_flim: host.open_lifetime()
        elif host.pages.currentWidget() in (host.arena,host.empty):
            host.return_to_workspace()
        host.rebuild_tree()
        if host.scalar_workspace is not None: host.scalar_workspace.sources_panel.refresh()
        host.scene_flim_button.setEnabled(True)
        if result is None or original is None:
            QtCore.QTimer.singleShot(0, report_separate)
    host.run_open_job('导入场景数据', f'{len(groups)} 份数据', read, done)
