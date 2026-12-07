"""Ordered history for main-window ROI, image, mask and scene edits."""
from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class RoiState:
    bounds: tuple
    clipped: bool
    visible: bool
    analysis_scope: bool
    full_image_final: bool


@dataclass(frozen=True)
class RoiEditState:
    roi: RoiState
    positions: tuple


@dataclass(frozen=True)
class ImageState:
    image: object
    roi: RoiState
    workspace: dict | None


@dataclass(frozen=True)
class MaskState:
    workspace: object
    regions: tuple


@dataclass(frozen=True)
class SceneDeleteState:
    binding: tuple
    objects: tuple


@dataclass(frozen=True)
class SceneImportState:
    snapshot: SceneDeleteState


class EditHistory:
    def __init__(self, host):
        self.host = host
        self.undo = []
        self.redo = []

    def refresh(self):
        host = self.host
        ready = host.dataset is not None and not host.busy
        for action, entries, verb in ((host.undo_action, self.undo, '撤销'),
                                       (host.redo_action, self.redo, '重做')):
            action.setEnabled(ready and bool(entries))
            labels = {ImageState: '图像编辑', RoiEditState: 'ROI 修改', MaskState: 'FLIM 遮罩',
                      SceneDeleteState: '场景删除', SceneImportState: '对象导入'}
            label = labels[type(entries[-1])] if entries else ''
            shortcuts = 'Ctrl+Z' if action is host.undo_action else 'Ctrl+Y / Ctrl+Shift+Z'
            action.setToolTip(f'{verb}{label}（{shortcuts}）' if entries else f'{verb}（{shortcuts}）')
        delete_button = getattr(host, 'scene_undo_delete', None)
        if delete_button is not None:
            latest_delete = bool(self.undo) and isinstance(self.undo[-1], SceneDeleteState)
            delete_button.setVisible(latest_delete)
            delete_button.setEnabled(ready and latest_delete)
        host.clear_roi_action.setEnabled(ready and host.roi_can_clear())
        workspace = host.scalar_workspace
        host.clear_flim_mask_action.setEnabled(ready and workspace is not None and workspace.has_frame_mask())

    def clear(self):
        self.undo.clear()
        self.redo.clear()
        self.refresh()

    def forget_masks(self, workspace):
        for entries in (self.undo, self.redo):
            entries[:] = [entry for entry in entries if not isinstance(entry, MaskState) or entry.workspace is not workspace]
        self.refresh()

    def image_state(self, image=None, *, capture_scene=False):
        from weiview.channels.channel_host import ChannelUndo

        host = self.host
        if host._roi_edit_timer.isActive():
            host._roi_edits_changed(remember=True)
        if image is None:
            if capture_scene:
                from weiview.channels.channel_scene_host import capture_scene as snapshot_scene
                scene = snapshot_scene(host)
                try:
                    scene['creation_scope'] = host.creation_time_scope.options()
                except ValueError:
                    scene['creation_scope'] = None
            else:
                scene = None
            image = ChannelUndo(host.dataset, deepcopy(host.channels),
                                host.channel_combo.currentIndex(), host.current_frame, scene)
        return ImageState(image, host.roi_state(), host.workspace_view_state() if image.scene is None else None)

    def record(self, previous):
        self.undo.append(previous)
        self.redo.clear()
        # Bound the retained image and actor data while keeping the newest steps in order.
        for retained_type in (ImageState, (SceneDeleteState, SceneImportState)):
            positions = [i for i, entry in enumerate(self.undo) if isinstance(entry, retained_type)]
            if len(positions) > 2:
                del self.undo[:positions[-3] + 1]
        del self.undo[:-64]
        self.refresh()

    def record_roi(self, previous, indices):
        self.record(RoiEditState(previous, tuple(zip(indices, self.host.sections.indices))))

    def step(self, *, forward=False):
        host = self.host
        if host.dataset is None or host.busy:
            return
        if host._roi_edit_timer.isActive():
            host._roi_edits_changed(remember=True)
        source, destination = (self.redo, self.undo) if forward else (self.undo, self.redo)
        if not source:
            return
        target = source[-1]
        if isinstance(target, ImageState):
            if host.lifetime_dialog and host.lifetime_dialog.running:
                host.statusBar().showMessage('请等待 FLIM 刷新完成后再恢复图像。', 6000)
                return
            current = self.image_state(capture_scene=target.image.scene is not None)
            if not self._restore_image(target):
                return
            label = '图像编辑'
        elif isinstance(target, MaskState):
            workspace = target.workspace
            current = MaskState(workspace, workspace.controller.excluded_regions)
            if not workspace.apply_mask_regions(target.regions, remember=False):
                return
            label = 'FLIM 遮罩'
        elif isinstance(target, (SceneDeleteState, SceneImportState)):
            imported = isinstance(target, SceneImportState)
            snapshot = target.snapshot if imported else target
            if not host._creation_current(snapshot.binding):
                host.statusBar().showMessage('图像来源已改变，无法恢复该次场景编辑。', 6000)
                return
            if forward != imported:
                current = host.reapply_scene_deletion(snapshot, keep_selection=imported)
                if current is None:
                    return
            else:
                if not host.restore_scene_deletion(snapshot, keep_selection=imported):
                    return
                current = snapshot
            if imported:
                current = SceneImportState(current)
            label = '对象导入' if imported else '场景删除'
        else:
            previous = host.roi_state()
            indices = tuple(host.sections.indices)
            # Restore an axis only while it is still where the ROI edit left it.
            position = tuple(before if value == after else value
                             for value, (before, after) in zip(indices, target.positions))
            host.restore_roi(target.roi, position=position)
            current = RoiEditState(previous, tuple(zip(indices, host.sections.indices)))
            label = 'ROI 修改'
        destination.append(current)
        source.pop()
        self.refresh()
        host.statusBar().showMessage(f'已{"重做" if forward else "撤销"}{label}', 5000)

    def _restore_image(self, target):
        host = self.host
        image = target.image
        if image.scene is not None:
            from weiview.channels.channel_scene_host import apply_channel_scene, close_source_tools
            close_source_tools(host)
            apply_channel_scene(host, image.dataset, deepcopy(image.channels), image.channel, image.frame, image.scene)
        else:
            previous = host.dataset
            same_grid = (previous.shape[-3:] == image.dataset.shape[-3:]
                         and previous.spacing == image.dataset.spacing and previous.unit == image.dataset.unit)
            if not host.replace_workspace_image(image.dataset, deepcopy(image.channels), frame=image.frame,
                                                channel=image.channel, preserve_measurements=same_grid):
                return False
        if host.dataset is not image.dataset:
            return False
        host.restore_roi(target.roi)
        if target.workspace is not None:
            host.restore_workspace_view(target.workspace)
        return True
