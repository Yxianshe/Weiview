"""Resample3D adapter over existing job, comparison, data IO and apply owners."""
from dataclasses import replace
import math
from threading import Event
from PyQt5 import QtWidgets


def _position(source,target,indices):
    return tuple(min(n-1,max(0,math.floor(i*a/b+.5))) for i,a,b,n in
        zip(indices,source.spacing,target.spacing,target.shape[-3:][::-1]))


def _resampled_view(source,target,state):
    viewports={}
    for plane,viewport in state['viewports'].items():
        # The canvas origin is half a voxel before the physical center of voxel zero.
        offsets=[(target.spacing[i]-source.spacing[i])/2 for i in map('XYZ'.index,plane)]
        viewports[plane]=dict(viewport,center=[center+offset for center,offset in zip(viewport['center'],offsets)])
    return dict(state,indices=_position(source,target,state['indices']),viewports=viewports)


def open_resample(host):
    if host.dataset is None or host.busy:return
    if host.resample_preview:host.resample_preview.close()
    from weiview.preprocessing.resample_dialog import Resample3DDialog
    from weiview.preprocessing.resample_3d import resample_dataset
    from weiview.preprocessing.image_processing_ui import ImageComparisonDialog
    from weiview.data_io.data import save_dataset
    dataset=host.dataset;binding=host.image_processing_binding();channel=host.channel_combo.currentIndex();frame=host.current_frame
    def current():return not host._window_closed and host.image_processing_current(binding)
    config=Resample3DDialog(dataset,parent=host)
    try:
        if config.exec_()!=QtWidgets.QDialog.Accepted:return
        if not current():host.statusBar().showMessage('来源已变化，请重新打开重采样。',10000);return
        options=config.parameters()
    finally:config.deleteLater()
    if tuple(options['size_xyz'])==tuple(dataset.shape[-3:][::-1]):
        host.statusBar().showMessage('尺寸未变化，当前数据和分析保持原状。',10000);return
    event=Event();host.tracking_cancel=event
    def calculate():
        try:return resample_dataset(dataset,**options,cancel=event.is_set)
        except InterruptedError:return None
    def done(result):
        if result is None or event.is_set() or not current():return
        derived=result['dataset'];summary=result['summary']
        if summary['noop']:return
        dialog=ImageComparisonDialog(dataset,derived,summary,channel,frame,parent=host,
            title='三维重采样 · 结果对比',position_mapper=_position,
            description='光标按物理位置联动，取最近网格点；重采样不增加实测细节。',
            counts_text=f'结果 {summary["size_xyz"]} · {summary["dtype"]} · 输出 {summary["output_bytes"]/1024**2:.2f} MiB（不含源图和工作缓冲）',
            policy_text='应用保留取景与选区。旧分析和测量需重新计算；Ctrl+Z 恢复原图与取景。')
        view=host.workspace_view_state()
        if view['mode']=='slice':
            dialog.before.set_slice_plane(view['plane']);dialog.after.set_slice_plane(view['plane'])
        elif view['mode']=='section':dialog.xyz.setChecked(True)
        dialog.before.set_position(view['indices'])
        for label,ds,title in ((dialog.source_metadata,dataset,'原图'),(dialog.derived_metadata,derived,'结果')):
            size=' × '.join(str(n) for n in ds.shape[-3:][::-1]);steps=' × '.join(format(s,'.4g') for s in ds.spacing)
            label.setText(f'{title}  {size} · C {ds.n_channels} · T {ds.n_frames}\n体素 {steps} {ds.unit}')
        dialog.range_label.setToolTip(dialog.range_label.text())
        low,high=dialog.display_range
        dialog.range_label.setText(f'对比范围 {low:.4g}–{high:.4g} · 线性灰度，仅显示裁剪')
        host.resample_preview=dialog;closed=False
        def finished(_):
            nonlocal closed
            closed=True
            if host.resample_preview is dialog:host.resample_preview=None
            dialog.deleteLater()
        def valid():return not closed and current()
        def apply():
            if host.busy or not valid():return
            if host.lifetime_dialog and host.lifetime_dialog.running:
                host.statusBar().showMessage('请等待 FLIM 刷新完成后再应用重采样。',8000);return
            if host.display_timer.isActive():host.apply_display()
            from weiview.scene.roi_box_core import indices_from_world, world_edges
            previous=host.edit_history.image_state()
            image=previous.image
            def remap(region):
                faces = world_edges(region, dataset.shape[-3:], dataset.spacing)
                return indices_from_world(faces, derived.shape[-3:], derived.spacing)
            bounds = remap(previous.roi.bounds)
            regions = tuple((name, remap(region)) for name, region in previous.roi.saved_regions)
            workspace=_resampled_view(dataset,derived,previous.workspace)
            dialog.accept()
            if not host.replace_workspace_image(derived,host.channels,frame=image.frame,channel=image.channel):return
            host.restore_roi(replace(previous.roi, bounds=bounds, saved_regions=regions))
            host.restore_workspace_view(workspace)
            host.edit_history.record(previous)
            host.statusBar().showMessage('重采样已应用，取景和选区已映射到新网格。Ctrl+Z 恢复原图与取景。',15000)
        def export():
            if host.busy or not valid():return
            path,_=QtWidgets.QFileDialog.getSaveFileName(host,'导出重采样结果',derived.name+'.npz','体数据 (*.npz *.npy *.tif *.tiff)')
            if not path or not valid():return
            def write():
                if valid():save_dataset(path,derived);return str(path)
                return None
            def exported(saved):
                if saved and valid():host.statusBar().showMessage('重采样结果已导出：'+saved,12000)
            host.run_job('导出重采样结果',write,exported)
        dialog.finished.connect(finished);dialog.applyRequested.connect(apply);dialog.exportRequested.connect(export);dialog.show()
    host.run_job('三维重采样',calculate,done)
