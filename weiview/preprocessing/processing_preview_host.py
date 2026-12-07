"""Apply or export a detached processing preview on an unchanged spatial grid."""
from copy import deepcopy

from weiview.app.save_paths import choose_export_path, save_error
from weiview.channels.channel_scene_host import RECORD_FIELDS, apply_channel_scene, close_source_tools
from weiview.data_io.data import sample_range, save_dataset


def apply_processed_dataset(host,derived,summary,label,*,show_channel=None,preview=None):
    if host.lifetime_dialog and host.lifetime_dialog.running:
        host.statusBar().showMessage('请等待 FLIM 刷新完成后再应用处理结果。',8000);return
    if host.display_timer.isActive():host.apply_display()
    previous=host.edit_history.image_state(capture_scene=True)
    scene=previous.image.scene
    states=deepcopy(host.channels);channel=host.channel_combo.currentIndex();frame=host.current_frame
    for ci in summary['channels']:
        states[ci]['low'],states[ci]['high']=sample_range(derived.volume(frame,ci))
    if show_channel is not None:
        states[show_channel]['visible']=True
        if sum(state['visible'] for state in states)>4:
            other=next(ci for ci,state in enumerate(states) if ci!=show_channel and state['visible'])
            states[other]['visible']=False

    # Analysis results belong to the original intensities; same-grid measurements still apply.
    prepared=dict(scene,objects=[],actors={},id_cache={},object_history={},
                  rows=[],statistics_object_id=None,statistics_level=None,stats_title='对象统计')
    for key in RECORD_FIELDS:
        if key!='measurement_records':prepared[key]=[]
    pair=scene['flim']
    if pair is not None and pair['channel'] in summary['channels']:
        series=pair['data'].get('time_series')
        frames=range(len(series['values'])) if series else (pair['frame'],)
        if any(t in frames for t in summary['frames']):prepared['flim']=None

    if preview is not None:preview.accept()
    close_source_tools(host)
    apply_channel_scene(host,derived,states,channel,frame,prepared)
    host.edit_history.record(previous)
    host.statusBar().showMessage(f'{label}结果已应用。Ctrl+Z 恢复原图及分析场景。',15000)


def show_processing_preview(host, dialog, slot, binding, summary, label, *, show_channel=None):
    derived=dialog.derived
    setattr(host,slot,dialog)

    def finished(_):
        if getattr(host,slot) is dialog:setattr(host,slot,None)
        dialog.deleteLater()

    def ready():
        return (not host.busy and not host._window_closed and getattr(host,slot) is dialog
                and host.image_processing_current(binding))

    def apply():
        if ready():
            apply_processed_dataset(host,derived,summary,label,show_channel=show_channel,preview=dialog)

    def export():
        if not ready():return
        formats=(('压缩体数据 (*.npz)','.npz',('.npz',)),('OME-TIFF (*.tif *.tiff)','.ome.tif',('.tif','.tiff')),
                 ('NumPy 体数据 (*.npy)','.npy',('.npy',)))
        path=choose_export_path(dialog,'导出'+label+'结果',host.save_destination(derived.name+'.npz'),formats)
        if not path or not ready():return
        def write():
            try:save_dataset(path,derived)
            except OSError as error:raise OSError(save_error(path,error)) from error
            return path
        def exported(output):
            host.settings.setValue('last_save_directory',str(output.parent))
            host.statusBar().showMessage('处理结果已导出：'+str(output),12000)
        host.run_job('导出'+label+'结果',write,exported)

    dialog.finished.connect(finished)
    dialog.applyRequested.connect(apply)
    dialog.exportRequested.connect(export)
    dialog.show()
