"""Channel edit adapter: existing readers/jobs, exact display-aware image undo."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from PyQt5 import QtWidgets

CACHE_ROOT=Path(__file__).resolve().parents[2]/'temp'


@dataclass
class ChannelUndo:
    dataset: object
    channels: list
    channel: int
    frame: int
    scene: object = None


def _start(host,calculate,*,adding=False,on_finished=None,on_applied=None):
    from weiview.data_io.data import sample_range
    from weiview.rendering.rendering import COLORS
    from weiview.data_io.object_import import dataset_metadata
    from weiview.channels import channel_scene_host
    channel_scene_host.close_source_tools(host)
    if host.display_timer.isActive():host.apply_display()
    source=host.dataset;binding=host.image_processing_binding();frame=host.current_frame
    scene=channel_scene_host.capture_scene(host)
    original_objects=tuple((o['id'],id(o),id(o['result'])) for o in host.objects)
    event=Event();host.tracking_cancel=event
    def work():
        try:
            result=calculate(event.is_set)
            if adding:
                result['ranges']=[sample_range(result['dataset'].volume(frame,c)) for c in result['summary']['added_channels']]
            if event.is_set() or not host.image_processing_current(binding):return None
            mapping={old:new for new,old in enumerate(result['summary']['kept_channels'])}
            added=[dict(low=low,high=high,gamma=1.,opacity=.65,color=list(COLORS[c%len(COLORS)]),visible=False)
                   for c,(low,high) in zip(result['summary'].get('added_channels',()),result.get('ranges',()))]
            result['scene']=channel_scene_host.plan_scene(scene,mapping,dataset_metadata(result['dataset']),added)
            return result
        except InterruptedError:return None
    def done(result):
        if result is None or event.is_set() or host._window_closed:return
        if not host.image_processing_current(binding):
            host.statusBar().showMessage('来源已变化，本次通道结果未应用。',10000);return
        if tuple((o['id'],id(o),id(o['result'])) for o in host.objects)!=original_objects:
            host.statusBar().showMessage('分析对象已变化，本次通道结果未应用。',10000);return
        if result['summary']['noop']:return
        if host.display_timer.isActive():host.apply_display()
        old=deepcopy(host.channels);channel=host.channel_combo.currentIndex();current_frame=host.current_frame
        previous=host.edit_history.image_state(ChannelUndo(source,old,channel,current_frame,scene))
        if adding:
            states=deepcopy(old);visible=sum(s['visible'] for s in states)
            for c,(low,high) in zip(result['summary']['added_channels'],result['ranges']):
                shown=visible<4;visible+=int(shown)
                states.append(dict(low=low,high=high,gamma=1.,opacity=.65,color=list(COLORS[c%len(COLORS)]),visible=shown))
        else:
            kept=result['summary']['kept_channels'];states=[deepcopy(old[c]) for c in kept]
            survivor=channel if channel in kept else min(kept,key=lambda c:(abs(c-channel),c))
            channel=kept.index(survivor)
        channel_scene_host.apply_channel_scene(host,result['dataset'],states,channel,current_frame,result['scene'])
        host.edit_history.record(previous)
        if on_applied is not None:on_applied()
        removed_pair=scene['flim'] is not None and result['scene']['flim'] is None
        message='已删除强度通道并解除 FLIM 配对。' if removed_pair else '通道已更新，保留有效分析和测量。'
        host.statusBar().showMessage(message+' Ctrl+Z 恢复操作前的图像与场景。',15000)
    host.run_job('添加通道' if adding else '删除通道',work,done,on_finished=on_finished)


def open_delete_channels(host):
    if host.dataset is None or host.busy:return
    from weiview.channels.channel_dialog import DeleteChannelsDialog
    from weiview.channels.channel_edit import delete_channels
    dataset=host.dataset;binding=host.image_processing_binding()
    pane=host.scalar_workspace
    flim_channel=pane.channel if pane and pane.controller.data is not None else None
    dialog=DeleteChannelsDialog(dataset,parent=host,flim_channel=flim_channel)
    try:
        if dialog.exec_()!=QtWidgets.QDialog.Accepted:return
        options=dialog.parameters()
    finally:dialog.deleteLater()
    if host._window_closed or not host.image_processing_current(binding):return
    _start(host,lambda cancel:delete_channels(dataset,**options,cancel=cancel))


def open_add_channels(host,path=None):
    from weiview.channels.channel_dialog import AddChannelsDialog
    from weiview.channels.channel_edit import append_channels
    return _open_add_source(host,path,dialog_type=AddChannelsDialog,calculate=append_channels,
        start=lambda w,fn,done:_start(w,fn,adding=True,on_finished=done),title='追加通道')


def _open_add_source(host,path,*,dialog_type,calculate,start,title):
    if host.dataset is None or host.busy:return
    from weiview.data_io.format_dialog import FILE_FILTER, backend_for, reader_preferences, reader_options, SeriesDialog
    from weiview.data_io.format_conversion import inspect_input, load_input, _close_mmap
    if path is None:path,_=QtWidgets.QFileDialog.getOpenFileName(host,'选择'+title+'的图像','',FILE_FILTER)
    if not path:return
    target=host.dataset;binding=host.image_processing_binding()
    backend=backend_for(path,reader_preferences(host.settings));options=reader_options(host.settings)
    try:
        CACHE_ROOT.mkdir(parents=True,exist_ok=True);cache=TemporaryDirectory(prefix='channel-import-',dir=CACHE_ROOT)
    except OSError as error:host.error('无法创建'+title+'缓存：'+str(error));return
    workdir=Path(cache.name);loading=False;event=Event();host.tracking_cancel=event
    def current():return not host._window_closed and host.image_processing_current(binding)
    def clean():
        try:cache.cleanup()
        except OSError as error:host.statusBar().showMessage(title+'缓存尚未清理：'+str(error),15000)
    def inspect():
        try:return inspect_input(path,workdir,backend=backend,backend_options=options,cancel=event.is_set)
        except InterruptedError:return None
    def choose(rows):
        nonlocal loading
        if rows is None or event.is_set() or not current():return
        if not rows:host.error('文件中没有可读取的图像序列。');return
        index=rows[0]['index']
        if len(rows)>1:
            selector=SeriesDialog(rows,host)
            try:
                if selector.exec_()!=QtWidgets.QDialog.Accepted:return
                index=selector.selected_index()
            finally:selector.deleteLater()
        if not current():return
        load_event=Event();host.tracking_cancel=load_event
        def load():
            try:return load_input(path,index,workdir,backend=backend,backend_options=options,cancel=load_event.is_set)
            except InterruptedError:return None
        def loaded(source):
            if source is None:return
            if load_event.is_set() or not current():_close_mmap(source);return
            dialog=dialog_type(target,source,parent=host);submitted=False
            try:
                if dialog.exec_()!=QtWidgets.QDialog.Accepted:return
                parameters=dialog.parameters()
                if not current():return
                start(host,lambda cancel:calculate(target,source,**parameters,cancel=cancel),lambda:_close_mmap(source))
                submitted=True
            finally:
                dialog.deleteLater()
                if not submitted:_close_mmap(source)
        loading=True
        host.run_job('读取'+title+'的图像',load,loaded,on_finished=clean)
    host.run_job('检查'+title+'的文件',inspect,choose,on_finished=lambda:clean() if not loading else None)
