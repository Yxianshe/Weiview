"""Small recent-source/display adapter; readers always reopen original files."""
from copy import deepcopy
from pathlib import Path
import os
from PyQt5 import QtCore
from weiview.library.arena_display import display_thumbnail


def open_project_plot(host, path):
    """图像库直接打开项目统计，已有工作区不会被另一份项目替换。"""
    from weiview.data_io.multiple_open import open_windows

    if host.busy or host._window_closed:
        return
    project = Path(path).resolve()
    if host.project_path and Path(host.project_path).resolve() == project:
        _plot_current_project(host)
        return
    if host.dataset is None:
        window = host
        window.request_open_project(path)
    else:
        window, = open_windows(host, [path])

    def after_open(result, error, cancelled):
        if error or cancelled or window._window_closed or not window.project_path:
            return
        if Path(window.project_path).resolve() == project:
            _plot_current_project(window)

    # 主窗口已先连接工程恢复，只有成功恢复的这一次读操作可以启动图表。
    if window.open_operation is not None:
        window.open_operation.finished.connect(after_open)


def _plot_current_project(window):
    """使用当前分析结果初始化图表，已有图表保留用户选择。"""
    from weiview.measurements.vantage_workflow import eligible

    if window.vantage_dialog and not window.vantage_dialog.closed:
        window.open_vantage()
        return
    objects = [obj for obj in window.objects if eligible(obj) and obj['result'].get('rows')]
    if not objects:
        if window.vantage_records:
            window.open_vantage(window.vantage_records[-1])
        else:
            window.error('当前体积没有可绘图的分析结果，请先创建斑点、表面、细胞、丝状体或轨迹。')
        return
    selected = window.selected_object()
    source = next((obj for obj in objects if obj is selected), objects[0])
    window.open_vantage()
    dialog = window.vantage_dialog
    dialog.select_sources([i for i, obj in enumerate(dialog.host_sources) if obj is source])
    dialog.compute()


def recent_thumbnail(dataset, channels, frame, *, scalar_rgba=None):
    """缩略图不可用时，最近打开仍可保存源路径和显示参数。"""
    try:
        return display_thumbnail(dataset, channels, frame, scalar_rgba=scalar_rgba)
    except (OSError, ValueError, TypeError):
        return None


class ArenaSession(QtCore.QObject):
    def __init__(self,host):
        super().__init__(host);self.host=host;self.key=None;self.dataset=None;self.scalar_session=False;self.open_sources=None
        self.timer=QtCore.QTimer(self);self.timer.setSingleShot(True);self.timer.setInterval(350)
        self.timer.timeout.connect(self.save_preview)

    def queue(self):
        if self.key is not None:self.timer.start()

    def detach(self):
        self.save_preview();self.key=None;self.dataset=None;self.open_sources=None

    def current_binding(self):
        if self.key is not None and self.dataset is self.host.dataset:
            return self.key,self.scalar_session,self.open_sources
        return None

    def restore_binding(self,binding):
        if binding is None:return
        self.key,self.scalar_session,self.open_sources=binding
        self.dataset=self.host.dataset
        self.save_preview()

    def remember(self,path,series_key='',*,scalar_session=False,open_sources=None,update_open_directory=True):
        self.scalar_session=scalar_session
        self.key=(str(Path(path).resolve()),str(series_key));self.dataset=self.host.dataset
        self.open_sources=resolve_source_groups(open_sources,Path(path).resolve().parent) if open_sources else None
        self.save_preview(opened=True)
        if update_open_directory:
            self.host.settings.setValue('last_open_directory',str(Path(path) if Path(path).is_dir() else Path(path).parent))

    def remember_time_pair(self, intensity_path, lifetime_path):
        history = self.host.arena_browser._history
        if history is not None:
            self.remember(intensity_path, history.flim_time_series_key(intensity_path, lifetime_path))

    def remember_scene(self,groups=None,*,label=None):
        h=self.host;groups=groups or getattr(h,'_render_source_groups',[])
        if not groups or not groups[0] or not Path(groups[0][0]).exists():return False
        label=label if label is not None else ('场景叠加' if len(groups)>1 else 'TIFF 序列' if len(groups[0])>1 else '0')
        self.remember(groups[0][0],label,open_sources=groups)
        return True

    def ensure_current(self):
        if self.host.dataset is None:return
        if self.key is None or self.dataset is not self.host.dataset:self.remember_scene()
        else:self.save_preview()

    def save_preview(self,*,opened=False):
        self.timer.stop();h=self.host
        if self.key is None or h.dataset is not self.dataset:return
        pane=h.scalar_workspace;scalar=None;rgba=None
        if pane is not None:
            if Path(self.key[0]).suffix.casefold() != '.weiview':
                scalar=pane.binding_record()
                if scalar is not None and self.scalar_session:
                    scalar={key:scalar[key] for key in ('frame','enabled','settings')}
            if pane.matches() and h.channels[pane.channel].get('visible',True):
                rgba=pane.controller.result['projection_rgba']
        metadata=dict(channels=deepcopy(h.channels),frame=h.current_frame,shape=list(h.dataset.shape),
            name=h.dataset.name,spacing=list(h.dataset.spacing),unit=h.dataset.unit)
        provenance=h.dataset.spatial_provenance
        if 'calibration_before' in provenance:
            metadata['spatial_provenance']={key:provenance[key] for key in ('calibration_before','calibrated_axes')
                                            if key in provenance}
        base=Path(self.key[0]).parent
        if scalar is not None:metadata['scalar_display']=scalar
        if self.open_sources:
            metadata['open_sources']=compact_source_groups(self.open_sources,base)
            from weiview.data_io.multiple_data import active_source_entry, scene_sources
            metadata['volume_sources']=[dict(id=entry['id'],name=entry['name'],paths=compact_source_groups([entry['paths']],base)[0])
                for entry in scene_sources(h) if entry['paths']]
            active=active_source_entry(h)
            metadata['active_volume_id']=active['id'] if active and active['paths'] else None
        if scalar is not None:
            if scalar.get('time_series'):
                _compact_recent_time_groups(scalar, base)
            elif self.open_sources:
                for key in ('intensity_paths','value_paths'):
                    if scalar.get(key):scalar[key]=compact_source_groups([scalar[key]],base)[0]
        if self.scalar_session:metadata['scalar_session']=True
        try:
            rgb = recent_thumbnail(h.dataset, h.channels, h.current_frame, scalar_rgba=rgba)
            if rgb is None and not opened:
                return
            save=h.arena_browser.remember_opened if opened else h.arena_browser.update_preview
            save(self.key[0],display_metadata=metadata,rgb=rgb,series_key=self.key[1])
        except (OSError,ValueError,TypeError) as error:
            h.statusBar().showMessage('最近图像预览未保存：'+str(error),8000)


def restore_recent_calibration(dataset,metadata):
    if not metadata or 'spatial_provenance' not in metadata:
        return dataset
    if metadata.get('shape')!=list(dataset.shape):
        raise ValueError('源数据尺寸与历史标定不一致。请重新导入源数据后校准。')
    from dataclasses import replace
    from weiview.measurements.calibration_core import saved_calibration
    calibration=saved_calibration(metadata)
    calibration['spatial_provenance']=dict(dataset.spatial_provenance,**calibration['spatial_provenance'])
    return replace(dataset,**calibration)


def prepare_recent_source(dataset,metadata,*,cancel,progress):
    calibrated=restore_recent_calibration(dataset,metadata)
    record=(metadata or {}).get('scalar_display')
    if record is None:return calibrated,None
    from weiview.scalar.lifetime_data import load_project_scalar
    from weiview.scalar.lifetime_dialog import LifetimeDialog
    pair=load_project_scalar(record,dataset,Path(dataset.source).parent,cancel=cancel)
    pair.update(spacing=calibrated.spacing,unit=calibrated.unit)
    result=LifetimeDialog.prepare_first_display(pair,record['settings'],cancel=cancel,progress=progress)
    return calibrated,(pair,result)


def accept_source(host,dataset,path,series_key='',metadata=None,scalar=None):
    metadata=metadata or {};channels=metadata.get('channels')
    if metadata.get('shape')!=list(dataset.shape):channels=None
    frame=min(max(0,int(metadata.get('frame',0))),dataset.n_frames-1)
    host.set_dataset(dataset,channels,initial_frame=frame)
    open_sources=metadata.get('open_sources')
    if open_sources:host._render_source_groups=resolve_source_groups(open_sources,Path(path).parent)
    if metadata.get('volume_sources'):
        from weiview.data_io.multiple_data import restore_source_catalog
        host._volume_sources=restore_source_catalog(dataset,metadata,Path(path).parent,
            open_sources=host._render_source_groups if open_sources else ())
        host.rebuild_tree()
    elif open_sources and len(host._render_source_groups)==1:
        # A directly reopened imported sequence can have a preview without a catalog.
        host._volume_sources[0]['paths']=tuple(host._render_source_groups[0])
        host.rebuild_tree()
    if scalar is not None:
        host.open_lifetime();pane=host.scalar_workspace;record=metadata['scalar_display']
        pane.frame=record['frame'];pane.channel=record['channel']
        pane.controller.reference_frame=pane.frame;pane.controller.reference_channel=pane.channel
        with QtCore.QSignalBlocker(pane.enabled):pane.enabled.setChecked(record['enabled'])
        pair,result=scalar
        pane.controller.set_pair(pair,prepared_result=result)
    host.arena_session.remember(path,series_key,open_sources=metadata.get('open_sources'))


def resolve_source_groups(groups,base):
    return [[str((Path(p) if Path(p).is_absolute() else base/p).resolve()) for p in group] for group in groups]


def compact_source_groups(groups,base):
    def relative(path):
        try:return os.path.relpath(path,base)
        except ValueError:return str(path)
    return [[relative(path) for path in group] for group in groups]


def _compact_recent_time_groups(record, base):
    keys = ('intensity_paths', 'value_paths')
    groups = [record[key] for key in keys]
    if not all(groups):
        return
    folders = [(base / group[0]).parent for group in groups]
    record['time_path_bases'] = compact_source_groups([folders], base)[0]
    for key, folder, group in zip(keys, folders, groups):
        record[key] = compact_source_groups([[base / path for path in group]], folder)[0]


def resolve_recent_time_groups(record, base):
    groups = [record['intensity_paths'], record['value_paths']]
    folders = record.get('time_path_bases')
    if folders is None:
        return resolve_source_groups(groups, base)
    roots = resolve_source_groups([folders], base)[0]
    return [resolve_source_groups([group], Path(root))[0] for group, root in zip(groups, roots)]


def remember_imported_sources(host,entries):
    from weiview.data_io.data import sample_range
    from weiview.rendering.rendering import COLORS
    for entry in entries:
        paths=entry['paths']
        if not paths:continue
        ds=entry['dataset'];states=[]
        for channel in range(ds.n_channels):
            low,high=sample_range(ds.volume(0,channel))
            states.append(dict(low=low,high=high,gamma=1.,opacity=.65,color=list(COLORS[channel%len(COLORS)]),visible=channel<4))
        metadata=dict(channels=states,frame=0,shape=list(ds.shape),name=ds.name,spacing=list(ds.spacing),unit=ds.unit,
            open_sources=compact_source_groups([paths],Path(paths[0]).parent))
        host.arena_browser.remember_opened(paths[0],metadata,recent_thumbnail(ds,states,0),
            series_key='TIFF 序列' if len(paths)>1 else '0')


def open_recent_sources(host,path,metadata):
    from weiview.data_io.multiple_data import read_source,combine_datasets
    groups=resolve_source_groups(metadata['open_sources'],Path(path).parent)
    def read(cancel,progress):
        datasets=[]
        for i,paths in enumerate(groups):
            progress(f'重新读取 {i+1}/{len(groups)}',i,len(groups));datasets.append(read_source(paths,cancel=cancel))
        ds=datasets[0] if len(datasets)==1 else combine_datasets(datasets,cancel=cancel)['dataset']
        return prepare_recent_source(ds,metadata,cancel=cancel,progress=progress)
    host.run_open_job('打开最近数据',path,read,
        lambda payload:accept_source(host,payload[0],path,metadata.get('series_key',''),metadata,payload[1]))
