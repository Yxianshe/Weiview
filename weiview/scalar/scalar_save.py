"""Save options for the FLIM toolbar."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PyQt5 import QtWidgets

from weiview.app.save_paths import choose_save_path, save_error
from weiview.app.widgets import heading


class FlimSaveDialog(QtWidgets.QDialog):
    def __init__(self, pane):
        super().__init__(pane)
        self.setWindowTitle('保存 FLIM')
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(heading('选择保存内容'))
        self.options = QtWidgets.QButtonGroup(self)
        self.keys = ('project', 'image', 'volume', 'config')
        labels = ('完整项目 (.weiview)', '当前画面 (TIFF)', '强度与寿命体数据 (OME-TIFF)', 'FLIM 配置 (.json)')
        for index, label in enumerate(labels):
            option = QtWidgets.QRadioButton(label)
            self.options.addButton(option, index)
            layout.addWidget(option)
            if index >= 2:
                option.setEnabled(pane.controller.data is not None)
        self.options.button(0).setChecked(True)
        self.options.button(0).setToolTip('保存当前数据、寿命体、显示设置、场景和关键帧。')
        self.options.button(3).setToolTip('保存数据来源路径和 FLIM 显示设置。')
        self.roi_only=QtWidgets.QCheckBox('仅导出当前三维 ROI')
        self.roi_only.setEnabled(False)
        self.options.button(2).toggled.connect(self.roi_only.setEnabled)
        layout.addWidget(self.roi_only)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(buttons.Save).setText('保存')
        buttons.button(buttons.Save).setDefault(True)
        buttons.button(buttons.Cancel).setText('取消')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selection(self):
        return self.keys[self.options.checkedId()]


def open_flim_save(pane):
    host, controller = pane.host, pane.controller
    if host.busy or controller.running:
        return
    dialog = FlimSaveDialog(pane)
    try:
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        choice = dialog.selection()
        roi_only=dialog.roi_only.isChecked()
    finally:
        dialog.deleteLater()
    if choice == 'project':
        host.save_current_project()
    elif choice == 'image':
        host.export_snapshot(tiff_only=True)
    elif choice == 'volume':
        _save_flim_volume(pane, roi_only)
    else:
        controller.save_session(suggested=host.save_destination('FLIM.json'),enabled=pane.enabled.isChecked())


def _save_flim_volume(pane, roi_only):
    host, controller = pane.host, pane.controller
    source = controller.data
    if host.scalar_workspace is not pane or source is None:
        return
    try:
        bounds = host.roi_bounds() if roi_only else None
    except ValueError as error:
        host.error(str(error))
        return
    binding = host.image_processing_binding()
    dataset = binding[0]
    channel = pane.channel
    label, unit = controller.value_name.text(), controller.value_unit.text()
    path = choose_save_path(pane, '保存强度与寿命体数据', host.save_destination('FLIM.ome.tif'),
                            'OME-TIFF (*.tif *.tiff)', '.ome.tif', ('.tif', '.tiff'))
    if path is None:
        return
    if (host.scalar_workspace is not pane or not host.image_processing_current(binding)
            or controller.data is not source or pane.channel != channel):
        host.statusBar().showMessage('选择文件期间 FLIM 数据已改变，请重新导出。', 8000)
        return
    if not host.verify_roi_export_bounds(bounds):
        return
    provenance = dataset.spatial_provenance
    series = source.get('time_series')
    count = len(series['values']) if series else 0
    intensity_series = dataset.data[:count, channel:channel+1] if series else None
    frame_times = dataset.frame_times[:count] if series and dataset.frame_times is not None else None
    time_origin = dataset.time_origin if frame_times is not None else ''

    def write():
        try:
            write_flim_tiff(path, source, label, unit, bounds=bounds, provenance=provenance,
                            intensity_series=intensity_series, frame_times=frame_times, time_origin=time_origin)
        except OSError as error:
            raise OSError(save_error(path, error)) from error
        return path

    host.run_job('保存 FLIM 体数据', write,
                 lambda output: host.settings.setValue('last_save_directory', str(output.parent)))


def write_flim_tiff(path, pair, label, unit, *, bounds=None, provenance=None, intensity_series=None,
                    frame_times=None, time_origin=''):
    """Keep intensity and scalar data in separate OME series with original dtypes."""
    import tifffile
    from weiview.data_io.data import crop_volume, ome_volume_metadata, VolumeDataset

    path = Path(path)
    volumes = []
    intensity, lifetime = pair['intensity'], pair['lifetime']
    series=pair.get('time_series')
    if series:
        intensity, lifetime = intensity_series, series['values'][:,None]
        if intensity is None or intensity.shape!=lifetime.shape:
            raise ValueError('FLIM 时间强度与寿命的尺寸不一致。')
        provenance=dict(provenance or {},flim_time={key:value for key,value in series.items() if key!='values'})
    for pixels, name, source in ((intensity, 'Intensity', pair['intensity_source']),
                                 (lifetime, f'{label} ({unit})' if unit else label, pair['lifetime_source'])):
        ds = VolumeDataset(pixels, spacing=pair['spacing'], unit=pair['unit'], name=name, channel_names=[name],
                           frame_times=frame_times, time_origin=time_origin,
                           source=source, spatial_provenance=dict(provenance or {}))
        if bounds is not None:
            ds=crop_volume(ds,bounds)
        volumes.append((ds, ome_volume_metadata(ds)))
    stage_root = path.parent / 'temp'
    stage_root.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='flim-tiff-', dir=stage_root) as stage:
        pending = Path(stage) / path.name
        with tifffile.TiffWriter(pending, ome=True, bigtiff=sum(ds.data.nbytes for ds, _ in volumes) >= 2**32-2**25) as writer:
            for ds, metadata in volumes:
                writer.write(ds.data, photometric='minisblack', metadata=metadata)
        pending.replace(path)
