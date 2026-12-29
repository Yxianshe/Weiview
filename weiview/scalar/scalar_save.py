"""Save options for the FLIM toolbar."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PyQt5 import QtCore, QtWidgets

from weiview.app.save_paths import choose_save_path, save_error
from weiview.app.widgets import icon, note


class FlimSaveDialog(QtWidgets.QDialog):
    def __init__(self, pane):
        super().__init__(pane)
        self.setWindowTitle('保存 FLIM')
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        self.setMinimumWidth(370)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        title = QtWidgets.QLabel('选择保存内容')
        title.setProperty('sectionTitle', True)
        layout.addWidget(title)
        self.options = QtWidgets.QButtonGroup(self)
        self.keys = ('project', 'image', 'volume', 'config')
        choices = (
            ('完整项目', '.weiview', '保存数据、配对、显示设置、场景和动画关键帧。'),
            ('当前画面', 'TIFF', '保存当前视角的渲染图或切片画面。'),
            ('强度与寿命体数据', 'OME-TIFF', '分别保存强度与寿命的原始值和空间标定。时间序列保留所有配对帧。'),
            ('FLIM 配置', '.json', '只保存源文件路径和显示设置。重新打开时需要原始文件。'),
        )
        for index, (label, suffix, description) in enumerate(choices):
            option = QtWidgets.QRadioButton(label)
            option.setIcon(icon(('box', 'camera', 'volume', 'settings-2')[index]))
            option.setToolTip(description)
            self.options.addButton(option, index)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(option, 1)
            extension = note(suffix)
            extension.setWordWrap(False)
            row.addWidget(extension)
            layout.addLayout(row)
            if index >= 2:
                option.setEnabled(pane.controller.data is not None)
        self.options.button(0).setChecked(True)
        self.description = note(choices[0][2])
        self.description.setMinimumHeight(2 * self.description.fontMetrics().lineSpacing() + 4)
        self.options.buttonToggled.connect(lambda button, checked: checked and self.description.setText(button.toolTip()))
        layout.addWidget(self.description)
        self.roi_only=QtWidgets.QCheckBox('体数据仅导出当前三维 ROI')
        self.roi_only.setEnabled(False)
        self.options.button(2).toggled.connect(self.roi_only.setEnabled)
        layout.addWidget(self.roi_only)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(buttons.Save).setText('保存')
        buttons.button(buttons.Save).setIcon(icon('save', role='on_accent'))
        buttons.button(buttons.Save).setProperty('role', 'primary')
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
