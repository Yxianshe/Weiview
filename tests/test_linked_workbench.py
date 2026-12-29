"""Exercise live workbench links with Qt events, using isolated settings."""

import numpy as np
from PyQt5 import QtCore, QtWidgets, QtTest

from test_multiple_flim_ui import app, host, wait
from weiview.data_io.data import VolumeDataset


def dataset():
    return VolumeDataset(np.arange(2*2*5*18*20, dtype='uint16').reshape(2,2,5,18,20),
                         spacing=(.4, .5, 1.2), unit='µm', channel_names=['A', 'B'])


def test_statistics_links_survive_sort_filter_and_axis_changes(host, app):
    original = dataset()
    host.set_dataset(original)
    host.resize(1280, 800)
    host.show()
    rows = [dict(id=13, x=1.2, y=2., z=2.4, frame=1, name='alpha'),
            dict(id=29, x=5.2, y=3., z=1.2, frame=0, name='beta'),
            dict(id=34, x=3.2, y=3., z=0., frame=0, name='gamma')]
    host.set_statistics(rows)
    panel = host.stats_overview
    wait(app, lambda: panel.plot and panel.plot.displayed_count == 3)
    assert panel.image.isVisible() and host.table.isVisible()
    host.table.sortByColumn(0, QtCore.Qt.DescendingOrder)
    wait(app, lambda: panel.revision == host._statistics_view_revision)
    panel.pick(0)
    assert host.stats_proxy.source_row(host.table.currentIndex()) == 2
    assert panel.layers.value() == 0
    host.stats_filter.setText('alpha')
    wait(app, lambda: panel.plot.displayed_count == 1)
    panel.pick(0)
    np.testing.assert_allclose(panel.point, (3,4,2))
    assert panel.layers.value() == 2 and panel.frame == 1
    assert host.stats_proxy.source_row(host.table.currentIndex()) == 0
    assert host.current_frame == 0
    panel.y.setCurrentIndex(0)
    wait(app, lambda: panel.plot._mode == 'histogram')
    host.stats_filter.setText('missing')
    wait(app, panel.message.isVisible)
    assert panel.plot.isHidden() and not host.stats_export_selection.isEnabled()
    assert host.dataset is original


def test_orthogonal_navigation_and_channel_controls(host, app):
    host.set_dataset(dataset())
    host.resize(1440, 840)
    host.show()
    host.set_view('section')
    host.show_display_controls()
    section = host.sections
    wait(app, lambda: section.coordinates.isVisible() and host.hist.isVisible())
    section.axis_fields['Z'].setValue(4)
    assert section.indices[2] == 3 and section.layer_numbers['XY'].text() == '4 / 5'
    canvas = section.canvases['XY']
    bar = canvas.live_scale_bar()
    assert bar['unit'] == 'µm'
    assert abs(bar['length_px'] - bar['value'] * canvas.transform().m11()) <= .5
    assert not section.grab_for_export().isNull()
    assert canvas.live_scale_bar() == bar
    assert len(host.hist._curves) == 1
    host.hist.compare.click()
    assert not host.hist._curves
    host.histogram_range_changed(10, 70, 1.25)
    gamma = next(x for x in host.display_tabs.findChildren(QtWidgets.QSlider)
                 if x.accessibleName() == 'Gamma')
    assert gamma.value() == 125
    gamma.setValue(175)
    assert host.gamma.value() == 1.75
    host.tree.setCurrentItem(host._scene_item_for_key(('scene', 'frame')))
    assert host.display_tabs.currentIndex() == 1
    host.tree.setCurrentItem(host.channel_tree_items[1])
    assert host.display_tabs.currentIndex() == 0
    host.show_slice_plane('YZ')
    assert section.coordinates.isHidden()
    assert host.plane_tools['YZ'].isChecked() and not host.plane_tools['XY'].isChecked()


def test_coloc_preview_and_density_share_the_visible_workspace(host, app):
    from weiview.colocalization.coloc_dialog import ColocDialog
    host.set_dataset(dataset())
    dialog = ColocDialog(host)
    dialog.show()
    try:
        dialog.resize(1230, 775)
        QtTest.QTest.qWait(100)
        assert dialog.canvas.isVisible() and dialog.scatter.isVisible() and dialog.controls.isVisible()
        links = [b for b in dialog.findChildren(QtWidgets.QToolButton) if b.property('sectionLink')]
        assert [b.text() for b in links] == ['通道与时间', '选区与掩膜', '阈值与检验']
        links[-1].click()
        assert dialog.scroll.verticalScrollBar().value() > 0
        links[0].click()
        assert dialog.scroll.verticalScrollBar().value() < 10
    finally:
        dialog.close()
