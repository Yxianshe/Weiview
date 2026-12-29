"""Exercise live workbench links with Qt events, using isolated settings."""

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets, QtTest

from test_multiple_flim_ui import app, host, wait
from weiview.data_io.data import VolumeDataset


def dataset():
    return VolumeDataset(np.arange(2*2*5*18*20, dtype='uint16').reshape(2,2,5,18,20),
                         spacing=(.4, .5, 1.2), unit='µm', channel_names=['A', 'B'])


def test_control_icons_follow_the_theme_without_recoloring_the_application(host, app):
    from weiview.app import theme
    from weiview.app.widgets import icon

    original = theme.current_theme()
    mark = host.windowIcon().pixmap(32, 32).toImage()
    custom = icon('flim', '#d04d47').pixmap(24, 24).toImage()
    host.set_dataset(dataset())
    host.show()
    buttons = [host.stats_button, host.vantage_action, host.scene_flim_button, host.gallery_action,
               host.slice_roi_button, host.clear_roi_action, host.view_actions['slice'],
               host.view_actions['section'], *host.plane_tools.values(), host.agent_button]
    try:
        for scheme in theme.THEME_OPTIONS:
            theme.apply_theme(app, scheme)
            app.processEvents()
            assert host.windowIcon().pixmap(32, 32).toImage() == mark == host.brand_header.icon().pixmap(32, 32).toImage()
            assert icon('flim', '#d04d47').pixmap(24, 24).toImage() == custom
            assert host.scene_flim_button.icon().cacheKey() == host.flim_action.icon().cacheKey() == icon('flim').cacheKey()
            assert host.stats_button.icon().cacheKey() == host.stats_action.icon().cacheKey() == icon('statistics').cacheKey()
            assert host.tree.topLevelItem(0).icon(0).cacheKey() == icon('volume').cacheKey()
            assert host.kind_combo.itemIcon(0).cacheKey() == icon('spots').cacheKey()
            images = []
            for control in buttons:
                glyph = control.icon()
                assert {16, 20, 24, 30, 32, 40, 44} <= {s.width() for s in glyph.availableSizes()}
                image = glyph.pixmap(20, 20).toImage()
                assert not image.isNull() and image not in images
                assert image != glyph.pixmap(20, 20, QtGui.QIcon.Disabled).toImage()
                images.append(image)
    finally:
        theme.apply_theme(app, original)


def test_dialog_actions_and_flim_tabs_follow_the_theme(host, app):
    from weiview.app import theme
    from weiview.app.widgets import icon
    from weiview.animation.animation import AnimationDialog
    from weiview.preprocessing.image_process_dialog import ImageProcessDialog
    from weiview.data_io.multiple_data import source_entry
    from test_multiple_flim_ui import volumes

    original = theme.current_theme()
    sources = volumes()
    host.set_dataset(sources[0])
    host._volume_sources = [source_entry(source) for source in sources]
    host.open_lifetime()
    pane = host.scalar_workspace
    controller = pane.controller
    tabs = controller.settings_tabs
    menu = pane.more_button.menu()
    processing = ImageProcessDialog(sources[0], 0, 0, parent=host)
    animation = AnimationDialog(host)
    # A retained copy must repaint too, without mutating live menu commands.
    menu.aboutToShow.emit()
    saved = QtGui.QIcon(pane.projection_action.icon())
    changed = QtTest.QSignalSpy(pane.projection_action.changed)
    images = []
    try:
        animation.show()
        host.view.orient('XY')
        animation.record()
        host.view.orient('YZ')
        animation.record()
        assert all(face in animation.table.item(i, 2).text() for i, face in enumerate(('XY', 'YZ')))
        for scheme in theme.THEME_OPTIONS:
            theme.apply_theme(app, scheme)
            app.processEvents()
            assert processing.compute_button.icon().cacheKey() == icon('eye', role='on_accent').cacheKey()
            assert animation.export_button.icon().cacheKey() == icon('video', role='on_accent').cacheKey()
            assert pane.sources_panel.merge.icon().cacheKey() == icon('flim', role='on_accent').cacheKey()
            assert pane.sources_panel.swap_button.accessibleName() == '互换强度和寿命来源'
            page = tabs.widget(0)
            page.resize(300, 224)
            page.grab()
            app.processEvents()
            assert page.horizontalScrollBar().maximum() == 0
            assert [tabs.tabIcon(i).cacheKey() for i in range(tabs.count())] == [
                icon(name).cacheKey() for name in ('flim', 'palette', 'chart-no-axes-column', 'layers')]
            menu.aboutToShow.emit()
            actions = {item.text(): item for item in menu.actions() if not item.isSeparator()}
            assert all(not action.icon().isNull() for action in actions.values())
            assert not actions[controller.numeric_button.text()].isEnabled()
            assert actions[controller.load_button.text()].isEnabled()
            assert actions[controller.load_button.text()].icon().cacheKey() == icon('folder-open').cacheKey()
            image = saved.pixmap(24, 24).toImage()
            assert image == icon('view-xy').pixmap(24, 24).toImage()
            assert image.pixelColor(0, 0).alpha() == 0
            assert abs(image.width() / image.devicePixelRatio() - 24) <= 1
            images.append(image)
        assert images[0] != images[1]
        assert len(changed) == 0
        pane.sources_panel.swap_button.click()
        assert pane.sources_panel.intensity.currentIndex() == 1
    finally:
        animation.reject()
        processing.reject()
        theme.apply_theme(app, original)


def test_toolbar_restores_paired_view_labels_as_space_allows(host, app):
    host.set_dataset(dataset())
    host.show()
    bar = host.findChild(QtWidgets.QToolBar, 'CommandBar')
    wait(app, lambda: bar._widths)
    views = [b for b in bar._commands if b.defaultAction() in
             (host.view_actions['slice'], host.view_actions['section'])]
    assert len(views) == 2
    for mode, style in [('compact', QtCore.Qt.ToolButtonIconOnly),
                        ('views', QtCore.Qt.ToolButtonTextBesideIcon),
                        ('navigation', QtCore.Qt.ToolButtonIconOnly)]:
        host.resize(bar._widths[mode] + 8, 700)
        QtTest.QTest.qWait(100)
        assert all(b.toolButtonStyle() == style for b in views)
        assert all(b.isVisible() and b.toolTip() and b.accessibleName() for b in bar._commands)


def test_empty_statistics_offer_creation_without_exporting_empty_results(host, app):
    host.set_dataset(dataset())
    host.show()
    host.show_slice_plane('XZ')
    host.show_statistics()
    panel = host.stats_overview
    wait(app, lambda: panel.create.isVisible() and panel.revision is not None)
    assert not panel.x.isVisible() and not panel.y.isVisible()
    assert not any(b.isEnabled() for b in (host.stats_export_all, host.stats_plot, host.stats_vantage,
                                           host.stats_export_filtered, host.stats_export_selection))
    panel.create.click()
    assert host.pages.currentWidget() is host.sections and host.sections.slice_plane == 'XZ'
    assert host.editor_tabs.currentIndex() == 1 and not host.objects
    host.set_statistics([dict(x=1., y=2., z=0., name='alpha')])
    wait(app, lambda: panel.x.isVisible() and panel.plot is not None)
    assert host.stats_plot.isEnabled() and host.stats_export_all.isEnabled()
    host.stats_filter.setText('missing')
    wait(app, panel.message.isVisible)
    assert not host.stats_export_filtered.isEnabled() and not host.stats_plot.isEnabled()
    assert host.stats_export_all.isEnabled() and not panel.create.isVisible()
    host.stats_filter.clear()
    wait(app, panel.plot.isVisible)
    assert host.stats_export_filtered.isEnabled()


def test_pan_does_not_pick_or_change_sections(host, app):
    host.set_dataset(dataset())
    host.resize(1100, 760)
    host.show()
    host.show_slice_plane('XY')
    canvas = host.sections.canvases['XY']
    wait(app, canvas.isVisible)
    canvas.fit()
    view = canvas.viewport()
    point = canvas.mapFromScene(QtCore.QPointF(6.5*.4, 7.5*.5))
    original = list(host.sections.indices)
    clicked = QtTest.QSignalSpy(canvas.clicked)
    QtTest.QTest.mousePress(view, QtCore.Qt.LeftButton, pos=point)
    for pos in (point + QtCore.QPoint(36, 20), point):
        app.sendEvent(view, QtGui.QMouseEvent(QtCore.QEvent.MouseMove, pos, QtCore.Qt.NoButton,
                                              QtCore.Qt.LeftButton, QtCore.Qt.NoModifier))
    QtTest.QTest.mouseRelease(view, QtCore.Qt.LeftButton, pos=point)
    assert len(clicked) == 0 and host.sections.indices == original
    canvas.reset_view()
    QtTest.QTest.mouseClick(view, QtCore.Qt.LeftButton, pos=point)
    assert len(clicked) == 1 and host.sections.indices == [6, 7, original[2]]


def test_compact_scene_shows_image_channels_before_lights(host, app):
    sample = dataset()
    sample.name = 'FluoResFM_DCV · 双通道细胞时间序列 · 第一次采集'
    host.set_dataset(sample)
    host.resize(870, 580)
    host.show()
    host.set_view('section')
    QtTest.QTest.qWait(160)
    panel = host.left_split.widget(0)
    assert panel.title.isHidden()
    for item in host.channel_tree_items:
        assert host.tree.viewport().rect().contains(host.tree.visualItemRect(item).center())
    assert '20×18×5' in host.dataset_label.text().replace(' ', '')
    assert sample.name in host.dataset_label.toolTip()
    host.resize(1420, 910)
    wait(app, panel.title.isVisible)
    assert host._scene_item_for_key(('scene', 'light')) is not None


def test_statistics_cross_frame_flim_respects_masks_without_moving_time(host, app, tmp_path, monkeypatch):
    import tifffile
    from weiview.scalar.scalar_time_import import install_time_pair, load_time_folders, time_pair_at_frame
    from weiview.scalar.scalar_mask import ScalarExclusion
    from weiview.scalar.scalar_slices import scalar_slice

    folders = [tmp_path / role for role in ('Intensity', 'Lifetime')]
    z, y, x = np.indices((5, 18, 20))
    for folder, arr in zip(folders, (x + y + z + 20, 2 + (x+y)/20)):
        folder.mkdir()
        for t in (0, 1):
            tifffile.imwrite(folder / f'T{t:04}.tif', (arr + t).astype('float32'), photometric='minisblack')
    ds, pair = load_time_folders(*folders)
    install_time_pair(host, ds, pair)
    pane = host.scalar_workspace
    wait(app, lambda: pane.matches() and not pane.controller.running)
    # During a timeline handoff, only the explicit statistics request is valid.
    host.current_frame = 1
    try:
        assert pane.slice_key() is None and pane.slice_key(1) is not None
    finally:
        host.current_frame = 0
    mask = ((1, 1, 3, ((1,1),(8,1),(8,8),(1,8))),)
    assert pane.apply_mask_regions(mask)
    wait(app, lambda: not pane.controller.running)
    result = pane.controller.result
    config = result['config']
    expected = scalar_slice(time_pair_at_frame(ds, pair, 1), config, 'XY', 1,
                            exclusion=ScalarExclusion(ds.shape[-3:], mask, 1))
    assert expected[4,4,3] == 0 and expected[12,12,3] > 0
    rows = [dict(id=1,x=4,y=4,z=.5,frame=1),dict(id=2,x=12,y=12,z=1,frame=1)]
    panel = host.stats_overview
    images = []
    original = panel.image.set_image
    def capture(image, *args, **kwargs):
        images.append(image)
        return original(image, *args, **kwargs)
    monkeypatch.setattr(panel.image, 'set_image', capture)
    host.resize(1100, 760)
    host.show()
    host.set_statistics(rows)
    wait(app, lambda: panel.plot and panel.plot.displayed_count == 2)
    panel.pick(0)
    assert panel.layers.value() == 1 and 'FLIM' in panel.caption.text()
    np.testing.assert_array_equal(images[-1], expected)
    count = len(images)
    panel.pick(1)
    assert len(images) == count and panel.point[:2] == [12, 12]
    assert host.current_frame == pane.frame == 0 and pane.controller.result is result
    host.focus_statistic(host.stats_proxy.index(0, 0))
    assert host.current_frame == 1 and host.sections.indices[2] == 1
    assert '已遮罩' in host.voxel_label.full_text
    assert f"强度  {ds.data[1,0,1,4,4]}" in host.voxel_label.toolTip()
    host.sections.set_position((11, 10, 1))
    assert '已遮罩' not in host.voxel_label.full_text
    assert f"寿命  {pair['time_series']['values'][1,1,10,11]}" in host.voxel_label.toolTip()
    pane.enabled.setChecked(False)
    assert '寿命' not in host.voxel_label.full_text
    assert not host.errors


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


def test_statistics_keeps_selected_row_visible_when_window_shrinks(host, app):
    host.set_dataset(dataset())
    host.resize(1410, 845)
    host.show()
    host.set_statistics([dict(id=i, x=i%7, y=i%5, z=0, frame=0) for i in range(85)])
    panel = host.stats_overview
    wait(app, lambda: panel.plot and panel.plot.displayed_count == 85)
    panel.pick(23)
    table = host.table
    host.resize(870, 580)
    QtTest.QTest.qWait(100)
    assert table.currentIndex().row() == 23
    assert table.viewport().rect().contains(table.visualRect(table.currentIndex()))


def test_statistics_marks_rows_outside_scatter_sample_and_ignores_missing_values(host, app, monkeypatch):
    from weiview.measurements.vantage_plot import VantagePlot
    monkeypatch.setattr(VantagePlot, 'SCATTER_CAP', 2)
    host.set_dataset(dataset())
    host.show()
    rows = [dict(id=i, x=i, y=2*i, z=0) for i in range(4)]
    rows.append(dict(id=4, x=3, y=np.nan, z=0))
    host.set_statistics(rows)
    panel = host.stats_overview
    wait(app, lambda: panel.plot and panel.plot.displayed_count == 2)
    assert panel.plot.valid_count == 4
    assert panel.plot.displayed_indices.tolist() == [0, 3]
    host.table.selectRow(1)
    np.testing.assert_array_equal(panel.marker.get_data(), [[1], [2]])
    host.table.selectRow(4)
    assert not len(panel.marker.get_data()[0])
    assert all('_v_unit' not in row for row in rows)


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
    assert 'XYZ  11, 10, 4' in host.voxel_label.full_text
    assert 'C1  1270' in host.voxel_label.toolTip()
    assert 'C2  3070' in host.voxel_label.toolTip()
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
