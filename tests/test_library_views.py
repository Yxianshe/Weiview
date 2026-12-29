# -*- coding: utf-8 -*-
"""核对图像库切换视图时的选区、预览信息和历史入口。

Verify library selection, preview metadata and recent items across views.
"""

import numpy as np
from PyQt5 import QtCore, QtTest, QtWidgets
import pytest
import tifffile

from weiview.app.debug_windows import enable_background_debug
from weiview.library.arena_browser import ArenaBrowser
from weiview.library.arena_views import DIMENSIONS


@pytest.fixture(scope='module')
def app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    enable_background_debug(app)
    return app


@pytest.fixture
def browser(app, tmp_path):
    browser = ArenaBrowser()
    browser.set_history_store(QtCore.QSettings(str(tmp_path / 'history.ini'), QtCore.QSettings.IniFormat))
    browser.resize(850, 540)
    browser.show()
    yield browser
    browser.close()


def wait_until(predicate):
    for _ in range(300):
        if predicate():
            return
        QtTest.QTest.qWait(15)
    assert predicate()


def test_library_uses_one_real_central_plane_and_keeps_sparse_signals(tmp_path, monkeypatch):
    from weiview.library.arena_browser import thumbnail
    from weiview.library.arena_index import thumbnail as first_plane
    data = np.zeros((6, 2, 48, 61), dtype=np.uint16)
    data[3, 0, 8, 16] = 500
    data[3, 1, 30, 30] = 900
    tiff = tmp_path/'sample.ome.tif'
    tifffile.imwrite(tiff, data, metadata={'axes':'ZCYX'}, photometric='minisblack')
    np.save(tmp_path/'stack.npy', data[:,0])
    np.savez_compressed(tmp_path/'stack.npz', data=data[:,0])
    monkeypatch.setattr(tifffile.TiffPageSeries, 'asarray',
                        lambda *args, **kwargs: pytest.fail('must not decode the stack'))
    for path in (tiff, tmp_path/'stack.npy'):
        assert not first_plane(path)['rgb'].any()
        result = thumbnail(path)
        assert 'Z=4' in result['preview'] and '中间层' in result['preview']
        if path == tiff:
            assert 'C=1' in result['preview'] and '第 7 页' in result['preview']
        assert result['rgb'][8,16,0] == 255 and np.count_nonzero(result['rgb']) == 3
    assert not thumbnail(tmp_path/'stack.npz')['rgb'].any()
    with pytest.raises(ValueError, match='max_plane_bytes'):
        thumbnail(tiff, max_plane_bytes=200)


def test_sort_tiles_and_select_visible_in_source_order(browser, tmp_path):
    for n, name in enumerate(('a.npy', 'b.npy', 'c.npy'), 1):
        np.save(tmp_path / name, np.ones((n, 8, 9), dtype=np.uint16))
    browser.add_folder(tmp_path)
    wait_until(lambda: browser.file_list.count() == 3)
    view = browser.file_list
    paths = browser.all_paths()
    view.setCurrentRow(0)
    browser.sort_combo.setCurrentIndex(browser.sort_combo.findData('size'))
    assert view.item(0).text() == 'c.npy'
    assert browser.selected_paths() == paths[:1]
    width = view.gridSize().width()
    browser.tile_scale.setValue(4)
    assert view.gridSize().width() > width
    view.doItemsLayout()
    check = view.visualItemRect(view.item(0)).topLeft() + QtCore.QPoint(20, 19)
    QtTest.QTest.mouseClick(view.viewport(), QtCore.Qt.LeftButton, pos=check)
    assert browser.selected_paths() == paths[::2]
    browser.search_edit.setText('b.npy')
    browser.select_all.click()
    assert browser.selected_paths() == [paths[1]]
    browser.search_edit.clear()
    browser.select_all.click()
    assert browser.selected_paths() == paths
    browser.select_all.click()
    assert not browser.selected_paths()


def test_landing_two_rows_resize_and_gallery(browser, tmp_path):
    from weiview.app.welcome_page import WelcomePage

    action = QtWidgets.QAction(browser)
    triggered = []
    action.triggered.connect(lambda: triggered.append(True))
    page = WelcomePage(on_open=action.trigger, on_folder=action.trigger, on_project=action.trigger,
                       on_sample=action.trigger, on_help=action.trigger, gallery=action,
                       shortcuts=action, library=action)
    try:
        page.bind_recents(browser)
        page.resize(1300, 820)
        page.show()
        assert page.recent_panel.isHidden()
        for n in range(10):
            path = tmp_path / f'{n}.npy'
            np.save(path, np.ones((3, 8, 9), dtype=np.uint16))
            browser.remember_opened(path, {'shape': [1, 1, 3, 8, 9]}, rgb=np.zeros((8, 9, 3), np.uint8))
        browser.search_edit.setText('missing')
        view = page.recents
        wait_until(lambda: view.isVisible() and view.viewport().width() == 1080)
        assert view.model().index(0, 0).data(DIMENSIONS) == '9 × 8 × 3'
        assert view.isRowHidden(8) and not view.isRowHidden(7)
        assert view.viewport().rect().contains(view.visualRect(view.model().index(7, 0)))
        assert view.visualRect(view.model().index(3, 0)).top() == 0
        assert page.open_button.height() >= 80
        QtTest.QTest.mouseClick(page.gallery_button, QtCore.Qt.LeftButton)
        assert triggered == [True]
        page.resize(540, 680)
        wait_until(lambda: view.isRowHidden(4))
        assert page.open_button.geometry().bottom() < page.project_button.geometry().top()
    finally:
        page.close()


def test_switch_library_view_keeps_selection_filter_and_open_order(browser, tmp_path):
    data = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    for name in ('a.npy', 'b.npy', 'c.npy'):
        np.save(tmp_path / name, data)
    browser.add_folder(tmp_path)
    wait_until(lambda: browser.file_list.count() == 3)
    view = browser.file_list
    view.setCurrentRow(0)
    view.item(2).setSelected(True)
    selected = browser.selected_paths()
    assert selected == [str(tmp_path / 'a.npy'), str(tmp_path / 'c.npy')]
    assert not browser.plot_button.isEnabled()
    QtTest.QTest.mouseClick(browser.detail_button, QtCore.Qt.LeftButton)
    assert view.viewMode() == view.ListMode
    assert browser.selected_paths() == selected
    assert view.visualItemRect(view.item(0)).width() == view.viewport().width()
    wait_until(lambda: all(view.item(i).data(DIMENSIONS) for i in range(3)))
    assert view.item(0).data(DIMENSIONS) == '5 × 4 × 3'
    assert '修改于' in view.item(0).toolTip()
    opened = []
    browser.openBatchRequested.connect(opened.append)
    QtTest.QTest.keyClick(view, QtCore.Qt.Key_Return)
    assert opened == [selected]
    browser.search_edit.setText('c.npy')
    QtTest.QTest.mouseClick(browser.grid_button, QtCore.Qt.LeftButton)
    assert view.viewMode() == view.IconMode
    assert browser.selected_paths() == [selected[1]]
    assert view.isRowHidden(0)
    assert view.item(2).data(DIMENSIONS) == '5 × 4 × 3'


def test_history_collapse_and_restore(browser, tmp_path):
    path = tmp_path / '细胞.ome.tif'
    data = np.arange(240, dtype=np.uint16).reshape(3, 2, 5, 8)
    tifffile.imwrite(path, data, photometric='minisblack', metadata={'axes': 'ZCYX'})
    browser.detail_button.click()
    browser.add_folder(tmp_path)
    wait_until(lambda: browser.file_list.count() and browser.file_list.item(0).data(DIMENSIONS))
    item = browser.file_list.item(0)
    assert item.data(DIMENSIONS) == '8 × 5 × 3 · 2C'
    browser.remember_opened(path, {'shape': [1, 2, 3, 5, 8]}, rgb=np.ones((5, 8, 3), dtype=np.uint8))
    assert item.data(DIMENSIONS) == '编辑 · 8 × 5 × 3 · 2C'
    browser.recent_list.setCurrentRow(0)
    assert browser.open_button.isEnabled()
    browser.recent_label.click()
    assert browser.recent_list.isHidden() and not browser.open_button.isEnabled()
    saved = browser.get_config()
    browser.grid_button.click()
    browser.recent_label.click()
    browser.set_config(saved)
    wait_until(lambda: browser._scan_job is None)
    assert browser.recent_list.isHidden()
    assert browser.file_list.viewMode() == browser.file_list.ListMode
    browser.recent_label.click()
    browser.recent_list.setCurrentRow(0, QtCore.QItemSelectionModel.ClearAndSelect)
    opened = []
    browser.recentOpenRequested.connect(lambda source, metadata: opened.append(source))
    browser.open_button.click()
    assert opened == [str(path)]


def test_new_plot_keeps_unsaved_workspace_and_uses_selected_project(app, tmp_path, monkeypatch):
    from weiview.app.window import MainWindow
    from weiview.data_io.data import VolumeDataset
    from weiview.spots.spot_edit import edit_spot

    errors = []
    monkeypatch.setattr(MainWindow, 'error', lambda window, text: errors.append(text))
    host = MainWindow()
    host.resource_monitor.stop()
    window = None
    try:
        data = VolumeDataset(np.arange(1440, dtype=np.float32).reshape(5, 16, 18), name='对照组')
        host.set_dataset(data)
        empty = dict(rows=[], points=np.empty((0, 3)), radii=np.empty(0))
        first = edit_spot(empty, data.volume(), data.spacing, None, point=(3, 4, 2), radius=1.)
        host.accept_result('spots', first, 0, 0, {}, name='已分析对象')
        project = tmp_path / '已分析.weiview'
        host.save_to(project)
        host.objects[0]['name'] = '未保存修改'
        browser = host.arena_browser
        browser.add_folder(tmp_path)
        wait_until(lambda: browser._scan_job is None)
        browser.file_list.setCurrentItem(browser._items[str(project)])
        assert browser.plot_button.isEnabled()
        browser.plot_button.click()
        window = app._weiview_data_windows[-1]
        window.resource_monitor.stop()
        wait_until(lambda: not window.busy)
        assert not errors and window.project_path == project
        assert host.dataset is data and host.objects[0]['name'] == '未保存修改'
        assert window.vantage_dialog.host_sources[0]['name'] == '已分析对象'
        assert window.vantage_dialog.plot.displayed_count == 1
        window.vantage_dialog.close()
        window.objects[0]['name'] = '工程内修改'
        recent = window.arena_browser.recent_list
        recent.setCurrentRow(0)
        assert window.arena_browser.plot_button.isEnabled()
        window.arena_browser.plot_button.click()
        wait_until(lambda: not window.busy)
        assert window.vantage_dialog.host_sources[0]['name'] == '工程内修改'
        assert window.vantage_dialog.plot.displayed_count == 1
        assert not errors
    finally:
        if window is not None:
            window.close()
        host.close()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
