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
