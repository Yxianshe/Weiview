"""FLIM panel navigation and save/pairing controls, without foreground windows."""
from PyQt5 import QtWidgets

from test_flim_save_animation import merge_pair
from test_multiple_flim_ui import app, host
from weiview.scalar.scalar_save import FlimSaveDialog
from weiview.scalar.scalar_time_import import choose_time_folders


def test_flim_narrow_tabs_and_gradient_keep_settings(host, app, tmp_path):
    pane, _, _ = merge_pair(host, app, tmp_path)
    controller = pane.controller
    original = controller.parameters()
    tabs = controller.settings_tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == ['配对', '色阶', '强度', '深度']
    assert tabs.widget(1).isAncestorOf(controller.scalar_range)
    assert tabs.widget(2).isAncestorOf(controller.opacity_slider)
    assert tabs.widget(3).isAncestorOf(controller.z_last)
    for index in range(tabs.count()):
        tabs.setCurrentIndex(index)
        page = tabs.widget(index)
        page.resize(300, 320)
        page.grab()
        app.processEvents()
        assert page.horizontalScrollBar().maximum() == 0
    tabs.setCurrentIndex(1)
    assert controller.palette.ramp_rect().width() > 45
    assert controller.parameters() == original
    assert controller.opacity.text() in ('1', '1.0')


def test_swap_only_changes_draft_and_keeps_applied_pair(host, app, tmp_path):
    pane, _, _ = merge_pair(host, app, tmp_path)
    panel = pane.sources_panel
    before = panel.intensity.currentData(), panel.value.currentData()
    result = pane.controller.result
    panel.swap_button.click()
    assert (panel.intensity.currentData(), panel.value.currentData()) == before[::-1]
    assert pane.controller.result is result
    assert panel.merge.isEnabled()
    panel.swap_button.click()
    assert (panel.intensity.currentData(), panel.value.currentData()) == before


def test_save_context_and_roi_are_specific_to_export(host, app, tmp_path):
    pane, _, _ = merge_pair(host, app, tmp_path)
    dialog = FlimSaveDialog(pane)
    assert dialog.selection() == 'project'
    assert not dialog.roi_only.isEnabled() and '场景' in dialog.description.text()
    dialog.options.button(2).click()
    assert dialog.roi_only.isEnabled() and '原始' in dialog.description.text()
    dialog.options.button(3).click()
    assert not dialog.roi_only.isEnabled() and '路径' in dialog.description.text()
    dialog.reject()


def test_time_preview_can_focus_on_skipped_frames(app, tmp_path, monkeypatch):
    folders = tmp_path / '强度', tmp_path / '寿命'
    for i, folder in enumerate(folders):
        folder.mkdir()
        (folder / 'T0000.tiff').touch()
        (folder / f'T000{i+1}.tif').touch()

    def interact(dialog):
        fields = dialog.findChildren(QtWidgets.QLineEdit)
        for field, folder in zip(fields, folders):
            field.setText(str(folder))
        buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
        confirm = buttons.button(buttons.Open)
        confirm.click()
        skipped = dialog.findChild(QtWidgets.QCheckBox)
        skipped.click()
        rows = dialog.findChild(QtWidgets.QListWidget)
        assert [rows.item(i).isHidden() for i in range(3)] == [True, False, False]
        fields[1].clear()
        assert not confirm.isEnabled() and not skipped.isChecked() and rows.count() == 0
        fields[1].setText(str(folders[1]))
        confirm.click()
        confirm.click()
        return dialog.result()

    monkeypatch.setattr(QtWidgets.QDialog, 'exec_', interact)
    a, b, metadata = choose_time_folders(None)
    assert len(a) == len(b) == 1 and metadata['names'] == ['T0000']
