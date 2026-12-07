import json
from threading import Event

import pytest
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from test_creation_preview import prepare_surface
from test_multiple_flim_ui import app, host, wait
from weiview.agent import agent_connection
from weiview.time import temporal_creation


class ModelStub:
    def __init__(self, execute):
        self.execute = execute

    def run(self, prompt, tools, invoke, *, cancel, on_event, model, effort):
        return self.execute(invoke, cancel, on_event)

    def close(self):
        pass


def open_agent(host, monkeypatch, execute):
    host.open_agent()
    panel = host.agent_dock.widget()
    monkeypatch.setattr(panel, '_connection', lambda: ModelStub(execute))
    return panel


def test_agent_uses_the_edited_connection_and_leaves_its_draft_intact(host, app, monkeypatch):
    connections = []

    class CatalogConnection:
        def __init__(self, executable, root):
            self.executable = executable
            self.closed = False
            self.requested_model = None
            connections.append(self)

        def connect(self, **kwargs):
            model = dict(id=self.executable, name=self.executable, is_default=True,
                         efforts=['low', 'high'], default_effort='low')
            return dict(status='ready', authenticated=True, execution_available=True, models=[model])

        def run(self, prompt, tools, invoke, *, model, **kwargs):
            self.requested_model = model
            return dict(status='complete', answer='已收到。')

        def close(self):
            self.closed = True

    monkeypatch.setattr(agent_connection, 'CodexConnection', CatalogConnection)
    monkeypatch.setattr(agent_connection, 'discover_cli', lambda: None)
    host.open_agent()
    panel = host.agent_dock.widget()
    panel.input.setPlainText('连接后发送的草稿')
    panel.connect_button.click()
    wait(app, lambda: panel.task is None)
    assert '未找到本机 Codex' in panel.status.text()
    panel.cli.setText('first-codex.exe')
    panel.connect_button.click()
    wait(app, lambda: panel.task is None)
    assert panel.models.currentData()['id'] == 'first-codex.exe'
    assert panel.input.toPlainText() == '连接后发送的草稿'
    panel.efforts.setCurrentIndex(panel.efforts.findData('high'))
    panel.connect_button.click()
    wait(app, lambda: panel.task is None)
    assert panel.efforts.currentData() == 'high'
    panel.cli.setText('second-codex.exe')
    assert panel.models.count() == 0 and not panel.efforts.isEnabled()
    panel.send_button.click()
    wait(app, lambda: panel.task is None)
    assert [connection.executable for connection in connections] == [
        'first-codex.exe', 'first-codex.exe', 'second-codex.exe']
    assert all(connection.closed for connection in connections[:-1])
    assert connections[-1].requested_model is None and '回答完成' in panel.status.text()


def test_agent_preserves_a_draft_when_codex_cannot_start(host, app, monkeypatch):
    def failed_startup(invoke, cancel, emit):
        return dict(status='failed', answer='本机 Codex 无法创建临时运行目录（Windows 错误 5）。',
                    receipts=[], error=dict(code='codex_runtime_access_denied'))

    panel = open_agent(host, monkeypatch, failed_startup)
    panel.input.setPlainText('查看场景的尺寸')
    panel.send_button.click()
    wait(app, lambda: panel.task is None)
    assert panel.input.toPlainText() == '查看场景的尺寸'
    assert 'Windows 错误 5' in panel.transcript.toPlainText() and not panel.calls
    assert panel.send_button.isEnabled() and panel.activity.isHidden()


def test_agent_retries_the_draft_without_resending_the_failed_attempt(host, app, monkeypatch):
    requests = []

    class RetryConnection:
        def run(self, prompt, *args, **kwargs):
            requests.append(prompt)
            if len(requests) == 1:
                return dict(status='failed', answer='此前模型现已不可用。', thread_id='', receipts=[],
                            error=dict(code='codex_model_unavailable'))
            return dict(status='complete', answer='已回答。', thread_id='current', receipts=[])

    panel = open_agent(host, monkeypatch, lambda *_: None)
    monkeypatch.setattr(panel, '_connection', RetryConnection)
    panel._append_message('user', '上一条正常提问')
    panel._append_message('assistant', '上一条正常回答')
    panel.models.addItem('已下线', dict(id='old', efforts=['high']))
    panel.input.setPlainText('请查看当前场景信息。')
    panel.send_button.click();wait(app, lambda: panel.task is None)
    assert panel.input.toPlainText() == '请查看当前场景信息。'
    assert '此前模型现已不可用' in panel.transcript.toPlainText()
    assert panel.models.count() == 0 and not panel.efforts.isEnabled()

    panel.send_button.click();wait(app, lambda: panel.task is None)
    context = requests[-1].split('\n之前对话：', 1)[1].split('\n用户：', 1)[0]
    assert json.loads(context) == [dict(role='user', text='上一条正常提问'),
                                   dict(role='assistant', text='上一条正常回答')]
    assert requests[-1].endswith('\n用户：请查看当前场景信息。')
    assert not panel.input.toPlainText() and '回答完成' in panel.status.text()


def test_agent_clears_the_catalog_when_the_same_connection_fails(host, app, monkeypatch):
    class Connection:
        def connect(self, **kwargs):
            return dict(status='failed', error=dict(code='codex_runtime_access_denied', message='Windows 错误 5'))

    panel = open_agent(host, monkeypatch, lambda *_: None)
    monkeypatch.setattr(panel, '_connection', Connection)
    panel.models.addItem('先前读取的模型', dict(id='old', efforts=['high']))
    panel.input.setPlainText('未发送草稿')
    panel.connect_button.click();wait(app, lambda: panel.task is None)
    assert panel.models.count() == 0 and not panel.efforts.isEnabled()
    assert 'Windows 错误 5' in panel.status.text() and panel.input.toPlainText() == '未发送草稿'


def test_agent_waits_for_full_image_creation_before_reporting_success(host, app, monkeypatch):
    prepare_surface(host)
    host._roi_from_box(((0, 8), (0, 15), (0, 7)))
    host.crop_scope.setChecked(True)
    host.creation_full_image_final.setChecked(True)

    def execute(invoke, cancel, emit):
        receipts = [invoke('compute_preview', {}), invoke('apply_preview', {})]
        return dict(status='complete', answer='已应用对象。', receipts=receipts)

    panel = open_agent(host, monkeypatch, execute)
    panel.input.setPlainText('根据预览创建全图对象。')
    panel.send_button.click()
    wait(app, lambda: panel.task is None and not host.busy)
    assert [receipt['status'] for receipt in panel.calls] == ['success', 'success']
    assert panel.calls[0]['preview_count'] == 1
    assert len(panel.calls[1]['objects']) == len(host.objects) == 1
    assert host._pending_creation is None
    assert len(host.objects[0]['result']['rows']) == 2
    assert not panel.efforts.isEnabled()
    assert panel.activity.isHidden() and not panel.activity.timer.isActive()


def test_agent_stop_does_not_capture_other_errors_or_lose_the_next_draft(host, app, monkeypatch):
    waiting = Event()
    release = Event()

    def execute(invoke, cancel, emit):
        emit(dict(stage='waiting'))
        waiting.set()
        release.wait(10)
        emit(dict(stage='complete'))
        return dict(status='cancelled' if cancel() else 'complete', answer='停止。')

    panel = open_agent(host, monkeypatch, execute)
    panel.input.setPlainText('等候回答。')
    panel.send_button.click()
    try:
        wait(app, waiting.is_set)
        assert not panel.capture_error('主窗口另一个操作的错误。')
        panel.input.setPlainText('下一条草稿')
        panel.stop_button.click()
        assert not panel.stop_button.isEnabled() and '正在停止' in panel.status.text()
    finally:
        release.set()
        wait(app, lambda: panel.task is None)
    assert '已停止' in panel.status.text()
    assert panel.input.toPlainText() == '下一条草稿' and panel.send_button.isEnabled()


def test_agent_stop_discards_unpublished_results_of_its_owned_preview(host, app, monkeypatch):
    prepare_surface(host)
    computed = Event()
    release = Event()
    observed = []
    create_objects = temporal_creation.create_objects

    def hold_unpublished_result(*args, cancel, **kwargs):
        prepared = create_objects(*args, cancel=cancel, **kwargs)
        computed.set()
        release.wait(10)
        observed.append(cancel())
        return prepared

    def execute(invoke, cancel, emit):
        try:
            invoke('compute_preview', {})
        except ValueError:
            if not cancel():
                raise
        return dict(status='cancelled' if cancel() else 'complete', answer='预览任务结束。')

    monkeypatch.setattr(temporal_creation, 'create_objects', hold_unpublished_result)
    panel = open_agent(host, monkeypatch, execute)
    panel.input.setPlainText('计算对象预览。')
    panel.send_button.click()
    try:
        wait(app, computed.is_set)
        assert panel.gateway.owned_job is host.job and host.busy
        panel.stop_button.click()
    finally:
        release.set()
        wait(app, lambda: panel.task is None and not host.busy)
    assert observed == [True]
    assert host._pending_creation is None and not host.objects and not host.errors


@pytest.mark.parametrize('theme', ['mocha-dark', 'fluent-light'])
def test_agent_keeps_reading_position_when_new_messages_arrive(host, app, monkeypatch, theme):
    ready = Event()
    release = Event()

    def execute(invoke, cancel, emit):
        ready.set()
        release.wait(10)
        return dict(status='complete', answer='**异步回答**\n\n' + '\n\n'.join(f'第 {i} 段' for i in range(40)))

    host.set_appearance(theme)
    panel = open_agent(host, monkeypatch, execute)
    host.agent_dock.setFloating(True)
    host.agent_dock.show_panel()
    host.agent_dock.resize(340, 560)
    app.processEvents()
    for i in range(24):
        panel._append_message('user', f'问题 {i} <示例>')
        panel._append_message('assistant', f'**回答 {i}**')
    app.processEvents()
    bar = panel.transcript.verticalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(bar.maximum() // 4)
    position = bar.value()
    panel.input.setPlainText('后台处理这个问题。')
    panel.send_button.click()
    try:
        wait(app, ready.is_set)
        assert bar.value() == position
    finally:
        release.set()
        wait(app, lambda: panel.task is None)
    assert bar.value() == position
    assert '<示例>' in panel.transcript.toPlainText()
    assert '异步回答' in panel.transcript.toPlainText()
    assert panel.transcript.viewport().height() > panel.input.height()
    for widget in (panel.latest_button, panel.send_button, panel.details_toggle):
        assert widget.isVisible()
        assert panel.rect().contains(widget.mapTo(panel, widget.rect().bottomRight()))
    panel.input.setPlainText('保留草稿')
    host.agent_dock.close_button.click()
    host.open_agent()
    assert panel.input.toPlainText() == '保留草稿' and bar.value() == position
    panel.latest_button.click()
    assert bar.value() == bar.maximum() and panel.latest_button.isHidden()
    panel._append_message('user', '继续刚才的问题。')
    assert bar.value() == bar.maximum()
    panel.new_button.click()
    assert panel.latest_button.isHidden() and not panel.messages


def test_agent_navigation_searches_all_turns_and_jumps_after_resize(host, app, monkeypatch):
    panel = open_agent(host, monkeypatch, lambda *_: None)
    dock = host.agent_dock
    dock.setFloating(True)
    dock.show_panel()
    dock.resize(340, 560)
    app.processEvents()
    for index in range(80):
        panel._append_message('user', f'如何定位第 {index} 个对象？')
        panel._append_message('assistant', f'可用场景列表，关键字 Answer-{index:03d}。')
    app.processEvents()
    nav = panel.navigation
    bar = panel.transcript.verticalScrollBar()
    assert nav.rail.count() == nav.results.count() == 80
    assert nav.rail.verticalScrollBar().maximum() > 0
    layout = panel.transcript.document().documentLayout()
    bar.setValue(int(layout.blockBoundingRect(nav.blocks[12]).top()))
    wait(app, lambda: nav._reading == 12)
    app.processEvents()
    assert nav.rail.visualItemRect(nav.rail.item(12)).intersects(nav.rail.viewport().rect())

    def jump_with_keys(index):
        nav.rail.setCurrentRow(index)
        old_position = bar.value()
        assert f'Answer-{index:03d}' in nav.rail.currentItem().toolTip()
        assert bar.value() == old_position
        QtTest.QTest.keyClick(nav.rail, QtCore.Qt.Key_Return)
        app.processEvents()
        block = nav.blocks[index]
        y = panel.transcript.document().documentLayout().blockBoundingRect(block).top()
        assert abs(bar.value() - min(int(y), bar.maximum())) <= 1

    jump_with_keys(0)
    rail_scroll = nav.rail.verticalScrollBar()
    before = bar.value()
    position = nav.rail.viewport().rect().center()
    wheel = QtGui.QWheelEvent(QtCore.QPointF(position), QtCore.QPointF(nav.rail.mapToGlobal(position)),
                             QtCore.QPoint(), QtCore.QPoint(0, -120), QtCore.Qt.NoButton,
                             QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False)
    app.sendEvent(nav.rail.viewport(), wheel)
    assert rail_scroll.value() > 0 and bar.value() == before
    dock.resize(390, 600)
    app.processEvents()
    jump_with_keys(40)
    jump_with_keys(79)

    nav.find_button.click()
    nav.query.setText('answer-079')
    assert [index for index in range(nav.results.count()) if not nav.results.item(index).isHidden()] == [79]
    nav.query.setText('第 2 个')
    assert not nav.results.item(2).isHidden() and nav.results.item(79).isHidden()
    QtTest.QTest.keyClick(nav.query, QtCore.Qt.Key_Return)
    assert not nav.find_button.isChecked() and bar.value() < bar.maximum()
    panel.new_button.click()
    assert nav.rail.count() == 0 and not nav.query.text() and nav.find_button.isHidden()


@pytest.mark.parametrize('animations', [True, False])
def test_agent_activity_follows_task_visibility_and_stop(host, app, monkeypatch, animations):
    release = Event()
    monkeypatch.setattr(QtWidgets.QApplication, 'isEffectEnabled', lambda effect: animations)

    def execute(invoke, cancel, emit):
        release.wait(10)
        return dict(status='cancelled' if cancel() else 'failed', answer='任务终止。')

    panel = open_agent(host, monkeypatch, execute)
    dock = host.agent_dock
    dock.setFloating(True)
    dock.show_panel()
    panel.input.setPlainText('测试运行状态')
    panel.send_button.click()
    try:
        assert panel.activity.isVisible() and panel.activity.timer.isActive() == animations
        assert panel.latest_button.toolButtonStyle() == QtCore.Qt.ToolButtonTextBesideIcon
        dock.close_button.click()
        assert not panel.activity.timer.isActive()
        host.open_agent()
        app.processEvents()
        assert panel.activity.timer.isActive() == animations
        if animations:
            panel.stop_button.click()
            assert not panel.activity.timer.isActive() and panel.activity.isHidden()
    finally:
        release.set()
        wait(app, lambda: panel.task is None)
    assert panel.activity.isHidden() and panel.latest_button.icon().isNull()
    assert ('已停止' if animations else '请求未完成') in panel.status.text()
