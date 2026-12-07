"""A global, optional Agent dock with a queued Qt tool gateway."""
import json
import threading
import time
from pathlib import Path
from uuid import uuid4
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.app.widgets import note, NoWheelEdits
from weiview.agent.activity_dots import ActivityDots
from weiview.agent.agent_tools import AgentTools
from weiview.agent.conversation_navigation import ConversationNavigation

INSTRUCTIONS='''你是维观三维图像软件的操作助手，使用中文。先解释用户当前任务，必要时调用提供的工具。
只能通过这些软件工具操作，不执行终端、Python、网络或外部工具。没有图像输入，不能声称看到了体渲染或判断科学准确率。
只提问时不要修改场景。创建对象须配置→计算预览→检查实际回执；用户要求创建/应用可应用，用户仅要求试试或预览则停在预览。
未检测到对象、工具失败、来源改变均如实说明。不可将模型描述当执行成功。删除须用户明确要求。
通道/帧从1开始；对象ID不是实例ID。预览不进项目，应用后 Ctrl+S 保存。不能自行猜测保存路径。
界面：显示页调通道和黑白场；创建页调算法/ROI/时间后计算预览、应用/取消；场景勾选控制可见，行选择用于操作；更多功能在对象页折叠区。
左键拖动旋转，右键平移，滚轮缩放。F适应、R重置当前视图；截面各自有重置缩放。Ctrl+1三维、Ctrl+2切片、Ctrl+3三正交。Ctrl+J开关助手。
默认回答2到4个简短要点。基于真实回执说明结果和下一步；长参数留在操作记录。'''

WELCOME='**维观助手**\n\n1. 先打开体数据。\n2. 提问使用方法，或描述要执行的操作。\n3. 查看预览，满意后应用并保存。'


class _Task(QtCore.QThread):
    result=QtCore.pyqtSignal(object)
    progress=QtCore.pyqtSignal(object)

    def __init__(self,fn,parent):super().__init__(parent);self.fn=fn

    def run(self):
        try:result=self.fn(self.progress.emit)
        except FileNotFoundError:
            message='未找到本机 Codex，请在连接设置中指定 codex.exe。'
            result=dict(status='failed',answer=message,error=dict(code='codex_executable_unavailable',message=message))
        except Exception:
            message='连接未完成，请检查本机 Codex 登录和连接设置。'
            result=dict(status='failed',answer=message,error=dict(message=message))
        self.result.emit(result)


class _Gateway(QtCore.QObject):
    request=QtCore.pyqtSignal(object)

    def __init__(self,panel,tools,cancel):
        super().__init__(panel);self.panel=panel;self.tools=tools;self.cancel=cancel;self.owned_job=None
        self._dispatching=False;self._error=None
        self.request.connect(self.dispatch,QtCore.Qt.QueuedConnection)

    def invoke(self,name,arguments):
        started=time.monotonic()
        call=dict(name=name,arguments=arguments,done=threading.Event())
        self.request.emit(call)
        while not call['done'].wait(.05):
            if self.cancel.is_set():raise ValueError('本次任务已停止。')
        result=dict(status='failed',error=call['error']) if 'error' in call else dict(call['result'])
        result.update(tool=name,arguments=arguments,call_id=uuid4().hex,elapsed_seconds=time.monotonic()-started)
        return result

    def dispatch(self,call):
        if self.cancel.is_set():call.update(error='本次任务已停止。');call['done'].set();return
        h=self.panel.host;name=call['name'];before=h._pending_creation;job_before=h.job
        previous_objects={o['id']:o['result'] for o in h.objects} if name=='apply_preview' else {}
        self._error=None;self._dispatching=True
        try:result=self.tools.invoke(name,call['arguments'])
        except Exception as exc:
            call.update(error=self._error or str(exc));call['done'].set();return
        finally:self._dispatching=False
        waiting=h.busy and h.job is not job_before
        def finish_result():
            if self.cancel.is_set():call.update(error='本次任务已停止。');call['done'].set();return
            if self._error:call.update(error=self._error)
            elif waiting and not h._creation_current(self.tools.binding):call.update(error='数据来源已改变，停止本次任务。')
            elif name=='compute_preview' and (h._pending_creation is None or h._pending_creation is before):
                call.update(error='未生成新的预览。'+h.statusBar().currentMessage())
            elif name=='apply_preview' and not any(o['result'] is not previous_objects.get(o['id']) for o in h.objects):
                call.update(error='未应用预览。'+h.preview_status.text())
            else:call['result']=self.tools.state() if waiting else result
            call['done'].set()

        if not waiting:
            finish_result()
            return
        self.owned_job=h.job
        timer=QtCore.QTimer(self)
        def finish():
            if h.job is self.owned_job and not self.cancel.is_set():return
            timer.stop();timer.deleteLater();self.owned_job=None
            finish_result()
        timer.timeout.connect(finish);timer.start(30)

    def capture_error(self,text):
        h=self.panel.host
        if not self._dispatching and (self.owned_job is None or h.job is not self.owned_job):return False
        lines=str(text).strip().splitlines()
        self._error=lines[-1] if lines else '当前工具执行失败。'
        h.statusBar().showMessage(self._error)
        return True


class AgentPanel(QtWidgets.QWidget):
    def __init__(self,host):
        super().__init__(host);self.host=host;self.task=None;self.connection=None;self.messages=[];self.calls=[]
        self.cancel=threading.Event();self._started=None;self.gateway=None;self._connection_setting=None
        self.setObjectName('AgentPanel')
        self.setMinimumWidth(300)
        box=QtWidgets.QVBoxLayout(self);box.setContentsMargins(10,10,10,10);box.setSpacing(8)

        connection_card=QtWidgets.QFrame();connection_card.setObjectName('PageCard')
        connection_box=QtWidgets.QVBoxLayout(connection_card);connection_box.setContentsMargins(10,8,10,8);connection_box.setSpacing(6)
        self.connection_toggle=QtWidgets.QToolButton();self.connection_toggle.setText('模型连接设置');self.connection_toggle.setCheckable(True)
        self.connection_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.connection_toggle.setArrowType(QtCore.Qt.RightArrow);connection_box.addWidget(self.connection_toggle,0,QtCore.Qt.AlignLeft)
        self.connection_body=QtWidgets.QWidget();settings=QtWidgets.QVBoxLayout(self.connection_body);settings.setContentsMargins(0,0,0,0);settings.setSpacing(6)
        self.cli=QtWidgets.QLineEdit();self.cli.setPlaceholderText('自动发现本机 Codex；也可指定 codex.exe')
        settings.addWidget(self.cli)
        self.connect_button=QtWidgets.QPushButton('连接并读取模型');settings.addWidget(self.connect_button)
        self.models=QtWidgets.QComboBox();self.models.setMinimumContentsLength(10);self.models.setSizeAdjustPolicy(self.models.AdjustToMinimumContentsLengthWithIcon)
        self.efforts=QtWidgets.QComboBox();self.efforts.setMinimumContentsLength(10);self.efforts.setSizeAdjustPolicy(self.efforts.AdjustToMinimumContentsLengthWithIcon)
        self.models.setEnabled(False);self.efforts.setEnabled(False)
        settings.addWidget(self.models);settings.addWidget(self.efforts)
        settings.addWidget(note('使用本机 Codex 自己的登录。这里不读取或保存账号密钥。连接成功与推理成功分别显示。'))
        connection_box.addWidget(self.connection_body);self.connection_body.hide()
        self.connection_toggle.toggled.connect(self._settings_visible)
        self.models.currentIndexChanged.connect(self._model_changed)
        self.status=note('尚未连接；首次发送会尝试自动连接。');self.status.setProperty('role','muted')
        status_row=QtWidgets.QHBoxLayout();status_row.setSpacing(6);status_row.addWidget(self.status,1)
        connection_box.addLayout(status_row)
        self.cli.textChanged.connect(self._connection_setting_changed)
        box.addWidget(connection_card)

        self.transcript=QtWidgets.QTextBrowser();self.transcript.setObjectName('AgentTranscript')
        self.transcript.setOpenLinks(False)
        self.transcript.setMarkdown(WELCOME)
        self.navigation=ConversationNavigation(self.transcript,self);box.addWidget(self.navigation,1)
        transcript_actions=QtWidgets.QHBoxLayout();box.addLayout(transcript_actions)
        self.details_toggle=QtWidgets.QToolButton();self.details_toggle.setText('操作记录');self.details_toggle.setCheckable(True)
        transcript_actions.addWidget(self.details_toggle);transcript_actions.addWidget(self.navigation.find_button)
        transcript_actions.addStretch(1)
        self.latest_button=QtWidgets.QToolButton();self.latest_button.setText('回到最新 ↓')
        self.latest_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.latest_button.setAccessibleName('回到最新消息');self.latest_button.setFocusPolicy(QtCore.Qt.StrongFocus)
        transcript_actions.addWidget(self.latest_button)
        scroll=self.transcript.verticalScrollBar()
        self.latest_button.clicked.connect(lambda:scroll.setValue(scroll.maximum()))
        scroll.rangeChanged.connect(self._update_latest_button);scroll.valueChanged.connect(self._update_latest_button)
        self.navigation.currentChanged.connect(self._update_latest_button)
        self.latest_button.hide()
        self.activity=ActivityDots(self.latest_button,self);status_row.addWidget(self.activity,0,QtCore.Qt.AlignVCenter)
        self.details=QtWidgets.QTextBrowser();self.details.setMaximumHeight(200);self.details.hide();box.addWidget(self.details)
        self.details_toggle.toggled.connect(self.details.setVisible)

        self.input=QtWidgets.QPlainTextEdit();self.input.setObjectName('AgentInput');self.input.setPlaceholderText('输入问题或操作要求…\nCtrl+Enter 发送，Enter 换行')
        self.input.setFixedHeight(92);box.addWidget(self.input)
        toolbar=QtWidgets.QFrame();toolbar.setObjectName('PageToolbar')
        row=QtWidgets.QHBoxLayout(toolbar);row.setContentsMargins(6,6,6,6);row.setSpacing(6)
        self.new_button=QtWidgets.QPushButton('新对话');self.new_button.clicked.connect(self.new_conversation);row.addWidget(self.new_button)
        self.stop_button=QtWidgets.QPushButton('停止');self.stop_button.setEnabled(False);self.stop_button.clicked.connect(self.stop);row.addWidget(self.stop_button)
        row.addStretch(1)
        self.send_button=QtWidgets.QPushButton('发送');self.send_button.setProperty('role','primary');self.send_button.clicked.connect(self.send);row.addWidget(self.send_button);box.addWidget(toolbar)
        self.connect_button.clicked.connect(self.connect_model)
        self.send_shortcut=QtWidgets.QShortcut(QtGui.QKeySequence('Ctrl+Return'),self);self.send_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut);self.send_shortcut.activated.connect(self.send)
        self._wheel=NoWheelEdits(self)
        for widget in (self.models,self.efforts):widget.installEventFilter(self._wheel)

    def _settings_visible(self,checked):
        self.connection_body.setVisible(checked);self.connection_toggle.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)

    def _model_changed(self):
        self.efforts.clear();model=self.models.currentData() or {}
        for value in model.get('efforts',[]):self.efforts.addItem(value,value)
        default=model.get('default_effort');self.efforts.setCurrentIndex(max(0,self.efforts.findData(default)))
        self.models.setEnabled(self.task is None and self.models.count()>0)
        self.efforts.setEnabled(self.task is None and bool(model.get('efforts')))

    def _connection_setting_changed(self):
        self.models.clear()
        self.status.setText('连接设置已修改。可读取模型目录，或直接发送并重新连接。')

    def _connection(self):
        from weiview.agent.agent_connection import CodexConnection, discover_cli
        if self.connection is not None and self._connection_setting!=self._executable:
            self.connection.close();self.connection=None
        if self.connection is None:
            executable=self._executable or discover_cli()
            if not executable:raise FileNotFoundError('未找到本机 Codex。')
            root=Path(__file__).resolve().parents[2]/'.runtime'/'agent'/'temp'
            self.connection=CodexConnection(executable,root)
            self._connection_setting=self._executable
        return self.connection

    def _busy(self,value):
        for widget in (self.send_button,self.new_button,self.connect_button,self.cli):widget.setEnabled(not value)
        self.models.setEnabled(not value and self.models.count()>0)
        self.efforts.setEnabled(not value and self.efforts.count()>0)
        self.stop_button.setEnabled(value)
        self.activity.set_running(value)

    def _start(self,fn,done,prepare=None):
        if self.task is not None:return
        self.cancel=threading.Event();self._busy(True);self._started=time.monotonic()
        self._executable=self.cli.text().strip()
        if prepare:prepare()
        task=_Task(fn,self);self.task=task
        task.progress.connect(self._event);task.result.connect(done)
        def finished():self.task=None;self._busy(False);task.deleteLater()
        task.finished.connect(finished);task.start()

    def connect_model(self):
        if self.task is not None:return
        self.status.setText('正在读取本机登录状态与模型目录…')
        def connect(_emit):
            if self.connection:self.connection.close();self.connection=None
            return self._connection().connect(cancel=self.cancel.is_set,timeout=30)
        self._start(connect,self._connected)

    def _connected(self,metadata):
        if metadata.get('status')=='cancelled':
            self.models.clear();self.status.setText('已停止读取模型目录。');return
        if metadata.get('status')=='failed' or not metadata.get('authenticated'):
            self.models.clear()
            self.status.setText('未能连接：'+metadata.get('error',{}).get('message','请先通过本机 Codex 登录。'));return
        selected=self.models.currentData();selected=selected.get('id') if selected else None
        effort=self.efforts.currentData()
        self.models.clear()
        for model in metadata.get('models',[]):self.models.addItem(model['name'],model)
        index=next((i for i in range(self.models.count()) if self.models.itemData(i)['id']==selected),None)
        if index is None:index=next((i for i in range(self.models.count()) if self.models.itemData(i)['is_default']),0)
        self.models.setCurrentIndex(index);self._model_changed()
        if self.models.currentData() and self.models.currentData()['id']==selected:
            choice=self.efforts.findData(effort)
            if choice>=0:self.efforts.setCurrentIndex(choice)
        self.status.setText(f'已连接 · {metadata.get("version","")} · 模型目录已读取，推理尚未验证。' if metadata.get('execution_available') else '已读取模型目录；当前运行权限尚未确认，暂不能执行。请重新连接。')

    def send(self):
        draft=self.input.toPlainText();text=draft.strip()
        if not text or self.task is not None:return
        tools=AgentTools(self.host);state=tools.state()
        context=[message for message in self.messages if not message.get('local_only')]
        self._append_message('user',text);self.input.clear()
        self.calls=[];self.details.clear();self.status.setText('正在请求模型…')
        model=self.models.currentData();model=model['id'] if model else None;effort=self.efforts.currentData()
        prompt=INSTRUCTIONS+'\n当前状态：'+json.dumps(state,ensure_ascii=False)+'\n之前对话：'+json.dumps(context[-8:],ensure_ascii=False)+'\n用户：'+text
        # _start resets this task's token before the background callable runs.
        self._start(lambda emit:self._connection().run(prompt,tools.specifications(),self.gateway.invoke,cancel=self.cancel.is_set,on_event=emit,model=model,effort=effort),
                    lambda result:self._answered(result,draft),
                    prepare=lambda:setattr(self,'gateway',_Gateway(self,tools,self.cancel)))

    def _event(self,event):
        if self.cancel.is_set():return
        labels=dict(connecting='连接中…',waiting='等待模型…',tool='正在操作软件…',complete='正在整理回答…')
        if 'stage' in event:self.status.setText(labels.get(event['stage'],'处理中…')+((' '+event['tool']) if 'tool' in event else ''))

    def _answered(self,result,draft):
        elapsed=time.monotonic()-self._started
        status=result.get('status','failed')
        code=result.get('error',{}).get('code')
        before_turn=(status in ('failed','unavailable','timeout') and not result.get('thread_id')
                     and not result.get('receipts'))
        draft_restored=before_turn and not self.input.toPlainText()
        if before_turn:self.messages[-1]['local_only']=True
        if draft_restored:
            self.input.setPlainText(draft)
            self.input.moveCursor(QtGui.QTextCursor.End)
        if code in ('codex_model_unavailable','codex_effort_unsupported'):self.models.clear()
        self._append_message('assistant',result.get('answer') or '本次请求没有返回回答。',local_only=before_turn)
        self.calls=result.get('receipts',[])
        self.details.setPlainText(json.dumps(self.calls,ensure_ascii=False,indent=2))
        self.details_toggle.setText(f'操作记录 · {len(self.calls)} 次')
        self.details_toggle.setToolTip(f'{len(self.calls)} 次调用 · 总耗时 {elapsed:.1f} s')
        summary={'complete':'回答完成','cancelled':'已停止','timeout':'请求超时'}.get(status,'请求未完成')
        if draft_restored:summary+=' · 草稿已保留'
        failed=sum(receipt.get('status')=='failed' for receipt in self.calls)
        if failed:summary+=f' · {failed} 项操作未完成'
        self.status.setText(summary+f' · {elapsed:.1f} s')
        if self.gateway:self.gateway.deleteLater();self.gateway=None

    def _update_latest_button(self,*_):
        scroll=self.transcript.verticalScrollBar()
        self.latest_button.setVisible(bool(self.messages) and scroll.value()<scroll.maximum() and not self.navigation.find_button.isChecked())

    def _append_message(self,role,text,*,local_only=False):
        scroll=self.transcript.verticalScrollBar()
        previous=scroll.value()
        following=previous==scroll.maximum() and not self.transcript.textCursor().hasSelection()
        has_messages=bool(self.messages)
        message=dict(role=role,text=text)
        if local_only:message['local_only']=True
        self.messages.append(message)
        if not has_messages:self.transcript.clear()
        document=self.transcript.document()
        cursor=QtGui.QTextCursor(document);cursor.movePosition(QtGui.QTextCursor.End)
        block_format=QtGui.QTextBlockFormat()
        block_format.setTopMargin(8)
        block_format.setAlignment(QtCore.Qt.AlignRight if role=='user' else QtCore.Qt.AlignLeft)
        if has_messages:cursor.insertBlock(block_format,QtGui.QTextCharFormat())
        else:cursor.setBlockFormat(block_format)
        first_block=cursor.block()
        if role=='user':
            label=QtGui.QTextCharFormat();label.setFontWeight(QtGui.QFont.Bold)
            cursor.insertText('你',label)
            cursor.insertBlock(block_format,QtGui.QTextCharFormat());cursor.insertText(text)
            self.navigation.append_question(text,first_block)
        else:
            answer=QtGui.QTextDocument();answer.setMarkdown(text)
            cursor.insertFragment(QtGui.QTextDocumentFragment(answer))
            self.navigation.append_answer(answer.toPlainText())
        layout=document.documentLayout()
        layout.documentSize()
        start=int(layout.blockBoundingRect(first_block).top())
        # A long new response starts in view. Older reading stays at the same offset.
        scroll.setValue(min(start,scroll.maximum()) if following and role=='assistant' else
                        scroll.maximum() if following else previous)
        self._update_latest_button()

    def new_conversation(self):
        if self.task is not None:return
        self.messages=[];self.calls=[];self.navigation.clear();self.transcript.setMarkdown(WELCOME);self.details.clear()
        self.details_toggle.setText('操作记录');self.details_toggle.setToolTip('');self.details_toggle.setChecked(False)
        self._update_latest_button();self.status.setText('新对话，可继续使用当前数据与场景。')

    def capture_error(self,text):
        return self.gateway is not None and self.gateway.capture_error(text)

    def stop(self):
        if self.task is None or self.cancel.is_set():return
        self.cancel.set()
        self.stop_button.setEnabled(False)
        self.activity.set_running(False)
        if self.gateway and self.gateway.owned_job is not None and self.host.job is self.gateway.owned_job and self.host.tracking_cancel:self.host.tracking_cancel.set()
        self.status.setText('正在停止本次 Agent 任务…')

    def shutdown(self):
        if self.task is not None:self.stop();return False
        if self.connection:self.connection.close();self.connection=None
        return True
