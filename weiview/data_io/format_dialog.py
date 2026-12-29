"""File/series selection and a sequential conversion queue; pixels stay in Core."""
from collections import deque
from pathlib import Path
import tempfile
from threading import Event
from PyQt5 import QtCore, QtWidgets
from weiview.app.widgets import heading, note
from weiview.data_io.format_conversion import READER_FORMATS, NATIVE, available_readers, backend_for

ROOT = Path(__file__).resolve().parents[2]
FILE_FILTER = '显微图像 (*.tif *.tiff *.npy *.npz *.ims *.czi *.nd2 *.lif *.lsm *.oib *.oif *.vsi *.ndpi *.zvi);;所有文件 (*)'
_READ_ERRORS = {
    'BadZipFile': '压缩图像文件损坏或格式不符。请核对源文件后重试。',
    'FileNotFoundError': '找不到文件。请核对输入文件或输出目录的位置。',
    'PermissionError': '文件或目录无法访问。请检查权限或选择其他输出目录。',
}


def reader_cache(parent, prefix):
    """Keep scratch files away from image sources even on a read-only install."""
    try:
        parent.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(prefix=prefix, dir=parent)
    except PermissionError:
        return tempfile.TemporaryDirectory(prefix='weiview-' + prefix)


def reader_preferences(settings):
    preferences={}
    for extension in READER_FORMATS:
        value=settings.value('readers/formats/'+extension[1:],'auto')
        if value in available_readers('image'+extension):preferences[extension]=value
    return preferences


def reader_options(settings):
    return {key: str(settings.value('bioformats/'+key, '')).strip() or None
            for key in ('java_path', 'jar_path')}


def parse_series(text):
    text = text.strip()
    if text in ('全部', 'all', '*'): return None
    fields = text.replace('，', ',').split(',')
    if not fields or any(not f.strip().isascii() or not f.strip().isdigit() or int(f)<=0 for f in fields):
        raise ValueError('序列请填“全部”或从 1 开始的序号，例如 1,3。')
    return list(dict.fromkeys(int(f)-1 for f in fields))


class SeriesDialog(QtWidgets.QDialog):
    def __init__(self, series, parent=None):
        super().__init__(parent); self.series = series
        self.setWindowTitle('维观 · 选择图像序列'); self.resize(860,450); self.setMinimumSize(620,320)
        layout=QtWidgets.QVBoxLayout(self); layout.addWidget(heading('选择要打开的图像'))
        detail=note('每组序列保留全部 T、C、Z。只有一组多层体积时，默认选中它；仍可手动选择其他序列。')
        detail.setWordWrap(True);layout.addWidget(detail)
        self.table=QtWidgets.QTableWidget(len(series),5)
        self.table.setHorizontalHeaderLabels(['序列 / 名称','T × C × Z × Y × X','类型','XYZ 间距','校准与说明'])
        self.table.verticalHeader().hide(); self.table.setSelectionBehavior(self.table.SelectRows)
        self.table.setSelectionMode(self.table.SingleSelection); self.table.setEditTriggers(self.table.NoEditTriggers)
        self.table.setAlternatingRowColors(True); self.table.horizontalHeader().setStretchLastSection(True)
        for row,s in enumerate(series):
            values=[f"{s['index']+1} · {s.get('name','')}", ' × '.join(map(str,s['shape_tczyx'])), s['dtype'],
                    ' / '.join(f'{v:g}' for v in s['spacing']), s['unit']+'  '+ '; '.join(s.get('warnings',[]))]
            for col,value in enumerate(values):
                item=QtWidgets.QTableWidgetItem(str(value)); item.setToolTip(str(value)); self.table.setItem(row,col,item)
        self.table.setColumnWidth(0,190); self.table.setColumnWidth(1,180); self.table.setColumnWidth(2,80)
        self.table.setColumnWidth(3,130); layout.addWidget(self.table,1)
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Open|QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(buttons.Open).setText('打开选中序列'); buttons.button(buttons.Cancel).setText('取消')
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject); layout.addWidget(buttons)
        self.table.cellDoubleClicked.connect(lambda *_:self.accept())
        volumes=[row for row,s in enumerate(series) if s['shape_tczyx'][2]>1]
        if series:self.table.selectRow(volumes[0] if len(volumes)==1 else 0)
        buttons.button(buttons.Open).setEnabled(bool(series))
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def selected_index(self):
        row=self.table.currentRow()
        if row<0:raise ValueError('请选择一组图像。')
        return self.series[row]['index']


class ConverterDialog(QtWidgets.QDialog):
    openRequested=QtCore.pyqtSignal(str)

    def __init__(self, host, *, cache_parent=None):
        super().__init__(host); self.host=host; self.entries=[]; self.records=[]; self.running=False
        self._cancel=None; self._active=None; self._session=None; self._cache=None; self._events=deque(maxlen=64)
        self._task_enabled=not host.busy
        self.cache_parent=Path(cache_parent) if cache_parent is not None else ROOT/'temp'
        self.setWindowTitle('维观 · 文件转换'); self.resize(1060,740); self.setMinimumSize(740,540); self.setAcceptDrops(True)
        root=QtWidgets.QVBoxLayout(self); root.setContentsMargins(14,12,14,12); root.setSpacing(8)
        root.addWidget(heading('文件转换  /  Converter'))
        root.addWidget(note('先排队，再转换。完整保留每组图像的 T/C；可在运行中继续添加文件。'))
        self.tabs=QtWidgets.QTabWidget(); root.addWidget(self.tabs,1)
        self._build_queue(); self._build_engine(); self._build_results()
        self.status=note('拖入文件或添加图像开始。未知厂商格式需先检查读取器。'); root.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout(); self.run_button=self._button(footer,'开始 / 继续',self.start_run)
        self.run_button.setProperty('role','primary'); self.cancel_button=self._button(footer,'停止队列',self.cancel_job)
        self.cancel_button.setProperty('role','stop')
        footer.addStretch(); self._button(footer,'关闭',self.close); root.addLayout(footer)
        for b in self.findChildren(QtWidgets.QPushButton):b.setAutoDefault(False); b.setDefault(False)
        self.timer=QtCore.QTimer(self); self.timer.setInterval(80); self.timer.timeout.connect(self._drain)
        self.table.itemSelectionChanged.connect(self._refresh_actions)
        self.results.currentCellChanged.connect(self._refresh_actions)
        self.set_task_enabled(self._task_enabled)
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def _button(self, layout, text, fn):
        b=QtWidgets.QPushButton(text); b.clicked.connect(fn); layout.addWidget(b); return b

    def _scroll_page(self,page,title):
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True)
        scroll.setWidget(page);scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.tabs.addTab(scroll,title);return scroll

    def _build_queue(self):
        page=QtWidgets.QWidget(); layout=QtWidgets.QVBoxLayout(page)
        row=QtWidgets.QHBoxLayout(); self.add_button=self._button(row,'添加文件…',self.add_files)
        self._button(row,'加入图像库选中',self.add_arena); row.addStretch()
        self.remove_button=self._button(row,'移除选中',self.remove_selected)
        self.retry_button=self._button(row,'重试失败 / 取消项',self.retry_failed); layout.addLayout(row)
        self.table=QtWidgets.QTableWidget(0,4); self.table.setHorizontalHeaderLabels(['输入文件','序列','读取器','状态'])
        self.table.setSelectionBehavior(self.table.SelectRows); self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True); self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0,320); self.table.setColumnWidth(1,115); self.table.setColumnWidth(2,125)
        layout.addWidget(self.table,1)
        self.output_box=QtWidgets.QWidget(); form=QtWidgets.QFormLayout(self.output_box); form.setContentsMargins(0,0,0,0)
        self.output=QtWidgets.QLineEdit(); self.output.setPlaceholderText('留空：各输入文件所在目录')
        self.output.setToolTip('留空时在各输入文件旁保存，同名另存；选择输出目录时，每个序列创建独立运行目录。')
        outrow=QtWidgets.QHBoxLayout(); outrow.addWidget(self.output,1); self._button(outrow,'浏览…',self.choose_output)
        self.format=QtWidgets.QComboBox()
        for text,key in [('OME-TIFF','ome-tiff'),('NPY + 校准文件','npy'),('NPZ · 压缩体数据','npz'),('IMS · 体数据','ims')]:self.format.addItem(text,key)
        self.format.setCurrentIndex(self.format.findData('ims'))
        form.addRow('输出目录',outrow); form.addRow('输出格式',self.format); layout.addWidget(self.output_box)
        layout.addWidget(note('序列：填“全部”或 1,3。IMS 需要真实物理校准；仅写体数据。转换不含分析对象。'))
        self.queue_scroll=self._scroll_page(page,'输入与输出')

    def _build_engine(self):
        page=QtWidgets.QWidget(); outer=QtWidgets.QVBoxLayout(page)
        scroll=QtWidgets.QScrollArea(); scroll.setWidgetResizable(True); body=QtWidgets.QWidget(); layout=QtWidgets.QVBoxLayout(body)
        layout.addWidget(heading('读取器设置'))
        layout.addWidget(note('原生读取 TIFF、NPY、NPZ、IMS。其他格式通过本地 Bio-Formats；支持情况取决于具体文件。'))
        self.engine_box=QtWidgets.QWidget(); form=QtWidgets.QFormLayout(self.engine_box); form.setContentsMargins(0,0,0,0)
        options=reader_options(self.host.settings); self.java=QtWidgets.QLineEdit(options['java_path'] or '')
        self.jar=QtWidgets.QLineEdit(options['jar_path'] or '')
        for title,editor in [('Java 程序',self.java),('Bio-Formats JAR',self.jar)]:
            editor.setPlaceholderText('留空使用项目内置便携读取器')
            row=QtWidgets.QHBoxLayout(); row.addWidget(editor,1)
            self._button(row,'选择…',lambda checked=False,w=editor:self.choose_engine(w)); form.addRow(title,row)
        form.addRow(note('按格式选择默认读取器；保存后同时用于打开图像和自动转换。逐文件选择优先。'))
        saved=reader_preferences(self.host.settings);self.format_readers={}
        self.reader_table=QtWidgets.QTableWidget(len(READER_FORMATS),2)
        self.reader_table.setHorizontalHeaderLabels(['文件格式','默认读取器'])
        self.reader_table.verticalHeader().hide();self.reader_table.setEditTriggers(self.reader_table.NoEditTriggers)
        self.reader_table.setAlternatingRowColors(True)
        self.reader_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        names={'native':'原生','bioformats':'Bio-Formats'}
        for row,(extension,title) in enumerate(READER_FORMATS.items()):
            self.reader_table.setItem(row,0,QtWidgets.QTableWidgetItem(title+' ('+extension+')'))
            combo=QtWidgets.QComboBox();combo.addItem('自动（默认）','auto')
            for backend in available_readers('image'+extension):combo.addItem(names[backend],backend)
            combo.setCurrentIndex(combo.findData(saved.get(extension,'auto')))
            combo.setAccessibleName(title+' '+extension+' 默认读取器')
            self.reader_table.setCellWidget(row,1,combo);self.format_readers[extension]=combo
        self.reader_table.setFixedHeight(self.reader_table.verticalHeader().length()+self.reader_table.horizontalHeader().height()+6)
        form.addRow(self.reader_table)
        layout.addWidget(self.engine_box); row=QtWidgets.QHBoxLayout()
        self._button(row,'检查读取器',self.check_engine); self.save_engine_button=self._button(row,'保存为默认',self.save_engine)
        row.addStretch(); layout.addLayout(row); self.engine_status=note('尚未检查。'); self.engine_status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.engine_status); layout.addStretch(); scroll.setWidget(body); outer.addWidget(scroll)
        self.tabs.addTab(page,'读取器')

    def _build_results(self):
        page=QtWidgets.QWidget(); layout=QtWidgets.QVBoxLayout(page)
        self.results=QtWidgets.QTableWidget(0,4); self.results.setHorizontalHeaderLabels(['输入 / 序列','状态','输出文件','说明'])
        self.results.verticalHeader().hide(); self.results.setSelectionBehavior(self.results.SelectRows)
        self.results.setSelectionMode(self.results.SingleSelection); self.results.setEditTriggers(self.results.NoEditTriggers)
        self.results.setTextElideMode(QtCore.Qt.ElideMiddle)
        self.results.setAlternatingRowColors(True); self.results.horizontalHeader().setStretchLastSection(True)
        self.results.setColumnWidth(0,200); self.results.setColumnWidth(1,80); self.results.setColumnWidth(2,290)
        layout.addWidget(self.results,1)
        self.result_detail=QtWidgets.QPlainTextEdit()
        self.result_detail.setReadOnly(True)
        self.result_detail.setMaximumHeight(self.result_detail.fontMetrics().lineSpacing()*3+16)
        self.result_detail.setPlaceholderText('选中结果后，这里会显示完整路径或失败原因。')
        self.result_detail.setAccessibleName('转换结果详情')
        layout.addWidget(self.result_detail)
        row=QtWidgets.QHBoxLayout()
        self.open_result_button=self._button(row,'在工作区打开',self.open_selected)
        self.copy_result_button=self._button(row,'复制输出路径',self.copy_path)
        row.addStretch(); layout.addLayout(row)
        self.results.cellDoubleClicked.connect(lambda *_:self.open_selected());self.results_scroll=self._scroll_page(page,'结果与记录')

    def options(self):return dict(java_path=self.java.text().strip() or None,jar_path=self.jar.text().strip() or None)

    def routing(self):return {extension:combo.currentData() for extension,combo in self.format_readers.items() if combo.currentData()!='auto'}

    def choose_engine(self, editor):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'选择本地读取器',str(ROOT),'Java / Bio-Formats (*.exe *.jar);;所有文件 (*)')
        if path:editor.setText(path)

    def check_engine(self):
        from weiview.data_io.bioformats_backend import runtime_status
        try:
            result=runtime_status(**self.options())
            self.engine_status.setText(result.get('message','')+'\nJava: '+str(result.get('java_path',''))+'\nJAR: '+str(result.get('jar_path','')))
        except Exception as error:self.engine_status.setText(str(error))

    def save_engine(self):
        if self.running:return
        for key,value in self.options().items():self.host.settings.setValue('bioformats/'+key,value or '')
        for extension,combo in self.format_readers.items():
            key='readers/formats/'+extension[1:]
            if combo.currentData()=='auto':self.host.settings.remove(key)
            else:self.host.settings.setValue(key,combo.currentData())
        self.host.settings.sync()
        self.status.setText('已保存读取器路径与格式默认值；打开图像和新的转换队列共用。')

    def add_files(self):
        paths,_=QtWidgets.QFileDialog.getOpenFileNames(self,'添加待转换图像',str(ROOT/'samples'),FILE_FILTER)
        self.add_paths(paths)

    def add_arena(self):
        paths=self.host.arena_browser.selected_paths()
        if paths:self.add_paths(paths)
        else:self.status.setText('在图像库选中文件后，再加入转换队列。')

    def add_paths(self, paths):
        existing={entry['path'] for entry in self.entries}
        for path in paths:
            path=str(Path(path).expanduser().resolve())
            if path in existing:continue
            existing.add(path); row=self.table.rowCount(); self.table.insertRow(row)
            item=QtWidgets.QTableWidgetItem(Path(path).name); item.setToolTip(path); item.setFlags(item.flags()&~QtCore.Qt.ItemIsEditable); self.table.setItem(row,0,item)
            series=QtWidgets.QLineEdit('全部'); series.setToolTip('全部，或从 1 开始的序号，例如 1,3'); self.table.setCellWidget(row,1,series)
            backend=QtWidgets.QComboBox(); backend.addItem('自动','auto'); backend.addItem('原生','native'); backend.addItem('Bio-Formats','bioformats'); self.table.setCellWidget(row,2,backend)
            state=QtWidgets.QTableWidgetItem('待处理'); state.setFlags(state.flags()&~QtCore.Qt.ItemIsEditable); self.table.setItem(row,3,state)
            self.entries.append(dict(path=path,series=series,backend=backend,state=state,status='pending'))
        self._refresh_actions()

    def remove_selected(self):
        if self.running:return
        for row in sorted({i.row() for i in self.table.selectedIndexes()},reverse=True):
            self.entries.pop(row); self.table.removeRow(row)
        self._refresh_actions()

    def retry_failed(self):
        if self.running:return
        for entry in self.entries:
            if entry['status'] in ('failed','cancelled'):entry['status']='pending'; entry['state'].setText('待处理')
        self.set_task_enabled(not self.host.busy)

    def choose_output(self):
        directory=self.output.text().strip() or str(self.host.save_destination('converted').parent)
        path=QtWidgets.QFileDialog.getExistingDirectory(self,'选择输出目录',directory)
        if path:self.output.setText(path)

    def start_run(self):
        if self.running or self.host.busy or not self._task_enabled:return
        pending=[entry for entry in self.entries if entry['status']=='pending']
        if not pending:return
        for entry in pending:
            try:parse_series(entry['series'].text())
            except ValueError as error:
                self.tabs.setCurrentWidget(self.queue_scroll)
                self.table.scrollToItem(entry['state'])
                entry['series'].setFocus(QtCore.Qt.OtherFocusReason)
                self.status.setText(f'{Path(entry["path"]).name}：{error}')
                return
        output=self.output.text().strip()
        self._session=dict(output_root=str(Path(output).expanduser().resolve()) if output else None,
                           output_format=self.format.currentData(),backend_options=self.options(),reader_preferences=self.routing())
        self.running=True; self._cancel=Event(); self._result_start=len(self.records)
        self.set_task_enabled(True); self.timer.start(); self._next()

    def _next(self):
        if not self.running:return
        if self._cancel.is_set():self._finish_session(); return
        # A user may start another host task between this queue's files.
        # Do not mark the next entry running until the shared worker is free.
        scalar=getattr(self.host,'lifetime_dialog',None)
        if self.host.busy or (scalar is not None and scalar.running) or not self._task_enabled:
            self.status.setText('等待当前任务结束，再继续转换队列…')
            QtCore.QTimer.singleShot(50,self._next);return
        entry=next((e for e in self.entries if e['status']=='pending'),None)
        if entry is None:self._finish_session(); return
        self._active=entry
        try:selection=parse_series(entry['series'].text())
        except ValueError as error:
            self._accept(dict(status='failed',records=[dict(status='failed',input_path=entry['path'],
                series_index=None,output_path='',error=str(error))]))
            self._item_finished();return
        entry['status']='running'; entry['state'].setText('检查序列…')
        entry['series'].setEnabled(False); entry['backend'].setEnabled(False)
        backend=entry['backend'].currentData(); backend=backend_for(entry['path'],self._session['reader_preferences']) if backend=='auto' else backend
        try:
            self._cache = reader_cache(self.cache_parent, 'converter-live-')
            workdir = Path(self._cache.name)
        except OSError as error:
            self._accept(dict(status='failed',records=[dict(status='failed',input_path=entry['path'],
                series_index=None,output_path='',error='无法创建转换缓存：'+str(error))]))
            self._item_finished();return
        config=dict(self._session); cancel=self._cancel.is_set; path=entry['path']
        def progress(done,total=1,message=''):
            if isinstance(done,(int,float)) and isinstance(total,(int,float)) and total>0:
                self._events.append(f'{message} · {done/total:.0%}')
            else:self._events.append(message or '正在转换…')
        def work():
            from weiview.data_io.format_conversion import inspect_input, convert_file
            output=[]
            try:
                series=inspect_input(path,workdir,backend=backend,backend_options=config['backend_options'],cancel=cancel)
                indices=[s['index'] for s in series] if selection is None else selection
                available={s['index'] for s in series}
                if not indices or any(i not in available for i in indices):raise ValueError('所选序列不在文件中，请核对序号。')
                for index in indices:
                    if cancel():break
                    layout={} if config['output_root'] is not None else dict(output_layout='flat')
                    record=convert_file(path,index,config['output_root'] or Path(path).parent,workdir,backend=backend,backend_options=config['backend_options'],output_format=config['output_format'],cancel=cancel,progress=progress,**layout)
                    record=dict(record,input_path=path,series_index=index); output.append(record)
                    if record['status']=='cancelled':break
                incomplete=len(output)<len(indices) or any(r['status']=='cancelled' for r in output)
                status='cancelled' if incomplete else ('failed' if any(r['status']!='ok' for r in output) else 'ok')
                return dict(status=status,records=output)
            except Exception as error:
                status='cancelled' if cancel() or isinstance(error,InterruptedError) else 'failed'
                output.append(dict(status=status,input_path=path,series_index=None,output_path='',
                                   error=str(error),error_type=type(error).__name__))
                return dict(status=status,records=output)
        self.host.run_job('转换 '+Path(path).name,work,self._accept,on_finished=self._item_finished)

    def _accept(self, result):
        self._active['status']=result['status']; self._active['state'].setText({'ok':'已完成','failed':'失败 · 查看记录','cancelled':'已取消'}[result['status']])
        for record in result['records']:
            self.records.append(record); row=self.results.rowCount(); self.results.insertRow(row)
            index=record.get('series_index'); source=Path(record['input_path']).name+(f' / {index+1}' if index is not None else '')
            label={'ok':'已完成','failed':'失败','cancelled':'已取消'}.get(record['status'],record['status'])
            detail=self._result_text(record)
            for col,text in enumerate([source,label,record.get('output_path',''),detail.split('\n',1)[0]]):
                item=QtWidgets.QTableWidgetItem(str(text or '')); item.setToolTip(str(text or '')); self.results.setItem(row,col,item)

    def _item_finished(self):
        if self._active and self._active['status']=='running':
            self._active['status']='failed'; self._active['state'].setText('失败 · 未返回结果')
        self._active=None; self._release_cache(); QtCore.QTimer.singleShot(0,self._next)

    def _release_cache(self):
        if self._cache is None:return
        cache=self._cache; self._cache=None
        try:cache.cleanup()
        except OSError as error:
            # This exact task-owned cache can be handed to the user's root BAT.
            path=Path(cache.name); queue=ROOT/'待删除文件.txt'
            try:
                relative=path.resolve().relative_to(ROOT).as_posix(); old=queue.read_text(encoding='utf-8-sig') if queue.exists() else ''
                if relative not in old.splitlines():queue.write_text(old.rstrip()+'\n# Converter cache cleanup: '+str(error)+'\n'+relative+'\n',encoding='utf-8-sig')
            except (OSError,ValueError):pass
            self.status.setText('转换缓存清理未完成：'+str(path))

    def _finish_session(self):
        self.running=False; self.timer.stop(); self._drain(); self._cancel=None
        if len(self.records)>self._result_start:
            first_problem=next((i for i in range(self._result_start,len(self.records))
                                if self.records[i]['status']!='ok'),len(self.records)-1)
            self.tabs.setCurrentWidget(self.results_scroll)
            self.results.selectRow(first_problem)
        self.set_task_enabled(not self.host.busy)
        counts={key:sum(e['status']==key for e in self.entries) for key in ('ok','failed','cancelled','pending')}
        self.status.setText('队列结束 · 完成 {ok} / 失败 {failed} / 取消 {cancelled} / 待处理 {pending}'.format(**counts))

    def _drain(self):
        message=None
        while self._events:message=self._events.popleft()
        if message and self._cancel is not None and not self._cancel.is_set():self.status.setText(message)

    def cancel_job(self):
        if self._cancel:
            self._cancel.set()
            self.cancel_button.setEnabled(False)
            self.status.setText('正在停止队列。尚未开始的文件保留待处理。')

    def set_task_enabled(self, enabled):
        self._task_enabled=enabled
        self.cancel_button.setEnabled(self.running and self._cancel is not None and not self._cancel.is_set())
        self.output_box.setEnabled(enabled and not self.running); self.engine_box.setEnabled(enabled and not self.running)
        self.save_engine_button.setEnabled(enabled and not self.running)
        for entry in self.entries:
            editable=entry['status']=='pending' and (enabled or self.running)
            entry['series'].setEnabled(editable); entry['backend'].setEnabled(editable)
        self._refresh_actions()

    def _selected_result(self):
        row=self.results.currentRow()
        if 0<=row<len(self.records):
            return self.records[row]
        return {}

    def _selected_output(self):
        record=self._selected_result()
        return (record.get('output_path') or '') if record.get('status')=='ok' else ''

    @staticmethod
    def _result_text(record):
        explanation=_READ_ERRORS.get(record.get('error_type')) if record.get('status')=='failed' else None
        return '\n'.join(filter(None,(explanation,record.get('error'),*record.get('warnings',()))))

    def _refresh_actions(self,*_):
        ready=self._task_enabled and not self.running
        self.run_button.setEnabled(ready and any(entry['status']=='pending' for entry in self.entries))
        self.remove_button.setEnabled(ready and bool(self.table.selectedItems()))
        self.retry_button.setEnabled(ready and any(entry['status'] in ('failed','cancelled') for entry in self.entries))
        has_output=bool(self._selected_output())
        self.open_result_button.setEnabled(ready and has_output)
        self.copy_result_button.setEnabled(has_output)
        record=self._selected_result()
        detail='\n'.join(filter(None,(record.get('output_path'),self._result_text(record))))
        if self.result_detail.toPlainText()!=detail:self.result_detail.setPlainText(detail)

    def open_selected(self):
        path=self._selected_output()
        if path and not self.running and not self.host.busy:
            if Path(path).is_file():self.openRequested.emit(path)
            else:self.status.setText('输出文件已移除或不可访问：'+path)

    def copy_path(self):
        path=self._selected_output()
        if path:QtWidgets.QApplication.clipboard().setText(path)

    def dragEnterEvent(self,event):
        if event.mimeData().hasUrls():event.acceptProposedAction()

    def dropEvent(self,event):self.add_paths([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])

    def reject(self):
        if self.running:self.status.setText('请先取消队列，待当前文件停止后再关闭。'); return
        self._release_cache(); super().reject()

    def closeEvent(self,event):
        if self.running:event.ignore(); self.status.setText('请先取消队列，待当前文件停止后再关闭。'); return
        self._release_cache(); super().closeEvent(event)
