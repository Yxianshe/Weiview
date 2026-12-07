"""Review image headers before importing a directory as a Z slice sequence."""
import numpy as np
from PyQt5 import QtCore,QtWidgets
from weiview.app.widgets import heading, note
from weiview.measurements.statistics_model import StatisticsModel


class FolderImportDialog(QtWidgets.QDialog):
    def __init__(self,report,parent=None,*,append=False):
        super().__init__(parent)
        self.setWindowTitle('文件夹导入 · 图像一致性检查');self.resize(900,570)
        layout=QtWidgets.QVBoxLayout(self);layout.setSpacing(10)
        layout.addWidget(heading('图像序列 · 导入前检查'))
        path=note(report['folder']);path.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse);layout.addWidget(path)
        n=len(report['files']);compatible=report['compatible']
        text=(f'检查通过 · {n:,} 张图像的尺寸、通道、数据类型和标定一致。' if compatible else
            f'检查未通过 · 图像不一致或无法读取 · {len(report["errors"]):,} 项问题。')
        if compatible and report['shape'] is not None:
            mib=n*np.prod(report['shape'])*np.dtype(report['dtype']).itemsize/1024**2
            size=f'{mib:.1f} MiB' if mib>=1 else f'{mib*1024:.1f} KiB'
            text+=f' · 堆叠后约 {size}'
        self.summary=note(text);layout.addWidget(self.summary)
        rows=[]
        for index,record in enumerate(report['files'],1):
            shape=' × '.join(map(str,record['shape'])) if record['shape'] is not None else '—'
            rows.append({'Z 层':index,'文件':record['name'],'尺寸':shape,'轴':record['axes'] or '—','类型':record['dtype'] or '—',
                         '通道':record['channels'],'检查':'一致' if record['status']=='ok' else '不一致',
                         '差异 / 错误':record['error']})
        self.model=StatisticsModel(self);self.model.set_rows(rows)
        self.table=QtWidgets.QTableView();self.table.setModel(self.model);self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False);self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setDefaultSectionSize(76)
        self.table.horizontalHeader().setStretchLastSection(True)
        for column, width in enumerate((60, 185, 110, 60, 84, 64)):
            self.table.setColumnWidth(column, width)
        if rows:
            self.table.setColumnHidden(7,True)
            self.table.setColumnHidden(6,compatible)
        layout.addWidget(self.table,1)
        empty=note('当前文件夹中没有可导入的单层图像。请返回选择包含图像序列的文件夹。');empty.setAlignment(QtCore.Qt.AlignCenter);empty.setVisible(not n)
        layout.addWidget(empty);self.table.setVisible(bool(n))
        self.details=QtWidgets.QPlainTextEdit();self.details.setReadOnly(True)
        self.details.setMaximumHeight(78);self.details.setMinimumHeight(55)
        self.details.setVisible(bool(report['errors']))
        self.details.setPlaceholderText('选择表中一行查看完整差异。')
        def show_detail(current,previous=QtCore.QModelIndex()):
            if current.isValid():
                record=rows[current.row()]
                self.details.setPlainText(record['文件']+'\n'+record['差异 / 错误'].replace('expected','应为').replace('actual','实际'))
        self.table.selectionModel().currentRowChanged.connect(show_detail)
        layout.addWidget(self.details)
        first_error=next((i for i,record in enumerate(report['files']) if record['error']),None)
        if first_error is not None:self.table.setCurrentIndex(self.model.index(first_error,0))
        guidance=f'按表中的 Z 层顺序堆叠。忽略 {report["ignored_files"]} 个非图像文件。'
        if not compatible:guidance+='\n请调整表中标出的文件后重新检查。多页体数据请用“打开体数据”单独载入。'
        if not n:guidance+='\n'+'\n'.join(report['errors'])
        hint=note(guidance)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        footer=QtWidgets.QHBoxLayout();footer.addStretch()
        self.import_button=QtWidgets.QPushButton('加入体积列表' if append else '导入图像序列');self.import_button.setProperty('role','primary')
        self.import_button.setEnabled(compatible);self.import_button.clicked.connect(self.accept);footer.addWidget(self.import_button)
        close=QtWidgets.QPushButton('取消');close.clicked.connect(self.reject);footer.addWidget(close)
        layout.addLayout(footer)
        screen=parent.screen() if parent else QtWidgets.QApplication.primaryScreen()
        if screen:self.resize(min(900,screen.availableGeometry().width()-32),min(570,screen.availableGeometry().height()-64))
