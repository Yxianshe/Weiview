"""A themed, finite-value histogram, separate from the source table."""
from pathlib import Path
import numpy as np
from PyQt5 import QtWidgets
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from weiview.app.theme import TOKENS, FONT_FAMILY, theme_events
from weiview.app.widgets import heading, note
from weiview.app.screen_layout import fit_dialog_size


class StatisticsPlotDialog(QtWidgets.QDialog):
    def __init__(self,rows,key,parent=None):
        super().__init__(parent);self.key=key;self.setWindowTitle('统计分布 · '+key);self.resize(780,540)
        self.values=np.array([r[key] for r in rows if isinstance(r.get(key),(int,float,np.number))],float)
        finite=self.values[np.isfinite(self.values)]
        layout=QtWidgets.QVBoxLayout(self);layout.addWidget(heading('统计分布 · '+key))
        layout.addWidget(note(f'有效数值 {len(finite):,} 条 · 非有限值 {len(self.values)-len(finite):,} 条未参与绘图'))
        self.figure=Figure(layout='constrained');self.canvas=FigureCanvasQTAgg(self.figure);self.axes=self.figure.add_subplot(111)
        _,_,self.bars=self.axes.hist(finite,bins=min(40,max(5,int(np.sqrt(len(finite))))))
        self.axes.set_xlabel(key,fontfamily=FONT_FAMILY,fontsize=10);self.axes.set_ylabel('数量',fontfamily=FONT_FAMILY,fontsize=10)
        layout.addWidget(self.canvas,1);self.status=note('');layout.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();self.save_button=QtWidgets.QPushButton('导出图表 PNG / SVG…');self.save_button.clicked.connect(self.export);footer.addWidget(self.save_button);footer.addStretch()
        close=QtWidgets.QPushButton('关闭');close.clicked.connect(self.accept);footer.addWidget(close);layout.addLayout(footer)
        theme_events().changed.connect(self.refresh_theme);self.refresh_theme();fit_dialog_size(self)

    def refresh_theme(self):
        self.figure.set_facecolor(TOKENS['panel']);self.axes.set_facecolor(TOKENS['panel'])
        for label in (self.axes.xaxis.label,self.axes.yaxis.label):label.set_color(TOKENS['text'])
        self.axes.tick_params(colors=TOKENS['muted'],labelsize=9)
        for spine in self.axes.spines.values():spine.set_color(TOKENS['border_high'])
        for bar in self.bars:bar.set_facecolor(TOKENS['accent']);bar.set_edgecolor(TOKENS['panel'])
        self.canvas.draw_idle()

    def save_to(self,path):self.figure.savefig(path,dpi=300,facecolor=self.figure.get_facecolor())

    def export(self):
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'导出统计图',str(Path.cwd()/'results'/(self.key+'.png')),'PNG (*.png);;SVG (*.svg)')
        if path:
            try:self.save_to(path);self.status.setText('已导出：'+path)
            except (OSError,ValueError) as exc:self.status.setText('导出未完成：'+str(exc))
