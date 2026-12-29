"""统计分布图 / histogram of the current table selection."""
import numpy as np
from PyQt5 import QtWidgets

from weiview.app.widgets import heading, note
from weiview.app.screen_layout import fit_dialog_size
from weiview.measurements.vantage_plot import VantagePlot
from weiview.measurements.vantage_export import ChartExport, chart_menu


class StatisticsPlotDialog(QtWidgets.QDialog):
    def __init__(self, rows, key, parent=None):
        super().__init__(parent)
        self.key = key
        self.setWindowTitle('统计分布 / ' + key)
        self.resize(780, 540)
        self.values = np.array([r[key] for r in rows if isinstance(r.get(key), (int, float, np.number))], float)
        count = np.count_nonzero(np.isfinite(self.values))
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(heading(self.windowTitle()))
        self.plot = VantagePlot(self)
        self.plot.set_data('histogram', rows, x=key, bins=min(40, max(5, int(np.sqrt(count)))))
        self.figure, self.canvas, self.axes = self.plot.figure, self.plot.canvas, self.plot.axes
        self.bars = self.axes.patches
        if self.axes.get_legend():
            self.axes.get_legend().remove()
        layout.addWidget(self.plot, 1)
        self.status = note('')
        layout.addWidget(self.status)
        footer = QtWidgets.QHBoxLayout()
        self.save_button = QtWidgets.QPushButton('导出图表…')
        self.save_button.setEnabled(bool(self.plot.displayed_count))
        chart_menu(self.save_button, self.export)
        footer.addWidget(self.save_button)
        footer.addStretch()
        close = QtWidgets.QPushButton('关闭')
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)
        fit_dialog_size(self)

    def message(self, text):
        self.status.setText(text)
        self.status.setToolTip(text)

    def save_to(self, path):
        self.plot.save_to(path)

    def export(self, mode='screen'):
        ChartExport(self, self.plot, name=self.key).run(mode)
