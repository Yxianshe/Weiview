"""Shared visual hierarchy for data-library and result pages."""
from PyQt5 import QtWidgets


class PageHeader(QtWidgets.QFrame):
    def __init__(self,title,subtitle,eyebrow='',parent=None):
        super().__init__(parent);self.setObjectName('PageHeader');self.setMinimumWidth(0)
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(18,15,18,15);layout.setSpacing(5)
        if eyebrow:
            label=QtWidgets.QLabel(eyebrow);label.setProperty('eyebrow',True);layout.addWidget(label)
        self.title=QtWidgets.QLabel(title);self.title.setProperty('pageTitle',True);layout.addWidget(self.title)
        self.subtitle=QtWidgets.QLabel(subtitle);self.subtitle.setProperty('pageSubtitle',True)
        self.subtitle.setWordWrap(True);self.subtitle.setMinimumWidth(0);layout.addWidget(self.subtitle)
