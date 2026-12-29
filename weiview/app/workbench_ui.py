"""Shared visual hierarchy for data-library and result pages."""
from PyQt5 import QtWidgets


def section_navigation(split, scroll, labels):
    """Link a fixed row of section shortcuts to the actual parameter groups."""
    content = scroll.widget()
    groups = [content.layout().itemAt(i).widget() for i in range(content.layout().count())]
    groups = [g for g in groups if isinstance(g, QtWidgets.QGroupBox)]
    panel = QtWidgets.QWidget()
    panel.setMaximumWidth(scroll.maximumWidth())
    panel.setMinimumWidth(scroll.minimumWidth())
    stack = QtWidgets.QVBoxLayout(panel)
    stack.setContentsMargins(0, 0, 0, 0)
    stack.setSpacing(3)
    row = QtWidgets.QHBoxLayout()
    row.setSpacing(2)
    stack.addLayout(row)
    stack.addWidget(scroll, 1)
    for group, label in zip(groups, labels):
        button = QtWidgets.QToolButton()
        button.setText(label)
        button.setAccessibleName(group.title())
        button.setToolTip('跳到' + group.title())
        button.setProperty('sectionLink', True)
        button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        button.clicked.connect(lambda _, target=group: scroll.verticalScrollBar().setValue(target.y()))
        row.addWidget(button)
    split.addWidget(panel)
    split.setCollapsible(split.indexOf(panel), False)
    return panel


class PageHeader(QtWidgets.QFrame):
    def __init__(self,title,subtitle,eyebrow='',parent=None):
        super().__init__(parent);self.setObjectName('PageHeader');self.setMinimumWidth(0)
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(18,15,18,15);layout.setSpacing(5)
        if eyebrow:
            label=QtWidgets.QLabel(eyebrow);label.setProperty('eyebrow',True);layout.addWidget(label)
        self.title=QtWidgets.QLabel(title);self.title.setProperty('pageTitle',True);layout.addWidget(self.title)
        self.subtitle=QtWidgets.QLabel(subtitle);self.subtitle.setProperty('pageSubtitle',True)
        self.subtitle.setWordWrap(True);self.subtitle.setMinimumWidth(0);layout.addWidget(self.subtitle)
