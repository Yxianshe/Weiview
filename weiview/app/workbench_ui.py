"""Shared visual hierarchy for data-library and result pages."""
import numpy as np
from PyQt5 import QtWidgets


def update_voxel_readout(label, sections):
    """Show raw samples at the displayed crosshair, independent of LUT and gamma."""
    ds = sections.dataset
    if ds is None:
        label.setText('')
        return
    x, y, z = sections.indices
    address = z, y, x
    point = f'XYZ  {x+1}, {y+1}, {z+1}'
    details = [f'{point}   ·   T {sections.t+1}（从 1 开始）']
    values = []
    scalar = sections.scalar_provider

    def add(name, value, unit=''):
        short = f'{value:.5g}' if isinstance(value, np.floating) else str(value)
        values.append(f'{name} {short} {unit}'.rstrip())
        details.append(f'{name}  {value} {unit}'.rstrip())

    if scalar and scalar.matches():
        data = scalar.controller.data
        result = scalar.controller.result
        config = result['config']
        intensity = data['intensity'][address]
        lifetime = data['lifetime'][address]
        add('强度', intensity)
        name = config['value_name']
        add('寿命' if name.lower() == 'lifetime' else name, lifetime, config['value_unit'])
        start, stop = config['z_range']
        exclusion = result['exclusion']
        if not start <= z < stop:
            values.insert(0, 'Z 范围外')
        elif exclusion and any(a <= z < b and mask[y,x] for a,b,mask in exclusion.planes):
            values.insert(0, '已遮罩')
        elif not (np.isfinite(intensity) and np.isfinite(lifetime)):
            values.insert(0, '非有限值')
        elif intensity <= config['threshold'] or (config['positive_only'] and lifetime <= 0):
            values.insert(0, '已过滤')
    else:
        for c in sections.channel_ids:
            if sections.states[c].get('visible', True):
                add(f'C{c+1}', ds.data[sections.t,c,z,y,x])
    summary = '  ·  '.join(values) or '通道隐藏'
    compact = summary.replace('  ·  ', ' · ').replace('强度 ', 'I ').replace('寿命 ', 'τ ')
    label.setText(f'{point}    ·    {summary}', compact=(summary, compact, '体素读数…'))
    label.setToolTip('十字线处的原始体素值，未经显示变换\n' + '\n'.join(details))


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
