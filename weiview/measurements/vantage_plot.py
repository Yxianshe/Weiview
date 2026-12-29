"""Vantage 统计图与出版绘制 / read-only QtAgg views and print rendering."""
from copy import deepcopy
from numbers import Integral, Real
from pathlib import Path
import unicodedata

import numpy as np
from PyQt5 import QtCore, QtWidgets
from matplotlib import rc_context
from matplotlib.backend_bases import MouseButton
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from weiview.app.theme import FONT_FAMILY, TOKENS, theme_events
from weiview.measurements.vantage_workflow import field_title


_MODES = {'histogram', 'box', 'scatter', 'time', 'scatter3d'}
_TITLES = dict(histogram='数值分布', box='分组箱线图', scatter='二维散点',
               time='时间变化', scatter3d='三维散点', spatial='空间距离分布')
_LENGTH = {'x', 'y', 'z', 'radius', 'diameter', 'length', 'distance', 'displacement',
           'displacement_x', 'displacement_y', 'displacement_z',
           'step_distance', 'mean_radius', 'min_radius', 'max_radius'}
_VOLUME = {'volume', 'tube_volume'}
_SERIES = ('#21918c', '#3b528b', '#b5de2b', '#440154', '#5ec962', '#31688e')
_PAPER = dict(text='#161b22', panel='#ffffff', muted='#344150', border_high='#88939e')


def _number(value):
    return (not isinstance(value, (bool, np.bool_)) and isinstance(value, Real)
            and np.isfinite(value))


def _column(rows, key):
    # Finite checks run once on the complete NumPy column inside set_data.
    return np.fromiter((v if type(v) in (int, float) or _number(v) else np.nan
                        for v in (row.get(key) for row in rows)), dtype=float, count=len(rows))


def _unit(rows):
    units = list(dict.fromkeys(str(row['_v_unit']) for row in rows if row.get('_v_unit')))
    return ('混合单位：' + '/'.join(units)) if len(units) > 1 else (units[0] if units else '')


def _label(key, unit, kinds=()):
    if not key:
        return ''
    if key == 'elapsed_frames':
        return 'elapsed_frames（帧）'
    display = field_title(key, kinds)
    if key == 'length':
        if kinds == {'tracks'}:
            return display
        if kinds not in ({'filament'}, {'filaments'}):
            return 'length (含义未确认)'
    if not unit:
        return display
    if key in _LENGTH:
        return f'{display} ({unit})'
    if key in _VOLUME:
        return f'{key} ({unit}³)'
    if key == 'area':
        return f'{key} ({unit}²)'
    if key == 'speed':
        return f'{key} ({unit}/帧)'
    return display


def _wrap_label(label, width):
    """Wrap by display width, counting CJK glyphs as two Latin columns."""
    lines, line, used = [], '', 0
    for char in label:
        advance = 2 if unicodedata.east_asian_width(char) in ('W', 'F') else 1
        if line and used + advance > width:
            lines.append(line); line, used = '', 0
        line += char
        used += advance
    return '\n'.join(lines + [line])


def _groups(rows, indices):
    groups = {}
    for i in indices:
        name = str(rows[i].get('_v_group') or '未分组')
        groups.setdefault(name, []).append(i)
    return groups


def _style_text(figure, palette, size):
    for text in figure.findobj(Text):
        text.set_fontfamily(FONT_FAMILY)
        text.set_color(palette['text'])
        if text is not figure.axes[0].title and text.get_gid() != 'vantage-title':
            text.set_fontsize(size)


def _style_chart(figure, palette, size):
    """只变更轴、文字和底色，保留数据系列、色阶和中位线。"""
    figure.set_facecolor(palette['panel'])
    for axes in figure.axes:
        axes.set_facecolor(palette['panel'])
        axes.tick_params(colors=palette['muted'], labelsize=size)
        for spine in axes.spines.values():
            spine.set_color(palette['border_high'])
        if hasattr(axes, 'zaxis'):
            for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
                axis.set_pane_color(figure.get_facecolor())
                axis._axinfo['grid']['color'] = palette['border_high']
                axis.line.set_color(palette['border_high'])
        legend = axes.get_legend()
        if legend:
            legend.get_frame().set_facecolor(palette['panel'])
            legend.get_frame().set_edgecolor(palette['border_high'])
            for text in legend.get_texts():
                text.set_text(_wrap_label(text.get_text().replace('\n', ''), 32))
        for line in axes.lines:
            if (line.get_gid() or '').startswith('vantage-box-outline-'):
                line.set_color(palette['text'])
                line.set_markeredgecolor(palette['text'])
    _style_text(figure, palette, size)


class VantagePlot(QtWidgets.QWidget):
    """Five statistical views plus a CSR CDF, without source/host dependencies.

    ``pointPicked`` is emitted only by a local left-button canvas event in a
    scatter view, with the index in the rows passed to the most recent setter.
    ``valid_count`` counts complete finite rows before the 50,000 point cap.
    """

    pointPicked = QtCore.pyqtSignal(int)
    SCATTER_CAP = 50000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setAccessibleName('Vantage 科学图表')
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.status)
        self._axis_labels = {}
        self.canvas.mpl_connect('button_press_event', self._on_press)
        self.canvas.mpl_connect('resize_event', self._on_resize)
        theme_events().changed.connect(self.refresh_theme)
        self.clear()

    def _reset(self, mode=None):
        self.figure.clear()
        self.figure.set_layout_engine('none' if mode == 'scatter3d' else 'constrained')
        self.axes = self.figure.add_subplot(111, projection='3d' if mode == 'scatter3d' else None)
        self._mode = mode
        self._kinds = set()
        self._axis_labels = {}
        self._external_x_label = None
        self._group_ticklabels = ()
        self.canvas.setToolTip('')
        self._pick_points = np.empty((0, 2))
        self.table_axes = None
        self.displayed_indices = np.empty(0, dtype=np.intp)
        self.valid_count = self.displayed_count = 0
        self.trajectory_count = 0

    def clear(self):
        """Clear artists, mappings and counters, retaining figure/canvas identity."""
        self._reset()
        self._empty('暂无可绘制数据')
        self.status.setText('有效 0 · 显示 0')
        self.refresh_theme()

    def _empty(self, message):
        self.axes.set_axis_off()
        text = self.axes.text2D if self._mode == 'scatter3d' else self.axes.text
        text(.5, .5, message, ha='center', va='center', transform=self.axes.transAxes)

    def _labels(self, **labels):
        self._axis_labels = labels
        self.canvas.setToolTip('\n'.join(labels.values()))
        self._on_resize()

    def _on_resize(self, event=None):
        compact = self.width() < 560
        width = 20 if compact else 34
        if self._mode == 'scatter3d':
            # Projected 3D labels are unstable inputs to constrained_layout's
            # repeated solve. Reserve explicit space for labels and colorbar.
            self.axes.set_position((.02, .14, .79, .81))
            self.axes.set_box_aspect(None, zoom=.85 if compact else .90)
            self.axes.xaxis.set_rotate_label(False)
            self.axes.xaxis.label.set_rotation(0)
            width = 18 if compact else 30
        else:
            self.figure.get_layout_engine().set(rect=(0, 0, 1, 1))
        for axis, label in self._axis_labels.items():
            wrapped = _wrap_label(label, width)
            getattr(self.axes, 'set_' + axis + 'label')(wrapped,
                                                       labelpad=9 if axis == 'z' else 5)
            if axis == 'x' and self._mode == 'scatter3d':
                # Axes3D does not reserve space for a multiline projected label.
                external = '\n' in wrapped
                self.axes.xaxis.label.set_visible(not external)
                if external and self._external_x_label is None:
                    self._external_x_label = self.figure.text(.44, .025, wrapped, ha='center',
                                                              va='bottom', in_layout=False)
                    self._external_x_label.set_gid('vantage-external-x-label')
                if self._external_x_label is not None:
                    self._external_x_label.set_text(wrapped)
                    self._external_x_label.set_visible(external)
        if self._group_ticklabels:
            self.axes.set_xticklabels([_wrap_label(name, 16 if compact else 24)
                                       for name in self._group_ticklabels])
        _style_text(self.figure, TOKENS, 8 if compact else 9)
        if self._mode == 'scatter3d' and len(self.figure.axes) > 1:
            # Intensity ticks may need much more room than normalized values.
            # Measure the actual label/ticks at this DPI, rather than reserving
            # a fixed fraction that clips at compact sizes or higher scaling.
            color_axes = self.figure.axes[1]
            color_axes.set_position((.86, .21, .025, .64))
            bounds = color_axes.get_tightbbox(self.canvas.get_renderer())
            margin = 6 * self.figure.dpi / 72
            shift = max(0., bounds.x1 - self.figure.bbox.x1 + margin) / self.figure.bbox.width
            color_axes.set_position((.86-shift, .21, .025, .64))
            self.axes.set_position((.02, .14, max(.25, .79-shift), .81))
        self.canvas.draw_idle()

    def _report(self, total, extra=''):
        self.status.setText(f'有效 {self.valid_count:,} / {total:,} · 过滤 {total-self.valid_count:,}'
                            f' · 显示 {self.displayed_count:,}' + (' · ' + extra if extra else ''))

    def set_data(self, mode, rows, *, x=None, y=None, z=None, color=None, size=None, bins=32,
                 track_lines=False, table_context=None):
        """Render canonical rows; scalar fields must be finite real numbers.

        Histogram/box use x; scatter uses x/y[/z]. Time accepts already reduced
        rows, defaults to _v_frame/value, displays frame+1, and breaks gaps.
        Selected color/size fields participate in scatter's complete-row filter.
        A single-source table may supply (unit, kind) without duplicating record
        dictionaries. Its full XY columns remain available for selection marks.
        """
        if mode not in _MODES:
            raise ValueError('Unknown Vantage plot mode: ' + str(mode))
        if not isinstance(track_lines,(bool,np.bool_)):
            raise ValueError('track_lines must be a boolean')
        if mode == 'histogram' and (isinstance(bins, (bool, np.bool_))
                                   or not isinstance(bins, Integral) or bins < 1):
            raise ValueError('bins must be a positive integer')
        rows = list(rows)
        if mode == 'time':
            x, y = x or '_v_frame', y or 'value'
        keys = [x] if mode in ('histogram', 'box') else [x, y]
        if mode == 'scatter3d':
            keys.append(z)
        if mode in ('scatter', 'scatter3d'):
            keys.extend(key for key in (color, size) if key is not None)
        self._reset(mode)
        if any(key is None for key in keys):
            self._empty('请选择绘图字段')
            self._report(len(rows))
            self.refresh_theme()
            return
        columns = {key: _column(rows, key) for key in dict.fromkeys(keys)}
        valid = np.ones(len(rows), dtype=bool)
        for values in columns.values():
            valid &= np.isfinite(values)
        if mode == 'time':
            frames = columns[x]
            valid &= (frames >= 0) & (frames == np.floor(frames))
        indices = np.flatnonzero(valid)
        self.valid_count = self.displayed_count = len(indices)
        if table_context is None:
            unit = _unit(rows)
            self._kinds = {str(row.get('_v_kind', '')).lower() for row in rows}
        else:
            unit, kind = table_context
            self._kinds = {kind}
            if mode == 'scatter':
                self.table_axes = columns[x], columns[y]
        extra = '混合单位，原值未换算' if unit.startswith('混合单位') else ''
        if not len(indices):
            self._empty('无完整有限数值')
        else:
            if mode == 'scatter3d':
                self.figure.suptitle(_TITLES[mode], fontsize=11, y=.985, va='top').set_gid('vantage-title')
            else:
                self.axes.set_title(_TITLES[mode], fontsize=11, pad=10)
            if mode == 'histogram':
                edges = np.histogram_bin_edges(columns[x][indices], bins=int(bins))
                groups = _groups(rows, indices) if table_context is None else {'未分组': indices}
                for n, (group, members) in enumerate(groups.items()):
                    self.axes.hist(columns[x][members], bins=edges, label=group, alpha=.72,
                                   color=_SERIES[n % len(_SERIES)], edgecolor='none')
                self._labels(x=_label(x, unit, self._kinds), y='数量')
                self.axes.yaxis.set_major_locator(MaxNLocator(integer=True))
                self.axes.legend()
            elif mode == 'box':
                groups = _groups(rows, indices)
                self._group_ticklabels = tuple(groups)
                box = self.axes.boxplot([columns[x][members] for members in groups.values()],
                                        patch_artist=True)
                self.axes.set_xticks(range(1, len(groups)+1), list(groups))
                for n, patch in enumerate(box['boxes']):
                    patch.set_facecolor(_SERIES[n % len(_SERIES)])
                    patch.set_alpha(.65)
                for line in box['medians']:
                    line.set_gid('vantage-median')
                    line.set_color('#d48b00')
                # Neutral box outlines are appearance; group fill and medians are data.
                for index, line in enumerate(box['whiskers'] + box['caps'] + box['fliers']):
                    line.set_gid(f'vantage-box-outline-{index}')
                self._labels(x='来源分组', y=_label(x, unit, self._kinds))
            elif mode == 'time':
                self._time(rows, indices, columns[x], columns[y])
                self.axes.xaxis.set_major_locator(MaxNLocator(integer=True))
                self._labels(x='时间 T（从 1 开始）', y=_label(y, unit, self._kinds))
                extra = '；'.join(filter(None, [extra, '误差带：描述性 SD（非置信区间）'
                                               if any(_number(rows[i].get('sd')) for i in indices) else '']))
            else:
                self._scatter(mode, rows, indices, columns, x, y, z, color, size, unit, track_lines)
                if len(indices) > self.SCATTER_CAP:
                    extra = '；'.join(filter(None, [extra, '确定性显示抽样，统计使用全量']))
        if track_lines and mode in ('scatter','scatter3d'):
            extra = '；'.join(filter(None,[extra,f'连续连接 {self.trajectory_count:,}（缺帧或未显示点不连）']))
        self._report(len(rows), extra)
        self.refresh_theme()

    def _scatter(self, mode, rows, indices, columns, x, y, z, color, size, unit, track_lines):
        sample = np.linspace(0, len(indices)-1, min(len(indices), self.SCATTER_CAP), dtype=np.intp)
        self.displayed_indices = indices[sample]
        self.displayed_count = len(sample)
        fields = [x, y, z] if mode == 'scatter3d' else [x, y]
        self._pick_points = np.column_stack([columns[key][self.displayed_indices] for key in fields])
        kwargs = dict(s=30, alpha=.85, edgecolors='none')
        if mode == 'scatter3d':
            kwargs['depthshade'] = False  # Preserve scalar colors across depth and theme.
        if color:
            full = columns[color][indices]
            lo, hi = float(full.min()), float(full.max())
            if lo == hi:
                delta = abs(lo)*.05 or .5
                lo, hi = lo-delta, hi+delta
            kwargs.update(c=columns[color][self.displayed_indices], cmap='viridis', norm=Normalize(lo, hi))
        elif self.table_axes is not None and not track_lines:
            # A uniform, zero-width edge lets Agg reuse one marker at all positions.
            kwargs.update(color=_SERIES[0], edgecolors='face', linewidths=0)
        else:
            groups = list(_groups(rows, indices))
            palette = {group: _SERIES[i % len(_SERIES)] for i, group in enumerate(groups)}
            kwargs['c'] = [palette[str(rows[i].get('_v_group') or '未分组')] for i in self.displayed_indices]
        handles = []
        if size:
            full = columns[size][indices]
            lo, hi = float(full.min()), float(full.max())
            scaled = np.full(len(sample), .5) if hi == lo else (
                columns[size][self.displayed_indices]-lo)/(hi-lo)
            kwargs['s'] = 18 + 92*scaled
            for value, fraction in ((lo, 0.), (hi, 1.)) if hi != lo else ((lo, .5),):
                handles.append(Line2D([], [], linestyle='', marker='o', color='#21918c',
                                      markersize=np.sqrt(18+92*fraction),
                                      label=f'{_label(size, unit, self._kinds)} = {value:.4g}'))
        collection = self.axes.scatter(*self._pick_points.T, **kwargs)
        if track_lines:
            self._trajectory_lines(rows, columns, fields, collection, color, None if color else palette)
        if color:
            if mode == 'scatter3d':
                bar = self.figure.colorbar(collection, cax=self.figure.add_axes((.86, .21, .025, .64)))
            else:
                bar = self.figure.colorbar(collection, ax=self.axes, shrink=.77, pad=.03)
            bar.set_label(_wrap_label(_label(color, unit, self._kinds), 30))
            if np.ptp(columns[color][indices]) == 0:
                bar.set_ticks([columns[color][indices[0]]])
        elif self.table_axes is None:
            handles[:0] = [Line2D([], [], linestyle='', marker='o', color=c, label=name)
                           for name, c in palette.items()]
        if handles:
            self.axes.legend(handles=handles, loc='upper left', fontsize=8)
        self._labels(**{axis: _label(key, unit, self._kinds) for axis, key in zip('xyz', fields)})
        # The displayed sample must not set or conceal the full numeric range.
        for axis, key in zip('xyz', fields):
            values = columns[key][indices]
            lo, hi = float(values.min()), float(values.max())
            pad = (hi-lo)*.05 if hi != lo else (abs(lo)*.05 or .5)
            getattr(self.axes, 'set_' + axis + 'lim')(lo-pad, hi+pad)

    def _trajectory_lines(self, rows, columns, fields, points, color, palette):
        groups={}
        for i in self.displayed_indices:
            row=rows[i];frame=row.get('_v_frame');source=row.get('_v_source');tid=row.get('track_id')
            if row.get('_v_kind')!='tracks' or row.get('_v_level')!='observation':continue
            if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,Integral) for v in (frame,source,tid)):continue
            groups.setdefault((source,tid),[]).append((frame,int(i)))
        pairs=[]
        for group in groups.values():
            group.sort()
            pairs.extend((a,b) for (first,a),(last,b) in zip(group,group[1:]) if last==first+1)
        if not pairs:return
        links=np.asarray(pairs,dtype=np.intp)
        segments=np.stack([columns[key][links] for key in fields],axis=-1)
        colors=points.to_rgba(columns[color][links[:,0]]) if color else [palette[str(rows[a].get('_v_group') or '未分组')] for a,b in pairs]
        artist=(Line3DCollection if len(fields)==3 else LineCollection)(segments,colors=colors,linewidths=.8,alpha=.4)
        if len(fields)==3:self.axes.add_collection3d(artist)
        else:self.axes.add_collection(artist)
        self.trajectory_count=len(pairs)

    def _time(self, rows, indices, frames, values):
        groups = {}
        for i in indices:
            row = rows[i]
            track = row.get('track_id')
            if track is None and row.get('_v_level') == 'observation':
                track = row.get('_v_id')
            key = (str(row.get('_v_group') or '未分组'), row.get('_v_source') if track is not None else None, track)
            groups.setdefault(key, []).append(i)
        for n, ((name, source, track), members) in enumerate(groups.items()):
            members.sort(key=lambda i: frames[i])
            xx, yy, sd = [], [], []
            previous = None
            for i in members:
                frame = frames[i]
                # Duplicate T is also a break: do not invent an aggregation.
                if previous is not None and frame-previous != 1:
                    xx.append(np.nan); yy.append(np.nan); sd.append(np.nan)
                xx.append(frame+1); yy.append(values[i])
                error = rows[i].get('sd')
                sd.append(float(error) if _number(error) and error >= 0 else np.nan)
                previous = frame
            line_color = _SERIES[n % len(_SERIES)]
            label = name if track is None else f'{name} · source {source} · track {track}'
            self.axes.plot(xx, yy, 'o-', color=line_color, label=label, markersize=4)
            if np.isfinite(sd).any():
                yy, sd = np.asarray(yy), np.asarray(sd)
                self.axes.fill_between(xx, yy-sd, yy+sd, color=line_color, alpha=.18)
        self.axes.legend(fontsize=8)

    def set_spatial(self, result):
        """Plot CSR observed/reference CDF and its explicitly pointwise envelope."""
        if result is None:
            self.clear()
            return
        radii, observed, mean, lower, upper = [np.asarray(result[key], dtype=float) for key in
            ('radii', 'observed_cdf', 'mean_cdf', 'lower_cdf', 'upper_cdf')]
        if (radii.ndim != 1 or not len(radii) or any(a.shape != radii.shape for a in (observed, mean, lower, upper))
                or not all(np.isfinite(a).all() for a in (radii, observed, mean, lower, upper))):
            raise ValueError('Spatial CDF arrays must be nonempty, finite, aligned 1D arrays')
        self._reset('spatial')
        self.valid_count = self.displayed_count = int(result['n_points'])
        self.axes.plot(radii, observed, color=_SERIES[0], label='观察 CDF')
        self.axes.plot(radii, mean, '--', color=_SERIES[1], label='CSR 均值 CDF')
        self.axes.fill_between(radii, lower, upper, color=_SERIES[1], alpha=.18, label='95% 点态包络（非全局）')
        unit = result.get('length_unit') or result.get('unit') or result.get('_v_unit', '')
        self._labels(x=_label('distance', unit), y='累积分布 CDF')
        self.axes.set_ylim(0, 1)
        self.axes.set_title(_TITLES['spatial'], fontsize=11)
        self.axes.legend(fontsize=8)
        self._report(self.valid_count, f"窗口外排除 {result.get('outside_count', 0)} · "
                     f"模拟 {result.get('simulations', '—')} · seed {result.get('seed', '—')} · 95% 点态包络")
        self.refresh_theme()

    def _on_press(self, event):
        if (self._mode not in ('scatter', 'scatter3d') or event.inaxes is not self.axes
                or event.button != MouseButton.LEFT or event.guiEvent is None
                or not self.displayed_count):
            return
        points = self._pick_points
        if self._mode == 'scatter3d':
            xp, yp, _ = proj3d.proj_transform(*points.T, self.axes.get_proj())
            points = np.column_stack((xp, yp))
        pixels = self.axes.transData.transform(points)
        distance = np.sum((pixels - (event.x, event.y))**2, axis=1)
        nearest = int(np.argmin(distance))
        if distance[nearest] <= (8*self.canvas.device_pixel_ratio)**2:
            self.pointPicked.emit(int(self.displayed_indices[nearest]))

    def refresh_theme(self):
        """Restyle existing artists even while hidden; never rebuild scientific data."""
        _style_chart(self.figure, TOKENS, 8 if self.width() < 560 else 9)
        self.canvas.draw_idle()

    def _paper_figure(self, width, height, transparent=False):
        """复制当前图元和相机，在独立画布上重排，保持主视图和点选索引不变。"""
        figure = deepcopy(self.figure)
        FigureCanvasAgg(figure)
        dpi = min(width / 6, height / 4)
        figure.set_dpi(dpi)
        # Agg 将边界向下取整，避免除乘舍入导致丢失一列像素。
        figure.set_size_inches(np.nextafter(np.array([width, height]) / dpi, np.inf), forward=False)
        _style_chart(figure, _PAPER, 9)
        if transparent:
            figure.patch.set_alpha(0)
            for axes in figure.axes:
                axes.patch.set_alpha(0)
        return figure

    def paper_pixels(self, width, height, transparent=False):
        """按目标像素重新绘制，返回连续 H×W×3/4 uint8 数组。"""
        canvas = self._paper_figure(width, height, transparent).canvas
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[..., :4 if transparent else 3].copy()

    def save_to(self, path, *, paper=False):
        """保存印刷用白底矢量图，或按原屏幕主题保存 PNG / SVG。"""
        path = Path(path)
        if paper:
            if path.suffix.lower() not in ('.svg', '.pdf'):
                raise ValueError('请使用 SVG 或 PDF 格式。')
            with rc_context({'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
                self._paper_figure(1800, 1200).savefig(path, dpi=300, facecolor='white')
            return
        if path.suffix.lower() not in ('.png', '.svg'):
            raise ValueError('VantagePlot supports PNG and SVG export')
        self.refresh_theme()
        self.canvas.draw()
        engine = self.figure.get_layout_engine()
        # Preserve the on-screen layout across 300-dpi Agg and SVG renderers.
        # In particular, Axes3D label extents must not leak into the next solve.
        self.figure.set_layout_engine('none')
        try:
            self.figure.savefig(path, dpi=300, facecolor=self.figure.get_facecolor())
        finally:
            self.canvas.draw()
            self.figure.set_layout_engine(engine)
