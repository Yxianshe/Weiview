"""Read-only, sparse lineage timeline. Stable IDs never pass through a Qt int."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from math import ceil, floor, hypot, log10
from numbers import Integral
from typing import NamedTuple

from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.theme import TOKENS, theme_events
from weiview.tracking.tracking_graph import normalize_tracks


class _Node(NamedTuple):
    id: int
    frame: int
    track: int
    x: float
    y: float
    division: bool
    merge: bool = False


class _Link(NamedTuple):
    x1: float
    y1: float
    x2: float
    y2: float
    division: bool
    gap: bool
    merge: bool = False


def _projection(graph):
    """Iterative postorder: disjoint leaf spans keep sibling subtrees together."""
    segments = defaultdict(list)
    for row in graph['rows']:
        segments[row['track_id']].append(row)
    first = {tid: min(rows, key=lambda r: (r['frame'], r['id']))
             for tid, rows in segments.items()}
    network=graph['track_meta'].get('topology')=='overlap_network'
    spans, lanes, leaf = {}, {}, 0
    if network:
        groups=defaultdict(list)
        for tid,row in first.items():groups[row['lineage_id']].append(tid)
        start=lambda tid:(first[tid]['frame'],first[tid]['id'],tid)
        for tids in sorted(groups.values(),key=lambda tids:min(start(tid) for tid in tids)):
            for tid in sorted(tids,key=start):lanes[tid]=leaf;leaf+=1
            leaf+=1
    else:
        children = defaultdict(list)
        roots = []
        for tid, row in first.items():
            parent = row['parent_track_id']
            if parent is None:roots.append(tid)
            else:children[parent].append(tid)
        for tids in children.values():
            tids.sort(key=lambda tid: (first[tid]['frame'], first[tid]['id'], tid))
        for root in sorted(roots):
            stack = [(root, False)]
            while stack:
                tid, visited = stack.pop()
                daughters = children[tid]
                if daughters and not visited:
                    stack.append((tid, True))
                    stack.extend((child, False) for child in reversed(daughters))
                elif daughters:
                    spans[tid] = spans[daughters[0]][0], spans[daughters[-1]][1]
                    lanes[tid] = sum(spans[tid])/2
                else:
                    spans[tid] = leaf, leaf
                    lanes[tid] = leaf
                    leaf += 1
            leaf += 1
    origin = min((r['frame'] for r in graph['rows']), default=0)
    forks = {record['parent_observation_id'] for record in graph['lineage']}
    mergers=set()
    if network:
        outgoing=Counter(int(a) for a,_ in graph['edges'])
        incoming=Counter(int(b) for _,b in graph['edges'])
        forks={graph['rows'][i]['id'] for i,count in outgoing.items() if count>1}
        mergers={graph['rows'][i]['id'] for i,count in incoming.items() if count>1}
    nodes = {r['id']: _Node(int(r['id']), r['frame'], r['track_id'],
                           float((r['frame']-origin)*48), float(lanes[r['track_id']]*38),
                           r['id'] in forks,r['id'] in mergers) for r in graph['rows']}
    links = []
    rows = graph['rows']
    for a, b in graph['edges']:
        source, target = nodes[rows[a]['id']], nodes[rows[b]['id']]
        links.append(_Link(source.x, source.y, target.x, target.y,
                           source.division if network else source.track != target.track,
                           target.frame-source.frame > 1,target.merge))
    return nodes, links, origin


class _TimelineItem(QtWidgets.QGraphicsItem):
    """One scene item; sparse visibility queries precede all drawing."""
    def __init__(self, view):
        super().__init__()
        self.view = view
        self.bounds = QtCore.QRectF(0., 0., 320., 160.)
        self.setFlag(self.ItemUsesExtendedStyleOption)
        self.setAcceptedMouseButtons(QtCore.Qt.NoButton)

    def boundingRect(self):
        return QtCore.QRectF(self.bounds)

    def set_bounds(self, bounds):
        self.prepareGeometryChange()
        self.bounds = QtCore.QRectF(bounds)
        self.update()

    def paint(self, painter, option, widget=None):
        view = self.view
        transform = painter.worldTransform()
        scale = max(hypot(transform.m11(), transform.m12()), 1.e-12)
        exposed = option.exposedRect.adjusted(-10/scale, -10/scale, 10/scale, 10/scale)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        groups = defaultdict(list)
        for link in view._visible_links(exposed):
            groups[link.division, link.merge, link.gap].append(
                QtCore.QLineF(link.x1, link.y1, link.x2, link.y2))
        for (division, merge, gap), lines in groups.items():
            pen = QtGui.QPen(QtGui.QColor(TOKENS['science_interaction' if merge else 'brand' if division else 'muted']),
                             (2.4 if division or merge else 1.5)/scale)
            if gap:
                pen.setStyle(QtCore.Qt.DashLine)
            painter.setPen(pen)
            painter.drawLines(lines)
        groups.clear()
        selected = []
        for node in view._visible_nodes(exposed):
            point = QtCore.QPointF(node.x, node.y)
            key = 'science_interaction' if node.id in view._selected else (
                'brand' if node.division or node.merge else 'accent')
            groups[key].append(point)
            if node.id in view._selected:
                selected.append(point)
        for key, points in groups.items():
            # Scene-width / zoom yields logical-pixel widths; unlike cosmetic
            # pens, these also scale correctly on high-DPI paint devices.
            pen = QtGui.QPen(QtGui.QColor(TOKENS[key]), 9./scale)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            painter.setPen(pen)
            painter.drawPoints(points)
        pen = QtGui.QPen(QtGui.QColor(TOKENS['text']), 1.8/scale)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.NoBrush)
        for point in selected:
            painter.drawEllipse(point, 7/scale, 7/scale)


class TrackTimeline(QtWidgets.QGraphicsView):
    """Display associations without owning datasets, jobs, or host selection.

    ``observationPicked`` emits one exact Python int on a nearby left click.
    Hosts decide what that pick means; this view never edits the graph or
    changes its displayed selection in response to a click.
    """
    observationPicked = QtCore.pyqtSignal(object)
    _HEADER = 42
    _FOOTER = 24
    _HIT_RADIUS = 8.

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('TrackTimeline')
        self.setAccessibleName('Observation lineage timeline')
        self.setToolTip('滚轮缩放 · 左键/中键拖动平移 · F 适应')
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setTransformationAnchor(self.NoAnchor)
        self.setResizeAnchor(self.NoAnchor)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._nodes = {}
        self._lanes, self._lane_y = {}, []
        self._links, self._link_starts, self._link_ends = [], [], []
        self._selected = set()
        self._origin = 0
        self._current_frame = None
        self._press = None
        self._auto_fit = True
        self._data_rect = QtCore.QRectF(0., 0., 48., 38.)
        scene = QtWidgets.QGraphicsScene(self)
        self.setScene(scene)
        self._batch = _TimelineItem(self)
        scene.addItem(self._batch)
        theme_events().changed.connect(self._update_theme)
        self._update_theme()
        self.fit()

    def set_graph(self, graph, selected_ids=()):
        """Replace the owned projection atomically; legacy tracker input is accepted."""
        if graph is None:
            graph = dict(rows=[], points=[], edges=[])
        normalized = normalize_tracks(graph)
        nodes, links, origin = _projection(normalized)
        selected = {int(value) for value in selected_ids}
        lanes = defaultdict(list)
        for node in nodes.values():
            lanes[node.y].append(node)
        indexed = {}
        for y, values in lanes.items():
            values.sort(key=lambda n: (n.x, n.id))
            indexed[y] = [n.x for n in values], values
        links.sort(key=lambda link: (link.x1, link.x2, link.y1, link.y2))
        ends, furthest = [], float('-inf')
        for link in links:
            furthest = max(furthest, link.x2)
            ends.append(furthest)
        self._nodes, self._origin, self._selected = nodes, origin, selected
        self._lanes, self._lane_y = indexed, sorted(indexed)
        self._links = links
        self._link_starts, self._link_ends = [link.x1 for link in links], ends
        if nodes:
            xs, ys = [n.x for n in nodes.values()], [n.y for n in nodes.values()]
            self._data_rect = QtCore.QRectF(min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys))
        else:
            self._data_rect = QtCore.QRectF(0., 0., 48., 38.)
        self._batch.set_bounds(self._data_rect.adjusted(-48., -38., 48., 38.))
        self._press = None
        self.fit()

    def set_selected_ids(self, ids):
        self._selected = {int(value) for value in ids}
        self.viewport().update()

    def set_current_frame(self, frame):
        """Show zero-based time, including missing frames; None hides the cursor."""
        if frame is not None:
            if isinstance(frame, bool) or not isinstance(frame, Integral) or frame < 0:
                raise ValueError('frame must be a nonnegative integer or None')
            frame = int(frame)
        self._current_frame = frame
        self.viewport().update()

    def observation_position(self, observation_id):
        """Return a detached scene QPointF for a stable ID; unknown IDs raise KeyError."""
        node = self._nodes[observation_id]
        return QtCore.QPointF(node.x, node.y)

    def fit(self):
        """Fit all observations below the fixed header; resumes fit on resize."""
        rect = QtCore.QRectF(self._data_rect)
        width, height = max(rect.width(), 48.), max(rect.height(), 38.)
        rect.setSize(QtCore.QSizeF(width, height))
        rect.moveCenter(self._data_rect.center())
        scale = min(max(1., self.viewport().width()-48)/width,
                    max(1., self.viewport().height()-self._HEADER-self._FOOTER-32)/height)
        target = rect.adjusted(-24/scale, -(self._HEADER+16)/scale,
                                24/scale, (self._FOOTER+16)/scale)
        # Extra navigation margin allows panning a fitted/small graph as well.
        self.setSceneRect(target.adjusted(-target.width(), -target.height(),
                                          target.width(), target.height()))
        self.fitInView(target, QtCore.Qt.KeepAspectRatio)
        self._auto_fit = True
        self.viewport().update()

    def _visible_nodes(self, rect):
        lo, hi = bisect_left(self._lane_y, rect.top()), bisect_right(self._lane_y, rect.bottom())
        for y in self._lane_y[lo:hi]:
            xs, nodes = self._lanes[y]
            for index in range(bisect_left(xs, rect.left()), bisect_right(xs, rect.right())):
                yield nodes[index]

    def _visible_links(self, rect):
        # Prefix maxima retain links crossing the viewport with both ends outside.
        lo = bisect_left(self._link_ends, rect.left())
        hi = bisect_right(self._link_starts, rect.right())
        for index in range(lo, hi):
            link = self._links[index]
            if (link.x2 >= rect.left() and max(link.y1, link.y2) >= rect.top()
                    and min(link.y1, link.y2) <= rect.bottom()):
                yield link

    def _pick(self, position):
        if position.y() < self._HEADER or position.y() > self.viewport().height()-self._FOOTER:
            return None
        transform = self.viewportTransform()
        inverse, valid = transform.inverted()
        if not valid:
            return None
        r = self._HIT_RADIUS
        rect = inverse.mapRect(QtCore.QRectF(position.x()-r, position.y()-r, 2*r, 2*r))
        nearest, best = None, (r*r, float('inf'))
        for node in self._visible_nodes(rect):
            delta = transform.map(QtCore.QPointF(node.x, node.y))-position
            key = delta.x()**2+delta.y()**2, node.id
            if key <= best:
                nearest, best = node, key
        return nearest

    def mousePressEvent(self, event):
        if event.button() in (QtCore.Qt.LeftButton, QtCore.Qt.MiddleButton):
            self._press = (event.localPos(), event.button(),
                           self.horizontalScrollBar().value(), self.verticalScrollBar().value(), False)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press is not None:
            start, button, x, y, dragging = self._press
            delta = event.localPos()-start
            dragging = dragging or delta.manhattanLength() >= QtWidgets.QApplication.startDragDistance()
            if dragging:
                self._auto_fit = False
                self.horizontalScrollBar().setValue(x-round(delta.x()))
                self.verticalScrollBar().setValue(y-round(delta.y()))
            self._press = start, button, x, y, dragging
            event.accept()
        else:
            node = self._pick(event.localPos())
            self.setToolTip(f'观察点 {node.id} · 轨迹段 {node.track} · T {node.frame+1}'
                            if node else '滚轮缩放 · 左键/中键拖动平移 · F 适应')
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._press is not None and event.button() == self._press[1]:
            start, button, _, _, dragging = self._press
            self._press = None
            if (button == QtCore.Qt.LeftButton and not dragging
                    and (event.localPos()-start).manhattanLength() < QtWidgets.QApplication.startDragDistance()):
                node = self._pick(event.localPos())
                if node is not None:
                    self.observationPicked.emit(int(node.id))
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not delta:
            super().wheelEvent(event)
            return
        position = event.posF()
        before = self.viewportTransform().inverted()[0].map(position)
        scale = self.transform().m11()
        factor = min(32., max(1.e-9, scale*1.2**max(-20., min(20., delta/120.))))/scale
        self.scale(factor, factor)
        after = self.viewportTransform().inverted()[0].map(position)
        self.translate(after.x()-before.x(), after.y()-before.y())
        self._auto_fit = False
        self.viewport().update()
        event.accept()

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_F, QtCore.Qt.Key_Home):
            self.fit()
            event.accept()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, '_auto_fit', False) and hasattr(self, '_batch'):
            self.fit()

    @QtCore.pyqtSlot()
    def _update_theme(self):
        self.setBackgroundBrush(QtGui.QColor(TOKENS['canvas']))
        self.viewport().update()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.PaletteChange, QtCore.QEvent.StyleChange):
            self._update_theme()

    def drawForeground(self, painter, rect):
        painter.save()
        painter.resetTransform()  # Qt still applies devicePixelRatio, exactly once.
        width, height = self.viewport().width(), self.viewport().height()
        transform = self.viewportTransform()
        if self._current_frame is not None:
            x = transform.map(QtCore.QPointF((self._current_frame-self._origin)*48., 0.)).x()
            painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']), 1.5))
            painter.drawLine(QtCore.QPointF(x, self._HEADER), QtCore.QPointF(x, height-self._FOOTER))
        painter.fillRect(0, 0, width, self._HEADER, QtGui.QColor(TOKENS['panel']))
        painter.fillRect(0, height-self._FOOTER, width, self._FOOTER, QtGui.QColor(TOKENS['panel']))
        painter.setPen(QtGui.QColor(TOKENS['muted']))
        font = QtGui.QFont(self.font())
        font.setPixelSize(11)
        painter.setFont(font)
        title = '时间 T'
        if self._current_frame is not None:
            title += f' · 当前 {self._current_frame+1}'
        painter.drawText(8, 14, title)
        spacing = max(abs(transform.m11())*48., 1.e-12)
        needed = 75/spacing
        power = 10**floor(log10(max(1., needed)))
        step = next(multiplier*power for multiplier in (1, 2, 5, 10) if multiplier*power >= needed)
        visible = self.mapToScene(self.viewport().rect()).boundingRect()
        first = max(0, ceil((visible.left()/48.+self._origin)/step)*step)
        last = floor(visible.right()/48.+self._origin)
        for frame in range(int(first), int(last)+1, int(step)):
            x = transform.map(QtCore.QPointF((frame-self._origin)*48., 0.)).x()
            painter.drawLine(QtCore.QPointF(x, 32), QtCore.QPointF(x, self._HEADER))
            painter.drawText(QtCore.QPointF(x+3, 30), str(frame+1))
        if not self._nodes:
            painter.setPen(QtGui.QColor(TOKENS['muted']))
            painter.drawText(QtCore.QRect(0, self._HEADER, width, max(0, height-self._HEADER-self._FOOTER)),
                             QtCore.Qt.AlignCenter, '尚无观察点，可在左侧新增或导入')
        painter.setPen(QtGui.QColor(TOKENS['brand']))
        painter.drawText(8, height-8, '分裂候选')
        painter.setPen(QtGui.QColor(TOKENS['muted']))
        painter.drawText(72, height-8, '虚线：缺失帧')
        painter.drawText(QtCore.QRect(195, height-self._FOOTER, max(0, width-203), self._FOOTER),
                         QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, '滚轮缩放 · 拖动平移 · F 适应')
        painter.restore()
