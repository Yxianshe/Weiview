"""主三维视图的实例选择；科学结果和原演员始终只读。

程序入口的坐标为 VTK 左下原点的物理像素；Qt 手势和圆形光标用逻辑像素。
圆选可穿透遮挡；图连接按裁剪后线段投影求交。点选比较真实球面和网格命中。
"""
from dataclasses import dataclass

import numpy as np
import vtk
from PyQt5 import QtCore, QtGui, QtWidgets
from vtk.util.numpy_support import vtk_to_numpy
from weiview.rendering.canvas_overlay import NativeOverlay

_ACCESSORY_ARRAYS = {'soma':'SomaId','seed':'SeedId','spine_head':'SpineHeadId'}


@dataclass
class _Entry:
    kind: str
    result: dict
    spacing: np.ndarray
    actor: object
    ids: tuple
    available: frozenset
    points: np.ndarray
    radii: object = None
    locator: object = None
    pairs: object = None
    locator_stamp: object = None
    geometry_stamp: object = None
    graph: object = None
    graph_cache: object = None
    graph_stamp: object = None
    subset: object = None
    subset_stamp: object = None
    bounds_stamp: object = None
    bounds_cache: object = None
    axes: object = None


class _CircleOverlay(NativeOverlay):
    """只绘制光标，不接受输入，也不读取/移动系统鼠标。"""
    def __init__(self, parent):
        super().__init__(parent.parentWidget())
        self.center = QtCore.QPointF()
        self.radius = 48.
        self.hide()

    def draw(self, painter):
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 220, 0), 1.5))
        painter.setBrush(QtGui.QColor(255, 220, 0, 16))
        painter.drawEllipse(self.center, self.radius, self.radius)


class SceneSelection(QtCore.QObject):
    """可组合的 Qt owner。父视图负责 register/remove/clear/refresh_visibility 钩子。"""
    selectionChanged = QtCore.pyqtSignal(object)
    modeChanged = QtCore.pyqtSignal(str)

    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.mode = "navigate"
        self.enabled = True
        self.radius = 48.
        self._scope = None
        self._entries = {}
        self._selected = {}
        self._highlights = {}
        self._highlight_states = {}
        self._levels = {"filaments": "filament", "tracks": "observation"}
        self._press = None
        self._dragged = False
        self._overlay = _CircleOverlay(view.vtk_widget)
        self._overlay.setGeometry(view.vtk_widget.rect())
        view.vtk_widget.installEventFilter(self)
        view.vtk_widget.setMouseTracking(True)
        self._render_observer = view.window.AddObserver("StartEvent", self._prepare_silhouettes)

    def register(self, key, kind, result, spacing, actor):
        """注册当前结果。重新注册使该对象旧选区和 locator 失效。"""
        entry = None
        if kind in ("spots", "surface", "cells"):
            from weiview.scene.selection_core import combine_ids
            rows = result.get("rows", ())
            raw_ids = tuple(row["id"] for row in rows)
            ids = combine_ids((), raw_ids)
            if len(ids) != len(raw_ids):
                raise ValueError("注册结果的实例 ID 不能重复。")
            if kind == "spots":
                points = np.asarray(result["points"], dtype=float).reshape(-1, 3)
                radii = np.asarray(result["radii"], dtype=float)
                if len(ids) != len(points) or radii.shape != (len(points),):
                    raise ValueError("斑点 ID、坐标和半径数量必须一致。")
            else:
                # 旧工程可只有 ID/标签体。仍允许真实网格拾取；未知重心不参加圆选。
                points = np.asarray([[row.get(axis, np.nan) for axis in ("x", "y", "z")]
                                     for row in rows], dtype=float).reshape(-1, 3)
                radii = None
            entry = _Entry(kind, result, np.asarray(spacing, dtype=float), actor, ids, frozenset(ids), points, radii)
            if kind == 'spots' and 'radii_xyz' in result:
                from weiview.spots.spot_geometry import axes_for_spots
                entry.axes = axes_for_spots(result)
            if kind == 'spots':
                # Establish the initial GPU witness now, retaining scientific
                # float64 coordinates until the actual glyph input changes.
                self._geometry_stamp(entry)
        elif (kind == "filaments" and "filament_meta" in result or kind == "tracks") and actor.GetMapper() is not None:
            from weiview.scene.graph_selection import GraphSelectionIndex
            index = GraphSelectionIndex(kind, result)
            ids = index.level_ids(self.level(kind))
            entry = _Entry(kind, result, np.asarray(spacing, dtype=float), actor, ids,
                           frozenset(ids), index.points, graph=index)
        previous = self.selection()
        self._discard(key)
        if entry is not None:
            self._entries[key] = entry
        if self._selected != previous:
            self.selectionChanged.emit(self.selection())
        self.view.request_render()

    def update_annotations(self,key,result):
        """Preserve mesh/locator/highlight caches for verified metadata changes."""
        entry=self._entries.get(key)
        if entry is None:return False
        from weiview.scene.graph_selection import _same_array_owners
        if not _same_array_owners(entry.result,result):return False
        if entry.graph is not None:
            graph=entry.graph.with_annotations(result)
            if graph is None:return False
            entry.graph=graph
        else:
            try:
                from weiview.scene.graph_selection import _id
                before,after=entry.result.get('rows',()),result.get('rows',())
                if tuple(_id(row['id']) for row in after)!=tuple(_id(row['id']) for row in before):return False
                if entry.kind in ('surface','cells') and before is not after:
                    for old,new in zip(before,after):
                        for axis in ('x','y','z'):
                            a,b=old.get(axis,np.nan),new.get(axis,np.nan)
                            a=np.nan if a is None else float(a);b=np.nan if b is None else float(b)
                            if a!=b and not (np.isnan(a) and np.isnan(b)):return False
            except (TypeError,ValueError,KeyError):return False
        entry.result=result
        return True

    def level(self, kind):
        return self._levels.get(kind)

    def index_for(self, key):
        entry = self._entries.get(key)
        return entry.graph if entry is not None else None

    def set_level(self, kind, level):
        from weiview.scene.graph_selection import FILAMENT_LEVELS
        levels = {"filaments": FILAMENT_LEVELS,
                  "tracks": ("observation", "track")}
        if level not in levels.get(kind, ()):
            raise ValueError("图对象选择层级无效。")
        if self.level(kind) == level:
            return
        self._levels[kind] = level
        for key, entry in self._entries.items():
            if entry.kind == kind:
                entry.ids = entry.graph.level_ids(level)
                entry.available = frozenset(entry.ids)
                self._selected.pop(key, None)
        self._update_highlights()
        self.selectionChanged.emit(self.selection())

    def _discard(self, key):
        self._entries.pop(key, None)
        self._selected.pop(key, None)
        shadow = self._highlights.pop(key, None)
        self._highlight_states.pop(key, None)
        if shadow is not None:
            self.view.renderer.RemoveActor(shadow)

    def remove(self, key):
        previous = self.selection()
        self._discard(key)
        if self._selected != previous:
            self.selectionChanged.emit(self.selection())
        self.view.request_render()

    def clear(self):
        """清除注册和选择；适用于数据/工程切换。只清选区请 set_selection({})。"""
        changed = bool(self._selected)
        for key in tuple(self._entries):
            self._discard(key)
        if changed:
            self.selectionChanged.emit({})
        self.view.request_render()

    def set_mode(self, mode):
        if mode not in ("navigate", "point", "circle"):
            raise ValueError("选择模式必须为 navigate、point 或 circle。")
        changed = self.mode != mode
        self.mode = mode
        self._press = None
        self._overlay.hide()
        if changed:
            self.modeChanged.emit(mode)

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        self._press = None
        if not self.enabled:
            self._overlay.hide()

    def set_scope(self, key_or_None):
        self._scope = key_or_None
        self.refresh_visibility()

    def selection(self):
        return dict(self._selected)

    def _eligible(self, key, entry):
        return ((self._scope is None or key == self._scope)
                and bool(entry.actor.GetVisibility())
                and entry.actor.GetProperty().GetOpacity() > 0)

    def set_selection(self, mapping, emit=False):
        """按注册的真实 ID 过滤；默认静默，避免统计表与三维反馈循环。"""
        from weiview.scene.selection_core import combine_ids
        selected = {}
        for key, incoming in mapping.items():
            entry = self._entries.get(key)
            if entry is None or not self._eligible(key, entry):
                continue
            ids = tuple(i for i in combine_ids((), incoming) if i in entry.available)
            if entry.graph is not None:
                cache = self._graph_geometry(entry)
                ids = tuple(i for i in ids if self._graph_member_visible(entry, i, cache))
            if ids:
                selected[key] = ids
        changed = selected != self._selected
        self._selected = selected
        self._update_highlights()
        if emit and changed:
            self.selectionChanged.emit(self.selection())

    def refresh_visibility(self, emit=True):
        """显隐/透明度/当前帧改变后，裁剪选择并同步黄色几何，不重建拾取缓存。"""
        self.set_selection(self._selected, emit=emit)

    def _combine(self, incoming, mode):
        from weiview.scene.selection_core import combine_ids
        if mode not in ("replace", "add", "subtract"):
            raise ValueError("选择合并模式必须为 replace、add 或 subtract。")
        selected = {} if mode == "replace" else self.selection()
        for key, ids in incoming.items():
            combined = combine_ids(selected.get(key, ()), ids, mode)
            if combined:
                selected[key] = combined
            else:
                selected.pop(key, None)
        self.set_selection(selected, emit=True)
        return self.selection()

    def _ray(self, x, y):
        renderer = self.view.renderer
        endpoints = []
        for z in (0., 1.):
            renderer.SetDisplayPoint(float(x), float(y), z)
            renderer.DisplayToWorld()
            point = np.asarray(renderer.GetWorldPoint())
            endpoints.append(point[:3] / point[3])
        origin, end = endpoints
        direction = end - origin
        length = float(np.linalg.norm(direction))
        return origin, direction / length, length

    @staticmethod
    def _local_ray(entry, origin, direction):
        matrix = entry.actor.GetMatrix()
        transform = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        inverse = np.linalg.inv(transform)
        local_origin = (inverse @ np.r_[origin, 1.])[:3]
        local_direction = inverse[:3, :3] @ direction
        factor = float(np.linalg.norm(local_direction))
        return local_origin, local_direction / factor, factor

    @staticmethod
    def _geometry_stamp(entry):
        mapper = entry.actor.GetMapper()
        mapper.Update()
        mesh = mapper.GetInput()
        if mesh is None:
            return None
        points = mesh.GetPoints()
        if entry.kind == "spots":
            arrays = (mesh.GetPointData().GetArray("radius"),)
        elif entry.graph is not None:
            arrays = ()
        else:
            arrays = (mesh.GetPolys(), mesh.GetStrips(), mesh.GetCellData().GetArray("BoundaryLabels"),
                      mesh.GetCellData().GetArray("SurfaceId"))
        stamp = (mesh.__this__, points.GetMTime() if points else 0,
                 *(array.GetMTime() if array is not None else 0 for array in arrays))
        if entry.graph is not None:
            from weiview.scene.graph_coloring import graph_geometry_stamp
            stamp=graph_geometry_stamp(mesh)
        if entry.geometry_stamp != stamp:
            if entry.geometry_stamp is not None and entry.kind == "spots" and points is not None:
                # 读取当前 GPU glyph 输入，几何更新后不能仍用旧结果坐标高亮/求交。
                # 数组只读使用，ID 仍来自已验证的结果行，绝不从 VTK float 标量重建。
                entry.points = vtk_to_numpy(points.GetData())
                radius = mesh.GetPointData().GetArray("radius")
                if radius is not None:
                    values = vtk_to_numpy(radius)
                    entry.axes = values if values.ndim == 2 and values.shape[1] == 3 else None
                    entry.radii = values[:, 0] if entry.axes is not None else values
            entry.geometry_stamp = stamp
        return stamp

    @staticmethod
    def _exact_ids(attributes, name):
        array = attributes.GetAbstractArray(name)
        if array is None:
            return ()
        # GetTuple/GetTuple1 convert integers through double and lose uint64 IDs.
        return tuple(int(array.GetValue(i)) for i in range(array.GetNumberOfValues()))

    def _graph_geometry(self, entry):
        stamp = self._geometry_stamp(entry)
        if entry.graph_stamp == stamp:
            return entry.graph_cache
        mesh = entry.actor.GetMapper().GetInput()
        index = entry.graph
        node_set, edge_set = set(index.node_ids), set(index.edge_ids)
        point_ids = self._exact_ids(mesh.GetPointData(), "NodeId" if entry.kind == "filaments" else "ObservationId")
        edge_ids = self._exact_ids(mesh.GetCellData(), "EdgeId")
        sources = self._exact_ids(mesh.GetCellData(), "SourceObservationId")
        targets = self._exact_ids(mesh.GetCellData(), "TargetObservationId")
        tracks = self._exact_ids(mesh.GetCellData(), "TrackId")
        edge_nodes = {eid: tuple(index.node_ids[int(j)] for j in edge)
                      for eid, edge in zip(index.edge_ids, index.edges)}
        cells, primitives, active_nodes, markers = [], {}, set(), set()
        for cell_id in range(mesh.GetNumberOfCells()):
            cell = mesh.GetCell(cell_id)
            nodes = tuple(sorted({point_ids[cell.GetPointId(j)] for j in range(cell.GetNumberOfPoints())
                                  if cell.GetPointId(j) < len(point_ids)
                                  and point_ids[cell.GetPointId(j)] in node_set}))
            edge_id, track_id = None, None
            if entry.kind == "filaments":
                candidate = edge_ids[cell_id] if cell_id < len(edge_ids) else None
                if candidate in edge_set:
                    edge_id = candidate
                    nodes = edge_nodes[edge_id]
                elif cell.GetCellDimension() != 0:
                    nodes = ()  # soma/seed/head neutral graph IDs are never primitives
            elif cell_id < len(sources) and cell_id < len(targets):
                nodes = tuple(dict.fromkeys(i for i in (sources[cell_id], targets[cell_id]) if i in node_set))
                track_id = tracks[cell_id] if cell_id < len(tracks) else None
            if nodes:
                active_nodes.update(nodes)
                if cell.GetCellDimension() == 0:
                    markers.update(nodes)
                primitives[(edge_id, nodes, track_id)] = (nodes, edge_id, track_id)
            cells.append((nodes, edge_id, track_id))
        cache = dict(mesh=mesh, cells=cells, primitives=tuple(primitives.values()),
                     nodes=frozenset(active_nodes), edges=frozenset(p[1] for p in primitives.values() if p[1] is not None),
                     markers=frozenset(markers),
                     positions={i: p for i, p in zip(index.node_ids, index.points)})
        accessory_cells, accessory_groups = {}, {}
        for level,name in _ACCESSORY_ARRAYS.items():
            available = frozenset(index.level_ids(level)) if entry.kind == 'filaments' else frozenset()
            values = self._exact_ids(mesh.GetCellData(),name) if available else ()
            grouped = {}
            for cell_id,value in enumerate(values):
                if value in available:grouped.setdefault(value,[]).append(cell_id)
            accessory_cells[level] = values
            accessory_groups[level] = {value:np.asarray(ids,dtype=np.int64) for value,ids in grouped.items()}
        cache.update(accessory_cells=accessory_cells,accessory_groups=accessory_groups,accessory_world={})
        entry.graph_cache, entry.graph_stamp = cache, stamp
        return cache

    def _accessory_world(self, entry, cache, level):
        model = self._model_matrix(entry)
        planes = entry.actor.GetMapper().GetClippingPlanes()
        clips = tuple((tuple(planes.GetItem(i).GetOrigin()),tuple(planes.GetItem(i).GetNormal()))
                      for i in range(planes.GetNumberOfItems())) if planes else ()
        stamp = (tuple(model.ravel()),clips)
        previous = cache['accessory_world'].get(level)
        if previous is not None and previous['stamp'] == stamp:return previous
        geometry = entry.graph.accessory_geometry(level)
        with np.errstate(over='ignore',invalid='ignore'):
            points = geometry['points'] @ model[:3,:3].T + model[:3,3]
            native = frozenset(cache['accessory_groups'][level])
            eligible = np.fromiter((value in native for value in geometry['ids']),bool,count=len(geometry['ids']))
            eligible &= np.isfinite(points).all(axis=1)
            for origin,normal in clips:eligible &= ((points-origin) @ np.asarray(normal)) >= 0
        result = dict(stamp=stamp,geometry=geometry,points=points,centers=eligible,native=native,
                      visible=frozenset(value for value,on in zip(geometry['ids'],eligible) if on),soma_clip={},projection=None)
        cache['accessory_world'][level] = result
        return result

    def _graph_member_visible(self, entry, value, cache):
        level = self.level(entry.kind)
        if level in _ACCESSORY_ARRAYS:
            world = self._accessory_world(entry,cache,level)
            if value not in world['native']:return False
            if level != 'soma' or not world['stamp'][1]:return value in world['visible']
            if value not in world['soma_clip']:
                world['soma_clip'][value] = self._graph_bounds(entry,(value,)) is not None
            return world['soma_clip'][value]
        members = entry.graph.members(level, (value,))
        if level in ("edge", "branch"):
            return bool(cache["edges"].intersection(members["edge_ids"]))
        return bool(cache["nodes"].intersection(members["node_ids"]))

    def _graph_ids(self, entry, primitive, hit=None):
        nodes, edge_id, track_id = primitive
        if not nodes:
            return ()
        level = self.level(entry.kind)
        if level in ("node", "observation"):
            if hit is None:
                return tuple(nodes)
            cache = self._graph_geometry(entry)
            matrix = self._model_matrix(entry)
            distances = [(float(np.linalg.norm((matrix @ np.r_[cache["positions"][i], 1])[:3]-hit)), i) for i in nodes]
            minimum = min(d[0] for d in distances)
            return (min(i for d, i in distances if np.isclose(d, minimum, rtol=0, atol=1e-10)),)
        if entry.kind == "tracks" and track_id is not None:
            return (track_id,) if track_id in entry.available else ()
        resolved = set()
        for node in nodes:
            resolved.update(entry.graph.resolve(level, node_id=node, edge_id=edge_id))
        return tuple(sorted(resolved))

    @staticmethod
    def _model_matrix(entry):
        matrix = entry.actor.GetMatrix()
        return np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])

    @staticmethod
    def _clip_world(entry, a, b):
        """Mapper clipping planes are in world coordinates (VTK's public contract)."""
        lo, hi = 0., 1.
        planes = entry.actor.GetMapper().GetClippingPlanes()
        if planes:
            for i in range(planes.GetNumberOfItems()):
                plane = planes.GetItem(i)
                start, end = plane.EvaluateFunction(a), plane.EvaluateFunction(b)
                if start < 0 and end < 0:
                    return None
                if start < 0:
                    lo = max(lo, start/(start-end))
                elif end < 0:
                    hi = min(hi, start/(start-end))
        return (a+(b-a)*lo, a+(b-a)*hi) if lo <= hi else None

    @staticmethod
    def _project_segment(a, b, matrix, rect):
        first, last = matrix @ np.r_[a, 1.], matrix @ np.r_[b, 1.]
        lo, hi = 0., 1.
        for axis in range(3):
            for sign in (-1, 1):
                start, end = first[3]+sign*first[axis], last[3]+sign*last[axis]
                if start < 0 and end < 0:
                    return None
                if start < 0:
                    lo = max(lo, start/(start-end))
                elif end < 0:
                    hi = min(hi, start/(start-end))
        if lo > hi:
            return None
        endpoints = np.array([first+(last-first)*lo, first+(last-first)*hi])
        if np.any(endpoints[:, 3] <= 0):
            return None
        ndc = endpoints[:, :2]/endpoints[:, 3, None]
        return np.asarray(rect[:2])+(ndc+1)*np.asarray(rect[2:])*.5

    def _surface_cache(self, entry):
        stamp = self._geometry_stamp(entry)
        if entry.locator is None or entry.locator_stamp != stamp:
            mapper = entry.actor.GetMapper()
            mapper.Update()
            mesh = mapper.GetInput()
            entry.locator = vtk.vtkStaticCellLocator()
            entry.locator.SetDataSet(mesh)
            entry.locator.BuildLocator()
            array = mesh.GetCellData().GetArray("SurfaceId")
            if array is None:array=mesh.GetCellData().GetArray("BoundaryLabels")
            entry.pairs = vtk_to_numpy(array) if array is not None else np.empty((0, 2), dtype=np.int64)
            entry.locator_stamp = stamp

    def _surface_id(self, entry, cell_id, hit, direction):
        if cell_id < 0 or cell_id >= len(entry.pairs):
            return None
        pair = tuple(int(i) for i in np.asarray(entry.pairs[cell_id]).ravel() if int(i) > 0)
        if not pair:
            return None
        if len(set(pair)) == 1:
            return pair[0]
        # SurfaceNets 顶点是局部边界交点平均值，并非一个 cell 对应一个体素。
        # 以真实命中和射线的相机一侧采样局部体素，不能按多边形行号猜 ID。
        local, toward, _ = self._local_ray(entry, np.asarray(hit), direction)
        labels = entry.result["labels"]
        for distance in (.05, .2, .49, .8):
            xyz = np.floor((local - toward * min(entry.spacing) * distance) / entry.spacing + .5).astype(np.intp)
            if np.all(xyz >= 0) and np.all(xyz < np.asarray(labels.shape[::-1])):
                value = int(labels[tuple(xyz[::-1])])
                if value in pair:
                    return value
        # 精确棱/顶点或切向接触没有唯一前侧；按真实 BoundaryLabels 中较小正 ID 决胜。
        return min(pair)

    @staticmethod
    def _point_clip_mask(entry, world):
        visible=np.ones(len(world),dtype=bool)
        planes=entry.actor.GetMapper().GetClippingPlanes()
        if planes:
            for i in range(planes.GetNumberOfItems()):
                plane=planes.GetItem(i)
                visible &= (world-np.asarray(plane.GetOrigin())) @ np.asarray(plane.GetNormal()) >= 0
        return visible

    def _pick_center_point(self,entry,x,y,origin,direction,length):
        from weiview.scene.selection_core import project_points
        renderer=self.view.renderer;camera=renderer.GetActiveCamera()
        raw=camera.GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(),-1,1)
        projection=np.array([[raw.GetElement(i,j) for j in range(4)] for i in range(4)])
        model=self._model_matrix(entry);world=entry.points @ model[:3,:3].T+model[:3,3]
        rect=(*renderer.GetOrigin(),*renderer.GetSize())
        xy,depth,visible=project_points(world,projection,rect)
        visible &= self._point_clip_mask(entry,world)
        half=entry.actor.GetProperty().GetPointSize()/2
        matches=np.flatnonzero(visible & np.all(np.abs(xy-[x,y])<=half,axis=1))
        if not len(matches):return None
        index=int(matches[np.argmin(depth[matches])])
        renderer.SetDisplayPoint(float(x),float(y),float(depth[index]));renderer.DisplayToWorld()
        hit=np.asarray(renderer.GetWorldPoint());distance=float(np.dot(hit[:3]/hit[3]-origin,direction))
        return (index,distance) if 0<=distance<=length else None

    def pick_display(self, x, y, mode="replace"):
        """原生验证入口：VTK 物理像素、左下原点；不依赖当前交互模式。"""
        from weiview.scene.selection_core import ray_sphere_hits, ray_ellipsoid_hits
        left, bottom = self.view.renderer.GetOrigin()
        width, height = self.view.renderer.GetSize()
        if not (left <= x < left+width and bottom <= y < bottom+height):
            return self._combine({}, mode)
        origin, direction, length = self._ray(x, y)
        nearest = float("inf")
        incoming = {}
        surfaces = []
        for key, entry in self._entries.items():
            if not self._eligible(key, entry):
                continue
            self._geometry_stamp(entry)
            if entry.kind == "spots":
                if getattr(entry.actor,'_spot_display',{}).get('mode')=='points':
                    picked=self._pick_center_point(entry,x,y,origin,direction,length)
                    if picked is not None and picked[1]<nearest:
                        nearest=picked[1];incoming={key:(entry.ids[picked[0]],)}
                    continue
                start, vector, factor = self._local_ray(entry, origin, direction)
                scale=entry.actor.GetMapper().GetScaleFactor()
                sizes=entry.radii if entry.axes is None else entry.axes
                sizes=sizes if scale==1 else sizes*scale
                intersect=ray_sphere_hits if entry.axes is None else ray_ellipsoid_hits
                indices, distances = intersect(entry.points, sizes, start, vector, far=length*factor)
                if len(indices) and distances[0]/factor < nearest:
                    nearest = float(distances[0]/factor)
                    incoming = {key: (entry.ids[int(indices[0])],)}
            elif entry.graph is not None:
                cache = self._graph_geometry(entry)
                picker = vtk.vtkCellPicker()
                # VTK tolerance is a fraction of the render-window diagonal.
                # Three logical pixels, or the rendered marker/line half-width,
                # whichever is larger; derive DPR from the actual VTK viewport.
                width, height = self.view.window.GetSize()
                dpr = width/max(self.view.vtk_widget.width(), 1)
                pixels = max(3.*dpr, entry.actor.GetProperty().GetPointSize()*.5,
                             entry.actor.GetProperty().GetLineWidth()*.5)
                picker.SetTolerance(pixels/max(np.hypot(width, height), 1))
                picker.PickFromListOn()
                picker.AddPickList(entry.actor)
                if picker.Pick(float(x), float(y), 0, self.view.renderer):
                    hit = np.asarray(picker.GetPickPosition())
                    distance = float(np.dot(hit-origin, direction))
                    cell_id = picker.GetCellId()
                    if 0 <= cell_id < len(cache["cells"]) and 0 <= distance <= length and distance < nearest:
                        level = self.level(entry.kind)
                        if level in _ACCESSORY_ARRAYS:
                            values = cache['accessory_cells'][level]
                            value = values[cell_id] if cell_id < len(values) else None
                            ids = entry.graph.resolve(level,accessory_id=value)
                            if ids and not self._graph_member_visible(entry,ids[0],cache):ids = ()
                        else:ids = self._graph_ids(entry, cache["cells"][cell_id], hit)
                        if ids:
                            nearest, incoming = distance, {key: ids}
            else:
                surfaces.append((key, entry))
        if surfaces:
            picker = vtk.vtkCellPicker()
            picker.SetTolerance(.0001)
            picker.PickFromListOn()
            for key, entry in surfaces:
                self._surface_cache(entry)
                picker.AddPickList(entry.actor)
                picker.AddLocator(entry.locator)
            if picker.Pick(float(x), float(y), 0, self.view.renderer):
                hit = np.asarray(picker.GetPickPosition())
                distance = float(np.dot(hit-origin, direction))
                if 0 <= distance <= length and distance < nearest:
                    for key, entry in surfaces:
                        if picker.GetActor() == entry.actor:
                            instance_id = self._surface_id(entry, picker.GetCellId(), hit, direction)
                            if instance_id is not None:
                                incoming = {key: (instance_id,)}
                            break
        return self._combine(incoming, mode)

    def circle_display(self, x, y, radius, mode="replace"):
        """实例中心/图节点和连接圆选，允许穿透；radius 为物理像素。"""
        from weiview.scene.selection_core import circle_indices, project_points
        renderer = self.view.renderer
        width, height = self.view.window.GetSize()
        viewport = renderer.GetViewport()
        rect = (viewport[0]*width, viewport[1]*height,
                (viewport[2]-viewport[0])*width, (viewport[3]-viewport[1])*height)
        camera = renderer.GetActiveCamera()
        vtk_matrix = camera.GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), -1, 1)
        matrix = np.array([[vtk_matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        incoming = {}
        for key, entry in self._entries.items():
            if not self._eligible(key, entry):
                continue
            self._geometry_stamp(entry)
            if entry.graph is not None:
                cache = self._graph_geometry(entry)
                model = self._model_matrix(entry)
                selected = set()
                level = self.level(entry.kind)
                if level in _ACCESSORY_ARRAYS:
                    world = self._accessory_world(entry,cache,level)
                    stamp = (tuple(matrix.ravel()),rect)
                    if world['projection'] is None or world['projection'][0] != stamp:
                        xy,_,visible = project_points(world['points'],matrix,rect)
                        world['projection'] = (stamp,xy,visible & world['centers'])
                    _,xy,visible = world['projection']
                    indices = circle_indices(xy,visible,(x,y),radius)
                    if len(indices):incoming[key] = tuple(sorted(world['geometry']['ids'][int(i)] for i in indices))
                    continue
                if self.level(entry.kind) in ("node", "observation"):
                    # Point circles test positions only. A crossing connection
                    # never drags outside endpoints into a point selection.
                    # Track points retained only as hidden link endpoints are
                    # not visible observation markers (e.g. current_frame).
                    nodes = cache["markers"] if entry.kind == "tracks" else cache["nodes"]
                    for node in nodes:
                        world = (model @ np.r_[cache["positions"][node], 1])[:3]
                        if self._clip_world(entry, world, world) is None:
                            continue
                        xy = self._project_segment(world, world, matrix, rect)
                        if xy is not None and np.linalg.norm(xy[0]-[x, y]) <= radius:
                            selected.add(node)
                    if selected:
                        incoming[key] = tuple(sorted(selected))
                    continue
                for primitive in cache["primitives"]:
                    nodes = primitive[0]
                    a, b = (model @ np.r_[cache["positions"][nodes[0]], 1])[:3], (model @ np.r_[cache["positions"][nodes[-1]], 1])[:3]
                    clipped = self._clip_world(entry, a, b)
                    xy = self._project_segment(*clipped, matrix, rect) if clipped is not None else None
                    if xy is None:
                        continue
                    delta = xy[1]-xy[0]
                    square = float(delta @ delta)
                    t = np.clip((np.array([x, y])-xy[0]) @ delta/square, 0, 1) if square else 0.
                    if np.linalg.norm(xy[0]+t*delta-[x, y]) <= radius:
                        selected.update(self._graph_ids(entry, primitive))
                if selected:
                    incoming[key] = tuple(sorted(selected))
                continue
            transform = entry.actor.GetMatrix()
            model = np.array([[transform.GetElement(i, j) for j in range(4)] for i in range(4)])
            xy, _, visible = project_points(entry.points, matrix @ model, rect)
            if entry.kind=='spots' and getattr(entry.actor,'_spot_display',{}).get('mode')=='points':
                visible &= self._point_clip_mask(entry,entry.points @ model[:3,:3].T+model[:3,3])
            indices = circle_indices(xy, visible, (x, y), radius)
            if len(indices):
                incoming[key] = tuple(entry.ids[int(i)] for i in indices)
        return self._combine(incoming, mode)

    def _surface_subset(self, entry, ids):
        # 高亮可在表格选中时先构造，不因此提前建立拾取 locator。
        mesh = entry.actor.GetMapper().GetInput()
        array = mesh.GetCellData().GetArray("SurfaceId")
        if array is None:array=mesh.GetCellData().GetArray("BoundaryLabels")
        pairs = vtk_to_numpy(array) if array is not None else np.empty((0, 2), dtype=np.int64)
        # Mixed Python low/high uint64 IDs otherwise promote to float64.
        # Sort-based membership avoids any raw-ID-range lookup table.
        mask = np.isin(pairs, np.asarray(ids, dtype=pairs.dtype), kind='sort')
        mask = np.any(mask, axis=1) if mask.ndim == 2 else mask
        cell_ids = np.flatnonzero(mask)
        if len(cell_ids) == mesh.GetNumberOfCells():
            # 全选直接只读引用；ExtractCells 的全量浅拷贝接 GeometryFilter
            # 会更新共享 vtkPoints 的 MTime，造成源元数据变化及伪缓存失效。
            return mesh
        extract = vtk.vtkExtractCells()
        extract.SetInputData(mesh)
        extract.SetCellIds(cell_ids, len(cell_ids))
        geometry = vtk.vtkGeometryFilter()
        geometry.SetInputConnection(extract.GetOutputPort())
        geometry.Update()
        return geometry.GetOutput()

    def _graph_subset(self, entry, ids):
        cache = self._graph_geometry(entry)
        level = self.level(entry.kind)
        stamp = (entry.graph_stamp, level, ids)
        if entry.subset_stamp == stamp:
            return entry.subset
        if level in _ACCESSORY_ARRAYS:
            groups = cache['accessory_groups'][level]
            chunks = [groups[value] for value in ids if value in groups]
            cell_ids = np.sort(np.concatenate(chunks)) if chunks else np.empty(0,np.int64)
            if len(cell_ids) == cache['mesh'].GetNumberOfCells():geometry = cache['mesh']
            else:
                extract = vtk.vtkExtractCells();extract.SetInputData(cache['mesh']);extract.SetCellIds(cell_ids,len(cell_ids))
                surface = vtk.vtkGeometryFilter();surface.SetInputConnection(extract.GetOutputPort());surface.Update();geometry = surface.GetOutput()
            entry.subset,entry.subset_stamp = geometry,stamp
            return geometry
        members = entry.graph.members(level, ids)
        nodes, edges = set(members["node_ids"]), set(members["edge_ids"])
        if level in ("node", "observation"):
            geometry = self._graph_markers(cache, nodes)
        else:
            cell_ids = np.asarray([i for i, (cell_nodes, edge, _) in enumerate(cache["cells"])
                if cell_nodes and (edge in edges if edge is not None else set(cell_nodes).issubset(nodes))], dtype=np.int64)
            if len(cell_ids) == cache["mesh"].GetNumberOfCells():
                # ExtractCells' all-cell fast path shares vtkPoints with the
                # source; GeometryFilter then changes their MTime. Borrow the
                # unchanged mesh directly, as for all-selected Surface meshes.
                geometry = cache["mesh"]
            else:
                extract = vtk.vtkExtractCells()
                extract.SetInputData(cache["mesh"])
                extract.SetCellIds(cell_ids, len(cell_ids))
                surface = vtk.vtkGeometryFilter()
                surface.SetInputConnection(extract.GetOutputPort())
                surface.Update()
                geometry = surface.GetOutput()
            represented = {node for i in cell_ids for node in cache["cells"][i][0]}
            remaining = nodes.intersection(cache["nodes"])-represented
            if remaining:
                append = vtk.vtkAppendPolyData()
                append.AddInputData(geometry)
                append.AddInputData(self._graph_markers(cache, remaining))
                append.Update()
                geometry = append.GetOutput()
        entry.subset, entry.subset_stamp = geometry, stamp
        return geometry

    @staticmethod
    def _graph_markers(cache, nodes):
        from vtk.util.numpy_support import numpy_to_vtk
        selected = [cache["positions"][i] for i in sorted(nodes.intersection(cache["nodes"]))]
        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(np.asarray(selected, dtype=float).reshape(-1, 3), deep=True))
        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        glyph = vtk.vtkVertexGlyphFilter()
        glyph.SetInputData(poly)
        glyph.Update()
        return glyph.GetOutput()

    def _graph_bounds(self, entry, ids):
        geometry = self._graph_subset(entry, ids)
        matrix = self._model_matrix(entry)
        planes = entry.actor.GetMapper().GetClippingPlanes()
        plane_values = tuple((tuple(planes.GetItem(i).GetOrigin()), tuple(planes.GetItem(i).GetNormal()))
                             for i in range(planes.GetNumberOfItems())) if planes else ()
        stamp = (entry.subset_stamp, tuple(matrix.ravel()), plane_values)
        if entry.bounds_stamp == stamp:
            return entry.bounds_cache
        if plane_values:
            transform = vtk.vtkTransform()
            transform.SetMatrix(entry.actor.GetMatrix())
            transformed = vtk.vtkTransformFilter()
            transformed.SetInputData(geometry)
            transformed.SetTransform(transform)
            transformed.Update()
            geometry = transformed.GetOutput()
            for i in range(planes.GetNumberOfItems()):
                clip = vtk.vtkClipPolyData()
                clip.SetInputData(geometry)
                clip.SetClipFunction(planes.GetItem(i))
                clip.Update()
                geometry = clip.GetOutput()
        result = None
        if geometry.GetNumberOfPoints():
            points = vtk_to_numpy(geometry.GetPoints().GetData())
            if not plane_values:
                points = points @ matrix[:3, :3].T + matrix[:3, 3]
            result = (points.min(axis=0), points.max(axis=0))
        entry.bounds_stamp, entry.bounds_cache = stamp, result
        return result

    def _update_highlights(self):
        changed = False
        for key in tuple(self._highlights):
            if key not in self._selected:
                self.view.renderer.RemoveActor(self._highlights.pop(key))
                self._highlight_states.pop(key, None)
                changed = True
        for key, ids in self._selected.items():
            entry = self._entries[key]
            matrix = entry.actor.GetMatrix()
            transform = tuple(matrix.GetElement(i, j) for i in range(4) for j in range(4))
            planes = entry.actor.GetMapper().GetClippingPlanes()
            clip_stamp = tuple((tuple(planes.GetItem(i).GetOrigin()), tuple(planes.GetItem(i).GetNormal()))
                               for i in range(planes.GetNumberOfItems())) if planes else ()
            scale=entry.actor.GetMapper().GetScaleFactor() if entry.kind=='spots' else 1.
            style=getattr(entry.actor,'_spot_display',dict(mode='spheres',point_size=5.)) if entry.kind=='spots' else None
            style_stamp=(style['mode'],style['point_size']) if style else None
            state = (ids, (self._geometry_stamp(entry), self.level(entry.kind), clip_stamp), transform, scale, style_stamp)
            previous = self._highlight_states.get(key)
            if previous is not None and previous[:2] == state[:2]:
                if previous[2] != transform:
                    self._highlights[key].SetUserMatrix(matrix)
                if previous[3] != scale:
                    self._highlights[key].GetMapper().SetScaleFactor(scale)
                if entry.kind=='spots' and previous[4]!=style_stamp:
                    from weiview.spots.spot_display import apply_spot_display_style
                    apply_spot_display_style(self._highlights[key],style)
                    if style['mode']=='points':self._highlights[key].GetProperty().SetPointSize(style['point_size']+2)
                if previous != state:
                    self._highlight_states[key] = state
                    changed = True
                continue
            if key in self._highlights:
                self.view.renderer.RemoveActor(self._highlights[key])
            if entry.kind == "spots":
                from weiview.rendering.rendering import make_spots
                selected = set(ids)
                indices = [i for i, value in enumerate(entry.ids) if value in selected]
                actor = make_spots(entry.points[indices], entry.radii[indices], (1., 1., 0.),
                                   radii_xyz=entry.axes[indices] if entry.axes is not None else None)
                actor.GetMapper().SetScaleFactor(scale)
                from weiview.spots.spot_display import apply_spot_display_style
                apply_spot_display_style(actor,style)
                if style['mode']=='points':actor.GetProperty().SetPointSize(style['point_size']+2)
                if planes:actor.GetMapper().SetClippingPlanes(planes)
            elif entry.graph is not None:
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputData(self._graph_subset(entry, ids))
                mapper.ScalarVisibilityOff()
                if planes:
                    mapper.SetClippingPlanes(planes)
                actor = vtk.vtkActor()
                actor.SetMapper(mapper)
                actor.GetProperty().SetPointSize(max(8., entry.actor.GetProperty().GetPointSize()+2))
                actor.GetProperty().SetLineWidth(max(3., entry.actor.GetProperty().GetLineWidth()+1))
            else:
                from weiview.surfaces.surface_silhouette import SurfaceSilhouette
                silhouette = SurfaceSilhouette(self._surface_subset(entry, ids))
                silhouette.set_view(self.view.renderer.GetActiveCamera(),entry.actor)
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputConnection(silhouette.GetOutputPort())
                mapper.ScalarVisibilityOff()
                # VTK 的 mode 是静态全局开关；相对线偏移只设置在此高亮 mapper。
                mapper.SetResolveCoincidentTopologyToPolygonOffset()
                mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0., -4.)
                actor = vtk.vtkActor()
                actor.SetMapper(mapper)
                actor._selection_silhouette = silhouette
            actor.SetUserMatrix(matrix)
            actor.PickableOff()
            prop = actor.GetProperty()
            prop.SetColor(1., 1., 0.)
            if entry.kind == "spots":
                prop.SetRepresentationToWireframe()
            else:
                prop.RenderLinesAsTubesOn()
            if entry.graph is None:
                prop.SetLineWidth(2.)
            prop.LightingOff()
            self._highlights[key] = actor
            self._highlight_states[key] = state
            self.view.renderer.AddActor(actor)
            changed = True
        if changed:
            self.view.request_render()

    def _prepare_silhouettes(self, *_):
        """只同步轮廓相关pose，复用准备过的精确有序边。"""
        camera = self.view.renderer.GetActiveCamera()
        for key, actor in self._highlights.items():
            silhouette = getattr(actor, "_selection_silhouette", None)
            if silhouette is not None:
                silhouette.set_view(camera,self._entries[key].actor)

    def selected_bounds(self):
        """选中实例的物理几何包围盒，不用统计重心代替几何范围。"""
        bounds = []
        for key, ids in self._selected.items():
            entry = self._entries[key]
            if not self._eligible(key, entry):
                continue
            self._geometry_stamp(entry)
            vtk_matrix = entry.actor.GetMatrix()
            matrix = np.array([[vtk_matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
            if entry.kind == "spots":
                selected = set(ids)
                indices = [i for i, value in enumerate(entry.ids) if value in selected]
                centers = entry.points[indices] @ matrix[:3, :3].T + matrix[:3, 3]
                factor=1. if getattr(entry.actor,'_spot_display',{}).get('mode')=='points' else entry.actor.GetMapper().GetScaleFactor()
                if entry.axes is None:
                    extent = entry.radii[indices, None] * factor * np.linalg.norm(matrix[:3, :3], axis=1)
                else:
                    extent = np.column_stack([np.hypot.reduce(entry.axes[indices]*row, axis=1)
                                              for row in matrix[:3, :3]]) * factor
                low = (centers-extent).min(axis=0)
                high = (centers+extent).max(axis=0)
            elif entry.graph is not None:
                graph_bounds = self._graph_bounds(entry, ids)
                if graph_bounds is None:
                    continue
                low, high = graph_bounds
            else:
                geometry = self._surface_subset(entry, ids)
                if not geometry.GetNumberOfPoints():
                    continue
                points = vtk_to_numpy(geometry.GetPoints().GetData()) @ matrix[:3, :3].T + matrix[:3, 3]
                low, high = points.min(axis=0), points.max(axis=0)
            bounds.append((low, high))
        if not bounds:
            return None
        low = np.min([b[0] for b in bounds], axis=0)
        high = np.max([b[1] for b in bounds], axis=0)
        return tuple(float(v) for pair in zip(low, high) for v in pair)

    def center_selection(self, fit=False):
        bounds = self.selected_bounds()
        if bounds is None:
            return False
        self.view.navigation.stop()
        renderer = self.view.renderer
        camera = renderer.GetActiveCamera()
        if fit:
            self.view.fit_bounds(bounds)
        else:
            center = np.array([(bounds[i]+bounds[i+1])*.5 for i in (0, 2, 4)])
            delta = center - camera.GetFocalPoint()
            camera.SetPosition(*(np.asarray(camera.GetPosition())+delta))
            camera.SetFocalPoint(*center)
        renderer.ResetCameraClippingRange()
        self.view.request_render()
        return True

    def _display_position(self, position):
        widget = self.view.vtk_widget
        width, height = self.view.window.GetSize()
        return (position.x()*width/max(widget.width(), 1),
                (widget.height()-1-position.y())*height/max(widget.height(), 1))

    @staticmethod
    def _gesture_mode(modifiers):
        if modifiers & QtCore.Qt.AltModifier:
            return "subtract"
        if modifiers & QtCore.Qt.ControlModifier:
            return "add"
        return "replace"

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QtCore.QEvent.Resize:
            self._overlay.setGeometry(obj.rect())
        if kind in (QtCore.QEvent.Leave, QtCore.QEvent.Hide, QtCore.QEvent.FocusOut):
            self._overlay.hide()
        ruler = getattr(self.view, "distance", None)
        roi = getattr(self.view, "roi", None)
        if (not self.enabled or (ruler and ruler.GetEnabled())
                or (roi is not None and roi.requested_visible)):
            self._press = None
            return False
        if kind == QtCore.QEvent.KeyPress:
            mode = {QtCore.Qt.Key_1: "point", QtCore.Qt.Key_2: "circle",
                    QtCore.Qt.Key_Escape: "point"}.get(event.key())
            if mode is not None and not event.modifiers() & ~QtCore.Qt.KeypadModifier:
                if not event.isAutoRepeat():
                    self.view.navigation.stop()
                    self.set_mode(mode)
                return True  # Do not also pass digits to the native VTK style.
        if self.mode == "navigate":
            self._press = None
            return False
        if hasattr(event, "modifiers") and event.modifiers() & QtCore.Qt.ShiftModifier:
            self._press = None
            self._overlay.hide()
            return False  # 原 VolumeView._pick 继续处理 Shift 添加。
        if kind == QtCore.QEvent.Wheel and self.mode == "circle" and event.modifiers() & QtCore.Qt.ControlModifier:
            steps = event.angleDelta().y()/120.
            if steps:
                self.radius = float(np.clip(self.radius * 1.15**np.clip(steps, -100, 100), 4., 512.))
                self._overlay.radius = self.radius
                self._overlay.update()
            return True
        if kind == QtCore.QEvent.MouseMove:
            position = event.localPos()
            if self._press is not None:
                delta = position - self._press
                self._dragged |= delta.x()**2 + delta.y()**2 > 16
            if self.mode == "circle":
                self._overlay.center = position
                self._overlay.radius = self.radius
                self._overlay.show()
                self._overlay.update()
        elif kind == QtCore.QEvent.MouseButtonPress and event.button() == QtCore.Qt.LeftButton:
            self._press = event.localPos()
            self._dragged = False
        elif kind == QtCore.QEvent.MouseButtonRelease and event.button() == QtCore.Qt.LeftButton:
            start, self._press = self._press, None
            if start is not None:
                delta = event.localPos() - start
                if not self._dragged and delta.x()**2 + delta.y()**2 <= 16:
                    self.view.navigation.stop()
                    x, y = self._display_position(event.localPos())
                    mode = self._gesture_mode(event.modifiers())
                    if self.mode == "point":
                        self.pick_display(x, y, mode)
                    else:
                        scale = self.view.window.GetSize()[0]/max(obj.width(), 1)
                        self.circle_display(x, y, self.radius*scale, mode)
        return False  # 原生 trackball、惯性、平移及普通滚轮保留。
