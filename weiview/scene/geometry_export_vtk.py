"""Copy existing surface CPU arrays for the portable exporters; never render."""
import json
import math
import numpy as np
from vtk.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkFiltersCore import vtkTriangleFilter
from vtkmodules.vtkCommonCore import VTK_COLOR_MODE_DIRECT_SCALARS
from vtkmodules.vtkRenderingCore import VTK_SCALAR_MODE_USE_CELL_FIELD_DATA,VTK_GET_ARRAY_BY_NAME
from vtkmodules.vtkRenderingCore import VTK_SCALAR_MODE_USE_POINT_DATA, VTK_SCALAR_MODE_USE_POINT_FIELD_DATA


def snapshot_surface(obj,actor,unit):
    mapper=actor.GetMapper();poly=mapper.GetInput()
    if poly is None or poly.GetNumberOfVerts() or poly.GetNumberOfLines() or poly.GetNumberOfStrips():
        raise ValueError('当前对象包含未支持的非多边形几何。')
    points=poly.GetPoints();polys=poly.GetPolys();colors=None
    vertices=vtk_to_numpy(points.GetData()).copy() if points is not None else np.empty((0,3),np.float64)
    if mapper.GetScalarVisibility():
        if (mapper.GetScalarMode()!=VTK_SCALAR_MODE_USE_CELL_FIELD_DATA
                or mapper.GetColorMode()!=VTK_COLOR_MODE_DIRECT_SCALARS
                or mapper.GetArrayAccessMode()!=VTK_GET_ARRAY_BY_NAME or mapper.GetArrayName()!='instance_color'):
            raise ValueError('当前对象的活动颜色绑定暂不能导出。')
        array=poly.GetCellData().GetArray('instance_color')
        if array is None:raise ValueError('当前对象的颜色绑定暂不能导出。')
        colors=vtk_to_numpy(array).copy()
    matrix=actor.GetMatrix();prop=actor.GetProperty()
    return dict(name=obj['name'],unit=unit,vertices=vertices,
        offsets=vtk_to_numpy(polys.GetOffsetsArray()).copy(),indices=vtk_to_numpy(polys.GetConnectivityArray()).copy(),
        matrix=np.array([[matrix.GetElement(i,j) for j in range(4)] for i in range(4)]),
        color=prop.GetColor(),opacity=prop.GetOpacity(),colors=colors)


def snapshot_external(obj,actor,unit):
    """Copy every CPU part with the live parent×child transform; no data IO."""
    if not getattr(actor,'external_parts',None):raise ValueError('外部对象没有可导出的部件。')
    def matrix(prop):
        value=prop.GetMatrix();return np.array([[value.GetElement(i,j) for j in range(4)] for i in range(4)])
    parent=matrix(actor);entries=[]
    for index,part in enumerate(actor.external_parts):
        mapper=part.GetMapper();poly=mapper.GetInput();rgba=None
        if poly is None or poly.GetNumberOfVerts() or poly.GetNumberOfLines() or poly.GetNumberOfStrips():raise ValueError('外部对象包含未支持的非多边形几何。')
        points=poly.GetPoints();polys=poly.GetPolys();prop=part.GetProperty()
        if mapper.GetScalarVisibility():
            if mapper.GetScalarMode()!=VTK_SCALAR_MODE_USE_POINT_DATA or mapper.GetColorMode()!=VTK_COLOR_MODE_DIRECT_SCALARS:
                raise ValueError('外部对象的活动颜色绑定暂不能导出。')
            array=poly.GetPointData().GetScalars()
            if array is None:raise ValueError('外部对象缺少活动颜色数组。')
            rgba=vtk_to_numpy(array).copy()
            if rgba.ndim!=2 or rgba.shape[1] not in (3,4):raise ValueError('外部对象颜色需要RGB或RGBA。')
            if rgba.dtype==np.uint8:rgba=rgba.astype(float)/255
            if rgba.shape[1]==3:rgba=np.column_stack((rgba,np.ones(len(rgba))))
        normals=poly.GetPointData().GetNormals();kind='point'
        if normals is None:normals=poly.GetCellData().GetNormals();kind='cell'
        uv=poly.GetPointData().GetTCoords()
        entries.append(dict(name=obj['name']+f' · {index+1}',unit=unit,
            vertices=vtk_to_numpy(points.GetData()).copy() if points is not None else np.empty((0,3),np.float64),
            offsets=vtk_to_numpy(polys.GetOffsetsArray()).copy(),indices=vtk_to_numpy(polys.GetConnectivityArray()).copy(),
            matrix=parent@matrix(part),color=prop.GetDiffuseColor(),opacity=prop.GetOpacity(),colors=None,
            rgba=rgba,normals=None if normals is None else vtk_to_numpy(normals).copy(),normal_kind=kind,
            texcoords=None if uv is None else vtk_to_numpy(uv).copy(),solid=bool(prop.GetBackfaceCulling())))
    return entries


def snapshot_blender_mesh(obj, actor, unit):
    from weiview.scene.object_materials import material_from_actor

    mapper = actor.GetMapper()
    poly = mapper.GetInput()
    if poly is None:
        raise ValueError(f'{obj["name"]}没有可导出的网格。')
    triangles = vtkTriangleFilter()
    triangles.SetInputData(poly)
    triangles.PassVertsOff()
    triangles.PassLinesOff()
    triangles.Update()
    mesh = triangles.GetOutput()
    if not mesh.GetNumberOfPolys():
        raise ValueError(f'{obj["name"]}没有可导出的三角网格。')
    rgba, kind = None, None
    if mapper.GetScalarVisibility():
        mode = mapper.GetScalarMode()
        if mode == VTK_SCALAR_MODE_USE_CELL_FIELD_DATA:
            kind, array = 'cell', mesh.GetCellData().GetArray(mapper.GetArrayName())
        elif mode == VTK_SCALAR_MODE_USE_POINT_FIELD_DATA:
            kind, array = 'point', mesh.GetPointData().GetArray(mapper.GetArrayName())
        elif mode == VTK_SCALAR_MODE_USE_POINT_DATA:
            kind, array = 'point', mesh.GetPointData().GetScalars()
        else:
            array = None
        if (array is None or mapper.GetColorMode() != VTK_COLOR_MODE_DIRECT_SCALARS
                or array.GetNumberOfComponents() not in (3, 4)):
            raise ValueError(f'{obj["name"]}使用了当前无法导出的颜色绑定。')
        data = vtk_to_numpy(array)
        rgba = data.astype(float) / 255 if data.dtype == np.uint8 else data.astype(float)
        if rgba.shape[1] == 3:
            rgba = np.column_stack((rgba, np.ones(len(rgba))))
    source = actor.GetMatrix()
    matrix = np.array([[source.GetElement(i, j) for j in range(4)] for i in range(4)])
    prop = actor.GetProperty()
    normals = mesh.GetPointData().GetNormals() if prop.GetInterpolationAsString() != 'Flat' else None
    radii = mesh.GetPointData().GetArray('Radius') if obj['kind'] == 'filaments' else None
    extras = dict(weiview_length_unit=unit, weiview_kind=obj['kind'],
                  weiview_material=material_from_actor(actor))
    if radii is not None:
        graph = obj['result']
        extras['weiview_radius_by_node'] = json.dumps([(str(node), float(radius))
            for node, radius in zip(graph['node_ids'], graph['radii'])], separators=(',', ':'))
    return dict(name=obj['name'], points=vtk_to_numpy(mesh.GetPoints().GetData()).copy(), matrix=matrix,
                faces=vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3).copy(),
                normals=vtk_to_numpy(normals).copy() if normals is not None else None,
                radii=vtk_to_numpy(radii).copy() if radii is not None else None,
                color=prop.GetDiffuseColor(), opacity=float(prop.GetOpacity()), rgba=rgba, color_kind=kind,
                solid=bool(prop.GetBackfaceCulling()), extras=extras)


def snapshot_blender_camera(view, size=None):
    from weiview.scene.scene_lights import lights_from_appearance

    state = view.camera_state()
    camera = view.renderer.GetActiveCamera()
    size = size or tuple(view.renderer.GetSize())
    if min(size) <= 0:
        raise ValueError('请先打开三维工作区以读取相机尺寸。')
    if camera.GetUseHorizontalViewAngle():
        angle = math.radians(state['view_angle'])
        state['view_angle'] = math.degrees(2 * math.atan(math.tan(angle / 2) * size[1] / size[0]))
    lights = [light for light in lights_from_appearance(view.scene_appearance)
              if light['enabled'] and light['intensity'] > 0.]
    return dict(state, size=size, clipping=camera.GetClippingRange(), lights=lights)
