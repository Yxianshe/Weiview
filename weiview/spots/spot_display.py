"""Display-only Spots glyph size; scientific geometry stays unchanged."""
import math
from numbers import Real
from collections.abc import Mapping


def validate_spot_scale(value):
    if isinstance(value,bool) or not isinstance(value,Real):raise ValueError('显示直径倍数须为有限数值。')
    try:factor=float(value)
    except (ValueError,OverflowError):raise ValueError('显示直径倍数须为有限数值。') from None
    if not math.isfinite(factor) or not .01<=factor<=100:raise ValueError('显示直径倍数须在0.01–100之间（1%–10000%）。')
    return factor


def apply_spot_scale(actor,value):
    factor=validate_spot_scale(value);mapper=actor.GetMapper()
    if mapper is None or not mapper.IsA('vtkGlyph3DMapper'):raise ValueError('显示直径比例仅适用于斑点球形显示。')
    if mapper.GetScaleFactor()==factor:return False
    mapper.SetScaleFactor(factor);return True


def validate_spot_display(parameters=None):
    """Portable appearance state; point size is in rendering pixels."""
    if parameters is None:parameters={}
    if not isinstance(parameters,Mapping) or parameters.keys()-{'mode','point_size'}:
        raise ValueError('斑点显示参数无效。')
    p=dict(mode='spheres',point_size=5.);p.update(parameters)
    if p['mode'] not in ('spheres','points'):raise ValueError('显示模式须为球体或中心点。')
    value=p['point_size']
    if isinstance(value,bool) or not isinstance(value,Real):raise ValueError('中心点大小须为有限数值。')
    try:value=float(value)
    except (ValueError,OverflowError):raise ValueError('中心点大小须为有限数值。') from None
    if not math.isfinite(value) or not 1<=value<=64:raise ValueError('中心点大小须在1–64屏幕像素之间。')
    p['point_size']=value
    return p


def apply_spot_display_style(actor,parameters=None):
    """Switch the tiny glyph source; scientific arrays and actor material stay put."""
    p=validate_spot_display(parameters);mapper=actor.GetMapper()
    if mapper is None or not mapper.IsA('vtkGlyph3DMapper'):raise ValueError('斑点显示模式仅适用于斑点实例。')
    current=getattr(actor,'_spot_display',dict(mode='spheres',point_size=5.))
    if p==current:return False
    if p['mode']!=current['mode'] and not hasattr(actor,'_spot_sphere_connection'):
        connection=mapper.GetInputConnection(1,0)
        if connection is None:raise ValueError('斑点缺少原始球体显示源。')
        actor._spot_sphere_connection=connection
        actor._spot_sphere_source=connection.GetProducer()
        actor._spot_scale_mode=mapper.GetScaleMode()
    if p['mode']=='points':
        if not hasattr(actor,'_spot_point_source'):
            import vtk
            source=vtk.vtkPolyData();points=vtk.vtkPoints();points.InsertNextPoint(0,0,0)
            cells=vtk.vtkCellArray();cells.InsertNextCell(1);cells.InsertCellPoint(0)
            source.SetPoints(points);source.SetVerts(cells);actor._spot_point_source=source
        if current['mode']!='points':
            actor._spot_sphere_point_size=actor.GetProperty().GetPointSize()
            mapper.SetSourceData(actor._spot_point_source);mapper.ScalingOff()
        actor.GetProperty().SetPointSize(p['point_size'])
    elif current['mode']!='spheres':
        mapper.SetSourceConnection(actor._spot_sphere_connection);mapper.SetScaleMode(actor._spot_scale_mode);mapper.ScalingOn()
        actor.GetProperty().SetPointSize(actor._spot_sphere_point_size)
    actor._spot_display=p
    return True
