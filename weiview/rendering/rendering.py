"""VTK rendering. Scientific arrays remain separate from display representations."""
from time import perf_counter
import math
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from PyQt5 import QtCore, QtWidgets
from weiview.rendering.render_modes import DEFAULT_RENDER_MODE
from weiview.scene.object_materials import default_material

COLORS = [(0.30, 0.92, 0.54), (0.36, 0.57, 1.0), (1.0, 0.39, 0.36), (1.0, 0.80, 0.26)]
INSTANCE_COLORS = np.array([[56,143,219],[224,136,66],[62,184,141],[155,110,214],
                           [218,110,159],[112,173,65],[78,192,206],[205,173,61]],dtype=np.uint8)


VOLUME_PREVIEW_MAX_VOXELS = 24_000_000
FINE_VOLUME_TEXTURE_BYTES = 192 * 1024**2


def prepare_image(volumes, spacing, max_voxels=VOLUME_PREVIEW_MAX_VOXELS):
    """Build a retained MIP input, with zero-copy single-channel data when possible."""
    from weiview.rendering.volume_grid import VolumeGrid
    grid = VolumeGrid(volumes, spacing, max_voxels)
    grid.select('mip')
    return grid.image, grid.owner, max(grid.strides)


def _surface_display_labels(labels):
    """Map large raw IDs to one padded uint32 owner using bounded voxel blocks."""
    levels=[]
    # Buffered C iteration also handles negative strides and Fortran inputs
    # without flattening/copying a full uint64 volume or an int64 inverse.
    def blocks(operands,op_flags):
        return np.nditer(operands,flags=['external_loop','buffered','zerosize_ok'],
                         op_flags=op_flags,order='C',buffersize=65536)
    for block in blocks(labels,['readonly']):
        unique=np.unique(np.asarray(block,dtype=np.uint64))
        # Merge equal numbers of source blocks, rather than repeatedly sorting
        # the growing global ID table. Keep at most one array per level.
        level=0
        while level<len(levels) and levels[level] is not None:
            unique=np.union1d(levels[level],unique)
            levels[level]=None
            level+=1
        if level==len(levels):levels.append(unique)
        else:levels[level]=unique
    raw_ids=np.zeros(1,dtype=np.uint64)
    for unique in levels:
        if unique is not None:raw_ids=np.union1d(raw_ids,unique)
    if len(raw_ids)-1>np.iinfo(np.uint32).max:
        raise ValueError('Too many distinct surface labels for uint32 display IDs')
    owner=np.zeros(tuple(size+2 for size in labels.shape),dtype=np.uint32)
    with blocks([labels,owner[1:-1,1:-1,1:-1]],[['readonly'],['writeonly']]) as iterator:
        for source,target in iterator:
            target[:]=np.searchsorted(raw_ids,np.asarray(source,dtype=np.uint64))
    return owner,raw_ids


def make_surface(labels, spacing, color, opacity=0.85):
    # Keep one multi-label pass and the existing small-ID/bool fast path.
    # VTK contour values pass through double; only dense uint32 display IDs
    # may reach that API for raw IDs above uint32 (including adjacent uint64s).
    labels=np.asarray(labels)
    raw_ids=None
    if labels.size and int(labels.max())>np.iinfo(np.uint32).max:
        owner,raw_ids=_surface_display_labels(labels)
        ids=range(1,len(raw_ids))
    else:
        owner=np.pad(np.asarray(labels,dtype=np.uint32),1)
        ids=np.unique(labels);ids=ids[ids>0]
    image=vtk.vtkImageData();image.SetDimensions(*owner.shape[::-1]);image.SetSpacing(*spacing)
    image.GetPointData().SetScalars(numpy_to_vtk(owner.ravel(),deep=False))
    image.SetOrigin(*(-np.asarray(spacing,dtype=float)))
    contour = vtk.vtkSurfaceNets3D()
    contour.SetInputData(image)
    for i,value in enumerate(ids):contour.SetValue(i,int(value))
    contour.SmoothingOff()
    if len(ids):contour.Update()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(contour.GetOutput() if len(ids) else vtk.vtkPolyData())
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    actor.GetProperty().SetSpecular(default_material('surface')['specular'])
    actor._owners = (image, owner, contour)
    actor._label_shading = 'facets'
    boundaries=mapper.GetInput().GetCellData().GetArray('BoundaryLabels')
    if raw_ids is not None and boundaries is not None:
        # Both columns are public raw IDs: SceneSelection reads the pair for
        # picking/subsets, while color_instances reads the first-column IDs.
        restored=numpy_to_vtk(raw_ids[vtk_to_numpy(boundaries)],deep=True)
        restored.SetName('BoundaryLabels')
        mapper.GetInput().GetCellData().SetScalars(restored)
        boundaries=restored
    actor._instance_ids=vtk_to_numpy(boundaries)[:,0].copy() if boundaries else np.empty(0,np.uint32)
    actor._color_association='cell'
    actor._instance_coloring=dict(field='uniform',settings=None)
    return actor


def make_spots(points, radii, color, ids=None, *, radii_xyz=None):
    if radii_xyz is not None:
        from weiview.spots.spot_geometry import axes_for_spots
        radii_xyz = axes_for_spots(dict(points=points, radii=radii, radii_xyz=radii_xyz))
    points = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
    poly = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(points, deep=True))
    poly.SetPoints(pts)
    scales = numpy_to_vtk(np.asarray(radii if radii_xyz is None else radii_xyz, dtype=np.float32), deep=True)
    scales.SetName("radius")
    poly.GetPointData().SetScalars(scales)
    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(1)
    sphere.SetThetaResolution(14)
    sphere.SetPhiResolution(10)
    mapper = vtk.vtkGlyph3DMapper()
    mapper.SetInputData(poly)
    mapper.SetSourceConnection(sphere.GetOutputPort())
    if radii_xyz is None:
        mapper.SetScaleModeToScaleByMagnitude()
    else:
        mapper.SetScaleModeToScaleByVectorComponents()
        mapper.OrientOff()
    mapper.SetScaleArray("radius")
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetSpecular(default_material('spots')['specular'])
    if ids is None:
        actor._instance_ids=np.arange(1,len(points)+1,dtype=np.uint64)
    else:
        try:actor._instance_ids=np.asarray(ids,dtype=np.uint64)
        except OverflowError:actor._instance_ids=np.asarray(ids,dtype=object)
    actor._color_association='point'
    actor._instance_coloring=dict(field='uniform',settings=None)
    return actor


def make_mesh_surface(result,color,opacity=.85,*,smooth_lighting=False):
    """Keep physical double vertices and exact per-triangle instance IDs."""
    from weiview.surfaces.surface_mesh import mesh_arrays
    vertices,triangles,ids=mesh_arrays(result)
    poly=vtk.vtkPolyData();points=vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices,dtype=np.float64),deep=True))
    poly.SetPoints(points)
    connections=np.array(triangles,dtype=np.int64,order='C',copy=True)
    offsets=np.arange(0,connections.size+1,3,dtype=np.int64)
    cells=vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(offsets,deep=False),numpy_to_vtkIdTypeArray(connections.ravel(),deep=False))
    poly.SetPolys(cells)
    identifiers=numpy_to_vtk(np.ascontiguousarray(ids,dtype=np.uint64),deep=True)
    identifiers.SetName('SurfaceId');poly.GetCellData().SetScalars(identifiers)
    if smooth_lighting and len(triangles):
        normals = vtk.vtkTriangleMeshPointNormals()
        normals.SetInputData(poly)
        normals.Update()
        poly.GetPointData().SetNormals(normals.GetOutput().GetPointData().GetNormals())
    mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(poly);mapper.ScalarVisibilityOff()
    actor=vtk.vtkActor();actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color);actor.GetProperty().SetOpacity(opacity)
    actor.GetProperty().SetSpecular(default_material('surface')['specular'])
    actor._owners=(connections,offsets)
    actor._instance_ids=vtk_to_numpy(identifiers)
    actor._color_association='cell';actor._instance_coloring=dict(field='uniform',settings=None)
    return actor


def make_filaments(points, edges, color):
    poly = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.asarray(points, dtype=np.float32).reshape(-1, 3), deep=True))
    poly.SetPoints(pts)
    lines = vtk.vtkCellArray()
    connections=np.ascontiguousarray(edges,dtype=np.int64).reshape(-1,2)
    offsets=np.arange(0,connections.size+1,2,dtype=np.int64)
    lines.SetData(numpy_to_vtkIdTypeArray(offsets,deep=False),numpy_to_vtkIdTypeArray(connections.ravel(),deep=False))
    poly.SetLines(lines)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetLineWidth(2.0)
    actor._owners=(connections,offsets)
    return actor


def color_instances(actor, rows, mode='uniform', field=None, *, settings=None, prepared=None, palette_blend=None):
    """Direct per-instance colors; scalar measurements remain unmodified."""
    mapper=actor.GetMapper()
    from weiview.scene.object_scalar_colors import normalize_coloring, normalize_palette_blend
    state=normalize_coloring(dict(field=mode if mode in ('uniform','id','classification') else field,settings=settings))
    blend=normalize_palette_blend(palette_blend)
    if blend is not None and state['field'] in ('uniform','id','classification'):raise ValueError('连续色带仅适用于数值统计字段。')
    ids=getattr(actor,'_instance_ids',np.empty(0,np.uint32))
    binding=(id(rows),id(ids))
    if mode=='uniform':mapper.ScalarVisibilityOff();actor._instance_coloring=state;actor._instance_palette_blend=None;actor._instance_color_binding=binding;return
    if not len(ids):actor._instance_coloring=state;actor._instance_palette_blend=blend;actor._instance_color_binding=binding;return
    if prepared is not None:
        if prepared.source_ids is not ids or prepared.rows is not rows:raise ValueError('颜色准备与当前实例或统计来源不一致。')
        unique,inverse=prepared.unique,prepared.inverse
    else:unique,inverse=np.unique(ids,return_inverse=True)
    if mode=='id':
        colors=INSTANCE_COLORS[np.asarray(unique%len(INSTANCE_COLORS),dtype=np.intp)]
    elif mode=='classification':
        by_id={int(row['id']):row.get('classification_color','') for row in rows}
        palette={}
        for color in by_id.values():
            if not isinstance(color,str) or color in palette:continue
            try:
                palette[color]=tuple(int(color[i:i+2],16) for i in (1,3,5)) if len(color)==7 and color.startswith('#') else (150,150,150)
            except ValueError:palette[color]=(150,150,150)
        colors=np.asarray([palette.get(by_id.get(int(i)),(150,150,150)) for i in unique],dtype=np.uint8)
    else:
        from weiview.scene.object_scalar_colors import colors_for_instances
        colors=colors_for_instances(unique,rows,field,settings,palette_blend=blend) if prepared is None else prepared.unique_rgb(field,settings,palette_blend=blend)
    array=numpy_to_vtk(np.ascontiguousarray(colors[inverse]),deep=True);array.SetName('instance_color')
    if getattr(actor,'_color_association','point')=='cell':
        mapper.GetInput().GetCellData().AddArray(array);mapper.SetScalarModeToUseCellFieldData()
    else:
        mapper.GetInput().GetPointData().AddArray(array);mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectColorArray('instance_color');mapper.SetColorModeToDirectScalars();mapper.ScalarVisibilityOn()
    actor._instance_coloring=state
    actor._instance_palette_blend=blend
    actor._instance_color_binding=binding


class CanvasInteractor(QVTKRenderWindowInteractor):
    """Keep VTK sizes and event pixels tied to this canvas's Qt screen."""
    def _getPixelRatio(self):
        # The upstream helper follows the global cursor, which may be on a
        # different monitor during background work or a screen transition.
        return self.devicePixelRatioF()


class VolumeView(QtWidgets.QWidget):
    channelsChanged = QtCore.pyqtSignal()
    volumeGridChanged = QtCore.pyqtSignal()
    scalarGridChanged = QtCore.pyqtSignal(object)
    frameRendered = QtCore.pyqtSignal(float)
    picked = QtCore.pyqtSignal(float, float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.vtk_widget = CanvasInteractor(self)
        layout.addWidget(self.vtk_widget)
        self.window = self.vtk_widget.GetRenderWindow()
        self.window.SetAlphaBitPlanes(1)
        self.window.SetMultiSamples(0)
        self.renderer = vtk.vtkRenderer()
        self.renderer.GetActiveCamera().SetViewAngle(45)
        self.renderer.SetBackground(0.055, 0.065, 0.075)
        self.renderer.SetBackground2(0.11, 0.12, 0.13)
        self.renderer.GradientBackgroundOn()
        self.renderer.UseFXAAOn()
        self.renderer.SetMaximumNumberOfPeels(16)
        self.renderer.SetOcclusionRatio(0.)
        from weiview.scene.scene_appearance import normalize_scene_appearance
        self.scene_appearance=normalize_scene_appearance()
        self.scene_light=vtk.vtkLight()
        self.scene_light.SetLightTypeToHeadlight()
        self._scene_extra_lights={}
        self.renderer.AddLight(self.scene_light)
        self.renderer.AutomaticLightCreationOff()
        self.window.AddRenderer(self.renderer)
        self.interactor = self.window.GetInteractor()
        self.style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(self.style)
        # Match the manual: left drag rotate, right drag pan, wheel zoom.
        self.style.AddObserver("RightButtonPressEvent", lambda o,e: self.style.OnMiddleButtonDown())
        self.style.AddObserver("RightButtonReleaseEvent", lambda o,e: self.style.OnMiddleButtonUp())
        self.interactor.AddObserver("StartInteractionEvent", self._interacting)
        self.interactor.AddObserver("EndInteractionEvent", self._settled)
        self.interactor.AddObserver("LeftButtonPressEvent", self._pick, 1)
        # Preview and animation capture share this mapper. The fixed-point
        # mapper can introduce dark block seams in dependent RGBA MIP.
        self.mapper = vtk.vtkGPUVolumeRayCastMapper()
        self.mapper.SetColorRangeType(vtk.vtkGPUVolumeRayCastMapper.NATIVE)
        self.mapper.SetScalarOpacityRangeType(vtk.vtkGPUVolumeRayCastMapper.NATIVE)
        self.mapper.AutoAdjustSampleDistancesOff()
        self.prop = vtk.vtkVolumeProperty()
        self.prop.IndependentComponentsOn()
        self.prop.SetInterpolationTypeToLinear()
        self.volume = vtk.vtkVolume()
        self.volume.SetMapper(self.mapper)
        self.volume.SetProperty(self.prop)
        self.renderer.AddVolume(self.volume)
        self.volume.SetVisibility(False)
        self.axes = vtk.vtkOrientationMarkerWidget()
        self.axes.SetOrientationMarker(vtk.vtkAxesActor())
        self.axes.SetInteractor(self.interactor)
        self.axes.SetViewport(0, 0, 0.16, 0.22)
        self.outline = None
        self.frame = None
        self.objects = {}
        self.image = self.owner = None
        self._volume_grid = None
        self.step = 1
        self.spacing = (1, 1, 1)
        self.channels = []
        self._transfer_keys = {}
        self._color_keys = {}
        self._opacity_keys = {}
        self._legend_luts = {}
        self._display_sigma = 0.
        self._volume_fill = False
        self._transfer_mapping = None
        self._scalar_input = None
        self.mode = DEFAULT_RENDER_MODE
        self.optimized = True
        from weiview.rendering.adaptive_quality import AdaptiveQuality
        self.adaptive=AdaptiveQuality()
        self.render_started=None
        self._last_render_started=None
        self.window.AddObserver('StartEvent',self._render_started)
        self.window.AddObserver('EndEvent',self._render_finished)
        self.render_timer = QtCore.QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.render_timer.timeout.connect(self._render_pending)
        # Native VTK mouse/paint callbacks must not draw once per input event.
        # RenderEvent is emitted even with EnableRenderOff (VTK redirect API).
        self.interactor.EnableRenderOff()
        self.interactor.AddObserver('RenderEvent', self.request_render)
        self.distance = None
        self.initialized = False
        self._rotation_center = None
        from weiview.rendering.navigation import InertialOrbit
        self.navigation=InertialOrbit(self)
        from weiview.scene.roi_box import RoiBox
        self.roi=RoiBox(self)
        from weiview.scene.scene_selection import SceneSelection
        self.selection=SceneSelection(self)
        from weiview.scene.scene_text import SceneTextLayer
        self.scene_text=SceneTextLayer(self)
        from weiview.rendering.volume_legend import VolumeLegend
        self.legend=VolumeLegend(self)
        self.scalar_result=None
        self.scalar_transfer=None
        self.colorbar_component=0
        self.colorbar_title='强度'

    def showEvent(self,event):
        super().showEvent(event)
        self.request_render()

    def hideEvent(self,event):
        self.render_timer.stop()
        super().hideEvent(event)

    def initialize(self):
        if self.initialized:
            return
        self.vtk_widget.Initialize()
        self.axes.SetEnabled(1)
        self.axes.InteractiveOff()
        self.initialized = True

    def _pick(self, obj, event):
        if self.interactor.GetShiftKey():
            x, y = self.interactor.GetEventPosition()
            picker = vtk.vtkCellPicker()
            picker.SetTolerance(0.008)
            if picker.Pick(x, y, 0, self.renderer):
                self.picked.emit(*picker.GetPickPosition())

    def set_data(self, volumes, spacing, channels, reset=True, max_voxels=None,*,unit='',crop=None):
        self.clear_scalar_display()
        from weiview.rendering.volume_transfer import profile_for
        for state in channels:profile_for(state,self.mode)
        self.navigation.stop()
        self.initialize()
        if len(volumes) > 4:
            raise ValueError("一次体渲染最多显示 4 个通道；可在通道选择中切换。")
        from weiview.rendering.volume_grid import VolumeGrid, texture_dtype
        if max_voxels is None:
            # Keep the original float32 budget and spend fewer bytes per
            # 8- and 16-bit component. Count every channel before upload.
            budget = (FINE_VOLUME_TEXTURE_BYTES if self.scene_appearance['volume_quality'] == 'fine'
                      else 4 * VOLUME_PREVIEW_MAX_VOXELS)
            max_voxels = budget // texture_dtype(volumes).itemsize
        grid = VolumeGrid(volumes, spacing, max_voxels)
        grid.select(self.mode, None if self.adaptive.active else crop)
        self.image, self.owner, self.step = grid.image, grid.owner, max(grid.strides)
        self._volume_grid = grid
        self._set_crop_planes(crop)
        self.mapper.SetScalarModeToDefault()
        self._display_sigma = 0.
        self.spacing = spacing
        self.channels = channels
        self.mapper.SetInputData(self.image)
        self.volume.SetVisibility(self.scene_appearance['volume_visible'])
        self._apply_sampling()
        self.set_mode(self.mode)
        self.update_transfer(channels)
        if self.frame is None:
            from weiview.scene.scene_frame import SceneFrame
            self.frame=SceneFrame(self.renderer);self.outline=self.frame.actor
        self.frame.set_grid(volumes[0].shape,spacing,unit)
        self.frame.set_style(self.scene_appearance['frame_style'],visible=self.scene_appearance['frame_visible'])
        self.volumeGridChanged.emit()
        if reset:
            self.fit(isometric=True)
        self.request_render()

    def update_transfer(self, channels):
        if self.scalar_result is not None:
            if self.scalar_transfer is not None:self.scalar_transfer(channels)
            return
        from weiview.rendering.volume_display import apply_transfer
        self.channels = channels
        before=self.prop.GetMTime()
        for c, state in enumerate(channels):
            self.prop.SetComponentWeight(c, 1.0 if state.get('visible', True) else 0.0)
            self.prop.SetScalarOpacityUnitDistance(c, min(self.spacing))
        apply_transfer(self, channels)
        mapping_changed=self._update_transfer_mapping(channels)
        if self.prop.GetMTime()!=before or mapping_changed:self.request_render()
        self.channelsChanged.emit()
        self.update_colorbar()

    def set_colorbar_visible(self,visible):
        self.legend.set_visible(visible)
        self.request_render()

    def update_colorbar(self):
        if self.scalar_result is None and self.channels:
            c=min(self.colorbar_component,len(self.channels)-1)
            self.legend.set_lookup_table(self._legend_luts[c],self.colorbar_title)

    def set_display(self,result,*,reset=False):
        from weiview.scalar.lifetime_rendering import set_scalar_display
        set_scalar_display(self,result,reset=reset)

    def clear_scalar_display(self):
        if self.scalar_result is None:return
        from weiview.scalar.lifetime_rendering import clear_scalar_input
        clear_scalar_input(self)
        self.scalar_result=None
        self.prop.IndependentComponentsOn()
        self._transfer_keys.clear();self._color_keys.clear();self._opacity_keys.clear()
        self._transfer_mapping=None
        axes=self.axes.GetOrientationMarker()
        for axis in 'XYZ':getattr(axes,f'Set{axis}AxisLabelText')(axis)

    def _update_transfer_mapping(self, channels):
        from weiview.rendering.volume_display import DEPTH_CUE
        # Native LUTs cover the display window rather than the full data range.
        # VTK still supplies data-normalized scalars to computeColor/Opacity;
        # convert only their lookup coordinates, leaving ray samples/gradients
        # intact. in_scalarsRange is refreshed by VTK for every uploaded input.
        windows=tuple(self._transfer_keys[c][:2] for c in range(len(channels)))
        if windows==self._transfer_mapping:return False
        shader=self.volume.GetShaderProperty()
        uniforms=shader.GetFragmentCustomUniforms()
        uniforms.SetUniform4f('wvWindowLow',[w[0] for w in windows]+[0.]*(4-len(windows)))
        uniforms.SetUniform4f('wvWindowInverse',[1./(w[1]-w[0]) for w in windows]+[1.]*(4-len(windows)))
        if self._transfer_mapping is None or len(windows)!=len(self._transfer_mapping):
            body=''
            for c in range(len(windows)):
                source='scalar.w' if len(windows)==1 else f'scalar[{c}]'
                body+=f'\n  mapped[{c}] = clamp(({source} * (in_scalarsRange[{c}].y - in_scalarsRange[{c}].x) + in_scalarsRange[{c}].x - wvWindowLow[{c}]) * wvWindowInverse[{c}], 0.0, 1.0);'
            if len(windows)==1:body+='\n  mapped = vec4(mapped.x);'
            mapping='\nvec4 wvTransferCoordinates(vec4 scalar) {\n  vec4 mapped = scalar;'+body+'\n  return mapped;\n}\n'
            # Keep VTK's original functions and lighting. The macros are placed
            # after each wrapper so the wrapper calls the original exactly once.
            args=', int component' if len(windows)>1 else ''
            forward=', component' if len(windows)>1 else ''
            for name,result,extra in (('Opacity','float',''),('Color','vec4',', float opacity')):
                marker=f'//VTK::Compute{name}::Dec'
                opacity=', opacity' if name=='Color' else ''
                cue = DEPTH_CUE if name == 'Color' else ''
                wrapper=(f'\n{result} wv{name}(vec4 scalar{extra}{args}) {{\n'
                         f'  {result} wvValue = compute{name}(wvTransferCoordinates(scalar){opacity}{forward});\n'
                         f'{cue}  return wvValue;\n}}\n'
                         f'#define compute{name} wv{name}\n')
                shader.AddFragmentShaderReplacement(marker,True,marker+(mapping if name=='Opacity' else '')+wrapper,False)
        self._transfer_mapping=windows
        return True

    def set_mode(self, mode):
        from weiview.rendering.render_modes import validate_render_mode
        mode=validate_render_mode(mode)
        from weiview.rendering.volume_display import apply_transfer, select_volume_style
        scalar=self.scalar_result is not None
        self.mode = mode
        if not scalar and self._volume_grid is not None:
            self._select_volume_grid()
        if mode == 'mip':
            self.mapper.SetBlendModeToMaximumIntensity()
        else:
            self.mapper.SetBlendModeToComposite()
        select_volume_style(self)
        if scalar:
            from weiview.scalar.lifetime_rendering import set_scalar_input
            set_scalar_input(self,mode=='mip')
        for c in range(1 if scalar else max(1,len(self.channels))):
            self.prop.SetShade(c, mode in ('shaded','shadow'))
        self._apply_volume_lighting()
        self._apply_scene_compositing()
        self._apply_sampling()
        if not scalar and self.channels:
            apply_transfer(self, self.channels)
            self.update_colorbar()
        self.request_render()

    def set_scene_appearance(self, state=None, *, mode=None):
        from weiview.scene.scene_appearance import normalize_scene_appearance
        state=normalize_scene_appearance(state)
        if state['background']!=self.scene_appearance['background']:
            gradient=state['background']=='gradient'
            self.renderer.SetGradientBackground(gradient)
            self.renderer.SetBackground(*((.055,.065,.075) if gradient else (0.,0.,0.)))
        refresh_style = state.get('volume_style') != self.scene_appearance.get('volume_style')
        shading = state.get('label_shading', 'facets')
        if shading != self.scene_appearance.get('label_shading', 'facets'):
            from weiview.rendering.surface_lighting import set_label_shading
            # Include uncommitted creation previews, also owned by this renderer.
            for actor in self.renderer.GetActors():
                set_label_shading(actor, shading)
        self.scene_appearance=state
        if mode is None and refresh_style and self.scalar_result is None and self.image is not None:
            from weiview.rendering.volume_display import apply_transfer, select_volume_style
            select_volume_style(self)
            apply_transfer(self, self.channels)
            self.update_colorbar()
        self.volume.SetVisibility(state['volume_visible'] and self.image is not None)
        if self.frame is not None:self.frame.set_style(state['frame_style'],visible=state['frame_visible'] and self.image is not None)
        self._apply_scene_lights(state)
        if mode is not None:
            self.set_mode(mode)
            return
        self._apply_volume_lighting()
        self._apply_scene_compositing()
        self._apply_sampling()
        self.request_render()

    def _apply_volume_lighting(self):
        from weiview.rendering.volume_lighting import CLASSIC_LIGHTING
        scalar = self.scalar_result is not None
        config = (None if scalar else self.scene_appearance.get('volume_lighting')) or CLASSIC_LIGHTING
        for channel in range(1 if scalar else max(1, len(self.channels))):
            self.prop.SetAmbient(channel, config['ambient'])
            self.prop.SetDiffuse(channel, config['diffuse'])
            self.prop.SetSpecular(channel, config['specular'])
            self.prop.SetSpecularPower(channel, config['specular_power'])

    def _apply_scene_compositing(self):
        structure = self.scene_appearance['scene_rendering'] == 'structure'
        self.renderer.SetUseDepthPeeling(structure)
        # Composite volumes can be integrated over separate ray intervals.
        # MIP must find one maximum across the whole ray, including FLIM.
        self.renderer.SetUseDepthPeelingForVolumes(structure and self.mode in ('blend', 'shaded'))

    def _apply_scene_lights(self,state):
        from weiview.scene.scene_lights import light_direction, lights_from_appearance
        values=lights_from_appearance(state)
        wanted={value['id'] for value in values[1:]}
        for identity in list(self._scene_extra_lights):
            if identity not in wanted:self.renderer.RemoveLight(self._scene_extra_lights.pop(identity))
        if not values:self.scene_light.SetSwitch(False);return
        for slot,value in enumerate(values):
            if slot==0:light=self.scene_light
            else:
                light=self._scene_extra_lights.get(value['id'])
                if light is None:
                    light=vtk.vtkLight();self._scene_extra_lights[value['id']]=light;self.renderer.AddLight(light)
            light.SetTransformMatrix(None);light.SetPositional(False)
            if value['space']=='data':light.SetLightTypeToSceneLight()
            elif value['azimuth']==0 and value['elevation']==0:light.SetLightTypeToHeadlight()
            else:light.SetLightTypeToCameraLight()
            light.SetPosition(*light_direction(value));light.SetFocalPoint(0.,0.,0.)
            light.SetColor(*value['color']);light.SetIntensity(value['intensity']);light.SetSwitch(value['enabled'])

    def _interacting(self, *_):
        if self.optimized:
            self.adaptive.begin()
            self._apply_sampling()

    def _settled(self, *_):
        if self.navigation.coasting and self.optimized:return
        self.adaptive.end()
        if self.mapper.GetCropping():
            self._refresh_crop()
        self._apply_sampling()
        self.request_render()

    def _apply_sampling(self):
        from weiview.rendering.surface_lighting import apply_contact_shadows
        from weiview.scene.scene_appearance import QUALITY_STEPS
        apply_contact_shadows(self)
        # Secondary shadow rays dominate interactive cost. Keep normal
        # gradient lighting while moving, and restore the selected shadow
        # shader when settled/captured without changing its saved mode.
        shadow=self.mode=='shadow' and not self.adaptive.active
        quality = self.scene_appearance['volume_quality']
        fine = self.scalar_result is None and quality == 'fine'
        lighting = self.scene_appearance.get('volume_lighting') if self.scalar_result is None else None
        mix = lighting['shadow_mix'] if lighting is not None else (.17 if fine else .25)
        reach = lighting['shadow_reach'] if lighting is not None else (.27 if fine else .35)
        self.mapper.SetVolumetricScatteringBlending(mix if shadow else 0.)
        self.mapper.SetGlobalIlluminationReach(reach if shadow else 0.)
        distance=self.adaptive.scale
        self.mapper.SetImageSampleDistance(distance)
        base = .28 if fine and not self.adaptive.active else QUALITY_STEPS[quality]
        image = self.mapper.GetInput()
        spacing = image.GetSpacing() if image is not None else self.spacing
        self.mapper.SetSampleDistance(min(spacing) * (base + .9 * (distance - 1)))

    def _render_started(self,*_):
        self.render_started=perf_counter()
        self._last_render_started=self.render_started

    def _render_finished(self,*_):
        if self.render_started is None:return
        milliseconds=(perf_counter()-self.render_started)*1000
        self.render_started=None
        before=self.adaptive.scale;self.adaptive.observe(milliseconds)
        if self.adaptive.scale!=before:self._apply_sampling()
        self.frameRendered.emit(milliseconds)

    def set_optimized(self, enabled):
        self.optimized = enabled
        if enabled and self.navigation.coasting:self._interacting()
        else:self._settled()

    def fit(self, isometric=False):
        self.navigation.stop()
        if isometric:self.set_rotation_center(None)
        if self.image is None:
            return
        camera = self.renderer.GetActiveCamera()
        if isometric:
            b = self.image.GetBounds()
            center = np.array([(b[i]+b[i+1])*0.5 for i in (0,2,4)])
            camera.SetFocalPoint(*center)
            camera.SetPosition(*(center + np.array([1, -1, 0.8])*max(b[1]-b[0], b[3]-b[2], b[5]-b[4], 1)*2))
            camera.SetViewUp(0, 0, 1)
        self.fit_bounds()

    def fit_bounds(self,bounds=None):
        """Native sphere fit shared by the main view, selections and previews."""
        self.navigation.stop()
        camera=self.renderer.GetActiveCamera()
        angle=camera.GetViewAngle()
        if bounds is None:self.renderer.ResetCamera()
        else:self.renderer.ResetCamera(bounds)
        # VTK9.7 ResetCamera sets30° and fits a bounding sphere. Retain that
        # native fit while correcting focal distance for the requested FOV.
        if not camera.GetParallelProjection():
            aspect=self.renderer.GetAspect()[0]
            factor=(1/aspect if aspect>=1 else 1) if camera.GetUseHorizontalViewAngle() else min(1,aspect)
            old_half=math.atan(math.tan(math.radians(camera.GetViewAngle())/2)*factor)
            new_half=math.atan(math.tan(math.radians(angle)/2)*factor)
            focal=np.asarray(camera.GetFocalPoint());offset=np.asarray(camera.GetPosition())-focal
            camera.SetPosition(*(focal+offset*math.sin(old_half)/math.sin(new_half)))
        camera.SetViewAngle(angle)
        if bounds is None:self.renderer.ResetCameraClippingRange()
        else:self.renderer.ResetCameraClippingRange(bounds)
        self.request_render()

    def orient(self, plane):
        self.navigation.stop()
        if self.image is None:
            return
        b = self.image.GetBounds()
        center = np.array([(b[i]+b[i+1])*0.5 for i in (0,2,4)])
        direction = {'XY': (0,0,1), 'XZ': (0,-1,0), 'YZ': (1,0,0)}[plane]
        cam = self.renderer.GetActiveCamera()
        cam.SetFocalPoint(*center)
        cam.SetPosition(*(center + np.array(direction)*1000))
        cam.SetViewUp(*( (0,1,0) if plane == 'XY' else (0,0,1)))
        self.fit()

    def set_parallel(self, enabled):
        self.navigation.stop()
        self.renderer.GetActiveCamera().SetParallelProjection(enabled)
        self.request_render()

    def volume_grid_info(self):
        """Display-only dimensions and pitch, independent of source calibration."""
        if self.image is None or self.scalar_result is not None:
            return None
        grid = self._volume_grid
        sampling = 'native' if self.step == 1 else ('block_max' if self.mode == 'mip' else 'block_mean')
        return dict(sampling=sampling, stride_xyz=grid.strides if grid else (1, 1, 1),
                    dimensions_xyz=self.image.GetDimensions(), spacing_xyz=self.image.GetSpacing(),
                    origin_xyz=self.image.GetOrigin(), cropped=bool(grid and grid.cropped))

    def _select_volume_grid(self):
        crop = None
        if self.mapper.GetCropping() and not self.adaptive.active:
            crop = self.mapper.GetCroppingRegionPlanes()
        grid = self._volume_grid
        if not grid.select(self.mode, crop):
            return False
        self.owner, self.step = grid.owner, max(grid.strides)
        self.mapper.SetScalarModeToDefault()
        self._display_sigma = 0.
        self.volumeGridChanged.emit()
        return True

    def _refresh_crop(self):
        if self.mode == 'mip' and self.scalar_result is not None:
            # Reuse the overview during a drag, refine once when released.
            from weiview.scalar.lifetime_rendering import set_scalar_input
            set_scalar_input(self, True, preview=self.adaptive.active)
        elif self._volume_grid is not None and self._select_volume_grid():
            from weiview.rendering.volume_display import select_volume_style
            select_volume_style(self)

    def _set_crop_planes(self, bounds):
        if bounds is None:
            self.mapper.CroppingOff()
        else:
            self.mapper.SetCroppingRegionPlanes(*bounds)
            self.mapper.SetCroppingRegionFlagsToSubVolume()
            self.mapper.CroppingOn()

    def set_crop(self, bounds=None):
        self._set_crop_planes(bounds)
        self._refresh_crop()
        self._apply_sampling()
        self.request_render()

    def make_actor(self,kind,result,spacing,color):
        if kind=='external':
            from weiview.scene.external_rendering import make_external_actor
            return make_external_actor(result)
        if kind in ('surface', 'cells'):
            from weiview.surfaces.surface_mesh import is_mesh_result
            if is_mesh_result(result):
                if kind!='surface':raise ValueError('纯三角网格当前用于表面对象。')
                actor=make_mesh_surface(result,color)
            else:
                from weiview.surfaces.surface_construction import constructed_mesh
                constructed=constructed_mesh(result,spacing)
                if constructed is not None:
                    actor=make_mesh_surface(constructed,color,smooth_lighting=True)
                else:
                    from weiview.rendering.surface_lighting import set_label_shading
                    actor=make_surface(result['labels'],spacing,color)
                    set_label_shading(actor, self.scene_appearance.get('label_shading', 'facets'))
        elif kind == 'spots':
            actor = make_spots(result['points'], result['radii'], color,ids=[row['id'] for row in result['rows']], radii_xyz=result.get('radii_xyz'))
        elif kind == 'filaments' and 'filament_meta' in result:
            from weiview.filaments.filament_rendering import make_graph_actor
            display = result['filament_meta'].get('display', {})
            actor = make_graph_actor(result, color, **{key: display[key] for key in
                ('tubes', 'show_segments', 'show_spines', 'color_by', 'show_somas', 'soma_mode',
                 'show_seeds','seed_response_cutoff','seed_probability_cutoff','seed_only_kept',
                 'show_spine_heads','spine_response_cutoff','spine_probability_cutoff','spine_only_kept') if key in display})
        elif kind=='tracks':
            from weiview.tracking.tracking_rendering import make_tracks_actor
            display=result.get('track_meta',{}).get('display',{})
            actor=make_tracks_actor(result,color,**{key:display[key] for key in ('color_by','show_points','show_links','show_divisions','show_merges') if key in display})
        else:
            actor = make_filaments(result['points'], result['edges'], color)
        return actor

    def add_object(self, key, kind, result, spacing, color):
        actor=self.make_actor(kind,result,spacing,color)
        self.objects[key] = actor
        self.renderer.AddActor(actor)
        self.selection.register(key,kind,result,spacing,actor)
        if kind=='external':result.pop('_external_display',None)
        self.request_render()
        return actor

    def clear_data(self):
        self.navigation.stop()
        self.roi.set_visible(False)
        if self.distance is not None:self.distance.Off()
        self.clear_scalar_display()
        self.mapper.RemoveAllInputs()
        self.volume.SetVisibility(False)
        self.image=self.owner=None
        self._volume_grid = None
        self.volumeGridChanged.emit()
        self.channels=[]
        self.legend.set_visible(False)
        self.set_crop()

    def clear_objects(self):
        self.scene_text.invalidate()
        self.selection.clear()
        for a in self.objects.values():
            self.renderer.RemoveActor(a)
        self.objects.clear()
        self.request_render()

    def remove_object(self, key):
        self.scene_text.invalidate()
        self.selection.remove(key)
        if key in self.objects:
            self.renderer.RemoveActor(self.objects.pop(key))
            self.request_render()

    def set_object_visible(self, key, enabled, *, refresh_selection=True):
        if key in self.objects:
            self.objects[key].SetVisibility(enabled)
            if refresh_selection:self.selection.refresh_visibility()
            self.request_render()

    def set_ruler(self, enabled):
        self.navigation.stop()
        if enabled:self.roi.set_visible(False)
        if self.distance is None:
            self.distance = vtk.vtkDistanceWidget()
            self.distance.SetInteractor(self.interactor)
            self.distance.CreateDefaultRepresentation()
            self.distance.GetRepresentation().SetLabelFormat("%.3g")
        self.distance.SetEnabled(enabled)
        self.request_render()

    def _render_visible(self):
        # self.window is the VTK window; explicitly query the Qt top-level.
        return self.isVisible() and not QtWidgets.QWidget.window(self).isMinimized()

    def request_render(self, *_):
        if self.initialized and self._render_visible() and not self.render_timer.isActive():
            # Budget from the last actual frame, not from each new input event.
            # Rewaiting 16ms after every burst turns fast 8ms input into 24ms
            # frames even when rendering itself only takes a few milliseconds.
            delay=16 if self._last_render_started is None else max(0,math.ceil(16-(perf_counter()-self._last_render_started)*1000))
            self.render_timer.start(delay)

    def _render_pending(self):
        if self._render_visible():self.render_now()

    def render_now(self):
        if not self.initialized:
            return 0.0
        # This synchronous frame also satisfies any previously queued request.
        self.render_timer.stop()
        started = perf_counter()
        self.window.Render()
        elapsed = (perf_counter() - started)*1000
        return elapsed

    @property
    def rotation_center(self):
        return self._rotation_center

    def set_rotation_center(self,center):
        from weiview.rendering.orbit_core import validate_center
        center=validate_center(center)
        self.navigation.stop()
        self._rotation_center=center

    def orbit_camera(self,rotvec):
        """Rigid camera motion about the explicit pivot or current focal point."""
        from weiview.rendering.orbit_core import orbit_pose
        state=orbit_pose(self.camera_state(),rotvec)
        cam=self.renderer.GetActiveCamera()
        cam.SetPosition(*state['position']);cam.SetFocalPoint(*state['focal']);cam.SetViewUp(*state['up'])
        self.renderer.ResetCameraClippingRange()
        if self.interactor.GetLightFollowCamera():self.renderer.UpdateLightsGeometryToFollowCamera()

    def camera_state(self):
        cam = self.renderer.GetActiveCamera()
        return dict(position=cam.GetPosition(), focal=cam.GetFocalPoint(), up=cam.GetViewUp(),
                    parallel=bool(cam.GetParallelProjection()), scale=cam.GetParallelScale(),view_angle=cam.GetViewAngle(),
                    rotation_center=list(self._rotation_center) if self._rotation_center is not None else None)

    def restore_camera(self, state):
        from weiview.animation.animation_core import camera_view_angle, _camera
        from weiview.rendering.orbit_core import validate_center
        _camera(state)
        angle=camera_view_angle(state)
        center=validate_center(state.get('rotation_center'))
        self.navigation.stop()
        cam = self.renderer.GetActiveCamera()
        cam.SetPosition(*state['position'])
        cam.SetFocalPoint(*state['focal'])
        cam.SetViewUp(*state['up'])
        cam.SetParallelProjection(state.get('parallel', False))
        cam.SetParallelScale(state.get('scale', 1))
        cam.SetViewAngle(angle)
        self._rotation_center=center
        self.renderer.ResetCameraClippingRange()
        self.request_render()

    def capture(self, path=None, scale=1):
        self.navigation.stop()
        self._settled()
        self.render_now()
        capture = vtk.vtkWindowToImageFilter()
        capture.SetInput(self.window)
        capture.SetScale(scale)
        capture.ReadFrontBufferOff()
        capture.Update()
        if path:
            writer = vtk.vtkPNGWriter()
            writer.SetFileName(str(path))
            writer.SetInputConnection(capture.GetOutputPort())
            writer.Write()
        from vtk.util.numpy_support import vtk_to_numpy
        image = capture.GetOutput()
        width, height, _ = image.GetDimensions()
        return np.flipud(vtk_to_numpy(image.GetPointData().GetScalars()).reshape(height, width, -1)).copy()

    def close_renderer(self):
        self.legend.dispose()
        self.selection._overlay.close()
        self.scene_text.close()
        self.roi.close()
        self.selection.clear()
        self.navigation.stop()
        self.render_timer.stop()
        if self.distance:
            self.distance.Off()
        self.axes.SetEnabled(0)
        self.vtk_widget.Finalize()
