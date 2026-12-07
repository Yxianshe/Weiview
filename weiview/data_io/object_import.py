"""Qt-free, metadata-first import of selected Weiview project scene objects."""
import copy
import json
from pathlib import Path
import zipfile
import numpy as np
from weiview.scene.scene_results import decode_result
from weiview.surfaces.surface_mesh import is_mesh_result, mesh_arrays

KINDS={'spots','surface','cells','filaments','tracks','external'}
_ALIASES={'um':'µm','μm':'µm','pixel':'px','pixels':'px'}


def dataset_metadata(dataset):
    return dict(shape=list(dataset.shape),spacing=list(dataset.spacing),unit=dataset.unit,
                name=dataset.name,source=str(dataset.source),channel_names=list(dataset.channel_names))


def _validated_metadata(meta):
    shape=meta.get('shape',[]);spacing=np.asarray(meta.get('spacing',[]),dtype=float)
    if len(shape)!=5 or any(type(n) is not int or n<=0 for n in shape):raise ValueError('需要非空 TCZYX 网格。')
    if spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0):raise ValueError('需要有限正 XYZ 间距。')
    if not isinstance(meta.get('unit'),str) or not meta['unit'].strip():raise ValueError('缺少单位。')
    return tuple(shape),spacing,_ALIASES.get(meta['unit'],meta['unit'])


def compatibility_errors(source,target):
    try:
        a,sa,ua=_validated_metadata(source);b,sb,ub=_validated_metadata(target)
    except (ValueError,TypeError,OverflowError) as exc:return [str(exc)]
    errors=[]
    if a!=b:errors.append('源与目标 TCZYX 尺寸不一致；不进行通道、时间映射或重采样。')
    if not np.array_equal(sa,sb):errors.append('源与目标 XYZ 间距不一致。')
    if ua!=ub:errors.append('源与目标长度单位不一致。')
    return errors


def _same_import_grid(source,target):
    """Historical coordinate consent survives C edits on the exact same TZYX."""
    try:
        a,sa,ua=_validated_metadata(source);b,sb,ub=_validated_metadata(target)
    except (ValueError,TypeError,OverflowError):return False
    return a[0]==b[0] and a[2:]==b[2:] and np.array_equal(sa,sb) and ua==ub


def _file_version(path):
    info=Path(path).stat()
    return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns


def _check_source_files(versions):
    for path,version in versions.items():
        try:current=_file_version(path)
        except OSError:current=None
        if current!=version:
            raise ValueError(f'来源工程文件已改变，请重新打开对象目录：{path}')


def read_catalog(path):
    path=Path(path).resolve()
    files={str(path):_file_version(path)}
    payload=json.loads(path.read_text(encoding='utf-8'))
    if payload.get('version')!=1:raise ValueError('仅支持维观 version1 工程。')
    state=payload['state'];snapshot=path.parent/payload['dataset']
    objects=state.get('objects',[])
    if not isinstance(objects,list):raise ValueError('工程对象列表无效。')
    objects_path=path.parent/state.get('objects_file','missing')
    if objects:files[str(objects_path)]=_file_version(objects_path)
    files[str(snapshot)]=_file_version(snapshot)
    # Project snapshots are canonical TCZYX. Read the NPY header, never pixels.
    with zipfile.ZipFile(snapshot) as archive:
        with archive.open('data.npy') as stream:
            version=np.lib.format.read_magic(stream)
            if version==(1,0):shape,_,dtype=np.lib.format.read_array_header_1_0(stream)
            elif version==(2,0):shape,_,dtype=np.lib.format.read_array_header_2_0(stream)
            else:raise ValueError('不支持该图像数组头版本。')
        if dtype.kind not in 'buif':raise ValueError('源图像必须为实数类型。')
    with np.load(snapshot,allow_pickle=False) as archive:
        meta={key:archive[key].tolist() for key in ('spacing','unit','channel_names','name') if key in archive.files}
        if str(archive['axes'].item())!='TCZYX':raise ValueError('源工程图像轴必须为 TCZYX。')
    meta=dict(dict(spacing=[1.,1.,1.],unit='px',channel_names=[],name=path.stem),**meta)
    meta.update(shape=list(shape),source=payload.get('source',''))
    _validated_metadata(meta)
    ids=[obj.get('id') for obj in objects]
    if any(type(i) is not int or i<=0 for i in ids) or len(set(ids))!=len(ids):raise ValueError('工程对象 ID 必须为唯一正整数。')
    catalog=dict(path=str(path),dataset=meta,objects=copy.deepcopy(objects),objects_path=str(objects_path),source_files=files)
    selection_ids(catalog,ids)
    _check_source_files(files)
    return catalog


def selection_ids(catalog,ids):
    records=catalog['objects'];lookup={o['id']:o for o in records};chosen=set(ids)
    if chosen-set(lookup):raise ValueError('所选对象不在来源工程中。')
    for obj in records:
        if 'cell_parent' in obj:
            root=lookup.get(obj['cell_parent'])
            if root is None or not root.get('cell_model') or 'cell_parent' in root:raise ValueError('细胞组合存在无效父对象。')
    for root in records:
        if not root.get('cell_model'):continue
        family={root['id'],*(o['id'] for o in records if o.get('cell_parent')==root['id'])}
        if chosen&family:chosen|=family
    return [o['id'] for o in records if o['id'] in chosen]


def _validate_result(obj,result,meta):
    kind=obj['kind'];shape=tuple(meta['shape']);channel=obj['channel'];frame=obj['frame']
    if kind=='external' or 'external_source' in result or 'external_meta' in result:
        from weiview.scene.external_objects import normalize_placement, resolve_unit_scale
        from weiview.scene.external_styles import normalize_external_style
        raw=np.asarray(result.get('external_source'));metadata=result.get('external_meta',{})
        if 'classifications' in obj.get('params',{}):raise ValueError('外部对象不进行实例分类。')
        if (kind!='external' or type(channel) is not int or channel!=-1 or type(frame) is not int or frame!=-1
                or result.get('rows')!=[] or raw.dtype!=np.uint8 or raw.ndim!=1 or not raw.size
                or 'external_scene' not in result or '_external_center' not in result
                or any(key in result for key in ('labels','points','radii','radii_xyz','edges','mesh_vertices','mesh_triangles','mesh_ids'))):
            raise ValueError('外部对象需要独立来源，不能含测量行、分析通道或时间帧。')
        if _ALIASES.get(metadata.get('target_unit'),metadata.get('target_unit'))!=_ALIASES.get(meta['unit'],meta['unit']):
            raise ValueError('外部对象单位与当前图像不一致；请明确重新选择单位比例。')
        if metadata.get('unit_scale') is None:raise ValueError('外部对象缺少明确单位比例。')
        resolve_unit_scale(metadata.get('coordinate_unit'),metadata.get('target_unit'),metadata['unit_scale'])
        normalize_placement(metadata.get('placement'));normalize_external_style(obj.get('external_style'))
        return
    if 'spot_display' in obj:
        from weiview.spots.spot_display import validate_spot_display
        if kind!='spots':raise ValueError('斑点显示模式仅适用于斑点。')
        validate_spot_display(obj['spot_display'])
    if 'radii_xyz' in result:
        if kind!='spots':raise ValueError('XYZ斑点半轴只能属于斑点对象。')
        from weiview.spots.spot_geometry import axes_for_spots
        axes_for_spots(result)
    if kind not in KINDS:raise ValueError('不支持的分析对象类型：'+str(kind))
    if type(channel) is not int or not 0<=channel<shape[1]:raise ValueError('对象通道超出源网格。')
    if type(frame) is not int or not (0<=frame<shape[0] or kind=='tracks' and frame==-1):raise ValueError('对象时间帧超出源网格。')
    rows=result['rows']
    if not isinstance(rows,list) or any(not isinstance(r,dict) or type(r.get('id')) is not int or r['id']<=0 for r in rows):raise ValueError('对象统计行需要正整数 ID。')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('对象统计 ID 重复。')
    mesh=is_mesh_result(result)
    if mesh:
        if kind!='surface':raise ValueError('三角网格仅适用于表面对象。')
        vertices,_,_=mesh_arrays(result)
        spacing=np.asarray(meta['spacing'])
        lower=-spacing/2;upper=(np.asarray(shape[-3:][::-1])-.5)*spacing
        imported=result.get('imaris_import',{});allow_outside=False
        if isinstance(imported,dict) and isinstance(imported.get('parameters'),dict) and isinstance(imported.get('target'),dict):
            policy=imported['parameters']
            allow_outside=(policy.get('alignment_confirmed') is True and policy.get('allow_outside') is True
                           and _same_import_grid(imported.get('current_target',imported['target']),meta))
        epsilon=np.maximum(np.maximum(np.abs(lower),np.abs(upper)),1)*np.finfo(float).eps*8
        if not allow_outside and (np.any(vertices<lower-epsilon) or np.any(vertices>upper+epsilon)):
            raise ValueError('表面网格超出源网格边界。')
    if 'labels' in result:
        labels=result['labels']
        if labels.shape!=shape[-3:] or labels.dtype.kind not in 'iub' or np.any(labels<0):raise ValueError('标签需要与源图像一致的非负整数 ZYX 数组。')
        values=np.unique(labels);values=values[values!=0]
        if set(map(int,values))!={r['id'] for r in rows}:raise ValueError('标签 ID 与统计行不一致。')
        from weiview.surfaces.surface_construction import constructed_mesh
        if constructed_mesh(result) is not None:
            if kind not in ('surface','cells'):raise ValueError('构建曲面仅适用于表面或细胞标签。')
            if not np.array_equal(result['surface_construction']['spacing'],meta['spacing']):
                raise ValueError('构建曲面间距与源图像标定不一致。')
    elif kind in ('surface','cells') and not mesh:raise ValueError('表面／细胞对象缺少标签。')
    if 'points' in result:
        points=result['points']
        if points.ndim!=2 or points.shape[1]!=3 or points.dtype.kind not in 'uif' or not np.isfinite(points).all():raise ValueError('对象坐标需要有限物理 XYZ。')
        spacing=np.asarray(meta['spacing']);extent=(np.asarray(shape[-3:][::-1])-1)*spacing
        lower=np.zeros(3);upper=extent;allow_outside=False
        # Original-scene imports deliberately permit half-voxel boundaries and
        # an explicit outside choice. Preserve that policy only on its same grid.
        imported=result.get('imaris_import') if kind=='spots' else result.get('filament_meta',{}).get('imaris_import') if kind=='filaments' else None
        if isinstance(imported,dict) and isinstance(imported.get('parameters'),dict) and isinstance(imported.get('target'),dict):
            policy=imported['parameters']
            if policy.get('alignment_confirmed') is True and _same_import_grid(imported.get('current_target',imported['target']),meta):
                lower=-spacing/2;upper=extent+spacing/2
                allow_outside=policy.get('allow_outside') is True
        epsilon=np.maximum(np.maximum(np.abs(lower),np.abs(upper)),1)*np.finfo(float).eps*8
        if not allow_outside and (np.any(points < lower-epsilon) or np.any(points>upper+epsilon)):raise ValueError('对象中心超出源网格。')
        if kind=='spots' and len(points)!=len(rows):raise ValueError('斑点坐标和统计行不对应。')
        if 'radii' in result:
            radii=result['radii']
            if radii.shape not in ((len(points),),(len(points),3)) or radii.dtype.kind not in 'uif' or not np.isfinite(radii).all() or np.any(radii<0):raise ValueError('对象半径需要与坐标对应、有限且非负。')
        elif kind=='spots':raise ValueError('斑点缺少半径。')
        if kind in ('filaments','tracks'):
            edges=result.get('edges')
            if edges is None or edges.ndim!=2 or edges.shape[1]!=2 or edges.dtype.kind not in 'iu' or np.any(edges<0) or np.any(edges>=len(points)):raise ValueError('图连接无效。')
    elif kind in ('spots','filaments','tracks'):raise ValueError('对象缺少坐标。')
    if kind=='filaments' and 'filament_meta' in result:
        from weiview.filaments.filament_io import _check
        _check(result,dict(shape=shape[-3:],spacing=meta['spacing'],unit=meta['unit'],frame=frame,
                           channel=dict(index=channel,name=meta['channel_names'][channel] if meta['channel_names'] else None),source=meta['source']))
    if kind=='tracks':
        from weiview.tracking.tracking_graph import normalize_tracks
        from weiview.tracking.tracking_workflow import validate_geometry
        normalized=normalize_tracks(result)
        validate_geometry(normalized,dict(shape=shape[-3:],spacing=meta['spacing'],n_frames=shape[0]))


def load_objects(catalog,ids,target_metadata,*,cancel=None):
    errors=compatibility_errors(catalog['dataset'],target_metadata)
    if errors:raise ValueError('\n'.join(errors))
    selected=set(selection_ids(catalog,ids));prepared=[]
    if not selected:raise ValueError('请选择至少一个对象。')
    def check():
        if cancel is not None and cancel():raise InterruptedError('对象导入已取消。')
    versions=catalog.get('source_files',{})
    check();_check_source_files(versions)
    with np.load(catalog['objects_path'],allow_pickle=False) as arrays:
        for record in catalog['objects']:
            if record['id'] not in selected:continue
            check();obj=copy.deepcopy(record);result=decode_result(obj,arrays)
            _validate_result(obj,result,catalog['dataset']);check()
            previous=obj.get('params',{}).get('object_import',{})
            provenance=dict(project=catalog['path'],source_id=obj['id'],source_uid=obj.get('scene_uid'),dataset=copy.deepcopy(catalog['dataset']),statistics='source_snapshot_not_remeasured',
                            acquisition_dataset=copy.deepcopy(previous.get('acquisition_dataset',catalog['dataset'])))
            if obj.get('cell_recipe'):
                recipe=obj['cell_recipe'];provenance['cell_recipe']=copy.deepcopy(previous.get('cell_recipe',recipe))
                if recipe.get('nuclei'):recipe['nuclei']['import_object']=None
                for entry in recipe.get('vesicles',[]):entry['import_object']=None
            if obj['kind']=='filaments':
                sources={}
                for extension,metadata in result.get('filament_meta',{}).items():
                    if extension not in ('soma','seeds','spines') or not isinstance(metadata,dict):continue
                    binding=metadata.get('source')
                    if not isinstance(binding,dict):continue
                    sources[extension]=copy.deepcopy(binding)
                    binding['source']=target_metadata['source'];binding['unit']=target_metadata['unit']
                    if 'unit' in metadata:metadata['unit']=target_metadata['unit']
                    channel=binding.get('channel')
                    if isinstance(channel,dict):
                        index=channel['index']
                        channel['name']=target_metadata['channel_names'][index] if target_metadata['channel_names'] else None
                provenance['filament_sources']={**sources,**copy.deepcopy(previous.get('filament_sources',{}))}
                editor=result.get('filament_meta',{}).get('editor_parameters',{})
                provenance['filament_editor_parameters']=copy.deepcopy(previous.get('filament_editor_parameters',editor))
                for key in ('soma','spines'):
                    settings=editor.get(key)
                    if isinstance(settings,dict) and isinstance(settings.get('channel_index'),int):
                        index=settings['channel_index'];names=target_metadata['channel_names']
                        settings['channel_name']=names[index] if names and 0<=index<len(names) else None
            if obj['kind']=='tracks':
                from weiview.tracking.tracking_workflow import bind_tracks
                from types import SimpleNamespace
                provenance['track_dataset']=copy.deepcopy(previous.get('track_dataset',result.get('track_meta',{}).get('dataset')))
                result.get('track_meta',{}).pop('dataset',None)
                target=SimpleNamespace(**target_metadata,n_frames=target_metadata['shape'][0])
                from weiview.tracking.tracking_workflow import dataset_context
                result=bind_tracks(result,dataset_context(target,obj['channel']))
            obj['params']=copy.deepcopy(obj.get('params',{}));obj['params']['object_import']=provenance
            obj['result']=result;prepared.append(obj)
    check();_check_source_files(versions);return prepared
