"""Closed Spot voxel-center unions; selected before union, no instance-ID image.

Intensity/EDT and TCZYX assembly remain in the existing mask-channel owners.
Cached geometry borrows source arrays; scientific edits replace arrays/results.
"""
from collections.abc import Mapping
import numpy as np

from weiview.scene.object_ops import _integer, _number, _result_arrays
from weiview.spots.spot_geometry import axes_for_spots, _ellipsoid_crop

_FIELDS=('points','radii','radii_xyz','rows')
_DEFINITION='Selected closed sphere/Z-ellipsoid union sampled at original physical voxel centers; selection precedes union.'


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('Spot mask cancelled')


def _requested(ids):
    if ids is None:return None
    try:return sorted({_integer(value,'Spot ID',1,2**64-1) for value in ids})
    except TypeError as exc:raise ValueError('Spot IDs must be iterable positive exact integers') from exc


def _grid(shape,spacing):
    try:
        shape=tuple(_integer(value,'ZYX shape',1) for value in shape)
        spacing=tuple(float(_number(value,'XYZ spacing')) for value in spacing)
    except (TypeError,OverflowError) as exc:raise ValueError('shape and spacing require three finite positive values') from exc
    if len(shape)!=3 or len(spacing)!=3 or not np.isfinite(spacing).all() or min(spacing)<=0:
        raise ValueError('shape and spacing require positive ZYX dimensions and XYZ spacing')
    return shape,spacing


def _source(spots):
    if not isinstance(spots,Mapping) or 'labels' in spots or 'edges' in spots:
        raise ValueError('Spot mask requires a Spots points/radii/rows mapping')
    arrays,row_ids=_result_arrays(spots);points=arrays['points']
    if not np.isfinite(points).all():raise ValueError('Spot points must be finite physical XYZ')
    axes=axes_for_spots(spots)
    for row,point in zip(spots['rows'],points):
        if any(key in row for key in 'xyz'):
            if any(_number(row.get(key),'Spot row '+key)!=value for key,value in zip('xyz',point.tolist())):
                raise ValueError('Spot row XYZ must match points')
    return points,axes,row_ids,{key:spots[key] for key in _FIELDS if key in spots}


def rasterize_spots(spots,shape,spacing=(1,1,1),*,ids=None,cancel=None):
    """Return an owned boolean ZYX union and original-ID geometry summary.

    Points with no sampled voxel center are reported in empty_ids, separately
    from requested IDs absent from the source. No raw intensity is read.
    """
    _check(cancel);shape,spacing=_grid(shape,spacing);requested=_requested(ids)
    points,axes,row_ids,_=_source(spots);wanted=None if requested is None else set(requested)
    mask=np.zeros(shape,bool);selected=[];empty=[];steps=np.asarray(spacing)
    for point,half,raw_id in zip(points,axes,row_ids):
        _check(cancel);identifier=int(raw_id)
        if wanted is not None and identifier not in wanted:continue
        _,inside,_,slices=_ellipsoid_crop(mask,steps,np.asarray(point,dtype=float),np.asarray(half,dtype=float))
        _check(cancel)
        if np.any(inside):
            mask[slices]|=inside;selected.append(identifier)
        else:empty.append(identifier)
    _check(cancel)
    summary=dict(geometry_definition=_DEFINITION,model='z_spheroid' if 'radii_xyz' in spots else 'sphere',
        requested_ids=requested,selected_ids=sorted(selected),empty_ids=sorted(empty),
        missing_ids=[] if requested is None else sorted(set(requested)-set(map(int,row_ids))),
        input_spot_count=len(row_ids),selected_voxel_count=int(np.count_nonzero(mask)))
    return dict(mask=mask,summary=summary)


def _summary(core,geometry):
    result=dict(core)
    result.update(selected_ids=list(geometry['selected_ids']),empty_ids=list(geometry['empty_ids']),
                  missing_ids=list(geometry['missing_ids']),raster_values=list(core['selected_ids']))
    definition=core['geometry_definition']
    result['geometry_definition']=(definition if definition.startswith(_DEFINITION) else _DEFINITION+' '+definition)
    return result


def prepare_spot_channel(volume,spots,spacing,parameters,*,frame=0,ids=None,cancel=None):
    """Compute one full-volume preview; retain immutable geometry for reuse."""
    from weiview.preprocessing.mask_channel_core import normalize_parameters, compute_channel
    _check(cancel);raw=np.asarray(volume);frame=_integer(frame,'frame',0)
    if raw.ndim!=3:raise ValueError('Spot channel needs a ZYX source volume')
    shape,spacing=_grid(raw.shape,spacing);p=normalize_parameters(parameters)
    raster=rasterize_spots(spots,shape,spacing,ids=ids,cancel=cancel)
    mask=raster['mask'];_,_,row_ids,snapshot=_source(spots)
    if raw.dtype.kind=='b':raw=raw.astype(np.uint8) if p['mode']=='intensity' else raw.view(np.uint8)
    result=compute_channel(raw,mask,spacing,p,cancel=cancel)
    result['summary']=_summary(result['summary'],raster['summary'])
    mask.setflags(write=False);row_ids.setflags(write=False);result['data'].setflags(write=False)
    _check(cancel)
    return dict(frame=frame,result=result,spot_mask=dict(mask=mask,summary=raster['summary'],source=snapshot,
                row_ids=row_ids,spacing_xyz=spacing))


def _build_spot_channel(dataset,spots,p,*,frame,ids,name,prepared,append,cancel,progress):
    """Adapter entered only after the existing workflow validates TC options."""
    from weiview.preprocessing.mask_channel_workflow import build_channel
    requested=_requested(ids);provided_cache=prepared is not None
    if prepared is None:
        prepared=prepare_spot_channel(dataset.volume(frame,p['source_channel']),spots,dataset.spacing,p,
                                      frame=frame,ids=requested,cancel=cancel)
    try:
        cached=prepared['spot_mask'];mask=cached['mask'];geometry=cached['summary']
        _,_,row_ids,snapshot=_source(spots)
        if (tuple(cached['spacing_xyz'])!=tuple(dataset.spacing) or geometry['requested_ids']!=requested
                or any(snapshot.get(key) is not cached['source'].get(key) for key in _FIELDS)
                or not np.array_equal(row_ids,cached['row_ids']) or mask.shape!=dataset.shape[2:]
                or mask.dtype!=np.bool_):
            raise ValueError('prepared Spot source, selection or calibration changed')
        source_result=prepared['result'];summary=dict(source_result['summary'])
        # Core's private raster is binary value 1. Public summaries below use
        # original Spot IDs, including more overlapping instances than voxels.
        summary.update(selected_ids=list(summary['raster_values']),missing_ids=[])
        internal=dict(frame=prepared['frame'],result=dict(data=source_result['data'],
                      parameters=source_result['parameters'],summary=summary))
    except (KeyError,TypeError,AttributeError) as exc:raise ValueError('Invalid prepared Spot channel') from exc
    _check(cancel)
    output=build_channel(dataset,mask,p,frame=frame,ids=None,name=name,prepared=internal,
                         append=append,cancel=cancel,progress=progress)
    record=output['record'];record['requested_ids']=requested;record['spot_geometry']=dict(geometry)
    record['reused_prepared']=bool(record['reused_prepared'] and provided_cache)
    record['geometry']=_DEFINITION+' Same geometry at every filled frame.'
    for item in record['frame_summaries']:
        item['summary']=_summary(item['summary'],geometry)
    return output
