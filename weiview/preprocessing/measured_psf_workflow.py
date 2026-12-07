"""Selected PSF sampling and detached C/T/ROI output; no host or file IO."""
from copy import deepcopy
from numbers import Integral
import numpy as np
from weiview.measurements.calibration_core import validate_spacing, convert_spacing
from weiview.data_io.data import VolumeDataset
from weiview.preprocessing.image_process_workflow import processing_scope, _index
from weiview.preprocessing.mask_channel_core import lossless_cast
from weiview.preprocessing.measured_psf_core import PreparedPSF, deconvolve, iteration_count, _indices, _check

_DEFAULTS=dict(psf_path='',psf_channel=0,psf_frame=0,origin_xyz=None,sampling='match',iterations=10,channels='current',frames='current',use_roi=False)
_ALIASES={'um':'µm','μm':'µm','pixel':'px','pixels':'px'}


def normalize_parameters(parameters):
    if not isinstance(parameters,dict) or parameters.keys()-_DEFAULTS.keys():raise ValueError('实测PSF参数字段无效。')
    p=dict(_DEFAULTS,**parameters)
    if not isinstance(p['psf_path'],str) or not p['psf_path'].strip():raise ValueError('请选择PSF文件。')
    p['psf_path']=p['psf_path'].strip()
    for field in ('psf_channel','psf_frame'):
        v=p[field]
        if isinstance(v,(bool,np.bool_)) or not isinstance(v,Integral) or v<0:raise ValueError('PSF通道和时间须为非负整数索引。')
        p[field]=int(v)
    p['origin_xyz']=list(_indices(p['origin_xyz'],'PSF XYZ原点')) if p['origin_xyz'] is not None else None
    if p['sampling'] not in ('match','image'):raise ValueError('PSF采样策略无效。')
    p['iterations']=iteration_count(p['iterations'])
    for field in ('channels','frames'):
        if p[field] not in ('current','all'):raise ValueError('通道／时间范围须为当前或全部。')
    if type(p['use_roi']) is not bool:raise ValueError('ROI须明确开关。')
    return p


def _sampling(source,reference,policy):
    target=validate_spacing(source.spacing)
    if policy=='image':return
    actual=validate_spacing(reference.spacing)
    a=_ALIASES.get(reference.unit,reference.unit);b=_ALIASES.get(source.unit,source.unit)
    if a!=b:
        try:actual=convert_spacing(actual,a,b)
        except ValueError as exc:raise ValueError('PSF单位不能与当前图像标定换算；不能猜测采样。') from exc
    if not np.allclose(actual,target,rtol=1e-9,atol=0):raise ValueError('PSF XYZ间距与当前图像采样不一致；不进行重采样。')


def _prepare(source,psf_source,p,channel,frame,bounds,cancel):
    _check(cancel)
    channels,frames,bounds,slices=processing_scope(source,p,channel=channel,frame=frame,bounds=bounds)
    pc=_index(p['psf_channel'],psf_source.n_channels);pt=_index(p['psf_frame'],psf_source.n_frames)
    _sampling(source,psf_source,p['sampling']);_check(cancel)
    origin=tuple(p['origin_xyz'][::-1]) if p['origin_xyz'] is not None else None
    shape=tuple(s.stop-s.start for s in slices)
    prepared=PreparedPSF(psf_source.volume(pt,pc),shape,origin,cancel=cancel);_check(cancel)
    return channels,frames,bounds,slices,prepared


def _write(source,psf_source,p,scope,output,cancel,progress):
    channels,frames,bounds,slices,prepared=scope
    reference=dict(
        source=str(psf_source.source),name=psf_source.name,shape_tczyx=list(psf_source.shape),spacing_xyz=list(map(float,psf_source.spacing)),
        unit=psf_source.unit,selected_channel=p['psf_channel'],selected_frame=p['psf_frame'],sampling=p['sampling'],origin_xyz=list(prepared.origin[::-1]),
        shape_zyx=list(prepared.kernel.shape),normalization='max_then_sum',normalized_mass=float(prepared.kernel.sum()))
    summary=dict(method='measured_psf',parameters=deepcopy(p),bounds=[list(pair) for pair in bounds],channels=channels,frames=frames,
        unit=source.unit,source_name=source.name,output_dtype='float64',roi_boundary='zero',psf=reference,
        operator_preparations=1,kernel_fft_preparations=2,fft_shape=list(prepared.fft_shape),volumes=[],iterations_per_volume=p['iterations'])
    counts=('nonfinite_input','negative_input','valid_pixels','invalid_pixels','negative_pixels','iterations_completed','unobservable_pixels')
    summary.update(dict.fromkeys(counts,0))
    for ti in frames:
        for ci in channels:
            _check(cancel);result=deconvolve(source.volume(ti,ci)[slices],prepared,p['iterations'],cancel=cancel)
            output[ti,ci][slices]=result['data'];record=dict(frame=ti,channel=ci,**result['summary']);summary['volumes'].append(record)
            for key in counts:summary[key]+=record[key]
            if progress is not None:progress(record)
    _check(cancel)
    return summary


def process_into(source,psf_source,parameters,*,channel,frame,out,bounds=None,cancel=None,progress=None):
    """Write selected regions into caller-owned/prepopulated float64 TCZYX.

    Same logical source/out layout may alias. Cross-volume views or any PSF
    reference overlap are rejected before writes. Errors may partially update
    explicit out; callers publish only complete success.
    """
    p=normalize_parameters(parameters);_check(cancel)
    if not isinstance(out,np.ndarray) or out.shape!=source.shape or out.dtype!=np.dtype('float64') or not out.flags.writeable:
        raise ValueError('PSF输出须为同TCZYX形状的可写float64数组。')
    if np.shares_memory(out,psf_source.data):raise ValueError('PSF输出不得与参考图共享像素。')
    if np.shares_memory(out,source.data) and (out.dtype!=source.data.dtype or out.strides!=source.data.strides or out.__array_interface__['data'][0]!=source.data.__array_interface__['data'][0]):
        raise ValueError('共享PSF输出须与源具有相同逻辑布局。')
    scope=_prepare(source,psf_source,p,channel,frame,bounds,cancel)
    return _write(source,psf_source,p,scope,out,cancel,progress)


def process_dataset(source,psf_source,parameters,*,channel,frame,bounds=None,cancel=None):
    p=normalize_parameters(parameters)
    scope=_prepare(source,psf_source,p,channel,frame,bounds,cancel)
    output=lossless_cast(source.data,np.float64,cancel=cancel)
    summary=_write(source,psf_source,p,scope,output,cancel,None)
    derived=VolumeDataset(output,spacing=source.spacing,unit=source.unit,channel_names=list(source.channel_names),source=source.source,name=(source.name or 'Volume')+' · measured PSF',frame_times=source.frame_times,time_origin=source.time_origin,
                          spatial_provenance=source.spatial_provenance)
    return dict(dataset=derived,parameters=p,summary=summary)
