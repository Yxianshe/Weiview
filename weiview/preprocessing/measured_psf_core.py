"""Finite linear PSF convolution/transpose and generalized RL, without image/GUI IO."""
from numbers import Integral,Real
import numpy as np
from scipy import fft
from weiview.preprocessing.mask_channel_core import lossless_cast

_EPS=np.finfo(float).eps


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('实测PSF反卷积已取消。')


def _indices(values,name,*,positive=False):
    try:values=tuple(values)
    except TypeError:raise ValueError(name+'须为三个整数。') from None
    minimum=1 if positive else 0
    if len(values)!=3 or any(isinstance(v,(bool,np.bool_)) or not isinstance(v,Integral) or v<minimum for v in values):
        raise ValueError(name+'须为三个'+('正' if positive else '非负')+'整数。')
    return tuple(map(int,values))


def _data(values,shape=None):
    source=np.asarray(values)
    if source.ndim!=3 or source.dtype.kind not in 'buif' or not source.size:
        raise ValueError('需要非空实数ZYX数组。')
    if shape is not None and source.shape!=shape:raise ValueError('数据与预计算PSF的ZYX尺寸不一致。')
    return lossless_cast(source,np.float64)


def iteration_count(value):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real):raise ValueError('迭代次数须为非负整数。')
    try:integer=int(value)
    except (ValueError,OverflowError):raise ValueError('迭代次数须为非负整数。') from None
    if integer<0 or integer!=value:raise ValueError('迭代次数须为非负整数。')
    return integer


class PreparedPSF:
    """Own normalized weights, two kernel FFTs and one finite-field sensitivity.

    Origin is ZYX. A(x)[i]=sum_k kernel[k]*x[i+origin-k], outside x=0.
    Public operations accept signed finite arrays; RL alone clips roundoff.
    """
    def __init__(self,kernel,shape,origin=None,*,cancel=None):
        _check(cancel)
        self.shape=_indices(shape,'图像ZYX尺寸',positive=True)
        weights=_data(kernel)
        if not np.isfinite(weights).all() or np.any(weights<0):raise ValueError('PSF必须有限、非负，不能静默扣除背景。')
        peak=float(weights.max())
        if peak<=0:raise ValueError('PSF必须至少有一个正权重。')
        weights/=peak;weights/=weights.sum()
        self.origin=tuple(n//2 for n in weights.shape) if origin is None else _indices(origin,'PSF原点')
        if any(i>=n for i,n in zip(self.origin,weights.shape)):raise ValueError('PSF原点超出核尺寸。')
        weights.setflags(write=False);self.kernel=weights
        self.fft_shape=tuple(fft.next_fast_len(n+k-1,real=True) for n,k in zip(self.shape,weights.shape))
        frequencies=[]
        for values in (weights,weights[::-1,::-1,::-1]):
            _check(cancel);frequencies.append(fft.rfftn(values,s=self.fft_shape,workers=1));_check(cancel)
        self._frequency=tuple(frequencies)
        for frequency in self._frequency:frequency.setflags(write=False)
        reverse=tuple(k-1-o for k,o in zip(weights.shape,self.origin))
        self._slices=tuple(tuple(slice(o,o+n) for o,n in zip(start,self.shape)) for start in (self.origin,reverse))
        sensitivity=self._apply(np.ones(self.shape),True,cancel=cancel)
        np.maximum(sensitivity,0,out=sensitivity);sensitivity.setflags(write=False)
        self.sensitivity=sensitivity;self.observable=sensitivity>_EPS;self.observable.setflags(write=False)

    def _apply(self,values,adjoint=False,*,cancel=None):
        _check(cancel)
        spectrum=fft.rfftn(values,s=self.fft_shape,workers=1)
        _check(cancel)
        spectrum*=self._frequency[int(adjoint)]
        result=fft.irfftn(spectrum,s=self.fft_shape,workers=1,overwrite_x=True)
        _check(cancel)
        return result[self._slices[int(adjoint)]].copy()

    def _public(self,values,adjoint):
        data=_data(values,self.shape)
        if not np.isfinite(data).all():raise ValueError('卷积输入必须有限。')
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise',under='ignore'):
                result=self._apply(data,adjoint)
        except (FloatingPointError,OverflowError) as exc:raise ValueError('卷积数值溢出；结果必须有限。') from exc
        if not np.isfinite(result).all():raise ValueError('卷积数值溢出；结果必须有限。')
        return result

    def forward(self,values):return self._public(values,False)
    def adjoint(self,values):return self._public(values,True)


def deconvolve(volume,prepared,iterations=10,*,cancel=None):
    """Return detached nonnegative float64, with measured-input and iteration counts."""
    _check(cancel);iterations=iteration_count(iterations);data=_data(volume,prepared.shape)
    finite=np.isfinite(data);nonfinite=int(data.size-np.count_nonzero(finite))
    negative=int(np.count_nonzero(finite&(data<0)));data[~finite]=0;np.maximum(data,0,out=data)
    scale=float(data.max());completed=0
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise',under='ignore'):
            if iterations and scale:
                data/=scale;estimate=np.full_like(data,data.mean())
                for _ in range(iterations):
                    _check(cancel);prediction=prepared._apply(estimate,cancel=cancel);_check(cancel)
                    np.maximum(prediction,_EPS,out=prediction);np.divide(data,prediction,out=prediction)
                    correction=prepared._apply(prediction,True,cancel=cancel);_check(cancel)
                    np.maximum(correction,0,out=correction)
                    np.divide(correction,prepared.sensitivity,out=correction,where=prepared.observable)
                    correction[~prepared.observable]=0;estimate*=correction
                    if not np.isfinite(estimate).all():raise FloatingPointError('nonfinite estimate')
                    completed+=1
                data=estimate;data*=scale
    except (FloatingPointError,OverflowError) as exc:raise ValueError('反卷积数值溢出；结果必须有限。') from exc
    _check(cancel)
    if not np.isfinite(data).all():raise ValueError('反卷积数值溢出；结果必须有限。')
    summary=dict(nonfinite_input=nonfinite,negative_input=negative,valid_pixels=int(data.size),invalid_pixels=0,
        negative_pixels=0,iterations_completed=completed,unobservable_pixels=int(data.size-np.count_nonzero(prepared.observable)),
        boundary='zero',psf_shape_zyx=list(prepared.kernel.shape),origin_zyx=list(prepared.origin),fft_shape=list(prepared.fft_shape))
    return dict(data=data,summary=summary)
