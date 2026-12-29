import numpy as np
import pytest
from weiview.scalar.scalar_slices import scalar_slice
from weiview.scalar.lifetime_display import map_rgba


@pytest.mark.parametrize('plane,index,cut',[('XY',1,lambda a:a[1]),('XZ',2,lambda a:a[:,2,:]),('YZ',3,lambda a:a[:,:,3])])
def test_exact_slice_mapping_uses_colocated_intensity_and_scalar(plane,index,cut):
    z,y,x=np.indices((4,5,6));i=(z*20+y*3+x).astype(float);v=(z+y/10+x/100).astype(float)
    data=dict(intensity=i,lifetime=v,spacing=(.2,.3,.5))
    c=dict(lifetime_range=(0,4),intensity_range=(0,100),threshold=15,gamma=1.2,opacity=.8,palette='turbo',reverse=False,positive_only=False,brightness_rgb=False,z_range=(0,4),color_mode='scalar')
    expected=map_rgba(cut(i),cut(v),**{k:value for k,value in c.items() if k not in ('z_range','color_mode')})
    np.testing.assert_array_equal(scalar_slice(data,c,plane,index),expected)
    np.testing.assert_array_equal(i,(z*20+y*3+x).astype(float))


def test_depth_and_slab_use_source_z_coordinates():
    i=np.full((5,6,7),100.);v=np.full_like(i,3.)
    data=dict(intensity=i,lifetime=v,spacing=(1,1,2))
    c=dict(lifetime_range=(2,4),intensity_range=(0,100),threshold=0,gamma=1,opacity=1,palette='turbo',reverse=False,positive_only=True,brightness_rgb=False,z_range=(1,4),color_mode='scalar_depth',depth_range=(0,8))
    rgba=scalar_slice(data,c,'XZ',2)
    assert np.all(rgba[[0,4],:,3]==0)
    assert not np.array_equal(rgba[1,:,:3],rgba[3,:,:3])


def test_flat_slice_uses_intensity_once_and_retains_opacity_and_threshold():
    intensity = np.array([[[0., 5., 10., 28., 100., 150., np.nan, 70.]]])
    lifetime = np.full_like(intensity, 3.)
    lifetime[0, 0, -1] = np.nan
    data = dict(intensity=intensity, lifetime=lifetime, spacing=(1,1,1))
    params = dict(lifetime_range=(2,4), intensity_range=(10,100), threshold=5,
                  gamma=1, opacity=.6, palette='turbo', reverse=False, positive_only=True,
                  brightness_rgb=True)
    flat = scalar_slice(data, dict(params, z_range=(0,1)), 'XY', 0)
    volume = map_rgba(intensity, lifetime, **params)[0]
    np.testing.assert_array_equal(flat[...,:3], volume[...,:3])
    np.testing.assert_array_equal(flat[0,:,3], [0,0,0,153,153,153,0,0])
    assert volume[0,3,3] == round(255*.6/5)
    np.testing.assert_allclose(flat[0,3,:3], flat[0,4,:3]/5, atol=1)
    np.testing.assert_array_equal(flat[0,4], flat[0,5])
    off = scalar_slice(data, dict(params, z_range=(0,1), opacity=0), 'XY', 0)
    assert not off[...,3].any()
