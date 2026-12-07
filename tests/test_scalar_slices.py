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
