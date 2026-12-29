"""Full-resolution FLIM sections using the same RGBA owner as volume display."""
import numpy as np
from weiview.scalar.lifetime_display import map_rgba


def scalar_slice(data, config, plane, index, *, exclusion=None):
    axis={'XY':0,'XZ':1,'YZ':2}[plane]
    if not 0<=index<data['intensity'].shape[axis]:raise ValueError('切片位置超出数据范围。')
    selector=[slice(None)]*3;selector[axis]=index;selector=tuple(selector)
    intensity=data['intensity'][selector];scalar=data['lifetime'][selector]
    kwargs={key:config[key] for key in ('lifetime_range','intensity_range','threshold','gamma','opacity','palette','reverse','positive_only','brightness_rgb')}
    if config.get('color_mode')=='scalar_depth':
        from weiview.scalar.scalar_depth import scalar_depth_rgba
        depth=index*data['spacing'][2] if plane=='XY' else np.arange(data['intensity'].shape[0])[:,None]*data['spacing'][2]
        rgba=scalar_depth_rgba(intensity,scalar,depth,depth_range=config['depth_range'],**kwargs)
    else:rgba=map_rgba(intensity,scalar,slice_display=True,**kwargs)
    first,last=config['z_range']
    if plane=='XY':
        if not first<=index<last:rgba[:]=0
    else:
        rgba[:first]=0;rgba[last:]=0
    if exclusion is not None:
        exclusion.clear_slice(rgba, plane, index)
    return rgba
