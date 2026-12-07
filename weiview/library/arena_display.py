"""Bounded display thumbnails: current colors, never a full-volume cache."""
from math import ceil
import numpy as np
from weiview.rendering.display_composite import composite_slice


def display_thumbnail(dataset,channels,frame,*,scalar_rgba=None,max_edge=192):
    if scalar_rgba is not None:
        step=max(1,ceil(max(scalar_rgba.shape[:2])/max_edge))
        small=scalar_rgba[::step,::step]
        return (small[...,:3].astype(np.float32)*(small[...,3:4]/255.)).astype(np.uint8)
    z,y,x=dataset.shape[-3:]
    xy=max(1,ceil(max(y,x)/max_edge));depth=max(1,ceil(z/32))
    arrays=[];states=[]
    for c,state in enumerate(channels):
        if not state.get('visible',True):continue
        sampled=dataset.volume(frame,c)[::depth,::xy,::xy]
        arrays.append(np.max(sampled,axis=0));states.append(state)
    if not arrays:return np.zeros((ceil(y/xy),ceil(x/xy),3),np.uint8)
    return composite_slice(arrays,states)
