"""Shared numerical frame assembly for interactive preview and file export."""
from copy import deepcopy
from numbers import Integral
from weiview.animation.animation_core import CameraTimeline, rotate_camera
from weiview.animation.animation_display import ChannelTimeline
from weiview.animation.animation_materials import MaterialTimeline

SEQUENCE_FIELDS=('count','mode','axis','degrees','smooth','animate_channels','animate_objects','blend_palettes','animate_text')


class AnimationSequence:
    def __init__(self,keyframes,saved,*,count=60,mode='keyframes',axis='z',degrees=360,smooth=False,animate_channels=True,animate_objects=True,blend_palettes=False,animate_text=True):
        if isinstance(count,bool) or not isinstance(count,Integral) or count<1:raise ValueError('动画帧数须为正整数')
        if mode not in ('keyframes','rotate'):raise ValueError('无效的动画方式')
        if any(type(value) is not bool for value in (animate_channels,animate_objects,blend_palettes,animate_text)):raise ValueError('动画过渡选项须为布尔值')
        self.count=int(count);self.mode=mode;self.axis=axis;self.degrees=degrees;self.smooth=smooth;self.saved=deepcopy(saved)
        self.blend_palettes=blend_palettes
        self.camera_timeline=None;self.channel_timeline=None;self.material_timeline=None;self.text_timeline=None
        if mode=='keyframes':
            self.camera_timeline=CameraTimeline(keyframes);self.camera_timeline.at(0,default_frame=saved['source_frame'])
            if animate_channels:self.channel_timeline=ChannelTimeline(keyframes,self.saved['channels'])
            if animate_objects:self.material_timeline=MaterialTimeline(keyframes,self.saved['object_appearance'])
            if animate_text and ('scene_text' in saved or any('scene_text' in key for key in keyframes)):
                from weiview.animation.animation_text import TextTimeline
                self.text_timeline=TextTimeline(keyframes,self.saved.get('scene_text'))
        else:rotate_camera(self.saved,0,axis)

    def at(self,index):
        if isinstance(index,bool) or not isinstance(index,Integral) or not 0<=index<self.count:raise ValueError('动画帧索引超出范围')
        if self.mode=='keyframes':
            position=index/max(1,self.count-1)
            pose=self.camera_timeline.at(position,smooth=self.smooth,default_frame=self.saved['source_frame'])
            pose['channels']=self.channel_timeline.at(position,smooth=self.smooth) if self.channel_timeline is not None else deepcopy(self.saved['channels'])
            pose['object_appearance']=self.material_timeline.at(position,smooth=self.smooth) if self.material_timeline is not None else deepcopy(self.saved['object_appearance'])
            if self.material_timeline is not None and self.blend_palettes:
                blends=self.material_timeline.palette_blends_at(position,smooth=self.smooth)
                if blends:pose['object_palette_blends']=blends
            if self.text_timeline is not None:pose['scene_text']=self.text_timeline.at(position,smooth=self.smooth)
            elif 'scene_text' in self.saved:pose['scene_text']=deepcopy(self.saved['scene_text'])
        else:pose=rotate_camera(self.saved,self.degrees*index/self.count,self.axis)
        pose['visibility']={**self.saved['visibility'],**pose.get('visibility',{})}
        return pose
