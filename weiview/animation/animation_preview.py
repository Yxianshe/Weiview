"""Transient GUI playback, elapsed-time sampling and exact captured-scene restore."""
from copy import deepcopy
import math,time
from PyQt5 import QtCore
from weiview.animation.animation_sequence import AnimationSequence


class AnimationPreview(QtCore.QObject):
    stateChanged=QtCore.pyqtSignal(str)
    positionChanged=QtCore.pyqtSignal(int,int)
    finished=QtCore.pyqtSignal(bool)
    failed=QtCore.pyqtSignal(str)

    def __init__(self,host,*,count=60,fps=24,mode=None,axis='z',degrees=360,smooth=False,animate_channels=True,animate_objects=True,blend_palettes=False,animate_text=True,loop=False,clock=time.monotonic):
        super().__init__(host)
        from weiview.animation.animation import scene_pose, scene_binding
        if host.busy or host.dataset is None:raise ValueError('请在当前任务结束后预览动画')
        pane=getattr(host,'scalar_workspace',None)
        if pane is not None and not pane.ready_for_capture():raise ValueError('伪彩参数尚未完成刷新，请完成后再预览动画。')
        if isinstance(fps,bool) or not isinstance(fps,(int,float)) or not math.isfinite(fps) or fps<=0:raise ValueError('预览帧率须为有限正数')
        self.host=host;self.clock=clock;self.fps=float(fps);self.loop=bool(loop)
        self.saved=scene_pose(host);self.binding=scene_binding(host);self.keys=deepcopy(host.keyframes)
        options=dict(count=count,mode=mode or ('keyframes' if len(self.keys)>=2 else 'rotate'),axis=axis,degrees=degrees,smooth=smooth,animate_channels=animate_channels,animate_objects=animate_objects,blend_palettes=blend_palettes,animate_text=animate_text)
        if options['mode']=='keyframes' and animate_objects:
            from weiview.animation.animation_coloring import validate_keyframe_colorings
            validate_keyframe_colorings(host.objects,self.keys)
        self.sequence=AnimationSequence(self.keys,self.saved,**options);self.sequence.at(0)
        from weiview.animation.animation_coloring import AnimationColorContext
        self.color_context=AnimationColorContext()
        self.selection=host.view.selection.selection();selected=host.selected_object();self.selected_id=selected['id'] if selected else None
        self.page=host.pages.currentWidget();self.roi_drawing=host.sections.roi_drawing
        self.playing=host.play_timer.isActive();self.play_interval=host.play_timer.interval();self.interactor_enabled=host.view.interactor.GetEnabled()
        self.navigation_interaction=host.view.navigation.interaction_enabled
        self.state='stopped';self.index=-1;self._started=False;self._ended=False;self.rendered_frames=0
        self.timer=QtCore.QTimer(self);self.timer.setTimerType(QtCore.Qt.PreciseTimer);self.timer.timeout.connect(self.tick)

    def current(self):
        from weiview.animation.animation import binding_current
        return not getattr(self.host,'_window_closed',False) and binding_current(self.host,self.binding)

    def start(self,*,playing=True,index=0):
        if self._started or self._ended:return
        self.sequence.at(index)
        if not self.current():raise ValueError('动画来源已改变，请重新打开预览')
        h=self.host;self._started=True;h.busy=True;h.stop_time_playback();h.set_job_controls(False);h.set_view('3d',remember=False)
        h.view.navigation.stop()
        h.view.vtk_widget.installEventFilter(self)
        self.state='paused';self.stateChanged.emit(self.state)
        if not self._apply(index):return
        if playing:self.play()
        else:h.view._settled()

    def eventFilter(self, widget, event):
        if self.state == 'playing' and event.type() in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.Wheel):
            self.pause()
        return False

    def _apply(self,index):
        if not self.current():self.stop();return False
        if index==self.index:return True
        try:
            from weiview.animation.animation import apply_pose
            pose=self.sequence.at(index);self.host.view._interacting();apply_pose(self.host,pose,persist_object_style=False,color_context=self.color_context)
            self.index=index;self.rendered_frames+=1;self.positionChanged.emit(index,self.sequence.count);return True
        except Exception as exc:
            self.stop(error=str(exc));return False

    def play(self):
        if not self._started or self._ended:return
        if not self.current():self.stop();return
        self.host.view.navigation.stop()
        if self.index==self.sequence.count-1 and not self._apply(0):return
        self._anchor_index=max(0,self.index);self._anchor_time=self.clock();self.state='playing'
        self.host.view._interacting();self.timer.start(max(1,round(1000/self.fps)));self.stateChanged.emit(self.state)

    def pause(self):
        if self.state!='playing':return
        self.timer.stop();self.state='paused';self.host.view._settled();self.stateChanged.emit(self.state)

    def seek(self,index):
        if not self._started or self._ended:return
        self.pause()
        self.host.view.navigation.stop()
        if self._apply(index):self.host.view._settled()

    def tick(self):
        if self.state!='playing':return
        if not self.current():self.stop();return
        index=self._anchor_index+int(max(0,self.clock()-self._anchor_time)*self.fps)
        if index>=self.sequence.count:
            if self.loop:index%=self.sequence.count
            else:
                if self._apply(self.sequence.count-1):self.pause()
                return
        self._apply(index)

    def stop(self,*,error=None,keep_camera=False):
        if not self._started or self._ended:return
        self._ended=True;self.timer.stop();h=self.host;current=self.current();restored=False
        try:
            h.view.vtk_widget.removeEventFilter(self)
            h.view.navigation.stop()
            if current:
                from weiview.animation.animation import apply_pose
                pose = dict(self.saved, **h.view.camera_state()) if keep_camera else self.saved
                apply_pose(h,pose,persist_object_style=False,color_context=self.color_context);h.view._settled();h.rebuild_tree(self.selected_id)
                h.view.selection.set_selection(self.selection,emit=True);h.pages.setCurrentWidget(self.page)
                if self.page is h.sections:h.sections.refresh(force=False)
                restored=True
        except Exception as exc:
            error=(error+'；' if error else '')+'恢复场景失败：'+str(exc)
        finally:
            self.color_context.close()
            h.busy=False
            h.view.navigation.set_interaction_enabled(self.navigation_interaction);h.view._settled()
            if self.interactor_enabled:h.view.interactor.Enable()
            else:h.view.interactor.Disable()
            h.set_job_controls(True)
            if restored and self.page is h.sections:h.sections.set_roi_drawing(self.roi_drawing)
            self.state='stopped';self.stateChanged.emit(self.state)
            if self.playing and restored:
                from weiview.app.widgets import icon
                h.play_timer.start(self.play_interval);h.play.setIcon(icon('pause'))
            self.finished.emit(restored)
        if error:self.failed.emit(error)
