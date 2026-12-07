"""Main-window adapter for External scene lifetime, editing and display state."""
from copy import deepcopy
from pathlib import Path
from threading import Event
from PyQt5 import QtCore,QtWidgets
from weiview.data_io.object_import import dataset_metadata, _validate_result
from weiview.scene.external_objects import prepare_external, place_external
from weiview.scene.external_rendering import prepare_external_display, make_external_actor, update_external_placement, apply_external_style, get_external_style
from weiview.scene.external_styles import normalize_external_style


class ExternalObjectsMixin:
    def fit_external_object(self,obj):
        if self.busy or not any(o is obj for o in self.objects) or obj['kind']!='external':return
        if self.external_manipulator:self.external_manipulator.finish(False)
        self.view.navigation.stop();self.set_view('3d');self.view.set_rotation_center(None)
        self.view.renderer.ResetCamera(self.view.objects[obj['id']].GetBounds())
        self.view.renderer.ResetCameraClippingRange();self.view.request_render()

    def set_external_tools(self,obj,*,box=False,trackball=False):
        if self.busy or self.dataset is None or self._window_closed or obj['kind']!='external' or not any(o is obj for o in self.objects):return
        from weiview.scene.external_manipulation import ExternalManipulator
        if self.external_manipulator and self.external_manipulator.obj is not obj:self.stop_external_tools()
        if self.external_manipulator is None:
            if not box and not trackball:return
            self.external_manipulator=ExternalManipulator(self,obj)
        if box or trackball:
            self.view.roi.set_visible(False)
            if self.view.distance:self.view.distance.Off()
            self.view.navigation.stop();self.set_view('3d')
        self.external_manipulator.set_modes(box,trackball)

    def stop_external_tools(self):
        if self.external_manipulator:
            self.external_manipulator.close();self.external_manipulator=None
        if self.external_dialog:
            for widget in (self.external_dialog.box_handle,self.external_dialog.trackball):
                with QtCore.QSignalBlocker(widget):widget.setChecked(False)

    def external_view_changed(self,*_):
        tool=self.external_manipulator
        if tool:
            tool.finish(False);tool.overlay.setVisible(tool.enabled and self.pages.currentWidget() is self.view)

    def _external_current(self,dataset,pixels,metadata,obj=None,result=None):
        return (not self._window_closed and self.dataset is dataset and dataset.data is pixels
            and dataset_metadata(dataset)==metadata and (obj is None or (any(o is obj for o in self.objects)
            and (result is None or obj['result'] is result))))

    def import_external(self,path=None,*,replace=None):
        if self.busy or self.dataset is None or self._window_closed:return
        from weiview.scene.geometry_scene import read_geometry
        from weiview.scene.external_object_dialog import ExternalObjectDialog
        dataset=self.dataset;pixels=dataset.data;metadata=dataset_metadata(dataset)
        previous=replace['result'] if replace is not None else None
        valid=lambda:self._external_current(dataset,pixels,metadata,replace,previous)
        if not valid():return
        if not path:
            path,_=QtWidgets.QFileDialog.getOpenFileName(self,'载入外部对象',str(Path(__file__).resolve().parents[2]/'results'),'外部几何 (*.iv *.vrml *.wrl)')
        if not path or self.busy:return
        def discarded():self.statusBar().showMessage('外部几何导入已取消或目标已改变。',12000)
        if not valid():discarded();return
        event=Event()
        def read():
            if event.is_set() or not valid():return None
            try:return read_geometry(path,cancel=lambda:event.is_set() or not valid())
            except InterruptedError:return None
        def ready(scene):
            if scene is None or event.is_set() or not valid():discarded();return
            dialog=ExternalObjectDialog(scene,metadata['unit'],name=replace['name'] if replace else Path(path).stem,parent=self)
            try:
                if dialog.exec_()!=QtWidgets.QDialog.Accepted:return
                parameters=dialog.parameters()
            finally:dialog.deleteLater()
            if event.is_set() or not valid():discarded();return
            def prepare():
                try:
                    result=prepare_external(scene,metadata['unit'],coordinate_unit=parameters['coordinate_unit'],unit_scale=parameters['unit_scale'],cancel=lambda:event.is_set() or not valid())
                    result=place_external(result,parameters['placement']);result['_external_display']=prepare_external_display(result,cancel=event.is_set)
                    return result if valid() and not event.is_set() else None
                except InterruptedError:return None
            def commit(result):
                if result is None or event.is_set() or not valid():discarded();return
                if replace is None:
                    self.accept_result('external',result,-1,-1,{},parameters['name'],(1.,1.,1.),allow_empty=True)
                else:self.apply_external_result(replace,result,name=parameters['name'])
                self.statusBar().showMessage('已载入外部对象；来源几何和单位选择随工程保存。',12000)
            self._run_cancellable_scene_job('准备外部对象',prepare,commit,event)
        self._run_cancellable_scene_job('读取外部几何',read,ready,event)

    def edit_external(self):
        if self.busy or self.dataset is None or self._window_closed:return
        obj=self.selected_object()
        if obj is None or obj['kind']!='external':
            self.statusBar().showMessage('请先在场景树选择外部对象。',10000);return
        if self.external_dialog:
            if self.external_dialog.obj is obj:self.external_dialog.show();return
            self.external_dialog.close()
        if self.animation_editor and self.animation_editor.preview_session:self.animation_editor.stop_preview()
        self.play_timer.stop();self.view.navigation.stop()
        from weiview.scene.external_object_dialog import ExternalObjectDialog
        dataset=self.dataset;pixels=dataset.data;metadata=dataset_metadata(dataset)
        dialog=ExternalObjectDialog(obj['result']['external_scene'],dataset.unit,metadata=obj['result']['external_meta'],name=obj['name'],editing=True,parent=self)
        dialog.obj=obj;self.external_dialog=dialog
        def apply(parameters):
            if not self.busy and self._external_current(dataset,pixels,metadata,obj):self.apply_external_parameters(obj,parameters)
        dialog.applied.connect(apply)
        dialog.loadRequested.connect(lambda:self.import_external(replace=obj))
        dialog.appearanceResetRequested.connect(lambda:self.reset_external_appearance(obj))
        dialog.toolsChanged.connect(lambda box,trackball:self.set_external_tools(obj,box=box,trackball=trackball))
        dialog.undoRequested.connect(lambda:self.undo_external(obj) if not self.busy else None)
        dialog.fitRequested.connect(lambda:self.fit_external_object(obj))
        def finished(_):
            self.stop_external_tools()
            if self.external_dialog is dialog:self.external_dialog=None
            dialog.deleteLater()
        dialog.finished.connect(finished);dialog.show()

    def apply_external_parameters(self,obj,parameters):
        if self.busy or self._window_closed or not any(o is obj for o in self.objects):return
        self.stop_external_tools()
        old=obj['result'];meta=old['external_meta']
        if parameters['coordinate_unit']==meta['coordinate_unit'] and parameters['unit_scale']==meta['unit_scale']:
            self.apply_external_result(obj,place_external(old,parameters['placement']),name=parameters['name']);return
        dataset=self.dataset;pixels=dataset.data;metadata=dataset_metadata(dataset);event=Event()
        valid=lambda:self._external_current(dataset,pixels,metadata,obj,old)
        dialog=self.external_dialog
        if dialog:dialog.set_busy(True)
        def calculate():
            try:
                result=prepare_external(old['external_scene'],metadata['unit'],coordinate_unit=parameters['coordinate_unit'],unit_scale=parameters['unit_scale'],cancel=lambda:event.is_set() or not valid())
                result=place_external(result,parameters['placement']);result['_external_display']=prepare_external_display(result,cancel=event.is_set)
                return result if valid() and not event.is_set() else None
            except InterruptedError:return None
        def done(result):
            if result is not None and valid() and not event.is_set():self.apply_external_result(obj,result,name=parameters['name'])
        def finish():
            if dialog is not None and self.external_dialog is dialog:dialog.set_busy(False)
        if not self._run_cancellable_scene_job('换算外部对象单位',calculate,done,event,on_finished=finish):
            finish()

    def apply_external_result(self,obj,result,*,name=None,remember=True):
        if self.dataset is None or self._window_closed or not any(o is obj for o in self.objects):return False
        _validate_result(obj,result,dataset_metadata(self.dataset))
        prior=obj['result'];name=obj['name'] if name is None else name
        if result['external_scene'] is prior['external_scene'] and result['external_meta']==prior['external_meta'] and name==obj['name']:return False
        actor=self.view.objects[obj['id']];style=get_external_style(actor);opacity=actor.GetProperty().GetOpacity()
        if result['external_scene'] is prior['external_scene'] and result['external_meta']['unit_scale']==prior['external_meta']['unit_scale']:
            update_external_placement(actor,result)
        else:
            prepared=make_external_actor(result)
            apply_external_style(prepared,style,color=obj['color'],opacity=opacity)
            prepared.SetVisibility(self.object_visible(obj))
            self.view.renderer.AddActor(prepared);self.view.renderer.RemoveActor(actor)
            self.view.objects[obj['id']]=prepared;result.pop('_external_display',None)
        if remember:
            history=self.object_history.setdefault(obj['id'],[]);history.append(dict(kind='external',result=prior,name=obj['name']));del history[:-2]
        obj.update(result=result,name=name,external_style=style,opacity=opacity)
        self.rebuild_tree(obj['id']);self.object_selected();self.view.request_render()
        if self.external_dialog and self.external_dialog.obj is obj:
            self.external_dialog.set_scene(result['external_scene'],result['external_meta'],name)
        return True

    def undo_external(self,obj):
        history=self.object_history.get(obj['id'],[])
        if not history:return
        entry=history[-1]
        current=obj['result'];previous=entry['result']
        if previous['external_scene'] is current['external_scene'] and previous['external_meta']['unit_scale']==current['external_meta']['unit_scale']:
            if self.apply_external_result(obj,previous,name=entry['name'],remember=False):history.pop()
            return
        dataset=self.dataset;pixels=dataset.data;metadata=dataset_metadata(dataset);event=Event();self.tracking_cancel=event
        valid=lambda:self._external_current(dataset,pixels,metadata,obj,current)
        def prepare():
            try:return prepare_external_display(previous,cancel=lambda:event.is_set() or not valid())
            except InterruptedError:return None
        def done(display):
            if display is None or event.is_set() or not valid():return
            previous['_external_display']=display
            try:
                if self.apply_external_result(obj,previous,name=entry['name'],remember=False):history.pop()
            finally:previous.pop('_external_display',None)
        self.run_job('撤销外部对象替换',prepare,done)

    def set_external_color_mode(self,obj,mode,*,color=None):
        if self.busy or obj['kind']!='external' or not any(o is obj for o in self.objects):return
        actor=self.view.objects[obj['id']];style=get_external_style(actor);style['color_mode']=mode
        if color is not None:obj['color']=list(color)
        style=normalize_external_style(style);apply_external_style(actor,style,color=obj['color'])
        obj['external_style']=style;self.view.request_render()

    def apply_external_material(self,obj,material,*,opacity=None):
        if self.busy or obj['kind']!='external' or not any(o is obj for o in self.objects):return
        actor=self.view.objects[obj['id']];style=get_external_style(actor);style['material']=dict(material)
        style=normalize_external_style(style);apply_external_style(actor,style,color=obj['color'],opacity=opacity)
        obj['external_style']=style
        if opacity is not None:obj['opacity']=opacity
        self.view.request_render()

    def reset_external_appearance(self,obj):
        if self.busy or not any(o is obj for o in self.objects):return
        style=normalize_external_style();apply_external_style(self.view.objects[obj['id']],style,color=obj['color'],opacity=1.)
        obj.update(external_style=style,opacity=1.);self.object_selected();self.view.request_render()
