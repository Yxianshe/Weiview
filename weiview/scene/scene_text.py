"""One bounded, non-pickable VTK label layer; source geometry stays borrowed."""
from pathlib import Path
import vtk
from weiview.scene.scene_text_core import normalize_settings, prepare_records


class SceneTextLayer:
    def __init__(self,view):
        self.view=view;self._settings=normalize_settings();self.actor=None;self.records=[];self.truncated=False
        self._signature=None;self._transform_stamp=None;self._font_stamp=None;self._sources=();self._object_keys=()
        self._observer=view.window.AddObserver('StartEvent',self._on_render)

    def parameters(self):return dict(self._settings)

    def configure(self,settings):
        p=normalize_settings(settings)
        if p==self._settings:return False
        self._settings=p;self.refresh();self.view.request_render();return True

    def _pipeline(self):
        if self.actor is not None:return
        self.poly=vtk.vtkPolyData();self.poly.SetPoints(vtk.vtkPoints())
        self.hierarchy=vtk.vtkPointSetToLabelHierarchy();self.hierarchy.SetInputData(self.poly)
        self.hierarchy.SetLabelArrayName('labels');self.hierarchy.SetPriorityArrayName('priority')
        prop=self.hierarchy.GetTextProperty();prop.SetColor(.96,.97,1.);prop.SetShadow(True)
        font=Path('C:/Windows/Fonts/msyh.ttc')
        if font.is_file():prop.SetFontFamily(vtk.VTK_FONT_FILE);prop.SetFontFile(str(font))
        self.mapper=vtk.vtkLabelPlacementMapper();self.mapper.SetInputConnection(self.hierarchy.GetOutputPort());self.mapper.UseDepthBufferOff();self.mapper.PlaceAllLabelsOff()
        self.actor=vtk.vtkActor2D();self.actor.SetMapper(self.mapper);self.actor.PickableOff();self.view.renderer.AddViewProp(self.actor)

    def _rows(self,entry,ids):
        if entry.graph is not None:
            rows=entry.graph.iter_label_rows(self.view.selection.level(entry.kind),ids,text_only=self._settings['mode']=='custom')
        else:
            def ordinary():
                wanted=set(ids) if ids is not None else None
                for i,row in enumerate(entry.result.get('rows',())):
                    if wanted is not None and int(row['id']) not in wanted:continue
                    point=entry.points[i]
                    yield dict(id=row['id'],label=row.get('label',''),custom_label=row.get('custom_label',row.get('label','')),x=point[0],y=point[1],z=point[2])
            rows=ordinary()
        visibility=getattr(entry.actor,'_annotation_visibility',None);planes=entry.actor.GetMapper().GetClippingPlanes();matrix=entry.actor.GetMatrix()
        for row in rows:
            if entry.graph is not None and visibility is not None:
                if not entry.graph.label_visible(self.view.selection.level(entry.kind),int(row['id']),visibility):continue
            if planes and planes.GetNumberOfItems():
                try:world=matrix.MultiplyPoint((float(row['x']),float(row['y']),float(row['z']),1.))
                except (TypeError,ValueError,OverflowError):continue
                if any(planes.GetItem(i).EvaluateFunction(world[:3])<0 for i in range(planes.GetNumberOfItems())):continue
            yield row

    @staticmethod
    def _display_stamp(entry):
        mapper=entry.actor.GetMapper();planes=mapper.GetClippingPlanes()
        clips=tuple((tuple(planes.GetItem(i).GetOrigin()),tuple(planes.GetItem(i).GetNormal())) for i in range(planes.GetNumberOfItems())) if planes else ()
        matrix=entry.actor.GetMatrix()
        from weiview.scene.graph_coloring import graph_geometry_stamp
        return (graph_geometry_stamp(mapper.GetInput()) if entry.graph is not None else 0,clips,
            tuple(matrix.GetElement(i,j) for i in range(4) for j in range(4)) if clips else ())

    def _on_render(self,*_):self.refresh()

    def invalidate(self):
        self.records=[];self.truncated=False;self._sources=();self._object_keys=();self._signature=None;self._transform_stamp=None
        if self.actor is not None:self.poly.Initialize();self.poly.SetPoints(vtk.vtkPoints())

    def refresh(self):
        if self.view is None:return False
        if not self._settings['enabled']:
            changed=bool(self.records);self.records=[];self.truncated=False;self._sources=();self._object_keys=();self._signature=None;self._transform_stamp=None
            if self.actor is not None:
                self.actor.SetVisibility(False)
                if changed:self.poly.Initialize();self.poly.SetPoints(vtk.vtkPoints())
            return changed
        selection=self.view.selection;mapping=selection.selection();selected=self._settings['scope']=='selected';entries=selection._entries
        signature=(self._settings['mode'],self._settings['scope'],self._settings['maximum'],tuple((key,id(entry),id(entry.result),id(entry.actor),
            selection.level(entry.kind),bool(entry.actor.GetVisibility()),entry.actor.GetProperty().GetOpacity()>0,tuple(mapping.get(key,())) if selected else (),self._display_stamp(entry)) for key,entry in entries.items()))
        self._pipeline();self.actor.SetVisibility(True)
        changed=signature!=self._signature
        if changed:
            records=[];truncated=False
            for key,entry in entries.items():
                if not entry.actor.GetVisibility() or entry.actor.GetProperty().GetOpacity()<=0:continue
                ids=mapping.get(key,()) if selected else None
                if selected and not ids:continue
                remaining=self._settings['maximum']-len(records)
                # One extra valid record detects truncation without materializing full tables.
                batch,more=prepare_records(self._rows(entry,ids),mode=self._settings['mode'],maximum=max(1,remaining))
                if remaining==0:
                    if batch:truncated=True;break
                    continue
                records.extend(dict(item,object_key=key) for item in batch);truncated|=more
                if more:break
            self.records=records;self.truncated=truncated;self._sources=tuple(entry.result for entry in entries.values());self._signature=signature;self._transform_stamp=None
            self._object_keys=tuple(dict.fromkeys(item['object_key'] for item in records))
            strings=vtk.vtkStringArray();strings.SetName('labels');priority=vtk.vtkDoubleArray();priority.SetName('priority')
            for i,item in enumerate(records):strings.InsertNextValue(item['text']);priority.InsertNextValue(len(records)-i)
            self.poly.GetPointData().AddArray(strings);self.poly.GetPointData().AddArray(priority)
        self._update_positions(entries);self._update_font();return changed

    def _update_positions(self,entries):
        matrices={key:entries[key].actor.GetMatrix() for key in self._object_keys}
        stamp=tuple((key,tuple(matrix.GetElement(i,j) for i in range(4) for j in range(4))) for key,matrix in matrices.items())
        if stamp==self._transform_stamp:return
        points=vtk.vtkPoints();points.SetDataTypeToDouble()
        for item in self.records:
            xyz=matrices[item['object_key']].MultiplyPoint((*item['position'],1.));points.InsertNextPoint(*xyz[:3])
        self.poly.SetPoints(points);self._transform_stamp=stamp

    def _update_font(self):
        # The render window can temporarily have export dimensions independent
        # of the Qt widget; vertical scale also includes native display DPI.
        stamp=(self._settings['font_size'],self.view.window.GetSize()[1]/max(self.view.vtk_widget.height(),1),self.view.window.GetDPI())
        if stamp!=self._font_stamp:
            self.hierarchy.GetTextProperty().SetFontSize(max(1,round(stamp[0]*stamp[1]*72/max(stamp[2],1))));self._font_stamp=stamp

    def close(self):
        if self.view is None:return
        self.view.window.RemoveObserver(self._observer)
        if self.actor is not None:self.view.renderer.RemoveViewProp(self.actor)
        self.records=[];self._sources=();self._object_keys=();self.view=None
