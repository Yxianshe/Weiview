"""One current candidate slice: exact old paths, prepared geometry and ID blocks."""
import numpy as np
from PyQt5 import QtCore,QtGui
from weiview.filaments.filament_slice import AXES, clipped_edges


def append_path(target,source):
    if source.isEmpty() and source.elementCount():target.moveTo(source.currentPosition())
    else:target.addPath(source)


class PathBlocks:
    def __init__(self,geometry,ids,kinds,classes,selected_kind,*,points=False,scale=1.):
        self.geometry=geometry;self.ids=ids;self.kinds=kinds;self.classes=classes;self.selected_kind=selected_kind;self.points=points
        self.id_blocks={}
        for start in range(0,len(ids),64):
            for identity in set(map(int,ids[start:start+64])):self.id_blocks.setdefault(identity,[]).append(start//64)
        self.scale=None;self.set_scale(scale)

    def draw(self,path,index):
        if self.points:
            p=self.geometry[index];radius=4/self.scale;path.addEllipse(QtCore.QPointF(float(p[0]),float(p[1])),radius,radius)
        else:
            p,q=self.geometry[index];path.moveTo(float(p[0]),float(p[1]));path.lineTo(float(q[0]),float(q[1]))

    def set_scale(self,scale):
        scale=max(abs(scale),1e-12)
        if self.scale is not None and (not self.points or self.scale==scale):return
        self.scale=scale;self.blocks=[];self._selected=None;self._result=None
        for start in range(0,len(self.ids),64):
            paths=[QtGui.QPainterPath() for _ in range(self.classes)]
            for i in range(start,min(start+64,len(self.ids))):self.draw(paths[int(self.kinds[i])],i)
            self.blocks.append(paths)

    def paths(self,selected):
        selected=frozenset(selected)
        if selected!=self._selected:
            dirty={block for identity in selected for block in self.id_blocks.get(identity,())}
            result=[QtGui.QPainterPath() for _ in range(self.classes)]
            for block,base in enumerate(self.blocks):
                if block in dirty:
                    base=[QtGui.QPainterPath() for _ in range(self.classes)]
                    for i in range(block*64,min(block*64+64,len(self.ids))):
                        kind=self.selected_kind if int(self.ids[i]) in selected else int(self.kinds[i]);self.draw(base[kind],i)
                for target,source in zip(result,base):append_path(target,source)
            self._selected=selected;self._result=result
        return [QtGui.QPainterPath(path) for path in self._result]


class CandidatePreview(QtCore.QObject):
    def __init__(self,editor,kind):
        super().__init__(editor);self.editor=editor;self.kind=kind;self.points=None;self.connections=None
        self.shaft=QtGui.QPainterPath();self.refs=None;self.key=None;self._line_paths=None;self._selection=None
        editor.canvas.viewScaleChanged.connect(self.scale_changed)

    def state(self):
        s=self.editor;d=s.owner;g=d.draft;spine=self.kind=='spine'
        names=('points','edges','spine_seed_points','spine_seed_ids','spine_seed_labels','spine_seed_predictions','spine_seed_scores','spine_status','spine_path_offsets','spine_path_points') if spine else ('points','edges','segment_ids','seed_points','seed_ids','seed_labels','seed_predictions','seed_scores','branches')
        refs=tuple(g.get(name) for name in names)
        if not spine:refs+=g['filament_meta'].get('branch_classification'),
        key=(s.plane.currentText(),s.index.value(),tuple(d.spacing),d.frame,s.channel.currentData() if spine else d.channel,s.response.value(),s.probability.value(),s.only_kept.isChecked(),
            g['filament_meta'].get('spines',{}).get('stale',False) if spine else s.mode.currentData())
        return refs,key

    def render(self):
        refs,key=self.state()
        if self.refs is None or self.key!=key or any(a is not b for a,b in zip(self.refs,refs)):
            self.points=None;self.connections=None;self.shaft=QtGui.QPainterPath();self._line_paths=None;self._selection=None
            if self.kind=='seed':self.prepare_seed()
            else:self.prepare_spine()
            self.refs=refs;self.key=key
        self.compose()

    def prepare_seed(self):
        s=self.editor;d=s.owner;g=d.draft;a,b,normal=AXES[s.plane.currentText()];offset=d.spacing[[a,b]]*.5
        if s.mode.currentData()=='seeds' and 'seed_points' in g:
            labels=g['seed_labels'];scores=g['seed_predictions'];keep=s.effective_keep(labels,scores)
            indices=np.flatnonzero(s.seed_visible()&(abs(g['seed_points'][:,normal]-s.index.value()*d.spacing[normal])<=d.spacing[normal]*.5))
            kinds=np.where(keep,1,np.where((labels==2)|(scores>=0),2,0))
            self.points=PathBlocks(g['seed_points'][indices][:,[a,b]]+offset,g['seed_ids'][indices],kinds[indices],4,3,points=True,scale=s.canvas.transform().m11())
        elif s.mode.currentData()=='branches':
            state=s.branch_state();labels=dict(zip(state['ids'],state['labels']));keep=dict(zip(state['ids'],s.effective_keep(state['labels'],state['predictions'])));scores=dict(zip(state['ids'],state['predictions']))
            lines,indices=clipped_edges(g['points'],g['edges'],s.plane.currentText(),s.index.value(),d.spacing);ids=g['segment_ids'][indices]
            visible=np.array([not s.only_kept.isChecked() or bool(keep.get(int(identity))) for identity in ids],dtype=bool)
            ids=ids[visible];kinds=np.array([1 if keep.get(int(i)) else 2 if labels.get(int(i))==2 or scores.get(int(i),-1)>=0 else 0 for i in ids],dtype=np.uint8)
            self.connections=PathBlocks(lines[visible]+offset,ids,kinds,4,3)

    def prepare_spine(self):
        s=self.editor;d=s.owner;g=d.draft;a,b,normal=AXES[s.plane.currentText()];offset=d.spacing[[a,b]]*.5
        lines,_=clipped_edges(g['points'],g['edges'],s.plane.currentText(),s.index.value(),d.spacing)
        for p,q in lines+offset:self.shaft.moveTo(float(p[0]),float(p[1]));self.shaft.lineTo(float(q[0]),float(q[1]))
        if 'spine_seed_ids' not in g:return
        visible=s.visible();keep=s.keep();labels=g['spine_seed_labels'];scores=g['spine_seed_predictions'];kinds=np.where(keep,1,np.where((labels==2)|(scores>=0),2,3))
        indices=np.flatnonzero(visible&(abs(g['spine_seed_points'][:,normal]-s.index.value()*d.spacing[normal])<=d.spacing[normal]*.5))
        self.points=PathBlocks(g['spine_seed_points'][indices][:,[a,b]]+offset,g['spine_seed_ids'][indices],kinds[indices],5,4,points=True,scale=s.canvas.transform().m11())
        if g['filament_meta']['spines'].get('stale',False):return
        geometries=[];identities=[];classes=[]
        for i in np.flatnonzero(visible&(g['spine_status']==1)):
            lo,hi=g['spine_path_offsets'][i:i+2];points=g['spine_path_points'][lo:hi]
            if len(points)<2:continue
            edges=np.column_stack((np.arange(len(points)-1),np.arange(1,len(points))))
            pieces,_=clipped_edges(points,edges,s.plane.currentText(),s.index.value(),d.spacing)
            if len(pieces):
                geometries.append(pieces+offset);identities.append(np.full(len(pieces),g['spine_seed_ids'][i],dtype=g['spine_seed_ids'].dtype));classes.append(np.full(len(pieces),kinds[i],dtype=np.uint8))
        if geometries:self.connections=PathBlocks(np.concatenate(geometries),np.concatenate(identities),np.concatenate(classes),5,4)

    def compose(self):
        s=self.editor;spine=self.kind=='spine';count=5 if spine else 4
        try:selected=frozenset(s.selected())
        except ValueError:selected=frozenset()
        if self._line_paths is None or self._selection!=selected:
            self._line_paths=self.connections.paths(selected) if self.connections is not None else [QtGui.QPainterPath() for _ in range(count)]
            if spine:self._line_paths[0]=QtGui.QPainterPath(self.shaft)
            self._selection=selected
        paths=[QtGui.QPainterPath(path) for path in self._line_paths]
        if self.points is not None:
            self.points.set_scale(s.canvas.transform().m11())
            for target,source in zip(paths,self.points.paths(selected)):append_path(target,source)
        colors=('#329c8b','#38a88b','#d96672','#e19b47','#c66bd6') if spine else ('#6daacb','#24b29a','#dc686f','#d86bc5')
        for i,(item,path,color) in enumerate(zip(s.overlays,paths,colors)):
            pen=QtGui.QPen(QtGui.QColor(color),1.5 if spine and i==0 else 2);pen.setCosmetic(True);item.setPen(pen);item.setBrush(QtGui.QBrush(QtGui.QColor(color)));item.setPath(path)

    def scale_changed(self,*_):
        if not self.editor.closed and self.points is not None:self.compose()
