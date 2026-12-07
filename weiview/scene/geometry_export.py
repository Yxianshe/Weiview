"""Portable, streamed Inventor/VRML surface files; no Qt, VTK or image access."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np

_BATCH=4096


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('几何导出已取消或来源已改变。')


def _validated(entry):
    points,offsets,indices=(np.asarray(entry[key]) for key in ('vertices','offsets','indices'))
    if points.ndim!=2 or points.shape[1]!=3 or points.dtype.kind not in 'fiu' or not np.isfinite(points).all():
        raise ValueError('几何顶点需要有限XYZ数组。')
    if (offsets.ndim!=1 or offsets.dtype.kind not in 'iu' or not len(offsets) or offsets[0]!=0
            or offsets[-1]!=len(indices) or np.any(offsets[1:]<offsets[:-1]) or np.any(np.diff(offsets)<3)):
        raise ValueError('面偏移需要完整且每面至少三个顶点。')
    if indices.ndim!=1 or indices.dtype.kind not in 'iu' or np.any(indices<0) or (indices.size and int(indices.max())>=len(points)):
        raise ValueError('几何面索引越界或不是整数。')
    matrix=np.asarray(entry['matrix'],dtype=float);color=np.asarray(entry['color'],dtype=float)
    opacity=float(entry['opacity']);colors=entry.get('colors')
    if matrix.shape!=(4,4) or not np.isfinite(matrix).all() or not np.array_equal(matrix[3],[0,0,0,1]):
        raise ValueError('对象变换需要有限仿射矩阵。')
    if color.shape!=(3,) or not np.isfinite(color).all() or np.any((color<0)|(color>1)) or not np.isfinite(opacity) or not 0<=opacity<=1:
        raise ValueError('对象RGB和不透明度需要在0至1范围。')
    if colors is not None:
        colors=np.asarray(colors)
        if colors.shape!=(len(offsets)-1,3) or colors.dtype!=np.uint8:raise ValueError('逐面颜色需要对应的uint8 RGB数组。')
    rgba=entry.get('rgba');normals=entry.get('normals');uv=entry.get('texcoords');kind=entry.get('normal_kind');normal_matrix=None
    for label,array,width,count in (('RGBA',rgba,4,len(points)),('UV',uv,2,len(points)),
            ('法线',normals,3,len(points) if kind=='point' else len(offsets)-1)):
        if array is None:continue
        array=np.asarray(array)
        if array.shape!=(count,width) or array.dtype.kind not in 'fiu' or not np.isfinite(array).all():raise ValueError(label+'需要对应的有限数组。')
        if label=='RGBA':
            if colors is not None or np.any((array<0)|(array>1)):raise ValueError('RGBA需在0至1范围，且不能同时指定逐面颜色。')
            rgba=array
        elif label=='UV':uv=array
        else:normals=array
    if normals is not None:
        if kind not in ('point','cell'):raise ValueError('法线需要point或cell绑定。')
        try:normal_matrix=np.linalg.inv(matrix[:3,:3])
        except np.linalg.LinAlgError:raise ValueError('法线不能通过奇异变换导出。') from None
        if not np.isfinite(normal_matrix).all():raise ValueError('法线变换不是有限数。')
    solid=entry.get('solid',False)
    if type(solid) is not bool:raise ValueError('封闭面提示必须为布尔值。')
    return dict(entry,vertices=points,offsets=offsets,indices=indices,matrix=matrix,color=color,opacity=opacity,colors=colors,
        rgba=rgba,normals=normals,normal_kind=kind,normal_matrix=normal_matrix,texcoords=uv,solid=solid)


def _numbers(values):
    return ' '.join(format(float(value),'.17g') for value in values)


def _vectors(stream,values,cancel,matrix=None,*,colors=False):
    for start in range(0,len(values),_BATCH):
        _check(cancel);block=values[start:start+_BATCH]
        if colors:block=block.astype(float)/255
        if matrix is not None:block=block@matrix[:3,:3].T+matrix[:3,3]
        if not np.isfinite(block).all():raise ValueError('变换后的几何坐标不是有限数。')
        stream.writelines(_numbers(row)+',\n' for row in block)


def _faces(stream,entry,cancel):
    reverse=np.linalg.det(entry['matrix'][:3,:3])<0
    offsets,indices=entry['offsets'],entry['indices']
    for face in range(len(offsets)-1):
        if face%_BATCH==0:_check(cancel)
        polygon=indices[int(offsets[face]):int(offsets[face+1])]
        if reverse:polygon=polygon[::-1]
        stream.write(' '.join(str(int(value)) for value in polygon)+' -1,\n')


def _color_indices(stream,count,cancel):
    for start in range(0,count,_BATCH):
        _check(cancel)
        stream.write(' '.join(str(value) for value in range(start,min(start+_BATCH,count)))+'\n')


def _normal_vectors(stream,entry,cancel):
    values=entry['normals']
    for start in range(0,len(values),_BATCH):
        _check(cancel);block=values[start:start+_BATCH]@entry['normal_matrix']
        if not np.isfinite(block).all():raise ValueError('变换后的法线不是有限数。')
        scale=np.max(np.abs(block),axis=1,keepdims=True)
        block=np.divide(block,scale,out=np.zeros_like(block),where=scale>0)
        length=np.linalg.norm(block,axis=1,keepdims=True)
        block=np.divide(block,length,out=np.zeros_like(block),where=length>0)
        stream.writelines(_numbers(row)+',\n' for row in block)


def _write_attributes(stream,entry,inventor,cancel):
    count=len(entry['offsets'])-1
    if entry['normals'] is not None:
        point=entry['normal_kind']=='point'
        stream.write(('Normal' if inventor else 'normal Normal')+' { vector [\n')
        _normal_vectors(stream,entry,cancel);stream.write('] }\n')
        if inventor:stream.write('NormalBinding { value '+('PER_VERTEX_INDEXED' if point else 'PER_FACE_INDEXED')+' }\n')
        else:stream.write('normalPerVertex '+('TRUE' if point else 'FALSE')+'\n')
    if entry['texcoords'] is not None:
        stream.write(('TextureCoordinate2' if inventor else 'texCoord TextureCoordinate')+' { point [\n')
        _vectors(stream,entry['texcoords'],cancel);stream.write('] }\n')
        if inventor:stream.write('TextureCoordinateBinding { value PER_VERTEX_INDEXED }\n')


def _write_rich_object(stream,entry,index,inventor,cancel):
    rgba=entry['rgba'];colors=entry['colors'];count=len(entry['offsets'])-1
    stream.write('# Object '+json.dumps(dict(name=str(entry.get('name','')),unit=str(entry.get('unit',''))),ensure_ascii=True)+'\n')
    if inventor:
        stream.write(f'DEF Object_{index} Separator {{\nShapeHints {{ vertexOrdering COUNTERCLOCKWISE shapeType '+('SOLID' if entry['solid'] else 'UNKNOWN_SHAPE_TYPE')+' faceType UNKNOWN_FACE_TYPE }\nMaterial {\n')
        if rgba is not None or colors is not None:
            stream.write('diffuseColor [\n');_vectors(stream,rgba[:,:3] if rgba is not None else colors,cancel,colors=rgba is None);stream.write(']\n')
        else:stream.write('diffuseColor '+_numbers(entry['color'])+'\n')
        if rgba is not None:
            stream.write('transparency [\n')
            for start in range(0,len(rgba),_BATCH):
                _check(cancel);stream.write(_numbers(1-rgba[start:start+_BATCH,3]*entry['opacity'])+'\n')
            stream.write(']\n')
        else:stream.write('transparency '+format(1-entry['opacity'],'.17g')+'\n')
        binding='PER_VERTEX_INDEXED' if rgba is not None else 'PER_FACE_INDEXED' if colors is not None else 'OVERALL'
        stream.write('}\nMaterialBinding { value '+binding+' }\nCoordinate3 { point [\n')
    else:
        stream.write(f'DEF Object_{index} Shape {{\nappearance Appearance {{ material Material {{ diffuseColor '+_numbers(entry['color'])+' transparency '+format(1-entry['opacity'],'.17g')+' } }\ngeometry IndexedFaceSet { ccw TRUE convex FALSE solid '+('TRUE' if entry['solid'] else 'FALSE')+'\ncoord Coordinate { point [\n')
    _vectors(stream,entry['vertices'],cancel,entry['matrix']);stream.write('] }\n')
    _write_attributes(stream,entry,inventor,cancel)
    if inventor:stream.write('IndexedFaceSet {\n')
    stream.write('coordIndex [\n');_faces(stream,entry,cancel);stream.write(']\n')
    if rgba is not None or colors is not None:
        if not inventor:
            stream.write('colorPerVertex '+('TRUE' if rgba is not None else 'FALSE')+'\ncolor Color { color [\n')
            _vectors(stream,rgba[:,:3] if rgba is not None else colors,cancel,colors=rgba is None);stream.write('] }\n')
        stream.write(('materialIndex' if inventor else 'colorIndex')+' [\n')
        if rgba is not None:_faces(stream,entry,cancel)
        else:_color_indices(stream,count,cancel)
        stream.write(']\n')
    if entry['normals'] is not None:
        stream.write('normalIndex [\n')
        if entry['normal_kind']=='point':_faces(stream,entry,cancel)
        else:_color_indices(stream,count,cancel)
        stream.write(']\n')
    if entry['texcoords'] is not None:
        stream.write(('textureCoordIndex' if inventor else 'texCoordIndex')+' [\n');_faces(stream,entry,cancel);stream.write(']\n')
    stream.write('}\n}\n')


def _vrml_pieces(entry,cancel):
    """VRML2 has RGB colors and one material alpha, not per-vertex alpha."""
    if entry['rgba'] is None:return [entry]
    offsets,indices=entry['offsets'],entry['indices'];count=len(offsets)-1
    alpha=np.empty(count)
    for face in range(count):
        if face%_BATCH==0:_check(cancel)
        values=entry['rgba'][indices[int(offsets[face]):int(offsets[face+1])],3]*entry['opacity']
        if np.any(values!=values[0]):raise ValueError('VRML2不能保留同一面内不同顶点透明度；请选择Inventor(.iv)或保存工程。')
        alpha[face]=values[0]
    levels,first,inverse=np.unique(alpha,return_index=True,return_inverse=True)
    if len(levels)==1:return [dict(entry,opacity=float(levels[0]))]
    order=np.argsort(inverse,kind='stable');starts=np.r_[0,np.cumsum(np.bincount(inverse))];pieces=[]
    for group in np.argsort(first):
        _check(cancel);faces=order[starts[group]:starts[group+1]];corners=[]
        for at,face in enumerate(faces):
            if at%_BATCH==0:_check(cancel)
            corners.append(indices[int(offsets[face]):int(offsets[face+1])])
        used,remapped=np.unique(np.concatenate(corners),return_inverse=True)
        piece=dict(entry,vertices=entry['vertices'][used],indices=remapped,
            offsets=np.r_[0,np.cumsum(offsets[faces+1]-offsets[faces])],rgba=entry['rgba'][used],opacity=float(levels[group]))
        if entry['normals'] is not None:piece['normals']=entry['normals'][used if entry['normal_kind']=='point' else faces]
        if entry['texcoords'] is not None:piece['texcoords']=entry['texcoords'][used]
        pieces.append(piece)
    return pieces


def _write_object(stream,entry,index,inventor,cancel):
    if any(entry[key] is not None for key in ('rgba','normals','texcoords')):
        return _write_rich_object(stream,entry,index,inventor,cancel)
    stream.write('# Object '+json.dumps(dict(name=str(entry.get('name','')),unit=str(entry.get('unit',''))),ensure_ascii=True)+'\n')
    transparency=format(1-entry['opacity'],'.17g');color=_numbers(entry['color'])
    colors=entry['colors'];count=len(entry['offsets'])-1
    if inventor:
        stream.write(f'DEF Object_{index} Separator {{\nShapeHints {{ vertexOrdering COUNTERCLOCKWISE shapeType UNKNOWN_SHAPE_TYPE faceType UNKNOWN_FACE_TYPE }}\nMaterial {{\n')
        if colors is None:stream.write('diffuseColor '+color+'\n')
        else:
            stream.write('diffuseColor [\n');_vectors(stream,colors,cancel,colors=True);stream.write(']\n')
        stream.write('transparency '+transparency+'\n}\nMaterialBinding { value '+('OVERALL' if colors is None else 'PER_FACE_INDEXED')+' }\nCoordinate3 { point [\n')
    else:
        stream.write(f'DEF Object_{index} Shape {{\nappearance Appearance {{ material Material {{ diffuseColor {color} transparency {transparency} }} }}\ngeometry IndexedFaceSet {{ solid FALSE convex FALSE ccw TRUE\ncoord Coordinate {{ point [\n')
    _vectors(stream,entry['vertices'],cancel,entry['matrix']);stream.write('] }\n')
    if inventor:stream.write('IndexedFaceSet {\n')
    stream.write('coordIndex [\n');_faces(stream,entry,cancel);stream.write(']\n')
    if colors is not None:
        if not inventor:
            stream.write('colorPerVertex FALSE\ncolor Color { color [\n')
            _vectors(stream,colors,cancel,colors=True);stream.write('] }\n')
        stream.write(('materialIndex' if inventor else 'colorIndex')+' [\n')
        _color_indices(stream,count,cancel);stream.write(']\n')
    stream.write('}\n}\n')


def write_geometry(path,entries,*,cancel=None):
    """Atomically stream selected polygon snapshots; preserve input arrays.

    These external display formats do not replace a scientific project archive.
    Numeric text retains17digits; consumers may still use single precision.
    """
    path=Path(path);suffix=path.suffix.lower()
    if suffix not in ('.iv','.wrl','.vrml'):raise ValueError('请选择Inventor(.iv)或VRML(.wrl/.vrml)。')
    _check(cancel);prepared=[]
    for entry in entries:
        _check(cancel);prepared.append(_validated(entry))
    if not sum(len(entry['offsets'])-1 for entry in prepared):raise ValueError('没有可导出的表面面片。')
    if suffix!='.iv':prepared=[piece for entry in prepared for piece in _vrml_pieces(entry,cancel)]
    stage_root=path.parent/'temp';stage_root.mkdir(parents=True,exist_ok=True)
    stage=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',newline='\n',prefix='geometry-',suffix='.tmp',dir=stage_root,delete=False) as stream:
            stage=Path(stream.name)
            stream.write('#Inventor V2.1 ascii\n' if suffix=='.iv' else '#VRML V2.0 utf8\n')
            for index,entry in enumerate(prepared):
                _check(cancel);_write_object(stream,entry,index,suffix=='.iv',cancel)
        _check(cancel);os.replace(stage,path)
    finally:
        if stage is not None and stage.exists():stage.unlink()
    return path
