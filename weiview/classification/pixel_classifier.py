"""Binary multiscale pixel forests, tiled features, and numeric NPZ persistence."""
import json
from itertools import product
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

ARRAY_KEYS=('offsets','left','right','feature','threshold','foreground','importance')
FORMAT='weiview-pixel-forest-v1'


class ClassificationCancelled(RuntimeError):pass


def _check_cancel(cancelled):
    if cancelled is not None and cancelled():raise ClassificationCancelled('计算已取消')


def _geometry(volume,spacing,scales):
    volume=np.asarray(volume);spacing=np.asarray(spacing,dtype=float);scales=np.asarray(scales,dtype=float)
    if volume.ndim!=3 or 0 in volume.shape or volume.dtype.kind not in 'buif':raise ValueError('需要非空 ZYX 数值体数据')
    if spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0):raise ValueError('XYZ 体素间距必须为有限正数')
    if scales.shape!=(3,) or not np.isfinite(scales).all() or np.any(scales<=0) or np.any(np.diff(scales)<=0):
        raise ValueError('需要三个递增的正数物理 σ')
    return volume,spacing,scales


def _tile_shape(shape):
    if len(shape)!=3 or any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<1 for v in shape):
        raise ValueError('块尺寸必须为三个正整数')
    return np.asarray(shape,dtype=np.intp)


def feature_tile(volume,start,stop,spacing=(1,1,1),scales=(.5,1,2)):
    """Full-resolution float32 features for a ZYX block, with a 4-sigma halo.

    Features: raw, three physical Gaussian scales, physical gradient magnitude
    and Laplacian at the middle scale. Nonfinite source samples are zero-filled
    before filters; consumers exclude their original locations from results.
    """
    volume,spacing,scales=_geometry(volume,spacing,scales)
    start=np.asarray(start,dtype=np.intp);stop=np.asarray(stop,dtype=np.intp)
    if start.shape!=(3,) or stop.shape!=(3,) or np.any(start<0) or np.any(stop>volume.shape) or np.any(stop<=start):
        raise ValueError('特征块范围无效')
    steps=spacing[::-1];halo=np.ceil(4*scales[-1]/steps).astype(np.intp)+1
    low=np.maximum(0,start-halo);high=np.minimum(volume.shape,stop+halo)
    crop=volume[tuple(slice(a,b) for a,b in zip(low,high))]
    with np.errstate(over='ignore',invalid='ignore'):data=np.asarray(crop,dtype=np.float32)
    if np.any(np.isfinite(crop)&~np.isfinite(data)):raise ValueError('图像强度超出分类特征的 float32 范围')
    data=np.nan_to_num(data,copy=True,nan=0,posinf=0,neginf=0)
    inner=tuple(slice(a,b) for a,b in zip(start-low,stop-low))
    features=np.empty((*tuple(stop-start),6),np.float32);features[...,0]=data[inner]
    for i,sigma in enumerate(scales,1):features[...,i]=ndi.gaussian_filter(data,sigma/steps)[inner]
    gradient=np.zeros(tuple(stop-start),np.float64);laplace=np.zeros_like(gradient)
    for axis in range(3):
        order=[0,0,0];order[axis]=1
        derivative=ndi.gaussian_filter(data,scales[1]/steps,order=order)[inner].astype(np.float64)/steps[axis]
        gradient+=derivative**2
        order[axis]=2
        laplace+=ndi.gaussian_filter(data,scales[1]/steps,order=order)[inner]/steps[axis]**2
    features[...,4]=np.sqrt(gradient);features[...,5]=laplace
    if not np.isfinite(features).all():raise ValueError('分类特征超出数值范围，请检查强度与物理间距')
    return features


def forest_to_model(forest,scales,unit,channel_name,counts):
    if not np.array_equal(forest.classes_,[0,1]) or forest.n_features_in_!=6:raise ValueError('分类器必须为六特征的二分类森林')
    offsets=[0];left=[];right=[];features=[];thresholds=[];probabilities=[]
    for estimator in forest.estimators_:
        tree=estimator.tree_;offset=offsets[-1]
        left.append(np.where(tree.children_left>=0,tree.children_left+offset,-1))
        right.append(np.where(tree.children_right>=0,tree.children_right+offset,-1))
        features.append(tree.feature);thresholds.append(tree.threshold)
        values=tree.value.reshape(tree.node_count,2)
        probabilities.append(values[:,1]/values.sum(axis=1));offsets.append(offset+tree.node_count)
    metadata=dict(format=FORMAT,scales=[float(v) for v in scales],unit=str(unit).replace('μ','µ'),channel_name=str(channel_name),
        feature_names=['raw',*[f'gaussian_{v:g}' for v in scales],f'gradient_{scales[1]:g}',f'laplacian_{scales[1]:g}'],
        n_trees=len(forest.estimators_),used_samples=counts)
    return dict(metadata=metadata,offsets=np.array(offsets,np.int64),left=np.concatenate(left),right=np.concatenate(right),
        feature=np.concatenate(features),threshold=np.concatenate(thresholds),foreground=np.concatenate(probabilities),
        importance=np.asarray(forest.feature_importances_,dtype=float))


def _sample_annotations(volume,annotations,maximum,rng,cancelled):
    flat=annotations.ravel();samples={1:np.empty(0,np.int64),2:np.empty(0,np.int64)};counts={1:0,2:0}
    # Bounded reservoir: no all-labeled-voxel coordinate matrix or full raw copy.
    for begin in range(0,len(flat),262144):
        _check_cancel(cancelled)
        for label in (1,2):
            fresh=np.flatnonzero(flat[begin:begin+262144]==label)+begin
            if len(fresh):fresh=fresh[np.isfinite(volume[np.unravel_index(fresh,volume.shape)])]
            n=len(fresh)
            if not n:continue
            old=counts[label];total=old+n;size=min(maximum,total)
            keep_old=int(rng.hypergeometric(old,n,size));keep_new=size-keep_old
            a=rng.choice(samples[label],keep_old,replace=False) if keep_old else np.empty(0,np.int64)
            b=rng.choice(fresh,keep_new,replace=False) if keep_new else np.empty(0,np.int64)
            samples[label]=np.concatenate((a,b));counts[label]=total
    if any(counts[label]<2 for label in (1,2)):raise ValueError('前景和背景各需至少两个有限原图体素的标注')
    indices=np.concatenate((samples[1],samples[2]));targets=np.r_[np.ones(len(samples[1]),np.uint8),np.zeros(len(samples[2]),np.uint8)]
    return np.column_stack(np.unravel_index(indices,volume.shape)),targets,counts


def train_classifier(volume,annotations,spacing=(1,1,1),*,scales=(.5,1,2),n_trees=32,max_depth=12,
                     max_samples_per_class=25000,unit='px',channel_name='',seed=0,tile_shape=(64,64,64),cancelled=None):
    _check_cancel(cancelled);volume,spacing,scales=_geometry(volume,spacing,scales);tile=_tile_shape(tile_shape)
    annotations=np.asarray(annotations)
    if annotations.shape!=volume.shape or annotations.dtype.kind not in 'ui' or annotations.min()<0 or annotations.max()>2:
        raise ValueError('标注必须匹配 ZYX 形状：0 未标注、1 前景、2 背景')
    for value in (n_trees,max_depth,max_samples_per_class):
        if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or value<1:raise ValueError('树数、深度和采样上限必须为正整数')
    rng=np.random.default_rng(seed);coords,targets,counts=_sample_annotations(volume,annotations,max_samples_per_class,rng,cancelled)
    starts,inverse=np.unique(coords//tile*tile,axis=0,return_inverse=True);order=np.argsort(inverse,kind='stable')
    boundaries=np.r_[0,np.flatnonzero(np.diff(inverse[order]))+1,len(order)];matrix=np.empty((len(coords),6),np.float32)
    for i,start in enumerate(starts):
        _check_cancel(cancelled);rows=order[boundaries[i]:boundaries[i+1]];stop=np.minimum(np.asarray(volume.shape),start+tile)
        features=feature_tile(volume,start,stop,spacing,scales);local=coords[rows]-start
        matrix[rows]=features[tuple(local.T)]
    _check_cancel(cancelled)
    from sklearn.ensemble import RandomForestClassifier
    import sklearn
    forest=RandomForestClassifier(n_estimators=n_trees,max_depth=max_depth,n_jobs=1,random_state=seed,class_weight='balanced_subsample')
    forest.fit(matrix,targets);_check_cancel(cancelled)
    used={'foreground':int(np.count_nonzero(targets)),'background':int(np.count_nonzero(targets==0))}
    model=forest_to_model(forest,scales,unit,channel_name,used)
    model['metadata'].update(annotated_samples={'foreground':counts[1],'background':counts[2]},seed=int(seed),max_depth=int(max_depth))
    model['metadata'].update(sklearn_version=sklearn.__version__,training_shape=list(volume.shape),
        training_spacing=spacing.tolist(),training_dtype=str(volume.dtype),max_samples_per_class=int(max_samples_per_class))
    return model


def _validate_model(model):
    meta=model['metadata']
    if meta.get('format')!=FORMAT or len(meta.get('feature_names',[]))!=6:raise ValueError('不支持的分类器格式')
    _geometry(np.zeros((1,1,1),np.uint8),(1,1,1),meta['scales'])
    n=len(model['left']);offsets=model['offsets']
    if offsets.ndim!=1 or offsets.dtype.kind not in 'iu' or len(offsets)<2 or offsets[0]!=0 or offsets[-1]!=n or np.any(np.diff(offsets)<=0):
        raise ValueError('森林树范围无效')
    if any(model[k].shape!=(n,) for k in ('left','right','feature','threshold','foreground')) or model['importance'].shape!=(6,):raise ValueError('森林数组未对齐')
    if any(model[k].dtype.kind not in 'iu' for k in ('left','right','feature')):raise ValueError('森林索引必须为整数')
    if any(not np.isfinite(model[k]).all() for k in ('threshold','foreground','importance')) or np.any(model['foreground']<0) or np.any(model['foreground']>1):
        raise ValueError('森林数值无效')
    for begin,end in zip(offsets[:-1],offsets[1:]):
        indices=np.arange(begin,end);left=model['left'][begin:end];right=model['right'][begin:end];branch=left!=-1
        if np.any((left==-1)!=(right==-1)) or np.any(left[branch]<=indices[branch]) or np.any(right[branch]<=indices[branch]) or np.any(left[branch]>=end) or np.any(right[branch]>=end):
            raise ValueError('森林包含无效分支或循环')
        feature=model['feature'][begin:end][branch]
        if np.any(feature<0) or np.any(feature>=6):raise ValueError('森林特征索引无效')


def predict_features(model,features):
    features=np.asarray(features,dtype=np.float32)
    if features.ndim!=2 or features.shape[1]!=6 or not np.isfinite(features).all():raise ValueError('特征矩阵必须为有限的 N × 6')
    scores=np.zeros(len(features),np.float64)
    for root in model['offsets'][:-1]:
        nodes=np.full(len(features),root,np.int64)
        while True:
            rows=np.flatnonzero(model['left'][nodes]!=-1)
            if not len(rows):break
            branch=nodes[rows];go_left=features[rows,model['feature'][branch]]<=model['threshold'][branch]
            nodes[rows]=np.where(go_left,model['left'][branch],model['right'][branch])
        scores+=model['foreground'][nodes]
    return scores/(len(model['offsets'])-1)


def predict_classifier(model,volume,spacing=(1,1,1),*,unit='px',tile_shape=(64,64,64),cancelled=None):
    _check_cancel(cancelled);_validate_model(model)
    if str(unit).replace('μ','µ')!=model['metadata']['unit']:raise ValueError('分类器物理单位与当前数据不一致')
    volume,spacing,scales=_geometry(volume,spacing,model['metadata']['scales']);tile=_tile_shape(tile_shape)
    scores=np.empty(volume.shape,np.float32)
    for start in product(*(range(0,n,int(step)) for n,step in zip(volume.shape,tile))):
        _check_cancel(cancelled);start=np.asarray(start);stop=np.minimum(volume.shape,start+tile)
        selection=tuple(slice(a,b) for a,b in zip(start,stop));features=feature_tile(volume,start,stop,spacing,scales)
        values=predict_features(model,features.reshape(-1,6)).reshape(tuple(stop-start)).astype(np.float32)
        values[~np.isfinite(volume[selection])]=0;scores[selection]=values
    _check_cancel(cancelled);return scores


def model_arrays(model):
    _validate_model(model)
    return dict(metadata=np.asarray(json.dumps(model['metadata'],ensure_ascii=False,allow_nan=False)),**{key:model[key] for key in ARRAY_KEYS})


def model_from_arrays(arrays):
    try:
        model=dict(metadata=json.loads(str(np.asarray(arrays['metadata']).item())),**{key:np.array(arrays[key],copy=True) for key in ARRAY_KEYS})
        _validate_model(model);return model
    except (KeyError,TypeError,IndexError,json.JSONDecodeError) as e:raise ValueError('分类器文件不完整或格式错误') from e


def save_classifier(path,model):
    with Path(path).open('wb') as stream:np.savez_compressed(stream,**model_arrays(model))


def load_classifier(path):
    with np.load(path,allow_pickle=False) as data:return model_from_arrays(data)
