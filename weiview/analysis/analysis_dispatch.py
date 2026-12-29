"""Single Qt-free owner of the legacy MainWindow numerical dispatch."""
from weiview.analysis import analysis

__all__ = ['analyze', 'apply_classifications', 'spot_arguments', 'quality_bounds']


def apply_classifications(result, params, *, spacing=None, cancel=None):
    """Annotate only when configured, after the caller restores global XYZ.

    Keeping this separate from analyze() lets ROI callers restore coordinates
    before evaluating rules. An absent key preserves the exact legacy result.
    """
    from weiview.surfaces.voxel_morphology import morphology_requested, enrich_morphology
    if morphology_requested(params):
        if spacing is None:raise ValueError('体素形态统计需要明确的XYZ标定。')
        result=enrich_morphology(result,spacing,cancel=cancel)
    if 'classifications' not in params:
        return result
    from weiview.classification.classifications import classify_result
    return classify_result(result, params['classifications'], cancel=cancel)


def spot_arguments(params):
    options=dict(diameter_z=params.get('spot_diameter_z',0) or None,
                background_sigma=params.get('spot_background_sigma',0),
                fit_method=params.get('spot_fit_method','nominal'),
                region_threshold=params.get('spot_region_threshold'))
    model=params.get('spot_ellipsoid',False)
    if model is not False:options['ellipsoid']=model
    return options


def quality_bounds(params):
    low,high=params.get('spot_quality_min',-1e12),params.get('spot_quality_max',1e12)
    return (None if low==-1e12 else low),(None if high==1e12 else high)


def analyze(kind, volume, params, spacing):
    """Preserve the old _analysis_call arguments, fitting and quality rules."""
    if kind=='surface':
        return analysis.segment_surface(volume,params['threshold'],params['sigma'],params['min_voxels'],spacing,
            background_sigma=params.get('background_sigma',0),split_distance=params.get('split_distance',0))
    if kind=='spots':
        from weiview.scene.object_ops import filter_result
        result=analysis.detect_spots(volume,params['diameter'],params['threshold'],spacing,**spot_arguments(params))
        low,high=quality_bounds(params)
        if low is None and high is None:return result
        return filter_result(result,[dict(field='quality',min=low,max=high)])
    if kind=='cells':
        return analysis.segment_cells(volume,params['threshold'],params['seed_distance'],params['min_voxels'],spacing)
    if kind=='filaments':
        return analysis.trace_filaments(volume, params['threshold'], params['min_voxels'], spacing,
                                        allow_loops=params.get('allow_loops', True))
    raise ValueError(kind)
