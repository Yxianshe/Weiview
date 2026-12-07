"""Portable Keep/Discard decisions on caller-defined scientific object features.

Only fitting needs sklearn. Prediction uses NumPy and a numeric JSON tree;
there are no image filters, graph edits, persistence operations or UI imports.
"""

from collections.abc import Mapping, Set
from numbers import Integral

import numpy as np

__all__ = ["train_classifier", "predict_classifier", "branch_features",
           "model_summary", "ClassificationCancelled"]

FORMAT = "weiview-object-tree-v1"
MAX_DEPTH = 32
BRANCH_FEATURE_NAMES = (
    "length", "mean_radius", "edge_count", "centerline_mean_intensity",
    "centerline_sample_count", "straightness",
)


class ClassificationCancelled(RuntimeError):
    """Cancellation discards the entire operation's result."""


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise ClassificationCancelled("Object classification cancelled")


def _positive_integer(value, name, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < 1 or (maximum is not None and value > maximum)):
        bound = f" <= {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be a positive integer{bound}")
    return int(value)


def _schema(feature_names):
    if isinstance(feature_names, (str, bytes, Mapping, Set)):
        raise ValueError("feature_names must be an ordered sequence of names")
    try:
        names = list(feature_names)
    except TypeError as exc:
        raise ValueError("feature_names must be an ordered sequence of names") from exc
    if (not names or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("feature_names must contain unique nonempty strings")
    return names


def _features(features, width):
    array = np.asarray(features)
    if (array.ndim != 2 or array.shape[1] != width or array.dtype.kind not in "buif"
            or not np.isfinite(array).all()):
        raise ValueError(f"features must be a finite real N x {width} matrix")
    # sklearn's tree fit/predict both convert X to float32 before comparing.
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("features must fit the finite float32 range used by sklearn")
    return array


def train_classifier(features, labels, *, feature_names, max_depth=5,
                     min_samples_leaf=1, cancel=None):
    """Fit labeled rows (1 Keep, 2 Discard), ignoring rows labeled 0.

    Both classes are required. max_depth is an integer in [1, 32]. Scores are
    uncalibrated, class-balanced leaf votes, not accuracy estimates. Cancellation
    is checked before and after sklearn.fit; that synchronous fit is not interruptible.
    """
    _check_cancel(cancel)
    names = _schema(feature_names)
    matrix = _features(features, len(names))
    max_depth = _positive_integer(max_depth, "max_depth", MAX_DEPTH)
    min_samples_leaf = _positive_integer(min_samples_leaf, "min_samples_leaf")
    labels = np.asarray(labels)
    if (labels.shape != (len(matrix),) or labels.dtype.kind not in "iu"
            or np.any((labels < 0) | (labels > 2))):
        raise ValueError("labels must be an integer N-vector: 0 unlabeled, 1 Keep, 2 Discard")
    keep, discard = int(np.count_nonzero(labels == 1)), int(np.count_nonzero(labels == 2))
    if not keep or not discard:
        raise ValueError("at least one Keep and one Discard labeled row are required")
    from sklearn.tree import DecisionTreeClassifier

    estimator = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                       class_weight="balanced", random_state=0)
    selected = labels != 0
    _check_cancel(cancel)
    estimator.fit(matrix[selected], labels[selected])
    _check_cancel(cancel)
    tree = estimator.tree_
    values = tree.value[:, 0, :]
    keep_column = list(estimator.classes_).index(1)
    probabilities = values[:, keep_column] / values.sum(axis=1)
    model = dict(
        metadata=dict(format=FORMAT, feature_names=names, n_features=len(names),
                      estimator="DecisionTreeClassifier", classes=[1, 2], keep_label=1,
                      class_weight="balanced", random_state=0, max_depth=max_depth,
                      min_samples_leaf=min_samples_leaf, tree_depth=int(tree.max_depth),
                      input_dtype="float32", score="uncalibrated balanced Keep leaf probability",
                      training_counts=dict(total=len(matrix), labeled=keep + discard,
                                           unlabeled=len(matrix) - keep - discard,
                                           keep=keep, discard=discard)),
        left=tree.children_left.tolist(), right=tree.children_right.tolist(),
        feature=tree.feature.tolist(), threshold=tree.threshold.tolist(),
        keep_probability=probabilities.tolist(), importance=estimator.feature_importances_.tolist(),
    )
    _check_cancel(cancel)
    return model


def _validate_model(model):
    """Validate the v1 forward-indexed tree in linear time before traversal.

    Children follow parents, each nonroot has one parent, and depth is bounded.
    These invariants reject cycles/disconnected nodes without a recursive walk.
    Descriptive training metadata is not used to execute the model.
    """
    try:
        meta = model["metadata"]
        if meta["format"] != FORMAT or meta["classes"] != [1, 2] or meta["keep_label"] != 1:
            raise ValueError("unsupported object classifier format or target classes")
        names = _schema(meta["feature_names"])
        if meta["n_features"] != len(names):
            raise ValueError("model feature schema width is inconsistent")
        maximum = _positive_integer(meta["max_depth"], "model max_depth", MAX_DEPTH)
        arrays = {key: np.asarray(model[key]) for key in
                  ("left", "right", "feature", "threshold", "keep_probability", "importance")}
        left, right, feature = (arrays[key] for key in ("left", "right", "feature"))
        count = len(left)
        if not count or any(arrays[key].shape != (count,) for key in
                            ("left", "right", "feature", "threshold", "keep_probability")):
            raise ValueError("model tree arrays must be nonempty aligned vectors")
        if any(arrays[key].dtype.kind not in "iu" for key in ("left", "right", "feature")):
            raise ValueError("model tree indices must be integers")
        for key in ("threshold", "keep_probability", "importance"):
            values = arrays[key]
            if values.dtype.kind not in "uif" or not np.isfinite(values).all():
                raise ValueError("model numeric values must be finite")
        probability, importance = arrays["keep_probability"], arrays["importance"]
        if (np.any((probability < 0) | (probability > 1))
                or importance.shape != (len(names),) or np.any((importance < 0) | (importance > 1))):
            raise ValueError("invalid model probabilities or feature importance")
        internal = left != -1
        indices = np.arange(count)
        if (np.any(internal != (right != -1))
                or np.any(left[internal] <= indices[internal])
                or np.any(right[internal] <= indices[internal])
                or np.any(left[internal] >= count) or np.any(right[internal] >= count)
                or np.any((feature[internal] < 0) | (feature[internal] >= len(names)))
                or np.any(feature[~internal] != -2)):
            raise ValueError("invalid model child/feature indices or cycle")
        children = np.concatenate((left[internal], right[internal])).astype(np.intp)
        parents = np.bincount(children, minlength=count)
        if parents[0] != 0 or np.any(parents[1:] != 1):
            raise ValueError("model must be one connected tree without shared children")
        depth = np.zeros(count, dtype=np.int64)
        for node in np.flatnonzero(internal):
            depth[int(left[node])] = depth[int(right[node])] = depth[node] + 1
        if depth.max() > maximum:
            raise ValueError("model tree exceeds its bounded max_depth")
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("incomplete or malformed object classifier model") from exc
    return names, arrays


def predict_classifier(model, features, *, feature_names, cancel=None):
    """Return float64 Keep probabilities with the exact training feature schema."""
    _check_cancel(cancel)
    names, tree = _validate_model(model)
    if _schema(feature_names) != names:
        raise ValueError("feature_names must exactly match the model's ordered schema")
    matrix = _features(features, len(names))
    nodes = np.zeros(len(matrix), dtype=np.intp)
    while True:
        _check_cancel(cancel)
        rows = np.flatnonzero(tree["left"][nodes] != -1)
        if not len(rows):
            break
        branch = nodes[rows]
        go_left = matrix[rows, tree["feature"][branch]] <= tree["threshold"][branch]
        nodes[rows] = np.where(go_left, tree["left"][branch], tree["right"][branch])
    result = np.array(tree["keep_probability"][nodes], dtype=np.float64, copy=True)
    _check_cancel(cancel)
    return result


def branch_features(graph):
    """Read branch rows and stable node IDs from a calibrated graph snapshot.

    Output follows graph['branches'] order. Statistics come from those rows;
    physical endpoint coordinates come from graph['points']/graph['node_ids'].
    Missing raw intensity is represented by mean=0 and sample_count=0. Cycles
    and zero-length branches have straightness=0. The graph is never modified.
    """
    branches = graph["branches"]
    ids = np.empty(len(branches), dtype=np.int64)
    features = np.empty((len(branches), len(BRANCH_FEATURE_NAMES)), dtype=np.float64)
    points = {int(node_id): point for node_id, point in zip(graph["node_ids"], graph["points"])}
    for index, row in enumerate(branches):
        ids[index] = row["id"]
        length = float(row["length"])
        mean = row.get("centerline_mean_intensity")
        sample_count = row.get("centerline_sample_count", 0)
        if mean is None or sample_count == 0:
            mean, sample_count = 0., 0
        straightness = 0.
        if length > 0 and not row["is_cycle"]:
            try:
                start, end = points[row["start_node_id"]], points[row["end_node_id"]]
            except KeyError as exc:
                raise ValueError("branch endpoint references a missing stable node ID") from exc
            straightness = float(np.linalg.norm(end - start) / length)
        features[index] = [length, row["mean_radius"], row["edge_count"],
                           mean, sample_count, straightness]
    if not np.isfinite(features).all():
        raise ValueError("branch measurements must be finite")
    return ids, features, list(BRANCH_FEATURE_NAMES)


def model_summary(model):
    """Small human-readable description; importance is not causal evidence."""
    names, arrays = _validate_model(model)
    counts = model["metadata"]["training_counts"]
    ranked = sorted(zip(names, arrays["importance"]), key=lambda item: -item[1])
    contributions = ", ".join(f"{name}={value:.3g}" for name, value in ranked)
    return (f"Keep={counts['keep']}, Discard={counts['discard']}; "
            f"{counts['unlabeled']} unlabeled rows ignored. "
            f"Uncalibrated balanced Keep leaf probability. "
            f"Impurity-based feature importance: {contributions}")
