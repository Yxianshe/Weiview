# Time scene records

`weiview.time_scene_records.remap_time_records(state, mapping, target_metadata,
old_objects, new_objects)` returns a fresh state dictionary with the same seven
record collection names as `channel_scene_records`, plus `removed_counts` for
all seven. Unrelated state fields stay borrowed. Missing collections stay missing.

The mapping contains surviving old **zero-based T → new zero-based T** entries.
It must be nonempty, strictly order preserving and within target T. Target
metadata uses `object_import.dataset_metadata`'s TCZYX shape. Appending time uses
identity entries for all old T. The separate object owner supplies mapped objects;
this module reads only their identity/kind/frame/channel/name metadata.

| Collection | Current binding policy |
| --- | --- |
| Measurements | Drop deleted `frame`, map surviving `frame`. Borrow physical endpoints, distance, IDs and channels unchanged. |
| Keyframes | Explicit `source_frame` selects nearest surviving old T, lower T on a tie, then maps. Legacy missing field stays absent. Keep pose/channels; prune only references to objects actually removed. |
| Relations / spot coloc | Resolve stable source UID (legacy exact integer ID fallback), requiring old kind/frame/channel agreement. Map matched current source metadata; drop a record if an actual source was removed. Already orphaned/stale contexts remain history. |
| Vantage | Same stable source rules. Map eligible catalog positions and selected/spatial roles, plus optional current frame selector when at least one source resolves against the old scene. Entirely orphaned history retains its selector. Retain all numeric result tables. |
| Contact | Every T in the closed `context.frame_range` is required, including unobserved T. Drop the entire analysis if any is deleted. Otherwise require a contiguous shift, map source contexts, range, parameters, `n_frames` and known frame columns. |
| Voxel coloc | Independent `frames[].frame` entries filter/map; retain their seeds and metrics. Map current `parameters.frame`, update context `n_frames`; drop removed current-frame or active object-mask dependencies. |
| Mask channel | Map current `object_frame`, filled `frames` and optional `parameters.frame`/`source_object`. Removed geometry source T drops the record, including all-frame fills based on that source geometry. |

Contact's known table frame columns are `measurements.frame`,
`events.start_frame/end_frame`, and `tracks.first_frame/last_frame`. IDs and all
scientific scalar values, including durations and absolute start/end times, stay
unchanged. `end_frame=None` becomes the explicit mapped analysis end: appending
frames does not imply those frames were analyzed. Graph arrays stay borrowed
historical calculation data; the separate object mapper owns live track graphs.

## Historical numeric results

The repeated-remap contract requires `time_remap_history` to contain exactly one
acquisition snapshot, with the first original `context`, original `parameters`
and a composed original-T → current-T `mapping`. Originals are borrowed
references, treated as immutable. For a later edit, compose the snapshot's
mapping with the current edit and omit original T whose intermediate T was
deleted. For example `{0:0, 2:1, 3:2}` followed by `{1:0, 2:1}` becomes
`{2:0, 3:1}`. Keep the first snapshot's original tables rather than capturing
intermediate remapped rows. Construct fresh mapping metadata so earlier undo
states remain unchanged. This bounds retained calculation snapshots per record
independently of edit count; it is mapping provenance, not scientific
recomputation. Older multi-entry histories collapse by composing their successive
mappings while retaining only the first acquisition snapshot.

Contact entries additionally borrow the original `measurements`, `events` and
`tracks`, so mapped frame columns cannot erase their original association with
unchanged physical times. Coloc entries borrow original `frames` (including
original frame-specific random seeds). Mask entries preserve original
`object_frame` and filled `frames`. Vantage rows retain original `_v_frame`,
`_v_source`, grouping and numerical time statistics; current context/catalog
positions can therefore differ from their original calculation indices.

Mask `source` acquisition provenance, context/calculation tables,
`frame_summaries`, geometry, shape/dtype/byte-count history and scientific arrays
remain borrowed. There is no recursive search-and-replace of fields named frame.
This mapper performs no IO, dataset-volume access, geometry traversal, scientific
array copy or recomputation. Small editable pose/context/control metadata is
detached using the existing channel mapper helpers.

Unsupported active relation modes, spot source counts, contact tracking modes,
Vantage modes, coloc frame/mask scopes and mask schema/modes raise `ValueError`.
Only an actual removed dependency contributes to removal counts. Exceptions
leave inputs unchanged; the host owns applying the complete returned state.

## Validation ownership

`tests/test_time_scene_records.py` uses real workflow builders, high uint64 IDs,
real record/source resolvers, interval deletion, orphan history and reference
identity checks. The serial parent observed missing-module RED before releasing
implementation. The source-only mapper worker does not run Python, imports,
AST parsing, pytest, Qt or VTK; runtime validation belongs to the parent.

Parent validation recorded in `results/time-menu-20261103/focused-green.xml`:
72 tests passed, zero failures/errors/skips (suite time 6.939 s). The XML contains
28 passing `tests.test_time_scene_records` cases, including both repeated-remap
contact/relation cases. The worker read this existing XML without executing tests.
Broader regression and 150% display QA remain pending; this focused result does
not establish their completion. Production code and tests remain frozen.


父任务最终验证补记：70相关文件2807通过、0失败／错误／跳过，1条既有record_property兼容警告，190.41秒。两主题两缩放实际Qt8工程／4标签／40PNG独立读回通过，原生GL关闭；不证明最新拖动显示异常已修复。最终范围见MAJOR_FEATURE_FINISH.md。time-axis/time-menu精确temp一次清理blocked by policy，无详细原因，未重试，已交既有手动清理清单。
