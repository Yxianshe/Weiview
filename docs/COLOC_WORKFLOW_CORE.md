# 共定位纯数据流程与 IO

模块：`weiview.coloc_workflow`。不依赖 Qt，不持有 host/对象列表，不修改数据集、标签、源参数或场景；数值核心 `coloc_core` 在实际计算时延迟导入。适用于 `VolumeDataset`（TCZYX，spacing 为 XYZ）。

## 固定 API

```python
validate_parameters(dataset, params) -> dict
source_context(dataset, params) -> dict
build_coloc(dataset, params, *, label_input=None, cancel=None) -> dict
save_parameters(path, params, context) -> str
load_parameters(path) -> dict
resolve_parameters(dataset, payload, *, frame=0) -> dict
export_results(path, result) -> list[str]
```

`ColocCancelled(RuntimeError)` 表示取消整个流程。检查开始、分配前、每帧、掩膜阶段后、核心返回后及最终返回前；核心中的 `ColocCancelled` 转成同一流程异常。不会返回部分帧。回调为无参 bool 函数，计算中的 NumPy 操作不保证即时中断。host 仍需丢弃来源/参数已变更的迟到结果。

### 参数

`channel_a`、`channel_b` 必须由调用者明确给出不同的有效零基索引。其余默认值：

| 字段 | 默认 | 含义/限制 |
| --- | --- | --- |
| `threshold_a`, `threshold_b` | `0.0` | 有限原强度阈值，严格 `>`；允许负数 |
| `threshold_mode` | `"manual"` | `manual` 或 `auto` |
| `frames`, `frame` | `"current"`, `0` | `current` 使用有效零基 T；`all` 将 `frame` 规范化为 `None` |
| `roi` | `None` | XYZ 三个含端点整数对，必须在图像范围内 |
| `mask_kind` | `"none"` | `none` / `channel` / `object` |
| `mask_channel`, `mask_threshold` | `0`, `0.0` | 激活 channel 掩膜时使用该 T 的原值 `> threshold`；排除非有限值 |
| `mask_object_id` | `None` | object 掩膜时必须明确指定正整数场景对象 ID |
| `randomizations` | `0` | 关闭为 0，开启必须为整数 ≥10 |
| `block_xyz` | `[3,3,3]` | 三个正整数体素块宽；传核心时反转为 ZYX |
| `seed` | `0` | 整数 `0..2**32-1` |
| `max_samples` | `None` | 显式近似采样上限，指定时必须为整数 ≥2，与核心一致 |
| `bins` | `128` | 正整数 |

返回普通 Python 标量/列表，无 NumPy 参数值、NaN 或 Infinity；返回值与输入分离。未启用的 mask 参数保留，但不参与通道选择/范围检查或上下文身份。未知控件字段不进入规范参数。

object 仅支持 `current`。`label_input` 是 GUI 在启动任务时捕获的纯字典 `{"id": int, "frame": int, "labels": ndarray}`；ID/帧必须和参数相符，labels 必须为完整 ZYX 同形非负整数数组，所有 `labels > 0` 构成该场景对象的选区。场景对象 ID 与标签内的实例 ID 是两个概念。缺少输入、错 ID、错 T、错 shape 或浮点标签都报错，不根据 host、对象名或其他帧猜测。标签数组由调用者保证在 worker 工作期间稳定。

传核心的 `mask` 只表示 ROI 与活动标签/掩膜通道的交集；掩膜通道自身的 NaN/Infinity 排除。没有额外选区时传 `None`。A/B 的非有限值由核心过滤，不能提前缩小 `mask`：`total_voxels` 保留完整 ZYX 总数，`roi_voxels` 保留选区总数，`valid_voxels` 再记录其中 A/B 同时有限的数量。传核心的是完整 ZYX 原始 A/B 视图，避免裁剪后改变计数几何或复制完整 float64 源。

自动模式下，任一分析 T 的核心 `automatic.status != "ok"` 均使整个 workflow 抛出 `ValueError`，错误带实际零基 `T` 和 `reason`（例如 `T=1 ... constant_channel`）。此前已算好的帧也不会作为部分新通道返回；核心的 `not_applicable`、空阈值和零 mask 不被包装成成功结果。手工模式与成功自动估计的指标/描述及随机检验描述正常保留。

### 来源与结果

`source_context` 返回：

```python
{
    "source": "原始源路径或空字符串",
    "shapeZYX": [Z, Y, X], "n_frames": T,
    "spacingXYZ": [sx, sy, sz], "unit": "um",
    "channel_a": {"index": 0, "name": "A"},
    "channel_b": {"index": 1, "name": "B"},
    "mask_channel": None,  # 仅活动 channel 掩膜时为 index/name 字典
}
```

无名称的通道记录 `name=None`；源中选中名称重复时，该 index/name 引用额外记录 `ambiguous=true`，保留不能通过名称复用的事实。总 C 数不进入上下文，因此仅追加派生通道不会使原 A/B 身份失效。上下文记录来源元数据，不是像素内容指纹。

`build_coloc` 返回 `{"context": ..., "parameters": ..., "frames": [...], "coloc": ...}`。`coloc` 为完整 `T×Z×Y×X` 的 `uint8` 0/1；静态计算仅目标 T 可非零，其余 T 为 0。`frames` 按实际零基 T 递增，每项有 `frame`、`seed` 及核心六项 `metrics / histogram / edges_a / edges_b / automatic / randomization`；不保留核心重复 `mask`。histogram/edges 在内存中保留 NumPy 数组供绘图。

任一帧自动阈值不适用时，流程抛出 `AutomaticThresholdError(ValueError)`，其 `.frame` 为零基实际 T、`.reason` 为核心原因码；不返回前面已经成功的部分通道。主界面据此显示从 1 开始的 T 和中文原因。单独核心接口仍返回诊断字典，二者职责不同。

逐帧 seed 为：

```python
int(np.random.SeedSequence([parameters["seed"], T])
    .generate_state(1, dtype=np.uint32)[0])
```

该值记录为 `frames[i]["seed"]` 并传核心；随机化描述中的 seed 由核心保留。静态/全 T 相同 T 的 seed 一致，可单帧重放；禁用随机化时也记录 seed。

## 参数文件 v1

`save_parameters` 验证后写 UTF-8 JSON，不额外创建父目录。`load_parameters` 返回以下已验证、分离的 payload；IO 错误直接传播。

```json
{"version": 1, "kind": "coloc_workflow", "parameters": {}, "context": {}}
```

示例中的空字典仅表示结构占位；真实文件须含完整规范参数和来源上下文。保存前验证失败不会覆盖旧文件。

`resolve_parameters` 返回可直接传给 build 的规范参数：

- A/B 和活动 mask 通道按保存名称唯一匹配，允许通道重排。名称缺失、源中名称曾重复、目标中重名或目标中不存在必须明确选择；不回退猜测索引。build 对重复名不额外限制，便携复用时才检查唯一性。
- 单位直接调用现有 `presets._unit_key`：`um/μm/µm` 和 `pixel/pixels/px` 的既有拼写别名相容，不做单位换算。其他单位不匹配时报错。
- 始终清空 `roi`，`current` 始终使用调用者 `frame`；不沿用保存的 ROI/当前 T。`all` 仍为全部帧，frame 为 None。可在 resolve 返回后由 GUI 明确应用新 ROI。
- 活动 object 掩膜仅在非空 source 相同且 ZYX、T、spacing 相同的来源中保留对象 ID；跨源/无法确认来源时报 `ValueError`，要求 `reselect`。额外 C 不影响身份。相同 source/元数据不能识别原文件被替换或场景对象被删除/换号；GUI 捕获当前对象，build 再检查其 ID/T/shape。
- 目标 frame 与对象实际 frame 不同会在 build 捕获验证时拒绝；不能将旧标签复制到新 T。要跨源复用其他参数，调用者应显式重新选择对象并重新形成参数/context，不能直接猜用旧 ID。

## 结果导出

`export_results(path, result)` 使用 `Path(path).with_suffix(...)` 生成同名 `.json` 和 `.csv`，返回 `[json_path, csv_path]` 字符串列表。路径可为 stem、JSON 或 CSV；父目录由调用者准备。会覆盖同名文件，文件系统错误传播，两个文件不承诺事务性写入。

JSON 仅含 `context`、`parameters`、逐帧 `frame/seed/metrics/automatic/randomization`。不保存全量 coloc/mask、histogram 或 edges。也接受工程中重开的精简统计记录：若未保存逐帧 `seed`，按固定 `SeedSequence([parameters.seed, frame])` 公式重建，无需像素数据或密度图。NumPy 标量/数组递归转为 JSON 元数据，非有限统计值写 `null`，`allow_nan=False`。CSV 使用 UTF-8 BOM，首列 `frame,seed`，其后合并逐帧 metrics 键；undefined 为留空。CSV 每个实际计算 T 一行，复杂 metadata 留在 JSON。

## 验证范围

维护测试仅 `tests/test_coloc_workflow.py`，含替代核心的流程契约与真实核心的手工 ROI、逐帧随机 seed 重放及核心内部取消。额外 oracle 明确验证无掩膜/通道/对象 × ROI 开关下的总数/ROI 数/有限数/严格阈上体素，以及先成功后失败的自动阈值整任务拒绝。正式日志位于 `results/coloc-20261029/workflow-*`。不运行其他 owner 的测试文件，不修改数值核心/UI/host/清单/版本。

测试命令：`.venv/Scripts/python.exe -B -m pytest tests/test_coloc_workflow.py -p no:cacheprovider --basetemp temp/coloc-20261029/workflow/test`。预先创建其父目录；测试 child 的 TMP/TEMP/TMPDIR 指向 workflow scratch，不改父进程/全局环境。本任务 scratch 按并行汇总约定暂留，不重试旧拒绝清理。
