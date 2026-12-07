# 斑点强度重心重定位

本模块是独立定义的原始强度重心方法，不声称等价于任何专有 Recenter 算法，也不以合成测试推断生物学准确率。模块不依赖 Qt、VTK 或 SciPy，不打开窗口。

## 调用与坐标

```python
from weiview.spot_recenter import recenter_spots

preview = recenter_spots(
    result, volume, spacing, ids,
    search_scale=1.5,
    background='shell_median',
    shell_fraction=.75,
    cancel=None,
    progress=None,
)
report = preview['recenter_report']
```

`volume` 为非空 ZYX 实数数组；`spacing` 为 XYZ 有限正间距。`result` 的 `points` 是 N×3 XYZ 物理坐标，`radii` 为 N 个物理半径，`rows` 与数组行一一对应。行 ID 必须唯一且为正整数。选中的中心必须在原图体素中心范围内，半径必须为有限正数。

`ids` 接受 Python/NumPy 正整数，保序去重；拒绝浮点 ID、布尔 ID、非正 ID 或不存在的 ID。大于 2⁶³ 的 ID 仍按 Python 整数处理，不经过浮点或 uint32。输出统计行保持原输入行序；报告行按去重后的选中顺序排列。

## 数学定义

对每个选中对象，固定初始物理中心 **c** 和原半径 **r**，定义搜索半径 `R = search_scale × r`。仅使用满足 `‖p−c‖ ≤ R` 的有限原始体素值；原图边界外不补零、不推断数据。搜索球始终固定，不随计算所得中心迭代移动。

`background='zero'` 时背景为 0；`shell_median` 时，背景是同一搜索球外壳 `shell_fraction × R ≤ ‖p−c‖ ≤ R` 内有限原始体素的中位数。`search_scale` 为有限正数，`shell_fraction` 在 `[0,1)` 内。外壳内边界包含在内；非有限体素不参与背景或权重。

每个权重 `w = max(raw − background, 0)`，新中心为 `Σ(w × p) / Σw`。计算中使用相对初始中心的坐标矩，避免大绝对坐标的加权求和损失。仅在各轴位移均不超过 `8 × float64_eps × max(|c|最大分量, R)` 时，判为机器精度范围内未移动，返回原中心。容差随物理单位一起缩放，不用固定的绝对长度阈值。

没有有限体素、有限外壳或正质量时，保留原对象并报告原因。缺失外壳不会自动改用零背景。

## 保留与球统计

输出是新字典。点数组、半径数组和统计行只复制一次；源结果、原图均不写入，兼容只读 NumPy 数组。额外结果元数据按原值保留，沿用原编辑接口的浅层保留方式；嵌套统计行独立复制。

ID、半径、行序、标签、未选中行、跳过行和未移动行的全部原字段保持。只有实际移动的行采用原半径，在新中心处重新统计原始有限体素球：`x/y/z`、`radius/diameter`、`voxel_count`、采样 `volume`、解析 `fitted_sphere_volume`、`mean_intensity`、`peak_intensity`、`sum_intensity`，并设置 `quality=None`、`manual=True`、`measurement='manual_sphere'`。其他行保留原 quality，不虚构新的检测质量。

`spot_edit.py` 提取了 `_sphere_crop` / `_measure_sphere` 私有助手，手动编辑仍保留原有参数验证、追加 ID 分配和球统计语义。重定位不会逐个调用 `edit_spot` 并复制整个结果。

## 报告与取消

`recenter_report` 是可用 `json.dumps(..., allow_nan=False)` 序列化的字典：

| 字段 | 含义 |
| --- | --- |
| `parameters` | `search_scale`、`background`、`shell_fraction` |
| `selected_ids` | 保序去重的 Python 整数列表 |
| `counts` | `selected`、`moved`、`unchanged`、`skipped` 精确计数 |
| `rows` | 每个选中 ID 的独立报告 |

每条报告含 `id/status/reason/old_point/new_point/shift/background/valid_voxels/mass`。点和标量位移为 XYZ 物理单位；`valid_voxels` 是搜索球内有限原始体素数；`mass` 是截断后的权重和，不是手动测量球的原始强度和。跳过时新旧点相同、位移为 0。

| `status` | `reason` | 含义 |
| --- | --- | --- |
| `moved` | `centroid` | 已移动并重新做原半径球统计 |
| `unchanged` | `already_centered` | 正质量重心在原中心的机器精度范围内 |
| `skipped` | `no_finite_voxels` | 搜索球没有有限原始体素 |
| `skipped` | `no_shell` | 外壳没有有限原始体素 |
| `skipped` | `no_positive_mass` | 没有正权重 |
| `skipped` | `unrepresentable_intensity` | 超出本实现可保证的浮点精度/动态范围 |

背景尚未计算或无法忠实表示时为 `None`；零质量/空采样的 `mass` 为 `0.0`，因数值表示限制而跳过时为 `None`。正整数背景保留为 Python 整数，因此 JSON 中不会把大整数偏置转换成不准确的浮点。

`progress(done, total, message)` 从 `(0, 选中数, 中文说明)` 开始，每个对象结束后更新一次，包括跳过和未移动对象。`cancel()` 返回真时抛出 `InterruptedError`。在对象之间、ROI 操作附近、手动统计附近及最终进度回调之后都检查取消；不会返回部分结果，也不会修改源数据。一次 NumPy 操作或一次结果行复制内部不抢占，取消延迟受当前操作影响。

## 数值与资源边界

整数背景在整数域去偏置后才转 float64；例如 `uint64` 背景 `2**63+19` 上的增量 1 和 3，可以保留质量 4 和亚体素重心。正负 int64 也采用无符号差值避免减法溢出。

本实现采用明确的精度边界：整数搜索样本的最大最小差不得超过 `2**52`；零背景下绝对强度不得超过 `2**53`；大偏置中位数若含无法忠实表达为 float64 的半整数，也跳过报告。该边界是保守的实现保证，并不意味着所有超界输入在其他算法中都不可计算。浮点残差或质量和溢出同样明确跳过，不输出伪造重心或非有限报告数值。原始浮点输入已经丢失的信息无法恢复。原半径手动球统计沿用既有 float64 统计语义。

先建立一次 ID→行索引，再处理选中对象；行数据复制一次，外壳中位数使用线性选择。时间为 `O(N + Σ搜索ROI + Σ移动后测量ROI)`，假定每行字段规模有界。额外内存为复制结果、ID 索引、报告以及当前对象 ROI；不建立 K 个全结果副本，不转浮点复制整幅原图。当前实现采用逐对象裁剪；特别巨大的单个球仍需对应大小的局部掩膜，不承诺固定内存上限。

## 验证与证据

维护测试 `tests/test_spot_recenter.py` 包括：非等距字面真值、固定初始球、常量背景/幅值不变性、原图边缘与 NaN/Inf、空外壳/零质量、源数组只读、多 ID/行序/标签/大整数 ID、取消及内存/复制次数边界。原 `tests/test_spot_edit.py` 验证手动编辑语义；另运行 CPU 数值分析和斑点检测回归，不启动 GUI。

最终验证在 `-W error` 下为 **141 passed / 0 failed / 0 skipped**：重定位 50、手动编辑 9、斑点选项 42、分析 40，进程退出码 0。初始缺失 API 和随后两次数值修正均保留 RED 原始证据。最终 100000 行 / 1000 选中基准三次耗时为 0.649486、0.697604、0.674180 秒，中位 0.674180 秒；每次恰好复制 100000 行，有限搜索体素累计 19000，移动后的球统计累计纳入 7000 个体素，额外分配峰值 85785340 字节。单次耗时受机器当前负载影响；复杂度判断同时依据一次 ID 索引、一次行复制及局部 ROI 处理的实现和计数证据。

正式证据位于 `results/selection-20261029/recenter-*`：保留 RED/GREEN 原始日志、独立退出码、最终 JUnit、字面数值真值、批量基准和静态图。批量基准固定小图、使用多个可重叠独立 ID，隔离结果复制成本；记录 100000 行中选择 1000 个对象的三次耗时、内存峰值、实际行复制次数及有限体素计数。该基准不代表实际大图磁盘读取或 GUI 帧率。

一次性证据脚本、运行时目录、pytest 每次独立 basetemp 和 Matplotlib 配置均保留在 `temp/selection-20261029/recenter`。按本任务约定不删除，交由父任务统一处理；没有访问受保护 TIFF 或复用其他任务临时目录。
