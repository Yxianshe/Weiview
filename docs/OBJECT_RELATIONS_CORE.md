# 对象最近关系数值核心

2026-11-01：[椭球最近关系与实际端点](ELLIPSOID_RELATIONS.md)已接通普通最近关系、点到实体索引、来源绑定、预览、筛选复制和工程记录。旧无半轴球体路径保留；Spots到Filament扫掠实体仍是单列的后续消费者，不能把此更新推广为所有关系模式完成。

实现：`weiview/object_relations.py`。只依赖标准库、NumPy 和 SciPy，不导入 Qt、VTK 或界面层。对应 `docs/superpowers/plans/2026-10-29-object-relations.md` 固定契约 1。

```python
from weiview.object_relations import nearest_relations, ObjectRelationsCancelled

result = nearest_relations(
    source, target, spacing=(1, 1, 1),
    mode="boundary", max_distance=2.0, same=False,
    cancel=lambda: worker_cancelled(),
)
```

`mode` 只有 `center` 和 `boundary`，默认 `center`。`max_distance` 是有限非负物理距离，仅给最终配对标记 `distance <= max_distance`，不裁掉阈外最近对象，不限制搜索。`same=True` 仅排除相同对象 ID；不要求两个映射是同一个 Python 对象，也不将两个来源的相同 ID 自动排除。

## 输入

沿用 `analysis.measure_labels`、`analysis.detect_spots` 和 `object_ops.select_result` 的 result 映射，不接受 Filament/edges。

| 字段 | 契约 |
| --- | --- |
| `rows` | list/tuple；每行为含 `id,x,y,z` 的映射；顺序决定输出 A 行序 |
| `id` | 唯一正整数，支持到 uint64 最大值；不会转成浮点数或压缩重编号 |
| `x,y,z` | 有限实数，已有的物理坐标；不再乘 spacing |
| Spots | `points` 为 N×3 XYZ，`radii` 为 N；与 rows 原顺序对齐；坐标有限，半径有限且非负 |
| 标签 | `labels` 为三维 ZYX 非负整数数组；非零 ID 集合必须与 rows 完全一致；不接受 bool |
| `spacing` | 三个有限正实数，顺序 XYZ；两个标签来源必须具有相同 ZYX 网格形状 |

Spots 的 points 必须与 rows 中 XYZ 数值一致；float32 points 应使用其实际数值填写 rows，`detect_spots` 已符合此规则。标签的行质心以现有 rows 为准，不在此模块重新测量；调用方应以相同 spacing 调用 `measure_labels`。此模块检查标签 ID/网格与数组契约，不重复计算和核验标签质心。标签对象不要求连通，稀疏大 ID 不导致按最大 ID 分配数组。

labels 与 points/radii 互斥。无效参数、缺失字段、重复 ID、负半径、非有限数、数组形状或成员 ID 不一致均抛 `ValueError`。合法空 Spots 形状为 `(0,3)` / `(0,)`；空标签仍为三维数组且 rows 为空。负 stride、转置和切片输入可直接使用。计算不写源数组或行映射，输出为独立的 Python 标量和新行映射。

## 几何与见证端点

`center` 使用已存储的物理 XYZ 质心寻找最近对象；端点就是所选 A/B 质心。

`boundary` 使用闭实体之间的无符号最短距离：

- 无 `radii_xyz` 的 Spots 是以 points 为中心、radii 为半径的实心球；半径0是点。显式半轴使用共享Z轴椭球定义（XY相等并匹配radii，Z独立），真实欧氏间距及端点由 `spot_geometry` 计算，包围球只用于保守剪枝。
- 标签体素 `(z,y,x)` 的中心为 `(x*sx,y*sy,z*sz)`，每轴区间为 `[(index-.5)*spacing,(index+.5)*spacing]`；标签是所有同 ID 闭盒的并集。
- 球–球距离为 `max(0,|ca-cb|-ra-rb)`；球–盒通过球心向盒投影计算；盒–盒通过三个轴的区间间隔计算；并集取全部原语配对的最小值。
- 实体重叠、包含、相切、体素面/边/角接触均为 0。零距离端点为两个实体中的同一点；正距离端点在相应实体上。见证线长与解析 distance 在浮点精度内一致；保留解析实体距离用于返回和阈值判断，避免球面端点舍入让恰好等于阈值的配对被误排除。

采用 float64 几何运算和通常的浮点精度，不是符号运算。三坐标长度使用标准库单次 `math.hypot(x,y,z)`，避免顺序二元 hypot 归约造成轴排列等长向量被计算为不同长度。精确距离并列时取最小 B ID，不把仅仅接近的正距离视为并列。球/体素边界处的比较会受浮点表示影响。体素盒模型不是平滑网格、距离变换的中心距离或分辨率无关的真实生物表面；Spots 球体也只是当前拟合/显示模型。

## 返回字段

返回 `{"rows": [...], "summary": {...}}`，A 每行都有结果，包括无配对的情况。

| rows 字段 | 含义 |
| --- | --- |
| `id` | 原 A ID，保持 A 输入行序 |
| `target_id` | 最近的可配对 B ID；空 B 或同源仅自身时为 `None` |
| `distance` | 所选模式下最近距离；无配对为 `None` |
| `center_distance` | **所选配对**的质心距离；boundary 下不是另找中心最近；无配对为 `None` |
| `within_distance` | 有配对且 distance ≤ max_distance 的 Python bool；无配对为 False |
| `a_x,a_y,a_z` | 几何见证 A 端点；无配对时保留 A 质心 |
| `b_x,b_y,b_z` | 几何见证 B 端点；无配对时均为 `None` |

summary 固定含 `mode,max_distance,source_count,target_count,matched_count,within_count`。空 A 返回空 rows 和零 matched/within 数；target_count 仍报告输入 B 行数。默认阈值 0 只标记重叠/接触配对；阈外最近对象仍有完整距离与端点。

## 空间界定与资源边界

center 对 B 质心建立 cKDTree，先得到最近候选的实际距离上界，再查询包含端点的邻域并精确比较距离/ID。

boundary 对 B 球心或边界体素中心建立 cKDTree。标签先逐层找出六邻域边界体素并按原对象行分组；对 label–label 逐层处理共享体素重叠，对 sphere–label 检查球心所在实体，补足完全埋藏、边界互不相交的零距离情况。零距离预检后仍搜索邻域，确保较小 ID 的接触对象可以胜过较大 ID 的重叠对象。

一个原语被半径 `r` 的包围球包含。若已有实体间距离上界 `u`，任何更好或并列的候选必须满足 `|ca-cb| <= u+ra+rb`。实现用 B 最大包围半径给出保守查询半径，随后对候选计算真实球/盒距离；查询界限仅作浮点舍入向外扩展，不用容差合并距离并列。球大小差异和各向异性都参与界定。先取的中心/原语最近候选仅提供上界。

没有 N×M 全对象距离矩阵，没有逐对象对扫描全标签体积。工作存储与对象数、边界体素数及单层标签大小成线性关系，候选距离运算每块最多 4096 对。**单次 KDTree 邻域列表仍可达到整个 B 原语数**；大量中心重合、一个极大球、巨大/交错/碎片化标签或松上界都可能使候选退化。最坏运行时间可达到原语全配对量级；不声称通用 O(N log M) 或严格恒定候选内存。

取消通过无参 predicate 实现，在入口、行验证块、每个标签 Z 层、树构建前后、种子查询块、对象/原语/候选块及输出阶段检查。为真抛 `ObjectRelationsCancelled(RuntimeError)`，不返回部分结果、不写输入。单次 NumPy/SciPy 调用及单层 unique/排序不在调用中途抢占，超大层/邻域可能延长取消响应。

## 验证与性能证据（2026-10-29）

维护测试为 `tests/test_object_relations.py`。先记录缺模块预期失败（真实退出 1），再实现。独立 oracle 枚举**所有占用体素盒**，包括内部体素；使用标量区间间隔、球心投影和 `math.dist/hypot`，不调用生产几何/索引/边界提取代码。随机对照涵盖 8 组混合几何（每组 24 种来源/模式/同源组合），另有 10 组分离稀疏标签/悬殊球半径（每组 5 种组合）。已知几何检查空集、包含/重叠/相切、角接触、断开并集、见证端点属于实体且线长等于 distance、最小 B ID、阈值只标记、uint64 ID、各向异性、非连续数组、源保留和取消。真实 `measure_labels/detect_spots/select_result` 结果也直接参与测试。

指定回归命令覆盖最近关系、已有 object_ops 和 analysis；`nearest-final.txt` 和 `nearest-tests.xml` 记录 **211 passed（最近关系 71 / object_ops 100 / analysis 40），退出码 0**。扩展过程曾有一次集成测试重复传 diameter 的调用错误，已按现有签名修正。最终复核又以三个轴排列等长回归复现并修正了二元 hypot 归约的并列错误，以一个球–球回归复现并修正了见证端点舍入破坏阈值含端点的问题；对应 `nearest-axis-tie-red*`、`nearest-threshold-red*` 均保留真实失败退出码 1。最终修正没有引入模糊的近似并列或扩大阈值。不运行根 pytest，不宣称项目全部 GUI/其他 owner 集成已验收。

基准为 `tools/benchmark_object_relations.py`，每例预热后 **3 次不启用 tracemalloc 的 perf_counter 计时**，再独立运行一次 tracemalloc；输入构造和导入均排除在跟踪之外。计时包含验证、索引构建、搜索和输出。所有见证线长均验证；20k 数据每例抽 32 个 A 对全部 B 独立穷举核对，分离标签使用已知盒间隔核对。环境：Windows 11、Python 3.13.13、NumPy 2.4.6、SciPy 1.17.1。合成数据仅验证计算机制和资源使用。

| 数据 | 三次计时中位数 / 秒 | 独立 tracemalloc 峰值 / MiB |
| --- | ---: | ---: |
| 点集 20k×20k，center | 0.668776 | 27.194 |
| 点集 20k×20k，boundary | 1.310385 | 28.089 |
| 球集 20k×20k，boundary | 1.374085 | 28.089 |
| 同源点集 20k，boundary | 2.028565 | 28.089 |
| 标签 108×108，boundary | 0.145986 | 0.793 |
| 同源标签 108，boundary | 0.165980 | 0.793 |

小标签网格为 24×48×64，每个来源有 2916 个前景体素，XYZ spacing=(0.4,0.9,1.7)。**tracemalloc 是受跟踪分配量，不是 RSS，不保证覆盖所有 SciPy 原生分配。** 每次计时原值、数据尺寸/stride、版本和结果计数保存在 `results/object-relations-20261029/nearest-benchmark.json`，程序真实退出码在相邻 `nearest-*-exit.txt` 中。

复现时为本次进程预先创建新的现存 TMP/TEMP/pytest basetemp；不要复用已排队清理的旧目录。以下示例在项目根 PowerShell 执行：

```powershell
$nearestRun = Join-Path (Get-Location) ('temp/object-relations-20261029/nearest/verify-' + (Get-Date -Format yyyyMMdd-HHmmssfff))
New-Item -ItemType Directory -Path "$nearestRun/env", "$nearestRun/pytest" | Out-Null
$env:TMP = "$nearestRun/env"
$env:TEMP = "$nearestRun/env"
$env:TMPDIR = "$nearestRun/env"
$env:PYTHONDONTWRITEBYTECODE = '1'
& ./.venv/Scripts/python.exe -B -m pytest tests/test_object_relations.py tests/test_object_ops.py tests/test_analysis.py -q -p no:cacheprovider --basetemp "$nearestRun/pytest"
$nearestTestExit = $LASTEXITCODE
& ./.venv/Scripts/python.exe -B tools/benchmark_object_relations.py --output results/object-relations-20261029/nearest-benchmark-reproduce.json
$nearestBenchmarkExit = $LASTEXITCODE
Write-Output "pytest_exit=$nearestTestExit benchmark_exit=$nearestBenchmarkExit"
```

本轮 scratch 位于 `temp/object-relations-20261029/nearest/run-20261029-core`；按主汇总的明确指令保留，不执行清理，也不改动清理队列、版本、README 或其他 owner 文件。
