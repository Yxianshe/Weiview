# 标签对象的重叠与共享面

`weiview/label_contacts.py` 实现计划 `docs/superpowers/plans/2026-10-29-object-relations.md` 的固定契约 2。只依赖 NumPy 与 Python 标准库，不导入 Qt、VTK、SciPy 或界面模块。

```python
from weiview.label_contacts import label_contacts, LabelContactsCancelled

rows = label_contacts(labels_a, labels_b, spacing=(1, 1, 1),
                      same=False, cancel=None)
```

## 输入与输出

- 两个输入须为同形、三维 `ZYX` 非负整数数组；零为背景。支持空维度、带符号/无符号整数、非连续数组、转置、负 stride 和只读数组。浮点、复数、布尔和 object 标签均拒绝。
- 沿用项目约定，`spacing=(sx, sy, sz)` 为物理 **XYZ** 顺序。三个值须有限且严格为正，体素体积及各面面积也须能表示为正的有限 float。
- 返回按 Python 整数 `(id_a, id_b)` 升序排列的 `list[dict]`。只返回至少有重叠或共享面的对象对；无关系时返回空列表。每行严格只有以下五个字段，ID/计数为 Python `int`，物理量为 Python `float`。

| 字段 | 含义 |
| --- | --- |
| `id_a` | 来源 A 的正标签 ID |
| `id_b` | 来源 B 的正标签 ID |
| `overlap_voxels` | 同一体素同时为 A 的该对象和 B 的该对象的数量 |
| `overlap_volume` | `overlap_voxels * sx * sy * sz` |
| `shared_face_area` | 满足双边界条件的体素共享面物理面积之和 |

`same=False` 保留来源方向，`(a, b)` 与 `(b, a)` 是不同关系；两个来源的相同数值 ID 也可对应不同对象，允许重叠及接触。相同 ID 在一个输入中的全部体素视为同一个对象，包括断开的多个连通分量；函数不重新连通标记。

`same=True` 要求两个数组逐体素相等，可以是不同 dtype 的相等副本。仅具有相同 ID 集合但对象位置不同仍会报错，不能按同源去重。所有同 ID 自身关系跳过；不同 ID 统一为 `(min_id, max_id)`，每个几何共享面只累计一次。因此同源输出的 `overlap_voxels` 和 `overlap_volume` 均为零。

## 计面定义

对相邻体素 `v`、`w`，选定来源 A 对象 `a` 与来源 B 对象 `b`，仅当以下条件全部成立才计入一面：

```text
A[v] == a > 0
B[w] == b > 0
A[w] != a
B[v] != b
```

逐轴处理相邻面的两个方向，无周期边界；体积外部不产生对象接触。边相交、角相交以及隔一个背景体素的对象均贡献零面积。重叠对象的外表面或单方边界不因此变成共享面。一个对象对可以在某处重叠，又在别处具有满足上述条件的共享面。

| 数组轴 / 面法向 | 面积 |
| --- | --- |
| Z / `axis=0` | `sx * sy` |
| Y / `axis=1` | `sx * sz` |
| X / `axis=2` | `sy * sz` |

例如 `A=[[[7,7,0]]]`、`B=[[[11,0,11]]]`、`spacing=(2,3,5)`：`(7,11)` 重叠 1 体素，体积 30，共享 X 法向面 1 个，面积 15。两个满填的相同形状对象只有重叠，其外表面不计接触。

## 实现、取消和边界

同体素扫描同时验证非负值、同源相等性并聚合重叠；随后分别扫描三个轴的相邻面。使用 `np.nditer` 将读取限制在 65,536 体素以内的缓冲块，不对整个非连续数组做 flatten 拷贝。不同来源在每个面测试两种方向；同源仅取一种方向，再规范无序 ID。

每块只对实际出现的二元 ID 做 `np.unique`，全局字典累加 Python 整数计数。ID 两列分别写入 uint64 结构数组，不做 ID 乘法打包，也不把 int64/uint64 混合提升到 float64。支持包括 `2**64-1` 在内的稀疏大 ID；没有按最大 ID 分配的数组，没有逐 label pair 扫描全图。

设 `N` 为体素数、`C=65536`、`P` 为实际出现的配对数，扫描及块内排序量级为 `O(N log C)`，最终排序为 `O(P log P)`；工作缓冲为 `O(C)`，配对字典、排序及返回行为 `O(P)`。碎片化分割能产生大量配对，输出内存不是常数。输入为现有 NumPy 数组时不会整体复制；数组类输入经 `np.asarray` 转换所需的空间另计。

`cancel` 为无参数回调。入口、扫描分块、每 4,096 个聚合/输出条目及返回前检查；回调返回真时抛出 `LabelContactsCancelled(RuntimeError)`，不返回部分结果。回调自身异常原样传播。取消是协作式：正在执行的单块 NumPy 操作及最终 Python 排序不会中途抢占，无硬实时响应保证。

无效标签、shape、spacing 或不相等的 `same=True` 输入抛出 `ValueError`。成功、取消和校验均不写入源数组；调用方须保证计算期间源数组稳定。物理结果使用 float，有浮点舍入及量程限制；体素和逐轴面计数使用整数。此接口不接受标签对象映射、T 轴、不同网格重采样、坐标变换或表面网格。共享面积是体素盒模型下的分割结果，受分辨率影响，不能直接推断生物相互作用。

## 测试证据

2026-10-29 正式运行：**83 passed in 0.65s，pytest exit 0**，并开启 `-W error`。证据：

- `results/object-relations-20261029/contacts-pytest.log`
- `results/object-relations-20261029/contacts-pytest.exit.txt`（值为 `0`）
- `results/object-relations-20261029/contacts-pytest.xml`

```text
python -m pytest tests/test_label_contacts.py -q -W error -p no:cacheprovider \
  --basetemp <contacts-run>/pytest-final \
  --junitxml results/object-relations-20261029/contacts-pytest.xml
```

测试使用独立的标量六邻域 oracle：逐个 A 体素枚举六个邻居，直接按条件判定，未使用生产模块的分块、配对归并或私有函数。另有手工已知几何核对，避免仅依赖 oracle。

覆盖三个物理轴及正负方向、矩形面、边/角/间隔不接触、单方边界与重叠表面排除、同对重叠和接触并存、跨来源方向和同数值 ID、同源副本/无序去重、零/空维度、随机稀疏 uint64 极值、混合 int64/uint64 精确比较、负 stride/转置/只读源、大体积跨块、shape/标签/spacing 校验，以及立即/中途取消、回调异常和源数组不变。

这是纯数值模块验证范围；全项目及 GUI 集成由主汇总任务执行。本次没有创建 QApplication 或修改 Qt 平台。自动插件加载关闭，pytest cacheprovider 关闭，字节码及 `TMP/TEMP/TMPDIR` 均定向至本任务 scratch。

## 性能证据

复现脚本 `tools/benchmark_label_contacts.py`；完整原始数值、环境、输入字节数及口径保存在 `results/object-relations-20261029/contacts-benchmark.json`。

```text
python tools/benchmark_label_contacts.py \
  --output results/object-relations-20261029/contacts-benchmark.json
```

实测环境：Windows 11，Intel64 Family 6 Model 183 Stepping 1；`D:\miniconda3\python.exe`，Python 3.13.13，NumPy 2.4.6。单位 `MiB=2**20 bytes`。

| 案例 / ZYX shape | 三次耗时（秒） | tracemalloc 峰值 MiB | 返回行数 |
| --- | --- | --- | --- |
| 小跨来源 / 16×32×32 | 0.005404 / 0.005471 / 0.005298 | 0.63 | 322 |
| 中跨来源 / 32×64×64 | 0.055461 / 0.054871 / 0.057458 | 3.05 | 3,180 |
| 同上，负 stride | 0.057143 / 0.059203 / 0.060282 | 3.29 | 3,180 |
| 中体积跨来源 / 64×128×128 | 0.523154 / 0.529550 / 0.537731 | 13.92 | 25,606 |
| 中体积同源相等副本 / 64×128×128 | 0.129075 / 0.130562 / 0.118126 | 4.24 | 7,840 |
| 每体素独立 ID / 12×16×24 | 0.054830 / 0.053784 / 0.056990 | 16.13 | 30,528 |

每个案例预热一次，再使用 `perf_counter` 独立计时三次完整函数调用，包含校验、扫描、聚合、排序和行分配。计时期间关闭 tracemalloc；输入生成、导入、预热、调用前 GC、调用后的结果处置均不计入耗时。随后单独调用一次 tracemalloc 测峰值，输入在追踪开始前已经存在；峰值含被追踪的 NumPy 缓冲、字典、排序及返回行，不含输入或追踪范围外原生分配，不是进程 RSS 或总内存。没有用带追踪的运行时间充当正式耗时，也没有设脆弱的时间门限。

常规案例为 6×8×8 体素的块状对象、稀疏 ID；B 沿 X 平移 4 体素且不环绕，ID 加 `2**63`。Z/Y 边界保持对齐，因此跨来源工作负载同时包含重叠及共享面。同源使用相等副本；碎片化案例每体素一个 ID，明确展示配对数带来的内存增长。这些是本机合成数据的实测值，不外推到所有分割结果或硬件。

本任务所有 scratch 均保留，供主任务统一汇总；未改动清理列表：

```text
temp/object-relations-20261029/contacts/run-20261029-023611-67d1b9d9/
```

该新路径内先创建 `tmp` 和 pytest 临时目录，再运行 Python；失败的首次缺失模块验证、开发测试日志、临时字节码及 benchmark 控制台输出均仅位于该路径。
