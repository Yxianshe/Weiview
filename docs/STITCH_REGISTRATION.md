# Stitcher translation registration

Owner：`weiview/stitch_registration.py`；维护测试：`tests/test_stitch_registration.py`。
本模块是独立实现的平移配准与位置图求解器，使用 NumPy / SciPy，运行时无 Qt、无文件写入、无厂商代码。

## API 与坐标

```python
register_tiles(
    datasets, positions_xyz, *, channel=0, frame=0, max_shift=8.,
    downsample=1, min_score=.3, allow_z=False, cancel=None, progress=None,
) -> dict
```

- `datasets`：已对齐通道的 `list[VolumeDataset]`，数据 TCZYX，支持只读 mmap。
- `positions_xyz`：有限实数 Nx3，单位为数据物理单位，指每块第一体素中心；允许负坐标与不同 XYZ 尺寸。先检查原始数组 dtype 为有符号整数、无符号整数或浮点（`i/u/f`）且数值有限，再复制为 float64；与 layout 的实数类型契约一致。复数（包括虚部为零）、bool、字符串/bytes、object 数组均抛 ValueError，不通过转换丢弃虚部或解析数值字符串。正常整数/浮点和只读输入保持支持。
- T/C 数量、spacing、单位、通道名复用 `stitch_layout.validate_datasets`：spacing 严格相同，仅接受同义单位拼写，不转换尺度、不猜通道顺序。
- `channel/frame`：从零起算的固定参照。求出的是每块一个 XYZ 平移，可由 fusion 应用于所有 T/C；不估计逐帧漂移。
- `max_shift`：原始体素单位，非物理单位、非降采样像素。限制每条接受边以及最终每个节点相对初始位置的各轴校正幅度。值为 0 时只验证固定初始重叠，不搜索。
- `downsample`：正整数，ZYX 三轴均按该步长采样；不改变 spacing 或输出坐标单位。
- `allow_z=False`：只求 XY，Z 保持初始位置，仍使用重叠 Z 层的信息；True 求 XYZ，需要 Z 方向也有足够样本和可辨纹理。
- `min_score`：有限 [0,1]，是实际重叠的 Pearson NCC 阈值，不是准确率、置信概率或 FFT error。即使阈值为 0，也拒绝非正相关，避免把零权重测量变成连通边。
- 不修改像素、输入位置、校准或通道名，不自动排序，不加入旋转、形变或强度归一化输出。

定义第 i 块位置为 `p_i`，边 i→j 的校正为 `c_ij`，则测得的相对物理位移为：

```text
d_ij = p_j(initial) - p_i(initial) + c_ij
```

例如 j 实际从全局 X=43 体素裁出，初始位置误写成 X=41，正确校正为 **+2** 体素，物理 X 校正为 `+2 * spacing_x`。相关函数的 ZYX lag 在返回边上倒序并乘 XYZ spacing；不是反向移动源像素。

## 有界局部采样与搜索

1. 只枚举初始体素中心支持域 `[0, size-1]` 在 XYZ 均有交集的 i<j。无初始重叠的组合不是候选，不创建伪失败边。单层数据同 Z 可以相交。
2. 在 i 的原始整数网格上取初始重叠，选择居中的原生窗口，ZYX 上限 **16×192×192**；窗口只影响测量，不裁输出。物理相减产生的距整数 ≤1e-8 体素误差吸收到整数，真实亚像素值保留。
3. 每轴步长为 `downsample`，不随机抽样、不暗中降低分辨率。每条边记录原生窗口起点、尺寸、实际采样尺寸、是否截取窗口及两块实际读取尺寸。
4. 对降采样的峰定位数据先作 Gaussian 抗混叠，sigma=`0.5*downsample` 原生体素、truncate=3；步长 1 不滤波。只读取局部原生 crop，halo=`ceil(3*sigma)+1`；边界使用 nearest。读取尺寸可能大于窗口上限，实际值在 `sampling.read_shape_i_zyx/read_shape_j_zyx` 中公开。样本不足时在读取/滤波前退出。
5. 峰定位使用 SciPy **线性**相关，无环绕；对每个 lag 用真实交集的和、平方和计算 NCC。最低支持为 **64 个样本且不少于初始采样窗口的 30%**，搜索轴至少 4 个样本。搜索到 `ceil(max_shift/downsample)+2` 个降采样步长，并受局部窗口支持限制；额外两步用于识别靠近界限的越界峰。
6. 若允许搜索，先做粗峰定位，再在粗峰每轴 ±1 个降采样步长内用 Powell 最大化原始强度的 NCC。优化期间使用共同固定交集，避免支持域变化制造目标函数跳变。随后在精炼位置的实际有限交集上重新计算最终分数和样本数。
7. 最终评分使用**未作 Gaussian 滤波的原生局部数据**，按照声明步长取 i 样本，并在 j 上线性插值。插值不外推，不用零填充冒充匹配；float64 是派生计算精度，不承诺 64 位整数所有数值都可精确表示。

因此 `score` 的定义始终是：

```text
sum((a - mean(a)) * (b - mean(b))) /
sqrt(sum((a - mean(a))²) * sum((b - mean(b))²))
```

其中 a/b 仅为最终实际有限交集内声明分辨率的样本。高 NCC 也可能来自重复结构，不能解释成位置正确的概率。多块图优化后的最终几何可能与单条边的最优位移略有差异，`score` 是边测量分数，差异另由 residual 报告。

## 拒绝原因

| `reason` | 行为 |
|---|---|
| `accepted` | 有足够可辨纹理、唯一性和支持，最终 NCC 达标，且校正未超限 |
| `insufficient_overlap` | 整数采样交集为空、少于 64 样本、搜索轴少于 4 点，或校正后的支持低于 30% |
| `nonfinite` | 被读取局部 crop / halo 或插值结果包含 NaN/inf；不把它们补零 |
| `low_texture` | 常量、几乎无相对变化、线性坡面或搜索方向不可辨的条纹 |
| `low_score` | 最终实际重叠 NCC 低于阈值，或非正相关 |
| `shift_limit` | 测得校正任一轴大于 `max_shift + 0.001` 原生体素；不将越界峰钳成成功 |
| `ambiguous_peak` | 粗峰与其 Chebyshev 距离大于 1 个采样步长的竞争峰 NCC 差小于 0.015 |

低纹理门在幅度归一化后检查标准差 >1e-8，以及搜索轴梯度去均值协方差的最小特征值 > 最大特征值×1e-4，最大特征值须 >1e-14。它会保守拒绝方向不可辨的坡面和条纹。极低信噪比、宽而平的峰也可能被拒绝；不会用初始位置或零校正伪称成功。

0.001 体素只容纳边界优化的数值误差；接受前将这一级误差钳回用户界限，节点解始终受严格界限约束。`max_shift=0` 不存在选择竞争位移的问题，但仍检查纹理、有限值、支持和最终分数。

未形成有效估计时 `score=None`、`n_samples=0`、`correction_xyz=[0,0,0]`；这些默认值不是成功位移。有估计但被拒绝的边可以保留测得校正和分数，`accepted=False` 始终是判定依据。

## 全局位置图与返回结构

每条候选边都有 `i/j/accepted/score/n_samples/correction_xyz/reason/residual_xyz`，附 `sampling`。仅接受边进入图：

```text
minimize sum_edges n_samples * score² * ||u_j - u_i - c_ij/spacing||²
```

这里 u 是 XYZ 原生体素校正。每个连通组最小 index 的 u 固定为 0；其余节点每轴约束 `[-max_shift, +max_shift]`，用稀疏加权有界线性最小二乘求解。默认模式 Z 校正全为 0。孤立块位置不变。每个组件独立锚定，**不声称断连组件的相对位置已配准**。

| 返回字段 | 含义 |
|---|---|
| `positions_xyz` | Nx3 float64，初始位置加全局节点校正，物理单位 |
| `edges` | 初始有重叠的完整候选对，包含所有拒绝原因 |
| `components` | 已接受边形成的索引分组，含孤立块，组内排序 |
| `rms_residual` | 接受边物理 residual 向量长度的均方根；无接受边为 0，须与 components/edges 一起判断 |
| `method` | `bounded-linear-ncc/subpixel/weighted-position-graph-v1` |
| `reference_channel/reference_frame` | 固定参照索引；`channel/frame` 同义字段供记录集成 |
| `parameters` | 实际参数、窗口上限、峰差、权重及 residual 单位 |
| `graph_bound_active` | 各节点是否触及节点校正界限，布尔列表 |

边 `residual_xyz = (u_j-u_i)*spacing - c_ij`，只有接受边具有 residual；拒绝边为 None。RMS 不加权，单位随数据，不是体素 RMS，也不是误差真值。图优化不会把拒绝边重新接受，也不自动剔除环路离群边；冲突和达到节点界限会体现为 residual。没有独立真值时不能用低 residual 推断几何准确。

取消回调为真时抛 `InterruptedError("stitch registration cancelled")`，不返回半成品成功记录。检查点覆盖候选枚举、配对、FFT 前、亚像素目标函数、各组件/各轴图求解及返回前。单次 SciPy FFT/求解调用内不能中断。`progress` 仅同步回传调用线程中的 dict：`stage='registration', completed, total`；主 UI 必须自己转 worker 信号。参数/元数据错误抛 ValueError，图不收敛抛 RuntimeError。

## 测试、oracle 与实际基准

正式证据均位于 `results/stitcher-20261029/registration-*`，测试 scratch 保留在 `temp/stitcher-20261029/registration/run-20261029-a` 和 P2 复核的 `run-20261029-p2` 交主统一处理。运行只使用项目 `.venv/Scripts/python.exe -B`；不启 Qt、不用 offscreen，不安装依赖。

维护测试覆盖独立场景直接裁块的正负号/负原点/各向异性/不同尺寸，直接解析场的亚像素真值，ZYX 配准和默认 XY，降采样 1–4 的原生单位，独立 Pearson 分数，错误/重复峰/常量/坡面/单方向条纹/越界/小重叠拒绝，四块环图、两个断连组、孤立块，手算权重冲突图与节点界限，固定 T/C、只读 mmap、取消、严格元数据与实际 cells3d 像素。

可重现定向命令（PowerShell，项目根目录；每次使用尚不存在的 pytest-final 子目录名）：

```powershell
$taskScratch = Join-Path (Get-Location) 'temp/stitcher-20261029/registration/run-20261029-a'
$env:TMP=$taskScratch; $env:TEMP=$taskScratch; $env:TMPDIR=$taskScratch
$env:PYTHONIOENCODING='utf-8'; $env:MPLCONFIGDIR=Join-Path $taskScratch 'mpl'
& ./.venv/Scripts/python.exe -B -m pytest tests/test_stitch_registration.py -q -p no:cacheprovider --basetemp="$taskScratch/pytest-final-new"
```

基准脚本为保留 scratch 内的 `registration-benchmark.py`，同样用项目 Python -B 启动，输出正式 `registration-benchmark.json`，包含逐案例时间、参数、真值、位置、分数、采样域和环境，以及采样进程 RSS。RSS 含测试数据构造，不是算法分配器级归因；耗时包括配准/位置图，不含输入解码/GUI。

基准由三组已知真值构成：随机场直接整数裁块（seed=28）、直接解析波场的亚像素裁块（seed=81）、本项目现成 `samples/cells3d_quick.npy` 的两个通道裁块；另有达到原生窗口上限的案例。cells3d 来自一次采集的重叠裁块，不能当作独立采集图块准确率；没有独立实采图块或厂商输出，因此没有厂商等价性结论。

2026-10-29 P2 复核后最终记录：**68 passed，pytest 真实退出码 0**（`-W error`），含真实 IO 将 registration 取消持久化为 cancelled 的测试。新增 11 项覆盖复数（数组/列表及零虚部）、bool、字符串/bytes、object 拒绝，以及正常整数/浮点的只读位置保留。修复前新增组为 7 failed、4 passed；修复后完整 68 项通过，警告不能代替明确 ValueError。最新完整日志与 JUnit 为 `registration-p2-pytest.txt/xml`；初版 57 项证据 `registration-pytest.txt/xml` 保留。

修复后重跑实际基准 **30/30 案例接受，退出码 0**，最大位置误差 **0.00314764 原生体素**；单次运行中位耗时约 **0.0268 s**，30 案例总配准/图求解耗时 **1.964 s**。进程 peak working set **346,103,808 bytes**，包含 Python/库和测试数据构造，不是单独配准数组的峰值。这些数字仅适用于所记录案例与运行环境；机器/逐案例数据保存在 `registration-benchmark.json`，交接索引在 `registration-handoff.json`。此次修复仅处理 registration 输入类型，不修改 layout/fusion 的共同原点数值逻辑。

## 具体限制与官方参考

- 只实现平移；初始布局必须有真实对应内容且具备重叠，不能恢复无初始交集的真实邻居。
- 只测量居中局部窗口；窗口外的 NaN/inf、空间变化、局部错配和内容不代表性不由本测量证明。
- 非有限门检查整个读取 crop/halo，因此即使异常体素不落在最终交集里也可能保守拒绝。
- 降采样会损失高频信息；抗混叠与亚像素插值不保证任意图像在任意步长都能恢复。必须查看实际 sampling 与拒绝原因。
- 竞争峰门是有限搜索域内的启发式规则，不能证明不存在更远的重复结构。超出额外两步的真实大位移可能表现为低分或另一局部峰。
- 亚像素位置来自线性插值的局部 NCC 最优点；测试误差不能外推到真实噪声、光度非线性、遮挡或形变。
- 节点上限可能使多段链的累计校正无法完全拟合接受边；应读取 `graph_bound_active` 与 residual，不静默放宽用户界限。
- API 无 Qt，无桌面窗口行为验证；原生 UI、融合、IO 端到端验收由各自 owner / 主任务负责。

实现参考核对自 [SciPy correlate](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate.html)、[SciPy map_coordinates](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.map_coordinates.html)、[SciPy lsq_linear](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.lsq_linear.html)。亦核对了 [scikit-image phase_cross_correlation](https://scikit-image.org/docs/stable/api/skimage.registration.html#skimage.registration.phase_cross_correlation) 的轴顺序、周期歧义和 error 定义；本实现没有调用它或把其 error 当作准确率。
