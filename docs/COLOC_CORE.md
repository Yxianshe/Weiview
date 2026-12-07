# 维观共定位 CPU 数值接口

`weiview.coloc_core` 仅依赖 NumPy 与 Python 标准库，不导入 Qt 或旧 analysis，
不改变输入。本文件描述独立算法定义，未承诺 Fiji、Imaris 或其他实现的数值等价。

```python
from weiview.coloc_core import analyze_pair, ColocCancelled

# A/B 是相同 ZYX shape 的实数数组；roi 是同形 bool，可省略。
result = analyze_pair(A, B, 1000, 1200, mask=roi, bins=128)
metrics = result["metrics"]
new_channel = result["mask"]                 # uint8，严格 0/1
density = result["histogram"]                # uint64，[A bin, B bin]

estimated = analyze_pair(A, B, 1000, 1200, mask=roi, auto=True)
if estimated["automatic"]["status"] == "ok":
    ta = estimated["metrics"]["threshold_a"]
    tb = estimated["metrics"]["threshold_b"]
else:
    reason = estimated["automatic"]["reason"]  # 不自动退回手工阈值

tested = analyze_pair(A, B, 1000, 1200, mask=roi,
                      randomizations=99, block_shape=(3, 8, 8), seed=42)
if tested["randomization"]["status"] == "ok":
    p = tested["randomization"]["p_upper"]

# 仅显式请求时近似采样；仅影响 auto 阈值估计，其他统计仍全量。
approximate = analyze_pair(A, B, 1000, 1200, auto=True, max_samples=20000)
try:
    result = analyze_pair(A, B, 1000, 1200, cancel=lambda: job_cancelled())
except ColocCancelled:
    pass
```

固定签名：

```python
analyze_pair(a, b, threshold_a, threshold_b, *, mask=None, auto=False,
             bins=128, randomizations=0, block_shape=(3,3,3), seed=0,
             max_samples=None, cancel=None)
```

输入必须是相同 shape 的 3D 实数数组（包括整数、浮点和 bool，不接受复数）；
空 Z/Y/X 轴合法。mask 只能为同形 bool。两项手工阈值即使 auto=True 也必须有限，
但自动成功后使用估计值。bins 是正整数；randomizations 是非负整数；
block_shape 是三个正整数，顺序 **ZYX、单位体素**；seed 是非负整数。
max_samples 为 None 或 >=2 的整数。非法参数抛 ValueError/TypeError。

## 输出与旧八项指标

返回键固定为 `metrics, mask, histogram, edges_a, edges_b, automatic, randomization`。
定义联合有限 ROI 域 D = ROI & isfinite(A) & isfinite(B)。阈值比较用原始强度，
`SA = A>tA`、`SB = B>tB`；恰等于阈值不入选。`mask = D & SA & SB`。

| metrics 键 | 定义 |
|---|---|
| pearson | D 内全部配对的中心化 Pearson，与阈值无关；少于2点或任一通道常数为 None |
| manders_m1 | sum(max(A,0) on D & SA & SB) / sum(max(A,0) on D & SA) |
| manders_m2 | sum(max(B,0) on D & SA & SB) / sum(max(B,0) on D & SB) |
| total_voxels | 原始数组 size，包括 ROI 外和非有限点 |
| valid_voxels | D 中点数 |
| selected_a / selected_b / selected_both | D 内各阈上点数 / 双阈上点数 |
| roi_voxels | mask=True 的点数；无 mask 时为 total_voxels，先于有限过滤 |
| threshold_a / threshold_b | 实际使用的原强度单位阈值；auto 不适用时为 None |

Manders 零分母为 None。负强度只在强度求和时 clip0，Pearson/阈值计数保持原值。
无 ROI 的手工模式与 `analysis.colocalization` 的旧八键定义一致，浮点归约次序可有舍入差异。
histogram 统计全量 D，与阈值无关，`sum()==valid_voxels`；A 为第一维，B 为第二维。
edges 长度 bins+1、单位为原强度；末端最大值包含在最后一 bin，与 NumPy histogram2d 约定一致。
常数域扩展有限边界，空域采用 [0,1]。automatic 在 auto=False 时为 None；
randomization 在 randomizations=0 时为 None。

## 自动阈值：本项目的独立事件路径定义

公开依据：Costes 等原论文使用正交回归直线、沿直线降低双阈值并寻找剩余低信号相关为零的区域。
本项目按固定契约明确低区是 `A<=tA OR B<=tB`，即双阈上集合的补集。
不使用 Otsu，不对图像另行分割。此处不会把阈值掩膜视作生物真值。

1. 默认收集全量 D。若指定 max_samples 且小于点数，在 D 的 C-order 有限点序号中
   用 `linspace(0,n-1,k,dtype=int64)` 选取 k 个确定性点；与随机置换 seed 无关。
2. 对样本在原始强度单位拟合总最小二乘直线 `B=m*A+c`。
   实现先用 **同一个** 强度尺度缩放两轴以避免溢出，取 2x2 中心矩阵主特征向量；
   不逐轴标准化。得到 slope/intercept 后回到原单位。
3. 只搜索两阈值均位于各样本观测 min/max 内的直线路径。
   A 路径的下界 `max(minA,(minB-c)/m)`，上界 `min(maxA,(maxB-c)/m)`。
   低区等价于 `q<=tA`，其中 `q=min(A,(B-c)/m)`。
4. 搜索路径上界以及每个不同 q 的事件值，逻辑方向为从高到低。
   同值 q 一整组纳入/剔除，阈值本身在低区内。
   使用排序后的分批前缀中心矩统计，选取最高的、低区 Pearson 已定义且 <=0 的事件。
   无单调性假设，无二分搜索和整数强度步长。
   最终再对选定低区做中心化相关检查，避免累计减法造成伪交点。
   返回到原强度单位时，事件端点若因舍入落在真实观测值下方，向该观测值对齐，
   并用实际返回阈值重查低区成员与点数。两阈值与 TLS 直线可因此相差末位舍入量。
   候选未通过复核则继续检查更低候选，不将第一处舍入失败当成整个搜索失败。
   `abs(r)<=64*float64.eps` 的相关值与零作数值并列，low_pearson 规范为0；
   阈值强度比较仍严格使用 >，不使用任何强度容差。

`automatic` 描述字段：status、reason、method=`costes_tls_event_boundary_v1`、
low_region、full_voxels、sample_voxels、sampling、slope、intercept、threshold_a/b、
low_voxels、low_pearson、correlation_tolerance。采样时 low_voxels/low_pearson 仅描述样本低区，
其他 metrics/histogram/输出 mask 仍由全量 D 计算。

不适用时 `status="not_applicable"` 并给出 reason：

| reason | 含义 |
|---|---|
| insufficient_pairs | 样本少于3点，包括空 ROI/所有配对无效 |
| constant_channel | 样本任一通道常数 |
| nonpositive_relationship | 中心协方差非正，正关联阈值估计不适用 |
| unrepresentable_regression | 无法以有限正斜率/有限截距表示数值回归 |
| no_in_range_threshold_path | 两通道观测范围内不存在有效直线路径 |
| no_nonpositive_boundary | 路径上没有相关已定义且非正的低区；例如完美正线性关系 |
| unstable_boundary | 所有累积候选均不能通过原强度成员/最终中心化相关检查 |

不适用时 slope/intercept 若已获得仍可查看；**不套用手工阈值或零阈值**。
threshold_a/b、selected_a/b/both、Manders 均为 None，mask 全零。
Pearson、ROI/有限点数、histogram 仍有效；独立的随机化请求仍可执行。

Fiji 官方 AutoThresholdRegression 提供 Costes/Bisection 步进并对阈值取整，
本实现使用连续事件边界及自己的范围/失败规则。仅阅读公开依据，未复制或执行上游源码。

## B 空间块置换检验

randomizations>0 才开启，且与是否自动阈值无关。基于 **全部 D 的 Pearson**。
从数组原点建立不重叠 ZYX 块，边界块截断。仅在“实际 shape 相同，且局部 D 的
逐体素布尔模式完全相同”的组内置换 B，不旋转块、不环移、不重新抽样像素。
A、ROI、D 固定；对应有效位置的 B 边际多重集合不变，单成员组/不同边界形状保留原位。
不会因为换入了有限 B 而恢复原来因 B 非有限被排除的位置。
原 mask/图像不被修改，也不构造完整置换后的 float64 体积。

使用局部 `np.random.default_rng(seed)`（不改变全局 RNG），每次独立均匀排列组内块，
允许恒等排列、重复排列。复现依赖 NumPy 的生成器实现与相同输入/参数。
交换性是本检验的假设：限制在相同 ROI 模式可使可交换块减少、降低检验信息量；
该检验不能消除配准偏差，也不把块宽解释为自动估计 PSF 或配准步骤。
用户应依据实际空间相关尺度选择体素块宽；它只改变检验，不影响阈值/掩膜。

`randomization` 含 status、reason、method、block_shape、seed、requested、completed、
observed_pearson、exchangeable_blocks/groups、random_pearsons、greater_equal_count、
p_upper、random_less_fraction。恒等配对与置换配对共用同一中心化求和路径，减少恒等排列的舍入差异。
为使理论相同相关值不会仅因舍入被分入下尾，`abs(random_r-observed_r)<=64*float64.eps`
时将返回的 random_r 规范为 observed_r，再进行以下比较。
此固定数值并列容差在 `correlation_tolerance` 中公开，约为 1.42e-14；不是显著性水平。

* `p_upper = (1 + count(random_r >= observed_r)) / (N + 1)`：上尾经验置换 p，包含等号，
  最小值 1/(N+1)。
* `random_less_fraction = count(random_r < observed_r) / N`：随机 r 较小的比例，
  与前者是不同的统计量，不称为通用 p 值。
* Pearson 未定义：`status="undefined"`、reason=`observed_pearson_undefined`。
* 没有同模式可交换块，或这些块在有效位置的 B 全都相同：
  `status="not_possible"`、reason=`no_effective_exchangeable_blocks`。
* 失败状态 completed=0、random_pearsons=[]、p_upper=None、random_less_fraction=None，
  不生成显著性值。并非所有不同强度块排列都能改变相关，若检验可执行但随机相关恒定，p 可合法为1。

原论文/部分软件将随机相关低于观测的比例或相应分布积分称为 Costes P。
本项目的经验上尾 p 有独立定义，不将这两个名称混用。

## 数值、资源与取消

手工模式先按块找 D/极值，再按块计算中心矩、阈值、强度和及 histogram。
`nditer(external_loop, buffered, order="C", buffersize=65536)` 在非连续/负 stride 输入上
也仅创建有界 float64 缓冲，不调用全图 flatten/ravel 或全图 float64 转换。
Pearson 分别按通道最大绝对值缩放后中心化分批合并；Manders 强度也先缩放避免和溢出。
histogram 用 uint64 计数。浮点有限精度仍存在，数值条件极差的数据可能无法得到稳定边界。

常驻输出 mask 为 O(V) 个 uint8，histogram 为 O(bins²)。手工额外扫描空间 O(65536+bins²)。
auto 显式允许额外 O(K) 浮点样本、排序索引、事件和排序副本；K 默认全量有限 ROI 点数，
不是内存常数算法。显式 max_samples 仅对这部分限量。
置换另存 O(块数) 的块描述和压缩有效模式，最坏有效模式存储 O(V/8)，极小块有 Python 对象开销；
每次检验遍历全部有效块，工作量约 O(N*V)，返回 N 个相关值。

cancel 为无参布尔回调。验证入口、扫描块、自动估计阶段/前缀块、置换组/迭代/块边界检查；
为真则抛 ColocCancelled，不返回部分结果、不写输入。
NumPy 内部排序/归约期间不能保证即时中断。

## 验证和实测

`tests/test_coloc_core.py` 使用 Python math.fsum 的独立标量 oracle、SVD TLS +
暴力事件低区 oracle，以及直接拼接空间块的置换 oracle。旧 API 只用于单独一致性对照。
覆盖 ROI/NaN/Inf、阈值等号、clip0、空常数、非连续有限扫描、回归原单位与并列、
采样披露、seed、边际/不可交换、取消和只读输入。

使用 `.venv/Scripts/python.exe -B`；pytest 仅运行本文件，参数：
`-p no:cacheprovider -p no:faulthandler --basetemp=temp/coloc-20261029/core/pytest-final`。
运行前创建 `temp/coloc-20261029/core` parent，仅为子进程设置 TMP/TEMP/TMPDIR 到该目录。
scratch 按任务要求保留待主任务复核，不编辑清理清单，不碰已 queued 路径。

`tools/benchmark_coloc.py` 默认 3 次独立未追踪耗时和另一次 tracemalloc 分配峰值，
输入构造/导入/预热不计入追踪。tracemalloc 只反映它追踪到的分配，不能解释为整个进程的内存量。
实测输出 `results/coloc-20261029/core-benchmark.json`。
合成案例与 `samples/cells3d_quick.npy` 的 T=0 双通道仅验证算法机制、守恒和资源；
没有标注参考，不报告准确率。

2026-10-29 本机实测（3次未追踪运行的中位数；分配为另一次独立追踪）：

| 案例 | 体素数 | 秒 | tracemalloc 峰值 bytes | 自动/检验状态 |
|---|---:|---:|---:|---|
| 合成 manual | 393216 | 0.038961 | 6564511 | 关闭 |
| 合成非连续 manual | 393216 | 0.038711 | 6470255 | 关闭 |
| 合成 auto 全量 | 393216 | 0.107090 | 32224904 | ok |
| 合成 auto 显式20000点 | 393216 | 0.040553 | 6567951 | ok，其他统计全量 |
| cells3d_quick manual | 491520 | 0.033554 | 6663071 | 关闭 |
| cells3d_quick auto 全量 | 491520 | 0.041286 | 17306664 | not_applicable / nonpositive_relationship |
| cells3d_quick ROI crop，9次块置换 | 49152 | 0.033873 | 3925020 | ok，p_upper=1 |

最后一项仅为 T=0、ZYX [0:12,32:96,32:96]、正强度 ROI、(3,8,8) 块的机制测量；
N=9 仅有很粗的经验 p 分辨率，不能据此得出生物学结论。

## 仅第一手方法来源

* [Costes et al., Biophysical Journal 86(6), 3993–4003 (2004), DOI 10.1529/biophysj.103.038422](https://pmc.ncbi.nlm.nih.gov/articles/PMC1304300/)：
  Quantification of colocalization 小节及 Fig.1 的正交回归/下降阈值，Significance 小节的空间块随机化。
* [ImageJ / Fiji Coloc 2 官方文档](https://imagej.net/plugins/coloc-2)：ROI、3D、PSF 体素块和算法使用说明。
* [Fiji 官方 AutoThresholdRegression.java](https://github.com/fiji/Colocalisation_Analysis/blob/master/src/main/java/sc/fiji/coloc/algorithms/AutoThresholdRegression.java)：
  核对正交回归、Costes/Bisection 选择、阈值取整等实现差异；无源码移植。访问核对日：2026-10-29。
