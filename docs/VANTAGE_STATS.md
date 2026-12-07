# Vantage 统计内核（契约1）

`weiview.vantage_stats` 只依赖标准库、NumPy、SciPy，不导入 Qt、VTK、UI 或 catalog，不修改输入。实现与测试在非 Git 共享目录直接编辑。对应计划：`docs/superpowers/plans/2026-10-29-vantage.md` 的契约1。

## API 与输出

```python
summarize(rows, key, *, group_by='_v_group')
time_summary(rows, key, *, group_by='_v_group', trajectories=False)
compare_groups(rows, key, group_a, group_b, *, test='welch',
               sample_unit='sources', group_by='_v_group')
```

输入是可迭代的 row 字典，`key` 是指标字段。分组字段必须存在、非 None、非非有限数值且可哈希；不把缺失分组默认为某组。组按首次出现顺序返回；自定义 `group_by` 的结果仍用 `_v_group` 输出实际组标签。空描述/时间输入返回 `[]`。

**`summarize`** 返回字典列表，每组固定字段为 `_v_group,total,valid,mean,median,sd,min,max`。`total` 包含所有该组输入行，`valid` 仅计有限实数；`sd` 为样本标准差（ddof=1），单值时为 `None`，常数且至少两值时为 0。零个有效值时五个统计量均为 `None`。该描述针对行，不把描述中的行数称为独立样本数。

**`time_summary`** 返回可绘图字典列表，字段为 `_v_group,_v_frame,value,sd,count`；`value` 为该组该 T 的有限行均值，`count` 为有效行数，`sd` 同上。组内按真实零基 T 升序，既不加一也不补齐缺帧。静态行 `_v_frame=None` 或缺失不进入时间结果；存在 T、但指标全缺失的格保留 `value=None,sd=None,count=0`，不伪造零值。负数、bool、浮点数和字符串 T 抛 `ValueError`；NumPy 整数 T 合法。展示层可以在坐标标签使用 T+1。

`trajectories=True` 只接受 `_v_kind='tracks',_v_level='observation'`，必须有真实 T、`track_id` 和 `_v_source`。返回行额外带 `_v_source,track_id`；调用方必须以 `(_v_group,_v_source,track_id)` 分曲线，不能只按组连线。各曲线按实际 T 升序，曲线按首次出现顺序。每个有效点 count=1、sd=None；缺失值保留该点实际 T、count=0。同一来源内不同轨迹可有不同组标签，同一轨迹必须保持一致组标签。

**`compare_groups`** 返回单个字典，固定字段如下：

| 字段 | 定义 |
| --- | --- |
| `status` | `ok`、`insufficient` 或 `undefined` |
| `reason` | 成功为 None，否则给出不足或未定义原因 |
| `test` | `welch`、`mannwhitney`、`ks`，不隐式替换方法 |
| `sample_unit` | `sources`（默认）、`rows` 或 `tracks` |
| `group_a,group_b` | 调用所选标签，两者必须不同 |
| `n_a,n_b` | 真正送入检验的有效归约单位数，不是原始观察点数 |
| `statistic,p_value` | 成功为有限 float；其余均为 None，不用 NaN/Inf 或伪造 p |
| `means` | `{'a': ..., 'b': ...}`，检验输入单位的算术均值；空组为 None |
| `ties` | 两组归约后的数值合并后是否有重复值（bool），包括组内或组间相同值 |
| `definition` | 单位归约、检验/参数、独立性假设与未自动校正的说明 |
| `total_a,total_b` | 两组原始行数，含指标缺失 |
| `valid_a,valid_b` | 原始行中有效指标数 |
| `excluded_a,excluded_b` | `total-valid`，不混同被归约掉的重复测量行 |
| `units_total_a,units_total_b` | 过滤指标前的单位数，包含全缺失单位 |
| `warnings` | Welch 调用产生的 SciPy RuntimeWarning 文本列表，例如数值精度警告；默认空列表 |

仅所选两组参加身份验证和计算；其他有合法组标签的组不影响比较。无所选组时返回 `insufficient`。参数错误、缺失分组、身份冲突等输入错误抛 `ValueError`，不会伪装成统计结果状态。

## 三种单位及身份约束

| 单位 | 归约与计数 |
| --- | --- |
| `sources` | 同一 `_v_source` 的有限指标先取均值，再把各来源均值等权送入检验；全缺失来源不成为有效样本。一个来源不能跨所选组。 |
| `rows` | 每个有限行一个数值，是显式选择的探索单位；保留重复观察，不要求来源/轨迹身份。 |
| `tracks` | 仅 tracks observation/track 层。观察点按 `(_v_source,track_id)` 均值归约；summary 每条轨迹一值。不同来源的相同 track ID 不合并。不同轨迹可在同一来源内分属两组，同一轨迹不能跨组。 |

`_v_source` 必须是 catalog 快照内唯一的非负整数索引，不能用来源名推断身份。不同来源即使同名、同 track ID，也仍是不同单位。同一索引若出现互相冲突的非空 `_v_kind`、`_v_unit` 或可选 `scene_uid`，会报错。`_v_key` 如提供，视为不解析的可哈希持久标识；同一 key 不得指向不同来源、层级或 `_v_id`。这不能发现调用方完全未提供身份元数据的错误，也不能跨独立 catalog 自动重绑身份。

轨迹 ID 接受非负整数或非空字符串，排除 bool。observation 必须明确提供 `track_id`，绝不把跨 T 的标签 `_v_id` 猜成轨迹。track summary 可以用 `_v_id` 补充缺失的 `track_id`；两者同时提供必须一致。同一来源/轨迹/T 的重复观察即使指标缺失也拒绝；同一来源/轨迹的重复 summary 或 summary 与 observation 混入也拒绝。默认 sources 模式同样对其中的 tracks 行做这些检查；明确选择 rows 模式则逐行保留。`summarize` 与普通 `time_summary` 是逐行描述，不执行来源/轨迹去重，也不宣称独立性。

## 数值、方法与解释边界

接受 Python/NumPy 实数标量，排除 bool/np.bool_、None、缺失字段、NaN、±Inf、复数（包括虚部为零）、字符串和容器。不把数值字符串转换成观测。运算使用 float64；转换溢出的实数不作为有效数值。均值使用标准库 fsum，求和中间溢出时用标准库精确比值归约；中位数先在原始值上选择中间位置，再安全平均。仅标准差使用缩放避免平方溢出，数学标准差若超出 float64 表示范围返回 None。Welch 统一正比例缩放两组（t 和 p 的数学定义不变），避免大值平方溢出。有限精度无法保证任意数量级差异和极小方差都可可靠检验；SciPy 非有限输出返回 `undefined`，精度警告保留在 `warnings`。

- Welch：双侧 `scipy.stats.ttest_ind(..., equal_var=False, alternative='two-sided')`。每组至少两个有效单位；两组方差均为零时 `undefined`，即使常数均值不同也不返回零 p。只有一组为常数、另一组方差非零时允许定义。方差不相等的检验含义见 [SciPy 官方 ttest_ind 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)。
- Mann–Whitney：`mannwhitneyu(..., alternative='two-sided', method='asymptotic', use_continuity=True)`；统计量是 A 组的 U，ties 校正与连续性修正由 SciPy 执行。每组至少一值，全相同数据可返回 p=1。不能无条件解释为中位数差异，见 [SciPy 官方 mannwhitneyu 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html)。
- KS：`ks_2samp(..., alternative='two-sided', method='asymp')`；统计量是经验 CDF 最大距离，不自动改用 exact。每组至少一值，但当前 SciPy 1.17.1 的两组单值渐近 p 为 NaN，结果返回 `undefined`。理论校准针对连续分布，离散值/ties 要注明局限，见 [SciPy 官方 ks_2samp 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)。

来源汇总解决计算单位问题，**不证明**不同来源、轨迹或生物个体相互独立。跨 T 的来源均值是实际可用行的算术均值，不是时间加权积分；轨迹长度不同也不自动加权或推断重复测量模型。没有自动多重比较校正、效应量/置信区间、配对/分层/混合模型或生物结论。未宣称与 Imaris 专有数值等价。

## 验证和证据

测试只指定 `tests/test_vantage_stats.py`，不收集根目录 scratch，不设置 offscreen，不创建任何窗口。TMP/TEMP/TMPDIR 与 pytest basetemp 在运行前预建于 `temp/vantage-20261029/stats`；禁写 pyc，禁 pytest 缓存与无关自动插件。最终运行加 `-W error`。文件系统清理限本任务创建的临时目录，正式证据保留 `results/vantage-20261029/stats-*`。

独立 oracle 包含：标准库 mean/median/stdev；手算 Welch 的 t 与 Welch–Satterthwaite 自由度加 t 分布尾概率；逐对计数 U 加 ties 修正方差/连续性修正正态尾概率；从原始点独立构造经验 CDF 最大差。另有多个固定种子样本与三种指定参数的 SciPy 调用交叉比较。预设来源均值和轨迹均值手工给定，检验未把观察点误计为多个来源或轨迹。独立数值证据见 `stats-oracle.json`，真实 pytest 日志、退出码与最终 JUnit XML 见 `stats-pytest-*`；完整执行说明见 `stats-validation.md`。

不扩展到主 UI、catalog、绘图或项目级全套 GUI 回归；这些不属于本 owner 写集和本次测试结论。
