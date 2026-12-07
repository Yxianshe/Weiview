# IMS 时间元数据

`weiview.ims_time` 只处理 `/DataSetInfo/TimeInfo` 属性，不访问像素、
不打开 HDF5 文件，也不依赖 NumPy、Qt 或 VTK。文件写入与 `data.py`
读取入口由调用方集成。

依据为 Oxford Instruments 的官方
[Imaris File Format Description (IMS)](https://imaris.oxinst.com/support/imaris-file-format)。
官方表格列出 `TimeInfo`、`DataSetTimePoints`、`FileTimePoints` 和
`TimePoint1 = 1991-10-01 16:45:45.000`，要求时间点严格递增；
元数据参数以字符串属性存储，HDF5 表示为 `H5T_C_S1` 数组。
该说明允许存在其他元数据组。以下 `Weiview*` 属性是本软件定义的扩展，
并非厂商定义的标准时间字段。

## 调用接口

```python
read_ims_time(attrs, count, decode=str)
# {'frame_times': tuple_of_float_seconds_or_None, 'time_origin': original_text_or_empty}

write_ims_time(dataset)
# dict[str, str]，交由调用方写入 TimeInfo
```

`count` 必须为正整数。写入只需要 `dataset.n_frames`、
`dataset.frame_times` 和 `dataset.time_origin`。
读 HDF5 属性时应传入 `decode=data._text`，支持真实的 NumPy `S1` 字符数组；
回调应用于所有读取的时间字段，默认 `str` 适用于已经解码的字符串。
调用方继续负责 `FileTimePoints` 和 `DataSetTimePoints` 等文件结构元数据。

## 标准日期读取

只有 `TimePoint1` 到 `TimePoint<count>` 全部存在，才建立完整时间轴。
结果以首个时间点为零，日期差转换为 Python `float`（IEEE 754 双精度）；
`time_origin` 保留首个日期的原始文本。
缺少任何时间点时 `frame_times=None`；有效的首点日期仍可保留为原点。
不插值，不用帧编号推断采样间隔，也不把单帧的缺失时间替换为零。

读取支持 `YYYY-MM-DD HH:MM:SS` 或 `T` 分隔的 ISO 日期时间、
任意长度的十进制小数秒，以及 `Z` 或 `±HH:MM` 时区。
仅有日期、不合法的日历日期、重复或倒序时间会抛出 `ValueError`。
已经提供的部分时间点也要通过格式和顺序校验。
有时区的时间按同一绝对时间基准比较；有时区与无时区不能混合比较。

小数部分使用 `Decimal`，先精确计算日期差，再转双精度秒，
避免 `datetime` 的微秒截断或大绝对时间戳浮点相减损失纳秒信息。
如果转双精度后的两个值已经无法区分，将拒绝该时间轴。
共同验证调用 `time_axis.validate_time_axis`；IMS 层另外执行严格递增检查。

## Weiview 扩展与精确往返

已知时间轴总是输出三个显式命名空间属性：

| 属性 | 值 |
| --- | --- |
| `WeiviewTimeAxisVersion` | 字符串 `1` |
| `WeiviewFrameTimesSeconds` | 完整双精度秒值的 JSON 数组 |
| `WeiviewTimeOrigin` | 原始 ISO 日期时间文本，未知时为空字符串 |

JSON 保留双精度数值的往返精度；不限定为三位或六位小数。
负的首帧相对秒值可以保留，但所有相邻值必须严格递增。
重复时间（包括重复零）、倒序、布尔值、字符串数值、非有限值和长度不符均拒绝。

未知时间轴且原点为空时输出空字典；未知时间轴但原点已知时输出相同的
三个扩展属性，其中秒字段为 JSON `null`，仅用于明确保留未知状态和原点。
这两种情况都不输出标准 `TimePoint*` 日期。

读扩展时要求三个属性完整，版本精确为 `1`，并校验 JSON 类型、数量、
数值有限性、严格顺序及原点。扩展值作为软件内部时间轴直接返回，
保留原始原点文本及其时区。
若同时存在标准时间点，检查所有可用点相对于首个可用点的秒差，
必须与扩展中的相应秒差一致；部分标准字段也不能绕过这个检查。
两套元数据的绝对日期基准可以不同，比较相对差即可。
标准日期与显式未知的扩展时间轴同时出现会作为冲突拒绝。

## 标准日期写出与兼容边界

只有时间轴和原点都已知，才额外输出真正的 `TimePoint1..n`：
每点为原点加该帧相对秒，使用十进制计算，保持亚毫秒及亚微秒信息，
不做毫秒量化。输出采用 `YYYY-MM-DD HH:MM:SS.fraction`，
至少三位小数；更多有效小数位会保留。
有时区的原点先归一到 UTC，再输出不带时区后缀的标准日期字符串；
原时区文本完整保留在 `WeiviewTimeOrigin` 中。
日期加法或 UTC 归一超出公元 1 至 9999 年时，在返回属性前抛出 `ValueError`。

相对时间已知但原点未知时，只写 Weiview 扩展，不伪造 Unix 纪元、
导出日期或其他日历日期。这是本软件的显式相对时间保存约定；
不能据此宣称其他软件会识别相对时间。

**厂商原生应用验收尚未验证。** 官方格式页面给出了毫秒示例和严格顺序，
但本任务没有证据证明 Imaris 原生应用接受超过毫秒的小数位，
识别上述扩展，或将无时区标准字符串解释为 UTC。
本模块的读取能力和本软件精确往返不等同于这些外部兼容性结论。
测试使用实际元数据字符串及一个真实 `S1` 数组解码案例；
本侧车任务遵照 source-only 限制不执行 Python、AST、pytest 或应用运行时，
由父任务执行 RED、GREEN 和集成检查。

## 父任务验证证据（2026-11-03）

已读取并核对
[`format-green.xml`](../results/time-menu-20261103/format-green.xml)：
327 项通过，失败、错误和跳过均为 0，XML 记录耗时 50.176 秒。
其中 IMS 时间侧车 63 项、IMS 写入器 68 项、OME 时间 73 项、
数据读取 45 项、格式转换 44 项、时间轴 34 项。
时间轴用例包含实际 IMS 文件的时间与原点往返，以及相对时间无伪造日期的保存读取。
这些结果支持当前软件读取与写入链路的集成，不构成 Imaris 原生应用界面验收。

另已读取并核对
[`long-axis-green-2.xml`](../results/time-menu-20261103/long-axis-green-2.xml)
及同名日志：1 项通过，失败、错误和跳过均为 0，耗时 0.630 秒；
日志另记 34 项未选择。此项是上述 327 项阶段验证之后的独立检查，
仅覆盖 5000T 相对时间扩展元数据和首次数据块写入时取消。
父任务为 `TimeInfo` 启用 `track_order=True`，并将独占文件流改为
可读写的 `x+b` 后，该检查通过。
这不是完整 5000T 文件导出验收，也不是 RSS 或 FPS 性能基准。

两份失败证据仍保留：`long-axis-red.xml` 记录 HDF5 属性头过大；
`long-axis-green.xml` 实际记录 `io.UnsupportedOperation: read`，
不能因其文件名带有 green 而作为通过证据。

最终已读取并核对
[`regression-final.xml`](../results/time-menu-20261103/regression-final.xml)、
[`regression-final.log`](../results/time-menu-20261103/regression-final.log)
及 [`regression-final-scope.json`](../results/time-menu-20261103/regression-final-scope.json)：
2807 项通过，失败、错误和跳过均为 0；XML 耗时 190.183 秒，
日志总耗时 190.41 秒。scope 记录退出码 0、`source_stable=true`、
`native_gl=false`、`resource_sample_calls=0`。
日志包含 1 条 `record_property` 与 JUnit `xunit2` 格式不兼容的警告，
来自 `test_cpu_only_reuse_performance_evidence`。
该回归未执行原生 OpenGL 验收，也未进行资源采样，不能据此推断 RSS 或 FPS。

此前独立导出检查
[`export-green.xml`](../results/time-menu-20261103/export-green.xml)
确认 84 项通过、失败和错误均为 0，XML 耗时 33.230 秒；
同名日志记录 33.25 秒。
旧的 [`regression.xml`](../results/time-menu-20261103/regression.xml)
仍保留 2804 项通过、2 项失败的证据；两项失败分别是独占创建竞争文件保护、
清理时替换文件保护用例。父任务说明旧测试 spy 仅匹配 `xb`，
在写入器需要 `x+b` 后改为匹配独占创建的 `x` 条件，保护约束保持不变；
上述独立导出检查及最终回归是在此修正后执行的。
各阶段运行有重叠，不将 327、1、84 与 2807 相加作为独立用例总数。

Imaris 原生应用接受性仍待验证；临时产物清理由父任务处理，尚未完成。
