# IMS 体数据写入

`weiview.ims_writer.write_ims` 输出标准 HDF5 IMS 的完整 T/C 体数据。本阶段只有标准拼写的 `DataSet/ResolutionLevel 0`，不写旧拼写别名，不生成金字塔、缩略图或专有 Scene/Scene8 对象；不宣称已完成 Imaris 应用程序兼容验收。

```python
from weiview.ims_writer import write_ims

output = write_ims(
    "output.ims", dataset,
    origin_xyz=(0., 0., 0.),
    cancel=None,
    progress=None,
)
```

返回输出的绝对 `Path`。调用者应先准备输出父目录；写入器不创建目录。输入是 `VolumeDataset`：像素 TCZYX，spacing XYZ；`origin_xyz` 为首体素中心，数值使用输入 `dataset.unit`。不更改输入像素、校准、通道名或来源。

## 像素、单位与几何

- 只接受 uint8、uint16、uint32、float32，文件像素为 little-endian；大端输入只做无损字节序规范化。拒绝 bool、有符号整数、uint64、float16/64，不静默改变数值类型。
- float32 必须全部有限。逐块检查所有像素，发现 NaN、+Inf 或 −Inf 即抛 `ValueError`，检查在创建输出文件之前完成。有限值（包括负数、负零、极小/极大 float32）原样保留；直方图计算临时提升到 float64，避免统计范围溢出。
- 单位严格限于 `m/cm/mm/um/µm/μm/nm/pm`，统一换算成 `µm`。px、空值及任意单位在创建输出前拒绝。spacing 和原点均换算，不凭单位名猜测未提供的校准。
- 所有非空尺寸均可写，包括 X、Y、Z 或 T/C 为 1。原点须为三个有限数，spacing 须为三个有限正数。换算后范围必须有限、两端可区分，且 extent/size 须以 `math.isclose` 默认相对精度回到输入步长，否则拒绝，防止巨大原点把步长静默量化。

对每个 XYZ 轴，设输入首中心为 `o`、步长为 `s`、体素数为 `n`，先换算为 µm，再写：

```text
ExtMin = o − s/2
ExtMax = o + (n − 0.5) × s
spacing = (ExtMax − ExtMin) / n
```

例如 TCZYX=(2,3,3,4,5)，spacing=(0.2,0.5,2) µm，首中心=(10,−20,30) µm，则 ExtMin=(9.9,−20.25,29)，ExtMax=(10.9,−18.25,35)。`data.py` 的标准路径读取支持由其 owner 维护；loader 没有返回 origin 字段，本任务未修改该模块。

## HDF5 布局与真实元数据

```text
/
  DataSet/ResolutionLevel 0/TimePoint t/Channel c/
    Data          ZYX，chunked，gzip 3，shuffle，无损
    Histogram     256 个 uint64 计数
  DataSetInfo/
    Image         XYZ、ExtMin/Max、Unit、Noc、NumberOfChannels、Name
    Channel c     Name、显示用白色 BaseColor/Opacity、全 T 真实 ColorRange
    TimeInfo      FileTimePoints、DataSetTimePoints
    ImarisDataSet Creator=Weiview、NumberOfImages=1
    Imaris        ThumbnailMode=thumbnailNone
  Thumbnail       空组，与 thumbnailNone 一致
```

根属性包含 `ImarisDataSet=ImarisDataSet`、`FormatVersion=5.5.0`、`ImarisVersion=5.5.0` 及目录名和数据集数量。每个 T/C 组含真实 `ImageSizeX/Y/Z`、`HistogramMin/Max`。所有文本属性均为一维 `S1` 字节数组，内容为 UTF-8，可由 `data._text` 解码，包括中文和 µ。

`VolumeDataset` 不含采集时间、仪器、波长等字段，所以不写 `RecordingDate`、`TimePointN` 时间戳或假定的显微镜参数；也不冒充由某版本 Imaris 程序创建。`TimeInfo` 如实记录帧数。通道默认白色仅表示显示设置；输入没有名称时使用“通道 1”等显示名，不把它们当成测量信息。

每个 T/C 独立统计真实最小值/最大值，非恒定数据在该闭区间内分 256 个等宽 bin（末 bin 包含最大值）；恒定数据保持 `HistogramMin == HistogramMax == 常量`，全部计数放第 0 bin。每份 Histogram 的和等于该 T/C 的真实体素数，填充体素不参与统计。`ColorRange` 使用同通道所有时间点的真实极值。

## 内存、取消与文件所有权

扫描与写入各遍历输入一次，每次最多取 `min(Z,16) × min(Y,128) × min(X,128)`，float32/uint32 原始块最多 1 MiB，另有块级统计临时数组。不会先复制整卷或整份 TCZYX 数据。

Z 存储尺寸向 chunk 的整数倍补齐，尾部填 0，真实尺寸仍由 `ImageSize*` 指定。这使 Bio-Formats 8.5 的完整 Z chunk 请求不会越过文件数据范围。XY 不补齐。金字塔与缩略图是本阶段明确未实现的功能。

`cancel()` 返回真时抛 `InterruptedError`，扫描/写入块边界均检查。`progress(event)` 接收字典：`stage='ims'`，`phase='scan'/'write'`，零基 `t/c`，`completed/total`，以及单调递增的 `fraction`（0–1，统计两遍工作量）。回调异常照原异常传播，并触发同样的资源释放。最后一次进度回调发生于最终关闭文件前，只有函数正常返回才表示文件已完成。

已有输出（含符号链接）和源路径一律拒绝；使用 `xb` 排他创建应对创建竞争。HDF5 与底层文件句柄在异常/取消后先关闭，再比较文件身份，仅删除仍位于目标路径且属于本调用的部分文件。拒绝重试或创建竞争时不进入清理流程。路径已被其他文件替换时保留替换文件；清理失败会给原异常附加说明，不隐藏原故障。不使用哈希或额外锁文件。

## 独立读取器边界与来源

[官方 IMS 格式说明](https://imaris.oxinst.com/support/imaris-file-format) 是布局、像素类型、文本数组属性、histogram 和 gzip 级别的依据。

[Bio-Formats 8.5.0 ImarisHDFReader 源码](https://github.com/ome/bioformats/blob/v8.5.0/components/formats-gpl/src/loci/formats/in/ImarisHDFReader.java) 中，`parseAttributes` 读取 FileTimePoints、NumberOfChannels、ExtMin/Max 等；`initFile` 用 extent/size 推断物理步长，并未读取 `Image/Unit`，因此本写入器始终规范成 µm。该读取器按 Z chunk 缓存，且 `getSampleData()` 固定请求 1×2×2，`getImageData()` 对宽/高为 1 另有特殊处理。[NetCDFServiceImpl 源码](https://github.com/ome/bioformats/blob/v8.5.0/components/formats-gpl/src/loci/formats/services/NetCDFServiceImpl.java) 会 reduce 单例轴。**因此 XY 单例体数据可被本写入器和本地 loader 正确处理，但 Bio-Formats 8.5 独立像素回读存在读取器限制。** 不通过禁止合法单例输入来掩盖该限制。

父任务实际独立读取发现初版写入器沿用了旧 loader 的错误组名 `Resolution Level 0`，导致 BF `getSampleData()` 返回 null，报 `Unknown pixel type: null`；这不是数据类型或 gzip 故障。修复后仅写 `ResolutionLevel 0`。父任务与对应 owner 负责各读取器“标准优先、旧拼写回退”的兼容；写入器不通过额外 HDF5 硬链接补救读取器。

本 owner 已使用项目固定的 `.runtime/java/jdk-21.0.12.1+1/bin/java.exe` 与 `.runtime/bioformats/8.5.0/bioformats_package.jar`，实际执行 metadata inspect 和全部 T/C 像素转 OME-TIFF 回读；进程均由后端隐藏启动，没有 GUI。未修改运行时或 Bio-Formats 后端，未启动 Imaris。整项目/界面以及 Imaris 应用程序验收仍由父任务负责。

## 回归与数值证据（2026-10-29）

所有运行均使用 `.venv\Scripts\python.exe -B`，禁用 pytest cacheprovider；每次使用 `temp/formats-20261029/ims` 下全新的 basetemp，TMP/TEMP/TMPDIR 同归该 owner，无 GUI/全局 Qt offscreen 环境变更。

初始 RED：60 failed，退出码 1，原因是写入器模块尚不存在。后续独立 BF RED 为 4 failed、62 deselected，退出码 1（`ims-red-03-bf.log`），四种 dtype 均复现 null 类型故障；标准唯一路径要求也先以失败测试确认（`ims-red-04-standard-only.log`）。另有巨大原点导致步长 1 被写为 0.8 的数值回归，修复后在创建文件前拒绝。

最终专项测试 **68 passed、0 failed、0 skipped，退出码 0**，其中 6 个实际启动 BF 8.5：4 种 dtype 的 2T3C 数据、Z=17 的末尾块和 Z=1 的 float32。每例都核对 BF 描述符（形状、dtype、中文名称、nm→µm 校准）和全部像素字节。其余测试覆盖大端无损规范化、完整 T/C、几何/单位、UTF-8 S1、真实直方图、单例、非有限值拒绝、有界读块、取消/故障关闭、排他创建和安全清理。最终详细原始日志见 `ims-final-03-standard.log`；历史 `ims-final-01.log` 和 `ims-final-02-bf.log` 是修复过程证据，不能代表最终标准唯一路径的状态。

最终标准唯一路径的数值证据均以 `results/formats-20261029/ims-standard-` 开头：

- `matrix-u8/u16/u32/f32.ims` 各 2T×3C×3Z×4Y×5X，旁有同名 `-truth.npy`；u32 含 4294967295，f32 含负值与 −0。真值公式见 JSON。
- `metric-nm.ims` 和 `metric-mm.ims` 与 µm 样例具有相同的真实物理几何，各有输入真值数组。
- `numerical-evidence.json` 含每份输入参数、回读形状/间距/范围、每个 T/C 的完整 histogram、首末像素与 float64 求和，以及 BF 的真实描述符和进程记录。6 个样例、36 个 T/C 体积均经过 native 与 BF 实际回读，逐字节相等，最大像素绝对误差 0。
- `numerical.log` 保存生成过程原始输出，生成脚本退出码 0：6 个成功样例，3 类非有限值拒绝且均未创建文件；30 个编译/inspect/convert 进程全部退出 0。`ims-standard-runtime/` 保留逐进程原始日志、退出码和元数据。
- `PR2729-0.ims` 是从父任务保留的 RED 文件读取真实像素后，在新目标重新导出的样例。确认是 TCZYX=(2,2,3,64,64)、uint8；BF 全部 4 个 T/C 体积逐字节相等、间距相等，5 个子进程均退出 0。`parent-sample.json/.log` 保存证据，脚本退出码 0；原 RED 文件大小和 mtime 不变。

历史 `ims-matrix-*`、`ims-metric-*`、`ims-numerical-*` 是最初仅做 native 回读的失败布局证据；`ims-bf85-*` 是中间硬链接诊断方案的证据，都按用户要求保留，不作为最终输出样例。父任务保留的 `interop-ims/PR2729-0.ims` 原始 RED 文件未被本任务改写。

按任务要求，scratch 和测试输出全部保留于 `temp/formats-20261029/ims`，由父任务统一清理；本 owner 未修改根目录或共享文档/清理队列。
