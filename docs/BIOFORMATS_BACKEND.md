# 本地 Bio-Formats 后端

本模块通过本地 Java 子进程使用官方 Bio-Formats 8.5.0。Python 导入无需 Java，也不导入 Qt。后端不下载运行时、不修改配置、不执行升级检查，不启动 GUI 或 shell。Windows 子进程使用 `CREATE_NO_WINDOW`；只终止自己创建的进程。

## 运行时与接口

默认仅检查项目内 `.runtime/java/bin/java.exe`、`.runtime/java/<jdk>/bin/java.exe`（以及对应无扩展名路径），随后查询 PATH 中的 `java`。JAR 默认位置为 `.runtime/bioformats/8.5.0/bioformats_package.jar`。不遍历其他磁盘或系统安装目录。

`java_path` 必须指向 Java 可执行文件，`jar_path` 必须指向 JAR 文件。显式指定的路径无效时直接报告，不偷偷回退。元数据桥使用 Java 同目录下的 `javac`；推荐完整 Java 21 JDK。只含 JRE、缺少 `javac` 时返回明确错误。两项路径是仅有的运行时配置参数。

```python
from weiview.bioformats_backend import (
    runtime_status, inspect_bioformats, convert_bioformats,
)

status = runtime_status(java_path=None, jar_path=None)
rows = inspect_bioformats(input_path, workdir,
                         java_path=None, jar_path=None, cancel=None)
output = convert_bioformats(input_path, 0, output_path, workdir,
                           java_path=None, jar_path=None,
                           cancel=None, progress=None)
```

`runtime_status` 返回 `available, java_path, jar_path, message`。它检查路径存在性，不启动程序；`available=True` 不代表指定文件已通过运行验证。实际元数据桥核对 Bio-Formats 版本必须为 8.5.0。

编译结果仅缓存在调用者 `workdir/bioformats-bridge/classes`，`signature.json` 保存 Java 源码、JAR、java、javac 各自的绝对路径、大小及 mtime。签名相同且 class 存在时直接复用；任一签名变化则重新编译。不同 workdir 不共享缓存；**同一 workdir 须由调用者串行使用，不支持并发调用**。无锁、无文件哈希。每次实际检查仍有新的运行目录及独立日志，只有实际编译才产生该次 `compile.log`。

`cancel` 为无参数布尔回调。`progress` 为 `(done, total, message)` 回调；当前转换仅发送开始 `(0,1,...)` 和结束 `(1,1,...)`，不宣称按像素统计的中间进度。建议把检查和转换放在后台工作线程运行。

## 序列、通道与校准

描述符包含固定字段 `index,name,axes,shape,shape_tczyx,dtype,spacing,unit,channel_names,warnings`，全部可 JSON 序列化。`axes="TCZYX"`，两种 shape 均采用同一完整五维形状，C 包含 RGB 样本。dtype 使用 NumPy 名称，如 `uint16`、`float32`。

元数据桥在打开文件前设置 `ImageReader.setFlattenedResolutions(false)`；逐序列显式选择 resolution 0。`resolution_count` 报告子分辨率数量，金字塔子层不计为独立序列。读取器在成功或异常路径均关闭。

额外字段：

- `used_files`：读取器 `getSeriesUsedFiles(false)` 报告的当前序列文件。
- `dataset_used_files`：读取器 `getUsedFiles(false)` 报告的整个数据集文件。
- `rgb_samples,effective_channels,is_rgb,is_interleaved,dimension_order`：读取器报告的样本、通道和存储信息。`effective_channels * rgb_samples == shape_tczyx[1]`；通道名按有效通道逐一展开样本后缀。
- `calibration_complete`：具有有限、正值且可换算为 µm 的 XY 间距，并且 `sizeZ>1` 时也具有 Z 间距，才为真。通用 TIFF 使用下述源头声明规则，厂商专用读取器采用读取器报告。
- `physical_size_um`：XYZ 已知物理长度，未知或非度量长度为 JSON `null`，不填补缺失数据。
- `reader_class,calibration_source`：实际读取器类名及校准来源（`source_tiff_header` 或 `bioformats_reader`）。
- `reader_physical_size_um`：仅在通用 TIFF 校准复核时提供，保留读取器复核前的报告值；可能含默认/推断数值，不能直接用于物理校准门禁。
- `backend,bioformats_version,format,resolution`：后端标识、版本、读取器格式和当前分辨率。

校准完整时 `unit="µm"`，`spacing` 为 XYZ µm 值。二维图像允许只有 XY 校准；若缺 Z，`spacing[2]=1` 仅为单层占位，并明确写入警告，`physical_size_um[2]` 仍为 `null`。所需校准不完整时 `unit="px"`、`spacing=[1,1,1]`、`calibration_complete=False` 并警告，已知长度仍保留。IMS 预检查可据此拒绝未完整校准的三维输入。

桥通过 `ImageReader.getReader().getClass().getName()` 报告实际读取器。仅对精确类名 `loci.formats.in.TiffReader`、其通用代理 `loci.formats.in.TiffDelegateReader` 和 `loci.formats.in.OMETiffReader` 以源 TIFF 头信息复核校准。8.5.0 的普通/ImageJ TIFF 实际选中 TiffDelegateReader，其本地实现为 TiffReader；不按所有 TIFF 基类或文件扩展名一刀切。复用原生 `_tiff_metadata` 的 OME/ImageJ 逐轴声明，再统一为 µm；普通 TIFF 的 XY 长度还可来自明确的英寸/厘米 `ResolutionUnit` 和有效 X/YResolution。OME 声明 PhysicalSize 时，省略的 Unit 按 OME 规范默认 µm；未声明尺寸的轴仍为未知。ImageJ 必须声明度量单位和相应分辨率/Z spacing。

无 OME/ImageJ 物理声明且 `ResolutionUnit=NONE` 的普通 TIFF，即使 Bio-Formats 给出 `[1,1,null] µm`，公开字段仍为 `physical_size_um=[null,null,null]`、`unit="px"`、`calibration_complete=False` 并警告。`reader_physical_size_um` 保留那组默认值。现有工作流因此在写出前拒绝 IMS；不能只添加警告却继续放行。

LSM 等厂商专用 TIFF 读取器以及其他厂商格式不套用通用 TIFF 校准覆盖规则，以免丢弃原生头解析器不认识的专用标记；它们保留 `calibration_source="bioformats_reader"`。该分支的长度与布尔值只描述读取器报告，可能包含读取器推断，本模块不独立验证仪器校准或宣称其准确性。通用 TIFF 的“已声明”也不等于已独立验证仪器测量准确性。

## 转换及失败记录

转换先检查序列索引及伴随输入文件，再运行官方 `loci.formats.tools.ImageConverter`，固定使用 `-no-upgrade -noflat -series <index> -nooverwrite -nolookup -bigtiff`。不选择单个 T/C/Z，不做自动缩放、调色板展开或 dtype 转换。CLI 在 `-noflat` 模式下可保留所选逻辑序列的子分辨率；上层加载应使用 resolution 0。

输出只接受 `.ome.tif` / `.ome.tiff`。拒绝已有输出、输入本身、已知伴随输入路径及 Bio-Formats 的 `%` 输出模板；不覆盖源文件。成功返回绝对 `Path`。取消抛出 `InterruptedError`，超时抛出 `TimeoutError`，Java 非零退出抛出包含退出码、日志位置和原始诊断尾部的 `RuntimeError`；启动失败和文件权限错误保留实际异常。

检查和转换明确使用 `-Xmx1024m`，javac 使用 `-J-Xmx256m`。这是 Java **堆**上限，不是整个进程 RSS 上限；JVM 自身、直接缓冲及本地库仍可能额外占用内存。超过堆上限的读取器错误按真实 Java 诊断报告，不自动提高上限。

默认编译/检查超时各 120 秒，转换 3600 秒；取消检查间隔约 50 毫秒。超时或取消后终止并回收本次进程，不查询或终止其他 Java 进程。合并 stdout/stderr 并持续排空，仅保存最后 1 MiB 原始字节；发生截断时加中文标记。日志不经重新编码，查看异常编码时可使用替换解码。

每次调用保留独立目录，包含 `compile.log` / `inspect.log` / `convert.log`、相应 `*.process.json`（实际参数、PID、状态、退出码、耗时、截断字节数）。检查的 `metadata.reader.json` 保留 Java 读取器原始报告，`metadata.json` 保存校准复核后的公开描述符。失败或取消可能留下不完整输出；本模块不自动删除，由调用者统一管理清理。调用方应把 `workdir` 放在分析输出根目录的 `temp` 中。

## 验证范围与官方依据

所属回归测试在完整 Java 21 + 官方 8.5.0 JAR 上运行，包含两个不同形状/通道名/校准的 OME 序列、全部 T/C 的 u8/u16/u32/f32 精确像素、平面/交错 RGB、双文件 OME 引用、金字塔子层、缺失校准、二维 XY 校准、真实损坏文件诊断及进程取消/超时。P1 回归以真实无单位 RGB TIFF 证明先前会被误标 µm 并错误允许 IMS，修复后改为 px 并拒绝 IMS；明确度量 TIFF、OME（含默认 µm 单位）和 ImageJ 的完整校准仍允许 IMS 并核对像素/间距，三维缺 Z 或 ImageJ 缺单位继续拒绝。它们证明所构造 TIFF/OME-TIFF 案例的行为，不代表所有厂商格式已验证。厂商样例由主任务单独验证。

官方依据：[Bio-Formats 8.5.0 Java 文档](https://bio-formats.readthedocs.io/en/v8.5.0/developers/java-library.html)、[IFormatReader 8.5.0 源码](https://github.com/ome/bioformats/blob/v8.5.0/components/formats-api/src/loci/formats/IFormatReader.java)、[ImageConverter 8.5.0 源码](https://github.com/ome/bioformats/blob/v8.5.0/components/bio-formats-tools/src/loci/formats/tools/ImageConverter.java)、[命令行升级检查源码](https://github.com/ome/bioformats/blob/v8.5.0/components/bio-formats-tools/src/loci/formats/tools/CommandLineTools.java)。
