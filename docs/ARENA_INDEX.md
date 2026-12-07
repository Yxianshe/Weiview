# Arena 文件索引与有限平面预览

实现：`weiview.arena_index`。纯文件 IO 和 NumPy；无 Qt、无磁盘缩略图缓存、无下载、无写回。独立于完整体数据 loader，不调用 `load_dataset` / `load_project`，避免压缩体积被完整展开。

## 接口

```python
scan_library(roots, *, recursive=False, exclude=(), cancel=None)
# {
#   "files": [{"path", "name", "relative", "root", "suffix",
#              "size", "mtime_ns", "kind"}],
#   "errors": [{"path", "error"}]
# }

thumbnail(path, *, max_edge=192, max_plane_bytes=67108864, cancel=None)
# {"rgb": HxWx3 uint8 ndarray, "description": str, "shape": list,
#  "dtype": str, "unit": str, "preview": str}
```

`roots` / `exclude` 接受目录路径列表，也接受单个字符串或 Path。路径展开并转为绝对路径；`exclude` 同时可指定文件。扫描不验证数据像素是否可加载；损坏数据的预览异常由调用者显示。`kind` 仅为 `dataset` / `project`，支持 `.tif/.tiff/.npy/.npz/.ims/.weiview`，扩展名不区分大小写。

文件按绝对路径自然序排列（image2 先于 image10）；重叠 roots 按规范化绝对路径去重。最先访问文件的 root 决定其 `root` 和 `relative`；`relative` 为操作系统相对路径，`mtime_ns` 与 `size` 来自文件 stat。递归默认关闭，不进入符号链接或 Windows junction 子目录。

扫描排除显式 `exclude` 子树、目录名为 `output` / `outputs` 的子树，以及具有 `batch_manifest.json` 的整个目录子树。即使显式传入上述子树内部的 root，也仍然排除；不要求 manifest 能够解析。发现工程后，排除其 JSON `dataset`、`state.objects_file` 引用及常规 `<project>.weiview.npz` / `<project>.objects.npz` 伴随数组；不会排除工程的原始 `source`。工程读取失败时保留工程条目并写入 `errors`。不存在的 root、无权限目录、stat 或工程 JSON 错误均报告具体路径和异常类型，不当成空目录成功。

`cancel` 是无参数布尔回调，扫描边界、格式读取边界、NPZ 每 256 KiB 流读取及显示转换边界检查。取消抛出 `InterruptedError`，不返回冒充完整结果的部分扫描。不可中断单次底层 TIFF/HDF5 解码或系统文件调用，取消在其返回后生效。

## 平面与 metadata

预览读取第一 T/C/Z 的真实 XY 切片，不做最大投影。`rgb` 是灰度复制为三个通道，按图像比例缩至不超过 `max_edge`，不放大；显示样本采用最近点采样和有限值 1/99.7 百分位拉伸，NaN/Inf 显示为黑。常量非零切片显示中灰、零切片显示黑。`description` 包含文件、源 shape/dtype/unit 和选取方法；`preview` 明确索引及所选 TIFF page / IMS level。UI 不应把这个切片标成 MIP。

轴语义与 `data.py` 相同：2D 默认 `YX`，3D 默认 `ZYX`，`QYX/IYX` 视为 `ZYX`，原始 4D/5D 必须有显式 axes。只接受含 XY、无重复轴的 `TCZYX` 子集与实数/bool dtype；不猜 RGB sample 轴或其他未知轴。`shape` 为 NPY/NPZ/TIFF 第一系列的文件原始 shape；IMS 为完整分辨率的 TCZYX shape。不是输出 RGB shape。`dtype` 保留源类型，单位无声明时为 `px`。

| 格式 | 实际读取 | 支持边界 |
| --- | --- | --- |
| NPY | `np.load(mmap_mode='r', allow_pickle=False)`，索引真实 XY view | 支持重排轴与 Fortran mmap；像素读取前检查 XY 字节数。只读相邻 `<完整文件名>.npy.json` 的 axes/unit，例如 `a.npy.json`；不创建或修改 sidecar。 |
| NPZ | ZIP `data.npy` 的 NPY 流头和首个连续 XY 平面 | C order 的末两轴或 Fortran order 的首两轴必须为 XY/YX；否则明确拒绝，绝不为找平面流解压整个体积。仅额外读 `axes.npy` / `unit.npy` 字符串标量。 |
| TIFF | 第一系列首个 scalar 2D page，`page.asarray(maxworkers=1)` | XY 必须位于同一页；支持 metadata XY 转置。拒绝 RGB/sample 轴、单页编码整个 3D 体积、XY 跨页的布局。OME / ImageJ unit 与 loader 相同。 |
| IMS | 可选 h5py，优先最高编号低分辨率 level 的首 T/C/Z 2D hyperslab | 使用 ImageSizeXYZ 去掉 padding；保留 level 0 源 shape。预检完整 chunk 解码字节，不允许大 3D chunk 伪装有限切片；无安全 level 则异常。unit 仅在 loader 要求的 Unit 和全部 ExtMin/ExtMax 属性存在时采用。 |
| Weiview | 解析工程 JSON，读取其 `dataset` 指向的真实像素文件 | 不读 `state.objects_file` 里的对象，不回退 `source`。快照缺失就报错。 |

## 内存约定与限制

`max_plane_bytes` 默认 64 MiB，是被读取/解码的单平面、TIFF 页及其 tile/strip、IMS chunk 的预检上限，不是进程总 RSS 上限。TIFF 还预检整页编码 segment 字节数；压缩噪声数据的编码略大于原像素时可能保守拒绝。HDF5 关闭 raw chunk cache，以免多个大块累积。缩小显示前不会创建 float64 全分辨率平面副本；显示只转换输出采样。额外内存包含所选平面、解码器工作区、ZIP 固定缓冲及与输出尺寸成比例的显示数组。大 shape 的 NPY mmap 虚拟地址空间不等于常驻像素内存；跨步页访问仍有操作系统分页成本。

NPZ 元数据单项上限 64 KiB；NPY 流头支持 v1/v2、上限 16 KiB，明确拒绝其他版本；工程/NPY sidecar JSON 上限 4 MiB。NPZ 校验声明体积不超过 ZIP member size，但只读首平面，不验证未读尾部 CRC/像素完整性；这不是完整数据验证器。IMS 是标准 Imaris HDF5 布局，不安装依赖或外部过滤器；缺少 h5py/codec 时保留具体异常。扫描也不证明一个体积的所有帧/通道都兼容完整 loader。

两个尺寸参数必须为正整数。格式不支持、歧义轴、超限和损坏头抛 `ValueError` 或底层格式异常；不存在的快照保留 `FileNotFoundError`。无 SHA、锁、源文件修改或缓存落盘。

## 验证与证据

仅运行 owner 测试：

```powershell
New-Item -ItemType Directory -Force temp/arena-20261029/index/tmp,temp/arena-20261029/index/pytest-final | Out-Null
$env:TMP=(Resolve-Path temp/arena-20261029/index/tmp).Path
$env:TEMP=$env:TMP
$env:PYTHONDONTWRITEBYTECODE='1'
.venv/Scripts/python.exe -m pytest tests/test_arena_index.py -q -p no:cacheprovider --basetemp=temp/arena-20261029/index/pytest-final
.venv/Scripts/python.exe tools/index-benchmark.py
```

真实文件测试覆盖扫描去重/自然序/排除/错误/链接/取消、只读 axes metadata、NPZ 流读边界、TIFF 页及填充 tile 预检、IMS padding/lowres/chunk、工程快照与不支持布局。`tools/index-benchmark.py` 流式生成逻辑 512 MiB 压缩 NPZ，在独立进程读取 512 KiB 首平面，记录原生峰值 RSS、读取字节数、实际退出码及 size/mtime 未变。正式证据位于 `results/arena-20261029/index-*`；所有测试/基准 scratch 保留在 `temp/arena-20261029/index`，供主任务最终交接。
