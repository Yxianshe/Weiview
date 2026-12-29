# 维观 · Weiview

## 0.102.1 · 逐帧核对三维动画的颜色

打开「动画」，在[导出设置](docs/Weiview-0.102.1-animation.png)中选择 MP4。兼容播放沿用 4:2:0，高保真 4:4:4 减少了细节压缩，RGB 无损保留编码前的每个 8 位 RGB 像素。RGB 无损文件较大，需带 libx264rgb 的 FFmpeg 和支持该格式的播放器。存档原始强度或寿命数据请保存项目或 TIFF。

暂停在指定帧，点击「查看导出小样 → 对比已导出视频」，可从成片读取同一帧。窗口按输出原尺寸显示当前帧的逐通道平均绝对差和最大差。请使用相同视角、输出尺寸和帧数的成片。

使用公开 cells3d 样例导出了两段 180 帧的 RGB 无损动画。点击查看第 109 帧的[细胞柔光](docs/Weiview-0.102.1-cells-109.png)和 [FLIM 伪彩](docs/Weiview-0.102.1-flim-109.png)实测对比。FLIM 使用合成寿命，供检查渲染和颜色编码。

## 0.102.0 · 同一视角比较四种体渲染

在三维工作区的「显示 → 三维渲染 → 体渲染预设」里点击「四图对比」。四幅图使用同一相机、时间点和裁剪范围。点选一幅可以继续微调，点击「应用」保存到场景，取消会恢复打开窗口时的画面。

![维观四图对比窗口，使用公开 cells3d 数据与青绿、琥珀配色](docs/Weiview-0.102.0-modes.png)

- **MIP** 用于找亮信号。先取沿视线的强度峰值，再映射亮度。此模式不使用显示平滑或远处衰减。
- **透明观察** 用于看内部结构。降低体密度可减轻前层遮挡。手动编辑的通道不透明度曲线优先。
- **细胞柔光和柔和阴影** 可调[信号、细节与配色](docs/Weiview-0.102.0-signal.png)，也可以单独调整[主光、补光和阴影](docs/Weiview-0.102.0-light.png)。显示平滑的 σ 以原图最小体素间距为单位，各轴按物理间距换算。查看细小亮点或比较不同深度的信号时，建议关闭显示平滑与远处衰减。

新导入的普通体数据使用黑色背景和较轻的显示增强。对照同一份数据的[先前光照模式](docs/Weiview-0.102.0-light-before.png)和[新版光照模式](docs/Weiview-0.102.0-light-after.png)，两张均使用默认相机和原通道配色。旧项目保留原显示参数。体渲染增强不改原始体素、测量数据和 FLIM 的强度与寿命配对。

## 0.101.3 · 图像处理、动画与 FLIM 控件

- [图像处理](docs/Weiview-0.101.3-process.png) 按方法显示图标。对比窗口的 XYZ 与切片滑条均从 1 开始，悬停可查数组索引和原值。
- [三维动画](docs/Weiview-0.101.3-animation.png) 在关键帧列表中显示相机方向。时间轴两侧可跳到首末帧或逐帧查看。暂停后可保留当前镜头或恢复原场景。
- [FLIM 工作区](docs/Weiview-0.101.3-flim.png) 的配对、色阶、强度和深度页采用同一套图标。「更多」按当前数据状态开放投影、色阶和导出操作。图中寿命值为合成示例，仅演示界面。

![公开 cells3d 数据的高斯平滑前后对比与信号剖面](docs/Weiview-0.101.3-comparison.png)

## 0.101.2 · 工作区图标与切片读数

- 应用图标沿用原来的立方体。工具栏用柱形图表示统计视图，散点图表示 Vantage。场景中的三叶光圈打开 FLIM 模式。三维视图右侧的立方体会标出 XY、XZ 和 YZ 视角对应的面。
- 单击切片定位，拖动平移。底部显示从 1 开始的 XYZ 坐标及通道原值。FLIM 配对后可查看同一体素的强度和寿命，悬停查看完整读数。切片显示时强度只调制一次亮度。
- 图像库从可随机读取的 TIFF、NPY 和 IMS 体数据中选取中间层预览。统计表选中对象后，即使散点图已抽样，也会标记该对象的有效坐标。

下图为公开 cells3d 样本的正交截面。点击 [FLIM 添加数据菜单](docs/Weiview-0.101.2-flim-import.png) 查看两种文件夹入口。叠层图标表示沿 Z 导入，时钟图标表示按同名时间点配对。

![工作区控件与正交截面体素读数](docs/Weiview-0.101.2-orthogonal.png)

## 0.101.1 · 从图像到对象统计

- 主页可直接打开图像、工程或最近记录。[查看主页](docs/Weiview-0.101.1-home.png)
- 按 Ctrl+3 打开正交截面。在主图上点选，或在右下角输入 X、Y、Z，三个截面同步定位。有空间标定时，比例尺随缩放更新。
- 按 Ctrl+4 查看统计。点散点图中的对象，核对下方数据行和左侧切片。将 Y 轴切换为“直方图”可查看分布。
- FLIM 模式分为配对、色阶、强度和深度。图像处理可同步对照原图与结果，动画可按帧号检查导出小样。

以下截图使用公开的双通道 cells3d 样本。图中的斑点用于演示联动操作。

![正交截面与通道显示](docs/Weiview-0.101.1-orthogonal.png)

![统计图选择对象后同步定位到切片与表格](docs/Weiview-0.101.1-statistics.png)

## 0.101.0 · 显微图像与三维分析

- 主页可从最近的预览继续工作。按 Ctrl+Shift+P 搜索命令，F1 打开操作指南。Ctrl+0 返回主页，Ctrl+1 至 Ctrl+5 分别切换到三维、切片、正交截面、统计和图像库。
- 切片中按 Ctrl+Shift+R 框选，打开“ROI 列表”保存命名范围。双击切换当前区域，Ctrl+Alt+R 恢复全图并保留列表。选区随体积保存，重采样时同步映射。
- 表面分割可按标定估算细节，自动骨架可选择是否成环。共定位支持用实测 PSF 半高全宽估算置换分块。参数建议需要结合数据复核。
- 图像库可从工程创建统计图。Vantage 支持白底 PDF 和 SVG，动画关键帧支持拖动与键盘微调。
- Ctrl+Shift+G 浏览科研画廊入口。可将 WEIVIEW_GALLERY_DIR 指向包含 index.html 和 gallery-local.js 的本机画廊目录。外部链接由用户点击打开。

![维观 0.101.0 使用 cells3d 双通道样本查看局部切片](docs/Weiview-0.101.0.png)

## 0.100.20 · FLIM 近景

FLIM MIP 在近景柔化体素间的不透明度过渡。最亮体素仍按原始强度选取，寿命颜色取自同一体素。三维预览与动画导出使用同一渲染流程。

Weiview 是用于显微图像的桌面工作站，支持三维体渲染、正交切片、荧光寿命（FLIM）伪彩显示和定量分析。

Weiview is a desktop workstation for volumetric microscopy, with 3D rendering, orthogonal slices, fluorescence lifetime visualization, and quantitative analysis.

## 功能

- 浏览多通道和时间序列体数据，联动查看三维体渲染与 XY、XZ、YZ 切片。
- 将配对的荧光强度与寿命数据用于 FLIM 伪彩显示，设置寿命色阶、强度阈值和空间标定。
- 创建和编辑表面、斑点与丝状结构，测量对象、查看统计，分析追踪和共定位。
- 导入 TIFF／OME-TIFF、NumPy 数据及受支持的 IMS 文件，保存工程并导出统计表、图像和动画。

## 界面与操作优化计划

按使用流程逐轮交付，合并后记录版本。待办项以真实的操作路径验收。

| # | 改进 | 验收 | 进度 |
| --- | --- | --- | --- |
| 1 | 多数据合并采用实际采样轴的标定 | 单层 XY 等价可合并；三维标定冲突指出轴、单位或间距 | 0.100.10 |
| 2 | 批量打开提供逐文件导入反馈 | 兼容数据进入叠加场景，不匹配的数据可从列表单独打开，能查看具体原因 | 0.100.11 |
| 3 | FLIM 时间文件夹配对预检 | 按同名 T 帧预览匹配和缺帧，发现重名时指出文件，再确认沿时间轴导入 | 0.100.12 |
| 4 | 场景体积切换与移除 | 同名体积显示可区分的来源，Enter 切换，移除后选中当前体积 | 0.100.13 |
| 5 | 切片 ROI 操作 | 重画时三个截面显示当前选区，Esc 取消草稿，清除后可撤销 | 0.100.14 |
| 6 | FLIM 渲染参数对比 | 同一视角切换预设前后的强度范围、寿命色阶、Gamma、不透明度和三维方式 | 0.100.15 |
| 7 | 最近打开与预览 | 提示来源类型，缩略图生成失败时保留记录，仍可打开原数据 | 0.100.16 |
| 8 | 快照输出预览 | 保存前可检查比例尺、寿命色条、透明背景和输出尺寸 | 0.100.17 |
| 9 | 动画导出核对 | 在小样中打开成片的同一帧；用同一尺寸校验第 109 帧 | 0.100.18 |
| 10 | 工程保存与恢复 | 切换已打开的工程时可保存、放弃或取消，保存成功后再打开目标工程 | 0.100.19 |

## 在 Windows 上运行

安装 Python 3.13 和支持 OpenGL 的显卡驱动。在 PowerShell 中运行：

```powershell
git clone https://github.com/Yxianshe/Weiview.git
cd Weiview
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m weiview --sample
```

`--sample` 打开内置细胞数据的快速示例。完整体数据位于 [`samples/cells3d.ome.tif`](samples/cells3d.ome.tif)，可通过界面的「文件」菜单打开。去掉 `--sample` 可以进入普通启动界面。

MP4／AVI 导出需要在 `PATH` 中安装 FFmpeg。部分厂商格式可通过 Java 与 Bio-Formats 读取。安装和配置见 [Bio-Formats 后端](docs/BIOFORMATS_BACKEND.md)。

## 许可与数据来源

Weiview 源码采用 [GNU GPL v3](LICENSE)。Lucide 图标、Fluent 2 设计令牌和 Catppuccin 主题资源分别保留其 [ISC](weiview/icons/LICENSE)、[MIT](weiview/theme_resources/LICENSE) 和 [MIT](resources/themes/Catppuccin-MIT.txt) 许可。

`cells3d` 由 Allen Institute for Cell Science 提供，经 scikit-image 分发。完整数据与降采样示例沿用 CC0。上游的数据说明和许可链接见 [样本元数据](samples/cells3d.json)。
