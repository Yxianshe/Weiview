# 维观 · Weiview

Weiview 是用于显微图像的桌面工作站，支持三维体渲染、正交切片、荧光寿命（FLIM）伪彩显示和定量分析。

Weiview is a desktop workstation for volumetric microscopy, with 3D rendering, orthogonal slices, fluorescence lifetime visualization, and quantitative analysis.

## 功能

- 浏览多通道和时间序列体数据，联动查看三维体渲染与 XY、XZ、YZ 切片。
- 将配对的荧光强度与寿命数据用于 FLIM 伪彩显示，设置寿命色阶、强度阈值和空间标定。
- 创建和编辑表面、斑点与丝状结构，测量对象、查看统计，分析追踪和共定位。
- 导入 TIFF／OME-TIFF、NumPy 数据及受支持的 IMS 文件，保存工程并导出统计表、图像和动画。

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
