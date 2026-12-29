"""操作说明与快捷入口。In-app guide for image and analysis workflows."""

from PyQt5 import QtCore, QtWidgets

from weiview.app.screen_layout import fit_dialog_size


GETTING_STARTED = """**1 · 先看原图**

打开数据，在“显示”页选择通道，调黑白场、颜色和不透明度。显示调整不改像素。

从主页、图像库或统计页点“三维工作区”，返回上次的三维或切片布局。也可按 Ctrl+1、Ctrl+2、Ctrl+3 直接切换。

在切片上单击定位，拖动平移。底部显示从 1 开始的 XYZ 坐标和通道原值。点场景中的三叶光圈进入 **FLIM模式**，配对后可查看同一体素的强度与寿命。将鼠标停在读数上可查看完整数值。

添加图像时，带叠层的文件夹沿 Z 导入。带时钟的文件夹按同名时间点配对，保留各 TIFF 内的 Z 层。

**2 · 创建对象**

点“创建 / 编辑”，选表面或斑点，设置参数、ROI和时间范围 → **计算预览**。重复计算只更新一份预览。

**3 · 满意后应用**

预览满意点“应用预览”；不满意继续调整或取消。可选择新建，或替换同类型、同通道、同帧的独立对象。

**4 · 管理场景**

树上**勾选控制显示，选择行用于操作**。Ctrl多选、Shift连选；树下可全选、取消选择、删除和撤销上次删除。

**5 · 查看与保存**

选中对象 → “查看 / 筛选统计”。更多编辑和关系分析收在“更多分析与编辑”。**Ctrl+S保存完整项目**；预览不保存。

**视图拉偏了？**

按 **R 重置当前视图**，F适应窗口；每个截面右上都有“重置缩放”。

**只显示选区**

在切片或正交截面点“矩形选区”再拖框，Ctrl+Alt+R 恢复完整范围。ROI、图像编辑、FLIM 遮罩和场景对象删除按操作顺序撤销或重做。快捷键为 Ctrl+Z 和 Ctrl+Y。FLIM 遮罩可在“编辑”菜单清除当前帧。

**助手**

打开 **Agent**（Ctrl+J），问“怎么创建表面”，或让它设置参数、计算预览、应用结果。使用前需要配置可用的模型连接。"""

ANALYSIS = """分析说明
Spots：高斯峰值、可选局部背景/区域球径估计，质量预览筛选；Surfaces：阈值连通域；Cells：距离分水岭；
Filaments：三维骨架、强度寻路、分支编辑与物理半径；Tracks：布朗/恒速关联、候选分裂谱系与细胞标签重叠，支持观察点/连接草稿编辑。没有合并模型，分裂候选需人工核对。
对象页可按实例 ID 编辑、组合过滤、生成掩膜通道；统计表支持全部行、数值排序与筛选导出。
切片编辑支持同一 ID 两个端点之间的跨层插值，可保护其他实例、撤销并检查草稿后应用。
细胞组合入口支持胞质/膜输入、核和多类囊泡、已有组件导入与归属统计。组合是快照，复制组件后可独立编辑。
Filaments 支持胞体、种子、分支、棘突和共享起点寻路。自动骨架默认允许环路，关闭后按物理边长保留每个分量的最小生成树。此选项不修改手绘路径，也无法判断某个环是否有生物学意义。
共定位不自动完成通道配准。反卷积可选高斯 PSF，也可从分析菜单载入实测 PSF。

平场校正：分析菜单选择亮场与可选暗场，计算后同步对照，再应用或导出。参考按索引匹配，单维重复需明确勾选。
图像处理：分析菜单提供XYZ参数、voxel／图像单位、全通道／时间与ROI，先对照再应用；原创建面板F5仍为当前帧／通道即时处理。
平场应用会清除旧分析，Ctrl+Z 仅恢复图像；关闭预览不替换图像。

显示优化
最多同时显示 4 通道；大数据可降采样预览，分析始终使用完整数据。
拖动时降低射线采样密度，释放后恢复；斑点用 GPU 实例绘制。
工作线程读取和计算，OpenGL 渲染在主线程。

项目
项目文件与同名数据、对象文件放在一起；复制整个文件组才能迁移。
截图是渲染图，完整数值数据请使用“导出完整体数据”。

边界
不提供专有分类器/XTension兼容或原版IMS场景写入；追踪分裂为独立候选算法，缺少真实生物谱系准确率真值。
采用公开算法，不能据此推断与专有算法的结果等价。"""

WORKFLOWS = """**导入与配对**

打开一个多页 TIFF 可读取整卷。不同网格的图像可作为独立体积，从场景列表双击切换。只有空间采样匹配的通道才能叠加。

在 **FLIM模式 → 配对** 选择强度和寿命来源。单个文件夹用作 Z 切片序列，两个时间文件夹则按同名 T 帧配对。先核对缺帧，再导入并拖动时间轴。在“色阶”调整寿命范围，在“强度”调整亮度和不透明度，在“深度”设置深度映射。

**切片与测量**

按 Ctrl+2，点右侧 XY、XZ、YZ 切换截面。Ctrl+Shift+R 绘制矩形区域，Esc 取消正在绘制的框，Ctrl+Alt+R 清除已应用的选区。标尺工具测量距离，Ctrl+Shift+I 打开记录。未校准的长度以像素显示。

按 Ctrl+3 查看三个正交截面。宽窗口下可在右下角输入从 1 开始的 X、Y、Z 体素位置。水平轴有物理标定时，比例尺随视图缩放更新。

在切片工具栏或“视图”菜单打开 **ROI 列表**，命名并添加当前范围。可多次框选添加。双击列表中的一个区域，显示和分析都会采用该区域。清除当前 ROI 不会移除列表，列表随每个体积保存。

**处理与复核**

按 Ctrl+Alt+P 选择处理方式和作用范围。对照视图默认共用灰度范围，移动光标可核对同一位置处理前后的数值。

按 Ctrl+4 查看对象统计。点击散点可选中对应行，有空间坐标的对象还会在左侧切片定位。Y 轴选“直方图”查看分布。点击“图像与图表”可收起预览，扩大表格。T 表示从 1 开始的帧号。

表面分割可按空间标定估算细节尺度。请根据预览核实，必要时手动调整。共定位置换检验可输入实测 PSF 半高全宽，按各轴采样间距换算分块尺寸。

**动画**

在关键帧模式记录多个视角后，拖动时间轴上的标记。上下键选择关键帧，左右键移动 1%，按住 Shift 微调 0.1%，Esc 取消拖动。导出前检查小样。

**保存与交换**

Ctrl+S 保存工程。迁移时请连同相邻的像素和对象文件一起复制，尚未加载的外部来源仍需原始文件。

Ctrl+Shift+E 保存当前画面和显示参数。需要原始数值时用 Ctrl+Shift+S 导出完整体积，或用 Ctrl+Alt+E 导出选区。统计图可另存白底 PDF 或 SVG。Ctrl+Shift+G 打开科研画廊。
"""


class GuideDialog(QtWidgets.QDialog):
    """从任一帮助入口查看同一份操作说明，保留主工作区的当前状态。"""

    def __init__(self, host):
        super().__init__(host)
        self.setWindowTitle('维观 · 操作说明')
        self.resize(680, 610)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        layout = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)
        for title, content in [('使用指引', GETTING_STARTED), ('数据与导出', WORKFLOWS),
                               ('分析方法与范围', ANALYSIS)]:
            reader = QtWidgets.QTextBrowser()
            reader.setAccessibleName(title)
            if title == '分析方法与范围':
                reader.setPlainText(content)
            else:
                reader.setMarkdown(content)
            self.tabs.addTab(reader, title)
        buttons = QtWidgets.QHBoxLayout()
        for title, callback in [('快捷工具', host.shortcuts_action.trigger),
                                ('科研画廊', host.gallery_action.trigger),
                                ('Agent', host.open_agent)]:
            button = QtWidgets.QPushButton(title)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        buttons.addStretch()
        close = QtWidgets.QPushButton('关闭')
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        fit_dialog_size(self)
