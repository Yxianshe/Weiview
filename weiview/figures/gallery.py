# -*- coding: utf-8 -*-
"""发现本机学术绘图画廊，提供科研软件官方示例入口。

Discover the local gallery and list scientific software examples.
"""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class GalleryLink:
    title: str
    description: str
    url: str


GALLERY_LINKS = (
    GalleryLink(
        'OMERO.figure · 显微组图', '查看多通道对照、同步色阶、ROI 和比例尺示例。',
        'https://omero-guides.readthedocs.io/projects/figure/en/latest/omero_figure.html',
    ),
    GalleryLink(
        'napari · 图像分析', '查看多维图像、分割标注和选区导出示例。',
        'https://napari.org/stable/gallery.html',
    ),
    GalleryLink(
        'Matplotlib · 科研绘图', '查找图像排版、色条和定量图的示例代码。',
        'https://matplotlib.org/stable/gallery/index.html',
    ),
    GalleryLink(
        'seaborn · 统计图', '比较数据分布、变量关系和分组呈现方式。',
        'https://seaborn.pydata.org/examples/index.html',
    ),
)


def gallery_links() -> tuple[GalleryLink, ...]:
    """查找已安装的学术绘图画廊，不启动服务或访问网络。

    输入：可选环境变量 WEIVIEW_GALLERY_DIR 指向包含离线首页与索引的目录。
    输出：已发现的本机画廊排在在线示例之前，打开链接由调用方负责。
    """
    configured = os.environ.get('WEIVIEW_GALLERY_DIR')
    if configured:
        folders = [Path(configured).expanduser()]
    else:
        app_dir = Path(__file__).resolve().parents[2]
        folders = [
            parent / name
            for parent in (app_dir.parent, app_dir.parent.parent)
            for name in ('学术绘图画廊', 'academic-figure')
        ]
    for folder in folders:
        index = folder / 'index.html'
        if index.is_file() and (folder / 'gallery-local.js').is_file():
            local = GalleryLink('学术绘图画廊 · 本机', '浏览本机保存的科研图例和模板。', index.resolve().as_uri())
            return (local, *GALLERY_LINKS)
    return GALLERY_LINKS
