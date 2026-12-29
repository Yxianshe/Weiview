# -*- coding: utf-8 -*-
"""核对科研画廊入口与离线索引发现。

Check online links and local gallery discovery.
"""

from urllib.parse import urlsplit

from weiview.figures import gallery


def test_discover_gallery_offline_and_at_custom_location(tmp_path, monkeypatch):
    monkeypatch.delenv('WEIVIEW_GALLERY_DIR', raising=False)
    monkeypatch.setattr(gallery, '__file__', str(tmp_path / 'app/Weiview/weiview/figures/gallery.py'))
    assert gallery.gallery_links() == gallery.GALLERY_LINKS
    assert all(urlsplit(item.url).scheme == 'https' for item in gallery.GALLERY_LINKS)
    for folder in (tmp_path / '学术绘图画廊', tmp_path / '自定义 #1'):
        folder.mkdir()
        if folder.name != '学术绘图画廊':
            monkeypatch.setenv('WEIVIEW_GALLERY_DIR', str(folder))
        index = folder / 'index.html'
        index.touch()
        assert gallery.gallery_links() == gallery.GALLERY_LINKS
        (folder / 'gallery-local.js').touch()
        local, *online = gallery.gallery_links()
        assert local.url == index.resolve().as_uri()
        assert tuple(online) == gallery.GALLERY_LINKS
