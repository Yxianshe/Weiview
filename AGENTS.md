# 调试窗口

用户工作时，自动调试必须置底且不抢焦点。常规 GUI 测试与验收工具在创建窗口前调用 `weiview.app.debug_windows.enable_background_debug(app)`；禁止为截图主动调用 `raise_()` / `activateWindow()`，不移动系统鼠标。

后台截图只捕获本软件自己的 Qt 控件；原生 OpenGL 画面单独导出并记录截图范围，不能截取被其他应用遮挡的桌面像素。确需前台人工交互时，只有用户明确要求后才使用 `WEIVIEW_FOREGROUND_DEBUG=1`。不要自行开启该选项。

验证截图时直接读取图像数据，在 Codex 内联查看。禁止通过系统文件关联打开图片，包括 WPS 看图。

该行为只用于自动测试/调试。用户正常通过快捷方式启动的软件保持普通窗口行为。

GUI pytest 必须在收集测试前调用 `tools.check_settings.isolate_preferences`，把 Weiview INI 放在本次任务 `temp` 目录；不能仅依赖个别测试夹具隔离设置。Qt控件测试不应写入用户的窗口位置、主题或图像库偏好。普通软件启动继续使用正常用户设置。
