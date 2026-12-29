"""Scalar display controls hosted beside the existing scene and animation canvas."""
from copy import deepcopy
from PyQt5 import QtCore,QtWidgets
from weiview.app.widgets import icon, note, action_button


class _SharedCanvas(QtWidgets.QWidget):
    """Nonvisual dialog port; the main VTK widget keeps its original parent."""
    def __init__(self,pane):
        super().__init__();self.pane=pane

    def set_display(self,result,*,reset=False):
        self.pane.present(result,reset=reset)

    def close_renderer(self):pass
    def fit(self,*a,**k):return self.pane.host.view.fit(*a,**k)
    def orient(self,*a):return self.pane.host.view.orient(*a)
    def capture(self):return self.pane.host.view.capture()
    def set_colorbar_visible(self,visible):
        self.pane.host.colorbar_toggle.setChecked(visible)
    def zoom(self,factor):
        v=self.pane.host.view;v.navigation.stop();camera=v.renderer.GetActiveCamera()
        if camera.GetParallelProjection():camera.SetParallelScale(camera.GetParallelScale()/factor)
        else:camera.Dolly(factor)
        v.renderer.ResetCameraClippingRange();v.request_render()


class ScalarWorkspace(QtWidgets.QWidget):
    def __init__(self,host):
        super().__init__(host);self.host=host;self._presenting=False;self._projection_window=None;self._has_presented=False;self._source_key=None;self.source_info=None;self.preserve_camera=False
        self.frame=host.current_frame;self.channel=max(0,host.channel_combo.currentIndex())
        from weiview.scalar.lifetime_dialog import LifetimeDialog
        self.controller=LifetimeDialog(host.dataset,self,frame=self.frame,channel=self.channel,view=_SharedCanvas(self))
        d=self.controller;d.setWindowFlags(QtCore.Qt.Widget);d.hide()
        self._queued_frame_preview=None;self._active_frame_preview=None
        d.jobFinished.connect(self._finish_frame_preview)
        host.view.scalarGridChanged.connect(d.show_render_grid)
        d.host_busy=lambda:host.busy
        d.lifetime_roi=lambda:tuple(host.view.roi.bounds) if self.matches() and host.clip_enabled else None
        d.prepare_display=self.prepare_display
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(8,5,8,5);layout.setSpacing(4)
        self.enabled=QtWidgets.QCheckBox('FLIM模式');self.enabled.setChecked(True)
        self.enabled.setToolTip('在主三维画布上用数值着色；关闭后恢复原始强度通道。')
        header=QtWidgets.QHBoxLayout();header.addWidget(self.enabled)
        self.mask_button=action_button('区域遮罩…', 'roi')
        self.mask_button.setProperty('compact', True)
        self.mask_button.setEnabled(False)
        self.mask_button.setToolTip('圈出要隐藏的区域。清除当前帧遮罩可在“编辑”菜单操作。')
        self.mask_button.clicked.connect(self.open_region_mask)
        self.scope = note(f'C {self.channel+1} · T {self.frame+1}')
        self.scope.setWordWrap(False)
        self.scope.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.scope.setAlignment(QtCore.Qt.AlignCenter)
        header.addWidget(self.scope, 1)
        header.addWidget(self.mask_button)
        layout.addLayout(header)
        layout.addWidget(d.split.widget(0).takeWidget(),1)
        d.settings_widget.layout().setContentsMargins(0,0,0,0)
        d.status.setMaximumHeight(d.status.fontMetrics().height()*2);layout.addWidget(d.status)
        actions=QtWidgets.QHBoxLayout();layout.addLayout(actions)
        self.save_button=action_button('保存…', 'save', role='primary')
        self.save_button.clicked.connect(self.open_save)
        actions.addWidget(d.live_preview);actions.addWidget(self.save_button,1)
        self.more_button=QtWidgets.QToolButton();self.more_button.setIcon(icon('settings-2'));self.more_button.setText('更多')
        self.more_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon);self.more_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.more_button.setStyleSheet('QToolButton::menu-indicator { image: none; width: 0px; }')
        menu=QtWidgets.QMenu(self.more_button)
        self.projection_action=menu.addAction(icon('view-xy'), 'XY 数值投影…', self.show_projection)
        menu.addSeparator()
        copy_scale=menu.addAction(icon('copy'), '复制寿命色阶', self.copy_lifetime_scale)
        paste_scale=menu.addAction(icon('clipboard-paste'), '应用已复制的色阶', self.paste_lifetime_scale)
        menu.addSeparator()
        commands = []
        for button, symbol in ((d.apply_button, 'refresh-cw'), (d.load_button, 'folder-open'),
                               (d.numeric_button, 'file-chart-column'), (d.export_button, 'file-down')):
            commands.append((menu.addAction(icon(symbol), button.text(), button.click), button))
            button.hide()

        def update_actions():
            idle = not d.running and not host.busy
            ready = d.data is not None and idle
            self.projection_action.setEnabled(idle and d.result is not None)
            copy_scale.setEnabled(ready)
            paste_scale.setEnabled(ready and getattr(host, '_copied_flim_scale', None) is not None)
            for action, button in commands:
                action.setEnabled(idle and button.isEnabled())

        menu.aboutToShow.connect(update_actions)
        d.save_button.hide()
        self.more_button.setMenu(menu);actions.addWidget(self.more_button)
        self.enabled.toggled.connect(self._enabled_changed)
        host.view.scalar_transfer=self.apply_channels
        d.load_button.clicked.disconnect()
        d.load_button.clicked.connect(self.open_settings)
        host.colorbar_toggle.toggled.connect(self._legend_changed)
        d.pairChanged.connect(self.refresh_sources)
        d.pairChanged.connect(lambda:host.edit_history.forget_masks(self))
        from weiview.scalar.scalar_sources import install_sources
        install_sources(self)
        tabs=d.settings_tabs
        tabs.setObjectName('FlimSettingsTabs');tabs.setMinimumHeight(80)
        tabs.tabBar().setExpanding(True)
        for index in range(tabs.count()):
            page, title, glyph = tabs.widget(index), tabs.tabText(index), tabs.tabIcon(index)
            scroll=QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True);scroll.setFrameShape(scroll.NoFrame)
            for widget in (scroll,scroll.viewport(),page):widget.setObjectName('FlimSettingsSurface')
            tabs.removeTab(index);scroll.setWidget(page);tabs.insertTab(index,scroll,glyph,title)
        tabs.setCurrentIndex(0)
        host.sections.scalar_provider=self

    def source_metadata(self,config=None):
        d=self.controller
        if d.data is None:return None
        c=config or (d.result['config'] if d.result is not None else d.pair_config)
        return dict(name=c['value_name'],unit=c['value_unit'],brightness_rgb=c['brightness_rgb'],
            intensity_source=d.data['intensity_source'],value_source=d.data['lifetime_source'],
            shape=tuple(d.data['intensity'].shape),spacing=tuple(d.data['spacing']),spatial_unit=d.data['unit'])

    def copy_lifetime_scale(self):
        d = self.controller
        try:
            config = d.parameters()
        except ValueError as error:
            d.status.setText(str(error))
            return
        self.host._copied_flim_scale = {key:config[key] for key in ('lifetime_range','palette','reverse','value_unit')}
        self.host.statusBar().showMessage('已复制寿命范围和色表。', 4500)

    def paste_lifetime_scale(self):
        d = self.controller
        scale = self.host._copied_flim_scale
        if scale['value_unit'] != d.value_unit.text().strip():
            d.status.setText('寿命单位不同，请先统一单位。')
            return
        d._loading = True
        try:
            for field, value in zip((d.lifetime_low, d.lifetime_high), scale['lifetime_range']):
                d._set_number(field, value)
            d.palette.setCurrentIndex(d.palette.findData(scale['palette']))
            d.reverse.setChecked(scale['reverse'])
        finally:
            d._loading = False
        d._commit_edit()

    def refresh_sources(self,config=None):
        info=self.source_metadata(config)
        self.mask_button.setEnabled(info is not None)
        self.host.edit_history.refresh()
        if info is None:
            self._source_key=None;self.source_info=None
            self.scope.setText('未配对')
            self.scope.setToolTip('')
            self.sources_panel.show_applied_sources(None,None)
            return
        series=self.controller.data.get('time_series')
        self.scope.setText(f'C {self.channel+1} · T {self.frame+1}'+
                           (f" · {series['names'][self.frame]}" if series else ''))
        self.scope.setToolTip(self.scope.text())
        key=(tuple(info.items()),id(series) if series else self.frame,self.channel,self.controller.data.get('value_entry_id'))
        if key==self._source_key:
            node=getattr(self.host,'scalar_tree_item',None)
            if node is not None:
                with QtCore.QSignalBlocker(self.host.tree):node.setCheckState(0,QtCore.Qt.Checked if self.enabled.isChecked() else QtCore.Qt.Unchecked)
            return
        self._source_key=key;self.source_info=info
        names=list(self.host.dataset.channel_names) or [f'Channel {i+1}' for i in range(self.host.dataset.n_channels)]
        if names[self.channel]==f'Channel {self.channel+1}':
            names[self.channel]='Intensity';self.host.dataset.channel_names=names
            for combo in (self.host.channel_combo,self.host.channel_b):
                with QtCore.QSignalBlocker(combo):combo.setItemText(self.channel,f'{self.channel+1} · Intensity')
        self.sources_panel.show_applied_sources(info,series)
        self.host.update_time_label()
        self.host.rebuild_tree()
        self.host.refresh_dataset_heading()
        QtCore.QTimer.singleShot(0,self._show_pair_in_tree)

    def _show_pair_in_tree(self):
        if self.controller._closed or self.host._window_closed:return
        node=getattr(self.host,'scalar_tree_item',None)
        if node is not None:self.host.tree.scrollToItem(node,QtWidgets.QAbstractItemView.EnsureVisible)

    def binding_record(self):
        d=self.controller
        if d.data is None:return None
        c=deepcopy(d.result['config'] if d.result is not None else d.pair_config)
        c['show_colorbar']=self.host.colorbar_toggle.isChecked()
        record=dict(frame=self.frame,channel=self.channel,enabled=self.enabled.isChecked(),
            intensity_paths=d.data.get('intensity_paths',[]),value_paths=d.data.get('value_paths',[]),
            intensity_source=d.data['intensity_source'],value_source=d.data['lifetime_source'],settings=c)
        if d.data.get('value_entry_id') is not None:record['value_entry_id']=d.data['value_entry_id']
        if d.data.get('time_series'):
            record['time_series']={key:value for key,value in d.data['time_series'].items() if key!='values'}
        return record

    def animation_metadata(self):
        result = self.controller.result
        if not self.enabled.isChecked() or result is None:
            return None
        record = deepcopy(self.binding_record())
        mip = record['settings']['volume_mode'] == 'brightest'
        step = result.get('mip_display_step', result['mip_step_xy']) if mip else result['step_xy']
        record['xy_step'] = step
        record['xy_sampling'] = 'native' if step == 1 else ('block_max' if mip else 'stride')
        if mip and result.get('mip_display_roi') is not None:
            record['grid_roi_xyz_inclusive'] = result['mip_display_roi']
        return record

    def capture_channel_binding(self):
        record=self.binding_record()
        if record is not None:
            record.update(data=self.controller.data,result=self.controller.result)
        return record

    def rebind_channel_scene(self,dataset,record):
        """Restore an applied pair over the same spatial grid, borrowing its arrays."""
        d=self.controller;d.reference=dataset
        if record is None:
            self.channel=d.reference_channel=max(0,self.host.channel_combo.currentIndex())
            self.frame=d.reference_frame=self.host.current_frame
            if d.data is not None:
                d._live_timer.stop();d._pending_refresh=False;d._pending_auto_range=False
                d.data=None;d.result=None;d._projection_cache=None;d.excluded_regions=()
                self.host.view.clear_scalar_display()
                if self._projection_window:self._projection_window.hide()
                d.summary.clear();d.status.setText('当前图像未配对。请选择强度和寿命数据。')
                d._enable()
            return
        self.frame=d.reference_frame=record['frame']
        self.channel=d.reference_channel=record['channel']
        with QtCore.QSignalBlocker(self.enabled):self.enabled.setChecked(record['enabled'])
        data=dict(record['data'],intensity=dataset.volume(self.frame,self.channel))
        if d.data is record['data'] and d.result is record['result']:
            d.data=data
        else:
            with QtCore.QSignalBlocker(d):d.set_pair(data,record['settings'])
            if record['result'] is not None:d.status.setText('已恢复 FLIM 配对。')
        # _legend_changed edits the live config. Leave the history snapshot owned by the edit.
        if record['result'] is not None:d.result=dict(record['result'],config=dict(record['settings']))
        d._enable()

    def rename_value(self,name):
        d=self.controller
        if d.data is None:raise ValueError('请先配对数值数据。')
        name=name.strip()
        if not name:raise ValueError('名称不能为空。')
        c=deepcopy(d.result['config'] if d.result is not None else d.pair_config);c['value_name']=name
        with QtCore.QSignalBlocker(d.value_name):d.value_name.setText(name)
        if d.result is not None:
            d.result=dict(d.result,config=c)
            if self.matches():
                title=name+(f" ({c['value_unit']})" if c['value_unit'] else '')
                self.host.view.legend.set_lookup_table(self.host.view.legend.bar.GetLookupTable(),title)
                if c.get('color_mode')=='scalar_depth':self.host.view.legend.set_bivariate(c,d.data['unit'])
            from weiview.scalar.lifetime_dialog import draw_projection
            draw_projection(d.figure,d.result);d.canvas.draw_idle()
        self.refresh_sources(c)
        if d.running and d.live_preview.isChecked():d._pending_refresh=True

    def _legend_changed(self,visible):
        d=self.controller
        if hasattr(d,'show_colorbar'):
            with QtCore.QSignalBlocker(d.show_colorbar):d.show_colorbar.setChecked(visible)
        if d.result is not None:d.result['config']['show_colorbar']=bool(visible)

    def open_settings(self):
        path=QtWidgets.QFileDialog.getOpenFileName(self,'打开源路径显示设置','','显示设置与旧会话 (*.json *.npz)')[0]
        if path:self.host.load_scalar_session(path)

    def open_save(self):
        from weiview.scalar.scalar_save import open_flim_save
        open_flim_save(self)

    def has_frame_mask(self):
        d=self.controller
        return (d.data is not None and self.frame==self.host.current_frame
                and any(region[0]==d.data['mask_frame'] for region in d.excluded_regions))

    def clear_frame_mask(self):
        if not self.has_frame_mask():return
        d=self.controller
        frame=d.data['mask_frame']
        if self.apply_mask_regions(tuple(region for region in d.excluded_regions if region[0]!=frame)):
            self.host.statusBar().showMessage('已清除当前帧的 FLIM 遮罩，可撤销。',6000)

    def apply_mask_regions(self, regions, *, remember=True):
        from weiview.app.edit_history import MaskState

        h=self.host;d=self.controller
        if h.busy or d.running or d.data is None:
            h.statusBar().showMessage('请等待 FLIM 刷新完成后再修改遮罩。',6000)
            return False
        try:d.parameters()
        except ValueError as error:
            h.statusBar().showMessage(str(error),8000)
            return False
        previous=d.excluded_regions
        if previous==regions:return True
        h.play_timer.stop();h.play.setIcon(icon('play'))
        d.excluded_regions=regions
        d.pair_config=dict(d.pair_config,excluded_regions=regions)
        d.apply_display()
        if remember:h.edit_history.record(MaskState(self,previous))
        return True

    def open_region_mask(self):
        h=self.host;d=self.controller
        if h.busy or d.running or d.data is None or self.frame!=h.current_frame:
            h.statusBar().showMessage('请在当前 FLIM 配对所在的时间点编辑遮罩，或等待刷新完成。',6000)
            return
        try:config=d.parameters()
        except ValueError as error:
            d.status.setText(str(error))
            return
        from weiview.scalar.scalar_mask_dialog import ScalarMaskDialog
        h.play_timer.stop()
        h.play.setIcon(icon('play'))
        was_pending=d._live_timer.isActive()
        d._live_timer.stop()
        dialog=ScalarMaskDialog(h,d.data,config,h.sections.indices[2])
        try:
            if dialog.exec_()==QtWidgets.QDialog.Accepted and dialog.regions!=d.excluded_regions:
                self.apply_mask_regions(dialog.regions)
            elif was_pending:
                d._live_timer.start()
        finally:
            dialog.deleteLater()

    def matches(self):
        d=self.controller
        return self.enabled.isChecked() and d.result is not None and self.host.current_frame==self.frame

    def slice_key(self, frame=None):
        # Only an explicit statistics request may sample another time point.
        # During a timeline change the current slice and readout must still agree.
        if frame is None:
            if not self.matches():return None
            frame=self.frame
        d=self.controller
        if not self.enabled.isChecked() or d.result is None:return None
        if frame!=self.frame:
            series=d.data.get('time_series')
            if not series or not 0<=frame<len(series['values']):return None
        return (id(d.data),frame,repr(d.result['config']),
                self.host.channels[self.channel].get('visible',True),self.host.view.scene_appearance['volume_visible'])

    def _time_data(self,frame):
        data=self.controller.data
        return dict(data,intensity=self.host.dataset.volume(frame,self.channel),
                    lifetime=data['time_series']['values'][frame],mask_frame=frame)

    def slice_image(self,plane,index,*,frame=None):
        """Render just the requested section, leaving the active volume and timeline intact."""
        from weiview.scalar.scalar_slices import scalar_slice
        d=self.controller
        data,config,exclusion=d.data,d.result['config'],d.result['exclusion']
        if frame is not None and frame!=self.frame:
            from weiview.scalar.scalar_mask import ScalarExclusion
            data=self._time_data(frame)
            exclusion=ScalarExclusion(data['intensity'].shape,config.get('excluded_regions',()),frame)
        image=scalar_slice(data,config,plane,index,exclusion=exclusion)
        if not self.host.channels[self.channel].get('visible',True) or not self.host.view.scene_appearance['volume_visible']:image[:]=0
        return image

    def refresh_sections(self):
        if self.host.pages.currentWidget() is self.host.sections:self.host.sections.refresh(force=False)
        elif self.host.pages.currentWidget() is self.host.stats:self.host.stats_overview.draw_image()

    def ready_for_capture(self):
        d=self.controller
        if d.running or d._live_timer.isActive() or d._pending_refresh:
            self.host.statusBar().showMessage('伪彩正在刷新，完成后再录制或导出。',6000);return False
        if not self.enabled.isChecked():return True
        if d.result is None:
            if d.data is None:return True
            self.host.statusBar().showMessage('配对数据尚未应用，请先刷新伪彩。',6000);return False
        try:current=d.parameters()
        except ValueError as error:
            self.host.statusBar().showMessage(str(error),6000);return False
        if current!=d.result['config']:
            self.host.statusBar().showMessage('请先在“更多 → 立即刷新”应用伪彩参数。',6000);return False
        return True

    def present(self,result,*,reset=False):
        h=self.host;d=self.controller;c=result['config']
        d.result=result
        d.schedule_lifetime_histogram()
        self.refresh_sources(c)
        if self.host.current_frame!=self.frame:
            d.status.setText(f'伪彩绑定 T {self.frame+1}；返回该帧后显示。');return
        if not self.enabled.isChecked():
            self.preserve_camera=False;return
        self._presenting=True
        try:
            if not self._has_presented:
                h.colorbar_toggle.setChecked(c.get('show_colorbar',True));self._has_presented=True
            from weiview.rendering.volume_transfer import with_opacity
            from weiview.rendering.render_modes import scalar_render_mode
            mode=scalar_render_mode(c['volume_mode'])
            s=with_opacity(h.channels[self.channel],mode,c['opacity'])
            s.update(low=c['intensity_range'][0],high=c['intensity_range'][1],gamma=c['gamma'])
            h.channels[self.channel]=s
            h.channel_selected(h.channel_combo.currentIndex(),reset_thresholds=False,refresh_histogram=False)
            if self.enabled.isChecked():
                h.view.set_display(result,reset=reset and not self.preserve_camera)
                h.view.volume.SetVisibility(bool(s.get('visible',True)) and h.view.scene_appearance['volume_visible'])
                with QtCore.QSignalBlocker(h.render_combo):h.render_combo.setCurrentIndex(h.render_combo.findData(mode))
                h._refresh_opacity_editor()
        finally:self._presenting=False
        self.preserve_camera=False

        self.host.arena_session.queue()
        self.refresh_sections()

    def set_render_mode(self,mode):
        d=self.controller
        if d.data is None or not self.enabled.isChecked() or self.host.current_frame!=self.frame:return False
        from weiview.rendering.render_modes import scalar_volume_mode
        stored=scalar_volume_mode(mode)
        with QtCore.QSignalBlocker(d.volume_mode):d.volume_mode.setCurrentIndex(d.volume_mode.findData(stored))
        d.pair_config=dict(d.pair_config,volume_mode=stored)
        if d.result is not None:
            d.result=dict(d.result,config=dict(d.result['config'],volume_mode=stored))
            self.host.view.scalar_result=d.result
        self.host.view.set_mode(mode)
        if d.result is not None:
            self.apply_channels(self.host.channels)
            d.show_render_grid(d.result)
        d._sync_render_preset()
        if d.running and d.live_preview.isChecked():d._pending_refresh=True
        return True

    def prepare_display(self,config):
        """A local mode switch inherits that mode's saved opacity, as the host does."""
        d=self.controller
        if not self.matches() or config['volume_mode']==d.result['config']['volume_mode']:return config
        if (d._preset_opacity_mode==config['volume_mode'] or config['opacity']!=d.result['config']['opacity']
                or d.opacity.isModified()):return config
        from weiview.rendering.render_modes import scalar_render_mode
        from weiview.rendering.volume_transfer import effective_opacity
        opacity=effective_opacity(self.host.channels[self.channel],scalar_render_mode(config['volume_mode']))
        if opacity==config['opacity']:return config
        loading=d._loading;d._loading=True
        try:d._set_number(d.opacity,opacity);d._sync_controls()
        finally:d._loading=loading
        return dict(config,opacity=opacity)

    def render(self,reset=False,*,preview_frame=False):
        d=self.controller
        if d.data and d.data.get('time_series'):
            t=self.host.current_frame
            values=d.data['time_series']['values']
            if t>=len(values):
                d.status.setText(f'T {t+1} 未配对寿命，仅显示强度。')
                return False
            frame_changed=t!=self.frame
            if frame_changed:
                if d.result is not None:
                    d.pair_config=dict(d.result['config'])
                self.frame=d.reference_frame=t
                d.data=self._time_data(t)
                d.result=None
                d._projection_cache=None
                self.refresh_sources()
            if self.enabled.isChecked() and d.result is None:
                if preview_frame or self._active_frame_preview is d.data or self._queued_frame_preview is d.data:
                    if self._active_frame_preview is not d.data:
                        self._queued_frame_preview=d.data
                        self._start_frame_preview()
                    return False
                previous=d.pair_config
                config=self._channel_config(previous) if frame_changed else previous
                result=d.calculate(d.data,config)
                if config!=previous:self._sync_channel_editors(previous,config)
                self._present_frame(result)
                return True
        if self.matches():
            if self.host.view.scalar_result is None:d.status.setText('已显示当前帧的 FLIM 配对。')
            self.host.view.set_display(d.result,reset=reset)
            self.apply_channels(self.host.channels)
            combo=self.host.render_combo
            with QtCore.QSignalBlocker(combo):combo.setCurrentIndex(combo.findData(self.host.view.mode))
            self.host._refresh_opacity_editor()
            return True
        return False

    def _present_frame(self,result):
        self.present(result)
        if self._projection_window is not None and self._projection_window.isVisible():
            from weiview.scalar.lifetime_dialog import draw_projection
            d=self.controller
            draw_projection(d.figure,result);d.canvas.draw_idle()

    def _finish_frame_preview(self):
        self._active_frame_preview=None
        self._start_frame_preview()

    def _start_frame_preview(self):
        d=self.controller;data=self._queued_frame_preview
        if data is None or d.running:return
        self._queued_frame_preview=None
        if d.data is not data or d.result is not None or self.host.current_frame!=self.frame or not self.enabled.isChecked():return
        config=self._channel_config(d.pair_config)

        def present(result):
            if d.data is not data or d.result is not None or self.host.current_frame!=self.frame or not self.enabled.isChecked():return
            current=self._channel_config(d.pair_config)
            if current!=config:
                self._queued_frame_preview=data
                return
            if config!=d.pair_config:self._sync_channel_editors(d.pair_config,config)
            self._present_frame(result)
            if self.host.clip_enabled:self.host._update_roi_display()
            d.show_render_grid(result,frame=self.frame)

        self._active_frame_preview=data
        d._rendering=True
        d._run('正在计算当前帧的 FLIM 伪彩…',lambda:d.calculate(data,config),present)

    def _channel_config(self,config):
        from weiview.rendering.render_modes import scalar_render_mode
        from weiview.rendering.volume_transfer import effective_opacity
        state=self.host.channels[self.channel]
        mode=scalar_render_mode(config['volume_mode'])
        return dict(config,intensity_range=(state['low'],state['high']),gamma=state['gamma'],
                    opacity=effective_opacity(state,mode))

    def _sync_channel_editors(self,previous,config):
        d=self.controller
        loading=d._loading;d._loading=True
        try:
            low,high=config['intensity_range'];gamma=config['gamma'];opacity=config['opacity']
            for field,old,value in ((d.intensity_low,previous['intensity_range'][0],low),
                    (d.intensity_high,previous['intensity_range'][1],high),
                    (d.gamma,previous['gamma'],gamma),(d.opacity,previous['opacity'],opacity)):
                if value!=old:d._set_number(field,value)
            d.intensity_range.set_values(low,high)
            d.intensity_histogram.set_range(low,high,gamma)
            for field,value in ((d.gamma,gamma),(d.opacity,opacity)):
                slider=d._sliders[field];minimum,maximum=slider._domain
                minimum,maximum=min(minimum,value),max(maximum,value)
                slider._domain=(minimum,maximum)
                with QtCore.QSignalBlocker(slider):slider.setValue(round((value-minimum)/(maximum-minimum)*10000))
        finally:d._loading=loading

    def apply_channels(self,channels):
        if self._presenting or not self.matches():return
        h=self.host;d=self.controller;s=h.channels[self.channel];previous=d.result['config']
        pending=d.running or d._live_timer.isActive() or d._pending_refresh
        c=self._channel_config(previous)
        if c!=previous:
            result=d.calculate(d.data,c,projection=d.result['projection'])
            self._sync_channel_editors(previous,c)
            d.result=result;h.view.set_display(result)
            if pending and d.live_preview.isChecked():
                d._pending_refresh=True
                if not d.running:d._live_timer.start(180)
        h.view.volume.SetVisibility(bool(s.get('visible',True)) and h.view.scene_appearance['volume_visible'])
        h.view.request_render()
        self.refresh_sections()

    def _enabled_changed(self,enabled):
        h=self.host
        if not enabled:h.view.clear_scalar_display()
        h.render_data()
        self.refresh_sections()
        self.refresh_sources()

    def export_projection_image(self):
        self.controller.export_image(projection=True)

    def show_projection(self):
        d=self.controller
        if d.result is not None:
            from weiview.scalar.lifetime_dialog import draw_projection
            draw_projection(d.figure,d.result);d.canvas.draw_idle()
        if self._projection_window is None:
            from weiview.app.screen_layout import fit_dialog_size
            window=QtWidgets.QDialog(self.host);window.setWindowTitle('XY 数值投影')
            window.setWindowFlags((window.windowFlags()|QtCore.Qt.WindowMinMaxButtonsHint)&~QtCore.Qt.WindowContextHelpButtonHint)
            window.resize(800,700);window.setMinimumSize(360,260)
            layout=QtWidgets.QVBoxLayout(window);layout.addWidget(d.canvas,1)
            row=QtWidgets.QHBoxLayout();layout.addLayout(row)
            for text, symbol, fn in [('导出图片…', 'file-down', self.export_projection_image),
                                     ('导出数值…', 'file-chart-column', d.export_numeric)]:
                button=action_button(text, symbol);button.clicked.connect(fn);row.addWidget(button)
            close = QtWidgets.QPushButton('关闭')
            close.clicked.connect(window.close)
            row.addWidget(close)
            self._projection_window=window;fit_dialog_size(window)
        self._projection_window.show()

    def dispose(self):
        if self.host.sections.scalar_provider is self:self.host.sections.scalar_provider=None
        if self._projection_window:self._projection_window.close();self._projection_window.deleteLater()
        self.controller.close();self.host.view.scalar_transfer=None
        self.host.colorbar_toggle.toggled.disconnect(self._legend_changed)
        self.host.view.clear_scalar_display()
        self.controller.data=None;self.controller.result=None
