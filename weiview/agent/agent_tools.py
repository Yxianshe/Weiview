"""Metadata catalog over existing GUI owners; invoke only on the Qt thread."""
import math


def _schema(properties=None,required=()):
    return dict(type='object',properties=properties or {},required=list(required),additionalProperties=False)


class AgentTools:
    def __init__(self,host):
        self.host=host;self.binding=host._creation_binding() if host.dataset else None

    def specifications(self):
        number=dict(type='number');integer=dict(type='integer')
        from weiview.rendering.render_modes import RENDER_MODES
        from weiview.rendering.volume_transfer import TRANSFER_MODES
        entries=[
            ('inspect_scene','读取当前数据、通道、正式对象和预览状态；不读取体素或图片。',_schema()),
            ('navigate_view','三维、正交截面、适应窗口或重置当前视图。',_schema(dict(command=dict(type='string',enum=['3d','sections','fit','reset','xy','xz','yz'])),['command'])),
            ('set_render_mode','切到三维并选择显示模式；Shadow为实验性体内阴影，可能更慢。',_schema(dict(mode=dict(type='string',enum=list(RENDER_MODES))),['mode'])),
            ('auto_range_all_channels','启动后台自动色阶：按当前帧采样全部通道，仅调整黑白场。返回busy表示仍在计算；读取inspect_scene确认完成后再报告结果，不修改原始像素。',_schema()),
            ('configure_volume_transfer','配置指定通道与体渲染模式的不透明度曲线。0–255为颜色窗口和Gamma后的显示级别，不是原始强度；Peak仅Blend。enabled=false恢复旧曲线，不修改像素。',_schema(dict(channel=integer,mode=dict(type='string',enum=list(TRANSFER_MODES)),enabled=dict(type='boolean'),shape=dict(type='string',enum=['step','peak']),low=number,high=number,peak=number,opacity=number),['channel','enabled'])),
            ('configure_creation','设置普通对象检测草稿；通道和帧从1开始。先配置、计算预览，再依据用户要求应用。',_schema(dict(kind=dict(type='string',enum=['surface','spots','cells','filaments']),channel=integer,frame=integer,threshold=number,sigma=number,min_voxels=integer,diameter=number,target=dict(type='string',enum=['new','replace'])),['kind'])),
            ('compute_preview','使用当前完整分辨率数据与参数计算；只替换未应用预览，不自动增加正式对象。',_schema()),
            ('apply_preview','将已计算预览应用为新对象或替换已选对象；不保存到磁盘。',_schema()),
            ('cancel_preview','取消未应用预览，恢复已有场景显示。',_schema()),
            ('select_objects','按场景对象ID选择多行，空列表取消选择；不改变复选框显示。',_schema(dict(ids=dict(type='array',items=integer,uniqueItems=True)),['ids'])),
            ('set_object_visibility','按对象ID显示或隐藏；不删除对象，不修改原始像素。',_schema(dict(ids=dict(type='array',items=integer,uniqueItems=True),visible=dict(type='boolean')),['ids','visible'])),
            ('delete_selected_objects','删除选中场景对象；细胞组合整体删除，可撤销最近一次。只在用户明确要求删除时调用。',_schema()),
            ('undo_scene_delete','恢复最近一次场景删除。',_schema()),
            ('save_project','保存到当前已选项目路径；尚无路径时告知用户先点保存选择位置，不能自行猜路径。',_schema())]
        return [dict(name=n,description=d,inputSchema=s) for n,d,s in entries]

    def state(self):
        h=self.host;ds=h.dataset
        from weiview.rendering.volume_transfer import effective_opacity, normalize_profiles
        return dict(status='success',shape=list(ds.shape) if ds else None,spacing=list(ds.spacing) if ds else None,
                    unit=ds.unit if ds else None,channel_names=list(ds.channel_names) if ds else [],
                    frame=h.current_frame+1,channel=h.channel_combo.currentIndex()+1,
                    render_mode=h.view.mode,
                    display_channels=[dict(channel=c+1,low=s['low'],high=s['high'],gamma=s.get('gamma',1.),opacity=s.get('opacity',.65),
                        effective_opacity=effective_opacity(s,h.view.mode),visible=s.get('visible',True),color=list(s['color']),
                        volume_transfer=normalize_profiles(s.get('volume_transfer',{}))) for c,s in enumerate(h.channels)],
                    busy=h.busy,unapplied_preview=h._pending_creation is not None,
                    preview_count=sum(len(r['result'].get('rows',[])) for r in h._pending_creation['records']) if h._pending_creation else 0,
                    selected_ids=[o['id'] for o in h.selected_scene_objects()],
                    objects=[dict(id=o['id'],scene_uid=o['scene_uid'],name=o['name'],kind=o['kind'],channel=o['channel']+1,
                                  frame=o['frame']+1 if o['frame']>=0 else 'all',visible=o.get('visible',True),count=len(o['result'].get('rows',[]))) for o in h.objects],
                    creation_kind=h.kind_combo.currentData(),parameters=h.current_params(),
                    project_path=str(h.project_path) if h.project_path else None)

    def invoke(self,name,arguments):
        h=self.host;spec=next((t for t in self.specifications() if t['name']==name),None)
        if spec is None or not isinstance(arguments,dict):raise ValueError('未知工具或参数格式。')
        schema=spec['inputSchema']
        if set(arguments)-set(schema['properties']) or set(schema['required'])-set(arguments):raise ValueError('缺少参数或包含未知参数。')
        for key,value in arguments.items():
            rule=schema['properties'][key];kind=rule['type']
            if ((kind=='integer' and type(value) is not int) or (kind=='number' and (type(value) not in (int,float) or not math.isfinite(value)))
                    or (kind=='string' and not isinstance(value,str)) or (kind=='boolean' and type(value) is not bool)
                    or (kind=='array' and (not isinstance(value,list) or any(type(v) is not int for v in value) or len(set(value))!=len(value)))
                    or ('enum' in rule and value not in rule['enum'])):raise ValueError('参数无效：'+key)
        if name=='inspect_scene':return self.state()
        if h.dataset is None:raise ValueError('请先打开体数据。')
        if self.binding is None or not h._creation_current(self.binding):raise ValueError('数据来源已改变，请重新发送任务。')
        if h.busy:raise ValueError('当前计算尚未结束，请等待完成。')
        if name=='navigate_view':
            command=arguments['command']
            if command in ('fit','reset'):h.fit_current(command=='reset')
            elif command in ('xy','xz','yz'):h.view.orient(command.upper());h.set_view('3d')
            else:h.set_view('3d' if command=='3d' else 'section')
        elif name=='set_render_mode':
            h.set_render_mode(arguments['mode']);h.set_view('3d')
        elif name=='auto_range_all_channels':h.auto_range_all()
        elif name=='configure_volume_transfer':
            from weiview.rendering.volume_transfer import profile_for, default_profile, effective_opacity, normalize_profile
            channel=arguments['channel']-1;mode=arguments.get('mode',h.view.mode)
            if not 0<=channel<len(h.channels):raise ValueError('通道超出范围。')
            def requested_profile():
                profile=None
                if arguments['enabled']:
                    profile=profile_for(h.channels[channel],mode) or default_profile(effective_opacity(h.channels[channel],mode))
                    profile.update({key:arguments[key] for key in ('shape','low','high','peak','opacity') if key in arguments})
                return normalize_profile(profile,mode)
            profile=requested_profile()
            if h.display_timer.isActive():
                h.apply_display();profile=requested_profile()
            h.apply_volume_transfer(channel,mode,profile)
        elif name=='configure_creation':
            if h._pending_creation:raise ValueError('请先应用或取消当前预览，再调整配置。')
            channel=arguments.get('channel',h.channel_combo.currentIndex()+1);frame=arguments.get('frame',h.current_frame+1)
            if not 1<=channel<=h.dataset.n_channels or not 1<=frame<=h.dataset.n_frames:raise ValueError('通道或帧超出范围。')
            for key in ('threshold','sigma','min_voxels','diameter'):
                if key in arguments and not getattr(h,key).minimum()<=arguments[key]<=getattr(h,key).maximum():raise ValueError('参数超出范围：'+key)
            h.choose_analysis(arguments['kind']);h.channel_combo.setCurrentIndex(channel-1);h.time_slider.setValue(frame-1)
            for key in ('threshold','sigma','min_voxels','diameter'):
                if key in arguments:getattr(h,key).setValue(arguments[key])
            if 'target' in arguments:h.creation_target.setCurrentIndex(h.creation_target.findData(arguments['target']))
        elif name=='compute_preview':
            from weiview.analysis.creation_preview import OBJECT_KINDS
            if h.kind_combo.currentData() not in OBJECT_KINDS:raise ValueError('请选择对象检测类型，再计算对象预览。')
            h.preview_analysis()
        elif name=='apply_preview':
            if not h.apply_creation_button.isEnabled():raise ValueError('尚无可应用预览；请先计算并检查结果。')
            h.apply_creation_preview()
            if h._pending_creation and not h.busy:raise ValueError(h.preview_status.text())
        elif name=='cancel_preview':h.cancel_creation_preview()
        elif name in ('select_objects','set_object_visibility'):
            ids=set(arguments['ids']);objects={o['id']:o for o in h.objects}
            if ids-set(objects):raise ValueError('场景对象ID不存在。')
            if name=='select_objects':
                from PyQt5 import QtCore,QtWidgets
                with QtCore.QSignalBlocker(h.tree):
                    h.tree.clearSelection();h.tree.setCurrentItem(None)
                    iterator=QtWidgets.QTreeWidgetItemIterator(h.tree)
                    while iterator.value():
                        item=iterator.value();key=item.data(0,QtCore.Qt.UserRole)
                        if key and key[0]=='object' and key[1] in ids:
                            item.setSelected(True)
                            if h.tree.currentItem() is None:h.tree.setCurrentItem(item,0,QtCore.QItemSelectionModel.NoUpdate)
                        iterator+=1
                h.object_selected();h.update_scene_commands()
            else:
                for key in ids:objects[key]['visible']=arguments['visible']
                h.refresh_creation_preview();h.rebuild_tree()
        elif name=='delete_selected_objects':
            if not h.selected_scene_objects():raise ValueError('未选择场景对象。')
            h.delete_scene_selection()
        elif name=='undo_scene_delete':h.undo_scene_delete()
        elif name=='save_project':
            if h.project_path is None:raise ValueError('请先点击场景“保存”选择项目路径。')
            h.save_current_project()
        return self.state()
