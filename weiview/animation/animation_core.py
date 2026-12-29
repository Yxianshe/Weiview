"""Camera interpolation and one-frame-at-a-time image/video writers, without Qt."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import json
import math
import os
import shutil
import subprocess
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from PIL import Image,GifImagePlugin
import tifffile


def camera_view_angle(state):
    """Vertical field of view in degrees; missing legacy fields mean VTK's30°."""
    value=state.get('view_angle',30)
    try:
        if isinstance(value,(bool,np.bool_)):raise ValueError()
        angle=float(value)
    except (TypeError,ValueError,OverflowError):
        raise ValueError('透视视角必须为1–179度的有限数值') from None
    if not math.isfinite(angle) or not 1<=angle<=179:raise ValueError('透视视角必须为1–179度的有限数值')
    return angle


def _camera(state):
    from weiview.rendering.orbit_core import validate_center
    validate_center(state.get('rotation_center'))
    position,focal,up=[np.asarray(state[k],dtype=float) for k in ('position','focal','up')]
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (position,focal,up)):
        raise ValueError('相机坐标必须为三个有限数值')
    z=position-focal;distance=float(np.linalg.norm(z))
    if distance<=0:raise ValueError('相机位置不能与焦点重合')
    z/=distance;up=up-z*np.dot(up,z)
    if np.linalg.norm(up)<=1e-12:raise ValueError('相机朝上方向不能平行于视线')
    up/=np.linalg.norm(up)
    scale=float(state.get('scale',1))
    if not math.isfinite(scale) or scale<=0:raise ValueError('正交相机比例必须为有限正数')
    camera_view_angle(state)
    return focal,distance,Rotation.from_matrix(np.column_stack((np.cross(up,z),up,z))),scale


class CameraTimeline:
    """Own camera snapshots and prepare their existing per-segment rotations once."""
    def __init__(self,keyframes):
        if len(keyframes)<2:raise ValueError('关键帧动画至少需要两个关键帧')
        keys=sorted([(float(k.get('at',i/(len(keyframes)-1))),k) for i,k in enumerate(keyframes)],key=lambda v:v[0])
        times=np.array([a for a,_ in keys])
        if not np.isfinite(times).all() or np.any(times<0) or np.any(times>1) or np.any(np.diff(times)<=0):
            raise ValueError('关键帧位置必须在 0–100% 且不能重复')
        poses=[_camera(k) for _,k in keys]
        self._times=times
        self._poses=tuple((focal.copy(),distance,scale) for focal,distance,rotation,scale in poses)
        self._angles=tuple(camera_view_angle(k) for _,k in keys)
        self._keys=tuple(deepcopy({name:k[name] for name in
            ('parallel','source_frame','visibility','rotation_center') if name in k}) for _,k in keys)
        self._slerps=tuple(Slerp([0,1],Rotation.from_matrix([a[2].as_matrix(),b[2].as_matrix()]))
            for a,b in zip(poses,poses[1:]))

    def at(self,position,*,smooth=False,default_frame=0):
        """Sample the former camera_at formula without revalidating or scanning keys."""
        if not math.isfinite(position):raise ValueError('动画位置必须有限')
        times=self._times
        position=float(np.clip(position,times[0],times[-1]))
        left=min(max(0,int(np.searchsorted(times,position,side='right'))-1),len(self._keys)-2)
        fraction=(position-times[left])/(times[left+1]-times[left]);q=fraction
        if smooth:q=q*q*(3-2*q)
        a,b=self._keys[left],self._keys[left+1]
        focal_a,dist_a,scale_a=self._poses[left];focal_b,dist_b,scale_b=self._poses[left+1]
        rotation=self._slerps[left]([q]).as_matrix()[0]
        focal=(1-q)*focal_a+q*focal_b;distance=(1-q)*dist_a+q*dist_b
        discrete=b if fraction>=1 else a
        return dict(position=(focal+rotation[:,2]*distance).tolist(),focal=focal.tolist(),up=rotation[:,1].tolist(),
            scale=float((1-q)*scale_a+q*scale_b),parallel=bool(discrete.get('parallel',False)),
            view_angle=float((1-q)*self._angles[left]+q*self._angles[left+1]),
            source_frame=int(np.floor((1-fraction)*a.get('source_frame',default_frame)+fraction*b.get('source_frame',default_frame)+.5)),
            visibility=deepcopy(discrete.get('visibility',{})),rotation_center=deepcopy(discrete.get('rotation_center')))


def camera_at(keyframes,position,*,smooth=False,default_frame=0):
    """Stateless compatibility API; repeated sampling should reuse CameraTimeline."""
    return CameraTimeline(keyframes).at(position,smooth=smooth,default_frame=default_frame)


def rotate_camera(state,degrees,axis='z'):
    _camera(state)
    if axis not in ('x','y','z') or not math.isfinite(degrees):raise ValueError('旋转轴或角度无效')
    from weiview.rendering.orbit_core import orbit_pose
    return orbit_pose(state,Rotation.from_euler(axis,degrees,degrees=True).as_rotvec())


def object_visibility(objects,frame):
    """Respect object T, independent component flags, and a Cells parent gate."""
    by_id={obj['id']:obj for obj in objects};visible={}
    for obj in objects:
        enabled=bool(obj.get('visible',True)) and obj['frame'] in (-1,frame)
        parent=by_id.get(obj.get('cell_parent'))
        if parent:enabled=enabled and bool(parent.get('visible',True)) and parent['frame'] in (-1,frame)
        visible[obj['id']]=enabled
    return visible


def video_pixel_format(suffix, high_fidelity_color=False, lossless_rgb=False):
    if lossless_rgb:
        if suffix != '.mp4' or high_fidelity_color:
            raise ValueError('RGB 无损仅支持 MP4，请单独选择一种色彩模式。')
        return 'gbrp'  # Decoded planar RGB, not the packed rgb24 encoder input.
    if suffix == '.mp4':
        return 'yuv444p' if high_fidelity_color else 'yuv420p'
    if suffix == '.avi':
        return 'yuvj420p'
    return None


def _video_command(encoder, suffix, width, height, fps, high_fidelity_color, lossless_rgb=False):
    fmt = video_pixel_format(suffix, high_fidelity_color, lossless_rgb)
    if lossless_rgb:
        # Avoid the lossy RGB -> YUV -> RGB conversion, even at CRF zero.
        fmt = 'rgb24'
        codec = ['-c:v', 'libx264rgb', '-preset', 'veryfast', '-crf', '0']
    elif suffix == '.mp4':
        codec = ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '12' if high_fidelity_color else '18']
    else:
        codec = ['-c:v', 'mjpeg', '-q:v', '2']
    return [encoder, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
            '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}', '-framerate',
            str(fps), '-i', 'pipe:0', '-an', *codec, '-pix_fmt', fmt]


def encoded_frame_sample(pixels, suffix, fps, *, high_fidelity_color=False, lossless_rgb=False):
    """Round-trip a single output-sized image through the selected encoder."""
    if suffix in ('.png', '.tif', '.tiff'):
        return pixels
    if suffix == '.gif':
        return np.array(Image.fromarray(pixels).quantize(colors=256).convert('RGB'))

    encoder = shutil.which('ffmpeg')
    if not encoder:
        raise ValueError('未找到 FFmpeg')
    height, width = pixels.shape[:2]
    command = _video_command(encoder, suffix, width, height, fps, high_fidelity_color, lossless_rgb)
    options = dict(capture_output=True, check=True, timeout=30,
                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        muxer = 'matroska' if suffix == '.mp4' else 'avi'
        encoded = subprocess.run([*command, '-frames:v', '1', '-f', muxer, 'pipe:1'],
                                 input=pixels.tobytes(), **options).stdout
        decoded = subprocess.run([encoder, '-hide_banner', '-loglevel', 'error', '-i',
                                  'pipe:0', '-frames:v', '1', '-pix_fmt', 'rgb24',
                                  '-c:v', 'rawvideo', '-threads', '1', '-f', 'rawvideo', 'pipe:1'],
                                 input=encoded, **options).stdout
    except subprocess.CalledProcessError as exc:
        if lossless_rgb and b'libx264rgb' in exc.stderr:
            raise RuntimeError('请检查 FFmpeg 的 libx264rgb 支持，或改用 PNG 序列保存无损画面。') from exc
        raise RuntimeError(exc.stderr.decode('utf-8', errors='replace').strip()) from exc
    return np.frombuffer(decoded, dtype=np.uint8).reshape(pixels.shape)


def read_exported_frame(path, frame, size):
    """读取成片的指定帧。帧号从 1 开始，核对输出宽高后返回 RGB。"""
    path = Path(path)
    if frame < 1:
        raise ValueError('动画帧号从 1 开始。')
    if path.suffix.lower() == '.gif':
        with Image.open(path) as image:
            try:
                image.seek(frame - 1)
            except EOFError as error:
                raise ValueError(f'动画没有第 {frame} 帧。') from error
            if image.size != size:
                raise ValueError('视频尺寸与当前小样不同。')
            return np.array(image.convert('RGB'))

    encoder = shutil.which('ffmpeg')
    if not encoder:
        raise ValueError('读取导出视频需要 FFmpeg。')
    stream_filter = f'select=eq(n\\,{frame - 1})'
    command = [encoder, '-hide_banner', '-loglevel', 'error', '-i', str(path),
               '-map', '0:v:0', '-vf', stream_filter, '-vsync', '0', '-frames:v', '1',
               '-c:v', 'png', '-threads', '1', '-f', 'image2pipe', 'pipe:1']
    try:
        result = subprocess.run(command, capture_output=True, check=True, timeout=30,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except subprocess.CalledProcessError as error:
        raise ValueError(error.stderr.decode('utf-8', errors='replace').strip()) from error
    if not result.stdout:
        raise ValueError(f'动画没有第 {frame} 帧。')
    with Image.open(BytesIO(result.stdout)) as image:
        if image.size != size:
            raise ValueError('视频尺寸与当前小样不同。')
        return np.array(image.convert('RGB'))


class FrameWriter:
    """Stream RGB or straight-alpha RGBA frames; commit only a completed export.

    Temporary artifacts are within the selected output root's temp child.
    GIF/TIFF/PNG work without FFmpeg; MP4/AVI require it on PATH.
    Transparent output requires exact uint8 RGBA and PNG or TIFF.
    """
    def __init__(self,path,width,height,count,fps,*,loop=True,transparent=False,high_fidelity_color=False,lossless_rgb=False):
        self.path=Path(path);self.kind=self.path.suffix.lower()
        if self.kind not in ('.gif','.mp4','.avi','.tif','.tiff','.png'):raise ValueError('不支持的动画格式')
        if high_fidelity_color and self.kind != '.mp4':
            raise ValueError('高保真色彩仅用于 MP4')
        self.video_format = video_pixel_format(self.kind, high_fidelity_color, lossless_rgb)
        self.transparent=bool(transparent);self.channels=4 if self.transparent else 3
        if self.transparent and self.kind not in ('.png','.tif','.tiff'):
            raise ValueError('透明动画仅支持 PNG 或 TIFF 序列')
        if any(isinstance(n,bool) or not isinstance(n,(int,np.integer)) or n<1 for n in (width,height,count)):
            raise ValueError('像素尺寸和帧数必须为正整数')
        if not math.isfinite(fps) or fps<=0:raise ValueError('帧率必须为有限正数')
        if self.kind=='.gif' and fps>100:raise ValueError('GIF 帧率不能超过 100；可改用视频')
        self.encoder=shutil.which('ffmpeg') if self.kind in ('.mp4','.avi') else None
        if self.kind in ('.mp4','.avi'):
            if width%2 or height%2:raise ValueError('MP4 / AVI 像素宽高必须为偶数')
            if not self.encoder:raise ValueError('未找到 FFmpeg；可导出 GIF、TIFF 或 PNG 序列')
        self.destination=self.path.with_name(self.path.stem+'_frames') if self.kind=='.png' else self.path
        if self.kind=='.png' and self.destination.exists():raise FileExistsError('序列目录已存在，请选择新的输出名称')
        self.width,self.height,self.expected,self.fps,self.loop=width,height,count,float(fps),bool(loop)
        self.count=0;self.ready=False;self.process=None;self.handle=None;self.tiff=None;self.log=None
        self.temp_root=self.path.parent/'temp';self.owns_root=not self.temp_root.exists()
        self.temp_root.mkdir(exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(prefix='weiview-animation-',dir=self.temp_root)
        self.stage=Path(self.temporary.name)/('frames' if self.kind=='.png' else 'output'+self.kind)
        try:
            if self.kind=='.png':self.stage.mkdir()
            elif self.kind=='.tif' or self.kind=='.tiff':
                self.tiff=tifffile.TiffWriter(self.stage,bigtiff=width*height*self.channels*count>3_800_000_000)
            elif self.kind=='.gif':self.handle=self.stage.open('wb')
            else:
                self.log=(Path(self.temporary.name)/'encoder.log').open('wb')
                command = _video_command(self.encoder, self.kind, width, height, fps, high_fidelity_color, lossless_rgb)
                if self.kind == '.mp4':
                    command.extend(('-movflags', '+faststart'))
                command.append(str(self.stage))
                self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=self.log,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except Exception:
            self.abort();raise

    def write(self,pixels):
        pixels=np.asarray(pixels)
        if self.ready or self.count>=self.expected:raise ValueError('输出帧数超过预定值')
        if pixels.dtype!=np.uint8 or pixels.shape!=(self.height,self.width,self.channels):
            raise ValueError('动画帧必须为指定尺寸的 uint8 '+('RGBA' if self.transparent else 'RGB'))
        pixels=np.ascontiguousarray(pixels)
        if self.kind=='.png':Image.fromarray(pixels).save(self.stage/f'frame_{self.count+1:06d}.png')
        elif self.tiff is not None:
            options={'extrasamples':'unassalpha'} if self.transparent else {}
            self.tiff.write(pixels,photometric='rgb',metadata=None,**options)
        elif self.kind=='.gif':
            image=Image.fromarray(pixels).quantize(colors=256)
            if self.count==0:
                info={'optimize':False}
                if self.loop:info['loop']=0
                blocks,_=GifImagePlugin.getheader(image,info=info)
                for block in blocks:self.handle.write(block)
            duration=(round((self.count+1)*100/self.fps)-round(self.count*100/self.fps))*10
            for block in GifImagePlugin.getdata(image,duration=duration,disposal=2,include_color_table=True):self.handle.write(block)
        else:
            try:self.process.stdin.write(pixels.tobytes())
            except (BrokenPipeError,OSError) as exc:
                if self.video_format == 'gbrp':
                    raise RuntimeError('RGB 无损编码中断。请检查磁盘空间和 FFmpeg 的 libx264rgb 支持。') from exc
                raise RuntimeError('视频编码中断；请检查编码器或取消状态') from exc
        self.count+=1

    def finish(self):
        if self.count!=self.expected:raise ValueError('动画帧数不足，未提交输出')
        if self.ready:return
        if self.handle is not None:self.handle.write(b';');self.handle.close();self.handle=None
        if self.tiff is not None:self.tiff.close();self.tiff=None
        if self.process is not None:
            try:self.process.stdin.close()
            except OSError:pass
            code=self.process.wait()
            self.log.close();self.log=None
            if code:
                message=(Path(self.temporary.name)/'encoder.log').read_text(encoding='utf-8',errors='replace')[-8000:]
                raise RuntimeError('FFmpeg 编码失败：'+message)
        self.ready=True

    def commit(self,metadata):
        if not self.ready:raise ValueError('输出尚未编码完成')
        payload=dict(format='weiview-animation-v1',frames=self.count,width=self.width,height=self.height,fps=self.fps,loop=self.loop,**metadata)
        payload.update(transparent=self.transparent,pixel_channels=self.channels,alpha='straight' if self.transparent else 'none')
        if self.video_format:
            payload['video_pixel_format'] = self.video_format
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        if self.kind == '.png':
            (self.stage / 'animation.json').write_text(text, encoding='utf-8')
            if self.destination.exists() or self.destination.is_symlink():
                raise FileExistsError('序列目录已存在，请选择新的输出名称')
            self.stage.rename(self.destination)
        else:
            from weiview.data_io.project_io import check_output_sidecar, staged_file_bundle

            sidecar = self.destination.with_suffix(self.destination.suffix + '.json')
            with staged_file_bundle((self.destination, sidecar), prefix='animation-save-') as pending:
                os.replace(self.stage, pending / self.destination.name)
                (pending / sidecar.name).write_text(text, encoding='utf-8')
                check_output_sidecar(sidecar, 'format', payload['format'])
        self._cleanup();return self.destination

    def interrupt(self):
        if self.process is not None and self.process.poll() is None:self.process.terminate()

    def abort(self):
        self.interrupt()
        if self.process is not None:
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
            try:self.process.stdin.close()
            except OSError:pass
        for resource in (self.handle,self.tiff,self.log):
            if resource is not None:resource.close()
        self.handle=self.tiff=self.log=None;self._cleanup()

    def _cleanup(self):
        if self.temporary is not None:self.temporary.cleanup();self.temporary=None
        if self.owns_root:
            try:self.temp_root.rmdir()
            except OSError:pass
