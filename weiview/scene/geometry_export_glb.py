"""Write a self-contained glTF scene for Blender from detached mesh snapshots."""
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np
from weiview.measurements.calibration_core import can_convert_units, convert_spacing
from weiview.scene.geometry_export import _check
from weiview.scene.scene_lights import light_direction


# VTK Z-up to glTF Y-up. Both frames are right-handed.
_GLTF_AXES = np.array(((1, 0, 0), (0, 0, 1), (0, -1, 0)))
# Artistic scale for a frontal Lambertian surface at unit strength in Blender.
# This is display illumination, not an estimate of microscope irradiance.
_LIGHT_SCALE = 683. * math.pi


def _unit_scale(unit):
    if unit == 'pm':
        return 1e-12
    return convert_spacing((1, 1, 1), unit, 'm')[0] if can_convert_units(unit, 'm') else None


def _linear_rgb(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


class _Glb:
    def __init__(self):
        self.document = dict(asset=dict(version='2.0', generator='Weiview'), scene=0,
                             nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[])
        self.arrays = []
        self.length = 0

    def accessor(self, values, width, *, indices=False, bounds=False):
        array = np.ascontiguousarray(values, dtype='<u4' if indices else '<f4')
        views = self.document['bufferViews']
        index = len(views)
        views.append(dict(buffer=0, byteOffset=self.length, byteLength=array.nbytes,
                          target=34963 if indices else 34962))
        self.length += array.nbytes
        self.arrays.append(array)
        entry = dict(bufferView=index, count=len(array), type='SCALAR' if width == 1 else f'VEC{width}',
                     componentType=5125 if indices else 5126)
        if bounds:
            entry.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        target = self.document['accessors']
        target.append(entry)
        return len(target) - 1

    def add_mesh(self, entry, scale):
        matrix = entry['matrix']
        faces = entry['faces']
        if np.linalg.det(matrix[:3, :3]) < 0:
            faces = faces[:, ::-1]
        points = (entry['points'] @ matrix[:3, :3].T + matrix[:3, 3]) @ _GLTF_AXES.T * scale
        rgba, normals, radii = entry['rgba'], entry['normals'], entry['radii']
        if normals is not None:
            normals = normals @ np.linalg.inv(matrix[:3, :3]) @ _GLTF_AXES.T
            lengths = np.linalg.norm(normals, axis=1)
            valid = lengths > 0
            normals[valid] /= lengths[valid, None]
            normals[~valid] = (0., 1., 0.)
        if rgba is not None and entry['color_kind'] == 'cell':
            corners = faces.ravel()
            points = points[corners]
            normals = normals[corners] if normals is not None else None
            radii = radii[corners] if radii is not None else None
            rgba = np.repeat(rgba, 3, axis=0)
            faces = None

        attrs = dict(POSITION=self.accessor(points, 3, bounds=True))
        if normals is not None:
            attrs['NORMAL'] = self.accessor(normals, 3)
        if radii is not None:
            attrs['_WEIVIEW_RADIUS'] = self.accessor(radii, 1)
        opacity = entry['opacity']
        color = _linear_rgb(np.asarray(entry['color'])).tolist()
        if rgba is not None:
            color = [1., 1., 1.]
            encoded = np.column_stack((_linear_rgb(rgba[:, :3]), rgba[:, 3]))
            attrs['COLOR_0'] = self.accessor(encoded, 4)
        doc = self.document
        material = dict(name=entry['name'], doubleSided=not entry['solid'],
                        pbrMetallicRoughness=dict(baseColorFactor=[*color, opacity], metallicFactor=0., roughnessFactor=.65))
        appearance = entry['extras'].get('weiview_material')
        if appearance:
            # Approximate the width of a Phong highlight. Keep the original
            # parameters in extras for clients that use a different shader.
            if appearance['lighting']:
                material['pbrMetallicRoughness']['roughnessFactor'] = (2. / (appearance['specular_power'] + 2.)) ** .25
                extension = 'KHR_materials_specular'
                parameters = dict(specularFactor=appearance['specular'])
            else:
                extension, parameters = 'KHR_materials_unlit', {}
            material['extensions'] = {extension: parameters}
            if extension not in doc.setdefault('extensionsUsed', []):
                doc['extensionsUsed'].append(extension)
        if opacity < 1. or (rgba is not None and np.any(rgba[:, 3] < 1.)):
            material['alphaMode'] = 'BLEND'
        primitive = dict(attributes=attrs, material=len(doc['materials']))
        if faces is not None:
            primitive['indices'] = self.accessor(faces.ravel(), 1, indices=True)
        doc['materials'].append(material)
        doc['nodes'].append(dict(name=entry['name'], mesh=len(doc['meshes']), extras=entry['extras']))
        doc['meshes'].append(dict(name=entry['name'], primitives=[primitive]))

    def add_camera(self, state, scale):
        position = np.asarray(state['position'], dtype=float)
        forward = np.asarray(state['focal'], dtype=float) - position
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, state['up'])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        matrix = np.eye(4)
        matrix[:3, :3] = _GLTF_AXES @ np.column_stack((right, up, -forward))
        matrix[:3, 3] = _GLTF_AXES @ position * scale
        width, height = state['size']
        aspect = width / height
        near, far = state['clipping']
        clipping = dict(znear=near * scale, zfar=far * scale)
        name = 'Weiview Camera'
        if state['parallel']:
            half_height = state['scale'] * scale
            camera = dict(type='orthographic', orthographic=dict(xmag=half_height * aspect, ymag=half_height, **clipping))
        else:
            camera = dict(type='perspective', perspective=dict(yfov=math.radians(state['view_angle']), aspectRatio=aspect, **clipping))
        self.document['cameras'] = [dict(name=name, **camera)]
        extras = dict(weiview_resolution_x=width, weiview_resolution_y=height)
        node = dict(name=name, camera=0, matrix=matrix.T.ravel().tolist(), extras=extras)
        self.document['nodes'].append(node)
        if state.get('lights'):
            self.add_lights(state['lights'], node)

    def add_lights(self, lights, camera):
        doc = self.document
        extension = 'KHR_lights_punctual'
        doc.setdefault('extensionsUsed', []).append(extension)
        lamps = []
        doc.setdefault('extensions', {})[extension] = dict(lights=lamps)
        for spec in lights:
            direction = np.asarray(light_direction(spec))
            follow = spec['space'] == 'camera'
            # glTF shines down local -Z. The VTK direction points back at the
            # light, in either camera coordinates or the data's Z-up space.
            back = direction if follow else _GLTF_AXES @ direction
            up = (0., 1., 0.) if abs(back[1]) < .99 else (1., 0., 0.)
            right = np.cross(up, back)
            right /= np.linalg.norm(right)
            matrix = np.eye(4)
            matrix[:3, :3] = np.column_stack((right, np.cross(back, right), back))
            if follow:
                camera.setdefault('children', []).append(len(doc['nodes']))
            doc['nodes'].append(dict(name=spec['name'], matrix=matrix.T.ravel().tolist(),
                                     extensions={extension: dict(light=len(lamps))}))
            lamps.append(dict(name=spec['name'], type='directional', color=spec['color'],
                              intensity=spec['intensity'] * _LIGHT_SCALE,
                              extras=dict(weiview_intensity=spec['intensity'], weiview_space=spec['space'])))


def write_blender_scene(path, meshes, camera, unit, *, cancel=None):
    path = Path(path)
    scale = _unit_scale(unit)
    exporter = _Glb()
    for mesh in meshes:
        _check(cancel)
        exporter.add_mesh(mesh, scale or 1.)
    exporter.add_camera(camera, scale or 1.)
    doc = exporter.document
    extras = dict(weiview_length_unit=unit)
    if scale is not None:
        extras['weiview_meters_per_unit'] = scale
    children = {child for node in doc['nodes'] for child in node.get('children', [])}
    roots = [index for index in range(len(doc['nodes'])) if index not in children]
    doc['scenes'] = [dict(name='Weiview', nodes=roots, extras=extras)]
    doc['buffers'] = [dict(byteLength=exporter.length)]
    payload = json.dumps(doc, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    payload += b' ' * (-len(payload) % 4)
    _check(cancel)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.weiview-', suffix='.glb', delete=False) as stream:
            temp_name = Path(stream.name)
            stream.write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(payload) + exporter.length,
                                     len(payload), 0x4E4F534A))
            stream.write(payload)
            stream.write(struct.pack('<II', exporter.length, 0x004E4942))
            for array in exporter.arrays:
                _check(cancel)
                stream.write(memoryview(array).cast('B'))
        _check(cancel)
        os.replace(temp_name, path)
    finally:
        if temp_name is not None:
            temp_name.unlink(missing_ok=True)
    return path
