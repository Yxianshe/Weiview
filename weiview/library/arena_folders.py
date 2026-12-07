"""Explicit, single-directory creation for Arena's filesystem browser."""
from pathlib import Path


def validate_folder_name(name):
    """Keep the entered name; reject paths and Windows-invalid components."""
    if not name or name in ('.', '..'):
        raise ValueError('请输入文件夹名称。')
    if any(ord(char) < 32 or char in '<>:"/\\|?*' for char in name):
        raise ValueError('名称不能包含路径分隔符、控制字符或 <>:"|?*。')
    if name.endswith(('.', ' ')):
        raise ValueError('名称不能以句点或空格结尾。')
    stem = name.split('.', 1)[0].upper()
    reserved = {'CON', 'PRN', 'AUX', 'NUL'}
    reserved.update(prefix+digit for prefix in ('COM', 'LPT') for digit in '123456789¹²³')
    if stem in reserved:
        raise ValueError('这个名称是系统保留名称，请换一个名称。')
    if len(name.encode('utf-16-le'))//2 > 255:
        raise ValueError('文件夹名称过长，请缩短名称。')
    return name


def create_folder(parent, name):
    """Create exactly one child, without overwriting or creating its parents."""
    validate_folder_name(name)
    directory = Path(parent).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(str(directory))
    target = directory/name
    target.mkdir()
    return target
