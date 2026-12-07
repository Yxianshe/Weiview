# Folder slice import

`weiview.data.inspect_slice_folder(path) -> dict` accepts a directory as a
`str` or `pathlib.Path`. It inspects **every candidate file** before any pixel
decoding or output-stack allocation. It does not modify the folder.
`load_dataset(path)` always repeats this inspection for directories, even if a
caller inspected them earlier. No cached report can bypass validation.

## Exact report contract

The report has these keys (no `valid` alias):

| Key | Python type | Meaning |
| --- | --- | --- |
| `folder` | `str` | Resolved absolute directory path. |
| `compatible` | `bool` | True only when there is at least one candidate image and all candidates pass. Use this to enable Import. |
| `files` | `list[dict]` | All candidate image records in natural filename order. |
| `errors` | `list[str]` | All file errors prefixed with filenames, or folder errors. Empty on success. |
| `ignored_files` | `int` | Number of regular files with unsupported extensions. |
| `shape` | `tuple[int, ...] \| None` | Reference slice dimensions in canonical `(Y, X)` or `(Y, X, C)` order. |
| `axes` | `str \| None` | Reference layout: `YX` or `YXC`. |
| `dtype` | `str \| None` | NumPy dtype string, e.g. `uint8`, `uint16`, `float32`. |
| `channels` | `int \| None` | Reference channel count: 1, 3, or 4. |

Each entry of `files` has exactly these keys:

| Key | Python type | Meaning |
| --- | --- | --- |
| `path` | `str` | Absolute image path. |
| `name` | `str` | Filename, including extension. |
| `shape` | `tuple[int, ...] \| None` | Original header dimensions, e.g. `(Y, X)`, `(Y, X, S)` or `(S, Y, X)`. |
| `axes` | `str \| None` | Original TIFF series axes; Pillow images use `YX` / `YXC`. |
| `dtype` | `str \| None` | NumPy dtype string derived without decoding. |
| `channels` | `int \| None` | Header sample/band count. Unsupported images can have other counts. |
| `status` | `str` | `ok` or `error`. |
| `error` | `str` | Empty on success. Otherwise the reason plus expected and actual dimensions, axes, dtype and channels when available. |

The reference is the **first structurally valid image in natural order**, not
the majority size. Files with readable but unsupported headers retain the
available header fields. Unreadable fields remain `None`. If no valid reference
exists, all four reference fields (`shape`, `axes`, `dtype`, `channels`) are
`None`. Missing/non-directory paths and empty folders return incompatible reports
with explanatory `errors` instead of raising a folder-validation exception.

For example, a valid 2D RGB file might have:

```python
{
    "path": r"E:\images\slice2.tif",
    "name": "slice2.tif",
    "shape": (480, 640, 3),
    "axes": "YXS",
    "dtype": "uint8",
    "channels": 3,
    "status": "ok",
    "error": "",
}
```

All values are JSON serializable; JSON converts shape tuples to arrays.

## Files and compatibility

- Candidate extensions, case insensitive: `.tif`, `.tiff`, `.png`, `.jpg`,
  `.jpeg`, `.bmp`. Other regular files are counted and ignored. Subdirectories
  are neither traversed nor counted in `ignored_files`.
- Filenames use natural order, so `slice2` precedes `slice10`. Equal natural
  keys use the original filename as a deterministic tie breaker.
- Supported slices are single 2D grayscale images and RGB/RGBA images. All
  slices must have identical Y/X dimensions, dtype, channel count and declared
  spatial calibration. Formats can be mixed if these properties match. RGB and
  RGBA cannot be mixed.
- TIFF RGB samples can be interleaved (`YXS` / `YXC`) or planar (`SYX` / `CYX`);
  their dimensions are compared in canonical `YXC` order. RGB photometric
  metadata and 3/4 samples are required. Plain grayscale TIFF axes must be `YX`.
- TIFF volumes, multiple series/pages, ambiguous axes, animated images, palette
  images, grayscale plus alpha (`LA`) and CMYK images are rejected explicitly.
  There is no implicit conversion, resize, dtype cast or alpha removal.
- TIFF supports nonempty real numeric and boolean slices. Pillow grayscale modes
  `1`, `L`, `I`, `I;16`, `I;16L`, `I;16B`, `F` and color modes `RGB`, `RGBA`
  retain the dtype exposed by the installed decoder. 16-bit PNG is not converted
  to 8-bit. JPEG remains a lossy source format.

TIFF inspection uses series/page headers and segment offsets/byte counts; PNG,
JPEG and BMP use Pillow headers and `verify()` without calling pixel decoding.
PNG verification also checks encoded chunk integrity. A metadata inspection
cannot detect every corruption inside a compressed pixel stream. Later decoder
failures are collected by filename and fail the entire import.

## Loading and UI integration

```python
from pathlib import Path
from weiview.data import inspect_slice_folder, load_dataset

folder = Path(r"E:\images")
report = inspect_slice_folder(folder)
# Display report["files"], report["errors"], report["ignored_files"].
# Enable Import only if report["compatible"] is True.
if report["compatible"]:
    dataset = load_dataset(folder)  # Revalidates all headers first.
```

Incompatible imports raise `ValueError` containing every offending filename and
its expected/actual descriptor. Successful imports allocate one stack with
`np.empty`, decode/map one slice at a time, copy it into the stack, and release
that slice before opening the next. There is no retained list of decoded images
and no `np.stack` copy. Canonical `TCZYX` output is a view of that stack. Folder
color axes become `ZYXC` inside the loader; `_normalize` needs no sample-axis
change. A decoded shape/dtype change since inspection also fails the whole load.

Calibration, units, channel names and image name come from the first slice via
the existing TIFF reader. All slices must agree on which axes are calibrated and
the spacing along those axes. Equivalent supported length units are converted
for comparison. Undeclared axes stay uncalibrated. PNG/JPEG/BMP folders use the
existing uncalibrated defaults. Caller spacing/axes overrides retain the existing
`load_dataset` behavior, including mandatory folder checks.
The UI dialog is owned separately; this change only supplies data APIs.

## CPU tests

Run from the project root with the existing environment and an unused scratch
leaf (pytest may replace its own `--basetemp` directory):

```powershell
$folderTemp = Join-Path $PWD 'temp/continuation-20261028/folder'
New-Item -ItemType Directory -Force -Path $folderTemp | Out-Null
$env:TEMP = $folderTemp
$env:TMP = $folderTemp
$env:TMPDIR = $folderTemp
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
& '.\.venv\Scripts\python.exe' -B -m pytest tests/test_folder_import.py -q -p no:cacheprovider --basetemp "$folderTemp/pytest"
```

`tests/test_data.py` remains unchanged, including its legacy TIFF-folder test.
Its fixture hardcodes `temp/io-tests`; for a run confined to the scratch leaf,
use a temporary copy with only that fixture root redirected to `$folderTemp`.
