"""Reading photos into one canonical form, and writing them back out.

Every pixel operation in this project assumes sRGB. A phone shoots Display P3 and a
camera may shoot Adobe RGB, and treating those numbers as sRGB washes the colour out, so
the conversion happens here, once, at the only door pixels come in by.
"""

import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageCms, ImageOps
from PIL.ExifTags import IFD
from pillow_heif import register_heif_opener

register_heif_opener()

SUPPORTED_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".tif", ".tiff"}
)
# What a browser cannot be handed directly.
TRANSCODED_FORMATS = frozenset({"HEIF", "HEIC", "TIFF"})

THUMBNAIL_EDGE = 640
# The longest edge the vision API uses before it downsamples anyway, so anything larger
# is bandwidth spent on nothing.
VISION_EDGE = 1568
# An image model keeps more of a face from a larger reference.
REFERENCE_EDGE = 2048

_SRGB = ImageCms.createProfile("sRGB")

_EXIF_TAGS = {
    "camera_make": 271,
    "camera_model": 272,
}
_EXIF_SUB_TAGS = {
    "exposure_time": 33434,
    "f_number": 33437,
    "iso": 34855,
    "taken_at": 36867,
    "focal_length": 37386,
    "lens": 42036,
}


def to_srgb(image: Image.Image) -> Image.Image:
    """An RGB copy of `image` with its embedded colour profile applied."""
    icc = image.info.get("icc_profile")
    rgb = image.convert("RGB")
    if not icc:
        return rgb
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        return ImageCms.profileToProfile(rgb, source, _SRGB, outputMode="RGB") or rgb
    except (ImageCms.PyCMSError, OSError):
        # A corrupt or non-RGB profile. The pixels are still the best thing available.
        return rgb


def load_rgb(path: Path) -> Image.Image:
    """Open `path` upright and in sRGB."""
    with Image.open(path) as image:
        return to_srgb(ImageOps.exif_transpose(image) or image)


def fit_within(image: Image.Image, long_edge: int) -> Image.Image:
    """A copy no larger than `long_edge`, never enlarged."""
    fitted = image.copy()
    fitted.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
    return fitted


def encode_jpeg(image: Image.Image, quality: int = 92, software: str | None = None) -> bytes:
    """JPEG bytes with full-resolution chroma and no metadata but `software`."""
    exif = Image.Exif()
    if software:
        exif[305] = software
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=0, exif=exif)
    return buffer.getvalue()


def write_thumbnail(image: Image.Image, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fit_within(image, THUMBNAIL_EDGE).save(destination, format="WEBP", quality=80)


def vision_jpeg(path: Path) -> bytes:
    """What the LLM gets: downscaled, and re-encoded so no EXIF or GPS leaves the machine."""
    return encode_jpeg(fit_within(load_rgb(path), VISION_EDGE), quality=85)


def reference_jpeg(path: Path) -> bytes:
    """What an image model gets, stripped in the same way."""
    return encode_jpeg(fit_within(load_rgb(path), REFERENCE_EDGE), quality=90)


def to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def from_array(pixels: np.ndarray) -> Image.Image:
    return Image.fromarray(pixels.astype(np.uint8), mode="RGB")


def _json_safe(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip("\x00 ")
    if isinstance(value, str):
        return value.strip("\x00 ")
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, int):
        return value
    # EXIF's `IFDRational`. A zero denominator comes back as NaN, which JSON cannot hold.
    number = float(value)
    return None if number != number else number


def exif_summary(image: Image.Image) -> dict[str, Any]:
    """The capture settings worth keeping. Unreadable or absent EXIF is just `{}`."""
    exif = image.getexif()
    sub = exif.get_ifd(IFD.Exif)
    found = {name: exif.get(tag) for name, tag in _EXIF_TAGS.items()}
    found |= {name: sub.get(tag) for name, tag in _EXIF_SUB_TAGS.items()}
    summary: dict[str, Any] = {}
    for name, value in found.items():
        if value is None:
            continue
        try:
            safe = _json_safe(value)
        except (TypeError, ValueError):
            continue
        if safe is not None:
            summary[name] = safe
    return summary


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# What decoding the pixels and their colour needs. Text, EXIF, XMP, timestamps and C2PA's
# `caBX` are none of it, and neither is any chunk this list has never heard of.
_PNG_KEPT = frozenset(
    {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"sRGB", b"gAMA", b"cHRM", b"iCCP", b"sBIT"}
)
_JPEG_SOI = b"\xff\xd8"
_JPEG_EOI = 0xD9
_JPEG_SOS = 0xDA
_JPEG_COMMENT = 0xFE
_JPEG_RESTARTS = range(0xD0, 0xD8)
_JPEG_APPS = range(0xE0, 0xF0)
# The only application segments a decoder reads: JFIF's header, the colour profile, and
# Adobe's colour-transform flag. EXIF and XMP (APP1) and C2PA's JUMBF (APP11) are dropped.
_JPEG_KEPT_APPS = {0xE0: b"JFIF\x00", 0xE2: b"ICC_PROFILE\x00", 0xEE: b"Adobe"}


def _strip_png(data: bytes) -> bytes:
    kept = [_PNG_SIGNATURE]
    position = len(_PNG_SIGNATURE)
    while position + 12 <= len(data):
        length = int.from_bytes(data[position : position + 4], "big")
        kind = data[position + 4 : position + 8]
        end = position + 12 + length
        if end > len(data):
            break
        if kind in _PNG_KEPT:
            kept.append(data[position:end])
        if kind == b"IEND":
            return b"".join(kept)
        position = end
    raise ValueError("the PNG is truncated: it has no end chunk")


def _keeps_jpeg_segment(marker: int, payload: bytes) -> bool:
    if marker in _JPEG_APPS:
        signature = _JPEG_KEPT_APPS.get(marker)
        return signature is not None and payload.startswith(signature)
    return marker != _JPEG_COMMENT


def _jpeg_scan_end(data: bytes, position: int) -> int:
    """Where the entropy-coded data starting at `position` gives way to the next marker."""
    while True:
        found = data.find(b"\xff", position)
        if found == -1 or found + 1 >= len(data):
            raise ValueError("the JPEG is truncated inside its image data")
        following = data[found + 1]
        if following != 0x00 and following not in _JPEG_RESTARTS:
            return found
        position = found + 2


def _strip_jpeg(data: bytes) -> bytes:
    kept = [_JPEG_SOI]
    position = len(_JPEG_SOI)
    while position + 2 <= len(data):
        if data[position] != 0xFF:
            raise ValueError(f"the JPEG has no marker at byte {position}")
        marker = data[position + 1]
        if marker == 0xFF:  # fill byte before a marker
            position += 1
            continue
        if marker == _JPEG_EOI:
            # Anything after the end of the image is dropped with the rest.
            kept.append(data[position : position + 2])
            return b"".join(kept)
        if marker in _JPEG_RESTARTS or marker == 0x01:
            kept.append(data[position : position + 2])
            position += 2
            continue
        length = int.from_bytes(data[position + 2 : position + 4], "big")
        end = position + 2 + length
        if length < 2 or end > len(data):
            raise ValueError(f"the JPEG's segment at byte {position} runs past its end")
        if _keeps_jpeg_segment(marker, data[position + 4 : end]):
            kept.append(data[position:end])
        position = end
        if marker == _JPEG_SOS:
            scan_end = _jpeg_scan_end(data, position)
            kept.append(data[position:scan_end])
            position = scan_end
    raise ValueError("the JPEG is truncated: it has no end marker")


def strip_metadata(data: bytes) -> bytes:
    """`data` with every stamp left by whatever made it removed, and its pixels untouched.

    AI generators stamp what they make: C2PA content credentials, XMP, EXIF, PNG text. This
    works on the file's chunks and segments rather than re-encoding it, so not one pixel
    changes, and it keeps by allowlist, so a stamp nobody has seen yet goes too. Only the
    colour profile stays, since the colours mean nothing without it.

    Raises `ValueError` for a format it cannot vouch for, rather than passing it through.
    """
    if data.startswith(_PNG_SIGNATURE):
        return _strip_png(data)
    if data.startswith(_JPEG_SOI):
        return _strip_jpeg(data)
    raise ValueError("only PNG and JPEG can have their metadata removed")


def parse_taken_at(value: Any) -> datetime | None:
    """EXIF's `YYYY:MM:DD HH:MM:SS`, which carries no zone; recorded as if UTC."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, "%Y:%m:%d %H:%M:%S").replace(tzinfo=UTC)
    except ValueError:
        return None
