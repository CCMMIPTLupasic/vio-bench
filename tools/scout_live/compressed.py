"""Decode the registered sensor_msgs/CompressedImage formats used for RGB-D replay."""

import re

import numpy as np


def _bytes(message):
    data = memoryview(message.data)
    if not data.c_contiguous or not data.nbytes:
        raise ValueError("Empty or noncontiguous compressed payload")
    return np.frombuffer(data, np.uint8)


def _decode(data, flags):
    import cv2

    try:
        pixels = cv2.imdecode(data, flags)
    except cv2.error as exc:
        raise ValueError("Invalid compressed payload") from exc
    if pixels is None:
        raise ValueError("Invalid compressed payload")
    return pixels


def compressed_gray(message):
    import cv2

    fmt = str(message.format).lower().strip()
    match = re.fullmatch(
        r"(?:(?:mono8|8uc1|rgb8|bgr8);\s*)?(jpeg|jpg|png)(?: compressed(?: (?:bgr8|rgb8|mono8))?)?",
        fmt,
    )
    if not match:
        raise ValueError("Expected 8-bit JPEG or PNG color input")
    data = _bytes(message)
    signature = b"\x89PNG\r\n\x1a\n" if match[1] == "png" else b"\xff\xd8"
    if data[: len(signature)].tobytes() != signature:
        raise ValueError("Image codec and payload disagree")
    image = _decode(data, cv2.IMREAD_UNCHANGED)
    if image.dtype != np.uint8 or (image.ndim != 2 and image.shape[2:] != (3,)):
        raise ValueError("Expected 8-bit mono or three-channel image")
    if image.ndim == 2:
        return image
    code = cv2.COLOR_RGB2GRAY if fmt.endswith("compressed rgb8") else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(image, code)


def depth_png(message):
    """16UC1 compressedDepth stores direct sensor values after a 12-byte ConfigHeader."""
    import cv2

    if not re.fullmatch(
        r"16UC1;\s*compressedDepth(?: png)?", str(message.format).strip()
    ):
        raise ValueError("Expected 16UC1 compressedDepth PNG")
    data = _bytes(message)
    if data[12:20].tobytes() != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Missing compressedDepth header or PNG")
    image = _decode(data[12:], cv2.IMREAD_UNCHANGED)
    if image.ndim != 2 or image.dtype != np.uint16:
        raise ValueError("Expected single-channel uint16 depth")
    return image
