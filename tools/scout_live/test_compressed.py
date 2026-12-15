from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from .messages import depth_metres, gray_image
from .test_messages import header


def encode(array, fmt, ext=".png", prefix=b""):
    ok, data = cv2.imencode(ext, array)
    assert ok
    return NS(header=header(10), format=fmt, data=prefix + data.tobytes())


@pytest.mark.parametrize(
    "fmt", ["16UC1; compressedDepth", "16UC1; compressedDepth png"]
)
def test_optical_z(fmt):
    z = np.array([[1010, 0], [9000, 65535]], np.uint16)
    msg = encode(z, fmt, prefix=bytes(12))
    np.testing.assert_allclose(
        depth_metres(msg, metres_per_unit=0.001), [[1.01, np.nan], [9, 65.535]]
    )
    msg.data = np.frombuffer(msg.data, np.uint8)
    np.testing.assert_allclose(
        depth_metres(msg, metres_per_unit=0.0001)[1], [0.9, 6.5535]
    )


@pytest.mark.parametrize(
    "fmt", ["32FC1; compressedDepth png", "16UC1; compressedDepth rvl", "png"]
)
def test_reject_other_depth_codecs(fmt):
    with pytest.raises(ValueError):
        depth_metres(
            encode(np.ones((3, 4), np.uint16), fmt, prefix=bytes(12)),
            metres_per_unit=0.001,
        )


def test_reject_missing_depth_header_and_wrong_dtype():
    for dtype, prefix in [(np.uint8, bytes(12)), (np.uint16, b"")]:
        with pytest.raises(ValueError):
            depth_metres(
                encode(np.ones((3, 4), dtype), "16UC1; compressedDepth", prefix=prefix),
                metres_per_unit=0.001,
            )


def test_jpeg_and_png():
    color = np.zeros((12, 16, 3), np.uint8)
    color[..., 2] = 255
    for ext, fmt in [
        (".jpg", "rgb8; jpeg compressed bgr8"),
        (".png", "bgr8; png compressed bgr8"),
    ]:
        msg = encode(color, fmt, ext)
        np.testing.assert_allclose(gray_image(msg), 76, atol=1)
        msg.format = "jpeg" if ext == ".png" else "png"
        with pytest.raises(ValueError):
            gray_image(msg)


def test_reject_wrong_color_type_and_corrupt_payload():
    msg = encode(np.ones((3, 4), np.uint16), "png")
    with pytest.raises(ValueError):
        gray_image(msg)
    msg.data = b"\xff\xd8"
    msg.format = "jpeg"
    with pytest.raises(ValueError):
        gray_image(msg)
