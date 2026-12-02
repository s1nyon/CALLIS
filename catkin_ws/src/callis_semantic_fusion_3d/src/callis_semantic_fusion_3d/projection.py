"""LiDAR-to-camera projection and geometric QA overlays."""

import numpy as np
from PIL import ImageDraw


def legacy_depth_visibility(uv, z, calibration, depth):
    if (depth.encoding != "32FC1" or depth.header.frame_id != calibration.header.frame_id
            or (depth.width, depth.height) != (calibration.width, calibration.height)):
        raise ValueError("Expected legacy depth aligned with RGB")
    depth_values = np.ndarray((depth.height, depth.width),
                              dtype=">f4" if depth.is_bigendian else "<f4", buffer=depth.data,
                              strides=(depth.step, 4))
    observed = depth_values[uv[:, 1], uv[:, 0]]
    finite = np.isfinite(observed)
    depth_at_pixels = observed[finite]
    in_range = (depth_at_pixels > .3) & (depth_at_pixels < 8.)
    measured = finite.copy()
    measured[finite] = in_range
    residual = z[measured] - observed[measured]
    # A LiDAR return behind the camera's foreground surface is occluded in RGB.
    occlusion_margin_m = 0.12
    behind_surface = np.zeros(len(uv), dtype=bool)
    behind_surface[measured] = residual > occlusion_margin_m
    error = np.abs(residual[residual <= occlusion_margin_m])
    metrics = {
        "projected_pixels": len(uv),
        "pixels_with_camera_depth": len(error),
        "pixels_behind_depth_surface": int(behind_surface.sum()),
        "depth_occlusion_margin_m": occlusion_margin_m,
        "p90_abs_depth_error_before_occlusion_m": (
            float(np.percentile(np.abs(residual), 90)) if len(residual) else None
        ),
        "median_abs_depth_error_m": float(np.median(error)) if len(error) else None,
        "p90_abs_depth_error_m": float(np.percentile(error, 90)) if len(error) else None,
    }
    return uv[~behind_surface], metrics


def project(points, transform, calibration, rgb, depth=None):
    if rgb.size != (calibration.width, calibration.height):
        raise ValueError("RGB and camera calibration sizes differ")
    if calibration.distortion_model != "plumb_bob" or any(abs(value) > 1e-10 for value in calibration.D):
        raise ValueError("The preview pinhole projection requires the undistorted Gazebo camera")
    k = np.array(calibration.K).reshape((3, 3))
    xyz = (points - transform[:3, 3]) @ transform[:3, :3]
    near, far = (.3, 8.) if depth is not None else (.02, 30.)
    xyz = xyz[(xyz[:, 2] > near) & (xyz[:, 2] < far)]
    pixels = xyz @ k.T
    uv = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(int)
    visible = ((uv[:, 0] >= 0) & (uv[:, 0] < calibration.width)
               & (uv[:, 1] >= 0) & (uv[:, 1] < calibration.height))
    uv, z = uv[visible], xyz[visible, 2]
    # Draw at most the nearest LiDAR return at each pixel.
    ordered = np.argsort(z, kind="stable")
    uv, z = uv[ordered], z[ordered]
    _, keep = np.unique(uv[:, 1] * calibration.width + uv[:, 0], return_index=True)
    uv, z = uv[keep], z[keep]
    metrics = {"projected_pixels": len(uv)}
    if depth is not None:
        uv, metrics = legacy_depth_visibility(uv, z, calibration, depth)
    picture = rgb.copy()
    draw = ImageDraw.Draw(picture)
    step = max(1, len(uv) // 2400)
    for x, y in uv[::step]:
        draw.ellipse((x-1, y-1, x+1, y+1), fill=(11, 237, 196))
    return picture, metrics
