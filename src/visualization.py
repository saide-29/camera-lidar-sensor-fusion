import cv2
import numpy as np


def visualize_depth(image, u, v, depth):
    depth_clipped = np.clip(depth, 0, 40)
    depth_norm = (depth_clipped / 40 * 255).astype(np.uint8)
    depth_colors = cv2.applyColorMap(
        depth_norm.reshape(-1, 1), cv2.COLORMAP_JET
    ).reshape(-1, 3)

    for (uu, vv), color in zip(zip(u, v), depth_colors):
        cv2.circle(image, (uu, vv), 1, tuple(int(c) for c in color), -1)

    return image


def visualize_intensity(image, u, v, intensity):
    intensity_clipped = np.clip(intensity, 0, 1)
    intensity_norm = (intensity_clipped * 255).astype(np.uint8)
    intensity_colors = cv2.applyColorMap(
        intensity_norm.reshape(-1, 1), cv2.COLORMAP_JET
    ).reshape(-1, 3)

    for (uu, vv), color in zip(zip(u, v), intensity_colors):
        cv2.circle(image, (uu, vv), 1, tuple(int(c) for c in color), -1)

    return image
