import numpy as np
import cv2
from load_lidar import load_lidar
from load_calib import load_calibration
from visualization import visualize_depth, visualize_intensity
from visualize_labels import find_coordinates_xandy
from depth_clustering import cluster_depths

image_path = "data/kitti/image_2/image_2/000006.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")


lidar_path = "data/kitti/velodyne/velodyne/000006.bin"

label_path = "data/kitti/label_2/label_2/000006.txt"

with open(label_path, "r") as f:
    lines = f.readlines()

car_boxes = find_coordinates_xandy(lines)

points = load_lidar(lidar_path)
intensity = points[:, 3]


calib_path = "data/kitti/calib/calib/000006.txt"

P2, R0_rect, Tr_velo_to_cam = load_calibration(calib_path)


# LiDAR to camera transformation
def transform_lidar_to_camera(Tr_velo_to_cam, point_h):

    Tr_velo_to_cam_h = np.eye(4)

    Tr_velo_to_cam_h[:3, :] = Tr_velo_to_cam

    camera_view = (Tr_velo_to_cam_h @ point_h.T).T

    return camera_view


def filter_front_points(camera_view, intensity):

    front_mask = camera_view[:, 2] > 0

    intensity_front = intensity[front_mask]

    front_point_count = np.sum(front_mask)

    camera_view = camera_view[front_mask]

    return intensity_front, front_point_count, camera_view


def project_camera_to_image(R0_rect_h, camera_view, P2):

    camera_rect_h = (R0_rect_h @ camera_view.T).T

    pixel_view = (P2 @ camera_rect_h.T).T

    return camera_rect_h, pixel_view


def filter_valid_projection(pixel_view, camera_rect_h, intensity_front):

    denominator = pixel_view[:, 2]

    valid_mask = (denominator > 0) & np.isfinite(denominator)

    intensity_valid = intensity_front[valid_mask]

    valid_point_count = np.sum(valid_mask)

    pixel_view = pixel_view[valid_mask]

    camera_rect_h = camera_rect_h[valid_mask]

    return intensity_valid, valid_point_count, pixel_view, camera_rect_h


def filter_finite_points(u, v, depth, intensity_valid):

    finite_mask = np.isfinite(u) & np.isfinite(v) & np.isfinite(depth)

    intensity_finite = intensity_valid[finite_mask]

    finite_point_count = np.sum(finite_mask)

    u = u[finite_mask]

    v = v[finite_mask]

    depth = depth[finite_mask]

    return intensity_finite, finite_point_count, u, v, depth


def project_points(points, P2, R0_rect, Tr_velo_to_cam, intensity):

    xyz = points[:, :3]

    initial_point_count = points.shape[0]

    N = initial_point_count  # all points

    point_h = np.hstack([xyz, np.ones((N, 1))])

    R0_rect_h = np.eye(4)  # I @ A = A

    R0_rect_h[:3, :3] = R0_rect

    camera_view = transform_lidar_to_camera(Tr_velo_to_cam, point_h)

    intensity_front, front_point_count, camera_view = filter_front_points(
        camera_view, intensity
    )

    camera_rect_h, pixel_view = project_camera_to_image(R0_rect_h, camera_view, P2)

    intensity_valid, valid_point_count, pixel_view, camera_rect_h = (
        filter_valid_projection(pixel_view, camera_rect_h, intensity_front)
    )

    u = pixel_view[:, 0] / pixel_view[:, 2]  # Perspective projection
    v = pixel_view[:, 1] / pixel_view[:, 2]

    depth = camera_rect_h[:, 2]  # Camera depth (Z)

    intensity_finite, finite_point_count, u, v, depth = filter_finite_points(
        u, v, depth, intensity_valid
    )

    return (
        u,
        v,
        depth,
        initial_point_count,
        front_point_count,
        valid_point_count,
        finite_point_count,
        intensity_finite,
    )


(
    u,
    v,
    depth,
    initial_point_count,
    front_point_count,
    valid_point_count,
    finite_point_count,
    intensity_finite,
) = project_points(points, P2, R0_rect, Tr_velo_to_cam, intensity)

image_height = image.shape[0]
image_width = image.shape[1]


# Filter points within image boundaries
def filter_image_bounds(u, v, intensity_finite, depth, image_width, image_height):

    img_mask = (u >= 0) & (u < image_width) & (v >= 0) & (v < image_height)

    img_point_count = np.sum(img_mask)

    u = u[img_mask].astype(int)

    v = v[img_mask].astype(int)

    intensity_image = intensity_finite[img_mask]

    depth = depth[img_mask]

    return img_point_count, u, v, intensity_image, depth


img_point_count, u, v, intensity_image, depth = filter_image_bounds(
    u, v, intensity_finite, depth, image_width, image_height
)

bounding_box_masks = []
for x1, y1, x2, y2, z in car_boxes:
    bounding_box_mask = (x1 <= u) & (x2 >= u) & (y1 <= v) & (y2 >= v)

    bounding_box_masks.append(bounding_box_mask)

object_distances = []
cluster_image = image.copy()

car_numbers = 1
eps = 1.3
min_samples = 3
for mask in bounding_box_masks:
    camera_depths_in_box = depth[mask]
    u_in_box = u[mask]
    v_in_box = v[mask]
    labels = cluster_depths(camera_depths_in_box, eps, min_samples)

    unique_labels_list = np.unique(labels)
    for cluster_id in unique_labels_list:
        if cluster_id == -1:
            continue

        cluster_mask = labels == cluster_id
        cluster_depth_values = camera_depths_in_box[cluster_mask]
        cluster_u_values = u_in_box[cluster_mask]
        cluster_v_values = v_in_box[cluster_mask]

        if cluster_id == 0:
            color = (255, 0, 0)
        elif cluster_id == 1:
            color = (0, 255, 0)
        elif cluster_id == 2:
            color = (0, 0, 255)
        elif cluster_id == 3:
            color = (255, 255, 0)
        elif cluster_id == 4:
            color = (255, 0, 255)

        for point_u, point_v in zip(cluster_u_values, cluster_v_values):

            cv2.circle(cluster_image, (point_u, point_v), 1, color, -1)

        cluster_points_count = len(cluster_depth_values)
        cluster_min_value = np.min(cluster_depth_values)
        cluster_max_value = np.max(cluster_depth_values)
        cluster_median = np.median(cluster_depth_values)

        print("Points_Count:", cluster_points_count)
        print("Cluster_Min_Value: ", cluster_min_value)
        print("Cluster_Max_Value: ", cluster_max_value)
        print("Cluster_Median:", cluster_median)

        print(f"Car {car_numbers} , Cluster {cluster_id}")

    car_numbers += 1

    if len(camera_depths_in_box) == 0:
        object_distance = None
    else:
        object_distance = np.median(camera_depths_in_box)
    object_distances.append(object_distance)


print("Object distances:", object_distances)

for object_distance, (_, _, _, _, z) in zip(object_distances, car_boxes):
    error = abs(z - object_distance)
    print(error)


print(
    initial_point_count,
    front_point_count,
    valid_point_count,
    finite_point_count,
    img_point_count,
)

depth_display = visualize_depth(image.copy(), u, v, depth)

intensity_display = visualize_intensity(image.copy(), u, v, intensity_image)

combined_image = cv2.vconcat([depth_display, intensity_display])

cv2.imshow("DBSCAN Clusters", cluster_image)
cv2.imshow("Depth vs Intensity", combined_image)

cv2.waitKey(0)


cv2.destroyAllWindows()
