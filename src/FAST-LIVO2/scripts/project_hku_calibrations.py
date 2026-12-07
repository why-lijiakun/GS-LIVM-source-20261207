#!/usr/bin/env python3

import argparse
from pathlib import Path

import cv2
import genpy.dynamic
import numpy as np
import rosbag
import rospy
import yaml


class MessageDecoder:
    def __init__(self):
        self.message_classes = {}

    def decode(self, raw_message, connection_header):
        datatype, serialized, _, _, message_class = raw_message
        if message_class is None:
            cache_key = (datatype, connection_header["md5sum"])
            if cache_key not in self.message_classes:
                generated = genpy.dynamic.generate_dynamic(
                    datatype, connection_header["message_definition"]
                )
                self.message_classes[cache_key] = generated[datatype]
            message_class = self.message_classes[cache_key]
        message = message_class()
        message.deserialize(serialized)
        return message


def load_calibration(name, sensor_path, camera_path):
    with Path(sensor_path).open("r", encoding="utf-8") as stream:
        sensor = yaml.safe_load(stream)
    with Path(camera_path).open("r", encoding="utf-8") as stream:
        camera = yaml.safe_load(stream)

    extrinsics = sensor["extrin_calib"]
    return {
        "name": name,
        "rotation": np.asarray(extrinsics["Rcl"], dtype=np.float64).reshape(3, 3),
        "translation": np.asarray(extrinsics["Pcl"], dtype=np.float64),
        "image_time_offset": float(sensor["time_offset"]["img_time_offset"]),
        "camera_matrix": np.asarray(
            [
                [camera["cam_fx"], 0.0, camera["cam_cx"]],
                [0.0, camera["cam_fy"], camera["cam_cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        "distortion": np.asarray(
            [camera["cam_d0"], camera["cam_d1"], camera["cam_d2"], camera["cam_d3"]],
            dtype=np.float64,
        ),
    }


def read_nearest_message(bag, topic, target_time, decoder, radius=0.16):
    start = rospy.Time.from_sec(target_time - radius)
    end = rospy.Time.from_sec(target_time + radius)
    nearest = None
    for bag_message in bag.read_messages(
        topics=[topic],
        start_time=start,
        end_time=end,
        raw=True,
        return_connection_header=True,
    ):
        message = decoder.decode(bag_message.message, bag_message.connection_header)
        message_time = message.header.stamp.to_sec()
        delta = abs(message_time - target_time)
        if nearest is None or delta < nearest[0]:
            nearest = (delta, message_time, message)
    if nearest is None:
        raise RuntimeError(f"No {topic} message near {target_time:.6f}")
    return nearest


def decode_image(message):
    encoded = np.frombuffer(message.data, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("OpenCV could not decode the compressed image")
    return image


def livox_points(message):
    return np.asarray([(point.x, point.y, point.z) for point in message.points], dtype=np.float64)


def project_points(points, calibration, image_shape):
    camera_points = (calibration["rotation"] @ points.T).T + calibration["translation"]
    in_front = camera_points[:, 2] > 0.5
    camera_points = camera_points[in_front]
    pixels, _ = cv2.projectPoints(
        camera_points,
        np.zeros(3),
        np.zeros(3),
        calibration["camera_matrix"],
        calibration["distortion"],
    )
    pixels = pixels.reshape(-1, 2)
    height, width = image_shape[:2]
    inside = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )
    return pixels[inside], camera_points[inside, 2]


def overlay_projection(image, pixels, depth, label):
    overlay = image.copy()
    if depth.size:
        low, high = np.percentile(depth, [2, 98])
        normalized = np.clip((depth - low) / max(high - low, 1e-6), 0.0, 1.0)
        colors = cv2.applyColorMap(
            np.asarray(255.0 * (1.0 - normalized), dtype=np.uint8), cv2.COLORMAP_TURBO
        ).reshape(-1, 3)
        for pixel, color in zip(np.rint(pixels).astype(np.int32), colors):
            cv2.circle(overlay, tuple(pixel), 1, color.tolist(), -1, cv2.LINE_AA)
    cv2.putText(
        overlay,
        label,
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        label,
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return overlay


def gradient_score(image, pixels):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gradient_x, gradient_y)
    if not len(pixels):
        return 0.0, 0.0
    coordinates = np.rint(pixels).astype(np.int32)
    coordinates[:, 0] = np.clip(coordinates[:, 0], 0, image.shape[1] - 1)
    coordinates[:, 1] = np.clip(coordinates[:, 1], 0, image.shape[0] - 1)
    samples = magnitude[coordinates[:, 1], coordinates[:, 0]]
    strong_threshold = np.percentile(magnitude, 90)
    return float(np.mean(samples)), float(np.mean(samples >= strong_threshold))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True)
    parser.add_argument(
        "--calibration",
        action="append",
        nargs=3,
        required=True,
        metavar=("NAME", "SENSOR_YAML", "CAMERA_YAML"),
    )
    parser.add_argument("--offset", type=float, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    calibrations = [load_calibration(*values) for values in args.calibration]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    decoder = MessageDecoder()
    image_topic = "/camera/image_color/compressed"
    lidar_topic = "/livox/lidar"

    with rosbag.Bag(args.bag) as bag:
        bag_start = bag.get_start_time()
        for offset in args.offset:
            _, image_time, image_message = read_nearest_message(
                bag, image_topic, bag_start + offset, decoder
            )
            image = decode_image(image_message)
            panels = [image]
            cv2.putText(
                panels[0],
                f"raw image +{offset:.1f}s",
                (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            for calibration in calibrations:
                target_lidar_time = image_time + calibration["image_time_offset"]
                lidar_delta, lidar_time, lidar_message = read_nearest_message(
                    bag, lidar_topic, target_lidar_time, decoder
                )
                points = livox_points(lidar_message)
                pixels, depth = project_points(points, calibration, image.shape)
                gradient_mean, strong_fraction = gradient_score(image, pixels)
                label = (
                    f"{calibration['name']} n={len(pixels)} dt={lidar_time-target_lidar_time:+.3f}s "
                    f"grad={gradient_mean:.1f}/{strong_fraction:.3f}"
                )
                overlay = overlay_projection(image, pixels, depth, label)
                panels.append(overlay)
                output_name = f"offset_{offset:05.1f}_{calibration['name']}.jpg"
                cv2.imwrite(str(args.output_dir / output_name), overlay)
                print(label)

            comparison = cv2.hconcat(panels)
            cv2.imwrite(
                str(args.output_dir / f"offset_{offset:05.1f}_comparison.jpg"), comparison
            )


if __name__ == "__main__":
    main()
