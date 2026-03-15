"""
ros2_publisher.py
Subscribes to /camera/image_raw, runs YOLOv8 cone detection,
projects detections into vehicle frame, and publishes to /cone_positions.

Classes:
    0 — blue_cone   (left boundary)
    1 — yellow_cone (right boundary)
    2 — orange_cone (start/finish)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseArray, Pose
from cv_bridge import CvBridge
from ultralytics import YOLO
import numpy as np
import cv2


# Calibrated homography: image px → vehicle frame (m)
# Replace with your own calibration matrix
H_IMAGE_TO_VEHICLE = np.array([
    [ 0.002, 0.000, -0.640],
    [ 0.000, 0.002, -0.360],
    [ 0.000, 0.000,  1.000],
], dtype=np.float64)


def bbox_to_vehicle_coords(cx_px: float, cy_px: float) -> tuple[float, float]:
    """Project image pixel centre to vehicle XY using homography."""
    pt = np.array([cx_px, cy_px, 1.0])
    vpt = H_IMAGE_TO_VEHICLE @ pt
    return float(vpt[0] / vpt[2]), float(vpt[1] / vpt[2])


class ConeDetectionNode(Node):
    def __init__(self, weights: str = "models/best.pt", conf: float = 0.4):
        super().__init__("cone_detection_node")
        self.bridge  = CvBridge()
        self.model   = YOLO(weights)
        self.conf    = conf

        self.sub = self.create_subscription(
            Image, "/camera/image_raw", self.image_callback, 10)
        self.pub = self.create_publisher(
            PoseArray, "/cone_positions", 10)

        self.get_logger().info(f"Cone detection node started (weights={weights})")

    def image_callback(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        results = self.model.predict(frame, conf=self.conf, verbose=False)

        pose_array = PoseArray()
        pose_array.header.stamp    = self.get_clock().now().to_msg()
        pose_array.header.frame_id = "base_link"

        for box in results[0].boxes:
            cls  = int(box.cls[0].item())
            xyxy = box.xyxy[0].cpu().numpy()
            cx   = (xyxy[0] + xyxy[2]) / 2.0
            cy   = (xyxy[1] + xyxy[3]) / 2.0

            vx, vy = bbox_to_vehicle_coords(cx, cy)

            p = Pose()
            p.position.x = vx
            p.position.y = vy
            # Encode class in z: 0 = blue/left, 1 = yellow/right, 2 = orange
            p.position.z = float(cls)
            p.orientation.w = 1.0
            pose_array.poses.append(p)

        self.pub.publish(pose_array)


def main():
    rclpy.init()
    node = ConeDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
