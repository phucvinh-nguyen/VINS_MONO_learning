import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge
import message_filters
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

class VinsInitializerNode(Node):
    def __init__(self):
        super().__init__('vins_initializer_node')
        
        # 1. Đồng bộ hóa Camera (30Hz) và IMU (210Hz)
        self.image_sub = message_filters.Subscriber(self, Image, '/camera/image_raw')
        self.imu_sub = message_filters.Subscriber(self, Imu, '/imu/data')
        
        # Sử dụng ApproximateTimeSynchronizer để khớp timestamp gần nhất
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.image_sub, self.imu_sub], queue_size=10, slop=0.01)
        self.ts.registerCallback(self.sync_callback)

        self.bridge = CvBridge()
        self.init_buffer = [] # Lưu trữ các cửa sổ dữ liệu để tính toán
        self.is_initialized = False
        self.prev_gray = None
        self.total_parallax = 0.0 # Độ dịch chuyển tích lũy của ảnh

    def sync_callback(self, image_msg, imu_msg):
        if self.is_initialized:
            return

        # Bước A: Xử lý hình ảnh để tính độ dịch chuyển (Parallax)
        cv_image = self.bridge.imgmsg_to_cv2(image_msg, 'bgr8')
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is not None:
            # Tính KLT Optical Flow đơn giản để xem robot có di chuyển không
            p0 = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=100, qualityLevel=0.3, minDistance=7)
            if p0 is not None:
                p1, st, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None)
                if p1 is not None:
                    # Tính trung bình độ dịch chuyển của các điểm đặc trưng
                    dist = np.mean(np.linalg.norm(p1[st==1] - p0[st==1], axis=1))
                    self.total_parallax += dist

        self.prev_gray = gray

        # Bước B: Thu thập dữ liệu IMU
        acc = np.array([imu_msg.linear_acceleration.x, imu_msg.linear_acceleration.y, imu_msg.linear_acceleration.z])
        
        # Lưu vào buffer cho đến khi đủ "độ động"
        self.init_buffer.append({'acc': acc, 'parallax': self.total_parallax})

        # Bước C: Kiểm tra điều kiện khởi tạo (Ví dụ: tích lũy đủ 100 khung hình và có di chuyển)
        if len(self.init_buffer) > 100 and self.total_parallax > 50.0:
            self.get_logger().info('Đang thực hiện giải bài toán Khởi tạo...')
            self.solve_initialization()

    def solve_initialization(self):
        # Đây là nơi bạn giải hệ phương trình Ax = b để tìm Scale (s)
        # Giả lập kết quả giải thuật:
        avg_acc_norm = np.mean([np.linalg.norm(d['acc']) for d in self.init_buffer])
        
        # Trong thực tế, bạn sẽ dùng SVD để tìm Scale sao cho Acc khớp với Gravity (9.81)
        # s * dist_visual = dist_imu
        estimated_scale = 9.81 / avg_acc_norm # Ví dụ minh họa logic
        
        self.get_logger().info(f'Khởi tạo THÀNH CÔNG! Thang đo (Scale) ước tính: {estimated_scale:.4f}')
        self.is_initialized = True
        self.init_buffer.clear()

def main():
    rclpy.init()
    node = VinsInitializerNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()