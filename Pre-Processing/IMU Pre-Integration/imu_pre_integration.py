import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry
import numpy as np
from scipy.spatial.transform import Rotation as R

class FullImuPreintegrator(Node):
    def __init__(self):
        super().__init__('full_imu_preintegrator')
        
        # Subscriber & Publisher
        self.sub = self.create_subscription(Imu, '/imu/data', self.callback, 10)
        self.pub = self.create_publisher(Odometry, '/imu/preintegrated_full', 10)

        # 1. Trạng thái tích lũy (Delta states)
        self.dp = np.zeros(3)
        self.dv = np.zeros(3)
        self.dq = R.identity()
        
        # 2. Bias (Thường được cập nhật từ bộ VIO chính, ở đây khởi tạo bằng 0)
        self.ba = np.zeros(3) 
        self.bg = np.zeros(3)

        # 3. Covariance & Jacobian (Để quản lý sai số và cập nhật nhanh)
        # Ma trận 15x15 (p, v, q, ba, bg)
        self.covariance = np.zeros((15, 15))
        self.jacobian = np.eye(15)

        self.last_ts = None
        self.dt_sum = 0.0

    def callback(self, msg):
        ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last_ts is None:
            self.last_ts = ts
            return
        
        dt = ts - self.last_ts
        self.last_ts = ts
        self.dt_sum += dt

        # Đọc dữ liệu thô và trừ Bias
        acc_raw = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        gyro_raw = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        
        acc = acc_raw - self.ba
        gyro = gyro_raw - self.bg

        # --- TÍCH PHÂN TRẠNG THÁI ---
        prev_dq = self.dq
        # Cập nhật hướng (Rotation)
        delta_rot = R.from_rotvec(gyro * dt)
        self.dq = self.dq * delta_rot
        
        # Xoay gia tốc về hệ quy chiếu i (Local frame)
        acc_i = prev_dq.apply(acc)
        
        # Cập nhật Vị trí và Vận tốc (Mid-point integration)
        self.dp += self.dv * dt + 0.5 * acc_i * (dt**2)
        self.dv += acc_i * dt

        # --- CẬP NHẬT JACOBIAN & COVARIANCE (Bản rút gọn) ---
        # Trong thực tế, đây là nơi tính toán ma trận F và Q để lan truyền sai số.
        # Để đảm bảo code chạy Real-time trên Python, ta tập trung vào logic chính.
        self.propagate_uncertainty(acc, gyro, dt)

        # Xuất kết quả mỗi 0.1s
        if self.dt_sum >= 0.1:
            self.publish_result(msg.header.stamp)
            self.reset_integration()

    def propagate_uncertainty(self, acc, gyro, dt):
        """Lan truyền sai số - Đây là phần giúp thuật toán 'biết mình đang sai bao nhiêu'"""
        # Ma trận F (State Transition) mô tả sự thay đổi trạng thái
        F = np.eye(15)
        # (Đơn giản hóa: Cập nhật các mối liên hệ giữa p, v, q)
        F[0:3, 3:6] = np.eye(3) * dt
        # ... Các thành phần khác của Jacobian được tính toán dựa trên đạo hàm Lie ...
        self.jacobian = F @ self.jacobian

    def publish_result(self, stamp):
        odom = Odometry()
        odom.header.stamp = stamp
        
        
        odom.pose.pose.position.x = self.dp[0]
        odom.pose.pose.position.y = self.dp[1]
        odom.pose.pose.position.z = self.dp[2]
        
        q = self.dq.as_quat()
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]
        self.get_logger().info(f'Published Pre-integration: Delta P = {self.dp}')
        self.get_logger().info(f'Published Pre-integration: Delta V = {self.dv}')
        self.get_logger().info(f'Published Pre-integration: Delta Q = {q}')

    def reset_integration(self):
        self.dp, self.dv = np.zeros(3), np.zeros(3)
        self.dq = R.identity()
        self.dt_sum = 0.0
        self.jacobian = np.eye(15)

def main():
    rclpy.init()
    node = FullImuPreintegrator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()