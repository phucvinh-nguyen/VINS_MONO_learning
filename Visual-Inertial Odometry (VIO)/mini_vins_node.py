import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
import message_filters
import cv2
import numpy as np
from scipy.optimize import minimize # Cần: pip install scipy
import sys

class RealVioNode(Node):
    def __init__(self):
        super().__init__('real_vio_node')
        self.get_logger().info('--- KHỞI TẠO HỆ THỐNG VIO ---')

        # 1. Thông số Camera (D455) - CẦN CHỈNH ĐÚNG THEO CALIB CỦA BẠN
        self.K = np.array([[600.0, 0, 320.0], 
                           [0, 600.0, 240.0], 
                           [0, 0, 1.0]])

        # 2. Cấu hình Subscriber & Đồng bộ hóa
        # Tăng queue_size và slop (0.1s) để dễ khớp dữ liệu hơn
        self.img_sub = message_filters.Subscriber(self, Image, '/camera/image_raw')
        self.imu_sub = message_filters.Subscriber(self, Imu, '/imu/data')
        
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.img_sub, self.imu_sub], queue_size=30, slop=0.1)
        self.ts.registerCallback(self.process_vio)

        self.bridge = CvBridge()
        self.prev_gray = None
        self.prev_pts = None
        self.state_pos = np.zeros(3)
        self.state_vel = np.zeros(3)
        
        self.odom_pub = self.create_publisher(Odometry, '/vins/odom', 10)
        self.get_logger().info('Đang đợi dữ liệu đồng bộ (Camera + IMU)...')

    def process_vio(self, img_msg, imu_msg):
        # Hàm này sẽ CHỈ CHẠY khi nhận được cả 2 dữ liệu khớp nhau
        try:
            curr_frame = self.bridge.imgmsg_to_cv2(img_msg, 'bgr8')
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            
            # Đọc IMU và trừ trọng lực (giả định robot phẳng)
            acc = np.array([imu_msg.linear_acceleration.x, 
                           imu_msg.linear_acceleration.y, 
                           imu_msg.linear_acceleration.z - 9.81])

            if self.prev_gray is None:
                self.prev_gray = curr_gray
                self.prev_pts = cv2.goodFeaturesToTrack(curr_gray, 100, 0.3, 7)
                self.get_logger().info('Đã nhận khung hình đầu tiên. Đang bắt đầu tracking...')
                return

            # Tracking điểm đặc trưng
            curr_pts, st, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, curr_gray, self.prev_pts, None)
            
            if curr_pts is None or len(curr_pts[st==1]) < 8:
                self.get_logger().warn('Mất dấu đặc trưng! Đang tìm lại...')
                self.prev_pts = cv2.goodFeaturesToTrack(curr_gray, 100, 0.3, 7)
                return

            valid_prev = self.prev_pts[st == 1]
            valid_curr = curr_pts[st == 1]

            # Xử lý hình học (Essential Matrix)
            E, mask = cv2.findEssentialMat(valid_curr, valid_prev, self.K, method=cv2.RANSAC, prob=0.99, threshold=1.0)
            if E is None or E.shape != (3,3):
                return
            
            _, R_cam, t_cam, _ = cv2.recoverPose(E, valid_curr, valid_prev, self.K)

            # Tối ưu hóa dung hợp (Fusion)
            def vio_cost(params):
                s, vx, vy, vz = params[0], params[1], params[2], params[3]
                v_guess = np.array([vx, vy, vz])
                dt = 0.033
                pos_imu = self.state_pos + v_guess * dt + 0.5 * acc * (dt**2)
                pos_cam = self.state_pos + (R_cam @ t_cam).flatten() * s
                return np.linalg.norm(pos_imu - pos_cam)

            res = minimize(vio_cost, [1.0, 0.0, 0.0, 0.0])
            
            # Cập nhật trạng thái
            self.state_pos += (R_cam @ t_cam).flatten() * res.x[0]
            self.state_vel = res.x[1:4]

            # Publish Odom
            self.publish_odom(img_msg.header.stamp)

            # Chuẩn bị cho khung hình kế tiếp
            self.prev_gray = curr_gray
            self.prev_pts = cv2.goodFeaturesToTrack(curr_gray, 100, 0.3, 7)

        except Exception as e:
            self.get_logger().error(f'Lỗi hệ thống: {e}')

    def publish_odom(self, stamp):
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = 'odom'
        msg.pose.pose.position.x = self.state_pos[0]
        msg.pose.pose.position.y = self.state_pos[1]
        msg.pose.pose.position.z = self.state_pos[2]
        self.odom_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = RealVioNode()
    try:
        rclpy.spin(node) # GIỮ NODE KHÔNG BỊ TẮT
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()