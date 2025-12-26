import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

class GlobalOptimizerNode(Node):
    def __init__(self):
        super().__init__('global_optimizer_node')
        
        # Subscriber nhận dữ liệu từ bộ VIO (Phần 3)
        self.sub = self.create_subscription(Odometry, '/vins/odom', self.odom_callback, 10)
        
        # Publisher xuất quỹ đạo đã được tối ưu hóa
        self.path_pub = self.create_publisher(Path, '/vins/global_path', 10)
        
        self.history_poses = [] # Lưu trữ quỹ đạo dưới dạng [x, y, z, yaw]
        self.loop_detected = False

    def odom_callback(self, msg):
        # 1. Trích xuất trạng thái 4-DOF (x, y, z, yaw)
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        euler = R.from_quat([ori.x, ori.y, ori.z, ori.w]).as_euler('xyz')
        yaw = euler[2]
        
        current_node = np.array([pos.x, pos.y, pos.z, yaw])
        self.history_poses.append(current_node)

        # 2. Phát hiện vòng lặp đơn giản (Nếu quay lại điểm cũ trong bán kính 0.5m)
        if len(self.history_poses) > 100: # Tránh phát hiện vòng lặp ngay tại điểm xuất phát
            for i, past_node in enumerate(self.history_poses[:-50]):
                dist = np.linalg.norm(current_node[:3] - past_node[:3])
                if dist < 0.3: # Phát hiện vòng lặp!
                    self.get_logger().info(f'Phát hiện vòng lặp với node thứ {i}!')
                    self.optimize_graph(i)
                    break
        
        self.publish_path()

    def optimize_graph(self, loop_idx):
        """Tối ưu hóa Pose Graph 4-DOF đơn giản"""
        n = len(self.history_poses)
        
        def cost_func(flat_params):
            nodes = flat_params.reshape((-1, 4))
            error = 0
            # Ràng buộc giữa các bước đi liên tiếp
            for i in range(1, n):
                error += np.linalg.norm(nodes[i] - nodes[i-1] - (self.history_poses[i] - self.history_poses[i-1]))**2
            # Ràng buộc vòng lặp (Điểm cuối phải khớp điểm loop_idx)
            error += np.linalg.norm(nodes[-1] - nodes[loop_idx])**2
            return error

        # Chạy bộ giải tối ưu hóa
        res = minimize(cost_func, np.array(self.history_poses).flatten(), method='BFGS')
        
        if res.success:
            self.history_poses = list(res.x.reshape((-1, 4)))
            self.get_logger().info('Tối ưu hóa toàn cục thành công!')

    def publish_path(self):
        path_msg = Path()
        path_msg.header.frame_id = 'odom'
        for p in self.history_poses:
            pose = PoseStamped()
            pose.pose.position.x = p[0]
            pose.pose.position.y = p[1]
            pose.pose.position.z = p[2]
            path_msg.poses.append(pose)
        self.path_pub.publish(path_msg)

def main():
    rclpy.init()
    rclpy.spin(GlobalOptimizerNode())
    rclpy.shutdown()

if __name__ == '__main__':
    main()