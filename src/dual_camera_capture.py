import cv2
import time
import threading
from collections import deque

class SyncedDualCamera:
    """双摄像头同步捕获器"""
    def __init__(self, primary_id=0, secondary_id=1, buffer_size=5):
        # 关键修改：强制使用DShow驱动，避开MSMF
        self.primary_cap = cv2.VideoCapture(primary_id, cv2.CAP_DSHOW)
        self.secondary_cap = cv2.VideoCapture(secondary_id, cv2.CAP_DSHOW)
        
        # 设置参数
        self.primary_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.primary_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.primary_cap.set(cv2.CAP_PROP_FPS, 15)
        
        self.secondary_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 160)  # zai 降
        self.secondary_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 120)
        self.secondary_cap.set(cv2.CAP_PROP_FPS, 15)
        
        # 添加硬件检查
        if not self.primary_cap.isOpened():
            raise RuntimeError("❌ 主摄像头打不开！尝试ID改为-1")
        if not self.secondary_cap.isOpened():
            raise RuntimeError("❌ GC0308打不开！尝试降级为单摄像头")

        # 帧缓冲区
        self.primary_buffer = deque(maxlen=buffer_size)
        self.secondary_buffer = deque(maxlen=buffer_size)
        self.lock = threading.Lock()
        
        # 同步阈值（33ms = 1帧 @ 30fps）
        self.sync_threshold = 0.033
        
        # 启动捕获线程
        self.running = True
        self.primary_thread = threading.Thread(target=self._capture_primary, daemon=True)
        self.secondary_thread = threading.Thread(target=self._capture_secondary, daemon=True)
        
    def _capture_primary(self):
        """捕获主摄像头"""
        while self.running:
            ret, frame = self.primary_cap.read()
            if ret:
                with self.lock:
                    self.primary_buffer.append({
                        'frame': frame,
                        'timestamp': time.time()
                    })
    
    def _capture_secondary(self):
        """捕获副摄像头（GC0308）"""
        while self.running:
            ret, frame = self.secondary_cap.read()
            if ret:
                with self.lock:
                    self.secondary_buffer.append({
                        'frame': frame,
                        'timestamp': time.time()
                    })
    
    def start(self):
        """启动双摄像头捕获"""
        self.primary_thread.start()
        self.secondary_thread.start()
        print("✅ 双摄像头捕获线程已启动")
    
    def get_synced_frames(self):
        """获取时间同步的帧对"""
        with self.lock:
            if not self.primary_buffer or not self.secondary_buffer:
                return None, None
            
            # 取最新帧
            primary_latest = self.primary_buffer[-1]
            secondary_latest = self.secondary_buffer[-1]
            
            # 计算时间差
            time_diff = abs(primary_latest['timestamp'] - secondary_latest['timestamp'])
            
            if time_diff < self.sync_threshold:
                # 时间同步，返回帧对
                return primary_latest['frame'], secondary_latest['frame']
            elif primary_latest['timestamp'] > secondary_latest['timestamp']:
                # 主摄像头领先，丢弃旧帧
                self.secondary_buffer.clear()
                return None, None
            else:
                # 副摄像头领先，丢弃旧帧
                self.primary_buffer.clear()
                return None, None
    
    def stop(self):
        """停止捕获"""
        self.running = False
        self.primary_thread.join(timeout=1)
        self.secondary_thread.join(timeout=1)
        self.primary_cap.release()
        self.secondary_cap.release()
        print("🛑 双摄像头已释放")

# 测试代码
if __name__ == "__main__":
    camera = SyncedDualCamera(primary_id=0, secondary_id=1)
    camera.start()
    
    print("测试双摄像头同步（按Q退出）...")
    start_time = time.time()
    synced_frames = 0
    
    try:
        while True:
            frame_primary, frame_secondary = camera.get_synced_frames()
            
            if frame_primary is not None and frame_secondary is not None:
                synced_frames += 1
                
                # 可视化同步状态
                h, w = frame_primary.shape[:2]
                sec_h, sec_w = frame_secondary.shape[:2]
                
                # 缩放GC0308画面
                scale = 0.3
                small_sec = cv2.resize(frame_secondary, (int(sec_w*scale), int(sec_h*scale)))
                
                # 叠加到右下角
                x_offset = w - small_sec.shape[1] - 10
                y_offset = h - small_sec.shape[0] - 10
                frame_primary[y_offset:y_offset+small_sec.shape[0], 
                             x_offset:x_offset+small_sec.shape[1]] = small_sec
                
                # 显示同步信息
                sync_rate = synced_frames / (time.time() - start_time + 0.001)
                cv2.putText(frame_primary, f"Sync Rate: {sync_rate:.1f} fps", 
                           (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                
                cv2.imshow("Synced Dual Camera", frame_primary)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        camera.stop()
        cv2.destroyAllWindows()