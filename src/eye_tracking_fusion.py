import cv2
import numpy as np
from ultralytics import YOLO
import torch
import segmentation_models_pytorch as smp
import time
import csv
from dual_camera_capture import SyncedDualCamera
from pathlib import Path
from collections import deque

class HeterogeneousEyeTracker:
    """
    异构双摄像头眼动追踪器
    - GC0308: 瞳孔专用检测（高精度）
    - 笔记本摄像头: 人脸/头部姿态（上下文）
    """
    
    def __init__(self):
        print("🚀 初始化异构双摄像头系统...")
        self.frame_counter = 0

        # 1. GC0308专用瞳孔检测器（小模型，快速度）
        print("1. 加载GC0308瞳孔检测器...")
        self.pupil_detector_gc0308 = self._load_gc0308_pupil_model()
        
        # 2. 笔记本摄像头人脸检测器
        print("2. 加载笔记本人脸检测器...")
        self.face_model = YOLO('runs/detect/face_detection6/weights/best.pt')
        self.face_model.conf = 0.6
        
        # 3. 双摄像头同步器
        print("3. 初始化摄像头同步器...")
        self.camera = SyncedDualCamera(primary_id=0, secondary_id=1)
        
        # 4. GC0308瞳孔检测器历史
        self.history = deque(maxlen=5)  # 用于瞳孔位置平滑

        # 5. 空间校准参数（从camera_overlap.txt读取）
        self.gc0308_to_primary = self._load_calibration()

         # 6. 最新注视点（用于get_current_gaze）
        self.last_gaze_point = None  
        
        print("✅ 系统初始化完成")
    
    def _load_gc0308_pupil_model(self):
        """加载轻量级瞳孔检测模型（针对GC0308优化）"""
        # GC0308图像是320x240的瞳孔特写，不需要复杂模型
        # 使用简化版UNet或传统图像处理即可
        
        # 方案A：轻量级UNet（1/4参数量）
        model = smp.Unet(encoder_name="mobilenet_v2", encoder_weights=None, 
                    in_channels=3, classes=1)
        try:
            model.load_state_dict(torch.load("models/unet_pupil_light.pth", 
                               map_location='cpu', 
                               weights_only=True))
            model.eval()
            print("   ✅ 轻量级UNet加载成功")
            return model
        except:
            print("   ⚠️  轻量级模型不存在，使用传统方法")
            return None
    
    def _load_calibration(self):
        """加载双摄像头空间校准参数"""
        try:
            with open("camera_overlap.txt", 'r') as f:
                lines = f.readlines()
                for line in lines:
                    if line.startswith("glasses:"):
                        # 格式: glasses: (x1, y1, x2, y2)
                        coords = eval(line.split(":")[1].strip())
                        return {
                            'roi_in_primary': coords,  # GC0308在笔记本画面中的位置
                            'scale_x': 320 / (coords[2] - coords[0]),  # 320是GC0308宽度
                            'scale_y': 240 / (coords[3] - coords[1])   # 240是GC0308高度
                        }
        except:
            print("⚠️  未找到校准文件，使用默认参数")
            return {
                'roi_in_primary': (50, 60, 590, 420),
                'scale_x': 0.6,
                'scale_y': 0.6
            }
    
    def detect_pupil_gc0308(self, gc0308_frame):
        """为IR摄像头优化的传统方法带动态阈值"""
        if gc0308_frame is None:
            return None
    
        # IR图像通常是灰度且瞳孔极暗，直接阈值即可
        gray = cv2.cvtColor(gc0308_frame, cv2.COLOR_BGR2GRAY)
    
        # 计算图像统计（核心：动态阈值）
        mean_val = np.mean(gray)
        std_val = np.std(gray)

        # 动态阈值公式：mean - 1.5*std，下限30
        dynamic_thresh = max(30, int(mean_val - 1.5 * std_val))
         
        # 如果标准差太小（画面太平），用OTSU回退
        if std_val < 5:
            _, thresh = cv2.threshold(gray, 0, 255, 
                                     cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, thresh = cv2.threshold(gray, dynamic_thresh, 255, 
                                     cv2.THRESH_BINARY_INV)
    
        # 调试输出（每30帧打印一次，避免刷屏）
        if hasattr(self, 'frame_counter'):
            self.frame_counter += 1
        else:
            self.frame_counter = 0
    
        if self.frame_counter % 30 == 0:
            print(f"【动态阈值】值: {dynamic_thresh}, 图像均值: {mean_val:.1f}, 标准差: {std_val:.1f}")
    
        # 形态学操作：去噪点
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
    
        # 选择标准：面积最大 + 近圆形 + 在画面中心区域
        best = None
        best_score = 0
    
        frame_h, frame_w = gc0308_frame.shape[:2]

        if self.history:
            last_area = np.pi * self.history[-1][2]**2
            current_area = np.pi * radius**2
    
            # 面积突变 > 50% = 眨眼
            if abs(current_area - last_area) / last_area > 0.5:
                print("👁️ 眨眼检测到，跳过本帧")
                return None  # 眨眼时不返回数据
    
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 30 or area > 5000:  # 瞳孔面积范围（320x240下）
                continue
        
            # 圆形度
            perimeter = cv2.arcLength(cnt, True)
            circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        
            # 位置权重：越靠近中心分越高
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            dist_from_center = ((x - frame_w/2)**2 + (y - frame_h/2)**2)**0.5
            location_score = max(0, 1 - dist_from_center / (frame_w/2))
        
            # 综合评分
            score = area * circularity * location_score
        
            if score > best_score:
                best_score = score
                best = cnt
    
        if best is not None:
            (x, y), radius = cv2.minEnclosingCircle(best)
            return int(x), int(y), int(radius)
    
        return None
    
    def detect_face_primary(self, primary_frame):
        """笔记本摄像头检测人脸"""
        results = self.face_model(primary_frame, verbose=False)[0]
        if len(results.boxes) == 0:
            return None
        
        # 选择最靠近画面中心的人脸（最可能是用户）
        frame_h, frame_w = primary_frame.shape[:2]
        center_x, center_y = frame_w // 2, frame_h // 2
        
        best_face = None
        min_dist = float('inf')
        
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            face_center_x = (x1 + x2) // 2
            face_center_y = (y1 + y2) // 2
            
            dist = ((face_center_x - center_x)**2 + 
                   (face_center_y - center_y)**2)**0.5
            
            if dist < min_dist:
                min_dist = dist
                best_face = {
                    'bbox': (x1, y1, x2, y2),
                    'confidence': float(box.conf[0]),
                    'center': (face_center_x, face_center_y)
                }
        
        return best_face
    
    def fuse_gaze_data(self, pupil_gc0308, face_primary):
        """融合双摄像头数据"""
        if pupil_gc0308 is None and face_primary is None:
            return None, 0.0
        
        # 情况1：GC0308成功，笔记本失败 → 依赖GC0308
        if pupil_gc0308 is not None and face_primary is None:
            px, py, pr = pupil_gc0308
            return (px, py), 0.6  # 置信度0.6
        
        # 情况2：GC0308失败，笔记本成功 → 降级为2D追踪
        if pupil_gc0308 is None and face_primary is not None:
            fx, fy = face_primary['center']
            return (fx, fy), 0.4  # 置信度0.4
        
        # 情况3：双成功 → 智能融合
        if pupil_gc0308 is not None and face_primary is not None:
            px, py, pr = pupil_gc0308
            
            # 将GC0308坐标映射到笔记本画面
            calib = self.gc0308_to_primary
            roi_x1, roi_y1, roi_x2, roi_y2 = calib['roi_in_primary']
            
            # 映射到笔记本画面坐标系
            mapped_px = roi_x1 + px * calib['scale_x']
            mapped_py = roi_y1 + py * calib['scale_y']
            
            # 加权融合（GC0308权重更高，因为瞳孔更精确）
            fx, fy = face_primary['center']
            fused_x = 0.7 * mapped_px + 0.3 * fx
            fused_y = 0.7 * mapped_py + 0.3 * fy
            
            return (fused_x, fused_y), 0.85  # 高置信度
        
        self.last_gaze_point = gaze_point  # 保存
        return gaze_point, confidence

        return None, 0.0
    
    def get_current_gaze(self):
        return self.last_gaze_point

    def run_calibration(self):
        """启动校准"""
        calibrator = FourPointCalibrator(self)
        calibrator.run_calibration()

    def run(self):
        """主运行循环"""
        self.camera.start()
        
        print("\n📹 异构双摄像头眼动追踪启动")
        print("📌 操作说明：")
        print("   Q - 退出")
        print("   S - 保存数据")
        print("="*50)
        
        try:
            while True:
                primary_frame, gc0308_frame = self.camera.get_synced_frames()
                
                if primary_frame is None or gc0308_frame is None:
                    continue
                
                # 并行检测
                pupil_data = self.detect_pupil_gc0308(gc0308_frame)
                face_data = self.detect_face_primary(primary_frame)
                
                # 融合
                gaze_point, confidence = self.fuse_gaze_data(pupil_data, face_data)
                
                # 状态面板（左上角）
                status_panel = np.zeros((120, 300, 3), dtype=np.uint8)
                status_panel.fill(30)  # 深灰背景

                # 计算各模块状态
                gc0308_status = "✅ OK" if pupil_data else "❌ FAIL"
                face_status = "✅ OK" if face_data else "❌ FAIL"
            
                cv2.putText(status_panel, f"GC0308: {gc0308_status}", (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
                cv2.putText(status_panel, f"Face: {face_status}", (10, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
                cv2.putText(status_panel, f"Confidence: {confidence:.2f}", (10, 75),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
            
                # 融合模式说明
                if confidence > 0.7:
                    mode = "Heterogeneous Fusion"
                    color = (0, 255, 0)
                elif confidence > 0.4:
                    mode = "GC0308 Primary"
                    color = (255, 255, 0)
                else:
                    mode = "Face Fallback"
                    color = (0, 0, 255)
            
                cv2.putText(status_panel, f"Mode: {mode}", (10, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
                # 叠加到主画面
                h, w = primary_frame.shape[:2]
                primary_frame[10:130, 10:310] = status_panel

                # 可视化
                if gaze_point is not None:
                    x, y = map(int, gaze_point)
                    
                    # 绘制GC0308位置（在ROI区域）
                    if pupil_data is not None:
                        px, py, pr = pupil_data
                        roi = self.gc0308_to_primary['roi_in_primary']
                        abs_px = roi[0] + int(px * self.gc0308_to_primary['scale_x'])
                        abs_py = roi[1] + int(py * self.gc0308_to_primary['scale_y'])
                        cv2.circle(primary_frame, (abs_px, abs_py), pr, (255, 0, 0), 2)  # GC0308瞳孔
                    
                    # 绘制最终融合点
                    cv2.circle(primary_frame, (x, y), 8, (0, 255, 0), -1)  # 绿点=最终结果
                    cv2.circle(primary_frame, (x, y), 10, (255, 255, 255), 2)  # 白边
                
                # 显示人脸框（如果检测到）
                if face_data is not None:
                    x1, y1, x2, y2 = face_data['bbox']
                    cv2.rectangle(primary_frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
                
                # 绘制GC0308 ROI区域
                roi = self.gc0308_to_primary['roi_in_primary']
                cv2.rectangle(primary_frame, (roi[0], roi[1]), (roi[2], roi[3]), 
                            (255, 0, 255), 1)  # 紫色框
                
                # 显示置信度
                cv2.putText(primary_frame, f"Confidence: {confidence:.2f}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                cv2.imshow("Heterogeneous Eye Tracking", primary_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
        
        finally:
            self.camera.stop()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    tracker = HeterogeneousEyeTracker()
    tracker.run()