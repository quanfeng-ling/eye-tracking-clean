# simple_demo_with_unet.py - 单摄像头 + UNet瞳孔检测
import cv2
from ultralytics import YOLO
import torch
import segmentation_models_pytorch as smp
import numpy as np
import time
import csv
from pathlib import Path

Path("output").mkdir(exist_ok=True)

class EyeTrackerWithUnet:
    def __init__(self, use_unet=True):
        print("加载YOLO人脸检测模型...")
        self.face_model = YOLO('runs/detect/face_detection6/weights/best.pt')
        self.face_model.conf = 0.6
        print("✅ YOLO模型加载完成")
        
        # UNet部分（可开关）
        self.use_unet = use_unet
        if use_unet:
            print("加载UNet瞳孔分割模型...")
            self.pupil_model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=1)
            self.pupil_model.load_state_dict(torch.load("models/unet_pupil.pth", map_location='cpu'))
            self.pupil_model.eval()
            print("✅ UNet模型加载完成")
            print("\n⚠️  按 'U' 键切换UNet瞳孔检测（开/关）")
        
        print("\n📌 操作说明：")
        print("  Q - 退出程序")
        print("  S - 保存数据")
    
    def detect_pupil_unet(self, eye_roi):
        """UNet瞳孔分割（仅在use_unet=True时调用）"""
        if not self.use_unet or eye_roi.size == 0:
            return None
        
        try:
            # 预处理
            img = cv2.resize(eye_roi, (256, 256))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img).permute(2,0,1).unsqueeze(0)
            
            # 推理
            with torch.no_grad():
                pred = self.pupil_model(img_tensor)
                pred_mask = torch.sigmoid(pred) > 0.5
            
            # 计算中心
            mask = pred_mask.squeeze().cpu().numpy().astype(np.uint8)
            moments = cv2.moments(mask)
            if moments['m00'] > 0:
                cx = int(moments['m10'] / moments['m00'] * (eye_roi.shape[1] / 256))
                cy = int(moments['m01'] / moments['m00'] * (eye_roi.shape[0] / 256))
                return cx, cy
        except Exception as e:
            print(f"UNet推理失败: {e}")
        
        return None
    
    def run(self, camera_id=0):
        cap = cv2.VideoCapture(camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not cap.isOpened():
            print("❌ 摄像头无法打开")
            return
        
        gaze_history = []
        start_time = time.time()
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                results = self.face_model(frame, verbose=False)[0]
                
                if len(results.boxes) > 0:
                    # 取最佳人脸框
                    best_box = max(results.boxes, key=lambda x: x.conf[0])
                    x1, y1, x2, y2 = map(int, best_box.xyxy[0])
                    
                    # YOLO版中心点（保底）
                    yolo_center_x = (x1 + x2) // 2
                    yolo_center_y = (y1 + y2) // 2
                    
                    # 尝试UNet瞳孔检测（只在眼部区域）
                    final_x, final_y = yolo_center_x, yolo_center_y
                    unet_success = False
                    
                    if self.use_unet:
                        # 提取眼部ROI（简化：上半脸区域）
                        eye_y1 = y1 + (y2 - y1) // 5
                        eye_y2 = y1 + (y2 - y1) // 2
                        eye_roi = frame[eye_y1:eye_y2, x1:x2]
                        
                        if eye_roi.size > 0:
                            pupil_center = self.detect_pupil_unet(eye_roi)
                            if pupil_center:
                                px, py = pupil_center
                                final_x = x1 + px
                                final_y = eye_y1 + py
                                unet_success = True
                    
                    # 可视化
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # 根据检测方式选择颜色
                    color = (0, 0, 255) if not unet_success else (255, 0, 0)  # 红=YOLO, 蓝=UNet
                    cv2.circle(frame, (final_x, final_y), 5, color, -1)
                    
                    # 显示模式
                    mode_text = "YOLO" if not unet_success else "UNet"
                    cv2.putText(frame, f"Mode: {mode_text}", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    # 记录数据
                    gaze_history.append({
                        'timestamp': time.time() - start_time,
                        'x': final_x,
                        'y': final_y,
                        'confidence': float(best_box.conf[0]),
                        'mode': mode_text
                    })
                
                cv2.imshow("眼动追踪演示", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.export_data(gaze_history)
                elif key == ord('u') and hasattr(self, 'pupil_model'):
                    self.use_unet = not self.use_unet
                    print(f"UNet模式: {'开' if self.use_unet else '关'}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        self.export_data(gaze_history)
    
    def export_data(self, gaze_history, filename="gaze_data_unet.csv"):
        if not gaze_history:
            print("没有数据可导出")
            return
        
        filepath = f"output/{filename}"
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'x', 'y', 'confidence', 'mode'])
            for data in gaze_history:
                writer.writerow([data['timestamp'], data['x'], data['y'], data['confidence'], data['mode']])
        
        print(f"数据导出成功！共 {len(gaze_history)} 条记录")
        print(f"文件位置: {filepath}")

if __name__ == "__main__":
    # 如果UNet模型不存在，自动降级为纯YOLO模式
    if not Path("models/unet_pupil.pth").exists():
        print("⚠️  UNet模型不存在，仅使用YOLO模式")
        tracker = EyeTrackerWithUnet(use_unet=False)
    else:
        tracker = EyeTrackerWithUnet(use_unet=True)
    
    tracker.run()