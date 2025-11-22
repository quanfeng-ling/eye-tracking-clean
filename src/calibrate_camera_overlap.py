# calibrate_camera_overlap.py - 找两个摄像头的重叠区域
import cv2
import numpy as np

# 同时打开两个摄像头
cap_laptop = cv2.VideoCapture(0)  # 笔记本摄像头
cap_glasses = cv2.VideoCapture(1)  # GC0308

# 拍一张对比图
ret1, frame1 = cap_laptop.read()
ret2, frame2 = cap_glasses.read()

if ret1 and ret2:
    # 保存对比图
    cv2.imwrite("calibration_laptop.jpg", frame1)
    cv2.imwrite("calibration_glasses.jpg", frame2)
    
    # 计算重叠区域（简化版：手动框选）
    print("📐 请用画图工具打开两张图，目测重叠区域")
    print("笔记本画面: 左上角 (x1,y1) 右下角 (x2,y2)")
    print("眼镜画面: 左上角 (x1,y1) 右下角 (x2,y2)")
    
    # 示例输出（实际手动测量）
    overlap_laptop = (100, 80, 540, 400)  # 你在画图里量
    overlap_glasses = (50, 60, 590, 420)   # 你在画图里量
    
    # 保存校准参数
    with open("camera_overlap.txt", "w") as f:
        f.write(f"laptop: {overlap_laptop}\n")
        f.write(f"glasses: {overlap_glasses}\n")
    
    print("✅ 校准参数已保存到 camera_overlap.txt")

cap_laptop.release()
cap_glasses.release()