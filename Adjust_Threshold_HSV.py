import cv2
import numpy as np

def nothing(x):
    pass

# 创建滑动条窗口
cv2.namedWindow("HSV Trackbars")

# 初始化滑动条：H、S、V 的下限和上限
cv2.createTrackbar("expose_val", "HSV Trackbars", 100, 500, nothing)

cv2.createTrackbar("H - min", "HSV Trackbars", 0, 179, nothing)
cv2.createTrackbar("H - max", "HSV Trackbars", 179, 179, nothing)
cv2.createTrackbar("S - min", "HSV Trackbars", 0, 255, nothing)
cv2.createTrackbar("S - max", "HSV Trackbars", 255, 255, nothing)
cv2.createTrackbar("V - min", "HSV Trackbars", 0, 255, nothing)
cv2.createTrackbar("V - max", "HSV Trackbars", 255, 255, nothing)

# 打开摄像头
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # 手动曝光（Linux:1 / Windows:0.25）

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 转换为 HSV 色彩空间
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 获取滑动条阈值
    expose_val = cv2.getTrackbarPos("expose_val", "HSV Trackbars")
    h_min = cv2.getTrackbarPos("H - min", "HSV Trackbars")
    h_max = cv2.getTrackbarPos("H - max", "HSV Trackbars")
    s_min = cv2.getTrackbarPos("S - min", "HSV Trackbars")
    s_max = cv2.getTrackbarPos("S - max", "HSV Trackbars")
    v_min = cv2.getTrackbarPos("V - min", "HSV Trackbars")
    v_max = cv2.getTrackbarPos("V - max", "HSV Trackbars")

    # 更新曝光值
    cap.set(cv2.CAP_PROP_EXPOSURE, expose_val)

    # HSV 阈值范围
    lower_hsv = np.array([h_min, s_min, v_min])
    upper_hsv = np.array([h_max, s_max, v_max])

    # 创建掩码并提取目标区域
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
    kerneln = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilate = cv2.dilate(mask, kerneln, iterations=1)
    result = cv2.bitwise_and(frame, frame, mask=mask)

    # 显示窗口
    cv2.imshow("dilate", dilate)
    cv2.imshow("Mask", mask)
    cv2.imshow("Result", frame)

    # 按 q 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
