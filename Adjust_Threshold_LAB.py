import cv2
import numpy as np

def nothing(x):
    pass

# 创建滑动条窗口
cv2.namedWindow("LAB Trackbars")

# # 初始化滑动条：L、A、B 的下限和上限
cv2.createTrackbar("expose_val", "LAB Trackbars", 100, 500, nothing)  
cv2.createTrackbar("L - min", "LAB Trackbars", 0, 255, nothing)
cv2.createTrackbar("L - max", "LAB Trackbars", 155, 255, nothing)
cv2.createTrackbar("A - min", "LAB Trackbars", 90, 255, nothing)
cv2.createTrackbar("A - max", "LAB Trackbars", 170, 255, nothing)
cv2.createTrackbar("B - min", "LAB Trackbars", 127, 255, nothing)
cv2.createTrackbar("B - max", "LAB Trackbars", 160, 255, nothing)

# 打开摄像头
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # 手动曝光（Linux）1 / Windows 0.25


while True:
    ret, frame = cap.read()
    if not ret:
        break
    # 转换为 LAB 色彩空间
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)

    # # 获取滑动条阈值
    expose_val = cv2.getTrackbarPos("expose_val", "LAB Trackbars")
    l_min = cv2.getTrackbarPos("L - min", "LAB Trackbars")
    l_max = cv2.getTrackbarPos("L - max", "LAB Trackbars")
    a_min = cv2.getTrackbarPos("A - min", "LAB Trackbars")
    a_max = cv2.getTrackbarPos("A - max", "LAB Trackbars")
    b_min = cv2.getTrackbarPos("B - min", "LAB Trackbars")
    b_max = cv2.getTrackbarPos("B - max", "LAB Trackbars")

    lower_lab = np.array([l_min, a_min, b_min])
    upper_lab = np.array([l_max, a_max, b_max])
    # 调整曝光
    cap.set(cv2.CAP_PROP_EXPOSURE, expose_val)

    # 创建掩码并提取目标区域
    mask = cv2.inRange(lab, lower_lab, upper_lab)
    kerneln=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))#椭圆
    dilate = cv2.dilate(mask, kerneln, iterations=1)
    result = cv2.bitwise_and(frame, frame, mask=mask)

    cv2.imshow("dilate", dilate)
    cv2.imshow("Mask", mask)
    cv2.imshow("Result", frame)

    # 按 q 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
