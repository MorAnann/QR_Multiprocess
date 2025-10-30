import cv2
import numpy as np

def detect_blue_circle_from_camera():
    # 打开摄像头 (0 表示默认摄像头)
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取视频流")
            break

        # 转换到 HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 蓝色范围 (根据实际光照可调)
        lower_blue = np.array([90, 80, 80])
        upper_blue = np.array([130, 255, 255])

        # 掩膜
        mask = cv2.inRange(hsv, lower_blue, upper_blue)

        # 高斯模糊，减少噪点
        blurred = cv2.GaussianBlur(mask, (9, 9), 2)

        # 霍夫圆检测
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=30,
            param1=100,
            param2=30,
            minRadius=10,
            maxRadius=0
        )

        # 如果检测到圆
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i in circles[0, :]:
                # 画圆
                cv2.circle(frame, (i[0], i[1]), i[2], (0, 255, 0), 2)
                # 画圆心
                cv2.circle(frame, (i[0], i[1]), 3, (0, 0, 255), -1)
                # 标注坐标
                cv2.putText(frame, f"({i[0]},{i[1]})", (i[0]+10, i[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # 显示结果
        cv2.imshow("Blue Circle Detection", frame)

        # 按 q 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    detect_blue_circle_from_camera()
