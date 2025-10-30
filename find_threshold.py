import cv2
 
def mouse_click(event, x, y, flags, para):
    if event == cv2.EVENT_LBUTTONDOWN:  # 左边鼠标点击
        print('PIX:', x, y)
        print("BGR:", frame[y, x])
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        print("GRAY:", gray_frame[y, x])
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        print("HSV:", hsv_frame[y, x])
 
if __name__ == '__main__':
    cap = cv2.VideoCapture(0)  # 打开默认摄像头（通常为 0）
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1) #关闭自适应0.25为手动模式0.75为自动模式（windows）自适应曝光3手动曝光1（linux）
    cap.set(cv2.CAP_PROP_EXPOSURE,100)         # 拉低曝光
    cv2.namedWindow("frame")
    cv2.setMouseCallback("frame", mouse_click)
 
    while True:
        ret, frame = cap.read()  # 读取摄像头帧
 
        if not ret:
            print("无法获取摄像头帧")
            break
 
        cv2.imshow('frame', frame)
 
        if cv2.waitKey(1) == ord('q'):
            break
 
    cap.release()
    cv2.destroyAllWindows()