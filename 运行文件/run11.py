import cv2
import os
import time
import serial
import struct
import threading
import numpy as np
from pyzbar import pyzbar
from scipy.special import softmax
from hobot_vio import libsrcampy as srcampy

"""全局标志位"""

ser = None
points = None  # 用于存储接收到的点列表
flag_signal_mode = 0
recv_buffer = bytearray()

"""
end-----------
"""

"""HDMI显示函数"""
def bgr2nv12_opencv(image):
    height, width = image.shape[0], image.shape[1]
    area = height * width
    yuv420p = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420).reshape((area * 3 // 2,))
    y = yuv420p[:area]
    uv_planar = yuv420p[area:].reshape((2, area // 4))
    uv_packed = uv_planar.transpose((1, 0)).reshape((area // 2,))

    nv12 = np.zeros_like(yuv420p)
    nv12[:height * width] = y
    nv12[height * width:] = uv_packed
    return nv12


def get_display_res():
    if os.path.exists("/usr/bin/get_hdmi_res") == False:
        return 1920, 1080

    import subprocess
    p = subprocess.Popen(["/usr/bin/get_hdmi_res"], stdout=subprocess.PIPE)
    result = p.communicate()
    res = result[0].split(b',')
    res[1] = max(min(int(res[1]), 640-1), 0)
    res[0] = max(min(int(res[0]), 480-1), 0)
    return int(res[1]), int(res[0])
"""
end------------
"""

"""串口发送数据"""
def send_data(data, mode):
    """发送顶点坐标数据"""
    if mode == 1:  
        if data is None:
            return False
        try:
            ser = serial.Serial('/dev/ttyS1', 115200, timeout=1)
            header1 = b'\xFA'
            header2 = b'\xFB'
            footer1 = b'\xFC'
            data_bytes = b''

            # 适配扁平点列表 [(x, y), (x, y), ...]
            for point in data:
                data_bytes += struct.pack('<HH', point[0], point[1]) 
            print(f"即将发送  数据：{data_bytes}")
            packet = header1 + header2 + data_bytes + footer1 
            ser.write(packet)
            ser.close()
            return True
        except Exception as e:
            print(f"串口发送失败: {e}")
            return False

"""
end------------  
"""

#打开摄像头函数
def find_available_camera(max_index=5):
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"使用摄像头索引 {i}")
            return cap
        cap.release()
    return None

def Init_processor():
    """初始化处理器"""
    cap = find_available_camera()
    if cap is None:
        print("找不到可用的摄像头呢，请检查你的设备哦~")
    codec = cv2.VideoWriter_fourcc('M', 'J', 'P', 'G')
    cap.set(cv2.CAP_PROP_FOURCC, codec)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1) 
    cap.set(cv2.CAP_PROP_EXPOSURE, 800)        # 拉高曝光

    return  cap

def parse_packet(buffer: bytearray):
    """
    解析协议: [0xFA 0xFB] + N*(uint16 x, uint16 y) + [0xFC]
    """
    HEADER = b'\xFA\xFB'
    FOOTER = b'\xFC'
    while True:
        start = buffer.find(HEADER)
        if start == -1:
            return None, buffer  # 没有包头

        end = buffer.find(FOOTER, start + len(HEADER))
        if end == -1:
            return None, buffer  # 没有包尾，等待更多数据

        # 截取完整包
        packet = buffer[start:end + len(FOOTER)]
        buffer = buffer[end + len(FOOTER):]

        # 去掉头尾，取中间数据
        data_bytes = packet[len(HEADER):-len(FOOTER)]

        return data_bytes, buffer

def uart_thread():
    global recv_buffer, flag_signal_mode,ser
    while True:
        # print("串口1监听中...")
        if ser and ser.in_waiting > 0:
            data = ser.read(ser.in_waiting)
            print(f"收到数据 长度:{len(data)} 数据: {data.hex()}")
            recv_buffer.extend(data)
            data_mode , recv_buffer = parse_packet(recv_buffer)
            if data_mode is None:
                flag_signal_mode = 0 #蓝
            elif data_mode == 1:
                flag_signal_mode = 1 #绿
            elif data_mode == 2:
                flag_signal_mode = 2 #红
        time.sleep(0.01)

class DomeFinder:
    def __init__(self):
        self.last_blue_laser = None
        self.last_green_laser = None
        self.last_red_laser = None
        self.last_seen_time_green = 0
        self.last_seen_time_red = 0
        self.last_send_time_green = 0
        self.last_send_time_red = 0
        self.last_send_time_blue = 0
        self.last_seen_time_blue = 0  # 上一次检测到目标的时间

            
    def Find_BlueDome(self, frame):


        # 转换到 HSV 颜色空间
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 蓝色范围 (可以根据实际调整)
        lower_blue = np.array([90, 80, 80])
        upper_blue = np.array([130, 255, 255])
        mask = cv2.inRange(hsv, lower_blue, upper_blue)

        # 形态学操作：去噪点 + 填充
        kerneln = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kerneln, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kerneln, iterations=2)

        cv2.imshow("Blue Dome Mask", mask)

        # 高斯模糊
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
        
        bluelaser_center = None
        should_send = False

        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i in circles[0, :1]:  # 只取第一个圆（如果有多个）
                cx, cy, radius = i[0], i[1], i[2]
                area = np.pi * (radius ** 2)   # 圆面积
                if area > 100:  # 过滤小面积的圆
                    bluelaser_center = (cx, cy)

                    # 绘制圆
                    cv2.circle(frame, (cx, cy), radius, (0, 255, 0), 2)
                    print(f"圆心: ({cx},{cy}), 半径: {radius}")

                    # 中心点十字标记
                    cross_size = 15
                    cv2.line(frame, (cx - cross_size, cy), (cx + cross_size, cy), (0, 0, 255), 2)
                    cv2.line(frame, (cx, cy - cross_size), (cx, cy + cross_size), (0, 0, 255), 2)
                    cv2.circle(frame, bluelaser_center, 4, (0, 0, 255), -1)

                    # 显示坐标
                    coord_text = f"({cx}, {cy})"
                    cv2.putText(frame, coord_text, (cx + 15, cy - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    # 显示半径
                    cv2.putText(frame, f"r:{int(radius)}", (cx + 15, cy + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # ---- 在 Find_BlueDome 内 ----
        current_time = time.time()  # 当前时间（秒）
        # 1. 检测到当前圆心
        if bluelaser_center:
            # 更新最后检测到时间和 last_blue_laser
            self.last_blue_laser = bluelaser_center
            self.last_seen_time_blue = current_time

            # 如果超过 1 秒才发送
            if current_time - self.last_send_time_blue >= 1.0:
                self.last_send_time_blue = current_time
                if send_data([bluelaser_center], 1):
                    print("蓝色圆顶坐标发送成功！", [bluelaser_center])
                else:
                    print("蓝色圆顶坐标发送失败")

        # 2. 当前没有检测到，但上一次坐标存在
        elif self.last_blue_laser:
            # 如果丢失时间 < 1 秒，继续发送上一次坐标
            if current_time - self.last_seen_time_blue <= 1.0:
                if current_time - self.last_send_time_blue >= 1.0:
                    self.last_send_time_blue = current_time
                    if send_data([self.last_blue_laser], 2):
                        print("蓝色圆顶坐标发送成功（延续）！", [self.last_blue_laser])
                    else:
                        print("蓝色圆顶坐标发送失败（延续）！")
            else:
                # 超过 1 秒未检测到目标，停止发送
                self.last_blue_laser = None
                self.last_seen_time_blue = 0

        return frame
            
    def Find_GreenDome(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_green = np.array([40, 80, 80])
        upper_green = np.array([80, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        kerneln = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kerneln, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kerneln, iterations=2)
        cv2.imshow("Green Dome Mask", mask)

        blurred = cv2.GaussianBlur(mask, (9, 9), 2)
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT,
                                dp=1, minDist=30,
                                param1=100, param2=30,
                                minRadius=10, maxRadius=0)
        green_center = None
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i in circles[0, :1]:
                cx, cy, radius = i[0], i[1], i[2]
                area = np.pi * (radius ** 2)
                if area > 100:
                    green_center = (cx, cy)
                    cv2.circle(frame, (cx, cy), radius, (0, 255, 0), 2)
                    cross_size = 15
                    cv2.line(frame, (cx - cross_size, cy), (cx + cross_size, cy), (0, 0, 255), 2)
                    cv2.line(frame, (cx, cy - cross_size), (cx, cy + cross_size), (0, 0, 255), 2)
                    cv2.circle(frame, green_center, 4, (0, 0, 255), -1)
                    cv2.putText(frame, f"({cx},{cy})", (cx+15, cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                    cv2.putText(frame, f"r:{int(radius)}", (cx+15, cy+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # ---- 在 Find_GreenDome 内 ----
        current_time = time.time()
        if green_center:
            self.last_green_laser = green_center
            self.last_seen_time_green = current_time
            if current_time - self.last_send_time_green >= 1.0:
                self.last_send_time_green = current_time
                if send_data([green_center], 1):
                    print("绿色圆顶坐标发送成功！", [green_center])
                else:
                    print("绿色圆顶坐标发送失败")
        elif self.last_green_laser:
            if current_time - self.last_seen_time_green <= 1.0:
                if current_time - self.last_send_time_green >= 1.0:
                    self.last_send_time_green = current_time
                    if send_data([self.last_green_laser], 2):
                        print("绿色圆顶坐标发送成功（延续）！", [self.last_green_laser])
                    else:
                        print("绿色圆顶坐标发送失败（延续）！")
            else:
                self.last_green_laser = None
                self.last_seen_time_green = 0

        return frame


    def Find_RedDome(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 80, 80])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 80, 80])
        upper_red2 = np.array([179, 255, 255])
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)

        kerneln = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kerneln, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kerneln, iterations=2)
        cv2.imshow("Red Dome Mask", mask)

        blurred = cv2.GaussianBlur(mask, (9, 9), 2)
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT,
                                dp=1, minDist=30,
                                param1=100, param2=30,
                                minRadius=10, maxRadius=0)
        red_center = None
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i in circles[0, :1]:
                cx, cy, radius = i[0], i[1], i[2]
                area = np.pi * (radius ** 2)
                if area > 100:
                    red_center = (cx, cy)
                    cv2.circle(frame, (cx, cy), radius, (0, 0, 255), 2)
                    cross_size = 15
                    cv2.line(frame, (cx - cross_size, cy), (cx + cross_size, cy), (0, 0, 255), 2)
                    cv2.line(frame, (cx, cy - cross_size), (cx, cy + cross_size), (0, 0, 255), 2)
                    cv2.circle(frame, red_center, 4, (0, 0, 255), -1)
                    cv2.putText(frame, f"({cx},{cy})", (cx+15, cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                    cv2.putText(frame, f"r:{int(radius)}", (cx+15, cy+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

        # ---- 在 Find_RedDome 内 ----
        current_time = time.time()
        if red_center:
            self.last_red_laser = red_center
            self.last_seen_time_red = current_time
            if current_time - self.last_send_time_red >= 1.0:
                self.last_send_time_red = current_time
                if send_data([red_center], 1):
                    print("红色圆顶坐标发送成功！", [red_center])
                else:
                    print("红色圆顶坐标发送失败")
        elif self.last_red_laser:
            if current_time - self.last_seen_time_red <= 1.0:
                if current_time - self.last_send_time_red >= 1.0:
                    self.last_send_time_red = current_time
                    if send_data([self.last_red_laser], 2):
                        print("红色圆顶坐标发送成功（延续）！", [self.last_red_laser])
                    else:
                        print("红色圆顶坐标发送失败（延续）！")
            else:
                self.last_red_laser = None
                self.last_seen_time_red = 0

        return frame


def main():
    disp = srcampy.Display()
    disp_w, disp_h = get_display_res()
    disp.display(0, disp_w, disp_h)

    cap = Init_processor()
    dome_finder = DomeFinder()

    # 打开串口（非阻塞模式）
    ser = serial.Serial('/dev/ttyS1', 115200, timeout=0.1)
    t = threading.Thread(target=uart_thread, daemon=True)
    t.start()
    flag_signal_mode =2
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if flag_signal_mode == 0:#找蓝色同时发送圆的中点
            frame = dome_finder.Find_BlueDome(frame)
            cv2.putText(frame, "Blue", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        elif flag_signal_mode == 1:#找绿色同时发送圆的中心点
            frame = dome_finder.Find_GreenDome(frame)
            cv2.putText(frame, "Green", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        elif flag_signal_mode == 2:#找红色同时发送圆的中心点
            frame = dome_finder.Find_RedDome(frame)
            cv2.putText(frame, "Red", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow('Frame', frame)
        # """
        # HDMI输出
        # """
        # resized_data = cv2.resize(frame,(1920,1080))#如果压缩或者1拉升只有十五帧左右
        # nv12_data = bgr2nv12_opencv(resized_data)#通过上面函数转化成HDMI显示屏可输出格式
        # disp.set_img(nv12_data.tobytes())
        # """
        # over
        # """
        if cv2.waitKey(1) & 0xFF == 27:  # 按 ESC 退出
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
