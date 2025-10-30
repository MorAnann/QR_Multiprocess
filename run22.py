import os
import cv2
import time
import serial
import struct
import threading
import numpy as np
from pyzbar import pyzbar
from scipy.special import softmax
from hobot_vio import libsrcampy as srcampy
######################################################二维码检测##################################
"""全局变量"""

ser = None
points = None  # 用于存储接收到的点列表
flag_signal_mode = 0
recv_buffer = bytearray()

"""
end-----------
"""

"""二维码编码解码函数"""
def safe_decode(data_bytes):
    # 常见编码尝试
    for enc in ["utf-8", "gb18030", "shift_jis", "big5"]:
        try:
            return data_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    # 如果全都失败，就返回十六进制原始数据
    return data_bytes.hex()
"""
end-----------
"""

"""串口发送数据"""
def send_data(data, mode):
    """发送顶点坐标数据"""
    global ser
    if mode == 1:  
        if data is None:
            return False
        try:
            header1 = b'\xFA'
            header2 = b'\xFB'
            footer1 = b'\xFC'
            data_bytes = b''

            data_bytes = struct.pack('B', data)
            print(f"即将发送 长度：{len(data_bytes)}, 数据: {data_bytes.hex()}")
            packet = header1 + header2 + data_bytes + footer1 
            print("数据包十六进制:", ' '.join(f'\\x{b:02x}' for b in packet))
            ser.write(packet)

            return True
        except Exception as e:
            print(f"串口发送失败: {e}")
            return False
""""
end------------  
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
        print("串口2监听中...")
        if ser and ser.in_waiting > 0:
            data = ser.read(ser.in_waiting)
            print(f"收到数据 长度:{len(data)} 数据: {data.hex()}")
            recv_buffer.extend(data)

            stop , recv_buffer = parse_packet(recv_buffer)
            if stop is not None:
                flag_signal_mode = 0

        if flag_signal_mode == 1:
            send_data(1, 1)
            print("不同色配，发送:1")
        elif flag_signal_mode == 2:
            send_data(2, 1)
            print("同色配，发送:2")  

        time.sleep(0.01)


def main():
    global ser
    disp = srcampy.Display()
    disp_w, disp_h = get_display_res()
    disp.display(0, disp_w, disp_h)
    cap = Init_processor()
    # 打开串口（非阻塞模式）
    ser = serial.Serial('/dev/ttyS1', 115200, timeout=0.1)
    t = threading.Thread(target=uart_thread, daemon=True)
    t.start()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        global flag_signal_mode
        decoded = pyzbar.decode(frame)
        for d in decoded:
            x, y, w, h = d.rect
            data = safe_decode(d.data)   # 解码二维码
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            if d.data == b'\xe5\xbc\x82\xe8\x89\xb2\xe9\x94\x99\xe9\x85\x8d':
                cv2.putText(frame, "Different", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
                flag_signal_mode = 1
                print(f"切换到模式1,flag_signal_mode:{flag_signal_mode}")

            elif d.data == b'\xe5\x90\x8c\xe8\x89\xb2\xe8\xa3\x85\xe9\x85\x8d':
                cv2.putText(frame, "Same", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
                flag_signal_mode = 2
                print(f"切换到模式2,flag_signal_mode:{flag_signal_mode}")

            print(f"解码结果：{data} 源码结果:{d.data} ")         # 解码后的字符串
        print(f"检测到 {len(decoded)} 个二维码 flag_signal_mode:{flag_signal_mode}")


        cv2.imshow("QR Scanner", frame)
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