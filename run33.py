import cv2
import os
import time
import struct
import serial
import threading
import numpy as np
from pyzbar import pyzbar
from collections import deque
from scipy.special import softmax
from hobot_vio import libsrcampy as srcampy
from multiprocessing import Process, Queue, Event, set_start_method

# ----- 配置 -----
CAP_WIDTH = 640
CAP_HEIGHT = 480
IPC_WIDTH = 320
IPC_HEIGHT = 240
SEND_INTERVAL = 0.1
CONTINUE_SEND_SEC = 1.0
SERIAL_PORT = '/dev/ttyS1'
SERIAL_BAUD = 115200
# flag_mode 不再作为固定启动参数传入 vision_worker，主进程通过 frame tuple 的 mode 字段控制视觉行为

# ----- 队列 -----
frame_queue = Queue(maxsize=2)
result_queue = Queue(maxsize=8)
send_queue = Queue(maxsize=16)
recv_queue = Queue(maxsize=8)

#打开摄像头索引
def open_cap(a):
    cap = cv2.VideoCapture(a)
    if not cap.isOpened():
        print("Cannot open camera")
        #sys.exit()
    # 设置usb camera的输出图像格式为 MJPEG， 分辨率 1920 x 1080
    codec = cv2.VideoWriter_fourcc('M', 'J', 'P', 'G')
    cap.set(cv2.CAP_PROP_FOURCC, codec)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    cap.set(cv2.CAP_PROP_EXPOSURE, 50)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap
def close_cap(cap):
    cap.release()
# ---------------- 视觉检测函数 ----------------
def detect_circle_from_lab(img, lower, upper, kernel_size=(5,5), blur_ks=(7,7)):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    mask = cv2.inRange(lab, lower, upper)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
    mask = cv2.GaussianBlur(mask, blur_ks, 2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 100:
            (x, y), radius = cv2.minEnclosingCircle(c)
            return int(x), int(y), int(radius), mask
    return None, None, None, mask

# ---------------- 平滑圆心 ----------------
class StableCircle:
    def __init__(self, maxlen=5):
        self.xs = deque(maxlen=maxlen)
        self.ys = deque(maxlen=maxlen)

    def update(self, cx, cy):
        if cx is not None and cy is not None:
            self.xs.append(cx)
            self.ys.append(cy)
        if len(self.xs) == 0:
            return None
        avg_x = int(np.mean(self.xs))
        avg_y = int(np.mean(self.ys))
        return avg_x, avg_y

# ---------------- 异步显示 ----------------
class AsyncDisplay:
    def __init__(self, win_name='Frame', fps=30):
        self.win_name = win_name
        self.fps = fps
        self.last_time = 0
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)

    def show(self, frame):
        now = time.time()
        if now - self.last_time >= 1 / self.fps:
            cv2.imshow(self.win_name, frame)
            self.last_time = now
        key = cv2.waitKey(1) & 0xFF
        return key

# ---------------- 二维码解码 ----------------
def safe_decode(data_bytes):
    for enc in ["utf-8", "gb18030", "shift_jis", "big5"]:
        try:
            return data_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return data_bytes.hex()

def detect_qrcode(frame, flag_signal_mode=0):
    """
    返回 flag_signal_mode:
      0 -> 未检测到有效二维码
      1 -> 异色错配
      2 -> 同色装配
    此函数会在每帧调用并返回检测到的模式（如果有）
    """
    decoded = pyzbar.decode(frame)
    for d in decoded:
        x, y, w, h = d.rect
        data = safe_decode(d.data)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if d.data == b'\xe5\xbc\x82\xe8\x89\xb2\xe9\x94\x99\xe9\x85\x8d' or "异色错配" in data:
            cv2.putText(frame, "Different", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            flag_signal_mode = 1
        elif d.data == b'\xe5\x90\x8c\xe8\x89\xb2\xe8\xa3\x85\xe9\x85\x8d' or "同色装配" in data:
            cv2.putText(frame, "Same", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            flag_signal_mode = 2
        # 打印原始与解码（可选）
        # print(f"QR decode: {data} raw:{d.data}")
    return flag_signal_mode

# ---------------- 视觉进程 ----------------
def vision_worker(frame_q: Queue, result_q: Queue, stop_event):
    print("[vision] started")
    stable_circle = StableCircle(maxlen=5)
    while not stop_event.is_set():
        try:
            item = frame_q.get(timeout=0.1)
        except:
            continue
        if item is None:
            break

        jpg_bytes, stage, color = item

        nparr = np.frombuffer(jpg_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            continue

        if stage == 0:
            mode_detected = detect_qrcode(frame, 0)
            if mode_detected in (1, 2):
                result_q.put(("QR", mode_detected, None, None, time.time()))
        elif stage == 1:
            if color == 1:
                cx, cy, r, mask = detect_circle_from_lab(frame, np.array([36,89,81]), np.array([220,200,120]))
            elif color == 2:
                cx, cy, r, mask = detect_circle_from_lab(frame, np.array([0,55,116]), np.array([255,120,175]))
            elif color == 3:
                cx, cy, r, mask = detect_circle_from_lab(frame, np.array([0,134,137]), np.array([255,204,255]))
            else:
                cx, cy, r, mask = None, None, None, None

            stable = stable_circle.update(cx, cy) if cx is not None else None
            if stable:
                result_q.put(("CIRCLE", color, stable[0], stable[1], r, time.time()))
            else:
                result_q.put(("CIRCLE", color, None, None, 0, time.time()))

    print("[vision] exiting")


# ---------------- 串口进程 ----------------
def parse_packet_stream(buffer: bytearray, header: bytes, footer: bytes):
    payloads = []
    while True:
        start = buffer.find(header)
        if start == -1:
            break
        end = buffer.find(footer, start + len(header))
        if end == -1:
            break
        payloads.append(bytes(buffer[start + len(header): end]))
        buffer = buffer[end + len(footer):]
    return payloads, buffer
# ---------------- 串口进程 ----------------
def serial_worker(send_q: Queue, recv_q: Queue, stop_event):
    print("[serial] started")
    try:
        ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=0.05)
    except Exception as e:
        print("[serial] open failed:", e)
        ser = None

    rx_buffer = bytearray()
    RECV_HEADER, RECV_FOOTER = b'\xAA\xBB', b'\xCC'
    SEND_HEADER, SEND_FOOTER = b'\xFA\xFB', b'\xFC'
    mode = 0
    send_mode = 0
    stage_serial = "none"
    QRcontinuesend_flag = False
    while not stop_event.is_set():
        # 读串口
        if ser and ser.in_waiting:
            data = ser.read(ser.in_waiting)
            rx_buffer.extend(data)
            payloads, rx_buffer = parse_packet_stream(rx_buffer, RECV_HEADER, RECV_FOOTER)
            for p in payloads:
                try:
                    recv_q.put(p, block=False)
                except:
                    pass

        # 写串口
        try:
            item = send_q.get(timeout=0.02)
        except:
            item = None

        if item is not None and isinstance(item, tuple):
            try:
                if item[0] == "QR" and len(item) == 2:
                    mode = int(item[1])
                    stage_serial = "QR"
                    if mode != 0 :
                        send_mode = mode 
                        QRcontinuesend_flag = True
                elif item[0] == "CIRCLE" and len(item) == 3:
                    stage_serial = "CIRCLE"
                    x, y = int(item[1]), int(item[2])
                    pkt = SEND_HEADER + struct.pack('<HH', x, y) + SEND_FOOTER
                    if ser:
                        ser.write(pkt)
                    print(f"[serial] sent coord: x={x}, y={y}")

            except Exception as e:
                print("[serial] write error:", e)
        if QRcontinuesend_flag == True and stage_serial == "QR":
            pkt = SEND_HEADER + struct.pack('<B', send_mode) + SEND_FOOTER
            if ser:
                ser.write(pkt)
            print(f"[serial] sent QR mode: {send_mode}")

    if ser:
        ser.close()
    print("[serial] exiting")


# ---------------- 主进程 ----------------
def main_process():
    print("[main] start")
    # cap = cv2.VideoCapture(4)  # 初始二维码阶段
    cap = open_cap(4)
    cap1 = open_cap(0)

    last_send_time = 0.0
    last_seen_time = 0.0
    last_coord = None
    last_radius = 0
    current_mode = 0           # 颜色模式，用于圆检测
    qr_phase = True            # 启动先做二维码阶段
    last_qr_mode = None        # 记录最后检测到的二维码模式
    display = AsyncDisplay(fps=30)

    frame_count = 0
    fps_timer = time.time()

    try:
        while True:
            if qr_phase:
                ret, frame = cap.read()
            else:
                cap.release()
                ret, frame = cap1.read()
            
            if not ret:
                time.sleep(0.01)
                continue

            frame_count += 1
            now = time.time()
            if now - fps_timer >= 1.0:
                print(f"[main] FPS: {frame_count} qr_phase:{qr_phase} current_mode:{current_mode}")
                frame_count = 0
                fps_timer = now

            # 读取串口接收队列
            try:
                while not recv_queue.empty():
                    payload = recv_queue.get_nowait()
                    if len(payload) == 1:
                        val = payload[0]
                        if val == 0 and qr_phase:
                            qr_phase = False
                            if last_qr_mode in (1,2,3):
                                current_mode = last_qr_mode
                            print("[main] recv 0 -> switch to CIRCLE mode, current_mode:", current_mode)
                        elif val in (0,1,2,3):
                            current_mode = val
                            print("[main] recv set current_mode:", current_mode)
            except:
                pass

            # 发送给视觉
            small = cv2.resize(frame, (IPC_WIDTH, IPC_HEIGHT))
            try:
                if frame_queue.empty():
                    _, buf = cv2.imencode('.jpg', small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    if qr_phase:
                        frame_queue.put_nowait((buf.tobytes(), 0, 0))      # QR阶段
                    else:
                        frame_queue.put_nowait((buf.tobytes(), 1, current_mode))  # 圆阶段
            except:
                pass


            # 读取视觉结果
            try:
                while not result_queue.empty():
                    item = result_queue.get_nowait()
                    if item[0] == "QR":
                        _, mode_detected, _, _, ts = item
                        last_qr_mode = mode_detected
                        if qr_phase:
                            try:
                                send_queue.put_nowait(("QR", mode_detected))
                            except:
                                pass
                    elif item[0] == "CIRCLE":
                        _, mode_ret, sx, sy, r, ts = item
                        if sx is not None and sy is not None:
                            fx = int(sx * (CAP_WIDTH / IPC_WIDTH))
                            fy = int(sy * (CAP_HEIGHT / IPC_HEIGHT))
                            fr = int(r * (CAP_WIDTH / IPC_WIDTH))
                            last_coord = (fx, fy)
                            last_radius = fr
                            last_seen_time = time.time()
            except:
                pass

            # 发送坐标到串口（CIRCLE）
            now = time.time()
            if not qr_phase and last_coord and (now - last_seen_time) <= CONTINUE_SEND_SEC:
                if now - last_send_time >= SEND_INTERVAL:
                    try:
                        send_queue.put(("CIRCLE", last_coord[0], last_coord[1]), timeout=0.01)
                        last_send_time = now
                    except:
                        pass

            # 显示
            if last_coord:
                try:
                    cv2.circle(frame, last_coord, last_radius, (0,255,0), 2)
                    cv2.circle(frame, last_coord, 6, (0,0,255), -1)
                    cv2.putText(frame, f"{last_coord}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)
                except:
                    pass
            cv2.putText(frame, f"Mode:{current_mode} QRphase:{qr_phase}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0),2)

            key = display.show(frame)
            if key == 27:
                break

    finally:

        cap1.release()
        cv2.destroyAllWindows()
# ---------------- 启动 ----------------
if __name__ == "__main__":
    try:
        set_start_method('spawn')
    except RuntimeError:
        pass

    stop_event = Event()
    p_vis = Process(target=vision_worker, args=(frame_queue, result_queue, stop_event), daemon=True)
    p_ser = Process(target=serial_worker, args=(send_queue, recv_queue, stop_event), daemon=True)

    p_vis.start()
    p_ser.start()

    try:
        main_process()
    except KeyboardInterrupt:
        print("KeyboardInterrupt -> shutting down")
    finally:
        stop_event.set()
        try:
            frame_queue.put(None)
        except:
            pass
        try:
            send_queue.put_nowait(None)
        except:
            pass
        p_vis.join(timeout=1)
        p_ser.join(timeout=1)
        print("all processes stopped")
