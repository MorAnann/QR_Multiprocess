#!/usr/bin/env python3
import os
import glob
import subprocess

# ----------------------------
# 配置部分：摄像头唯一标识
# 每个摄像头的 VID/PID 或序列号（根据实际摄像头调整）
# 可以用 lsusb 或 v4l2-ctl --all 查看
# 例如 Logitech 摄像头 VID=046d PID=0825
CAMERA_CONFIG = {
    "cam_1": {"vendor_id": "046d", "product_id": "0825", "serial": None},  # 如果有序列号可以填
    "cam_2": {"vendor_id": "046d", "product_id": "0825", "serial": None},
}
# ----------------------------

def find_video_device(target):
    """
    查找匹配摄像头的 /dev/video* 设备
    """
    for video in glob.glob("/dev/video*"):
        try:
            uevent_file = f"/sys/class/video4linux/{os.path.basename(video)}/device/uevent"
            with open(uevent_file, "r") as f:
                info = f.read()
            # 检查 VID/PID
            vid_pid_match = f"PRODUCT={target['vendor_id']}/{target['product_id']}"
            if vid_pid_match not in info:
                continue
            # 如果有序列号，可以进一步匹配
            if target["serial"] and f"SERIAL={target['serial']}" not in info:
                continue
            return video
        except Exception:
            continue
    return None

def update_symlinks():
    """
    更新 /dev/cam_1, /dev/cam_2 等 symlink
    """
    for link_name, config in CAMERA_CONFIG.items():
        device = find_video_device(config)
        if device:
            link_path = f"/dev/{link_name}"
            # 删除旧 symlink
            if os.path.islink(link_path) or os.path.exists(link_path):
                os.remove(link_path)
            # 创建新的 symlink
            os.symlink(device, link_path)
            print(f"{link_name} -> {device}")
        else:
            print(f"未找到 {link_name} 对应的摄像头")

if __name__ == "__main__":
    update_symlinks()
