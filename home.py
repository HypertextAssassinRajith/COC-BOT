import subprocess
import numpy as np
import cv2
import time
import psutil

ADB_PATH = r"D:\Program Files\Microvirt\MEmu\adb.exe"
DEVICE_ID = "127.0.0.1:21503"


# -------------------------------
# 🔍 Check if emulator is running
# -------------------------------
def check_emulator():
    for proc in psutil.process_iter(['name']):
        if proc.info['name'] == 'MEmuHyper.exe':
            print("[OK] Emulator Running")
            return True
    print("[ERROR] MEmuHyper.exe is not running!")
    return False


# -------------------------------
# 📸 Capture screen
# -------------------------------
def get_screen():
    process = subprocess.Popen(
        [ADB_PATH, "-s", DEVICE_ID, "exec-out", "screencap", "-p"],
        stdout=subprocess.PIPE
    )

    img_bytes = process.stdout.read()
    img_np = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

    return img


# -------------------------------
# 🔁 Main loop
# -------------------------------

# Check if emulator is running before starting
if not check_emulator():
    exit(1)

# Get village name from user
village_name = input("Enter village name: ").strip()
print(f"[INFO] Village set to: {village_name}")

while True:
    screen = get_screen()

    # show debug (optional)
    # cv2.imshow("Screen", screen)
    # cv2.waitKey(1)

    time.sleep(0.3)
