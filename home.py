import subprocess
import numpy as np
import cv2
import time
import psutil
import json
import os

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

# Load or request village name
CONFIG_FILE = "config.json"
village_name = None

if os.path.exists(CONFIG_FILE):
    try:
        with open(CONFIG_FILE, "r") as f:
            config = json.load(f)
            village_name = config.get("village_name")
        if village_name:
            print(f"[INFO] Loaded village from config: {village_name}")
        else:
            print("[WARN] Config exists but no village_name found")
    except Exception as e:
        print(f"[ERROR] Failed to read config: {e}")

if not village_name:
    village_name = input("Enter village name: ").strip()
    config = {"village_name": village_name}
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=4)
        print(f"[INFO] Village set to: {village_name}")
        print("[INFO] Saved to config.json")
    except Exception as e:
        print(f"[ERROR] Failed to save config: {e}")
else:
    print("[INFO] Using existing village name from config.json")

while True:
    screen = get_screen()

    # show debug (optional)
    # cv2.imshow("Screen", screen)
    # cv2.waitKey(1)

    time.sleep(0.3)
