"""Quick debug script: capture screen, save the village name region crops 
with different preprocessing so we can inspect what Tesseract sees."""
import subprocess, numpy as np, cv2, os

ADB_PATH = r"D:\Program Files\Microvirt\MEmu\adb.exe"
DEVICE_ID = "127.0.0.1:21503"

# Capture screen
process = subprocess.Popen(
    [ADB_PATH, "-s", DEVICE_ID, "exec-out", "screencap", "-p"],
    stdout=subprocess.PIPE
)
img_bytes = process.stdout.read()
img_np = np.frombuffer(img_bytes, np.uint8)
screen = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

if screen is None:
    print("Failed to capture screen")
    exit(1)

h, w = screen.shape[:2]
print(f"Screen resolution: {w}x{h}")

# Save full screen
cv2.imwrite("debug_fullscreen.png", screen)
print("Saved: debug_fullscreen.png")

# Save top-left region (current 30% x 15%)
region_w = int(w * 0.3)
region_h = int(h * 0.15)
region = screen[0:region_h, 0:region_w]
cv2.imwrite("debug_region_wide.png", region)
print(f"Saved: debug_region_wide.png ({region_w}x{region_h})")

# Save a tighter region around where village name typically is
# Village name is usually near top, after the level badge, roughly:
# x: 5%-20% of width, y: 3%-10% of height
tight_x1 = int(w * 0.05)
tight_x2 = int(w * 0.22)
tight_y1 = int(h * 0.02)
tight_y2 = int(h * 0.08)
tight_region = screen[tight_y1:tight_y2, tight_x1:tight_x2]
cv2.imwrite("debug_region_tight.png", tight_region)
print(f"Saved: debug_region_tight.png ({tight_x2-tight_x1}x{tight_y2-tight_y1})")

# Save with different preprocessing
gray = cv2.cvtColor(tight_region, cv2.COLOR_BGR2GRAY)
cv2.imwrite("debug_gray.png", gray)

# White text isolation: the village name is white text
# Threshold to keep only bright pixels (white text)
_, white_thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
cv2.imwrite("debug_white_thresh.png", white_thresh)

# Inverted (black text on white bg for Tesseract)
inverted = cv2.bitwise_not(white_thresh)
cv2.imwrite("debug_inverted.png", inverted)

# Adaptive threshold
adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
cv2.imwrite("debug_adaptive.png", adaptive)

# HSV white isolation
hsv = cv2.cvtColor(tight_region, cv2.COLOR_BGR2HSV)
# White: low saturation, high value
lower_white = np.array([0, 0, 180])
upper_white = np.array([180, 60, 255])
white_mask = cv2.inRange(hsv, lower_white, upper_white)
cv2.imwrite("debug_white_mask.png", white_mask)

print("\nDone! Check the debug_*.png files.")
