import subprocess
import numpy as np
import cv2
import time
import psutil
import json
import os
import pytesseract

ADB_PATH = r"D:\Program Files\Microvirt\MEmu\adb.exe"
DEVICE_ID = "127.0.0.1:21503"
TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")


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


# ==========================================
# 🏠 HOME VILLAGE IDENTIFICATION
# ==========================================

# -------------------------------
# 📂 Load template images
# -------------------------------
def load_templates():
    """Load all template images from the templates directory.
    Returns a dict of {name: cv2_image}."""
    templates = {}
    template_files = {
        "shop": "shop.png",
        "gear": "gear.png",
    }

    for name, filename in template_files.items():
        path = os.path.join(TEMPLATES_DIR, filename)
        if os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is not None:
                templates[name] = img
                print(f"[OK] Loaded template: {name} ({img.shape[1]}x{img.shape[0]})")
            else:
                print(f"[WARN] Failed to decode template: {filename}")
        else:
            print(f"[WARN] Template not found: {path}")

    return templates


# -------------------------------
# 🔎 Multi-scale template matching
# -------------------------------
def match_template(screen, template, method=cv2.TM_CCOEFF_NORMED):
    """Perform multi-scale template matching to handle resolution differences.
    Tries multiple scales and returns the best (max_score, location, scale)."""
    best_score = -1
    best_loc = (0, 0)
    best_scale = 1.0

    tmpl_h, tmpl_w = template.shape[:2]
    screen_h, screen_w = screen.shape[:2]

    # Try scales from 0.5x to 2.0x
    for scale in np.linspace(0.5, 2.0, 20):
        new_w = int(tmpl_w * scale)
        new_h = int(tmpl_h * scale)

        # Skip if resized template is larger than screen or too small
        if new_w >= screen_w or new_h >= screen_h or new_w < 10 or new_h < 10:
            continue

        resized = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_AREA)
        result = cv2.matchTemplate(screen, resized, method)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val > best_score:
            best_score = max_val
            best_loc = max_loc
            best_scale = scale

    return best_score, best_loc


# -----------------------------------------
# 🏠 Detect if current screen is home village
# -----------------------------------------
def detect_home_village(screen, templates, confidence_threshold=0.75):
    """Check if the current screen is the home village by matching
    known UI elements (Shop button, Gear icon).

    Args:
        screen: The current screenshot (BGR numpy array).
        templates: Dict of {name: template_image} from load_templates().
        confidence_threshold: Minimum match score to consider a hit (0.0-1.0).

    Returns:
        dict with keys:
            is_home (bool): True if home village is detected.
            confidence (dict): Per-template match scores.
            locations (dict): Per-template match positions {name: (x, y)}.
            matched (list): Names of templates that passed threshold.
    """
    if not templates:
        print("[ERROR] No templates loaded — cannot detect home village")
        return {"is_home": False, "confidence": {}, "locations": {}, "matched": []}

    confidence = {}
    locations = {}
    matched = []

    for name, tmpl in templates.items():
        score, loc = match_template(screen, tmpl)
        confidence[name] = round(score, 4)
        locations[name] = loc

        if score >= confidence_threshold:
            matched.append(name)

    # Home village is confirmed when BOTH Shop and Gear are detected
    required = {"shop", "gear"}
    is_home = required.issubset(set(matched))

    if is_home:
        scores = ", ".join(f"{k}={v:.2f}" for k, v in confidence.items())
        print(f"[OK] Home Village detected (confidence: {scores})")
    else:
        scores = ", ".join(f"{k}={v:.2f}" for k, v in confidence.items())
        missing = required - set(matched)
        print(f"[INFO] Not on Home Village — missing: {missing} (scores: {scores})")

    return {
        "is_home": is_home,
        "confidence": confidence,
        "locations": locations,
        "matched": matched,
    }


# ==========================================
# 📝 VILLAGE NAME VERIFICATION (OCR)
# ==========================================

# -------------------------------
# 🔍 Get top-left region for village name
# -------------------------------
def get_village_name_region(screen):
    """Extract the region where the village name appears (top-left, after level badge)."""
    h, w = screen.shape[:2]
    x1 = int(w * 0.05)
    x2 = int(w * 0.22)
    y1 = int(h * 0.02)
    y2 = int(h * 0.08)
    return screen[y1:y2, x1:x2]


# -------------------------------
# 📝 Read text from region using OCR
# -------------------------------
def read_text_from_region(region):
    """Use OCR to extract text from image region.
    Uses HSV white-text isolation for game fonts."""
    # Isolate white text using HSV color space
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    # White text: low saturation, high value
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 60, 255])
    white_mask = cv2.inRange(hsv, lower_white, upper_white)

    # Scale up for better OCR accuracy
    scaled = cv2.resize(white_mask, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    # Tesseract works better with black text on white background
    inverted = cv2.bitwise_not(scaled)

    text = pytesseract.image_to_string(inverted, config='--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_. ')
    return text.strip()


# -------------------------------
# ✔️ Check if village name matches
# -------------------------------
def check_village_match(screen, expected_name, threshold=0.8):
    """Check if expected village name appears in top-left region."""
    region = get_village_name_region(screen)
    extracted_text = read_text_from_region(region)

    expected_norm = expected_name.lower().strip()
    extracted_norm = extracted_text.lower().strip()

    if expected_norm in extracted_norm or extracted_norm in expected_norm:
        print(f"[OK] Village name confirmed: '{extracted_text}'")
        return True
    else:
        print(f"[INFO] Village scan: expected='{expected_name}', detected='{extracted_text}'")
        return False


# ==========================================
# 🔁 MAIN LOOP
# ==========================================

if __name__ == "__main__":
    # Check emulator
    if not check_emulator():
        exit(1)

    # Load templates for home village detection
    templates = load_templates()
    if not templates:
        print("[ERROR] No templates loaded. Place shop.png and gear.png in templates/ folder.")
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

    print("\n[INFO] Starting home village detection loop...\n")

    while True:
        screen = get_screen()

        if screen is None:
            print("[ERROR] Failed to capture screen")
            time.sleep(1)
            continue

        # Step 1: Detect if we are on the home village
        result = detect_home_village(screen, templates)

        # Step 2: If on home village, verify village name via OCR
        if result["is_home"]:
            check_village_match(screen, village_name)

        time.sleep(0.3)
