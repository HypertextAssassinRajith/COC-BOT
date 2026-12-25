<div align="center">

<img src="assets/logo.png" width="128" alt="COC AI Bot logo">

# COC AI Bot

**OpenAI-compatible AI Vision bot for Clash of Clans running natively on Google Play Games on PC** — no Android emulator or ADB required. Includes a native **PySide6** desktop dashboard (`Rekt Night`, `Rekt Day`, and `High Contrast` themes) and **two-way Discord notifications & remote control**.

![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-FF3B5C?style=flat-square)
![Python](https://img.shields.io/badge/python-3.10%2B-4CC2FF?style=flat-square)
![Google Play Games](https://img.shields.io/badge/Google%20Play%20Games-PC%20Native-22D39A?style=flat-square)
![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI%20Compatible-FFB938?style=flat-square)

</div>

> **Disclaimer:** Automating Clash of Clans is against Supercell's Terms of Service and can result in account bans. Use at your own risk. **Observe-Only (Dry-Run)** mode is enabled by default so you can test safely without clicking.

---

## Features

- **Google Play Games on PC Native Capture** — Captures the `"Clash of Clans"` Windows client directly via DPI-aware Win32 `PrintWindow` (with automatic `PIL.ImageGrab` fallback for Vulkan/hardware-accelerated rendering).
- **Any OpenAI-Compatible Vision API** — Works with **OpenAI**, **OpenRouter**, **Google Gemini (OpenAI-compatible endpoint)**, **Groq**, **Ollama (Local)**, **LM Studio (Local)**, or any custom `/v1` endpoint.
- **0.0–1.0 AI Coordinate Grid & Multi-Action Batching** — Overlays a labeled `0.0–1.0` coordinate grid on frames sent to the AI for sharp click accuracy, and lets the AI return batched `click`, `hold`, `deploy_line`, `drag`, `scroll` (mouse-wheel zoom), and `key` sequences in one API call.
- **Attack & Loot Thresholds (`⚔ Attack` tab)** — Strategy presets (`50% Loot Maxxing`, `Balanced Farming`, `Sneaky Goblins`, `Air Spam`), minimum Gold / Elixir / Dark Elixir filters, dead-base preference, early battle-end %, hero abilities, and max Next-skip limits.
- **Token-Saving Frame Diff & Stuck Recovery** — Skips redundant AI calls when the screen hasn't changed, and detects repeated ineffective clicks (`ESC` + zoom-out + AI recovery hint).
- **Human-Like Input & Break Scheduler (`⏱ Schedule` tab)** — Bezier curved mouse movement with pixel jitter, **pause-on-user-mouse-move** (yields control when you move your mouse), periodic randomized breaks, active-hours window, and auto-stop session timers.
- **Clash Rekt Bot-Style Dashboard** — Live KPI cards (`Runtime`, `AI Cycles + $ Cost`, `Actions`, `Gold/hr`, `Elixir/hr`, `Dark Elixir/hr`), **Stars per Attack (0★–3★)** strip, **Live AI Vision** preview with numbered action crosshairs, Quick Switches, live logs, and 3 themes.
- **Self-Learning Memory (`🧠 Memory` tab)** — Persists an attack ledger (`memory/attacks.jsonl`, Strategy × Town Hall performance + auto-skipping weak TH matchups), verified UI/village coordinates & stuck-spot avoidance (`memory/village_map.json`), village event logs, and cheap text-only AI self-reflection lessons (`memory/lessons.json`) injected automatically into future prompts.
- **Discord Notifications & Two-Way Remote Control (`💬 Discord` tab)** — Rich color-coded embeds + live screenshot attachments via Webhook or Bot Token (start/stop, battles & stars, errors/recovery/failsafe, breaks, periodic summaries), plus remote commands (`!status`, `!screen`, `!memory`, `!start`, `!pause`, `!stop`, `!dryrun on|off`, `!zoom`, `!logs`, `!help`) locked to your Discord User IDs.
- **Secret Isolation** — Your API key, Discord Webhook URL, and Discord Bot Token are stored only in `config.local.json` (gitignored), never in `config.json` or logs.

---

## Requirements

- **Windows 10 / 11**
- **Google Play Games on PC** with **Clash of Clans** installed
- **Python 3.10+** (tested on Python 3.13)
- An API key for an OpenAI-compatible **vision-capable** model (or a local vision model via Ollama / LM Studio)

---

## Installation

```powershell
git clone https://github.com/HypertextAssassinRajith/COC-BOT.git
cd COC-BOT
py -m pip install -r requirements.txt
```

---

## How to Run

### Desktop Dashboard (Recommended)
Double-click **`Start COC Bot.bat`**, or run:

```powershell
py home.py
```

### Headless Mode (Terminal Only)
Uses your saved settings from `config.local.json` (or `OPENAI_API_KEY`):

```powershell
py home.py --headless
```

### Capture Debug Utility
Saves the current captured screenshot and cropped regions (`debug_*.png`):

```powershell
py debug_ocr.py
```

---

## Step-by-Step Setup

### 1. Configure Your AI Model (`AI & API` tab)
1. Open the **`AI & API`** tab in the sidebar.
2. Pick a **Provider Preset** (or choose **Custom** and enter any OpenAI-compatible Base URL):

   | Provider Preset | Base URL | Example Vision Model |
   |---|---|---|
   | **OpenAI** | `https://api.openai.com/v1` | `gpt-4o-mini` |
   | **OpenRouter** | `https://openrouter.ai/api/v1` | `google/gemini-2.5-flash` |
   | **Google Gemini (OpenAI Compat)** | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-2.5-flash` |
   | **Groq** | `https://api.groq.com/openai/v1` | `meta-llama/llama-4-scout-17b-16e-instruct` |
   | **Ollama (Local)** | `http://localhost:11434/v1` | `qwen2.5vl:7b` |
   | **LM Studio (Local)** | `http://localhost:1234/v1` | `local-model` |

3. Paste your **API Key** (not required for local Ollama / LM Studio) — or set the `OPENAI_API_KEY` environment variable.
4. Click **Test Connection** to confirm the endpoint responds, then click **Save Settings**.
5. *(Optional)* Adjust **Cycle Interval**, **Max Image Width**, **Temperature**, or **Custom AI Strategy Instructions**.

### 2. Connect Google Play Games on PC (`Google Play Games` tab)
1. Launch **Clash of Clans** inside **Google Play Games on PC**.
2. Keep the game window visible (not minimized).
3. In the **`Google Play Games`** tab, enter your **Expected Village Name** (optional) and click **Detect Window** or **Test Screen Capture** to verify the screenshot preview appears cleanly.

### 3. Pick Allowed Actions (`Dashboard` or `Automation` tab)
Toggle what the AI model is allowed to do:
- **Observe-Only (Dry-Run)** — *(ON by default)* AI analyzes the screen and draws target crosshairs on the dashboard without clicking.
- **Collect resources** — Gold mines, elixir collectors, dark elixir drills, and loot cart.
- **Dismiss popups & reloads** — Harmless dialogs and idle/reload screens.
- **Claim free rewards** — Unlocked free event/season rewards (AI is instructed never to spend gems).
- **Auto farming attacks** — Multiplayer base search and troop deployment.
- **Auto upgrades** — Building and wall upgrades using gold/elixir.
- **Builder Base** — Builder Base resource collection and battles.
- **Clan donations** — Troop requests and donations.

### 4. Start & Monitor
1. Click **Start bot** (in the sidebar or Dashboard hero bar).
2. Watch the **Live AI Vision** panel and **Logs** tab while in **Dry-Run** mode to verify the model is reading resources and placing crosshairs accurately.
3. Click **Stop**, turn **Observe-Only (Dry-Run)** OFF when ready, and click **Start bot** again for live control.
4. **Emergency Stop:** Move your mouse cursor to the **top-left corner `(0, 0)`** of your screen at any time to immediately stop the bot.

### 5. Discord Notifications & Remote Control (`💬 Discord` tab, Optional)
- **Event Notifications (Webhook — easiest):**
  1. In Discord, open **Server Settings → Integrations → Webhooks → New Webhook** and copy the Webhook URL.
  2. Paste it in the **`Discord`** tab, toggle **Enable Event Notifications**, click **Send Test Notification**, then **Save Discord Settings**.
- **Two-Way Remote Control (Discord Bot Token):**
  1. Create a bot in the [Discord Developer Portal](https://discord.com/developers/applications), enable **Message Content Intent**, invite it to your private server with **Read Messages / View Channels**, **Send Messages**, **Attach Files**, and **Read Message History**.
  2. Paste the **Bot Token**, **Channel ID**, and your **Allowed User IDs** in the **`Discord`** tab, enable **Remote Control Bot**, click **Test Bot Connection**, then **Save Discord Settings**.
  3. Control your PC bot from Discord with: `!status`, `!screen`, `!start`, `!pause`, `!stop`, `!dryrun on|off`, `!zoom`, `!logs [n]`, `!help`.

---

## Configuration & Logs

- **`config.json`** — Non-secret defaults (`village_name`, `window_title`, `theme`).
- **`config.local.json`** — Created automatically when you save settings; stores your API key and full configuration. Excluded from Git via `.gitignore`.
- **`logs/`** — Each bot session writes a timestamped log file (`session_YYYYMMDD_HHMMSS.log`). Also accessible via **Open log folder** in the `Logs` tab.

---

## Project Structure

```text
COC-BOT/
├── assets/
│   ├── logo.png         # Project & Discord bot avatar icon (512x512 PNG)
│   └── logo.ico         # Windows application icon
├── home.py              # Entrypoint (launches PySide6 dashboard or --headless mode)
├── dashboard.py         # Clash Rekt Bot-style PySide6 desktop GUI
├── bot_engine.py        # Background capture -> AI vision -> Win32 action loop
├── memory_store.py      # Persistent self-learning attack ledger, spatial map & lessons
├── discord_notifier.py  # Discord Webhook notifications & Bot REST remote control
├── ai_client.py         # OpenAI-compatible Vision API client & JSON decision parser
├── capture.py           # DPI-aware Google Play Games window capture & Win32 input
├── config_store.py      # Config persistence (config.json + gitignored config.local.json)
├── debug_ocr.py         # Standalone capture debug utility
├── Start COC Bot.bat    # One-click Windows launcher
├── config.json          # Default non-secret config
└── requirements.txt     # Python dependencies
```

---

## Troubleshooting

- **`Window 'Clash of Clans' not found`** — Make sure Clash of Clans is open in Google Play Games on PC (not just the Play Games launcher) and that `Window Title` in the `Google Play Games` tab matches the window title.
- **Window is minimized / black capture** — Restore the game window and keep it uncovered if `ImageGrab` fallback is used.
- **Model returns non-JSON or errors** — Confirm you selected a **vision-capable** model on your provider and click **Test Connection** in `AI & API`.
- **Clicks land slightly off-target** — Avoid resizing or moving the game window mid-cycle, and keep **Focus window before clicking** enabled in `Automation`.
