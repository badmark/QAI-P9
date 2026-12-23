> [!IMPORTANT]
> **This repository has been archived and unified into [`badmark/QAI`](https://github.com/badmark/QAI).**
> All active development (Pixel 11 Pro, Pixel 9 Pro, Galaxy S25, generic ARM64 Android, Wear OS, and C11 cluster engine) now lives in the single unified repository using runtime `QaiDeviceProfile` auto-detection.

---

<p align="center">
  <img src="assets/qai-logo.png" width="140" alt="Q AI Logo" />
</p>

# QAI-P11 — Studio On-Device Qwen4-35B-A3B Assistant for Google Pixel 11 Pro

**QAI-P11** is a zero-root, privacy-first **on-device AI assistant** and pure C11 LLM engine built around **Qwen4-35B-A3B** and tuned for the **Google Pixel 11 Pro** (**16 GB LPDDR5X RAM · Tensor G6 TPU/NPU · UFS 4.0**).

For the **Samsung Galaxy S25 (Qualcomm Snapdragon 8 Elite)** fork, see [`github.com/badmark/QAI-S25`](https://github.com/badmark/QAI-S25).

---

## Features (v2.2.0)

- **Studio 4-Tab OLED UI (`Chat · Voice · Tools · Studio`)**: Clean obsidian interface with electric cyan/blue/violet accents, tactile ripple cards, and a custom **animated Q AI neural orb** that responds live to microphone RMS amplitude, orbits while thinking, and shimmers while speaking.
- **Local Qwen4-35B-A3B Chat**: Runs the 40-layer hybrid DeltaNet + QSA MoE model directly on-device using LMKD-safe `MemAvailable` RAM sizing (up to 96/256 hot experts in RAM + UFS 4.0 flash streaming + MTP speculative decoding).
- **Full Voice Assistant (Replace Gemini)**: On-device Speech-to-Text (`🎙`), neural Text-to-Speech (`🔊`), and full Android `VoiceInteractionService` / `ACTION_ASSIST` support—select **QAI-P11** under *Settings → Apps → Default apps → Digital assistant app*.
- **Wear OS Companion App (`QAI-WearOS.apk`)**: Standalone round-screen watch app with tap-to-speak **Q** orb, TTS replies, and **`_qai._tcp.` NSD auto-discovery**. Your watch queries the local Qwen4-35B-A3B model and triggers device actions directly on your phone (kept alive by `QaiForegroundService`).
- **On-Device Tool Calling (13 Android Actions)**: Supports both LLM `<tool_call>` JSON and instant voice commands:
  `toggle_flashlight`, `set_timer`, `set_alarm`, `set_volume`, `open_app`, `get_device_status`, `get_time`, `open_settings`, `send_sms`, `make_call`, `web_search`, `create_note`, and `generate_image`.
- **Offline CPU Image Generation**: Bundled `stable-diffusion.cpp` (`arm64-v8a` NEON DotProd + FP16) with persistent selector and one-tap download for **SDXS-512** (683 MB, 1-step) and **SD-Turbo** (1.85 GB, 4-step), `/imagine` inline chat rendering, per-image **Save Copy**, and configurable auto-save folders.
- **Chat Export (`.md` & `.pdf`)**: Export full conversations (including generated images and tok/s metadata) to Markdown or multi-page native PDFs.
- **OpenAI-Compatible HTTP API**: Built-in server supporting `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming & JSON), `POST /v1/images/generations`, `GET /v1/wear/status`, and `POST /v1/wear/query` with optional Bearer API key auth.

---

## Install & Run from Release Download

### 1. Install the Phone APK
Download `QAI-P11-arm64.apk` from [Releases](https://github.com/badmark/QAI-P11/releases/latest) and install directly on your Pixel 11 Pro, or via ADB:

```bash
adb install -r QAI-P11-arm64.apk
adb shell appops set com.qpixelai.app MANAGE_EXTERNAL_STORAGE allow
adb shell pm grant com.qpixelai.app android.permission.RECORD_AUDIO
adb shell pm grant com.qpixelai.app android.permission.POST_NOTIFICATIONS
```

### 2. Install the Wear OS Watch APK (Optional)
Download `QAI-WearOS.apk` from [Releases](https://github.com/badmark/QAI-P11/releases/latest) and install onto your paired Wear OS watch over wireless/USB debugging:

```bash
adb install -r QAI-WearOS.apk
```

On the phone, open **Studio → Start API & Wear Bridge**. Your watch will auto-discover the phone on the same Wi-Fi/hotspot/Tailscale network (or tap **Phone Setup** on the watch to enter the IP manually).

### 3. Place the Qwen4-35B-A3B Model Pack (~24 GB)
Download the quantized Qwen4-35B-A3B phone pack from Hugging Face (`off-grid-ai/qwen4-35b-a3b-phone`) into:

```text
/sdcard/Download/QPixelAI/qwen4-pack/
```

Required files: `trunk-slim.gguf`, `qwen4-experts-nvq2-v3hi.nvq`, `nvq-rank-chat.bin`, `nord-mtp-h4s300.gguf`, `mtp2-exp-q2r.gguf`, `router-e256.gguf`, `d4-hc.gguf`, `d-qkv-iq4.gguf`, `dense-qkv.gguf`, `nord-draft-vocab.bin`.

### 4. Use the OpenAI-Compatible API

```bash
curl http://<pixel-ip>:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","stream":true,"messages":[{"role":"user","content":"Hello Pixel 11 Pro!"}]}'
```

*(Add `-H "Authorization: Bearer YOUR_KEY"` when an optional API key is set in the **Studio** tab.)*

---

## Building from Source & Running Tests

```bash
# Run full automated E2E suite (C11 engine + Java runtimes + HTTP API + APK manifest checks)
./tests/e2e_test.sh

# Build signed phone APK & Wear OS watch APK
./scripts/build_apk.sh
./scripts/build_wear_apk.sh
```

You can also open the `android/` directory directly in **Android Studio** and click **Run** on your Pixel 11 Pro.

---

## Pixel 11 Pro (16 GB RAM) Pure C11 Engine Profiles

| Profile | Routed Experts | Active Top-K | Dense / Expert Quant | Mode | Fits 16 GB Pixel 11 Pro? |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `stream` | 256 (full) | 8 | `Q4_0` / `Q2_K` | ~9.5 GB RAM (LRU Expert Cache + UFS 4.0 streaming) | **Yes** |
| `pruned` | 96 (pruned) | 6 | `Q4_0` / `Q4_0` | 100% RAM-resident (~7.6 GB RAM) | **Yes** |
| `turbo` | 64 (pruned) | 4 | `Q4_0` / `Q4_0` | 100% RAM-resident (~5.4 GB RAM, max tok/s) | **Yes** |
