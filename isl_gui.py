import os
import cv2
import time
import torch
import timm
import numpy as np
from torchvision import transforms
from PIL import Image, ImageTk
from collections import deque, Counter

import tkinter as tk
from tkinter import messagebox
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ============================================================
#  CONFIG
# ============================================================
MODEL_NAME  = "swin_tiny_patch4_window7_224"
NUM_CLASSES = 35
MODEL_PATH  = r"isl_result_fixed\best_model (2).pth"

# --- Detection tuning ---
MIN_CONFIDENCE   = 0.65     # ignore predictions below this confidence
CONFIRM_TIME_SEC = 3.0      # seconds gesture must be held to confirm
BUFFER_SIZE      = 90       # rolling window for majority voting
TTA_ENABLED      = True    # test-time augmentation (3 views) - disabled for performance
OPEN_PALM_SPREAD = 0.12     # normalized finger-spread threshold for SPACE
USE_MEDIAPIPE    = True     # enable/disable MediaPipe hand tracking
DRAW_ROI         = False     # enable/disable drawing the ROI bounding box

CLASS_NAMES = [
    '1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','I',
    'J','K','L','M','N','O','P','Q','R',
    'S','T','U','V','W','X','Y','Z'
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Base inference transform
transform_base = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ============================================================
#  MODEL LOADER
# ============================================================
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")
    mdl = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES)
    mdl.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    mdl.to(device).eval()
    return mdl


# ============================================================
#  MAIN APPLICATION CLASS
# ============================================================
class ISLApp:
    """
    Real-Time ISL Recognition with fixed ROI,
    TTA inference, confidence filtering, 3-second time-based
    confirmation buffer, and keyboard SPACE binding.
    """

    def __init__(self, root: tk.Tk, model):
        self.root  = root
        self.model = model

        # ---- Inference state ----
        self.pred_buffer      = deque(maxlen=BUFFER_SIZE)
        self.current_letter   = "-"
        self.current_conf     = 0.0
        self.stable_letter    = "-"
        self.last_confirmed   = None
        self.word             = ""
        self.running          = True
        self.stability_frac   = 0.0

        # ---- Time-based confirmation ----
        self.tracking_letter     = None
        self.tracking_start_time = 0.0
        self.confirm_elapsed     = 0.0

        # ---- Frame Skipping (Performance) ----
        self.frame_count = 0
        self.last_pred   = ("-", 0.0)

        # ---- FPS tracking ----
        self.fps_times = deque(maxlen=30)
        self.fps_val   = 0.0

        # ---- Camera ----
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Cannot open webcam!")
            root.destroy()
            return

        self.root.bind("<space>", lambda e: self._add_space())
        self.root.bind("<BackSpace>", lambda e: self._backspace())

        # ---- MediaPipe Hands (Tasks API) ----
        if USE_MEDIAPIPE:
            base_options = mp_python.BaseOptions(model_asset_path='hand_landmarker.task')
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.mp_hands = mp_vision.HandLandmarker.create_from_options(options)
        else:
            self.mp_hands = None

        self._build_ui()
        self._schedule_frame()

    # ----------------------------------------------------------
    #  UI CONSTRUCTION
    # ----------------------------------------------------------
    def _build_ui(self):
        r = self.root
        r.title("ISL Real-Time Recognition System")
        r.configure(bg="#080d1a")
        r.resizable(False, False)
        r.protocol("WM_DELETE_WINDOW", self._on_close)

        # ── Header
        hdr = tk.Frame(r, bg="#080d1a")
        hdr.pack(fill="x", padx=24, pady=(14, 6))

        tk.Label(hdr, text="\U0001f91f  Real-Time ISL Recognition",
                 font=("Segoe UI", 17, "bold"),
                 bg="#080d1a", fg="#e2e8f0").pack(side="left")

        tk.Label(hdr,
                 text=f"Swin Transformer  \u2022  {NUM_CLASSES} Classes  \u2022  {str(device).upper()}",
                 font=("Segoe UI", 9),
                 bg="#080d1a", fg="#475569").pack(side="right", pady=(5, 0))

        tk.Frame(r, bg="#1e293b", height=1).pack(fill="x", padx=24)

        # ── Body
        body = tk.Frame(r, bg="#080d1a")
        body.pack(fill="both", expand=True, padx=24, pady=12)

        # LEFT: camera
        cam_border = tk.Frame(body, bg="#1e293b",
                              highlightthickness=1,
                              highlightbackground="#334155")
        cam_border.pack(side="left", padx=(0, 18))

        self.cam_label = tk.Label(cam_border, bg="#0f172a")
        self.cam_label.pack(padx=2, pady=2)

        # RIGHT: info panel
        right = tk.Frame(body, bg="#080d1a", width=340)
        right.pack(side="left", fill="y", padx=(10, 0))
        right.pack_propagate(False)

        self._card_current(right)
        self._card_timer(right)
        self._card_confirmed(right)
        self._card_word(right)
        self._card_buttons(right)

        # ── Footer
        tk.Frame(r, bg="#1e293b", height=1).pack(fill="x", padx=24)

        self.footer_var = tk.StringVar(
            value=f"Confidence \u2265{MIN_CONFIDENCE:.0%}  \u2022  "
                  f"Buffer: {CONFIRM_TIME_SEC:.0f}s  \u2022  "
                  f"TTA: {'ON' if TTA_ENABLED else 'OFF'}  \u2022  "
                  f"MP: {'ON' if USE_MEDIAPIPE else 'OFF'}  \u2022  "
                  "Press SPACEBAR for Space  \u2022  "
                  "\u00a9 ISL Recognition System"
        )
        tk.Label(r, textvariable=self.footer_var,
                 font=("Segoe UI", 8),
                 bg="#080d1a", fg="#334155").pack(pady=(4, 10))

    # ── Card builders ──────────────────────────────────────────
    def _make_card(self, parent) -> tk.Frame:
        f = tk.Frame(parent, bg="#0f172a",
                     highlightthickness=1,
                     highlightbackground="#1e293b")
        f.pack(fill="x", pady=(0, 8))
        return f

    def _card_current(self, parent):
        card = self._make_card(parent)
        tk.Label(card, text="CURRENT GESTURE",
                 font=("Segoe UI", 8, "bold"),
                 bg="#0f172a", fg="#475569").pack(pady=(12, 0))

        # Center the row
        center_frame = tk.Frame(card, bg="#0f172a")
        center_frame.pack(pady=(4, 4))

        self.cur_letter_var = tk.StringVar(value="-")
        tk.Label(center_frame, textvariable=self.cur_letter_var,
                 font=("Segoe UI", 56, "bold"),
                 bg="#0f172a", fg="#38bdf8", width=2).pack(side="left", padx=(0, 10))

        info_col = tk.Frame(center_frame, bg="#0f172a")
        info_col.pack(side="left", fill="y")

        self.conf_var = tk.StringVar(value="0%")
        tk.Label(info_col, textvariable=self.conf_var,
                 font=("Segoe UI", 11, "bold"),
                 bg="#0f172a", fg="#94a3b8").pack(anchor="w", pady=(12, 0))

        self.fps_var = tk.StringVar(value="FPS: --")
        tk.Label(info_col, textvariable=self.fps_var,
                 font=("Segoe UI", 8),
                 bg="#0f172a", fg="#475569").pack(anchor="w")

        self.status_var = tk.StringVar(value="Waiting for hand\u2026")
        tk.Label(card, textvariable=self.status_var,
                 font=("Segoe UI", 9),
                 bg="#0f172a", fg="#94a3b8").pack(pady=(0, 4))

        # Stability bar
        pb = tk.Frame(card, bg="#0f172a")
        pb.pack(fill="x", padx=14, pady=(0, 10))
        tk.Label(pb, text="STABILITY",
                 font=("Segoe UI", 7), bg="#0f172a", fg="#334155").pack(anchor="w")
        self.prog_canvas = tk.Canvas(pb, height=10,
                                      bg="#1e293b", highlightthickness=0)
        self.prog_canvas.pack(fill="x")

    def _card_timer(self, parent):
        card = self._make_card(parent)
        tk.Label(card, text="3-SECOND TIMER",
                 font=("Segoe UI", 8, "bold"),
                 bg="#0f172a", fg="#475569").pack(pady=(8, 0))

        self.timer_var = tk.StringVar(value="0.0s / 3.0s")
        tk.Label(card, textvariable=self.timer_var,
                 font=("Segoe UI", 13, "bold"),
                 bg="#0f172a", fg="#f59e0b").pack(pady=(2, 4))

        tf = tk.Frame(card, bg="#0f172a")
        tf.pack(fill="x", padx=14, pady=(0, 10))
        self.timer_canvas = tk.Canvas(tf, height=14,
                                       bg="#1e293b", highlightthickness=0)
        self.timer_canvas.pack(fill="x")

    def _card_confirmed(self, parent):
        card = self._make_card(parent)
        tk.Label(card, text="CONFIRMED LETTER",
                 font=("Segoe UI", 8, "bold"),
                 bg="#0f172a", fg="#475569").pack(pady=(8, 0))

        self.stab_letter_var = tk.StringVar(value="-")
        tk.Label(card, textvariable=self.stab_letter_var,
                 font=("Segoe UI", 38, "bold"),
                 bg="#0f172a", fg="#4ade80", width=3).pack(pady=(0, 8))

    def _card_word(self, parent):
        card = self._make_card(parent)
        tk.Label(card, text="DETECTED WORD",
                 font=("Segoe UI", 8, "bold"),
                 bg="#0f172a", fg="#475569").pack(pady=(8, 0))

        word_box = tk.Frame(card, bg="#020712",
                            highlightthickness=1,
                            highlightbackground="#1e293b")
        word_box.pack(fill="x", padx=12, pady=(4, 10))

        self.word_var = tk.StringVar(value="\u2014")
        tk.Label(word_box, textvariable=self.word_var,
                 font=("Segoe UI", 22, "bold"),
                 bg="#020712", fg="#f8fafc",
                 wraplength=280, justify="center",
                 pady=8).pack(fill="x")

    def _card_buttons(self, parent):
        frame = tk.Frame(parent, bg="#080d1a")
        frame.pack(fill="x", pady=(10, 0))

        btns = [
            ("\u232b Back", self._backspace, "#6d28d9", "#7c3aed"),
            ("\u2423 Space", self._add_space, "#0369a1", "#0284c7"),
            ("\u2716 Clear", self._clear, "#b91c1c", "#dc2626"),
        ]
        for i, (txt, cmd, bg, hover) in enumerate(btns):
            b = tk.Button(frame, text=txt, command=cmd,
                          bg=bg, fg="white",
                          activebackground=hover, activeforeground="white",
                          relief="flat", bd=0,
                          font=("Segoe UI", 10, "bold"),
                          padx=6, pady=7, cursor="hand2")
            px = (0, 4) if i < len(btns) - 1 else (0, 0)
            b.pack(side="left", fill="x", expand=True, padx=px)
            b.bind("<Enter>", lambda e, c=hover: e.widget.config(bg=c))
            b.bind("<Leave>", lambda e, c=bg: e.widget.config(bg=c))

    # ----------------------------------------------------------
    #  INFERENCE (with optional TTA)
    # ----------------------------------------------------------
    def _predict(self, roi_rgb: np.ndarray):
        pil_img = Image.fromarray(roi_rgb)

        if TTA_ENABLED:
            # 3-view TTA: original, flipped, rotated
            img1 = transform_base(pil_img).unsqueeze(0).to(device)
            flipped = pil_img.transpose(Image.FLIP_LEFT_RIGHT)
            img2 = transform_base(flipped).unsqueeze(0).to(device)
            rotated = pil_img.rotate(10, fillcolor=(0, 0, 0))
            img3 = transform_base(rotated).unsqueeze(0).to(device)

            batch = torch.cat([img1, img2, img3], dim=0)
            with torch.no_grad():
                logits = self.model(batch)
                probs = torch.softmax(logits, dim=1)
                avg_probs = probs.mean(dim=0)
                conf, pred_idx = torch.max(avg_probs, dim=0)
            return CLASS_NAMES[pred_idx.item()], float(conf.item())
        else:
            img_t = transform_base(pil_img).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = self.model(img_t)
                probs = torch.softmax(logits, dim=1)
                conf, pred_idx = torch.max(probs, dim=1)
            return CLASS_NAMES[pred_idx.item()], float(conf.item())

    # ----------------------------------------------------------
    #  WORD-FORMATION LOGIC (time-based 3s buffer)
    # ----------------------------------------------------------
    def _update_logic(self, raw_letter: str, confidence: float):
        now = time.time()

        # Gate: skip low-confidence predictions
        if confidence < MIN_CONFIDENCE:
            self.status_var.set(f"Low confidence ({confidence:.0%})")
            self.confirm_elapsed = 0.0
            self._draw_timer(0.0)
            return

        # Push into rolling buffer
        self.pred_buffer.append(raw_letter)
        self.current_letter = raw_letter
        self.current_conf = confidence

        # Majority vote
        majority_letter, count = Counter(self.pred_buffer).most_common(1)[0]
        self.stability_frac = count / len(self.pred_buffer) if self.pred_buffer else 0

        # Time-based confirmation
        if majority_letter == self.tracking_letter:
            elapsed = now - self.tracking_start_time
            self.confirm_elapsed = min(elapsed, CONFIRM_TIME_SEC)

            if elapsed >= CONFIRM_TIME_SEC:
                # CONFIRMED
                self.stable_letter = majority_letter
                display = "\u2423" if majority_letter == "SPACE" else majority_letter
                self.status_var.set(f"\u2705  Confirmed: {display}")

                if self.stable_letter != self.last_confirmed:
                    if majority_letter == "SPACE":
                        self.word += " "
                    else:
                        self.word += self.stable_letter
                    self.last_confirmed = self.stable_letter
                    self.pred_buffer.clear()
                    self.tracking_letter = None
                    self.tracking_start_time = now
                    self.confirm_elapsed = 0.0
            else:
                self.status_var.set(
                    f"Hold steady\u2026 {elapsed:.1f}s / {CONFIRM_TIME_SEC:.0f}s"
                )
        else:
            # New majority → reset timer
            self.tracking_letter = majority_letter
            self.tracking_start_time = now
            self.confirm_elapsed = 0.0
            display = "\u2423" if majority_letter == "SPACE" else majority_letter
            self.status_var.set(f"Detecting: {display}")

        # Update UI labels
        disp_cur = "\u2423" if self.current_letter == "SPACE" else self.current_letter
        self.cur_letter_var.set(disp_cur)
        self.conf_var.set(f"{confidence:.0%}")
        self.stab_letter_var.set(
            self.stable_letter if self.stable_letter not in ("-", "\u2026") else "-"
        )
        self.word_var.set(self.word if self.word else "\u2014")
        self._draw_progress(self.stability_frac)
        self._draw_timer(self.confirm_elapsed / CONFIRM_TIME_SEC)

    # ----------------------------------------------------------
    #  PROGRESS BARS
    # ----------------------------------------------------------
    def _draw_progress(self, fraction: float):
        c = self.prog_canvas
        c.delete("all")
        w = c.winfo_width()
        if w > 4:
            filled = int(w * min(fraction, 1.0))
            color = "#22c55e" if fraction >= 0.8 else "#38bdf8"
            c.create_rectangle(0, 0, filled, 10, fill=color, outline="")

    def _draw_timer(self, fraction: float):
        c = self.timer_canvas
        c.delete("all")
        w = c.winfo_width()
        if w > 4:
            filled = int(w * min(fraction, 1.0))
            if fraction >= 1.0:
                color = "#22c55e"
            elif fraction >= 0.5:
                color = "#f59e0b"
            else:
                color = "#38bdf8"
            c.create_rectangle(0, 0, filled, 14, fill=color, outline="")

        elapsed = self.confirm_elapsed
        self.timer_var.set(f"{elapsed:.1f}s / {CONFIRM_TIME_SEC:.0f}s")

    # ----------------------------------------------------------
    #  FRAME UPDATE LOOP
    # ----------------------------------------------------------
    def _schedule_frame(self):
        self.root.after(30, self._update_frame)

    def _update_frame(self):
        if not self.running:
            return

        t_start = time.time()

        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ── Define hand ROI box ──────────
            roi_valid = False
            if USE_MEDIAPIPE and self.mp_hands:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                results = self.mp_hands.detect(mp_image)
                if results.hand_landmarks:
                    hand_landmarks = results.hand_landmarks[0]
                    x_min, y_min = w, h
                    x_max, y_max = 0, 0
                    for lm in hand_landmarks:
                        x_px, y_px = int(lm.x * w), int(lm.y * h)
                        x_min = min(x_min, x_px)
                        y_min = min(y_min, y_px)
                        x_max = max(x_max, x_px)
                        y_max = max(y_max, y_px)
                    
                    # Add margin to create a square box
                    margin = 40
                    bw = x_max - x_min
                    bh = y_max - y_min
                    size = max(bw, bh) + margin * 2
                    
                    center_x = (x_min + x_max) // 2
                    center_y = (y_min + y_max) // 2
                    
                    x1 = center_x - size // 2
                    y1 = center_y - size // 2
                    x2 = x1 + size
                    y2 = y1 + size
                    
                    # Clamp to valid frame bounds
                    x1c, y1c = max(0, x1), max(0, y1)
                    x2c, y2c = min(w, x2), min(h, y2)
                    roi = frame[y1c:y2c, x1c:x2c]
                    roi_valid = True
                else:
                    x1, y1, x2, y2 = 0, 0, 0, 0
                    roi = np.array([])
            else:
                # Fixed central ROI if MediaPipe is disabled
                size = int(min(w, h) * 0.6)
                center_x, center_y = w // 2, h // 2
                x1 = center_x - size // 2
                y1 = center_y - size // 2
                x2 = x1 + size
                y2 = y1 + size
                x1c, y1c = max(0, x1), max(0, y1)
                x2c, y2c = min(w, x2), min(h, y2)
                roi = frame[y1c:y2c, x1c:x2c]
                roi_valid = True

            if roi_valid and roi.size > 0:
                self.frame_count += 1
                if self.frame_count % 3 == 0 or self.last_pred[0] == "-":
                    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    raw_letter, conf = self._predict(roi_rgb)
                    self.last_pred = (raw_letter, conf)
                else:
                    raw_letter, conf = self.last_pred

                self._update_logic(raw_letter, conf)

                # Prediction Colors
                frac = self.confirm_elapsed / CONFIRM_TIME_SEC
                if frac >= 1.0:
                    box_color = (57, 211, 83)
                elif frac >= 0.5:
                    box_color = (59, 200, 245)
                else:
                    box_color = (59, 130, 246)

                if DRAW_ROI:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    cv2.putText(frame, "Hand ROI" if USE_MEDIAPIPE else "Fixed ROI", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                
                cv2.putText(frame, f"{raw_letter} {conf:.0%}",
                            (x1 + 10, y2 - 14), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (88, 166, 255), 2)
            else:
                self.status_var.set("No valid ROI")
                self.confirm_elapsed = 0.0
                self.tracking_letter = None
                self._draw_timer(0.0)

            # Word overlay on frame
            cv2.putText(frame, f"Word: {self.word}",
                        (12, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (255, 220, 80), 2)

            # Resize and display
            disp_h = 440
            disp_w = int(w * disp_h / h)
            frame_disp = cv2.resize(frame, (disp_w, disp_h))

            img_rgb = cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            tk_img  = ImageTk.PhotoImage(pil_img)

            self.cam_label.config(image=tk_img)
            self.cam_label.image = tk_img

        # FPS calculation
        t_end = time.time()
        self.fps_times.append(t_end - t_start)
        if len(self.fps_times) > 2:
            avg = sum(self.fps_times) / len(self.fps_times)
            self.fps_val = 1.0 / avg if avg > 0 else 0
            self.fps_var.set(f"FPS: {self.fps_val:.0f}")

        self._schedule_frame()

    # ----------------------------------------------------------
    #  BUTTON ACTIONS
    # ----------------------------------------------------------
    def _backspace(self):
        if self.word:
            self.word = self.word[:-1]
            self.last_confirmed = self.word[-1] if self.word else None
            self.word_var.set(self.word if self.word else "\u2014")

    def _add_space(self):
        self.word += " "
        self.last_confirmed = "SPACE"
        self.word_var.set(self.word)

    def _clear(self):
        self.word             = ""
        self.last_confirmed   = None
        self.tracking_letter  = None
        self.confirm_elapsed  = 0.0
        self.pred_buffer.clear()
        self.stable_letter    = "-"
        self.current_letter   = "-"
        self.stability_frac   = 0.0
        self.status_var.set("Waiting for hand\u2026")
        self.cur_letter_var.set("-")
        self.stab_letter_var.set("-")
        self.word_var.set("\u2014")
        self._draw_progress(0)
        self._draw_timer(0)

    def _on_close(self):
        self.running = False
        if hasattr(self, 'mp_hands') and self.mp_hands:
            self.mp_hands.close()
        self.cap.release()
        self.root.destroy()


# ============================================================
#  ENTRY POINT
# ============================================================
def main():
    print("=" * 55)
    print("  ISL Real-Time Recognition System (Enhanced)")
    print("=" * 55)
    print(f"  Device       : {device}")
    print(f"  Model        : {MODEL_PATH}")
    print(f"  Confidence   : >= {MIN_CONFIDENCE:.0%}")
    print(f"  Confirm Time : {CONFIRM_TIME_SEC}s")
    print(f"  TTA          : {'ON' if TTA_ENABLED else 'OFF'}")
    print(f"  MediaPipe    : {'Enabled (Dynamic Hand Tracking)' if USE_MEDIAPIPE else 'Disabled (Fixed ROI)'}")
    print(f"  Draw ROI     : {'ON' if DRAW_ROI else 'OFF'}")
    print("=" * 55)
    print("Loading model, please wait...")

    try:
        model = load_model()
        print("[OK] Model loaded successfully.\n")
    except Exception as exc:
        print(f"[ERR] Error: {exc}")
        tmp = tk.Tk()
        tmp.withdraw()
        messagebox.showerror("Model Load Error", str(exc))
        return

    root = tk.Tk()

    W, H = 1200, 720
    root.update_idletasks()
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    root.geometry(f"{W}x{H}+{(sw - W)//2}+{(sh - H)//2}")

    ISLApp(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
