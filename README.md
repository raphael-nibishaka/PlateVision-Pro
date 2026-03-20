# PlateVision-Pro

Automatic Number Plate Recognition (ANPR) for **Rwanda-style plates** (`AAA999A`: three letters, three digits, one letter). The stack is deliberately small: **OpenCV** for geometry and preprocessing, **Tesseract** for text, and plain **CSV + JSON** for logs. Everything runs on the **CPU**—no GPU or deep-learning detector—so it is easy to run on a laptop with a webcam.

**Author:** Raphael Nibishaka · **GitHub:** [@raphael-nibishaka](https://github.com/raphael-nibishaka) · **Repo:** [PlateVision-Pro](https://github.com/raphael-nibishaka/PlateVision-Pro)

![Pipeline preview](https://github.com/user-attachments/assets/1146f3d9-c839-49f3-a53a-fdb31f6a091e)

---

## Table of contents

1. [High-level design](#high-level-design)  
2. [Pipeline (step by step)](#pipeline-step-by-step)  
3. [Repository layout](#repository-layout)  
4. [Installation](#installation)  
5. [Running the project](#running-the-project)  
6. [Logging: CSV and JSON](#logging-csv-and-json)  
7. [Configuration reference](#configuration-reference)  
8. [Dependencies](#dependencies)  
9. [Troubleshooting](#troubleshooting)  
10. [Limitations and ideas](#limitations-and-ideas)  
11. [License / third-party](#license--third-party)

---

## High-level design

The problem is split into **stages** so you can debug each one in isolation (`detect.py` → `align.py` → `ocr.py` → `validate.py`) before using the full loop in `temporal.py`.

| Idea | How this project implements it |
|------|--------------------------------|
| Find “something plate-shaped” | Edge map + contours + **minimum area rectangle** + **aspect ratio** and **area** thresholds |
| Make text readable for OCR | **Perspective warp** to a fixed rectangle (**450×140**) |
| Read characters | Grayscale → blur → **Otsu threshold** → Tesseract **PSM 8** with an **alphanumeric whitelist** |
| Reject garbage | Regex `[A-Z]{3}[0-9]{3}[A-Z]` on cleaned text |
| Reduce flicker / false saves | Rolling buffer + **majority vote** + **per-plate cooldown** |

The detector is **classical CV**, not a trained plate detector. It works best when the plate has **contrast** against the bumper, is **large enough** in the frame, and is not extremely motion-blurred.

---

## Pipeline (step by step)

```mermaid
flowchart LR
  CAM[Webcam frame]
  DET[Canny + contours]
  ALIGN[Warp 450x140]
  PRE[Blur + Otsu]
  OCR[Tesseract]
  VAL[Regex AAA999A]
  TMP[Buffer + majority]
  LOG[CSV + JSON]

  CAM --> DET --> ALIGN --> PRE --> OCR --> VAL --> TMP --> LOG
```

### 1. Detection (`detect.py`, shared logic in other modules)

On each frame:

1. Convert to **grayscale**.  
2. **Gaussian blur** `(5,5)` to suppress noise.  
3. **Canny** edges with thresholds `100` and `200`.  
4. Find **external contours**.  
5. For each contour: compute **area**; skip if below `MIN_AREA` (default **600**).  
6. Fit **`cv2.minAreaRect`**; derive width/height and **aspect ratio** `max(w,h)/min(w,h)`.  
7. Keep rectangles whose aspect ratio lies in **`[AR_MIN, AR_MAX]`** (default **2.0–8.0**), roughly “wide bar” shapes.

When multiple candidates exist, later stages pick the **largest** by rectangle area (`w * h`).

### 2. Alignment (`align.py`)

Corner order is fixed with **`order_points`** (sum/diff of coordinates) so the warp is stable. **`cv2.getPerspectiveTransform`** + **`warpPerspective`** map the quadrilateral to a **450×140** canonical plate image.

### 3. OCR (`ocr.py`, `validate.py`, `temporal.py`)

On the warped plate:

1. Grayscale → Gaussian blur.  
2. **`cv2.threshold(..., THRESH_BINARY + THRESH_OTSU)`** → single-channel binary image.  
3. **`pytesseract.image_to_string`** with:
   - `--psm 8` — treat input as a **single word** (good for a tight crop).  
   - `--oem 3` — default LSTM engine.  
   - `tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789`  
4. String cleanup: uppercase, strip spaces and hyphens (exact rules vary slightly by module, but all feed into the same pattern idea).

### 4. Validation (`validate.py`)

Pattern: **`[A-Z]{3}[0-9]{3}[A-Z]`** (Rwanda-style). The code searches this **inside** the OCR string so minor padding noise can still match if the seven correct characters appear in order.

### 5. Temporal confirmation and logging (`temporal.py`)

- Maintains a **FIFO buffer** of the last `BUFFER_SIZE` **valid** plate strings (default **5**).  
- **Majority vote** (`collections.Counter`) picks the most frequent plate in that window—this dampens single-frame OCR glitches.  
- **Logging** only when:
  - There is a confirmed plate from the vote, **and**  
  - It differs from `last_saved_plate`, **and**  
  - At least **`COOLDOWN`** seconds (default **10**) have passed since the last save.  

Each accepted event appends one row to **`plates_log.csv`** and one object to the array in **`plates_log.json`** (see below).

---

## Repository layout

```
PlateVision-Pro/
├── src/
│   ├── camera.py       # Opens default camera; preview only
│   ├── detect.py       # Draws all plate-like minAreaRects
│   ├── align.py        # Detection + warp preview
│   ├── ocr.py          # Detection + warp + raw OCR + threshold debug windows
│   ├── validate.py     # Same + VALID / raw OCR overlay
│   └── temporal.py     # Full pipeline + majority vote + CSV/JSON logs
├── plates_log.csv      # Created/updated in project root when you run temporal.py
├── plates_log.json     # Same events as structured JSON array
├── requirements.txt
└── README.md
```

**Important:** Log paths are **relative to the current working directory**. Run scripts from the repository root (e.g. `python src/temporal.py`) so logs land next to `README.md`.

---

## Installation

### Prerequisites

| Requirement | Notes |
|-------------|--------|
| Python | **3.8+** recommended (older 3.x may work) |
| Webcam | Index `0` is used (`VideoCapture(0)`) |
| Tesseract | Must be installed **on the system**; `pytesseract` is only a wrapper |

### Clone and virtual environment

```bash
git clone https://github.com/raphael-nibishaka/PlateVision-Pro.git
cd PlateVision-Pro
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Tesseract

- **Windows:** [UB Mannheim builds](https://github.com/UB-Mannheim/tesseract/wiki) — install and add the folder containing `tesseract.exe` to your **PATH**, or configure `pytesseract.pytesseract.tesseract_cmd` in code (see [Troubleshooting](#troubleshooting)).  
- **macOS:** `brew install tesseract`  
- **Debian/Ubuntu:** `sudo apt update && sudo apt install tesseract-ocr`

---

## Running the project

Always prefer running from the **project root** so imports and log paths stay consistent.

| Command | What you should see |
|---------|----------------------|
| `python src/camera.py` | Live preview; confirms camera index `0` works |
| `python src/detect.py` | Green polygons on plate-like regions |
| `python src/align.py` | Warped plate sub-window |
| `python src/ocr.py` | Aligned plate + threshold + raw OCR text |
| `python src/validate.py` | `VALID: AAA999A` or raw OCR when invalid |
| `python src/temporal.py` | `CONFIRMED:` label; console `SAVED ...` when logged |

Press **`q`** in the OpenCV window to quit any of these scripts.

---

## Logging: CSV and JSON

Both files live in the **repository root** and are written by **`temporal.py`** only.

### `plates_log.csv`

- **UTF-8**, standard CSV.  
- First row is the header: `Plate Number`, `Timestamp`.  
- Each subsequent row is one accepted event.  
- **Timestamp** format: `YYYY-MM-DD HH:MM:SS` (local time from `time.strftime`).

Example:

```csv
Plate Number,Timestamp
RAB123A,2025-03-20 14:32:01
```

### `plates_log.json`

- A **JSON array** of objects.  
- Each object: `{ "plate": "<string>", "timestamp": "<same format as CSV>" }`.  
- On startup, if the file is missing, it is initialized as `[]`.  
- Each new plate **reads the full array, appends one element, and rewrites the file** — fine for small logs; for very high volume you might switch to **JSON Lines** (`.jsonl`) in a future revision.

Example:

```json
[
  {
    "plate": "RAB123A",
    "timestamp": "2025-03-20 14:32:01"
  }
]
```

---

## Configuration reference

Constants are **duplicated per file** in this codebase (each stage script is self-contained). For behavior changes, update the relevant `src/*.py` files consistently.

| Symbol | Default | Location | Meaning |
|--------|---------|----------|---------|
| `MIN_AREA` | `600` | `detect`, `align`, `ocr`, `validate`, `temporal` | Minimum contour area to consider |
| `AR_MIN`, `AR_MAX` | `2.0`, `8.0` | same | Allowed aspect ratio of min-area rectangle |
| Canny thresholds | `100`, `200` | same | Edge detector sensitivity |
| Gaussian blur | `(5, 5)` | same | Pre-Canny smoothing |
| `W_OUT`, `H_OUT` | `450`, `140` | `align`, `ocr`, `validate`, `temporal` | Normalized plate size after warp |
| `PLATE_RE` | `[A-Z]{3}[0-9]{3}[A-Z]` | `validate`, `temporal` | Valid plate pattern |
| `BUFFER_SIZE` | `5` | `temporal` | Frames contributing to majority vote |
| `COOLDOWN` | `10` | `temporal` | Seconds before logging the same plate again |
| `csv_file` / `json_file` | `plates_log.csv`, `plates_log.json` | `temporal` | Output paths |

**Tuning tips:** If you get **no boxes**, try lowering `MIN_AREA` slightly or relaxing `AR_MIN`/`AR_MAX`. If you get **too many** false rectangles, raise `MIN_AREA` or tighten the aspect ratio band. If OCR is **noisy**, improve lighting, move closer, or experiment with blur/Canny (advanced).

---

## Dependencies

Pinned in `requirements.txt`:

| Package | Role |
|---------|------|
| `opencv-python` | Camera IO, geometry, preprocessing |
| `numpy` | Arrays for points and transforms |
| `pytesseract` | Python bindings to Tesseract |
| `pandas` | In `requirements.txt` for notebooks or offline analysis; **not imported** by `src/` scripts |

---

## Troubleshooting

**`Camera not opened`**

- Another app may be using the webcam.  
- Try a different USB port or camera.  
- On some systems you need to change the index: `VideoCapture(0)` → `1`.

**`TesseractNotFoundError` or Tesseract fails on Windows**

- Ensure `tesseract.exe` is on **PATH**, or set at the top of your script (after imports):

  ```python
  import pytesseract
  pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
  ```

**Empty detection / no green box**

- Plate too small or low contrast; move closer or add light.  
- Bumper/grille edges may dominate; adjust `MIN_AREA` and aspect ratio constants.

**OCR wrong but box looks good**

- Check the **“Thresholded Plate”** window in `ocr.py` / `validate.py` — if characters are broken, thresholding or blur may need tuning.

**Logs not appearing**

- Confirm you ran **`temporal.py`**, not only `validate.py`.  
- Confirm you started the shell from the **project root** (or logs will be created in whatever directory was current).

**JSON file corrupted**

- If manual edits broke JSON, replace contents with `[]` or delete the file; `temporal.py` will recreate an empty array when needed.

---

## Limitations and ideas

- **Classical detector** — performance depends on scene; it is not robust to all angles, motion blur, or partial occlusion compared to a trained detector.  
- **Single plate focus** — largest candidate wins; multiple plates in frame are not handled separately.  
- **Rwanda pattern only** — other countries need regex (and possibly training data) changes.  
- **JSON rewrite** — entire array is rewritten per save; switch to append-only `.jsonl` if you log thousands of events per session.

Possible extensions: alternate camera index via CLI argument, YAML config file, optional `tesseract_cmd` from environment variable, or a small REST API that tails the JSON log.

---

## License / third-party

This project is intended for **learning and local experimentation**. **Tesseract** and **OpenCV** have their own licenses; verify them before redistributing binaries or bundling in a commercial product.
