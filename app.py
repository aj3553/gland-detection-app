"""
Gland Segmentation & Cancer Classification - FINAL WORKING VERSION
Handles Warwick_QU_Dataset structure (images + _anno masks in same folder)
Run: streamlit run app.py
"""

import os
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from glob import glob
from skimage import measure, morphology
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")
import streamlit as st


# =========================================================
# CORE FUNCTIONS
# =========================================================
def segment_glands(img_bgr):
    """Segment gland regions using HSV + CLAHE + Otsu + Morphology"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    s_eq = clahe.apply(s)
    _, th_s = cv2.threshold(s_eq, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(th_s, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask_filled = morphology.remove_small_holes(mask.astype(bool), area_threshold=500)
    mask_clean = morphology.remove_small_objects(mask_filled, min_size=300)
    return (mask_clean.astype(np.uint8)) * 255


def compute_metrics(pred_mask, gt_mask):
    p = (pred_mask > 127).astype(np.uint8).ravel()
    g = (gt_mask > 127).astype(np.uint8).ravel()
    tp = np.sum((p == 1) & (g == 1))
    tn = np.sum((p == 0) & (g == 0))
    fp = np.sum((p == 1) & (g == 0))
    fn = np.sum((p == 0) & (g == 1))
    return {
        "sensitivity": tp / (tp + fn + 1e-8),
        "specificity": tn / (tn + fp + 1e-8),
        "accuracy": (tp + tn) / (tp + tn + fp + fn + 1e-8),
        "dice": 2 * tp / (2 * tp + fp + fn + 1e-8)
    }


def extract_features(img_bgr, gland_mask):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    nuclei = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 25, 8)
    nuclei_density = np.sum(nuclei > 0) / nuclei.size
    labeled = measure.label(gland_mask > 0)
    regions = measure.regionprops(labeled)
    n_glands = len(regions)
    areas = [r.area for r in regions] if regions else [0]
    mean_area = float(np.mean(areas))
    std_area = float(np.std(areas))
    solidities = [r.solidity for r in regions] if regions else [1.0]
    perimeters = [r.perimeter for r in regions] if regions else [1.0]
    circularities = [4 * np.pi * a / (p ** 2 + 1e-8) for a, p in zip(areas, perimeters)]
    mean_solidity = float(np.mean(solidities))
    mean_circular = float(np.mean(circularities))
    roi = cv2.bitwise_and(gray, gray, mask=gland_mask)
    texture_std = float(np.std(roi[gland_mask > 0])) if np.any(gland_mask) else 0.0
    return [nuclei_density, n_glands, mean_area, std_area,
            mean_solidity, mean_circular, texture_std]


# =========================================================
# WARWICK DATASET HANDLING
# =========================================================
def load_grade_map(csv_path):
    """
    Load Warwick Grade.csv robustly.
    Handles formats like:
      Image Name,Grade
      testA_1,Benign
      testA_2,Malignant
    Or:
      Test Image,Grade
      Test_1,Benign
    """
    mapping = {}
    if not csv_path or not os.path.exists(csv_path):
        return mapping

    try:
        with open(csv_path, newline="", encoding="utf-8", errors="ignore") as f:
            # Read all lines to inspect
            lines = f.read().splitlines()

        # Find header line (first line with 'grade' or 'image')
        header_idx = 0
        for i, line in enumerate(lines):
            low = line.lower()
            if "grade" in low or "image" in low or "label" in low:
                header_idx = i
                break

        reader = csv.reader(lines[header_idx:])
        rows = list(reader)
        if len(rows) < 2:
            return mapping

        headers = [h.strip().lower() for h in rows[0]]
        name_col = 0
        grade_col = 1

        for i, h in enumerate(headers):
            if "image" in h or "name" in h or "file" in h:
                name_col = i
            if "grade" in h or "label" in h or "class" in h:
                grade_col = i

        for row in rows[1:]:
            if len(row) <= max(name_col, grade_col):
                continue
            raw_name = row[name_col].strip()
            label = row[grade_col].strip().lower()
            if not raw_name:
                continue
            # Strip extension if any
            name = os.path.splitext(os.path.basename(raw_name))[0]
            # Also strip _anno if present
            name = name.replace("_anno", "")

            if "malig" in label:
                mapping[name] = "Malignant"
            elif "benign" in label or "normal" in label:
                mapping[name] = "Benign"

        print(f"[CSV] Loaded {len(mapping)} entries from {csv_path}")
        return mapping

    except Exception as e:
        print(f"[CSV ERROR] {e}")
        return mapping


def find_grade_csv(base):
    """Find Grade.csv or grade.csv anywhere in the dataset folder."""
    for root, _, files in os.walk(base):
        for f in files:
            if f.lower().endswith(".csv"):
                if "grade" in f.lower() or "label" in f.lower():
                    return os.path.join(root, f)
    return None


def get_images_from_folder(folder):
    if not folder or not os.path.isdir(folder):
        return []
    files = []
    for ext in ["*.bmp", "*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]:
        files.extend(glob(os.path.join(folder, ext)))
        files.extend(glob(os.path.join(folder, ext.upper())))
    return sorted(set(files))


def find_pairs_in_folder(folder):
    """
    Warwick structure: images + _anno masks in SAME folder.
    e.g., testA_1.bmp + testA_1_anno.bmp
    Returns list of (image_path, mask_path_or_None)
    """
    all_files = get_images_from_folder(folder)
    anno_files = {}
    base_files = {}

    for f in all_files:
        base = os.path.splitext(os.path.basename(f))[0]
        if base.endswith("_anno"):
            original = base[:-5]  # remove _anno
            anno_files[original] = f
        else:
            base_files[base] = f

    pairs = []
    for name, img_path in sorted(base_files.items()):
        mask_path = anno_files.get(name, None)
        pairs.append((img_path, mask_path))

    return pairs


# =========================================================
# MAIN PIPELINE
# =========================================================
def run_pipeline(dataset_root, progress_cb=None, log_cb=None):
    def log(msg):
        if log_cb: log_cb(msg)
        print(msg)

    def progress(pct):
        if progress_cb: progress_cb(pct)

    results = {"seg_metrics": {}, "classifier_acc": None, "confusion_matrix": None,
               "output_dir": None, "saved_images": [], "error": None,
               "predictions": []}

    try:
        log("=" * 60)
        log(" GLAND SEGMENTATION + CLASSIFICATION - WARWICK DATASET")
        log("=" * 60)
        log(f"Dataset: {dataset_root}")
        progress(5)

        if not os.path.isdir(dataset_root):
            results["error"] = f"Folder not found: {dataset_root}"
            return results

        # Load grade CSV
        grade_csv = find_grade_csv(dataset_root)
        log(f"Grade CSV: {grade_csv}")
        grade_map = load_grade_map(grade_csv)
        log(f"Grade entries: {len(grade_map)}")

        if len(grade_map) == 0:
            log("[WARN] Grade CSV mein kuch nahi mila. Pehli 5 lines dekh rahe hain:")
            if grade_csv and os.path.exists(grade_csv):
                with open(grade_csv, encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f):
                        if i >= 5: break
                        log(f"  > {line.strip()}")

        # Find pairs in main folder
        log("\n--- Scanning dataset folder ---")
        pairs = find_pairs_in_folder(dataset_root)
        log(f"Total image-mask pairs: {len(pairs)}")
        log(f"  Images with masks: {sum(1 for p in pairs if p[1] is not None)}")
        log(f"  Images without masks: {sum(1 for p in pairs if p[1] is None)}")

        if not pairs:
            results["error"] = "No images found in dataset folder."
            return results

        # Show first 3 pairs for debugging
        log("\nSample pairs:")
        for img, mask in pairs[:3]:
            log(f"  {os.path.basename(img)}  ->  {os.path.basename(mask) if mask else 'NO MASK'}")

        output_dir = os.path.join(os.path.dirname(dataset_root), "outputs")
        os.makedirs(output_dir, exist_ok=True)
        results["output_dir"] = output_dir

        # ---------- SEGMENTATION METRICS ----------
        pairs_mask = [(i, m) for i, m in pairs if m]
        if pairs_mask:
            log(f"\n--- Segmentation Evaluation ({len(pairs_mask)} pairs) ---")
            all_m = {"sensitivity": [], "specificity": [], "accuracy": [], "dice": []}
            progress(15)
            limit = min(40, len(pairs_mask))
            for idx, (ip, mp) in enumerate(pairs_mask[:limit]):
                img = cv2.imread(ip)
                gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                if img is None or gt is None:
                    continue
                gt_bin = ((gt > 127).astype(np.uint8)) * 255
                pred = segment_glands(img)
                m = compute_metrics(pred, gt_bin)
                for k in all_m: all_m[k].append(m[k])
                if idx % 5 == 0:
                    log(f"  {os.path.basename(ip)}: Sens={m['sensitivity']:.3f} "
                        f"Spec={m['specificity']:.3f} Acc={m['accuracy']:.3f} Dice={m['dice']:.3f}")
                progress(15 + int(30 * (idx + 1) / limit))

            if all_m["accuracy"]:
                results["seg_metrics"] = {k: float(np.mean(v)) for k, v in all_m.items()}
                log("\n[AVERAGE SEGMENTATION METRICS]")
                for k, v in results["seg_metrics"].items():
                    log(f"  {k:12s}: {v:.4f}")

        # ---------- CLASSIFICATION ----------
        log("\n--- Classification (Benign vs Malignant) ---")
        progress(50)

        X, y, names_used = [], [], []
        for ip, mp in pairs:
            name = os.path.splitext(os.path.basename(ip))[0]
            label = grade_map.get(name, "")
            if label not in ("Benign", "Malignant"):
                continue
            img = cv2.imread(ip)
            if img is None:
                continue
            mask = segment_glands(img)
            feats = extract_features(img, mask)
            X.append(feats)
            y.append(1 if label == "Malignant" else 0)
            names_used.append(name)

        log(f"Labelled samples: {len(X)} (Benign: {y.count(0)}, Malignant: {y.count(1)})")
        progress(65)

        if len(X) >= 10 and len(set(y)) == 2:
            X = np.array(X, dtype=np.float32)
            y = np.array(y)

            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.25, random_state=42, stratify=y)
            clf = RandomForestClassifier(n_estimators=200, random_state=42)
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_te)
            acc = accuracy_score(y_te, y_pred)
            cm = confusion_matrix(y_te, y_pred)
            results["classifier_acc"] = float(acc)
            results["confusion_matrix"] = cm.tolist()
            log(f"[CLASSIFIER] Test Accuracy = {acc*100:.2f}%")
            log(f"Confusion Matrix:\n{cm}")

            # Save confusion matrix
            plt.figure(figsize=(4, 3.5))
            plt.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    plt.text(j, i, cm[i, j], ha="center", va="center",
                             color="black", fontsize=14, fontweight="bold")
            plt.xticks([0, 1], ["Benign", "Malignant"])
            plt.yticks([0, 1], ["Benign", "Malignant"])
            plt.xlabel("Predicted"); plt.ylabel("Actual")
            plt.title(f"Confusion Matrix (Acc={acc*100:.1f}%)")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
            plt.close()

            # Per-image prediction for first 20
            for i in range(min(20, len(X))):
                pred_label = "Malignant" if clf.predict([X[i]])[0] == 1 else "Benign"
                actual_label = "Malignant" if y[i] == 1 else "Benign"
                results["predictions"].append({
                    "image": names_used[i],
                    "predicted": pred_label,
                    "actual": actual_label,
                    "correct": pred_label == actual_label
                })
        else:
            log("[WARN] Classification ke liye kaafi samples nahi mile.")
            log("       Possible reasons:")
            log(f"       - Grade map empty: {len(grade_map)} entries")
            log(f"       - Labelled samples: {len(X)}")
            if len(y) > 0:
                log(f"       - Only one class present: {set(y)}")

        # ---------- SAVE VISUALISATIONS ----------
        log("\n--- Saving sample visualisations ---")
        progress(85)
        saved = []
        for ip, mp in pairs[:5]:
            name = os.path.splitext(os.path.basename(ip))[0]
            img = cv2.imread(ip)
            if img is None:
                continue
            pred = segment_glands(img)
            n_cols = 3 if mp else 2
            fig, ax = plt.subplots(1, n_cols, figsize=(12, 4))
            ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax[0].set_title(f"Original: {name}")
            ax[1].imshow(pred, cmap="gray")
            ax[1].set_title("Predicted Mask")
            if mp:
                gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                if gt is not None:
                    ax[2].imshow(gt > 127, cmap="gray")
                    ax[2].set_title("Ground Truth")
            for a in ax: a.axis("off")
            plt.tight_layout()
            sp = os.path.join(output_dir, f"{name}_result.png")
            plt.savefig(sp, dpi=120); plt.close()
            saved.append(sp)

        results["saved_images"] = saved
        log(f"[DONE] Saved in: {output_dir}")
        progress(100)
        return results

    except Exception as e:
        import traceback
        log(f"[EXCEPTION] {e}")
        log(traceback.format_exc())
        results["error"] = str(e)
        return results


# =========================================================
# STREAMLIT UI
# =========================================================
st.set_page_config(page_title="Gland Cancer Detection", page_icon="🩺", layout="wide")

st.markdown("""
<style>
.title-box { background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
    color: white; padding: 25px; border-radius: 15px; text-align: center;
    margin-bottom: 20px; box-shadow: 0 4px 15px rgba(0,0,0,0.2); }
.title-box h1 { margin: 0; font-size: 2.2em; }
.title-box p { margin: 5px 0 0 0; opacity: 0.9; }
.metric-card { background: white; padding: 20px; border-radius: 12px;
    text-align: center; box-shadow: 0 3px 10px rgba(0,0,0,0.1);
    border-top: 4px solid #4b6cb7; margin-bottom: 10px; }
.metric-card h3 { margin: 0; color: #555; font-size: 0.95em; text-transform: uppercase; }
.metric-card h2 { margin: 8px 0 0 0; color: #182848; font-size: 2em; }
.metric-card.good { border-top-color: #2ecc71; }
.metric-card.good h2 { color: #27ae60; }
.metric-card.bad { border-top-color: #e74c3c; }
.metric-card.bad h2 { color: #c0392b; }
.stButton > button { width: 100%; background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
    color: white; font-size: 1.15em; font-weight: bold; padding: 14px;
    border-radius: 10px; border: none; box-shadow: 0 4px 10px rgba(0,0,0,0.2); }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="title-box">
<h1>🩺 Gland Cancer Detection App</h1>
<p>CEP - Digital Image Processing (CEN-745) | Bahria University Islamabad Campus</p>
</div>
""", unsafe_allow_html=True)

if "results" not in st.session_state: st.session_state.results = None
if "log_text" not in st.session_state: st.session_state.log_text = ""

dataset_path = st.text_input(
    "📁 Dataset Folder Path (full path paste karein)",
    placeholder="C:/Users/HP/OneDrive/Desktop/DIP CEP/archive (1)/Warwick_QU_Dataset"
)

if st.button("▶️ START PROCESSING", type="primary"):
    if not dataset_path or not os.path.isdir(dataset_path):
        st.error("❌ Invalid dataset folder. Full path paste karein.")
    else:
        progress_bar = st.progress(0)
        status_text = st.empty()
        log_area = st.empty()
        logs = []
        def progress_cb(pct):
            progress_bar.progress(min(int(pct), 100))
            status_text.text(f"Progress: {pct}%")
        def log_cb(msg):
            logs.append(str(msg))
            log_area.code("\n".join(logs[-20:]), language="text")
        results = run_pipeline(dataset_path, progress_cb, log_cb)
        st.session_state.results = results
        st.session_state.log_text = "\n".join(logs)
        progress_bar.progress(100)
        status_text.text("✅ Done!")
        st.rerun()

if st.session_state.results:
    r = st.session_state.results
    if r.get("error"):
        st.error(f"❌ {r['error']}")
    else:
        st.markdown("---\n### 📊 Results")
        seg = r.get("seg_metrics", {})
        cls = r.get("classifier_acc")

        if seg:
            cols = st.columns(4)
            def card(col, label, val, good=False, bad=False):
                cls_n = "good" if good else ("bad" if bad else "")
                with col:
                    st.markdown(f'<div class="metric-card {cls_n}"><h3>{label}</h3><h2>{val}</h2></div>',
                                unsafe_allow_html=True)
            card(cols[0], "Sensitivity", f"{seg.get('sensitivity',0)*100:.1f}%",
                 good=seg.get('sensitivity',0) > 0.8)
            card(cols[1], "Specificity", f"{seg.get('specificity',0)*100:.1f}%",
                 good=seg.get('specificity',0) > 0.8)
            card(cols[2], "Accuracy", f"{seg.get('accuracy',0)*100:.1f}%",
                 good=seg.get('accuracy',0) > 0.8)
            card(cols[3], "Dice", f"{seg.get('dice',0)*100:.1f}%",
                 good=seg.get('dice',0) > 0.8)

        if cls is not None:
            st.markdown("---\n### 🩺 Classification (Benign vs Malignant)")
            ca, cb = st.columns([1, 1])
            with ca:
                good = cls > 0.8
                st.markdown(f'<div class="metric-card {"good" if good else ""}" style="padding:30px;">'
                            f'<h3>Classifier Accuracy</h3>'
                            f'<h2>{cls*100:.1f}%{" ✅" if good else ""}</h2></div>',
                            unsafe_allow_html=True)
            with cb:
                cm = r.get("confusion_matrix")
                if cm:
                    fig, ax = plt.subplots(figsize=(5, 4))
                    ax.imshow(cm, cmap="Blues")
                    for i in range(2):
                        for j in range(2):
                            ax.text(j, i, cm[i][j], ha="center", va="center",
                                    color="black", fontsize=16, fontweight="bold")
                    ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "Malignant"])
                    ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "Malignant"])
                    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
                    ax.set_title("Confusion Matrix")
                    st.pyplot(fig)

        # Per-image predictions table
        preds = r.get("predictions", [])
        if preds:
            st.markdown("---\n### 🔍 Per-Image Predictions (Sample)")
            st.dataframe(preds, use_container_width=True)

        st.markdown("---\n### 🖼️ Saved Visualisations")
        for ip in r.get("saved_images", []):
            if os.path.exists(ip):
                st.image(ip, caption=os.path.basename(ip), use_container_width=True)

        with st.expander("📜 Full Log"):    st.code(st.session_state.log_text, language="text")