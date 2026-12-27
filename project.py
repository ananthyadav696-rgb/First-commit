"""Feature extraction and fault classification for rotating-machine datasets.

The default CSV mode reads vibration recordings from dataset/ and uses each
recording's filename stem as its class label. The original KAIST .mat/.tdms
dataset remains available through the vibration, acoustic, and current_temp modes.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ===================== USER SETTINGS (EDIT HERE) =====================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"      # Put the dataset files or archive here
OUTPUT_DIR = BASE_DIR / "outputs"    # Reports & plots saved here

MODALITY = "csv"          # "csv", "vibration", "acoustic", or "current_temp"
SPLIT = "window"          # "load" (cross-load test) or "window" (chronological split)
TEST_LOAD = "4Nm"         # Held-out load when SPLIT = "load" ("0Nm", "2Nm", or "4Nm")
MODEL = "rf"              # "rf" (Random Forest), "svm", or "mlp"

WINDOW_SEC = 0.5          # Window length in seconds
CSV_WINDOW_SAMPLES = 8192 # CSV files have no time column; window by sample count
CSV_CHUNK_ROWS = 100_000  # Read large CSV recordings without loading them all into memory
CSV_SAMPLE_RATE = 1.0     # Normalized sample rate; CSV spectral features are cycles/sample
OVERLAP = 0.0             # Overlap fraction [0.0, 1.0]
MAX_WINDOWS = 120         # Max windows per recording (0 = use all)
INCLUDE_TEMP = False      # Only for current_temp (.tdms)

AUTO_EXTRACT = True       # Automatically unzip archives found in DATA_DIR
SHOW_PLOTS = False        # Set True in VS Code if you want popup plot windows
DEMO_MODE = False         # Set True to test on synthetic signals (no download needed)
# =====================================================================

DEFAULT_FS = {"vibration": 25600.0, "acoustic": 51200.0, "current_temp": 25600.0}
VIBRATION_CHANNELS = [
    "x_direction_housing_A",
    "y_direction_housing_A",
    "x_direction_housing_B",
    "y_direction_housing_B",
]
ACOUSTIC_CHANNELS = ["values"]
TDMS_CHANNELS = [
    "Temperature_housing_A",
    "Temperature_housing_B",
    "U-phase",
    "V-phase",
    "W-phase",
]
CSV_SIGNAL_COLUMNS = ["Vibration_1", "Vibration_2", "Vibration_3"]
FILENAME_RE = re.compile(
    r"^(?P<load>\d+Nm)_(?P<fault>Normal|BPFI|BPFO|Misalign|Unbalance)(?:_(?P<severity>[^.]+))?$",
    re.IGNORECASE,
)


def extract_zips(data_dir: Path) -> Set[Path]:
    incomplete_files: Set[Path] = set()
    if not data_dir.exists():
        return incomplete_files
    for zp in sorted(data_dir.glob("*.zip")):
        target = data_dir / zp.stem.replace(",", "_")
        if target.exists() and any(target.rglob("*")):
            with zipfile.ZipFile(zp, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    extracted = target / info.filename
                    if not extracted.is_file() or extracted.stat().st_size != info.file_size:
                        incomplete_files.add(extracted)
                        print(f"[warning] Missing or incomplete archive member: {extracted.name}")
            print(f"[skip] Existing extracted files found: {target.name}")
            continue
        print(f"[extract] {zp.name} -> {target} ...")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(target)
        print(f"[done] Extracted {zp.name}")
    return incomplete_files


def _extract_numeric(obj, prefix: str = "") -> List[Tuple[str, np.ndarray]]:
    found: List[Tuple[str, np.ndarray]] = []
    if obj is None:
        return found
    if isinstance(obj, np.ndarray):
        if obj.dtype.names is not None:
            for field in obj.dtype.names:
                val = obj[field]
                if val.size == 1:
                    val = val.flat[0]
                child = f"{prefix}.{field}" if prefix else field
                found.extend(_extract_numeric(val, child))
        elif obj.dtype == object:
            for i, item in enumerate(obj.flat):
                if isinstance(item, (np.ndarray, dict)):
                    found.extend(_extract_numeric(item, f"{prefix}[{i}]"))
        elif np.issubdtype(obj.dtype, np.number) and obj.size > 1:
            found.append((prefix, np.asarray(obj, dtype=np.float64)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if not k.startswith("__"):
                child = f"{prefix}.{k}" if prefix else k
                found.extend(_extract_numeric(v, child))
    return found


def _infer_fs(mat: dict, fallback: float) -> float:
    for k, val in mat.items():
        if k.startswith("__"):
            continue
        for name, arr in _extract_numeric(val, k):
            if name.lower().endswith("increment") and arr.size == 1 and float(arr.flat[0]) > 0:
                return 1.0 / float(arr.flat[0])
        if isinstance(val, np.ndarray) and val.dtype.names and "x_values" in val.dtype.names:
            xv = val["x_values"].flat[0]
            if isinstance(xv, np.ndarray) and xv.dtype.names and "increment" in xv.dtype.names:
                inc = np.asarray(xv["increment"].flat[0]).squeeze()
                if inc.size == 1 and float(inc) > 0:
                    return 1.0 / float(inc)
    return fallback


def _is_timestamp_like(name: str, arr: np.ndarray) -> bool:
    low = name.lower()
    if any(t in low for t in ("time", "stamp", "x_values", "start_value", "increment", "number_of")):
        return True
    if arr.ndim == 1 and arr.size > 100 and abs(arr[0]) < 1e-6 and np.all(np.diff(arr[:100]) > 0):
        return True
    return False


def _default_names(modality: str, n_ch: int, fallback: str) -> List[str]:
    if modality == "vibration" and n_ch == len(VIBRATION_CHANNELS):
        return list(VIBRATION_CHANNELS)
    if modality == "acoustic" and n_ch == len(ACOUSTIC_CHANNELS):
        return list(ACOUSTIC_CHANNELS)
    if modality == "current_temp" and n_ch == len(TDMS_CHANNELS):
        return list(TDMS_CHANNELS)
    return [f"{fallback}_ch{i}" for i in range(n_ch)]


def load_mat(path: Path, modality: str) -> Tuple[np.ndarray, List[str], float]:
    from scipy.io import loadmat

    fs = DEFAULT_FS[modality]
    try:
        mat = loadmat(path, squeeze_me=False, struct_as_record=True)
        fs = _infer_fs(mat, fs)
        extracted = _extract_numeric(mat)
    except NotImplementedError:
        import h5py

        extracted = []

        def visit(name: str, obj) -> None:
            if isinstance(obj, h5py.Dataset) and np.issubdtype(obj.dtype, np.number) and obj.size > 1:
                arr = np.asarray(obj[()], dtype=np.float64)
                if arr.ndim == 2 and arr.shape[0] < arr.shape[1] and arr.shape[0] <= 10:
                    arr = arr.T
                extracted.append((name, arr))

        with h5py.File(path, "r") as hf:
            hf.visititems(visit)

    if not extracted:
        raise ValueError(f"No numeric signal arrays found in {path}")

    siemens = [(n, a) for n, a in extracted if n.lower().endswith("y_values.values")]
    if siemens:
        name, arr = max(siemens, key=lambda x: x[1].size)
        arr = np.squeeze(arr)
        if arr.ndim == 1:
            arr = arr[:, None]
        elif arr.shape[0] < arr.shape[1] and arr.shape[0] <= 10:
            arr = arr.T
        return arr, _default_names(modality, arr.shape[1], name), fs

    big_2d = [(n, a) for n, a in extracted if a.ndim == 2 and min(a.shape) >= 1 and max(a.shape) > 100]
    if big_2d:
        non_meta = [(n, a) for n, a in big_2d if not _is_timestamp_like(n, a)]
        name, arr = max(non_meta or big_2d, key=lambda x: x[1].size)
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T
        if modality == "vibration" and arr.shape[1] == 5:
            arr = arr[:, 1:]
        elif modality == "acoustic" and arr.shape[1] == 2:
            arr = arr[:, 1:]
        return arr, _default_names(modality, arr.shape[1], name), fs

    vecs = [(n, a.ravel()) for n, a in extracted if a.size > 100 and not _is_timestamp_like(n, a.ravel())]
    if not vecs:
        vecs = [(n, a.ravel()) for n, a in extracted if a.size > 100]
    max_len = max(v.size for _, v in vecs)
    aligned = [(n, v) for n, v in vecs if v.size == max_len]
    return np.column_stack([v for _, v in aligned]), [n for n, _ in aligned], fs


def load_tdms(path: Path, include_temp: bool = False) -> Tuple[np.ndarray, List[str], float]:
    from nptdms import TdmsFile

    tdms = TdmsFile.read(path)
    fs = DEFAULT_FS["current_temp"]
    cols, names, lengths = [], [], []
    for group in tdms.groups():
        for ch in group.channels():
            low = ch.name.lower()
            if "time" in low or "stamp" in low:
                continue
            if not include_temp and "temp" in low:
                continue
            data = np.asarray(ch[:], dtype=np.float64)
            if data.size == 0:
                continue
            inc = ch.properties.get("wf_increment")
            if inc and float(inc) > 0:
                fs = 1.0 / float(inc)
            cols.append(data)
            names.append(f"{group.name}/{ch.name}")
            lengths.append(data.size)
    if not cols:
        raise ValueError(f"No signal channels found in {path}")
    target = max(lengths)
    aligned = [(n, c) for n, c in zip(names, cols) if c.size == target]
    return np.column_stack([c for _, c in aligned]), [n for n, _ in aligned], fs


def parse_file(path: Path) -> Optional[Tuple[str, str, str]]:
    m = FILENAME_RE.match(path.stem)
    if not m:
        return None
    canonical = {
        "normal": "Normal",
        "bpfi": "BPFI",
        "bpfo": "BPFO",
        "misalign": "Misalign",
        "unbalance": "Unbalance",
    }[m.group("fault").lower()]
    return m.group("load"), canonical, m.group("severity") or "none"


def discover_files(data_dir: Path, modality: str) -> List[Tuple[Path, str, str, str]]:
    if modality == "csv":
        return [
            (path, path.stem, path.stem, "filename-code")
            for path in sorted(data_dir.rglob("*.csv"))
            if data_dir.exists()
        ]
    exts = {".mat"} if modality in ("vibration", "acoustic") else {".tdms"}
    found = []
    if not data_dir.exists():
        return found
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        parts_low = [p.lower() for p in path.parts]
        if modality == "acoustic" and "vibration" in parts_low and "acoustic" not in parts_low:
            continue
        if modality == "vibration" and "acoustic" in parts_low and "vibration" not in parts_low:
            continue
        parsed = parse_file(path)
        if parsed:
            found.append((path, *parsed))
    return found


def extract_csv_file(path: Path) -> Tuple[List[dict], List[str]]:
    """Extract representative vibration windows from a large CSV recording."""
    names = CSV_SIGNAL_COLUMNS
    feature_names: List[str] = []
    selected_rows: List[Tuple[int, dict]] = []
    windows_seen = 0
    rng = np.random.default_rng(42)

    for chunk_idx, chunk in enumerate(
        pd.read_csv(path, usecols=CSV_SIGNAL_COLUMNS, chunksize=CSV_CHUNK_ROWS)
    ):
        signals = chunk.to_numpy(dtype=np.float64)
        signals = signals[np.isfinite(signals).all(axis=1)]
        if signals.shape[0] < CSV_WINDOW_SAMPLES:
            continue

        start = (signals.shape[0] - CSV_WINDOW_SAMPLES) // 2
        window = signals[start : start + CSV_WINDOW_SAMPLES]
        vec, feature_names = extract_features(window, CSV_SAMPLE_RATE, names)
        label = path.stem
        row = {
            "file": path.name,
            "load": label,
            "fault_class": label,
            "severity": "filename-code",
            "window_idx": chunk_idx,
        }
        row.update(zip(feature_names, vec))

        windows_seen += 1
        if MAX_WINDOWS <= 0 or len(selected_rows) < MAX_WINDOWS:
            selected_rows.append((chunk_idx, row))
        else:
            replace_idx = int(rng.integers(0, windows_seen))
            if replace_idx < MAX_WINDOWS:
                selected_rows[replace_idx] = (chunk_idx, row)

    selected_rows.sort(key=lambda item: item[0])
    return [row for _, row in selected_rows], feature_names


def extract_features(window: np.ndarray, fs: float, ch_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    eps = 1e-12
    n_samples, n_ch = window.shape
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    hann = np.hanning(n_samples)[:, None]
    centered = window - np.mean(window, axis=0, keepdims=True)
    spec = np.abs(np.fft.rfft(centered * hann, axis=0)) / (np.sum(hann) / 2.0 + eps)
    power = spec ** 2

    low_edge = min(1000.0, fs * (1000.0 / 25600.0))
    mid_edge = min(5000.0, fs * (5000.0 / 25600.0))
    low_m = freqs < low_edge
    mid_m = (freqs >= low_edge) & (freqs < mid_edge)
    high_m = freqs >= mid_edge
    suffixes = [
        "mean", "std", "rms", "peak", "p2p",
        "skew", "kurtosis", "crest_factor", "shape_factor", "impulse_factor",
        "spec_centroid", "spec_rms_freq", "peak_freq", "peak_amp",
        "spec_entropy", "band_low_ratio", "band_mid_ratio", "band_high_ratio",
    ]

    feats, feat_names = [], []
    for c in range(n_ch):
        x = window[:, c]
        ax = np.abs(x)
        std_v = float(np.std(x))
        rms_v = float(np.sqrt(np.mean(x ** 2)))
        peak_v = float(np.max(ax))
        abs_mean = float(np.mean(ax)) + eps
        p = power[:, c]
        p_sum = float(np.sum(p)) + eps
        p_norm = p / p_sum
        pi = int(np.argmax(spec[:, c]))
        feats.extend([
            float(np.mean(x)), std_v, rms_v, peak_v, float(np.ptp(x)),
            float(skew(x)) if std_v > eps else 0.0,
            float(kurtosis(x, fisher=False)) if std_v > eps else 3.0,
            peak_v / (rms_v + eps), rms_v / abs_mean, peak_v / abs_mean,
            float(np.sum(freqs * p_norm)),
            float(np.sqrt(np.sum((freqs ** 2) * p_norm))),
            float(freqs[pi]), float(spec[pi, c]),
            float(-np.sum(p_norm * np.log(p_norm + eps))),
            float(np.sum(p[low_m]) / p_sum),
            float(np.sum(p[mid_m]) / p_sum),
            float(np.sum(p[high_m]) / p_sum),
        ])
        feat_names.extend([f"{ch_names[c]}__{s}" for s in suffixes])
    return np.asarray(feats, dtype=np.float64), feat_names


def segment(sig: np.ndarray, fs: float, window_sec: float, overlap: float, max_win: int) -> List[np.ndarray]:
    win_len = max(16, int(round(window_sec * fs)))
    hop = max(1, int(round(win_len * (1.0 - overlap))))
    out = []
    for start in range(0, sig.shape[0] - win_len + 1, hop):
        out.append(sig[start : start + win_len])
        if max_win > 0 and len(out) >= max_win:
            break
    return out


def make_demo_table() -> Tuple[pd.DataFrame, List[str]]:
    rng = np.random.default_rng(42)
    fs = 25600.0
    t = np.arange(int(fs * 6.0)) / fs
    f_shaft, f_bpfi, f_bpfo = 50.17, 272.07, 179.43
    rows, feat_names = [], []
    for load, gain in {"0Nm": 1.0, "2Nm": 1.15, "4Nm": 1.32}.items():
        for cls in ["Normal", "BPFI", "BPFO", "Misalign", "Unbalance"]:
            sig = rng.normal(0, 0.12 * gain, size=(t.size, 4))
            sig += (0.25 * gain) * np.sin(2 * np.pi * f_shaft * t)[:, None]
            if cls == "BPFI":
                imp = (np.sin(2 * np.pi * f_bpfi * t) ** 12) * (1.0 + 0.6 * np.sin(2 * np.pi * f_shaft * t))
                sig += (1.1 * gain) * imp[:, None] * np.array([1.0, 0.85, 0.4, 0.35])
            elif cls == "BPFO":
                imp = (np.sin(2 * np.pi * f_bpfo * t) ** 10) * np.sin(2 * np.pi * 3200.0 * t)
                sig += (1.0 * gain) * imp[:, None] * np.array([0.9, 1.0, 0.3, 0.3])
            elif cls == "Misalign":
                sig += (0.85 * gain) * np.sin(2 * np.pi * 2 * f_shaft * t)[:, None]
                sig += (0.45 * gain) * np.sin(2 * np.pi * 3 * f_shaft * t)[:, None]
            elif cls == "Unbalance":
                sig[:, 0] += (1.25 * gain) * np.sin(2 * np.pi * f_shaft * t)
                sig[:, 1] += (1.25 * gain) * np.cos(2 * np.pi * f_shaft * t)
                sig[:, 2] += (0.55 * gain) * np.sin(2 * np.pi * f_shaft * t)
                sig[:, 3] += (0.55 * gain) * np.cos(2 * np.pi * f_shaft * t)
            for idx, w in enumerate(segment(sig, fs, WINDOW_SEC, OVERLAP, 0)):
                vec, names = extract_features(w, fs, VIBRATION_CHANNELS)
                if not feat_names:
                    feat_names = names
                row = {"file": f"{load}_{cls}_demo.mat", "load": load, "fault_class": cls, "severity": "demo", "window_idx": idx}
                row.update(zip(names, vec))
                rows.append(row)
    return pd.DataFrame(rows), feat_names


def main() -> None:
    if not SHOW_PLOTS:
        plt.switch_backend("Agg")

    if DEMO_MODE:
        print("DEMO_MODE = True -> running on synthetic KAIST-like 4-channel vibration data...")
        df, feat_names = make_demo_table()
    else:
        incomplete_files = extract_zips(DATA_DIR) if AUTO_EXTRACT else set()
        files = discover_files(DATA_DIR, MODALITY)
        if MODALITY == "csv" and incomplete_files:
            files = [entry for entry in files if entry[0] not in incomplete_files]
            print("Skipping CSV files that do not match the archive's expected size.")
        if not files:
            print(
                f"\nNo {MODALITY} files found in: {DATA_DIR}\n"
                "Place the dataset files in that folder, or set DEMO_MODE = True "
                "to test with synthetic data.\n"
            )
            return

        print(f"Found {len(files)} {MODALITY} files. Loading & extracting features...")
        if MODALITY == "csv":
            print("CSV class labels use filename stems; spectral frequencies are reported in cycles/sample.")
        rows, feat_names = [], []
        for path, load, cls, sev in files:
            if MODALITY == "csv":
                csv_rows, csv_feat_names = extract_csv_file(path)
                if not feat_names:
                    feat_names = csv_feat_names
                rows.extend(csv_rows)
                print(f"  [{cls:<9}] {path.name} -> {len(csv_rows)} sampled windows")
                continue
            if path.suffix.lower() == ".mat":
                sig, ch_names, fs = load_mat(path, MODALITY)
            else:
                sig, ch_names, fs = load_tdms(path, INCLUDE_TEMP)
            windows = segment(sig, fs, WINDOW_SEC, OVERLAP, MAX_WINDOWS)
            print(f"  [{load:>3} | {cls:<9} | {sev:<8}] {path.name} -> {sig.shape}, {fs:.0f} Hz, {len(windows)} windows")
            for idx, w in enumerate(windows):
                vec, names = extract_features(w, fs, ch_names)
                if not feat_names:
                    feat_names = names
                row = {"file": path.name, "load": load, "fault_class": cls, "severity": sev, "window_idx": idx}
                row.update(zip(names, vec))
                rows.append(row)
        df = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "features.csv", index=False)

    if SPLIT == "load" and df["load"].nunique() >= 2:
        test_df = df[df["load"] == TEST_LOAD].copy()
        train_df = df[df["load"] != TEST_LOAD].copy()
        split_desc = f"Cross-load (train={sorted(train_df['load'].unique())}, test=[{TEST_LOAD}])"
    else:
        tr_parts, te_parts = [], []
        for _, grp in df.groupby("file", sort=False):
            grp = grp.sort_values("window_idx")
            cut = max(1, int(len(grp) * 0.75))
            tr_parts.append(grp.iloc[:cut])
            te_parts.append(grp.iloc[cut:])
        train_df = pd.concat(tr_parts, ignore_index=True)
        test_df = pd.concat(te_parts, ignore_index=True)
        split_desc = "Chronological within-file split (75% train / 25% test)"

    labels = sorted(df["fault_class"].unique())
    model_type = {
        "rf": "Random Forest Classifier",
        "svm": "Support Vector Machine Classifier",
        "mlp": "Multilayer Perceptron Classifier",
    }.get(MODEL, "Multilayer Perceptron Classifier")
    if MODEL == "rf":
        pipe = Pipeline([("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))])
    elif MODEL == "svm":
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=10.0, random_state=42))])
    else:
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42))])

    pipe.fit(train_df[feat_names].to_numpy(), train_df["fault_class"].to_numpy())
    y_test = test_df["fault_class"].to_numpy()
    y_pred = pipe.predict(test_df[feat_names].to_numpy())

    f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, labels=labels, digits=4)
    print(f"\nSplit: {split_desc}")
    print(
        f"Model type: {model_type} ({MODEL}) | Train: {len(train_df)} | "
        f"Test: {len(test_df)} | Macro-F1: {f1:.4f}\n"
    )
    print(report)

    (OUTPUT_DIR / "classification_report.txt").write_text(
        (
            "Target labels are CSV filename stems; meanings are not inferred from the codes.\n"
            "CSV spectral frequency features use cycles/sample because the files contain no sample-rate metadata.\n"
            "Window split uses windows from the same recordings in both train and test.\n\n"
            if MODALITY == "csv"
            else ""
        )
        + f"{split_desc}\nModel type: {model_type} ({MODEL})\nMacro-F1: {f1:.4f}\n\n{report}\n",
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=labels, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion Matrix — {model_type} ({split_desc})")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print(f"Saved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()