#!/usr/bin/env python3
"""
Improved Stego SVM Flask App
- Adds diagnostic endpoints (/diagnose, /test_train_probs)
- Adds feature-length mismatch checks in /predict
- Better SVM grid + optional probability calibration (CalibratedClassifierCV)
- More robust image loading fallback
- Optionally force feature re-extraction on training start via ?force=1
- Loads existing artifacts at start if available

Change DATASET_ROOT to your dataset path before running.
"""

import os
import math
import time
import random
import threading
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from flask import Flask, request, jsonify, render_template_string, send_from_directory, redirect, url_for

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from skimage.feature import local_binary_pattern

# ---------------------------
# Config
# ---------------------------
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# <-- Set this to your dataset root (same format expected by discover_dataset)
DATASET_ROOT = "E:/888/archive"
OUTDIR = "stego_svm_flask_results"
MODEL_DIR = os.path.join(OUTDIR, "models")
PLOTS_DIR = os.path.join(OUTDIR, "plots")
TMP_DIR = os.path.join(OUTDIR, "tmp")
for d in [OUTDIR, MODEL_DIR, PLOTS_DIR, TMP_DIR]:
    os.makedirs(d, exist_ok=True)

IMG_SIZE = (128,128)
GRAYSCALE = True
HIST_BINS = 16
PIXEL_DOWNSAMPLE_DIM = 36
LBP_PTS = 8
LBP_RADIUS = 1
WAVELET = 'db1'
WAVELET_LEVEL = 1
COOC_DISTANCE = 1
COOC_BINS = 8

MAX_PCA_COMPONENTS = 16
EXPLAINED_VARIANCE_TARGET = 0.88

SVM_BASE_GRID = {'C': [0.1, 0.5, 1.0, 5.0], 'gamma': ['scale','auto'], 'kernel': ['rbf']}
SVM_REGULARIZED_GRID = {'C': [0.01, 0.05, 0.1, 0.5], 'gamma': ['scale','auto'], 'kernel': ['rbf']}
SVM_CV = 3
SVM_N_JOBS = max(1, (os.cpu_count() or 1)-1)

# Minimal augmentation toggle (off by default for speed)
ENABLE_AUGMENTATION = False
AUGMENTATION_FACTOR = 1
AUGMENTATION_NOISE_STD = 0.003

# Probability calibration toggle
ENABLE_PROB_CALIBRATION = True
CALIBRATION_CV = 3

# Use RF fallback test classifier
ENABLE_RF_TEST = True

# Global state for background training
_training_thread: Optional[threading.Thread] = None
_training_status: Dict[str, Any] = {'state': 'idle', 'progress': 0, 'message': ''}

# Model artifact holders
_artifacts: Dict[str, Any] = {}

# ---------------------------
# Utilities
# ---------------------------

def log(msg: str) -> None:
    t = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{t}] {msg}", flush=True)


def is_image_file(fname: str) -> bool:
    ext = fname.lower().split('.')[-1]
    return ext in ['png','jpg','jpeg','tif','tiff','bmp']

# ---------------------------
# Dataset discovery
# ---------------------------

def discover_dataset(root_dir: str) -> Dict[str, Any]:
    root = Path(root_dir)
    splits = {'train': [], 'val': [], 'test': []}
    for split in ['train', 'val', 'test']:
        nested_clean = root / split / split / 'clean'
        nested_stego = root / split / split / 'stego'
        if nested_clean.exists() and nested_stego.exists():
            for f in nested_clean.iterdir():
                if f.is_file() and is_image_file(f.name): splits[split].append((str(f),0))
            for f in nested_stego.iterdir():
                if f.is_file() and is_image_file(f.name): splits[split].append((str(f),1))
            continue
        alt_clean = root / split / 'clean'
        alt_stego = root / split / 'stego'
        if alt_clean.exists() and alt_stego.exists():
            for f in alt_clean.iterdir():
                if f.is_file() and is_image_file(f.name): splits[split].append((str(f),0))
            for f in alt_stego.iterdir():
                if f.is_file() and is_image_file(f.name): splits[split].append((str(f),1))
    top_cover = root / 'cover'
    top_stego = root / 'stego'
    if top_cover.exists() and top_stego.exists():
        for f in top_cover.iterdir():
            if f.is_file() and is_image_file(f.name): splits['train'].append((str(f),0))
        for f in top_stego.iterdir():
            if f.is_file() and is_image_file(f.name): splits['train'].append((str(f),1))
    return splits

# ---------------------------
# Image IO and preprocessing
# ---------------------------

def read_image(path: str):
    # robust image read: try imdecode from bytes, fallback to cv2.imread
    try:
        b = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(b, cv2.IMREAD_UNCHANGED)
        if img is None:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Cannot read image (both methods failed): {path}")
        return img
    except Exception as e:
        # final fallback: PIL
        try:
            pil = Image.open(path).convert('RGB')
            return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        except Exception:
            raise e


def to_grayscale(img):
    if img is None: return None
    if img.ndim==3:
        try:
            ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
            return ycc[:,:,0]
        except Exception:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def resize_and_normalize(img, size=IMG_SIZE):
    h,w = img.shape[:2]
    tw,th = size
    scale = min(tw/float(w), th/float(h))
    nw, nh = max(1,int(w*scale)), max(1,int(h*scale))
    resized = cv2.resize(img, (nw,nh), interpolation=cv2.INTER_AREA)
    top = (th-nh)//2; bottom = th-nh-top
    left = (tw-nw)//2; right = tw-nw-left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, borderType=cv2.BORDER_REFLECT)
    return (padded.astype(np.float32)/255.0)

# ---------------------------
# Feature extraction (compact set)
# ---------------------------

def get_hp_kernels():
    return [
        np.array([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=np.float32),
        np.array([[-1,2,-1],[-1,2,-1],[-1,2,-1]], dtype=np.float32)
    ]

HP_KERNELS = get_hp_kernels()


def apply_kernels(img):
    return [cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT) for k in HP_KERNELS]


def residual_histogram_features(img, bins=HIST_BINS, range_vals=(-0.5,0.5)):
    residuals = apply_kernels(img)
    feats = []
    for r in residuals:
        hist,_ = np.histogram(r.flatten(), bins=bins, range=range_vals)
        hist = hist.astype(np.float32)
        s = hist.sum()
        if s>0: hist /= s
        feats.append(hist)
    feat = np.concatenate(feats)
    n = np.linalg.norm(feat)
    if n>0: feat/=n
    return feat


def downsample_pixel_vector(img, target_dim=PIXEL_DOWNSAMPLE_DIM):
    side = int(math.sqrt(target_dim)); side = max(4, side)
    small = cv2.resize(img, (side,side), interpolation=cv2.INTER_AREA)
    vec = small.flatten().astype(np.float32)
    n = np.linalg.norm(vec)
    if n>0: vec/=n
    return vec


def lbp_features(img, P=LBP_PTS, R=LBP_RADIUS, n_bins=8):
    lbp = local_binary_pattern((img*255).astype(np.uint8), P, R, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype(np.float32)
    s = hist.sum()
    if s>0: hist/=s
    return hist


def wavelet_energy_features(img, wavelet=WAVELET, level=WAVELET_LEVEL):
    try:
        import pywt
        coeffs = pywt.wavedec2(img, wavelet=wavelet, level=level)
    except Exception:
        import pywt
        coeffs = pywt.wavedec2(img, wavelet=wavelet, level=1)
    feats = []
    for c in coeffs:
        if isinstance(c, tuple):
            for arr in c:
                feats.append(np.log1p(np.abs(arr)).mean())
        else:
            feats.append(np.log1p(np.abs(c)).mean())
    feat = np.array(feats, dtype=np.float32)
    n = np.linalg.norm(feat)
    if n>0: feat/=n
    return feat


def cooccurrence_proxy(img, distance=COOC_DISTANCE, bins=COOC_BINS):
    q = np.round(img*(bins-1)).astype(np.int32)
    h,w = q.shape
    feats = []
    offsets = [(0,distance),(distance,0),(distance,distance),(distance,-distance)]
    for dx,dy in offsets:
        if dx>=0:
            src_x = np.arange(0, h-dx)
            dst_x = np.arange(dx, h)
        else:
            src_x = np.arange(-dx, h)
            dst_x = np.arange(0, h+dx)
        if dy>=0:
            src_y = np.arange(0, w-dy)
            dst_y = np.arange(dy, w)
        else:
            src_y = np.arange(-dy, w)
            dst_y = np.arange(0, w+dy)
        if len(src_x)==0 or len(src_y)==0 or len(dst_x)==0 or len(dst_y)==0:
            feats.append(np.zeros(bins*bins, dtype=np.float32))
            continue
        A = q[np.ix_(src_x, src_y)].ravel()
        B = q[np.ix_(dst_x, dst_y)].ravel()
        jh, _, _ = np.histogram2d(A, B, bins=bins, range=[[0,bins],[0,bins]])
        jh = jh.flatten().astype(np.float32)
        s = jh.sum()
        if s>0: jh/=s
        feats.append(jh)
    feat = np.concatenate(feats)
    n = np.linalg.norm(feat)
    if n>0: feat/=n
    return feat


def extract_features_from_image(path: str) -> np.ndarray:
    img = read_image(path)
    gray = to_grayscale(img) if GRAYSCALE else img
    proc = resize_and_normalize(gray)
    feats = []
    feats.append(residual_histogram_features(proc))
    feats.append(downsample_pixel_vector(proc))
    feats.append(lbp_features(proc))
    feats.append(wavelet_energy_features(proc))
    feats.append(cooccurrence_proxy(proc))
    feat = np.concatenate(feats).astype(np.float32)
    n = np.linalg.norm(feat)
    if n>0: feat/=n
    return feat

# ---------------------------
# Feature caching
# ---------------------------

def build_or_load_features(splits: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    results = {}
    for sp in ['train','val','test']:
        items = splits.get(sp, [])
        cache_file = os.path.join(OUTDIR, f'features_{sp}.npz')
        if os.path.exists(cache_file) and (not force):
            log("Loading cached features: "+cache_file)
            d = np.load(cache_file, allow_pickle=True)
            results[sp] = {'X': d['X'], 'y': d['y'], 'paths': d.get('paths', None)}
            continue
        if len(items)==0:
            results[sp] = {'X': np.zeros((0,0)), 'y': np.array([]), 'paths': []}
            continue
        feats = []
        labels = []
        paths = []
        log(f"Extracting features for {sp}, count={len(items)}")
        for p,l in tqdm(items):
            try:
                f = extract_features_from_image(p)
                feats.append(f); labels.append(l); paths.append(p)
            except Exception as e:
                log(f"Error reading {p}: {e}")
        if len(feats)>0:
            X = np.vstack(feats).astype(np.float32)
            y = np.array(labels, dtype=np.int32)
            np.savez_compressed(cache_file, X=X, y=y, paths=np.array(paths))
            log("Saved cache "+cache_file)
            results[sp] = {'X': X, 'y': y, 'paths': paths}
        else:
            results[sp] = {'X': np.zeros((0,0)), 'y': np.array([]), 'paths': []}
    return results

# ---------------------------
# PCA helper
# ---------------------------

def fit_scaler_and_pca(X_train: np.ndarray, explained_target: float = EXPLAINED_VARIANCE_TARGET, max_comp: int = MAX_PCA_COMPONENTS):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train)
    max_comp = min(max_comp, Xs.shape[1])
    pca_full = PCA(n_components=max_comp, random_state=RANDOM_SEED)
    pca_full.fit(Xs)
    explained = np.cumsum(pca_full.explained_variance_ratio_)
    k_needed = int(np.searchsorted(explained, explained_target) + 1)
    k = min(max_comp, max(2, k_needed))
    log(f"PCA: chosen components k={k}")
    pca = PCA(n_components=k, random_state=RANDOM_SEED)
    pca.fit(Xs)
    Xp = pca.transform(Xs)
    return scaler, pca, Xp

# ---------------------------
# Plot helpers
# ---------------------------

def save_roc_curve(y_true, probs, outpath):
    try:
        fpr, tpr, _ = roc_curve(y_true, probs)
        plt.figure(figsize=(4,4))
        plt.plot(fpr, tpr, label=f'AUC={roc_auc_score(y_true, probs):.3f}')
        plt.plot([0,1],[0,1],'--')
        plt.xlabel('FPR')
        plt.ylabel('TPR')
        plt.title('ROC')
        plt.legend()
        plt.tight_layout()
        plt.savefig(outpath, dpi=120)
        plt.close()
    except Exception as e:
        log('save_roc_curve error: '+str(e))


def save_confusion_matrix(y_true, preds, outpath):
    try:
        cm = confusion_matrix(y_true, preds)
        disp = ConfusionMatrixDisplay(cm)
        disp.plot(cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.tight_layout()
        plt.savefig(outpath, dpi=120)
        plt.close()
    except Exception as e:
        log('save_confusion_matrix error: '+str(e))


def save_pca_variance_plot(pca, outpath):
    try:
        evr = pca.explained_variance_ratio_
        plt.figure(figsize=(5,3))
        plt.plot(np.cumsum(evr))
        plt.xlabel('Components')
        plt.ylabel('Cumulative explained variance')
        plt.title('PCA explained variance')
        plt.tight_layout()
        plt.savefig(outpath, dpi=120)
        plt.close()
    except Exception as e:
        log('save_pca_variance_plot error: '+str(e))


def save_param_performance(param_results, outpath):
    try:
        means = param_results['mean_test_score']
        params = [str(p) for p in param_results['params']]
        plt.figure(figsize=(6,3))
        plt.plot(means, marker='o')
        plt.xticks(range(len(params)), [f"{i}" for i in range(len(params))])
        plt.xlabel('param index')
        plt.ylabel('mean test score')
        plt.title('Grid param performance (index)')
        plt.tight_layout()
        plt.savefig(outpath, dpi=120)
        plt.close()
    except Exception as e:
        log('save_param_performance error: '+str(e))

# ---------------------------
# Anti-overfitting wrapper for SVM
# ---------------------------

def svm_with_anti_overfit(X_train_p, y_train, X_val_p, y_val):
    """Train SVM, detect overfitting and apply stronger regularization if needed."""
    global _artifacts
    log('Starting SVM GridSearch (base grid)')
    grid = GridSearchCV(SVC(probability=True, class_weight='balanced', random_state=RANDOM_SEED),
                        SVM_BASE_GRID, cv=StratifiedKFold(n_splits=SVM_CV, shuffle=True, random_state=RANDOM_SEED),
                        scoring='roc_auc', verbose=1, n_jobs=SVM_N_JOBS)
    grid.fit(X_train_p, y_train)
    best_params = grid.best_params_
    log(f'Base Grid best params: {best_params}')

    # instantiate fresh SVC with chosen params (to allow clean calibration)
    base_svc = SVC(**best_params, probability=True, class_weight='balanced', random_state=RANDOM_SEED)
    base_svc.fit(X_train_p, y_train)

    # Evaluate helper
    def metrics_for(model, X, y):
        probs = model.predict_proba(X)[:,1]
        preds = (probs>=0.5).astype(int)
        return {
            'accuracy': float(accuracy_score(y, preds)),
            'precision': float(precision_score(y, preds, zero_division=0)),
            'recall': float(recall_score(y, preds, zero_division=0)),
            'f1': float(f1_score(y, preds, zero_division=0)),
            'auc': float(roc_auc_score(y, probs)) if len(np.unique(y))>1 else float('nan')
        }

    best = base_svc
    train_metrics = metrics_for(best, X_train_p, y_train)
    val_metrics = metrics_for(best, X_val_p, y_val) if X_val_p.size>0 else None
    log(f"Train metrics: {train_metrics}")
    log(f"Val metrics: {val_metrics}")

    # Overfitting detection: if train_auc - val_auc > 0.05 or val_acc < 0.90
    overfit = False
    if val_metrics is not None:
        if (train_metrics['auc'] - val_metrics['auc']) > 0.05 or val_metrics['accuracy'] < 0.90:
            overfit = True
    if overfit:
        log('Overfitting detected — running stricter (more regularized) grid')
        grid2 = GridSearchCV(SVC(probability=True, class_weight='balanced', random_state=RANDOM_SEED),
                            SVM_REGULARIZED_GRID, cv=StratifiedKFold(n_splits=SVM_CV, shuffle=True, random_state=RANDOM_SEED),
                            scoring='roc_auc', verbose=1, n_jobs=SVM_N_JOBS)
        grid2.fit(X_train_p, y_train)
        log(f'Regularized Grid best params: {grid2.best_params_}')
        base_svc2 = SVC(**grid2.best_params_, probability=True, class_weight='balanced', random_state=RANDOM_SEED)
        base_svc2.fit(X_train_p, y_train)
        train_metrics2 = metrics_for(base_svc2, X_train_p, y_train)
        val_metrics2 = metrics_for(base_svc2, X_val_p, y_val) if X_val_p.size>0 else None
        log(f"After regularization — Train: {train_metrics2} Val: {val_metrics2}")
        choose_second = False
        if val_metrics and val_metrics2:
            if val_metrics2['auc'] >= val_metrics['auc']:
                choose_second = True
        else:
            choose_second = True
        if choose_second:
            best = base_svc2
            grid = grid2
            train_metrics = train_metrics2
            val_metrics = val_metrics2

    # Optionally calibrate probabilities
    if ENABLE_PROB_CALIBRATION:
        try:
            log('Calibrating probabilities with CalibratedClassifierCV')
            calib = CalibratedClassifierCV(best, cv=CALIBRATION_CV)
            calib.fit(X_train_p, y_train)
            final_model = calib
            log('Calibration complete')
        except Exception as e:
            log('Calibration failed: '+str(e))
            final_model = best
    else:
        final_model = best

    # store artifacts
    _artifacts['svm_grid'] = grid
    _artifacts['svm_model'] = final_model

    # Save model
    joblib.dump(grid, os.path.join(MODEL_DIR, 'svm_grid.joblib'))
    joblib.dump(final_model, os.path.join(MODEL_DIR, 'svm_model.joblib'))

    return grid, final_model, train_metrics, val_metrics

# ---------------------------
# Training routine (runs in thread)
# ---------------------------

def _training_worker(force_reextract=False):
    global _training_status, _artifacts
    try:
        _training_status.update({'state': 'running', 'progress': 0, 'message': 'discovering dataset'})
        splits = discover_dataset(DATASET_ROOT)
        counts = {sp: len(splits.get(sp, [])) for sp in ['train','val','test']}
        log(f"Dataset counts: {counts}")
        _training_status.update({'message': f"train={counts['train']} val={counts['val']} test={counts['test']}"})

        _training_status.update({'message': 'building/loading features', 'progress': 5})
        data = build_or_load_features(splits, force=force_reextract)
        X_train = data['train']['X']; y_train = data['train']['y']
        X_val = data['val']['X']; y_val = data['val']['y']
        X_test = data['test']['X']; y_test = data['test']['y']

        if X_val.size==0 and X_train.size>0:
            X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=RANDOM_SEED, stratify=y_train)
            log('Created validation split from train')

        _training_status.update({'message': 'scaling + PCA', 'progress': 20})
        scaler, pca, Xtr_p = fit_scaler_and_pca(X_train)
        Xval_p = pca.transform(scaler.transform(X_val)) if X_val.size>0 else np.zeros((0,0))
        Xtest_p = pca.transform(scaler.transform(X_test)) if X_test.size>0 else np.zeros((0,0))
        joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.joblib'))
        joblib.dump(pca, os.path.join(MODEL_DIR, 'pca.joblib'))
        save_pca_variance_plot(pca, os.path.join(PLOTS_DIR, 'pca_variance.png'))

        _training_status.update({'message': 'training SVM', 'progress': 40})
        grid, best, train_metrics, val_metrics = svm_with_anti_overfit(Xtr_p, y_train, Xval_p, y_val)

        # Evaluate on val and test
        _training_status.update({'message': 'evaluating and plotting', 'progress': 80})
        probs_val = best.predict_proba(Xval_p)[:,1] if Xval_p.size>0 else np.array([])
        preds_val = (probs_val>=0.5).astype(int) if probs_val.size>0 else np.array([])
        probs_test = best.predict_proba(Xtest_p)[:,1] if Xtest_p.size>0 else np.array([])
        preds_test = (probs_test>=0.5).astype(int) if probs_test.size>0 else np.array([])

        if Xval_p.size>0:
            save_roc_curve(y_val, probs_val, os.path.join(PLOTS_DIR, 'roc_val.png'))
            save_confusion_matrix(y_val, preds_val, os.path.join(PLOTS_DIR, 'cm_val.png'))
        if Xtest_p.size>0:
            save_roc_curve(y_test, probs_test, os.path.join(PLOTS_DIR, 'roc_test.png'))
            save_confusion_matrix(y_test, preds_test, os.path.join(PLOTS_DIR, 'cm_test.png'))

        save_param_performance(grid.cv_results_, os.path.join(PLOTS_DIR, 'grid_perf.png'))

        # store artifacts and status
        _artifacts.update({'scaler': scaler, 'pca': pca, 'svm_grid': grid, 'svm_model': best,
                        'Xtr_p': Xtr_p, 'Xval_p': Xval_p, 'Xtest_p': Xtest_p,
                        'y_train': y_train, 'y_val': y_val, 'y_test': y_test})

        _training_status.update({'state': 'done', 'progress': 100, 'message': 'training complete'})
        log('Training finished successfully')
    except Exception as e:
        log('Training failed: '+str(e))
        _training_status.update({'state': 'error', 'message': str(e)})

# ---------------------------
# Artifact loader
# ---------------------------

def load_artifacts_at_startup():
    global _artifacts
    try:
        scaler_p = os.path.join(MODEL_DIR, 'scaler.joblib')
        pca_p = os.path.join(MODEL_DIR, 'pca.joblib')
        model_p = os.path.join(MODEL_DIR, 'svm_model.joblib')
        if os.path.exists(scaler_p) and os.path.exists(pca_p) and os.path.exists(model_p):
            _artifacts['scaler'] = joblib.load(scaler_p)
            _artifacts['pca'] = joblib.load(pca_p)
            _artifacts['svm_model'] = joblib.load(model_p)
            log('Loaded existing artifacts into memory')
    except Exception as e:
        log('Failed to load artifacts at startup: '+str(e))

# ---------------------------
# Flask app
# ---------------------------

app = Flask(__name__)

INDEX_HTML = """
<!doctype html>
<title>Stego SVM Web</title>
<h2>Stego SVM Web App</h2>
<form action="/start_train" method="post">
<button type="submit">Start Training (background)</button>
</form>
<p><a href="/status">/status (json)</a> | <a href="/plots">/plots</a> | <a href="/predict_form">/predict (upload)</a> | <a href="/diagnose">/diagnose</a></p>
<hr>
<h3>Notes</h3>
<ul>
<li>Training runs in background; check /status for progress and messages.</li>
<li>Plots and artifacts are saved under <code>./{}</code>.</li>
</ul>
""".format(OUTDIR)


@app.route('/')
def index():
    return render_template_string(INDEX_HTML)

@app.route('/start_train', methods=['POST'])
def start_train():
    global _training_thread, _training_status
    if _training_thread is not None and _training_thread.is_alive():
        return redirect(url_for('index'))
    force = request.args.get('force', '0') == '1'
    _training_status = {'state': 'queued', 'progress': 0, 'message': 'queued'}
    _training_thread = threading.Thread(target=_training_worker, kwargs={'force_reextract': force}, daemon=True)
    _training_thread.start()
    return redirect(url_for('index'))

@app.route('/status')
def status():
    return jsonify(_training_status)

@app.route('/plots')
def plots_index():
    imgs = [f for f in os.listdir(PLOTS_DIR) if f.lower().endswith(('.png','.jpg'))]
    html = '<h2>Plots</h2>'
    for im in imgs:
        html += f'<div><h4>{im}</h4><img src="/plots_image/{im}" style="max-width:600px"></div>'
    html += '<p><a href="/">Back</a></p>'
    return html

@app.route('/plots_image/<path:filename>')
def plots_image(filename):
    return send_from_directory(PLOTS_DIR, filename)

# Predict form
PREDICT_HTML = """
<!doctype html>
<title>Upload image for validation</title>
<h2>Upload image</h2>
<form action="/predict" method="post" enctype="multipart/form-data">
<input type="file" name="file">
<input type="submit" value="Upload & Predict">
</form>
<p><a href="/">Back</a></p>
"""

@app.route('/predict_form')
def predict_form():
    return render_template_string(PREDICT_HTML)

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files.get('file')
    if not file:
        return jsonify({'error': 'no file uploaded'})
    fname = file.filename
    tmp_path = os.path.join(TMP_DIR, fname)
    file.save(tmp_path)
    try:
        feat = extract_features_from_image(tmp_path)

        # ensure artifacts loaded
        if 'scaler' in _artifacts and 'pca' in _artifacts and 'svm_model' in _artifacts:
            scaler = _artifacts['scaler']
            pca = _artifacts['pca']
            model = _artifacts['svm_model']
        else:
            scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.joblib'))
            pca = joblib.load(os.path.join(MODEL_DIR, 'pca.joblib'))
            model = joblib.load(os.path.join(MODEL_DIR, 'svm_model.joblib'))
            _artifacts.update({'scaler': scaler, 'pca': pca, 'svm_model': model})

        # quick sanity checks
        if feat.shape[0] != scaler.mean_.shape[0]:
            return jsonify({'error': f'feature-length-mismatch: feat {feat.shape[0]} vs scaler {scaler.mean_.shape[0]}', 'hint': 'delete features_*.npz and retrain with force=1'}), 400

        Xs = scaler.transform([feat])
        Xp = pca.transform(Xs)

        # debug prints (returned in response to help diagnose)
        model_probs = model.predict_proba(Xp)[0].tolist()
        prob = float(model_probs[1]) if len(model_probs)>1 else float(model_probs[0])
        label = int(prob >= 0.5)
        out = {'probability': prob, 'label': label, 'label_str': 'stego' if label==1 else 'clean',
               'debug': {
                   'raw_feat_len': int(feat.shape[0]),
                   'scaled_first10': [float(x) for x in Xs[0][:10].tolist()],
                   'pca_first10': [float(x) for x in Xp[0][:10].tolist()],
                   'model_classes': getattr(model, 'classes_', None)
               }}
        return jsonify(out)
    except Exception as e:
        return jsonify({'error': str(e)})

# Diagnostic endpoint
@app.route('/diagnose')
def diagnose():
    idx = int(request.args.get('sample', '0'))
    try:
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.joblib'))
        pca = joblib.load(os.path.join(MODEL_DIR, 'pca.joblib'))
        model = joblib.load(os.path.join(MODEL_DIR, 'svm_model.joblib'))
    except Exception as e:
        return jsonify({'error': f'loading artifacts failed: {e}'})

    cache_file = os.path.join(OUTDIR, 'features_train.npz')
    if not os.path.exists(cache_file):
        # try without _train suffix
        cache_file = os.path.join(OUTDIR, 'features_train.npz')
    if not os.path.exists(cache_file):
        return jsonify({'error': 'no cached features found; run training to create them'})

    d = np.load(cache_file, allow_pickle=True)
    X = d['X']; y = d['y']; paths = d.get('paths', None)
    info = {
        'X_shape': X.shape,
        'y_shape': y.shape,
        'y_counts': {int(k): int(v) for k,v in zip(*np.unique(y, return_counts=True))} if y.size else {},
        'scaler_mean_shape': getattr(scaler, 'mean_', None).shape if hasattr(scaler, 'mean_') else None,
        'pca_n_components': getattr(pca, 'n_components_', None),
        'model_classes': getattr(model, 'classes_', None)
    }

    out = {'info': info}

    if paths is not None and len(paths)>0:
        idx = min(idx, len(paths)-1)
        p = paths[idx].tolist() if isinstance(paths[idx], (np.ndarray, np.generic)) else paths[idx]
        feat = extract_features_from_image(p)
        s = scaler.transform([feat])
        xp = pca.transform(s)
        prob = float(model.predict_proba(xp)[:,1][0])
        df = float(model.decision_function(xp)[0]) if hasattr(model, 'decision_function') else None
        out['sample'] = {'path': p, 'feat_shape': int(feat.shape[0]), 'scaler_out_shape': s.shape[0], 'pca_out_shape': xp.shape[0],
                         'probability': prob, 'decision_function': df,
                         'feat_first10': [float(x) for x in feat[:10].tolist()]}
    return jsonify(out)

# Return stats of predictions on train set
@app.route('/test_train_probs')
def test_train_probs():
    try:
        model = joblib.load(os.path.join(MODEL_DIR, 'svm_model.joblib'))
        d = np.load(os.path.join(OUTDIR, 'features_train.npz'), allow_pickle=True)
        X = d['X']; y = d['y']
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.joblib'))
        pca = joblib.load(os.path.join(MODEL_DIR, 'pca.joblib'))
        Xp = pca.transform(scaler.transform(X))
        probs = model.predict_proba(Xp)[:,1]
        return jsonify({'mean_prob': float(np.mean(probs)), 'std_prob': float(np.std(probs)), 'unique_rounded': np.unique(np.round(probs,3)).tolist()})
    except Exception as e:
        return jsonify({'error': str(e)})

# Static file route example for model download
@app.route('/download_model')
def download_model():
    fname = 'svm_model.joblib'
    if os.path.exists(os.path.join(MODEL_DIR, fname)):
        return send_from_directory(MODEL_DIR, fname, as_attachment=True)
    return 'No model found', 404

# ---------------------------
# If run as script
# ---------------------------
if __name__ == '__main__':
    log('Loading artifacts at startup (if present)')
    load_artifacts_at_startup()
    log('Starting Flask SVM app — visit http://127.0.0.1:5000')
    app.run(host='0.0.0.0', port=5000)
