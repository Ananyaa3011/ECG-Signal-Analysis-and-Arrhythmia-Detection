#!/usr/bin/env python3
"""
Live ECG beat classification: Arduino UNO + AD8232  ->  Python  ->  PyQtGraph display.

Pipeline (same as the training notebook, adapted to a live stream):
  serial reader thread  -> ring buffer of raw ADC counts
  display (GUI timer)   -> causal 0.5-40 Hz filter for a smooth scrolling trace
  worker thread (1 Hz)  -> rolling 30 s window: counts -> mV -> zero-phase band-pass
                           -> R-peaks -> the 53 notebook features -> ExtraTrees (N / A / V)

Usage:
  python ecg_live.py --port COM6                 # real hardware (close Arduino Serial Monitor first)
  python ecg_live.py --port COM6 --vref 3.3      # if you wired 3.3V to AREF
  python ecg_live.py --demo                      # synthetic ECG, tests the software without hardware
  python ecg_live.py --list-ports
  Add --log session.csv to save the raw samples for offline analysis.

NOT A MEDICAL DEVICE. Prototype for education/demonstration only.
"""
import argparse
import csv
import sys
import threading
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfilt, sosfilt_zi, sosfiltfilt
from scipy.stats import kurtosis, skew

# ----------------------------------------------------------------------------------
# Configuration (all can be changed here or via command-line flags)
# ----------------------------------------------------------------------------------
FS = 360                      # sampling rate used by the Arduino sketch and the notebook
BAUD = 115200
ADC_MAX = 1023.0              # Arduino UNO 10-bit ADC
GAIN_DEFAULT = 1100.0         # AD8232 module total gain (approx.). Calibrate if possible.
VREF_DEFAULT = 5.0            # 3.3 if AREF is wired to 3.3V
WIN_SEC = 30                  # rolling window used for the "per-record" statistics
MIN_SEC = 15                  # warm-up before the first classification
GUARD_SEC = 2.0               # beats this close to a window edge are not finalised yet
DISPLAY_SEC = 8               # seconds of waveform shown
PROMINENCE_FRAC = 0.30        # R-peak prominence as a fraction of the window's amplitude range
MODEL_PATH_DEFAULT = "ecg_arrhythmia_model.joblib"

CLASS_NAMES = {0: "N", 1: "A", 2: "V"}   # AAMI: Normal / SVEB (A) / VEB+F (V)
CLASS_COLORS = {"N": (0, 200, 0), "A": (255, 150, 0), "V": (255, 50, 50)}
CLASS_LONG = {"N": "Normal beat", "A": "Supraventricular ectopic", "V": "Ventricular ectopic"}


# ----------------------------------------------------------------------------------
# Feature extraction: port of `extract_record_features` from the notebook.
# `sig_f` = band-pass filtered signal (mV) of the rolling window, treated as one "record".
# ----------------------------------------------------------------------------------
def compute_features(sig_f, samples, fs, before, after, feature_cols):
    sig_f = np.asarray(sig_f, dtype=np.float64)
    samples = np.asarray(samples, dtype=np.int64)
    if len(samples) < 3:
        return None, None

    sig_norm = (sig_f - np.median(sig_f)) / (np.std(sig_f) + 1e-8)

    rr_all = np.diff(samples) / fs
    med_rr = float(np.median(rr_all))
    rec_p75_rr = float(np.percentile(rr_all, 75))

    pre_rr = np.empty(len(samples))
    post_rr = np.empty(len(samples))
    pre_rr[1:] = rr_all
    pre_rr[0] = med_rr
    post_rr[:-1] = rr_all
    post_rr[-1] = med_rr

    s_pre = pd.Series(pre_rr)
    local_rr_11 = s_pre.rolling(11, center=True, min_periods=1).mean().to_numpy()
    local_rr_50 = s_pre.rolling(51, center=True, min_periods=1).median().to_numpy()
    local_rr_p75 = s_pre.rolling(51, center=True, min_periods=1).quantile(0.75).to_numpy()
    local_rr_std = s_pre.rolling(11, center=True, min_periods=1).std().fillna(0.0).to_numpy()

    valid = (samples - before >= 0) & (samples + after <= len(sig_f))
    if valid.sum() < 3:
        return None, None
    samples_v = samples[valid]
    pre_v, post_v = pre_rr[valid], post_rr[valid]
    loc11_v, loc50_v = local_rr_11[valid], local_rr_50[valid]
    locp75_v, locstd_v = local_rr_p75[valid], local_rr_std[valid]

    idx_mat = samples_v[:, None] + np.arange(-before, after)[None, :]
    segs = sig_f[idx_mat]
    segs_n = sig_norm[idx_mat]

    med_beat = np.median(segs_n, axis=0)
    med_c = med_beat - med_beat.mean()
    med_l2 = np.linalg.norm(med_c) + 1e-8
    segs_c = segs_n - segs_n.mean(axis=1, keepdims=True)
    segs_l2 = np.linalg.norm(segs_c, axis=1) + 1e-8
    corr_med = (segs_c @ med_c) / (segs_l2 * med_l2)
    dist_med = np.linalg.norm(segs_n - med_beat[None, :], axis=1)

    qrs_slice = slice(before - 20, before + 25)
    med_qrs = med_beat[qrs_slice]
    med_qrs_c = med_qrs - med_qrs.mean()
    segs_qrs = segs_n[:, qrs_slice]
    segs_qrs_c = segs_qrs - segs_qrs.mean(axis=1, keepdims=True)
    qrs_corr = (segs_qrs_c @ med_qrs_c) / (
        (np.linalg.norm(segs_qrs_c, axis=1) + 1e-8) * (np.linalg.norm(med_qrs_c) + 1e-8))
    qrs_dist = np.linalg.norm(segs_qrs - med_qrs[None, :], axis=1)

    d1 = np.diff(segs_n, axis=1)
    d2 = np.diff(d1, axis=1)

    feat = {
        "Mean": segs.mean(axis=1),
        "Std": segs.std(axis=1),
        "Variance": segs.var(axis=1),
        "Maximum": segs.max(axis=1),
        "Minimum": segs.min(axis=1),
        "Peak_to_Peak": np.ptp(segs, axis=1),
        "RMS": np.sqrt((segs ** 2).mean(axis=1)),
        "Energy": (segs ** 2).sum(axis=1),
        "Skewness": skew(segs, axis=1),
        "Kurtosis": kurtosis(segs, axis=1),
        "Waveform_Length": np.abs(np.diff(segs, axis=1)).sum(axis=1),
        "Norm_R_Amp": segs_n[:, before],
        "Norm_Max": segs_n.max(axis=1),
        "Norm_Min": segs_n.min(axis=1),
        "Norm_P2P": np.ptp(segs_n, axis=1),
        "Norm_Q_Min": segs_n[:, before - 25:before].min(axis=1),
        "Norm_S_Min": segs_n[:, before:before + 25].min(axis=1),
        "Norm_QRS_Energy": (segs_qrs ** 2).sum(axis=1),
        "Norm_P_Mean": segs_n[:, :before - 20].mean(axis=1),
        "Norm_P_Std": segs_n[:, :before - 20].std(axis=1),
        "Norm_ST_Mean": segs_n[:, before + 25:].mean(axis=1),
        "Norm_ST_Std": segs_n[:, before + 25:].std(axis=1),
        "Corr_To_Median": corr_med,
        "Dist_To_Median": dist_med,
        "QRS_Corr_To_Median": qrs_corr,
        "QRS_Dist_To_Median": qrs_dist,
        "Max_Slope": np.abs(d1).max(axis=1),
        "Slope_Energy": (d1 ** 2).sum(axis=1),
        "Curvature_Energy": (d2 ** 2).sum(axis=1),
        "Pre_RR": pre_v,
        "Post_RR": post_v,
        "Local_RR_11": loc11_v,
        "Local_RR_50": loc50_v,
        "Local_RR_Std": locstd_v,
        "RR_Ratio_Pre": pre_v / (loc11_v + 1e-8),
        "RR_Ratio_Post": post_v / (loc11_v + 1e-8),
        "RR_Ratio_Pre50": pre_v / (loc50_v + 1e-8),
        "RR_Ratio_Post50": post_v / (loc50_v + 1e-8),
        "RR_Ratio_P75": pre_v / (locp75_v + 1e-8),
        "RR_Ratio_RecP75": pre_v / (rec_p75_rr + 1e-8),
        "RR_Post_Over_Pre": post_v / (pre_v + 1e-8),
        "RR_Diff": post_v - pre_v,
    }
    bins = segs_n.reshape(len(segs_n), 11, 20).mean(axis=2)
    for b in range(11):
        feat[f"Morph_Bin_{b}"] = bins[:, b]

    X = pd.DataFrame(feat)[feature_cols]
    return X, samples_v


# ----------------------------------------------------------------------------------
# Shared sample store (ring buffer of raw ADC counts)
# ----------------------------------------------------------------------------------
class SampleStore:
    def __init__(self, seconds=120):
        self.cap = seconds * FS
        self.raw = np.zeros(self.cap, dtype=np.int32)
        self.lo = np.zeros(self.cap, dtype=np.uint8)
        self.n = 0                      # total samples received (absolute index of next sample)
        self.dropped = 0
        self.lock = threading.Lock()

    def append(self, raw, lo):
        with self.lock:
            i = self.n % self.cap
            self.raw[i] = raw
            self.lo[i] = lo
            self.n += 1

    def get(self, start, stop):
        with self.lock:
            start = max(start, self.n - self.cap, 0)
            stop = min(stop, self.n)
            idx = np.arange(start, stop) % self.cap
            return start, self.raw[idx].astype(np.float64), self.lo[idx].copy()


# ----------------------------------------------------------------------------------
# Data sources
# ----------------------------------------------------------------------------------
class SerialReader(threading.Thread):
    def __init__(self, port, store, log_path=None):
        super().__init__(daemon=True)
        self.port, self.store, self.log_path = port, store, log_path
        self.stop_flag = threading.Event()
        self.error = None
        self.connected = False

    def run(self):
        import serial
        log_f = log_w = None
        try:
            ser = serial.Serial(self.port, BAUD, timeout=1)
            self.connected = True
            if self.log_path:
                log_f = open(self.log_path, "w", newline="")
                log_w = csv.writer(log_f)
                log_w.writerow(["counter", "raw", "leads_off"])
            time.sleep(2.0)             # UNO resets when the port opens
            ser.reset_input_buffer()
            expected = None
            last_raw, last_lo = 0, 0
            while not self.stop_flag.is_set():
                line = ser.readline().decode("ascii", errors="ignore").strip()
                parts = line.split(",")
                if len(parts) != 3:
                    continue
                try:
                    cnt, raw, lo = int(parts[0]), int(parts[1]), int(parts[2])
                except ValueError:
                    continue
                if expected is not None:
                    gap = (cnt - expected) & 0xFFFF
                    if 0 < gap < 200:   # dropped samples: repeat last value to keep timing
                        for _ in range(gap):
                            self.store.append(last_raw, last_lo)
                        self.store.dropped += gap
                expected = (cnt + 1) & 0xFFFF
                last_raw, last_lo = raw, lo
                self.store.append(raw, lo)
                if log_w:
                    log_w.writerow([cnt, raw, lo])
        except Exception as e:      # noqa: BLE001
            self.error = str(e)
        finally:
            if log_f:
                log_f.close()


class DemoSource(threading.Thread):
    """Synthetic ECG at 360 Hz for testing the software without hardware.
    Occasionally inserts a premature, wide, inverted 'ventricular-like' beat."""
    def __init__(self, store, vref, gain):
        super().__init__(daemon=True)
        self.store, self.vref, self.gain = store, vref, gain
        self.stop_flag = threading.Event()
        self.error = None
        self.connected = True

    @staticmethod
    def _beat(kind, n=300):
        t = (np.arange(n) - n // 2) / FS
        g = lambda a, mu, s: a * np.exp(-((t - mu) ** 2) / (2 * s ** 2))
        if kind == "V":
            return g(-0.5, -0.02, 0.035) + g(1.6, 0.03, 0.045) - g(0.7, 0.20, 0.07)
        return g(0.12, -0.18, 0.025) - g(0.12, -0.03, 0.01) + g(1.1, 0.0, 0.012) \
            - g(0.2, 0.03, 0.01) + g(0.25, 0.25, 0.045)

    def run(self):
        rng = np.random.default_rng(0)
        total = 600 * FS
        sig = np.zeros(total + 600)
        pos, k = 200, 0
        while pos < total:
            k += 1
            kind = "V" if k % 9 == 0 else "N"
            rr = 0.80 + 0.03 * rng.standard_normal()
            if kind == "V":
                rr *= 0.65
            b = self._beat(kind)
            sig[pos - 150:pos + 150] += b
            pos += int(rr * FS)
            if kind == "V":
                pos += int(0.45 * FS)   # compensatory pause
        sig = sig[:total]
        t = np.arange(total) / FS
        sig += 0.03 * np.sin(2 * np.pi * 0.25 * t) + 0.02 * rng.standard_normal(total)
        volts = 1.5 + sig * self.gain / 1000.0
        counts = np.clip(np.round(volts / self.vref * ADC_MAX), 0, 1023).astype(int)
        t0 = time.time()
        i = 0
        while not self.stop_flag.is_set() and i < total:
            target = int((time.time() - t0) * FS)
            while i < target and i < total:
                self.store.append(int(counts[i]), 0)
                i += 1
            time.sleep(0.01)


# ----------------------------------------------------------------------------------
# Processor: rolling-window classification worker (1 Hz)
# ----------------------------------------------------------------------------------
class Processor(threading.Thread):
    def __init__(self, bundle, store, vref, gain, flip_mode):
        super().__init__(daemon=True)
        self.model = bundle["multiclass_model"]
        self.cols = bundle["feature_columns"]
        self.before, self.after = bundle["window_before"], bundle["window_after"]
        self.sos = butter(bundle["bandpass_order"],
                          [bundle["bandpass_lowcut"], bundle["bandpass_highcut"]],
                          btype="bandpass", fs=FS, output="sos")
        self.store, self.vref, self.gain = store, vref, gain
        self.flip_mode = flip_mode
        self.polarity = {"yes": -1, "no": 1}.get(flip_mode)      # None = decide automatically
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.beats = []            # (absolute_sample_index, label, probability)
        self.status = "Starting..."
        self.last_error = None

    def snapshot(self):
        with self.lock:
            return list(self.beats), self.status, self.polarity or 1

    def _set_status(self, s):
        with self.lock:
            self.status = s

    def run(self):
        while not self.stop_flag.is_set():
            t0 = time.time()
            try:
                self.process_once()
            except Exception as e:      # noqa: BLE001
                self.last_error = repr(e)
                self._set_status(f"Processing error: {e}")
            self.stop_flag.wait(max(0.05, 1.0 - (time.time() - t0)))

    def process_once(self):
        n = self.store.n
        if n < MIN_SEC * FS:
            self._set_status(f"Collecting signal... {n / FS:.0f}/{MIN_SEC} s")
            return
        k = min(n, WIN_SEC * FS)
        start, raw, lo = self.store.get(n - k, n)
        if lo[-2 * FS:].any():
            self._set_status("LEADS OFF - check electrodes and cable")
            return

        volts = raw * self.vref / ADC_MAX
        mv = (volts - np.median(volts)) / self.gain * 1000.0
        filt = sosfiltfilt(self.sos, mv)

        if self.polarity is None:
            hi, lo_v = np.percentile(filt, 99.5), np.percentile(filt, 0.5)
            self.polarity = -1 if abs(lo_v) > 1.3 * abs(hi) else 1
        filt = filt * self.polarity

        hi, lo_v = np.percentile(filt, 99.5), np.percentile(filt, 0.5)
        prom = max(PROMINENCE_FRAC * (hi - lo_v), 1e-6)
        peaks, _ = find_peaks(filt, distance=int(0.25 * FS), prominence=prom)
        if len(peaks) < 8:
            self._set_status("Signal weak or noisy - few R-peaks found")
            return

        X, samples_v = compute_features(filt, peaks, FS, self.before, self.after, self.cols)
        if X is None:
            self._set_status("Not enough valid beats yet")
            return

        guard = int(GUARD_SEC * FS)
        last_peak = peaks[-1]
        final = (samples_v >= guard) & (samples_v <= len(filt) - guard) & (samples_v != last_peak)

        with self.lock:
            known = np.array([b[0] for b in self.beats], dtype=np.int64)
        abs_idx = start + samples_v
        if len(known):
            new = np.array([np.min(np.abs(known - a)) > int(0.2 * FS) for a in abs_idx])
        else:
            new = np.ones(len(abs_idx), dtype=bool)
        sel = final & new
        if sel.any():
            proba = self.model.predict_proba(X[sel])
            cls_idx = proba.argmax(axis=1)
            classes = self.model.classes_
            with self.lock:
                for a, ci, p in zip(abs_idx[sel], cls_idx, proba):
                    self.beats.append((int(a), CLASS_NAMES[int(classes[ci])], float(p[ci])))
                self.beats.sort(key=lambda b: b[0])
                self.beats = self.beats[-3000:]
        self._set_status("Running")


# ----------------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------------
def run_gui(args, store, source, processor):
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtWidgets

    app = pg.mkQApp("ECG Live")
    pg.setConfigOptions(antialias=True, background="k", foreground="w")

    win = QtWidgets.QWidget()
    win.setWindowTitle("Live ECG beat classification  (prototype, not a medical device)")
    win.resize(1250, 640)
    hbox = QtWidgets.QHBoxLayout(win)

    plot = pg.PlotWidget()
    plot.setLabel("left", "ECG (mV, band-passed)")
    plot.setLabel("bottom", "Time (s)")
    plot.showGrid(x=True, y=True, alpha=0.25)
    plot.setXRange(-DISPLAY_SEC, 0, padding=0)
    curve = plot.plot(pen=pg.mkPen((90, 200, 255), width=1.6))
    scatters = {}
    for name, col in CLASS_COLORS.items():
        sp = pg.ScatterPlotItem(size=16, pen=pg.mkPen("w", width=1.2), brush=pg.mkBrush(*col))
        plot.addItem(sp)
        scatters[name] = sp
    hbox.addWidget(plot, 4)

    side = QtWidgets.QVBoxLayout()
    hbox.addLayout(side, 1)

    def label(text, size, bold=False, color="#ddd"):
        w = QtWidgets.QLabel(text)
        w.setWordWrap(True)
        w.setStyleSheet(f"color:{color}; font-size:{size}px; {'font-weight:bold;' if bold else ''}")
        side.addWidget(w)
        return w

    label("Last beat", 14, color="#999")
    lbl_last = label("-", 54, True)
    lbl_long = label("", 14, color="#aaa")
    lbl_hr = label("Heart rate: -- bpm", 20, True)
    lbl_counts = label("N: 0    A: 0    V: 0", 20, True)
    lbl_status = label("Starting...", 14, color="#ffd24d")
    lbl_info = label("", 12, color="#888")
    side.addStretch(1)
    label("Colors: green = N (normal), orange = A (supraventricular), red = V (ventricular).\n"
          "Labels appear ~2-3 s after each beat (the model needs the following beat and a signal window).\n"
          "Prototype for education only. Not for diagnosis.", 11, color="#777")

    # --- display filter state (causal, for a smooth scrolling trace only) ---
    disp_cap = (DISPLAY_SEC + 4) * FS
    disp = np.zeros(disp_cap)
    state = {"n": 0, "zi": None, "v0": None}
    sos = processor.sos

    def update():
        # 1) new samples -> causal filter -> display ring
        n_now = store.n
        if n_now - state["n"] > 5 * FS:
            state["n"] = n_now - 5 * FS
        if n_now > state["n"]:
            a, raw, _ = store.get(state["n"], n_now)
            volts = raw * processor.vref / ADC_MAX
            if state["v0"] is None:
                state["v0"] = volts[0]
                state["zi"] = sosfilt_zi(sos) * 0.0
            mv = (volts - state["v0"]) / processor.gain * 1000.0
            y, state["zi"] = sosfilt(sos, mv, zi=state["zi"])
            beats, status, pol = processor.snapshot()
            disp[np.arange(a, a + len(y)) % disp_cap] = y * pol
            state["n"] = a + len(y)

        n = state["n"]
        beats, status, pol = processor.snapshot()
        if n > 0:
            lo_i = max(0, n - DISPLAY_SEC * FS)
            idx = np.arange(lo_i, n)
            t = (idx - n) / FS
            curve.setData(t, disp[idx % disp_cap])
            # beat markers, snapped to the local maximum of the displayed trace
            spots = {k: ([], []) for k in scatters}
            for ai, lab, _p in beats:
                if ai < lo_i or ai > n - 1:
                    continue
                w0, w1 = max(lo_i, ai - 25), min(n, ai + 25)
                seg_i = np.arange(w0, w1)
                j = seg_i[np.argmax(disp[seg_i % disp_cap])]
                spots[lab][0].append((j - n) / FS)
                spots[lab][1].append(disp[j % disp_cap])
            for k, sp in scatters.items():
                sp.setData(x=spots[k][0], y=spots[k][1])
            yy = disp[idx % disp_cap]
            lo_y, hi_y = np.percentile(yy, 1), np.percentile(yy, 99)
            span = max(hi_y - lo_y, 0.5)
            plot.setYRange(lo_y - 0.35 * span, hi_y + 0.45 * span, padding=0)

        if beats:
            _, lab, p = beats[-1]
            lbl_last.setText(lab)
            lbl_last.setStyleSheet("color:rgb(%d,%d,%d); font-size:54px; font-weight:bold;"
                                   % CLASS_COLORS[lab])
            lbl_long.setText(f"{CLASS_LONG[lab]}  (confidence {p * 100:.0f}%)")
            counts = {c: sum(1 for b in beats if b[1] == c) for c in CLASS_COLORS}
            lbl_counts.setText(f"N: {counts['N']}    A: {counts['A']}    V: {counts['V']}")
            if len(beats) >= 4:
                rr = np.diff([b[0] for b in beats[-9:]]) / FS
                rr = rr[(rr > 0.25) & (rr < 2.5)]
                if len(rr):
                    lbl_hr.setText(f"Heart rate: {60.0 / np.median(rr):.0f} bpm")
        err = source.error or processor.last_error
        lbl_status.setText(("ERROR: " + err) if source.error else status)
        lbl_info.setText(f"samples: {store.n}   dropped: {store.dropped}   "
                         f"{'DEMO signal' if args.demo else 'port ' + str(args.port)}")

    timer = QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(33)

    win.show()
    app.exec() if hasattr(app, "exec") else app.exec_()


# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Live ECG beat classification")
    ap.add_argument("--port", help="serial port, e.g. COM6 or /dev/ttyACM0")
    ap.add_argument("--demo", action="store_true", help="synthetic signal, no hardware")
    ap.add_argument("--model", default=MODEL_PATH_DEFAULT)
    ap.add_argument("--vref", type=float, default=VREF_DEFAULT, help="ADC reference volts (5.0, or 3.3 with AREF)")
    ap.add_argument("--gain", type=float, default=GAIN_DEFAULT, help="total AD8232 gain")
    ap.add_argument("--flip", choices=["auto", "yes", "no"], default="auto", help="invert polarity")
    ap.add_argument("--log", help="save raw samples to this CSV file")
    ap.add_argument("--list-ports", action="store_true")
    args = ap.parse_args()

    if args.list_ports:
        from serial.tools import list_ports
        for p in list_ports.comports():
            print(p.device, "-", p.description)
        return
    if not args.demo and not args.port:
        ap.error("give --port COMx (or use --demo)")

    warnings.filterwarnings("ignore", category=UserWarning)
    bundle = joblib.load(args.model)
    assert bundle["fs"] == FS, "model sampling rate differs from FS"

    store = SampleStore()
    source = DemoSource(store, args.vref, args.gain) if args.demo else SerialReader(args.port, store, args.log)
    processor = Processor(bundle, store, args.vref, args.gain, args.flip)
    source.start()
    processor.start()
    try:
        run_gui(args, store, source, processor)
    finally:
        source.stop_flag.set()
        processor.stop_flag.set()


if __name__ == "__main__":
    main()
