# Real-Time ECG Heartbeat Classification (Arduino + AD8232 + Machine Learning)

A complete ECG pipeline, from electrodes on the body to a live display of classified heartbeats.
An **AD8232** ECG front end and an **Arduino UNO** stream the signal over USB. A Python application
filters it, detects each heartbeat, extracts 53 features and classifies it with an **Extra Trees** model
trained on the **MIT-BIH Arrhythmia Database**.

| Class | Meaning (AAMI) | MIT-BIH symbols |
|---|---|---|
| **N** | Normal beat | N, L, R, e, j |
| **A** | Supraventricular ectopic beat (SVEB) | A, a, J, S |
| **V** | Ventricular ectopic beat (VEB, fusion beats merged in) | V, E, F |

> **Disclaimer:** this is an educational prototype. It is **not a medical device** and must not be used
> for diagnosis or treatment decisions.

---

## Table of contents
1. [System overview](#system-overview)
2. [Repository structure](#repository-structure)
3. [Hardware](#hardware)
4. [Software setup](#software-setup)
5. [Running the system](#running-the-system)
6. [How it works](#how-it-works)
7. [Calibration and tuning](#calibration-and-tuning)
8. [Model training](#model-training)
9. [Known limitations](#known-limitations)
10. [Troubleshooting](#troubleshooting)
11. [Acknowledgements and references](#acknowledgements-and-references)

---

## System overview

```
Person → Electrodes → AD8232 → Arduino UNO (10-bit ADC, 360 Hz) → USB serial → Laptop (Python) → Live display
         (skin signal) (amplify/filter)  (sample and stream)                 (filter, detect, classify, plot)
```

- **Arduino** only samples the AD8232 output at exactly **360 Hz** (the MIT-BIH rate) using a hardware timer
  and streams the raw values. It does no processing.
- **Python** reads the stream, converts it to millivolts, applies the same band-pass filter as in training,
  finds R-peaks, builds the same 53 features and runs the trained model.
- **Display** shows a scrolling ECG trace with a colored marker on every beat
  (green = N, orange = A, red = V), the heart rate and per-class counts.

## Repository structure

```
.
├── ECG_Arrhythmia_Detection.ipynb     # Data loading, preprocessing, features, training, evaluation
├── ecg_arrhythmia_model.joblib        # Saved model bundle (models + feature list + filter settings)
├── ecg_live.py                        # Real-time acquisition, classification and display
├── arduino/
│   └── ecg_stream_360hz_internal_adc.ino   # UNO firmware: 360 Hz sampling + serial streaming
└── README.md
```

## Hardware

| Component | Notes |
|---|---|
| Arduino UNO R3 + USB data cable | 10-bit ADC; no extra libraries needed |
| AD8232 ECG sensor module + 3-lead cable (3.5 mm jack) | Analog front end with leads-off detection |
| Ag/AgCl snap-type ECG electrodes (3 per session) | Use fresh electrodes |
| Breadboard, jumper wires, male header pins | Header pins are usually not pre-soldered on the AD8232 |
| Alcohol swabs | Skin preparation |

### Wiring

| AD8232 pin | Arduino UNO |
|---|---|
| 3.3V | 3.3V |
| GND | GND |
| OUTPUT | A0 |
| LO− | D11 |
| LO+ | D10 |
| SDN | 3.3V (active-low shutdown, so HIGH = running) |

Optional: connect the UNO's **3.3V** pin to **AREF** and set `USE_AREF_3V3` to `1` in the sketch. The ADC
then spans 0–3.3 V (the AD8232's output range) instead of 0–5 V, giving about 50 % more resolution.
Run the script with `--vref 3.3` in that case.

### Electrode placement (approximate Lead II)

| Electrode | Position |
|---|---|
| RA (red) | Right chest, below the collarbone |
| LA (yellow) | Left chest, below the collarbone |
| RL (green) | Lower right abdomen |

### Safety

- **Run the laptop on battery (unplug the charger) while electrodes are on a person.** This removes the
  mains-connected path through the body. If you must record while charging, use a USB isolator.
- Do not test on anyone with a pacemaker or other implanted device.
- Keep the RL (right-leg) electrode connected.

## Software setup

Requires **Python 3.9+**. The saved model was trained with **scikit-learn 1.6.1**; use exactly this version,
otherwise loading may fail or predictions may be wrong.

```bash
# recommended: a clean virtual environment
conda create -n ecglive python=3.12 -y
conda activate ecglive
conda env config vars set PYTHONNOUSERSITE=1      # avoids conflicts with user-site packages
conda deactivate && conda activate ecglive

pip install numpy scipy pandas scikit-learn==1.6.1 joblib pyserial pyqtgraph PyQt5
```

Arduino: install the Arduino IDE, open `arduino/ecg_stream_360hz_internal_adc.ino`, select
**Arduino Uno** and the correct port, and upload. (Clone boards with a CH340 chip need the CH340 driver.)

For the notebook, additionally install `wfdb`, `matplotlib`, `seaborn` and `jupyter`.

## Running the system

1. Upload the Arduino sketch. In the Serial Monitor (115200 baud) you should see lines such as `1042,310,0`
   (`sample_counter,raw_adc,leads_off`). **Close the Serial Monitor afterwards**; it blocks the port.
2. Find the port:
   ```bash
   python ecg_live.py --list-ports
   ```
3. Test the software without hardware (synthetic ECG):
   ```bash
   python ecg_live.py --demo
   ```
4. Run with the real device:
   ```bash
   python ecg_live.py --port COM6                 # Windows (use your port)
   python ecg_live.py --port /dev/ttyACM0         # Linux
   python ecg_live.py --port COM6 --vref 3.3      # if AREF is wired to 3.3V
   python ecg_live.py --port COM6 --log session.csv   # also save raw samples
   ```

### Command-line options

| Option | Default | Description |
|---|---|---|
| `--port` | none | Serial port of the Arduino |
| `--demo` | off | Use a synthetic signal instead of hardware |
| `--model` | `ecg_arrhythmia_model.joblib` | Path to the model bundle |
| `--vref` | `5.0` | ADC reference voltage (3.3 with AREF) |
| `--gain` | `1100` | Total AD8232 gain, used for the millivolt conversion |
| `--flip` | `auto` | Invert polarity: `auto`, `yes` or `no` |
| `--log` | none | Save raw samples to a CSV file |
| `--list-ports` | | List serial ports and exit |

### What to expect

- About **15 s** of warm-up ("Collecting signal..."), then labels appear **2–3 s after each beat**
  (the model needs the following beat for the RR features, and a clean part of the filter window).
- `LEADS OFF` is shown and classification pauses if an electrode or the cable is disconnected.
- The side panel shows the latest label with its confidence, heart rate, class counts and the number of
  dropped samples.

## How it works

### Arduino firmware
- Timer1 (CTC mode) fires at 360.04 Hz and reads the ADC inside the interrupt; Serial is used only in `loop()`
  through a ring buffer, so sampling time is steady.
- Each line sent: `sample_counter,raw_adc_0_to_1023,leads_off`. The counter lets Python detect dropped samples.

### Python pipeline (`ecg_live.py`)

| Stage | Details |
|---|---|
| Serial reader thread | Parses lines, repairs gaps using the counter, stores raw counts in a ring buffer |
| Display | Causal 0.5–40 Hz filter for a smooth scrolling trace (8 s visible) |
| Worker thread (every 1 s) | Takes the last 30 s, converts counts to mV, applies the zero-phase Butterworth band-pass from the notebook |
| R-peak detection | `scipy.signal.find_peaks` with minimum distance 0.25 s and an adaptive prominence threshold |
| Beat segmentation | 70 samples before and 150 after each R-peak (same as training) |
| Features | 53 features: amplitude statistics, normalized morphology, similarity to the median beat, slopes, RR intervals and 11 morphology bins. Ported from the notebook, computed over the rolling window |
| Classifier | 3-class Extra Trees (`multiclass_model` in the bundle) → N / A / V |

Beats are only finalised when they are at least 2 s away from either window edge, to avoid filter edge effects.

## Calibration and tuning

- **Gain (`--gain`)**: the model's amplitude features (e.g. `Maximum`, `Energy`, `RMS`) were learned from MIT-BIH
  signals in millivolts. The conversion is `mV = (V − baseline) / gain × 1000`. The default 1100 is the typical
  total gain of the AD8232 module; verify against your module. A normal Lead II R-wave is roughly 0.5–1.5 mV.
- **R-peak threshold**: `PROMINENCE_FRAC` (top of `ecg_live.py`, default 0.30). Lower it if beats are missed,
  raise it if T-waves or noise are detected as beats.
- **Polarity**: detected automatically. Force it with `--flip yes|no` if the trace is upside down.
- **Reference voltage**: measure the UNO's 5 V rail if you use the default reference (USB rails often read
  4.6–5.0 V), or use the AREF option to remove this error.

## Model training

Training and evaluation are in `ECG_Arrhythmia_Detection.ipynb`:

- Data: MIT-BIH Arrhythmia Database (360 Hz).
- Inter-patient split: DS1 records for training and cross-validation, DS2 records (unseen patients) for testing.
- Preprocessing: Butterworth band-pass 0.5–40 Hz, R-peak-centred beat windows (70 before / 150 after).
- Features: the 53 features listed in `feature_columns` of the saved bundle.
- Models saved in `ecg_arrhythmia_model.joblib` (a dictionary):
  - `multiclass_model`: 3-class Extra Trees (N / SVEB / VEB+F). **Used by the live system.**
  - `binary_model`: normal vs. arrhythmia classifier with a tuned threshold (not used by the live script).
  - `feature_columns`, `fs`, filter settings and window sizes.

Results on the unseen DS2 patients:

| Metric | Value |
|---|---|
| Accuracy | _fill in from the notebook_ |
| Per-class precision / recall / F1 (N, A, V) | _fill in from the notebook_ |

## Known limitations

- **Domain shift.** The model was trained on clinical MIT-BIH recordings. Live data comes from different
  hardware, electrodes, noise and subjects, so live accuracy will usually be lower than the DS2 results.
- **10-bit ADC.** The UNO's ADC resolves about 4–5 µV at the electrode input; the QRS complex is captured well,
  but P- and T-wave detail is coarser than in the training data.
- **Per-record features on a live stream.** Some features rely on whole-recording statistics (median beat,
  RR percentiles, signal normalization). They are computed over a rolling 30 s window instead.
- **Reporting delay.** Each beat is labelled 2–3 s after it occurs.
- A healthy volunteer will mostly produce N beats. To exercise A and V detection on hardware, play back
  MIT-BIH records through a DAC into the AD8232 input (not included here).
- Single lead only, trained on MLII-like signals.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Garbled characters in Serial Monitor | Baud mismatch. Set the monitor to **115200** |
| `could not open port` | Serial Monitor/Plotter or another program is using the port. Close it |
| `LEADS OFF` | Loose electrode or cable; check D10/D11 wiring and skin contact |
| Thick fuzzy trace | 50 Hz mains noise: unplug the laptop charger, keep still, clean the skin |
| Upside-down trace | Use `--flip yes` or swap the RA and LA electrodes |
| Heart rate about double the pulse | T-waves detected as beats: raise `PROMINENCE_FRAC` |
| Missed beats | Lower `PROMINENCE_FRAC`, improve electrode contact |
| `numpy.core.multiarray failed to import` | Conflicting NumPy installs. Use a clean environment with `PYTHONNOUSERSITE=1` |
| Model fails to load / version warning | Install `scikit-learn==1.6.1` |

## Acknowledgements and references

- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol Mag, 2001.
- Goldberger AL et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation, 2000.
  Data: <https://physionet.org/content/mitdb/>
- ANSI/AAMI EC57: heartbeat class definitions used for N / SVEB / VEB grouping.
- AD8232 datasheet (Analog Devices); Arduino UNO documentation.

