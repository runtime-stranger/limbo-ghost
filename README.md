# LIMBO-GHOST

![Tests](https://img.shields.io/badge/tests-75%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-82%25-success)
![Python](https://img.shields.io/badge/python-3.12-blue)

**Near-Death Neural Decay & Last-Signal Recovery Analyzer**

> FOR RESEARCH & EDUCATIONAL USE ONLY. NOT INTENDED FOR CLINICAL DIAGNOSIS
> OR PATIENT CARE (SaMD / FDA / CE MDR EXEMPT).

LIMBO-GHOST is an end-to-end biomedical-AI research platform that analyzes
terminal-EEG recordings (cardiac arrest / anoxia) to extract consciousness
metrics and reconstruct heavily corrupted neural signals in real time. Its
reconstruction engine draws a direct mathematical parallel to black-box
signal recovery in mission-critical systems — when a telemetry bus goes
down mid-transmission, the same denoising math recovers the final degraded
frames from the surviving data.

![Architecture](docs/architecture.svg)

---

## 🧠 Project LIMBO-GHOST (EN)

**Real-Time Near-Death Neural Decay & Extreme Signal Reconstruction Analyzer**

A high-performance biomedical AI framework engineered for edge-case signal
recovery and terminal EEG complexity analytics.

### 📌 Executive Summary

Project LIMBO-GHOST is an open-source, research-grade biomedical signal
processing and deep learning pipeline designed to analyze terminal
electroencephalographic (EEG) activity during severe hypoxia and cardiac
arrest.

When cardiac cessation occurs, neural activity does not immediately terminate;
instead, neurons enter a brief phase of hyper-synchronous discharge and rapid
structural collapse. LIMBO-GHOST isolates these corrupted, low-voltage,
high-noise neural transients to track mathematical markers of residual
information processing.

**Defense & Aerospace Parallel:** The algorithmic framework utilized for neural
signal recovery directly mirrors extreme black-box telemetry retrieval —
reconstructing heavily corrupted, noise-saturated time-series data transmitted
during catastrophic system failure.

### 🛠️ Key Architectural Features

- **AI Waveform Reconstruction:** A PyTorch 1D-CNN Denoising Autoencoder (DAE)
  trained to reconstruct heavily degraded EEG signals, exported to ONNX Runtime
  for low-latency edge inference.
- **Information & Complexity Analytics:**
  - *Spectral Entropy:* quantifies frequency distribution disorder across
    sliding time windows.
  - *Lempel-Ziv Complexity (LZC):* measures algorithmic information density and
    sequence randomness.
  - *Phase-Locking Value (PLV):* tracks cross-channel inter-regional neural
    synchronization.
- **Real-Time LSL Streaming:** native integration with Lab Streaming Layer
  (`pylsl`) protocols for real-time telemetry processing (250 Hz, 8-channel
  standard configuration).
- **Cybersecurity & Compliance:** automated HIPAA/GDPR metadata de-identification
  layer, API key authentication (`X-API-Key`), rate limiting (SlowAPI), and
  structured JSON logging (structlog).
- **High-Performance Dashboard:** responsive HTML5 Canvas/WebGL visualization
  terminal rendering real-time signals and status classifications at 60 FPS.

### 🏗️ Repository Structure

```text
limbo-ghost/
├── src/
│   └── limbo_ghost/
│       ├── backend/        # FastAPI WebSocket server & security middleware
│       ├── data/           # PhysioNet EDF ingestion & LSL stream simulator
│       ├── models/         # PyTorch DAE architecture & ONNX export logic
│       ├── processing/     # Digital filters, Spectral Entropy, LZC, PLV engine
│       └── utils/          # Config management, HIPAA scrubbers, structlog
├── tests/                  # Pytest automated test suite (75 test cases)
├── frontend/               # High-contrast medical-grade dashboard
├── pyproject.toml          # Package build configuration & dependencies
└── README.md
```

### ⚙️ Installation & Deployment

**Prerequisites**
- Python 3.10+
- Node.js / modern browser (for frontend visualization)

1. **Environment setup**

   ```bash
   git clone https://github.com/your-username/limbo-ghost.git
   cd limbo-ghost
   pip install -e .
   ```

2. **Execute backend service**

   ```bash
   uvicorn limbo_ghost.backend.main:app --reload --host 127.0.0.1 --port 8000
   ```

3. **Launch UI dashboard**

   Open `frontend/index.html` in a WebGL-compatible browser or mount it via a
   local static HTTP server, then initialize the connection via **CONNECT**.

### 🧪 Verification & Quality Assurance

The codebase enforces strict unit testing, static type checking, and signal
processing validations.

```bash
pytest
ruff check .
```

- **Test Suite Status:** 75 / 75 PASSED
- **Code Coverage:** 82%
- **Lint Compliance:** zero critical errors

### 🔒 Regulatory & Ethical Disclaimer

> **FOR RESEARCH AND EDUCATIONAL USE ONLY.**
>
> This software module is designed strictly for scientific research, signal
> processing analysis, and algorithmic benchmarking. It is **NOT** certified as
> a Medical Device (SaMD) and must **NOT** be utilized for clinical diagnosis,
> patient monitoring, or direct medical interventions under FDA, CE MDR, or
> equivalent international regulatory frameworks.

---

## 🧠 Proje LIMBO-GHOST (TR)

**Gerçek Zamanlı Ölüme-Yakın Nöral Çöküş ve Uç Sinyal Yeniden Yapılandırma Analizörü**

Uç senaryolardaki sinyal kurtarma ve terminal EEG karmaşıklık analitiği için
tasarlanmış, yüksek performanslı biyomedikal yapay zekâ çerçevesi.

### 📌 Yönetici Özeti

Proje LIMBO-GHOST; şiddetli hipoksi ve kalp durması sırasındaki terminal
elektroensefalografik (EEG) aktiviteyi analiz etmek için geliştirilmiş açık
kaynaklı, araştırma düzeyinde bir biyomedikal sinyal işleme ve derin öğrenme
hattıdır.

Kalp durduğunda nöral aktivite anında sona ermez; nöronlar bunun yerine kısa bir
hiper-senkron deşarj ve hızlı yapısal çöküş evresine girer. LIMBO-GHOST bu
bozuk, düşük voltajlı, yüksek gürültülü nöral geçişleri izole ederek artık bilgi
işlemenin matematiksel belirteçlerini izler.

**Savunma ve Havacılık Paraleli:** Nöral sinyal kurtarma için kullanılan
algoritmik çerçeve, doğrudan uç kara kutu telemetri kurtarmayı yansıtır —
kritik sistem arızası sırasında iletilen ağır bozulmuş, gürültüye doymuş zaman
serisi verilerini yeniden yapılandırır.

### 🛠️ Ana Mimari Özellikler

- **Yapay Zekâ Dalga Formu Yeniden Yapılandırma:** Ağır bozulmuş EEG sinyallerini
  yeniden yapılandırmak için eğitilmiş PyTorch 1D-CNN Gürültü Giderme
  Otomatik Kodlayıcısı (DAE); düşük gecikmeli uç çıkarım için ONNX Runtime'a
  dışa aktarılır.
- **Bilgi ve Karmaşıklık Analitiği:**
  - *Spektral Entropi:* kayan zaman pencereleri boyunca frekans dağılımı
    düzensizliğini ölçer.
  - *Lempel-Ziv Karmaşıklığı (LZC):* algoritmik bilgi yoğunluğunu ve dizi
    rastgeleliğini ölçer.
  - *Faz Kilitleme Değeri (PLV):* kanallar arası bölgeler arası nöral
    senkronizasyonu izler.
- **Gerçek Zamanlı LSL Akışı:** gerçek zamanlı telemetri işleme için Lab
  Streaming Layer (`pylsl`) protokolleriyle yerel entegrasyon (250 Hz, 8 kanallı
  standart yapılandırma).
- **Siber Güvenlik ve Uyum:** otomatik HIPAA/GDPR meta veri kimlikten arındırma
  katmanı, API anahtarı kimlik doğrulaması (`X-API-Key`), hız sınırlama
  (SlowAPI) ve yapılandırılmış JSON günlükleme (structlog).
- **Yüksek Performanslı Panel:** gerçek zamanlı sinyalleri ve durum
  sınıflandırmalarını 60 FPS'de işleyen duyarlı HTML5 Canvas/WebGL
  görselleştirme terminali.

### 🏗️ Depo Yapısı

```text
limbo-ghost/
├── src/
│   └── limbo_ghost/
│       ├── backend/        # FastAPI WebSocket sunucusu ve güvenlik ara katmanı
│       ├── data/           # PhysioNet EDF alımı ve LSL akış simülatörü
│       ├── models/         # PyTorch DAE mimarisi ve ONNX dışa aktarma mantığı
│       ├── processing/     # Dijital filtreler, Spektral Entropi, LZC, PLV motoru
│       └── utils/          # Yapılandırma yönetimi, HIPAA temizleyicileri, structlog
├── tests/                  # Pytest otomatik test paketi (75 test durumu)
├── frontend/               # Yüksek kontrastlı tıbbi sınıf panel
├── pyproject.toml          # Paket derleme yapılandırması ve bağımlılıklar
└── README.md
```

### ⚙️ Kurulum ve Dağıtım

**Ön Gereksinimler**
- Python 3.10+
- Node.js / modern tarayıcı (ön uç görselleştirme için)

1. **Ortam kurulumu**

   ```bash
   git clone https://github.com/your-username/limbo-ghost.git
   cd limbo-ghost
   pip install -e .
   ```

2. **Backend hizmetini çalıştırın**

   ```bash
   uvicorn limbo_ghost.backend.main:app --reload --host 127.0.0.1 --port 8000
   ```

3. **UI panelini başlatın**

   `frontend/index.html` dosyasını WebGL uyumlu bir tarayıcıda açın veya yerel
   bir statik HTTP sunucusu üzerinden bağlayın; ardından bağlantıyı **CONNECT**
   ile başlatın.

### 🧪 Doğrulama ve Kalite Güvencesi

Kod tabanı katı birim testi, statik tip kontrolü ve sinyal işleme
doğrulamalarını zorunlu kılar.

```bash
pytest
ruff check .
```

- **Test Paketi Durumu:** 75 / 75 GEÇTİ
- **Kod Kapsamı:** %82
- **Lint Uyumu:** sıfır kritik hata

### 🔒 Düzenleyici ve Etik Uyarı

> **YALNIZCA ARAŞTIRMA VE EĞİTİM AMAÇLIDIR.**
>
> Bu yazılım modülü yalnızca bilimsel araştırma, sinyal işleme analizi ve
> algoritmik kıyaslama için tasarlanmıştır. FDA, CE MDR veya eşdeğer
> uluslararası düzenleyici çerçeveler kapsamında Tıbbi Cihaz (SaMD) olarak
> **SERTİFİKALI DEĞİLDİR** ve klinik teşhis, hasta izleme veya doğrudan tıbbi
> müdahaleler için **KULLANILMAMALIDIR**.

---

## Why it matters

When a filament is unplugged the light does not cut off instantly — the wire
still glows for a moment. Human cortex behaves similarly at cardiac arrest:
neurons fire in a chaotic, structured burst for several seconds after the
heart stops. Some researchers interpret this surge as a possible neural
correlate of near-death experiences ("tunnel light", "life replay"). This
project quantifies that collapse with information-theoretic and spectral
metrics, and attempts to *recover the underlying structure* from the final,
noise-corrupted electrical storm.

---

## Features

### 1. Data ingestion & streaming (`src/data/`)
- **PhysioNet integration**: offline loaders for `.edf` / `.mat` clinical EEG
  (`mne`, `wfdb`), with an automated download pipeline.
- **LSL simulator**: mock Lab Streaming Layer server streaming simulated
  multi-channel terminal EEG with realistic artifacts — muscle twitch,
  baseline wander, 50/60 Hz line noise, and terminal voltage drop — over a
  reproducible phase timeline.

### 2. Signal processing & features (`src/processing/`)
- 0.5–45 Hz zero-phase bandpass, IIR notch (50/60 Hz), wavelet soft-threshold
  denoising, and Savitzky-Golay baseline removal.
- **Spectral entropy** (Shannon entropy of the normalized PSD, `[0,1]`).
- **Lempel-Ziv complexity** (LZ76 incremental parsing, normalized).
- **Phase-locking value** (Hilbert-based inter-channel PLV + full matrix).
- **Band-power ratios** (Delta/Theta/Alpha/Beta/Gamma) and the Alpha/Gamma
  surge index.
- **Collapse index**: a fused `[0,1]` heuristic of neural decay.

### 3. AI reconstruction & inference (`src/models/`)
- **Denoising autoencoder** (PyTorch, 1D-CNN encoder→bottleneck→decoder) that
  rebuilds degraded EEG waveforms — the "black-box recovery engine".
- **Phase classifier** fusing waveform content + statistical features into
  `NORMAL / HYPOXIA / TERMINAL_DISCHARGE / ISOELECTRIC_FLATLINE`.
- **ONNX edge execution**: export to `.onnx`, run with `onnxruntime` on CPU at
  ~4 ms per 2 s window, zero PyTorch dependency at the edge.

### 4. Secure backend (`src/backend/`)
- FastAPI with async WebSocket streaming endpoint (`/ws/eeg-stream`).
- `X-API-Key` authentication (constant-time compare) + browser-friendly
  first-message auth fallback.
- Sliding-window rate limiting (`slowapi`), CORS allow-list, trusted-host
  middleware, Pydantic input validation.
- **De-identification layer** (HIPAA/GDPR): subject metadata is scrubbed of
  identifiers and replaced with a deterministic HMAC pseudo-ID.
- **Structured JSON audit logs** (`structlog`) with an allow-list that drops
  any unsafe field so PII can never reach the log stream.

### 5. Real-time dashboard (`frontend/`)
- Dark medical-grade terminal UI (HTML5 Canvas, no framework required).
- Live multi-channel oscilloscope + RAW-vs-RECONSTRUCTED overlay.
- HUD showing spectral entropy, LZC, PLV, collapse index, phase bars.
- Automatic WebSocket reconnection with 2 s backoff.
- Sticky SaMD research-disclaimer banner.

---

## Getting started

### Prerequisites
- Python 3.10+
- Node.js 18+ (optional, only for the Vite dev server; `index.html` also works
  statically behind the FastAPI static mount)

### Install

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e ".[ml,viz,dev]"   # installs the package + ML + test deps
```

### Run the backend

```bash
# No auth (local demo)
uvicorn limbo_ghost.backend.main:app --host 0.0.0.0 --port 8000

# With API-key auth
set LIMBO_API_KEY=change-me       # PowerShell
export LIMBO_API_KEY=change-me    # bash
uvicorn limbo_ghost.backend.main:app --port 8000
```

Open the interactive API docs at `http://localhost:8000/docs`.

### Train + export the reconstruction model

```bash
python scripts/train_dae.py --epochs 200 --out artifacts/dae.pt
python scripts/export_onnx.py --checkpoint artifacts/dae.pt --out artifacts/dae.onnx
```

### Run the dashboard

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173  (proxies /ws and /api to :8000)
```

Or serve the static UI from FastAPI:

```bash
uvicorn limbo_ghost.backend.main:app --port 8000
# open http://localhost:8000/static/index.html
```

### Stream real terminal-EEG over LSL

```bash
python scripts/run_lsl_simulator.py --seconds 60 --channels 8
# consume with any LSL-compatible tool (e.g. pylsl, LabRecorder, OpenViBE)
```

---

## WebSocket API

Connect to `ws://localhost:8000/ws/eeg-stream`.

Request (first message):

```json
{
  "auth": "your-api-key",
  "config": { "window_s": 2.0, "chunk_s": 0.5, "stream_duration_s": 60.0 },
  "meta": { "subject_metadata": { "mrn": "123456789" } }
}
```

Response frames:

```json
{
  "type": "frame",
  "t": 12.5,
  "phase": "TERMINAL_DISCHARGE",
  "predicted_phase": "TERMINAL_DISCHARGE",
  "spectral_entropy": 0.42,
  "lempel_ziv_complexity": 0.35,
  "phase_locking_value": 0.81,
  "alpha_gamma_ratio": 5.2,
  "collapse_index": 0.61,
  "reconstructed": [0.01, -0.02, ...]
}
```

---

## Project layout

```text
limbo-ghost/
├── .github/workflows/     # CI: lint, tests, coverage
├── data/                  # raw / processed / sample datasets (gitignored)
├── frontend/              # Canvas dashboard (Vite dev server optional)
├── scripts/               # training, ONNX export, LSL simulator, PhysioNet fetch
├── src/limbo_ghost/
│   ├── backend/           # FastAPI app, security, schemas, streaming
│   ├── data/              # PhysioNet loaders, LSL stream generator
│   ├── models/            # DAE, classifier, ONNX export + inference
│   ├── processing/        # filters, entropy, LZC, PLV, band powers, pipeline
│   └── utils/             # config, structured logger, de-identification
├── tests/                 # pytest suite (74 tests, >80% branch coverage)
├── .env.example
├── docker-compose.yml
├── Dockerfile
├── LICENSE
└── requirements.txt
```

---

## Security & privacy model

| Control | Implementation |
|---|---|
| Authentication | `X-API-Key` header, constant-time `hmac.compare_digest` |
| Rate limiting | `slowapi` sliding window (default 120 req/min) |
| CORS | explicit allow-list, credentials enabled |
| Input validation | Pydantic schemas with physical range constraints |
| De-identification | HMAC-SHA256 pseudo-ID; identifiers stripped |
| Audit logging | structured JSON via `structlog`; field allow-list |
| PII in logs | **forbidden** — unsafe fields are dropped with a warning |

The de-identification module lives in `src/limbo_ghost/utils/security.py`
and is exercised end-to-end by the WebSocket stream: submitting
`subject_metadata` produces a deterministic `subject_id` and never echoes
identifiers back to the client or the logs.

---

## Real-world data

This repository ships **no** clinical recordings. To work with real data:

```bash
python scripts/fetch_physionet.py --database nbed --dest data/raw
```

Then load segments with the PhysioNet loader in `src/limbo_ghost/data/`.

**Important**: PhysioNet data is subject to the dataset's own usage terms.
Always check `physionet.org` licensing before publishing derived work.
De-identification is applied at ingestion; you are still responsible for
complying with local IRB/ethics and data-transfer agreements.

---

## Ethical & legal disclaimer

- This software performs **statistical signal analysis only** and is not a
  medical device, not a diagnostic, and not a decision-support tool.
- It is **not** intended to predict, prove, or disprove consciousness,
  near-death experiences, or any clinical outcome.
- Deployment in clinical, investigational, or defense settings requires
  domain-specific validation, regulatory review (FDA/CE MDR), and applicable
  ethics approval.
- Distribution is under the MIT License; you assume all responsibility for
  your use case.

---

## Roadmap

- [x] Signal processing & consciousness metrics
- [x] PyTorch DAE + ONNX edge execution
- [x] Phase classifier (4-class)
- [x] LSL simulator + PhysioNet loaders
- [x] Secure FastAPI + WebSocket API
- [x] Dark real-time dashboard
- [x] Test suite with >80% coverage
- [ ] Training script on real PhysioNet data (docs + instructions)
- [ ] Real LSL acquisition adapter for OpenBCI / BrainVision
- [ ] Signal-recovery benchmark harness (random dropout sweeps)

---

## License

MIT © LIMBO-GHOST contributors. See [LICENSE](LICENSE).

---

## Disclaimer

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND. IT IS NOT A
MEDICAL DEVICE. SEE THE FULL [MIT LICENSE](LICENSE) FOR TERMS.
