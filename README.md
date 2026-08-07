# LIMBO-GHOST

![Tests](https://img.shields.io/badge/tests-75%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-82%25-success)
![Python](https://img.shields.io/badge/python-3.12-blue)

**Near-Death Neural Decay & Last-Signal Recovery Analyzer**

> FOR RESEARCH & EDUCATIONAL USE ONLY. NOT INTENDED FOR CLINICAL DIAGNOSIS
> OR PATIENT CARE (SaMD / FDA / CE MDR EXEMPT).

![Terminal-EEG brain](docs/brain-hero.svg)

![Architecture](docs/architecture.svg)

---

# English

## Overview

LIMBO-GHOST is an end-to-end biomedical-AI research platform that analyzes
terminal-EEG recordings (cardiac arrest / anoxia) to extract neural metrics
and reconstruct heavily corrupted signals in real time.

At cardiac arrest, cortical electrical activity does not cease immediately.
Following a brief period of hyper-synchronous discharge, the EEG undergoes a
rapid transition from structured rhythmic activity to isoelectric silence over
a timescale of seconds. This window is of interest in clinical and scientific
research because it may reflect residual information processing in the
hypoxic brain. This project quantifies that transition with information-
theoretic and spectral metrics, and attempts to recover the underlying signal
structure from the final, noise-corrupted epoch.

## Key Features

- **AI Waveform Reconstruction:** a PyTorch 1D-CNN Denoising Autoencoder (DAE)
  trained to reconstruct heavily degraded EEG signals, exported to ONNX Runtime
  for low-latency edge inference.
- **Information & Complexity Analytics:**
  - *Spectral Entropy* — quantifies frequency distribution disorder across
    sliding time windows.
  - *Lempel-Ziv Complexity (LZC)* — measures algorithmic information density and
    sequence randomness.
  - *Phase-Locking Value (PLV)* — tracks cross-channel inter-regional neural
    synchronization.
- **Real-Time LSL Streaming:** native integration with Lab Streaming Layer
  (`pylsl`) protocols for real-time telemetry processing (250 Hz, 8-channel
  standard configuration).
- **Cybersecurity & Compliance:** automated HIPAA/GDPR metadata de-identification
  layer, API key authentication (`X-API-Key`), rate limiting (SlowAPI), and
  structured JSON logging (structlog).
- **Real-Time Dashboard:** responsive HTML5 Canvas/WebGL visualization terminal
  rendering live signals and status classifications at 60 FPS.

## Repository Structure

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
├── tests/                 # pytest suite (75 tests, 82% coverage)
├── pyproject.toml         # package build configuration & dependencies
└── README.md
```

## Installation

**Prerequisites**
- Python 3.10+
- Node.js / modern browser (for the frontend)

```bash
git clone https://github.com/runtime-stranger/limbo-ghost.git
cd limbo-ghost
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e ".[ml,viz,dev]"
```

## Getting Started

### Run the backend

```bash
# No auth (local demo)
uvicorn limbo_ghost.backend.main:app --host 0.0.0.0 --port 8000

# With API-key auth
set LIMBO_API_KEY=change-me       # PowerShell
export LIMBO_API_KEY=change-me    # bash
uvicorn limbo_ghost.backend.main:app --port 8000
```

Interactive API docs: `http://localhost:8000/docs`.

### Run the dashboard

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173 (proxies /ws and /api to :8000)
```

Or serve the static UI from FastAPI: open
`http://localhost:8000/static/index.html`.

### Train + export the reconstruction model

```bash
python scripts/train_dae.py --epochs 200 --out artifacts/dae.pt
python scripts/export_onnx.py --checkpoint artifacts/dae.pt --out artifacts/dae.onnx
```

### Stream simulated terminal-EEG over LSL

```bash
python scripts/run_lsl_simulator.py --seconds 60 --channels 8
```

Consume with any LSL-compatible tool (e.g. `pylsl`, LabRecorder, OpenViBE).

## Signal Processing & Features

- 0.5–45 Hz zero-phase bandpass, IIR notch (50/60 Hz), wavelet soft-threshold
  denoising, and Savitzky-Golay baseline removal.
- **Spectral entropy** (Shannon entropy of the normalized PSD, `[0,1]`).
- **Lempel-Ziv complexity** (LZ76 incremental parsing, normalized).
- **Phase-locking value** (Hilbert-based inter-channel PLV + full matrix).
- **Band-power ratios** (Delta/Theta/Alpha/Beta/Gamma) and the Alpha/Gamma
  surge index.
- **Collapse index**: a fused `[0,1]` heuristic of neural decay.

## AI Reconstruction & Inference

- **Denoising autoencoder** (PyTorch, 1D-CNN encoder→bottleneck→decoder) that
  rebuilds degraded EEG waveforms.
- **Phase classifier** fusing waveform content + statistical features into
  `NORMAL / HYPOXIA / TERMINAL_DISCHARGE / ISOELECTRIC_FLATLINE`.
- **ONNX edge execution:** export to `.onnx`, run with `onnxruntime` on CPU at
  ~4 ms per 2 s window, zero PyTorch dependency at the edge.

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

## Security & Privacy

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

## Real-World Data

This repository ships **no** clinical recordings. To work with real data:

```bash
python scripts/fetch_physionet.py --database nbed --dest data/raw
```

**Important:** PhysioNet data is subject to the dataset's own usage terms.
Always check `physionet.org` licensing before publishing derived work.
De-identification is applied at ingestion; you are still responsible for
complying with local IRB/ethics and data-transfer agreements.

## Roadmap

- [x] Signal processing & neural metrics
- [x] PyTorch DAE + ONNX edge execution
- [x] Phase classifier (4-class)
- [x] LSL simulator + PhysioNet loaders
- [x] Secure FastAPI + WebSocket API
- [x] Real-time dashboard
- [x] Test suite with 82% coverage
- [ ] Training script on real PhysioNet data (docs + instructions)
- [ ] Real LSL acquisition adapter for OpenBCI / BrainVision
- [ ] Signal-recovery benchmark harness (random dropout sweeps)

## License

MIT © LIMBO-GHOST contributors. See [LICENSE](LICENSE).

---

# Türkçe

## Genel Bakış

LIMBO-GHOST; terminal EEG kayıtlarını (kalp durması / anoksi) analiz ederek
nöral ölçütler çıkaran ve ağır bozulmuş sinyalleri gerçek zamanlı olarak
yeniden yapılandıran, uçtan uca biyomedikal-yapay zekâ araştırma platformudur.

Kalp durmasında kortikal elektriksel aktivite anında sona ermez. Kısa bir
hiper-senkron deşarj döneminin ardından EEG, saniyeler mertebesinde yapısal
ritmik aktiviteden izoelektrik sessizliğe hızlı bir geçiş yaşar. Bu pencere,
hipoksik beyindeki artık bilgi işlemeyi yansıtabileceği için klinik ve
bilimsel araştırmalarda ilgi çekicidir. Bu proje, bu geçişi bilgi kuramsal ve
spektral ölçütlerle sayısal olarak ifade eder ve gürültüye bozulmuş son
dönemden temel sinyal yapısını yeniden elde etmeye çalışır.

## Temel Özellikler

- **Yapay Zekâ Dalga Formu Yeniden Yapılandırma:** ağır bozulmuş EEG
  sinyallerini yeniden yapılandırmak için eğitilmiş PyTorch 1D-CNN Gürültü
  Giderme Otomatik Kodlayıcısı (DAE); düşük gecikmeli uç çıkarım için ONNX
  Runtime'a dışa aktarılır.
- **Bilgi ve Karmaşıklık Analitiği:**
  - *Spektral Entropi* — kayan zaman pencereleri boyunca frekans dağılımı
    düzensizliğini ölçer.
  - *Lempel-Ziv Karmaşıklığı (LZC)* — algoritmik bilgi yoğunluğunu ve dizi
    rastgeleliğini ölçer.
  - *Faz Kilitleme Değeri (PLV)* — kanallar arası bölgeler arası nöral
    senkronizasyonu izler.
- **Gerçek Zamanlı LSL Akışı:** gerçek zamanlı telemetri işleme için Lab
  Streaming Layer (`pylsl`) protokolleriyle yerel entegrasyon (250 Hz, 8
  kanallı standart yapılandırma).
- **Siber Güvenlik ve Uyum:** otomatik HIPAA/GDPR meta veri kimlikten arındırma
  katmanı, API anahtarı kimlik doğrulaması (`X-API-Key`), hız sınırlama
  (SlowAPI) ve yapılandırılmış JSON günlükleme (structlog).
- **Gerçek Zamanlı Panel:** canlı sinyalleri ve durum sınıflandırmalarını
  60 FPS'de işleyen duyarlı HTML5 Canvas/WebGL görselleştirme terminali.

## Depo Yapısı

```text
limbo-ghost/
├── .github/workflows/     # CI: lint, test, kapsama
├── data/                  # ham / işlenmiş / örnek veri kümeleri (gitignore)
├── frontend/              # Canvas panel (Vite dev sunucusu isteğe bağlı)
├── scripts/               # eğitim, ONNX dışa aktarma, LSL simülatör, PhysioNet
├── src/limbo_ghost/
│   ├── backend/           # FastAPI uygulaması, güvenlik, şemalar, akış
│   ├── data/              # PhysioNet yükleyicileri, LSL akış üreteci
│   ├── models/            # DAE, sınıflandırıcı, ONNX dışa aktarma + çıkarım
│   ├── processing/        # filtreler, entropi, LZC, PLV, bant güçleri, hat
│   └── utils/             # yapılandırma, yapılandırılmış günlükçü, kimlikten arındırma
├── tests/                 # pytest paketi (75 test, %82 kapsama)
├── pyproject.toml         # paket derleme yapılandırması ve bağımlılıklar
└── README.md
```

## Kurulum

**Ön Gereksinimler**
- Python 3.10+
- Node.js / modern tarayıcı (ön uç için)

```bash
git clone https://github.com/runtime-stranger/limbo-ghost.git
cd limbo-ghost
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e ".[ml,viz,dev]"
```

## Başlarken

### Backend'i çalıştırın

```bash
# Kimlik doğrulamasız (yerel demo)
uvicorn limbo_ghost.backend.main:app --host 0.0.0.0 --port 8000

# API anahtarlı
set LIMBO_API_KEY=change-me       # PowerShell
export LIMBO_API_KEY=change-me    # bash
uvicorn limbo_ghost.backend.main:app --port 8000
```

Etkileşimli API dokümantasyonu: `http://localhost:8000/docs`.

### Paneli çalıştırın

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173 (/ws ve /api'yi :8000'e yönlendirir)
```

Statik arayüzü FastAPI üzerinden sunmak için:
`http://localhost:8000/static/index.html` adresini açın.

### Yeniden yapılandırma modelini eğitin ve dışa aktarın

```bash
python scripts/train_dae.py --epochs 200 --out artifacts/dae.pt
python scripts/export_onnx.py --checkpoint artifacts/dae.pt --out artifacts/dae.onnx
```

### Simüle terminal-EEG'yi LSL üzerinden akışla

```bash
python scripts/run_lsl_simulator.py --seconds 60 --channels 8
```

Herhangi bir LSL uyumlu araçla tüketin (örn. `pylsl`, LabRecorder, OpenViBE).

## Sinyal İşleme ve Özellikler

- 0,5–45 Hz sıfır fazlı bant geçiren filtre, IIR çentik filtresi (50/60 Hz),
  dalgacık yumuşak eşik gürültü giderme ve Savitzky-Golay taban çizgisi kaldırma.
- **Spektral entropi** (normalize edilmiş PSD'nin Shannon entropisi, `[0,1]`).
- **Lempel-Ziv karmaşıklığı** (LZ76 artımlı ayrıştırma, normalize).
- **Faz kilitleme değeri** (Hilbert tabanlı kanallar arası PLV + tam matris).
- **Bant gücü oranları** (Delta/Teta/Alpha/Beta/Gamma) ve Alpha/Gamma yükseliş
  endeksi.
- **Çöküş endeksi**: nöral çöküşün birleşik `[0,1]` sezgisel ölçüsü.

## Yapay Zekâ Yeniden Yapılandırma ve Çıkarım

- **Gürültü giderme otomatik kodlayıcı** (PyTorch, 1D-CNN
  kodlayıcı→darboğaz→kod çözücü) bozulmuş EEG dalga formlarını yeniden kurar.
- **Faz sınıflandırıcı**: dalga formu içeriğini ve istatistiksel özellikleri
  `NORMAL / HYPOXIA / TERMINAL_DISCHARGE / ISOELECTRIC_FLATLINE` sınıflarına
  birleştirir.
- **ONNX uç çalıştırma:** `.onnx` dışa aktarımı, `onnxruntime` ile CPU'da 2
  saniyelik pencere başına ~4 ms çalışma; uçta sıfır PyTorch bağımlılığı.

## WebSocket API

`ws://localhost:8000/ws/eeg-stream` adresine bağlanın.

İstek (ilk mesaj):

```json
{
  "auth": "your-api-key",
  "config": { "window_s": 2.0, "chunk_s": 0.5, "stream_duration_s": 60.0 },
  "meta": { "subject_metadata": { "mrn": "123456789" } }
}
```

Yanıt çerçeveleri:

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

## Güvenlik ve Gizlilik

| Kontrol | Uygulama |
|---|---|
| Kimlik doğrulama | `X-API-Key` başlığı, sabit süreli `hmac.compare_digest` |
| Hız sınırlama | `slowapi` kayan pencere (varsayılan 120 istek/dk) |
| CORS | açık izin listesi, kimlik bilgileri etkin |
| Girdi doğrulama | fiziksel aralık kısıtlamalı Pydantic şemaları |
| Kimlikten arındırma | HMAC-SHA256 sözde kimlik; tanımlayıcılar temizlenir |
| Denetim günlüğü | `structlog` ile yapılandırılmış JSON; alan izin listesi |
| Günlüklerde PII | **yasak** — güvenli olmayan alanlar uyarıyla atılır |

Kimlikten arındırma modülü `src/limbo_ghost/utils/security.py` içindedir ve
WebSocket akışında uçtan uca çalışır: `subject_metadata` gönderildiğinde
deterministik bir `subject_id` üretilir; tanımlayıcılar istemciye veya
günlüklere asla geri yansıtılmaz.

## Gerçek Dünya Verileri

Bu depo **hiçbir** klinik kayıt içermez. Gerçek veriyle çalışmak için:

```bash
python scripts/fetch_physionet.py --database nbed --dest data/raw
```

**Önemli:** PhysioNet verileri, veri kümesinin kendi kullanım koşullarına
tabidir. Türetilmiş çalışmayı yayımlamadan önce daima `physionet.org`
lisansını kontrol edin. Kimlikten arındırma alım sırasında uygulanır; yerel
IRB/etik ve veri aktarım anlaşmalarına uymak sizin sorumluluğunuzdadır.

## Yol Haritası

- [x] Sinyal işleme ve nöral ölçütler
- [x] PyTorch DAE + ONNX uç çalıştırma
- [x] Faz sınıflandırıcı (4 sınıf)
- [x] LSL simülatörü + PhysioNet yükleyicileri
- [x] Güvenli FastAPI + WebSocket API
- [x] Gerçek zamanlı panel
- [x] %82 kapsamalı test paketi
- [ ] Gerçek PhysioNet verisinde eğitim betiği (dokümantasyon + talimatlar)
- [ ] OpenBCI / BrainVision için gerçek LSL alım bağdaştırıcısı
- [ ] Sinyal kurtarma kıyaslama aracı (rastgele kesinti taramaları)

## Lisans

MIT © LIMBO-GHOST katkıda bulunanlar. [LICENSE](LICENSE) dosyasına bakın.

---

## Yasal Uyarı (EN)

- This software performs **statistical signal analysis only** and is not a
  medical device, not a diagnostic, and not a decision-support tool.
- It is **not** intended to predict, prove, or disprove consciousness,
  near-death experiences, or any clinical outcome.
- Deployment in clinical, investigational, or defense settings requires
  domain-specific validation, regulatory review (FDA/CE MDR), and applicable
  ethics approval.
- Distribution is under the MIT License; you assume all responsibility for
  your use case.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND. IT IS NOT A
MEDICAL DEVICE. SEE THE FULL [MIT LICENSE](LICENSE) FOR TERMS.

## Yasal Uyarı (TR)

- Bu yazılım yalnızca **istatistiksel sinyal analizi** gerçekleştirir; tıbbi
  cihaz, tanı aracı veya karar destek aracı değildir.
- Bilinç, ölüme yakın deneyimler veya herhangi bir klinik sonucu öngörmek,
  kanıtlamak ya da çürütmek **amaçlanmamıştır**.
- Klinik, araştırma veya savunma ortamlarında kullanım; alana özgü doğrulama,
  düzenleyici inceleme (FDA/CE MDR) ve ilgili etik onayı gerektirir.
- Dağıtım MIT Lisansı altındadır; kullanım durumunuzun tüm sorumluluğu size
  aittir.

YAZILIM "OLDUĞU GİBİ", HER TÜRLÜ GARANTİ OLMAKSIZIN SAĞLANIR. TIBBİ CİHAZ
DEĞİLDİR. ŞARTLAR İÇİN TAM [MIT LİSANSI](LICENSE)'NE BAKIN.
