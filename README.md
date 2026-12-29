<div align="center">

<h1>LIMBO-GHOST</h1>

<h3>Beynin geride bıraktığı ışığı okuyoruz<br />We read the light a brain leaves behind</h3>

<a href="https://runtime-stranger.github.io/limbo-ghost/"><img alt="A glittering brain above moving rings of light; click to open the live site" src="docs/hero.webp" width="100%" /></a>

<br />

<a href="https://runtime-stranger.github.io/limbo-ghost/"><img alt="Open the live site / Canlı siteyi aç" src="https://img.shields.io/badge/%E2%96%B6%20LIVE%20SITE-CANLI%20S%C4%B0TE-ff9d63?style=for-the-badge&labelColor=42202a" /></a>

<https://runtime-stranger.github.io/limbo-ghost/>

**Canlı anonim soru ekranı: Sizce ölünce nereye gideceğiz?**<br />
<https://runtime-stranger.github.io/limbo-ghost/soru.html#ekran><br />
[Yanıt yazma sayfası](https://runtime-stranger.github.io/limbo-ghost/soru.html)

**Live anonymous question screen: Where do you think we go when we die?**<br />
<https://runtime-stranger.github.io/limbo-ghost/soru.html?lang=en#ekran><br />
[Write your answer](https://runtime-stranger.github.io/limbo-ghost/soru.html?lang=en)

**Sunum (PDF) / Presentation (PDF, in Turkish)**<br />
<https://runtime-stranger.github.io/limbo-ghost/sunum.pdf>

<img alt="tests: 227 passed" src="https://img.shields.io/badge/tests-227%20passed-ff9d63?style=flat-square&labelColor=42202a" /> <img alt="coverage: 85%" src="https://img.shields.io/badge/coverage-85%25-ff9d63?style=flat-square&labelColor=42202a" /> <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-ff9d63?style=flat-square&labelColor=42202a" /> <img alt="runs in the browser" src="https://img.shields.io/badge/runs-in%20your%20browser-ff9d63?style=flat-square&labelColor=42202a" />

**[English](#english)** · **[Türkçe](#türkçe)**

</div>

> For research and education only. Not a medical device and not a diagnosis.<br />
> Yalnızca araştırma ve eğitim içindir. Tıbbi cihaz değildir, tanı koymaz.

---

# English

## What is it?

Drop in an EEG recording and LIMBO-GHOST tells you, in plain language, what the
brain waves look like: the threshold of death, a dream, dreamless sleep, a
seizure, anesthesia, meditation or ordinary waking. It then turns that recording
into a short animated film about a small light, the Spark, travelling through it.

**The name:** Limbo-Ghost describes an uncertain, ghostly state of being: caught between two worlds or states, neither fully present nor entirely gone.
*limbo* is the threshold between two shores, neither here nor beyond.
The *ghost* is the trace left by what has gone. The project stands on that threshold
and asks: as the light goes out, does only a trace remain, or does a journey begin?
It does not claim to know; it reads the trace with care.

At cardiac arrest, cortical activity does not stop at once: it fades, sometimes
after a brief surge, towards electrical silence. The project measures that
transition, and says just as clearly when it is **not** there.

## How to use it (no installation)

1. Open the [live site](https://runtime-stranger.github.io/limbo-ghost/).
2. Drop your EEG file, or press one of the synthetic examples.
3. Press **Analyse**. Read the verdict, then the two 10-point lists, then watch the film.

The live site runs the project's Python code inside your browser (Pyodide). Your
recording is **not uploaded anywhere**. The first analysis downloads the engine,
which can take about a minute; later ones are faster.


<table>
<tr>
<td width="44%"><img alt="Result screen with the verdict" src="docs/result.jpg" /></td>
<td width="56%"><img alt="Film frame with the Spark" src="docs/film.jpg" /></td>
</tr>
<tr><td>The verdict comes first, then the measurements.</td><td>A film for every recording, led by the Spark.</td></tr>
</table>

## Key Features

- **Clear verdict first:** dying pattern *found*, *not found* or *cannot be
  decided*, followed by the state that was found and any other states present.
- **Scenario recognition from the signal, not the file name:** threshold of death
  (afterlife reading), dream (REM), dreamless sleep, seizure-like,
  anesthesia/coma, meditation or waking. If nothing fits, it says so.
- **Nearly every EEG file:** EDF/EDF+, BDF, GDF, BrainVision (VHDR + VMRK + EEG), EEGLAB
  (SET + FDT), FIF, CNT (Neuroscan), EGI (MFF, RAW), Nihon Kohden (EEG with 21E, PNT, LOG),
  CSV, TXT, NPY and MAT. Files that belong together are matched into one recording.
- **Documents and pictures too:** PDF, PNG, JPG, WEBP, GIF, PPT and PPTX. Their text is
  searched for EEG terms, and EEG lines in a picture are traced into an *approximate*
  signal. A picture holds no volts and no certain clock, so it is labelled as such and
  never yields a firm verdict about death.
- **Every way to add files:** choose, drag and drop, paste, several files or a whole folder.
- **Large recordings:** 10 GB in total. EDF, BDF, GDF, BrainVision, FIF, CNT, EGI and
  large NPY files are read block by block; CSV, TXT, MAT and single-file SET must fit in memory. Up to four hours is scanned without gaps, longer
  recordings are sampled evenly from start to end; a 22-hour recording took about 25 s
  on a desktop computer.
- **Two 10-point readings for everyone:** a medical analysis with measured values,
  and an AI afterlife estimate in everyday words. Scores, wording and the evidence
  behind each item come from the uploaded recording.
- **A neurological impression:** the state found, how strong the evidence is, the
  measurement behind it and other causes to keep in mind. It is not a diagnosis.
- **A film for every recording:** eight chapters drawn live in 3D. The state found
  picks the shapes and chapter titles: a fading brain gets an hourglass and a tunnel,
  a dream gets dunes, a seizure gets a burst. The recording's own wave sculpts the
  scenery and lights the brain. Downloadable as WebM.
- **A living page:** glitter spirals and moving rings that breathe with the
  recording. Touch the brain and an impulse runs through it. Turkish/English,
  dark/light.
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

## Repository Structure

```text
limbo-ghost/
├── .github/workflows/     # CI: lint, tests, coverage
├── data/                  # raw / processed / sample datasets (gitignored)
├── frontend/              # single-page site (WebGL) + in-browser engine worker
├── scripts/               # static site build, training, ONNX export, LSL simulator
├── src/limbo_ghost/
│   ├── backend/           # FastAPI app, report + story, security, streaming
│   ├── data/              # EEG file reader, PhysioNet loaders, LSL generator
│   ├── models/            # DAE, classifier, scenario rules, ONNX export + inference
│   ├── processing/        # filters, entropy, LZC, PLV, band powers, pipeline
│   └── utils/             # config, structured logger, de-identification
├── tests/                 # pytest suite (227 tests, 85% coverage)
├── pyproject.toml         # package build configuration & dependencies
└── README.md
```

## Installation

**Prerequisites**
- Python 3.10+
- A modern browser with WebGL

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
uvicorn limbo_ghost.backend.main:app --host 127.0.0.1 --port 8000

# With API-key auth
$env:LIMBO_API_KEY="change-me"    # PowerShell
export LIMBO_API_KEY=change-me    # bash
uvicorn limbo_ghost.backend.main:app --port 8000
```

Interactive API docs: `http://localhost:8000/docs`.

### Run the dashboard

Start the backend and open `http://localhost:8000/`.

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

## Upload Analysis & Scenario Recognition

| Endpoint | Purpose |
|---|---|
| `POST /api/analyze-upload` | Analyse one file (form fields: `file`, `fs_hint`, `title`, `category`; 10 GB limit) |
| `POST /api/uploads` | Start a chunked upload: `{"files": [{"name", "size"}]}`, 10 GB in total |
| `PUT /api/uploads/{id}/{index}?offset=` | Add a piece (raw body); `GET /api/uploads/{id}` tells where to resume |
| `POST /api/uploads/{id}/analyze` | Analyse the files as one recording; `DELETE /api/uploads/{id}` removes them (automatic after a day) |
| `GET /api/demo/{scenario}` | Analyse a synthetic example (`terminal`, `dream`, `sleep`, `epilepsy`, `anesthesia`, `meditation`, `normal`) |

The recording is scanned in 30-second epochs. Each epoch is judged with readable
rules (`models/scenario.py`): amplitude, the slope of the 1/f background, rhythms
standing above that background, sleep spindles, repetition, and suppression.
A dying pattern is named only if activity fades and does **not** return before the
recording ends. A flat line of exact zeros counts as a disconnected device.

### Checked on real recordings (PhysioNet)

| Recording | Result |
|---|---|
| Sleep-EDF SC4001 (one sleeper, 942 scored epochs, stage N1 left out) | 92.6% agreement: REM 95%, NREM 96%, wake 87% |
| CHB-MIT chb01_03 (1 hour, one seizure at 2996–3036 s) | the seizure epoch found, no false seizure epochs |
| EEGMMIDB S001R01 and S001R02 (awake, eyes open/closed) | both "awake" |
| All four | no false dying pattern |

**Limits:** the thresholds were tuned on these same recordings, so expect lower
agreement on new people and devices. The dying pattern has only been tested on
synthetic signals. REM cannot be confirmed without eye and muscle channels, and
light sleep (N1) is often read as dreaming or waking. Percentages are resemblance scores,
not probabilities. The neurologist, psychiatrist and "language of the soul"
voices are a narrative style, not expert opinions, and nothing here is evidence
of an afterlife. The film is drawn by code, not by a generative video model.

### Build the static site

```bash
python scripts/build_site.py --out site
python -m http.server --directory site 8080
```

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
| Rate limiting | `slowapi`, per client and route (default 120 req/min, `LIMBO_RATE_LIMIT`) |
| Upload safety | 10 GB total checked before reading, free disk checked, pickled NPY refused, names cannot leave the upload folder; browser readers are pinned by SHA-256 |
| Browser headers | `nosniff`, `no-referrer`, no framing; Content-Security-Policy on the static site |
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
- [x] EEG upload, scenario recognition and per-recording film
- [x] Whole-recording scan, clear verdict and server-free live site
- [x] Test suite with 85% coverage
- [ ] Validate scenario recognition on recordings it was not tuned on
- [ ] Training script on real PhysioNet data (docs + instructions)
- [ ] Real LSL acquisition adapter for OpenBCI / BrainVision
- [ ] Signal-recovery benchmark harness (random dropout sweeps)

## License

MIT © LIMBO-GHOST contributors. See [LICENSE](LICENSE).

## Legal Notice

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

---

# Türkçe

## Bu nedir?

Bir EEG kaydı bırak; LIMBO-GHOST beyin dalgalarının neye benzediğini sade bir
dille söylesin: ölüm eşiği, rüya, rüyasız uyku, nöbet, anestezi, meditasyon ya da
sıradan uyanıklık. Sonra o kaydı, içinde Kıvılcım adlı küçük bir ışığın yolculuk
ettiği kısa bir animasyon filmine dönüştürsün.

**Adın anlamı:** Limbo-Ghost, iki dünya veya durum arasında sıkışıp kalmış, ne tam var olan ne de tamamen kaybolmuş belirsiz/hayaletimsi bir varoluş halini ifade eder.
*Limbo* iki kıyı arasındaki eşiktir, ne burası ne ötesi. *Ghost*,
gidenin geride bıraktığı izdir. Proje o eşikte durup sorar: Işık sönerken geriye
yalnızca bir iz mi kalır, yoksa bir yolculuk mu başlar? Cevabı bildiğini söylemez;
izi dikkatle okur.

Kalp durduğunda beyin etkinliği bir anda kesilmez; bazen kısa bir yükselişin
ardından elektriksel sessizliğe doğru söner. Proje bu geçişi ölçer ve kayıtta
böyle bir iz **yoksa** bunu da açıkça söyler.

## Nasıl kullanılır? (kurulum gerekmez)

1. [Canlı siteyi](https://runtime-stranger.github.io/limbo-ghost/) aç.
2. EEG dosyanı sürükle ya da yapay örneklerden birine bas.
3. **Analiz et** düğmesine bas. Önce kararı, sonra iki tane 10 maddelik listeyi oku, ardından filmi izle.

Canlı site, projenin Python kodunu tarayıcının içinde çalıştırır (Pyodide).
Kaydın **hiçbir yere yüklenmez**. İlk analizde motor indirildiği için bir dakika
kadar beklemen gerekebilir; sonrakiler daha hızlıdır.


<table>
<tr>
<td width="44%"><img alt="Kararın göründüğü sonuç ekranı" src="docs/result.jpg" /></td>
<td width="56%"><img alt="Kıvılcım ile film karesi" src="docs/film.jpg" /></td>
</tr>
<tr><td>Önce karar, sonra ölçümler.</td><td>Her kayda ayrı film; yolcusu Kıvılcım.</td></tr>
</table>

## Temel Özellikler

- **Önce net karar:** ölüm süreci izi *var*, *yok* ya da *karar verilemiyor*;
  ardından bulunan hal ve kayıttaki diğer haller.
- **Dosya adına değil sinyale bakan tanıma:** ölüm eşiği (afterlife okuması), rüya
  (REM), rüyasız uyku, nöbet benzeri, anestezi/koma, meditasyon veya uyanıklık.
  Hiçbiri uymuyorsa bunu söyler.
- **Neredeyse her EEG dosyası:** EDF/EDF+, BDF, GDF, BrainVision (VHDR + VMRK + EEG), EEGLAB
  (SET + FDT), FIF, CNT (Neuroscan), EGI (MFF, RAW), Nihon Kohden (EEG ile 21E, PNT, LOG),
  CSV, TXT, NPY ve MAT. Birlikte çalışan dosyalar tek kayıt olarak eşleşir.
- **Belge ve görseller de:** PDF, PNG, JPG, WEBP, GIF, PPT ve PPTX. Metinlerinde EEG
  terimleri aranır, resimdeki EEG çizgileri *yaklaşık* sinyale çevrilir. Resimde gerçek
  gerilim ve kesin süre olmadığı için sonuç böyle etiketlenir ve ölüm hakkında kesin
  karar verilmez.
- **Her yolla ekleme:** seçme, sürükle-bırak, yapıştırma, birden çok dosya ya da klasör.
- **Büyük kayıtlar:** toplam 10 GB. EDF, BDF, GDF, BrainVision, FIF, CNT, EGI ve büyük NPY
  parça parça okunur; CSV, TXT, MAT ve tek dosyalık SET belleğe sığmalıdır. Dört saate kadar olan kayıt boşluksuz, daha
  uzunu baştan sona eşit aralıklarla taranır; 22 saatlik bir kayıt masaüstü
  bilgisayarda yaklaşık 25 saniye sürdü.
- **Herkes için iki tane 10 maddelik okuma:** ölçülmüş değerlerle tıbbi analiz ve
  gündelik dille AI afterlife tahmini. Puanlar, cümleler ve her maddenin dayanağı
  yüklenen kayıttan gelir.
- **Nörolojik izlenim:** bulunan hal, kanıtın gücü, dayandığı ölçüm ve akılda
  tutulacak diğer nedenler. Tanı değildir.
- **Her kayda ayrı film:** canlı çizilen 3D sekiz bölüm. Biçimleri ve bölüm
  adlarını bulunan hal seçer: sönen beyinde kum saati ve tünel, rüyada kum tepeleri,
  nöbette patlama. Manzarayı kaydın kendi dalgası yoğurur, beyni de o aydınlatır.
  WebM olarak indirilebilir.
- **Yaşayan bir sayfa:** kayıtla birlikte nefes alan sim spiralleri ve hareketli
  halkalar. Beyne dokun, içinden bir sinir iletisi geçsin. Türkçe/İngilizce,
  koyu/açık tema.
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

## Depo Yapısı

```text
limbo-ghost/
├── .github/workflows/     # CI: lint, test, kapsama
├── data/                  # ham / işlenmiş / örnek veri kümeleri (gitignore)
├── frontend/              # tek sayfalık site (WebGL) + tarayıcı içi analiz motoru
├── scripts/               # statik site, eğitim, ONNX dışa aktarma, LSL simülatör
├── src/limbo_ghost/
│   ├── backend/           # FastAPI uygulaması, rapor + hikâye, güvenlik, akış
│   ├── data/              # EEG dosya okuyucu, PhysioNet yükleyicileri, LSL üreteci
│   ├── models/            # DAE, sınıflandırıcı, senaryo kuralları, ONNX dışa aktarma + çıkarım
│   ├── processing/        # filtreler, entropi, LZC, PLV, bant güçleri, hat
│   └── utils/             # yapılandırma, yapılandırılmış günlükçü, kimlikten arındırma
├── tests/                 # pytest paketi (227 test, %85 kapsama)
├── pyproject.toml         # paket derleme yapılandırması ve bağımlılıklar
└── README.md
```

## Kurulum

**Ön Gereksinimler**
- Python 3.10+
- WebGL destekleyen güncel bir tarayıcı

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
uvicorn limbo_ghost.backend.main:app --host 127.0.0.1 --port 8000

# API anahtarlı
$env:LIMBO_API_KEY="change-me"    # PowerShell
export LIMBO_API_KEY=change-me    # bash
uvicorn limbo_ghost.backend.main:app --port 8000
```

Etkileşimli API dokümantasyonu: `http://localhost:8000/docs`.

### Paneli çalıştırın

Backend'i başlatıp `http://localhost:8000/` adresini aç.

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

## Dosya Analizi ve Senaryo Tanıma

| Uç nokta | Görevi |
|---|---|
| `POST /api/analyze-upload` | Tek dosya analiz eder (form alanları: `file`, `fs_hint`, `title`, `category`; sınır 10 GB) |
| `POST /api/uploads` | Parçalı yükleme başlatır: `{"files": [{"name", "size"}]}`, toplam 10 GB |
| `PUT /api/uploads/{id}/{index}?offset=` | Parça ekler (ham gövde); `GET /api/uploads/{id}` nereden devam edileceğini söyler |
| `POST /api/uploads/{id}/analyze` | Dosyaları tek kayıt olarak analiz eder; `DELETE /api/uploads/{id}` siler (bir gün sonra kendiliğinden) |
| `GET /api/demo/{scenario}` | Yapay örnek analiz eder (`terminal`, `dream`, `sleep`, `epilepsy`, `anesthesia`, `meditation`, `normal`) |

Kayıt 30 saniyelik bölümler halinde taranır. Her bölüm okunabilir kurallarla
değerlendirilir (`models/scenario.py`): genlik, 1/f arka planının eğimi, bu arka
planın üstüne çıkan ritimler, uyku iğcikleri, tekrar ve sessizleşme. Ölüm süreci
izi, yalnızca etkinlik sönüyor ve kayıt bitene kadar geri **gelmiyorsa** bildirilir.
Tam sıfırlardan oluşan düz çizgi, bağlantısı kopmuş cihaz sayılır.

### Gerçek kayıtlarla sınama (PhysioNet)

| Kayıt | Sonuç |
|---|---|
| Sleep-EDF SC4001 (tek kişi, puanlanmış 942 bölüm, N1 evresi hariç) | %92,6 uyum: REM %95, NREM %96, uyanıklık %87 |
| CHB-MIT chb01_03 (1 saat, 2996–3036. saniyelerde tek nöbet) | nöbet bölümü bulundu, yanlış nöbet bölümü yok |
| EEGMMIDB S001R01 ve S001R02 (uyanık, göz açık/kapalı) | ikisi de "uyanık" |
| Dördü birden | yanlış ölüm süreci izi yok |

**Sınırlar:** eşik değerleri bu kayıtların kendisiyle ayarlandı; yeni kişi ve
cihazlarda uyumun daha düşük olması beklenir. Ölüm süreci izi yalnızca yapay
sinyallerle denendi. REM, göz ve kas kanalları olmadan kesinleştirilemez; hafif
uyku (N1) çoğu zaman rüya ya da uyanıklık olarak okunur. Yüzdeler benzerlik skorudur,
olasılık değildir. Nörolog, psikiyatrist ve "ruhun dili" sesleri bir anlatım
biçimidir, uzman görüşü değildir; buradaki hiçbir şey ölümden sonra yaşamın
kanıtı sayılmaz. Film, üretken bir video modeliyle değil, kodla çizilir.

### Statik siteyi derleme

```bash
python scripts/build_site.py --out site
python -m http.server --directory site 8080
```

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
| Hız sınırlama | `slowapi`, istemci ve uç nokta başına (varsayılan 120 istek/dk, `LIMBO_RATE_LIMIT`) |
| Yükleme güvenliği | okumadan önce denetlenen toplam 10 GB sınırı ve boş disk alanı, pickle içeren NPY reddi, yükleme klasöründen çıkamayan adlar; SHA-256 ile sabitlenmiş tarayıcı okuyucuları |
| Tarayıcı başlıkları | `nosniff`, `no-referrer`, çerçeveleme yasağı; statik sitede Content-Security-Policy |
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
- [x] EEG yükleme, senaryo tanıma ve kayda özel film
- [x] Tüm kaydı tarama, net karar ve sunucusuz canlı site
- [x] %85 kapsamalı test paketi
- [ ] Senaryo tanımayı, ayarında kullanılmayan kayıtlarla doğrulama
- [ ] Gerçek PhysioNet verisinde eğitim betiği (dokümantasyon + talimatlar)
- [ ] OpenBCI / BrainVision için gerçek LSL alım bağdaştırıcısı
- [ ] Sinyal kurtarma kıyaslama aracı (rastgele kesinti taramaları)

## Lisans

MIT © LIMBO-GHOST katkıda bulunanlar. [LICENSE](LICENSE) dosyasına bakın.

## Yasal Uyarı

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
