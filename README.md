<p align="center">
  <img src="Icon%20Logo.png" alt="zeMaster Logo" width="112" />
</p>

<h1 align="center">zeMaster Cam</h1>

<p align="center">
  <strong>Aplikasi Kamera Pro Android berbasis Camera2 API + OpenGL ES 3.0 + OpenCV + LiteRT NPU</strong><br/>
  Dirancang dengan profil hardware otomatis (`DeviceProfile`) untuk <strong>Xiaomi 15T Pro (Dimensity 9400+)</strong> &amp; <strong>Redmi Note 14 Pro 5G (Dimensity 7300-Ultra)</strong>, serta terbuka sebagai <strong>referensi pengembangan kamera Android universal</strong>.
</p>

---

## Ringkasan

**zeMaster** (`com.zeez.zecam`) adalah aplikasi kamera Android ringan tanpa *bloatware* yang ditulis dalam Kotlin murni dengan kontrol langsung atas pipeline **Camera2**, pemrosesan video real-time di **OpenGL ES 3.0**, serta pemrosesan foto multi-frame berbasis **OpenCV**.

Proyek ini dibuat untuk mengatasi keterbatasan kamera bawaan dan kamera pihak ketiga pada perangkat MediaTek flagship — seperti *stutter* saat berpindah lensa, highlight matahari yang mudah *clipping*, *ghosting* pada foto HDR bergerak, dan ketiadaan stabilisasi pada *dual physical streams* — sekaligus mendokumentasikan arsitektur serta *workaround* HAL agar mudah diadaptasi ke berbagai HP Android lain.

---

## Fitur Utama

### Mode Foto
- **Dimensity 9400+ NPU AI Zoom & Photo Quality Engine (`NpuPhotoEnhancer`, toggle `AI`):**
  - Menjalankan **Real-ESRGAN-General-x4v3 W8A8** (`real_esrgan_general_x4v3_w8a8.tflite`, 76/76 op 100% terdelegasi dalam 1 partisi pada **MediaTek APU 890 NPU `NNAPI:mtk-neuron_shim`**, cached load ~185 ms) dengan fallback otomatis ke `mtk-mdla_shim` → `GPU Delegate` → `CPU XNNPACK` untuk kompatibilitas universal.
  - **Sensor-Crop AI Zoom (`35mm / 1.5×`, `50mm / 2.2×`, `70mm / 3×`, `6×–20×`):** Pemrosesan *tiled* `4×` ber-overlap Hann-cosine bebas *seam* dengan fusi luminansi terbatasi *anti-ringing* agar hasil crop digital tidak pecah, tidak ber-halo, dan tetap akurat dengan LUT Fuji/Leica.
  - **Perbaikan Cacat Foto & Noise ISO-Adaptif:** Hardware ISP `xiaomi.depurple.enabled` + `xiaomi.insensorzoom.disable=0`, pembersih *purple fringe* optik, bilateral denoise chroma setengah resolusi, edge-gated luma denoise adaptif ISO, serta *micro-clarity* seimbang.
- **Full-Sensor Capture (JPEG + RAW DNG):** Resolusi penuh sensor (`4096×3072` pada Xiaomi 15T Pro) lengkap dengan *lens shading map* agar file DNG tidak vignetting, plus penyalinan EXIF penuh.
- **Kontrol Manual Pro:** ISO, Shutter Speed, Exposure Compensation (EV), White Balance (Kelvin dengan matriks kalibrasi warna), Manual Focus (Diopter), Noise Reduction (Auto/Off/Fast/HQ adaptif terhadap ISO), dan Sharpening/Edge Mode.
- **Bracketed HDR & HDR+ Anti-Ghosting (Multi-Resolusi Cepat ~1.9 detik + Background Merge):**
  - `HDR` (*Natural*): bracket 3 frame `-4.5 / -2.0 / 0 EV` untuk penyelamatan highlight ekstrim (langit, jendela, matahari) sambil menjaga karakter bayangan alami.
  - `HDR+` (*Bright*): bracket 3 frame `-4.0 / 0 / +2.0 EV` untuk mengangkat detail shadow gelap.
  - **Empirical-BTF Deghosting + Multi-Res Mertens + 16-bit NEON Detail Transfer:** Penjajaran MTB `0.25×`, deghosting CDF histogram + Mertens Fusion di `0.5×`, lalu transfer detail tajam penuh 12.5MP (`Level-0 Laplacian` dari EV0) dalam 4 stripe paralel `CV_16SC3`. Tombol rana langsung terbuka dalam ~150 ms sementara merge & simpan berjalan di background.
  - Hanya menyimpan **1 file hasil HDR** bersih ke galeri (`Pictures/zeMaster`).
- **MFNR (Multi-Frame Noise Reduction):** Mengambil 6 frame beruntun dengan ISP NR/sharpening dimatikan lalu menggabungkannya dengan registrasi OpenCV untuk foto low-light yang tajam dan minim noise.

### Mode Video
- **3 Mode Video Belakang (`1920×1080` HEVC optimal):**
  1. **`0.6–1×` (Dual-Lens 30fps):** Streaming 2 sensor fisik (Ultra-Wide + Main) bersamaan di GPU untuk zoom mulus tanpa jeda pindah lensa.
  2. **`1–5×` (Dual-Lens 30fps):** Streaming 2 sensor fisik (Main + Periscope Tele 5×) bersamaan dengan kalibrasi skala optik otomatis dan penguncian *optical center* ke lensa `1×`.
  3. **`HDR 60p` (Single-Lens Main `1×–4×`, 60fps):** 1080p 60fps mulus dengan **Hardware `PREVIEW_STABILIZATION` EIS** bawaan ISP + **GPU Smart HDR 60fps** (shader TNR 5-tap cepat).
- **Real-Time GPU Smart HDR + Temporal NR + Face-Aware Relighting:**
  - **Closed-loop ETTR (Expose To The Right):** Membaca histogram 96×160 secara asinkron di luar GL thread dan menurunkan exposure sensor secara halus (hingga `-2.35 EV` pada matahari langsung di ISO rendah) untuk mencegah highlight putih polos.
  - **Log-Space Local Tone Mapping (`localSmartHdr`):** Menggunakan *local illumination map* 4-pass (`64×112`) dan interpolasi gain di ruang EV stop (`shadowStops → midStops → hiStops`) agar bayangan terangkat bersih sementara langit & matahari tetap terkompresi natural.
  - **Variance-Clamped Temporal + Bilateral NR:** Mereduksi noise warna di shadow tanpa *ghosting* pada objek bergerak.
  - **Hardware Face Detection Relighting:** Menggunakan `STATISTICS_FACE_DETECT_MODE` dari ISP untuk memberi *fill light* lembut dan menjaga warna kulit natural pada subjek manusia.
- **Real-Time Balanced Video Denoise & Detail Reconstruction (toggle `AI`):**
  - Shader 5-tap *Noise-Gated RCAS* + *edge-preserving shadow chroma/luma denoise* yang berjalan langsung di pass blit (biaya < 0.35 ms, terkunci 30/60fps) di mode **SDR maupun HDR** — otomatis mengkompensasi kelembutan saat *digital crop* (`1.5×–4.5×` & `6×–10×`) sambil menjaga area flat/shadow bebas noise dan batas *overshoot* ketat agar detail selalu **seimbang** (tidak *over-detail* dan tidak *minim detail*).
- **360° Horizon Lock Khusus Lensa `1×` (`HLOCK`):**
  - Otomatis mengunci ke jalur *single-stream* `1×` dengan **Hardware `PREVIEW_STABILIZATION` EIS** (OIS otomatis dimatikan saat EIS aktif mengikuti arsitektur kamera bawaan Xiaomi agar OIS tidak melawan EIS) dipadukan dengan **3D Quaternion Gyro + Gravity** untuk mengunci horizon 360° tanpa sudut hitam.
- **400 Hz 3D Unit Quaternion SLERP + Per-Scanline Perspective Homography EIS (`GyroStabilizer`):** Stabilisasi kalibrasi optik real-time (0 ms GPU readback) untuk mode dual-lens `0.6–10×` 30fps.

### Antarmuka (UI)
- **Header Minimalis:** Hanya tombol cepat (`RAW` / Mode Video · `EIS` · `HLOCK` di kiri; `GRID` · `HDR` di kanan).
- **Grid Komposisi (`GridOverlayView`):** `OFF` → **`3×3`** (*Rule of Thirds*) → **`4×4`** → **`PHI`** (*Golden Ratio* 38.2% / 61.8%), otomatis mengikuti rasio persis viewfinder (`4:3` foto / `9:16` video).
- **Tata Letak Ergonomis:** Thumbnail galeri di kiri tombol rana, tombol pindah kamera depan/belakang di kanan tombol rana, switcher `FOTO | VIDEO` di bawah rana, dan *zoom dial* dengan *haptic tick*.
- **Adaptive Vector Icon:** Icon adaptif `mipmap-anydpi-v26` presisi vektor + dukungan ikon monokrom Material You.

---

## Arsitektur & Cara Kerja

```text
                         ┌─────────────────────────────────────┐
                         │         CameraController            │
                         │  (Camera2, AE/AWB/AF, OIS/EIS, FD)  │
                         └──────────┬──────────────┬───────────┘
                                    │              │
                     Foto (JPEG/RAW)│              │ Video (SurfaceTexture / OES)
                                    ▼              ▼
                     ┌──────────────────┐  ┌──────────────────────────────────────┐
                     │ HdrMerger (BTF   │  │     DualZoomPipeline (GLES 3.0)      │
                     │ Deghost+Mertens) │  │  Pass 0: OES → Upright (highp FP32)  │
                     │ MultiFrameDenoise│  │  Pass 1: Dual-Lens Composite + Blend │
                     │ ImageSaver +EXIF │  │  Pass 2a: Bilateral + Clamped TNR    │
                     └──────────────────┘  │  Pass 2b: 4-Pass 64×112 Illum Map    │
                                           │  Pass 3: Log-Space Smart HDR +       │
                                           │          Gyro Rolling-Shutter EIS /  │
                                           │          360° Horizon Lock           │
                                           └──────────┬──────────────┬────────────┘
                                                      ▼              ▼
                                             TextureView Preview  MediaRecorder (HEVC)
```

### Struktur Modul Utama
| File | Peran |
|---|---|
| `app/src/main/java/com/zeez/zecam/MainActivity.kt` | Orkestrasi UI, lifecycle kamera, pemilihan mode (`0.6–1×`, `1–5×`, `HDR 60p`, `HLOCK`), foto HDR/MFNR, dan galeri |
| `app/src/main/java/com/zeez/zecam/ai/NpuPhotoEnhancer.kt` | Mesin AI Zoom & peningkatan kualitas foto berbasis LiteRT (`Real-ESRGAN-General-x4v3 W8A8`) pada NPU MediaTek Dimensity 9400+ (`mtk-neuron_shim`), depurple optik, & denoise adaptif ISO |
| `app/src/main/java/com/zeez/zecam/camera/DeviceProfile.kt` | Deteksi profil perangkat otomatis (`XIAOMI_15T_PRO`, `REDMI_NOTE_14_PRO_5G`, `UNIVERSAL`) sehingga 1 APK berjalan optimal di tiap chipset |
| `app/src/main/java/com/zeez/zecam/camera/CameraController.kt` | Abstraksi Camera2 (logical, physical, dual-physical, single-stream 60fps, MediaTek HFPS 60fps & Hardware ISP 3DNR), kontrol manual, face detection, dan ETTR offset |
| `app/src/main/java/com/zeez/zecam/camera/Lens.kt` | Penemuan lensa otomatis dari `physicalCameraIds` dan penghitungan focal length ekuivalen 35 mm |
| `app/src/main/java/com/zeez/zecam/camera/VideoRecorder.kt` | Encoder HEVC persisten (`MediaCodec.createPersistentInputSurface`) 1080p ~14 Mbps (30p) / ~20 Mbps (60p) + AAC 48 kHz |
| `app/src/main/java/com/zeez/zecam/gl/DualZoomPipeline.kt` | Pipeline OpenGL ES 3.0 (`highp float`) untuk dual-lens blending, kalibrasi skala optik, TNR, Local Smart HDR, dan output encoder |
| `app/src/main/java/com/zeez/zecam/gl/GyroStabilizer.kt` | Ring buffer IMU 200 Hz (`TYPE_GYROSCOPE` + `TYPE_GRAVITY`), filter band-pass ramah-OIS, sinkronisasi timestamp eksposur, dan Horizon Lock 360° |
| `app/src/main/java/com/zeez/zecam/gl/LensBlendPipeline.kt` | Fallback single-camera GPU pipeline dengan crossfade saat HAL berpindah lensa |
| `app/src/main/java/com/zeez/zecam/hdr/HdrMerger.kt` | Penjajaran `AlignMTB` + deghosting per-piksel Empirical BTF + *Mertens Exposure Fusion* |
| `app/src/main/java/com/zeez/zecam/hdr/MultiFrameDenoise.kt` | Penumpukan 6 frame low-light anti-ghosting |
| `app/src/main/java/com/zeez/zecam/ui/GridOverlayView.kt` | Overlay garis komposisi `3×3`, `4×4`, dan `PHI` (Golden Ratio) |
| `app/src/main/java/com/zeez/zecam/ui/ZoomControl.kt` | Kontrol zoom pinch/dial/preset dengan kurva logaritmik halus (`PathInterpolator`) |

### Cara Kerja Detail Pipeline Video
1. **Penjajaran & Kalibrasi Skala Dual-Lens:**
   - Pada awal sesi pasangan lensa, `measureAlignment()` menangkap salinan kecil `96×160` dari kedua lensa di luar GL thread (`alignExecutor`), melakukan *scale sweep* untuk menemukan rasio pembesaran optik aktual (`scaleFix`, mis. `1.03×` pada Xiaomi 15T Pro), dan menghitung *sub-pixel translation* via `Imgproc.phaseCorrelate`.
   - Lensa `1×` dijadikan jangkar pusat tetap `(0, 0)`, sedangkan `0.6×` atau `5×` digeser dan disamakan skalanya ke `1×`. Begitu zoom masuk ke `5×`, nilai alignment dikunci (*freeze*) agar gambar tele `5×` tidak pernah berdenyut (*kedut-kedut*).
   - Transisi crossfade menggunakan jendela lebar (`0.78×–1.0×` untuk UW→Main, `3.6×–5.0×` untuk Main→Tele) dengan *edge feathering* lembut dan pencocokan warna/exposure dua arah (`uWideGain` & `uTeleGain`).
2. **Presisi Shader `highp float`:**
   - Seluruh shader menggunakan `precision highp float;` (FP32 24-bit) alih-alih `mediump` (FP16 10-bit) untuk mencegah kuantisasi koordinat UV yang menimbulkan garis tepi bergerigi (*aliasing*) pada resolusi tinggi.
3. **Stabilisasi & Horizon Lock:**
   - Sensor IMU berjalan pada **200 Hz (`5000 µs`)** — batas laju maksimum Android 12+ tanpa memerlukan permission `HIGH_SAMPLING_RATE_SENSORS`.
   - Setiap frame video mencari orientasi gyro tepat pada waktu eksposur awal dan akhir baris baca sensor (`readoutNs`) dari ring buffer 64-slot untuk mengkompensasi jeda pipeline ISP (~30 ms) dan *rolling shutter*.
   - Pada mode **`1× 60p`** dan **`HLOCK`**, kamera memakai jalur *single-stream* sehingga **Hardware `PREVIEW_STABILIZATION` EIS** bawaan ISP aktif penuh (tanpa efek *jelly*), dan GPU cukup menerapkan rotasi roll 360° yang halus di atasnya.

---

## Konfigurasi & Temuan Hardware: Xiaomi 15T Pro

Pengujian dan kalibrasi penuh dilakukan langsung pada perangkat fisik berikut:
- **Model:** Xiaomi 15T Pro (`2506BPN68G` / `klimt_global`)
- **SoC / GPU:** MediaTek Dimensity 9400+ / ARM Immortalis-G925 MC12
- **Android / API:** Android 15+ (`minSdk 26`, `compileSdk 36`, `targetSdk 36`, `arm64-v8a`)

### Peta ID Kamera Fisik (`dumpsys media.camera`)
| Camera ID | Tipe | Lensa / Peran | OIS | 60fps (Camera2) | Catatan |
|---|---|---|---|---|---|
| `0` | Logical Back | Multi-cam (`2`, `3`, `4`) | Ya | `1920×1080`, `1280×720` | Mendukung `PREVIEW_STABILIZATION`, Face Detection, dual physical stream |
| `1` | Front | Kamera Depan | Tidak | 30fps | Maks 16:9 di-cap ke `1920×1080` untuk video optimal |
| `2` | Physical (`0`) | Main `1×` (~23–24mm) | Ya | Ya (via `0`) | Jangkar pusat (*optical center*) untuk semua transisi |
| `3` | Physical (`0`) | Ultra-Wide `0.6×` | Tidak | 30fps saja | Tidak mendukung hardware OIS & VHDR |
| `4` | Physical (`0`) | Periscope Tele `5×` | Ya | 30fps saja | Mendorong zoom ke `5×` pada `Device 0` @ 60fps menyebabkan HAL abort |
| `5` | Vendor Logical | Xiaomi Video (`0x8004`) | Ya | Ya (1080p60) | Mendukung vendor EIS `eismode`+`previeweis`, namun tidak dipakai di mode GPU HDR 60p karena `Device 0` lebih bersih |

### Aturan & Workaround Penting MediaTek HAL (Terverifikasi di Perangkat)
1. **Maksimal 2 sensor fisik aktif bersamaan:** Setiap kamera fisik melaporkan `Resource cost: 100` (tidak bisa membuka 2 `CameraDevice` terpisah), dan meminta 3 stream fisik sekaligus di `Device 0` membuat `camerahalserver` crash. Solusinya adalah pasangan 2 lensa yang dipilih pengguna (`0.6–1×` atau `1–5×`).
2. **Tidak ada EV terpisah per kamera fisik:** `availablePhysicalCameraRequestKeys` hanya mengekspos `[hintForIspTuning, singleYuvNr, dozipwithbss]` (tanpa `CONTROL_AE_EXPOSURE_COMPENSATION`). Karena itu HDR video dilakukan dengan *closed-loop ETTR* + *GPU Local Smart HDR*.
3. **Jeda wajib saat berpindah tipe sesi (~300–380 ms):** Membuka sesi *dual physical stream* langsung (`0 ms`) setelah menutup sesi foto logis atau pasangan lensa lain membuat HAL MediaTek menolak konfigurasi. `MainActivity` dan `CameraController` memberi jeda singkat (`PHOTO_TO_VIDEO_REST_MS = 380 ms` / `DUAL_PAIR_SWITCH_PAUSE_MS = 300 ms`) di balik *blurred transition cover*.
4. **Konsistensi `sessionParameters` wajib 100%:** Pada sesi *dual physical stream*, `CONTROL_ZOOM_RATIO` wajib bernilai `1.0f` baik di `sessionParameters` maupun di setiap `CaptureRequest` berulang. Ketidakcocokan memicu rekonfigurasi HAL dan abort.
5. **Hindari vendor tag `SessionParamhdrMode` / `videoAinrModes` di 60fps:** Mengirim tag vendor MediaTek `com.mediatek.hdrfeature.SessionParamhdrMode = 3` dan `videoAinrModes = 1` pada target `[60, 60]` fps menyebabkan `camerahalserver` crash (`Camera error code 4`), dan pada dual stream `vhdrResult` selalu `0`. Video HDR ditangani 100% stabil di GPU pipeline.
6. **Hardware EIS tidak aktif di dual physical stream:** `CONTROL_VIDEO_STABILIZATION_MODE` diabaikan/tidak berlaku untuk physical stream. Oleh karena itu:
   - Mode `1× 60p` dan `HLOCK` memakai *single-stream* `Device 0` dengan **`CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION`** (zoom dikunci `1×–4×` agar tidak pernah memicu transisi ke UW/Tele 30fps).
   - Mode `0.6–1×` dan `1–5×` memakai **OIS-Safe Band-Pass Gyro EIS + Rolling-Shutter Dewarp** di GPU.

---

## Konfigurasi & Temuan Hardware: Redmi Note 14 Pro 5G

Profil kedua (`DeviceProfile.Id.REDMI_NOTE_14_PRO_5G`) terdeteksi otomatis via `malachite` / `24090RA29G` / `mt6878` dan terverifikasi langsung di perangkat fisik:
- **Model:** Redmi Note 14 Pro 5G (`24090RA29G` / `malachite_global`, 8 GB RAM)
- **SoC / GPU:** MediaTek Dimensity 7300-Ultra (`mt6878`) / ARM Mali-G615 MC2 (2 core)
- **Sensor IMU:** Bosch `bmi260_gyro` + `gravity` @ 200 Hz

### Peta ID Kamera Fisik (`dumpsys media.camera`)
| Camera ID | Tipe | Lensa / Peran | Resolusi | OIS / EIS | Catatan & Tuning zeMaster |
|---|---|---|---|---|---|
| `0` | Public Back | Main `1×` (~23mm, f/1.65) | `4080×3060` (12.5MP) | OIS + HW EIS `[0, 1]` | `aeAvailableTargetFpsRanges` mentok 30fps, tetapi mendukung **MediaTek HFPS 60fps** (`com.mediatek.streamingfeature.hfpsMode = [1]`) + **Hardware ISP 3DNR** (`com.mediatek.nrfeature.3dnrmode = [1]`). Di-tuning ke **`1280×720 @ 60fps`** (~59 fps terkunci mulus) agar P2 ISP & Mali-G615 tidak throttle. |
| `1` | Public Front | Kamera Depan (f/2.2) | `2592×1944` | HW EIS `[0, 1]` | `1920×1080 @ 30fps` + Hardware 3DNR. |
| `2` | Hidden Back | Ultra-Wide `0.7×` (~15.5mm, f/2.2) | `3280×2464` (8MP) | Tidak ada OIS | Tersembunyi dari `getCameraIdList()`, dibuka langsung via `extraBackCameraIds = ["2"]`. **PENTING:** meminta `CONTROL_VIDEO_STABILIZATION_MODE_ON` membuat HAL Xiaomi abort (`fwkOpMode:0x9200, roleId:21`) — `noHwEisCameraIds = setOf("2")` otomatis mengalihkan stabilisasi `0.7×` ke **200 Hz Gyro EIS** terkalibrasi `0.7×`. |
| `3` | Public Back | Macro 2 MP (f/2.4) | `1600×1200` | Tidak | Difilter otomatis oleh `minAuxSensorWidth = 2400`. |

### Optimasi Khusus Dimensity 7300-Ultra & Mali-G615 MC2
1. **Zero-Copy Direct-OES Single-Pass HDR (`BLIT_OES_HDR_FRAGMENT`):** Menghapus total 2 pass full-res FBO (`OesCopy` + GPU `HDR_TNR`) dan menyerahkan temporal NR ke silikon **MediaTek ISP 3DNR (`3dnrmode = [1]`)** dengan beban GPU 0%. Shader memakai hybrid `highp` UV (nol aliasing) + `mediump` FP16 RGB (2× throughput ALU Mali Valhall).
2. **Nol GPU→CPU Readback Stall:** Driver Mali Android 16 mengalami freeze ~70 ms pada `glReadPixels`/`glMapBufferRange`. Mode Direct-OES menghitung ETTR & kurva tone langsung dari metadata AE hardware MediaTek (`ISO` + `exposureNs`) dengan **0.00 ms stall**.
3. **VSync-Free Encode-First:** `eglSwapInterval(0)` + rendering encoder lebih dulu sebelum preview (viewfinder 30 Hz saat rekam 60fps) mengunci `c2.mtk.hevc.encoder` di **~295 frame / 5 detik (~59 fps)** tanpa penurunan FPS berkala.
4. **360° Horizon Lock (`HLOCK`):** Didukung penuh pada lensa `1×` (Bosch Gyro + Gravity 200 Hz + Hardware OIS/EIS).

---

## Panduan Pengembangan Universal HP Android (Referensi Porting)

Meskipun di-tuning untuk Xiaomi 15T Pro, inti arsitektur **zeMaster** dirancang modular dan bergantung pada API standar Android (`Camera2`, `OpenGL ES 3.0`, `SensorManager`, `MediaRecorder`) sehingga dapat dijadikan **referensi langsung** untuk mengembangkan aplikasi kamera pada HP Android lain (Qualcomm Snapdragon, MediaTek Dimensity seri menengah seperti Dimensity 7300-Ultra, Samsung Exynos, maupun Google Tensor).

### 1. Komponen yang 100% Universal (Langsung Jalan di Hampir Semua HP)
- `Lens.kt` — Otomatis mendeteksi seluruh lensa belakang (`UW`, `Main`, `Tele`) dan depan dari `CameraCharacteristics` tanpa hardcode ID lensa.
- `ManualControlsPanel.kt`, `ControlScales.kt`, `WhiteBalance.kt`, `GridOverlayView.kt`, `ZoomControl.kt` — Otomatis menyesuaikan rentang ISO, shutter, EV, fokus, dan zoom berdasarkan `CameraCapabilities` perangkat target.
- `HdrMerger.kt` & `MultiFrameDenoise.kt` — Pemrosesan OpenCV murni yang bekerja di semua perangkat `arm64-v8a` dengan dukungan manual exposure (`CONTROL_AE_MODE_OFF`).
- `DualZoomPipeline.kt` (bagian Smart HDR, TNR, Illumination Map, Face Relighting, dan `GyroStabilizer.kt`) — Murni OpenGL ES 3.0 + Android Sensor API standar.

### 2. Hal yang Perlu Dicek Saat Porting ke HP Android Lain
Gunakan perintah berikut lewat ADB untuk memetakan kemampuan hardware perangkat target sebelum menyetel konfigurasi:

```bash
adb shell dumpsys media.camera > camera_dump.txt
```

Periksa parameter kunci berikut pada perangkat target:
1. **Dukungan Dual Physical Streams:**
   - Cek `REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA` dan apakah HAL mengizinkan 2 `OutputConfiguration.setPhysicalCameraId(...)` aktif bersamaan.
   - Jika HP kelas menengah (mis. chipset dengan ISP lebih ringan seperti **Dimensity 7300-Ultra** / Snapdragon seri 7) menolak dual physical stream atau terasa berat, aplikasi **otomatis jatuh ke `LensBlendPipeline`** (single stream) — atau nonaktifkan `DUAL_ZOOM_ENABLED = false` di `MainActivity.kt` untuk mode super ringan.
2. **Batas Resolusi & FPS (`availableMinFrameDurations` & `aeAvailableTargetFpsRanges`):**
   - Cek resolusi 16:9 apa saja yang mendukung `16666666 ns` (60fps) dan `33333333 ns` (30fps).
   - Cek batas `SINGLE_60_MAX_ZOOM` agar zoom digital pada mode 60fps tidak menyentuh titik pindah ke lensa tele (mis. jika tele perangkat ada di `3×`, ubah batas `SINGLE_60_MAX_ZOOM` menjadi `2.9f`).
3. **Orientasi Rolling Shutter & FOV Gyro (`GyroStabilizer.kt`):**
   - Sesuaikan `FOV_X_1X_RAD` / `FOV_Y_1X_RAD` jika focal length lensa utama berbeda jauh dari 24 mm, dan cek `SENSOR_ORIENTATION` (umumnya `90°` pada kamera belakang).
4. **Dukungan `PREVIEW_STABILIZATION` & OIS:**
   - `CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION` memerlukan Android 13+ (API 33) dan dukungan HAL; `CameraController` sudah memiliki fallback otomatis ke `CONTROL_VIDEO_STABILIZATION_MODE_ON`.
5. **Beban GPU (Untuk HP Kelas Menengah / Versi Ringan):**
   - Di `DualZoomPipeline.kt`, untuk GPU kelas menengah (mis. Mali-G615 MC2 pada Dimensity 7300-Ultra), set `fastTnrMode = true` bahkan pada 30fps (menggunakan 5-tap cross bilateral alih-alih 9-tap 3×3) atau matikan TNR pada mode SDR untuk menjaga suhu tetap dingin dan baterai awet.
6. **ABI Native (`app/build.gradle.kts`):**
   - Saat ini `abiFilters += "arm64-v8a"` demi ukuran APK yang ramping. Tambahkan `"armeabi-v7a"` hanya jika menargetkan perangkat 32-bit lama.

---

## Cara Build & Install

### Prasyarat
- Android Studio / JDK 17
- Android SDK Platform 36 (`compileSdk = 36`, `minSdk = 26`)
- Perangkat Android `arm64-v8a` dengan USB Debugging aktif

### Perintah Build
```bash
# Build Debug APK & jalankan Android Lint
./gradlew assembleDebug lintDebug

# Build Release APK (siapkan signing config jika untuk distribusi)
./gradlew assembleRelease

# Install ke perangkat via ADB
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

---

## Lisensi & Catatan Pengembangan

Proyek ini dikembangkan oleh **zeMaster / myZeez** sebagai eksperimen kamera pro Camera2 + OpenGL ES 3.0 + OpenCV. Silakan fork, pelajari, atau jadikan referensi untuk pengembangan aplikasi kamera Android pada berbagai chipset dan perangkat.
