# Panduan Menjalankan

Struktur: `backend/` (FastAPI, ASR, scoring, data) dan `frontend/` (React + Vite).

## 1. Komponen yang TIDAK ikut di ZIP (harus disiapkan)
| Komponen | Letak | Cara dapat |
|---|---|---|
| Model Vosk `vosk-model-small-en-us-0.15` | `backend/models/asr/` | Unduh dari https://alphacephei.com/vosk/models lalu ekstrak ke folder tersebut |
| Runtime Kaldi + aset akustik | `backend/runtime/` | `python tools/bootstrap_native_runtime.py` (Windows) |
| Audio lengkap `wav16k` (hanya untuk training ulang) | `backend/handoff/wav16k/` | ZIP handoff di Google Drive (tautan ada di `backend/README.md`) |

Tanpa dua komponen pertama, server tetap menyala tetapi `GET /health/ready` melapor "not_ready" dan sesi latihan ditolak dengan pesan jelas.

## 2. Backend
```powershell
cd backend
python -m pip install -e ".[api,api-test]"
python -m uvicorn backend.app:app --reload        # http://localhost:8000
python -m unittest discover -s tests -v           # 69 tes
```
Pengaturan opsional (environment variable): `SPEECH_LEVELS_PATH`, `SPEECH_ASR_MODEL_PATH`, `SPEECH_CALIBRATOR_PATH`, `SPEECH_KALDI_CONFIG_PATH`, `SPEECH_CORS_ORIGINS`, `SPEECH_NORMALIZE_AUDIO` (isi `0` untuk mematikan normalisasi audio).

Catatan: backend menormalkan rekaman dari aplikasi (hilangkan DC offset, hening tepi maksimal 0,5 s, RMS -25 dBFS, peak maksimal -1 dBFS) agar sama dengan data latih.

## 3. Frontend
```powershell
cd frontend
npm install
npm run dev                                        # http://localhost:3000
```
Buka lewat `localhost` atau HTTPS supaya browser mengizinkan mikrofon. Vite meneruskan `/api`, `/health`, dan `/ws` ke `localhost:8000`.

## 4. Alur
Izin mikrofon → pilih kalimat → rekam (transcript live dari Vosk) → Analyze → skor per fonem, kata, dan kalimat.

Detail perubahan frontend: `frontend/CHANGES.md`.
