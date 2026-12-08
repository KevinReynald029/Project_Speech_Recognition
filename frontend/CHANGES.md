# Integrasi frontend ↔ backend

## Yang berubah
| File | Perubahan |
|---|---|
| `src/utils/pcmRecorder.ts` (baru) | Rekam mic lewat AudioWorklet → downsample ke 16 kHz → PCM16 mono, chunk 100 ms. Menggantikan MediaRecorder (webm) yang ditolak backend. Juga membuat WAV untuk playback. |
| `src/services/practiceSocket.ts` (baru) | Klien WebSocket `/ws/practice/{id}`: start, kirim audio (antre kalau socket belum siap), finish, terima transcript dan hasil skor, kode error. |
| `src/services/api.ts` | Ambil level dan kalimat dari `/api/v1/levels`. Adapter hasil backend → tampilan. **Semua skor palsu dan fallback `/api/assess` dihapus.** |
| `src/data/phonemes.ts` (baru) | IPA, tips, posisi lidah/bibir, dan voicing untuk 39 fonem ARPAbet. |
| `src/App.tsx` | Alur baru: rekam → stream → transcript live dari Vosk backend → skor dari backend. Web Speech API dibuang. |
| `PracticeSection`, `ResultSection`, `SentenceOptionPage`, `MicrophonePermissionPage` | Banner error, catatan "skor = estimasi", loading dan "Show more" untuk 4.947 kalimat, izin mic tidak lagi diabaikan kalau ditolak. |
| `vite.config.ts` | Proxy `/api`, `/health`, `/ws` ke `localhost:8000`. |
| `package.json`, `metadata.json`, `.env.example` | Hapus sisa template (`@google/genai`, express, dotenv, Gemini). |
| `src/data/sentences.ts` | Dihapus (9 kalimat dengan skor tulisan tangan). |

## Cara jalan
```powershell
# terminal 1 (folder backend)
python -m uvicorn backend.app:app --reload
# terminal 2 (folder frontend)
npm install
npm run dev     # http://localhost:3000
```
Pakai `localhost` atau HTTPS, kalau tidak browser memblokir mikrofon.

## Aturan status
- Fonem "incorrect" = `needs_practice` dari backend (skor < 80,5); "good" = 80,5-90; "excellent" ≥ 90.
- Status kata = status fonem terlemahnya.

## Sudah dites
- `tsc --noEmit` dan `vite build` lolos.
- Klien WebSocket dites ke `backend/app.py` asli (ASR dan scorer diganti tiruan): 4.947 kalimat termuat, antrean audio sebelum socket siap, transcript, hasil → adapter, `exercise_not_found`, `no_audio`, cancel, server mati.
- Logika downsample worklet dites di Node untuk 48k/44,1k/16k (frekuensi dan panjang benar).

## Belum dites (perlu dicoba tim)
- Mic dan AudioWorklet di browser sungguhan (Chrome/Edge/Firefox/Safari, HP).
- Dengan model Vosk dan runtime Kaldi asli (tidak ada di zip).
- Latency end-to-end.

## Masalah terbuka (di luar frontend)
1. WER Vosk small 50,7%, jadi transcript live sering salah dan bisa membingungkan user.
2. Akurasi skor fonem masih terbatas (F1 deteksi 0,34); UI sudah memberi catatan bahwa skor adalah estimasi.
3. Komponen lama `OverallScore`, `FeedbackCard`, `PhonemeAnalysis`, `WordAnalysis` tidak dipakai dan masih berisi teks statis.

(Normalisasi loudness backend, yang sebelumnya terbuka di sini, sudah ditambahkan: lihat `backend/phoneme_scoring/preprocess.py`.)
