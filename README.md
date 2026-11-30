# ParaSight Backend (FastAPI + Keras + Grad-CAM + Multi-Cell Smear)

## Struktur
```
ParaSight_api/
├── app/
│   ├── main.py                # entry point, lifespan, CORS, pembatasan thread TF
│   ├── config.py              # settings (env var)
│   ├── schemas.py             # response model Pydantic (single & smear)
│   ├── errors.py              # AppError
│   ├── gradcam.py             # Grad-CAM ter-cache & batching
│   ├── api/routes.py          # GET /, GET /health & POST /predict
│   └── services/
│       ├── image_utils.py     # validasi & decode gambar
│       ├── segmentation.py    # segmentasi multi-sel (Otsu + Distance Transform + Watershed)
│       ├── annotation.py      # gambar bounding box bernomor pada citra apusan
│       └── inference.py       # prediksi single & multi-sel + Grad-CAM batch
├── models/malaria_model.keras
├── Dockerfile                 # siap deploy ke Render.com / container cloud
├── requirements.txt
├── .python-version            # Python 3.11 (kompatibel penuh dengan TensorFlow CPU)
└── .env.example
```

## Menjalankan Lokal di Windows (PowerShell)
> Gunakan **Python 3.10 – 3.12** (disarankan **Python 3.11**).

```powershell
cd ParaSight_api
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1      # jika diblokir: Set-ExecutionPolicy -Scope Process RemoteSigned
pip install -r requirements.txt

copy .env.example .env
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Dokumentasi interaktif Swagger: `http://localhost:8000/docs`

## Deploy Gratis ke Render (`render.com`)
1. Buka `render.com` -> klik **New +** -> pilih **Web Service**.
2. Hubungkan repositori `ParaSight_api` dari GitHub kamu:
   - **Language / Runtime:** pilih **Docker**
   - **Instance Type:** pilih **Free**
3. Klik **Deploy Web Service**. Render otomatis membaca `Dockerfile` dan menjalankan server pada `${PORT}` yang disediakan.
4. Setelah aktif, uji endpoint melalui `<url-render-kamu>.onrender.com/docs`.

## Contoh Request
```bash
# Cek status backend & model
curl http://localhost:8000/health

# Mode sel tunggal (default: mode=single)
curl -X POST http://localhost:8000/predict -F "file=@sel.png;type=image/png" -F "mode=single"

# Mode apusan darah multi-sel (mode=smear)
curl -X POST http://localhost:8000/predict -F "file=@apusan.jpg;type=image/jpeg" -F "mode=smear"
```

## Kode Error
| Status | code | Penyebab |
|---|---|---|
| 400 | INVALID_IMAGE / EMPTY_FILE / IMAGE_TOO_SMALL / INVALID_MODE | File rusak, kosong, terlalu kecil, atau nilai `mode` salah |
| 413 | FILE_TOO_LARGE | Melebihi batas ukuran (`MAX_UPLOAD_MB`) |
| 415 | UNSUPPORTED_MEDIA_TYPE / UNSUPPORTED_EXTENSION | MIME/ekstensi/isi file tidak valid |
| 422 | VALIDATION_ERROR | Field `file` tidak ada |
| 500 | INFERENCE_FAILED / SEGMENTATION_FAILED / INTERNAL_ERROR | Kesalahan server |
| 503 | MODEL_NOT_READY | Model gagal dimuat |
