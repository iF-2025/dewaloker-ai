# Dewaloker AI

Starter layanan AI dengan Python 3.12, FastAPI, Pydantic Settings, Uvicorn, dan HTTPX. Struktur src terpisah menjadi API, schema, konfigurasi, logging, dan application lifecycle. Belum ada model, provider AI, inference, embedding, atau proses pemeringkatan lowongan.

## Menjalankan

Siapkan Python 3.12 dan uv.

```sh
uv sync --frozen --dev
cp .env.example .env
uv run uvicorn dewaloker_ai.main:app --reload --host 127.0.0.1 --port 8000
```

Dokumentasi interaktif tersedia di http://localhost:8000/docs dan schema di /openapi.json. Keduanya dinonaktifkan pada APP_ENV=production. .python-version menetapkan seri Python pengembangan; uv.lock menyimpan versi dependency termasuk dependency development.

## Endpoint

| Endpoint | Fungsi |
| --- | --- |
| GET /health/live | Menunjukkan proses service aktif |
| GET /health/ready | Menunjukkan server starter siap menerima request |
| GET /api/v1/capabilities | Menyatakan model_configured=false dan features kosong |

Health check tidak menyatakan kesiapan model yang belum dipasang. Endpoint capabilities disediakan agar frontend dan backend tidak menganggap fitur AI sudah tersedia. Tambahkan resource model dan pemeriksaannya pada lifespan ketika kebutuhan inferensi telah ditentukan.

## Konfigurasi

APP_ENV menerima development, test, dan production. LOG_LEVEL mengatur logger service. CORS_ORIGINS berupa array JSON dan default kosong karena AI dipanggil oleh backend, bukan langsung oleh browser. Environment proses mengalahkan file .env. Request memiliki ID, respons diberi header nosniff dan no-store, dan body request tidak dicatat pada access log.

Application factory create_app mendukung konfigurasi terisolasi untuk test. HTTPX AsyncClient dibuat saat startup dan ditutup saat shutdown agar pemakaian koneksi keluar dapat dibagi antarrequest melalui app.state.http_client. Belum ada request ke provider eksternal secara otomatis.

## Pengujian dan pemeriksaan

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov --cov-report=term-missing
```

Test memeriksa health, kontrak capabilities, konfigurasi, CORS, OpenAPI, pembatasan docs produksi, dan penutupan HTTP client. CI menjalankan pemeriksaan serta build Docker pada push main dan pull request.

## Docker

```sh
docker build -t dewaloker-ai .
docker run --rm -p 127.0.0.1:8000:8000 dewaloker-ai
```

Image memakai uv.lock, menghilangkan dependency development, dan berjalan sebagai non-root. Untuk stack lokal terpadu, gunakan compose.yaml dari repository dewaloker-be. Jadikan layanan AI internal di belakang backend ketika deployment dan tambahkan autentikasi antarservice jika dibutuhkan oleh arsitektur produksi.
