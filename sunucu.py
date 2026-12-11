# Musterinin Sesi - site sunucusu.
# Sayfayi (site/index.html) gosterir ve yorum analizini Bilge-embedding-1B ile bu bilgisayarda yapar.
import os, tempfile, threading, webbrowser
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

import cekirdek   # analiz_veri, model_yukle, VARSAYILAN_KONULAR

KLASOR = Path(__file__).parent
SITE = KLASOR / "site"
EN_BUYUK = 2 * 1024 * 1024          # yuklenen dosya en fazla 2 MB
kilit = threading.Lock()            # ekran karti ayni anda tek analiz yapsin

app = FastAPI(title="Müşterinin Sesi", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/api/durum")
def durum():
    return {"hazir": True, "konular": cekirdek.VARSAYILAN_KONULAR,
            "turler": [{"id": k, "ad": v["ad"], "kalem": v["kalem"], "konular": v["konular"]} for k, v in cekirdek.ISLETME_TURLERI.items()]}


def calistir(metin, dosya_yolu, konular, tur="restoran"):
    with kilit:
        v = cekirdek.analiz_veri(metin or "", dosya_yolu, konular or None, tur)
    return JSONResponse(v, status_code=400 if "hata" in v else 200)


@app.post("/api/analiz")
async def analiz(metin: str = Form(""), konular: str = Form(""), tur: str = Form("restoran"), dosya: UploadFile | None = File(None)):
    yol = None
    try:
        if dosya is not None and dosya.filename:
            uzanti = Path(dosya.filename).suffix.lower()
            if uzanti not in (".json", ".csv", ".txt"):
                return JSONResponse({"hata": "Bu dosya türü okunamıyor. reviews.json, .csv ya da .txt yükle."}, 400)
            icerik = await dosya.read(EN_BUYUK + 1)
            if len(icerik) > EN_BUYUK:
                return JSONResponse({"hata": "Dosya 2 MB'tan büyük. Daha küçük bir dosya yükle."}, 400)
            with tempfile.NamedTemporaryFile(delete=False, suffix=uzanti) as f:
                f.write(icerik); yol = f.name
        if len(metin) > EN_BUYUK:
            return JSONResponse({"hata": "Yapıştırılan metin çok uzun."}, 400)
        return calistir(metin, yol, konular, tur)
    except Exception:
        return JSONResponse({"hata": "Dosya okunamadı. Biçimini kontrol edip tekrar dene."}, 400)
    finally:
        if yol:
            try: os.unlink(yol)       # yuklenen dosya saklanmaz
            except OSError: pass


@app.post("/api/ornek")
def ornek(konular: str = Form("")):
    return calistir("", str(KLASOR / "demo_yorumlar.csv"), konular)


@app.get("/")
def anasayfa():
    return FileResponse(SITE / "index.html")


app.mount("/", StaticFiles(directory=SITE), name="site")

if __name__ == "__main__":
    port = int(os.environ.get("BILGE_PORT", "7860"))
    if not cekirdek.SAHTE:
        print("Model yukleniyor..."); cekirdek.model_yukle()
    print(f"Hazir: http://127.0.0.1:{port}  (kapatmak icin bu pencereyi kapat)")
    if os.environ.get("BILGE_TARAYICI", "1") == "1":
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
