@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
call conda activate bilge
if errorlevel 1 (echo "bilge" ortami bulunamadi. Once kur.bat dosyasini calistir. & pause & exit /b)
python -c "import fastapi, uvicorn, multipart, sklearn, pandas, sentence_transformers" 2>nul || (echo Eksik paketler kuruluyor, bir kez yapilir... & python -m pip install -q -r gereksinimler.txt)
if not exist "Bilge-embedding-1B\model.safetensors" (echo Model bulunamadi: Bilge-embedding-1B klasoru bu klasorun icinde olmali. & pause & exit /b)
echo Musterinin Sesi aciliyor. Bu pencereyi kapatirsan site de kapanir.
python sunucu.py 2> site_log.txt
echo Site kapandi. Hata olduysa site_log.txt dosyasina yazildi.
pause
