@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/4] Anaconda aciliyor... > kurulum_log.txt
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
if errorlevel 1 (echo HATA: Anaconda acilamadi >> kurulum_log.txt & goto son)

echo [2/4] "bilge" ortami hazirlaniyor...
echo [2/4] ortam >> kurulum_log.txt
call conda activate bilge 2>nul
if errorlevel 1 (
  call conda create -y -n bilge -c conda-forge --override-channels python=3.11 >> kurulum_log.txt 2>&1
  if errorlevel 1 (echo HATA: ortam olusturulamadi >> kurulum_log.txt & goto son)
  call conda activate bilge
)

echo [3/4] Paketler kuruluyor (ilk seferde birkac dakika surer)...
echo [3/4] paket kurulumu >> kurulum_log.txt
python -c "import torch" 2>nul || python -m pip install torch --index-url https://download.pytorch.org/whl/cu124 >> kurulum_log.txt 2>&1
if errorlevel 1 (echo HATA: torch kurulamadi >> kurulum_log.txt & goto son)
python -m pip install -r gereksinimler.txt >> kurulum_log.txt 2>&1
if errorlevel 1 (echo HATA: paketler kurulamadi >> kurulum_log.txt & goto son)

echo [4/4] Kontrol ediliyor...
echo [4/4] kontrol >> kurulum_log.txt
python -c "import sys,torch,transformers,fastapi,sentence_transformers as st; print('python',sys.version.split()[0]); print('torch',torch.__version__); print('transformers',transformers.__version__); print('sentence-transformers',st.__version__); print('fastapi',fastapi.__version__); print('ekran_karti_gorunuyor',torch.cuda.is_available())" >> kurulum_log.txt 2>&1
echo KURULUM_BITTI >> kurulum_log.txt

:son
echo.
echo ---- Sonuc (kurulum_log.txt son satirlar) ----
powershell -NoProfile -Command "Get-Content kurulum_log.txt -Tail 8"
echo.
pause
