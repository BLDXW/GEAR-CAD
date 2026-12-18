@echo off
cd /d "%~dp0"
set P=..\runtime\.venv\Scripts\python.exe
%P% -c "import torch,torchvision;print(torch.__version__,torch.cuda.is_available())" || goto fail
%P% -m pip install einops "huggingface_hub>=0.25,<1" safetensors || goto fail
%P% -m pip install --no-deps https://github.com/facebookresearch/vggt/archive/a288dd0f14786c93483e45524328726ab7b1b4ce.zip || goto fail
%P% -c "from vggt.models.vggt import VGGT;print('VGGT import OK')" || goto fail
pause
exit /b
:fail
echo Run START.bat first and install torch and torchvision into .venv. See README.txt
pause
