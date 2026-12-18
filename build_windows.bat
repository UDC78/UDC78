@echo off
rem Сборка AeroCalc для Windows: нужен Python 3.10+ (python.org, галочка "Add to PATH").
chcp 65001 >nul
cd /d "%~dp0"
python -m pip install --upgrade pip || goto :err
python -m pip install -e . pyinstaller || goto :err
pyinstaller packaging\aerocalc.spec --noconfirm || goto :err
echo.
echo Готово: dist\AeroCalc\AeroCalc.exe  (окно программы)
echo         dist\AeroCalc\aerocalc-cli.exe  (командная строка)
pause
exit /b 0
:err
echo Ошибка сборки.
pause
exit /b 1
