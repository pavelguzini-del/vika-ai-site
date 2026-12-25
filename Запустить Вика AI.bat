@echo off
chcp 65001 >nul
title Вика AI
cd /d "%~dp0.."

where python >nul 2>nul
if errorlevel 1 (
  echo Python не найден. Установите его с https://www.python.org/downloads/
  pause
  exit /b 1
)

echo Запускаю Вику на этом компьютере: http://127.0.0.1:8765/
echo.

python main.py --web --port 8765 %*
if errorlevel 1 pause
