@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Discord Gemini AI Bot Launcher

echo ==================================================
echo   正在檢查 Python 環境與必要依賴套件...
echo ==================================================

:: 1. 檢查系統是否已安裝 Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [錯誤] 找不到 Python，請先安裝 Python 3.10 以上版本並勾選 Add to PATH！
    pause
    exit /b 1
)

:: 2. 檢查並自動安裝 discord.py 與 google-genai
python -c "import discord; from google import genai" >nul 2>&1
if %errorlevel% neq 0 (
    echo [提示] 偵測到缺少必要套件，正在透過 pip 自動安裝...
    python -m pip install --upgrade pip
    python -m pip install -U discord.py google-genai
    if %errorlevel% neq 0 (
        echo [錯誤] 套件安裝失敗，請檢查網路連線或管理員權限！
        pause
        exit /b 1
    )
    echo [完成] 依賴套件安裝成功！
) else (
    echo [通過] 所有依賴套件皆已就緒。
)

:: 3. 檢查設定檔是否存在
if not exist "bots.json" (
    echo [警告] 找不到 bots.json 設定檔，請確認設定檔與 start.cmd 位於同一資料夾！
    pause
    exit /b 1
)

:: 4. 啟動機器人主程式
echo ==================================================
echo   啟動 Discord 機器人（按 Ctrl + C 可安全關閉）
echo ==================================================
python bot.py

echo.
echo [提示] 機器人程式已停止運作。
pause