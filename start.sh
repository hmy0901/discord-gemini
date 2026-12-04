#!/usr/bin/env bash
set -e

# 自動鎖定腳本所在的資料夾為工作目錄
cd "$(dirname "$(readlink -f "$0")")"

echo "=================================================="
echo "  正在檢查 Ubuntu / Debian Python 環境與依賴套件..."
echo "=================================================="

# 1. 檢查是否已安裝 python3
if ! command -v python3 >/dev/null 2>&1; then
    echo "[錯誤] 找不到 python3，請先執行：sudo apt update && sudo apt install -y python3 python3-venv python3-pip"
    exit 1
fi

# 2. 檢查並自動建立獨立虛擬環境 (.venv)，避開系統全域 pip 限制
if [ ! -d ".venv" ]; then
    echo "[提示] 正在建立獨立 Python 虛擬環境 (.venv)..."
    if ! python3 -m venv .venv >/dev/null 2>&1; then
        echo "[提示] 偵測到缺少 python3-venv 套件，嘗試自動透過 apt 安裝..."
        sudo apt-get update && sudo apt-get install -y python3-venv python3-pip
        python3 -m venv .venv
    fi
fi

# 3. 檢查並自動安裝 discord.py 與 google-genai
if ! .venv/bin/python -c "import discord; from google import genai" >/dev/null 2>&1; then
    echo "[提示] 正在虛擬環境中安裝 discord.py 與 google-genai..."
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -U discord.py google-genai
    echo "[完成] 依賴套件安裝成功！"
else
    echo "[通過] 所有依賴套件皆已就緒。"
fi

# 4. 檢查設定檔是否存在
if [ ! -f "bots.json" ]; then
    echo "[警告] 找不到 bots.json 設定檔，請確認設定檔與 start.sh 位於同一資料夾！"
    exit 1
fi

# 5. 啟動機器人主程式（使用 exec 讓 systemd 或 Ctrl+C 能直接傳遞訊號給 Python）
echo "=================================================="
echo "  啟動 Discord 機器人（按 Ctrl + C 可安全關閉）"
echo "=================================================="
exec .venv/bin/python bot.py