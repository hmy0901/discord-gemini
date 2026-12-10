# discord-gemini

部署於 Orange Pi One 的多機器人並發 Discord × Gemini AI 聊天與管理系統。

## 功能特色

- **多機器人並發架構**：透過 `bots.json` 單一設定檔管理多個 Discord Bot 實例，支援個別啟用/停用（`enabled`）、獨立系統提示詞（`system_prompt`）、自動回覆頻道（`auto_reply_channel_ids`）、前綴指令（`command_prefixes`）與狀態設定。
- **Gemini 模型與備援 Key 輪替機制**：支援 `models` 與 `pro_models` 清單設定，並可配置多組 `gemini_api_keys`，當單一 Key 遇到配額或速率限制時自動輪替備援。
- **管理員指令**：支援 `!help` 與 `!test` 等管理員指令，透過 `admin_user_ids` 控管權限。
- **Port 9999 網頁管理介面**：內建輕量級網頁管理後台（預設監聽 Port `9999`），方便即時檢視狀態與調整機器人設定。

## 快速開始

1. 複製範本設定檔並填入真實金鑰：
   ```bash
   cp bots.example.json bots.json
   cp web_config.example.json web_config.json
   cp rules.example.json rules.json
   ```
   > 註：`web_config.json` 與 `rules.json` 若未手動複製，程式啟動或新增群規時亦會自動以預設值建立（網頁後台預設密碼為 `admin`）。
   編輯 `bots.json`，填入：
   - `discord_token`：Discord Bot Token
   - `gemini_api_keys`：一組或多組 Gemini API Key
   - `admin_user_ids`：管理員的 Discord User ID

2. 建立虛擬環境並啟動：
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -U discord.py google-genai aiohttp
   python3 bot.py
   ```

## systemd 服務設定（Orange Pi One）

可建立 `/etc/systemd/system/discord-gemini.service`：

```ini
[Unit]
Description=Discord Gemini Multi-Bot Service
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/root/discord-gemini
ExecStart=/root/discord-gemini/venv/bin/python /root/discord-gemini/bot.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

啟用並啟動服務：
```bash
systemctl daemon-reload
systemctl enable --now discord-gemini
systemctl status discord-gemini
```

## 資安注意事項

- `bots.json`、`web_config.json`、`rules.json`、`.env`、`*.log`、`*.db`、`__pycache__/`、`venv/` 已列入 `.gitignore`，請勿將任何真實 Token、API Key、後台密碼或個人／群組 ID 提交至版本控制。
