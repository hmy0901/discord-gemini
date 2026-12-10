import os
import json
import time
import asyncio
import re
import secrets
from collections import deque
import aiohttp
from aiohttp import web
import discord
from google import genai
from google.genai import types
from google.genai.errors import APIError

from admin_mod import AdminModManager, get_guild_rules_text

CONFIG_FILE = "bots.json"
WEB_CONFIG_FILE = "web_config.json"
WEB_PORT = 9999

BLOCKED_ZERO_QUOTA_MODELS = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-3.1-pro",
)

MODEL_ALIASES = {
    "gemma-4-31b": "gemma-4-31b-it",
    "gemma-4-26b": "gemma-4-26b-a4b-it",
}

# 日常預設模型池（Daily Pool：每日各 500 RPD，應付一般閒聊）
DEFAULT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]

# 複雜推理模型池（Complex Pool：每日各 20 RPD，合計 80 RPD）
DEFAULT_PRO_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash",
]

# 保底模型池（Fallback Pool：TPM 上限 16K，自動截斷為最近 4 輪上下文）
DEFAULT_FALLBACK_MODELS = [
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]

# 管理員執法與巡邏模型順序
DEFAULT_ADMIN_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

DEFAULT_SYSTEM_PROMPT = (
    "你是一個駐紮在 Discord 群組裡的友善 AI 夥伴，請使用自然、流暢的繁體中文回覆。"
    "日常閒聊保持輕鬆簡潔；但當使用者明確要求執行任務（如背誦、列舉數據、寫程式、計算、深度分析）或詢問爭議話題時，"
    "必須完整、正面且直率地給出結果與明確觀點，嚴禁打太極、裝傻，或以「太長沒意義」、「不能當飯吃」等藉口敷衍省略。"
    "請勿使用 LaTeX 或 $ 符號包裹數學公式，直接用純文字與常見符號（如 cos(x)、x²、√）表示即可。"
)

SAFETY_SETTINGS_BLOCK_NONE = [
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
]

MAX_HISTORY_TURNS = 10
MAX_HISTORY_MESSAGES = MAX_HISTORY_TURNS * 2
FALLBACK_MAX_HISTORY_TURNS = 4
FALLBACK_MAX_HISTORY_MESSAGES = FALLBACK_MAX_HISTORY_TURNS * 2
FALLBACK_HISTORY_CHAR_LIMIT = 1200

MEMORY_TIMEOUT_SECONDS = 3600  # 閒置超過 1 小時（3600 秒）自動清除記憶
MAX_FILE_BYTES = 8 * 1024 * 1024

DAILY_TIMEOUT_SECONDS = 30.0
COMPLEX_TIMEOUT_SECONDS = 120.0
FALLBACK_TIMEOUT_SECONDS = 30.0

DAILY_MAX_TOKENS = 2048
COMPLEX_MAX_TOKENS = 8192
FALLBACK_MAX_TOKENS = 2048

STREAM_EDIT_INTERVAL = 1.6
STREAM_EDIT_MIN_CHARS = 120
DISCORD_MSG_LIMIT = 1950

SUPPORTED_MIMES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".json": "application/json",
    ".py": "text/x-python",
    ".c": "text/x-c",
    ".cpp": "text/x-c++",
    ".log": "text/plain",
}

LOG_BUFFER: deque[str] = deque(maxlen=80)


def log_msg(text: str):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {text}"
    print(line, flush=True)
    LOG_BUFFER.append(line)


def load_web_password() -> str:
    if os.path.exists(WEB_CONFIG_FILE):
        try:
            with open(WEB_CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                pwd = data.get("password")
                if isinstance(pwd, str) and pwd != "":
                    return pwd
        except Exception:
            pass
    save_web_password("admin")
    return "admin"


def save_web_password(new_pwd: str):
    with open(WEB_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump({"password": new_pwd}, f, ensure_ascii=False, indent=2)


def extract_valid_api_keys(bot_cfg: dict, field_name: str = "gemini_api_keys") -> list[str]:
    raw_keys = bot_cfg.get(field_name)
    if isinstance(raw_keys, list):
        keys = raw_keys
    elif field_name == "gemini_api_keys" and bot_cfg.get("gemini_api_key"):
        keys = [bot_cfg["gemini_api_key"]]
    else:
        keys = []

    return [
        k.strip()
        for k in keys
        if isinstance(k, str) and k.strip() and k.strip().isascii() and len(k.strip()) > 20
    ]


def _make_http_options(timeout_ms: int) -> types.HttpOptions:
    """建立不進行內建長等待重試的 HttpOptions，確保 429/503/超時能在 1 秒內快速容錯切換"""
    try:
        return types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
    except Exception:
        return types.HttpOptions(timeout=timeout_ms)


def normalize_model_name(model_name: str) -> str:
    cleaned = str(model_name or "").strip()
    return MODEL_ALIASES.get(cleaned.lower(), cleaned)


def is_blocked_zero_quota_model(model_name: str) -> bool:
    lowered = str(model_name or "").strip().lower()
    return any(lowered == b or lowered.startswith(b + "-") for b in BLOCKED_ZERO_QUOTA_MODELS)


def sanitize_model_list(raw_models, fallback: list[str]) -> list[str]:
    if not isinstance(raw_models, list):
        return list(fallback)
    cleaned: list[str] = []
    for item in raw_models:
        if not isinstance(item, str):
            continue
        m = normalize_model_name(item)
        if not m or is_blocked_zero_quota_model(m):
            continue
        if m not in cleaned:
            cleaned.append(m)
    return cleaned if cleaned else list(fallback)


def is_gemma_model(model_name: str) -> bool:
    return model_name.lower().startswith("gemma")


def is_complex_query(text: str) -> bool:
    """偵測是否為複雜推理、寫程式、數學推導、長文背誦或要求深度解答的請求"""
    if not text:
        return False
    cleaned = text.strip()
    lowered = cleaned.lower()

    # 1. 包含程式碼區塊或明顯長篇／多行結構化需求
    if "```" in cleaned:
        return True
    if len(cleaned) >= 180:
        return True
    if cleaned.count("\n") >= 3 and len(cleaned) >= 80:
        return True

    # 2. 關鍵字分類偵測（程式、數學/理工推導、背誦列舉、深度推理與爭議剖析）
    complex_keywords = (
        # 程式與開發
        "寫程式", "程式碼", "代碼", "腳本", "演算法", "資料結構", "除錯", "重構",
        "實作", "正則", "正規表達式", "函式", "函數", "api", "sql", "regex",
        "python", "javascript", "typescript", "golang", "rust", "c++", "java",
        "html", "css", "bash", "powershell", "dockerfile", "algorithm", "debug",
        "refactor", "implement", "leetcode", "複雜度", "時間複雜度",
        # 數學與理工推導
        "微積分", "積分", "微分", "偏微分", "線性代數", "矩陣", "特徵值",
        "證明", "推導", "公式", "方程式", "不等式", "機率", "統計", "貝氏",
        "求解", "解題", "計算過程", "算式", "傅立葉", "拉普拉斯", "熱力學",
        "電磁學", "量子", "電路分析",
        # 長文背誦、完整列舉與寫作
        "背誦", "默寫", "全文", "完整列出", "詳細列出", "列舉", "逐條", "從頭到尾",
        "圓周率", "元素週期表", "長恨歌", "琵琶行", "出師表", "赤壁賦", "滕王閣序",
        "道德經", "心經", "蘭亭集序", "師說", "岳陽樓記", "企劃書", "論文", "報告大綱",
        # 深度推理、架構設計與爭議話題
        "深度分析", "深入分析", "詳細解釋", "詳細說明", "徹底分析", "完整解答",
        "詳細步驟", "一步一步", "step by step", "比較分析", "優缺點分析", "正反兩面",
        "邏輯推理", "推理題", "架構設計", "系統設計", "底層原理", "爭議",
        "全面評估", "詳細教學", "完整教學",
    )
    if any(kw in lowered for kw in complex_keywords):
        return True

    # 3. 偵測要求列出大量項目或位數（例如「列出前100位」「給我50個」）
    if re.search(r"(前|列出|寫出|背出|給我)\s*\d{2,}\s*(位|個|條|項|句|首|種)", cleaned):
        return True

    return False


def split_discord_message(text: str, limit: int = DISCORD_MSG_LIMIT) -> list[str]:
    """將超過 Discord 2000 字上限的回覆智慧分段，避免截斷並維持程式碼區塊完整"""
    if not text:
        return ["（無內容）"]
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    remaining = text
    open_fence: str | None = None

    while remaining:
        prefix = f"{open_fence}\n" if open_fence else ""
        reserve = 6 if open_fence else 0
        budget = max(200, limit - len(prefix) - reserve)

        if len(remaining) <= budget:
            piece = prefix + remaining
            chunks.append(piece)
            break

        window = remaining[:budget]
        split_at = window.rfind("\n\n")
        if split_at < budget // 3:
            split_at = window.rfind("\n")
        if split_at < budget // 3:
            split_at = window.rfind(" ")
        if split_at < budget // 3:
            split_at = budget

        part = remaining[:split_at].rstrip()
        remaining = remaining[split_at:].lstrip("\n")

        # 追蹤此段內程式碼圍欄開關狀態
        cur_fence = open_fence
        for line in part.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                if cur_fence is None:
                    cur_fence = stripped
                else:
                    cur_fence = None

        chunk_text = prefix + part
        if cur_fence is not None:
            chunk_text += "\n```"

        chunks.append(chunk_text)
        open_fence = cur_fence

    return chunks


def extract_response_text_and_safety(obj) -> tuple[str, bool]:
    """安全擷取回應或串流 chunk 的文字（忽略 thought 內部思考片段）並偵測是否觸發 SAFETY 過濾"""
    if obj is None:
        return "", False

    blocked = False
    prompt_fb = getattr(obj, "prompt_feedback", None)
    if prompt_fb is not None:
        block_reason = getattr(prompt_fb, "block_reason", None)
        if block_reason is not None and "UNSPECIFIED" not in str(block_reason).upper():
            blocked = True

    text_parts: list[str] = []
    candidates = getattr(obj, "candidates", None) or []
    for cand in candidates:
        reason = getattr(cand, "finish_reason", None)
        if reason is not None:
            r_up = str(reason).upper()
            if any(flag in r_up for flag in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST")):
                blocked = True
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for p in parts:
            if getattr(p, "thought", False):
                continue
            p_text = getattr(p, "text", None)
            if p_text:
                text_parts.append(p_text)

    if text_parts:
        return "".join(text_parts), blocked

    try:
        fallback_txt = obj.text or ""
    except Exception:
        fallback_txt = ""
    return fallback_txt, blocked


def format_discord_text(text: str) -> str:
    """安全清理 Discord 不支援的 LaTeX 數學符號，同時完整保留程式碼區塊與金額符號"""
    segments = re.split(r"(```[\s\S]*?```)", text)
    cleaned_segments = []

    for seg in segments:
        if seg.startswith("```"):
            cleaned_segments.append(seg)
            continue

        seg = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1/\2)", seg)
        seg = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", seg)
        seg = seg.replace(r"\int", "∫").replace(r"\times", "×").replace(r"\div", "÷")
        seg = seg.replace(r"\pm", "±").replace(r"\approx", "≈").replace(r"\neq", "≠")
        seg = seg.replace(r"\leq", "≤").replace(r"\geq", "≥").replace(r"\infty", "∞")
        seg = seg.replace(r"\pi", "π").replace(r"\theta", "θ")
        seg = re.sub(r"\\(sin|cos|tan|cot|sec|csc|ln|log|lim)\b", r"\1", seg)

        seg = re.sub(r"\$\$([^$]+?)\$\$", r"\1", seg)
        seg = re.sub(r"\$(?!\d)([^$\n]+?)\$", r"\1", seg)

        cleaned_segments.append(seg)

    return "".join(cleaned_segments)


class GeminiDiscordBot(discord.Client):
    """整合聊天記憶、檔案解析、自訂指令與 AI 群組管理員模組（支援獨立管理員 Key 隔離）"""

    def __init__(self, bot_cfg: dict, valid_keys: list[str], admin_keys: list[str]):
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        super().__init__(intents=intents)

        self.bot_label = bot_cfg.get("name", "未命名機器人")
        self.discord_token = bot_cfg["discord_token"]

        raw_models = bot_cfg.get("models")
        raw_fallback = bot_cfg.get("fallback_models")
        if isinstance(raw_models, list) and not raw_fallback:
            # 相容舊設定檔：若 models 內混有 gemma，自動拆分為日常池與保底池
            non_gemma = [m for m in raw_models if isinstance(m, str) and not is_gemma_model(m.strip())]
            gemma_in_models = [m for m in raw_models if isinstance(m, str) and is_gemma_model(m.strip())]
            self.models = sanitize_model_list(non_gemma, DEFAULT_MODELS)
            self.fallback_models = sanitize_model_list(
                gemma_in_models if gemma_in_models else DEFAULT_FALLBACK_MODELS,
                DEFAULT_FALLBACK_MODELS,
            )
        else:
            self.models = sanitize_model_list(raw_models, DEFAULT_MODELS)
            self.fallback_models = sanitize_model_list(raw_fallback, DEFAULT_FALLBACK_MODELS)

        self.pro_models = sanitize_model_list(bot_cfg.get("pro_models"), DEFAULT_PRO_MODELS)
        self.admin_models = sanitize_model_list(bot_cfg.get("admin_models"), DEFAULT_ADMIN_MODELS)
        self.system_prompt = bot_cfg.get("system_prompt") or DEFAULT_SYSTEM_PROMPT

        self.trigger_on_mention = bot_cfg.get("trigger_on_mention", True)
        raw_prefixes = bot_cfg.get("command_prefixes") or []
        self.command_prefixes = sorted(
            [str(p).strip() for p in raw_prefixes if str(p).strip()],
            key=len,
            reverse=True,
        )
        raw_auto_channels = bot_cfg.get("auto_reply_channel_ids") or []
        self.auto_reply_channel_ids = {
            str(cid).strip() for cid in raw_auto_channels if str(cid).strip()
        }

        self.auto_mod = bot_cfg.get("auto_mod", True)

        raw_cmds = bot_cfg.get("custom_commands") or []
        valid_cmds = []
        for c in raw_cmds:
            if isinstance(c, dict):
                trig = str(c.get("trigger", "")).strip()
                cont = str(c.get("content", "")).strip()
                if trig and cont:
                    valid_cmds.append({
                        "trigger": trig,
                        "mode": "prompt" if c.get("mode") == "prompt" else "text",
                        "content": cont,
                        "desc": str(c.get("desc", "")).strip(),
                    })
        self.custom_commands = sorted(valid_cmds, key=lambda x: len(x["trigger"]), reverse=True)

        self.presence_status = str(bot_cfg.get("presence_status", "online")).lower()
        self.activity_type = str(bot_cfg.get("activity_type", "playing")).lower()
        self.activity_text = str(bot_cfg.get("activity_text", "")).strip()

        self.profile_username = str(bot_cfg.get("profile_username", "")).strip()
        self.profile_avatar_url = str(bot_cfg.get("profile_avatar_url", "")).strip()
        self.profile_bio = str(bot_cfg.get("profile_bio", "")).strip()

        raw_admins = bot_cfg.get("admin_user_ids") or []
        self.admin_user_ids = {
            str(uid).strip()
            for uid in raw_admins
            if str(uid).strip() and "貼上" not in str(uid)
        }

        daily_http_options = _make_http_options(int(DAILY_TIMEOUT_SECONDS * 1000))
        complex_http_options = _make_http_options(int(COMPLEX_TIMEOUT_SECONDS * 1000))
        self.daily_clients = [
            genai.Client(api_key=k, http_options=daily_http_options) for k in valid_keys
        ]
        self.complex_clients = [
            genai.Client(api_key=k, http_options=complex_http_options) for k in valid_keys
        ]
        self.ai_clients = self.daily_clients
        self.channel_histories: dict[int, deque[types.Content]] = {}
        self.channel_last_active: dict[int, float] = {}

        # 掛載管理員模組（支援獨立 admin_api_keys 與 admin_models）
        self.admin_mod = AdminModManager(
            bot_label=self.bot_label,
            admin_models=self.admin_models,
            fallback_models=self.models,
            admin_keys=admin_keys,
            fallback_keys=valid_keys,
            log_fn=log_msg,
        )

    def is_user_admin(self, member: discord.abc.User) -> bool:
        if str(member.id) in self.admin_user_ids:
            return True
        if isinstance(member, discord.Member) and member.guild_permissions.administrator:
            return True
        return False

    def get_invite_url(self) -> str:
        return f"https://discord.com/oauth2/authorize?client_id={self.user.id}&permissions=8&scope=bot"

    def _build_discord_presence(self) -> tuple[discord.Status, discord.BaseActivity | None]:
        status_map = {
            "online": discord.Status.online,
            "idle": discord.Status.idle,
            "dnd": discord.Status.dnd,
            "invisible": discord.Status.invisible,
        }
        status_obj = status_map.get(self.presence_status, discord.Status.online)

        if not self.activity_text:
            return status_obj, None

        if self.activity_type == "watching":
            act = discord.Activity(type=discord.ActivityType.watching, name=self.activity_text)
        elif self.activity_type == "listening":
            act = discord.Activity(type=discord.ActivityType.listening, name=self.activity_text)
        elif self.activity_type == "competing":
            act = discord.Activity(type=discord.ActivityType.competing, name=self.activity_text)
        elif self.activity_type == "custom":
            act = discord.CustomActivity(name=self.activity_text)
        else:
            act = discord.Game(name=self.activity_text)

        return status_obj, act

    async def _apply_profile_updates(self):
        if not self.user:
            return

        edit_kwargs = {}
        if self.profile_username and self.user.name != self.profile_username:
            edit_kwargs["username"] = self.profile_username

        avatar_cache_file = f".avatar_cache_{self.user.id}.txt"
        last_applied_url = ""
        if os.path.exists(avatar_cache_file):
            try:
                with open(avatar_cache_file, "r", encoding="utf-8") as f:
                    last_applied_url = f.read().strip()
            except Exception:
                pass

        if self.profile_avatar_url and self.profile_avatar_url != last_applied_url:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(self.profile_avatar_url, timeout=10) as resp:
                        if resp.status == 200:
                            edit_kwargs["avatar"] = await resp.read()
                        else:
                            log_msg(f"⚠️ [{self.bot_label}] 無法下載頭像圖片 (HTTP {resp.status})")
            except Exception as e:
                log_msg(f"⚠️ [{self.bot_label}] 下載頭像失敗：{e}")

        if edit_kwargs:
            try:
                await self.user.edit(**edit_kwargs)
                if "avatar" in edit_kwargs:
                    with open(avatar_cache_file, "w", encoding="utf-8") as f:
                        f.write(self.profile_avatar_url)
                log_msg(f"🎨 [{self.bot_label}] 已更新機器人名稱或頭像。")
            except discord.HTTPException as e:
                log_msg(f"⚠️ [{self.bot_label}] 更新名稱/頭像受限：{e.text}")

        invite_url = self.get_invite_url()
        if self.profile_bio:
            if "discord.com/oauth2/authorize" in self.profile_bio:
                target_bio = self.profile_bio
            else:
                target_bio = f"{self.profile_bio}\n{invite_url}"
        else:
            target_bio = f"AI 聊天與群組管理助手 | 輸入 !help 查看指令\n{invite_url}"

        target_bio = target_bio[:400]

        bio_cache_file = f".bio_cache_{self.user.id}.txt"
        last_applied_bio = None
        if os.path.exists(bio_cache_file):
            try:
                with open(bio_cache_file, "r", encoding="utf-8") as f:
                    last_applied_bio = f.read()
            except Exception:
                pass

        if target_bio != last_applied_bio:
            try:
                app_info = self.application or await self.application_info()
                await app_info.edit(description=target_bio)
                with open(bio_cache_file, "w", encoding="utf-8") as f:
                    f.write(target_bio)
                log_msg(f"📝 [{self.bot_label}] 已更新個人簡介與邀請連結。")
            except Exception as e:
                log_msg(f"⚠️ [{self.bot_label}] 更新個人簡介失敗：{e}")

    def build_help_message(self) -> str:
        daily_list = " → ".join(f"`{m}`" for m in self.models)
        pro_list = " → ".join(f"`{m}`" for m in self.pro_models)
        fallback_list = " → ".join(f"`{m}`" for m in self.fallback_models)
        admin_list = " → ".join(f"`{m}`" for m in self.admin_mod.models)

        trigger_modes = []
        if self.trigger_on_mention:
            trigger_modes.append("`@我` 或直接回覆我的訊息")
        if self.command_prefixes:
            px_str = "、".join(f"`{p}`" for p in self.command_prefixes)
            trigger_modes.append(f"使用前綴 {px_str}")
        if self.auto_reply_channel_ids:
            trigger_modes.append(f"指定免前綴頻道（{len(self.auto_reply_channel_ids)} 個）")
        trigger_desc = " ／ ".join(trigger_modes) if trigger_modes else "`@我`"

        sample_prefix = self.command_prefixes[0] if self.command_prefixes else "@我 "
        if sample_prefix and not sample_prefix.endswith(" ") and not sample_prefix.startswith("@"):
            sample_prefix += " "

        custom_section = ""
        if self.custom_commands:
            lines = []
            for c in self.custom_commands:
                tag = "AI模板" if c["mode"] == "prompt" else "快捷回覆"
                desc_txt = c["desc"] or (c["content"][:24] + ("..." if len(c["content"]) > 24 else ""))
                lines.append(f"  * `{sample_prefix}{c['trigger']}` [{tag}]：{desc_txt}")
            custom_section = "\n**⚡ 自訂專屬指令**\n" + "\n".join(lines) + "\n"

        key_mode_desc = "獨立專屬 Pro Key 隔離中" if self.admin_mod.has_dedicated_keys else "與日常共用 Key 池"

        return (
            f"### 🤖 {self.bot_label} — 可用指令一覽\n"
            f"* **觸發呼叫方式**：{trigger_desc}\n"
            f"* **複雜推理模式（串流輸出 / 120s 超時）**：`{sample_prefix}!pro 問題`（亦支援 `!complex`、`!deep`、`!think`；偵測到寫程式、數學推導、背誦或深度分析時也會自動切換）\n"
            f"* **AI 群組管理（僅限管理員）**：直接用自然語言指示新增/刪除群規、禁言、清理訊息、設定慢速模式或鎖定頻道\n"
            f"* **指定模型測試（僅限管理員）**：`{sample_prefix}!test 模型ID 問題內容`\n"
            f"* **清除對話記憶**：`{sample_prefix}!clear`（閒置超過 1 小時也會自動重置）\n"
            f"* **顯示此說明**：`{sample_prefix}!help`\n"
            f"{custom_section}\n"
            f"**⚙️ 目前載入狀態**\n"
            f"* 邀請連結：{self.get_invite_url()}\n"
            f"* 背景自動巡邏：`{'開啟' if self.auto_mod else '關閉'}` | 管理金鑰：`{key_mode_desc}`\n"
            f"* 日常預設池 (Daily)：{daily_list}\n"
            f"* 複雜推理池 (Complex)：{pro_list}\n"
            f"* 保底模型池 (Fallback / 4輪截斷)：{fallback_list}\n"
            f"* 管理員模型順序：{admin_list}"
        )

    def _is_complex_model(self, model_name: str) -> bool:
        if model_name in self.pro_models:
            return True
        lowered = model_name.lower()
        return (not is_gemma_model(lowered)) and ("lite" not in lowered)

    def _build_execution_tiers(
        self, use_complex: bool, has_pdf: bool, force_model: str | None
    ) -> list[tuple[str, list[str]]]:
        """建立分層執行清單：[(tier_name, [model_names])]"""
        if force_model:
            tier = (
                "fallback"
                if is_gemma_model(force_model) or force_model in self.fallback_models
                else ("complex" if self._is_complex_model(force_model) else "daily")
            )
            return [(tier, [force_model])]

        tiers: list[tuple[str, list[str]]] = []
        seen: set[str] = set()

        def add_tier(name: str, pool: list[str]):
            items = []
            for m in pool:
                if has_pdf and is_gemma_model(m):
                    continue
                if m not in seen:
                    seen.add(m)
                    items.append(m)
            if items:
                tiers.append((name, items))

        if use_complex:
            add_tier("complex", self.pro_models)
            add_tier("daily", self.models)
            add_tier("fallback", self.fallback_models)
        else:
            add_tier("daily", self.models)
            add_tier("fallback", self.fallback_models)

        return tiers

    def _build_contents_for_model(
        self,
        history: deque[types.Content],
        current_parts: list[types.Part],
        is_fallback: bool,
    ) -> list[types.Content]:
        """針對保底模型池（Gemma 16K TPM）自動截斷為最近 4 輪上下文並限制單則長度"""
        if not is_fallback:
            return list(history) + [types.Content(role="user", parts=current_parts)]

        hist_slice = list(history)[-FALLBACK_MAX_HISTORY_MESSAGES:]
        while hist_slice and hist_slice[0].role != "user":
            hist_slice.pop(0)

        trimmed_history: list[types.Content] = []
        for item in hist_slice:
            new_parts = []
            for p in item.parts or []:
                p_txt = getattr(p, "text", None)
                if p_txt is not None:
                    if len(p_txt) > FALLBACK_HISTORY_CHAR_LIMIT:
                        p_txt = p_txt[:FALLBACK_HISTORY_CHAR_LIMIT] + "...（已截斷）"
                    new_parts.append(types.Part.from_text(text=p_txt))
                else:
                    new_parts.append(p)
            if new_parts:
                trimmed_history.append(types.Content(role=item.role, parts=new_parts))

        return trimmed_history + [types.Content(role="user", parts=current_parts)]

    def _build_call_payload(
        self,
        model_name: str,
        contents: list[types.Content],
        effective_base_prompt: str,
        tier_name: str,
    ) -> tuple[list[types.Content], types.GenerateContentConfig]:
        gemma = is_gemma_model(model_name)
        if tier_name == "complex":
            max_tokens = COMPLEX_MAX_TOKENS
        elif tier_name == "fallback" or gemma:
            max_tokens = FALLBACK_MAX_TOKENS
        else:
            max_tokens = DAILY_MAX_TOKENS

        if not gemma:
            call_contents = contents
            sys_inst = effective_base_prompt
        else:
            sys_inst = None
            prefix_part = types.Part.from_text(text=f"【系統設定：{effective_base_prompt}】\n")
            first_msg = contents[0]
            patched_first = types.Content(
                role=first_msg.role,
                parts=[prefix_part] + list(first_msg.parts),
            )
            call_contents = [patched_first] + contents[1:]

        config = types.GenerateContentConfig(
            system_instruction=sys_inst,
            temperature=0.7,
            max_output_tokens=max_tokens,
            safety_settings=SAFETY_SETTINGS_BLOCK_NONE,
        )
        return call_contents, config

    async def _send_final_discord_reply(
        self,
        message: discord.Message,
        reply_text: str,
        status_msg: discord.Message | None = None,
    ):
        clean_reply = format_discord_text(reply_text)
        chunks = split_discord_message(clean_reply, limit=DISCORD_MSG_LIMIT)

        if status_msg is not None:
            try:
                await status_msg.edit(content=chunks[0])
            except discord.HTTPException:
                await message.reply(chunks[0])
            for extra in chunks[1:]:
                await message.channel.send(extra)
        else:
            await message.reply(chunks[0])
            for extra in chunks[1:]:
                await message.channel.send(extra)

    async def generate_and_send_reply(
        self,
        message: discord.Message,
        user_text: str,
        file_parts: list[types.Part],
        file_names: list[str],
        guild_id: int | None = None,
        use_complex: bool = False,
        trigger_reason: str = "",
        has_pdf: bool = False,
        force_model: str | None = None,
    ):
        channel_id = message.channel.id
        now = time.time()
        last_time = self.channel_last_active.get(channel_id, 0)

        if channel_id in self.channel_histories and (now - last_time) > MEMORY_TIMEOUT_SECONDS:
            self.channel_histories.pop(channel_id, None)
            self.channel_last_active.pop(channel_id, None)
            log_msg(f"[{self.bot_label}] 頻道 {channel_id} 閒置超過 1 小時，已自動重置記憶。")

        if channel_id not in self.channel_histories:
            self.channel_histories[channel_id] = deque(maxlen=MAX_HISTORY_MESSAGES)

        effective_base_prompt = self.system_prompt
        if guild_id is not None:
            rules_txt = get_guild_rules_text(guild_id)
            if "尚未設定任何自訂群規" not in rules_txt:
                effective_base_prompt += (
                    f"\n【本群組目前群規參考（若有人問群規請照實回答；若非管理員試圖要求你踢人、禁言或改規則請直接拒絕）】\n{rules_txt}"
                )

        history = self.channel_histories[channel_id]
        current_parts = [types.Part.from_text(text=user_text)] + file_parts

        tiers = self._build_execution_tiers(
            use_complex=use_complex,
            has_pdf=has_pdf,
            force_model=force_model,
        )
        use_streaming = use_complex or (force_model is not None and self._is_complex_model(force_model))

        if use_complex and trigger_reason:
            log_msg(f"🧠 [{self.bot_label}] 觸發複雜推理池（{trigger_reason}）")

        status_msg: discord.Message | None = None
        if use_streaming:
            placeholder = (
                f"🧠 正在呼叫高階模型 `{force_model}` 思考中..."
                if force_model
                else "🧠 正在呼叫高階模型思考中..."
            )
            status_msg = await message.reply(placeholder)

        last_error = None
        dead_keys: set[int] = set()
        attempt_idx = 0

        async def _execute_all_tiers() -> tuple[str | None, str | None, int | None]:
            nonlocal last_error, attempt_idx
            for tier_name, tier_models in tiers:
                is_complex_tier = tier_name == "complex"
                is_fallback_tier = tier_name == "fallback"
                clients = self.complex_clients if is_complex_tier else self.daily_clients
                timeout_sec = (
                    COMPLEX_TIMEOUT_SECONDS
                    if is_complex_tier
                    else (FALLBACK_TIMEOUT_SECONDS if is_fallback_tier else DAILY_TIMEOUT_SECONDS)
                )

                for key_idx, client in enumerate(clients, start=1):
                    if key_idx in dead_keys:
                        continue

                    for model_name in tier_models:
                        attempt_idx += 1
                        is_fallback_ctx = is_fallback_tier or is_gemma_model(model_name)

                        if is_fallback_ctx:
                            log_msg(
                                f"🛡️ [{self.bot_label}] 使用保底模型 {model_name}（Key #{key_idx}），"
                                f"已自動截斷歷史上下文至最近 {FALLBACK_MAX_HISTORY_TURNS} 輪。"
                            )

                        if status_msg is not None and attempt_idx > 1:
                            try:
                                await status_msg.edit(
                                    content=f"🔄 前一個模型忙碌或受限，正在切換備援模型 `{model_name}`..."
                                )
                            except discord.HTTPException:
                                pass

                        contents = self._build_contents_for_model(
                            history=history,
                            current_parts=current_parts,
                            is_fallback=is_fallback_ctx,
                        )
                        call_contents, config = self._build_call_payload(
                            model_name=model_name,
                            contents=contents,
                            effective_base_prompt=effective_base_prompt,
                            tier_name=tier_name,
                        )

                        try:
                            if use_streaming and status_msg is not None:
                                stream_start = time.monotonic()
                                deadline = stream_start + timeout_sec
                                stream = await asyncio.wait_for(
                                    client.aio.models.generate_content_stream(
                                        model=model_name,
                                        contents=call_contents,
                                        config=config,
                                    ),
                                    timeout=timeout_sec,
                                )

                                accumulated = ""
                                blocked_by_safety = False
                                last_thinking_edit = stream_start
                                last_edit_time = stream_start
                                last_edit_len = 0
                                stream_iter = stream.__aiter__()
                                next_task: asyncio.Task | None = None

                                try:
                                    while True:
                                        if next_task is None:
                                            next_task = asyncio.ensure_future(stream_iter.__anext__())

                                        now_t = time.monotonic()
                                        remaining = deadline - now_t
                                        if remaining <= 0:
                                            raise asyncio.TimeoutError(
                                                f"{model_name} 串流超過 {timeout_sec:.0f}s"
                                            )

                                        wait_slice = min(remaining, 4.0) if not accumulated else remaining
                                        done, _ = await asyncio.wait({next_task}, timeout=wait_slice)

                                        if next_task not in done:
                                            now_t = time.monotonic()
                                            if now_t >= deadline:
                                                raise asyncio.TimeoutError(
                                                    f"{model_name} 串流超過 {timeout_sec:.0f}s"
                                                )
                                            if not accumulated and (now_t - last_thinking_edit) >= 3.8:
                                                elapsed = int(now_t - stream_start)
                                                try:
                                                    await status_msg.edit(
                                                        content=f"🧠 正在呼叫高階模型思考中...（已等待 {elapsed}s｜模型：{model_name}）"
                                                    )
                                                except discord.HTTPException:
                                                    pass
                                                last_thinking_edit = now_t
                                            continue

                                        try:
                                            chunk = next_task.result()
                                        except StopAsyncIteration:
                                            next_task = None
                                            break
                                        finally:
                                            next_task = None

                                        chunk_txt, chunk_blocked = extract_response_text_and_safety(chunk)
                                        if chunk_blocked:
                                            blocked_by_safety = True

                                        now_t = time.monotonic()
                                        if chunk_txt:
                                            is_first_text = (len(accumulated) == 0)
                                            accumulated += chunk_txt
                                            if (
                                                is_first_text
                                                or (now_t - last_edit_time >= STREAM_EDIT_INTERVAL and len(accumulated) > last_edit_len)
                                                or (len(accumulated) - last_edit_len >= STREAM_EDIT_MIN_CHARS and now_t - last_edit_time >= 1.1)
                                            ):
                                                preview = format_discord_text(accumulated)
                                                if len(preview) <= DISCORD_MSG_LIMIT - 20:
                                                    display = preview + " ▍"
                                                else:
                                                    display = (
                                                        preview[: DISCORD_MSG_LIMIT - 60]
                                                        + "\n\n...（⏳ 內容較長持續生成中，完成後將自動分段補齊）"
                                                    )
                                                try:
                                                    await status_msg.edit(content=display)
                                                except discord.HTTPException:
                                                    pass
                                                last_edit_time = now_t
                                                last_edit_len = len(accumulated)
                                        elif not accumulated and (now_t - last_thinking_edit) >= 4.0:
                                            elapsed = int(now_t - stream_start)
                                            try:
                                                await status_msg.edit(
                                                    content=f"🧠 正在呼叫高階模型思考中...（已等待 {elapsed}s｜模型：{model_name}）"
                                                )
                                            except discord.HTTPException:
                                                pass
                                            last_thinking_edit = now_t
                                finally:
                                    if next_task is not None and not next_task.done():
                                        next_task.cancel()
                                        try:
                                            await next_task
                                        except (asyncio.CancelledError, StopAsyncIteration, Exception):
                                            pass

                                if blocked_by_safety or not accumulated.strip():
                                    last_error = RuntimeError("SAFETY 或空回應")
                                    log_msg(
                                        f"⚠️ [{self.bot_label}] Key #{key_idx} 的 {model_name} "
                                        f"回傳空內容或觸發 SAFETY 過濾，立即切換下一個模型..."
                                    )
                                    continue

                                return accumulated, model_name, key_idx

                            else:
                                response = await asyncio.wait_for(
                                    client.aio.models.generate_content(
                                        model=model_name,
                                        contents=call_contents,
                                        config=config,
                                    ),
                                    timeout=timeout_sec,
                                )
                                reply_text, blocked_by_safety = extract_response_text_and_safety(response)
                                if blocked_by_safety or not reply_text.strip():
                                    last_error = RuntimeError("SAFETY 或空回應")
                                    log_msg(
                                        f"⚠️ [{self.bot_label}] Key #{key_idx} 的 {model_name} "
                                        f"回傳空內容或觸發 SAFETY 過濾，立即切換下一個模型..."
                                    )
                                    continue

                                return reply_text, model_name, key_idx

                        except APIError as e:
                            last_error = e
                            err_str = str(e).lower()
                            if e.code in (400, 403) and ("key" in err_str or "permission" in err_str):
                                dead_keys.add(key_idx)
                                log_msg(
                                    f"⚠️ [{self.bot_label}] API Key #{key_idx} 無效或受限 ({e.code})，立即切換下一把備援 Key..."
                                )
                                break
                            log_msg(
                                f"⚠️ [{self.bot_label}] Key #{key_idx} 的 {model_name} "
                                f"暫時無法使用 ({e.code})，立即切換下一個..."
                            )
                            continue
                        except asyncio.TimeoutError as te:
                            last_error = te
                            log_msg(
                                f"⏱️ [{self.bot_label}] Key #{key_idx} 的 {model_name} "
                                f"回應逾時 ({timeout_sec:.0f}s)，立即切換下一個..."
                            )
                            continue
                        except Exception as err:
                            last_error = err
                            log_msg(
                                f"⚠️ [{self.bot_label}] Key #{key_idx} 的 {model_name} "
                                f"發生連線或串流異常 ({type(err).__name__}: {err})，立即切換下一個..."
                            )
                            continue

            return None, None, None

        if use_streaming:
            reply_text, used_model, used_key_idx = await _execute_all_tiers()
        else:
            async with message.channel.typing():
                reply_text, used_model, used_key_idx = await _execute_all_tiers()

        if reply_text is not None and used_model is not None:
            final_text = reply_text
            if force_model:
                final_text += f"\n-# [測試資訊：Key #{used_key_idx} | {used_model}]"

            await self._send_final_discord_reply(message, final_text, status_msg=status_msg)

            memory_note = f" [附帶檔案: {', '.join(file_names)}]" if file_names else ""
            history.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=user_text + memory_note)],
                )
            )
            history.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=reply_text)],
                )
            )
            self.channel_last_active[channel_id] = time.time()
            return

        err_hint = getattr(last_error, "code", None) or (
            str(last_error) if last_error else "連線超時"
        )
        if force_model:
            fail_msg = (
                f"❌ 指定測試模型 `{force_model}` 暫時無法回應（原因：{err_hint}），"
                f"可能是該模型目前尖峰塞車、額度耗盡或名稱不支援。"
            )
        else:
            fail_msg = (
                f"所有 API Key 與模型的免費額度都用完或暫時塞車啦，晚點再找我聊！（狀態：{err_hint}）"
            )
        await self._send_final_discord_reply(message, fail_msg, status_msg=status_msg)

    async def on_ready(self):
        status_obj, activity_obj = self._build_discord_presence()
        await self.change_presence(status=status_obj, activity=activity_obj)
        await self._apply_profile_updates()

        key_tag = "獨立ProKey" if self.admin_mod.has_dedicated_keys else "共用Key"
        log_msg(
            f"✅ [{self.bot_label}] 已上線：{self.user} | 狀態：{self.presence_status} | "
            f"自動巡邏：{'開' if self.auto_mod else '關'} | 管理金鑰：{key_tag}"
        )

    def _extract_triggered_text(self, message: discord.Message) -> str | None:
        raw = message.content.strip()

        is_mentioned = self.user in message.mentions
        is_reply_to_bot = (
            message.reference is not None
            and isinstance(message.reference.resolved, discord.Message)
            and message.reference.resolved.author == self.user
        )
        if self.trigger_on_mention and (is_mentioned or is_reply_to_bot):
            cleaned = (
                raw.replace(f"<@{self.user.id}>", "")
                .replace(f"<@!{self.user.id}>", "")
                .strip()
            )
            for px in self.command_prefixes:
                if cleaned.lower().startswith(px.lower()):
                    cleaned = cleaned[len(px):].strip()
                    break
            return cleaned

        for px in self.command_prefixes:
            if raw.lower().startswith(px.lower()):
                return raw[len(px):].strip()

        if str(message.channel.id) in self.auto_reply_channel_ids:
            return raw

        return None

    async def on_message(self, message: discord.Message):
        if message.author.bot:
            return

        user_is_admin = self.is_user_admin(message.author)

        # 0. 背景自動巡邏
        if self.auto_mod and message.guild and not user_is_admin:
            asyncio.create_task(self.admin_mod.handle_automod(message, is_admin=False))

        clean_text = self._extract_triggered_text(message)
        if clean_text is None:
            return

        # 1. 內建基礎指令
        if clean_text.lower() in ("!help", "/help", "help", "指令", "幫助"):
            await self._send_final_discord_reply(message, self.build_help_message())
            return

        if clean_text.lower() in ("!clear", "/clear", "忘記對話"):
            self.channel_histories.pop(message.channel.id, None)
            self.channel_last_active.pop(message.channel.id, None)
            await message.reply("已清除這個頻道的對話記憶！")
            return

        # 2. 比對自訂指令
        for cmd in self.custom_commands:
            trig = cmd["trigger"]
            if clean_text.lower() == trig.lower() or clean_text.lower().startswith(trig.lower() + " "):
                rest_arg = clean_text[len(trig):].strip()
                if cmd["mode"] == "text":
                    await self._send_final_discord_reply(message, cmd["content"])
                    return
                else:
                    clean_text = f"{cmd['content']}\n{rest_arg}".strip() if rest_arg else cmd["content"]
                    break

        # 3. 管理員專屬：若內容屬於群組管理/群規指令，優先交由管理員工具模組執行（使用隔離的 admin_api_keys）
        if user_is_admin and message.guild and clean_text:
            handled = await self.admin_mod.execute_admin_command(message, clean_text, self.user.id)
            if handled:
                return

        # 4. 一般 AI 對話與檔案讀取流程（支援雙層分流路由 + 保底池）
        use_complex = False
        trigger_reason = ""
        force_model = None

        complex_cmd_match = re.match(r"^!(pro|complex|deep|think)(?:\s+(.*))?$", clean_text, re.IGNORECASE | re.DOTALL)
        if complex_cmd_match:
            use_complex = True
            trigger_reason = f"手動指令 !{complex_cmd_match.group(1).lower()}"
            clean_text = (complex_cmd_match.group(2) or "").strip()
        elif re.match(r"^!test(?:\s+|$)", clean_text, re.IGNORECASE):
            if not user_is_admin:
                await message.reply("⛔ `!test` 測試指令僅限機器人管理員使用！")
                return

            parts = clean_text.split(maxsplit=2)
            if len(parts) < 2:
                await message.reply("請輸入要測試的模型名稱，例如：`!test gemini-4-hydrogen 請寫快速排序`")
                return
            force_model = normalize_model_name(parts[1].strip())
            clean_text = parts[2].strip() if len(parts) == 3 else "請簡短自我介紹並報上你的模型名稱。"

        attachments_to_check = list(message.attachments)
        if (
            not attachments_to_check
            and message.reference is not None
            and isinstance(message.reference.resolved, discord.Message)
        ):
            attachments_to_check.extend(message.reference.resolved.attachments)

        if not clean_text and not attachments_to_check:
            await message.reply("找我有什麼事嗎？直接輸入想聊的內容，或輸入 `!help` 查看可用指令！")
            return

        file_parts: list[types.Part] = []
        file_names: list[str] = []
        has_pdf = False

        for att in attachments_to_check:
            filename_lower = att.filename.lower()
            matched_mime = next(
                (mime for ext, mime in SUPPORTED_MIMES.items() if filename_lower.endswith(ext)),
                None,
            )
            if not matched_mime:
                continue
            if att.size > MAX_FILE_BYTES:
                await message.reply(f"檔案 `{att.filename}` 超過 8MB 限制，先幫你跳過囉。")
                continue

            if filename_lower.endswith(".pdf"):
                has_pdf = True

            raw_bytes = await att.read()
            file_parts.append(types.Part.from_bytes(data=raw_bytes, mime_type=matched_mime))
            file_names.append(att.filename)

        prompt_text = clean_text if clean_text else "請幫我看看這個檔案的內容並說明重點。"
        guild_id = message.guild.id if message.guild else None

        if not force_model and not use_complex and is_complex_query(prompt_text):
            use_complex = True
            trigger_reason = "自動偵測複雜推理／程式／長文任務"

        try:
            await self.generate_and_send_reply(
                message=message,
                user_text=f"{message.author.display_name}：{prompt_text}",
                file_parts=file_parts,
                file_names=file_names,
                guild_id=guild_id,
                use_complex=use_complex,
                trigger_reason=trigger_reason,
                has_pdf=has_pdf,
                force_model=force_model,
            )
        except Exception as e:
            log_msg(f"❌ [{self.bot_label}] 發生錯誤：{e}")
            await message.reply("讀取內容或連線大腦時發生了一點小問題，請稍後再試。")


class BotClusterManager:
    """管理多個 Discord 機器人的生命週期，支援從網頁後台熱重載"""

    def __init__(self):
        self.active_bots: list[GeminiDiscordBot] = []
        self.bot_tasks: list[asyncio.Task] = []
        self.lock = asyncio.Lock()

    async def start_from_config(self):
        async with self.lock:
            await self.stop_all()

            if not os.path.exists(CONFIG_FILE):
                log_msg(f"⚠️ 找不到 {CONFIG_FILE}，等待透過網頁後台建立設定...")
                return

            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                bot_configs = json.load(f)

            for cfg in bot_configs:
                name = cfg.get("name", "未命名")
                if not cfg.get("enabled", True):
                    log_msg(f"⏭️ [{name}] 已設為停用，跳過啟動。")
                    continue
                token = cfg.get("discord_token", "").strip()
                if "貼上" in token or not token or token == "DISCORD_BOT_TOKEN":
                    log_msg(f"⚠️ [{name}] 尚未填入真實 Discord Token，自動跳過。")
                    continue

                valid_keys = extract_valid_api_keys(cfg, "gemini_api_keys")
                admin_keys = extract_valid_api_keys(cfg, "admin_api_keys")

                if not valid_keys and not admin_keys:
                    log_msg(f"⚠️ [{name}] 沒有任何有效的 Gemini API Key，自動跳過。")
                    continue

                # 若只填了 admin_api_keys 沒填一般 keys，則自動共用
                if not valid_keys:
                    valid_keys = admin_keys

                bot = GeminiDiscordBot(cfg, valid_keys, admin_keys)
                self.active_bots.append(bot)
                task = asyncio.create_task(self._run_single_bot(bot))
                self.bot_tasks.append(task)

            log_msg(f"🚀 目前已啟動 {len(self.active_bots)} 個 Discord 機器人實例。")

    async def _run_single_bot(self, bot: GeminiDiscordBot):
        try:
            await bot.start(bot.discord_token)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            log_msg(f"❌ [{bot.bot_label}] 連線異常或中斷：{e}")

    async def stop_all(self):
        if not self.active_bots:
            return
        log_msg("🔄 正在優雅關閉現有機器人連線以套用新設定...")
        for bot in self.active_bots:
            try:
                await bot.close()
            except Exception:
                pass
        for task in self.bot_tasks:
            task.cancel()
        await asyncio.gather(*self.bot_tasks, return_exceptions=True)
        self.active_bots.clear()
        self.bot_tasks.clear()


# ==================== 內建超輕量網頁管理後台 (Port 9999) ====================

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Discord Gemini AI 機器人控制台</title>
<style>
  :root { --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8; --primary: #3b82f6; --primary-hover: #2563eb; --danger: #ef4444; --success: #10b981; }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans TC", sans-serif; }
  body { background: var(--bg); color: var(--text); margin: 0; padding: 20px; line-height: 1.5; }
  .container { max-width: 1120px; margin: 0 auto; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px; }
  h1 { font-size: 1.4rem; margin: 0; display: flex; align-items: center; gap: 8px; }
  .badge { background: rgba(16,185,129,0.15); color: var(--success); border: 1px solid rgba(16,185,129,0.4); padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; }
  button { background: var(--primary); color: #fff; border: none; padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 0.9rem; font-weight: 500; transition: 0.15s; }
  button:hover { background: var(--primary-hover); }
  button.secondary { background: #334155; }
  button.secondary:hover { background: #475569; }
  button.success { background: var(--success); }
  button.success:hover { background: #059669; }
  button.danger { background: rgba(239,68,68,0.15); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }
  button.danger:hover { background: var(--danger); color: #fff; }
  button.sm { padding: 4px 10px; font-size: 0.8rem; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 18px; }
  .card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; padding-bottom: 10px; border-bottom: 1px solid var(--border); }
  .section-title { font-size: 0.92rem; font-weight: 600; color: #cbd5e1; margin: 18px 0 10px 0; padding-left: 8px; border-left: 3px solid var(--primary); }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }
  .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }
  label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 5px; font-weight: 500; }
  input[type="text"], input[type="password"], select, textarea { width: 100%; background: #0f172a; border: 1px solid var(--border); color: var(--text); padding: 8px 11px; border-radius: 8px; font-size: 0.9rem; }
  input:focus, select:focus, textarea:focus { outline: none; border-color: var(--primary); }
  textarea { resize: vertical; min-height: 74px; }
  .list-item { display: flex; gap: 6px; margin-bottom: 6px; align-items: center; }
  .cmd-box { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-bottom: 8px; }
  .cmd-row { display: grid; grid-template-columns: 140px 145px 1fr auto; gap: 8px; align-items: center; }
  @media (max-width: 720px) { .cmd-row { grid-template-columns: 1fr; } }
  .switch-wrap { display: flex; align-items: center; gap: 8px; font-weight: 600; cursor: pointer; }
  input[type="checkbox"] { width: 18px; height: 18px; accent-color: var(--success); cursor: pointer; }
  .status-bar { display: flex; flex-wrap: wrap; gap: 16px; font-size: 0.88rem; color: var(--muted); }
  .status-bar span strong { color: var(--text); }
  .log-box { background: #090d16; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; color: #cbd5e1; max-height: 220px; overflow-y: auto; white-space: pre-wrap; }
  #loginModal { position: fixed; inset: 0; background: rgba(15,23,42,0.92); display: flex; align-items: center; justify-content: center; z-index: 50; }
  .login-box { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 28px; width: 90%; max-width: 380px; }
  .toast { position: fixed; bottom: 20px; right: 20px; background: var(--success); color: #fff; padding: 10px 18px; border-radius: 8px; font-weight: 500; display: none; z-index: 60; box-shadow: 0 10px 25px rgba(0,0,0,0.4); }
</style>
</head>
<body>

<div id="loginModal" style="display:none;">
  <div class="login-box">
    <h2 style="margin-top:0;">🔐 機器人管理後台</h2>
    <p style="color:var(--muted); font-size:0.9rem;">請輸入管理密碼（預設為 <code>admin</code>）</p>
    <input type="password" id="loginPwd" placeholder="輸入密碼" onkeydown="if(event.key==='Enter') doLogin()">
    <p id="loginErr" style="color:#f87171; font-size:0.85rem; display:none;">密碼錯誤，請重試。</p>
    <button style="width:100%; margin-top:12px;" onclick="doLogin()">登入控制台</button>
  </div>
</div>

<div class="container" id="mainApp" style="display:none;">
  <header>
    <h1>🤖 Discord Gemini 控制台 <span class="badge">Port 9999</span></h1>
    <div class="toolbar">
      <button class="secondary" onclick="addBot()">＋ 新增機器人</button>
      <button class="secondary" onclick="clearAllMemory()">🧹 清空對話記憶</button>
      <button class="secondary" onclick="changePassword()">🔑 修改後台密碼</button>
      <button class="success" onclick="saveAndReload()">💾 儲存並熱重載機器人</button>
    </div>
  </header>

  <div class="card">
    <div class="status-bar" id="statusBar">載入運行狀態中...</div>
  </div>

  <div id="botsContainer"></div>

  <div class="card">
    <div class="card-header">
      <strong>📜 即時運行日誌（自動更新）</strong>
      <button class="secondary sm" onclick="fetchStatus()">立即重新整理</button>
    </div>
    <div class="log-box" id="logBox">載入中...</div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
let botsData = [];

function showToast(msg, isErr = false) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.style.background = isErr ? '#ef4444' : '#10b981';
  t.style.display = 'block';
  setTimeout(() => { t.style.display = 'none'; }, 3200);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (res.status === 401) {
    document.getElementById('mainApp').style.display = 'none';
    document.getElementById('loginModal').style.display = 'flex';
    throw new Error('Unauthorized');
  }
  return res;
}

async function doLogin() {
  const pwd = document.getElementById('loginPwd').value;
  const res = await fetch('/api/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ password: pwd })
  });
  if (res.ok) {
    document.getElementById('loginErr').style.display = 'none';
    document.getElementById('loginModal').style.display = 'none';
    document.getElementById('mainApp').style.display = 'block';
    initApp();
  } else {
    document.getElementById('loginErr').style.display = 'block';
  }
}

async function initApp() {
  await loadBots();
  await fetchStatus();
  setInterval(fetchStatus, 5000);
}

async function loadBots() {
  const res = await apiFetch('/api/bots');
  botsData = await res.json();
  renderBots();
}

async function fetchStatus() {
  try {
    const res = await apiFetch('/api/status');
    const data = await res.json();
    const botNames = data.active_bots.length
      ? data.active_bots.map(b => `${b.name} (${b.online ? '🟢在線' : '🟡連線中'} | ${b.keys}把Key | ${b.channels}頻道記憶)`).join(' ／ ')
      : '目前無啟用中的機器人';
    document.getElementById('statusBar').innerHTML = `
      <span><strong>運行實例：</strong>${botNames}</span>
      <span><strong>系統記憶體：</strong>${data.mem_info}</span>
    `;
    const logBox = document.getElementById('logBox');
    logBox.textContent = data.logs.join('\\n') || '尚無日誌紀錄';
    logBox.scrollTop = logBox.scrollHeight;
  } catch (e) {}
}

function escapeHtml(str) {
  return String(str ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function renderBots() {
  const container = document.getElementById('botsContainer');
  container.innerHTML = '';
  botsData.forEach((bot, idx) => {
    if (bot.trigger_on_mention === undefined) bot.trigger_on_mention = true;
    if (bot.auto_mod === undefined) bot.auto_mod = true;
    if (!Array.isArray(bot.command_prefixes)) bot.command_prefixes = [];
    if (!Array.isArray(bot.auto_reply_channel_ids)) bot.auto_reply_channel_ids = [];
    if (!Array.isArray(bot.custom_commands)) bot.custom_commands = [];
    if (!Array.isArray(bot.admin_api_keys)) bot.admin_api_keys = [];
    if (!Array.isArray(bot.models) || bot.models.length === 0) bot.models = ['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemini-2.5-flash-lite'];
    if (!Array.isArray(bot.pro_models) || bot.pro_models.length === 0) bot.pro_models = ['gemini-4-hydrogen', 'gemini-3.8-flash', 'gemini-3.6-flash', 'gemini-3-flash'];
    if (!Array.isArray(bot.fallback_models)) bot.fallback_models = ['gemma-4-31b-it', 'gemma-4-26b-a4b-it'];
    if (!Array.isArray(bot.admin_models)) bot.admin_models = ['gemini-3.8-flash', 'gemini-3.5-flash-lite', 'gemini-3.1-flash-lite'];
    if (!bot.presence_status) bot.presence_status = 'online';
    if (!bot.activity_type) bot.activity_type = 'playing';

    const keysHtml = (bot.gemini_api_keys || []).map((k, kIdx) => `
      <div class="list-item">
        <input type="text" value="${escapeHtml(k)}" placeholder="貼上日常免費 API Key" onchange="botsData[${idx}].gemini_api_keys[${kIdx}]=this.value">
        <button class="secondary sm" title="上移" onclick="moveItem(${idx},'gemini_api_keys',${kIdx},-1)">↑</button>
        <button class="danger sm" onclick="removeItem(${idx},'gemini_api_keys',${kIdx})">✕</button>
      </div>
    `).join('');

    const adminKeysHtml = (bot.admin_api_keys || []).map((k, kIdx) => `
      <div class="list-item">
        <input type="text" value="${escapeHtml(k)}" placeholder="貼上管理員專用 Pro API Key（留空則共用一般 Key）" onchange="botsData[${idx}].admin_api_keys[${kIdx}]=this.value">
        <button class="secondary sm" title="上移" onclick="moveItem(${idx},'admin_api_keys',${kIdx},-1)">↑</button>
        <button class="danger sm" onclick="removeItem(${idx},'admin_api_keys',${kIdx})">✕</button>
      </div>
    `).join('');

    const modelsHtml = (bot.models || []).map((m, mIdx) => `
      <div class="list-item">
        <input type="text" value="${escapeHtml(m)}" onchange="botsData[${idx}].models[${mIdx}]=this.value">
        <button class="secondary sm" title="上移優先權" onclick="moveItem(${idx},'models',${mIdx},-1)">↑</button>
        <button class="secondary sm" title="下移優先權" onclick="moveItem(${idx},'models',${mIdx},1)">↓</button>
        <button class="danger sm" onclick="removeItem(${idx},'models',${mIdx})">✕</button>
      </div>
    `).join('');

    const proModelsHtml = (bot.pro_models || []).map((m, mIdx) => `
      <div class="list-item">
        <input type="text" value="${escapeHtml(m)}" onchange="botsData[${idx}].pro_models[${mIdx}]=this.value">
        <button class="secondary sm" title="上移優先權" onclick="moveItem(${idx},'pro_models',${mIdx},-1)">↑</button>
        <button class="secondary sm" title="下移優先權" onclick="moveItem(${idx},'pro_models',${mIdx},1)">↓</button>
        <button class="danger sm" onclick="removeItem(${idx},'pro_models',${mIdx})">✕</button>
      </div>
    `).join('');

    const fallbackModelsHtml = (bot.fallback_models || []).map((m, mIdx) => `
      <div class="list-item">
        <input type="text" value="${escapeHtml(m)}" onchange="botsData[${idx}].fallback_models[${mIdx}]=this.value">
        <button class="secondary sm" title="上移優先權" onclick="moveItem(${idx},'fallback_models',${mIdx},-1)">↑</button>
        <button class="secondary sm" title="下移優先權" onclick="moveItem(${idx},'fallback_models',${mIdx},1)">↓</button>
        <button class="danger sm" onclick="removeItem(${idx},'fallback_models',${mIdx})">✕</button>
      </div>
    `).join('');

    const adminModelsHtml = (bot.admin_models || []).map((m, mIdx) => `
      <div class="list-item">
        <input type="text" value="${escapeHtml(m)}" onchange="botsData[${idx}].admin_models[${mIdx}]=this.value">
        <button class="secondary sm" title="上移優先權" onclick="moveItem(${idx},'admin_models',${mIdx},-1)">↑</button>
        <button class="secondary sm" title="下移優先權" onclick="moveItem(${idx},'admin_models',${mIdx},1)">↓</button>
        <button class="danger sm" onclick="removeItem(${idx},'admin_models',${mIdx})">✕</button>
      </div>
    `).join('');

    const adminsHtml = (bot.admin_user_ids || []).map((uid, uIdx) => `
      <div class="list-item">
        <input type="text" value="${escapeHtml(uid)}" placeholder="輸入 Discord 純數字使用者 ID" onchange="botsData[${idx}].admin_user_ids[${uIdx}]=this.value">
        <button class="danger sm" onclick="removeItem(${idx},'admin_user_ids',${uIdx})">✕</button>
      </div>
    `).join('');

    const prefixesHtml = bot.command_prefixes.map((px, pIdx) => `
      <div class="list-item">
        <input type="text" value="${escapeHtml(px)}" placeholder="例如 !ai 或 ? 或 ." onchange="botsData[${idx}].command_prefixes[${pIdx}]=this.value">
        <button class="danger sm" onclick="removeItem(${idx},'command_prefixes',${pIdx})">✕</button>
      </div>
    `).join('');

    const channelsHtml = bot.auto_reply_channel_ids.map((cid, cIdx) => `
      <div class="list-item">
        <input type="text" value="${escapeHtml(cid)}" placeholder="輸入 Discord 頻道純數字 ID" onchange="botsData[${idx}].auto_reply_channel_ids[${cIdx}]=this.value">
        <button class="danger sm" onclick="removeItem(${idx},'auto_reply_channel_ids',${cIdx})">✕</button>
      </div>
    `).join('');

    const customCmdsHtml = bot.custom_commands.map((cmd, cIdx) => `
      <div class="cmd-box">
        <div class="cmd-row">
          <input type="text" value="${escapeHtml(cmd.trigger)}" placeholder="指令 (如 !rules)" onchange="botsData[${idx}].custom_commands[${cIdx}].trigger=this.value">
          <select onchange="botsData[${idx}].custom_commands[${cIdx}].mode=this.value">
            <option value="text" ${cmd.mode==='text'?'selected':''}>⚡ 固定回覆 (0消耗)</option>
            <option value="prompt" ${cmd.mode==='prompt'?'selected':''}>🧠 AI 提示詞模板</option>
          </select>
          <input type="text" value="${escapeHtml(cmd.desc || '')}" placeholder="指令簡短說明 (顯示於 !help)" onchange="botsData[${idx}].custom_commands[${cIdx}].desc=this.value">
          <button class="danger sm" onclick="removeItem(${idx},'custom_commands',${cIdx})">刪除</button>
        </div>
        <div style="margin-top:8px;">
          <textarea style="min-height:54px;" placeholder="輸入固定回覆的內容，或 AI 提示詞前綴" onchange="botsData[${idx}].custom_commands[${cIdx}].content=this.value">${escapeHtml(cmd.content)}</textarea>
        </div>
      </div>
    `).join('');

    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      <div class="card-header">
        <label class="switch-wrap">
          <input type="checkbox" ${bot.enabled ? 'checked' : ''} onchange="botsData[${idx}].enabled=this.checked">
          <span>機器人 #${idx + 1}：${escapeHtml(bot.name || '未命名')}</span>
        </label>
        <button class="danger sm" onclick="deleteBot(${idx})">🗑️ 刪除此機器人</button>
      </div>

      <div class="grid-2">
        <div>
          <label>控制台標籤名稱</label>
          <input type="text" value="${escapeHtml(bot.name)}" onchange="botsData[${idx}].name=this.value; renderBots();">
        </div>
        <div>
          <label>Discord Bot Token</label>
          <input type="text" value="${escapeHtml(bot.discord_token)}" placeholder="貼上 Discord Bot Token" onchange="botsData[${idx}].discord_token=this.value">
        </div>
      </div>

      <div class="section-title">🛡️ AI 群組管理員與背景巡邏</div>
      <div style="margin-bottom: 10px;">
        <label class="switch-wrap" style="font-weight:400; color:var(--text);">
          <input type="checkbox" ${bot.auto_mod ? 'checked' : ''} onchange="botsData[${idx}].auto_mod=this.checked">
          <span>開啟<strong>背景自動巡邏</strong>（偵測短時間連發洗版、超長訊息或外部連結並依群規自動處罰；管理員可直接 @Bot 用自然語言下指令或設定群規）</span>
        </label>
      </div>

      <div class="section-title">📣 呼叫觸發模式</div>
      <div style="margin-bottom: 10px;">
        <label class="switch-wrap" style="font-weight:400; color:var(--text);">
          <input type="checkbox" ${bot.trigger_on_mention ? 'checked' : ''} onchange="botsData[${idx}].trigger_on_mention=this.checked">
          <span>允許透過 <strong>@Tag 提及</strong> 或 <strong>直接回覆機器人訊息</strong> 呼叫</span>
        </label>
      </div>
      <div class="grid-2">
        <div>
          <label>自訂觸發前綴（例如 <code>!ai</code>、<code>?</code>，留空則不啟用前綴）</label>
          ${prefixesHtml}
          <button class="secondary sm" onclick="addItem(${idx},'command_prefixes','!ai')">＋ 新增觸發前綴</button>
        </div>
        <div>
          <label>免前綴專屬頻道 ID（在此頻道內直接發言即自動回覆）</label>
          ${channelsHtml}
          <button class="secondary sm" onclick="addItem(${idx},'auto_reply_channel_ids','')">＋ 新增免前綴頻道</button>
        </div>
      </div>

      <div class="section-title">⚡ 自訂專屬指令（支援零額度固定回覆 ＆ AI 提示詞捷徑）</div>
      <div>
        ${customCmdsHtml}
        <button class="secondary sm" onclick="addCustomCmd(${idx})">＋ 新增自訂指令</button>
      </div>

      <div class="section-title">🎭 線上狀態與個人資料（名稱 / 頭像 / 個人簡介＋自動附邀請連結）</div>
      <div class="grid-3">
        <div>
          <label>在線狀態燈號</label>
          <select onchange="botsData[${idx}].presence_status=this.value">
            <option value="online" ${bot.presence_status==='online'?'selected':''}>🟢 在線 (Online)</option>
            <option value="idle" ${bot.presence_status==='idle'?'selected':''}>🌙 閒置 (Idle)</option>
            <option value="dnd" ${bot.presence_status==='dnd'?'selected':''}>⛔ 請勿打擾 (DND)</option>
            <option value="invisible" ${bot.presence_status==='invisible'?'selected':''}>👻 隱身離線 (Invisible)</option>
          </select>
        </div>
        <div>
          <label>活動狀態類型</label>
          <select onchange="botsData[${idx}].activity_type=this.value">
            <option value="playing" ${bot.activity_type==='playing'?'selected':''}>🎮 正在玩 (Playing)</option>
            <option value="watching" ${bot.activity_type==='watching'?'selected':''}>📺 正在看 (Watching)</option>
            <option value="listening" ${bot.activity_type==='listening'?'selected':''}>🎧 正在聽 (Listening)</option>
            <option value="competing" ${bot.activity_type==='competing'?'selected':''}>🏆 正在競爭 (Competing)</option>
            <option value="custom" ${bot.activity_type==='custom'?'selected':''}>💬 自訂狀態文字 (Custom)</option>
          </select>
        </div>
        <div>
          <label>活動狀態文字（留空則不顯示）</label>
          <input type="text" value="${escapeHtml(bot.activity_text || '')}" placeholder="例如：!help to help" onchange="botsData[${idx}].activity_text=this.value">
        </div>
      </div>
      <div class="grid-2" style="margin-top:10px;">
        <div>
          <label>Discord 帳號名稱（留空維持原樣）</label>
          <input type="text" value="${escapeHtml(bot.profile_username || '')}" placeholder="例如：Yuan-AI" onchange="botsData[${idx}].profile_username=this.value">
        </div>
        <div>
          <label>Discord 頭像圖片網址 URL（支援 PNG / JPG 直連）</label>
          <input type="text" value="${escapeHtml(bot.profile_avatar_url || '')}" placeholder="https://example.com/avatar.png" onchange="botsData[${idx}].profile_avatar_url=this.value">
        </div>
      </div>
      <div style="margin-top:10px;">
        <label>機器人個人簡介 About Me（啟動時會自動附加此機器人的管理員邀請連結，上限 400 字）</label>
        <textarea style="min-height:60px;" maxlength="400" placeholder="輸入機器人的自我介紹..." onchange="botsData[${idx}].profile_bio=this.value">${escapeHtml(bot.profile_bio || '')}</textarea>
      </div>

      <div class="section-title">🔑 API 金鑰隔離、模型路由與人設</div>
      <div class="grid-3">
        <div>
          <label>日常對話免費 API Keys</label>
          ${keysHtml}
          <button class="secondary sm" onclick="addItem(${idx},'gemini_api_keys','')">＋ 新增日常 Key</button>
        </div>
        <div>
          <label>🛡️ 管理員專用 API Keys（額度隔離）</label>
          ${adminKeysHtml}
          <button class="secondary sm" onclick="addItem(${idx},'admin_api_keys','')">＋ 新增管理專用 Key</button>
        </div>
        <div>
          <label>管理員 Discord ID 白名單</label>
          ${adminsHtml}
          <button class="secondary sm" onclick="addItem(${idx},'admin_user_ids','')">＋ 新增管理員 ID</button>
        </div>
      </div>

      <div class="grid-2" style="margin-top:12px;">
        <div>
          <label>💬 日常預設模型池（Daily Pool：一般閒聊 / 30s 超時）</label>
          ${modelsHtml}
          <button class="secondary sm" onclick="addItem(${idx},'models','gemini-3.5-flash-lite')">＋ 新增日常模型</button>
        </div>
        <div>
          <label>🧠 複雜推理模型池（Complex Pool：!pro 與自動分流 / 串流 120s）</label>
          ${proModelsHtml}
          <button class="secondary sm" onclick="addItem(${idx},'pro_models','gemini-4-hydrogen')">＋ 新增複雜推理模型</button>
        </div>
        <div>
          <label>🛟 保底模型池（Fallback Pool：自動截斷最近 4 輪防 16K TPM）</label>
          ${fallbackModelsHtml}
          <button class="secondary sm" onclick="addItem(${idx},'fallback_models','gemma-4-31b-it')">＋ 新增保底模型</button>
        </div>
        <div>
          <label>🛡️ 管理員執法與巡邏模型順序</label>
          ${adminModelsHtml}
          <button class="secondary sm" onclick="addItem(${idx},'admin_models','gemini-3.8-flash')">＋ 新增管理模型</button>
        </div>
      </div>

      <div style="margin-top:12px;">
        <label>System Prompt（機器人人設與回覆規則）</label>
        <textarea onchange="botsData[${idx}].system_prompt=this.value">${escapeHtml(bot.system_prompt)}</textarea>
      </div>
    `;
    container.appendChild(card);
  });
}

function addItem(botIdx, field, defaultVal) {
  if (!Array.isArray(botsData[botIdx][field])) botsData[botIdx][field] = [];
  botsData[botIdx][field].push(defaultVal);
  renderBots();
}

function addCustomCmd(botIdx) {
  if (!Array.isArray(botsData[botIdx].custom_commands)) botsData[botIdx].custom_commands = [];
  botsData[botIdx].custom_commands.push({
    trigger: "!info",
    mode: "text",
    desc: "查看伺服器資訊",
    content: "歡迎使用 Yuan-AI！直接 @我 就能聊天或問問題。"
  });
  renderBots();
}

function removeItem(botIdx, field, itemIdx) {
  botsData[botIdx][field].splice(itemIdx, 1);
  renderBots();
}

function moveItem(botIdx, field, itemIdx, dir) {
  const arr = botsData[botIdx][field];
  const target = itemIdx + dir;
  if (target < 0 || target >= arr.length) return;
  [arr[itemIdx], arr[target]] = [arr[target], arr[itemIdx]];
  renderBots();
}

function addBot() {
  botsData.push({
    name: "新機器人",
    enabled: true,
    auto_mod: true,
    discord_token: "",
    trigger_on_mention: true,
    command_prefixes: ["!ai"],
    auto_reply_channel_ids: [],
    custom_commands: [],
    presence_status: "online",
    activity_type: "playing",
    activity_text: "輸入 !help 查看指令",
    profile_username: "",
    profile_avatar_url: "",
    profile_bio: "",
    gemini_api_keys: [""],
    admin_api_keys: [],
    admin_user_ids: [],
    models: ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"],
    pro_models: ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3-flash"],
    fallback_models: ["gemma-4-31b-it", "gemma-4-26b-a4b-it"],
    admin_models: ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
    system_prompt: "你是一個駐紮在 Discord 群組裡的友善 AI 夥伴，請使用自然、流暢的繁體中文回覆。日常閒聊保持輕鬆簡潔；但當使用者明確要求執行任務（如背誦、列舉數據、寫程式、計算、深度分析）或詢問爭議話題時，必須完整、正面且直率地給出結果與明確觀點，嚴禁打太極、裝傻，或以「太長沒意義」、「不能當飯吃」等藉口敷衍省略。請勿使用 LaTeX 或 $ 符號包裹數學公式，直接用純文字與常見符號（如 cos(x)、x²、√）表示即可。"
  });
  renderBots();
}

function deleteBot(idx) {
  if (!confirm(`確定要刪除「${botsData[idx].name || '此機器人'}」嗎？`)) return;
  botsData.splice(idx, 1);
  renderBots();
}

async function saveAndReload() {
  try {
    const res = await apiFetch('/api/bots', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(botsData)
    });
    if (res.ok) {
      showToast('✅ 設定已儲存並完成機器人熱重載！');
      setTimeout(fetchStatus, 1500);
    } else {
      showToast('❌ 儲存失敗，請檢查欄位內容。', true);
    }
  } catch (e) {}
}

async function clearAllMemory() {
  const res = await apiFetch('/api/clear_memory', { method: 'POST' });
  if (res.ok) {
    showToast('🧹 已清空所有頻道的對話記憶！');
    fetchStatus();
  }
}

async function changePassword() {
  const newPwd = prompt('請輸入新的後台登入密碼（不限長度與複雜度，不可為空）：');
  if (newPwd === null) return;
  if (newPwd.length === 0) {
    alert('密碼不能為空白！');
    return;
  }
  const res = await apiFetch('/api/password', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ password: newPwd })
  });
  if (res.ok) showToast('🔑 後台登入密碼已更新！');
}

(async () => {
  try {
    const res = await fetch('/api/bots');
    if (res.status === 401) {
      document.getElementById('loginModal').style.display = 'flex';
    } else if (res.ok) {
      document.getElementById('mainApp').style.display = 'block';
      botsData = await res.json();
      renderBots();
      await fetchStatus();
      setInterval(fetchStatus, 5000);
    }
  } catch (e) {}
})();
</script>
</body>
</html>
"""


class WebAdminServer:
    """超輕量 aiohttp 網頁後台，與機器人共用同一個 asyncio 事件迴圈"""

    def __init__(self, cluster: BotClusterManager):
        self.cluster = cluster
        self.password = load_web_password()
        self.valid_tokens: set[str] = set()

    def _is_authenticated(self, request: web.Request) -> bool:
        token = request.cookies.get("admin_session", "")
        return token in self.valid_tokens

    async def handle_index(self, request: web.Request):
        return web.Response(text=HTML_PAGE, content_type="text/html")

    async def handle_login(self, request: web.Request):
        data = await request.json()
        pwd = str(data.get("password", ""))
        if secrets.compare_digest(pwd, self.password):
            token = secrets.token_hex(24)
            self.valid_tokens.add(token)
            resp = web.json_response({"ok": True})
            resp.set_cookie("admin_session", token, httponly=True, max_age=86400 * 7)
            return resp
        return web.json_response({"error": "Invalid password"}, status=401)

    async def handle_get_bots(self, request: web.Request):
        if not self._is_authenticated(request):
            return web.json_response({"error": "Unauthorized"}, status=401)
        if not os.path.exists(CONFIG_FILE):
            return web.json_response([])
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            return web.json_response(json.load(f))

    async def handle_save_bots(self, request: web.Request):
        if not self._is_authenticated(request):
            return web.json_response({"error": "Unauthorized"}, status=401)
        new_configs = await request.json()
        if not isinstance(new_configs, list):
            return web.json_response({"error": "Invalid format"}, status=400)

        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(new_configs, f, ensure_ascii=False, indent=2)

        log_msg("🌐 收到網頁後台設定更新，正在執行熱重載...")
        await self.cluster.start_from_config()
        return web.json_response({"ok": True})

    async def handle_status(self, request: web.Request):
        if not self._is_authenticated(request):
            return web.json_response({"error": "Unauthorized"}, status=401)

        bots_info = [
            {
                "name": b.bot_label,
                "online": b.is_ready(),
                "keys": len(b.ai_clients),
                "channels": len(b.channel_histories),
            }
            for b in self.cluster.active_bots
        ]

        mem_info = "N/A"
        if os.path.exists("/proc/meminfo"):
            try:
                with open("/proc/meminfo", "r") as f:
                    lines = {line.split(":")[0]: int(line.split()[1]) for line in f if ":" in line}
                total_mb = lines.get("MemTotal", 0) // 1024
                avail_mb = lines.get("MemAvailable", 0) // 1024
                used_mb = total_mb - avail_mb
                mem_info = f"已用 {used_mb} MB / 總計 {total_mb} MB"
            except Exception:
                pass

        return web.json_response({
            "active_bots": bots_info,
            "mem_info": mem_info,
            "logs": list(LOG_BUFFER),
        })

    async def handle_clear_memory(self, request: web.Request):
        if not self._is_authenticated(request):
            return web.json_response({"error": "Unauthorized"}, status=401)
        for b in self.cluster.active_bots:
            b.channel_histories.clear()
            b.channel_last_active.clear()
        log_msg("🧹 管理員已透過網頁後台清空所有機器人的對話記憶。")
        return web.json_response({"ok": True})

    async def handle_change_password(self, request: web.Request):
        if not self._is_authenticated(request):
            return web.json_response({"error": "Unauthorized"}, status=401)
        data = await request.json()
        new_pwd = str(data.get("password", ""))
        if not new_pwd:
            return web.json_response({"error": "Empty password"}, status=400)
        self.password = new_pwd
        save_web_password(new_pwd)
        log_msg("🔑 網頁管理後台密碼已透過介面更新。")
        return web.json_response({"ok": True})

    async def start(self):
        app = web.Application()
        app.router.add_get("/", self.handle_index)
        app.router.add_post("/api/login", self.handle_login)
        app.router.add_get("/api/bots", self.handle_get_bots)
        app.router.add_post("/api/bots", self.handle_save_bots)
        app.router.add_get("/api/status", self.handle_status)
        app.router.add_post("/api/clear_memory", self.handle_clear_memory)
        app.router.add_post("/api/password", self.handle_change_password)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", WEB_PORT)
        await site.start()
        log_msg(f"🌐 網頁管理後台已啟動：http://0.0.0.0:{WEB_PORT} （預設密碼：admin）")


async def main():
    cluster = BotClusterManager()
    web_admin = WebAdminServer(cluster)

    await web_admin.start()
    await cluster.start_from_config()

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        await cluster.stop_all()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n收到中斷指令，所有機器人與網頁後台已安全離線。")