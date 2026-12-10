import asyncio
import json
import os
import re
import time
from collections import defaultdict, deque
from datetime import timedelta
import discord
from google import genai
from google.genai import types

RULES_FILE = "rules.json"

BLOCKED_ZERO_QUOTA_MODELS = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-3.1-pro",
)

DEFAULT_ADMIN_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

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


def _make_http_options(timeout_ms: int) -> types.HttpOptions:
    try:
        return types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
    except Exception:
        return types.HttpOptions(timeout=timeout_ms)


def _is_blocked_model(model_name: str) -> bool:
    lowered = model_name.strip().lower()
    return any(lowered == b or lowered.startswith(b + "-") for b in BLOCKED_ZERO_QUOTA_MODELS)


def _is_safety_or_empty(response) -> bool:
    if response is None:
        return True
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        reason = getattr(cand, "finish_reason", None)
        if reason is not None and "SAFETY" in str(reason).upper():
            return True
    try:
        txt = response.text
    except Exception:
        txt = ""
    return not (txt and txt.strip())


def load_rules() -> dict:
    if not os.path.exists(RULES_FILE):
        return {}
    with open(RULES_FILE, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}


def save_rules(rules_data: dict):
    with open(RULES_FILE, "w", encoding="utf-8") as f:
        json.dump(rules_data, f, ensure_ascii=False, indent=2)


def get_guild_rules_text(guild_id: int) -> str:
    rules = load_rules().get(str(guild_id), [])
    if not rules:
        return "目前尚未設定任何自訂群規。"
    return "\n".join([f"{i+1}. {r}" for i, r in enumerate(rules)])


class AdminModManager:
    """獨立封裝 AI 群組管理員功能：支援專屬 Pro API Key 隔離、動態群規、工具呼叫與背景洗版巡邏"""

    def __init__(
        self,
        bot_label: str,
        admin_models: list[str],
        fallback_models: list[str],
        admin_keys: list[str],
        fallback_keys: list[str],
        log_fn,
    ):
        self.bot_label = bot_label
        raw_pool = admin_models if admin_models else fallback_models
        filtered = [
            m.strip()
            for m in raw_pool
            if isinstance(m, str)
            and m.strip()
            and not m.strip().lower().startswith("gemma")
            and not _is_blocked_model(m)
        ]
        self.models = filtered or list(DEFAULT_ADMIN_MODELS)

        # 優先使用獨立的 admin_api_keys，若未填寫則自動沿用一般備援金鑰；若有填寫則將一般金鑰接在後方作最終保底
        if admin_keys:
            self.api_keys = list(dict.fromkeys(admin_keys + fallback_keys))
            self.has_dedicated_keys = True
        else:
            self.api_keys = fallback_keys
            self.has_dedicated_keys = False

        self.log = log_fn
        self.key_idx = 0

        # 滑動窗口記錄發言時間（偵測短時間連發洗版）
        self.user_msg_times: dict[tuple[int, int], deque[float]] = defaultdict(lambda: deque(maxlen=15))
        self.automod_cooldown: dict[tuple[int, int], float] = {}

    def _next_client(self) -> genai.Client:
        key = self.api_keys[self.key_idx % len(self.api_keys)]
        self.key_idx += 1
        return genai.Client(api_key=key, http_options=_make_http_options(30000))

    async def _run_gemini_async(
        self,
        contents: str,
        system_instruction: str,
        tools: list | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ):
        last_err = None
        for model_name in self.models:
            # lite 系列模型不支援 thinking_config，先排除避免 400 INVALID_ARGUMENT
            supports_thinking = "lite" not in model_name.lower()

            for _ in range(len(self.api_keys)):
                client = self._next_client()
                cfg_kwargs = {
                    "system_instruction": system_instruction,
                    "temperature": temperature,
                    "safety_settings": SAFETY_SETTINGS_BLOCK_NONE,
                }
                if supports_thinking:
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                if json_mode:
                    cfg_kwargs["response_mime_type"] = "application/json"
                if tools:
                    cfg_kwargs["tools"] = tools

                try:
                    if tools:
                        chat = client.aio.chats.create(
                            model=model_name,
                            config=types.GenerateContentConfig(**cfg_kwargs),
                        )
                        resp = await asyncio.wait_for(chat.send_message(contents), timeout=20.0)
                    else:
                        resp = await asyncio.wait_for(
                            client.aio.models.generate_content(
                                model=model_name,
                                contents=contents,
                                config=types.GenerateContentConfig(**cfg_kwargs),
                            ),
                            timeout=20.0,
                        )
                    if not tools and _is_safety_or_empty(resp):
                        last_err = f"{model_name} 回傳空內容或觸發 SAFETY 過濾"
                        self.log(f"⚠️ [{self.bot_label}][AdminMod] {last_err}，立即切換備援...")
                        continue
                    return resp
                except asyncio.TimeoutError:
                    last_err = f"{model_name} 回應逾時 (20s)"
                    self.log(f"⚠️ [{self.bot_label}][AdminMod] {last_err}，立即切換備援...")
                except Exception as e:
                    # 若因 thinking_config 觸發 400 INVALID_ARGUMENT，拔掉該參數立刻重試一次
                    if "400" in str(e) and "thinking_config" in cfg_kwargs:
                        try:
                            cfg_kwargs.pop("thinking_config", None)
                            if tools:
                                chat = client.aio.chats.create(
                                    model=model_name,
                                    config=types.GenerateContentConfig(**cfg_kwargs),
                                )
                                resp = await asyncio.wait_for(chat.send_message(contents), timeout=20.0)
                            else:
                                resp = await asyncio.wait_for(
                                    client.aio.models.generate_content(
                                        model=model_name,
                                        contents=contents,
                                        config=types.GenerateContentConfig(**cfg_kwargs),
                                    ),
                                    timeout=20.0,
                                )
                            if not tools and _is_safety_or_empty(resp):
                                last_err = f"{model_name} 回傳空內容或觸發 SAFETY 過濾"
                                self.log(f"⚠️ [{self.bot_label}][AdminMod] {last_err}，立即切換備援...")
                                continue
                            return resp
                        except Exception as inner_e:
                            e = inner_e

                    last_err = f"{type(e).__name__}: {e}"
                    self.log(f"⚠️ [{self.bot_label}][AdminMod] {model_name} 失敗: {last_err}，立即切換備援...")

        raise RuntimeError(f"所有管理員模型與 API Key 皆呼叫失敗：{last_err}")

    def _build_admin_tools(self, message: discord.Message):
        guild = message.guild
        channel = message.channel

        def add_server_rule(rule_description: str) -> str:
            """新增一條群組管理規則並永久儲存。當管理員要求記住新規矩時呼叫。"""
            rules = load_rules()
            gid = str(guild.id)
            rules.setdefault(gid, []).append(rule_description)
            save_rules(rules)
            self.log(f"📜 [{self.bot_label}] 新增群規 ({guild.name})：{rule_description}")
            return f"已新增群規：{rule_description}"

        def remove_server_rule(rule_index: int) -> str:
            """刪除指定編號的群組規則（編號從 1 開始）。"""
            rules = load_rules()
            gid = str(guild.id)
            guild_rules = rules.get(gid, [])
            if 1 <= rule_index <= len(guild_rules):
                removed = guild_rules.pop(rule_index - 1)
                save_rules(rules)
                self.log(f"🗑️ [{self.bot_label}] 刪除第 {rule_index} 條群規：{removed}")
                return f"已刪除第 {rule_index} 條群規：{removed}"
            return f"找不到編號 {rule_index} 的群規。"

        def list_server_rules() -> str:
            """查看目前伺服器所有的群組管理規則。"""
            return get_guild_rules_text(guild.id)

        async def timeout_member(user_id: str, minutes: int, reason: str = "違反群規") -> str:
            """將指定使用者禁言 (Timeout) 一段時間。user_id 必須為純數字字串。"""
            try:
                clean_uid = re.sub(r"\D", "", str(user_id))
                member = guild.get_member(int(clean_uid)) or await guild.fetch_member(int(clean_uid))
                await member.timeout(timedelta(minutes=minutes), reason=reason)
                self.log(f"🔇 [{self.bot_label}] 已禁言 {member.display_name} {minutes} 分鐘")
                return f"已將 {member.display_name} 禁言 {minutes} 分鐘（原因：{reason}）。"
            except Exception as e:
                return f"禁言失敗：{e}"

        async def purge_recent_messages(limit: int) -> str:
            """刪除當前頻道最近的 N 則訊息（最多 50 則）。"""
            try:
                safe_limit = min(max(1, int(limit)), 50)
                deleted = await channel.purge(limit=safe_limit + 1)
                count = max(0, len(deleted) - 1)
                self.log(f"🧹 [{self.bot_label}] 已清理 #{channel.name} {count} 則訊息")
                return f"已清理 {count} 則訊息。"
            except Exception as e:
                return f"刪除訊息失敗：{e}"

        async def assign_role(user_id: str, role_name: str) -> str:
            """幫指定使用者加上某個身分組。"""
            try:
                clean_uid = re.sub(r"\D", "", str(user_id))
                member = guild.get_member(int(clean_uid)) or await guild.fetch_member(int(clean_uid))
                role = discord.utils.get(guild.roles, name=role_name)
                if not role:
                    return f"找不到名為「{role_name}」的身分組。"
                await member.add_roles(role)
                return f"已幫 {member.display_name} 加上身分組「{role_name}」。"
            except Exception as e:
                return f"賦予身分組失敗：{e}"

        async def set_channel_slowmode(seconds: int = 5) -> str:
            """設定當前頻道的慢速模式 (Slowmode) 秒數。seconds 範圍為 0 到 21600（0 代表關閉；未指定預設 5 秒）。"""
            try:
                safe_sec = min(max(0, int(seconds)), 21600)
                await channel.edit(slowmode_delay=safe_sec)
                if safe_sec == 0:
                    return f"已關閉 #{channel.name} 的慢速模式。"
                return f"已將 #{channel.name} 的慢速模式設為 {safe_sec} 秒。"
            except discord.Forbidden:
                return "設定失敗：機器人缺少「管理頻道 (Manage Channels)」權限。"
            except Exception as e:
                return f"設定慢速模式失敗：{e}"

        async def lock_channel(lock: bool = True) -> str:
            """鎖定或解鎖當前頻道（禁止或允許 @everyone 發言）。lock=True 為鎖定，lock=False 為解鎖。"""
            try:
                overwrite = channel.overwrites_for(guild.default_role)
                overwrite.send_messages = False if lock else None
                await channel.set_permissions(guild.default_role, overwrite=overwrite)
                return f"已{'鎖定' if lock else '解鎖'}頻道 #{channel.name}。"
            except discord.Forbidden:
                return "操作失敗：機器人缺少「管理頻道 (Manage Channels)」權限。"
            except Exception as e:
                return f"頻道鎖定操作失敗：{e}"

        return [
            add_server_rule,
            remove_server_rule,
            list_server_rules,
            timeout_member,
            purge_recent_messages,
            assign_role,
            set_channel_slowmode,
            lock_channel,
        ]

    def _check_suspicious_activity(self, message: discord.Message) -> str | None:
        now = time.time()
        key = (message.guild.id, message.author.id)
        history = self.user_msg_times[key]
        history.append(now)

        # 1. 短時間連發洗版（10 秒內發送 >= 3 則訊息）
        recent_times = [t for t in history if now - t <= 10.0]
        if len(recent_times) >= 3:
            span = round(now - recent_times[0], 1)
            return f"短時間高頻發言（在 {span} 秒內連續發送了 {len(recent_times)} 則訊息）"

        # 2. 超長訊息洗版
        if len(message.content) > 300:
            return f"發送超長訊息（字數 {len(message.content)} 字）"

        # 3. 外部網址或邀請連結
        if re.search(r"(https?://|discord\.gg/|www\.)", message.content, re.IGNORECASE):
            return "訊息包含外部網址或邀請連結"

        return None

    async def handle_automod(self, message: discord.Message, is_admin: bool):
        if is_admin or not message.guild:
            return

        suspicious_reason = self._check_suspicious_activity(message)
        if not suspicious_reason:
            return

        cd_key = (message.guild.id, message.author.id)
        now = time.time()
        if now - self.automod_cooldown.get(cd_key, 0) < 10.0:
            return

        rules_text = get_guild_rules_text(message.guild.id)
        if "尚未設定任何自訂群規" in rules_text:
            return

        self.automod_cooldown[cd_key] = now

        sys_prompt = (
            "你是嚴謹的社群風紀審查員。請根據【目前生效群規】與【系統偵測到的行為數據】，判斷該成員是否違規並決定處罰。\n"
            "請務必只輸出純 JSON 格式，包含以下欄位：\n"
            "- `violate`: boolean (是否違反任一條群規)\n"
            "- `reason`: string (若違規，簡短說明違反哪一條規則與原因)\n"
            "- `delete_msg`: boolean (是否刪除這則訊息)\n"
            "- `timeout_minutes`: integer (若群規有規定禁言分鐘數請填入該數字；若群規未要求禁言則填 0)\n"
            f"【目前生效群規】\n{rules_text}"
        )

        try:
            response = await self._run_gemini_async(
                contents=(
                    f"發言者：{message.author.display_name}\n"
                    f"系統偵測行為：{suspicious_reason}\n"
                    f"最新訊息內容：{message.content}"
                ),
                system_instruction=sys_prompt,
                json_mode=True,
                temperature=0.1,
            )
            raw_json = response.text.strip().removeprefix("```json").removesuffix("```").strip()
            result = json.loads(raw_json)

            if result.get("violate"):
                reason = result.get("reason", "違反群規")
                timeout_mins = int(result.get("timeout_minutes", 0))
                actions_taken = []

                if result.get("delete_msg"):
                    try:
                        await message.delete()
                        actions_taken.append("已刪除違規訊息")
                    except discord.HTTPException:
                        pass

                if timeout_mins > 0:
                    try:
                        await message.author.timeout(timedelta(minutes=timeout_mins), reason=reason)
                        actions_taken.append(f"已禁言 {timeout_mins} 分鐘")
                    except discord.Forbidden:
                        actions_taken.append("（無法禁言：該成員權限高於機器人）")
                    except Exception as te:
                        self.log(f"⚠️ [{self.bot_label}] 自動禁言失敗: {te}")

                action_str = f"（{'，'.join(actions_taken)}）" if actions_taken else ""
                await message.channel.send(
                    f"⚠️ {message.author.mention} 違反群規：{reason}{action_str}",
                    delete_after=15,
                )
        except Exception as e:
            self.log(f"⚠️ [{self.bot_label}] 自動巡邏異常: {e}")

    def looks_like_admin_command(self, clean_text: str) -> bool:
        keywords = (
            "群規", "規矩", "規則", "禁言", "mute", "timeout",
            "刪掉", "刪除", "清理", "清除訊息", "慢速", "slowmode",
            "鎖定", "解鎖", "身分組", "身份組", "管理", "處罰", "踢", "封鎖"
        )
        lowered = clean_text.lower()
        return any(k in lowered for k in keywords)

    async def execute_admin_command(self, message: discord.Message, clean_text: str, bot_user_id: int) -> bool:
        if not message.guild or not self.looks_like_admin_command(clean_text):
            return False

        mentioned_targets = [
            f"{m.display_name} (user_id: {m.id})"
            for m in message.mentions
            if m.id != bot_user_id
        ]
        targets_str = "、".join(mentioned_targets) if mentioned_targets else "無明確 Tag 對象"

        recent_logs = []
        async for msg in message.channel.history(limit=6):
            if msg.id != message.id:
                recent_logs.append(f"[{msg.author.display_name} (ID:{msg.author.id})]: {msg.content}")
        recent_logs.reverse()
        context_str = "\n".join(recent_logs)

        sys_prompt = (
            f"你是 Discord 伺服器「{message.guild.name}」的 AI 管理員執行引擎。\n"
            f"目前對話者是最高授權管理員「{message.author.display_name}」。\n"
            f"【最高優先規則】你已掛載完整的 Discord 管理工具，請直接呼叫對應工具執行管理員的指示，執行後用簡短一句話回報結果。\n"
            f"【本次指令明確 Tag 的對象】{targets_str}\n"
            f"【目前生效群規】\n{get_guild_rules_text(message.guild.id)}\n"
            f"【頻道近期訊息參考】\n{context_str}"
        )

        tools = self._build_admin_tools(message)
        async with message.channel.typing():
            try:
                response = await self._run_gemini_async(
                    contents=clean_text,
                    system_instruction=sys_prompt,
                    tools=tools,
                    temperature=0.1,
                )
                reply_text = response.text or "管理指令已執行完畢。"
                try:
                    await message.reply(reply_text[:1950])
                except discord.HTTPException:
                    await message.channel.send(reply_text[:1950])
            except Exception as e:
                self.log(f"❌ [{self.bot_label}] 管理指令執行錯誤: {e}")
                try:
                    await message.reply(f"執行管理指令時發生錯誤：`{e}`")
                except discord.HTTPException:
                    await message.channel.send(f"執行管理指令時發生錯誤：`{e}`")
        return True