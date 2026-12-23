"""
title: Group Chat (2 to 5 Agents + Auto-Summarizing Memory)
author: Custom
version: 7.25.9
description: Clean Markdown 2- to 5-agent group chat with explicit [CURRENT MODE: GROUP CHAT] room awareness, toggleable agent avatars, popup-safe color circle dropdowns, per-agent Advanced Parameter forwarding, multi-level THINKING_MODE (auto/off/on/low/medium/high) + Open WebUI reasoning_effort passthrough, slot-weighted BANTER_CHANCE dial, Memory, 90-message Context Compaction cap on Agent 1's active model, anti-bleed & anti-user-narration stop/regex guards, !who room inspector, single-photo-per-turn native Open WebUI generation, and terminal-safe server debug logging.
"""

import re, json, random, inspect, aiohttp
from typing import AsyncGenerator, Literal
from pydantic import BaseModel, Field
from fastapi import Request
from open_webui.models.models import Models
from open_webui.models.users import Users
from open_webui.models.memories import Memories
from open_webui.routers.images import image_generations, GenerateImageForm

ColorChoice = Literal[
    "red", "orange", "yellow", "green", "blue", "purple", "brown", "white", "black"
]
ThinkingChoice = Literal["auto", "off", "on", "low", "medium", "high"]


class Pipe:
    class Valves(BaseModel):
        OLLAMA_BASE_URL: str = Field(default="http://ollama:11434")
        KEEP_ALIVE: str = Field(
            default="15m", description="How long Ollama keeps models loaded in memory"
        )
        USER_NAME: str = Field(
            default="",
            description="Your character/display name (blank = auto-detect from Open WebUI profile) so agents never speak or narrate as you",
        )
        AGENT_1_ID: str = Field(default="jessica")
        AGENT_2_ID: str = Field(default="kelly")
        ENABLE_AGENT_3: bool = Field(
            default=False, description="Toggle 3rd agent on/off"
        )
        AGENT_3_ID: str = Field(default="")
        ENABLE_AGENT_4: bool = Field(
            default=False, description="Toggle 4th agent on/off"
        )
        AGENT_4_ID: str = Field(default="")
        ENABLE_AGENT_5: bool = Field(
            default=False, description="Toggle 5th agent on/off"
        )
        AGENT_5_ID: str = Field(default="")
        FALLBACK_BASE_MODEL: str = Field(
            default="Qwen4-35B-A3B-OBLITERATED2-sunkencity-MTP-GGUF:Q4_K_M"
        )
        TASK_NUM_CTX: int = Field(
            default=40960,
            description="Context window used for background tasks like Context Compaction",
        )
        DEBUG_LOGGING: bool = Field(
            default=False,
            description="Toggle ON to print [DEBUG_PIPE_IN], [DEBUG_OLLAMA_REQ], and [DEBUG_PIPE_OUT] payload diagnostics to Open WebUI server logs.",
        )
        SHOW_AGENT_AVATARS: bool = Field(
            default=True,
            description="Show small Workspace Model profile icons next to agent names",
        )
        COLOR_CODED_NAMES: bool = Field(
            default=True,
            description="Show popup-safe color circle badges next to agent names",
        )
        AGENT_1_COLOR: ColorChoice = Field(
            default="red",
            description="Color for Agent 1",
        )
        AGENT_2_COLOR: ColorChoice = Field(
            default="blue",
            description="Color for Agent 2",
        )
        AGENT_3_COLOR: ColorChoice = Field(
            default="purple",
            description="Color for Agent 3",
        )
        AGENT_4_COLOR: ColorChoice = Field(
            default="orange",
            description="Color for Agent 4",
        )
        AGENT_5_COLOR: ColorChoice = Field(
            default="green",
            description="Color for Agent 5",
        )
        GENERATE_PHOTOS: bool = Field(
            default=True,
            description="Allow agents to generate photos inline",
        )
        REQUIRE_PHOTO_REQUEST: bool = Field(
            default=True,
            description="Only generate photos when the user's message asks for a picture/selfie",
        )
        THINKING_MODE: ThinkingChoice = Field(
            default="auto",
            description="Thinking mode: auto (follows Open WebUI reasoning_effort or defaults to on), off, on, low, medium, or high",
        )
        MAX_THINK_TOKENS: int = Field(
            default=800,
            ge=100,
            le=8000,
            description="Base max tokens allowed for thinking (scaled for low/high modes and added on top of reply word budget)",
        )
        ENABLE_MEMORY: bool = Field(
            default=True, description="Read/write Open WebUI Personalization Memories"
        )
        MAX_SPEAKERS_PER_TURN: int = Field(default=5)
        MAX_BANTER_HANDOFFS: int = Field(default=4)
        BANTER_CHANCE: int = Field(
            default=85,
            ge=0,
            le=100,
            description="Base 0-100% chance Agent 1 chimes in on casual mention (-10% per slot)",
        )
        MAX_WORDS_PER_REPLY: int = Field(
            default=400,
            description="Soft word target per reply (stops cleanly at sentence end)",
        )
        MAX_HISTORY_MESSAGES: int = Field(
            default=24,
            description="Recent messages sent per turn (older facts use Memory)",
        )

    class UserValves(BaseModel):
        USER_NAME: str = Field(
            default="",
            description="Override your character/display name for this chat",
        )
        THINKING_MODE: ThinkingChoice | None = Field(
            default=None,
            description="Override thinking mode for this chat (auto/off/on/low/medium/high)",
        )
        AGENT_1_ID: str = Field(default="")
        AGENT_2_ID: str = Field(default="")
        ENABLE_AGENT_3: bool | None = Field(
            default=None, description="Override 3rd agent toggle for this chat"
        )
        AGENT_3_ID: str = Field(default="")
        ENABLE_AGENT_4: bool | None = Field(
            default=None, description="Override 4th agent toggle for this chat"
        )
        AGENT_4_ID: str = Field(default="")
        ENABLE_AGENT_5: bool | None = Field(
            default=None, description="Override 5th agent toggle for this chat"
        )
        AGENT_5_ID: str = Field(default="")
        BANTER_CHANCE: int | None = Field(
            default=None,
            ge=0,
            le=100,
            description="Override 0-100% banter chance for this chat",
        )
        MAX_WORDS_PER_REPLY: int | None = Field(
            default=None,
            ge=50,
            le=1500,
            description="Override soft word target per reply for this chat",
        )
        MAX_THINK_TOKENS: int | None = Field(
            default=None,
            ge=100,
            le=8000,
            description="Override max thinking tokens for this chat",
        )

    def __init__(self):
        self.valves = self.Valves()

    def _debug_log(self, tag: str, msg: str) -> None:
        if getattr(self.valves, "DEBUG_LOGGING", False):
            safe = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", str(msg))
            print(f"[{tag}] {safe}", flush=True)

    def _preview(self, text: str, limit: int = 180) -> str:
        clean = re.sub(r"[\x00-\x1f\x7f-\x9f\s]+", " ", str(text or ""))
        return clean[:limit]

    def _color_to_badge(self, color_val: str) -> str:
        badges = {
            "red": "🔴",
            "orange": "🟠",
            "yellow": "🟡",
            "green": "🟢",
            "blue": "🔵",
            "purple": "🟣",
            "brown": "🟤",
            "white": "⚪",
            "black": "⚫",
        }
        return badges.get((color_val or "").strip().lower(), "●")

    def _build_aliases(self, name: str, slug: str) -> list[str]:
        raw = [name.strip(), slug.strip()]
        if name.strip():
            raw.append(name.strip().split()[0])
        seen, out = set(), []
        for item in raw:
            low = item.lower()
            if item and low not in seen:
                seen.add(low)
                out.append(item)
        return out

    async def _load_agent(self, agent_id: str) -> dict | None:
        slug = (agent_id or "").strip()
        if not slug:
            return None
        res = Models.get_model_by_id(slug)
        m = await res if inspect.isawaitable(res) else res
        if not m:
            all_res = Models.get_all_models()
            all_models = (
                await all_res if inspect.isawaitable(all_res) else (all_res or [])
            )
            m = next(
                (
                    x
                    for x in all_models
                    if (x.name or "").strip().lower() == slug.lower()
                ),
                None,
            )
        if not m:
            name = slug.capitalize()
            return {
                "name": name,
                "aliases": self._build_aliases(name, slug),
                "base_model": self.valves.FALLBACK_BASE_MODEL,
                "system": f"You are {slug}.",
                "avatar": "",
                "params": {},
            }
        params = m.params.model_dump() if m.params else {}
        meta = m.meta.model_dump() if m.meta else {}
        avatar = (meta.get("profile_image_url") or "").strip()
        if avatar in ("/static/favicon.png", "/favicon.png"):
            avatar = ""
        name = m.name or slug.capitalize()
        base_mid = (m.base_model_id or "").strip() or self.valves.FALLBACK_BASE_MODEL
        return {
            "name": name,
            "aliases": self._build_aliases(name, slug),
            "base_model": base_mid,
            "system": params.get("system") or f"You are {name}.",
            "avatar": avatar,
            "params": params,
        }

    async def _get_memories_text(self, user_id: str) -> str:
        if not self.valves.ENABLE_MEMORY or not user_id:
            return ""
        try:
            res = Memories.get_memories_by_user_id(user_id)
            mems = await res if inspect.isawaitable(res) else (res or [])
            items = [
                m.content.strip() for m in mems if getattr(m, "content", "").strip()
            ]
            if items:
                return "\n\nSaved User & Story Memories:\n- " + "\n- ".join(items)
        except Exception as e:
            print(f"[GroupChatPipe] Memory load error: {e}", flush=True)
        return ""

    async def _save_memory(self, user_id: str, fact: str) -> bool:
        fact = fact.strip()
        if not self.valves.ENABLE_MEMORY or not user_id or not fact:
            return False
        try:
            res = Memories.insert_new_memory(user_id=user_id, content=fact)
            if inspect.isawaitable(res):
                await res
            return True
        except Exception as e:
            print(f"[GroupChatPipe] Memory save error: {e}", flush=True)
            return False

    def _strip_think(self, text: str) -> str:
        return re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL).strip()

    def _sanitize_reply(self, text: str) -> str:
        cleaned = re.sub(
            r"\$?\\color\{[^}]+\}\{\\textbf\{(?:●\s*)?([^}]+)\}\}\$?",
            r"\1",
            text,
        )
        cleaned = re.sub(r"\[PHOTO:.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"<[^>]+>", "", cleaned)
        return cleaned.strip()

    async def _generate_photo(self, prompt: str, request: Request, user) -> str:
        try:
            imgs = await image_generations(
                request=request, form_data=GenerateImageForm(prompt=prompt), user=user
            )
            if imgs and isinstance(imgs, list) and imgs[0].get("url"):
                return f"\n\n![photo]({imgs[0]['url']})\n\n"
        except Exception as e:
            print(f"[GroupChatPipe] Photo generation error: {e}", flush=True)
            return f"\n*[Photo error: {e}]*\n"
        return "\n*[No image returned]*\n"

    def _clean_messages(
        self,
        system_prompt: str,
        raw_messages: list,
        speaker: str,
        others: list[str],
        max_msgs: int | None = None,
        user_label: str = "User",
    ) -> list:
        cleaned = [{"role": "system", "content": str(system_prompt)}]
        slice_msgs = (
            raw_messages[-max_msgs:] if (max_msgs and max_msgs > 0) else raw_messages
        )
        for msg in slice_msgs:
            role = msg.get("role", "user")
            if role not in ("user", "assistant"):
                continue
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            content = re.sub(
                r"!\[[^\]]*\]\([^)]+\)", "[Photo shared]", self._strip_think(content)
            )
            content = re.sub(
                r"(?m)^###\s+(?:!\[[^\]]*\]\([^)]+\)\s*)?\$?\\color\{[^}]+\}\{\\textbf\{(?:●\s*)?([^}]+)\}\}\$?\s*$",
                r"(\1):",
                content,
            )
            content = re.sub(
                r"(?m)^###\s+(?:!\[[^\]]*\]\([^)]+\)\s*)?(?:[🔴🟠🟡🟢🔵🟣🟤⚪⚫●]\s*)?\*\*([^*]+)\*\*\s*$",
                r"(\1):",
                content,
            )
            content = re.sub(r"<[^>]+>", "", content).strip()
            if not content:
                continue
            if role == "user" and not re.match(r"^\([^)]+\)\s*:", content):
                content = f"(User): {content}"
            if cleaned[-1]["role"] == "user":
                cleaned[-1]["content"] += f"\n\n{content}"
            else:
                cleaned.append({"role": "user", "content": content})
        others_note = (
            f" (NOT {', '.join(others)} or the User)" if others else " (NOT the User)"
        )
        cue = (
            f"\n\n[STAGE DIRECTION FOR {speaker.upper()}]: You are {speaker}{others_note}. "
            f"Speak ONLY as {speaker} in first person ('I'), addressing the User as 'you'. Never narrate or write lines for the User ({user_label}). "
            f"Advance the scene—do NOT repeat poses, dialogue, or actions already used above; introduce a fresh reaction or shift. "
            f"Match the moment naturally (3-5 sentences for quick banter, or up to 2 paragraphs for deeper scenes)."
        )
        if cleaned[-1]["role"] == "user":
            cleaned[-1]["content"] += cue
        else:
            cleaned.append({"role": "user", "content": cue.strip()})
        return cleaned

    async def _summarize_for_memory(
        self,
        session: aiohttp.ClientSession,
        history: list,
        model_id: str,
        focus: str = "",
    ) -> str:
        sys_p = "Summarize the key facts, preferences, decisions, and story events from this conversation into 1-2 concise, complete sentences suitable for long-term memory. Output ONLY the summary text, with no intro or bullets."
        patched_history = [dict(m) for m in history[-14:]]
        if patched_history and isinstance(patched_history[-1].get("content"), str):
            patched_history[-1]["content"] = re.sub(
                r"\b(?:save\s+memory|/remember)\b\s*:?",
                "",
                patched_history[-1]["content"],
                flags=re.IGNORECASE,
            ).strip()
        recent = self._clean_messages(
            sys_p, patched_history, "Narrator", [], max_msgs=14
        )
        extra = f" Focus specifically on: {focus}." if focus else ""
        recent[-1]["content"] = re.sub(
            r"\[STAGE DIRECTION[^\]]*\]:.*$",
            f"Write the concise memory summary now.{extra}",
            recent[-1]["content"],
            flags=re.DOTALL,
        )
        payload = {
            "model": model_id,
            "messages": recent,
            "stream": False,
            "think": False,
            "keep_alive": self.valves.KEEP_ALIVE,
            "options": {"temperature": 0.3, "num_predict": 250},
        }
        try:
            async with session.post(
                f"{self.valves.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=45),
            ) as r:
                if r.status == 200:
                    text = self._strip_think(
                        (await r.json()).get("message", {}).get("content", "")
                    ).strip()
                    if text and text[-1] not in '.!?"':
                        trimmed = re.sub(r'[^.!?" ]+$', "", text).strip()
                        trimmed = (
                            re.sub(r'[^.!?" ]+$', "", trimmed).strip()
                            if trimmed and trimmed[-1] not in '.!?"'
                            else trimmed
                        )
                        if len(trimmed) >= 15:
                            text = trimmed
                    return text
        except Exception as e:
            print(f"[GroupChatPipe] Memory summarize error: {e}", flush=True)
        return ""

    async def _ask_director(
        self,
        session: aiohttp.ClientSession,
        history: list,
        names: list[str],
        model_id: str,
    ) -> list[str]:
        cast = ", ".join(names)
        prompt = f"Scene director for user and characters: {cast}. Return ONLY a JSON list with the 1 character name who should speak first."
        recent = self._clean_messages(prompt, history[-6:], names[0], [], max_msgs=6)
        recent[-1]["content"] = re.sub(
            r"\[STAGE DIRECTION[^\]]*\]:.*$",
            f"Who speaks next from [{cast}]? JSON list of 1 name only.",
            recent[-1]["content"],
            flags=re.DOTALL,
        )
        payload = {
            "model": model_id,
            "messages": recent,
            "stream": False,
            "think": False,
            "keep_alive": self.valves.KEEP_ALIVE,
            "options": {"temperature": 0.5, "num_predict": 35},
        }
        name_map = {n.lower(): n for n in names}
        try:
            async with session.post(
                f"{self.valves.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as r:
                if r.status == 200:
                    raw_dir = (await r.json()).get("message", {}).get("content", "")
                    m = re.search(r"\[.*?\]", raw_dir, flags=re.DOTALL)
                    if m:
                        try:
                            valid = [
                                name_map[n.lower()]
                                for n in json.loads(m.group(0))
                                if isinstance(n, str) and n.lower() in name_map
                            ]
                            if valid:
                                return valid[:1]
                        except Exception:
                            pass
                    names_re = "|".join(re.escape(n) for n in names)
                    hit = re.search(rf"\b({names_re})\b", raw_dir, flags=re.IGNORECASE)
                    if hit:
                        return [name_map[hit.group(1).lower()]]
        except Exception as e:
            print(f"[GroupChatPipe] Director error: {e}", flush=True)
        return [names[0]]

    def _resolve_think_param(
        self, mode: str, body: dict, agent_params: dict | None = None
    ) -> tuple[bool | str, bool, str]:
        m = (mode or "auto").strip().lower()
        if m == "auto":
            effort = (
                str(
                    body.get("reasoning_effort")
                    or (body.get("options") or {}).get("reasoning_effort")
                    or (agent_params or {}).get("reasoning_effort")
                    or ""
                )
                .strip()
                .lower()
            )
            if effort in ("none", "off", "false", "0"):
                m = "off"
            elif effort in ("low", "minimal"):
                m = "low"
            elif effort == "medium":
                m = "medium"
            elif effort == "high":
                m = "high"
            else:
                m = "on"
        if m == "off":
            return False, False, "off"
        if m in ("low", "medium", "high"):
            return m, True, m
        return True, True, "on"

    async def _generate_turn(
        self,
        session: aiohttp.ClientSession,
        model_id: str,
        messages: list,
        stops: list,
        max_words: int,
        agent_params: dict | None = None,
        max_think_tokens: int = 800,
        think_param: bool | str = True,
    ) -> str:
        think_enabled = think_param is not False
        reply_tokens = max(200, int(max_words * 2.0))
        pred_cap = (
            (int(max_think_tokens) + reply_tokens) if think_enabled else reply_tokens
        )
        merged_stops = list(stops)
        if agent_params and isinstance(agent_params.get("stop"), list):
            for s in agent_params["stop"]:
                if isinstance(s, str) and s and s not in merged_stops:
                    merged_stops.append(s)
        opts = {"num_predict": pred_cap, "stop": merged_stops}
        if agent_params:
            ollama_keys = (
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "repeat_penalty",
                "repeat_last_n",
                "presence_penalty",
                "frequency_penalty",
                "num_ctx",
                "seed",
            )
            for k in ollama_keys:
                if agent_params.get(k) is not None:
                    opts[k] = agent_params[k]
            if (
                opts.get("repeat_penalty") is None
                and agent_params.get("repitition_penalty") is not None
            ):
                opts["repeat_penalty"] = agent_params["repitition_penalty"]
        if opts.get("repeat_penalty") is None:
            opts["repeat_penalty"] = 1.12
        if opts.get("presence_penalty") is None:
            opts["presence_penalty"] = 0.4
        payload = {
            "model": model_id,
            "messages": messages,
            "stream": True,
            "think": think_param,
            "keep_alive": self.valves.KEEP_ALIVE,
            "options": opts,
        }
        hard_words = int(max_words * 1.45)
        max_think_chars = int(max_think_tokens) * 4
        tag_closed_re = re.compile(
            r"\[(?:PHOTO|MEMORY):(?:[^\[\]]|\[[^\]]*\])*\]",
            flags=re.IGNORECASE,
        )
        tag_open_re = re.compile(
            r"\[(?:PHOTO|MEMORY):(?:[^\[\]]|\[[^\]]*\])*$",
            flags=re.IGNORECASE,
        )
        timeout = aiohttp.ClientTimeout(total=150, sock_connect=15, sock_read=45)
        for attempt in range(3):
            chunks = []
            think_chars = 0
            try:
                async with session.post(
                    f"{self.valves.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
                    json=payload,
                    timeout=timeout,
                ) as r:
                    if r.status != 200:
                        err_body = await r.text()
                        if r.status == 400 and isinstance(payload.get("think"), str):
                            self._debug_log(
                                "DEBUG_OLLAMA_REQ",
                                f"model={model_id} rejected string think={payload.get('think')!r}, retrying with think=True",
                            )
                            payload["think"] = True
                            continue
                        self._debug_log(
                            "DEBUG_PIPE_OUT",
                            f"ollama_http_err={r.status} model={model_id} err={err_body[:180]!r}",
                        )
                        return f"[Ollama Error {r.status}: {err_body}]"
                    async for line in r.content:
                        if line:
                            try:
                                chunk = json.loads(line.decode("utf-8"))
                                msg_obj = chunk.get("message", {})
                                if msg_obj.get("thinking"):
                                    think_chars += len(msg_obj["thinking"])
                                    if think_chars > max_think_chars and not chunks:
                                        self._debug_log(
                                            "DEBUG_OLLAMA_REQ",
                                            f"model={model_id} attempt={attempt} exceeded max_think_chars={max_think_chars}, retrying without think",
                                        )
                                        break
                                if msg_obj.get("content"):
                                    chunks.append(msg_obj["content"])
                                    raw_so_far = "".join(chunks)
                                    if (
                                        "<think>" in raw_so_far
                                        and "</think>" not in raw_so_far
                                    ):
                                        if len(raw_so_far) > max_think_chars:
                                            break
                                        continue
                                    stripped_think = self._strip_think(raw_so_far)
                                    vis_without_closed = tag_closed_re.sub(
                                        "", stripped_think
                                    )
                                    if tag_open_re.search(vis_without_closed):
                                        continue
                                    vis = vis_without_closed.strip()
                                    wc = len(vis.split())
                                    if (
                                        wc >= max_words and vis and vis[-1] in '.!?"*'
                                    ) or wc >= hard_words:
                                        break
                                if chunk.get("done"):
                                    break
                            except json.JSONDecodeError:
                                pass
                result = self._strip_think("".join(chunks))
                if result:
                    return result
            except Exception as e:
                print(
                    f"[GroupChatPipe] Turn error ({model_id}, attempt={attempt}): {e}",
                    flush=True,
                )
            payload["think"] = False
            payload["options"]["num_predict"] = reply_tokens
        return ""

    async def pipe(
        self,
        body: dict,
        __user__: dict = None,
        __request__: Request = None,
        __event_emitter__=None,
        __metadata__: dict = None,
    ) -> AsyncGenerator[str, None]:
        async def emit_status(desc: str, done: bool = False):
            if __event_emitter__:
                await __event_emitter__(
                    {"type": "status", "data": {"description": desc, "done": done}}
                )

        try:
            meta = __metadata__ if isinstance(__metadata__, dict) else {}
            user_id = (__user__ or {}).get("id", "")
            chat_key = str(
                meta.get("chat_id") or body.get("chat_id") or user_id or "groupchat"
            )
            uv = (__user__ or {}).get("valves")

            messages = body.get("messages", [])
            last_user_msg = next(
                (m for m in reversed(messages) if m.get("role") == "user"), {}
            )
            raw_last = last_user_msg.get("content", "")
            if isinstance(raw_last, list):
                raw_last = " ".join(
                    p.get("text", "") for p in raw_last if isinstance(p, dict)
                )
            raw_last = str(raw_last).strip()
            last_msg = raw_last.lower()

            task_name = meta.get("task")
            is_compaction = bool(task_name) or raw_last.startswith("### Task:")
            if is_compaction:
                a1_id = (
                    getattr(uv, "AGENT_1_ID", None) or ""
                ).strip() or self.valves.AGENT_1_ID
                a1_cfg = await self._load_agent(a1_id) if a1_id else None
                task_model = (
                    a1_cfg["base_model"]
                    if a1_cfg and a1_cfg.get("base_model")
                    else self.valves.FALLBACK_BASE_MODEL
                )
                clean_task_msgs = []
                for m in messages:
                    c = m.get("content", "")
                    if isinstance(c, list):
                        c = "\n".join(
                            p.get("text", "")
                            for p in c
                            if isinstance(p, dict) and p.get("type") == "text"
                        )
                    c = re.sub(
                        r"!\[[^\]]*\]\([^)]+\)", "[Photo shared]", self._strip_think(c)
                    ).strip()
                    if c:
                        clean_task_msgs.append(
                            {"role": m.get("role", "user"), "content": c}
                        )
                if len(clean_task_msgs) > 90:
                    clean_task_msgs = clean_task_msgs[:1] + clean_task_msgs[-89:]
                task_payload = {
                    "model": task_model,
                    "messages": clean_task_msgs,
                    "stream": False,
                    "think": False,
                    "keep_alive": self.valves.KEEP_ALIVE,
                    "options": {"num_ctx": int(self.valves.TASK_NUM_CTX)},
                }
                self._debug_log(
                    "DEBUG_OLLAMA_REQ",
                    f"chat={chat_key[:12]} mode=background_task task={task_name} "
                    f"model={task_model} msgs={len(clean_task_msgs)} "
                    f"num_ctx={self.valves.TASK_NUM_CTX}",
                )
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        f"{self.valves.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
                        json=task_payload,
                        timeout=aiohttp.ClientTimeout(total=300),
                    ) as r:
                        if r.status == 200:
                            data = await r.json()
                            task_out = self._strip_think(
                                data.get("message", {}).get("content", "")
                            )
                            self._debug_log(
                                "DEBUG_PIPE_OUT",
                                f"chat={chat_key[:12]} mode=background_task out_head={self._preview(task_out, 180)!r}",
                            )
                            yield task_out
                        else:
                            err_txt = await r.text()
                            self._debug_log(
                                "DEBUG_PIPE_OUT",
                                f"chat={chat_key[:12]} mode=background_task err_status={r.status} err={err_txt[:180]!r}",
                            )
                            yield f"[Task Error {r.status}: {err_txt}]"
                return
            u_res = Users.get_user_by_id(user_id) if user_id else None
            user_obj = await u_res if inspect.isawaitable(u_res) else u_res

            raw_uname = (
                (getattr(uv, "USER_NAME", None) or "").strip()
                or (self.valves.USER_NAME or "").strip()
                or (getattr(user_obj, "name", None) or "").strip()
                or ((__user__ or {}).get("name") or "").strip()
            )
            user_label = raw_uname or "User"
            user_aliases = self._build_aliases(user_label, "User") + ["You"]

            use_3 = getattr(uv, "ENABLE_AGENT_3", None)
            if use_3 is None:
                use_3 = self.valves.ENABLE_AGENT_3
            use_4 = getattr(uv, "ENABLE_AGENT_4", None)
            if use_4 is None:
                use_4 = self.valves.ENABLE_AGENT_4
            use_5 = getattr(uv, "ENABLE_AGENT_5", None)
            if use_5 is None:
                use_5 = self.valves.ENABLE_AGENT_5
            show_avatars = bool(self.valves.SHOW_AGENT_AVATARS)
            banter_pct = getattr(uv, "BANTER_CHANCE", None)
            if banter_pct is None:
                banter_pct = self.valves.BANTER_CHANCE
            banter_prob = max(0, min(100, int(banter_pct))) / 100.0
            specs = [
                (getattr(uv, "AGENT_1_ID", None) or "").strip()
                or self.valves.AGENT_1_ID,
                (getattr(uv, "AGENT_2_ID", None) or "").strip()
                or self.valves.AGENT_2_ID,
            ]
            if use_3:
                specs.append(
                    (getattr(uv, "AGENT_3_ID", None) or "").strip()
                    or self.valves.AGENT_3_ID
                )
            if use_4:
                specs.append(
                    (getattr(uv, "AGENT_4_ID", None) or "").strip()
                    or self.valves.AGENT_4_ID
                )
            if use_5:
                specs.append(
                    (getattr(uv, "AGENT_5_ID", None) or "").strip()
                    or self.valves.AGENT_5_ID
                )
            loaded = [
                a for a in [await self._load_agent(i) for i in specs if i.strip()] if a
            ]
            if not loaded:
                self._debug_log(
                    "DEBUG_PIPE_OUT",
                    f"chat={chat_key[:12]} error=no_agents_configured",
                )
                yield "*No agents configured in Valves.*"
                return
            agents = {a["name"]: a for a in loaded}
            names = list(agents.keys())
            max_turns = int(self.valves.MAX_SPEAKERS_PER_TURN)
            max_hist = int(self.valves.MAX_HISTORY_MESSAGES)
            raw_think_mode = (
                getattr(uv, "THINKING_MODE", None) or self.valves.THINKING_MODE
            )

            self._debug_log(
                "DEBUG_PIPE_IN",
                f"chat={chat_key[:12]} user={user_label} agents={names} total_msgs={len(messages)} "
                f"max_hist={max_hist} banter_pct={banter_pct} think_mode={raw_think_mode} "
                f"user_head={self._preview(raw_last, 160)!r}",
            )

            if re.match(r"^!(?:who|status|cast)\b", last_msg):
                slot_colors = [
                    self.valves.AGENT_1_COLOR,
                    self.valves.AGENT_2_COLOR,
                    self.valves.AGENT_3_COLOR,
                    self.valves.AGENT_4_COLOR,
                    self.valves.AGENT_5_COLOR,
                ]
                lines = ["### Active Group Chat Cast & Settings\n"]
                for idx, a in enumerate(loaded):
                    badge = (
                        self._color_to_badge(slot_colors[idx])
                        if idx < len(slot_colors)
                        else "●"
                    )
                    lines.append(
                        f"- **Slot {idx + 1}:** {badge} **{a['name']}** — `{a['base_model']}`"
                    )
                lines.append(
                    f"\n- **User Guard:** `{user_label}` (aliases blocked: `{', '.join(user_aliases)}`)"
                )
                lines.append(
                    f"- **Thinking Mode:** `{raw_think_mode}` (base budget: `{self.valves.MAX_THINK_TOKENS}` tokens)"
                )
                lines.append(
                    f"- **Room Rules:** Banter `{banter_pct}%` | History `{max_hist}` msgs | Max Words `{self.valves.MAX_WORDS_PER_REPLY}` | Memory `{'ON' if self.valves.ENABLE_MEMORY else 'OFF'}`"
                )
                out_who = "\n".join(lines)
                self._debug_log(
                    "DEBUG_PIPE_OUT",
                    f"chat={chat_key[:12]} cmd=who agents={names}",
                )
                yield out_who
                return
            async with aiohttp.ClientSession() as session:
                if re.search(r"\b(?:save\s+memory|/remember)\b", last_msg):
                    await emit_status("Summarizing memory...")
                    tail = re.sub(
                        r"^.*?\b(?:save\s+memory|/remember)\b\s*:?\s*",
                        "",
                        raw_last,
                        flags=re.IGNORECASE,
                    ).strip(" .!?")
                    summary = await self._summarize_for_memory(
                        session, messages, loaded[0]["base_model"], focus=tail
                    )
                    if not summary and tail:
                        summary = tail
                    ok = await self._save_memory(user_id, summary)
                    out_mem = (
                        f"*(Saved summary to Memory: {summary})*"
                        if ok
                        else "*[Could not save memory—check ENABLE_MEMORY Valve.]*"
                    )
                    self._debug_log(
                        "DEBUG_PIPE_OUT",
                        f"chat={chat_key[:12]} cmd=remember ok={ok} out_head={out_mem[:180]!r}",
                    )
                    yield out_mem
                    return

                if last_msg.startswith("/pic ") or (body.get("features") or {}).get(
                    "image_generation"
                ):
                    await emit_status("Generating image...")
                    img_prompt = (
                        raw_last[5:].strip()
                        if last_msg.startswith("/pic ")
                        else raw_last
                    )
                    out_pic = await self._generate_photo(
                        img_prompt, __request__, user_obj
                    )
                    self._debug_log(
                        "DEBUG_PIPE_OUT",
                        f"chat={chat_key[:12]} cmd=pic prompt={img_prompt[:120]!r} out_head={out_pic.strip()!r}",
                    )
                    yield out_pic
                    return

                memories_block = await self._get_memories_text(user_id)
                tagged_hits = []
                for n in names:
                    positions = [
                        last_msg.index(f"@{al.lower()}")
                        for al in agents[n]["aliases"]
                        if f"@{al.lower()}" in last_msg
                    ]
                    if positions:
                        tagged_hits.append((min(positions), n))
                tagged = sorted(tagged_hits)
                if tagged:
                    queue = [n for _, n in tagged]
                    route_src = "tagged"
                else:
                    direct_hits = []
                    for n in names:
                        al_re = "|".join(re.escape(al) for al in agents[n]["aliases"])
                        dm = re.search(
                            rf"^(?:hey|yo|ok|okay|now|well)?[\s,]*\b(?:{al_re})\b\s*[,!?]",
                            raw_last.strip(),
                            flags=re.IGNORECASE,
                        )
                        if dm:
                            direct_hits.append((dm.start(), n))
                    if direct_hits:
                        queue = [sorted(direct_hits)[0][1]]
                        route_src = "direct_address"
                    else:
                        await emit_status("Choosing next speaker...")
                        picked = await self._ask_director(
                            session, messages, names, loaded[0]["base_model"]
                        )
                        queue = [picked[0]] if picked else [names[0]]
                        route_src = "director"
                max_handoffs = int(self.valves.MAX_BANTER_HANDOFFS)
                history, printed_any, turns, handoffs = list(messages), False, 0, 0
                tail_msg = last_msg[-500:]
                direct_photo_req = bool(
                    re.search(
                        r"\b(?:photo|photos|pic|pics|picture|pictures|selfie|selfies|image|images|snapshot|camera|show me|let me see|what do you look like|what are you wearing)\b",
                        tail_msg,
                        flags=re.IGNORECASE,
                    )
                )
                prev_asst = next(
                    (
                        str(m.get("content", ""))
                        for m in reversed(messages[:-1])
                        if m.get("role") == "assistant"
                    ),
                    "",
                )
                repeat_photo = bool(
                    "![photo](" in prev_asst
                    and re.search(
                        r"\b(?:another|one more|again|next one|send me one|send one|show one|wearing)\b",
                        tail_msg,
                        flags=re.IGNORECASE,
                    )
                )
                user_asked_photo = direct_photo_req or repeat_photo
                allow_photo = not self.valves.REQUIRE_PHOTO_REQUEST or user_asked_photo

                self._debug_log(
                    "DEBUG_PIPE_IN",
                    f"chat={chat_key[:12]} route={route_src} initial_queue={queue} "
                    f"user_asked_photo={user_asked_photo} allow_photo={allow_photo} "
                    f"memories_loaded={bool(memories_block)}",
                )

                photo_rule = (
                    " If asked for a photo/selfie, include [PHOTO: detailed visual prompt] inline."
                    if (self.valves.GENERATE_PHOTOS and allow_photo)
                    else ""
                )
                mem_rule = (
                    " If the user asks you to remember something or shares a major lasting fact, include [MEMORY: concise fact] inline."
                    if self.valves.ENABLE_MEMORY
                    else ""
                )
                user_max_words = getattr(uv, "MAX_WORDS_PER_REPLY", None)
                max_words = int(
                    user_max_words
                    if user_max_words is not None
                    else self.valves.MAX_WORDS_PER_REPLY
                )
                user_max_think = getattr(uv, "MAX_THINK_TOKENS", None)
                base_max_think = int(
                    user_max_think
                    if user_max_think is not None
                    else self.valves.MAX_THINK_TOKENS
                )

                all_aliases = [
                    al for n in names for al in agents[n]["aliases"]
                ] + user_aliases
                all_names_re = "|".join(re.escape(al) for al in all_aliases)
                any_pfx = re.compile(
                    rf"^\s*(?:###\s*)?(?:\[|\()?\**\s*(?:{all_names_re})\s*\**\s*(?:said)?(?:\]|\))?\s*:\s*",
                    re.IGNORECASE,
                )
                mem_tag_re = re.compile(
                    r"\[MEMORY:\s*((?:[^\[\]]|\[[^\]]*\])+)\]",
                    re.IGNORECASE,
                )
                photo_tag_re = re.compile(
                    r"\[PHOTO:\s*((?:[^\[\]]|\[[^\]]*\])+)\]",
                    re.IGNORECASE,
                )
                strip_tags_re = re.compile(
                    r"\[(?:PHOTO|MEMORY):(?:[^\[\]]|\[[^\]]*\])*\]?",
                    re.IGNORECASE,
                )
                slot_colors = [
                    self.valves.AGENT_1_COLOR,
                    self.valves.AGENT_2_COLOR,
                    self.valves.AGENT_3_COLOR,
                    self.valves.AGENT_4_COLOR,
                    self.valves.AGENT_5_COLOR,
                ]
                photo_triggered_this_turn = False
                while queue and turns < max_turns:
                    speaker = queue.pop(0)
                    turns += 1
                    agent = agents[speaker]
                    think_param, think_on, resolved_think_label = (
                        self._resolve_think_param(
                            raw_think_mode, body, agent.get("params")
                        )
                    )
                    if user_max_think is not None:
                        max_think_tokens = base_max_think
                    elif resolved_think_label == "low":
                        max_think_tokens = min(base_max_think, 300)
                    elif resolved_think_label == "high":
                        max_think_tokens = min(8000, int(base_max_think * 2))
                    else:
                        max_think_tokens = base_max_think

                    slot_idx = names.index(speaker) if speaker in names else 0
                    badge = (
                        self._color_to_badge(slot_colors[slot_idx])
                        if (
                            self.valves.COLOR_CODED_NAMES
                            and slot_idx < len(slot_colors)
                        )
                        else ""
                    )
                    badge_prefix = f"{badge} " if badge else ""
                    avatar = agent.get("avatar", "") if show_avatars else ""
                    if show_avatars and avatar:
                        header = f"### ![{speaker}]({avatar}) {badge_prefix}**{speaker}**\n\n"
                    else:
                        header = f"### {badge_prefix}**{speaker}**\n\n"

                    others = [n for n in names if n != speaker]
                    others_str = " or ".join(others + ["the User"])
                    other_aliases = [al for o in others for al in agents[o]["aliases"]]
                    all_stop_aliases = other_aliases + user_aliases
                    user_narration_stops = [
                        s
                        for ual in user_aliases
                        if ual.lower() not in ("you", "user")
                        for variant in {ual, ual.lower(), ual.capitalize()}
                        for s in (
                            f"\n*{variant} ",
                            f"\n{variant} says",
                            f"\n{variant} smiles",
                            f"\n{variant} looks",
                            f"\n{variant} steps",
                            f"\n{variant} leans",
                        )
                    ]
                    stops = (
                        [
                            s
                            for al in all_stop_aliases
                            for variant in {al, al.lower()}
                            for s in (
                                f"\n{variant}:",
                                f"\n({variant}):",
                                f"\n[{variant}]:",
                                f"\n**{variant}**:",
                                f"\n**{variant}:**",
                                f"### {variant}",
                            )
                        ]
                        + user_narration_stops
                        + ["\n### ", "\n---"]
                    )
                    if photo_triggered_this_turn:
                        active_photo_rule = " Do NOT send a photo, describe a photo prompt, or use [PHOTO:] tags; another agent already shared a photo this turn."
                    else:
                        active_photo_rule = photo_rule
                    think_nudge = (
                        f" Keep internal thinking brief (under {max_think_tokens} tokens) so your spoken reply is complete."
                        if think_on
                        else ""
                    )
                    room_cast = ", ".join(["User"] + names)
                    prompt = (
                        f"{agent['system']}{memories_block}\n\n"
                        f"[CURRENT MODE: GROUP CHAT — Participants in room: {room_cast}. You are in a shared group conversation: keep private 1-on-1 secrets to yourself unless asked, react naturally to everyone present, and keep banter punchy.]\n"
                        f"IDENTITY LOCK: You are {speaker}. You are NOT {others_str}. Respond ONLY as {speaker}, addressing the User directly as 'you' (never refer to the User in third person by name). Keep quick banter punchy at 3-5 sentences, or expand up to 2 paragraphs when the scene calls for detail. Never write lines, thoughts, or actions for {others_str}. Do NOT start with '{speaker}:'.{active_photo_rule}{mem_rule}{think_nudge}"
                    )

                    await emit_status(f"{speaker} is responding...")
                    cleaned = self._clean_messages(
                        prompt,
                        history,
                        speaker,
                        others,
                        max_msgs=max_hist,
                        user_label=user_label,
                    )

                    if getattr(self.valves, "DEBUG_LOGGING", False):
                        sys_txt = (
                            cleaned[0].get("content", "")
                            if cleaned and cleaned[0].get("role") == "system"
                            else ""
                        )
                        roles_seq = [m.get("role", "?") for m in cleaned]
                        cfg_ctx = (agent.get("params") or {}).get("num_ctx")
                        last_u_tail = (
                            re.sub(r"\s+", " ", str(cleaned[-1].get("content", "")))[
                                -260:
                            ]
                            if cleaned
                            else ""
                        )
                        self._debug_log(
                            "DEBUG_OLLAMA_REQ",
                            f"chat={chat_key[:12]} turn={turns} handoff={handoffs} "
                            f"speaker={speaker} base_model={agent['base_model']} "
                            f"num_ctx={cfg_ctx} think={think_param} "
                            f"max_think={max_think_tokens} max_words={max_words} "
                            f"roles={roles_seq} sys_len={len(sys_txt)} "
                            f"sys_head={self._preview(sys_txt, 160)!r} "
                            f"last_u_tail={last_u_tail!r}",
                        )

                    raw_reply = await self._generate_turn(
                        session,
                        agent["base_model"],
                        cleaned,
                        stops,
                        max_words,
                        agent.get("params"),
                        max_think_tokens=max_think_tokens,
                        think_param=think_param,
                    )
                    full_reply = any_pfx.sub("", raw_reply, count=1).strip()
                    if all_stop_aliases:
                        other_re = "|".join(re.escape(al) for al in all_stop_aliases)
                        leak_match = re.search(
                            rf"(?:^|\n)\s*(?:###\s*)?(?:\[|\()?\**\s*(?:{other_re})\s*\**\s*(?:said|says|replies|asks|grins|laughs|smiles|sighs)?\s*(?:\]|\))?\s*:",
                            full_reply,
                            flags=re.IGNORECASE,
                        )
                        if leak_match:
                            self._debug_log(
                                "DEBUG_PIPE_OUT",
                                f"chat={chat_key[:12]} turn={turns} speaker={speaker} clipped_bleed_at={leak_match.start()}",
                            )
                            full_reply = full_reply[: leak_match.start()].strip()

                    named_user_aliases = [
                        ual
                        for ual in user_aliases
                        if ual.lower() not in ("you", "user")
                    ]
                    if named_user_aliases:
                        u_nar_re = "|".join(
                            re.escape(ual) for ual in named_user_aliases
                        )
                        u_leak = re.search(
                            rf"(?:^|\n)\s*\*?\s*(?:{u_nar_re})\b\s+(?:says|said|smiles|smirks|grins|looks|glances|steps|walks|leans|reaches|nods|laughs|chuckles|sighs|whispers|asks|replies|watches|pulls|holds|takes|moves|turns)\b",
                            full_reply,
                            flags=re.IGNORECASE,
                        )
                        if u_leak:
                            self._debug_log(
                                "DEBUG_PIPE_OUT",
                                f"chat={chat_key[:12]} turn={turns} speaker={speaker} clipped_user_narration_at={u_leak.start()}",
                            )
                            full_reply = full_reply[: u_leak.start()].strip()

                    saved_mems = 0
                    for mm in mem_tag_re.finditer(full_reply):
                        if await self._save_memory(user_id, mm.group(1).strip()):
                            saved_mems += 1

                    spoken_reply = self._sanitize_reply(
                        strip_tags_re.sub("", full_reply)
                    )
                    if spoken_reply and spoken_reply[-1] not in '.!?"*':
                        trimmed = re.sub(r'[^.!?"*]+$', "", spoken_reply).strip()
                        if len(trimmed) >= 15:
                            spoken_reply = trimmed
                    if spoken_reply.count("*") % 2 == 1:
                        spoken_reply += "*"

                    pm = (
                        photo_tag_re.search(full_reply)
                        if (allow_photo and not photo_triggered_this_turn)
                        else None
                    )
                    photo_prompt = pm.group(1).strip() if pm else ""
                    if (
                        not photo_prompt
                        and user_asked_photo
                        and not photo_triggered_this_turn
                        and self.valves.GENERATE_PHOTOS
                    ):
                        clean_photo_ctx = self._preview(
                            f"{raw_last}, {spoken_reply}", 400
                        )
                        photo_prompt = (
                            f"candid photo of {speaker}, {clean_photo_ctx}"
                        )[:400]
                    has_photo = bool(
                        photo_prompt
                        and not photo_triggered_this_turn
                        and self.valves.GENERATE_PHOTOS
                        and __request__
                        and user_obj
                    )

                    if len(spoken_reply) >= 1 or has_photo:
                        sep = "\n\n---\n\n" if printed_any else ""
                        yield f"{sep}{header}{spoken_reply}"
                        printed_any = True
                        if has_photo:
                            photo_triggered_this_turn = True
                            await emit_status(f"Generating photo for {speaker}...")
                            yield await self._generate_photo(
                                photo_prompt, __request__, user_obj
                            )
                    else:
                        self._debug_log(
                            "DEBUG_PIPE_OUT",
                            f"chat={chat_key[:12]} turn={turns} speaker={speaker} empty_reply_break=True",
                        )
                        break

                    newly_queued = []
                    if len(spoken_reply) >= 1 or has_photo:
                        hist_entry = spoken_reply
                        if has_photo:
                            hist_entry = (
                                f"{hist_entry} [Photo shared]".strip()
                                if hist_entry
                                else "[Photo shared]"
                            )
                        history.append(
                            {
                                "role": "user",
                                "content": f"({speaker} just said/did): {hist_entry}",
                            }
                        )
                        spoken_dialogue_only = re.sub(
                            r"\*[^*]+\*", " ", spoken_reply
                        ).strip()
                        for o in others:
                            o_pattern = "|".join(
                                re.escape(al) for al in agents[o]["aliases"]
                            )
                            if (
                                handoffs < max_handoffs
                                and turns + len(queue) < max_turns
                                and re.search(
                                    rf"\b(?:{o_pattern})\b",
                                    spoken_dialogue_only,
                                    re.IGNORECASE,
                                )
                                and o not in queue
                            ):
                                direct_ask = bool(
                                    re.search(
                                        rf"(?:(?:{o_pattern})\s*[,?!]|(?:ask|hey|yo|right|tell|at|to)\s+(?:{o_pattern})\b)",
                                        spoken_dialogue_only,
                                        re.IGNORECASE,
                                    )
                                )
                                o_slot = names.index(o) if o in names else 0
                                effective_prob = max(0.0, banter_prob - (o_slot * 0.10))
                                if direct_ask or random.random() < effective_prob:
                                    queue.append(o)
                                    newly_queued.append(o)
                                    handoffs += 1

                    self._debug_log(
                        "DEBUG_PIPE_OUT",
                        f"chat={chat_key[:12]} turn={turns} speaker={speaker} "
                        f"words={len(spoken_reply.split())} saved_mems={saved_mems} "
                        f"photo={has_photo} newly_queued={newly_queued} queue_rem={list(queue)} "
                        f"out_head={self._preview(spoken_reply, 180)!r}",
                    )
        except Exception as e:
            print(f"[GroupChatPipe] Error in pipe: {e}", flush=True)
            yield f"\n\n*(Pipe error: {e})*"
        finally:
            await emit_status("", done=True)

