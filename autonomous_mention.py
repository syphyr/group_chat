"""
title: Autonomous @Mention 1-on-1 Agents
author: Custom
version: 1.6.9
description: Exposes your 5 Workspace Models as private 1-on-1 agents (Jessica+, Mike+, etc.) with rich creative narrative framing, native Ollama think-level control, action-aware vocative routing, strict @Name summoning with entry/exit announcements, stateless room state sensor, !who check, user-controlled !leave exits, inline images, and Open WebUI Memory saving/recall.
"""

import re, json, inspect, httpx
from typing import Optional, AsyncGenerator
from fastapi import Request
from pydantic import BaseModel, Field
from open_webui.models.models import Models
from open_webui.models.users import Users
from open_webui.models.memories import Memories
from open_webui.routers.images import image_generations, GenerateImageForm


class Pipe:
    class Valves(BaseModel):
        OLLAMA_BASE_URL: str = Field(
            default="http://ollama:11434",
            description="Ollama API base URL",
        )
        FALLBACK_BASE_MODEL: str = Field(
            default="Qwen4-35B-A3B-OBLITERATED2-sunkencity-MTP-GGUF:Q4_K_M",
            description="Fallback Ollama model if a Workspace Model lacks base_model_id",
        )
        AGENT_IDS: str = Field(
            default="jessica,mike,kelly,brian,jenny",
            description="Comma-separated Workspace Model IDs or names for the 5 agents",
        )
        SPEAKER_BADGES: str = Field(
            default="jessica:🟣,mike:🔵,kelly:🟢,brian:🟠,jenny:🟡",
            description="Comma-separated name:emoji color badges for each character",
        )
        DEBUG_LOGGING: bool = Field(
            default=False,
            description="Toggle ON to print [DEBUG_PIPE_IN], [DEBUG_OLLAMA_REQ], and [DEBUG_PIPE_OUT] payload diagnostics to Open WebUI server logs.",
        )
        GUEST_BLOCKQUOTE: bool = Field(
            default=True,
            description="Render summoned guests inside shaded blockquote callout cards (> ) to visually separate them from the host",
        )
        ALLOW_GUEST_SELF_LEAVE: bool = Field(
            default=False,
            description="Allow summoned guests to dismiss themselves via [LEAVE] (keep False so guests stay until dismissed)",
        )
        ALLOW_HOST_AUTO_LEAVE: bool = Field(
            default=False,
            description="Allow the host agent to dismiss guests autonomously via @Name !leave (keep False so only you dismiss guests)",
        )
        MAX_AGENT_HANDOFFS: int = Field(
            default=3,
            ge=1,
            le=8,
            description="Maximum autonomous @mention agent-to-agent replies per user turn",
        )
        MAX_HISTORY_MESSAGES: int = Field(
            default=16,
            ge=6,
            le=60,
            description="Max recent messages kept in LLM prompt context per turn",
        )
        THINK_LEVEL: str = Field(
            default="low",
            description="Ollama reasoning level: 'off', 'low', 'medium', 'high', or 'default'",
        )
        ENABLE_IMAGE_GENERATION: bool = Field(
            default=True,
            description="Allow agents to generate inline images via [PHOTO: ...] tags and !pic commands",
        )
        ENABLE_MEMORY: bool = Field(
            default=True,
            description="Load saved Open WebUI user memories and allow !remember + autonomous [MEMORY: ...] saving",
        )

    def __init__(self):
        self.valves = self.Valves()
        self.type = "manifold"
        self.id = "auto_mention_1on1"
        self.name = ""

    def _debug_log(self, tag: str, msg: str) -> None:
        if getattr(self.valves, "DEBUG_LOGGING", False):
            print(f"[{tag}] {msg}", flush=True)

    async def pipes(self) -> list[dict]:
        wanted = [
            x.strip() for x in (self.valves.AGENT_IDS or "").split(",") if x.strip()
        ]
        return [
            {
                "id": token.lower(),
                "name": f"{token.capitalize()}+",
            }
            for token in wanted
        ]

    def _get_badge(self, name: str) -> str:
        low = (name or "").strip().lower()
        first = low.split()[0] if low else ""
        for pair in (self.valves.SPEAKER_BADGES or "").split(","):
            if ":" in pair:
                k, v = pair.split(":", 1)
                k_low = k.strip().lower()
                if k_low in (low, first) and v.strip():
                    return v.strip() + " "
        return "💬 "

    async def _get_all_models(self) -> list:
        found = []
        for fn_name in ("get_models", "get_all_models"):
            fn = getattr(Models, fn_name, None)
            if callable(fn):
                try:
                    res = fn()
                    items = await res if inspect.isawaitable(res) else (res or [])
                    if items:
                        found.extend(items)
                except Exception as e:
                    print(
                        f"[AutoMentionPipe] Model lookup error ({fn_name}): {e}",
                        flush=True,
                    )
        return found

    async def _load_roster(self) -> list[dict]:
        wanted = [
            x.strip() for x in (self.valves.AGENT_IDS or "").split(",") if x.strip()
        ]
        all_m = await self._get_all_models()
        roster = []
        for raw_token in wanted:
            token = raw_token.lower()
            match = next(
                (
                    m
                    for m in all_m
                    if (getattr(m, "id", "") or "").strip().lower() == token
                    or (getattr(m, "name", "") or "").strip().lower() == token
                ),
                None,
            )
            if match:
                params = (
                    match.params.model_dump() if getattr(match, "params", None) else {}
                )
                meta = match.meta.model_dump() if getattr(match, "meta", None) else {}
                clean_name = (match.name or match.id).strip()
                roster.append(
                    {
                        "id": match.id,
                        "name": clean_name,
                        "badge": self._get_badge(clean_name),
                        "base_model": getattr(match, "base_model_id", None)
                        or self.valves.FALLBACK_BASE_MODEL,
                        "system": params.get("system") or f"You are {clean_name}.",
                        "params": params,
                        "avatar": meta.get("profile_image_url") or "",
                    }
                )
            else:
                clean_name = raw_token.capitalize()
                roster.append(
                    {
                        "id": token,
                        "name": clean_name,
                        "badge": self._get_badge(clean_name),
                        "base_model": self.valves.FALLBACK_BASE_MODEL,
                        "system": f"You are {clean_name}.",
                        "params": {},
                        "avatar": "",
                    }
                )
        return roster

    async def _resolve_user_id(self, user_dict: Optional[dict]) -> str:
        if isinstance(user_dict, dict) and user_dict.get("id"):
            return str(user_dict["id"])
        try:
            all_u = Users.get_users()
            u_list = await all_u if inspect.isawaitable(all_u) else (all_u or [])
            if isinstance(u_list, dict):
                u_list = u_list.get("users") or []
            if u_list:
                first = u_list[0]
                return str(
                    first.get("id")
                    if isinstance(first, dict)
                    else getattr(first, "id", "")
                )
        except Exception as e:
            print(f"[AutoMentionPipe] User resolve error: {e}", flush=True)
        return ""

    async def _get_user_memories_text(self, user_dict: Optional[dict]) -> str:
        if not self.valves.ENABLE_MEMORY:
            return ""
        uid = await self._resolve_user_id(user_dict)
        if not uid:
            return ""
        try:
            res = Memories.get_memories_by_user_id(uid)
            mems = await res if inspect.isawaitable(res) else (res or [])
            lines = []
            for m in mems[-25:]:
                c = (
                    m.get("content")
                    if isinstance(m, dict)
                    else getattr(m, "content", "")
                )
                if c and str(c).strip():
                    lines.append(f"- {str(c).strip()}")
            if lines:
                return (
                    "\n\n[USER MEMORIES — Known facts about the user:]\n"
                    + "\n".join(lines)
                )
        except Exception as e:
            print(f"[AutoMentionPipe] Memory load error: {e}", flush=True)
        return ""

    async def _save_user_memory(self, content: str, user_dict: Optional[dict]) -> bool:
        if not self.valves.ENABLE_MEMORY or not (content or "").strip():
            return False
        uid = await self._resolve_user_id(user_dict)
        if not uid:
            return False
        try:
            clean = content.strip()
            existing_res = Memories.get_memories_by_user_id(uid)
            existing = (
                await existing_res
                if inspect.isawaitable(existing_res)
                else (existing_res or [])
            )
            for m in existing:
                old = (
                    m.get("content")
                    if isinstance(m, dict)
                    else getattr(m, "content", "")
                )
                if str(old or "").strip().lower() == clean.lower():
                    return True
            ins = Memories.insert_new_memory(uid, clean)
            if inspect.isawaitable(ins):
                await ins
            return True
        except Exception as e:
            print(f"[AutoMentionPipe] Memory save error: {e}", flush=True)
            return False

    async def _generate_image_markdown(
        self,
        prompt: str,
        request: Optional[Request],
        user_dict: Optional[dict],
    ) -> str:
        if not self.valves.ENABLE_IMAGE_GENERATION or not prompt.strip():
            return ""
        try:
            user_obj = None
            if isinstance(user_dict, dict) and user_dict.get("id"):
                u_res = Users.get_user_by_id(user_dict["id"])
                user_obj = await u_res if inspect.isawaitable(u_res) else u_res
            if not user_obj:
                all_u = Users.get_users()
                u_list = await all_u if inspect.isawaitable(all_u) else (all_u or [])
                if isinstance(u_list, dict):
                    u_list = u_list.get("users") or []
                user_obj = u_list[0] if u_list else None

            req_obj = request
            if req_obj is None:
                from open_webui.main import app as owui_app

                req_obj = Request({"type": "http", "app": owui_app, "headers": []})

            if not user_obj:
                return f"\n\n*(Image unavailable: could not resolve user for `{prompt.strip()}`)*"

            form = GenerateImageForm(prompt=prompt.strip())
            res = image_generations(request=req_obj, form_data=form, user=user_obj)
            images = await res if inspect.isawaitable(res) else res
            if isinstance(images, list) and images:
                urls = []
                for item in images:
                    url = (
                        item.get("url")
                        if isinstance(item, dict)
                        else getattr(item, "url", None)
                    )
                    if url:
                        urls.append(f"\n\n![{prompt.strip()}]({url})")
                if urls:
                    return "".join(urls)
        except Exception as e:
            print(f"[AutoMentionPipe] Image generation error: {e}", flush=True)
            return f"\n\n*(Image generation failed: {e})*"
        return ""

    def _clean_cmd_text(self, text: str) -> str:
        return re.sub(r"[\u200b\u200c\u200d\u2800\ufeff\xa0]", "", text or "").strip()

    def _agent_aliases(self, a: dict) -> list[str]:
        a_id = (a.get("id") or "").strip()
        a_name = (a.get("name") or "").strip()
        aliases = []
        if a_name:
            aliases.append(a_name)
            aliases.append(re.sub(r"\s+", "_", a_name))
            aliases.append(re.sub(r"\s+", "-", a_name))
        if a_id:
            aliases.append(a_id)
        if a_name and " " in a_name:
            aliases.append(a_name.split()[0])
        seen = set()
        out = []
        for al in aliases:
            low = al.lower()
            if low and low not in seen:
                seen.add(low)
                out.append(al)
        return out

    def _strip_roster_mentions(self, text: str, roster: list[dict]) -> str:
        if not text or "@" not in text:
            return text or ""
        aliases = []
        for a in roster:
            aliases.extend(self._agent_aliases(a))
        aliases.sort(key=len, reverse=True)
        cleaned = text
        for al in aliases:
            esc = re.escape(al)
            pattern = rf'(?:^|(?<=[\s(\["\'*]))@(?:["\']{esc}["\']|{esc})(?=$|[\s.,!?;:)\"\'*\]])'
            cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\s*@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+)\s*', " ", cleaned)
        return re.sub(r" {2,}", " ", cleaned).strip()

    def _find_mentioned_agent(
        self,
        text: str,
        roster: list[dict],
        exclude_id: str = "",
        in_room_names: Optional[set[str]] = None,
        allow_all_plain_names: bool = False,
        require_direct_address: bool = False,
    ) -> Optional[dict]:
        raw = text or ""
        if "@" in raw:
            alias_pairs: list[tuple[str, dict]] = []
            for a in roster:
                if a["id"] == exclude_id:
                    continue
                for al in self._agent_aliases(a):
                    alias_pairs.append((al, a))
            alias_pairs.sort(key=lambda x: len(x[0]), reverse=True)
            for al, a in alias_pairs:
                esc = re.escape(al)
                pattern = rf'(?:^|(?<=[\s(\["\'*]))@(?:["\']{esc}["\']|{esc})(?=$|[\s.,!?;:)\"\'*\]])'
                if re.search(pattern, raw, flags=re.IGNORECASE):
                    return a

        room_low = {n.lower() for n in (in_room_names or set())}
        candidates = [
            a
            for a in roster
            if a["id"] != exclude_id
            and a["name"]
            and (allow_all_plain_names or (a["name"].lower() in room_low))
        ]
        if not candidates:
            return None

        spoken = re.sub(r"\*[^*\n]+\*", " ", raw)
        spoken = re.sub(r"[ \t]{2,}", " ", spoken).strip()

        best_vocative = None
        best_pos = 10**9
        for a in candidates:
            fw = re.escape(a["name"].split()[0])
            voc_patterns = [
                rf"(?:^|[.!?\n])\s*(?:hey|hi|yo|well|so|ok|okay|and|but|listen|look|come on)?[\s,!-]*{fw}\b",
                rf",\s*{fw}\s*[,!?.]",
                rf",\s*{fw}\s*$",
            ]
            for pat in voc_patterns:
                m = re.search(pat, spoken, re.I)
                if m and m.start() < best_pos:
                    best_pos = m.start()
                    best_vocative = a
        if best_vocative:
            return best_vocative

        if require_direct_address:
            return None
        earliest_agent = None
        earliest_idx = 10**9
        for a in candidates:
            fw = re.escape(a["name"].split()[0])
            m = re.search(rf"\b{fw}\b", raw, re.I)
            if m and m.start() < earliest_idx:
                earliest_idx = m.start()
                earliest_agent = a
        return earliest_agent

    def _parse_full_transcript(
        self, messages: list[dict], roster: list[dict], default_agent: dict
    ) -> list[dict]:
        name_map = {a["name"].lower(): a["name"] for a in roster}
        turns = []
        event_pat = re.compile(
            r"\*\(([^()]+?)\s+has\s+(entered|left)\s+the\s+room\)\*", re.I
        )
        speaker_pat = re.compile(r"(?m)^(?:>\s*)?[^\w\r\n*]*\*\*([^*]+)\*\*:\s*")

        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "user")
            if role == "system":
                continue
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                turns.append({"role": "user", "speaker": "User", "content": content})
            elif role == "assistant":
                if content.lstrip().startswith("*(Room check"):
                    continue
                cleaned_all = re.sub(
                    r"\s*\*\(Memory saved:[^)]+\)\*\s*", "\n\n", content
                )
                cleaned_all = re.sub(r"(?m)^\s*---\s*$", "", cleaned_all).strip()

                tokens = []
                for em in event_pat.finditer(cleaned_all):
                    ev_kind = (
                        "ENTERED"
                        if em.group(2).strip().lower() == "entered"
                        else "LEFT"
                    )
                    tokens.append(
                        (em.start(), em.end(), "event", em.group(1).strip(), ev_kind)
                    )
                for sm in speaker_pat.finditer(cleaned_all):
                    tokens.append(
                        (sm.start(), sm.end(), "speaker", sm.group(1).strip(), "")
                    )
                tokens.sort(key=lambda x: x[0])

                if not tokens:
                    unquoted = re.sub(r"(?m)^>\s?", "", cleaned_all).strip()
                    stripped = re.sub(
                        r"^\s*[^\w\r\n*]*\*\*[^*]+\*\*\s*:\s*",
                        "",
                        unquoted,
                        count=1,
                    ).strip()
                    if stripped:
                        turns.append(
                            {
                                "role": "assistant",
                                "speaker": default_agent["name"],
                                "content": stripped,
                            }
                        )
                else:
                    first_start = tokens[0][0]
                    if first_start > 0:
                        lead = re.sub(
                            r"(?m)^>\s?", "", cleaned_all[:first_start]
                        ).strip()
                        if lead:
                            turns.append(
                                {
                                    "role": "assistant",
                                    "speaker": default_agent["name"],
                                    "content": lead,
                                }
                            )
                    for idx, (st, en, kind, label, ev_kind) in enumerate(tokens):
                        nxt_st = (
                            tokens[idx + 1][0]
                            if idx + 1 < len(tokens)
                            else len(cleaned_all)
                        )
                        sp = name_map.get(label.lower(), label)
                        if kind == "event":
                            turns.append(
                                {"role": "event", "speaker": sp, "content": ev_kind}
                            )
                            trailing = re.sub(
                                r"(?m)^>\s?", "", cleaned_all[en:nxt_st]
                            ).strip()
                            if trailing:
                                turns.append(
                                    {
                                        "role": "assistant",
                                        "speaker": default_agent["name"],
                                        "content": trailing,
                                    }
                                )
                        else:
                            seg = re.sub(
                                r"(?m)^>\s?", "", cleaned_all[en:nxt_st]
                            ).strip()
                            if seg:
                                turns.append(
                                    {"role": "assistant", "speaker": sp, "content": seg}
                                )

        return turns

    def _compute_room_state(
        self,
        full_turns: list[dict],
        host_agent: dict,
        roster: list[dict],
    ) -> dict:
        valid_names = {a["name"] for a in roster}
        in_room = {host_agent["name"]}
        recently_left = []
        for t in full_turns:
            sp = t.get("speaker", "")
            if sp not in valid_names:
                continue
            if t.get("role") == "assistant" or (
                t.get("role") == "event" and t.get("content") == "ENTERED"
            ):
                in_room.add(sp)
                if sp in recently_left:
                    recently_left.remove(sp)
            elif t.get("role") == "event" and t.get("content") == "LEFT":
                if sp != host_agent["name"]:
                    in_room.discard(sp)
                    if sp not in recently_left:
                        recently_left.append(sp)

        return {"present": in_room, "left": recently_left}

    def _mark_joined(self, state: dict, name: str) -> None:
        state["present"].add(name)
        if name in state["left"]:
            state["left"].remove(name)

    def _mark_left(self, state: dict, name: str, host_name: str) -> None:
        if name != host_name:
            state["present"].discard(name)
            if name not in state["left"]:
                state["left"].append(name)

    def _build_ollama_messages(
        self,
        agent: dict,
        roster: list[dict],
        turns: list[dict],
        in_room: set[str],
        recently_left: list[str],
        memory_block: str = "",
        is_spawned_guest: bool = False,
    ) -> list[dict]:
        others = [a["name"] for a in roster if a["id"] != agent["id"]]
        others_list = ", ".join(others) if others else "no one else"
        active_cast = set(in_room)
        active_cast.add(agent["name"])

        extras = []
        if self.valves.ENABLE_IMAGE_GENERATION:
            extras.append(
                "Only if the user explicitly asks for a photo/selfie, end with [PHOTO: detailed description]."
            )
        if self.valves.ENABLE_MEMORY:
            extras.append(
                "If the user shares an important new personal fact worth remembering, end with [MEMORY: third-person fact]."
            )
        extra_str = (" " + " ".join(extras)) if extras else ""

        if len(active_cast) <= 1 and not is_spawned_guest:
            left_note = (
                f" ({', '.join(recently_left)} left earlier; you and User are alone now.)"
                if recently_left
                else ""
            )
            scene_header = (
                f"[SCENE: Private 1-on-1 with User. Present: User, {agent['name']}. Absent: {others_list}.]{left_note}\n"
                f"Write your full, unhurried response as {agent['name']} with rich sensory detail, emotion, and natural pacing. "
                f"Do NOT compress or abbreviate your response. "
                f"Only tag someone absent with @Name (e.g. @{others[0] if others else 'Mike'}) if you want them to enter right now.{extra_str}\n\n"
            )
        else:
            in_room_others = sorted(s for s in active_cast if s != agent["name"])
            not_in_room = [n for n in others if n not in active_cast]
            cast_str = ", ".join(sorted({"User"} | active_cast))
            absent_str = ", ".join(not_in_room) if not_in_room else "none"
            sample_other = in_room_others[0] if in_room_others else "Mike"
            summon_note = (
                f" Tag absent people ({absent_str}) with @Name to summon them."
                if not_in_room
                else ""
            )
            leave_rule = ""
            if is_spawned_guest and self.valves.ALLOW_GUEST_SELF_LEAVE:
                leave_rule = " Only add [LEAVE] at the end if asked to leave."
            elif not is_spawned_guest and self.valves.ALLOW_HOST_AUTO_LEAVE:
                leave_rule = f" Only if User asks to dismiss a guest, end with @Name !leave (e.g. @{sample_other} !leave)."

            scene_header = (
                f"[COLLABORATIVE MULTI-CHARACTER SCENE — Present: {cast_str} | Absent: {absent_str}]\n"
                f"You are playing ONLY {agent['name']}. Never speak or act for {', '.join(others)}, and never prefix your reply with your name. "
                f"Match the narrative richness, sensory detail, and literary depth of the scene—do NOT compress or abbreviate your response. "
                f"Include someone's name (e.g. {sample_other}) whenever you want them to respond next.{summon_note}{leave_rule}{extra_str}\n\n"
            )

        sys_prompt = scene_header + agent["system"] + memory_block
        built = [{"role": "system", "content": sys_prompt}]

        def _append_user(msg_text: str) -> None:
            if built[-1]["role"] == "user":
                built[-1]["content"] += f"\n\n{msg_text}"
            else:
                built.append({"role": "user", "content": msg_text})

        for t in turns:
            if t["role"] == "event" and t["content"] == "LEFT":
                _append_user(f"*({t['speaker']} has left the room)*")
            elif t["role"] == "event" and t["content"] == "ENTERED":
                _append_user(f"*({t['speaker']} has entered the room)*")
            elif t["role"] == "user":
                _append_user(t["content"])
            elif t["speaker"] == agent["name"]:
                built.append({"role": "assistant", "content": t["content"]})
            else:
                _append_user(f"{t['speaker']}: {t['content']}")

        return built

    async def _stream_agent_turn(
        self,
        agent: dict,
        ollama_messages: list[dict],
        show_header: bool,
        is_guest_blockquote: bool = False,
        entered_notice: str = "",
    ) -> AsyncGenerator[str, None]:
        params = agent.get("params") or {}
        options = {}
        skip_keys = {"system", "custom_params"}
        for k, v in params.items():
            if k not in skip_keys and v is not None:
                options[k] = v

        payload = {
            "model": agent["base_model"],
            "messages": ollama_messages,
            "stream": True,
            "options": options,
        }
        lvl = (self.valves.THINK_LEVEL or "").strip().lower()
        if lvl == "off":
            payload["think"] = False
        elif lvl in ("low", "medium", "high"):
            payload["think"] = lvl

        if entered_notice:
            yield f"*({entered_notice} has entered the room)*\n\n"

        use_bq = bool(is_guest_blockquote and self.valves.GUEST_BLOCKQUOTE)
        bq_prefix = "> " if use_bq else ""

        if show_header:
            badge = agent.get("badge") or ""
            yield f"{bq_prefix}{badge}**{agent['name']}**: "
        elif use_bq:
            yield bq_prefix

        in_think = False
        prefix_buf = ""
        prefix_checked = False
        tag_buf = ""
        leave_pat = re.compile(
            r'(?:@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+)\s+)?[!/]leave(?:\s+@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+)|\s+all)?[.!?,]*',
            re.I,
        )

        def _fmt_out(chunk_str: str) -> str:
            if not use_bq or "\n" not in chunk_str:
                return chunk_str
            return chunk_str.replace("\n", "\n> ")

        url = f"{self.valves.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except Exception:
                            continue
                        msg = chunk.get("message") or {}
                        tok = msg.get("content") or ""
                        if not tok:
                            if chunk.get("done"):
                                break
                            continue

                        if "<think>" in tok:
                            in_think = True
                            tok = tok.split("<think>", 1)[0]
                        if in_think:
                            if "</think>" in tok:
                                in_think = False
                                tok = tok.split("</think>", 1)[1]
                            else:
                                continue
                        if not tok:
                            continue
                        if not prefix_checked:
                            prefix_buf += tok
                            if len(prefix_buf) < 28 and "\n" not in prefix_buf:
                                continue
                            prefix_checked = True
                            tok = re.sub(
                                r"^\s*[^\w\r\n*]*\*\*[^*]+\*\*\s*:\s*",
                                "",
                                prefix_buf,
                                count=1,
                            )

                        tag_buf += tok
                        upper_buf = tag_buf.upper()
                        if any(
                            m in upper_buf for m in ("[PHOTO:", "[MEMORY:", "[LEAVE]")
                        ):
                            for marker in ("[PHOTO:", "[MEMORY:", "[LEAVE]"):
                                if marker in upper_buf:
                                    idx = upper_buf.find(marker)
                                    if idx > 0:
                                        yield _fmt_out(tag_buf[:idx])
                                    tag_buf = tag_buf[idx:]
                                    upper_buf = tag_buf.upper()
                            if "]" in tag_buf:
                                end_idx = tag_buf.find("]")
                                yield tag_buf[: end_idx + 1]
                                tag_buf = tag_buf[end_idx + 1 :]
                                upper_buf = tag_buf.upper()
                        elif leave_pat.search(tag_buf):
                            m_cmd = leave_pat.search(tag_buf)
                            if m_cmd:
                                if m_cmd.start() > 0:
                                    yield _fmt_out(tag_buf[: m_cmd.start()])
                                yield m_cmd.group(0)
                                tag_buf = tag_buf[m_cmd.end() :]
                        elif (
                            "[" in tag_buf
                            or "@" in tag_buf
                            or "!leave" in tag_buf.lower()
                            or "/leave" in tag_buf.lower()
                        ) and len(tag_buf) < 40:
                            continue
                        else:
                            yield _fmt_out(tag_buf)
                            tag_buf = ""

            if not prefix_checked and prefix_buf:
                cleaned = re.sub(
                    r"^\s*[^\w\r\n*]*\*\*[^*]+\*\*\s*:\s*",
                    "",
                    prefix_buf,
                    count=1,
                )
                yield _fmt_out(cleaned)
            elif tag_buf:
                yield _fmt_out(tag_buf)
        except Exception as e:
            print(
                f"[AutoMentionPipe] Error in _stream_agent_turn ({agent['name']}): {e}",
                flush=True,
            )
            yield f"\n\n*(Error streaming response from {agent['name']}: {e})*"

    async def pipe(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __request__: Optional[Request] = None,
        __metadata__: Optional[dict] = None,
    ) -> AsyncGenerator[str, None]:
        try:
            roster = await self._load_roster()
            if not roster:
                yield "Error: No matching agents found. Check AGENT_IDS in Pipe Valves."
                return

            raw_model = str(body.get("model") or "")
            selected_id = raw_model.split(".", 1)[-1].strip().lower()
            host_agent = next(
                (a for a in roster if a["id"].lower() == selected_id),
                roster[0],
            )

            meta = __metadata__ if isinstance(__metadata__, dict) else {}
            chat_key = str(
                meta.get("chat_id")
                or body.get("chat_id")
                or f"{(__user__ or {}).get('id', 'u')}:{host_agent['id']}"
            )

            raw_messages = body.get("messages") or []
            full_turns = self._parse_full_transcript(raw_messages, roster, host_agent)
            if not full_turns:
                return

            room_state = self._compute_room_state(full_turns, host_agent, roster)
            in_room = room_state["present"]
            recently_left = room_state["left"]

            turns = full_turns[-int(self.valves.MAX_HISTORY_MESSAGES) :]

            last_user_turn = next(
                (t for t in reversed(turns) if t["role"] == "user"), None
            )
            user_text = last_user_turn["content"] if last_user_turn else ""
            clean_cmd = self._clean_cmd_text(user_text)

            self._debug_log(
                "DEBUG_PIPE_IN",
                f"chat={chat_key[:12]} raw_model={raw_model} host={host_agent['name']} "
                f"in_room={sorted(in_room)} left={recently_left} "
                f"total_turns={len(full_turns)} window_turns={len(turns)} "
                f"user_head={re.sub(r'\s+', ' ', user_text)[:160]!r}",
            )

            if last_user_turn and re.match(r"^[!/]who[?!.]*$", clean_cmd, re.I):
                present = ", ".join(sorted({"User"} | in_room))
                absent = (
                    ", ".join(
                        sorted(a["name"] for a in roster if a["name"] not in in_room)
                    )
                    or "none"
                )
                gone = ", ".join(recently_left) if recently_left else "none"
                out_who = f"*(Room check — Present: {present} | Absent: {absent} | Recently left: {gone})*"
                self._debug_log(
                    "DEBUG_PIPE_OUT",
                    f"chat={chat_key[:12]} cmd=who out_head={out_who!r}",
                )
                yield out_who
                return

            if last_user_turn:
                m_mem = re.match(
                    r"^[!/]remember\s+(.+)$",
                    clean_cmd,
                    re.I | re.S,
                )
                if m_mem:
                    fact = m_mem.group(1).strip()
                    ok = await self._save_user_memory(fact, __user__)
                    out_mem = (
                        f"*(Saved to memory: {fact})*"
                        if ok
                        else "*(Memory is disabled or could not be saved.)*"
                    )
                    self._debug_log(
                        "DEBUG_PIPE_OUT",
                        f"chat={chat_key[:12]} cmd=remember ok={ok} out_head={out_mem!r}",
                    )
                    yield out_mem
                    return

            is_user_leave = False
            if last_user_turn and re.search(r"(?:^|\s)[!/]leave\b", clean_cmd, re.I):
                is_user_leave = True
                to_remove = []
                if re.search(r"[!/]leave\s+all\b", clean_cmd, re.I):
                    to_remove = [n for n in sorted(in_room) if n != host_agent["name"]]
                else:
                    target = self._find_mentioned_agent(
                        clean_cmd,
                        roster,
                        exclude_id=host_agent["id"],
                        in_room_names=in_room,
                        allow_all_plain_names=True,
                    )
                    if target and target["name"] in in_room:
                        to_remove = [target["name"]]
                    elif len(in_room) > 1:
                        last_guest = next(
                            (
                                t["speaker"]
                                for t in reversed(full_turns)
                                if t["role"] == "assistant"
                                and t["speaker"] in in_room
                                and t["speaker"] != host_agent["name"]
                            ),
                            None,
                        )
                        if last_guest:
                            to_remove = [last_guest]

                if to_remove:
                    for name in to_remove:
                        self._mark_left(room_state, name, host_agent["name"])
                        turns.append(
                            {"role": "event", "speaker": name, "content": "LEFT"}
                        )
                        yield f"*({name} has left the room)*\n\n"
                    last_user_turn["content"] = (
                        f"[System Note: {', '.join(to_remove)} just left the room. Continue naturally with whoever remains.]"
                    )
                else:
                    yield "*(No active guests in the room to dismiss.)*"
                    return

            user_target = self._find_mentioned_agent(
                last_user_turn["content"] if last_user_turn else "",
                roster,
                in_room_names=in_room,
            )

            direct_pic_prompt = ""
            if last_user_turn and not is_user_leave:
                cleaned_u = self._strip_roster_mentions(user_text, roster).strip(
                    " \t\r\n\u200b\u2800\ufeff\xa0"
                )
                m_pic = re.match(
                    r"^[!/](?:pic|photo|img|image)\s+(.+)$", cleaned_u, re.I | re.S
                )
                if m_pic:
                    direct_pic_prompt = m_pic.group(1).strip()
                    last_user_turn["content"] = (
                        f"[User asked you to share/show a photo of: {direct_pic_prompt}. Give a brief, natural 1-sentence comment as you share it.]"
                    )
                elif not cleaned_u.strip(" .?!,-0123456789\u200b\u2800\ufeff\xa0"):
                    last_asst_sp = next(
                        (
                            t["speaker"]
                            for t in reversed(turns)
                            if t["role"] == "assistant" and t["speaker"] in in_room
                        ),
                        "",
                    )
                    if not user_target and len(in_room) > 1 and last_asst_sp:
                        other_in_room = next(
                            (
                                a
                                for a in roster
                                if a["name"] in in_room and a["name"] != last_asst_sp
                            ),
                            None,
                        )
                        if other_in_room:
                            user_target = other_in_room

                    prev_sp = last_asst_sp or "the previous speaker"
                    target_name = (user_target or host_agent)["name"]
                    last_user_turn["content"] = (
                        f"[User gestures to {target_name} to respond directly to what {prev_sp} just said/asked above.]"
                    )
                else:
                    last_user_turn["content"] = cleaned_u

            memory_block = await self._get_user_memories_text(__user__)
            current_agent = user_target or host_agent
            just_entered = current_agent["name"] not in in_room
            self._mark_joined(room_state, current_agent["name"])
            if just_entered:
                turns.append(
                    {
                        "role": "event",
                        "speaker": current_agent["name"],
                        "content": "ENTERED",
                    }
                )

            is_multi_turn = False
            handoffs = 0
            max_handoffs = int(self.valves.MAX_AGENT_HANDOFFS)
            leave_strip_pat = re.compile(
                r'\s*(?:@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+)\s+)?[!/]leave(?:\s+@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+)|\s+all)?[.!?,]*\s*',
                re.I,
            )

            while True:
                is_guest = current_agent["id"] != host_agent["id"]
                show_header = is_multi_turn or is_guest
                ollama_msgs = self._build_ollama_messages(
                    current_agent,
                    roster,
                    turns,
                    in_room=in_room,
                    recently_left=recently_left,
                    memory_block=memory_block,
                    is_spawned_guest=is_guest,
                )

                if getattr(self.valves, "DEBUG_LOGGING", False):
                    sys_txt = (
                        ollama_msgs[0].get("content", "")
                        if ollama_msgs and ollama_msgs[0].get("role") == "system"
                        else ""
                    )
                    roles_seq = [m.get("role", "?") for m in ollama_msgs]
                    cfg_ctx = (current_agent.get("params") or {}).get("num_ctx")
                    last_u_tail = (
                        re.sub(r"\s+", " ", str(ollama_msgs[-1].get("content") or ""))[
                            -200:
                        ]
                        if ollama_msgs
                        else ""
                    )
                    self._debug_log(
                        "DEBUG_OLLAMA_REQ",
                        f"chat={chat_key[:12]} handoff={handoffs} host={host_agent['name']} "
                        f"active={current_agent['name']} is_guest={is_guest} base_model={current_agent['base_model']} "
                        f"num_ctx={cfg_ctx} think={self.valves.THINK_LEVEL} in_room={sorted(in_room)} left={recently_left} roles={roles_seq} "
                        f"sys_len={len(sys_txt)} sys_head={re.sub(r'\s+', ' ', sys_txt)[:160]!r} "
                        f"last_u_tail={last_u_tail!r}",
                    )

                reply_chunks = []
                async for piece in self._stream_agent_turn(
                    current_agent,
                    ollama_msgs,
                    show_header=show_header,
                    is_guest_blockquote=is_guest,
                    entered_notice=current_agent["name"] if just_entered else "",
                ):
                    reply_chunks.append(piece)
                    stripped_p = piece.strip()
                    is_photo_tag = bool(
                        re.match(r"^\[PHOTO:[^\]]+\]$", stripped_p, re.I)
                    )
                    is_mem_tag = bool(
                        re.match(r"^\[MEMORY:[^\]]+\]$", stripped_p, re.I)
                    )
                    is_leave_tag = stripped_p.upper() == "[LEAVE]"
                    is_leave_cmd = bool(leave_strip_pat.fullmatch(piece))
                    if (
                        not is_photo_tag
                        and not is_mem_tag
                        and not is_leave_tag
                        and not is_leave_cmd
                    ):
                        yield piece

                full_reply = "".join(reply_chunks).strip()
                unquoted_full = re.sub(r"(?m)^>\s?", "", full_reply).strip()
                unquoted_full = re.sub(
                    r"^\*\([^()]+?\s+has\s+entered\s+the\s+room\)\*\s*",
                    "",
                    unquoted_full,
                    flags=re.I,
                ).strip()
                clean_body = re.sub(
                    r"^\s*[^\w\r\n*]*\*\*[^*]+\*\*\s*:\s*",
                    "",
                    unquoted_full,
                    count=1,
                ).strip()

                saved_facts = []
                for m_mem in re.finditer(r"\[MEMORY:\s*([^\]]+)\]", clean_body, re.I):
                    fact = m_mem.group(1).strip()
                    if fact and await self._save_user_memory(fact, __user__):
                        saved_facts.append(fact)
                if re.search(r"\[MEMORY:\s*[^\]]+\]", clean_body, re.I):
                    clean_body = re.sub(
                        r"\s*\[MEMORY:\s*[^\]]+\]\s*", " ", clean_body, flags=re.I
                    ).strip()
                agent_left = False
                if re.search(r"\[LEAVE\]", clean_body, re.I):
                    clean_body = re.sub(
                        r"\s*\[LEAVE\]\s*", " ", clean_body, flags=re.I
                    ).strip()
                    if is_guest and self.valves.ALLOW_GUEST_SELF_LEAVE:
                        agent_left = True

                host_dismissed = []
                if not is_guest and re.search(r"(?:^|\s)[!/]leave\b", clean_body, re.I):
                    if self.valves.ALLOW_HOST_AUTO_LEAVE:
                        if re.search(r"[!/]leave\s+all\b", clean_body, re.I):
                            host_dismissed = [
                                n for n in sorted(in_room) if n != host_agent["name"]
                            ]
                        else:
                            target = self._find_mentioned_agent(
                                clean_body,
                                roster,
                                exclude_id=host_agent["id"],
                                in_room_names=in_room,
                                allow_all_plain_names=True,
                            )
                            if target and target["name"] in in_room:
                                host_dismissed = [target["name"]]
                    clean_body = leave_strip_pat.sub(" ", clean_body).strip()

                photo_prompt = direct_pic_prompt if handoffs == 0 else ""
                m_tag = re.search(r"\[PHOTO:\s*([^\]]+)\]", clean_body, re.I)
                if m_tag:
                    if not photo_prompt:
                        photo_prompt = m_tag.group(1).strip()
                    clean_body = re.sub(
                        r"\s*\[PHOTO:\s*[^\]]+\]\s*", " ", clean_body, flags=re.I
                    ).strip()

                if photo_prompt and self.valves.ENABLE_IMAGE_GENERATION:
                    img_md = await self._generate_image_markdown(
                        photo_prompt, __request__, __user__
                    )
                    if img_md:
                        yield img_md

                for fact in saved_facts:
                    yield f"\n\n*(Memory saved: {fact})*"

                turns.append(
                    {
                        "role": "assistant",
                        "speaker": current_agent["name"],
                        "content": clean_body,
                    }
                )

                if agent_left:
                    self._mark_left(
                        room_state, current_agent["name"], host_agent["name"]
                    )
                    turns.append(
                        {
                            "role": "event",
                            "speaker": current_agent["name"],
                            "content": "LEFT",
                        }
                    )
                    yield f"\n\n*({current_agent['name']} has left the room)*"

                for d_name in host_dismissed:
                    self._mark_left(room_state, d_name, host_agent["name"])
                    turns.append(
                        {"role": "event", "speaker": d_name, "content": "LEFT"}
                    )
                    yield f"\n\n*({d_name} has left the room)*"
                next_agent = None
                if handoffs < max_handoffs:
                    next_agent = self._find_mentioned_agent(
                        clean_body,
                        roster,
                        exclude_id=current_agent["id"],
                        in_room_names=in_room,
                        allow_all_plain_names=False,
                        require_direct_address=False,
                    )

                self._debug_log(
                    "DEBUG_PIPE_OUT",
                    f"chat={chat_key[:12]} handoff={handoffs} active={current_agent['name']} "
                    f"next={next_agent['name'] if next_agent else None} "
                    f"self_left={agent_left} dismissed={host_dismissed} "
                    f"saved_mems={len(saved_facts)} photo={bool(photo_prompt)} "
                    f"out_head={re.sub(r'\s+', ' ', clean_body)[:180]!r}",
                )

                if not next_agent:
                    break

                just_entered = next_agent["name"] not in in_room
                self._mark_joined(room_state, next_agent["name"])
                if just_entered:
                    turns.append(
                        {
                            "role": "event",
                            "speaker": next_agent["name"],
                            "content": "ENTERED",
                        }
                    )
                handoffs += 1
                is_multi_turn = True
                current_agent = next_agent
                yield "\n\n---\n\n"
        except Exception as e:
            print(f"[AutoMentionPipe] Error in pipe: {e}", flush=True)
            yield f"\n\n*(Pipe error: {e})*"

