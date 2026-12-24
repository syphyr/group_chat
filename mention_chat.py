"""
title: Regular Chat @Mention Speaker Tracker
author: Custom
version: 3.25.0
description: End-to-end multi-agent room tracker for Open WebUI regular chats. Leaves 1-on-1 chats 100% untouched when allow_host_summon is off until @mention, /who, or !leave is used; skips background helper tasks, handles multimodal list content blocks (MiniCPM-V), enforces strict user/assistant alternation, stabilizes system prompt length across turns to protect KV cache, and enforces a 1.16 repeat_penalty floor.
"""

import re
import time
import inspect
from typing import Optional, Any
from pydantic import BaseModel, Field
from open_webui.models.models import Models
from open_webui.models.chats import Chats


class Filter:
    class Valves(BaseModel):
        priority: int = 0
        user_display_name: str = Field(
            default="",
            description="Optional override for your name in the room (e.g. 'Langston'). Leave blank to use your Open WebUI profile name.",
        )
        debug_logging: bool = Field(
            default=False,
            description="Toggle ON to print [DEBUG_INLET] and [DEBUG_OUTLET] payload diagnostics to Open WebUI server logs.",
        )
        history_window: int = Field(
            default=24,
            description="Number of recent messages to keep verbatim in context (older turns are summarized into a scene recap).",
        )
        guest_timeout_turns: int = Field(
            default=6,
            description="Number of recent messages without guest activity before returning to private 1-on-1 mode.",
        )
        allow_host_auto_leave: bool = Field(
            default=True,
            description="Allow the host agent to dismiss guests via @Name !leave or !leave all.",
        )
        allow_host_summon: bool = Field(
            default=True,
            description="Allow the host agent to summon other agents into the room via @Name. When OFF, pure 1-on-1 chats pass through 100% untouched until @mention, /who, or !leave is used.",
        )

    _MAX_TRACKED_CHATS = 200

    def __init__(self):
        self.valves = self.Valves()
        self._model_cache: dict[str, dict] = {}
        self._all_models_cache: list = []
        self._all_models_ts: float = 0.0
        self._pending_mismatch: dict[str, str] = {}
        self._stream_prefixed: set[str] = set()
        self._standalone_notice_sent: set[str] = set()
        self._room_guests: dict[str, set[str]] = {}
        self._dismissed_guests: dict[str, set[str]] = {}
        self._staged_speaker_queue: dict[str, list[str]] = {}
        self._processed_summons: dict[str, set[str]] = {}
        self._room_notice: dict[str, str] = {}
        self._ever_entered: dict[str, set[str]] = {}
        self._announced_exits: dict[str, set[str]] = {}
        self._active_host: dict[str, str] = {}
        self._active_speaker: dict[str, str] = {}
        self._speaker_by_text: dict[str, dict[str, str]] = {}
        self._last_turn_speaker: dict[str, str] = {}
        self._user_active_chat: dict[str, str] = {}
        self._other_speakers_map: dict[str, list[str]] = {}
        self._stream_buffers: dict[str, str] = {}
        self._stream_halted: set[str] = set()
        self._stream_footer_sent: dict[str, set[str]] = {}
        self._sys_cache: dict[tuple[str, str], str] = {}
        self._passthrough_chats: set[str] = set()

    def _prune_chat_caches(self) -> None:
        if not (len(self._active_host) > self._MAX_TRACKED_CHATS):
            return
        oldest_key = next(iter(self._active_host))
        for store in (
            self._active_host,
            self._room_guests,
            self._dismissed_guests,
            self._staged_speaker_queue,
            self._processed_summons,
            self._ever_entered,
            self._announced_exits,
            self._speaker_by_text,
            self._last_turn_speaker,
            self._pending_mismatch,
            self._room_notice,
            self._other_speakers_map,
            self._stream_buffers,
            self._stream_footer_sent,
            self._active_speaker,
        ):
            store.pop(oldest_key, None)
        for s in (
            self._stream_prefixed,
            self._standalone_notice_sent,
            self._stream_halted,
            self._passthrough_chats,
        ):
            s.discard(oldest_key)
        for k in [k for k in self._sys_cache if k[0] == oldest_key]:
            self._sys_cache.pop(k, None)

    def _strip_speaker_chrome(self, text: str, extra_speaker: str = "") -> str:
        if not text:
            return ""
        sp_alt = rf"|{re.escape(extra_speaker)}" if extra_speaker else ""
        cleaned = re.sub(
            r"^(?:\s*\*\([^)]+(?:entered|left) the room[^)]*\)\*\s*)+",
            "",
            text,
            count=1,
        ).strip()
        cleaned = re.sub(
            rf"^\s*(?:\*\*[^*]+\*\*|\[[^\]]+\]|\([^)]+\s+said\){sp_alt})\s*:\s*",
            "",
            cleaned,
            count=1,
            flags=re.IGNORECASE,
        ).strip()
        cleaned = re.sub(
            r"^(?:\s*\*\([^)]+(?:entered|left) the room[^)]*\)\*\s*)+",
            "",
            cleaned,
            count=1,
        ).strip()
        return cleaned

    def _is_background_task(
        self, body: Optional[dict] = None, metadata: Optional[dict] = None
    ) -> bool:
        meta = metadata if isinstance(metadata, dict) else {}
        b = body if isinstance(body, dict) else {}
        b_meta = b.get("metadata") if isinstance(b.get("metadata"), dict) else {}
        task = (
            str(meta.get("task") or b.get("task") or b_meta.get("task") or "")
            .strip()
            .lower()
        )
        return bool(task)

    def _extract_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    t = item.get("text")
                    if isinstance(t, str):
                        parts.append(t)
            return "\n".join(parts)
        return str(content or "")

    def _set_text(self, msg: dict, new_text: str) -> None:
        if not isinstance(msg, dict):
            return
        orig = msg.get("content")
        if isinstance(orig, list):
            non_text = [
                item
                for item in orig
                if not (isinstance(item, dict) and item.get("type") == "text")
                and not isinstance(item, str)
            ]
            msg["content"] = [{"type": "text", "text": new_text}] + non_text
        else:
            msg["content"] = new_text

    def _get_chat_key(
        self,
        body: Optional[dict] = None,
        user: Optional[dict] = None,
        metadata: Optional[dict] = None,
    ) -> str:
        meta = metadata if isinstance(metadata, dict) else {}
        b = body if isinstance(body, dict) else {}
        b_meta = b.get("metadata") if isinstance(b.get("metadata"), dict) else {}
        u = user if isinstance(user, dict) else {}
        cid = (
            meta.get("chat_id")
            or b.get("chat_id")
            or b_meta.get("chat_id")
            or b.get("id")
            or ""
        )
        uid = str(u.get("id") or "")
        if cid:
            key = str(cid)
            if uid:
                self._user_active_chat[uid] = key
            return key
        if uid and uid in self._user_active_chat:
            return self._user_active_chat[uid]
        if len(self._active_host) == 1:
            return next(iter(self._active_host))
        return str(uid or "default")

    async def _get_all_models(self) -> list:
        now = time.monotonic()
        if self._all_models_cache and 30.0 > (now - self._all_models_ts):
            return self._all_models_cache
        found = []
        seen_ids = set()
        for fn_name in ("get_models", "get_all_models"):
            fn = getattr(Models, fn_name, None)
            if callable(fn):
                try:
                    res = fn()
                    items = await res if inspect.isawaitable(res) else (res or [])
                    for item in items or []:
                        mid = getattr(item, "id", None)
                        if mid and mid not in seen_ids:
                            seen_ids.add(mid)
                            found.append(item)
                except Exception as e:
                    if getattr(self.valves, "debug_logging", False):
                        print(f"[MentionFilter] {fn_name} error: {e}")
        if found:
            self._all_models_cache = found
            self._all_models_ts = now
            self._model_cache.clear()
        return found

    def _extract_model_params_and_system(self, m) -> tuple[dict, str]:
        raw_p = getattr(m, "params", None)
        if isinstance(raw_p, dict):
            params = dict(raw_p)
        elif hasattr(raw_p, "model_dump"):
            params = raw_p.model_dump()
        elif hasattr(raw_p, "dict"):
            params = raw_p.dict()
        else:
            params = {}
        sys_txt = params.get("system") or getattr(raw_p, "system", None) or ""
        if not sys_txt:
            meta = getattr(m, "meta", None)
            if isinstance(meta, dict):
                sys_txt = meta.get("system") or ""
            elif hasattr(meta, "model_dump"):
                sys_txt = meta.model_dump().get("system") or ""
        return params, str(sys_txt or "").strip()

    def _is_raw_base_model(self, name_or_id: str, info: Optional[dict] = None) -> bool:
        val = (name_or_id or "").strip()
        if not val:
            return True
        if "gguf" in val.lower():
            return True
        if isinstance(info, dict):
            mid = (info.get("id") or "").strip()
            base_id = (info.get("base_model_id") or "").strip()
            sys_txt = (info.get("system") or "").strip()
            if not base_id and not sys_txt and (":" in mid or "/" in mid):
                return True
            if mid and base_id and mid == base_id and not sys_txt:
                return True
            return False
        if ":" in val or "/" in val:
            return True
        return False

    async def _get_persona_models(self) -> list:
        all_m = await self._get_all_models()
        base_ids_in_use = {
            (getattr(m, "base_model_id", None) or "").strip()
            for m in all_m
            if getattr(m, "base_model_id", None)
        }
        personas = []
        for m in all_m:
            if not getattr(m, "is_active", True):
                continue
            mid = (getattr(m, "id", None) or "").strip()
            mname = (getattr(m, "name", None) or "").strip()
            base_id = (getattr(m, "base_model_id", None) or "").strip()
            _, sys_txt = self._extract_model_params_and_system(m)
            has_sys = bool(sys_txt)
            if (
                not base_id
                and not has_sys
                and (
                    mid in base_ids_in_use
                    or ":" in mid
                    or "/" in mid
                    or "gguf" in mname.lower()
                )
            ):
                continue
            if not mname or "gguf" in mname.lower():
                continue
            personas.append(m)
        return personas

    async def _resolve_model_info(self, model_id: str) -> dict:
        if not model_id:
            return {
                "id": "",
                "base_model_id": "",
                "name": "",
                "system": "",
                "params": {},
                "is_persona": False,
            }
        await self._get_all_models()
        if model_id in self._model_cache:
            return self._model_cache[model_id]
        try:
            res = Models.get_model_by_id(model_id)
            m = await res if inspect.isawaitable(res) else res
            if not m:
                all_m = await self._get_all_models()
                m = next(
                    (
                        x
                        for x in all_m
                        if (x.name or "").strip().lower() == model_id.strip().lower()
                        or (x.id or "").strip().lower() == model_id.strip().lower()
                    ),
                    None,
                )
            if m:
                params, sys_txt = self._extract_model_params_and_system(m)
                base_id = getattr(m, "base_model_id", None) or ""
                name_clean = (m.name or m.id).strip()
                raw_check = {
                    "id": m.id,
                    "base_model_id": base_id,
                    "system": sys_txt,
                }
                is_p = bool(base_id or sys_txt) and not self._is_raw_base_model(
                    name_clean, raw_check
                )
                info = {
                    "id": m.id,
                    "base_model_id": base_id or m.id,
                    "name": name_clean,
                    "system": sys_txt,
                    "params": params,
                    "is_persona": is_p,
                }
                self._model_cache[model_id] = info
                self._model_cache[m.id] = info
                self._model_cache[name_clean.lower()] = info
                return info
        except Exception as e:
            if getattr(self.valves, "debug_logging", False):
                print(f"[MentionFilter] _resolve_model_info error: {e}")
        fallback = {
            "id": model_id,
            "base_model_id": model_id,
            "name": model_id.strip(),
            "system": "",
            "params": {},
            "is_persona": False,
        }
        self._model_cache[model_id] = fallback
        return fallback

    def _build_model_aliases(
        self, m, unique_first_words: Optional[set[str]] = None
    ) -> list[str]:
        m_id = (getattr(m, "id", None) or "").strip()
        m_name = (getattr(m, "name", None) or "").strip()
        aliases = []
        if m_name:
            aliases.append(m_name)
            aliases.append(re.sub(r"\s+", "_", m_name))
            aliases.append(re.sub(r"\s+", "-", m_name))
        if m_id and not self._is_raw_base_model(m_id):
            aliases.append(m_id)
        if m_name and " " in m_name:
            first_word = m_name.split()[0]
            if unique_first_words is None or first_word.lower() in unique_first_words:
                aliases.append(first_word)
        seen = set()
        out = []
        for a in aliases:
            low = a.lower()
            if low and low not in seen:
                seen.add(low)
                out.append(a)
        return out

    def _get_unique_first_words(self, personas: list) -> set[str]:
        counts: dict[str, int] = {}
        for m in personas:
            m_name = (getattr(m, "name", None) or "").strip()
            if m_name and " " in m_name:
                fw = m_name.split()[0].lower()
                counts[fw] = counts.get(fw, 0) + 1
        return {fw for fw, cnt in counts.items() if cnt == 1}

    async def _find_all_mentioned_models(
        self, text: str, exclude_name: str = ""
    ) -> list[dict]:
        if not text or "@" not in text:
            return []
        personas = await self._get_persona_models()
        unique_fw = self._get_unique_first_words(personas)
        candidates: list[tuple[str, str]] = []
        excl_low = (exclude_name or "").strip().lower()
        for m in personas:
            m_name_low = (getattr(m, "name", None) or "").strip().lower()
            if excl_low and m_name_low == excl_low:
                continue
            for alias in self._build_model_aliases(m, unique_fw):
                candidates.append((alias, m.id))
        candidates.sort(key=lambda x: len(x[0]), reverse=True)
        matches: list[tuple[int, dict]] = []
        seen_ids: set[str] = set()
        for alias, mid in candidates:
            if mid in seen_ids:
                continue
            esc = re.escape(alias)
            pattern = rf'(?:^|(?<=\s)|(?<=[(\[*_]))@(?:["\']{esc}["\']|{esc})(?=$|[\s.,!?;:\)\]*_])'
            m_obj = re.search(pattern, text, flags=re.IGNORECASE)
            if m_obj:
                seen_ids.add(mid)
                info = await self._resolve_model_info(mid)
                matches.append((m_obj.start(), info))
        matches.sort(key=lambda x: x[0])
        return [info for _, info in matches]

    async def _find_mentioned_model(
        self, text: str, exclude_name: str = ""
    ) -> Optional[dict]:
        all_found = await self._find_all_mentioned_models(text, exclude_name)
        return all_found[0] if all_found else None

    async def _strip_all_mentions(self, text: str) -> str:
        if not text or "@" not in text:
            return text or ""
        personas = await self._get_persona_models()
        unique_fw = self._get_unique_first_words(personas)
        aliases: list[str] = []
        for m in personas:
            aliases.extend(self._build_model_aliases(m, unique_fw))
        aliases.sort(key=len, reverse=True)
        cleaned = text
        for alias in aliases:
            esc = re.escape(alias)
            pattern = rf'(?:^|(?<=\s)|(?<=[(\[*_]))@(?:["\']{esc}["\']|{esc})(?=$|[\s.,!?;:\)\]*_])'
            cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\s*@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+)\s*', " ", cleaned)
        return re.sub(r" {2,}", " ", cleaned).strip()

    async def _load_db_thread(
        self, body: dict, metadata: Optional[dict]
    ) -> tuple[list[dict], dict[str, dict], str, Optional[dict]]:
        meta = metadata if isinstance(metadata, dict) else {}
        body_meta = (
            body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
        )
        chat_id = str(
            meta.get("chat_id") or body.get("chat_id") or body_meta.get("chat_id") or ""
        )
        if not chat_id:
            return [], {}, "", None
        try:
            c_res = Chats.get_chat_by_id(chat_id)
            chat_obj = await c_res if inspect.isawaitable(c_res) else c_res
            chat_data = (
                getattr(chat_obj, "chat", None)
                if not isinstance(chat_obj, dict)
                else chat_obj.get("chat")
            )
            if isinstance(chat_data, dict):
                history = (
                    chat_data.get("history")
                    if isinstance(chat_data.get("history"), dict)
                    else {}
                )
                hist_map = (
                    history.get("messages")
                    if isinstance(history.get("messages"), dict)
                    else {}
                )
                cur_id = history.get("currentId")
                ordered_nodes = []
                visited = set()
                while cur_id and cur_id in hist_map and cur_id not in visited:
                    visited.add(cur_id)
                    node = hist_map.get(cur_id) or {}
                    ordered_nodes.append(node)
                    cur_id = node.get("parentId")
                ordered_nodes.reverse()
                return ordered_nodes, hist_map, chat_id, chat_data
        except Exception as e:
            print(f"[MentionFilter] DB lookup error: {e}")
        return [], {}, chat_id, None

    def _record_speaker_text(
        self, smap: dict[str, str], raw_text: str, speaker_name: str
    ) -> None:
        if not raw_text or not speaker_name or self._is_raw_base_model(speaker_name):
            return
        k_full = self._norm_text(raw_text)
        if k_full:
            smap[k_full] = speaker_name

    async def _persist_guest_speakers(
        self,
        chat_id: str,
        chat_data: Optional[dict],
        db_nodes: list[dict],
        speakers_list: list[str],
        host_name: str,
    ) -> None:
        if (
            not chat_id
            or not isinstance(chat_data, dict)
            or not db_nodes
            or not speakers_list
        ):
            return
        try:
            db_assts = [
                n
                for n in db_nodes
                if isinstance(n, dict) and n.get("role") == "assistant"
            ]
            if not db_assts:
                return
            host_low = (host_name or "").strip().lower()
            upsert_fn = getattr(Chats, "upsert_message_to_chat_by_id", None)
            any_changed = False
            offset = len(db_assts) - len(speakers_list)
            for idx, sp in enumerate(speakers_list):
                db_idx = idx + offset
                if 0 > db_idx or db_idx >= len(db_assts):
                    continue
                if not sp or self._is_raw_base_model(sp):
                    continue
                node = db_assts[db_idx]
                raw_c = self._extract_text(node.get("content"))
                if not raw_c.strip():
                    continue
                if sp.strip().lower() == host_low:
                    m_bad = re.match(r"^\s*\*\*([^*]+)\*\*:\s*([\s\S]*)$", raw_c)
                    if m_bad and m_bad.group(1).strip().lower() != host_low:
                        new_c = m_bad.group(2).lstrip()
                        node["content"] = new_c
                        any_changed = True
                        msg_id = str(node.get("id") or "")
                        if msg_id and callable(upsert_fn):
                            res = upsert_fn(chat_id, msg_id, {"content": new_c})
                            if inspect.isawaitable(res):
                                await res
                    continue
                if re.search(r"(?:^|\n)\s*\*\*[^*]+\*\*:\s*", raw_c):
                    continue
                new_c = f"**{sp}**: {raw_c.lstrip()}"
                node["content"] = new_c
                any_changed = True
                msg_id = str(node.get("id") or "")
                if msg_id and callable(upsert_fn):
                    res = upsert_fn(chat_id, msg_id, {"content": new_c})
                    if inspect.isawaitable(res):
                        await res
            if any_changed and not callable(upsert_fn):
                upd_fn = getattr(Chats, "update_chat_by_id", None)
                if callable(upd_fn):
                    res = upd_fn(chat_id, chat_data)
                    if inspect.isawaitable(res):
                        await res
        except Exception as e:
            if getattr(self.valves, "debug_logging", False):
                print(f"[MentionFilter] _persist_guest_speakers error: {e}")

    def _norm_text(self, text: str) -> str:
        cleaned = re.sub(
            r"\x3cthink\x3e[\s\S]*?\x3c/think\x3e",
            "",
            str(text or ""),
            flags=re.IGNORECASE,
        )
        cleaned = self._strip_speaker_chrome(cleaned)
        cleaned = re.sub(
            r"^\s*[A-Za-z0-9_.-]+\s*:\s*",
            "",
            cleaned,
            count=1,
        )
        return re.sub(r"\s+", " ", cleaned).strip()[:160]

    def _puppet_regex(self, other_names: list[str]) -> Optional[re.Pattern]:
        valid = [re.escape(n) for n in (other_names or []) if n]
        if not valid:
            return None
        names_pat = "|".join(valid)
        return re.compile(
            rf"(?:"
            rf"(?:(?:\r?\n)+\s*|(?<=[.!?\"'”*])\s+)(?:"
            rf"(?:\*\*|\*)(?:{names_pat})(?::\s*(?:\*\*|\*)|(?:\*\*|\*)\s*:)"
            rf"|\[(?:{names_pat})\]\s*:"
            rf"|\((?:{names_pat})(?:\s+said)?\)\s*:"
            rf"|\*(?:{names_pat})\s+(?:walks in|enters|steps in|opens the door|smiles|laughs|nods|speaks|says|leans|grins|chuckles)[^*]*\*"
            rf"|\*\((?:{names_pat})\s+entered the room\)\*"
            rf")"
            rf"|(?:\r?\n)+\s*(?:{names_pat})\s+(?:says|replies|asks|answers|chimes in|speaks|laughs|chuckles|grins|smiles|sighs|nods|leans|steps|walks|enters)\b[^.?!\n]{{0,60}}(?::|[,.\s]+[\"“'])"
            rf")",
            flags=re.IGNORECASE,
        )

    def _strip_puppet_lines(self, text: str, other_names: list[str]) -> str:
        if not text or not other_names:
            return text
        pat = self._puppet_regex(other_names)
        if not pat:
            return text
        m = pat.search(text)
        if m and m.start() >= 10:
            return text[: m.start()].rstrip()
        return text

    async def _get_assistant_speakers(
        self,
        messages: list,
        db_nodes: list[dict],
        hist_map: dict[str, dict],
        speaker_map: Optional[dict[str, str]] = None,
        fallback_host: str = "",
    ) -> list[str]:
        asst_msgs = [
            m
            for m in (messages or [])
            if isinstance(m, dict) and m.get("role") == "assistant"
        ]
        if not asst_msgs:
            return []

        smap = speaker_map or {}
        content_to_speaker: dict[str, str] = {
            k: v for k, v in smap.items() if v and not self._is_raw_base_model(v)
        }
        all_db_asst = [
            n
            for n in (list(hist_map.values()) if hist_map else db_nodes)
            if isinstance(n, dict) and n.get("role") == "assistant"
        ]
        for n in all_db_asst:
            raw_c = self._extract_text(n.get("content"))
            key = self._norm_text(raw_c)
            m_hdr = re.search(
                r"^(?:\s*\*\([^)]+(?:entered|left) the room[^)]*\)\*\s*)*\*\*([^*]+)\*\*:\s*",
                raw_c,
            )
            if m_hdr and not self._is_raw_base_model(m_hdr.group(1)):
                sp = m_hdr.group(1).strip()
            elif key and key in content_to_speaker:
                sp = content_to_speaker[key]
            else:
                sp = fallback_host
            if key and sp and not self._is_raw_base_model(sp):
                content_to_speaker[key] = sp

        out = []
        for m in asst_msgs:
            raw_msg_content = self._extract_text(m.get("content"))
            m_hdr = re.search(
                r"^(?:\s*\*\([^)]+(?:entered|left) the room[^)]*\)\*\s*)*\*\*([^*]+)\*\*:\s*",
                raw_msg_content,
            )
            if m_hdr and not self._is_raw_base_model(m_hdr.group(1)):
                out.append(m_hdr.group(1).strip())
                continue
            key = self._norm_text(raw_msg_content)
            if key and key in content_to_speaker:
                out.append(content_to_speaker[key])
                continue
            out.append(fallback_host)
        return out

    def _merge_adjacent_roles(self, msg_list: list[dict]) -> list[dict]:
        merged = []
        for m in msg_list:
            if not isinstance(m, dict):
                continue
            r = m.get("role")
            c_txt = self._extract_text(m.get("content"))
            if merged and r in ("user", "assistant") and merged[-1].get("role") == r:
                prev_txt = self._extract_text(merged[-1].get("content"))
                sep = "\n---\n" if r == "user" else "\n\n"
                self._set_text(merged[-1], prev_txt.rstrip() + sep + c_txt.lstrip())
            else:
                copied = dict(m)
                if r in ("user", "assistant", "system"):
                    self._set_text(copied, c_txt)
                merged.append(copied)
        return merged

    async def inlet(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
    ) -> dict:
        if not isinstance(body, dict):
            return body
        if self._is_background_task(body, __metadata__):
            return body
        try:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                return body

            self._prune_chat_caches()

            u_dict = __user__ if isinstance(__user__, dict) else {}
            raw_uname = (
                str(getattr(self.valves, "user_display_name", "") or "").strip()
                or str(u_dict.get("name") or "").strip()
            )
            if "@" in raw_uname:
                raw_uname = raw_uname.split("@")[0].strip()
            user_label = (
                raw_uname
                if raw_uname and raw_uname.lower() not in ("user", "admin", "default")
                else "User"
            )
            chat_key = self._get_chat_key(body, __user__, __metadata__)
            self._pending_mismatch.pop(chat_key, None)
            self._stream_prefixed.discard(chat_key)
            self._standalone_notice_sent.discard(chat_key)
            self._room_notice.pop(chat_key, None)
            self._stream_buffers.pop(chat_key, None)
            self._stream_halted.discard(chat_key)
            self._stream_footer_sent.pop(chat_key, None)
            self._passthrough_chats.discard(chat_key)

            last_user = next(
                (
                    m
                    for m in reversed(messages)
                    if isinstance(m, dict) and m.get("role") == "user"
                ),
                None,
            )
            last_text = (
                self._extract_text(last_user.get("content")) if last_user else ""
            )

            is_who_cmd = bool(
                re.search(r"(?:^|\s)[!/]who(?=$|\s|[?!.])", last_text, re.IGNORECASE)
            )
            is_leave_cmd = bool(
                re.search(r"(?:^|\s)[!/]leave(?=$|\s|[?!.])", last_text, re.IGNORECASE)
            )
            is_leave_all = bool(
                re.search(
                    r"(?:^|\s)[!/]leave\s+all(?=$|\s|[?!.])", last_text, re.IGNORECASE
                )
            )

            db_nodes, hist_map, raw_chat_id, chat_data = await self._load_db_thread(
                body, __metadata__
            )

            locked_host_id = self._active_host.get(chat_key, "")
            if not locked_host_id and db_nodes:
                for n in db_nodes:
                    if isinstance(n, dict) and n.get("role") == "assistant":
                        cand = str(n.get("model") or n.get("modelName") or "")
                        if cand:
                            cinfo = await self._resolve_model_info(cand)
                            if cinfo.get("is_persona"):
                                locked_host_id = cand
                                break
            if not locked_host_id:
                locked_host_id = str(body.get("model") or "")
            if locked_host_id:
                self._active_host[chat_key] = locked_host_id

            host_info = await self._resolve_model_info(locked_host_id)
            host_name = host_info["name"]
            host_low = host_name.strip().lower()
            current_info = host_info

            meta_model_id = ""
            if isinstance(__metadata__, dict) and isinstance(
                __metadata__.get("model"), dict
            ):
                meta_model_id = str(__metadata__["model"].get("id") or "")
            body_model_id = str(body.get("model") or "")
            incoming_model_id = meta_model_id or body_model_id
            incoming_info = (
                await self._resolve_model_info(incoming_model_id)
                if incoming_model_id
                else host_info
            )
            if (
                (
                    not incoming_info.get("is_persona")
                    or incoming_info.get("name", "").strip().lower() == host_low
                )
                and body_model_id
                and body_model_id != meta_model_id
            ):
                body_info = await self._resolve_model_info(body_model_id)
                if (
                    body_info.get("is_persona")
                    and body_info.get("name")
                    and body_info["name"].strip().lower() != host_low
                ):
                    incoming_info = body_info

            if not incoming_info.get("is_persona"):
                incoming_info = host_info

            user_mentions = await self._find_all_mentioned_models(last_text)
            mentioned = user_mentions[0] if user_mentions else None

            staged_queue = self._staged_speaker_queue.setdefault(chat_key, [])
            active_guests = self._room_guests.setdefault(chat_key, set())
            dismissed = self._dismissed_guests.setdefault(chat_key, set())
            ever_entered = self._ever_entered.setdefault(chat_key, set())
            announced_exits = self._announced_exits.setdefault(chat_key, set())

            for g in list(active_guests):
                if not g or g.strip().lower() == host_low or self._is_raw_base_model(g):
                    active_guests.discard(g)
                    ever_entered.discard(g)

            if (
                not getattr(self.valves, "allow_host_summon", True)
                and not active_guests
                and not staged_queue
                and not user_mentions
                and not is_who_cmd
                and not is_leave_cmd
                and incoming_info.get("name", "").strip().lower() == host_low
            ):
                smap_check = self._speaker_by_text.get(chat_key, {})
                prior_speakers = await self._get_assistant_speakers(
                    messages, db_nodes, hist_map, smap_check, host_name
                )
                has_prior_guest = any(
                    sp
                    and sp.strip().lower() != host_low
                    and not self._is_raw_base_model(sp)
                    for sp in prior_speakers
                )
                if not has_prior_guest:
                    self._passthrough_chats.add(chat_key)
                    if getattr(self.valves, "debug_logging", False):
                        print(
                            f"[DEBUG_INLET] mode=1on1_passthrough chat={chat_key[:12]} host={host_name}"
                        )
                    return body

            body.pop("max_tokens", None)
            body.pop("stop", None)
            if isinstance(body.get("options"), dict):
                body["options"].pop("num_predict", None)
                body["options"].pop("stop", None)
                body["options"].pop("system", None)

            room_banners: list[str] = []
            leave_notice = ""
            if is_leave_cmd:
                if is_leave_all or not mentioned:
                    removed = sorted(active_guests)
                    dismissed.update(active_guests)
                    ever_entered.difference_update(active_guests)
                    announced_exits.update(active_guests)
                    active_guests.clear()
                    staged_queue.clear()
                    if removed:
                        leave_notice = f"{', '.join(removed)} left the room."
                        room_banners.append(f"*({leave_notice})*")
                    else:
                        leave_notice = "No guests were in the room."
                        room_banners.append(f"*({leave_notice})*")
                elif mentioned["name"].strip().lower() == host_low:
                    leave_notice = f"{host_name} is the room host and cannot leave."
                    room_banners.append(f"*({leave_notice})*")
                else:
                    target_name = mentioned["name"]
                    active_guests.discard(target_name)
                    dismissed.add(target_name)
                    ever_entered.discard(target_name)
                    announced_exits.add(target_name)
                    staged_queue[:] = [
                        x for x in staged_queue if x != mentioned.get("id")
                    ]
                    leave_notice = f"{target_name} left the room."
                    room_banners.append(f"*({leave_notice})*")
            explicit_host_return = bool(
                mentioned and mentioned["name"].strip().lower() == host_low
            )
            route_target = None if explicit_host_return else mentioned

            if not is_leave_cmd and not is_who_cmd and len(user_mentions) > 1:
                extra_ids = []
                for extra_m in user_mentions[1:]:
                    if (
                        extra_m.get("name")
                        and not self._is_raw_base_model(extra_m["name"], extra_m)
                        and extra_m["name"].strip().lower() != host_low
                    ):
                        ename = extra_m["name"]
                        eid = extra_m["id"]
                        dismissed.discard(ename)
                        announced_exits.discard(ename)
                        active_guests.add(ename)
                        if ename not in ever_entered:
                            ever_entered.add(ename)
                            room_banners.append(f"*({ename} entered the room)*")
                        if eid:
                            staged_queue[:] = [x for x in staged_queue if x != eid]
                            extra_ids.append(eid)
                if extra_ids:
                    staged_queue[:0] = extra_ids

            has_dropdown_guest = bool(
                not explicit_host_return
                and not route_target
                and not is_leave_cmd
                and not is_who_cmd
                and incoming_info
                and incoming_info.get("is_persona")
                and incoming_info.get("name")
                and incoming_info["name"].strip().lower() != host_low
            )
            if has_dropdown_guest:
                route_target = incoming_info

            stripped_cue = (await self._strip_all_mentions(last_text)).strip(
                " .?!,-0123456789\u200b\u2800\xa0"
            )
            is_bare_stage_cue = not stripped_cue or stripped_cue.lower() in (
                "go",
                "go ahead",
                "continue",
                "next",
                "yes",
                "yeah",
                "ok",
                "okay",
            )
            if (
                not explicit_host_return
                and not has_dropdown_guest
                and not route_target
                and not is_leave_cmd
                and not is_who_cmd
                and staged_queue
                and getattr(self.valves, "allow_host_summon", True)
            ):
                next_staged_id = staged_queue.pop(0)
                staged_info = await self._resolve_model_info(next_staged_id)
                if (
                    staged_info
                    and staged_info.get("name")
                    and not self._is_raw_base_model(staged_info["name"], staged_info)
                    and staged_info["name"].strip().lower() != host_low
                ):
                    route_target = staged_info

            if (
                not is_leave_cmd
                and not is_who_cmd
                and route_target
                and route_target.get("name")
                and not self._is_raw_base_model(route_target["name"], route_target)
                and route_target["name"].strip().lower() != host_low
            ):
                current_info = route_target
                g_name = route_target["name"]
                if route_target.get("id") in staged_queue:
                    staged_queue.remove(route_target["id"])
                dismissed.discard(g_name)
                announced_exits.discard(g_name)
                active_guests.add(g_name)
                if g_name not in ever_entered:
                    ever_entered.add(g_name)
                    room_banners.append(f"*({g_name} entered the room)*")
                self._pending_mismatch[chat_key] = g_name

            current_name = current_info["name"]
            self._active_speaker[chat_key] = current_name

            sys_prompt = current_info["system"] or f"You are {current_name}."
            id_lock = (
                f"\n\n[ACTIVE SPEAKER IDENTITY — {current_name.upper()}]:\n"
                f"You are {current_name}. You are NOT any other character in the chat.\n"
                f"Respond strictly as {current_name} in first person, using ONLY {current_name}'s personality, tone, and vocabulary.\n"
                f"Lines formatted as '(OtherName said):' were spoken by OTHER people—NEVER imitate their voice, catchphrases, or mannerisms, and NEVER write lines for anyone else."
            )
            full_sys = sys_prompt + id_lock

            target_model = current_info.get("base_model_id") or current_info["id"]
            if target_model:
                body["model"] = target_model
            body.pop("model_item", None)
            for meta_container in (
                __metadata__,
                body.get("metadata")
                if isinstance(body.get("metadata"), dict)
                else None,
            ):
                if isinstance(meta_container, dict):
                    meta_container.pop("model_item", None)
                    if isinstance(meta_container.get("model"), dict):
                        meta_container["model"]["id"] = target_model
                        meta_container["model"]["name"] = current_name
                        if isinstance(meta_container["model"].get("info"), dict):
                            meta_container["model"]["info"]["name"] = current_name
                            meta_container["model"]["info"]["base_model_id"] = (
                                target_model
                            )
                            if isinstance(
                                meta_container["model"]["info"].get("params"), dict
                            ):
                                meta_container["model"]["info"]["params"]["system"] = (
                                    full_sys
                                )
                        if isinstance(meta_container["model"].get("params"), dict):
                            meta_container["model"]["params"]["system"] = full_sys

            c_params = current_info.get("params") or {}
            for k in (
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "repeat_penalty",
                "presence_penalty",
                "frequency_penalty",
                "num_ctx",
                "seed",
            ):
                if c_params.get(k) is not None:
                    body[k] = c_params[k]
            if 1.16 > float(body.get("repeat_penalty") or 1.0):
                body["repeat_penalty"] = 1.16
            if body.get("repeat_last_n") is None:
                body["repeat_last_n"] = 256
            window = max(6, int(getattr(self.valves, "history_window", 24)))
            non_sys = [
                m
                for m in messages
                if isinstance(m, dict) and m.get("role") in ("user", "assistant")
            ]
            older_recap = ""
            if db_nodes:
                prior_nodes = [
                    n
                    for n in db_nodes
                    if n.get("role") in ("user", "assistant")
                    and self._extract_text(n.get("content")).strip()
                ]
                if (
                    prior_nodes
                    and prior_nodes[-1].get("role") == "user"
                    and self._extract_text(prior_nodes[-1].get("content")).strip()
                    == last_text.strip()
                ):
                    prior_nodes = prior_nodes[:-1]

                if not (len(non_sys) > 2) and prior_nodes:
                    hydrated = [
                        {
                            "role": n["role"],
                            "content": self._extract_text(n.get("content")),
                            "model": n.get("model") or n.get("modelName") or "",
                        }
                        for n in prior_nodes[-window:]
                    ]
                    non_sys = hydrated + non_sys

                if len(prior_nodes) > window:
                    older_slice = prior_nodes[:-window][-16:]
                    recap_bits = []
                    for onode in older_slice:
                        orole = onode.get("role")
                        ocont = self._extract_text(onode.get("content")).strip()
                        ocont = re.sub(
                            r"\x3cthink\x3e[\s\S]*?\x3c/think\x3e",
                            "",
                            ocont,
                            flags=re.IGNORECASE,
                        ).strip()
                        if not ocont:
                            continue
                        if orole == "user":
                            who_u = user_label
                            body_u = re.sub(r"\s+", " ", ocont)[:110]
                            recap_bits.append(f"{who_u}: {body_u}")
                        else:
                            m_sp = re.match(
                                r"^(?:\s*\*\([^)]+\)\*\s*)*\*\*([^*]+)\*\*:\s*([\s\S]*)$",
                                ocont,
                            )
                            if m_sp:
                                who_a = m_sp.group(1).strip()
                                body_a = re.sub(r"\s+", " ", m_sp.group(2))[:120]
                            else:
                                who_a = host_name
                                body_a = re.sub(r"\s+", " ", ocont)[:120]
                            recap_bits.append(f"{who_a}: {body_a}")
                    if recap_bits:
                        older_recap = (
                            "[Earlier in this scene — memory recap]:\n- "
                            + "\n- ".join(recap_bits)
                        )

            if len(non_sys) > (window + 1):
                non_sys = non_sys[-(window + 1) :]

            cast_lines = []
            for p_name in sorted(({host_name} | active_guests | {current_name}) - {""}):
                if p_name.strip().lower() == current_name.strip().lower():
                    continue
                p_info = await self._resolve_model_info(p_name)
                p_sys = re.sub(r"\s+", " ", str(p_info.get("system") or "")).strip()
                p_bio = re.sub(
                    r"^AI ROLE:\s*[A-Z0-9 _-]+\s*", "", p_sys, flags=re.IGNORECASE
                )[:140]
                if p_bio:
                    cast_lines.append(f"- {p_name}: {p_bio}")
            cast_block = (
                "[Other people present in this room — keep them strictly distinct]:\n"
                + "\n".join(cast_lines)
                if cast_lines
                else ""
            )

            sys_cache_key = (chat_key, current_name)
            sys_parts = [full_sys]
            if cast_block:
                sys_parts.append(cast_block)
            if older_recap:
                sys_parts.append(older_recap)
            sys_with_recap = "\n\n".join(sys_parts)
            prev_sys = self._sys_cache.get(sys_cache_key)
            if prev_sys and len(sys_with_recap) - len(prev_sys) > 1600 and older_recap:
                sys_with_recap = "\n\n".join(p for p in (full_sys, cast_block) if p)
            self._sys_cache[sys_cache_key] = sys_with_recap

            messages[:] = [{"role": "system", "content": sys_with_recap}] + non_sys
            smap = self._speaker_by_text.setdefault(chat_key, {})
            prev_turn_sp = self._last_turn_speaker.get(chat_key, "")
            asst_in_msgs = [
                m
                for m in messages
                if isinstance(m, dict)
                and m.get("role") == "assistant"
                and self._extract_text(m.get("content")).strip()
            ]
            if (
                asst_in_msgs
                and prev_turn_sp
                and not self._is_raw_base_model(prev_turn_sp)
            ):
                self._record_speaker_text(
                    smap,
                    self._extract_text(asst_in_msgs[-1].get("content")),
                    prev_turn_sp,
                )

            if not is_who_cmd and not (is_leave_cmd and not stripped_cue):
                self._last_turn_speaker[chat_key] = current_name

            asst_speakers = await self._get_assistant_speakers(
                messages, db_nodes, hist_map, smap, host_name
            )
            await self._persist_guest_speakers(
                raw_chat_id, chat_data, db_nodes, asst_speakers, host_name
            )
            timeout_turns = max(1, int(getattr(self.valves, "guest_timeout_turns", 6)))

            all_thread_texts = [
                self._extract_text(n.get("content"))
                for n in (db_nodes if db_nodes else messages)
                if isinstance(n, dict) and self._extract_text(n.get("content")).strip()
            ]
            for t_str in all_thread_texts:
                for m_ex in re.finditer(
                    r"\*\(([^()]+?)\s+left the room(?:\s+—[^()]*)?\)\*",
                    t_str,
                    flags=re.IGNORECASE,
                ):
                    for raw_n in m_ex.group(1).split(","):
                        clean_n = raw_n.strip()
                        if (
                            clean_n
                            and clean_n.strip().lower() != host_low
                            and not self._is_raw_base_model(clean_n)
                        ):
                            if clean_n != current_name:
                                active_guests.discard(clean_n)
                                dismissed.add(clean_n)
                                ever_entered.discard(clean_n)
                                announced_exits.add(clean_n)
                for m_en in re.finditer(
                    r"\*\(([^()]+?)\s+entered the room\)\*",
                    t_str,
                    flags=re.IGNORECASE,
                ):
                    clean_en = m_en.group(1).strip()
                    if (
                        clean_en
                        and clean_en.strip().lower() != host_low
                        and not self._is_raw_base_model(clean_en)
                    ):
                        dismissed.discard(clean_en)
                        announced_exits.discard(clean_en)

            newly_summoned: set[str] = set()
            processed_sum = self._processed_summons.setdefault(chat_key, set())
            asst_texts = [
                self._extract_text(m.get("content"))
                for m in messages
                if isinstance(m, dict)
                and m.get("role") == "assistant"
                and self._extract_text(m.get("content")).strip()
            ]
            if not asst_texts and db_nodes:
                asst_texts = [
                    self._extract_text(n.get("content"))
                    for n in db_nodes
                    if isinstance(n, dict)
                    and n.get("role") == "assistant"
                    and self._extract_text(n.get("content")).strip()
                ]

            if asst_texts:
                last_asst_text = asst_texts[-1]
                last_asst_key = self._norm_text(last_asst_text)
                last_asst_sp = (
                    asst_speakers[-1]
                    if asst_speakers and asst_speakers[-1]
                    else host_name
                )
                if (
                    re.search(
                        r"(?:^|[\s`*_(])[!/]leave\b", last_asst_text, re.IGNORECASE
                    )
                    and last_asst_key
                    and last_asst_key not in processed_sum
                ):
                    processed_sum.add(last_asst_key)
                    if (
                        not host_low or last_asst_sp.strip().lower() == host_low
                    ) and getattr(self.valves, "allow_host_auto_leave", True):
                        if re.search(
                            r"[!/]leave\s+all\b", last_asst_text, re.IGNORECASE
                        ):
                            recent_guests = {
                                sp
                                for sp in asst_speakers[-timeout_turns:]
                                if sp
                                and sp.strip().lower() != host_low
                                and not self._is_raw_base_model(sp)
                            }
                            to_remove = sorted(
                                (active_guests | recent_guests) - announced_exits
                            )
                            dismissed.update(active_guests | recent_guests)
                            ever_entered.difference_update(
                                active_guests | recent_guests
                            )
                            announced_exits.update(active_guests | recent_guests)
                            active_guests.clear()
                            staged_queue.clear()
                            if to_remove:
                                msg_ex = f"{', '.join(to_remove)} left the room."
                                leave_notice = msg_ex
                                room_banners.append(f"*({msg_ex})*")
                        else:
                            m_leaves = await self._find_all_mentioned_models(
                                last_asst_text, exclude_name=last_asst_sp or host_name
                            )
                            removed_host_list = []
                            for m_leave in m_leaves:
                                if (
                                    m_leave.get("name")
                                    and not self._is_raw_base_model(
                                        m_leave["name"], m_leave
                                    )
                                    and m_leave["name"].strip().lower()
                                    != (host_low or last_asst_sp.strip().lower())
                                    and m_leave["name"].strip().lower()
                                    != current_name.strip().lower()
                                ):
                                    lname = m_leave["name"]
                                    was_present = (
                                        lname in active_guests
                                        and lname not in announced_exits
                                    )
                                    active_guests.discard(lname)
                                    dismissed.add(lname)
                                    ever_entered.discard(lname)
                                    announced_exits.add(lname)
                                    staged_queue[:] = [
                                        x
                                        for x in staged_queue
                                        if x != m_leave.get("id")
                                    ]
                                    if was_present:
                                        removed_host_list.append(lname)
                            if removed_host_list:
                                msg_ex = (
                                    f"{', '.join(removed_host_list)} left the room."
                                )
                                leave_notice = msg_ex
                                room_banners.append(f"*({msg_ex})*")
                elif (
                    (not host_low or last_asst_sp.strip().lower() == host_low)
                    and getattr(self.valves, "allow_host_summon", True)
                    and last_asst_key
                    and last_asst_key not in processed_sum
                ):
                    processed_sum.add(last_asst_key)
                    recent_summons = await self._find_all_mentioned_models(
                        last_asst_text, exclude_name=last_asst_sp
                    )
                    for recent_summon in recent_summons:
                        if (
                            recent_summon.get("name")
                            and not self._is_raw_base_model(
                                recent_summon["name"], recent_summon
                            )
                            and recent_summon["name"].strip().lower()
                            != (host_low or last_asst_sp.strip().lower())
                        ):
                            sname = recent_summon["name"]
                            sid = recent_summon["id"]
                            dismissed.discard(sname)
                            announced_exits.discard(sname)
                            active_guests.add(sname)
                            newly_summoned.add(sname)
                            if (
                                sid
                                and sid not in staged_queue
                                and sname != current_name
                            ):
                                staged_queue.append(sid)
                            if sname not in ever_entered:
                                ever_entered.add(sname)
                                room_banners.append(f"*({sname} entered the room)*")
            for sp in asst_speakers[-timeout_turns:]:
                if (
                    sp
                    and sp.strip().lower() != host_low
                    and not self._is_raw_base_model(sp)
                    and sp not in dismissed
                ):
                    active_guests.add(sp)
                    ever_entered.add(sp)

            recent_window_set = set(asst_speakers[-timeout_turns:]) | newly_summoned
            if current_name and current_name.strip().lower() != host_low:
                recent_window_set.add(current_name)
            ever_spoke_set = set(asst_speakers)
            for g in list(active_guests):
                if (
                    not g
                    or g.strip().lower() == host_low
                    or self._is_raw_base_model(g)
                    or (g in ever_spoke_set and g not in recent_window_set)
                ):
                    active_guests.discard(g)
                    ever_entered.discard(g)

            present_speakers = (
                {host_name} | active_guests if host_name else set(active_guests)
            )
            if current_name:
                present_speakers.add(current_name)

            for msg in messages:
                if (
                    isinstance(msg, dict)
                    and msg.get("role") == "user"
                    and msg is not last_user
                ):
                    u_str = self._extract_text(msg.get("content"))
                    if u_str:
                        c = await self._strip_all_mentions(u_str)
                        c = re.sub(
                            r"(?:^|\s)[!/](?:who|leave(?:\s+all)?)(?=$|\s|[?!.])",
                            " ",
                            c,
                            flags=re.IGNORECASE,
                        )
                        self._set_text(msg, re.sub(r" {2,}", " ", c).strip())

            cleaned_user_text = await self._strip_all_mentions(last_text)
            cleaned_user_text = re.sub(
                r"(?:^|\s)[!/](?:who|leave(?:\s+all)?)(?=$|\s|[?!.])",
                " ",
                cleaned_user_text,
                flags=re.IGNORECASE,
            )
            cleaned_user_text = re.sub(r" {2,}", " ", cleaned_user_text).strip(
                " \t\r\n\u200b\u2800\xa0"
            )

            if is_who_cmd:
                ordered_present = [user_label]
                if host_name:
                    ordered_present.append(f"{host_name} (Host)")
                for g in sorted(active_guests):
                    ordered_present.append(f"{g} (Guest)")
                mode_label = (
                    "@MENTION GUEST SCENE"
                    if len(present_speakers) > 1
                    else "Private 1-on-1 Mode"
                )
                who_report = (
                    f"**Currently in room:** {', '.join(ordered_present)}\n"
                    f"**Mode:** {mode_label}"
                )
                self._room_notice[chat_key] = who_report
                body["max_tokens"] = 1
                if last_user:
                    self._set_text(last_user, "Reply with OK.")
                return body

            if is_leave_cmd and not cleaned_user_text.strip(
                " .?!,-0123456789\u200b\u2800\xa0"
            ):
                mode_label = (
                    "@MENTION GUEST SCENE"
                    if len(present_speakers) > 1
                    else "Private 1-on-1 Mode"
                )
                self._room_notice[chat_key] = (
                    f"*(Room update: {leave_notice} Mode: {mode_label})*"
                )
                body["max_tokens"] = 1
                if last_user:
                    self._set_text(last_user, "Reply with OK.")
                return body

            if room_banners:
                self._room_notice[chat_key] = " ".join(room_banners) + "\n\n"

            if last_user:
                if is_bare_stage_cue:
                    self._set_text(
                        last_user,
                        f"*({user_label} signals for {current_name} to continue—advance the scene with a fresh action, reaction, or dialogue instead of repeating your previous response)*",
                    )
                else:
                    self._set_text(last_user, cleaned_user_text)

            def _emit_inlet_debug(mode_tag: str, sp_list: list[str]) -> None:
                if not getattr(self.valves, "debug_logging", False):
                    return
                sys_txt = (
                    self._extract_text(messages[0].get("content"))
                    if (
                        messages
                        and isinstance(messages[0], dict)
                        and messages[0].get("role") == "system"
                    )
                    else ""
                )
                roles_seq = [
                    m.get("role", "?") for m in messages if isinstance(m, dict)
                ]
                meta_m = (
                    (__metadata__.get("model") or {}).get("id")
                    if isinstance(__metadata__, dict)
                    and isinstance(__metadata__.get("model"), dict)
                    else None
                )
                bmeta_m = (
                    ((body.get("metadata") or {}).get("model") or {}).get("id")
                    if isinstance(body.get("metadata"), dict)
                    and isinstance((body.get("metadata") or {}).get("model"), dict)
                    else None
                )
                last_u_preview = (
                    re.sub(
                        r"\s+", " ", self._extract_text(messages[-1].get("content"))
                    )[-240:]
                    if messages and isinstance(messages[-1], dict)
                    else ""
                )
                print(
                    f"[DEBUG_INLET] mode={mode_tag} chat={chat_key[:12]} "
                    f"user={user_label} host={host_name} active={current_name} body_model={body.get('model')} "
                    f"meta_model={meta_m} bmeta_model={bmeta_m} "
                    f"guests={sorted(active_guests)} queue={staged_queue} "
                    f"asst_speakers={sp_list} roles={roles_seq} "
                    f"sys_len={len(sys_txt)} sys_head={re.sub(r'\s+', ' ', sys_txt)[:160]!r} "
                    f"last_u_tail={last_u_preview!r}"
                )

            async def _append_1on1_user_note():
                if (
                    last_user
                    and current_name.strip().lower() == host_low
                    and getattr(self.valves, "allow_host_summon", True)
                ):
                    personas = await self._get_persona_models()
                    avail = sorted(
                        {
                            (getattr(m, "name", None) or "").strip()
                            for m in personas
                            if (getattr(m, "name", None) or "").strip()
                            and (getattr(m, "name", None) or "").strip().lower()
                            != host_low
                        }
                    )
                    avail_str = ", ".join(avail) if avail else "other agents"
                    sample_avail = avail[0] if avail else "AgentName"
                    leave_1on1 = (
                        f"Room update: {leave_notice} You are now back in private 1-on-1 mode with {user_label} alone. "
                        if leave_notice
                        else ""
                    )
                    cur_u = self._extract_text(last_user.get("content"))
                    self._set_text(
                        last_user,
                        cur_u
                        + f"\n\n[ROOM AWARENESS — Private 1-on-1 Mode: {user_label}, {host_name} (alone). {leave_1on1}"
                        + f"If you genuinely want to invite someone absent ({avail_str}) into the room, "
                        + f"tag them with @Name (e.g. @{sample_avail}) and STOP your message right after inviting them—do NOT write their entrance, actions, or dialogue; they will speak on their own turn. "
                        + f"Do NOT tag anyone unless you actually want them to enter.]",
                    )

            all_known_speakers = {
                s for s in asst_speakers if s and not self._is_raw_base_model(s)
            } | present_speakers
            if not (len(present_speakers) > 1) and not (len(all_known_speakers) > 1):
                self._other_speakers_map.pop(chat_key, None)
                messages[:] = self._merge_adjacent_roles(messages)
                await _append_1on1_user_note()
                _emit_inlet_debug("1on1_early", asst_speakers)
                return body
            rebuilt_messages = (
                [dict(messages[0])]
                if (
                    isinstance(messages[0], dict)
                    and messages[0].get("role") == "system"
                )
                else []
            )
            start_idx = len(rebuilt_messages)
            asst_idx = 0

            for msg in messages[start_idx:]:
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                raw_content = msg.get("content")
                content_str = self._extract_text(raw_content)
                if role == "tool":
                    continue
                if role != "assistant":
                    copied = dict(msg)
                    if role == "user" and msg is not last_user:
                        clean_u = content_str.strip() or "(nods)"
                        self._set_text(copied, f"[{user_label}]: {clean_u}")
                    else:
                        self._set_text(copied, content_str)
                    rebuilt_messages.append(copied)
                    continue

                has_valid_sp = asst_idx in range(len(asst_speakers)) and bool(
                    asst_speakers[asst_idx]
                )
                speaker = (
                    asst_speakers[asst_idx]
                    if has_valid_sp
                    else current_name or "Assistant"
                )
                asst_idx += 1
                cleaned = self._strip_speaker_chrome(content_str)

                if speaker.strip().lower() == current_name.strip().lower():
                    if (
                        rebuilt_messages
                        and rebuilt_messages[-1].get("role") == "assistant"
                    ):
                        rebuilt_messages.append(
                            {
                                "role": "user",
                                "content": f"[{user_label}]: (continues watching)",
                            }
                        )
                    rebuilt_messages.append({"role": "assistant", "content": cleaned})
                else:
                    rebuilt_messages.append(
                        {"role": "user", "content": f"[{speaker}]: {cleaned}"}
                    )

            if not (len(present_speakers) > 1):
                self._other_speakers_map.pop(chat_key, None)
                messages[:] = self._merge_adjacent_roles(rebuilt_messages)
                await _append_1on1_user_note()
                _emit_inlet_debug("1on1_post_guest", asst_speakers)
                return body

            others = sorted(
                s
                for s in present_speakers
                if s.strip().lower() != current_name.strip().lower()
            )
            self._other_speakers_map[chat_key] = others

            others_str = " or ".join(others) if others else "anyone else"
            present_str = ", ".join(sorted({user_label} | present_speakers))
            unspoken_guests = [g for g in others if g not in set(asst_speakers)]
            unspoken_guard = (
                f" ({', '.join(unspoken_guests)} has not arrived yet—do not write lines for them.)"
                if unspoken_guests
                else ""
            )
            host_cmd_note = ""
            if current_name.strip().lower() == host_low:
                parts_note = []
                if getattr(self.valves, "allow_host_summon", True):
                    parts_note.append(
                        "tag absent agents with @Name to invite them (and stop immediately after inviting)"
                    )
                if others and getattr(self.valves, "allow_host_auto_leave", True):
                    sample_g = others[0]
                    parts_note.append(
                        f"append '@{sample_g} !leave' (or '!leave all') at the end if dismissing a guest"
                    )
                if parts_note:
                    host_cmd_note = f" Host tools: {'; '.join(parts_note)}."

            leave_sys = f" [{leave_notice}]" if leave_notice else ""
            if rebuilt_messages and rebuilt_messages[-1].get("role") == "user":
                last_rebuilt_u = self._extract_text(rebuilt_messages[-1].get("content"))
                self._set_text(
                    rebuilt_messages[-1],
                    f"[{user_label} to {current_name}]: {last_rebuilt_u}\n\n"
                    f"[Speaker: {current_name} | In room: {present_str}{leave_sys} | "
                    f"{user_label} is speaking directly to YOU ({current_name}). "
                    f"Keep every person's identity and actions strictly separate—do not confuse {others_str} with anyone else. "
                    f"Reply strictly in first person as {current_name}, never as {others_str}, and never repeat your previous lines.{unspoken_guard}{host_cmd_note}]",
                )

            spaced_messages = []
            for rm in rebuilt_messages:
                if (
                    spaced_messages
                    and rm.get("role") == "user"
                    and spaced_messages[-1].get("role") == "user"
                ):
                    spaced_messages.append(
                        {
                            "role": "assistant",
                            "content": f"*({current_name} listens silently.)*",
                        }
                    )
                spaced_messages.append(rm)

            merged_messages = self._merge_adjacent_roles(spaced_messages)

            if (
                len(merged_messages) > 1
                and merged_messages[0].get("role") == "system"
                and merged_messages[1].get("role") == "assistant"
            ):
                merged_messages.insert(
                    1,
                    {
                        "role": "user",
                        "content": f"({user_label} is in the room with {present_str})",
                    },
                )

            messages[:] = merged_messages
            _emit_inlet_debug("guest_scene", asst_speakers)

        except Exception as e:
            print(f"[MentionFilter] Error in inlet: {e}")
        return body

    async def stream(
        self,
        event: dict,
        __user__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
    ) -> dict:
        try:
            if not isinstance(event, dict):
                return event
            chat_key = self._get_chat_key(None, __user__, __metadata__)
            if chat_key in self._passthrough_chats:
                return event
            choices = event.get("choices")
            if isinstance(choices, list) and choices:
                choice0 = choices[0]
                delta = choice0.get("delta") if isinstance(choice0, dict) else None
                finish_reason = (
                    choice0.get("finish_reason") if isinstance(choice0, dict) else None
                )
                if isinstance(delta, dict):
                    notice = self._room_notice.get(chat_key, "")
                    speaker = self._pending_mismatch.get(chat_key, "")
                    others = self._other_speakers_map.get(chat_key, [])

                    if chat_key in self._standalone_notice_sent:
                        if isinstance(delta.get("content"), str):
                            delta["content"] = ""
                        return event
                    if chat_key not in self._stream_prefixed:
                        if notice and not notice.endswith("\n\n"):
                            self._stream_prefixed.add(chat_key)
                            self._standalone_notice_sent.add(chat_key)
                            delta["content"] = notice
                            if "reasoning_content" in delta:
                                delta["reasoning_content"] = ""
                            return event
                        elif notice or speaker:
                            raw_chunk = (
                                delta.get("content")
                                if isinstance(delta.get("content"), str)
                                else ""
                            )
                            if not raw_chunk:
                                return event
                            self._stream_prefixed.add(chat_key)
                            sp_alt = rf"|{re.escape(speaker)}" if speaker else ""
                            cleaned = re.sub(
                                rf"^\s*(?:\*\*[^*]+\*\*|\[[^\]]+\]|\([^)]+\s+said\){sp_alt})\s*:\s*",
                                "",
                                raw_chunk,
                                count=1,
                                flags=re.IGNORECASE,
                            )
                            prefix = f"**{speaker}**: " if speaker else ""
                            delta["content"] = f"{notice}{prefix}{cleaned}"

                    if isinstance(delta.get("content"), str) and delta["content"]:
                        if chat_key in self._stream_halted:
                            delta["content"] = ""
                        else:
                            prev_buf = self._stream_buffers.get(chat_key, "")
                            new_buf = prev_buf + delta["content"]
                            self._stream_buffers[chat_key] = new_buf
                            cut_names = list(others)
                            if not cut_names:
                                cut_names = [
                                    (getattr(m, "name", None) or "").strip()
                                    for m in (self._all_models_cache or [])
                                    if (getattr(m, "name", None) or "").strip()
                                ]
                            pat = self._puppet_regex(cut_names)
                            if pat:
                                m_cut = pat.search(new_buf)
                                if m_cut and m_cut.start() > 9:
                                    self._stream_halted.add(chat_key)
                                    allowed_tail = max(0, m_cut.start() - len(prev_buf))
                                    delta["content"] = delta["content"][:allowed_tail]
                                    self._stream_buffers[chat_key] = (
                                        prev_buf + delta["content"]
                                    )

                    if finish_reason and getattr(
                        self.valves, "allow_host_summon", True
                    ):
                        locked_host_id = self._active_host.get(chat_key, "")
                        host_info = (
                            self._model_cache.get(locked_host_id, {})
                            if locked_host_id
                            else {}
                        )
                        host_name = (host_info.get("name") or "").strip()
                        active_sp = (
                            self._active_speaker.get(chat_key, host_name) or ""
                        ).strip()
                        if (
                            not host_name or active_sp.lower() == host_name.lower()
                        ) and "@" in self._stream_buffers.get(chat_key, ""):
                            buf_now = self._stream_buffers.get(chat_key, "")
                            ever_ent = self._ever_entered.setdefault(chat_key, set())
                            footer_sent = self._stream_footer_sent.setdefault(
                                chat_key, set()
                            )
                            summoned = await self._find_all_mentioned_models(
                                buf_now, exclude_name=active_sp or host_name
                            )
                            footer_notes = []
                            for s_info in summoned:
                                if (
                                    s_info.get("name")
                                    and not self._is_raw_base_model(
                                        s_info["name"], s_info
                                    )
                                    and s_info["name"].strip().lower()
                                    != (host_name or active_sp).lower()
                                ):
                                    gname = s_info["name"]
                                    if (
                                        gname not in ever_ent
                                        and gname not in footer_sent
                                    ):
                                        footer_sent.add(gname)
                                        footer_notes.append(
                                            f"\n\n*({gname} entered the room)*"
                                        )
                            if footer_notes:
                                cur_c = (
                                    delta.get("content")
                                    if isinstance(delta.get("content"), str)
                                    else ""
                                )
                                delta["content"] = cur_c + "".join(footer_notes)
        except Exception as e:
            print(f"[MentionFilter] Error in stream: {e}")
        return event

    async def outlet(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
    ) -> dict:
        if not isinstance(body, dict):
            return body
        if self._is_background_task(body, __metadata__):
            return body
        try:
            chat_key = self._get_chat_key(body, __user__, __metadata__)
            if chat_key in self._passthrough_chats:
                self._passthrough_chats.discard(chat_key)
                return body
            speaker = self._pending_mismatch.pop(chat_key, "")
            notice = self._room_notice.pop(chat_key, "")
            others = self._other_speakers_map.pop(chat_key, [])

            locked_host_id = self._active_host.get(chat_key, "")
            host_info = (
                await self._resolve_model_info(locked_host_id)
                if locked_host_id
                else {"name": ""}
            )
            host_name = host_info.get("name", "")
            host_low = host_name.strip().lower()
            active_sp = self._active_speaker.pop(chat_key, host_name)
            was_halted = chat_key in self._stream_halted
            self._stream_prefixed.discard(chat_key)
            self._standalone_notice_sent.discard(chat_key)
            self._stream_buffers.pop(chat_key, None)
            self._stream_halted.discard(chat_key)
            self._stream_footer_sent.pop(chat_key, None)
            messages = body.get("messages")
            if (
                isinstance(messages, list)
                and messages
                and isinstance(messages[-1], dict)
                and messages[-1].get("role") == "assistant"
            ):
                content = self._extract_text(messages[-1].get("content"))
                if content or messages[-1].get("content") is not None:
                    if notice and not notice.endswith("\n\n"):
                        self._set_text(messages[-1], notice)
                    else:
                        cleaned = self._strip_speaker_chrome(content, speaker)
                        all_persona_names = [
                            (getattr(m, "name", None) or "").strip()
                            for m in (await self._get_persona_models())
                            if (getattr(m, "name", None) or "").strip()
                            and (getattr(m, "name", None) or "").strip().lower()
                            != (active_sp or "").strip().lower()
                        ]
                        strip_targets = list(set(others) | set(all_persona_names))
                        cleaned = self._strip_puppet_lines(cleaned, strip_targets)
                        visible_only = re.sub(
                            r"\x3cthink\x3e[\s\S]*?\x3c/think\x3e",
                            "",
                            cleaned,
                            flags=re.IGNORECASE,
                        ).strip()
                        if not visible_only:
                            sp_label = active_sp or host_name or "She"
                            cleaned = f"*({sp_label} pauses thoughtfully, waiting to see what happens next.)*"

                        if (
                            cleaned
                            and active_sp
                            and not self._is_raw_base_model(active_sp)
                        ):
                            smap = self._speaker_by_text.setdefault(chat_key, {})
                            self._record_speaker_text(smap, cleaned, active_sp)

                        active_guests = self._room_guests.setdefault(chat_key, set())
                        dismissed = self._dismissed_guests.setdefault(chat_key, set())
                        ever_entered = self._ever_entered.setdefault(chat_key, set())
                        announced_exits = self._announced_exits.setdefault(
                            chat_key, set()
                        )
                        staged_queue = self._staged_speaker_queue.setdefault(
                            chat_key, []
                        )
                        processed_sum = self._processed_summons.setdefault(
                            chat_key, set()
                        )
                        room_event_note = ""

                        leave_cmd_pat = re.compile(
                            r'\s*(?:@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+)*)\s+)?[!/]leave(?:\s+@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+)*)|\s+all)?[.!?,`*)]*\s*',
                            re.IGNORECASE,
                        )
                        if re.search(
                            r"(?:^|[\s`*_(])[!/]leave\b", cleaned, re.IGNORECASE
                        ):
                            if (
                                not host_low or active_sp.strip().lower() == host_low
                            ) and getattr(self.valves, "allow_host_auto_leave", True):
                                removed = []
                                if re.search(
                                    r"[!/]leave\s+all\b", cleaned, re.IGNORECASE
                                ):
                                    removed = sorted(active_guests)
                                    dismissed.update(active_guests)
                                    ever_entered.difference_update(active_guests)
                                    announced_exits.update(active_guests)
                                    active_guests.clear()
                                    staged_queue.clear()
                                else:
                                    m_leaves = await self._find_all_mentioned_models(
                                        cleaned, exclude_name=active_sp or host_name
                                    )
                                    for m_target in m_leaves:
                                        if (
                                            m_target.get("name")
                                            and not self._is_raw_base_model(
                                                m_target["name"], m_target
                                            )
                                            and m_target["name"].strip().lower()
                                            != (host_low or active_sp.strip().lower())
                                            and m_target["name"] in active_guests
                                        ):
                                            tname = m_target["name"]
                                            active_guests.discard(tname)
                                            dismissed.add(tname)
                                            ever_entered.discard(tname)
                                            announced_exits.add(tname)
                                            staged_queue[:] = [
                                                x
                                                for x in staged_queue
                                                if x != m_target.get("id")
                                            ]
                                            removed.append(tname)
                                if removed:
                                    mode_label = (
                                        "@MENTION GUEST SCENE"
                                        if active_guests
                                        else "Private 1-on-1 Mode"
                                    )
                                    room_event_note += f"\n\n*({', '.join(removed)} left the room — Mode: {mode_label})*"
                            cleaned = leave_cmd_pat.sub(" ", cleaned).strip()

                        if (
                            not host_low or active_sp.strip().lower() == host_low
                        ) and getattr(self.valves, "allow_host_summon", True):
                            cleaned_key = self._norm_text(cleaned)
                            if cleaned_key:
                                processed_sum.add(cleaned_key)
                            summoned_list = await self._find_all_mentioned_models(
                                cleaned, exclude_name=active_sp or host_name
                            )
                            for summoned in summoned_list:
                                if (
                                    summoned.get("name")
                                    and not self._is_raw_base_model(
                                        summoned["name"], summoned
                                    )
                                    and summoned["name"].strip().lower()
                                    != (host_low or active_sp.strip().lower())
                                ):
                                    guest_name = summoned["name"]
                                    guest_id = summoned["id"]
                                    dismissed.discard(guest_name)
                                    announced_exits.discard(guest_name)
                                    active_guests.add(guest_name)
                                    if guest_id and guest_id not in staged_queue:
                                        staged_queue.append(guest_id)
                                    if guest_name not in ever_entered:
                                        ever_entered.add(guest_name)
                                        room_event_note += (
                                            f"\n\n*({guest_name} entered the room)*"
                                        )

                        prefix = f"**{speaker}**: " if speaker else ""
                        final_out = f"{notice}{prefix}{cleaned}{room_event_note}"
                        self._set_text(messages[-1], final_out)
                        if getattr(self.valves, "debug_logging", False):
                            print(
                                f"[DEBUG_OUTLET] chat={chat_key[:12]} active={active_sp} "
                                f"prefix_sp={speaker!r} halted={was_halted} "
                                f"out_head={re.sub(r'\s+', ' ', final_out)[:180]!r}"
                            )
        except Exception as e:
            print(f"[MentionFilter] Error in outlet: {e}")
        return body

