"""
title: Regular Chat @Mention Speaker Tracker
author: Custom
version: 3.41.0
description: End-to-end multi-agent room tracker for Open WebUI regular chats. Leaves 1-on-1 chats 100% untouched (including repeat_penalty) when allow_host_summon is off until @mention, /who, or !leave is used; defaults back to Host unless a guest is @mentioned, addressed by name, or selected in the UI dropdown; prevents second-person 'You are <Other>' bio leakage in [ACTIVE ROOM CAST]; anchors each multi-agent turn to the active speaker; and enforces a 1.16 repeat_penalty floor in active scenes.
"""

import re
import sys
import time
import inspect
import logging
from typing import Optional, Any
from pydantic import BaseModel, Field
from open_webui.models.models import Models
from open_webui.models.chats import Chats
from open_webui.env import SRC_LOG_LEVELS

log = logging.getLogger(__name__)
log.setLevel(SRC_LOG_LEVELS.get("MODELS", logging.INFO))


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
        self._persona_models_cache: list = []
        self._persona_models_ts: float = 0.0
        self._puppet_regex_cache: dict[tuple[str, ...], Optional[re.Pattern]] = {}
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
        self._last_ui_model: dict[str, str] = {}
        self._user_active_chat: dict[str, str] = {}
        self._other_speakers_map: dict[str, list[str]] = {}
        self._stream_buffers: dict[str, str] = {}
        self._stream_halted: set[str] = set()
        self._stream_footer_sent: dict[str, set[str]] = {}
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
            self._last_ui_model,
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
        if meta.get("_mention_chat_key"):
            return str(meta["_mention_chat_key"])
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
                        sys.stderr.write(f"[MentionFilter] {fn_name} error: {e}\n")
                        sys.stderr.flush()
        if found:
            self._all_models_cache = found
            self._all_models_ts = now
            self._model_cache.clear()
            self._persona_models_cache = []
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
        for extra_attr in ("__pydantic_extra__", "model_extra"):
            extra = getattr(raw_p, extra_attr, None)
            if isinstance(extra, dict):
                for ek, ev in extra.items():
                    if ek not in params or params[ek] is None:
                        params[ek] = ev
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
        now = time.monotonic()
        if self._persona_models_cache and 30.0 > (now - self._persona_models_ts):
            return self._persona_models_cache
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
        self._persona_models_cache = personas
        self._persona_models_ts = now
        return personas

    async def _resolve_model_info(self, model_id_or_name: str) -> dict:
        key = (model_id_or_name or "").strip()
        if not key:
            return {
                "id": "",
                "name": "",
                "params": {},
                "system": "",
                "base_model_id": "",
            }
        cached = self._model_cache.get(key.lower())
        if cached and 30.0 > (time.monotonic() - cached.get("_ts", 0.0)):
            return cached

        all_m = await self._get_all_models()
        target = None
        for m in all_m:
            mid = (getattr(m, "id", None) or "").strip()
            if mid.lower() == key.lower():
                target = m
                break
        if target is None:
            for m in all_m:
                mname = (getattr(m, "name", None) or "").strip()
                if mname.lower() == key.lower():
                    target = m
                    break

        get_by_id = getattr(Models, "get_model_by_id", None)
        if callable(get_by_id):
            lookup_id = (getattr(target, "id", None) or key).strip()
            try:
                res = get_by_id(lookup_id)
                db_m = await res if inspect.isawaitable(res) else res
                if db_m is not None:
                    target = db_m
            except Exception:
                pass

        if target is not None:
            mid = (getattr(target, "id", None) or key).strip()
            mname = (getattr(target, "name", None) or mid).strip()
            base_id = (getattr(target, "base_model_id", None) or "").strip()
            params, sys_txt = self._extract_model_params_and_system(target)
            if not sys_txt and base_id:
                base_target = None
                if callable(get_by_id):
                    try:
                        b_res = get_by_id(base_id)
                        base_target = (
                            await b_res if inspect.isawaitable(b_res) else b_res
                        )
                    except Exception:
                        base_target = None
                if base_target is None:
                    for bm in all_m:
                        if (
                            getattr(bm, "id", None) or ""
                        ).strip().lower() == base_id.lower():
                            base_target = bm
                            break
                if base_target is not None:
                    b_params, b_sys = self._extract_model_params_and_system(base_target)
                    if b_sys:
                        sys_txt = b_sys
                    for k, v in b_params.items():
                        if k not in params or params[k] is None:
                            params[k] = v
            info = {
                "id": mid,
                "name": mname,
                "params": params,
                "system": sys_txt,
                "base_model_id": base_id,
                "_ts": time.monotonic(),
            }
        else:
            info = {
                "id": key,
                "name": key,
                "params": {},
                "system": "",
                "base_model_id": "",
                "_ts": time.monotonic(),
            }

        self._model_cache[key.lower()] = info
        if info["id"]:
            self._model_cache[info["id"].lower()] = info
        if info["name"]:
            self._model_cache[info["name"].lower()] = info
        return info

    def _get_unique_first_words(self, personas: list) -> set[str]:
        counts: dict[str, int] = {}
        for m in personas:
            mname = (getattr(m, "name", None) or "").strip()
            if not mname:
                continue
            parts = mname.split()
            if len(parts) > 1:
                fw = parts[0].lower()
                counts[fw] = counts.get(fw, 0) + 1
        return {fw for fw, cnt in counts.items() if cnt == 1 and len(fw) >= 3}

    def _build_model_aliases(self, m, unique_fw: set[str]) -> list[str]:
        aliases: list[str] = []
        mid = (getattr(m, "id", None) or "").strip()
        mname = (getattr(m, "name", None) or "").strip()
        if mname:
            aliases.append(mname)
            parts = mname.split()
            if len(parts) > 1 and parts[0].lower() in unique_fw:
                aliases.append(parts[0])
        if mid and mid.lower() != mname.lower():
            aliases.append(mid)
        return aliases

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
            sys.stderr.write(f"[MentionFilter] DB lookup error: {e}\n")
            sys.stderr.flush()
        return [], {}, chat_id, None

    def _norm_text(self, text: str) -> str:
        if not text:
            return ""
        cleaned = self._strip_speaker_chrome(text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
        return cleaned[:240]

    def _record_speaker_text(
        self, smap: dict[str, str], raw_text: str, speaker_name: str
    ) -> None:
        if not raw_text or not speaker_name or self._is_raw_base_model(speaker_name):
            return
        k_full = self._norm_text(raw_text)
        if k_full:
            if len(smap) >= 400:
                smap.pop(next(iter(smap)))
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
                cleaned_body = self._strip_speaker_chrome(raw_c, sp)
                desired = f"**{sp}**: {cleaned_body}".strip() if cleaned_body else ""
                if desired and raw_c.strip() != desired:
                    node["content"] = desired
                    any_changed = True
                    msg_id = str(node.get("id") or "")
                    if msg_id and callable(upsert_fn):
                        res = upsert_fn(chat_id, msg_id, {"content": desired})
                        if inspect.isawaitable(res):
                            await res
            if any_changed:
                flat_msgs = chat_data.get("messages")
                if isinstance(flat_msgs, list):
                    flat_assts = [
                        m
                        for m in flat_msgs
                        if isinstance(m, dict) and m.get("role") == "assistant"
                    ]
                    f_off = len(flat_assts) - len(speakers_list)
                    for idx, sp in enumerate(speakers_list):
                        f_idx = idx + f_off
                        if 0 > f_idx or f_idx >= len(flat_assts):
                            continue
                        if not sp or self._is_raw_base_model(sp):
                            continue
                        fm = flat_assts[f_idx]
                        raw_fc = self._extract_text(fm.get("content"))
                        if sp.strip().lower() == host_low:
                            m_bad = re.match(
                                r"^\s*\*\*([^*]+)\*\*:\s*([\s\S]*)$", raw_fc
                            )
                            if m_bad and m_bad.group(1).strip().lower() != host_low:
                                fm["content"] = m_bad.group(2).lstrip()
                        else:
                            cb = self._strip_speaker_chrome(raw_fc, sp)
                            if cb:
                                fm["content"] = f"**{sp}**: {cb}".strip()
                upd_fn = getattr(Chats, "update_chat_by_id", None)
                if callable(upd_fn):
                    res = upd_fn(chat_id, chat_data)
                    if inspect.isawaitable(res):
                        await res
        except Exception as e:
            if getattr(self.valves, "debug_logging", False):
                sys.stderr.write(f"[MentionFilter] persist error: {e}\n")
                sys.stderr.flush()

    def _build_scene_recap(
        self,
        older_msgs: list[dict],
        older_speakers: list[str],
        user_name: str,
        host_name: str,
    ) -> str:
        if not older_msgs:
            return ""
        participants: set[str] = {user_name, host_name}
        events: list[str] = []
        highlights: list[str] = []
        asst_idx = 0
        for m in older_msgs:
            role = m.get("role")
            txt = self._extract_text(m.get("content")).strip()
            if not txt:
                continue
            if role == "user":
                clean_u = re.sub(
                    r'\s*@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+)\s*', " ", txt
                ).strip()
                if clean_u:
                    snippet = clean_u[:140].replace("\n", " ")
                    highlights.append(f"- {user_name}: {snippet}")
            elif role == "assistant":
                sp = (
                    older_speakers[asst_idx]
                    if len(older_speakers) > asst_idx
                    else host_name
                )
                asst_idx += 1
                if sp and not self._is_raw_base_model(sp):
                    participants.add(sp)
                for ev in re.findall(r"\*\(([^)]+(?:entered|left) the room)\)\*", txt):
                    events.append(ev)
                clean_a = self._strip_speaker_chrome(txt, sp)
                if clean_a:
                    snippet = clean_a[:140].replace("\n", " ")
                    highlights.append(f"- {sp}: {snippet}")
        if not highlights and not events:
            return ""
        parts = ["[EARLIER SCENE RECAP — COMPRESSED HISTORY]"]
        parts.append(f"Participants seen so far: {', '.join(sorted(participants))}.")
        if events:
            parts.append(f"Room transitions: {'; '.join(events[-6:])}.")
        if highlights:
            parts.append("Key earlier beats:")
            parts.extend(highlights[-8:])
        return "\n".join(parts)

    def _puppet_regex(self, other_names: list[str]) -> Optional[re.Pattern]:
        cleaned = tuple(sorted({n.strip() for n in other_names if n and n.strip()}))
        if not cleaned:
            return None
        cached = self._puppet_regex_cache.get(cleaned)
        if cached is not None:
            return cached
        escaped = "|".join(re.escape(n) for n in sorted(cleaned, key=len, reverse=True))
        pat = re.compile(
            rf"(?:^|\n)\s*(?:\*\*|\[|\()?(?:{escaped})(?:\*\*|\]|\s+said\))?\s*:\s*",
            re.IGNORECASE,
        )
        if len(self._puppet_regex_cache) >= 128:
            self._puppet_regex_cache.clear()
        self._puppet_regex_cache[cleaned] = pat
        return pat

    def _strip_puppet_lines(self, text: str, other_names: list[str]) -> str:
        if not text or not other_names:
            return text
        pat = self._puppet_regex(other_names)
        if not pat:
            return text
        m = pat.search(text)
        if m and m.start() > 9:
            return text[: m.start()].rstrip()
        return text

    def _enforce_repeat_penalty(self, body: dict) -> None:
        if not isinstance(body, dict):
            return
        opts = body.get("options")
        if isinstance(opts, dict):
            cur = opts.get("repeat_penalty")
            if cur is None or 1.16 > float(cur):
                opts["repeat_penalty"] = 1.16
        else:
            body["options"] = {"repeat_penalty": 1.16}
        cur_top = body.get("repeat_penalty")
        if cur_top is not None and 1.16 > float(cur_top):
            body["repeat_penalty"] = 1.16

    def _append_1on1_user_note(
        self, msgs: list[dict], host_name: str, user_name: str
    ) -> list[dict]:
        """Reinforce 1-on-1 private conversation framing on the last user message without breaking strict alternation."""
        if not msgs or not host_name:
            return msgs
        note = f"\n\n[Private 1-on-1 conversation between {user_name} and {host_name}. Respond directly as {host_name}.]"
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i].get("role") == "user":
                cur = self._extract_text(msgs[i].get("content"))
                if "[Private 1-on-1 conversation between" not in cur:
                    self._set_text(msgs[i], f"{cur}{note}".strip())
                break
        return msgs

    def _sanitize_for_strict_templates(self, msgs: list[dict]) -> list[dict]:
        """Merge consecutive same-role messages so strict chat templates (e.g. Gemma/Mistral) never crash."""
        if not msgs:
            return msgs
        system_msgs = [m for m in msgs if m.get("role") == "system"]
        convo_msgs = [m for m in msgs if m.get("role") in ("user", "assistant")]

        merged_sys: list[dict] = []
        if system_msgs:
            sys_parts = [
                self._extract_text(sm.get("content")).strip()
                for sm in system_msgs
                if self._extract_text(sm.get("content")).strip()
            ]
            if sys_parts:
                merged_sys = [{"role": "system", "content": "\n\n".join(sys_parts)}]

        normalized: list[dict] = []
        for m in convo_msgs:
            role = m.get("role")
            raw_content = m.get("content")
            txt = self._extract_text(raw_content).strip()
            if not txt and not isinstance(raw_content, list):
                continue
            if not normalized:
                if role == "assistant":
                    normalized.append(
                        {"role": "user", "content": "(Conversation started)"}
                    )
                normalized.append(dict(m))
                continue
            prev = normalized[-1]
            if prev.get("role") == role:
                prev_txt = self._extract_text(prev.get("content")).strip()
                combined = (
                    f"{prev_txt}\n\n{txt}".strip()
                    if prev_txt and txt
                    else (prev_txt or txt)
                )
                if isinstance(prev.get("content"), list) or isinstance(
                    raw_content, list
                ):
                    prev_blocks = (
                        list(prev["content"])
                        if isinstance(prev["content"], list)
                        else ([{"type": "text", "text": prev_txt}] if prev_txt else [])
                    )
                    cur_blocks = (
                        [
                            b
                            for b in raw_content
                            if not (isinstance(b, dict) and b.get("type") == "text")
                        ]
                        if isinstance(raw_content, list)
                        else []
                    )
                    prev["content"] = prev_blocks + cur_blocks
                    self._set_text(prev, combined)
                else:
                    prev["content"] = combined
            else:
                normalized.append(dict(m))
        return merged_sys + normalized

    def _emit_inlet_debug(
        self,
        chat_key: str,
        mode: str,
        host_name: str,
        active_name: str,
        guests: set[str],
        queue: list[str],
        msgs: list[dict],
    ) -> None:
        if not getattr(self.valves, "debug_logging", False):
            return
        roles_summary = [f"{m.get('role')}" for m in msgs]
        sys_preview = ""
        if msgs and msgs[0].get("role") == "system":
            sys_preview = re.sub(
                r"\s+", " ", self._extract_text(msgs[0].get("content"))
            )[:220]
        line = (
            f"[DEBUG_INLET] chat={chat_key[:12]} mode={mode} host={host_name} "
            f"active={active_name} guests={sorted(guests)} queue={queue} "
            f"roles={roles_summary} sys_head={sys_preview!r}"
        )
        log.warning(line)
        sys.stderr.write(line + "\n")
        sys.stderr.flush()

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
            chat_key = self._get_chat_key(body, __user__, __metadata__)
            if isinstance(__metadata__, dict):
                __metadata__["_mention_chat_key"] = chat_key

            self._pending_mismatch.pop(chat_key, None)
            self._room_notice.pop(chat_key, None)
            self._other_speakers_map.pop(chat_key, None)
            self._stream_prefixed.discard(chat_key)
            self._standalone_notice_sent.discard(chat_key)
            self._stream_buffers.pop(chat_key, None)
            self._stream_halted.discard(chat_key)
            self._stream_footer_sent.pop(chat_key, None)

            raw_user_name = ""
            if self.valves.user_display_name.strip():
                raw_user_name = self.valves.user_display_name.strip()
            elif isinstance(__user__, dict) and __user__.get("name"):
                raw_user_name = str(__user__.get("name")).strip()
            user_name = raw_user_name or "User"

            db_nodes, hist_map, db_chat_id, db_chat_data = await self._load_db_thread(
                body, __metadata__
            )

            non_sys = [
                m
                for m in messages
                if isinstance(m, dict) and m.get("role") in ("user", "assistant")
            ]
            if not (len(non_sys) > 2) and db_nodes and len(db_nodes) > len(non_sys):
                sys_only = [
                    m
                    for m in messages
                    if isinstance(m, dict) and m.get("role") == "system"
                ]
                hydrated: list[dict] = []
                for dn in db_nodes:
                    if not isinstance(dn, dict):
                        continue
                    r = dn.get("role")
                    if r in ("user", "assistant"):
                        hydrated.append({"role": r, "content": dn.get("content", "")})
                if hydrated:
                    messages = sys_only + hydrated
                    body["messages"] = messages

            personas = await self._get_persona_models()
            persona_by_id: dict[str, str] = {}
            persona_by_low: dict[str, str] = {}
            for pm in personas:
                pid = (getattr(pm, "id", None) or "").strip()
                pname = (getattr(pm, "name", None) or "").strip()
                if pid and pname:
                    persona_by_id[pid] = pname
                    persona_by_low[pid.lower()] = pname
                    persona_by_low[pname.lower()] = pname

            body_model_id = str(body.get("model") or "").strip()
            meta_model_id = ""
            for m_src in (
                __metadata__,
                body.get("metadata")
                if isinstance(body.get("metadata"), dict)
                else None,
            ):
                if isinstance(m_src, dict):
                    mm = m_src.get("model")
                    if isinstance(mm, dict) and mm.get("id"):
                        meta_model_id = str(mm["id"]).strip()
                        break
                    elif isinstance(mm, str) and mm.strip():
                        meta_model_id = mm.strip()
                        break

            req_model = body_model_id or meta_model_id
            req_info = await self._resolve_model_info(req_model)

            host_id = self._active_host.get(chat_key, "")
            if not host_id:
                if db_nodes:
                    for dn in db_nodes:
                        if isinstance(dn, dict) and dn.get("role") == "assistant":
                            dn_mid = str(dn.get("model") or "").strip()
                            if dn_mid:
                                dn_info = await self._resolve_model_info(dn_mid)
                                if not self._is_raw_base_model(
                                    dn_info["name"], dn_info
                                ):
                                    host_id = dn_info["id"]
                                    break
                if not host_id:
                    if not self._is_raw_base_model(req_info["name"], req_info):
                        host_id = req_info["id"]
                    elif personas:
                        host_id = getattr(personas[0], "id", "") or req_model
                    else:
                        host_id = req_model
                if host_id:
                    self._active_host[chat_key] = host_id

            host_info = await self._resolve_model_info(host_id)
            host_name = host_info["name"] or "Assistant"
            host_low = host_name.strip().lower()

            cur_ui_model = body_model_id or meta_model_id
            prev_ui_model = self._last_ui_model.get(chat_key, "")
            ui_model_switched = bool(
                cur_ui_model and prev_ui_model and cur_ui_model != prev_ui_model
            )
            if cur_ui_model:
                self._last_ui_model[chat_key] = cur_ui_model

            dropdown_guest_info: Optional[dict] = None
            has_dropdown_guest = False
            if ui_model_switched:
                for cand_mid in (body_model_id, meta_model_id):
                    if not cand_mid or cand_mid == host_id:
                        continue
                    c_info = await self._resolve_model_info(cand_mid)
                    if (
                        c_info.get("name")
                        and c_info["name"].strip().lower() != host_low
                        and not self._is_raw_base_model(c_info["name"], c_info)
                    ):
                        dropdown_guest_info = c_info
                        has_dropdown_guest = True
                        break

            # Host-aware 1-on-1 passthrough: leave 1-on-1 chats 100% untouched initially AND once all guests have left
            if not getattr(self.valves, "allow_host_summon", True):
                latest_u_txt = ""
                for m in reversed(messages):
                    if isinstance(m, dict) and m.get("role") == "user":
                        latest_u_txt = self._extract_text(m.get("content")).strip()
                        break
                has_latest_mention = bool(
                    "@" in latest_u_txt
                    and await self._find_all_mentioned_models(latest_u_txt)
                )
                has_room_state = bool(
                    self._room_guests.get(chat_key)
                    or self._staged_speaker_queue.get(chat_key)
                )
                is_cmd = bool(
                    re.match(
                        r"^(?:[!/]who\b|(?:@?(?:[\"'][^\"']+[\"']|[A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+){0,3})\s+)?[!/]leave\b)",
                        latest_u_txt,
                        re.IGNORECASE,
                    )
                )
                if (
                    not has_latest_mention
                    and not has_room_state
                    and not has_dropdown_guest
                    and not is_cmd
                ):
                    self._passthrough_chats.add(chat_key)
                    return body
                self._passthrough_chats.discard(chat_key)

            self._enforce_repeat_penalty(body)

            smap = self._speaker_by_text.setdefault(chat_key, {})
            dismissed = self._dismissed_guests.setdefault(chat_key, set())
            ever_entered = self._ever_entered.setdefault(chat_key, set())
            announced_exits = self._announced_exits.setdefault(chat_key, set())
            db_asst_nodes = [
                n
                for n in db_nodes
                if isinstance(n, dict) and n.get("role") == "assistant"
            ]
            asst_speakers: list[str] = []
            asst_counter = 0

            for m in messages:
                if not isinstance(m, dict):
                    continue
                role = m.get("role")
                raw_txt = self._extract_text(m.get("content"))

                for ent_m in re.finditer(
                    r"\*\(([^()]+?)\s+entered the room\)\*", raw_txt
                ):
                    g_ent = ent_m.group(1).strip()
                    canon_ent = persona_by_low.get(g_ent.lower(), g_ent)
                    if canon_ent and canon_ent.lower() != host_low:
                        dismissed.discard(canon_ent)
                        announced_exits.discard(canon_ent)
                        ever_entered.add(canon_ent)

                for left_m in re.finditer(
                    r"\*\(([^()]+?)\s+left the room[^)]*\)\*", raw_txt
                ):
                    raw_left_grp = left_m.group(1).strip()
                    for piece in raw_left_grp.split(","):
                        g_left = piece.strip()
                        canon_left = persona_by_low.get(g_left.lower(), g_left)
                        if canon_left and canon_left.lower() != host_low:
                            dismissed.add(canon_left)
                            ever_entered.discard(canon_left)

                if role != "assistant":
                    continue

                sp = ""
                m_prefix = re.match(
                    r"^(?:\s*\*\([^)]+(?:entered|left) the room[^)]*\)\*\s*)*\s*\*\*([^*]+)\*\*\s*:",
                    raw_txt,
                )
                if m_prefix:
                    cand_sp = m_prefix.group(1).strip()
                    if cand_sp.lower() in persona_by_low:
                        sp = persona_by_low[cand_sp.lower()]
                    elif not self._is_raw_base_model(cand_sp):
                        sp = cand_sp

                if not sp and len(db_asst_nodes) > asst_counter:
                    dn = db_asst_nodes[asst_counter]
                    dn_name = str(dn.get("modelName") or "").strip()
                    dn_mid = str(dn.get("model") or "").strip()
                    if dn_name and dn_name.lower() in persona_by_low:
                        sp = persona_by_low[dn_name.lower()]
                    elif dn_mid and dn_mid.lower() in persona_by_low:
                        sp = persona_by_low[dn_mid.lower()]

                if not sp:
                    nk = self._norm_text(raw_txt)
                    if nk and nk in smap:
                        sp = smap[nk]

                if not sp:
                    sp = host_name

                asst_speakers.append(sp)
                self._record_speaker_text(smap, raw_txt, sp)
                asst_counter += 1

            if db_chat_id and db_chat_data and db_nodes and asst_speakers:
                await self._persist_guest_speakers(
                    db_chat_id, db_chat_data, db_nodes, asst_speakers, host_name
                )

            active_guests = self._room_guests.setdefault(chat_key, set())
            staged_queue = self._staged_speaker_queue.setdefault(chat_key, [])
            processed_sum = self._processed_summons.setdefault(chat_key, set())
            timeout_turns = max(1, int(self.valves.guest_timeout_turns))

            last_asst_text = ""
            last_asst_speaker = asst_speakers[-1] if asst_speakers else host_name
            for m in reversed(messages):
                if isinstance(m, dict) and m.get("role") == "assistant":
                    last_asst_text = self._extract_text(m.get("content")).strip()
                    break

            if (
                last_asst_text
                and last_asst_speaker.strip().lower() == host_low
                and getattr(self.valves, "allow_host_summon", True)
                and "@" in last_asst_text
            ):
                la_key = self._norm_text(last_asst_text)
                if la_key and la_key not in processed_sum:
                    processed_sum.add(la_key)
                    host_hist_mentions = await self._find_all_mentioned_models(
                        last_asst_text, exclude_name=host_name
                    )
                    for hm in host_hist_mentions:
                        gname = (hm.get("name") or "").strip()
                        gid = hm.get("id")
                        if (
                            gname
                            and gname.lower() != host_low
                            and not self._is_raw_base_model(gname, hm)
                            and gname not in dismissed
                        ):
                            active_guests.add(gname)
                            if gid and gid not in staged_queue:
                                staged_queue.append(gid)

            recent_speakers = asst_speakers[-timeout_turns:]
            for sp in recent_speakers:
                if (
                    sp
                    and sp.strip().lower() != host_low
                    and not self._is_raw_base_model(sp)
                    and sp not in dismissed
                ):
                    active_guests.add(sp)

            if has_dropdown_guest and dropdown_guest_info:
                dg_name = dropdown_guest_info["name"]
                dismissed.discard(dg_name)
                announced_exits.discard(dg_name)
                active_guests.add(dg_name)

            timed_out_guests: list[str] = []
            if active_guests and recent_speakers:
                recent_low = {s.strip().lower() for s in recent_speakers}
                queued_low = set()
                for qid in staged_queue:
                    qinfo = await self._resolve_model_info(qid)
                    if qinfo.get("name"):
                        queued_low.add(qinfo["name"].strip().lower())
                    queued_low.add(qid.strip().lower())
                if has_dropdown_guest and dropdown_guest_info:
                    queued_low.add(dropdown_guest_info["name"].strip().lower())
                for g in list(active_guests):
                    if (
                        g.strip().lower() not in recent_low
                        and g.strip().lower() not in queued_low
                    ):
                        active_guests.discard(g)
                        ever_entered.discard(g)
                        if g not in announced_exits:
                            announced_exits.add(g)
                            timed_out_guests.append(g)

            last_user_idx = -1
            for i in range(len(messages) - 1, -1, -1):
                if isinstance(messages[i], dict) and messages[i].get("role") == "user":
                    last_user_idx = i
                    break
            if 0 > last_user_idx:
                return body

            latest_u_raw = self._extract_text(
                messages[last_user_idx].get("content")
            ).strip()
            latest_u_low = latest_u_raw.lower()

            if re.match(r"^[!/]who(?:\s|\?|$)", latest_u_low):
                if active_guests:
                    who_msg = (
                        f"*(Room Roster — User: {user_name} | Host: {host_name} | "
                        f"Guests: {', '.join(sorted(active_guests))} | Mode: @MENTION GUEST SCENE)*"
                    )
                else:
                    who_msg = (
                        f"*(Room Roster — User: {user_name} | Host: {host_name} | "
                        f"Guests: None | Mode: Private 1-on-1 Mode)*"
                    )
                self._room_notice[chat_key] = who_msg
                self._standalone_notice_sent.add(chat_key)
                body["model"] = host_id
                body["messages"] = [
                    {
                        "role": "system",
                        "content": "Output only the exact text requested.",
                    },
                    {"role": "user", "content": f"Reply with exactly: {who_msg}"},
                ]
                body["max_tokens"] = 80
                return body

            user_leave_pat = re.compile(
                r"^(?:@?(?P<pre>\"[^\"]+\"|'[^']+'|[A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+){0,3})\s+)?[!/]leave(?:\s+@?(?P<post>\"[^\"]+\"|'[^']+'|[A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+){0,3})|\s+(?P<all>all))?\s*[.!?]*$",
                re.IGNORECASE,
            )
            m_ulv = user_leave_pat.match(latest_u_raw)
            if m_ulv:
                removed_u: list[str] = []
                is_all = bool(m_ulv.group("all")) or (
                    (m_ulv.group("pre") or "").strip().lower() == "all"
                )
                if is_all:
                    removed_u = sorted(active_guests)
                    dismissed.update(active_guests)
                    ever_entered.difference_update(active_guests)
                    announced_exits.update(active_guests)
                    active_guests.clear()
                    staged_queue.clear()
                else:
                    raw_tgt = (
                        (m_ulv.group("pre") or m_ulv.group("post") or "")
                        .strip()
                        .strip("\"'")
                        .strip()
                    )
                    targets_u: list[str] = []
                    if raw_tgt:
                        mentioned_u = await self._find_all_mentioned_models(
                            f"@{raw_tgt}", exclude_name=host_name
                        )
                        if mentioned_u:
                            targets_u = [
                                m_i["name"] for m_i in mentioned_u if m_i.get("name")
                            ]
                        else:
                            canon = persona_by_low.get(raw_tgt.lower(), raw_tgt)
                            if canon.strip().lower() != host_low:
                                targets_u = [canon]
                    elif len(active_guests) == 1:
                        targets_u = list(active_guests)

                    for tgt in targets_u:
                        matched_g = next(
                            (
                                g
                                for g in list(active_guests)
                                if g.strip().lower() == tgt.strip().lower()
                            ),
                            tgt,
                        )
                        if matched_g.strip().lower() == host_low:
                            continue
                        active_guests.discard(matched_g)
                        dismissed.add(matched_g)
                        ever_entered.discard(matched_g)
                        announced_exits.add(matched_g)
                        t_info = await self._resolve_model_info(matched_g)
                        t_id = t_info.get("id", "")
                        staged_queue[:] = [
                            q
                            for q in staged_queue
                            if q != t_id
                            and q.strip().lower() != matched_g.strip().lower()
                        ]
                        removed_u.append(matched_g)

                if removed_u:
                    mode_lbl = (
                        "@MENTION GUEST SCENE"
                        if active_guests
                        else "Private 1-on-1 Mode"
                    )
                    lv_banner = (
                        f"*({', '.join(removed_u)} left the room — Mode: {mode_lbl})*"
                    )
                else:
                    lv_banner = "*(Nobody else is currently in the room)*"

                self._room_notice[chat_key] = lv_banner
                self._standalone_notice_sent.add(chat_key)
                body["model"] = host_id
                body["messages"] = [
                    {
                        "role": "system",
                        "content": "Output only the exact text requested.",
                    },
                    {"role": "user", "content": f"Reply with exactly: {lv_banner}"},
                ]
                body["max_tokens"] = 80
                return body

            user_mentions = await self._find_all_mentioned_models(latest_u_raw)
            non_host_mentions = [
                m
                for m in user_mentions
                if m.get("name")
                and m["name"].strip().lower() != host_low
                and not self._is_raw_base_model(m["name"], m)
            ]
            host_explicitly_mentioned = any(
                m.get("name") and m["name"].strip().lower() == host_low
                for m in user_mentions
            )

            newly_entered: list[str] = []
            for m_info in non_host_mentions:
                gname = m_info["name"]
                gid = m_info["id"]
                dismissed.discard(gname)
                announced_exits.discard(gname)
                if gname not in active_guests:
                    active_guests.add(gname)
                    if gname not in ever_entered:
                        newly_entered.append(gname)
                if gid and gid not in staged_queue:
                    staged_queue.append(gid)

            if has_dropdown_guest and dropdown_guest_info:
                dg_name = dropdown_guest_info["name"]
                if dg_name not in ever_entered and dg_name not in newly_entered:
                    newly_entered.append(dg_name)

            notice_lines: list[str] = []
            if timed_out_guests:
                notice_lines.append(
                    f"*({', '.join(timed_out_guests)} stepped out due to inactivity)*"
                )
            if newly_entered:
                notice_lines.append(
                    " ".join(f"*({g} entered the room)*" for g in newly_entered)
                )
            if notice_lines:
                self._room_notice[chat_key] = " ".join(notice_lines) + "\n\n"
            route_target = host_info
            if host_explicitly_mentioned and not non_host_mentions:
                route_target = host_info
            elif has_dropdown_guest and dropdown_guest_info and not non_host_mentions:
                route_target = dropdown_guest_info
                dg_id = dropdown_guest_info.get("id")
                if dg_id and dg_id in staged_queue:
                    staged_queue.remove(dg_id)
            elif non_host_mentions:
                next_id = (
                    staged_queue.pop(0) if staged_queue else non_host_mentions[0]["id"]
                )
                route_target = await self._resolve_model_info(next_id)
            elif staged_queue:
                next_id = staged_queue.pop(0)
                route_target = await self._resolve_model_info(next_id)
            elif active_guests:
                if ui_model_switched and cur_ui_model == host_id:
                    route_target = host_info
                else:
                    addressed_guest = next(
                        (
                            g
                            for g in sorted(active_guests, key=len, reverse=True)
                            if re.search(
                                rf"\b{re.escape(g)}\b", latest_u_raw, re.IGNORECASE
                            )
                        ),
                        "",
                    )
                    if addressed_guest:
                        route_target = await self._resolve_model_info(addressed_guest)

            active_name = route_target.get("name") or host_name
            active_id = route_target.get("id") or host_id
            active_low = active_name.strip().lower()
            is_guest_turn = active_low != host_low

            self._active_speaker[chat_key] = active_name
            if active_guests or is_guest_turn:
                self._pending_mismatch[chat_key] = active_name
            else:
                self._pending_mismatch.pop(chat_key, None)

            body["model"] = active_id

            t_params = route_target.get("params") or {}
            if isinstance(t_params, dict):
                opts = (
                    body.get("options") if isinstance(body.get("options"), dict) else {}
                )
                for pk, pv in t_params.items():
                    if pk == "system" or pv is None:
                        continue
                    if pk not in opts:
                        opts[pk] = pv
                if opts:
                    body["options"] = opts
            self._enforce_repeat_penalty(body)

            other_names = [user_name]
            if host_name and host_low != active_low:
                other_names.append(host_name)
            for g in sorted(active_guests):
                if g.strip().lower() != active_low:
                    other_names.append(g)
            self._other_speakers_map[chat_key] = other_names

            if user_mentions:
                cleaned_u = await self._strip_all_mentions(latest_u_raw)
                if cleaned_u:
                    self._set_text(messages[last_user_idx], cleaned_u)

            win = max(4, int(self.valves.history_window))
            sys_msgs = [
                m for m in messages if isinstance(m, dict) and m.get("role") == "system"
            ]
            convo_msgs = [
                m
                for m in messages
                if isinstance(m, dict) and m.get("role") in ("user", "assistant")
            ]

            recap_block = ""
            if len(convo_msgs) > win:
                split_idx = len(convo_msgs) - win
                older_slice = convo_msgs[:split_idx]
                assts_before = sum(
                    1 for m in older_slice if m.get("role") == "assistant"
                )
                recap_block = self._build_scene_recap(
                    older_slice,
                    asst_speakers[:assts_before],
                    user_name,
                    host_name,
                )
                convo_msgs = convo_msgs[split_idx:]
                asst_speakers = asst_speakers[assts_before:]

            base_sys = (route_target.get("system") or "").strip()
            if not base_sys and not is_guest_turn and sys_msgs:
                base_sys = "\n\n".join(
                    self._extract_text(sm.get("content")).strip()
                    for sm in sys_msgs
                    if self._extract_text(sm.get("content")).strip()
                )

            avail_names = [
                (getattr(pm, "name", None) or "").strip()
                for pm in personas
                if (getattr(pm, "name", None) or "").strip().lower() != host_low
            ]

            if active_guests:
                cast_block = await self._build_cast_block(
                    active_name, host_info, active_guests, user_name
                )
                participants = [user_name, f"{host_name} (host)"] + sorted(
                    active_guests
                )
                rules = [
                    f"You are {active_name}. Respond ONLY in character as {active_name}.",
                    f"Room participants: {', '.join(participants)}.",
                    "Never write dialogue, actions, or speaker prefixes for any other participant.",
                    "Do not prefix your own response with your name.",
                    "Include spoken dialogue or expressive reaction—avoid replying with only a bare stage direction.",
                ]
                if (
                    not is_guest_turn
                    and getattr(self.valves, "allow_host_summon", True)
                    and avail_names
                ):
                    rules.append(
                        f"You may invite another persona into the room by writing @Name (available: {', '.join(avail_names[:24])})."
                    )
                if not is_guest_turn and getattr(
                    self.valves, "allow_host_auto_leave", True
                ):
                    rules.append(
                        "You may dismiss a guest by writing @Name !leave or !leave all."
                    )

                room_header = (
                    f"{cast_block}\n\n[ROOM ORCHESTRATION RULES]\n"
                    + "\n".join(f"- {r}" for r in rules)
                )
                room_sys = (
                    f"{base_sys}\n\n{room_header}".strip() if base_sys else room_header
                )
            else:
                if (
                    not is_guest_turn
                    and getattr(self.valves, "allow_host_summon", True)
                    and avail_names
                ):
                    summon_hint = (
                        f"[ROOM ORCHESTRATION RULES]\n"
                        f"- Private 1-on-1 conversation between {user_name} and {host_name}.\n"
                        f"- You may invite another persona into the room by writing @Name (available: {', '.join(avail_names[:24])})."
                    )
                    room_sys = (
                        f"{base_sys}\n\n{summon_hint}".strip()
                        if base_sys
                        else summon_hint
                    )
                else:
                    room_sys = base_sys

            final_sys = (
                f"{room_sys}\n\n{recap_block}".strip() if recap_block else room_sys
            )

            rebuilt_convo: list[dict] = []
            a_ptr = 0
            for cm in convo_msgs:
                c_role = cm.get("role")
                raw_c = cm.get("content")
                c_txt = self._extract_text(raw_c).strip()
                item = dict(cm)
                if c_role == "user":
                    if active_guests and c_txt:
                        self._set_text(item, f"[{user_name}]: {c_txt}")
                    rebuilt_convo.append(item)
                elif c_role == "assistant":
                    sp_lbl = (
                        asst_speakers[a_ptr]
                        if len(asst_speakers) > a_ptr
                        else host_name
                    )
                    a_ptr += 1
                    clean_a = self._strip_speaker_chrome(c_txt, sp_lbl)
                    if active_guests and clean_a:
                        if self._is_bare_stage_cue(clean_a):
                            clean_a = f"{clean_a} ..."
                        if sp_lbl.strip().lower() == active_low:
                            self._set_text(item, clean_a)
                            rebuilt_convo.append(item)
                        else:
                            rebuilt_convo.append(
                                {"role": "user", "content": f"[{sp_lbl}]: {clean_a}"}
                            )
                    else:
                        if clean_a:
                            self._set_text(item, clean_a)
                        rebuilt_convo.append(item)

            if active_guests:
                other_chars = [
                    n
                    for n in ([host_name] + sorted(active_guests))
                    if n.strip().lower() != active_low
                ]
                others_str = (
                    ", ".join(other_chars) if other_chars else "other characters"
                )
                pronoun_rule = (
                    f" Second-person 'you'/'your' refers EXCLUSIVELY to {user_name}; "
                    f"never address {others_str} as 'you'—refer to {others_str} in third person by name."
                )
                is_first_guest_entry = (
                    is_guest_turn
                    and active_name.strip().lower()
                    not in {s.strip().lower() for s in asst_speakers}
                )
                for i in range(len(rebuilt_convo) - 1, -1, -1):
                    if rebuilt_convo[i].get("role") == "user":
                        cur_u = self._extract_text(rebuilt_convo[i].get("content"))
                        if is_first_guest_entry:
                            speaker_anchor = (
                                f"\n\n*(You, {active_name}, have just joined the room. "
                                f"Respond ONLY in character as {active_name}.{pronoun_rule})*"
                            )
                        else:
                            speaker_anchor = f"\n\n*(Respond ONLY in character as {active_name}.{pronoun_rule})*"
                        if speaker_anchor not in cur_u:
                            self._set_text(
                                rebuilt_convo[i], f"{cur_u}{speaker_anchor}".strip()
                            )
                        break

            if not active_guests:
                rebuilt_convo = self._append_1on1_user_note(
                    rebuilt_convo, host_name, user_name
                )

            assembled: list[dict] = []
            if final_sys:
                assembled.append({"role": "system", "content": final_sys})
            assembled.extend(rebuilt_convo)

            body["messages"] = self._sanitize_for_strict_templates(assembled)

            mode_str = (
                "@MENTION GUEST SCENE" if active_guests else "Private 1-on-1 Mode"
            )
            self._emit_inlet_debug(
                chat_key,
                mode_str,
                host_name,
                active_name,
                active_guests,
                staged_queue,
                body["messages"],
            )
        except Exception as e:
            sys.stderr.write(f"[MentionFilter] Error in inlet: {e}\n")
            sys.stderr.flush()
        return body

    def _extract_persona_bio(self, sys_prompt: str, max_chars: int = 260) -> str:
        """Extract a concise character bio snippet from a persona's system prompt for cast awareness."""
        if not sys_prompt:
            return ""
        cleaned = re.sub(
            r"\[ROOM ORCHESTRATION RULES\][\s\S]*$", "", sys_prompt
        ).strip()
        first_para = next(
            (p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()),
            "",
        )
        first_para = re.sub(r"\s+", " ", first_para).strip()
        if len(first_para) > max_chars:
            first_para = first_para[: max_chars - 3].rstrip() + "..."
        return first_para

    async def _build_cast_block(
        self,
        active_name: str,
        host_info: dict,
        guests: set[str],
        user_name: str,
    ) -> str:
        """Build a compact cast roster without injecting second-person 'You are <Other>' prompts for non-active speakers."""
        participants = [host_info.get("name", "Host")] + sorted(guests)
        lines = [f"- {user_name}: User in the room."]
        seen_low: set[str] = set()
        for pname in participants:
            if not pname or pname.lower() in seen_low:
                continue
            seen_low.add(pname.lower())
            is_host = pname.lower() == (host_info.get("name") or "").lower()
            is_you = pname.lower() == active_name.lower()
            role_tag = " (host)" if is_host else ""
            if is_you:
                info = host_info if is_host else await self._resolve_model_info(pname)
                bio = self._extract_persona_bio(info.get("system") or "")
                if bio:
                    lines.append(f"- {pname}{role_tag} [YOU]: {bio}")
                else:
                    lines.append(
                        f"- {pname}{role_tag} [YOU]: Active speaker in the room."
                    )
            else:
                role_desc = (
                    "Host in the room (do NOT speak or act for them)."
                    if is_host
                    else "Guest in the room (do NOT speak or act for them)."
                )
                lines.append(f"- {pname}{role_tag}: {role_desc}")
        return "[ACTIVE ROOM CAST]\n" + "\n".join(lines)

    def _is_bare_stage_cue(self, text: str) -> bool:
        """Detect replies consisting solely of an italicized stage action with no spoken dialogue."""
        if not text:
            return False
        stripped = self._strip_speaker_chrome(text).strip()
        return bool(re.fullmatch(r"\*[^*]+\*", stripped))

    async def stream(
        self,
        event: dict,
        __user__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
    ) -> dict:
        if not isinstance(event, dict):
            return event
        try:
            chat_key = self._get_chat_key(None, __user__, __metadata__)
            if chat_key in self._passthrough_chats:
                return event

            choices = event.get("choices")
            if not isinstance(choices, list) or not choices:
                return event
            choice = choices[0]
            if not isinstance(choice, dict):
                return event
            delta = choice.get("delta")
            finish_reason = choice.get("finish_reason")
            if not isinstance(delta, dict):
                return event

            if chat_key in self._standalone_notice_sent:
                notice = self._room_notice.get(chat_key, "")
                if chat_key not in self._stream_prefixed:
                    delta["content"] = notice
                    self._stream_prefixed.add(chat_key)
                else:
                    delta["content"] = ""
                return event

            chunk = delta.get("content")
            speaker = self._pending_mismatch.get(chat_key, "")
            notice = self._room_notice.get(chat_key, "")
            others = self._other_speakers_map.get(chat_key, [])

            if isinstance(chunk, str) and chunk:
                if chat_key in self._stream_halted:
                    delta["content"] = ""
                    return event

                buf = self._stream_buffers.get(chat_key, "")
                new_buf = buf + chunk

                if chat_key not in self._stream_prefixed:
                    if len(new_buf) >= 28 or "\n" in new_buf or ":" in new_buf:
                        cleaned_start = self._strip_speaker_chrome(new_buf, speaker)
                        prefix = f"**{speaker}**: " if speaker else ""
                        head_notice = (
                            notice if (notice and notice.endswith("\n\n")) else ""
                        )
                        if head_notice:
                            footer_set = self._stream_footer_sent.setdefault(
                                chat_key, set()
                            )
                            ever_ent = self._ever_entered.setdefault(chat_key, set())
                            for ent_m in re.finditer(
                                r"\*\(([^()]+?)\s+entered the room\)\*", head_notice
                            ):
                                g_ent = ent_m.group(1).strip()
                                footer_set.add(g_ent)
                                ever_ent.add(g_ent)
                        delta["content"] = f"{head_notice}{prefix}{cleaned_start}"
                        self._stream_buffers[chat_key] = cleaned_start
                        self._stream_prefixed.add(chat_key)
                    else:
                        self._stream_buffers[chat_key] = new_buf
                        delta["content"] = ""
                        return event
                else:
                    self._stream_buffers[chat_key] = new_buf

                pat = self._puppet_regex(others)
                cur_buf = self._stream_buffers[chat_key]
                if pat and len(cur_buf) > 12:
                    window_offset = max(0, len(cur_buf) - 260)
                    tail = cur_buf[window_offset:]
                    m_cut = pat.search(tail)
                    if m_cut:
                        cut_pos = window_offset + m_cut.start()
                        if cut_pos > 9:
                            safe_buf = cur_buf[:cut_pos].rstrip()
                            overrun = len(cur_buf) - cut_pos
                            cur_delta = delta.get("content") or ""
                            if overrun > 0 and len(cur_delta) >= overrun:
                                delta["content"] = cur_delta[:-overrun].rstrip()
                            else:
                                delta["content"] = ""
                            self._stream_buffers[chat_key] = safe_buf
                            self._stream_halted.add(chat_key)
                            return event

            if finish_reason is not None and chat_key not in self._stream_prefixed:
                buf = self._stream_buffers.get(chat_key, "")
                cleaned_start = self._strip_speaker_chrome(buf, speaker)
                prefix = f"**{speaker}**: " if speaker else ""
                head_notice = notice if (notice and notice.endswith("\n\n")) else ""
                if head_notice:
                    footer_set = self._stream_footer_sent.setdefault(chat_key, set())
                    ever_ent = self._ever_entered.setdefault(chat_key, set())
                    for ent_m in re.finditer(
                        r"\*\(([^()]+?)\s+entered the room\)\*", head_notice
                    ):
                        g_ent = ent_m.group(1).strip()
                        footer_set.add(g_ent)
                        ever_ent.add(g_ent)
                delta["content"] = f"{head_notice}{prefix}{cleaned_start}"
                self._stream_buffers[chat_key] = cleaned_start
                self._stream_prefixed.add(chat_key)
        except Exception as e:
            if getattr(self.valves, "debug_logging", False):
                sys.stderr.write(f"[MentionFilter] stream error: {e}\n")
                sys.stderr.flush()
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
            halted_buf = self._stream_buffers.get(chat_key, "")
            footer_sent = self._stream_footer_sent.get(chat_key, set())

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
                content = (
                    halted_buf
                    if (was_halted and halted_buf)
                    else self._extract_text(messages[-1].get("content"))
                )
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
                            self._last_turn_speaker[chat_key] = active_sp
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
                            r'\s*(?:@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+){0,3})\s+)?[!/]leave(?:\s+@(?:["\'][^"\']+["\']|[A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+){0,3})|\s+all)?[.!?,`*)]*\s*',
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
                                    if (
                                        guest_name not in ever_entered
                                        and guest_name not in footer_sent
                                    ):
                                        ever_entered.add(guest_name)
                                        room_event_note += (
                                            f"\n\n*({guest_name} entered the room)*"
                                        )

                        prefix = f"**{speaker}**: " if speaker else ""
                        final_out = f"{notice}{prefix}{cleaned}{room_event_note}"
                        self._set_text(messages[-1], final_out)
                        if getattr(self.valves, "debug_logging", False):
                            out_line = (
                                f"[DEBUG_OUTLET] chat={chat_key[:12]} active={active_sp} "
                                f"prefix_sp={speaker!r} halted={was_halted} "
                                f"out_head={re.sub(r'\s+', ' ', final_out)[:180]!r}"
                            )
                            log.warning(out_line)
                            sys.stderr.write(out_line + "\n")
                            sys.stderr.flush()
        except Exception as e:
            sys.stderr.write(f"[MentionFilter] Error in outlet: {e}\n")
            sys.stderr.flush()
        return body

