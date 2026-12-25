"""Persistent self-learning memory for COC AI Bot.

Combines two proven patterns from Clash Rekt Bot (learn.py / ledger.py) and
Vision-LLM game agents (CRADLE / Reflexion / Voyager):
  1. Episodic Attack Ledger (memory/attacks.jsonl):
     Logs every attack's strategy, enemy Town Hall, stars, damage %, and loot,
     computes Strategy x TH averages, and auto-identifies weak TH matchups to skip.
  2. Spatial & UI Coordinate Memory (memory/village_map.json):
     Tracks verified working click coordinates per screen/label and avoids spots
     that repeatedly triggered stuck-loop recovery.
  3. Semantic Lessons (memory/lessons.json):
     Stores concise lessons distilled by AI self-reflection (or added manually)
     and injects the highest-value guidance into future AI prompts.
  4. Village Management Log (memory/village_events.jsonl):
     Persists resource collections, upgrades, and chores across sessions.
"""

from __future__ import annotations

import datetime
import json
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_DIR = os.path.join(BASE_DIR, "memory")
ATTACKS_FILE = os.path.join(MEMORY_DIR, "attacks.jsonl")
VILLAGE_EVENTS_FILE = os.path.join(MEMORY_DIR, "village_events.jsonl")
VILLAGE_MAP_FILE = os.path.join(MEMORY_DIR, "village_map.json")
LESSONS_FILE = os.path.join(MEMORY_DIR, "lessons.json")


class MemoryStore:
    """Thread-safe local memory persistence and prompt-context generator."""

    def __init__(self, memory_dir: str = MEMORY_DIR):
        self.memory_dir = memory_dir
        self.attacks_file = os.path.join(memory_dir, "attacks.jsonl")
        self.village_events_file = os.path.join(memory_dir, "village_events.jsonl")
        self.village_map_file = os.path.join(memory_dir, "village_map.json")
        self.lessons_file = os.path.join(memory_dir, "lessons.json")
        self._lock = threading.Lock()
        os.makedirs(self.memory_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Low-level JSON / JSONL helpers
    # ------------------------------------------------------------------
    def _append_jsonl(self, path: str, entry: Dict[str, Any]) -> None:
        os.makedirs(self.memory_dir, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _read_jsonl(self, path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        if not os.path.exists(path):
            return []
        rows: List[Dict[str, Any]] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            rows.append(obj)
                    except ValueError:
                        continue
        except OSError:
            return []
        if limit is not None and limit > 0:
            return rows[-limit:]
        return rows

    def _read_json(self, path: str, default: Any) -> Any:
        if not os.path.exists(path):
            return default
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default

    def _write_json(self, path: str, data: Any) -> None:
        os.makedirs(self.memory_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # 1. Episodic Attack Ledger (Clash Rekt Bot learn.py style)
    # ------------------------------------------------------------------
    def record_attack(
        self,
        strategy: str,
        enemy_th: Optional[int],
        stars: int,
        damage_percent: Optional[int],
        offer_gold: Optional[int],
        offer_elixir: Optional[int],
        offer_dark: Optional[int],
        won_gold: Optional[int] = None,
        won_elixir: Optional[int] = None,
        won_dark: Optional[int] = None,
        searches: int = 0,
        actions_summary: str = "",
        observation: str = "",
    ) -> Dict[str, Any]:
        entry = {
            "at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "strategy": strategy or "Unknown",
            "enemy_th": int(enemy_th) if enemy_th else None,
            "stars": max(0, min(3, int(stars))),
            "damage_percent": int(damage_percent) if damage_percent is not None else None,
            "offer_gold": int(offer_gold) if offer_gold is not None else None,
            "offer_elixir": int(offer_elixir) if offer_elixir is not None else None,
            "offer_dark": int(offer_dark) if offer_dark is not None else None,
            "won_gold": int(won_gold) if won_gold is not None else None,
            "won_elixir": int(won_elixir) if won_elixir is not None else None,
            "won_dark": int(won_dark) if won_dark is not None else None,
            "searches": max(0, int(searches)),
            "actions_summary": actions_summary[:300],
            "observation": observation[:240],
        }
        with self._lock:
            self._append_jsonl(self.attacks_file, entry)
        return entry

    def get_attacks(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._lock:
            return self._read_jsonl(self.attacks_file, limit=limit)

    def attack_performance_table(self) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """Aggregate {(strategy, th_label): {n, avg_stars, win_rate, avg_gold, avg_elixir, avg_dark}}."""
        rows = self.get_attacks()
        groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for r in rows:
            strat = str(r.get("strategy") or "Unknown")
            th = r.get("enemy_th")
            th_label = f"TH{th}" if th else "Unknown TH"
            groups.setdefault((strat, th_label), []).append(r)

        table: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for key, items in groups.items():
            n = len(items)
            avg_stars = sum(int(x.get("stars") or 0) for x in items) / n
            wins = sum(1 for x in items if int(x.get("stars") or 0) >= 1)
            gold_vals = [int(x.get("won_gold") or x.get("offer_gold") or 0) for x in items]
            elix_vals = [int(x.get("won_elixir") or x.get("offer_elixir") or 0) for x in items]
            de_vals = [int(x.get("won_dark") or x.get("offer_dark") or 0) for x in items]
            table[key] = {
                "n": n,
                "avg_stars": round(avg_stars, 2),
                "win_rate": round(100.0 * wins / n, 1),
                "avg_gold": int(sum(gold_vals) / n),
                "avg_elixir": int(sum(elix_vals) / n),
                "avg_dark": int(sum(de_vals) / n),
            }
        return table

    def weak_th_matchups(
        self,
        strategy: str,
        min_samples: int = 3,
        min_avg_stars: float = 1.0,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """Return [(th_label, stats)] where this strategy underperforms the star floor."""
        table = self.attack_performance_table()
        weak: List[Tuple[str, Dict[str, Any]]] = []
        for (strat, th_label), st in table.items():
            if strat != strategy or th_label == "Unknown TH":
                continue
            if st["n"] >= max(1, int(min_samples)) and st["avg_stars"] < float(min_avg_stars):
                weak.append((th_label, st))
        weak.sort(key=lambda item: item[1]["avg_stars"])
        return weak

    # ------------------------------------------------------------------
    # 2. Spatial & UI Coordinate Memory (landmarks + avoid list)
    # ------------------------------------------------------------------
    def _load_map_unlocked(self) -> Dict[str, Any]:
        data = self._read_json(self.village_map_file, {})
        if not isinstance(data, dict):
            data = {}
        data.setdefault("landmarks", {})
        data.setdefault("avoid", [])
        return data

    def record_landmark_success(
        self,
        screen: str,
        label: str,
        x_norm: float,
        y_norm: float,
    ) -> None:
        """Remember a verified click coordinate that caused a real screen transition/effect."""
        clean_label = " ".join((label or "").strip().lower().split())[:48]
        clean_screen = (screen or "unknown").strip().lower()
        if not clean_label or clean_screen in ("loading", "unknown"):
            return
        key = f"{clean_screen}:{clean_label}"
        with self._lock:
            data = self._load_map_unlocked()
            lm = data["landmarks"].get(key)
            if isinstance(lm, dict):
                n = int(lm.get("count", 1))
                avg_x = (float(lm.get("x", x_norm)) * n + float(x_norm)) / (n + 1)
                avg_y = (float(lm.get("y", y_norm)) * n + float(y_norm)) / (n + 1)
                data["landmarks"][key] = {
                    "screen": clean_screen,
                    "label": clean_label,
                    "x": round(avg_x, 3),
                    "y": round(avg_y, 3),
                    "count": n + 1,
                    "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                }
            else:
                data["landmarks"][key] = {
                    "screen": clean_screen,
                    "label": clean_label,
                    "x": round(float(x_norm), 3),
                    "y": round(float(y_norm), 3),
                    "count": 1,
                    "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                }
            # Keep top 40 most-used landmarks
            if len(data["landmarks"]) > 40:
                sorted_items = sorted(
                    data["landmarks"].items(),
                    key=lambda kv: int(kv[1].get("count", 0)),
                    reverse=True,
                )[:40]
                data["landmarks"] = dict(sorted_items)
            self._write_json(self.village_map_file, data)

    def record_failed_spot(
        self,
        screen: str,
        x_norm: Optional[float],
        y_norm: Optional[float],
        reason: str = "",
    ) -> None:
        """Remember a coordinate that caused a stuck loop so future cycles avoid it."""
        if x_norm is None or y_norm is None:
            return
        entry = {
            "screen": (screen or "unknown").strip().lower(),
            "x": round(float(x_norm), 3),
            "y": round(float(y_norm), 3),
            "reason": (reason or "stuck")[:80],
            "at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        with self._lock:
            data = self._load_map_unlocked()
            avoid: List[Dict[str, Any]] = data.get("avoid", [])
            # Deduplicate near-identical spots on same screen
            avoid = [
                a
                for a in avoid
                if not (
                    a.get("screen") == entry["screen"]
                    and abs(float(a.get("x", -1)) - entry["x"]) < 0.03
                    and abs(float(a.get("y", -1)) - entry["y"]) < 0.03
                )
            ]
            avoid.append(entry)
            data["avoid"] = avoid[-15:]
            self._write_json(self.village_map_file, data)

    def get_village_map(self) -> Dict[str, Any]:
        with self._lock:
            return self._load_map_unlocked()

    # ------------------------------------------------------------------
    # 3. Semantic Lessons (Reflexion / CRADLE style)
    # ------------------------------------------------------------------
    def add_lesson(self, category: str, text: str, source: str = "ai_reflection") -> Optional[Dict[str, Any]]:
        clean = " ".join((text or "").strip().split())
        if not clean:
            return None
        cat = (category or "general").strip().lower()
        with self._lock:
            lessons = self._read_json(self.lessons_file, [])
            if not isinstance(lessons, list):
                lessons = []
            # Avoid near-duplicate lessons
            lower_clean = clean.lower()
            for existing in lessons:
                if str(existing.get("text", "")).strip().lower() == lower_clean:
                    existing["uses"] = int(existing.get("uses", 1)) + 1
                    existing["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
                    self._write_json(self.lessons_file, lessons)
                    return existing
            entry = {
                "id": int(datetime.datetime.now().timestamp() * 1000),
                "category": cat,
                "text": clean[:220],
                "source": source,
                "uses": 1,
                "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            lessons.append(entry)
            # Retain the 40 most recent/relevant lessons
            if len(lessons) > 40:
                lessons = lessons[-40:]
            self._write_json(self.lessons_file, lessons)
            return entry

    def get_lessons(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._lock:
            lessons = self._read_json(self.lessons_file, [])
            if not isinstance(lessons, list):
                return []
            if limit is not None and limit > 0:
                return lessons[-limit:]
            return lessons

    def delete_lesson(self, lesson_id: int) -> bool:
        with self._lock:
            lessons = self._read_json(self.lessons_file, [])
            if not isinstance(lessons, list):
                return False
            before = len(lessons)
            lessons = [x for x in lessons if int(x.get("id", -1)) != int(lesson_id)]
            if len(lessons) != before:
                self._write_json(self.lessons_file, lessons)
                return True
            return False

    # ------------------------------------------------------------------
    # 4. Village Management Event Log
    # ------------------------------------------------------------------
    def record_village_event(
        self,
        category: str,
        summary: str,
        gold: Optional[int] = None,
        elixir: Optional[int] = None,
        dark_elixir: Optional[int] = None,
        builders_free: Optional[int] = None,
    ) -> Dict[str, Any]:
        entry = {
            "at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "category": category or "village",
            "summary": (summary or "")[:180],
            "gold": gold,
            "elixir": elixir,
            "dark_elixir": dark_elixir,
            "builders_free": builders_free,
        }
        with self._lock:
            self._append_jsonl(self.village_events_file, entry)
        return entry

    def get_village_events(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock:
            return self._read_jsonl(self.village_events_file, limit=limit)

    def clear_all(self) -> None:
        with self._lock:
            for path in (
                self.attacks_file,
                self.village_events_file,
                self.village_map_file,
                self.lessons_file,
            ):
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass

    # ------------------------------------------------------------------
    # Prompt Context & Human Summary Builders
    # ------------------------------------------------------------------
    def build_prompt_context(self, cfg: Dict[str, Any]) -> str:
        """Build a compact self-learned memory block to inject into the AI system prompt."""
        mem_cfg = cfg.get("memory", {})
        if not mem_cfg.get("enabled", True):
            return ""

        atk_cfg = cfg.get("attack", {})
        strategy = str(atk_cfg.get("strategy", "50% Loot Maxxing"))
        min_samples = int(mem_cfg.get("skip_min_samples", 3))
        min_stars = float(mem_cfg.get("skip_min_avg_stars", 1.0))
        max_lessons = max(1, min(25, int(mem_cfg.get("max_lessons_in_prompt", 10))))

        sections: List[str] = []

        # A. Attack performance & learned TH skip list
        table = self.attack_performance_table()
        if table:
            top_rows = sorted(table.items(), key=lambda kv: -kv[1]["n"])[:6]
            perf_lines = [
                f"  - {s} vs {th}: {v['n']} attacks, {v['avg_stars']:.1f}★ avg ({v['win_rate']:.0f}% win), "
                f"{v['avg_gold'] // 1000}k G / {v['avg_elixir'] // 1000}k E"
                for (s, th), v in top_rows
            ]
            sections.append("Attack history summary:\n" + "\n".join(perf_lines))

        if mem_cfg.get("skip_weak_th", True):
            weak = self.weak_th_matchups(strategy, min_samples=min_samples, min_avg_stars=min_stars)
            if weak:
                weak_txt = ", ".join(f"{th} ({st['avg_stars']:.1f}★ over {st['n']} attacks)" for th, st in weak)
                sections.append(
                    f"LEARNED TH SKIP RULE for '{strategy}': Press Next on these weak matchups unless it is an easy dead base: {weak_txt}"
                )

        # B. Verified UI / village landmarks & failed spots
        vmap = self.get_village_map()
        landmarks = sorted(
            vmap.get("landmarks", {}).values(),
            key=lambda x: int(x.get("count", 0)),
            reverse=True,
        )[:8]
        if landmarks:
            lm_lines = [
                f"  - [{lm['screen']}] '{lm['label']}' -> ({lm['x']:.3f}, {lm['y']:.3f}) (verified {lm['count']}x)"
                for lm in landmarks
            ]
            sections.append("Verified UI/village coordinates:\n" + "\n".join(lm_lines))

        avoid = vmap.get("avoid", [])[-5:]
        if avoid:
            av_lines = [
                f"  - [{a['screen']}] AVOID ({a['x']:.3f}, {a['y']:.3f}) — previously stuck ({a['reason']})"
                for a in avoid
            ]
            sections.append("Recently ineffective spots to avoid:\n" + "\n".join(av_lines))

        # C. Learned semantic lessons
        lessons = self.get_lessons(limit=max_lessons)
        if lessons:
            les_lines = [f"  - [{l.get('category', 'general')}] {l.get('text', '')}" for l in lessons]
            sections.append("Self-learned lessons:\n" + "\n".join(les_lines))

        if not sections:
            return ""

        return "\nSELF-LEARNED MEMORY (from your past attacks & village sessions):\n" + "\n".join(sections) + "\n"

    def summary_text(self) -> str:
        """Compact multi-line summary for Discord !memory command and logs."""
        attacks = self.get_attacks()
        lessons = self.get_lessons()
        vmap = self.get_village_map()
        lines = [
            f"Attacks logged: {len(attacks)} | Lessons: {len(lessons)} | "
            f"Landmarks: {len(vmap.get('landmarks', {}))} | Avoid spots: {len(vmap.get('avoid', []))}"
        ]
        table = self.attack_performance_table()
        if table:
            lines.append("\nTop Strategy × TH Stats:")
            for (s, th), v in sorted(table.items(), key=lambda kv: -kv[1]["n"])[:5]:
                lines.append(
                    f"• {s} vs {th}: {v['n']}x | {v['avg_stars']:.1f}★ | {v['avg_gold'] // 1000}k G / {v['avg_elixir'] // 1000}k E"
                )
        if lessons:
            lines.append("\nLatest Lessons:")
            for l in lessons[-5:]:
                lines.append(f"• [{l.get('category', 'general')}] {l.get('text', '')}")
        return "\n".join(lines)
