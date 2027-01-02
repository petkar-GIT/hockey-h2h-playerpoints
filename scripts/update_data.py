from __future__ import annotations

import json
import os
import time
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

HELSINKI = ZoneInfo("Europe/Helsinki")
DATA_DIR = Path("data")
CACHE_PATH = DATA_DIR / "boxscore_cache.json"
LIIGA_HISTORY_PATH = DATA_DIR / "liiga_history.json"
OUTPUT_PATH = DATA_DIR / "today.json"
PICKS_PATH = DATA_DIR / "pick_history.json"

NHL_BASE = "https://" + "api-web." + "nhle.com" + "/v1"
LIIGA_GAMES_URL = os.getenv(
    "LIIGA_GAMES_URL",
    "https://" + "liiga.fi" + "/api/v2/games",
)


SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "hockey-h2h-playerpoints/1.0"})


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    time.sleep(0.3)
    resp = SESSION.get(url, params=params, timeout=20)
    resp.raise_for_status()
    return resp.json()


def parse_toi_seconds(toi: str | None) -> int:
    if not toi or ":" not in toi:
        return 0
    mins, secs = toi.split(":", 1)
    return int(mins) * 60 + int(secs)


def format_toi(seconds: float) -> str:
    whole = int(round(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def nhl_season_code(dt: datetime) -> str:
    start_year = dt.year if dt.month >= 9 else dt.year - 1
    return f"{start_year}{start_year + 1}"

SHOT_TYPE_FACTOR = {
    "tip-in": 1.35,
    "deflected": 1.30,
    "backhand": 1.08,
    "wrist": 1.00,
    "snap": 1.00,
    "slap": 0.82,
    "wraparound": 0.95,
}


def clock_to_sec(clock: str | None) -> int:
    if not clock or ":" not in clock:
        return 0
    mins, secs = clock.split(":", 1)
    return int(mins) * 60 + int(secs)


def fetch_nhl_player_xg(game_id: int) -> dict[str, float]:
    pbp = get_json(f"{NHL_BASE}/gamecenter/{game_id}/play-by-play")
    xg_by_player: dict[str, float] = defaultdict(float)
    prev_shot: tuple[int, int, Any] | None = None

    for ev in pbp.get("plays", list()):
        kind = ev.get("typeDescKey")
        if kind not in ("shot-on-goal", "missed-shot", "goal"):
            continue
        det = ev.get("details", {})
        if "xCoord" not in det or "yCoord" not in det:
            continue
        pid = det.get("scoringPlayerId") if kind == "goal" else det.get("shootingPlayerId")
        if not pid:
            continue

        period = int(ev.get("periodDescriptor", {}).get("number", 0))
        elapsed = clock_to_sec(ev.get("timeInPeriod"))
        team_id = det.get("eventOwnerTeamId")
        is_rebound = (
            prev_shot is not None
            and prev_shot[0] == period
            and prev_shot[2] == team_id
            and 0 <= (elapsed - prev_shot[1]) <= 3
        )
        prev_shot = (period, elapsed, team_id)

        x = float(det["xCoord"])
        y = float(det["yCoord"])
        goal_x = 89.0 if x >= 0 else -89.0
        dist = math.hypot(goal_x - x, y)
        angle = math.degrees(math.atan2(abs(y), max(abs(goal_x - x), 0.1)))

        logit = -0.75 - 0.068 * dist - 0.015 * angle
        prob = 1.0 / (1.0 + math.exp(-logit))
        prob *= SHOT_TYPE_FACTOR.get(det.get("shotType", "wrist"), 1.0)
        if is_rebound:
            prob *= 1.45
        xg_by_player[str(pid)] += min(max(prob, 0.01), 0.65)

    return {k: round(v, 3) for k, v in xg_by_player.items()}


def extract_nhl_boxscore(game_id: int, cache: dict[str, Any]) -> dict[str, Any]:
    key = str(game_id)
    if key in cache:
        return cache[key]

    raw = get_json(f"{NHL_BASE}/gamecenter/{game_id}/boxscore")
    xg_map = fetch_nhl_player_xg(game_id)
    players: dict[str, dict[str, Any]] = {}
    stats_by_team = raw.get("playerByGameStats", {})

    for side in ("homeTeam", "awayTeam"):
        team_abbrev = raw.get(side, {}).get("abbrev", "")
        side_stats = stats_by_team.get(side, {})
        for group in ("forwards", "defense"):
            for p in side_stats.get(group, []):
                pid = str(p["playerId"])
                name_obj = p.get("name", {})
                name = name_obj.get("default", pid) if isinstance(name_obj, dict) else str(name_obj)
                players[pid] = {
                    "player_id": pid,
                    "name": name,
                    "team": team_abbrev,
                    "goals": int(p.get("goals", 0)),
                    "assists": int(p.get("assists", 0)),
                    "points": int(p.get("points", 0)),
                    "sog": int(p.get("sog", 0)),
                    "toi_sec": parse_toi_seconds(p.get("toi")),
                    "xg": xg_map.get(pid, 0.0)
                }

    parsed = {
        "game_id": game_id,
        "date": raw.get("gameDate", ""),
        "home": raw.get("homeTeam", {}).get("abbrev", ""),
        "away": raw.get("awayTeam", {}).get("abbrev", ""),
        "players": players,
    }
    cache[key] = parsed
    return parsed


def summarize_matchup(
    home: str,
    away: str,
    home_last3: list[dict[str, Any]],
    away_last3: list[dict[str, Any]],
    h2h_last3: list[dict[str, Any]],
) -> dict[str, Any]:
    recent: dict[str, dict[str, Any]] = {}
    for team_code, games in ((home, home_last3), (away, away_last3)):
        seen_games: set[str] = set()
        for g in games:
            gid = str(g.get("game_id", ""))
            if gid in seen_games:
                continue
            seen_games.add(gid)
            opp = g["away"] if g["home"] == team_code else g["home"]
            for pid, p in g["players"].items():
                if p["team"] != team_code:
                    continue
                row = recent.setdefault(
                    pid,
                    {
                        "name": p["name"],
                        "team": p["team"],
                        "g": 0,
                        "a": 0,
                        "pts": 0,
                        "sog": 0,
                        "xg": 0.0,
                        "toi_sec": 0,
                        "gp": 0,
                        "log": list(),
                    },
                )
                row["g"] += p["goals"]
                row["a"] += p["assists"]
                row["pts"] += p["points"]
                row["sog"] += p["sog"]
                row["xg"] += float(p.get("xg", p["sog"] * 0.10))
                row["toi_sec"] += p["toi_sec"]
                row["gp"] += 1
                row["log"].append(f"{opp} {p['goals']}+{p['assists']}")




    h2h_totals: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"name": "", "team": "", "g": 0, "a": 0, "pts": 0, "gp": 0}
    )
    for g in h2h_last3:
        for pid, p in g["players"].items():
            row = h2h_totals[pid]
            row["name"] = p["name"]
            row["team"] = p["team"]
            row["g"] += p["goals"]
            row["a"] += p["assists"]
            row["pts"] += p["points"]
            row["gp"] += 1

    hot_players = list()
    for pid, row in recent.items():
        if row["pts"] >= 3:
            h2h = h2h_totals.get(pid, {"g": 0, "a": 0, "pts": 0, "gp": 0})
            gp = row["gp"] or 1
            avg_toi = row["toi_sec"] / gp
            ixg = round(row["xg"], 2)
            pick_score = round(
                (ixg / gp) * 4.5
                + (row["sog"] / gp) * 0.8
                + (avg_toi / 60.0) * 0.30
                + row["pts"] * 0.9
                + h2h["pts"] * 1.1,
                1,
            )
            hot_players.append(
                {
                    "name": row["name"],
                    "team": row["team"],
                    "recent_str": f"{row['g']}+{row['a']}={row['pts']}",
                    "pts": row["pts"],
                    "log": ", ".join(row["log"]),
                    "sog": row["sog"],
                    "est_xg": ixg,
                    "avg_toi": format_toi(avg_toi),
                    "h2h_str": f"{h2h['g']}+{h2h['a']}={h2h['pts']}",
                    "h2h_pts": h2h["pts"],
                    "pick_score": pick_score,
                }
            )

    hot_players.sort(key=lambda x: (x["pick_score"], x["h2h_pts"], x["est_xg"]), reverse=True)
    top_pick = hot_players[0] if hot_players else None
    h2h_leaders = sorted(
        [
            {
                "name": v["name"],
                "team": v["team"],
                "h2h_str": f"{v['g']}+{v['a']}={v['pts']}",
                "pts": v["pts"],
                "gp": v["gp"],
            }
            for v in h2h_totals.values()
            if v["pts"] > 0
        ],
        key=lambda x: (x["pts"], x["gp"]),
        reverse=True,
    )[:5]

    return {
        "hot_players": hot_players,
        "h2h_leaders": h2h_leaders,
        "top_pick": top_pick,
    }

def build_game_ai_pick(matchup: str, league: str, hot_players: list[dict[str, Any]]) -> str:
    if not hot_players:
        return "Ei 3+ pisteen ehdokkaita viimeisessä 3 ottelussa."

    top = hot_players[:3]
    best = top[0]
    fallback = (
        f"Nosto: {best['name']} ({best['team']}) – viim. 3 ottelua {best['recent_str']}, "
        f"ixG {best['est_xg']}, SOG {best['sog']}, jääaika {best['avg_toi']}/o "
        f"ja H2H {best['h2h_str']} (indeksi {best['pick_score']})."
    )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return fallback

    prompt = (
        f"Valitse ottelusta {matchup} ({league}) täsmälleen yksi pelaaja, "
        "jolla on vahvin tilastopohja vähintään yhden tehopisteen tekemiseen. "
        "Kirjoita 1–2 napakkaa lausetta suomeksi perustellen viime pelien pisteillä, "
        "ixG-maaliodottamalla, jääajalla ja H2H-saldoilla. Älä lupaa varmaa osumaa. "
        "Ehdokkaat JSON-muodossa:\n" + json.dumps(top, ensure_ascii=False)
    )
    try:
        url = (
            "https://"
            + "generativelanguage."
            + "googleapis.com"
            + f"/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        )

        resp = SESSION.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=25,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        return text or fallback
    except Exception:
        return fallback


def fetch_nhl_slate(now_hel: datetime, cache: dict[str, Any]) -> list[dict[str, Any]]:
    window_start = now_hel.replace(hour=16, minute=0, second=0, microsecond=0)
    window_end = window_start + timedelta(hours=20)
    query_date = now_hel.strftime("%Y-%m-%d")
    sched = get_json(f"{NHL_BASE}/schedule/{query_date}")

    upcoming = list()
    for day in sched.get("gameWeek", list()):
        for g in day.get("games", list()):
            start_utc = g.get("startTimeUTC")
            if not start_utc:
                continue
            start_hel = datetime.fromisoformat(start_utc.replace("Z", "+00:00")).astimezone(HELSINKI)
            if window_start <= start_hel <= window_end:
                upcoming.append((start_hel, g))

    cur_season = nhl_season_code(now_hel)
    prev_season = nhl_season_code(now_hel - timedelta(days=365))
    team_schedules: dict[str, list[dict[str, Any]]] = {}

    def get_finished_games(team: str) -> list[dict[str, Any]]:
        if team in team_schedules:
            return team_schedules[team]
        by_id: dict[str, dict[str, Any]] = {}
        for s_code in (prev_season, cur_season):
            data = get_json(f"{NHL_BASE}/club-schedule-season/{team}/{s_code}")
            for item in data.get("games", list()):
                if item.get("gameType") == 2 and item.get("gameState") in ("OFF", "FINAL"):
                    by_id[str(item["id"])] = item
        games = sorted(by_id.values(), key=lambda x: x.get("gameDate", ""))
        team_schedules[team] = games
        return games


    results = list()
    for start_hel, g in upcoming:
        home = g["homeTeam"]["abbrev"]
        away = g["awayTeam"]["abbrev"]
        home_games = get_finished_games(home)
        away_games = get_finished_games(away)

        home_last3 = [extract_nhl_boxscore(x["id"], cache) for x in home_games[-3:]]
        away_last3 = [extract_nhl_boxscore(x["id"], cache) for x in away_games[-3:]]
        h2h_ids = [
            x["id"]
            for x in home_games
            if {x["homeTeam"]["abbrev"], x["awayTeam"]["abbrev"]} == {home, away}
        ][-3:]
        h2h_last3 = [extract_nhl_boxscore(gid, cache) for gid in h2h_ids]

        summary = summarize_matchup(home, away, home_last3, away_last3, h2h_last3)
        results.append(
            {
                "league": "NHL",
                "matchup": f"{home} vs {away}",
                "start_hel": start_hel.strftime("%d.%m. klo %H:%M"),
                **summary,
                "ai_pick": build_game_ai_pick(f"{home} vs {away}", "NHL", summary["hot_players"]),
                "game_id": str(g["id"]),
            }
        )
    return results
def fetch_liiga_slate(now_hel: datetime, history: list[dict[str, Any]]) -> dict[str, Any]:
    season_start = now_hel.year +1 if now_hel.month >= 8 else now_hel.year
    try:
        raw_games = get_json(
            LIIGA_GAMES_URL,
            params={"tournament": "runkosarja", "season": season_start},
        )
    except Exception as exc:
        return {"games": list(), "note": f"Liigan rajapintakutsu epäonnistui: {exc}"}

    if not isinstance(raw_games, list):
        return {"games": list(), "note": "Tarkista LIIGA_GAMES_URL-vastauksen rakenne."}

    known_ids = {str(g.get("game_id")) for g in history}
    upcoming = list()
    for g in raw_games:
        start_raw = g.get("start")
        if not start_raw:
            continue
        start_hel = datetime.fromisoformat(start_raw.replace("Z", "+00:00")).astimezone(HELSINKI)
        ended = bool(g.get("ended"))
        home = g.get("homeTeam", {}).get("teamName", "")
        away = g.get("awayTeam", {}).get("teamName", "")
        gid = str(g.get("id", ""))

        if ended and gid and gid not in known_ids:
            detail = get_json(f"{LIIGA_GAMES_URL}/{season_start}/{gid}")
            game_obj = detail.get("game", detail)
            players: dict[str, dict[str, Any]] = {}

            for side_key, team_name in (("homeTeam", home), ("awayTeam", away)):
                side_obj = game_obj.get(side_key, {})
                roster = side_obj.get("players") or detail.get(f"{side_key}Players") or list()
                for p in roster:
                    pid = str(p.get("id", p.get("playerId", "")))
                    if not pid:
                        continue
                    name = (
                        f"{p.get('firstName', '')} {p.get('lastName', '')}".strip()
                        or str(p.get("name", pid))
                    )
                    players[pid] = {
                        "player_id": pid,
                        "name": name,
                        "team": team_name,
                        "goals": 0,
                        "assists": 0,
                        "points": 0,
                        "sog": 0,
                        "toi_sec": 0,
                    }

                for ev in side_obj.get("goalEvents", list()):
                    scorer = str(ev.get("scorerPlayerId", ""))
                    if scorer in players:
                        players[scorer]["goals"] += 1
                    for a_key in ("assistantPlayerIds", "assistPlayerIds"):
                        for apid in ev.get(a_key) or list():
                            ap = str(apid)
                            if ap in players:
                                players[ap]["assists"] += 1
                    for single_a in ("assist1PlayerId", "assist2PlayerId"):
                        ap = str(ev.get(single_a, ""))
                        if ap in players:
                            players[ap]["assists"] += 1

            try:
                st = None
                for url, params in (
                    (f"{LIIGA_GAMES_URL}/{season_start}/{gid}", {"dataType": "stats"}),
                    (f"{LIIGA_GAMES_URL}/{season_start}/{gid}", {"dataType": "playersWithStats"}),
                    (f"{LIIGA_GAMES_URL}/stats/{season_start}/{gid}", None),
                ):
                    try:
                        st = get_json(url, params=params)
                        break
                    except Exception:
                        continue

                if len(history) == 0 and isinstance(st, dict):
                    print(f"LIIGA_STATS_KEYS ({gid}): {list(st.keys())}", flush=True)

                shot_keys = (
                    "shots",
                    "shotsOnGoal",
                    "sog",
                    "shotCount",
                    "shotsOnGoalCount",
                    "shotAttempts",
                )
                toi_keys = (
                    "timeOnIce",
                    "toi",
                    "timeOnIceSeconds",
                    "iceTime",
                    "totalTimeOnIce",
                    "timeOnIceInSeconds",
                    "timeOnIceTotal",
                    "iceTimeTotal",
                    "playingTime",
                    "secondsOnIce",
                    "time",
                )

                def to_seconds(val: Any) -> int:
                    if isinstance(val, str) and ":" in val:
                        return parse_toi_seconds(val)
                    try:
                        return int(round(float(val)))
                    except (TypeError, ValueError):
                        return 0

                def walk_stats(node: Any, current_pid: str = "") -> None:
                    if isinstance(node, list):
                        for item in node:
                            walk_stats(item, current_pid)
                        return
                    if not isinstance(node, dict):
                        return
                    raw_pid = str(node.get("playerId") or node.get("id") or "")
                    pid = raw_pid if raw_pid in players else current_pid
                    if pid in players:
                        for sk in shot_keys:
                            if node.get(sk) is not None and not isinstance(node.get(sk), (dict, list)):
                                players[pid]["sog"] += int(float(node[sk]))
                                break
                        for tk in toi_keys:
                            if node.get(tk) is not None and not isinstance(node.get(tk), (dict, list)):
                                players[pid]["toi_sec"] += to_seconds(node[tk])
                                break
                    for k, v in node.items():
                        next_pid = str(k) if str(k) in players else pid
                        if isinstance(v, (dict, list)):
                            walk_stats(v, next_pid)

                if st is not None:
                    walk_stats(st)
                walk_stats(detail)
            except Exception as exc:
                print(f"Liiga stats-virhe ({gid}): {exc}", flush=True)



            for row_p in players.values():
                row_p["points"] = row_p["goals"] + row_p["assists"]

            history.append(
                {
                    "game_id": gid,
                    "date": start_hel.strftime("%Y-%m-%d"),
                    "home": home,
                    "away": away,
                    "players": players,
                }
            )
            known_ids.add(gid)

        elif not ended and start_hel >= now_hel - timedelta(hours=1):
            upcoming.append((start_hel, home, away, gid))

    if not upcoming:
        return {"games": list(), "note": "Ei tulevia Liiga-otteluita haetussa erässä."}

    upcoming.sort(key=lambda x: x[0])
    next_day = upcoming[0][0].date()
    next_round = [x for x in upcoming if x[0].date() == next_day]
    unique_history = {str(g.get("game_id")): g for g in history if g.get("game_id")}
    history[:] = sorted(unique_history.values(), key=lambda x: x["date"])


    results = list()
    for start_hel, home, away, gid in next_round:
        h_last3 = [g for g in history if home in (g["home"], g["away"])][-3:]
        a_last3 = [g for g in history if away in (g["home"], g["away"])][-3:]
        h2h_last3 = [g for g in history if {g["home"], g["away"]} == {home, away}][-3:]
        summary = summarize_matchup(home, away, h_last3, a_last3, h2h_last3)
        results.append(
            {
                "league": "Liiga",
                "matchup": f"{home} vs {away}",
                "start_hel": start_hel.strftime("%d.%m. klo %H:%M"),
                **summary,
                "ai_pick": build_game_ai_pick(f"{home} vs {away}", "Liiga", summary["hot_players"]),
                "game_id": str(gid),
            }
        )
    return {"games": results, "note": ""}

def update_pick_history(
    history: list[dict[str, Any]],
    nhl_games: list[dict[str, Any]],
    liiga_games: list[dict[str, Any]],
    nhl_cache: dict[str, Any],
    liiga_history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_key = {f"{r['league']}:{r['game_id']}": r for r in history}

    for g in nhl_games + liiga_games:
        pick = g.get("top_pick")
        gid = str(g.get("game_id", ""))
        if not pick or not gid:
            continue
        key = f"{g['league']}:{gid}"
        if key not in by_key:
            by_key[key] = {
                "league": g["league"],
                "game_id": gid,
                "matchup": g["matchup"],
                "start_hel": g["start_hel"],
                "player_id": str(pick.get("player_id", "")),
                "player_name": pick["name"],
                "team": pick["team"],
                "ai_pick": g.get("ai_pick", ""),
                "status": "pending",
                "result_str": "",
            }

    liiga_by_id = {str(x.get("game_id")): x for x in liiga_history}
    for row in by_key.values():
        if row["status"] != "pending":
            continue
        finished = (
            nhl_cache.get(row["game_id"])
            if row["league"] == "NHL"
            else liiga_by_id.get(row["game_id"])
        )
        if not finished:
            continue
        players = finished.get("players", {})
        p = players.get(row["player_id"]) or next(
            (v for v in players.values() if v.get("name") == row["player_name"]),
            None,
        )
        if not p:
            row["status"] = "dnp"
            row["result_str"] = "Ei kokoonpanossa"
        else:
            pts = int(p.get("points", 0))
            row["status"] = "hit" if pts >= 1 else "miss"
            row["result_str"] = f"{p.get('goals', 0)}+{p.get('assists', 0)}={pts}"

    updated = list(by_key.values())
    updated.reverse()
    return updated


def main() -> None:
    now_hel = datetime.now(HELSINKI)
    cache = load_json(CACHE_PATH, {})
    liiga_history = load_json(LIIGA_HISTORY_PATH, list())
    if not isinstance(liiga_history, list):
        liiga_history = list()
    pick_history = load_json(PICKS_PATH, list())
    if not isinstance(pick_history, list):
        pick_history = list()

    nhl_games = fetch_nhl_slate(now_hel, cache)
    liiga_payload = fetch_liiga_slate(now_hel, liiga_history)
    pick_history = update_pick_history(
        pick_history,
        nhl_games,
        liiga_payload["games"],
        cache,
        liiga_history,
    )

    save_json(CACHE_PATH, cache)
    save_json(LIIGA_HISTORY_PATH, liiga_history)
    save_json(PICKS_PATH, pick_history)
    save_json(
        OUTPUT_PATH,
        {
            "updated_at": datetime.now(HELSINKI).strftime("%d.%m.%Y klo %H:%M EET"),
            "nhl": nhl_games,
            "liiga": liiga_payload["games"],
            "liiga_note": liiga_payload["note"],
            "picks": pick_history,
        },
    )



if __name__ == "__main__":
    main()
