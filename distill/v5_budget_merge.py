#!/usr/bin/env python3
"""v5 plan step 1 helpers (2026-11-13).

budget PARTS_DIR FULL_TRANSCRIPTS OUT.json   per-part length {pid: chars}: meeting budget from the whole-meeting duration
                                            (RD_LEN_A + RD_LEN_B/h, cap 2200) shared by tokens, floor RD_PART_FLOOR (400)
merge  PARTS_DIR RUN_PARTS RUN_OUT          one summary per meeting: part sections concatenated in order; the 決定 / 待辦
                                            lists of all parts merged at the end by code (dedup, '- 無' dropped)
"""
import json, os, re, sys


def sec(t):
    return sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))


def budget(pdir, tdir, out):
    A, B = int(os.environ.get("RD_LEN_A", 800)), float(os.environ.get("RD_LEN_B", 500)); fl = int(os.environ.get("RD_PART_FLOOR", 400))
    parts = json.load(open(os.path.join(pdir, "parts.json"))); by = {}
    for pid, p in parts.items(): by.setdefault(p["sid"], []).append(pid)
    res = {}; top = {}; mt = [int(x) for x in os.environ["RD_MEET_TOPICS"].split(",")] if os.environ.get("RD_MEET_TOPICS") else None
    for sid, pids in by.items():
        ts = [sec(m) for m in re.findall(r"^\[(\d+(?::\d+)+)\]", open(os.path.join(tdir, sid + ".txt")).read(), re.M)] or [0]
        L = min(int(os.environ.get("RD_LEN_CAP", 2200)), round((A + B * (max(ts) - min(ts)) / 3600) / 100) * 100)
        if mt:   # 2026-11-16 topics of the whole meeting shared by the parts (user: 17 topics for 3 parts is unreadable)
            k = len(pids); lo = max(1, -(-mt[0] // k)); top.update({p: f"{lo},{max(lo, mt[1] // k)}" for p in pids})
        tot = sum(parts[p]["tokens"] for p in pids)
        for p in pids:
            res[p] = max(fl, round(L * parts[p]["tokens"] / tot / 100) * 100)
    json.dump(res, open(out, "w"), indent=1)
    if mt: json.dump(top, open(out.replace("budget_", "topics_"), "w"), indent=1)
    print(f"{len(res)} parts, mean {sum(res.values()) / len(res):.0f} chars")


# 2026-11-24 review r3: '#' required — body sentences starting with 決定… (7/900 r2 outputs) were cut as list headers
HEAD = re.compile(r"^\s*#+\s*(決定|待辦)[^\n]*$", re.M)


def split_lists(prose):
    """body, {'決定': [...], '待辦': [...]}"""
    m = list(HEAD.finditer(prose))
    if not m:
        return prose.strip(), {}
    body = prose[:m[0].start()].strip(); lists = {}
    for j, h in enumerate(m):
        seg = prose[h.end(): m[j + 1].start() if j + 1 < len(m) else len(prose)]
        lists.setdefault(h.group(1), []).extend(l.strip() for l in seg.splitlines() if l.strip().startswith("-") and l.strip() not in ("- 無", "-無"))
    return body, lists


def merge(pdir, rp, ro):
    parts = json.load(open(os.path.join(pdir, "parts.json"))); by = {}
    for pid, p in parts.items(): by.setdefault(p["sid"], []).append((p["i"], pid))
    os.makedirs(ro, exist_ok=True); n = miss = 0
    for sid, lst in by.items():
        bodies, L = [], {"決定": [], "待辦": []}
        for _, pid in sorted(lst):
            f = os.path.join(rp, pid + ".json")
            if not os.path.exists(f): miss += 1; continue
            b, l = split_lists(json.load(open(f)).get("prose", ""))
            bodies.append(b)
            for k in L: L[k] += [x for x in l.get(k, []) if x not in L[k]]
        if not bodies: continue
        prose = "\n\n".join(bodies) + "".join(f"\n\n## {k}\n\n" + ("\n".join(v) if v else "- 無") for k, v in L.items())
        json.dump({"prose": prose, "parts": len(bodies)}, open(os.path.join(ro, sid + ".json"), "w"), ensure_ascii=False); n += 1
    print(f"merged {n} meetings, {miss} missing parts")


if __name__ == "__main__":
    {"budget": budget, "merge": merge}[sys.argv[1]](*sys.argv[2:])
