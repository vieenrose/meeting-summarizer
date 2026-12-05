# Key-fact lists (human-written)

One file per session: `ivod_<IVOD_ID>.json`. These are the coverage ground truth, so they are written
by a person who watched or read the session. Never generate them with the teacher, the judge, or
any model being evaluated — that would score models against their own output.

```json
{
  "session": "ivod_17651",
  "annotator": "initials",
  "source": "watched video | read official 公報 | both",
  "facts": [
    {"id": 1, "type": "DECISION", "fact": "第5條照行政院提案通過", "ts": "40:12"},
    {"id": 2, "type": "ACTION",   "fact": "經濟部須於兩週內提出書面報告", "owner": "經濟部", "ts": "41:03"},
    {"id": 3, "type": "NUMBER",   "fact": "能源局預算刪減1億元", "ts": "1:05:20"},
    {"id": 4, "type": "POSITION", "fact": "某委員反對第3條，主張保留再議", "ts": "22:40"},
    {"id": 5, "type": "OPEN",     "fact": "第3條保留，未達共識", "ts": "55:10"}
  ]
}
```

Guidelines
- 8–15 facts per session; every decision, resolution or 保留 must be listed.
- One checkable claim per fact, in Traditional Chinese, as the meeting actually concluded
  (not as the ASR garbled it).
- `ts` = approximate time in the recording (±1 min is fine); it is used for per-third coverage.
- Types: DECISION, ACTION (with owner), NUMBER (amounts, dates, votes), POSITION (who argued what),
  OPEN (unresolved issues).
- The official 立法院公報 committee record is the best source for decisions; cite it in `source`.
