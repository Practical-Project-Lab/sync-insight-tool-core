"""Decision <-> file links (no LLM). Rebuilt from scratch on every run (cheap).

source (weight)
  edit_after   (4)  file edited (Edit/Write/...) in the decision's episode AFTER the decision message
  edit_episode (4)  file edited anywhere in the decision's episode
  decision     (3)  file named in the decision sentence or its reason
  quote        (2)  file named in the verbatim quote
  window       (1)  file named in the surrounding messages (seq-8 .. seq+4) -- a mention, not proof of an edit
Edits come from the episode store (modifications table), so both stores must be built from the same transcripts.
"""
import re

EXT = r'cs|py|ts|tsx|js|jsx|mjs|go|rs|java|kt|rb|php|c|cc|cpp|h|hpp|swift|md|json|yaml|yml|toml|sln|csproj|props|tex|sql|sh|html|css|scss|ipynb|txt|lock|cfg|ini'
PAT = re.compile(r'(?<![\w/.\-])((?:[\w.\-]+/)*[\w\-][\w.\-]*\.(?:' + EXT + r'))\b')
SKIP = {'e.g', 'i.e'}

def files(text):
    out = set()
    for m in PAT.findall(text or ''):
        f = m.strip('./')
        if f.lower() in SKIP or re.fullmatch(r'[\d.]+', f.split('.')[0]): continue
        out.add(f)
    return out

def build(con, econ=None):
    con.execute('DELETE FROM decision_files')
    rows = con.execute("SELECT decision_id, decision, coalesce(reason,''), coalesce(quote,''), session_id, msg_seq, decided_at FROM decisions WHERE coalesce(status,'')<>'abandoned'").fetchall()
    ins = []
    for did, d, r, q, sid, seq, at in rows:
        seen = {}
        if econ is not None and at:
            ep = econ.execute('SELECT episode_id FROM episodes WHERE session_id=? AND t_start<=? ORDER BY t_start DESC LIMIT 1', (sid, at)).fetchone()
            if ep:
                mods = econ.execute("SELECT ts, file FROM modifications WHERE episode_id=? AND kind IN ('edit','write') AND outcome='applied' AND file IS NOT NULL ORDER BY idx", ep).fetchall()
                for k, (ts, f) in enumerate([m for m in mods if (m[0] or '') >= at]): seen.setdefault(f, ('edit_after', 4, k))
                for k, (ts, f) in enumerate(mods): seen.setdefault(f, ('edit_episode', 4, k))
        for f in files(d + ' ' + r): seen.setdefault(f, ('decision', 3, 0))
        for f in files(q): seen.setdefault(f, ('quote', 2, 0))
        if seq is not None:
            dist = {}
            for s_, c in con.execute('SELECT seq, content FROM messages WHERE session_id=? AND seq BETWEEN ? AND ?', (sid, seq - 8, seq + 4)):
                for f in files(c): dist[f] = min(dist.get(f, 99), abs(s_ - seq))
            for f, k in dist.items(): seen.setdefault(f, ('window', 1, k))
        ins += [(did, f, f.split('/')[-1].lower(), s, w, k) for f, (s, w, k) in seen.items()]
    con.executemany('INSERT INTO decision_files VALUES (?,?,?,?,?,?)', ins)
    con.commit()
    by = {}
    for x in ins: by[x[3]] = by.get(x[3], 0) + 1
    return {'links': len(ins), 'by_source': by}
