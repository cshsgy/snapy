"""Collect Jiheng's pasted gate 6 check record ("Record part N of 7", pieces like 3a/3b) and the 490-value list ("Values part N of 5")
from a saved read_thread dump of ROUND-2, undo Slack's display changes (auto-links <http://x|x> -> x, HTML escapes), rejoin the code blocks in
part order with one trailing newline per line, write record.md / values.md and print the SHA-256 and the parts found.
Usage: python3 -I collect.py <dump.json> <outdir>"""
import sys, re, json, hashlib, os
dump, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
j = json.load(open(dump)); msgs = j.get('messages') or []
msgs = sorted([m for m in msgs if m.get('user') == 'U08P0CHTQPK' and float(m.get('ts', 0)) >= 1798127591], key=lambda m: float(m['ts']))
def unslack(s):
    s = re.sub(r'<https?://[^|>]+\|([^>]+)>', r'\1', s)          # auto-links keep the shown name
    s = re.sub(r'<(https?://[^>]+)>', r'\1', s)
    return s.replace('&gt;', '>').replace('&lt;', '<').replace('&amp;', '&')
def key(label):   # "3a" -> (3, 'a'), "2" -> (2, '')
    m = re.match(r'(\d+)([ab]?)', label); return (int(m.group(1)), m.group(2))
parts = {'record': {}, 'values': {}}
cur = None   # (kind, label) of the part whose code block may continue in the next message
for m in msgs:
    t = m.get('text') or ''
    heads = list(re.finditer(r'\*(Record|Values) part (\d+[ab]?) of (\d+)\*', t))
    blocks = re.findall(r'```(.*?)```', t, flags=re.S)
    if heads:
        for i, h in enumerate(heads):
            kind = h.group(1).lower(); label = h.group(2)
            # the code block that follows this heading (by position)
            seg = t[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(t)]
            b = re.findall(r'```(.*?)```', seg, flags=re.S)
            if b: parts[kind].setdefault(label, []).append(unslack(b[0])); cur = (kind, label)
            elif '```' in seg:   # block opened but the message was split: take the text after the fence
                parts[kind].setdefault(label, []).append(unslack(seg.split('```', 1)[1])); cur = (kind, label)
    elif cur and t.strip():
        # continuation message of a split part: text up to the closing fence (or the whole text if no fence)
        body = t.split('```', 1)[0] if '```' in t else t
        if re.match(r'^\s*\|', body) or re.match(r'^\s*[#\-|]', body):   # looks like table/markdown continuation
            parts[cur[0]][cur[1]].append(unslack(body)); 
        cur = None
def join(kind):
    labs = sorted(parts[kind], key=key); text = ''
    for l in labs:
        pieces = [x.rstrip('\n') for x in parts[kind][l]]   # a split part continues on a new line
        s = '\n'.join(pieces)
        s = s.lstrip('\n'); s = s.rstrip('\n') + '\n'
        text += s
    return labs, text
for kind, fn in (('record', 'record.md'), ('values', 'values.md')):
    labs, text = join(kind)
    open(os.path.join(out, fn), 'w').write(text)
    print(f"{kind}: parts found {labs}; {len(text)} bytes; sha256 {hashlib.sha256(text.encode()).hexdigest()}")
