"""Turn downloaded CubeCobra deck pages into compact draft JSON + a cardID->oracle map.

Usage: python3 -I extract.py <pages_dir> <cube_json> <out_dir>
"""
import json, os, re, sys, time, urllib.request

pages_dir, cube_json, out_dir = sys.argv[1:4]


def parse(path):
    h = open(path).read()
    i = h.index('window.reactProps = ') + len('window.reactProps = ')
    s = re.sub(r':undefined([,}\]])', r':null\1', h[i:])
    p, _ = json.JSONDecoder().raw_decode(s)
    return p


drafts = []
for f in sorted(os.listdir(pages_dir)):
    try:
        d = parse(os.path.join(pages_dir, f))['draft']
    except Exception as e:  # noqa
        print('skip', f, e)
        continue
    if d.get('type') != 'd' or not d.get('InitialState'):
        print('skip (type/state)', f)
        continue
    drafts.append({
        'id': d['id'],
        'date': d['date'],
        'cards': [c['cardID'] for c in d['cards']],
        'seats': [{
            'bot': bool(s.get('bot')),
            'owner': (s.get('owner') or {}).get('username') if isinstance(s.get('owner'), dict) else s.get('owner'),
            'pickorder': s.get('pickorder') or [],
            'trashorder': s.get('trashorder') or [],
            'cardsPicked': [x for row in (s.get('mainboard') or []) for col in row for x in col]
                           + [x for row in (s.get('sideboard') or []) for col in row for x in col],
        } for s in d['seats']],
        'InitialState': d['InitialState'],
    })
drafts.sort(key=lambda d: d['date'])
print('drafts', len(drafts))

# cardID -> oracle id: cube list first, Scryfall collection API for the rest
cube = json.load(open(cube_json))
id2oracle, id2name = {}, {}
for board in cube['cards'].values():
    for c in board:
        if isinstance(c, dict) and c.get('details'):
            id2oracle[c['cardID']] = c['details']['oracle_id']
            id2name[c['cardID']] = c['details']['name']
missing = sorted({cid for d in drafts for cid in d['cards'] if cid not in id2oracle})
print('cardIDs not in current cube list:', len(missing))
for i in range(0, len(missing), 75):
    body = json.dumps({'identifiers': [{'id': x} for x in missing[i:i + 75]]}).encode()
    req = urllib.request.Request('https://api.scryfall.com/cards/collection', data=body,
                                 headers={'Content-Type': 'application/json', 'User-Agent': 'cube-draft-research/0.1',
                                          'Accept': 'application/json'})
    res = json.load(urllib.request.urlopen(req, timeout=60))
    for c in res['data']:
        oid = c.get('oracle_id') or (c.get('card_faces') or [{}])[0].get('oracle_id')
        id2oracle[c['id']] = oid
        id2name[c['id']] = c['name']
    time.sleep(0.2)
print('unresolved:', len([x for x in missing if x not in id2oracle]))

oracle2name = {id2oracle[k]: v for k, v in id2name.items() if k in id2oracle}
json.dump(drafts, open(os.path.join(out_dir, 'drafts.json'), 'w'))
json.dump({'id2oracle': id2oracle, 'oracle2name': oracle2name}, open(os.path.join(out_dir, 'cardmap.json'), 'w'))
