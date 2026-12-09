"""Card traits for every oracle in the examples: rarity (cube override, else printing), colors, mana value, type, text.
Usage: python3 -I features.py <cube_json> <data_dir>"""
import json, sys, time, urllib.request
cube_json, data_dir = sys.argv[1:3]
cube = json.load(open(cube_json))
ex = json.load(open(f'{data_dir}/examples.json'))
cm = json.load(open(f'{data_dir}/cardmap.json'))
need = {o for e in ex for o in e['pack'] + e['pool'] + [e['pick']]}
feat = {}
for board in ('mainboard', 'maybeboard'):
    for c in cube['cards'].get(board, []):
        d = c['details']; o = d['oracle_id']
        if o in feat and board == 'maybeboard':
            continue
        feat[o] = dict(name=d['name'], rarity=c.get('rarity') or d.get('rarity'), colors=c.get('colors') if c.get('colors') is not None else d.get('colors', []),
                       cmc=c.get('cmc') if c.get('cmc') is not None else d.get('cmc'), type=c.get('type_line') or d.get('type'),
                       text=d.get('oracle_text', ''), keywords=d.get('keywords', []), in_current_cube=(board == 'mainboard'))
missing_oracles = need - feat.keys()
# resolve via the drafted printing's cardID
ids = [cid for cid, o in cm['id2oracle'].items() if o in missing_oracles]
for i in range(0, len(ids), 75):
    body = json.dumps({'identifiers': [{'id': x} for x in ids[i:i + 75]]}).encode()
    req = urllib.request.Request('https://api.scryfall.com/cards/collection', data=body,
                                 headers={'Content-Type': 'application/json', 'User-Agent': 'cube-draft-research/0.1', 'Accept': 'application/json'})
    for c in json.load(urllib.request.urlopen(req, timeout=60))['data']:
        o = c.get('oracle_id') or c['card_faces'][0]['oracle_id']
        if o in feat:
            continue
        feat[o] = dict(name=c['name'], rarity=c['rarity'], colors=c.get('colors', c.get('card_faces', [{}])[0].get('colors', [])), cmc=c.get('cmc'),
                       type=c.get('type_line'), text=c.get('oracle_text', ''), keywords=c.get('keywords', []), in_current_cube=False)
    time.sleep(0.2)
print('cards needed', len(need), 'with features', len(need & feat.keys()), 'not in current cube', sum(1 for o in need if o in feat and not feat[o]['in_current_cube']))
from collections import Counter
print(Counter(feat[o]['rarity'] for o in need if o in feat))
json.dump({o: feat[o] for o in need if o in feat}, open(f'{data_dir}/card_features.json', 'w'))
