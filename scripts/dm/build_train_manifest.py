import json

v1 = json.load(open('configs/dm/obsidian_dm_v1.json'))
packs = [dict(pwad=v1['pwad'], maps=v1['maps']['train'], prefix='obs')]
static_cnt = {}
for seed in ('20261215', '20261216', '20261217'):
    val = json.load(open(f'reports/dm/obsidian_dm_{seed}_validation.json'))
    pack = json.load(open(f'reports/dm/obsidian_dm_{seed}_pack.json'))['maps']
    passed = val['passed']
    static_cnt[seed] = sum(1 for m in passed if pack[m]['doors'] == 0 and pack[m]['lifts'] == 0)
    packs.append(dict(pwad=f'data/dm/obsidian_dm_{seed}.wad', maps=passed, prefix=seed[-2:] if False else 'obs' + seed[-3:]))
out = dict(purpose='train-only maps for BC/DAgger/PPO (V7 scaling plan §4.1); gates locked separately',
           packs=packs, total_train_maps=sum(len(p['maps']) for p in packs),
           gates_locked=dict(v2_primary=json.load(open('configs/dm/obsidian_dm_v2.json'))['maps']['ood_primary'],
                             v2_reserve=json.load(open('configs/dm/obsidian_dm_v2.json'))['maps']['reserve_vault']),
           static_doors0_lifts0_new_packs=static_cnt)
json.dump(out, open('configs/dm/train_packs.json', 'w'), indent=1)
print('packs:', [(p['prefix'], len(p['maps'])) for p in packs], 'total', out['total_train_maps'])
print('static (doors=lifts=0) new packs:', static_cnt)
