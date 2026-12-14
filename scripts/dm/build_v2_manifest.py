import json

val = json.load(open('reports/dm/obsidian_dm_v2_validation.json'))
pack = json.load(open('reports/dm/obsidian_dm_v2_pack.json'))['maps']
passed = val['passed']
static = [m for m in passed if pack[m]['doors'] == 0 and pack[m]['lifts'] == 0]
rest = sorted([m for m in passed if m not in static],
              key=lambda m: (pack[m]['lifts'], pack[m]['doors'], m))
primary = sorted(static + rest[:8 - len(static)])
reserve = sorted(set(passed) - set(primary))
table = {m: dict(doors=pack[m]['doors'], lifts=pack[m]['lifts'],
                static=(pack[m]['doors'] == 0 and pack[m]['lifts'] == 0),
                teacher=val['maps'].get(m, {}).get('metrics')) for m in sorted(pack)}
man = dict(pwad='data/dm/obsidian_dm_v2.wad', generator='OBSIDIAN 21 (2025.12.26)',
           generated='2026-12-14',
           maps=dict(ood_primary=primary, reserve_vault=reserve),
           passed=len(passed), total=30,
           filter=dict(mode='teacher', stuck_share_max=0.05, matches=2, seed_base=72000,
                       length_min=900, bot_best_min=1, damage_min_exclusive=0),
           selection='primary: doors==0&lifts==0 first, then lifts==0 lowest doors; reserve vault untouched',
           per_map=table,
           excluded=dict(failed=['MAP22', 'MAP30'], final_exam_name_clash=['MAP02', 'MAP05']))
json.dump(man, open('configs/dm/obsidian_dm_v2.json', 'w'), indent=1)
print('primary', primary)
print('static doors=lifts=0:', static)
print('reserve', reserve)
for m in primary:
    t = val['maps'][m]['metrics']
    print(m, 'doors', pack[m]['doors'], 'lifts', pack[m]['lifts'],
          'teacher_frags', t['frags'], 'stuck', t['stuck_share'], 'len', t['length'])
