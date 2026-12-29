"""C2BA: read-only ceilings for cached, post-threshold specialist proposals.

Oracle analysis, not a detector, not a threshold sweep, not a new holdout.
"""
from collections import Counter
import json
import math
from pathlib import Path
from evaluation import c2av as av, c2ax as ax, c2aw as aw, c2ay as ay, c2au as au


def ceiling(refs, boxes):
    """Maximum cardinality one-to-one matching at the existing 0.5 IoU."""
    assigned = {}
    def augment(j, seen):
        for k, box in enumerate(boxes):
            if k in seen or au.iou(refs[j], box) < .5:
                continue
            seen.add(k)
            if k not in assigned or augment(assigned[k], seen):
                assigned[k] = j
                return True
        return False
    return sum(augment(j, set()) for j in range(len(refs)))


def center(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


def indoors(box, region):
    l,t,r,b = box
    x,y,right,_ = region
    if (x > 0 and l <= 6) or (right < ay.WIDTH and r >= 1274):
        return None
    return [l+x,t+y,r+x,b+y]


def audit(rows, refs, regions, mapper, merger):
    counts = Counter()
    for n, tiles in rows:
        g = refs[n][10][1]
        p = [v[1] for j,v in refs[n].items() if j != 10]
        allball,keepball,allplayer,keepplayer = [],[],[],[]
        for region,tile in zip(regions,tiles,strict=True):
            x,y,_,_ = region
            for lab,b,_ in tile:
                if lab not in ('player','basketball'):
                    continue
                original = [b[0]+x,b[1]+y,b[2]+x,b[3]+y]
                mapped = mapper(b,region)
                a,k = (allball,keepball) if lab == 'basketball' else (allplayer,keepplayer)
                a.append(original)
                if mapped is not None:
                    k.append(mapped)
        winner = merger(tiles,'basketball')
        def hit(boxes):
            return any(math.dist(center(b),center(g)) <= 16 for b in boxes)
        counts['ball_before_seam'] += hit(allball)
        counts['ball_after_seam'] += hit(keepball)
        counts['ball_winner'] += hit([b for b,_ in winner])
        counts['ball_any_emission'] += bool(keepball)
        counts['player_pre_seam_max'] += ceiling(p,allplayer)
        counts['player_post_seam_max'] += ceiling(p,keepplayer)
        final = [b for b,_ in merger(tiles,'player')]
        counts['player_post_nms_max'] += ceiling(p,final)
        counts['player_final_boxes'] += len(final)
        counts['refs'] += len(p)
    return dict(counts)


def main():
    root = Path('../c2ax/runs/c2ax'); source = Path('../c2av/runs/c2av')
    av.check(av.digest(root/'predictions.json') == 'c677d22f789d2fbbc86a80b4c1427d191c47d4d7a3200769d1e97a8c469a5bfc', 'Outdoor cache pin')
    for f,h in av.PINS.items():
        av.check(av.digest(source/f) == h,'Outdoor source pin')
    refs = av.truth((source/'roles.csv.download').read_text(),(source/'gt_gt.txt.download').read_text())
    rows = json.loads((root/'predictions.json').read_text())['rows']
    av.check(tuple(n for n,_ in rows) == ax.IDS,'Outdoor sample pin')
    outdoor = audit(rows,refs,aw.REGIONS,aw.map_box,aw.combine)
    root = Path('../c2ay/runs/c2ay')
    av.check(av.digest(root/'specialist.json') == '459c372d8d100b8d9f4dbf8c8e078c7d5f6fcc05e753d0f8db9b5d83e1509e6f','Indoor cache pin')
    for f,h in ay.PINS.items():
        av.check(av.digest(root/f) == h,'Indoor source pin')
    refs = ay.parse_roles((root/'roles.csv').read_text())
    rows = [(n,r) for n,_,_,r in json.loads((root/'specialist.json').read_text())['rows']]
    av.check(tuple(n for n,_ in rows) == ay.IDS,'Indoor sample pin')
    indoor = audit(rows,refs,ay.REGIONS,indoors,ay.merge)
    print(json.dumps(dict(outdoor=outdoor,indoor=indoor),sort_keys=True))


if __name__ == '__main__':
    main()
