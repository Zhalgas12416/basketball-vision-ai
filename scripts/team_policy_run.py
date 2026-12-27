"""Apply a locally selected team and role policy to existing native tracks."""
import argparse
import json
from pathlib import Path

from evaluation.team_generalization import parquet
from identification.team_policy import apply_policy
from scripts.team_data import sources, load_rows
from scripts.team_run import export


def run(manifest,policy_file,out,tracks=None):
    cfg=json.loads(policy_file.read_text())
    clips=sources(manifest)
    rows,_=load_rows(clips,[("adaptive","hsv"),("skin","hsv")],tracks=tracks)
    predictions = apply_policy(
        rows, clips, cfg["policy"], cfg.get("role_model"),
        assignment_role_gate=cfg.get("assignment_role_gate"), referee_guard=cfg.get("referee_guard"),
        detector_referee_guard=cfg.get("detector_referee_guard"),
    )
    timeline=[{k:v for k,v in r.items() if k not in ("vectors","baseline")}
              for r in predictions]
    if not timeline:
        raise ValueError("No player observations")
    out.mkdir(parents=True,exist_ok=False)
    export(out/"team_timeline.csv",timeline)
    parquet(out/"team_timeline.parquet",timeline)
    return len(timeline)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--tracks",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    print(run(a.manifest,a.policy,a.out,a.tracks))
