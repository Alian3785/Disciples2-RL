"""Export an authentic winning holdout episode per faction from the 12-run series."""
from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import export_march as replay
from replay80 import ROOT, cached
import march as arena
import march_map as board
import report80

TARGET = ROOT / "factions-site" / "dist"
SERIES = ROOT / "results" / "autonomous-12-20261228.json"


def export(run, series):
    folder = ROOT / series["run_root"] / run["run"]
    report = report80.summarize(folder)
    if report["weights_sha256"] != run["weights_sha256"] or report["holdout"]["seed"] != run["seed_holdout"]:
        raise ValueError(f"{folder.name} does not match the selected checkpoint")
    (ROOT / "results" / (folder.name + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    replay.FOLDER, replay.RUN = folder, folder.name
    arena.configure_run(folder)
    a = board.ACADEMY
    index = next(i for i in range(32) if cached(folder, "greedy", i)["stats"]["wins"])
    faction = board.FACTION
    extras = dict(hero=a.hero, movement=a.movement, faction=faction, gate=a.hire_gate,
                  branches=a.options, forks={v:k for k,v in a.forks.items()},
                  observations=arena.OBSERVATIONS, series=series["factions"][faction],
                  launch={k:run[k] for k in ("seed","first80","first90","elapsed","pct",
                      "ppo_wall_mps","ppo_mps","route_s","ppo_seconds","selection_seconds",
                      "others_seconds","cpu_candidates","start_policy_pct","cpu_score_pct")})
    dest=TARGET / (faction+".js")
    replay.collect(index,output=dest,extra=extras)
    record = dest.read_text(encoding="utf-8").removeprefix("window.FRONTIER=")
    data=json.loads(record.removesuffix(";\n"))
    dest.write_text(f"window.CAMPAIGNS ??= {{}};\nwindow.CAMPAIGNS.{faction} = "+record,
                    encoding="utf-8")
    boss=data["events"][data["boss"]["start"]]
    print(faction,index+1,boss[3],boss[7],len(data["boss"]["rounds"]),
          [board.UNITS[k].name for k in boss[12]],data["boss"]["damage"])


def portable():
    """Make a standalone copy for local playback without a web server."""
    html=(TARGET / "index.html").read_text(encoding="utf-8")
    css=(TARGET / "style.css").read_text(encoding="utf-8")
    for image in TARGET.glob("*.webp"):
        encoded=base64.b64encode(image.read_bytes()).decode("ascii")
        css=css.replace(image.name,"data:image/webp;base64,"+encoded)
    html=html.replace('<link rel="stylesheet" href="style.css">',"<style>"+css+"</style>")
    for path in TARGET.glob("*.js"):
        html=html.replace(f'<script src="{path.name}"></script>',
                          "<script>"+path.read_text(encoding="utf-8")+"</script>")
    if '<script src=' in html or '.webp' in html or 'href="style.css"' in html:
        raise ValueError("Unresolved external files in offline copy")
    (ROOT / "results" / "mizrael-four-campaigns.html").write_text(html,encoding="utf-8")


if __name__ == "__main__":
    series = json.loads(SERIES.read_text(encoding="utf-8"))
    TARGET.mkdir(parents=True,exist_ok=True)
    for faction in series["factions"]:
        run = max((r for r in series["runs"] if r["faction"]==faction),key=lambda r:r["pct"][0])
        if len(sys.argv)>1:
            if faction in sys.argv[1:]:
                export(run,series)
        else:
            # Keep the simulation state and cached CUDA tables distinct.
            subprocess.run([sys.executable,"-B",str(Path(__file__)),faction],check=True)
    if len(sys.argv)==1:
        portable()
