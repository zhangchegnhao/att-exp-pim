import csv
import json
from datetime import datetime, timezone
from pathlib import Path


def output_dir(prefix, explicit=None):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path(explicit) if explicit else Path("results/expert_microbench") / (prefix+"_"+stamp)
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,allow_nan=False)+"\n")


def write_csv(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(path,"w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def traces(results, directory):
    for name,field in [("event","events"),("buffer","buffers"),("communication","communication")]:
        write_csv(directory/(name+"_trace.csv"),(e for r in results for e in getattr(r,field)))


def result_summary(result):
    return {"experiment_id":result.experiment_id,"status":"PASS","metrics":result.metrics,"config":result.config}
