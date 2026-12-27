#!/usr/bin/env python3
"""Run controlled 37-image pipeline comparisons; one module changes per run."""
import argparse, json, subprocess, sys, time
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1]
SCRIPT = EVIDENCE / "scripts" / "evaluate_pipeline.py"
CONFIG = EVIDENCE / "configs"
OUT = EVIDENCE / "outputs"
GROUPS = {
    "B": [
        "B_CBM_weight_0p4","B_CBM_weight_0p8",
        "B_CBM_offset_0p2","B_CBM_offset_0p4",
        "B_CBM_no_rescue","B_fixed_window50",
    ],
    "C": [
        "C_fixed_peak","C_smooth_075_d7","C_smooth_125_d7",
        "C_hmaxima","C_adaptive_nms","C_multiscale_log","C_adaptive_policy",
    ],
    "D": [
        "D_watershed","D_K5","D_Space","D_K5_Path","D_SpacePath","D_K5_SpacePath",
    ],
    "E": [
        "E_none","E_static_merge140_remove70","E_density_gain",
    ],
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', choices=list(GROUPS), default=list(GROUPS))
    ap.add_argument('--output-root', default=str(OUT))
    args = ap.parse_args()
    output_root = Path(args.output_root)
    log=[]
    for group in args.groups:
        names = GROUPS[group]
        for name in names:
            cfg=CONFIG/f"{name}.json"
            if not cfg.exists():
                raise FileNotFoundError(cfg)
            out=output_root/group/name
            cmd=[sys.executable,str(SCRIPT),"--config",str(cfg),"--output",str(out)]
            start=time.time()
            result=subprocess.run(cmd,capture_output=True,text=True)
            elapsed=time.time()-start
            entry={"group":group,"name":name,"returncode":result.returncode,
                   "seconds":round(elapsed,2),"stdout":result.stdout.strip(),
                   "stderr":result.stderr[-3000:]}
            log.append(entry)
            print(f"[{group}] {name}: rc={result.returncode}, {elapsed:.1f}s",flush=True)
            if result.returncode:
                (EVIDENCE/"outputs"/"pipeline_matrix_failed.json").write_text(
                    json.dumps(log,indent=2,ensure_ascii=False),encoding="utf-8")
                print(result.stderr,file=sys.stderr)
                raise SystemExit(result.returncode)
    (OUT/"pipeline_matrix_log.json").write_text(
        json.dumps(log,indent=2,ensure_ascii=False),encoding="utf-8")
    print("Completed",sum(len(v) for v in GROUPS.values()),"37-image controlled runs.")

if __name__=="__main__":
    main()
