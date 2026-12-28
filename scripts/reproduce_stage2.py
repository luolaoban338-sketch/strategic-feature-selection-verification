"""Download or reuse inputs, run the matrix, check counts and produce local figures."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--offline",action="store_true")
    a = p.parse_args()
    data,run,out = (f.resolve() for f in (a.data,a.run,a.out))
    if run.exists() or a.workers<1 or any(d.is_relative_to(ROOT) for d in (data,run,out)):
        p.error("Use external paths, a new run directory and a positive worker count.")
    if any(d==run or d.is_relative_to(run) for d in (data,out)):
        p.error("Keep data and figure directories separate from the run directory.")
    cache = run.parent / (run.name+"-cache")
    cache.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,NUMBA_CACHE_DIR=str(cache/"numba"),MPLCONFIGDIR=str(cache/"mpl"),
               TEMP=str(cache),TMP=str(cache),TMPDIR=str(cache))

    def launch(name,*args):
        subprocess.run([sys.executable,"-B","-X","utf8",ROOT/"scripts"/name,*args],
                       cwd=ROOT,env=env,check=True)

    launch("download_data.py","--data-dir",data,*(["--offline"] if a.offline else []))
    launch("run_benchmarks.py","--data",data,"--out",run,"--workers",str(a.workers))
    for name in ("summarize_stage2.py","plot_stage2.py"):
        launch(name,"--run",run,"--out",out)


if __name__=="__main__":
    main()
