"""Run from any directory. Each invocation creates an isolated output directory."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent
SLUGS = dict(zip([198,447,350,94,421,144,146,159,78],
    ['steel+plates+faults','condition+monitoring+of+hydraulic+systems',
     'default+of+credit+card+clients','spambase','aps+failure+at+scania+trucks',
     'statlog+german+credit+data','statlog+landsat+satellite',
     'magic+gamma+telescope','page+blocks+classification']))

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def get_data(folder,cache,offline):
    for line in (folder/'sources.sha256').read_text().splitlines():
        expected,name=line.split()
        path=cache/name
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            num=int(path.stem)
            url=f'https://archive.ics.uci.edu/static/public/{num}/{SLUGS[num]}.zip'
            print('Downloading',url,flush=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                new=Path(tmp)/name
                urlretrieve(url,new)
                if digest(new)!=expected:
                    raise ValueError(f'Unexpected UCI archive hash for {name}')
                new.replace(path)
        if digest(path)!=expected:
            raise ValueError(f'Unexpected archive hash for {path}')
        shutil.copyfile(path,folder/name)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['check','full'],nargs='?',default='check')
    ap.add_argument('--cache',type=Path,default=ROOT/'data-cache')
    ap.add_argument('--offline',action='store_true')
    ap.add_argument('--manuscript',type=Path,help='Optional matching final DOCX for table checks')
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    if args.workers<1 or not __debug__:
        ap.error('Use a positive worker count and enable Python assertions.')
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split(None,1)
        if digest(ROOT/name)!=expected:
            raise ValueError(f'Release checksum mismatch for {name}')
    parent=ROOT/'runs'
    parent.mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix=args.mode+'-',dir=parent))
    print('Output directory',out,flush=True)
    for sub in ['exploration','verification','docs']:
        shutil.copytree(ROOT/sub,out/sub,ignore=shutil.ignore_patterns('__pycache__','*.zip'))
    for path in ROOT.glob('*.py'):
        if path.name!='reproduce.py':
            shutil.copy2(path,out)
    env=dict(os.environ,WORKERS=str(args.workers),OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONOPTIMIZE='')
    def run(name,*extra):
        path=out/(name+'.py')
        print('Running',name,flush=True)
        subprocess.run([sys.executable,str(path),*extra],cwd=path.parent,env=env,check=True)
    if args.mode=='full':
        args.cache.mkdir(parents=True,exist_ok=True)
        for sub in ['exploration','verification']:
            get_data(out/sub,args.cache,args.offline)
            for p in (out/sub).glob('*.csv'):
                if p.name!='refit_audit.csv':
                    p.unlink()
        for name in ['exploration/mechanism','exploration/external','extra',
                     'verification/experiment','verification/phase','verification/loss','verification/pilot']:
            run(name)
    for name in ['exploration/validate','verification/verify','verification/recover',
                 'diagnostics','audit_v2','theory_checks']:
        run(name)
    run('check_tables',*([str(args.manuscript.resolve())] if args.manuscript else []))
    if args.mode=='full':
        import pandas as pd
        for sub in ['exploration','verification']:
            for src in sorted((ROOT/sub).glob('*.csv')):
                if src.name=='refit_audit.csv':
                    continue
                a,b=[pd.read_csv(p,keep_default_na=False) for p in (src,out/sub/src.name)]
                pd.testing.assert_frame_equal(a,b,check_like=True,atol=1e-9,rtol=1e-9)
        print('Refitted CSV outputs matched the supplied results.')
    run('results')
    run('figures')
    print('Checks passed. Outputs in',out)

if __name__=='__main__':
    main()
