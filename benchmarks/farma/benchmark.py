"""Run each benchmark in a fresh process. Data generation is separate."""
import argparse
import csv
import ctypes
import json
import os
import sys
import subprocess
import time
from pathlib import Path
import numpy as np
from farma import estimate_farma
from generate import P,Q,KX,KM,WIDTH
from stream_farma import estimate_stream


def peak_mib():
    if sys.platform != 'win32':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform=='darwin' else 1024)
    from ctypes import wintypes as w
    class Counters(ctypes.Structure):
        _fields_ = [('cb',w.DWORD),('pf',w.DWORD),('peak',ctypes.c_size_t),
                    ('remainder',ctypes.c_size_t*7)]
    pm = Counters()
    pm.cb = ctypes.sizeof(pm)
    get = ctypes.windll.kernel32.GetCurrentProcess
    get.restype = w.HANDLE
    fn = ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = [w.HANDLE,ctypes.POINTER(Counters),w.DWORD]
    if not fn(get(),ctypes.byref(pm),pm.cb):
        raise ctypes.WinError()
    return pm.peak/2**20


def worker(path,n,mode,rep,split,chunk):
    before = peak_mib()
    start = time.perf_counter()
    if mode == 'svd':
        z = np.fromfile(path, dtype='<f8', count=n*WIDTH).reshape(n,WIDTH)
        s = estimate_farma(z[:,2:2+P],z[:,1],treatment=z[:,0],
                           mediator=z[:,2+P:],rank_x=KX,rank_m=KM,random_state=split)
    else:
        s = estimate_stream(path,n,P,Q,KX,KM,split,chunk)
    duration = time.perf_counter()-start
    peak = peak_mib()
    print(json.dumps(dict(mode=mode,n=n,rep=rep,split=split,chunk=chunk,p=P,q=Q,kx=KX,km=KM,
                          seconds=duration,peak_mib=peak,pre_peak_mib=before,
                          nde=s.nde,nie=s.nie,te=s.te,theta00=s.theta00,theta10=s.theta10,theta11=s.theta11,
                          python=sys.version.split()[0],numpy=np.__version__,threads=os.getenv('OPENBLAS_NUM_THREADS'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--file',default='synthetic_1140.bin')
    parser.add_argument('--csv',default='timings.csv')
    parser.add_argument('--worker',nargs=3)
    parser.add_argument('--rows',type=int,nargs='+',default=[10000,100000,500000,1000000])
    parser.add_argument('--reps',type=int, default=3)
    parser.add_argument('--svd',action='store_true')
    parser.add_argument('--split',type=int,default=1140)
    parser.add_argument('--chunk',type=int,default=4096)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if args.worker:
        mode,n,rep=args.worker
        worker(args.file,int(n),mode,int(rep),args.split,args.chunk)
    else:
        env=os.environ.copy()
        for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:
            env[name]=str(args.threads)
        if Path(args.file).stat().st_size<max(args.rows)*WIDTH*8:
            raise ValueError('Insufficient rows. Run generate.py first.')
        with open(args.csv,'x',newline='',encoding='utf8') as out:
            writer=None
            for rep in range(1,args.reps+1):
                for n in args.rows:
                    for mode in (['svd','stream'] if n==10000 and args.svd else ['stream']):
                        cmd=[sys.executable, __file__, '--worker',mode,str(n),str(rep),
                             '--file',args.file,'--split',str(args.split),'--chunk',str(args.chunk)]
                        row=json.loads(subprocess.check_output(cmd,text=True,env=env))
                        if writer is None:
                            writer=csv.DictWriter(out,fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        out.flush()
                        print(mode,n,rep,round(row['seconds'],4),round(row['peak_mib'],1),
                              *(round(row[k],6) for k in ('nde','nie','te')),flush=True)
