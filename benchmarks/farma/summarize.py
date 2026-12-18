"""Audit a default run and write the aggregated timing table."""
import csv
from statistics import median
from pathlib import Path

def audit(file="timings.csv"):
    with open(file,newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==15
    keys = ['nde','nie','te','theta00','theta10','theta11']
    discrepancy = 0
    summary=[]
    for mode,n in [('svd',10000)] + [('stream',i) for i in (10000,100000,500000,1000000)]:
        rr = [row for row in rows if row['mode']==mode and int(row['n'])==n]
        assert sorted(int(r['rep']) for r in rr)==[1,2,3]
        seconds=[float(r['seconds']) for r in rr]
        mem=[float(r['peak_mib']) for r in rr]
        assert min(seconds)>0 and min(mem)>0
        for r in rr:
            assert [int(r[k]) for k in ('p','q','kx','km','chunk','split')]==[240,320,3,2,4096,1140]
            assert abs(float(r['nde'])+float(r['nie'])-float(r['te']))<1e-12
            discrepancy=max(discrepancy,max(abs(float(r[k])-float(rr[0][k])) for k in keys))
        summary.append(dict(mode=mode,n=n,median_s=median(seconds),min_s=min(seconds),
            max_s=max(seconds),max_peak_mib=max(mem),nde=float(rr[0]['nde']),
            nie=float(rr[0]['nie']),te=float(rr[0]['te'])))
    assert discrepancy<1e-9
    overlap=[r for r in rows if r['n']=='10000']
    error=max(abs(float(r[k])-float(overlap[0][k])) for r in overlap for k in keys)
    print('Largest 10k absolute discrepancy vs SVD:', error)
    assert error<1e-9
    with open('summary.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(Path('summary.csv').read_text())

if __name__=='__main__':
    audit()
