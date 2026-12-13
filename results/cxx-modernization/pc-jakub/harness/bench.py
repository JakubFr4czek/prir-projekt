from pathlib import Path
from datetime import datetime,timezone
import csv,os,sys,subprocess,hashlib,statistics,time,math,json,shutil
from live import launch
import padded
root=Path.cwd()
e=root/'evidence'
prior=root.parent/'2026-11-24-act-as-the-test-sub-43c14ef8'
frames=prior/'frames';refs=prior/'reference'
os.environ['PATH']=str(root/'opencv/build/x64/vc16/bin')+os.pathsep+str(root.parent/'2026-11-24-act-as-the-test-sub-06b639e8/cuda/bin')+os.pathsep+os.environ['PATH']
cases={'overwrite':['sync','slot2','diag-sync','diag-slot2'],'jthread':['eof','quit'],'span':['pgm','padded'],'mdspan':['cpu'],'f3-r3':['sync','slot1','slot2','generic2'],'combined':['sync','slot1','slot2','generic2','cpu','pgm','padded','eof','quit','diag-sync','diag-slot2']}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def append(path,row):
    new=not path.exists()
    with path.open('a',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,row,lineterminator='\n')
        if new:w.writeheader()
        w.writerow(row)
def run(candidate,case,build,pair,pos,audit=False):
    key=f'{candidate}-{case}-{pair}-{build}'
    folder=e/key
    if folder.exists() and (folder/'result.json').exists():return
    folder.mkdir(exist_ok=True)
    cmd=[]
    met={}
    ref=root/'radius2' if case=='generic2' else refs
    raws=folder/'frames.csv'
    assert not raws.exists(),folder
    live=case in ('eof','quit')
    pgm=case=='pgm'
    diag=case.startswith('diag-')
    timed=case.removeprefix('diag-')
    seq=timed=='cpu'
    sync=timed=='sync'
    wallstart=datetime.now(timezone.utc).isoformat()
    if case=='padded':
        cmd,out,met=padded.run(root,folder,build,frames)
    elif live:
        cmd=[str(root/f'b-{build}'/'pipeline_live.exe'),'--file',str(root/'fixture.avi'),'--engine','seq']
        out,met=launch(cmd,case=='quit')
    else:
        exe='pipeline' if pgm or seq or sync else 'pipeline_cuda'
        if diag:exe='diag_'+exe
        cmd=[str(root/f'b-{build}'/(exe+'.exe')),'--input',str(frames)]
        if pgm:
            output=folder/'frames'
            cmd+=['--dump-frames',str(output)]
        else:
            warm=0 if audit else 20
            cmd+=['--reference',str(ref),'--sigma','1','--radius','2' if case=='generic2' else '3','--threshold','100','--hz','0','--warmup',str(warm),'--frames',str(120-warm),'--csv',str(raws),'--run-id',key]
            if not seq:cmd+=['--variant','F3']
            if sync or seq:cmd+=['--engine','seq' if seq else 'cuda']
            else:cmd+=['--slots','1' if timed=='slot1' else '2','--tile','32x16']
            if audit:
                output=folder/'masks'
                cmd+=['--output',str(output)]
        start=time.perf_counter()
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180,env=dict(os.environ,PRIR_PHASE_FILE=str(folder/'phase.txt')))
        met['wall_ms']=(time.perf_counter()-start)*1000
        out=p.stdout
        (folder/'out.log').write_bytes(out)
        assert p.returncode==0,(key,p.returncode,out[-1024:])
        if pgm or audit:
            orig=frames if pgm else ref
            files=sorted(output.glob('*.pgm'))
            expected=sorted(orig.glob('*.pgm'))
            assert len(files)==len(expected)==120
            for obj,reference in zip(files,expected,strict=True):
                assert obj.name==reference.name and sha(obj)==sha(reference),(key,obj)
            for obj in files:obj.unlink()
            output.rmdir()
            met['files_sha_verified']=len(files)
        if not pgm:
            with raws.open(newline='') as f:rows=list(csv.DictReader(f))
            assert len(rows)==120
            for i,r in enumerate(rows):
                assert (r['run_id'],int(r['frame_id']),int(r['warmup']),int(r['diff_pixels']),int(r['dropped']))==(key,i,int(i<warm),0,0)
                assert (r['width'],r['height'],r['threshold'],r['sigma'],r['radius'],r['hz'])==('1920','1080','100','1','2' if case=='generic2' else '3','0')
                assert r['engine']==('seq' if seq else 'cuda-sync' if sync else 'cuda')
                assert int(r['workers'])==(1 if seq or sync or timed=='slot1' else 2)
                assert r['variant']==('' if seq else 'F3') and r['tile']==('' if seq or sync else '32x16')
            use=rows[warm:]
            lat=sorted(float(r['latency_ms']) for r in use)
            span=max(float(r['ready_ms']) for r in use)-min(float(r['available_ms']) for r in use)
            met.update(p95_ms=lat[math.ceil(.95*len(lat))-1],fps=1000*len(use)/span,t0_first_ready_ms=float(rows[0]['ready_ms']),verified_rows=len(rows))
            if not (sync or seq):met['gpu_ms']=statistics.median(float(r['gpu_ms']) for r in use)
            if diag:
                line=(folder/'phase.txt').read_text().strip()
                assert line.startswith('PHASE '),line
                out+=b'\n'+line.encode()+b'\n'
                metrics=dict(item.split('=') for item in line.split()[1:])
                met.update({k:float(v) for k,v in metrics.items()})
                met['launch_first_ready_ms']=met['launch_t0_ms']+met['t0_first_ready_ms']
        else:
            met['pgm_fps']=120000/met['wall_ms']
    wallend=datetime.now(timezone.utc).isoformat()
    (folder/'out.log').write_bytes(out)
    result=dict(id=key,candidate=candidate,case=case,build=build,pair=pair,position=pos,start=wallstart,end=wallend,command=subprocess.list2cmdline(cmd),**met)
    (folder/'result.json').write_text(json.dumps(result))
    print(key,round(met['wall_ms'],1),flush=True)
def main():
    mode,group=sys.argv[1:3]
    names=['combined'] if group=='combined' else ['overwrite','jthread','span','mdspan','f3-r3']
    if mode=='audit':
        for b in (['combined'] if group=='combined' else ['base','f3-r3']):
            subprocess.run([sys.executable,'occupancy.py',b],check=True)
    if mode=='diag':
        for b in (['combined'] if group=='combined' else ['base','span']):
            subprocess.run(['cmd','/c',str(root/'padded.cmd'),b],check=True)
    for cand in names:
        for case in cases[cand]:
            if mode=='live' and case not in ('eof','quit'):continue
            if mode=='main' and (case in ('eof','quit','padded') or case.startswith('diag-')):continue
            if mode=='diag' and case!='padded' and not case.startswith('diag-') and (cand,case)!=('f3-r3','sync'):continue
            if mode=='audit':
                if case not in ('sync','slot1','slot2','generic2','cpu'):continue
                for b in ['base',cand]:run(cand,case,b,0,0,True)
                continue
            for pair in range(1,7):
                order=['base',cand] if pair%2 else [cand,'base']
                for pos,b in enumerate(order,1):run(cand,case,b,pair,pos)
if __name__=='__main__':main()
