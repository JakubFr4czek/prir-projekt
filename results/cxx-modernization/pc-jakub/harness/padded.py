from pathlib import Path
import statistics,subprocess,csv,time,hashlib
def run(root,folder,build,frames):
    out=folder/'padded-pgm'
    cmd=[str(root/f'b-{build}'/'padded.exe'),str(frames),str(out)]
    start=time.perf_counter()
    proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60,check=True)
    wall=(time.perf_counter()-start)*1000
    rows=list(csv.reader(proc.stdout.decode().splitlines()))
    assert len(rows)==120 and len(list(out.glob('*.pgm')))==120
    paths=sorted(frames.glob('*.pgm'))
    for i,(row,p) in enumerate(zip(rows,paths,strict=True)):
        assert (int(row[0]),int(row[1]))==(i,int(i<20))
        file=out/p.name
        assert hashlib.sha256(file.read_bytes()).digest()==hashlib.sha256(p.read_bytes()).digest()
        file.unlink()
    out.rmdir()
    raw=b'frame_id,warmup,available_ms,ready_ms\n'+proc.stdout
    (folder/'writer.csv').write_bytes(raw)
    latency=sorted(float(r[3])-float(r[2]) for r in rows[20:])
    return cmd,proc.stderr,dict(wall_ms=wall,p95_ms=latency[94],fps=100000/(float(rows[-1][3])-float(rows[20][2])),files_sha_verified=120)
