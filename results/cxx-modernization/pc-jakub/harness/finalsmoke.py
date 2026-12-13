from pathlib import Path
import csv,subprocess,datetime,hashlib
from bench import root
from live import launch
# Finish with an unpaired verification process using the real integrated executable.
exe=root/'b-combined/pipeline_live.exe'
cmd=[str(exe),'--file',str(root/'fixture.avi'),'--engine','seq']
start=datetime.datetime.now(datetime.timezone.utc).isoformat()
out,met=launch(cmd,False)
end=datetime.datetime.now(datetime.timezone.utc).isoformat()
r=dict(start_utc=start,end_utc=end,build='combined',sha='1aee405b6ce4602216e50497d846b6b2406a629b',exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),command=subprocess.list2cmdline(cmd),exit_code=0,stdout=out.decode().strip(),**met)
with (root/'repo/results/cxx-modernization/pc-jakub/final-live-smoke.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,r,lineterminator='\n');w.writeheader();w.writerow(r)
print(r['stdout'])
