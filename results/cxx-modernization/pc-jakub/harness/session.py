from pathlib import Path
import subprocess,sys
query='timestamp,pstate,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu'
for mode in sys.argv[2:]:
    group=sys.argv[1]
    with Path(f'logs/telemetry-{group}-{mode}.csv').open('w',newline='') as f:
        monitor=subprocess.Popen(['nvidia-smi','--query-gpu='+query,'--format=csv,noheader,nounits','-lms','500'],stdout=f)
        try:
            with Path(f'logs/jobs-{group}-{mode}.log').open('w') as out:
                subprocess.run([sys.executable,'-u','bench.py',mode,group],stdout=out,stderr=subprocess.STDOUT,check=True)
        finally:
            monitor.terminate();monitor.wait()
