from pathlib import Path
import json,subprocess,sys
root=Path.cwd()
name=sys.argv[1]
b=root/('b-'+name);s=root/('src-'+name)
def insert(txt,old,new):
    assert txt.count(old)==1,old
    return txt.replace(old,new)
hdr=r"""
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <cstdio>
#include <fstream>
#include <iomanip>
struct Sample { long long time; unsigned long faults; };
long long packtime(FILETIME t) { ULARGE_INTEGER a{}; a.LowPart=t.dwLowDateTime; a.HighPart=t.dwHighDateTime; return a.QuadPart; }
Sample sample_phase() {
    PROCESS_MEMORY_COUNTERS c{}; if (!GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c)) std::abort();
    FILETIME t; GetSystemTimePreciseAsFileTime(&t); return {packtime(t),c.PageFaultCount};
}
void print_phase(Sample a, Sample b, Sample z, Sample end) {
    FILETIME c,x,k,u; if (!GetProcessTimes(GetCurrentProcess(),&c,&x,&k,&u)) std::abort();
    std::ofstream diag(std::getenv("PRIR_PHASE_FILE")); diag << std::fixed << std::setprecision(6) << "PHASE alloc_ms=" << (b.time-a.time)*0.0001 << " alloc_faults=" << b.faults-a.faults << " launch_t0_ms=" << (z.time-packtime(c))*0.0001 << " loop_faults=" << end.faults-z.faults << "\n"; diag.flush(); if (!diag.good()) std::abort();

}
"""
db=json.loads((b/'compile_commands.json').read_text())
for exe,path in [('pipeline','src/common/main.cpp'),('pipeline_cuda','src/cuda/main_cuda.cu')]:
    original=s/path
    t=original.read_text(encoding='utf8')
    idx=t.index('namespace {')
    t=t[:idx]+hdr+t[idx:]
    line=next(x for x in t.splitlines() if 'masks(' in x and ('MeasuredMasks masks' in x or 'std::vector<Image<uint8_t>> masks' in x))
    t=insert(t,line,'    const Sample alloc_start=sample_phase();\n'+line+'\n    const Sample alloc_end=sample_phase();\n    Sample zero{};')
    mark='t0 = Clock::now();'
    t=insert(t,mark,mark+' zero=sample_phase();')
    end='    const std::vector<Image<uint8_t>> reference = reference_masks('
    if exe=='pipeline_cuda':
        end='    for (Slot& s : slots) free_slot(s);\n\n'
    t=insert(t,end,'    print_phase(alloc_start,alloc_end,zero,sample_phase());\n'+end)
    copy=b/('diag_main'+original.suffix)
    copy.write_text(t,encoding='utf8')
    entry=next(x for x in db if Path(x['file']).resolve()==original)
    cmd=entry['command'].replace(str(original),str(copy)).replace(str(original).replace('\\','/'),str(copy))
    obj=entry['output'].replace('/','\\')
    cmd=cmd.replace(obj,exe+'_diag.obj').replace(obj.replace('\\','/'),exe+'_diag.obj')
    assert str(copy) in cmd and exe+'_diag.obj' in cmd,cmd
    if exe=='pipeline_cuda':cmd+=' -I'+str(original.parent)
    subprocess.run(cmd,cwd=b,check=True)
    kit=root.parent/'2026-11-24-act-as-the-test-sub-06b639e8/cuda/lib/x64'
    args=['link','/nologo','/incremental:no','/nodefaultlib:libcmt','/subsystem:console','/out:diag_'+exe+'.exe',exe+'_diag.obj']
    if exe=='pipeline':args+=['CMakeFiles/pipeline.dir/src/cuda/engine_cuda.cu.obj']
    args+=['pipeline_core.lib','/libpath:'+str(kit),'cudadevrt.lib','cudart_static.lib','kernel32.lib','user32.lib','gdi32.lib','shell32.lib','ole32.lib','advapi32.lib','psapi.lib']
    subprocess.run(args,cwd=b,check=True)
