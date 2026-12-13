from ctypes import wintypes as W
import ctypes as C, msvcrt, tempfile
import subprocess, time, os, re, sys
from pathlib import Path
U=C.WinDLL('user32',use_last_error=True)
K=C.WinDLL('kernel32',use_last_error=True)
CALL=C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
class Startup(C.Structure):
    _fields_=[('cb',W.DWORD),('reserved',W.LPWSTR),('desktop',W.LPWSTR),('title',W.LPWSTR)]+[(s,W.DWORD) for s in ('x','y','w','h','cx','cy','fill','flags')]+[('show',W.WORD),('size',W.WORD),('ptr',C.c_void_p)]+[(s,W.HANDLE) for s in ('stdin','stdout','stderr')]
class Proc(C.Structure):
    _fields_=[('process',W.HANDLE),('thread',W.HANDLE),('pid',W.DWORD),('tid',W.DWORD)]
def api(lib,name,args,ret=W.BOOL):
    f=getattr(lib,name)
    f.argtypes=args
    f.restype=ret
    return f
mkdesk=api(U,'CreateDesktopW',[W.LPCWSTR,W.LPCWSTR,C.c_void_p,W.DWORD,W.DWORD,C.c_void_p],W.HANDLE)
enum=api(U,'EnumDesktopWindows',[W.HANDLE,CALL,W.LPARAM])
pidof=api(U,'GetWindowThreadProcessId',[W.HWND,C.POINTER(W.DWORD)])
titleof=api(U,'GetWindowTextW',[W.HWND,W.LPWSTR,C.c_int])
post=api(U,'PostMessageW',[W.HWND,W.UINT,W.WPARAM,W.LPARAM])
close=api(K,'CloseHandle',[W.HANDLE])
closedesk=api(U,'CloseDesktop',[W.HANDLE])
startproc=api(K,'CreateProcessW',[W.LPCWSTR,W.LPWSTR,C.c_void_p,C.c_void_p,W.BOOL,W.DWORD,C.c_void_p,W.LPCWSTR,C.POINTER(Startup),C.POINTER(Proc)])
wait=api(K,'WaitForSingleObject',[W.HANDLE,W.DWORD],W.DWORD)
status=api(K,'GetExitCodeProcess',[W.HANDLE,C.POINTER(W.DWORD)])
term=api(K,'TerminateProcess',[W.HANDLE,W.UINT])
def launch(cmd,quit_early):
    name='PrirLifecycle'+str(os.getpid())
    desk=mkdesk(name,None,None,0,0x1ff,None)
    if not desk: raise C.WinError(C.get_last_error())
    p=Proc()
    with tempfile.TemporaryFile('w+b') as log,open(os.devnull,'rb') as null:
        try:
            si=Startup(cb=C.sizeof(Startup),desktop=name,flags=0x100,stdin=msvcrt.get_osfhandle(null.fileno()),stdout=msvcrt.get_osfhandle(log.fileno()),stderr=msvcrt.get_osfhandle(log.fileno()))
            os.set_handle_inheritable(si.stdin,True)
            os.set_handle_inheritable(si.stdout,True)
            start=time.perf_counter()
            if not startproc(None,C.create_unicode_buffer(subprocess.list2cmdline(cmd)),None,None,True,0,None,None,C.byref(si),C.byref(p)): raise C.WinError(C.get_last_error())
            sent=None
            if quit_early:
                deadline=start+5
                while wait(p.process,0)==258 and time.perf_counter()<deadline:
                    windows=[]
                    @CALL
                    def find(hwnd,_):
                        pid=W.DWORD();pidof(hwnd,C.byref(pid))
                        title=C.create_unicode_buffer(256);titleof(hwnd,title,256)
                        if pid.value==p.pid and title.value=='pipeline_live': windows.append(hwnd)
                        return True
                    enum(desk,find,0)
                    if windows:
                        time.sleep(.14)
                        if not post(windows[0],0x102,ord('q'),1): raise C.WinError(C.get_last_error())
                        sent=time.perf_counter()
                        break
                    time.sleep(.008)
            assert wait(p.process,8000)==0,'live exit timeout'
            end=time.perf_counter()
            code=W.DWORD();status(p.process,C.byref(code));log.seek(0);out=log.read()
            m=re.search(rb'shown (\d+) frames, dropped (\d+), latency median ([\d.]+) ms, max ([\d.]+) ms',out)
            assert code.value==0 and m,(code.value,out)
            shown,dropped=map(int,m.groups()[:2])
            if quit_early: assert sent and 0<shown and shown+dropped<24,(sent,out)
            else: assert shown>0 and shown+dropped==24,out
            return out,dict(wall_ms=(end-start)*1000,shown=shown,dropped=dropped,quit_to_exit_ms=(end-sent)*1000 if sent else '',live_median_ms=float(m[3]),live_max_ms=float(m[4]))
        finally:
            if p.process:
                if wait(p.process,0)==258: term(p.process,1);wait(p.process,5000)
                close(p.thread);close(p.process)
            closedesk(desk)
if __name__=='__main__':
    os.environ['PATH']=str(Path('opencv/build/x64/vc16/bin').resolve())+os.pathsep+os.environ['PATH']
    print(launch([str(Path('b-base/pipeline_live.exe').resolve()),'--file',str(Path('fixture.avi').resolve()),'--engine','seq'],len(sys.argv)>1))
