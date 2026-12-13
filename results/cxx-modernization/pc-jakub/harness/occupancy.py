"""Query theoretical occupancy using the actual CUDA fatbinary shipped in each tested EXE."""
import ctypes as C,struct,csv,sys,hashlib
from pathlib import Path
gpu=C.WinDLL('nvcuda.dll')
def call(name,*args):
    result=getattr(gpu,name)(*args)
    if result:
        msg=C.c_char_p()
        gpu.cuGetErrorString(result,C.byref(msg))
        raise RuntimeError((name,result,msg.value))
def fatbinary(exe):
    image=exe.read_bytes()
    pe=struct.unpack_from('<I',image,60)[0]
    size=struct.unpack_from('<H',image,pe+20)[0]
    sections=struct.unpack_from('<H',image,pe+6)[0]
    for i in range(sections):
        start=pe+24+size+i*40
        h=image[start:start+40]
        if h[:8]==b'.nv_fatb':
            size,offset=struct.unpack_from('<II',h,16)
            data=image[offset:offset+size]
            magic,version,header,body=struct.unpack_from('<IHHQ',data)
            assert magic==0xba55ed50 and version==1 and header+body<=size
            return data[:header+body]
    raise ValueError('CUDA fatbinary section missing')
def attr(fn,code,obj):
    out=C.c_int()
    call(fn,C.byref(out),code,obj)
    return out.value
def rows(build):
    exe=Path('b-'+build)/'pipeline_cuda.exe'
    data=fatbinary(exe);buffer=C.create_string_buffer(data)
    call('cuInit',0)
    dev=C.c_int();call('cuDeviceGet',C.byref(dev),0)
    ctx=C.c_void_p();call('cuDevicePrimaryCtxRetain',C.byref(ctx),dev)
    call('cuCtxSetCurrent',ctx)
    module=C.c_void_p();call('cuModuleLoadData',C.byref(module),buffer)
    functions=['_Z9fused_allILi32ELi16EEvPKhPhii4Tapsj'] if build=='base' else ['_Z9fused_allILi32ELi16ELin1EEvPKhPhii4Tapsj','_Z9fused_allILi32ELi16ELi3EEvPKhPhii4Tapsj']
    warp=attr('cuDeviceGetAttribute',10,dev)
    max_threads=attr('cuDeviceGetAttribute',39,dev)
    result=[]
    for name in functions:
        f=C.c_void_p();call('cuModuleGetFunction',C.byref(f),module,name.encode())
        blocks=C.c_int();threads=34*18
        call('cuOccupancyMaxActiveBlocksPerMultiprocessor',C.byref(blocks),f,threads,C.c_size_t(0))
        warps=blocks.value*((threads+warp-1)//warp);maximum=max_threads//warp
        result.append(dict(build=build,exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),fatbinary_sha256=hashlib.sha256(data).hexdigest(),function=name,registers=attr('cuFuncGetAttribute',4,f),static_shared_bytes=attr('cuFuncGetAttribute',1,f),local_bytes=attr('cuFuncGetAttribute',3,f),threads_per_block=threads,warp_size=warp,blocks_per_sm=blocks.value,resident_warps=warps,max_warps_per_sm=maximum,theoretical_warp_occupancy_pct=100*warps/maximum))
    call('cuModuleUnload',module);call('cuCtxSetCurrent',None);call('cuDevicePrimaryCtxRelease_v2',dev)
    return result
if __name__=='__main__':
    build=sys.argv[1];result=rows(build)
    with Path('logs/occupancy-'+build+'.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,result[0],lineterminator='\n');w.writeheader();w.writerows(result)
