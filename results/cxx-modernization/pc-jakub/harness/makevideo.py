from pathlib import Path
import io, struct
from PIL import Image
def chunk(tag,p):
    return tag+struct.pack('<I',len(p))+p+b'\0'*(len(p)%2)
def group(tag,parts):
    return chunk(b'LIST',tag+b''.join(parts))
root=Path.cwd()
frames=root.parent/'2026-11-24-act-as-the-test-sub-43c14ef8'/'frames'
w,h,n,fps=320,180,24,24
jpegs=[]
for path in sorted(frames.glob('*.pgm'))[:n]:
    buf=io.BytesIO()
    with Image.open(path) as im:
        im.resize((w,h)).convert('RGB').save(buf,format='JPEG',quality=85)
    jpegs.append(buf.getvalue())
mx=max(map(len,jpegs))
main=struct.pack('<14I',1000000//fps,mx*fps,0,16,n,0,1,mx,w,h,0,0,0,0)
stream=struct.pack('<4s4sIHH8I4h',b'vids',b'MJPG',0,0,0,0,1,fps,0,n,mx,0xffffffff,0,0,0,w,h)
fmt=struct.pack('<IiiHH4sIiiII',40,w,h,1,24,b'MJPG',w*h*3,0,0,0,0)
hdr=group(b'hdrl',[chunk(b'avih',main),group(b'strl',[chunk(b'strh',stream),chunk(b'strf',fmt)])])
offset=4
index=[]
chunks=[]
for jpg in jpegs:
    index.append(struct.pack('<4sIII',b'00dc',16,offset,len(jpg)))
    c=chunk(b'00dc',jpg)
    chunks.append(c)
    offset+=len(c)
(root/'fixture.avi').write_bytes(chunk(b'RIFF',b'AVI '+hdr+group(b'movi',chunks)+chunk(b'idx1',b''.join(index))))
