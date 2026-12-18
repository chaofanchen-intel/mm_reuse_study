import base64, io, json, sys, time, statistics
sys.path.insert(0, "/home/chaofan/workspaces/mm_reuse_study")
from bench.instr_once import make_frame, data_url
from vllm_omni.entrypoints.openai.realtime import connection as C
img = make_frame("xlong", 3, 2, 640, 480)[0]
msg = json.dumps({"type": "conversation.item.create", "item": {"id": "f3", "type": "message", "role": "user",
      "content": [{"type": "input_image", "image_url": data_url(img)}]}})
print("jpeg bytes", len(img), "msg bytes", len(msg))
def t(f, n=50):
    xs=[]
    for _ in range(n):
        a=time.perf_counter(); f(); xs.append((time.perf_counter()-a)*1e3)
    return round(statistics.median(xs),2)
ev = C._CLIENT_EVENT_ADAPTER.validate_json(msg, extra="ignore")
print("validate_json ms", t(lambda: C._CLIENT_EVENT_ADAPTER.validate_json(msg, extra="ignore")))
dump = lambda: ev.item.model_dump(mode="json", exclude_none=True)
print("item model_dump ms", t(dump))
d = dump()
print("json.dumps echo ms (x1)", t(lambda: json.dumps({"type":"conversation.item.added","item":d})))
from PIL import Image
print("b64 decode+PIL open+convert ms", t(lambda: Image.open(io.BytesIO(base64.b64decode(data_url(img).split(',',1)[1]))).convert("RGB")))
import zlib
s = json.dumps({"type":"conversation.item.added","item":d}).encode()
def comp():
    c = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15); c.compress(s); c.flush(zlib.Z_SYNC_FLUSH)
print("deflate 1 echo ms", t(comp), "bytes", len(s))
def decomp():
    c = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15); z=c.compress(msg.encode())+c.flush(zlib.Z_SYNC_FLUSH)
    return z
z = decomp()
print("inflate incoming item ms", t(lambda: zlib.decompressobj(-15).decompress(z)))
