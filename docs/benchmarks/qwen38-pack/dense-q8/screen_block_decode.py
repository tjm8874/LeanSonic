"""Screen independently checksummed 4 MiB Q8 code blocks against one Zstd frame."""
import argparse
import concurrent.futures
import ctypes as ct
import hashlib
import json
from pathlib import Path
import statistics
import struct
import subprocess
import time

BLOCK_BYTES = 4 << 20
zstd = ct.CDLL('libzstd.so.1')
zstd.ZSTD_decompress.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
zstd.ZSTD_decompress.restype = ct.c_size_t

def encode(data):
    return subprocess.run(['zstd','-q','-3','--single-thread','--check',f'--stream-size={len(data)}','-c'],input=data,stdout=subprocess.PIPE,check=True).stdout

def sample(key, data):
    whole = encode(data)
    blocks = [encode(data[i:i+BLOCK_BYTES]) for i in range(0,len(data),BLOCK_BYTES)]
    dest = ct.create_string_buffer(len(data))
    expected = hashlib.sha256(data).hexdigest()
    address = ct.addressof(dest)
    def read(part):
        offset, frame, size = part
        if zstd.ZSTD_decompress(address+offset,size,frame,len(frame)) != size:
            raise ValueError('decode failed')
    parts = [(i*BLOCK_BYTES,frame,min(BLOCK_BYTES,len(data)-i*BLOCK_BYTES)) for i,frame in enumerate(blocks)]
    arms = ('whole','block1','block4')
    results = {name:[] for name in arms}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for rep in range(6):
            for name in (arms if rep%2==0 else arms[::-1]):
                start = time.perf_counter()
                if name=='whole':
                    read((0,whole,len(data)))
                elif name=='block1':
                    for part in parts:read(part)
                else:
                    list(pool.map(read,parts))
                seconds=time.perf_counter()-start
                if rep:results[name].append(seconds)
                if hashlib.sha256(dest).hexdigest()!=expected:raise ValueError('decoded bytes differ')
    return dict(key=key,original_bytes=len(data),sha256=expected,whole_frame_bytes=len(whole),block_frame_bytes=sum(map(len,blocks)),block_count=len(parts),seconds=results,median_ms={k:statistics.median(v)*1000 for k,v in results.items()})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard',type=Path)
    args=parser.parse_args()
    with args.shard.open('rb') as f:
        size,=struct.unpack('<Q',f.read(8))
        header=json.loads(f.read(size))
        suffixes=('.embed_tokens.weight','lm_head.weight','.in_proj_qkv.weight')
        for suffix in suffixes:
            keys=sorted(k for k,v in header.items() if k.endswith(suffix) and v.get('dtype')=='I8')
            k=keys[0]
            lo,hi=header[k]['data_offsets']
            f.seek(8+size+lo)
            data=f.read(hi-lo)
            if len(data)!=hi-lo:raise EOFError(k)
            print(json.dumps(sample(k,data)),flush=True)
if __name__=='__main__':main()
