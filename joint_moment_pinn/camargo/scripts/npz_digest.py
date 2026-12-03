"""Print the zip entries (with their stored write time) and the md5 of every array in an .npz file."""
import sys, zipfile, hashlib
import numpy as np
p = sys.argv[1]
with zipfile.ZipFile(p) as z:
    for info in z.infolist():
        print(f"entry {info.filename} size {info.file_size} compressed {info.compress_size} crc {info.CRC:08x} "
              f"date_time {info.date_time} compress_type {info.compress_type}")
d = np.load(p, allow_pickle=False)
for k in sorted(d.files):
    a = d[k]
    print(f"array {k} dtype {a.dtype} shape {a.shape} md5 {hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()}")
