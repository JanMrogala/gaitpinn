"""Print the Python version and every zip-container field of an .npz file (nothing about the array contents)."""
import sys, zipfile, platform
print("python", platform.python_version())
with zipfile.ZipFile(sys.argv[1]) as z:
    print("comment", z.comment)
    for i in z.infolist():
        print(i.filename, "create_system", i.create_system, "create_version", i.create_version, "extract_version", i.extract_version,
              "flag_bits", i.flag_bits, "external_attr", hex(i.external_attr), "internal_attr", i.internal_attr,
              "header_offset", i.header_offset, "extra", i.extra.hex(), "comment", i.comment, "volume", i.volume)
