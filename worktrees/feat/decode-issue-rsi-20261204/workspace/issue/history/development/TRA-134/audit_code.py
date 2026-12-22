"""Compare executable sections and exported kernel bodies from gfx938 code objects."""
import hashlib
from pathlib import Path
import struct
import sys


def code_objects(path):
    image = path.read_bytes()
    start = 0
    while True:
        off = image.find(b'\x7fELF', start)
        if off == -1:
            return
        start = off + 4
        if image[off+4:off+6] != b'\x02\x01' or struct.unpack_from('<H', image, off+18)[0] != 224:
            continue
        table = off + struct.unpack_from('<Q', image, off+40)[0]
        size, count, names = struct.unpack_from('<HHH', image, off+58)
        sections = [struct.unpack_from('<IIQQQQIIQQ', image, table+i*size) for i in range(count)]
        strings = off + sections[names][4]
        def name_at(pos):
            return image[pos:image.index(0,pos)].decode()
        named = {name_at(strings + s[0]): s for s in sections}
        text = named['.text']
        syms, names = named['.dynsym'], named['.dynstr']
        hashes = {}
        for i in range(syms[5] // syms[9]):
            name, _, _, idx, addr, length = struct.unpack_from(
                '<IBBHQQ', image, off + syms[4] + i*syms[9])
            if idx >= len(sections) or sections[idx] != text or not length:
                continue
            pos = off + text[4] + addr - text[3]
            hashes[name_at(off + names[4] + name)] = hashlib.sha256(image[pos:pos+length]).hexdigest()
        assert hashes
        yield hashlib.sha256(image[off+text[4]:off+text[4]+text[5]]).hexdigest(), hashes


for package, count in [('flash_mla', 3), ('lightop', 2)]:
    release, = Path('py_overlay', package).glob('_tra134*.so')
    rebuilt, = Path('py_overlay', sys.argv[1], package).glob('_tra134*.so')
    before, after = list(code_objects(release)), list(code_objects(rebuilt))
    assert len(before) == len(after) == count, package
    for (left, funcs), (right, new_funcs) in zip(before, after):
        assert funcs.keys() == new_funcs.keys()
        if left == right:
            print('whole .text identical', package, left, len(funcs), 'symbols')
        if any('fp4_paged_logits_req6_gfx938' in n for n in funcs):
            selected = [n for n in funcs if 'fp4_paged_logits_req6_gfx938' in n or 'fp4_paged_logits_metadata' in n]
            assert len(selected) == 6
            for name in selected:
                assert funcs[name] == new_funcs[name], name
                print('FP4 identical', funcs[name], name)
            different = [n for n in funcs if funcs[n] != new_funcs[n]]
            print('FP4 other kernel bodies with different instruction bytes:', len(different), *sorted(different), sep='\n')
        else:
            assert left == right, package
