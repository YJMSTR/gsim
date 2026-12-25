"""Execute the two generated paths against scalar replacement on entire arrays."""
import ctypes,random
from relay import OUT,emit,run

r=random.Random(48432)
# No D destination is used as a source. Include a repeated source, a gap,
# a crossing field, an arbitrary-width constant run, and a mixed dense line.
sets={0:[(124,8,0,7),(132,1,1,1),(134,2,0,7),(136,8,1,2**64-1)],
      2:[(192+8*j,8,j%2,45-j) for j in range(8)],
      7:[(256+j,1,1,j+31) for j in range(27)]+[(289+j,1,0,j)for j in range(29)]}
emit(sets,OUT/'blocks.cpp')
for name,flags in [('dense',[]),('equal',['-DRELAY_COMPARE'])]:
    run(name,['clang++-23','-std=c++17','-march=znver4','-O3','-shared','-fPIC',*flags,'blocks.cpp','-o',name+'.so'])
    entry=ctypes.CDLL(str(OUT/(name+'.so'))).spindle_group
    entry.argtypes=[ctypes.c_void_p,ctypes.c_uint];entry.restype=None
    expected=bytearray(r.randbytes(352));d=(ctypes.c_uint8*len(expected)).from_buffer_copy(expected)
    for round in range(48):
        for t,rows in sets.items():
            if round%3!=1:
                for a in (r.randrange(64),r.choice(rows)[0]):expected[a]^=13;d[a]^=13
            for dst,n,k,x in rows:expected[dst:dst+n]=x.to_bytes(n,'little') if k else expected[x:x+n]
            entry(d,t);assert bytes(d)==expected,(name,t,round)
    print(name,'144 complete comparisons')
