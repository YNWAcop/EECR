# Trusted local MMSA memory-mapped loader, isolated from model-specific imports. From selfmm_run.py
import pickle,struct,os
from pathlib import Path
import numpy as np
DATA=Path(os.environ.get('MSA_DATA_ROOT','data'))
class Payload:
    def __init__(self, path, offset, size):
        self.path, self.offset, self.size = path, offset, size


class Array:
    def __init__(self,*args):
        pass

    def __setstate__(self, state):
        _,shape,dtype,fortran,raw=state
        if isinstance(raw,Payload):
            assert not dtype.hasobject and int(np.prod(shape,dtype=np.int64))*dtype.itemsize==raw.size, (shape,str(dtype),raw.size,raw.offset)
            self.data=np.memmap(raw.path,mode="r",offset=raw.offset,dtype=dtype,shape=shape,order="F" if fortran else "C")
        else:
            self.data=np.empty(0); self.data.__setstate__(state)


class MappedPickle(pickle._Unpickler):
    """Use a file mapping for large numpy payloads in the trusted local protocol-4 fixture."""
    dispatch=pickle._Unpickler.dispatch.copy()

    def __init__(self, file):
        super().__init__(file); self.file=file

    def find_class(self,module,name):
        if name=="_reconstruct" and module in ("numpy.core.multiarray","numpy._core.multiarray"):
            return Array
        return super().find_class(module,name)

    def payload(self,size):
        frame=self._unframer.current_frame
        if size>65536 and (frame is None or frame.tell()==len(frame.getbuffer())):
            self.append(Payload(self.file.name,self.file.tell(),size)); self.file.seek(size,1)
        else:
            self.append(self.read(size))

    def bin4(self):
        self.payload(struct.unpack("<I",self.read(4))[0])

    def bin8(self):
        self.payload(struct.unpack("<Q",self.read(8))[0])
    dispatch[pickle.BINBYTES[0]]=bin4
    dispatch[pickle.BINBYTES8[0]]=bin8


def read_split_dict(ds):
    with (DATA/f"data/mmsa/{ds}/unaligned_50.pkl").open("rb") as f:
        obj=MappedPickle(f).load()
    return {s:{k:(v.data if isinstance(v,Array) else v) for k,v in d.items()} for s,d in obj.items()}
