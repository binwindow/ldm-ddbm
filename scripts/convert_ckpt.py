"""Convert LDM Lightning checkpoint to plain state_dict.
Bypasses pytorch_lightning import by intercepting pickle find_class."""
import zipfile, pickle, torch, tempfile, os
from pathlib import Path

ckpt_path = Path('source/pretrained/kl-f8/model.ckpt')
out_path = ckpt_path.parent / 'autoencoder_kl.pt'

class SafeUnpickler(pickle.Unpickler):
    """Unpickler that returns dummy for pytorch_lightning objects."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.data_files = {}
        self._lightning_dummies = {}

    def find_class(self, module, name):
        # Intercept pytorch_lightning imports → return dummy classes
        if 'pytorch_lightning' in module or 'lightning' in module:
            key = f"{module}.{name}"
            if key not in self._lightning_dummies:
                self._lightning_dummies[key] = type(name, (), {'load_state_dict': lambda self, *a, **kw: None})
            return self._lightning_dummies[key]
        return super().find_class(module, name)

    def persistent_load(self, pid):
        _, storage_type, key, location, numel = pid
        dtype = storage_type.dtype
        nbytes = torch.tensor([], dtype=dtype).element_size() * numel
        buf = self.data_files[key][:nbytes]
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            fname = f.name
            f.write(buf)
        try:
            storage = torch.UntypedStorage.from_file(fname, shared=False, nbytes=nbytes)
        finally:
            os.unlink(fname)
        return torch.storage.TypedStorage(wrap_storage=storage, dtype=dtype)

with zipfile.ZipFile(ckpt_path) as z:
    data_files = {n.split('/')[-1]: z.read(n)
                  for n in z.namelist() if n.startswith('archive/data/')}
    print(f"Loaded {len(data_files)} tensor shards")

    with z.open('archive/data.pkl') as f:
        unpickler = SafeUnpickler(f)
        unpickler.data_files = data_files
        obj = unpickler.load()

        if isinstance(obj, dict) and 'state_dict' in obj:
            sd = obj['state_dict']
            print(f"Extracted {len(sd)} keys")
            for k in list(sd.keys())[:5]:
                print(f"  {k}: {sd[k].shape}")
            torch.save(sd, out_path)
            print(f"Saved to {out_path}")
        else:
            print(f"Unexpected type: {type(obj)}")
            if isinstance(obj, dict):
                print(f"Keys: {list(obj.keys())[:10]}")
