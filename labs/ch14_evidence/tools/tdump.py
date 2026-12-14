"""Save a matching, already compiled Triton specialization for K3/K4."""
import b300lib


def dump(kernel, name, matches):
    jit = kernel
    while not hasattr(jit, "device_caches") and hasattr(jit, "fn"):
        jit = jit.fn
    for entry in jit.device_caches.values():
        for compiled in entry[0].values():
            if matches(compiled):
                asm = compiled.asm
                b300lib.save(name, asm.get("ptx"), asm.get("cubin"))
                for kind in ("ttir", "ttgir", "llir"):
                    if kind in asm:
                        b300lib.save_text(name, kind, asm[kind])
                return compiled
    raise LookupError(f"No compiled specialization matched {name}")
