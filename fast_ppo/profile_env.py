"""JAX FFI adapter for the batched CUDA March action boundary."""
from __future__ import annotations

import ctypes as C
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig

import jax
import jax.numpy as jnp
import numpy as np
from stoa import ArraySpace, DictSpace, DiscreteSpace, StepType, TimeStep

from cuda_driver import Cuda, DEV, REF, S
import march
import train
from profile_spec import ROOT, METRICS, Profile


def _cuda_include():
    if os.environ.get("CUDA_HOME"):
        return Path(os.environ["CUDA_HOME"]) / "include"
    nvcc = shutil.which("nvcc")
    if nvcc:
        return Path(nvcc).resolve().parents[1] / "include"
    # scripts/install_runtime.sh supplies CUDA headers via pip on WSL.
    nvidia = Path(sysconfig.get_path("purelib")) / "nvidia"
    for candidate in (nvidia / "cu13", nvidia / "cuda_runtime", Path("/usr/local/cuda")):
        if (candidate / "include/cuda.h").is_file():
            return candidate / "include"
    raise FileNotFoundError("Cannot find cuda.h. Set CUDA_HOME to the CUDA toolkit directory.")


@lru_cache(maxsize=1)
def _load_launcher():
    source = ROOT / "profile_ffi.cc"
    include = Path(jax.ffi.include_dir())
    cuda = _cuda_include()
    version = (include/"xla/ffi/api/ffi.h").read_bytes()
    signature = hashlib.sha256(source.read_bytes()+version+(cuda/"cuda.h").read_bytes()).hexdigest()[:16]
    dest = ROOT / ".cache" / f"profile-{signature}.so"
    if not dest.is_file():
        dest.parent.mkdir(exist_ok=True)
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        driver = ["-L/usr/lib/wsl/lib"] if Path("/usr/lib/wsl/lib/libcuda.so.1").exists() else []
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-fPIC", "-shared",
                        f"-I{include}", f"-I{cuda}", str(source),
                        "-o", str(tmp), *driver, "-l:libcuda.so.1"], check=True)
        tmp.replace(dest)
    lib = C.CDLL(str(dest))
    jax.ffi.register_ffi_target("march_profile", jax.ffi.pycapsule(lib.march_profile), platform="CUDA")
    return lib


class MarchEnv:
    """One CUDA world per environment, including across PPO rollout boundaries."""

    def __init__(self, spec: Profile, lanes=1):
        if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
            raise RuntimeError("The March profile requires one visible NVIDIA GPU")
        self.spec = spec
        self.launcher = _load_launcher()
        gpu = self.gpu = Cuda()
        # March overrides the generic arena's HP thresholds. In particular
        # the saga uses Party::wounded to open the healing spell window.
        native = train.parse(["--arena", "march"])
        self.hp_thresholds = dict(rest_hp=native.rest_hp, cast_hp=native.cast_hp)
        gpu.build(spec.source, [f"-DREST_HP={native.rest_hp}", f"-DCAST_HP={native.cast_hp}",
                                "--diag-suppress=177"])
        march.upload(gpu)
        ptr, size = DEV(), S()
        gpu.call("cuModuleGetGlobal_v2", REF(ptr), REF(size), gpu.module, b"profile_bytes")
        self.words = int(gpu.download(ptr, (1,), np.uint32)[0]) // 4
        self.advance = gpu.prepare("profile_advance", 1, 32)
        self.grid = gpu.prepare("profile_grid", 1, 128)
        self.functions = dict(step=np.int64(self.advance.launch_args[0].value),
                              grid=np.int64(self.grid.launch_args[0].value), lanes=np.int64(lanes))

    def action_space(self):
        return DiscreteSpace(len(self.spec.actions), dtype=jnp.int32)

    def observation_space(self):
        return DictSpace({"observation": ArraySpace((self.spec.size,), jnp.float32),
                          "action_mask": ArraySpace((len(self.spec.actions),), jnp.bool_)})

    def reset(self, keys):
        n = len(keys)
        return self._call(jnp.zeros((n, self.words), jnp.uint32), jnp.full((n,), -1, jnp.int32), True)

    def step(self, state, actions):
        return self._call(state, actions.astype(jnp.int32), False)

    def _call(self, state, actions, first):
        n = actions.shape[0]
        observation = jax.ShapeDtypeStruct((n, self.spec.size), jnp.float32)
        out = (jax.ShapeDtypeStruct(state.shape, state.dtype), observation,
               jax.ShapeDtypeStruct((n, len(self.spec.actions)), jnp.bool_),
               jax.ShapeDtypeStruct((n, len(METRICS)), jnp.float32), observation)
        invoke = jax.ffi.ffi_call("march_profile", out, vmap_method="broadcast_all",
                                  input_output_aliases={0: 0})
        state, raw, mask, metrics, final = invoke(state, actions, **self.functions)
        obs = {"observation": raw, "action_mask": mask}
        done = metrics[:, METRICS.index("done")] != 0
        terminal = (metrics[:, METRICS.index("win")] + metrics[:, METRICS.index("lost")]) != 0
        truncated = done & ~terminal
        status = jnp.where(terminal, StepType.TERMINATED,
                           jnp.where(truncated, StepType.TRUNCATED, StepType.FIRST if first else StepType.MID))
        # The critic does not use a mask. On truncation bootstrap from the
        # outgoing final observation, never from the next campaign's reset.
        bootstrap = {"observation": jnp.where(truncated[:, None], final, raw), "action_mask": mask}
        ts = TimeStep(status, metrics[:, 0], (~terminal).astype(jnp.float32), obs,
                      {"episode_metrics": {"profile": metrics}, "next_obs": bootstrap})
        return state, ts

    def close(self):
        self.gpu.close()
