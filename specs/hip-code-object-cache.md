# HIP persistent code-object cache (#481)

## Goal

A HIP kernel compiled by hiprtc in one process is loaded from disk by later processes, without running hiprtc, as long as nothing that changes the code object has changed. The cache never loads an object built for other inputs, and a bad entry costs one compilation, never an error.

## Behaviour

- **Hit:** the stored code object is loaded with `hipModuleLoadData`; hiprtc does not run (`Hip_rtc.compilation_count` does not move).
- **Miss:** hiprtc runs as before; once the object has loaded and its kernel resolved, it is stored, sealed with its MD5 (`Hip_disk_cache.seal`).
- **Bad entry:** an entry that fails the seal, fails to load (another ISA, garbage) or has no such kernel is replaced: one compilation, then the entry is overwritten. A module whose kernel cannot be resolved is unloaded first.
- **Compile error:** propagates as without the cache; nothing is written.
- **Off:** `SAREK_DISK_CACHE=0` (checked before any identity work), an untrusted cache directory (`Framework_cache.trusted_dir`), or an identity that cannot be read.
- **Bypass** (`Hip_disk_cache.bypasses`), neither read nor write the cache: a caller option, or a word of `HIPRTC_COMPILE_OPTIONS_APPEND`, outside the allowlist `-D`, `-U`, `-O`, `-std=`, `-W`, `-w`, `-g`, and `-f`/`-m` flags holding no `/` or `.`; a non-empty `CPATH`, `C_INCLUDE_PATH` or `CPLUS_INCLUDE_PATH`; a source line whose first non-blank character is `#` followed by `include`, `include_next`, `import` or `embed` with an operand other than `<...>` (or `</...>`); any `__has_include`. A directive hidden behind a comment between `#` and its name is not seen.
- Every failure of the cache itself (identity, key, read, write) is a miss.

## Key

`Hip_disk_cache.key`, through `Framework_cache.compute_key_with_options`:

| Component | Source |
|---|---|
| device name, compute capability, integrated | `Hip_api.Device.t` |
| `gcnArchName` | `hipGetDevicePropertiesR0600`, read into a 4 KiB buffer at offset 1160 (measured with `offsetof`, ROCm 7.2.4 header); rejected unless the name at offset 0 equals `hipDeviceGetName` and the arch is `gfx<hex>[:features]` |
| runtime, driver, hiprtc versions | `hipRuntimeGetVersion`, `hipDriverGetVersion`, `hiprtcVersion` |
| `libhiprtc`, `libamd_comgr` size and mtime | the one live file per library in `/proc/self/maps` (basename prefix `libhiprtc.so` / `libamd_comgr.so`); comgr is loaded by the soname matching hiprtc's major (`.so.2` for 6, `.so.3` for 7) if hiprtc has not loaded it yet |
| environment | `HIPRTC_COMPILE_OPTIONS_APPEND`, `HIPRTC_LINK_OPTIONS_APPEND`, `HIP_FORCE_SPIRV_CODEOBJECT`, `CLANG_CONFIG_PATH`, `AMD_COMGR_USE_VFS` (read by libhiprtc or libamd_comgr, ROCm 7.2), `GPU_ENABLE_WGP_MODE`, `HSA_OVERRIDE_GFX_VERSION`, `ROCM_PATH`, `HIP_PATH`, `HIP_PLATFORM` (value or unset), then every other set variable prefixed `HIPRTC_`, `HIP_`, `GPU_`, `AMD_`, `HSA_`, `ROCM_` or `CLANG_` except device-selection, logging and comgr-cache ones (`Hip_disk_cache.keyed_env_of`) |
| options | `Hip_rtc.hiprtc_options` output as one length-prefixed value, so order and boundaries count |
| kernel name, source | as given |

The device ordinal is not keyed (enumeration order is not stable). There is no `--offload-arch` component: the entry points compile for the selected device and never pass an explicit arch. Identity is read once per process (the arch once per device) under a mutex; a read that raises (a symbol missing from an older runtime) is memoised as no identity.

## Residual risks (accepted)

- A ROCm component changed without changing the versions or the size and mtime of libhiprtc and libamd_comgr (device libraries, HIP headers, `libhiprtc-builtins`, a rebuilt comgr restored with the same date and size, GPU firmware) leaves old entries in use. Delete `$XDG_CACHE_HOME/spoc` (running with `SAREK_DISK_CACHE=0` only skips the cache; the old entries stay and are used again once it is back on).
- An object the driver accepts but that computes differently is not detected.
- Entries are never evicted.

## Tests

- `sarek-hip/test/test_hip_disk_cache_key.ml` (runtest, pure): every key input changes the key; determinism and `valid_key`; option boundaries; same name with another arch; maps parsing (real versioned filename, `-builtins`, `(deleted)`, two files, spaces); include rule; seal.
- `sarek-hip/test/test_hip_disk_cache.ml` (e2e-hip, first HIP device if discrete): re-executes itself as child processes with a fresh cache directory and checks the hiprtc count of each child's own compile: miss then hit with identical output, `SAREK_DISK_CACHE=0`, truncated entry, a gfx1036 object (ELF `e_flags` checked before planting, so the test cannot pass on a silent fallback to the current GPU) rejected and replaced, an entry without the kernel, include bypass, untrusted directory, compile error.

## Follow-ups

A CUDA/NVRTC equivalent (#585); bounding the cache size and removing orphaned temporary files, all backends (#586); hardening the cache directory: parent directory, symlinks, check-then-use races, `Unix_error` escaping (#587).
