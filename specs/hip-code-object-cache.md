# HIP persistent code-object cache (#481)

## Goal

A HIP kernel compiled by hiprtc in one process is loaded from disk by later processes, without running hiprtc, as long as nothing that changes the code object has changed. The cache never loads an object built for other inputs, and a bad entry costs one compilation, never an error.

## Behaviour

- **Hit:** the stored code object is loaded with `hipModuleLoadData`; hiprtc does not run (`Hip_rtc.compilation_count` does not move).
- **Miss:** hiprtc runs as before; once the object has loaded and its kernel resolved, it is stored, sealed with its MD5 (`Hip_disk_cache.seal`).
- **Bad entry:** an entry that fails the seal, fails to load (another ISA, garbage) or has no such kernel is replaced: one compilation, then the entry is overwritten. A module whose kernel cannot be resolved is unloaded first.
- **Compile error:** propagates as without the cache; nothing is written.
- **Off:** `SAREK_DISK_CACHE=0` (checked before any identity work), an untrusted cache directory (`Framework_cache.trusted_dir`), or an identity that cannot be read.
- **Bypass** (`Hip_cache_bypass.bypass_reason`), neither read nor write the cache; the first reason is logged under `SAREK_DEBUG=device`:
  - a caller option, or a word of `HIPRTC_COMPILE_OPTIONS_APPEND` / `HIPRTC_LINK_OPTIONS_APPEND` / `RC_DEBUG_OPTIONS`, outside `safe_option`: `-D`, `-U`, `-O<alnum>`, `-std=<alnum,+>`, `-W<name>[=value]` (no comma), `-w`, `-g<name>`, and `-f`/`-m` flags whose lowercase name holds none of the file words (`profile`, `list`, `file`, `module`, `bitcode`, `embed`, `dir`, `path`, `sanitize`, `plugin`, `pass`, `include`, `sysroot`, `config`, `prefix-map`, `ms-`) and whose value has no `/` or `.`;
  - a non-empty `CPATH`, `C_INCLUDE_PATH`, `CPLUS_INCLUDE_PATH`, `OBJCPLUS_INCLUDE_PATH`, `COMPILER_PATH` or `CLANG_CONFIG_PATH`;
  - `source_reads_file`: in the source with splices joined (a backslash, optional blanks, then a line end: LF, CRLF, LF CR or a lone CR) and line ends normalised, the whole word `include`, `import` or `embed` or `dependency` (`#pragma GCC dependency`) on any line other than a plain `#include <cuda_fp16.h>` or `#include <mma.h>` (`allowed_headers`: the headers Sarek generates; any other header could define a token-pasting macro, as ROCm's `helpers.hpp` and clang's `InstrProfData.inc` do), or `include_next`, `include_alias`, `__has_include`, `__has_embed`, `incbin`, `__DATE__`, `__TIME__`, `__TIMESTAMP__` (the object would freeze the clock), `??=`, `??/` anywhere, or an `asm`/`__asm`/`__asm__` whose template is not `""` (the assembler decodes escapes, so `.incbin` can be spelled past any word search; the f16 barrier Sarek emits is `asm volatile("" : ...)`), or token pasting `##` / `%:%:` anywhere. The rule runs on the source and on each `-D` value (caller options and the option environment variables) separately; an option holding a line break bypasses. With no token pasting in the source or the `-D` values and no header but the two allowed, every identifier after preprocessing appears literally in that text (predefined macros and hiprtc's implicit preamble come from the keyed toolchain, and the ROCm 7.2 preamble defines no `##` macro left callable: no `##` in `libhiprtc.so.7` or `libhiprtc-builtins.so.7`, and clang's HIP wrapper headers pop or undefine theirs; a future ROCm that changed this would need this rule revisited; `_Pragma` only undoes `\"` and `\\`; stringizing makes no identifier), so a macro cannot produce a word the rule does not see. `##` in a comment or string only costs a miss. The rule looks for words, not directives, so comments, digraphs, splices and macros cannot hide one; a whole-word use in a comment or an identifier only costs a miss. The preambles Sarek generates stay cacheable (tested).
- Every failure of the cache itself (identity, key, read, write) is a miss.

## Key

`Hip_disk_cache.key`, through `Framework_cache.compute_key_with_options`:

| Component | Source |
|---|---|
| device name, compute capability, integrated | `Hip_api.Device.t` |
| `gcnArchName` | `hipGetDevicePropertiesR0600`, read into a 4 KiB buffer at offset 1160 (measured with `offsetof`, ROCm 7.2.4 header); rejected unless the name at offset 0 equals `hipDeviceGetName` and the arch is `gfx<hex>[:features]` |
| runtime, driver, hiprtc versions | `hipRuntimeGetVersion`, `hipDriverGetVersion`, `hiprtcVersion` |
| `libhiprtc`, `libamd_comgr` size and mtime | the one live file per library in `/proc/self/maps` (basename prefix `libhiprtc.so` / `libamd_comgr.so`); comgr is loaded by the soname matching hiprtc's major (`.so.2` for 6, `.so.3` for 7) if hiprtc has not loaded it yet |
| environment | `HIPRTC_COMPILE_OPTIONS_APPEND`, `HIPRTC_LINK_OPTIONS_APPEND`, `HIP_FORCE_SPIRV_CODEOBJECT`, `AMD_COMGR_USE_VFS`, `RC_DEBUG_OPTIONS` (read by libhiprtc or libamd_comgr, ROCm 7.2), `GPU_ENABLE_WGP_MODE`, `HSA_OVERRIDE_GFX_VERSION`, `ROCM_PATH`, `HIP_PATH`, `HIP_PLATFORM` (value or unset), then every other set variable prefixed `HIPRTC_`, `HIP_`, `GPU_`, `AMD_`, `HSA_`, `ROCM_` or `CLANG_` except device-selection, logging and comgr-cache ones (`Hip_disk_cache.keyed_env_of`) |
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
