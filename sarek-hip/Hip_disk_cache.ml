(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * HIP persistent code-object cache - key, entry format and bypass rule (#481).
 *
 * hiprtc compiles every kernel from source in every process. The code object
 * it returns is stored through {!Spoc_framework_registry.Framework_cache}, the
 * on-disk store the OpenCL and Vulkan backends use, and reloaded with
 * hipModuleLoadData.
 *
 * This module is pure apart from {!file_id} (a [stat]) and {!keyed_env}
 * (environment reads): the identity of the device and of the toolchain is
 * passed in, so the key, the entry format and the [/proc/self/maps] parser are
 * testable without ROCm. [Hip_api] gathers the identity and does the HIP calls.
 ******************************************************************************)

module Cache = Spoc_framework_registry.Framework_cache

(** A library file as the key sees it. hiprtc is a thin front end: the compiler
    proper is libamd_comgr, which ships in a package of its own on some
    distributions, so both files are keyed. Size and mtime, not a content hash:
    hashing 176 MB of comgr would cost more than the compilations it saves. *)
type file_id = {size : int; mtime : float}

(** The device as the compiler sees it. [arch] is the full [gcnArchName] (e.g.
    [gfx1100], or [gfx90a:sramecc+:xnack-]): devices sharing a name or a compute
    capability can differ in it. The ordinal is not keyed, since enumeration
    order is not stable across processes. *)
type device = {
  name : string;
  arch : string;
  major : int;
  minor : int;
  integrated : bool;
}

(** The toolchain that turns source into a code object. *)
type toolchain = {
  runtime_version : int;  (** hipRuntimeGetVersion *)
  driver_version : int;  (** hipDriverGetVersion *)
  hiprtc_version : int * int;  (** hiprtcVersion, major and minor *)
  hiprtc_file : file_id;
  comgr_file : file_id;
  env : (string * string option) list;  (** {!keyed_env} *)
}

type target = {device : device; toolchain : toolchain}

(** Environment variables that change the code object hiprtc produces, or the
    toolchain it loads (found with [strings] in libhiprtc and libamd_comgr, ROCm
    7.2). Their values (or absence) are keyed. *)
let keyed_env_vars =
  [
    "HIPRTC_COMPILE_OPTIONS_APPEND";
    "HIPRTC_LINK_OPTIONS_APPEND";
    "HIP_FORCE_SPIRV_CODEOBJECT";
    "AMD_COMGR_USE_VFS";
    "RC_DEBUG_OPTIONS";
    "GPU_ENABLE_WGP_MODE";
    "HSA_OVERRIDE_GFX_VERSION";
    "ROCM_PATH";
    "HIP_PATH";
    "HIP_PLATFORM";
  ]

let has_prefix ~prefix s =
  String.length s >= String.length prefix
  && String.sub s 0 (String.length prefix) = prefix

(** Besides {!keyed_env_vars}, every variable present whose name starts with one
    of these is keyed too: libhiprtc embeds the whole ROCm runtime flag table
    ([GPU_ENABLE_WGP_MODE] adds [-mcumode], for one), so a hand-made list would
    miss some. A variable that does not change the code object only costs a
    miss. *)
let keyed_env_prefixes =
  ["HIPRTC_"; "HIP_"; "GPU_"; "AMD_"; "HSA_"; "ROCM_"; "CLANG_"]

(** Prefixed variables that only select devices or control logging and caching,
    so keying them would only split the cache. *)
let unkeyed_env_vars =
  [
    "HIP_VISIBLE_DEVICES";
    "GPU_DEVICE_ORDINAL";
    "AMD_LOG_LEVEL";
    "AMD_LOG_LEVEL_FILE";
    "AMD_LOG_LEVEL_SIZE";
    "AMD_LOG_MASK";
    "AMD_COMGR_CACHE";
    "AMD_COMGR_CACHE_DIR";
    "AMD_COMGR_EMIT_VERBOSE_LOGS";
    "AMD_COMGR_REDIRECT_LOGS";
  ]

(** The keyed environment of [environment] ([NAME=value] strings, as
    [Unix.environment] returns them): each of {!keyed_env_vars}, set or not,
    then every other variable with a {!keyed_env_prefixes} prefix, sorted by
    name. Pure. *)
let keyed_env_of environment =
  let pairs =
    Array.to_list environment
    |> List.filter_map (fun kv ->
        match String.index_opt kv '=' with
        | Some i ->
            Some
              ( String.sub kv 0 i,
                String.sub kv (i + 1) (String.length kv - i - 1) )
        | None -> None)
  in
  let listed = List.map (fun v -> (v, List.assoc_opt v pairs)) keyed_env_vars in
  let prefixed =
    pairs
    |> List.filter (fun (name, _) ->
        List.exists (fun prefix -> has_prefix ~prefix name) keyed_env_prefixes
        && (not (List.mem name keyed_env_vars))
        && not (List.mem name unkeyed_env_vars))
    |> List.sort_uniq compare
    |> List.map (fun (name, value) -> (name, Some value))
  in
  listed @ prefixed

let keyed_env () = keyed_env_of (Unix.environment ())

(** Length-prefixed join: injective whatever the fields contain, so [["-a -b"]]
    and [["-a"; "-b"]] differ and no field can shift bytes into its neighbour.
*)
let encode fields =
  String.concat
    ""
    (List.map (fun f -> Printf.sprintf "%d:%s" (String.length f) f) fields)

let encode_file {size; mtime} = Printf.sprintf "%d/%h" size mtime

let encode_env env =
  List.concat_map
    (fun (var, value) ->
      match value with None -> [var; "unset"] | Some v -> [var; "set"; v])
    env

(** The cache key of kernel [name] compiled from [source] with the effective
    hiprtc option list [options] ({!Hip_rtc.hiprtc_options}) for [target].

    The options are passed as ONE value: {!Cache.compute_key_with_options} sorts
    its option pairs, and hiprtc resolves conflicting options by last
    occurrence, so their order is part of the input. There is no [arch]
    component: a compilation with an explicit [?arch] never uses the disk cache
    (see [Hip_api]). *)
let key (target : target) ~options ~name ~source =
  let d = target.device and t = target.toolchain in
  let dev_name =
    encode
      [
        "HIP";
        d.name;
        d.arch;
        string_of_int d.major;
        string_of_int d.minor;
        string_of_bool d.integrated;
      ]
  in
  let major, minor = t.hiprtc_version in
  let driver_version =
    encode
      ([
         string_of_int t.runtime_version;
         string_of_int t.driver_version;
         Printf.sprintf "%d.%d" major minor;
         encode_file t.hiprtc_file;
         encode_file t.comgr_file;
       ]
      @ encode_env t.env)
  in
  Cache.compute_key_with_options
    ~options:[("hiprtc_options", encode options)]
    ~dev_name
    ~driver_version
    ~name
    ~source

(** {1 Locating the loaded libraries} *)

let deleted_suffix = " (deleted)"

let has_suffix ~suffix s =
  let n = String.length s and k = String.length suffix in
  n >= k && String.sub s (n - k) k = suffix

(** The path field of one [/proc/<pid>/maps] line, or [None] for an anonymous
    mapping. The path is everything after the inode column, so a path holding
    spaces is kept whole. *)
let maps_path line =
  match Scanf.sscanf line "%_s %_s %_s %_s %_s %[^\n]" (fun path -> path) with
  | path when path <> "" -> Some path
  | _ -> None
  | exception (Scanf.Scan_failure _ | End_of_file | Failure _) -> None

(** The one file mapped in [maps] whose basename starts with [prefix] (e.g.
    [libhiprtc.so], which accepts [libhiprtc.so.7.2.53211-3d9ef42] but not
    [libhiprtc-builtins.so.7]). [None] when there is no such mapping, when one
    is [(deleted)] (the file on disk is no longer the one running) or when two
    distinct files match (which one compiles is then unknown). *)
let mapped_library ~prefix maps =
  let matching =
    String.split_on_char '\n' maps
    |> List.filter_map maps_path
    |> List.filter (fun path ->
        let file =
          if has_suffix ~suffix:deleted_suffix path then
            String.sub path 0 (String.length path - String.length deleted_suffix)
          else path
        in
        has_prefix ~prefix (Filename.basename file))
    |> List.sort_uniq String.compare
  in
  match matching with
  | [path] when not (has_suffix ~suffix:deleted_suffix path) -> Some path
  | _ -> None

let hiprtc_prefix = "libhiprtc.so"

let comgr_prefix = "libamd_comgr.so"

(** Size and mtime of [path], or [None] if it cannot be [stat]ed. *)
let file_id path =
  match Unix.stat path with
  | st -> Some {size = st.Unix.st_size; mtime = st.Unix.st_mtime}
  | exception Unix.Unix_error _ -> None

(** {1 Bypass}

    The key covers the source text, not the files the compiler reads besides it.
    A compilation that may read such a file (a header, a profile, a bitcode
    library, a response file, a toolchain directory) neither reads nor writes
    the disk cache. The option rule is an allowlist of shapes, so an option
    nobody thought of bypasses rather than risking a stale object. *)

let all_chars p s = String.for_all p s

let is_lower_alnum c = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')

let is_name_char c = is_lower_alnum c || c = '-'

(** Values of [-f]/[-m] flags that cannot be paths: no [/], no [.]. *)
let is_value_char c =
  is_name_char c || (c >= 'A' && c <= 'Z') || c = '_' || c = '+' || c = ','

(** Words in a [-f]/[-m] flag name that mark a flag reading a file. *)
let file_words =
  [
    "profile";
    "list";
    "file";
    "module";
    "bitcode";
    "embed";
    "dir";
    "path";
    "sanitize";
    "plugin";
    "pass";
    "include";
    "sysroot";
    "config";
    "prefix-map";
    "ms-";
  ]

let contains ~sub s =
  let n = String.length s and k = String.length sub in
  let rec scan i = i + k <= n && (String.sub s i k = sub || scan (i + 1)) in
  scan 0

(** [-fname] or [-fname=value] (and [-m]) whose name is lowercase letters,
    digits and [-], holds none of {!file_words}, and whose value holds no path
    character. *)
let safe_flag body =
  let name, value =
    match String.index_opt body '=' with
    | Some i ->
        ( String.sub body 0 i,
          Some (String.sub body (i + 1) (String.length body - i - 1)) )
    | None -> (body, None)
  in
  name <> ""
  && all_chars is_name_char name
  && (not (List.exists (fun w -> contains ~sub:w name) file_words))
  && match value with None -> true | Some v -> all_chars is_value_char v

let rest ~prefix s =
  String.sub s (String.length prefix) (String.length s - String.length prefix)

(** Options that cannot make the compiler read a file:
    - [-D...] and [-U...] (macros);
    - [-O], [-O<letters or digits>];
    - [-std=<letters, digits, +>];
    - [-W<name>] with a lowercase name of letters, digits, [-] and an optional
      [=value] of the same (so not [-Wp,...] nor [-Wa,...]); [-w]; [-g] and
      [-g<letters, digits, ->];
    - [-f]/[-m] flags accepted by {!safe_flag}. *)
let safe_option opt =
  let starts prefix = has_prefix ~prefix opt in
  if String.exists (fun c -> c = '\n' || c = '\r') opt then false
  else if starts "-D" || starts "-U" then true
  else if starts "-O" then all_chars is_lower_alnum (rest ~prefix:"-O" opt)
  else if starts "-std=" then
    all_chars (fun c -> is_lower_alnum c || c = '+') (rest ~prefix:"-std=" opt)
  else if opt = "-w" then true
  else if starts "-W" then
    let body = rest ~prefix:"-W" opt in
    body <> "" && all_chars (fun c -> is_name_char c || c = '=') body
  else if starts "-g" then all_chars is_name_char (rest ~prefix:"-g" opt)
  else if starts "-f" then safe_flag (rest ~prefix:"-f" opt)
  else if starts "-m" then safe_flag (rest ~prefix:"-m" opt)
  else false

(** Whitespace-separated words of an option string such as
    [HIPRTC_COMPILE_OPTIONS_APPEND]. *)
let words s =
  String.split_on_char
    ' '
    (String.map (function '\t' | '\n' | '\r' -> ' ' | c -> c) s)
  |> List.filter (( <> ) "")

let is_space c = c = ' ' || c = '\t' || c = '\012' || c = '\011'

let drop_spaces s i =
  let n = String.length s in
  let rec go i = if i < n && is_space s.[i] then go (i + 1) else i in
  go i

(** The source with line splices removed and every line end turned into [\n]: a
    backslash, optional blanks, then [\r\n], [\n] or a lone [\r] is a splice
    (clang accepts the blanks, with a warning); other [\r\n] and [\r] end a
    line. *)
let spliced source =
  let b = Buffer.create (String.length source) in
  let n = String.length source in
  let line_end i =
    if
      i + 1 < n
      && ((source.[i] = '\r' && source.[i + 1] = '\n')
         || (source.[i] = '\n' && source.[i + 1] = '\r'))
    then Some (i + 2)
    else if i < n && (source.[i] = '\n' || source.[i] = '\r') then Some (i + 1)
    else None
  in
  let rec go i =
    if i < n then
      match source.[i] with
      | '\\' -> (
          let j = drop_spaces source (i + 1) in
          match line_end j with
          | Some k -> go k
          | None ->
              Buffer.add_char b '\\' ;
              go (i + 1))
      | '\r' ->
          Buffer.add_char b '\n' ;
          go (match line_end i with Some k -> k | None -> i + 1)
      | c ->
          Buffer.add_char b c ;
          go (i + 1)
  in
  go 0 ;
  Buffer.contents b

(** [#include <name>] alone on its line, in its plainest spelling: [#] first
    (after blanks), blanks, [include], blanks, [<], a name that does not start
    with [/] and holds no [..], [>], then only blanks. A system header that
    belongs to the toolchain the key already covers. *)
let plain_system_include line =
  let n = String.length line in
  let expect s i =
    let k = String.length s in
    if i + k <= n && String.sub line i k = s then Some (i + k) else None
  in
  let ( let* ) = Option.bind in
  let check =
    let* i = expect "#" (drop_spaces line 0) in
    let* i = expect "include" (drop_spaces line i) in
    let* i = expect "<" (drop_spaces line i) in
    let* close = String.index_from_opt line i '>' in
    let name = String.sub line i (close - i) in
    if
      name <> ""
      && name.[0] <> '/'
      && (not (contains ~sub:".." name))
      && (not (String.contains name '<'))
      && drop_spaces line (close + 1) = n
    then Some ()
    else None
  in
  Option.is_some check

(** Identifiers whose presence as a whole word anywhere in the spliced source,
    outside a {!plain_system_include} line, may mean the preprocessor reads a
    file ([#include], [#import], [#embed], in any spelling: comments, digraphs
    and splices do not matter since only the word is looked for), and
    identifiers that do so wherever they appear. A kernel that merely uses such
    a word as a whole identifier or in a comment loses the cache, nothing else;
    [embed_tokens] or [included] do not count. *)
let directive_words = ["include"; "import"; "embed"]

let file_identifiers =
  ["include_next"; "include_alias"; "__has_include"; "__has_embed"; "incbin"]

let is_ident_char c =
  (c >= 'a' && c <= 'z')
  || (c >= 'A' && c <= 'Z')
  || (c >= '0' && c <= '9')
  || c = '_'

(** [word] occurs in [s] with no identifier character on either side. *)
let has_word ~word s =
  let n = String.length s and k = String.length word in
  let rec scan i =
    if i + k > n then false
    else if
      String.sub s i k = word
      && (i = 0 || not (is_ident_char s.[i - 1]))
      && (i + k = n || not (is_ident_char s.[i + k]))
    then true
    else scan (i + 1)
  in
  scan 0

(** Trigraphs [??=] ([#]) and [??/] (backslash) let a directive or a splice be
    spelled without those characters under [-std=c++14] or [-ftrigraphs]. *)
let trigraphs = ["??="; "??/"]

(** Inline-assembly keywords. The assembler decodes the template's escapes, so a
    template can spell [.incbin] or [.include] in a way no word search sees;
    only the empty template Sarek emits ([asm volatile("" : ...)], the f16
    narrowing barrier) is accepted. *)
let asm_keywords = ["asm"; "__asm"; "__asm__"]

let asm_qualifiers =
  ["volatile"; "__volatile__"; "__volatile"; "inline"; "goto"]

(** Every whole-word [asm] in [text] is followed (after blanks and qualifiers)
    by [(], blanks, [""], blanks, then [:] or [)]. *)
let only_empty_asm text =
  let n = String.length text in
  let word_at i w =
    let k = String.length w in
    i + k <= n
    && String.sub text i k = w
    && (i + k = n || not (is_ident_char text.[i + k]))
  in
  let rec skip_qualifiers i =
    let i = drop_spaces text i in
    match List.find_opt (word_at i) asm_qualifiers with
    | Some q -> skip_qualifiers (i + String.length q)
    | None -> i
  in
  let empty_template_at i =
    let i = skip_qualifiers i in
    i < n
    && text.[i] = '('
    &&
    let i = drop_spaces text (i + 1) in
    i + 1 < n
    && text.[i] = '"'
    && text.[i + 1] = '"'
    &&
    let i = drop_spaces text (i + 2) in
    i < n && (text.[i] = ':' || text.[i] = ')')
  in
  let rec scan i =
    if i >= n then true
    else if i > 0 && is_ident_char text.[i - 1] then scan (i + 1)
    else
      match List.find_opt (word_at i) asm_keywords with
      | Some w ->
          empty_template_at (i + String.length w) && scan (i + String.length w)
      | None -> scan (i + 1)
  in
  scan 0

(** Token pasting ([##], digraph [%:%:]) can build any identifier, an [asm] or a
    [__has_include] among them, from pieces no word search sees. Without it,
    every identifier after preprocessing appears literally in the source or in a
    [-D] value, which is what makes the word rules below sound. *)
let token_pastes = ["##"; "%:%:"]

(** [source_reads_file text]: applied to the kernel source and to each [-D]
    value separately (see {!bypass_reason}). *)
let source_reads_file source =
  let text = spliced source in
  List.exists (fun t -> contains ~sub:t text) token_pastes
  || (not (only_empty_asm (String.map (function '\n' -> ' ' | c -> c) text)))
  || List.exists (fun t -> contains ~sub:t text) trigraphs
  || List.exists (fun w -> contains ~sub:w text) file_identifiers
  || String.split_on_char '\n' text
     |> List.exists (fun line ->
         (not (plain_system_include line))
         && List.exists (fun word -> has_word ~word line) directive_words)

(** Environment variables that add include directories, toolchain programs or a
    configuration file behind the options: set and non-empty, they bypass. *)
let bypass_env_vars =
  [
    "CPATH";
    "C_INCLUDE_PATH";
    "CPLUS_INCLUDE_PATH";
    "OBJCPLUS_INCLUDE_PATH";
    "COMPILER_PATH";
    "CLANG_CONFIG_PATH";
  ]

(** Environment variables whose words are hiprtc options. *)
let option_env_vars =
  [
    "HIPRTC_COMPILE_OPTIONS_APPEND";
    "HIPRTC_LINK_OPTIONS_APPEND";
    "RC_DEBUG_OPTIONS";
  ]

(** Why this compilation does not use the disk cache, or [None] if it may:
    - a caller option outside {!safe_option}, or a word of an {!option_env_vars}
      variable in [env] outside it;
    - a non-empty {!bypass_env_vars} variable in [env];
    - {!source_reads_file} on the source and the [-D] values. [env] is
      [(name, value)] pairs. *)
let bypass_reason ?(env = []) ~options ~source () =
  let value v = Option.join (List.assoc_opt v env) in
  let env_words =
    List.concat_map
      (fun v -> Option.fold ~none:[] ~some:words (value v))
      option_env_vars
  in
  match List.find_opt (fun o -> not (safe_option o)) (options @ env_words) with
  | Some o -> Some (Printf.sprintf "option %S" o)
  | None -> (
      match
        List.find_opt
          (fun v -> match value v with Some s -> s <> "" | None -> false)
          bypass_env_vars
      with
      | Some v -> Some (Printf.sprintf "environment variable %s" v)
      | None ->
          (* A [-D] value is expanded into the source: the word rules must
             see it too. *)
          let macro_values =
            List.filter_map
              (fun o ->
                if has_prefix ~prefix:"-D" o then Some (rest ~prefix:"-D" o)
                else None)
              (options @ env_words)
          in
          if List.exists source_reads_file (source :: macro_values) then
            Some "the source may include or embed a file"
          else None)

let bypasses ?env ~options ~source () =
  Option.is_some (bypass_reason ?env ~options ~source ())

(** {1 Entries} *)

(** An entry is the code object prefixed by its own MD5, so a truncated or
    bit-rotted file is rejected here instead of being handed to the driver. MD5
    is for corruption, not for an adversary (the directory must be trusted, see
    {!Cache.trusted_dir}). *)
let seal code = Digest.string code ^ code

let digest_length = 16

let unseal entry =
  let length = String.length entry in
  if length <= digest_length then None
  else
    let code = String.sub entry digest_length (length - digest_length) in
    if String.equal (String.sub entry 0 digest_length) (Digest.string code) then
      Some code
    else None
