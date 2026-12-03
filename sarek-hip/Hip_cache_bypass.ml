(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * HIP persistent code-object cache - when a compilation must not use it (#481).
 *
 * Pure: the options, the source and the relevant environment values are
 * passed in. [Hip_code_cache.key] consults {!bypass_reason} before keying.
 ******************************************************************************)

let has_prefix ~prefix s =
  String.length s >= String.length prefix
  && String.sub s 0 (String.length prefix) = prefix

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

(** The headers a plain include may name and keep the cache: the ones Sarek's
    generated source names. Both sit in an arm hiprtc never takes (the f16
    guard, the CUDA arm of the cooperative-matrix preamble), and hiprtc has no
    default search path (Sarek_ir_cuda notes it cannot find even
    [hip/hip_fp16.h]), so a hand-written unguarded include of either fails
    rather than reading a file. Any other header bypasses: a toolchain header
    may define a token-pasting macro (ROCm's [helpers.hpp], clang's
    [InstrProfData.inc]), which would build words the rules below cannot see. *)
let allowed_headers = ["cuda_fp16.h"; "mma.h"]

(** [#include <name>] alone on its line, in its plainest spelling: [#] first
    (after blanks), blanks, [include], blanks, [<], one of {!allowed_headers},
    [>], then only blanks. *)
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
    if List.mem name allowed_headers && drop_spaces line (close + 1) = n then
      Some ()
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
let directive_words = ["include"; "import"; "embed"; "dependency"]

(** Identifiers that bypass wherever they appear, as substrings: file reads, and
    the clock macros, whose value a cached object would freeze. *)
let file_identifiers =
  [
    "include_next";
    "include_alias";
    "__has_include";
    "__has_embed";
    "incbin";
    "__DATE__";
    "__TIME__";
    "__TIMESTAMP__";
  ]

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
