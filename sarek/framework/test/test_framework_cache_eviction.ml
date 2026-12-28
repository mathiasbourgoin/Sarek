(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** Framework_cache size budget and stale temporary files (#586). Every test
    runs in a private cache root. Entry ages are set with [Unix.utimes], so no
    test sleeps. *)

open Spoc_framework_registry

let rec delete_tree path =
  match Unix.lstat path with
  | exception Unix.Unix_error _ -> ()
  | {Unix.st_kind = Unix.S_DIR; _} ->
      Array.iter
        (fun f -> delete_tree (Filename.concat path f))
        (Sys.readdir path) ;
      Unix.rmdir path
  | _ -> Sys.remove path

(** A fresh cache root with a budget of [max_mb] MiB; returns the [spoc]
    directory. *)
let fresh_cache ~max_mb =
  let root = Filename.temp_file "framework-cache-eviction" "" in
  Sys.remove root ;
  Unix.mkdir root 0o700 ;
  at_exit (fun () -> try delete_tree root with Unix.Unix_error _ -> ()) ;
  Unix.putenv "XDG_CACHE_HOME" root ;
  (* The caller's [SAREK_DISK_CACHE=0] would turn every store off. *)
  Unix.putenv "SAREK_DISK_CACHE" "" ;
  Unix.putenv "SAREK_DISK_CACHE_MAX_MB" max_mb ;
  Framework_cache.get_cache_dir ()

let kib = 1024

let block n = String.make (n * kib) 'x'

(** Set the last use of [name] to [seconds] before now. *)
let age dir name seconds =
  let time = Unix.gettimeofday () -. seconds in
  Unix.utimes (Filename.concat dir name) time time

let exists dir name = Sys.file_exists (Filename.concat dir name)

let check_present dir expected name =
  Alcotest.(check bool) name expected (exists dir name)

let write_file path data =
  Out_channel.with_open_gen
    [Open_wronly; Open_creat; Open_trunc; Open_binary]
    0o600
    path
    (fun oc -> output_string oc data)

(* Three 400 KiB entries do not fit 1 MiB: the oldest goes. *)
let test_oldest_evicted () =
  let dir = fresh_cache ~max_mb:"1" in
  Framework_cache.put ~key:"old" ~data:(block 400) ;
  Framework_cache.put ~key:"recent" ~data:(block 400) ;
  age dir "old" 200.0 ;
  age dir "recent" 100.0 ;
  Framework_cache.put ~key:"new" ~data:(block 400) ;
  check_present dir false "old" ;
  check_present dir true "recent" ;
  check_present dir true "new"

(* A hit makes the older entry the recently used one. *)
let test_hit_protects () =
  let dir = fresh_cache ~max_mb:"1" in
  Framework_cache.put ~key:"first" ~data:(block 400) ;
  Framework_cache.put ~key:"second" ~data:(block 400) ;
  age dir "first" 200.0 ;
  age dir "second" 100.0 ;
  Alcotest.(check bool) "hit" true (Framework_cache.get ~key:"first" <> None) ;
  Framework_cache.put ~key:"third" ~data:(block 400) ;
  check_present dir true "first" ;
  check_present dir false "second" ;
  check_present dir true "third"

let test_under_budget_kept () =
  let dir = fresh_cache ~max_mb:"1" in
  Framework_cache.put ~key:"a" ~data:(block 400) ;
  age dir "a" 1000000.0 ;
  Framework_cache.put ~key:"b" ~data:(block 400) ;
  check_present dir true "a" ;
  check_present dir true "b"

let test_oversized_entry_kept () =
  let dir = fresh_cache ~max_mb:"1" in
  Framework_cache.put ~key:"small" ~data:(block 10) ;
  age dir "small" 100.0 ;
  Framework_cache.put ~key:"huge" ~data:(block 2048) ;
  check_present dir false "small" ;
  check_present dir true "huge"

let test_zero_is_unlimited () =
  let dir = fresh_cache ~max_mb:"0" in
  List.iter
    (fun key -> Framework_cache.put ~key ~data:(block 1024))
    ["a"; "b"; "c"] ;
  List.iter (check_present dir true) ["a"; "b"; "c"]

(** An entry of [mb] MiB, last used 100 s ago. The file is sparse: it counts its
    full size against the budget without using the disk. *)
let sparse_entry dir name ~mb =
  let fd =
    Unix.openfile
      (Filename.concat dir name)
      [Unix.O_WRONLY; Unix.O_CREAT; Unix.O_EXCL]
      0o600
  in
  Unix.ftruncate fd (mb * kib * kib) ;
  Unix.close fd ;
  age dir name 100.0

(* A value that is not a whole number means the default, 512 MiB: an older entry
   stays at 511 MiB and is evicted at 513 MiB. *)
let test_bad_value_is_default () =
  List.iter
    (fun max_mb ->
      List.iter
        (fun (mb, kept) ->
          let dir = fresh_cache ~max_mb in
          sparse_entry dir "old" ~mb ;
          Framework_cache.put ~key:"new" ~data:"x" ;
          check_present dir kept "old" ;
          (* Do not keep every large file until exit: without sparse files
             they would add up to gigabytes. *)
          delete_tree (Filename.dirname dir))
        [(511, true); (513, false)])
    [""; "-1"; "1MB"; "0x1"; "1_0"]

(* A whole number too large to count in bytes means no limit, whether or not it
   still fits in an [int]. *)
let test_huge_value_is_unlimited () =
  List.iter
    (fun max_mb ->
      let dir = fresh_cache ~max_mb in
      sparse_entry dir "old" ~mb:513 ;
      Framework_cache.put ~key:"new" ~data:"x" ;
      check_present dir true "old" ;
      delete_tree (Filename.dirname dir))
    [
      string_of_int ((max_int / (kib * kib)) + 1);
      string_of_int max_int;
      String.make 30 '9';
    ]

let test_stale_temp_removed () =
  let dir = fresh_cache ~max_mb:"1" in
  let temp name seconds =
    write_file (Filename.concat dir name) "partial" ;
    age dir name seconds
  in
  temp ".entry000001.tmp" 7200.0 ;
  temp ".entry000002.tmp" 60.0 ;
  Framework_cache.put ~key:"k" ~data:"x" ;
  check_present dir false ".entry000001.tmp" ;
  check_present dir true ".entry000002.tmp"

(* Only the cache's own files are candidates, however old. *)
let test_foreign_files_left_alone () =
  let dir = fresh_cache ~max_mb:"1" in
  write_file (Filename.concat dir ".hidden") (block 2048) ;
  write_file (Filename.concat dir "not a key") (block 2048) ;
  let sub = Filename.concat dir "subdir" in
  Unix.mkdir sub 0o700 ;
  let target = Filename.concat dir "not a key" in
  Unix.symlink target (Filename.concat dir "link") ;
  age dir ".hidden" 1000000.0 ;
  age dir "not a key" 1000000.0 ;
  Framework_cache.put ~key:"k" ~data:(block 2048) ;
  List.iter (check_present dir true) [".hidden"; "not a key"; "subdir"; "k"] ;
  Alcotest.(check bool)
    "link"
    true
    ((Unix.lstat (Filename.concat dir "link")).Unix.st_kind = Unix.S_LNK) ;
  (* The eviction rechecks each entry, so a [scan] that followed the link would
     still leave it in place: check what [scan] lists. *)
  Alcotest.(check (list string))
    "scanned"
    ["k"]
    (List.map
       (fun (e : Framework_cache.cached_file) -> e.name)
       (Framework_cache.scan ~uid:(Unix.getuid ()) dir))

(* The next three tests change an entry between the scan and the eviction, as
   another process can. The entries are stored with no budget and [evict] is
   given one by hand: three 400 KiB entries against 1 MiB, "old" first. *)
let scanned_entries () =
  let dir = fresh_cache ~max_mb:"0" in
  List.iter
    (fun key -> Framework_cache.put ~key ~data:(block 400))
    ["old"; "next"; "new"] ;
  age dir "old" 200.0 ;
  age dir "next" 100.0 ;
  (dir, Framework_cache.scan ~uid:(Unix.getuid ()) dir)

let evict_to_1mib dir entries =
  Framework_cache.evict ~budget:(kib * kib) ~keep:"new" dir entries

(* A hit entry stays and the next oldest goes instead. *)
let test_hit_after_scan () =
  let dir, entries = scanned_entries () in
  Alcotest.(check bool) "hit" true (Framework_cache.get ~key:"old" <> None) ;
  evict_to_1mib dir entries ;
  check_present dir true "old" ;
  check_present dir false "next" ;
  check_present dir true "new"

(* A replaced entry stays and counts at its new size, so nothing has to go. *)
let test_replaced_after_scan () =
  let dir, entries = scanned_entries () in
  Framework_cache.write_atomically
    ~dir
    ~filename:(Filename.concat dir "old")
    (block 10) ;
  evict_to_1mib dir entries ;
  List.iter (check_present dir true) ["old"; "next"; "new"]

(* A removed entry no longer counts, so nothing else has to go. *)
let test_removed_after_scan () =
  let dir, entries = scanned_entries () in
  Sys.remove (Filename.concat dir "old") ;
  evict_to_1mib dir entries ;
  List.iter (check_present dir true) ["next"; "new"]

let () =
  Alcotest.run
    "Framework_cache eviction"
    [
      ( "budget",
        [
          Alcotest.test_case "oldest evicted" `Quick test_oldest_evicted;
          Alcotest.test_case "hit protects" `Quick test_hit_protects;
          Alcotest.test_case "under budget" `Quick test_under_budget_kept;
          Alcotest.test_case "oversized entry" `Quick test_oversized_entry_kept;
          Alcotest.test_case "0 is unlimited" `Quick test_zero_is_unlimited;
          Alcotest.test_case "bad value" `Quick test_bad_value_is_default;
          Alcotest.test_case "huge value" `Quick test_huge_value_is_unlimited;
        ] );
      ( "changed since the scan",
        [
          Alcotest.test_case "hit" `Quick test_hit_after_scan;
          Alcotest.test_case "replaced" `Quick test_replaced_after_scan;
          Alcotest.test_case "removed" `Quick test_removed_after_scan;
        ] );
      ( "cleanup",
        [
          Alcotest.test_case "stale temp" `Quick test_stale_temp_removed;
          Alcotest.test_case
            "foreign files"
            `Quick
            test_foreign_files_left_alone;
        ] );
    ]
