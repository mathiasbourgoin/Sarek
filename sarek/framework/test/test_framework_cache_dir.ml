(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** Test suite for the Framework_cache directory: trust, creation, failure *)

open Spoc_framework_registry

let rec delete_tree path =
  if Sys.is_directory path then begin
    Array.iter
      (fun f -> delete_tree (Filename.concat path f))
      (Sys.readdir path) ;
    Sys.rmdir path
  end
  else Sys.remove path

(* Every test runs against a private cache root: never the developer's
   ~/.cache/spoc. *)
let fresh_root () =
  let root = Filename.temp_file "framework-cache-test" "" in
  Sys.remove root ;
  Unix.mkdir root 0o700 ;
  at_exit (fun () -> try delete_tree root with Sys_error _ -> ()) ;
  Unix.putenv "XDG_CACHE_HOME" root ;
  root

let (_ : string) = fresh_root ()

(* Cached OpenCL entries are native binaries a driver loads: a directory that
   other users can write to must not be read or written. *)
let test_untrusted_dir_refused () =
  let root = fresh_root () in
  let dir = Framework_cache.get_cache_dir () in
  Alcotest.(check string)
    "dir under the private root"
    root
    (Filename.dirname dir) ;
  let key = "untrusted_dir_key" in
  Framework_cache.put ~key ~data:"trusted" ;
  Unix.chmod dir 0o777 ;
  Fun.protect
    ~finally:(fun () -> Unix.chmod dir 0o700)
    (fun () ->
      Alcotest.(check (option string))
        "get refuses an existing entry in a world-writable dir"
        None
        (Framework_cache.get ~key) ;
      Framework_cache.put ~key:"second_key" ~data:"x" ;
      Alcotest.(check bool)
        "put writes nothing there"
        false
        (Sys.file_exists (Filename.concat dir "second_key"))) ;
  Alcotest.(check (option string))
    "closed again: entry readable"
    (Some "trusted")
    (Framework_cache.get ~key)

(* A fresh account or container may have no ~/.cache yet: the cache directory
   and its missing parents are created, each mode 0o700. *)
let test_missing_parents_created () =
  let root = fresh_root () in
  let base = Filename.concat (Filename.concat root "missing") "parent" in
  Unix.putenv "XDG_CACHE_HOME" base ;
  Fun.protect
    ~finally:(fun () -> ignore (fresh_root ()))
    (fun () ->
      Framework_cache.put ~key:"parents_key" ~data:"created" ;
      Alcotest.(check (option string))
        "an entry round-trips under created parents"
        (Some "created")
        (Framework_cache.get ~key:"parents_key") ;
      List.iter
        (fun dir ->
          Alcotest.(check int)
            (dir ^ " is mode 0o700")
            0o700
            ((Unix.stat dir).Unix.st_perm land 0o777))
        [Filename.concat root "missing"; base; Framework_cache.get_cache_dir ()])

(* A cache directory that cannot be created turns the cache off: get and put
   never raise, so no compilation fails because of the cache. *)
let test_uncreatable_dir_disables () =
  let root = fresh_root () in
  let file = Filename.concat root "a_file" in
  Out_channel.with_open_bin file (fun oc -> output_string oc "not a dir") ;
  Unix.putenv "XDG_CACHE_HOME" (Filename.concat file "sub") ;
  Fun.protect
    ~finally:(fun () -> ignore (fresh_root ()))
    (fun () ->
      let errors_before = (Framework_cache.get_stats ()).errors in
      Framework_cache.put ~key:"uncreatable_key" ~data:"x" ;
      Alcotest.(check (option string))
        "get reports a miss"
        None
        (Framework_cache.get ~key:"uncreatable_key") ;
      Alcotest.(check int)
        "each failed directory counts as an error"
        (errors_before + 2)
        (Framework_cache.get_stats ()).errors)

let () =
  let open Alcotest in
  run
    "Framework_cache_dir"
    [
      ( "directory",
        [
          test_case
            "World-writable cache dir is refused"
            `Quick
            test_untrusted_dir_refused;
          test_case
            "Missing parents are created 0o700"
            `Quick
            test_missing_parents_created;
          test_case
            "An uncreatable cache dir turns the cache off"
            `Quick
            test_uncreatable_dir_disables;
        ] );
    ]
