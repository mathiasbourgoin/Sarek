(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** Framework_cache hardening (#587): symlinks, permissions, parent directory,
    check-then-use, no [Unix_error] escaping. Every test runs in a private cache
    root. *)

open Spoc_framework_registry

let rec delete_tree path =
  match Unix.lstat path with
  | exception Unix.Unix_error _ -> ()
  | {Unix.st_kind = Unix.S_DIR; _} ->
      (try Unix.chmod path 0o700 with Unix.Unix_error _ -> ()) ;
      Array.iter
        (fun f -> delete_tree (Filename.concat path f))
        (Sys.readdir path) ;
      Unix.rmdir path
  | _ -> Sys.remove path

let fresh_root () =
  let root = Filename.temp_file "framework-cache-hardening" "" in
  Sys.remove root ;
  Unix.mkdir root 0o700 ;
  at_exit (fun () -> try delete_tree root with Unix.Unix_error _ -> ()) ;
  Unix.putenv "XDG_CACHE_HOME" root ;
  root

let write_file path ~perm data =
  let fd =
    Unix.openfile path [Unix.O_WRONLY; Unix.O_CREAT; Unix.O_TRUNC] perm
  in
  ignore (Unix.write_substring fd data 0 (String.length data)) ;
  Unix.close fd ;
  Unix.chmod path perm

let check_get msg expected key =
  Alcotest.(check (option string)) msg expected (Framework_cache.get ~key)

let test_normal_path () =
  let _ = fresh_root () in
  Framework_cache.put ~key:"normal" ~data:"payload" ;
  check_get "round trip" (Some "payload") "normal" ;
  let path = Filename.concat (Framework_cache.get_cache_dir ()) "normal" in
  Alcotest.(check int)
    "entry mode"
    0o600
    ((Unix.stat path).Unix.st_perm land 0o777)

let test_symlinked_dir_refused () =
  let root = fresh_root () in
  let elsewhere = Filename.concat root "elsewhere" in
  Unix.mkdir elsewhere 0o700 ;
  write_file (Filename.concat elsewhere "planted") ~perm:0o600 "evil" ;
  Unix.symlink elsewhere (Filename.concat root "spoc") ;
  check_get "entry behind a symlinked spoc" None "planted" ;
  Framework_cache.put ~key:"fresh" ~data:"x" ;
  Alcotest.(check bool)
    "nothing written through the symlink"
    false
    (Sys.file_exists (Filename.concat elsewhere "fresh"))

let test_dangling_symlinked_dir_refused () =
  let root = fresh_root () in
  Unix.symlink (Filename.concat root "nowhere") (Filename.concat root "spoc") ;
  Framework_cache.put ~key:"k" ~data:"x" ;
  check_get "no cache behind a dangling symlink" None "k" ;
  Alcotest.(check bool)
    "target not created"
    false
    (Sys.file_exists (Filename.concat root "nowhere"))

let test_symlinked_entry_refused () =
  let root = fresh_root () in
  let dir = Framework_cache.get_cache_dir () in
  let target = Filename.concat root "target" in
  write_file target ~perm:0o600 "evil" ;
  Unix.symlink target (Filename.concat dir "linked") ;
  check_get "symlinked entry" None "linked" ;
  Framework_cache.put ~key:"linked" ~data:"good" ;
  Alcotest.(check string)
    "put replaced the link, not its target"
    "evil"
    (In_channel.with_open_bin target In_channel.input_all) ;
  check_get "entry now regular" (Some "good") "linked"

let test_writable_entry_refused () =
  let _ = fresh_root () in
  let dir = Framework_cache.get_cache_dir () in
  List.iter
    (fun perm ->
      let key = Printf.sprintf "perm_%o" perm in
      write_file (Filename.concat dir key) ~perm "data" ;
      check_get (Printf.sprintf "mode %o refused" perm) None key)
    [0o620; 0o602; 0o666]

let test_writable_dir_refused () =
  let _ = fresh_root () in
  Framework_cache.put ~key:"k" ~data:"x" ;
  let dir = Framework_cache.get_cache_dir () in
  List.iter
    (fun perm ->
      Unix.chmod dir perm ;
      check_get (Printf.sprintf "dir mode %o" perm) None "k" ;
      Unix.chmod dir 0o700)
    [0o770; 0o707; 0o777] ;
  check_get "trusted again" (Some "x") "k"

let test_parent_writable_refused () =
  let root = fresh_root () in
  Framework_cache.put ~key:"k" ~data:"x" ;
  Unix.chmod root 0o777 ;
  Fun.protect
    ~finally:(fun () -> Unix.chmod root 0o700)
    (fun () ->
      check_get "parent world-writable" None "k" ;
      Framework_cache.put ~key:"other" ~data:"y" ;
      Unix.chmod root 0o770 ;
      check_get "parent group-writable" None "k" ;
      Unix.chmod root 0o1777 ;
      check_get "parent sticky is accepted" (Some "x") "k")

let test_parent_problem_policy () =
  let st = Unix.stat (fresh_root ()) in
  let uid = Unix.getuid () in
  let problem ?(owner = uid) perm =
    Framework_cache.parent_problem
      ~uid
      {st with Unix.st_perm = perm; Unix.st_uid = owner}
    <> None
  in
  Alcotest.(check bool) "0700 ok" false (problem 0o700) ;
  Alcotest.(check bool) "0755 ok" false (problem 0o755) ;
  Alcotest.(check bool) "0777 refused" true (problem 0o777) ;
  Alcotest.(check bool) "1777 ok" false (problem 0o1777) ;
  Alcotest.(check bool) "root owned 1777 ok" false (problem ~owner:0 0o1777) ;
  Alcotest.(check bool) "root owned 0755 ok" false (problem ~owner:0 0o755) ;
  Alcotest.(check bool)
    "other user's parent refused"
    true
    (problem ~owner:(uid + 1) 0o755)

(* An entry replaced between the lstat and the open is seen as a different
   device/inode by the descriptor check. *)
let test_swapped_entry_refused () =
  let root = fresh_root () in
  let a = Filename.concat root "a" and b = Filename.concat root "b" in
  write_file a ~perm:0o600 "a" ;
  write_file b ~perm:0o600 "b" ;
  let sa = Unix.lstat a and sb = Unix.lstat b in
  Alcotest.(check bool) "same file" true (Framework_cache.same_file sa sa) ;
  Alcotest.(check bool) "swapped file" false (Framework_cache.same_file sa sb) ;
  let uid = Unix.getuid () in
  Alcotest.(check bool)
    "an opened directory is refused"
    true
    (Framework_cache.entry_problem ~uid (Unix.stat root) <> None) ;
  Alcotest.(check bool)
    "other owner refused"
    true
    (Framework_cache.entry_problem ~uid:(uid + 1) sa <> None) ;
  Alcotest.(check (option string))
    "same inode accepted"
    None
    (Framework_cache.opened_entry_problem ~uid ~before:sa sa) ;
  Alcotest.(check (option string))
    "different inode refused"
    (Some "replaced while being opened")
    (Framework_cache.opened_entry_problem ~uid ~before:sa sb) ;
  match Framework_cache.read_entry ~uid a with
  | Framework_cache.Found "a" -> ()
  | _ -> Alcotest.fail "regular entry should be found"

let test_special_entry_refused () =
  let _ = fresh_root () in
  let dir = Framework_cache.get_cache_dir () in
  Unix.mkfifo (Filename.concat dir "fifo") 0o600 ;
  check_get "fifo entry is refused, not opened" None "fifo" ;
  Unix.mkdir (Filename.concat dir "subdir") 0o700 ;
  check_get "directory entry refused" None "subdir"

(* Mode 000 does not stop root (CI containers): there only the absence of an
   exception is checked, the miss is asserted for ordinary users. *)
let check_denied msg key =
  if Unix.geteuid () = 0 then begin
    Printf.printf "note: running as root, %s: only checking no exception\n" msg ;
    ignore (Framework_cache.get ~key)
  end
  else check_get msg None key

let test_no_unix_error_escapes () =
  let root = fresh_root () in
  Framework_cache.put ~key:"k" ~data:"x" ;
  let dir = Framework_cache.get_cache_dir () in
  Fun.protect
    ~finally:(fun () ->
      Unix.chmod root 0o700 ;
      Unix.chmod dir 0o700)
    (fun () ->
      Unix.chmod dir 0o000 ;
      check_denied "unreadable cache dir" "k" ;
      Framework_cache.put ~key:"k2" ~data:"y" ;
      Unix.chmod dir 0o700 ;
      Unix.chmod root 0o000 ;
      check_denied "unreadable parent" "k" ;
      Framework_cache.put ~key:"k3" ~data:"z") ;
  let blocker = Filename.concat root "blocker" in
  write_file blocker ~perm:0o600 "" ;
  Unix.putenv "XDG_CACHE_HOME" blocker ;
  check_get "cache root under a regular file" None "k" ;
  Framework_cache.put ~key:"k" ~data:"x" ;
  Alcotest.(check bool)
    "get_cache_dir raises Framework_error, not Unix_error"
    true
    (match Framework_cache.get_cache_dir () with
    | _ -> false
    | exception Framework_error.Framework_error _ -> true)

let () =
  Alcotest.run
    "Framework_cache_hardening"
    [
      ( "hardening",
        [
          Alcotest.test_case "normal path" `Quick test_normal_path;
          Alcotest.test_case "symlinked dir" `Quick test_symlinked_dir_refused;
          Alcotest.test_case
            "dangling symlinked dir"
            `Quick
            test_dangling_symlinked_dir_refused;
          Alcotest.test_case
            "symlinked entry"
            `Quick
            test_symlinked_entry_refused;
          Alcotest.test_case "writable entry" `Quick test_writable_entry_refused;
          Alcotest.test_case "writable dir" `Quick test_writable_dir_refused;
          Alcotest.test_case
            "writable parent"
            `Quick
            test_parent_writable_refused;
          Alcotest.test_case "parent policy" `Quick test_parent_problem_policy;
          Alcotest.test_case "swapped entry" `Quick test_swapped_entry_refused;
          Alcotest.test_case "special entry" `Quick test_special_entry_refused;
          Alcotest.test_case "no Unix_error" `Quick test_no_unix_error_escapes;
        ] );
    ]
