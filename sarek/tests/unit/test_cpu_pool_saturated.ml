(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* When the runtime has no domain left for a single worker, the block pool is
   not created (a cached pool without workers would collect the groups of every
   launch in its ready queue and nothing would drain them): launches run on the
   calling domain, give correct results, report their first error, and leave no
   pool or reaper live. Run under [OCAMLRUNPARAM=d=8], where the test holds the
   7 domains besides the main one. *)

let occupied = 7

let fail msg =
  prerr_endline ("FAIL: " ^ msg) ;
  exit 1

let () =
  if Sys.getenv_opt "OCAMLRUNPARAM" <> Some "d=8" then begin
    print_endline "SKIP: needs OCAMLRUNPARAM=d=8" ;
    exit 0
  end ;
  let release = Atomic.make false in
  let hold () =
    while not (Atomic.get release) do
      Unix.sleepf 0.001
    done
  in
  let blockers = List.init occupied (fun _ -> Domain.spawn hold) in
  let n = 16 in
  for round = 1 to 50 do
    let out = Array.make n 0 in
    Sarek_interp.Cpu_domain_pool.run n (fun i -> out.(i) <- (i + 1) * round) ;
    Array.iteri
      (fun i v -> if v <> (i + 1) * round then fail "wrong result inline")
      out
  done ;
  (match
     Sarek_interp.Cpu_domain_pool.run n (fun i ->
         if i = 3 then failwith "task 3")
   with
  | () -> fail "the task error was lost"
  | exception Failure msg -> if msg <> "task 3" then fail msg) ;
  if Sarek_interp.Cpu_pool_lifecycle.any_live () then
    fail "a pool or the reaper was left live" ;
  Atomic.set release true ;
  List.iter Domain.join blockers ;
  print_endline "OK: saturated runtime, launches ran inline, no pool cached"
