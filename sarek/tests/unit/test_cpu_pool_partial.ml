(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* A pool created when the runtime has fewer free domains than it asks for
   keeps the workers it got instead of raising. Run under [OCAMLRUNPARAM=d=8]:
   the test occupies 6 domains itself, so with the main domain 1 is free; the
   pool asks for 2. [spawn_workers] must return the one worker it could start,
   and a launch on the Native thread pool then runs on it. *)

let occupied = 6

let () =
  if Sys.getenv_opt "OCAMLRUNPARAM" <> Some "d=8" then begin
    print_endline "SKIP: needs OCAMLRUNPARAM=d=8" ;
    exit 0
  end ;
  Unix.putenv "SAREK_DOMAIN_COUNT" "1000" ;
  let release = Atomic.make false in
  let release_blockers = Atomic.make false in
  let hold flag () =
    while not (Atomic.get flag) do
      Unix.sleepf 0.001
    done
  in
  let blockers =
    List.init occupied (fun _ -> Domain.spawn (hold release_blockers))
  in
  (* Asked for 5, one domain is free. *)
  let workers =
    Sarek_interp.Cpu_pool_lifecycle.spawn_workers
      5
      (fun _ -> hold release ())
      ~abort:(fun () -> Atomic.set release true)
  in
  let got = Array.length workers in
  Atomic.set release true ;
  Array.iter Domain.join workers ;
  if got <> 1 then begin
    Printf.eprintf "FAIL: spawn_workers kept %d workers, expected 1\n" got ;
    exit 1
  end ;
  (* Only the 6 blockers remain: one slot for the pool. *)
  let arr = Array.make Cpu_pool_workload.elements 0 in
  match
    Sarek.Sarek_cpu_runtime.run_threadpool
      ~has_barriers:false
      ~block:Cpu_pool_workload.block
      ~grid:Cpu_pool_workload.grid
      Cpu_pool_workload.increment
      arr
  with
  | () ->
      Atomic.set release_blockers true ;
      List.iter Domain.join blockers ;
      if Array.exists (fun v -> v <> 1) arr then begin
        prerr_endline "FAIL: the partial pool gave a wrong result" ;
        exit 1
      end ;
      print_endline "OK: partial pool kept its workers and ran the launch"
  | exception Failure msg ->
      Printf.eprintf "FAIL: pool creation raised Failure %S\n" msg ;
      exit 1
