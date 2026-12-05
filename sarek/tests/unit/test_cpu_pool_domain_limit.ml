(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* The CPU worker pools never ask for more domains than the OCaml runtime
   allows (128 by default, [OCAMLRUNPARAM=d=N] otherwise, the main domain
   included). A machine with more cores than that (a 255-way CI host) used to
   make the first launch raise [Failure "failed to allocate domain"] from
   [Domain.spawn]. Here [SAREK_DOMAIN_COUNT] asks for far more workers than any
   limit, and one launch runs on every pool (the interpreter and Native block
   pool, the thread and parallel pools, a fission dispatcher) so that the pools
   also have to share the domains left. Run by dune with the default limit and
   with a small one. *)

let requested = "1000"

(* Sizes must not change where they fit: a request of 32 workers gets 32 under
   the default limit (a 32-thread host). Under [d=8] the pools share 5 domains
   (8 minus the main domain, the reaper and a dispatcher), 2 each. Dune runs
   this with OCAMLRUNPARAM set to "" (the default limit) and to "d=8"; for any
   other environment the expected size is derived from the limit the library
   reads. The variables that would also change a size are cleared here. *)
let () =
  Unix.putenv "SAREK_CPU_POOL_MAX_DOMAINS" "" ;
  Unix.putenv "SAREK_DOMAIN_COUNT" "32" ;
  let limit = Sarek_interp.Cpu_pool_lifecycle.domain_limit () in
  let got = Sarek_interp.Cpu_pool_lifecycle.domain_count ~default:4 () in
  let derived = min 32 (max 1 ((limit - 3 + 3) / 4)) in
  let expected =
    match Sys.getenv_opt "OCAMLRUNPARAM" with
    | Some "" -> 32
    | Some "d=8" -> 2
    | _ -> derived
  in
  if got <> expected then begin
    Printf.eprintf
      "FAIL: SAREK_DOMAIN_COUNT=32 gave %d workers, not %d (limit %d)\n"
      got
      expected
      limit ;
    exit 1
  end

let () =
  Unix.putenv "SAREK_CPU_POOL_MAX_DOMAINS" "" ;
  Unix.putenv "SAREK_DOMAIN_COUNT" requested ;
  match Cpu_pool_workload.touch_every_pool () with
  | () -> print_endline "OK: every pool created under SAREK_DOMAIN_COUNT=1000"
  | exception Failure msg ->
      Printf.eprintf "FAIL: pool creation raised Failure %S\n" msg ;
      exit 1
