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

let () =
  Unix.putenv "SAREK_DOMAIN_COUNT" requested ;
  match Cpu_pool_workload.touch_every_pool () with
  | () -> print_endline "OK: every pool created under SAREK_DOMAIN_COUNT=1000"
  | exception Failure msg ->
      Printf.eprintf "FAIL: pool creation raised Failure %S\n" msg ;
      exit 1
