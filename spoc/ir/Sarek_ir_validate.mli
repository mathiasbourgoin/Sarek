(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** Static checks shared by every backend and the IR Interpreter. *)

open Sarek_ir_types

type error =
  | Assigned_loop_variable of {name : string; id : int; context : string}

(** Validate one statement. [context] labels the statement in diagnostics. *)
val validate_stmt : ?context:string -> stmt -> (unit, error) result

(** Validate the kernel body and all helper bodies. *)
val validate_kernel : kernel -> (unit, error) result

(** Format an error with the kernel name and its body/helper context. *)
val error_message : kernel_name:string -> error -> string
