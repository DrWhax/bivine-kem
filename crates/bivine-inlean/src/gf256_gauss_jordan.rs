//! Constant-time linear algebra, the Step-1 projection and the FO decision of
//! `bivine_kem::decaps_core` over `GF(2^8)` (`inlean::lean!`), with refinement proofs and a
//! decapsulation composition theorem.
//!
//! Six exported functions (27 verified functions in this crate in total):
//!
//! * [`gf_ct_right_nullspace_fixed_verified`] mirrors `decaps_core::ct_right_nullspace`
//!   (wrapped by `Matrix::ct_right_nullspace_fixed`): the fixed-schedule RREF with one-hot pivot
//!   rows followed by slot placement of up to `t` free-column kernel vectors; the flag is
//!   `slot_filled[0]` (`0` when `t = 0`).
//! * [`gf_ct_solve_colmajor_verified`] mirrors `decaps_core::ct_solve_colmajor`: column-major
//!   `[A | b]` with column stride `mp` and no row moves. Per column `c`: a one-hot pick of the
//!   first row that has a nonzero entry and no label yet (the row gets label `c`), the pivot
//!   column scaled to `pivot^-1` with `1` on the pivot row, the `axpy` elimination of columns
//!   `c+1..=k`, and `full &= found`. Then the consistency check (every unlabelled row has a zero
//!   right-hand side) and the read-out of `x[c]` from the row labelled `c`. Returns
//!   `(x, full & consistent)`.
//! * [`gf_ct_solve_unique_verified`] mirrors `decaps_core::ct_solve_unique` (wrapped by
//!   `Matrix::ct_solve_unique`): the row-major `rows × cols` matrix and `b` are copied into the
//!   column-major layout with stride `pad32(rows)` (zero padding rows), then
//!   `ct_solve_colmajor`.
//! * [`ct_project_y_verified`] mirrors Step 1 of `decaps_core::decaps_core`:
//!   `T = S_L^T C_top + C_bot` (`o × n`), then `Y = T [S_R; I_o]` (`o × o`), with the same
//!   `axpy` accumulation order.
//! * [`fo_decide_verified`] mirrors `decaps_core::fo_decide` (Step 7): accept selector
//!   `any_ok`, independent reject selector `nany` from the check-B copies, the duplicate and
//!   loop-counter syndrome, `tok_bad`, and the two independently evaluated fault masks; the
//!   `fo_b_post_flip`, `pre_b_flip` and `any_flip` test hooks are Boolean inputs.
//! * [`fo_output_verified`] mirrors `decaps_core::fo_output` (Step 8): the dual output mux, the
//!   mux comparison, the two-stage infective fallback to `ss_rej`, and the fault flag;
//!   `sel_flip` is a Boolean input.
//!
//! The field operations in these models are checked at the value level: `gjMul` (shift-and-add)
//! and `gjInv` (an addition chain for `a^254`) are proved equal to the specification product
//! `gfMulSpec` and its inverse. `gf256.rs` proves the bit-exact `clmul8` / `reduce15` / `inv`
//! of `bivine_kem::field` equal to the same specification. `tests/equivalence.rs` checks all six
//! functions bit-for-bit against `bivine_kem`.
//!
//! Proved in Lean (checked whenever the block is compiled; no `sorry`, only the standard axioms
//! `propext`, `Classical.choice`, `Quot.sound`; no `native_decide` or `bv_decide`):
//!
//! * `gfCtRightNullspaceFixed_kernel` / `gfCtRightNullspaceFixed_sound`: for a row-major
//!   `rows × cols` input of size `rows * cols`, the result holds exactly `t` vectors. Each has
//!   `cols` entries and lies in the right kernel (`Σ_j a[i*cols+j] * w[j] = 0` in `GF(2^8)`,
//!   `gjDot`, for every row `i`), whatever the flag. The flag is `0x00`/`0xFF`, and `0xFF`
//!   implies that vector 0 has an entry equal to 1.
//! * `gfCtSolveColmajor_correct`: for `k ≤ 254` (the bound of `Params::validate`; the row
//!   labels are bytes, `0xFF` meaning "free") and an array holding the `k + 1` columns
//!   (`(k+1) * mp ≤ a.size`, as the Rust asserts), the following hold. `x` has `k` entries.
//!   The flag is `0x00`/`0xFF`. **Soundness:** flag `0xFF` implies
//!   `Σ_{j<k} a[j*mp+i] * x[j] = a[k*mp+i]` for every row `i < mp` (`cmDot`).
//!   **Completeness:** the flag is `0xFF` iff the coefficient matrix has full column rank
//!   (`CmFullRank`: only `y = 0` solves `A y = 0`) and the system is solvable
//!   (`CmConsistent`). In that case `x` is the unique solution.
//! * `gfCtSolveUnique_correct`: for `cols ≤ 254`, the same three statements for the row-major
//!   system `a x = b` on rows `i < rows` (`gjDot`, `RowFullRank`, `RowConsistent`). The
//!   padding rows that the column-major copy adds are zero and drop out.
//! * `ctProjectY_exact`: `Y` has `o * o` entries and `Y[i, col] = projYSpec`, i.e.
//!   `T[i, v+col] + Σ_{p<v} T[i, p] * S_R[p, col]` with
//!   `T[i, j] = C[v+i, j] + Σ_{p<v} S_L^T[i, p] * C[p, j]`, in `GF(2^8)`.
//!
//! FO decision (`foCombine` is `foDecide` followed by `foOutput`; `foCombineF` is the same
//! dataflow with an arbitrary function applied to each of its 24 internal wires, to each of the
//! 5 loop counters, and to the mux comparison result; with the identity everywhere it is
//! `foCombine`). This is byte and mask logic, the same as in the `F_251` version:
//!
//! * `foCombine_eq_model`: `foCombineF` with the four test hooks as wire faults is `foCombine`.
//! * `foCombine_correct`: no fault, mask-valued inputs (`0x00`/`0xFF`), duplicated copies equal,
//!   counters `n`, `tok_bad = 0`. The output is `ss_ok` iff `(pre1 ∧ fo1) ∨ (pre2 ∧ fo2)`,
//!   otherwise `ss_rej`, and the fault flag is clear.
//! * `foCombineF_single_fault_rejects`: if the honest decision is reject
//!   (`(pre1 & fo1) | (pre2 & fo2) = 0`, any byte values), then any single fault outputs
//!   `ss_rej`, so `ss_ok` is never released. A fault here is any function on any one wire
//!   (including either fault mask forced to 0), on a counter or on the mux comparison.
//! * `foCombineF_offcone_faults_reject`: the same for any number of simultaneous faults outside
//!   the selector cone (`pre1a pre2a fo1 fo2 ok1 ok2 any_ok sel`). The reject-path copies,
//!   the counters and `tok_bad` are arbitrary.
//! * `foCombineF_cone_and_mask_faults_reject`: one selector-cone fault plus one arbitrary fault
//!   on any of the four fault masks still outputs `ss_rej`.
//! * `foCombine_tokBad_rejects`, `foCombineF_tokBad_rejects`,
//!   `foCombineF_tokBad_single_fault_rejects`: `tok_bad ≠ 0` yields `(ss_rej, true)` for all
//!   inputs and hook settings, and stays `ss_rej` under any single fault.
//! * `foCombine_hooks_detected`: on mask-valued honest inputs, each `CoreFaults` hook alone
//!   yields `(ss_rej, true)`. The hooks are `fo_a_loop_abort` (as `fo1 := 0xFF, c1a := 0` with
//!   `n ≠ 0`), `fo_b_post_flip`, `pre_b_flip`, `any_flip`, and `sel_flip` when
//!   `ss_ok ≠ ss_rej`.
//!
//! Decapsulation composition (`gfDecapsTail`, hashes abstract): the two kernel flags, both
//! `ct_solve_colmajor` solves, `e_hat = C ^ Σ x_i M_i`, the row-major and column-major FO
//! checks against an abstract `E'(x)`, `foDecide`, the `r_hat` selection, and `foOutput` with
//! an abstract `ss(x)`.
//!
//! * `decChecks_spec`, `decCheck_accepts_honest`, `decCheck_sound`: both FO checks run `n`
//!   iterations and agree. They return `0xFF` iff `E'(x) = e_hat` entrywise, i.e. iff
//!   `C = Σ x_i M_i + E'(x)`.
//! * `decSolve_returns_r`: if the system has full column rank and `r` solves it,
//!   `ct_solve_colmajor` returns `(r, 0xFF)`. This needs both halves of
//!   `gfCtSolveColmajor_correct`.
//! * `gfDecapsTail_returns_key`: suppose `C` is an honest encapsulation of `r`, and the
//!   right-kernel branch determines `r` (nullspace flag set, system of full column rank, `r`
//!   solves it). Or suppose the left-kernel branch does and `r` is the only randomness that
//!   encapsulates to `C`. Then decapsulation returns `(ss(r), false)`.
//!
//! Not proved: that the nullspace flag is set whenever the kernel is nontrivial (it is an
//! assumption of `gfDecapsTail_returns_key`), the kernel basis property, how Steps 2-3 build
//! the systems and that `r` solves them with full column rank, the SHAKE256 expansions, and
//! the Rust side of the refinement (the differential tests cover it).

inlean::lean!(r#"

-- ============================================================================
-- Specification: GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x + 1) (AES polynomial 0x11B), a byte
-- holding the polynomial whose x^i coefficient is bit i. Product = carry-less product of the
-- two bytes, then reduction modulo 0x11B by clearing bits 14..8 from the top. The same
-- definitions as `clmul` / `reduce` in `lean/BiVineProof/GF256.lean`.
-- ============================================================================
def gfPoly : Nat := 0x11B

def gfXorSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => gfXorSum f n ^^^ f n

def gfClmulSpec (a b : Nat) : Nat :=
  gfXorSum (fun i => if b.testBit i then a <<< i else 0) 8

def gfReduceAux : Nat → Nat → Nat
  | 0, p => p
  | k + 1, p => gfReduceAux k (p ^^^ (if p.testBit (8 + k) then gfPoly <<< k else 0))

def gfReduceSpec (p : Nat) : Nat := gfReduceAux 7 p

/-- Specification of the field product on byte values. -/
def gfMulSpec (a b : Nat) : Nat := gfReduceSpec (gfClmulSpec a b)

-- ============================================================================
-- Local GF(2^8) primitives (same kernels as `gf256.rs`; subtraction and negation are free)
-- ============================================================================
/-- Multiplication by `x`: shift left, then XOR `0x1B` under the mask `0 - (a >> 7)`. -/
private def gjXtime (a : UInt8) : UInt8 := (a <<< 1) ^^^ ((0x1B : UInt8) &&& ((0 : UInt8) - (a >>> 7)))

/-- `0xFF` if bit `i` of `b` is set, else `0x00` (arithmetic, no branch). -/
private def gjMask (b : UInt8) (i : UInt8) : UInt8 := (0 : UInt8) - ((b >>> i) &&& 1)

/-- Branch-free field multiplication: eight shift-and-XOR steps, accumulating `x^i · a` under
    the mask of bit `i` of `b`. -/
private def gjMul (a b : UInt8) : UInt8 :=
  let a1 := gjXtime a
  let a2 := gjXtime a1
  let a3 := gjXtime a2
  let a4 := gjXtime a3
  let a5 := gjXtime a4
  let a6 := gjXtime a5
  let a7 := gjXtime a6
  (a &&& gjMask b 0) ^^^ (a1 &&& gjMask b 1) ^^^ (a2 &&& gjMask b 2) ^^^ (a3 &&& gjMask b 3) ^^^
    (a4 &&& gjMask b 4) ^^^ (a5 &&& gjMask b 5) ^^^ (a6 &&& gjMask b 6) ^^^ (a7 &&& gjMask b 7)

/-- Constant-time inversion `a^254` (7 squarings, 4 multiplications; `gjInv 0 = 0`). -/
private def gjInv (a : UInt8) : UInt8 :=
  let a2 := gjMul a a
  let a3 := gjMul a2 a
  let a6 := gjMul a3 a3
  let a12 := gjMul a6 a6
  let a15 := gjMul a12 a3
  let a30 := gjMul a15 a15
  let a60 := gjMul a30 a30
  let a120 := gjMul a60 a60
  let a240 := gjMul a120 a120
  let a252 := gjMul a240 a12
  gjMul a252 a2

private def gjZeroMask (x : UInt8) : UInt8 :=
  ((x.toUInt16 - 1) >>> 8).toUInt8

private def gjNonzeroMask (x : UInt8) : UInt8 :=
  ~~~(gjZeroMask x)

private def gjSel (a b mask : UInt8) : UInt8 :=
  (a &&& mask) ||| (b &&& (~~~mask))

/-- Field subtraction is XOR. -/
private def gjSub (a b : UInt8) : UInt8 := a ^^^ b

/-- Field negation is the identity (characteristic 2). -/
private def gjNeg (a : UInt8) : UInt8 := a

/-- Row-elimination lane `d - f * p = d ^ f * p` (one scalar formula on every lane). -/
private def gjRowElimLane (_j _len : Nat) (d f p : UInt8) : UInt8 :=
  gjSub d (gjMul f p)

private def gjElimOrWriteLane (j len : Nat) (d f p pm : UInt8) : UInt8 :=
  gjSel p (gjRowElimLane j len d f p) pm

-- ============================================================================
-- In-place range loop `for k in j..hi { a[k] = g k a[k] }`
-- ============================================================================
@[specialize] private def gjMapRange (g : Nat → UInt8 → UInt8) (a : Array UInt8) (j hi : Nat) :
    Array UInt8 :=
  if _ : j < hi then
    gjMapRange g (a.setIfInBounds j (g j (a.getD j 0))) (j + 1) hi
  else
    a
termination_by hi - j

-- ============================================================================
-- `Matrix::ct_right_nullspace_fixed`
-- ============================================================================
private def gjPivotSearch (a : Array UInt8) (n m c : Nat) (i : Nat) (found : UInt8)
    (rowUsed onehot : Array UInt8) : UInt8 × Array UInt8 × Array UInt8 :=
  if _ : i < m then
    let nz := gjNonzeroMask (a.getD (i * n + c) 0)
    let avail := ~~~(rowUsed.getD i 0)
    let pick := (~~~found) &&& avail &&& nz
    let onehot' := onehot.setIfInBounds (c * m + i) pick
    let rowUsed' := rowUsed.setIfInBounds i (rowUsed.getD i 0 ||| pick)
    gjPivotSearch a n m c (i + 1) (found ||| pick) rowUsed' onehot'
  else
    (found, rowUsed, onehot)
termination_by m - i

private def gjGather (a onehot : Array UInt8) (n m c : Nat) (i : Nat) (pivVal : UInt8)
    (buf : Array UInt8) : UInt8 × Array UInt8 :=
  if _ : i < m then
    let pm := onehot.getD (c * m + i) 0
    let pivVal' := gjSel (a.getD (i * n + c) 0) pivVal pm
    let buf' := gjMapRange (fun j x => gjSel (a.getD (i * n + j) 0) x pm) buf 0 n
    gjGather a onehot n m c (i + 1) pivVal' buf'
  else
    (pivVal, buf)
termination_by m - i

private def gjElimRows (onehot buf : Array UInt8) (n m c : Nat) (found : UInt8) (i : Nat)
    (a : Array UInt8) : Array UInt8 :=
  if _ : i < m then
    let pm := onehot.getD (c * m + i) 0
    let factor := gjSel 0 (a.getD (i * n + c) 0) pm
    let eff := gjSel factor 0 found
    let a' := gjMapRange
      (fun k x => gjElimOrWriteLane (k - i * n) n x eff (buf.getD (k - i * n) 0) pm)
      a (i * n) (i * n + n)
    gjElimRows onehot buf n m c found (i + 1) a'
  else
    a
termination_by m - i

private def gjRrefCols (n m : Nat) (c : Nat) (a rowUsed isPiv onehot buf : Array UInt8) :
    Array UInt8 × Array UInt8 × Array UInt8 :=
  if _ : c < n then
    let s := gjPivotSearch a n m c 0 0 rowUsed onehot
    let found := s.1
    let rowUsed' := s.2.1
    let onehot' := s.2.2
    let isPiv' := isPiv.setIfInBounds c found
    let buf0 := gjMapRange (fun _ _ => 0) buf 0 n
    let g := gjGather a onehot' n m c 0 0 buf0
    let inv := gjInv g.1
    let buf1 := gjMapRange (fun _ x => gjMul x inv) g.2 0 n
    let a' := gjElimRows onehot' buf1 n m c found 0 a
    gjRrefCols n m (c + 1) a' rowUsed' isPiv' onehot' buf1
  else
    (a, isPiv, onehot)
termination_by n - c

private def gjGatherEntry (a onehot : Array UInt8) (n m pc fc : Nat) (i : Nat) (val : UInt8) :
    UInt8 :=
  if _ : i < m then
    gjGatherEntry a onehot n m pc fc (i + 1)
      (gjSel (a.getD (i * n + fc) 0) val (onehot.getD (pc * m + i) 0))
  else
    val
termination_by m - i

private def gjBuildCand (a onehot isPiv : Array UInt8) (n m fc : Nat) (isFree : UInt8)
    (pc : Nat) (cur : Array UInt8) : Array UInt8 :=
  if _ : pc < n then
    let val := gjGatherEntry a onehot n m pc fc 0 0
    let wm := isFree &&& isPiv.getD pc 0
    let cur' := cur.setIfInBounds pc (gjSel (gjNeg val) (cur.getD pc 0) wm)
    gjBuildCand a onehot isPiv n m fc isFree (pc + 1) cur'
  else
    cur
termination_by n - pc

private def gjPlace (cur : Array UInt8) (n : Nat) (isFree : UInt8) (t : Nat) (s : Nat)
    (placed : UInt8) (out : Array (Array UInt8)) (filled : Array UInt8) :
    Array (Array UInt8) × Array UInt8 :=
  if _ : s < t then
    let take := isFree &&& (~~~placed) &&& (~~~(filled.getD s 0))
    let out' := out.modify s (fun v => gjMapRange (fun j x => gjSel (cur.getD j 0) x take) v 0 n)
    let filled' := filled.setIfInBounds s (filled.getD s 0 ||| take)
    gjPlace cur n isFree t (s + 1) (placed ||| take) out' filled'
  else
    (out, filled)
termination_by t - s

private def gjExtract (a onehot isPiv : Array UInt8) (n m t : Nat) (fc : Nat)
    (cur : Array UInt8) (out : Array (Array UInt8)) (filled : Array UInt8) :
    Array (Array UInt8) × Array UInt8 :=
  if _ : fc < n then
    let isFree := ~~~(isPiv.getD fc 0)
    let cur0 := gjMapRange (fun _ _ => 0) cur 0 n
    let cur1 := cur0.setIfInBounds fc (gjSel 1 0 isFree)
    let cur2 := gjBuildCand a onehot isPiv n m fc isFree 0 cur1
    let p := gjPlace cur2 n isFree t 0 0 out filled
    gjExtract a onehot isPiv n m t (fc + 1) cur2 p.1 p.2
  else
    (out, filled)
termination_by n - fc

/-- `Matrix::ct_right_nullspace_fixed` over `GF(2^8)`. -/
@[export gf_ct_right_nullspace_fixed_verified]
def gfCtRightNullspaceFixed (a : Array UInt8) (rows cols t : UInt64) : Array (Array UInt8) × UInt8 :=
  let m := rows.toNat
  let n := cols.toNat
  let tN := t.toNat
  let r := gjRrefCols n m 0 a (Array.replicate m 0) (Array.replicate n 0)
    (Array.replicate (n * m) 0) (Array.replicate n 0)
  let e := gjExtract r.1 r.2.2 r.2.1 n m tN 0 (Array.replicate n 0)
    (Array.replicate tN (Array.replicate n 0)) (Array.replicate tN 0)
  let hasAny : UInt8 := if 0 < tN then e.2.getD 0 0 else 0
  (e.1, hasAny)

-- ============================================================================


-- ============================================================================
-- `decaps_core::ct_solve_colmajor` (column-major, column stride `mp`, no row moves)
-- ============================================================================
/-- `OR_i (a[base + i] & msk i)` for `i0 ≤ i < mp`: `simd::and_or(col, pick)` (with
    `msk i = pick[i]`) and `select_label` (with `msk i = 0xFF` iff `label[i] == c`). -/
private def cmOrSel (a : Array UInt8) (base mp : Nat) (msk : Nat → UInt8) (i : Nat) (acc : UInt8) :
    UInt8 :=
  if _ : i < mp then
    cmOrSel a base mp msk (i + 1) (acc ||| (a.getD (base + i) 0 &&& msk i))
  else
    acc
termination_by mp - i

/-- `pick_first` (byte-level model of the SWAR word loop): row `i` is a candidate iff its
    entry in column `c` is nonzero and its label is free (`0xFF`); `first = cand & !found`
    is written to `pick[i]`, the label becomes `c` under `first`, and `found |= cand`. -/
private def cmPick (a : Array UInt8) (mp c : Nat) (i : Nat) (found : UInt8)
    (lab pick : Array UInt8) : UInt8 × Array UInt8 × Array UInt8 :=
  if _ : i < mp then
    let cand := gjNonzeroMask (a.getD (c * mp + i) 0) &&& gjZeroMask (lab.getD i 0 ^^^ 255)
    let first := cand &&& ~~~found
    let lab' := lab.setIfInBounds i ((lab.getD i 0 &&& ~~~first) ||| (UInt8.ofNat c &&& first))
    let pick' := pick.setIfInBounds i first
    cmPick a mp c (i + 1) (found ||| cand) lab' pick'
  else
    (found, lab, pick)
termination_by mp - i

/-- Columns `j = c+1 ..= k` (the last one is `b`): `coef = and_or(col_j, pick) * inv`, then
    `axpy(col_j, coef, fcol)`, i.e. `col_j[i] ^= coef * fcol[i]` for `i < mp`. -/
private def cmUpdCols (pick fcol : Array UInt8) (mp k : Nat) (inv : UInt8) (j : Nat)
    (a : Array UInt8) : Array UInt8 :=
  if _ : j < k + 1 then
    let coef := gjMul (cmOrSel a (j * mp) mp (fun i => pick.getD i 0) 0 0) inv
    let a' := gjMapRange (fun idx x => x ^^^ gjMul coef (fcol.getD (idx - j * mp) 0)) a
      (j * mp) (j * mp + mp)
    cmUpdCols pick fcol mp k inv (j + 1) a'
  else
    a
termination_by k + 1 - j

/-- The column loop of `ct_solve_colmajor`: pivot pick, `p = and_or(col_c, pick)`,
    `inv = p^{-1}` (0 if no pivot), `fcol[i] = v ^ (pick[i] & (v ^ (p ^ 1)))` with `v = col_c[i]`,
    then the updates of columns `c+1 ..= k`; `full &= found`. -/
private def cmCols (mp k : Nat) (c : Nat) (full : UInt8) (a lab pick fcol : Array UInt8) :
    UInt8 × Array UInt8 × Array UInt8 :=
  if _ : c < k then
    let s := cmPick a mp c 0 0 lab pick
    let p := cmOrSel a (c * mp) mp (fun i => s.2.2.getD i 0) 0 0
    let inv := gjInv p
    let fix := p ^^^ 1
    let fcol' := gjMapRange (fun i _ =>
      a.getD (c * mp + i) 0 ^^^ (s.2.2.getD i 0 &&& (a.getD (c * mp + i) 0 ^^^ fix))) fcol 0 mp
    let a' := cmUpdCols s.2.2 fcol' mp k inv (c + 1) a
    cmCols mp k (c + 1) (full &&& s.1) a' s.2.1 s.2.2 fcol'
  else
    (full, a, lab)
termination_by k - c

/-- `free_rows_zero`: `0xFF` iff every row with a free label has a zero right-hand side. -/
private def cmFreeZero (a lab : Array UInt8) (mp k : Nat) (i : Nat) (acc : UInt8) : UInt8 :=
  if _ : i < mp then
    cmFreeZero a lab mp k (i + 1)
      (acc &&& ~~~(gjZeroMask (lab.getD i 0 ^^^ 255) &&& gjNonzeroMask (a.getD (k * mp + i) 0)))
  else
    acc
termination_by mp - i

/-- `x[c] = select_label(label, rhs, c)` for `c < k`. -/
private def cmReadX (a lab : Array UInt8) (mp k : Nat) (c : Nat) (x : Array UInt8) : Array UInt8 :=
  if _ : c < k then
    cmReadX a lab mp k (c + 1)
      (x.push (cmOrSel a (k * mp) mp (fun i => gjZeroMask (lab.getD i 0 ^^^ UInt8.ofNat c)) 0 0))
  else
    x
termination_by k - c

/-- `ct_solve_colmajor` on natural-number dimensions. -/
private def cmSolve (a : Array UInt8) (mp k : Nat) : Array UInt8 × UInt8 :=
  let r := cmCols mp k 0 255 a (Array.replicate mp 255) (Array.replicate mp 0) (Array.replicate mp 0)
  (cmReadX r.2.1 r.2.2 mp k 0 #[], r.1 &&& cmFreeZero r.2.1 r.2.2 mp k 0 255)

/-- `decaps_core::ct_solve_colmajor` over `GF(2^8)`: `a` holds the `k + 1` columns `A | b` of
    the system, column `j` at `a[j*mp .. j*mp + mp]` (`m` is not read: the Rust function only
    asserts `m <= mp`). Returns `x` (`k` entries) and the flag (`0xFF` iff full column rank and
    consistent). -/
@[export gf_ct_solve_colmajor_verified]
def gfCtSolveColmajor (a : Array UInt8) (mp _m k : UInt64) : Array UInt8 × UInt8 :=
  cmSolve a mp.toNat k.toNat

/-- `decaps_core::pad32`: `m` rounded up to a multiple of 32. -/
def cmPad32 (m : Nat) : Nat := (m + 31) / 32 * 32

/-- The column-major copy of `ct_solve_unique`: stride `pad32(m)`, column `j < k` holds column `j`
    of the row-major `m × k` matrix `a`, column `k` holds `b`, rows `m ..` are zero. -/
def cmBuild (a b : Array UInt8) (m k : Nat) : Array UInt8 :=
  Array.ofFn (n := (k + 1) * cmPad32 m) fun idx =>
    if idx.1 % cmPad32 m < m then
      (if idx.1 / cmPad32 m < k then a.getD (idx.1 % cmPad32 m * k + idx.1 / cmPad32 m) 0
       else b.getD (idx.1 % cmPad32 m) 0)
    else 0

/-- `decaps_core::ct_solve_unique` / `Matrix::ct_solve_unique` over `GF(2^8)`: `a` row-major
    `rows × cols`, `b` of length `rows`. -/
@[export gf_ct_solve_unique_verified]
def gfCtSolveUnique (a b : Array UInt8) (rows cols : UInt64) : Array UInt8 × UInt8 :=
  cmSolve (cmBuild a b rows.toNat cols.toNat) (cmPad32 rows.toNat) cols.toNat


-- ############################################################################
-- Proofs. Main results: `gfCtRightNullspaceFixed_kernel`, `gfCtSolveColmajor_correct`,
-- `gfCtSolveUnique_correct`, `ctProjectY_exact`, the FO theorems and
-- `gfDecapsTail_returns_key` (no `sorry`, no axioms beyond propext / Classical.choice /
-- Quot.sound). The nullspace layers 1-6 are the text of the former `F_251` proof with `Fin 251`
-- replaced by `GF` and the canonicity bound `< 251` by the trivial `< 256`.
-- ############################################################################
-- ============================================================================
-- Proof layer 0: exactness and field laws of the GF(2^8) kernels (as in `gf256.rs`)
-- ============================================================================
-- ============================================================================
-- F_2-additive maps on Nat and the basis extension principle
-- ============================================================================
private theorem gf_xor4 (a b c d : Nat) : (a ^^^ b) ^^^ (c ^^^ d) = (a ^^^ c) ^^^ (b ^^^ d) := by
  rw [Nat.xor_assoc, ← Nat.xor_assoc b, Nat.xor_comm b c, Nat.xor_assoc c, ← Nat.xor_assoc]
private theorem gf_ite_xor (p q : Bool) (a : Nat) :
    (if (p ^^ q) = true then a else 0) = (if p = true then a else 0) ^^^ (if q = true then a else 0) := by
  cases p <;> cases q <;> simp
private theorem gf_ite_of_xor (p : Bool) (a b : Nat) :
    (if p = true then a ^^^ b else 0) = (if p = true then a else 0) ^^^ (if p = true then b else 0) := by
  cases p <;> simp
private theorem gfXorSum_xor (f g : Nat → Nat) :
    ∀ n, gfXorSum (fun i => f i ^^^ g i) n = gfXorSum f n ^^^ gfXorSum g n
  | 0 => by simp [gfXorSum]
  | n + 1 => by simp only [gfXorSum]; rw [gfXorSum_xor f g n, gf_xor4]
private theorem gfXorSum_congr {f g : Nat → Nat} :
    ∀ n, (∀ k, k < n → f k = g k) → gfXorSum f n = gfXorSum g n
  | 0, _ => rfl
  | n + 1, h => by
      simp only [gfXorSum]
      rw [gfXorSum_congr n (fun k hk => h k (by omega)), h n (by omega)]
private theorem gfXorSum_lt {f : Nat → Nat} {m : Nat} :
    ∀ n, (∀ k, k < n → f k < 2 ^ m) → gfXorSum f n < 2 ^ m
  | 0, _ => Nat.two_pow_pos m
  | n + 1, h => by
      simp only [gfXorSum]
      exact Nat.xor_lt_two_pow (gfXorSum_lt n (fun k hk => h k (by omega))) (h n (by omega))

private def GfAdditive (f : Nat → Nat) : Prop := ∀ x y, f (x ^^^ y) = f x ^^^ f y
private theorem GfAdditive.map_zero {f : Nat → Nat} (hf : GfAdditive f) : f 0 = 0 := by
  have h := hf 0 0
  simp only [Nat.xor_self] at h
  exact h
private theorem GfAdditive.map_xorSum {f : Nat → Nat} (hf : GfAdditive f) (g : Nat → Nat) :
    ∀ n, f (gfXorSum g n) = gfXorSum (fun k => f (g k)) n
  | 0 => hf.map_zero
  | n + 1 => by simp only [gfXorSum]; rw [hf, hf.map_xorSum g n]
private theorem GfAdditive.comp {f g : Nat → Nat} (hf : GfAdditive f) (hg : GfAdditive g) :
    GfAdditive (fun x => f (g x)) := by
  intro x y; simp only [hg x y]; exact hf _ _
private theorem gf_and_two_pow (x k : Nat) : x &&& 2 ^ k = if x.testBit k then 2 ^ k else 0 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and, Nat.testBit_two_pow]
  by_cases h : k = i
  · subst h; cases x.testBit k <;> simp [Nat.testBit_two_pow_self]
  · cases hx : x.testBit k <;> simp [h]
private theorem gf_testBit_xorSum_bits (x i : Nat) :
    ∀ n, (gfXorSum (fun k => x &&& 2 ^ k) n).testBit i = (x.testBit i && decide (i < n))
  | 0 => by simp [gfXorSum]
  | n + 1 => by
      simp only [gfXorSum, Nat.testBit_xor, gf_testBit_xorSum_bits x i n, Nat.testBit_and,
        Nat.testBit_two_pow]
      by_cases hin : i < n
      · have h1 : ¬ (n = i) := by omega
        have h2 : i < n + 1 := by omega
        simp [hin, h1, h2]
      · by_cases hni : n = i
        · subst hni; simp
        · have h2 : ¬ (i < n + 1) := by omega
          simp [hin, hni, h2]
private theorem gf_decomp_bits {n x : Nat} (hx : x < 2 ^ n) : x = gfXorSum (fun k => x &&& 2 ^ k) n := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [gf_testBit_xorSum_bits]
  by_cases hi : i < n
  · simp [hi]
  · have hle : 2 ^ n ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
    simp [hi, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx hle)]
private theorem gf_additive_ext (n : Nat) {f g : Nat → Nat} (hf : GfAdditive f) (hg : GfAdditive g)
    (h : ∀ k, k < n → f (2 ^ k) = g (2 ^ k)) : ∀ x, x < 2 ^ n → f x = g x := by
  intro x hx
  rw [gf_decomp_bits hx, hf.map_xorSum, hg.map_xorSum]
  apply gfXorSum_congr; intro k hk
  rw [gf_and_two_pow]
  cases x.testBit k
  · simp [hf.map_zero, hg.map_zero]
  · simpa using h k hk
private theorem gf_additive_lt (n m : Nat) {f : Nat → Nat} (hf : GfAdditive f)
    (h : ∀ k, k < n → f (2 ^ k) < 2 ^ m) : ∀ x, x < 2 ^ n → f x < 2 ^ m := by
  intro x hx
  rw [gf_decomp_bits hx, hf.map_xorSum]
  apply gfXorSum_lt; intro k hk
  rw [gf_and_two_pow]
  cases x.testBit k
  · simp [hf.map_zero]; exact Nat.two_pow_pos m
  · simpa using h k hk
private theorem gf_additive_ext2 {F G : Nat → Nat → Nat}
    (hF1 : ∀ b, GfAdditive (fun a => F a b)) (hF2 : ∀ a, GfAdditive (F a))
    (hG1 : ∀ b, GfAdditive (fun a => G a b)) (hG2 : ∀ a, GfAdditive (G a))
    (h : ∀ i, i < 8 → ∀ j, j < 8 → F (2 ^ i) (2 ^ j) = G (2 ^ i) (2 ^ j)) :
    ∀ a, a < 256 → ∀ b, b < 256 → F a b = G a b := by
  intro a ha b hb
  have hrow : ∀ i, i < 8 → F (2 ^ i) b = G (2 ^ i) b := fun i hi =>
    gf_additive_ext 8 (hF2 _) (hG2 _) (fun j hj => h i hi j hj) b hb
  exact gf_additive_ext 8 (f := fun a => F a b) (g := fun a => G a b) (hF1 b) (hG1 b) hrow a ha
private theorem gf_additive_ext3 {F G : Nat → Nat → Nat → Nat}
    (hF1 : ∀ b c, GfAdditive (fun a => F a b c)) (hF2 : ∀ a c, GfAdditive (fun b => F a b c))
    (hF3 : ∀ a b, GfAdditive (F a b))
    (hG1 : ∀ b c, GfAdditive (fun a => G a b c)) (hG2 : ∀ a c, GfAdditive (fun b => G a b c))
    (hG3 : ∀ a b, GfAdditive (G a b))
    (h : ∀ i, i < 8 → ∀ j, j < 8 → ∀ k, k < 8 →
      F (2 ^ i) (2 ^ j) (2 ^ k) = G (2 ^ i) (2 ^ j) (2 ^ k)) :
    ∀ a, a < 256 → ∀ b, b < 256 → ∀ c, c < 256 → F a b c = G a b c := by
  intro a ha b hb c hc
  have hrow : ∀ i, i < 8 → F (2 ^ i) b c = G (2 ^ i) b c := fun i hi =>
    gf_additive_ext2 (F := F (2 ^ i)) (G := G (2 ^ i)) (fun c => hF2 _ c) (hF3 _) (fun c => hG2 _ c)
      (hG3 _) (fun j hj k hk => h i hi j hj k hk) b hb c hc
  exact gf_additive_ext 8 (f := fun a => F a b c) (g := fun a => G a b c) (hF1 b c) (hG1 b c)
    hrow a ha

private theorem gfReduceAux_xor : ∀ (k p q : Nat),
    gfReduceAux k (p ^^^ q) = gfReduceAux k p ^^^ gfReduceAux k q
  | 0, _, _ => rfl
  | k + 1, p, q => by
      simp only [gfReduceAux]
      rw [Nat.testBit_xor, gf_ite_xor, gf_xor4, gfReduceAux_xor k]

/-- `gfMulSpec` distributes over XOR in its first argument (for all naturals). -/
theorem gfMulSpec_xor_left (a a' b : Nat) :
    gfMulSpec (a ^^^ a') b = gfMulSpec a b ^^^ gfMulSpec a' b := by
  have hc : gfClmulSpec (a ^^^ a') b = gfClmulSpec a b ^^^ gfClmulSpec a' b := by
    unfold gfClmulSpec; rw [← gfXorSum_xor]
    apply gfXorSum_congr; intro k _
    rw [Nat.shiftLeft_xor_distrib, gf_ite_of_xor]
  unfold gfMulSpec gfReduceSpec; rw [hc, gfReduceAux_xor]

/-- `gfMulSpec` distributes over XOR in its second argument (for all naturals). -/
theorem gfMulSpec_xor_right (a b b' : Nat) :
    gfMulSpec a (b ^^^ b') = gfMulSpec a b ^^^ gfMulSpec a b' := by
  have hc : gfClmulSpec a (b ^^^ b') = gfClmulSpec a b ^^^ gfClmulSpec a b' := by
    unfold gfClmulSpec; rw [← gfXorSum_xor]
    apply gfXorSum_congr; intro k _
    rw [Nat.testBit_xor, gf_ite_xor]
  unfold gfMulSpec gfReduceSpec; rw [hc, gfReduceAux_xor]

private theorem gf_add_mul_left (b : Nat) : GfAdditive (fun a => gfMulSpec a b) :=
  fun a a' => gfMulSpec_xor_left a a' b
private theorem gf_add_mul_right (a : Nat) : GfAdditive (gfMulSpec a) :=
  fun b b' => gfMulSpec_xor_right a b b'

private theorem gf_basis_lt : ∀ i, i < 8 → ∀ j, j < 8 → gfMulSpec (2 ^ i) (2 ^ j) < 2 ^ 8 := by
  decide +kernel
private theorem gf_basis_comm : ∀ i, i < 8 → ∀ j, j < 8 →
    gfMulSpec (2 ^ i) (2 ^ j) = gfMulSpec (2 ^ j) (2 ^ i) := by
  decide +kernel
private theorem gf_basis_assoc : ∀ i, i < 8 → ∀ j, j < 8 → ∀ k, k < 8 →
    gfMulSpec (gfMulSpec (2 ^ i) (2 ^ j)) (2 ^ k) = gfMulSpec (2 ^ i) (gfMulSpec (2 ^ j) (2 ^ k)) := by
  decide +kernel
private theorem gf_basis_one : ∀ k, k < 8 → gfMulSpec 1 (2 ^ k) = 2 ^ k := by
  decide +kernel

/-- The product of two bytes is a byte. -/
theorem gfMulSpec_lt {a b : Nat} (ha : a < 256) (hb : b < 256) : gfMulSpec a b < 256 := by
  have hcol : ∀ i, i < 8 → gfMulSpec (2 ^ i) b < 2 ^ 8 := fun i hi =>
    gf_additive_lt 8 8 (gf_add_mul_right _) (fun j hj => gf_basis_lt i hi j hj) b hb
  exact gf_additive_lt 8 8 (gf_add_mul_left b) hcol a ha

theorem gfMulSpec_comm {a b : Nat} (ha : a < 256) (hb : b < 256) : gfMulSpec a b = gfMulSpec b a :=
  gf_additive_ext2 (F := gfMulSpec) (G := fun a b => gfMulSpec b a)
    gf_add_mul_left gf_add_mul_right (fun b => gf_add_mul_right b) (fun a => gf_add_mul_left a)
    gf_basis_comm a ha b hb

theorem gfMulSpec_assoc {a b c : Nat} (ha : a < 256) (hb : b < 256) (hc : c < 256) :
    gfMulSpec (gfMulSpec a b) c = gfMulSpec a (gfMulSpec b c) :=
  gf_additive_ext3 (F := fun a b c => gfMulSpec (gfMulSpec a b) c)
    (G := fun a b c => gfMulSpec a (gfMulSpec b c))
    (fun b c => (gf_add_mul_left c).comp (gf_add_mul_left b))
    (fun a c => (gf_add_mul_left c).comp (gf_add_mul_right a))
    (fun a b => gf_add_mul_right (gfMulSpec a b))
    (fun b c => gf_add_mul_left (gfMulSpec b c))
    (fun a c => (gf_add_mul_right a).comp (gf_add_mul_left c))
    (fun a b => (gf_add_mul_right a).comp (gf_add_mul_right b))
    gf_basis_assoc a ha b hb c hc

theorem gfMulSpec_one {a : Nat} (ha : a < 256) : gfMulSpec 1 a = a :=
  gf_additive_ext 8 (f := gfMulSpec 1) (g := fun x => x) (gf_add_mul_right 1) (fun _ _ => rfl)
    gf_basis_one a ha

-- ============================================================================
-- The kernel `gjMul` refines the specification
-- ============================================================================
/-- `xtime` on naturals: `x · a mod 0x11B` for `a < 256`. -/
def gfXtimeSpec (a : Nat) : Nat := (a <<< 1) ^^^ (if a.testBit 7 then gfPoly else 0)

def gfXtimeN : Nat → Nat → Nat
  | 0, a => a
  | i + 1, a => gfXtimeSpec (gfXtimeN i a)

/-- Shift-and-add product on naturals (the dataflow of `gjMul`). -/
def gfMulXt (a b : Nat) : Nat :=
  gfXorSum (fun i => if b.testBit i then gfXtimeN i a else 0) 8

private theorem gfXtimeN_xor : ∀ (i a b : Nat), gfXtimeN i (a ^^^ b) = gfXtimeN i a ^^^ gfXtimeN i b
  | 0, _, _ => rfl
  | i + 1, a, b => by
      simp only [gfXtimeN]
      rw [gfXtimeN_xor i]
      unfold gfXtimeSpec
      rw [Nat.shiftLeft_xor_distrib, Nat.testBit_xor, gf_ite_xor, gf_xor4]

private theorem gf_basis_xt : ∀ i, i < 8 → ∀ j, j < 8 →
    gfMulXt (2 ^ i) (2 ^ j) = gfMulSpec (2 ^ i) (2 ^ j) := by
  decide +kernel

private theorem gfMulXt_eq {a b : Nat} (ha : a < 256) (hb : b < 256) : gfMulXt a b = gfMulSpec a b :=
  gf_additive_ext2 (F := gfMulXt) (G := gfMulSpec)
    (fun b a a' => by
      unfold gfMulXt; rw [← gfXorSum_xor]
      apply gfXorSum_congr; intro k _
      rw [gfXtimeN_xor, gf_ite_of_xor])
    (fun a b b' => by
      unfold gfMulXt; rw [← gfXorSum_xor]
      apply gfXorSum_congr; intro k _
      rw [Nat.testBit_xor, gf_ite_xor])
    gf_add_mul_left gf_add_mul_right gf_basis_xt a ha b hb

private theorem gfXtime_toNat : ∀ a : UInt8, (gjXtime a).toNat = gfXtimeSpec a.toNat := by
  decide +kernel

private theorem gfMask_toNat : ∀ b : UInt8, ∀ i : Nat, i < 8 →
    (gjMask b (UInt8.ofNat i)).toNat = if b.toNat.testBit i then 255 else 0 := by
  decide +kernel

private theorem gf_and_mask (x m : UInt8) (c : Bool) (hm : m.toNat = if c then 255 else 0) :
    (x &&& m).toNat = if c then x.toNat else 0 := by
  rw [UInt8.toNat_and, hm]
  cases c
  · simp
  · have hx : x.toNat < 2 ^ 8 := x.toNat_lt
    simp only [↓reduceIte]
    rw [show (255 : Nat) = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hx]

private theorem gfXtime_iter (a : UInt8) :
    (gjXtime a).toNat = gfXtimeN 1 a.toNat ∧
    (gjXtime (gjXtime a)).toNat = gfXtimeN 2 a.toNat := by
  simp [gfXtimeN, gfXtime_toNat]

/-- **Exactness of `gjMul`:** the branch-free kernel computes the carry-less product reduced
    modulo `0x11B`, for every pair of bytes. -/
theorem gfMul_exact (a b : UInt8) : (gjMul a b).toNat = gfMulSpec a.toNat b.toNat := by
  rw [← gfMulXt_eq a.toNat_lt b.toNat_lt]
  have h0 : (gjMask b 0).toNat = if b.toNat.testBit 0 then 255 else 0 := gfMask_toNat b 0 (by decide)
  have h1 : (gjMask b 1).toNat = if b.toNat.testBit 1 then 255 else 0 := gfMask_toNat b 1 (by decide)
  have h2 : (gjMask b 2).toNat = if b.toNat.testBit 2 then 255 else 0 := gfMask_toNat b 2 (by decide)
  have h3 : (gjMask b 3).toNat = if b.toNat.testBit 3 then 255 else 0 := gfMask_toNat b 3 (by decide)
  have h4 : (gjMask b 4).toNat = if b.toNat.testBit 4 then 255 else 0 := gfMask_toNat b 4 (by decide)
  have h5 : (gjMask b 5).toNat = if b.toNat.testBit 5 then 255 else 0 := gfMask_toNat b 5 (by decide)
  have h6 : (gjMask b 6).toNat = if b.toNat.testBit 6 then 255 else 0 := gfMask_toNat b 6 (by decide)
  have h7 : (gjMask b 7).toNat = if b.toNat.testBit 7 then 255 else 0 := gfMask_toNat b 7 (by decide)
  unfold gjMul gfMulXt
  simp only [gfXorSum, UInt8.toNat_xor, Nat.zero_xor]
  rw [gf_and_mask _ _ _ h0, gf_and_mask _ _ _ h1, gf_and_mask _ _ _ h2, gf_and_mask _ _ _ h3,
    gf_and_mask _ _ _ h4, gf_and_mask _ _ _ h5, gf_and_mask _ _ _ h6, gf_and_mask _ _ _ h7]
  simp only [gfXtime_toNat, gfXtimeN]

-- ============================================================================
-- Field laws on bytes
-- ============================================================================
private theorem gf_u8_ext {x y : UInt8} (h : x.toNat = y.toNat) : x = y := UInt8.toNat_inj.mp h

theorem gfMul_comm (a b : UInt8) : gjMul a b = gjMul b a :=
  gf_u8_ext (by rw [gfMul_exact, gfMul_exact, gfMulSpec_comm a.toNat_lt b.toNat_lt])

theorem gfMul_assoc (a b c : UInt8) : gjMul (gjMul a b) c = gjMul a (gjMul b c) :=
  gf_u8_ext (by
    rw [gfMul_exact, gfMul_exact, gfMul_exact, gfMul_exact,
      gfMulSpec_assoc a.toNat_lt b.toNat_lt c.toNat_lt])

theorem gfMul_xor_right (a b c : UInt8) : gjMul a (b ^^^ c) = gjMul a b ^^^ gjMul a c :=
  gf_u8_ext (by
    rw [gfMul_exact, UInt8.toNat_xor, UInt8.toNat_xor, gfMul_exact, gfMul_exact,
      gfMulSpec_xor_right])

theorem gfMul_xor_left (a b c : UInt8) : gjMul (a ^^^ b) c = gjMul a c ^^^ gjMul b c := by
  rw [gfMul_comm, gfMul_xor_right, gfMul_comm c a, gfMul_comm c b]

theorem gfMul_one (a : UInt8) : gjMul 1 a = a :=
  gf_u8_ext (by rw [gfMul_exact]; exact gfMulSpec_one a.toNat_lt)

theorem gfMul_zero (a : UInt8) : gjMul a 0 = 0 := by
  have h := gfMul_xor_right a 0 0
  rw [UInt8.xor_self, UInt8.xor_self] at h
  exact h

-- ============================================================================
-- Inversion
-- ============================================================================
private def gfInvSpec (a : Nat) : Nat :=
  let a2 := gfMulSpec a a
  let a3 := gfMulSpec a2 a
  let a6 := gfMulSpec a3 a3
  let a12 := gfMulSpec a6 a6
  let a15 := gfMulSpec a12 a3
  let a30 := gfMulSpec a15 a15
  let a60 := gfMulSpec a30 a30
  let a120 := gfMulSpec a60 a60
  let a240 := gfMulSpec a120 a120
  let a252 := gfMulSpec a240 a12
  gfMulSpec a252 a2

private theorem gfInv_toNat (a : UInt8) : (gjInv a).toNat = gfInvSpec a.toNat := by
  simp only [gjInv, gfInvSpec, gfMul_exact]

private theorem gfInvSpec_check : ∀ a, a < 256 →
    (a = 0 → gfInvSpec a = 0) ∧ (a ≠ 0 → gfMulSpec a (gfInvSpec a) = 1) := by
  decide +kernel

/-- **Exactness of `gjInv`:** `a^254` inverts every nonzero byte; `gjInv 0 = 0`. -/
theorem gfInv_exact (a : UInt8) :
    (a = 0 → gjInv a = 0) ∧ (a ≠ 0 → gjMul a (gjInv a) = 1) := by
  have hc := gfInvSpec_check a.toNat a.toNat_lt
  constructor
  · intro h; subst h
    exact gf_u8_ext (by rw [gfInv_toNat]; exact hc.1 rfl)
  · intro h
    have hne : a.toNat ≠ 0 := fun h0 => h (gf_u8_ext h0)
    exact gf_u8_ext (by rw [gfMul_exact, gfInv_toNat]; exact hc.2 hne)

theorem gfMul_inv_cancel (d p : UInt8) (hp : p ≠ 0) : gjMul (gjMul d (gjInv p)) p = d := by
  rw [gfMul_assoc, gfMul_comm (gjInv p) p, (gfInv_exact p).2 hp, gfMul_comm, gfMul_one]

-- ============================================================================
-- Proof layer 1: GF(2^8) as a `Lean.Grind.CommRing` (so `grind` normalizes field
-- expressions; this replaces `GF`), masks, arrays, sums, index arithmetic
-- ============================================================================
private structure GF where
  v : UInt8
deriving DecidableEq

private theorem GF.ext' {x y : GF} (h : x.v = y.v) : x = y := by
  cases x; cases y; cases h; rfl

private def GF.ofNat' (n : Nat) : GF := ⟨if n % 2 = 0 then 0 else 1⟩
private def GF.ofInt' (i : Int) : GF := ⟨if i % 2 = 0 then 0 else 1⟩

private instance : Add GF := ⟨fun x y => ⟨x.v ^^^ y.v⟩⟩
private instance : Sub GF := ⟨fun x y => ⟨x.v ^^^ y.v⟩⟩
private instance : Neg GF := ⟨fun x => x⟩
private instance : Mul GF := ⟨fun x y => ⟨gjMul x.v y.v⟩⟩
private instance : NatCast GF := ⟨GF.ofNat'⟩
private instance : IntCast GF := ⟨GF.ofInt'⟩
private instance (n : Nat) : OfNat GF n := ⟨GF.ofNat' n⟩
private instance : SMul Nat GF := ⟨fun n x => GF.ofNat' n * x⟩
private instance : SMul Int GF := ⟨fun i x => GF.ofInt' i * x⟩
private def GF.npow (x : GF) : Nat → GF
  | 0 => GF.ofNat' 1
  | n + 1 => GF.npow x n * x
private instance : HPow GF Nat GF := ⟨GF.npow⟩

private theorem GF.add_v (x y : GF) : (x + y).v = x.v ^^^ y.v := rfl
private theorem GF.mul_v (x y : GF) : (x * y).v = gjMul x.v y.v := rfl
private theorem GF.zero_v : (0 : GF).v = 0 := rfl
private theorem GF.one_v : (1 : GF).v = 1 := rfl
private theorem GF.ofNat'_v (n : Nat) : (GF.ofNat' n).v = if n % 2 = 0 then 0 else 1 := rfl

private theorem GF.ofNat'_succ (n : Nat) : GF.ofNat' (n + 1) = GF.ofNat' n + 1 := by
  apply GF.ext'
  rw [GF.add_v, GF.ofNat'_v, GF.ofNat'_v, GF.one_v]
  rcases Nat.mod_two_eq_zero_or_one n with h | h
  · have h1 : ¬ ((n + 1) % 2 = 0) := by omega
    simp only [h, h1, ↓reduceIte]; rfl
  · have h1 : (n + 1) % 2 = 0 := by omega
    have h2 : ¬ (n % 2 = 0) := by omega
    simp only [h1, h2, ↓reduceIte]; rfl

private theorem GF.ofInt'_eq (i : Int) : GF.ofInt' i = GF.ofNat' i.natAbs := by
  apply GF.ext'
  show (if i % 2 = 0 then (0 : UInt8) else 1) = (if i.natAbs % 2 = 0 then 0 else 1)
  have : (i % 2 = 0) ↔ (i.natAbs % 2 = 0) := by omega
  by_cases h : i % 2 = 0
  · rw [ite_eq_left h, ite_eq_left (this.mp h)]
  · rw [ite_eq_right h, ite_eq_right (fun h' => h (this.mpr h'))]

private instance : Lean.Grind.CommRing GF where
  add_zero x := GF.ext' (by rw [GF.add_v, GF.zero_v, UInt8.xor_zero])
  add_comm x y := GF.ext' (by rw [GF.add_v, GF.add_v, UInt8.xor_comm])
  add_assoc x y z := GF.ext' (by rw [GF.add_v, GF.add_v, GF.add_v, GF.add_v, UInt8.xor_assoc])
  mul_assoc x y z := GF.ext' (by rw [GF.mul_v, GF.mul_v, GF.mul_v, GF.mul_v, gfMul_assoc])
  mul_one x := GF.ext' (by rw [GF.mul_v, GF.one_v, gfMul_comm, gfMul_one])
  one_mul x := GF.ext' (by rw [GF.mul_v, GF.one_v, gfMul_one])
  left_distrib x y z := GF.ext' (by rw [GF.mul_v, GF.add_v, GF.add_v, GF.mul_v, GF.mul_v, gfMul_xor_right])
  right_distrib x y z := GF.ext' (by rw [GF.mul_v, GF.add_v, GF.add_v, GF.mul_v, GF.mul_v, gfMul_xor_left])
  zero_mul x := GF.ext' (by rw [GF.mul_v, GF.zero_v, gfMul_comm, gfMul_zero])
  mul_zero x := GF.ext' (by rw [GF.mul_v, GF.zero_v, gfMul_zero])
  pow_zero x := rfl
  pow_succ x n := rfl
  ofNat_succ n := GF.ofNat'_succ n
  neg_add_cancel x := GF.ext' (by show x.v ^^^ x.v = 0; exact UInt8.xor_self)
  sub_eq_add_neg x y := rfl
  neg_zsmul i x := by
    show GF.ofInt' (-i) * x = GF.ofInt' i * x
    rw [GF.ofInt'_eq, GF.ofInt'_eq, Int.natAbs_neg]
  zsmul_natCast_eq_nsmul n x := by
    show GF.ofInt' (n : Int) * x = GF.ofNat' n * x
    rw [GF.ofInt'_eq, Int.natAbs_natCast]
  intCast_ofNat n := by
    show GF.ofInt' (n : Int) = GF.ofNat' n
    rw [GF.ofInt'_eq, Int.natAbs_natCast]
  intCast_neg i := by
    show GF.ofInt' (-i) = GF.ofInt' i
    rw [GF.ofInt'_eq, GF.ofInt'_eq, Int.natAbs_neg]
  mul_comm x y := GF.ext' (by rw [GF.mul_v, GF.mul_v, gfMul_comm])

private instance : Lean.Grind.IsCharP GF 2 where
  ofNat_ext_iff {x y} := by
    show GF.ofNat' x = GF.ofNat' y ↔ x % 2 = y % 2
    constructor
    · intro h
      have hv := congrArg GF.v h
      rw [GF.ofNat'_v, GF.ofNat'_v] at hv
      rcases Nat.mod_two_eq_zero_or_one x with hx | hx <;>
        rcases Nat.mod_two_eq_zero_or_one y with hy | hy
      · omega
      · rw [ite_eq_left hx, ite_eq_right (by omega)] at hv; exact absurd hv (by decide)
      · rw [ite_eq_right (by omega), ite_eq_left hy] at hv; exact absurd hv (by decide)
      · omega
    · intro h
      apply GF.ext'
      rw [GF.ofNat'_v, GF.ofNat'_v, h]

@[simp] private theorem GF.add_zero_s (x : GF) : x + 0 = x := GF.ext' (UInt8.xor_zero)
@[simp] private theorem GF.zero_add_s (x : GF) : 0 + x = x := GF.ext' (UInt8.zero_xor)
@[simp] private theorem GF.mul_zero_s (x : GF) : x * 0 = 0 := GF.ext' (gfMul_zero x.v)
@[simp] private theorem GF.zero_mul_s (x : GF) : 0 * x = 0 :=
  GF.ext' (by show gjMul 0 x.v = 0; rw [gfMul_comm]; exact gfMul_zero x.v)

private def GF.val (x : GF) : Nat := x.v.toNat

private theorem GF.val_add (x y : GF) : (x + y).val = x.val ^^^ y.val := UInt8.toNat_xor _ _

private theorem GF.val_mul (x y : GF) : (x * y).val = gfMulSpec x.val y.val := gfMul_exact _ _

private def toF (x : UInt8) : GF := ⟨x⟩

private theorem toF_val (x : UInt8) (_h : x.toNat < 256) : (toF x).val = x.toNat := rfl

private theorem toF_inj (x y : UInt8) (_hx : x.toNat < 256) (_hy : y.toNat < 256)
    (h : toF x = toF y) : x = y := congrArg GF.v h

private theorem toF_zero : toF 0 = 0 := rfl
private theorem toF_one : toF 1 = 1 := rfl

private theorem toF_eq_zero (x : UInt8) (_hx : x.toNat < 256) : toF x = 0 ↔ x = 0 := by
  constructor
  · intro h; exact congrArg GF.v h
  · rintro rfl; rfl

private theorem gjSub_can (a b : UInt8) (_ha : a.toNat < 256) (_hb : b.toNat < 256) :
    (gjSub a b).toNat < 256 := (gjSub a b).toNat_lt

private theorem gjMul_can (a b : UInt8) : (gjMul a b).toNat < 256 := (gjMul a b).toNat_lt

private theorem gjSub_toF (a b : UInt8) (_ha : a.toNat < 256) (_hb : b.toNat < 256) :
    toF (gjSub a b) = toF a - toF b := rfl

private theorem gjMul_toF (a b : UInt8) : toF (gjMul a b) = toF a * toF b := rfl

private theorem gjInv_can (a : UInt8) : (gjInv a).toNat < 256 := (gjInv a).toNat_lt

private theorem gjInv_toF (a : UInt8) (_ha : a.toNat < 256) (hne : a ≠ 0) :
    toF a * toF (gjInv a) = 1 := by
  rw [← gjMul_toF, (gfInv_exact a).2 hne]; rfl

private theorem gjInv_zero : gjInv 0 = 0 := (gfInv_exact 0).1 rfl

private theorem gjNeg_can (a : UInt8) (_ha : a.toNat < 256) : (gjNeg a).toNat < 256 :=
  (gjNeg a).toNat_lt

private theorem gjNeg_toF (a : UInt8) (_ha : a.toNat < 256) : toF (gjNeg a) = - toF a := rfl

-- Masks -----------------------------------------------------------------------
private def gjM (b : Bool) : UInt8 := if b then 255 else 0

private theorem gjM_not (b : Bool) : ~~~(gjM b) = gjM (!b) := by cases b <;> decide
private theorem gjM_and (a b : Bool) : gjM a &&& gjM b = gjM (a && b) := by
  cases a <;> cases b <;> decide
private theorem gjM_or (a b : Bool) : gjM a ||| gjM b = gjM (a || b) := by
  cases a <;> cases b <;> decide
private theorem gjM_true : gjM true = 255 := rfl
private theorem gjM_false : gjM false = 0 := rfl
private theorem gjM_inj (a b : Bool) : gjM a = gjM b ↔ a = b := by
  cases a <;> cases b <;> decide
private theorem gjM_eq_255 (a : Bool) : gjM a = 255 ↔ a = true := by cases a <;> decide
private theorem gjM_eq_0 (a : Bool) : gjM a = 0 ↔ a = false := by cases a <;> decide

private theorem gjSel_M (x y : UInt8) (b : Bool) : gjSel x y (gjM b) = if b then x else y := by
  cases b
  · show gjSel x y 0 = y; grind [gjSel]
  · show gjSel x y 255 = x; grind [gjSel]

private theorem gjZeroMask_eq : ∀ x : UInt8, gjZeroMask x = gjM (x == 0) := by decide
private theorem gjNonzeroMask_eq (x : UInt8) : gjNonzeroMask x = gjM (x != 0) := by
  unfold gjNonzeroMask; rw [gjZeroMask_eq, gjM_not]; rfl

-- Arrays ------------------------------------------------------------------------
private theorem getD_set {α : Type} (a : Array α) (i j : Nat) (v d : α) (hi : i < a.size) :
    (a.setIfInBounds i v).getD j d = if j = i then v else a.getD j d := by
  unfold Array.getD
  simp only [Array.size_setIfInBounds]
  by_cases hj : j < a.size
  · simp only [hj, ↓reduceDIte, Array.getInternal_eq_getElem, Array.getElem_setIfInBounds]
    by_cases hji : j = i
    · subst hji; simp
    · simp [hji, Ne.symm hji]
  · have hji : j ≠ i := by omega
    simp [hj, hji]

private theorem set_getD_self {α : Type} (a : Array α) (i : Nat) (d : α) :
    a.setIfInBounds i (a.getD i d) = a := by
  apply Array.ext
  · simp
  · intro j h1 h2
    rw [Array.getElem_setIfInBounds h2]
    by_cases hij : i = j
    · subst hij; simp_all [Array.getD]
    · simp [hij]

private theorem getD_replicate {α : Type} (n j : Nat) (v d : α) :
    (Array.replicate n v).getD j d = if j < n then v else d := by
  unfold Array.getD
  by_cases hj : j < n <;> simp [hj]

private theorem gjMapRange_size (g : Nat → UInt8 → UInt8) (a : Array UInt8) (j hi : Nat) :
    (gjMapRange g a j hi).size = a.size := by
  unfold gjMapRange
  split
  · rw [gjMapRange_size]; simp
  · rfl
termination_by hi - j

private theorem gjMapRange_getD (g : Nat → UInt8 → UInt8) (a : Array UInt8) (j hi k : Nat)
    (hhi : hi ≤ a.size) :
    (gjMapRange g a j hi).getD k 0 = if j ≤ k ∧ k < hi then g k (a.getD k 0) else a.getD k 0 := by
  unfold gjMapRange
  split
  · rename_i hj
    rw [gjMapRange_getD g _ (j + 1) hi k (by rw [Array.size_setIfInBounds]; exact hhi),
      getD_set _ _ _ _ _ (by omega)]
    by_cases hkj : k = j
    · subst hkj
      rw [ite_eq_right (by omega), ite_eq_left rfl, ite_eq_left (by omega)]
    · have : (j + 1 ≤ k ∧ k < hi) ↔ (j ≤ k ∧ k < hi) := by omega
      simp [hkj, this]
  · rename_i hj
    have : ¬ (j ≤ k ∧ k < hi) := by omega
    simp [this]
termination_by hi - j

-- Sums over `GF` ---------------------------------------------------------
private def fsum : Nat → (Nat → GF) → GF
  | 0, _ => 0
  | n + 1, f => fsum n f + f n

private theorem fsum_congr (n : Nat) (f g : Nat → GF) (h : ∀ j, j < n → f j = g j) :
    fsum n f = fsum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [fsum]
    rw [ih (fun j hj => h j (by omega)), h n (by omega)]

private theorem fsum_zero (n : Nat) (f : Nat → GF) (h : ∀ j, j < n → f j = 0) :
    fsum n f = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [fsum]
    rw [ih (fun j hj => h j (by omega)), h n (by omega)]; grind

private theorem fsum_sub (n : Nat) (f g : Nat → GF) :
    fsum n (fun j => f j - g j) = fsum n f - fsum n g := by
  induction n with
  | zero => show (0 : GF) = 0 - 0; grind
  | succ n ih => simp only [fsum]; rw [ih]; grind

private theorem fsum_add (n : Nat) (f g : Nat → GF) :
    fsum n (fun j => f j + g j) = fsum n f + fsum n g := by
  induction n with
  | zero => show (0 : GF) = 0 + 0; grind
  | succ n ih => simp only [fsum]; rw [ih]; grind

private theorem fsum_mul_left (n : Nat) (c : GF) (f : Nat → GF) :
    fsum n (fun j => c * f j) = c * fsum n f := by
  induction n with
  | zero => show (0 : GF) = c * 0; grind
  | succ n ih => simp only [fsum]; rw [ih]; grind

private theorem fsum_single (n j0 : Nat) (f : Nat → GF) (hj0 : j0 < n)
    (h : ∀ j, j < n → j ≠ j0 → f j = 0) : fsum n f = f j0 := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [fsum]
    by_cases hn : j0 = n
    · subst hn
      rw [fsum_zero j0 f (fun j hj => h j (by omega) (by omega))]; grind
    · rw [ih (by omega) (fun j hj hne => h j (by omega) hne), h n (by omega) (Ne.symm hn)]; grind

private theorem fsum_two (n j0 j1 : Nat) (f : Nat → GF) (hj0 : j0 < n) (hj1 : j1 < n)
    (hne : j0 ≠ j1) (h : ∀ j, j < n → j ≠ j0 → j ≠ j1 → f j = 0) :
    fsum n f = f j0 + f j1 := by
  have hsplit : fsum n f = fsum n (fun j => (if j = j0 then f j else 0) + (if j = j0 then 0 else f j)) :=
    fsum_congr n _ _ (fun j _ => by by_cases hj : j = j0 <;> simp [hj])
  rw [hsplit, fsum_add, fsum_single n j0 _ hj0 (fun j _ hj => by simp [hj]),
    fsum_single n j1 _ hj1 (fun j hj hj1' => by
      by_cases hjj : j = j0
      · simp [hjj]
      · simp [hjj]; exact h j hj hjj hj1')]
  simp [Ne.symm hne]

-- Row-major index arithmetic -----------------------------------------------------
private theorem idx_lt (i j m n : Nat) (hi : i < m) (hj : j < n) : i * n + j < m * n := by
  have h1 : (i + 1) * n ≤ m * n := Nat.mul_le_mul_right n hi
  rw [Nat.succ_mul] at h1; omega

private theorem row_range (i i0 j n : Nat) (hj : j < n) :
    (i0 * n ≤ i * n + j ∧ i * n + j < i0 * n + n) ↔ i = i0 := by
  constructor
  · intro ⟨h1, h2⟩
    rcases Nat.lt_trichotomy i i0 with hlt | heq | hgt
    · have : (i + 1) * n ≤ i0 * n := Nat.mul_le_mul_right n hlt
      rw [Nat.succ_mul] at this; omega
    · exact heq
    · have : (i0 + 1) * n ≤ i * n := Nat.mul_le_mul_right n hgt
      rw [Nat.succ_mul] at this; omega
  · rintro rfl; omega

private theorem idx_inj (i i' j j' n : Nat) (hj : j < n) (hj' : j' < n)
    (h : i * n + j = i' * n + j') : i = i' ∧ j = j' := by
  have hi : i = i' := (row_range i i' j n hj).mp ⟨by omega, by omega⟩
  subst hi; omega

private theorem gjSel_255 (x y : UInt8) : gjSel x y 255 = x := by grind [gjSel]
private theorem gjSel_0 (x y : UInt8) : gjSel x y 0 = y := by grind [gjSel]

private theorem row_end_le (i m n : Nat) (hi : i < m) : i * n + n ≤ m * n := by
  have h1 : (i + 1) * n ≤ m * n := Nat.mul_le_mul_right n hi
  rw [Nat.succ_mul] at h1; exact h1

private theorem gjMapRange_id (g : Nat → UInt8 → UInt8) (a : Array UInt8) (j hi : Nat)
    (hg : ∀ k x, g k x = x) : gjMapRange g a j hi = a := by
  unfold gjMapRange
  split
  · rw [hg, set_getD_self]; exact gjMapRange_id g a (j + 1) hi hg
  · rfl
termination_by hi - j

private theorem gjRowElimLane_eq (j len : Nat) (d f p : UInt8) (_hd : d.toNat < 256)
    (_hf : f.toNat < 256) (_hp : p.toNat < 256) : gjRowElimLane j len d f p = gjSub d (gjMul f p) :=
  rfl

private theorem u8_or_0 : ∀ x : UInt8, x ||| 0 = x := by decide

private theorem can_of_rows (B : Array UInt8) (m n : Nat) (hsz : B.size = m * n)
    (h : ∀ i j, i < m → j < n → (B.getD (i * n + j) 0).toNat < 256) :
    ∀ k, (B.getD k 0).toNat < 256 := by
  intro k
  by_cases hk : k < m * n
  · have hn : 0 < n := by
      rcases Nat.eq_zero_or_pos n with h0 | h0
      · subst h0; simp at hk
      · exact h0
    have hdm : n * (k / n) + k % n = k := Nat.div_add_mod k n
    have hi : k / n < m := (Nat.div_lt_iff_lt_mul hn).mpr hk
    have := h (k / n) (k % n) hi (Nat.mod_lt k hn)
    rwa [Nat.mul_comm (k / n) n, hdm] at this
  · unfold Array.getD; rw [dite_eq_right (by omega)]; decide

-- ============================================================================
-- Proof layer 2: loop specifications for the nullspace RREF
-- ============================================================================
private def IsM (x : UInt8) : Prop := x = 0 ∨ x = 255

private theorem IsM_gjM (b : Bool) : IsM (gjM b) := by cases b <;> simp [IsM, gjM]

private theorem IsM_eq (x : UInt8) (h : IsM x) : x = gjM (x == 255) := by
  rcases h with rfl | rfl <;> decide

private theorem gjM_beq_0 (b : Bool) : (gjM b == 0) = !b := by cases b <;> decide
private theorem gjM_beq_255 (b : Bool) : (gjM b == 255) = b := by cases b <;> decide

private def firstIdx (P : Nat → Bool) (i m : Nat) : Option Nat :=
  if _ : i < m then (if P i then some i else firstIdx P (i + 1) m) else none
termination_by m - i

private theorem firstIdx_step (P : Nat → Bool) (i m : Nat) (hi : i < m) :
    firstIdx P i m = if P i then some i else firstIdx P (i + 1) m := by
  rw [firstIdx]; simp [hi]

private theorem firstIdx_some (P : Nat → Bool) (i m p : Nat) (h : firstIdx P i m = some p) :
    i ≤ p ∧ p < m ∧ P p = true ∧ ∀ q, i ≤ q → q < p → P q = false := by
  unfold firstIdx at h
  split at h
  · rename_i hi
    split at h
    · rename_i hp
      cases h
      exact ⟨Nat.le_refl _, hi, hp, fun q h1 h2 => by omega⟩
    · rename_i hp
      have ih := firstIdx_some P (i + 1) m p h
      refine ⟨by omega, ih.2.1, ih.2.2.1, fun q h1 h2 => ?_⟩
      by_cases hq : q = i
      · subst hq; simpa using hp
      · exact ih.2.2.2 q (by omega) h2
  · cases h
termination_by m - i

private theorem firstIdx_none (P : Nat → Bool) (i m : Nat) (h : firstIdx P i m = none) :
    ∀ q, i ≤ q → q < m → P q = false := by
  unfold firstIdx at h
  split at h
  · rename_i hi
    split at h
    · cases h
    · rename_i hp
      intro q h1 h2
      by_cases hq : q = i
      · subst hq; simpa using hp
      · exact firstIdx_none P (i + 1) m h q (by omega) h2
  · intro q h1 h2; omega
termination_by m - i

private theorem firstIdx_congr (P P' : Nat → Bool) (i m : Nat)
    (h : ∀ q, i ≤ q → q < m → P q = P' q) : firstIdx P i m = firstIdx P' i m := by
  unfold firstIdx
  split
  · rename_i hi
    rw [h i (Nat.le_refl _) hi, firstIdx_congr P P' (i + 1) m (fun q h1 h2 => h q (by omega) h2)]
  · rfl
termination_by m - i

private theorem firstIdx_ge (P : Nat → Bool) (i m p : Nat) (h : firstIdx P i m = some p) :
    i ≤ p := (firstIdx_some P i m p h).1

private theorem gjPivotSearch_spec (A : Array UInt8) (n m c i0 : Nat) (f0 : Bool)
    (rowUsed onehot : Array UInt8) (hRU : ∀ i, IsM (rowUsed.getD i 0))
    (hRUs : rowUsed.size = m) (hOHs : onehot.size = n * m) (hc : c < n) :
    let P : Nat → Bool := fun i => (rowUsed.getD i 0 == 0) && (A.getD (i * n + c) 0 != 0)
    let r := gjPivotSearch A n m c i0 (gjM f0) rowUsed onehot
    r.1 = gjM (f0 || (firstIdx P i0 m).isSome) ∧
    r.2.1.size = m ∧ r.2.2.size = n * m ∧
    (∀ i, r.2.1.getD i 0 =
      if i0 ≤ i ∧ i < m then rowUsed.getD i 0 ||| gjM (!f0 && decide (firstIdx P i0 m = some i))
      else rowUsed.getD i 0) ∧
    (∀ c' i, i < m → r.2.2.getD (c' * m + i) 0 =
      if c' = c ∧ i0 ≤ i then gjM (!f0 && decide (firstIdx P i0 m = some i))
      else onehot.getD (c' * m + i) 0) := by
  intro P
  unfold gjPivotSearch
  split
  · rename_i hi
    dsimp only
    obtain ⟨b, hb⟩ : ∃ b, rowUsed.getD i0 0 = gjM b := ⟨_, IsM_eq _ (hRU i0)⟩
    have hP0 : P i0 = (!b && (A.getD (i0 * n + c) 0 != 0)) := by
      simp only [P, hb, gjM_beq_0]
    rw [hb, gjNonzeroMask_eq, gjM_not, gjM_not, gjM_and, gjM_and, gjM_or, gjM_or]
    have hlt : c * m + i0 < onehot.size := by
      rw [hOHs]; exact idx_lt c i0 n m hc hi
    have hlt2 : i0 < rowUsed.size := by omega
    generalize hnz : (A.getD (i0 * n + c) 0 != 0) = nzb at hP0
    let ru' := rowUsed.setIfInBounds i0 (gjM (b || (!f0 && !b && nzb)))
    let oh' := onehot.setIfInBounds (c * m + i0) (gjM (!f0 && !b && nzb))
    have hRU' : ∀ i, IsM (ru'.getD i 0) := by
      intro i; simp only [ru']; rw [getD_set _ _ _ _ _ hlt2]
      split
      · exact IsM_gjM _
      · exact hRU i
    have ih := gjPivotSearch_spec A n m c (i0 + 1) (f0 || (!f0 && !b && nzb)) ru' oh' hRU'
      (by simp [ru', hRUs]) (by simp [oh', hOHs]) hc
    dsimp only at ih
    have hcongr : firstIdx (fun i => (ru'.getD i 0 == 0) && (A.getD (i * n + c) 0 != 0)) (i0 + 1) m =
        firstIdx P (i0 + 1) m := by
      apply firstIdx_congr
      intro q h1 h2
      simp only [P, ru']
      rw [getD_set _ _ _ _ _ hlt2, ite_eq_right (by omega)]
    rw [hcongr] at ih
    have hfi : firstIdx P i0 m = if (!b && nzb) then some i0 else firstIdx P (i0 + 1) m := by
      rw [firstIdx_step P i0 m hi, hP0]
    have hfge : firstIdx P (i0 + 1) m ≠ some i0 := by
      intro h
      have := firstIdx_ge P _ _ _ h
      omega
    obtain ⟨ih1, ih2, ih3, ih4, ih5⟩ := ih
    refine ⟨?_, ih2, ih3, ?_, ?_⟩
    · rw [ih1, hfi]
      cases b <;> cases nzb <;> cases f0 <;> simp_all
    · intro i
      rw [ih4]
      by_cases hii : i = i0
      · subst hii
        have hni : ¬ (i + 1 ≤ i ∧ i < m) := by omega
        rw [ite_eq_right hni, ite_eq_left ⟨Nat.le_refl _, hi⟩]
        simp only [ru']
        rw [getD_set _ _ _ _ _ hlt2, ite_eq_left rfl, hb, hfi, gjM_or]
        cases b <;> cases nzb <;> cases f0 <;> simp_all
      · have hne' : ¬ i0 = i := Ne.symm hii
        simp only [ru', getD_set _ _ _ _ _ hlt2, hii, ↓reduceIte]
        have e : (i0 + 1 ≤ i ∧ i < m) ↔ (i0 ≤ i ∧ i < m) := by omega
        simp only [e]
        split
        · rw [hfi]
          cases b <;> cases nzb <;> cases f0 <;> simp_all
        · rfl
    · intro c' i him
      rw [ih5 c' i him]
      by_cases hcc : c' = c
      · subst hcc
        by_cases hii : i = i0
        · subst hii
          have hni : ¬ (c' = c' ∧ i + 1 ≤ i) := by omega
          rw [ite_eq_right hni, ite_eq_left ⟨rfl, Nat.le_refl _⟩]
          simp only [oh']
          rw [getD_set _ _ _ _ _ hlt, ite_eq_left rfl, hfi]
          cases b <;> cases nzb <;> cases f0 <;> simp_all
        · have hne' : ¬ i0 = i := Ne.symm hii
          simp only [true_and, oh']
          rw [getD_set _ _ _ _ _ hlt]
          have hne : c' * m + i ≠ c' * m + i0 := by omega
          simp only [hne, ↓reduceIte]
          by_cases h1 : i0 + 1 ≤ i
          · simp only [h1, show i0 ≤ i by omega, ↓reduceIte]
            rw [hfi]
            cases b <;> cases nzb <;> cases f0 <;> simp_all
          · simp only [h1, show ¬ i0 ≤ i by omega, ↓reduceIte]
      · simp only [hcc, false_and, ↓reduceIte, oh']
        rw [getD_set _ _ _ _ _ hlt]
        have hne : c' * m + i ≠ c * m + i0 := by
          intro h; exact hcc (idx_inj c' c i i0 m him hi h).1
        simp [hne]
  · rename_i hi
    have hnone : firstIdx P i0 m = none := by rw [firstIdx]; simp [hi]
    refine ⟨by simp [hnone], hRUs, hOHs, ?_, ?_⟩
    · intro i; simp only [show ¬ (i0 ≤ i ∧ i < m) by omega, ↓reduceIte]
    · intro c' i him
      simp only [show ¬ i0 ≤ i by omega, and_false, ↓reduceIte]
termination_by m - i0

-- ============================================================================
-- Proof layer 3: the nullspace RREF column invariant
-- ============================================================================
private def mat (A : Array UInt8) (n i j : Nat) : GF := toF (A.getD (i * n + j) 0)

private def KerOf (A : Array UInt8) (m n : Nat) (w : Nat → GF) : Prop :=
  ∀ i, i < m → fsum n (fun j => mat A n i j * w j) = 0

private theorem ker_step (M M' : Nat → Nat → GF) (m n p c : Nat) (inv : GF)
    (w : Nat → GF) (hp : p < m) (hinv : M p c * inv = 1)
    (hM' : ∀ i j, i < m → j < n →
      M' i j = if i = p then M p j * inv else M i j - M i c * (M p j * inv))
    (hk : ∀ i, i < m → fsum n (fun j => M' i j * w j) = 0) :
    ∀ i, i < m → fsum n (fun j => M i j * w j) = 0 := by
  have hrowp : fsum n (fun j => M p j * w j) = 0 := by
    have h := hk p hp
    rw [fsum_congr n _ (fun j => inv * (M p j * w j))
      (fun j hj => by rw [hM' p j hp hj, ite_eq_left rfl]; grind), fsum_mul_left] at h
    calc fsum n (fun j => M p j * w j)
        = (M p c * inv) * fsum n (fun j => M p j * w j) := by rw [hinv]; grind
      _ = M p c * (inv * fsum n (fun j => M p j * w j)) := by grind
      _ = 0 := by rw [h]; grind
  intro i hi
  by_cases hip : i = p
  · subst hip; exact hrowp
  · have h := hk i hi
    rw [fsum_congr n _ (fun j => M i j * w j - (M i c * inv) * (M p j * w j))
      (fun j hj => by rw [hM' i j hi hj, ite_eq_right hip]; grind), fsum_sub, fsum_mul_left, hrowp] at h
    grind

private theorem gjGather_none (A onehot : Array UInt8) (n m c i0 : Nat) (pv : UInt8)
    (buf : Array UInt8) (hoh : ∀ i, i0 ≤ i → i < m → onehot.getD (c * m + i) 0 = 0) :
    gjGather A onehot n m c i0 pv buf = (pv, buf) := by
  unfold gjGather
  split
  · rename_i hi
    dsimp only
    rw [hoh i0 (Nat.le_refl _) hi, gjSel_0, gjMapRange_id _ _ _ _ (fun k x => gjSel_0 _ _)]
    exact gjGather_none A onehot n m c (i0 + 1) pv buf (fun i h1 h2 => hoh i (by omega) h2)
  · rfl
termination_by m - i0

private theorem gjGather_some (A onehot : Array UInt8) (n m c i0 p : Nat) (pv : UInt8)
    (buf : Array UInt8) (hbuf : buf.size = n) (hp1 : i0 ≤ p) (hp2 : p < m)
    (hoh : ∀ i, i0 ≤ i → i < m → onehot.getD (c * m + i) 0 = if i = p then 255 else 0) :
    (gjGather A onehot n m c i0 pv buf).1 = A.getD (p * n + c) 0 ∧
    (gjGather A onehot n m c i0 pv buf).2.size = n ∧
    ∀ j, j < n → (gjGather A onehot n m c i0 pv buf).2.getD j 0 = A.getD (p * n + j) 0 := by
  unfold gjGather
  split
  · rename_i hi
    dsimp only
    by_cases hip : i0 = p
    · subst hip
      rw [hoh i0 (Nat.le_refl _) hi, ite_eq_left rfl, gjSel_255]
      rw [gjGather_none _ _ _ _ _ _ _ _
        (fun i h1 h2 => by rw [hoh i (by omega) h2, ite_eq_right (by omega)])]
      refine ⟨rfl, by rw [gjMapRange_size, hbuf], fun j hj => ?_⟩
      rw [gjMapRange_getD _ _ _ _ _ (by omega), ite_eq_left ⟨Nat.zero_le _, hj⟩, gjSel_255]
    · rw [hoh i0 (Nat.le_refl _) hi, ite_eq_right hip, gjSel_0,
        gjMapRange_id _ _ _ _ (fun k x => gjSel_0 _ _)]
      exact gjGather_some A onehot n m c (i0 + 1) p pv buf hbuf (by omega) hp2
        (fun i h1 h2 => hoh i (by omega) h2)
  · omega
termination_by m - i0

private theorem gjElimRows_spec (onehot buf : Array UInt8) (n m c : Nat) (found : UInt8)
    (i0 : Nat) (a : Array UInt8) (ha : a.size = m * n) (hc : c < n) :
    (gjElimRows onehot buf n m c found i0 a).size = m * n ∧
    ∀ i j, i < m → j < n → (gjElimRows onehot buf n m c found i0 a).getD (i * n + j) 0 =
      if i0 ≤ i then
        gjElimOrWriteLane j n (a.getD (i * n + j) 0)
          (gjSel (gjSel 0 (a.getD (i * n + c) 0) (onehot.getD (c * m + i) 0)) 0 found)
          (buf.getD j 0) (onehot.getD (c * m + i) 0)
      else a.getD (i * n + j) 0 := by
  unfold gjElimRows
  split
  · rename_i hi
    dsimp only
    have hle : i0 * n + n ≤ a.size := by rw [ha]; exact row_end_le i0 m n hi
    have ih := gjElimRows_spec onehot buf n m c found (i0 + 1)
      (gjMapRange (fun k x => gjElimOrWriteLane (k - i0 * n) n x
          (gjSel (gjSel 0 (a.getD (i0 * n + c) 0) (onehot.getD (c * m + i0) 0)) 0 found)
          (buf.getD (k - i0 * n) 0) (onehot.getD (c * m + i0) 0)) a (i0 * n) (i0 * n + n))
      (by rw [gjMapRange_size, ha]) hc
    refine ⟨ih.1, fun i j hi' hj => ?_⟩
    rw [ih.2 i j hi' hj, gjMapRange_getD _ _ _ _ _ hle, gjMapRange_getD _ _ _ _ _ hle]
    by_cases hii : i = i0
    · subst hii
      have e1 : (i * n ≤ i * n + j ∧ i * n + j < i * n + n) := by omega
      have e2 : (i * n ≤ i * n + c ∧ i * n + c < i * n + n) := by omega
      simp only [show ¬ (i + 1 ≤ i) by omega, ↓reduceIte, e1, Nat.le_refl,
        show i * n + j - i * n = j by omega, and_self]
    · have e1 : ¬ (i0 * n ≤ i * n + j ∧ i * n + j < i0 * n + n) := by
        rw [row_range i i0 j n hj]; exact hii
      have e2 : ¬ (i0 * n ≤ i * n + c ∧ i * n + c < i0 * n + n) := by
        rw [row_range i i0 c n hc]; exact hii
      have e3 : (i0 + 1 ≤ i) ↔ (i0 ≤ i) := by omega
      simp only [e1, e2, e3, ↓reduceIte]
  · rename_i hi
    refine ⟨ha, fun i j hi' hj => ?_⟩
    simp only [show ¬ (i0 ≤ i) by omega, ↓reduceIte]
termination_by m - i0

-- ============================================================================
-- Proof layer 4: one RREF column step preserves `NInv` (pivot found / not found)
-- ============================================================================
private theorem gjPivotSearch_spec0 (A : Array UInt8) (n m c : Nat) (rowUsed onehot : Array UInt8)
    (hRU : ∀ i, IsM (rowUsed.getD i 0)) (hRUs : rowUsed.size = m) (hOHs : onehot.size = n * m)
    (hc : c < n) (P : Nat → Bool)
    (hP : ∀ i, P i = ((rowUsed.getD i 0 == 0) && (A.getD (i * n + c) 0 != 0))) :
    let r := gjPivotSearch A n m c 0 0 rowUsed onehot
    r.1 = gjM (firstIdx P 0 m).isSome ∧ r.2.1.size = m ∧ r.2.2.size = n * m ∧
    (∀ i, r.2.1.getD i 0 =
      if i < m then rowUsed.getD i 0 ||| gjM (decide (firstIdx P 0 m = some i))
      else rowUsed.getD i 0) ∧
    (∀ c' i, i < m → r.2.2.getD (c' * m + i) 0 =
      if c' = c then gjM (decide (firstIdx P 0 m = some i))
      else onehot.getD (c' * m + i) 0) := by
  have hPeq : P = fun i => (rowUsed.getD i 0 == 0) && (A.getD (i * n + c) 0 != 0) := funext hP
  subst hPeq
  have h := gjPivotSearch_spec A n m c 0 false rowUsed onehot hRU hRUs hOHs hc
  simp only [gjM_false, Bool.false_or, Bool.not_false, Bool.true_and, Nat.zero_le, true_and,
    and_true] at h
  exact h

private structure NInv (A0 : Array UInt8) (n m c : Nat) (A rowUsed isPiv onehot : Array UInt8) :
    Prop where
  sA : A.size = m * n
  sRU : rowUsed.size = m
  sIP : isPiv.size = n
  sOH : onehot.size = n * m
  canA : ∀ k, (A.getD k 0).toNat < 256
  mRU : ∀ i, IsM (rowUsed.getD i 0)
  mIP : ∀ c', IsM (isPiv.getD c' 0)
  mOH : ∀ c' i, i < m → IsM (onehot.getD (c' * m + i) 0)
  ker : ∀ w, KerOf A m n w → KerOf A0 m n w
  fut : ∀ c', c ≤ c' → isPiv.getD c' 0 = 0 ∧ ∀ i, i < m → onehot.getD (c' * m + i) 0 = 0
  piv : ∀ c', c' < c → (isPiv.getD c' 0 = 255 ↔ ∃ i, i < m ∧ onehot.getD (c' * m + i) 0 = 255)
  uniq : ∀ c' i1 i2, i1 < m → i2 < m → onehot.getD (c' * m + i1) 0 = 255 →
    onehot.getD (c' * m + i2) 0 = 255 → i1 = i2
  used : ∀ i, i < m →
    (rowUsed.getD i 0 = 255 ↔ ∃ c', c' < c ∧ onehot.getD (c' * m + i) 0 = 255)
  excl : ∀ c1 c2 i, i < m → onehot.getD (c1 * m + i) 0 = 255 →
    onehot.getD (c2 * m + i) 0 = 255 → c1 = c2
  unit : ∀ c' p, c' < c → p < m → onehot.getD (c' * m + p) 0 = 255 →
    ∀ i, i < m → mat A n i c' = if i = p then 1 else 0
  zero : ∀ i, i < m → rowUsed.getD i 0 = 0 → ∀ c', c' < c → mat A n i c' = 0

private theorem nstep (A0 : Array UInt8) (n m c : Nat) (A rowUsed isPiv onehot buf : Array UInt8)
    (hc : c < n) (hbuf : buf.size = n) (h : NInv A0 n m c A rowUsed isPiv onehot) :
    let s := gjPivotSearch A n m c 0 0 rowUsed onehot
    let g := gjGather A s.2.2 n m c 0 0 (gjMapRange (fun _ _ => 0) buf 0 n)
    let buf1 := gjMapRange (fun _ x => gjMul x (gjInv g.1)) g.2 0 n
    NInv A0 n m (c + 1) (gjElimRows s.2.2 buf1 n m c s.1 0 A) s.2.1
      (isPiv.setIfInBounds c s.1) s.2.2 ∧ buf1.size = n := by
  intro s g buf1
  obtain ⟨sA, sRU, sIP, sOH, canA, mRU, mIP, mOH, ker, fut, piv, uniq, used, excl, unit, zero⟩ := h
  let P : Nat → Bool := fun i => (rowUsed.getD i 0 == 0) && (A.getD (i * n + c) 0 != 0)
  obtain ⟨hs1, hs2, hs3, hs4, hs5⟩ :=
    gjPivotSearch_spec0 A n m c rowUsed onehot mRU sRU sOH hc P (fun _ => rfl)
  have hbuf0 : (gjMapRange (fun _ _ => 0) buf 0 n).size = n := by rw [gjMapRange_size, hbuf]
  have hIPlt : c < isPiv.size := by omega
  have hmatA : ∀ i j, (mat A n i j).val = (A.getD (i * n + j) 0).toNat :=
    fun i j => toF_val _ (canA _)
  have hA' := gjElimRows_spec s.2.2 buf1 n m c s.1 0 A sA hc
  simp only [Nat.zero_le, ite_true] at hA'
  have hfut := fut c (Nat.le_refl _)
  cases hfi : firstIdx P 0 m with
  | none =>
    have hnone := firstIdx_none P 0 m hfi
    rw [hfi] at hs1 hs4 hs5
    simp only [Option.isSome_none, gjM_false, reduceCtorEq, decide_false, u8_or_0, ite_self]
      at hs1 hs4 hs5
    rw [hs1] at hA' ⊢
    have hOH2 : ∀ c' i, i < m → s.2.2.getD (c' * m + i) 0 = onehot.getD (c' * m + i) 0 := by
      intro c' i hi
      rw [hs5 c' i hi]
      split
      · rename_i hcc; subst hcc; rw [hfut.2 i hi]
      · rfl
    have hgat : g = (0, gjMapRange (fun _ _ => 0) buf 0 n) :=
      gjGather_none _ _ _ _ _ _ _ _ (fun i _ hi => by rw [hOH2 c i hi, hfut.2 i hi])
    have hb1s : buf1.size = n := by simp only [buf1, gjMapRange_size]; rw [hgat]; exact hbuf0
    have hA2 : ∀ i j, i < m → j < n → mat (gjElimRows s.2.2 buf1 n m c 0 0 A) n i j =
        mat A n i j ∧
        ((gjElimRows s.2.2 buf1 n m c 0 0 A).getD (i * n + j) 0).toNat < 256 := by
      intro i j hi hj
      have hb1v : (buf1.getD j 0).toNat < 256 := by
        simp only [buf1]; rw [gjMapRange_getD _ _ _ _ _ (by rw [hgat]; simp [hbuf0])]
        split
        · exact gjMul_can _ _
        · rw [hgat]; simp only
          rw [gjMapRange_getD _ _ _ _ _ (by omega), ite_eq_left ⟨Nat.zero_le _, hj⟩]; decide
      have e := hA'.2 i j hi hj
      rw [hOH2 c i hi, hfut.2 i hi, gjSel_0] at e
      unfold gjElimOrWriteLane at e
      rw [gjSel_0, gjRowElimLane_eq _ _ _ _ _ (canA _) (by decide) hb1v] at e
      unfold mat
      rw [e, gjSub_toF _ _ (canA _) (gjMul_can _ _), gjMul_toF, toF_zero]
      refine ⟨by grind, gjSub_can _ _ (canA _) (gjMul_can _ _)⟩
    refine ⟨⟨hA'.1, by rw [hs2], by simp [sIP], hs3,
      can_of_rows _ m n hA'.1 (fun i j hi hj => (hA2 i j hi hj).2), ?_, ?_, ?_, ?_, ?_, ?_, ?_,
      ?_, ?_, ?_, ?_⟩, hb1s⟩
    · intro i; rw [hs4]; exact mRU i
    · intro c'; rw [getD_set _ _ _ _ _ hIPlt]; split
      · exact Or.inl rfl
      · exact mIP c'
    · intro c' i hi; rw [hOH2 c' i hi]; exact mOH c' i hi
    · intro w hw; apply ker
      intro i hi
      rw [← hw i hi]
      exact fsum_congr n _ _ (fun j hj => by rw [(hA2 i j hi hj).1])
    · intro c' hc'
      rw [getD_set _ _ _ _ _ hIPlt, ite_eq_right (by omega)]
      refine ⟨(fut c' (by omega)).1, fun i hi => ?_⟩
      rw [hOH2 c' i hi]; exact (fut c' (by omega)).2 i hi
    · intro c' hc'
      rw [getD_set _ _ _ _ _ hIPlt]
      by_cases hcc : c' = c
      · subst hcc
        rw [ite_eq_left rfl]
        constructor
        · intro h0; exact absurd h0 (by decide)
        · rintro ⟨i, hi, h255⟩; rw [hOH2 c' i hi, hfut.2 i hi] at h255; exact absurd h255 (by decide)
      · rw [ite_eq_right hcc, piv c' (by omega)]
        constructor
        · rintro ⟨i, hi, h1⟩; exact ⟨i, hi, by rw [hOH2 c' i hi]; exact h1⟩
        · rintro ⟨i, hi, h1⟩; exact ⟨i, hi, by rw [← hOH2 c' i hi]; exact h1⟩
    · intro c' i1 i2 h1 h2 e1 e2
      rw [hOH2 c' i1 h1] at e1; rw [hOH2 c' i2 h2] at e2
      exact uniq c' i1 i2 h1 h2 e1 e2
    · intro i hi
      rw [hs4, used i hi]
      constructor
      · rintro ⟨c', hc', h1⟩; exact ⟨c', by omega, by rw [hOH2 c' i hi]; exact h1⟩
      · rintro ⟨c', hc', h1⟩
        rw [hOH2 c' i hi] at h1
        by_cases hcc : c' = c
        · subst hcc; rw [hfut.2 i hi] at h1; exact absurd h1 (by decide)
        · exact ⟨c', by omega, h1⟩
    · intro c1 c2 i hi e1 e2
      rw [hOH2 c1 i hi] at e1; rw [hOH2 c2 i hi] at e2
      exact excl c1 c2 i hi e1 e2
    · intro c' p hc' hp hpiv i hi
      rw [hOH2 c' p hp] at hpiv
      have hc'c : c' < c := by
        rcases Nat.lt_or_ge c' c with h1 | h1
        · exact h1
        · rw [(fut c' h1).2 p hp] at hpiv; exact absurd hpiv (by decide)
      rw [(hA2 i c' hi (by omega)).1]
      exact unit c' p hc'c hp hpiv i hi
    · intro i hi hru c' hc'
      rw [hs4] at hru
      rw [(hA2 i c' hi (by omega)).1]
      by_cases hcc : c' = c
      · subst hcc
        have hPi := hnone i (Nat.zero_le _) hi
        simp only [P, hru, beq_self_eq_true, Bool.true_and, bne_eq_false_iff_eq] at hPi
        unfold mat; rw [hPi]; rfl
      · exact zero i hi hru c' (by omega)
  | some p =>
    obtain ⟨-, hpm, hPp, hbefore⟩ := firstIdx_some P 0 m p hfi
    rw [hfi] at hs1 hs4 hs5
    simp only [Option.isSome_some, gjM_true, Option.some.injEq] at hs1 hs4 hs5
    rw [hs1] at hA' ⊢
    have hrup : rowUsed.getD p 0 = 0 := by
      simp only [P, Bool.and_eq_true, beq_iff_eq] at hPp; exact hPp.1
    have hApc : A.getD (p * n + c) 0 ≠ 0 := by
      simp only [P, Bool.and_eq_true, bne_iff_ne, ne_eq] at hPp; exact hPp.2
    have hRU2 : ∀ i, i < m → s.2.1.getD i 0 = if i = p then 255 else rowUsed.getD i 0 := by
      intro i hi
      rw [hs4, ite_eq_left hi]
      by_cases hip : i = p
      · subst hip; simp [hrup, gjM]
      · simp [Ne.symm hip, gjM, hip]
    have hOH2 : ∀ c' i, i < m → s.2.2.getD (c' * m + i) 0 =
        if c' = c then (if i = p then 255 else 0) else onehot.getD (c' * m + i) 0 := by
      intro c' i hi
      rw [hs5 c' i hi]
      by_cases hip : i = p
      · subst hip; simp [gjM]
      · simp [Ne.symm hip, gjM, hip]
    have hgat := gjGather_some A s.2.2 n m c 0 p 0 _ hbuf0 (Nat.zero_le _) hpm
      (fun i _ hi => by rw [hOH2 c i hi, ite_eq_left rfl])
    obtain ⟨hg1, hg2, hg3⟩ := hgat
    have hb1s : buf1.size = n := by simp only [buf1, gjMapRange_size]; exact hg2
    let inv := gjInv (A.getD (p * n + c) 0)
    have hinvF : toF (A.getD (p * n + c) 0) * toF inv = 1 := gjInv_toF _ (canA _) hApc
    have hb1v : ∀ j, j < n → buf1.getD j 0 = gjMul (A.getD (p * n + j) 0) inv := by
      intro j hj
      simp only [buf1]
      rw [gjMapRange_getD _ _ _ _ _ (Nat.le_of_eq hg2.symm), ite_eq_left ⟨Nat.zero_le _, hj⟩, hg3 j hj]
      show gjMul (A.getD (p * n + j) 0) (gjInv g.1) = _
      rw [hg1]
    have hA2 : ∀ i j, i < m → j < n →
        mat (gjElimRows s.2.2 buf1 n m c 255 0 A) n i j =
          (if i = p then mat A n p j * toF inv
           else mat A n i j - mat A n i c * (mat A n p j * toF inv)) ∧
        ((gjElimRows s.2.2 buf1 n m c 255 0 A).getD (i * n + j) 0).toNat < 256 := by
      intro i j hi hj
      have e := hA'.2 i j hi hj
      rw [hOH2 c i hi, ite_eq_left rfl, hb1v j hj] at e
      unfold gjElimOrWriteLane at e
      unfold mat
      by_cases hip : i = p
      · subst hip
        rw [ite_eq_left rfl, gjSel_255] at e
        rw [e, ite_eq_left rfl, gjMul_toF]
        exact ⟨rfl, gjMul_can _ _⟩
      · rw [ite_eq_right hip, gjSel_0, gjSel_0, gjSel_255,
          gjRowElimLane_eq _ _ _ _ _ (canA _) (canA _) (gjMul_can _ _)] at e
        rw [e, ite_eq_right hip, gjSub_toF _ _ (canA _) (gjMul_can _ _), gjMul_toF, gjMul_toF]
        exact ⟨rfl, gjSub_can _ _ (canA _) (gjMul_can _ _)⟩
    have hpnot : ∀ c', c' < c → onehot.getD (c' * m + p) 0 ≠ 255 := by
      intro c' hc' h1
      have := (used p hpm).mpr ⟨c', hc', h1⟩
      rw [hrup] at this; exact absurd this (by decide)
    refine ⟨⟨hA'.1, by rw [hs2], by simp [sIP], hs3,
      can_of_rows _ m n hA'.1 (fun i j hi hj => (hA2 i j hi hj).2), ?_, ?_, ?_, ?_, ?_, ?_, ?_,
      ?_, ?_, ?_, ?_⟩, hb1s⟩
    · intro i
      by_cases hi : i < m
      · rw [hRU2 i hi]; split
        · exact Or.inr rfl
        · exact mRU i
      · rw [hs4, ite_eq_right hi]; exact mRU i
    · intro c'; rw [getD_set _ _ _ _ _ hIPlt]; split
      · exact Or.inr rfl
      · exact mIP c'
    · intro c' i hi; rw [hOH2 c' i hi]
      split
      · split
        · exact Or.inr rfl
        · exact Or.inl rfl
      · exact mOH c' i hi
    · intro w hw; apply ker
      exact ker_step (mat A n) (mat (gjElimRows s.2.2 buf1 n m c 255 0 A) n) m n p c (toF inv) w
        hpm hinvF (fun i j hi hj => (hA2 i j hi hj).1) hw
    · intro c' hc'
      rw [getD_set _ _ _ _ _ hIPlt, ite_eq_right (by omega)]
      refine ⟨(fut c' (by omega)).1, fun i hi => ?_⟩
      rw [hOH2 c' i hi, ite_eq_right (by omega)]; exact (fut c' (by omega)).2 i hi
    · intro c' hc'
      rw [getD_set _ _ _ _ _ hIPlt]
      by_cases hcc : c' = c
      · subst hcc
        rw [ite_eq_left rfl]
        refine ⟨fun _ => ⟨p, hpm, by rw [hOH2 c' p hpm, ite_eq_left rfl, ite_eq_left rfl]⟩, fun _ => rfl⟩
      · rw [ite_eq_right hcc, piv c' (by omega)]
        constructor
        · rintro ⟨i, hi, h1⟩; exact ⟨i, hi, by rw [hOH2 c' i hi, ite_eq_right hcc]; exact h1⟩
        · rintro ⟨i, hi, h1⟩; exact ⟨i, hi, by rw [hOH2 c' i hi, ite_eq_right hcc] at h1; exact h1⟩
    · intro c' i1 i2 h1 h2 e1 e2
      rw [hOH2 c' i1 h1] at e1; rw [hOH2 c' i2 h2] at e2
      by_cases hcc : c' = c
      · rw [ite_eq_left hcc] at e1 e2
        by_cases h1p : i1 = p
        · by_cases h2p : i2 = p
          · rw [h1p, h2p]
          · rw [ite_eq_right h2p] at e2; exact absurd e2 (by decide)
        · rw [ite_eq_right h1p] at e1; exact absurd e1 (by decide)
      · rw [ite_eq_right hcc] at e1 e2; exact uniq c' i1 i2 h1 h2 e1 e2
    · intro i hi
      rw [hRU2 i hi]
      by_cases hip : i = p
      · subst hip
        refine ⟨fun _ => ⟨c, by omega, by rw [hOH2 c i hi, ite_eq_left rfl, ite_eq_left rfl]⟩,
          fun _ => by rw [ite_eq_left rfl]⟩
      · rw [ite_eq_right hip, used i hi]
        constructor
        · rintro ⟨c', hc', h1⟩
          exact ⟨c', by omega, by rw [hOH2 c' i hi, ite_eq_right (by omega)]; exact h1⟩
        · rintro ⟨c', hc', h1⟩
          rw [hOH2 c' i hi] at h1
          by_cases hcc : c' = c
          · rw [ite_eq_left hcc, ite_eq_right hip] at h1; exact absurd h1 (by decide)
          · rw [ite_eq_right hcc] at h1; exact ⟨c', by omega, h1⟩
    · intro c1 c2 i hi e1 e2
      rw [hOH2 c1 i hi] at e1; rw [hOH2 c2 i hi] at e2
      by_cases h1c : c1 = c
      · by_cases h2c : c2 = c
        · rw [h1c, h2c]
        · exfalso
          rw [ite_eq_left h1c] at e1
          have hip : i = p := by
            by_cases hip : i = p
            · exact hip
            · rw [ite_eq_right hip] at e1; exact absurd e1 (by decide)
          subst hip
          rw [ite_eq_right h2c] at e2
          have hc2 : c2 < c := by
            rcases Nat.lt_or_ge c2 c with h | h
            · exact h
            · rw [(fut c2 h).2 i hi] at e2; exact absurd e2 (by decide)
          exact hpnot c2 hc2 e2
      · by_cases h2c : c2 = c
        · exfalso
          rw [ite_eq_left h2c] at e2
          have hip : i = p := by
            by_cases hip : i = p
            · exact hip
            · rw [ite_eq_right hip] at e2; exact absurd e2 (by decide)
          subst hip
          rw [ite_eq_right h1c] at e1
          have hc1 : c1 < c := by
            rcases Nat.lt_or_ge c1 c with h | h
            · exact h
            · rw [(fut c1 h).2 i hi] at e1; exact absurd e1 (by decide)
          exact hpnot c1 hc1 e1
        · rw [ite_eq_right h1c] at e1; rw [ite_eq_right h2c] at e2; exact excl c1 c2 i hi e1 e2
    · intro c' p' hc' hp' hpiv i hi
      rw [hOH2 c' p' hp'] at hpiv
      rw [(hA2 i c' hi (by omega)).1]
      by_cases hcc : c' = c
      · subst hcc
        rw [ite_eq_left rfl] at hpiv
        have hpp : p' = p := by
          by_cases h1 : p' = p
          · exact h1
          · rw [ite_eq_right h1] at hpiv; exact absurd hpiv (by decide)
        subst hpp
        by_cases hip : i = p'
        · rw [ite_eq_left hip, ite_eq_left hip, hinvF.symm]; rfl
        · rw [ite_eq_right hip, ite_eq_right hip]
          have : mat A n p' c' * toF inv = 1 := hinvF
          rw [this]; grind
      · rw [ite_eq_right hcc] at hpiv
        have hc'c : c' < c := by
          rcases Nat.lt_or_ge c' c with h | h
          · exact h
          · rw [(fut c' h).2 p' hp'] at hpiv; exact absurd hpiv (by decide)
        have hpp' : p ≠ p' := by
          intro e; subst e; exact hpnot c' hc'c hpiv
        have hmp : mat A n p c' = 0 := by
          rw [unit c' p' hc'c hp' hpiv p hpm, ite_eq_right hpp']
        by_cases hip : i = p
        · subst hip; rw [ite_eq_left rfl, hmp, ite_eq_right hpp']; grind
        · rw [ite_eq_right hip, hmp, unit c' p' hc'c hp' hpiv i hi]; grind
    · intro i hi hru c' hc'
      rw [hRU2 i hi] at hru
      have hip : i ≠ p := by intro e; rw [ite_eq_left e] at hru; exact absurd hru (by decide)
      rw [ite_eq_right hip] at hru
      rw [(hA2 i c' hi (by omega)).1, ite_eq_right hip]
      by_cases hcc : c' = c
      · subst hcc
        have : mat A n p c' * toF inv = 1 := hinvF
        rw [this]; grind
      · rw [zero i hi hru c' (by omega), zero p hpm hrup c' (by omega)]; grind

-- ============================================================================
-- Proof layer 5: RREF loop, initial state, free-column vector extraction
-- ============================================================================
private theorem gjRrefCols_inv (n m c : Nat) (A0 A rowUsed isPiv onehot buf : Array UInt8)
    (hbuf : buf.size = n) (hcn : c ≤ n) (h : NInv A0 n m c A rowUsed isPiv onehot) :
    ∃ ru, NInv A0 n m n (gjRrefCols n m c A rowUsed isPiv onehot buf).1 ru
      (gjRrefCols n m c A rowUsed isPiv onehot buf).2.1
      (gjRrefCols n m c A rowUsed isPiv onehot buf).2.2 := by
  unfold gjRrefCols
  split
  · rename_i hc
    dsimp only
    have hst := nstep A0 n m c A rowUsed isPiv onehot buf hc hbuf h
    dsimp only at hst
    exact gjRrefCols_inv n m (c + 1) A0 _ _ _ _ _ hst.2 (by omega) hst.1
  · rename_i hc
    have : c = n := by omega
    subst this
    exact ⟨rowUsed, h⟩
termination_by n - c

private theorem ninv_init (A0 : Array UInt8) (n m : Nat) (hsz : A0.size = m * n)
    (hcan : ∀ k, (A0.getD k 0).toNat < 256) :
    NInv A0 n m 0 A0 (Array.replicate m 0) (Array.replicate n 0) (Array.replicate (n * m) 0) := by
  have z : ∀ (N k : Nat), (Array.replicate N (0 : UInt8)).getD k 0 = 0 := by
    intro N k; rw [getD_replicate]; split <;> rfl
  refine ⟨hsz, by simp, by simp, by simp, hcan, fun i => by rw [z]; exact Or.inl rfl,
    fun c' => by rw [z]; exact Or.inl rfl, fun c' i _ => by rw [z]; exact Or.inl rfl,
    fun w hw => hw, fun c' _ => ⟨z _ _, fun i _ => z _ _⟩, fun c' h => absurd h (by omega),
    fun c' i1 i2 _ _ e1 _ => by rw [z] at e1; exact absurd e1 (by decide),
    fun i _ => ?_, fun c1 c2 i _ e1 _ => by rw [z] at e1; exact absurd e1 (by decide),
    fun c' p h => absurd h (by omega), fun i _ _ c' h => absurd h (by omega)⟩
  rw [z]
  constructor
  · intro h; exact absurd h (by decide)
  · rintro ⟨c', h, _⟩; exact absurd h (by omega)

-- Extraction ----------------------------------------------------------------------
private theorem gjGatherEntry_none (A onehot : Array UInt8) (n m pc fc i0 : Nat) (val : UInt8)
    (hoh : ∀ i, i0 ≤ i → i < m → onehot.getD (pc * m + i) 0 = 0) :
    gjGatherEntry A onehot n m pc fc i0 val = val := by
  unfold gjGatherEntry
  split
  · rename_i hi
    rw [hoh i0 (Nat.le_refl _) hi, gjSel_0]
    exact gjGatherEntry_none A onehot n m pc fc (i0 + 1) val (fun i h1 h2 => hoh i (by omega) h2)
  · rfl
termination_by m - i0

private theorem gjGatherEntry_some (A onehot : Array UInt8) (n m pc fc i0 p : Nat) (val : UInt8)
    (hp1 : i0 ≤ p) (hp2 : p < m)
    (hoh : ∀ i, i0 ≤ i → i < m → onehot.getD (pc * m + i) 0 = if i = p then 255 else 0) :
    gjGatherEntry A onehot n m pc fc i0 val = A.getD (p * n + fc) 0 := by
  unfold gjGatherEntry
  split
  · rename_i hi
    by_cases hip : i0 = p
    · subst hip
      rw [hoh i0 (Nat.le_refl _) hi, ite_eq_left rfl, gjSel_255]
      exact gjGatherEntry_none A onehot n m pc fc (i0 + 1) _
        (fun i h1 h2 => by rw [hoh i (by omega) h2, ite_eq_right (by omega)])
    · rw [hoh i0 (Nat.le_refl _) hi, ite_eq_right hip, gjSel_0]
      exact gjGatherEntry_some A onehot n m pc fc (i0 + 1) p val (by omega) hp2
        (fun i h1 h2 => hoh i (by omega) h2)
  · omega
termination_by m - i0

private theorem gjBuildCand_spec (A onehot isPiv : Array UInt8) (n m fc : Nat) (isFree : UInt8)
    (pc0 : Nat) (cur : Array UInt8) (hcur : cur.size = n) :
    (gjBuildCand A onehot isPiv n m fc isFree pc0 cur).size = n ∧
    ∀ j, j < n → (gjBuildCand A onehot isPiv n m fc isFree pc0 cur).getD j 0 =
      if pc0 ≤ j then
        gjSel (gjNeg (gjGatherEntry A onehot n m j fc 0 0)) (cur.getD j 0) (isFree &&& isPiv.getD j 0)
      else cur.getD j 0 := by
  unfold gjBuildCand
  split
  · rename_i hpc
    dsimp only
    have ih := gjBuildCand_spec A onehot isPiv n m fc isFree (pc0 + 1)
      (cur.setIfInBounds pc0 (gjSel (gjNeg (gjGatherEntry A onehot n m pc0 fc 0 0))
        (cur.getD pc0 0) (isFree &&& isPiv.getD pc0 0))) (by simp [hcur])
    refine ⟨ih.1, fun j hj => ?_⟩
    rw [ih.2 j hj, getD_set _ _ _ _ _ (by omega)]
    by_cases hjp : j = pc0
    · subst hjp
      rw [ite_eq_right (by omega : ¬ (j + 1 ≤ j)), ite_eq_left rfl, ite_eq_left (Nat.le_refl _)]
    · have e : (pc0 + 1 ≤ j) ↔ (pc0 ≤ j) := by omega
      simp [hjp, e]
  · rename_i hpc
    refine ⟨hcur, fun j hj => ?_⟩
    rw [ite_eq_right (by omega)]
termination_by n - pc0

private theorem getD_modify (out : Array (Array UInt8)) (s s' : Nat) (f : Array UInt8 → Array UInt8)
    (hs : s < out.size) :
    (out.modify s f).getD s' #[] = if s' = s then f (out.getD s #[]) else out.getD s' #[] := by
  unfold Array.getD
  simp only [Array.size_modify]
  by_cases hs' : s' < out.size
  · simp only [hs', ↓reduceDIte, Array.getInternal_eq_getElem, Array.getElem_modify]
    by_cases h : s' = s
    · subst h; simp [hs]
    · simp [h, Ne.symm h]
  · have : s' ≠ s := by omega
    simp [hs', this]

/-- A returned vector: `n` entries forming a kernel vector of `A0`. -/
private def GoodVec (A0 : Array UInt8) (m n : Nat) (v : Array UInt8) : Prop :=
  v.size = n ∧ (∀ j, (v.getD j 0).toNat < 256) ∧ KerOf A0 m n (fun j => toF (v.getD j 0))

private theorem GoodVec_congr (A0 : Array UInt8) (m n : Nat) (v v' : Array UInt8)
    (hs : v'.size = n) (hv : ∀ j, v'.getD j 0 = v.getD j 0) (h : GoodVec A0 m n v) :
    GoodVec A0 m n v' := by
  obtain ⟨_, h2, h3⟩ := h
  refine ⟨hs, fun j => by rw [hv]; exact h2 j, ?_⟩
  intro i hi; rw [← h3 i hi]
  exact fsum_congr n _ _ (fun j _ => by simp only [hv])

private theorem place_vec (cur v : Array UInt8) (n : Nat) (b : Bool) (hv : v.size = n)
    (hc : cur.size = n) :
    (gjMapRange (fun j x => gjSel (cur.getD j 0) x (gjM b)) v 0 n).size = n ∧
    ∀ j, (gjMapRange (fun j x => gjSel (cur.getD j 0) x (gjM b)) v 0 n).getD j 0 =
      if b then cur.getD j 0 else v.getD j 0 := by
  refine ⟨by rw [gjMapRange_size, hv], fun j => ?_⟩
  rw [gjMapRange_getD _ _ _ _ _ (by omega)]
  split
  · rw [gjSel_M]
  · have h1 : v.getD j 0 = 0 := by unfold Array.getD; rw [dite_eq_right (by omega)]
    have h2 : cur.getD j 0 = 0 := by unfold Array.getD; rw [dite_eq_right (by omega)]
    rw [h1, h2]; split <;> rfl

private theorem gjPlace_spec (cur : Array UInt8) (n : Nat) (isFree : UInt8) (t s0 : Nat)
    (placed : UInt8) (out : Array (Array UInt8)) (filled : Array UInt8) (A0 : Array UInt8) (m : Nat)
    (hcs : cur.size = n)
    (hcur : isFree = 255 → GoodVec A0 m n cur ∧ ∃ j, j < n ∧ cur.getD j 0 = 1)
    (hfree : IsM isFree) (hplaced : IsM placed) (hfm : ∀ s, IsM (filled.getD s 0))
    (hout : out.size = t) (hfs : filled.size = t)
    (hgood : ∀ s, s < t → GoodVec A0 m n (out.getD s #[]))
    (hone : ∀ s, s < t → filled.getD s 0 = 255 → ∃ j, j < n ∧ (out.getD s #[]).getD j 0 = 1) :
    (gjPlace cur n isFree t s0 placed out filled).1.size = t ∧
    (gjPlace cur n isFree t s0 placed out filled).2.size = t ∧
    (∀ s, IsM ((gjPlace cur n isFree t s0 placed out filled).2.getD s 0)) ∧
    (∀ s, s < t → GoodVec A0 m n ((gjPlace cur n isFree t s0 placed out filled).1.getD s #[])) ∧
    (∀ s, s < t → (gjPlace cur n isFree t s0 placed out filled).2.getD s 0 = 255 →
      ∃ j, j < n ∧ ((gjPlace cur n isFree t s0 placed out filled).1.getD s #[]).getD j 0 = 1) := by
  unfold gjPlace
  split
  · rename_i hs
    dsimp only
    obtain ⟨b1, hb1⟩ : ∃ b, isFree = gjM b := ⟨_, IsM_eq _ hfree⟩
    obtain ⟨b2, hb2⟩ : ∃ b, placed = gjM b := ⟨_, IsM_eq _ hplaced⟩
    obtain ⟨b3, hb3⟩ : ∃ b, filled.getD s0 0 = gjM b := ⟨_, IsM_eq _ (hfm s0)⟩
    have htake : isFree &&& ~~~placed &&& ~~~(filled.getD s0 0) = gjM (b1 && !b2 && !b3) := by
      rw [hb1, hb2, hb3, gjM_not, gjM_not, gjM_and, gjM_and]
    rw [htake]
    have hs0o : s0 < out.size := by omega
    have hs0f : s0 < filled.size := by omega
    have hpv := place_vec cur (out.getD s0 #[]) n (b1 && !b2 && !b3) (hgood s0 hs).1 hcs
    apply gjPlace_spec cur n isFree t (s0 + 1) _ _ _ A0 m hcs hcur hfree
    · rw [hb2, gjM_or]; exact IsM_gjM _
    · intro s; rw [getD_set _ _ _ _ _ hs0f]
      by_cases hss : s = s0
      · rw [ite_eq_left hss, hb3, gjM_or]; exact IsM_gjM _
      · rw [ite_eq_right hss]; exact hfm s
    · simp [hout]
    · simp [hfs]
    · intro s hst
      rw [getD_modify _ _ _ _ hs0o]
      by_cases hss : s = s0
      · rw [ite_eq_left hss]; subst hss
        by_cases hb : (b1 && !b2 && !b3) = true
        · have hfr : isFree = 255 := by
            rw [hb1]; simp only [Bool.and_eq_true] at hb; rw [hb.1.1]; rfl
          exact GoodVec_congr A0 m n cur _ hpv.1 (fun j => by rw [hpv.2 j, ite_eq_left hb])
            (hcur hfr).1
        · exact GoodVec_congr A0 m n (out.getD s #[]) _ hpv.1
            (fun j => by rw [hpv.2 j, ite_eq_right hb]) (hgood s hst)
      · rw [ite_eq_right hss]; exact hgood s hst
    · intro s hst hf
      rw [getD_modify _ _ _ _ hs0o]
      rw [getD_set _ _ _ _ _ hs0f] at hf
      by_cases hss : s = s0
      · rw [ite_eq_left hss]; subst hss
        rw [ite_eq_left rfl, hb3, gjM_or, gjM_eq_255] at hf
        by_cases hb : (b1 && !b2 && !b3) = true
        · have hfr : isFree = 255 := by
            rw [hb1]; simp only [Bool.and_eq_true] at hb; rw [hb.1.1]; rfl
          obtain ⟨j, hj, h1⟩ := (hcur hfr).2
          exact ⟨j, hj, by rw [hpv.2 j, ite_eq_left hb]; exact h1⟩
        · have hb3t : b3 = true := by
            cases b3 <;> simp_all
          obtain ⟨j, hj, h1⟩ := hone s hst (by rw [hb3, hb3t]; rfl)
          exact ⟨j, hj, by rw [hpv.2 j, ite_eq_right hb]; exact h1⟩
      · rw [ite_eq_right hss]; rw [ite_eq_right hss] at hf
        exact hone s hst hf
  · exact ⟨hout, hfs, hfm, hgood, hone⟩
termination_by t - s0

private theorem ninv_col (A0 A rowUsed isPiv onehot : Array UInt8) (n m : Nat)
    (h : NInv A0 n m n A rowUsed isPiv onehot) (j : Nat) (hj : j < n) :
    (isPiv.getD j 0 = 255 ∧ ∃ p, p < m ∧ onehot.getD (j * m + p) 0 = 255 ∧
      ∀ i, i < m → onehot.getD (j * m + i) 0 = if i = p then 255 else 0) ∨
    (isPiv.getD j 0 = 0 ∧ ∀ i, i < m → onehot.getD (j * m + i) 0 = 0) := by
  rcases h.mIP j with h0 | h255
  · right
    refine ⟨h0, fun i hi => ?_⟩
    rcases h.mOH j i hi with e | e
    · exact e
    · have := (h.piv j hj).mpr ⟨i, hi, e⟩
      rw [h0] at this; exact absurd this (by decide)
  · left
    obtain ⟨p, hp, hpe⟩ := (h.piv j hj).mp h255
    refine ⟨h255, p, hp, hpe, fun i hi => ?_⟩
    split
    · rename_i hip; subst hip; exact hpe
    · rename_i hip
      rcases h.mOH j i hi with e | e
      · exact e
      · exact absurd (h.uniq j i p hi hp e hpe) hip

private theorem cand_good (A0 A rowUsed isPiv onehot : Array UInt8) (n m fc : Nat)
    (cur : Array UInt8) (h : NInv A0 n m n A rowUsed isPiv onehot) (hfc : fc < n)
    (hcur : cur.size = n) :
    let isFree := ~~~(isPiv.getD fc 0)
    let cur2 := gjBuildCand A onehot isPiv n m fc isFree 0
      ((gjMapRange (fun _ _ => 0) cur 0 n).setIfInBounds fc (gjSel 1 0 isFree))
    cur2.size = n ∧ IsM isFree ∧
    (isFree = 255 → GoodVec A0 m n cur2 ∧ ∃ j, j < n ∧ cur2.getD j 0 = 1) := by
  intro isFree cur2
  have hz : (gjMapRange (fun _ _ => (0 : UInt8)) cur 0 n).size = n := by rw [gjMapRange_size, hcur]
  have hzv : ∀ j, (gjMapRange (fun _ _ => (0 : UInt8)) cur 0 n).getD j 0 = 0 := by
    intro j; rw [gjMapRange_getD _ _ _ _ _ (by omega)]; split
    · rfl
    · unfold Array.getD; rw [dite_eq_right (by omega)]
  have hc1s : ((gjMapRange (fun _ _ => (0 : UInt8)) cur 0 n).setIfInBounds fc
      (gjSel 1 0 isFree)).size = n := by simp [hz]
  have hbc := gjBuildCand_spec A onehot isPiv n m fc isFree 0 _ hc1s
  obtain ⟨b, hb⟩ : ∃ b, isPiv.getD fc 0 = gjM b := ⟨_, IsM_eq _ (h.mIP fc)⟩
  have hfreeM : isFree = gjM (!b) := by simp only [isFree]; rw [hb, gjM_not]
  refine ⟨hbc.1, by rw [hfreeM]; exact IsM_gjM _, fun hfree => ?_⟩
  have hbf : b = false := by rw [hfreeM, gjM_eq_255] at hfree; simpa using hfree
  have hfc0 : isPiv.getD fc 0 = 0 := by rw [hb, hbf]; rfl
  have hc1v : ∀ j, ((gjMapRange (fun _ _ => (0 : UInt8)) cur 0 n).setIfInBounds fc
      (gjSel 1 0 isFree)).getD j 0 = if j = fc then 1 else 0 := by
    intro j; rw [getD_set _ _ _ _ _ (by omega), hzv, hfree, gjSel_255]
  -- entry formula
  have hent : ∀ j, j < n → (cur2.getD j 0 = if isPiv.getD j 0 = 255 then
      gjNeg (gjGatherEntry A onehot n m j fc 0 0) else if j = fc then 1 else 0) := by
    intro j hj
    rw [hbc.2 j hj, ite_eq_left (Nat.zero_le _), hc1v j, hfree]
    rcases h.mIP j with e | e
    · rw [e, show (255 : UInt8) &&& 0 = 0 by decide, gjSel_0,
        ite_eq_right (show ¬ ((0 : UInt8) = 255) by decide)]
    · rw [e, show (255 : UInt8) &&& 255 = 255 by decide, gjSel_255, ite_eq_left rfl]
  have hpivent : ∀ j p, j < n → p < m → onehot.getD (j * m + p) 0 = 255 →
      cur2.getD j 0 = gjNeg (A.getD (p * n + fc) 0) := by
    intro j p hj hp hpe
    rw [hent j hj]
    rcases ninv_col A0 A rowUsed isPiv onehot n m h j hj with ⟨e, p', hp', hpe', hcol⟩ | ⟨e, hcol⟩
    · rw [ite_eq_left e]
      have hpp : p = p' := h.uniq j p p' hp hp' hpe hpe'
      subst hpp
      rw [gjGatherEntry_some A onehot n m j fc 0 p 0 (Nat.zero_le _) hp
        (fun i _ hi => hcol i hi)]
    · rw [hcol p hp] at hpe; exact absurd hpe (by decide)
  have hcan2 : ∀ j, (cur2.getD j 0).toNat < 256 := by
    intro j
    by_cases hj : j < n
    · rw [hent j hj]
      split
      · rename_i e
        rcases ninv_col A0 A rowUsed isPiv onehot n m h j hj with ⟨_, p', hp', _, hcol⟩ | ⟨e', _⟩
        · rw [gjGatherEntry_some A onehot n m j fc 0 p' 0 (Nat.zero_le _) hp'
            (fun i _ hi => hcol i hi)]
          exact gjNeg_can _ (h.canA _)
        · rw [e'] at e; exact absurd e (by decide)
      · split <;> decide
    · unfold Array.getD; rw [dite_eq_right (by rw [hbc.1]; omega)]; decide
  have hfcv : cur2.getD fc 0 = 1 := by rw [hent fc hfc, hfc0, ite_eq_right (by decide), ite_eq_left rfl]
  refine ⟨⟨hbc.1, hcan2, ?_⟩, fc, hfc, hfcv⟩
  apply h.ker
  intro i hi
  rcases h.mRU i with hru | hru
  · exact fsum_zero n _ (fun j hj => by
      rw [show mat A n i j = 0 from h.zero i hi hru j hj]; grind)
  · obtain ⟨c0, hc0, hc0e⟩ := (h.used i hi).mp hru
    have hpc0 : isPiv.getD c0 0 = 255 := (h.piv c0 hc0).mpr ⟨i, hi, hc0e⟩
    have hne : fc ≠ c0 := by intro e; subst e; rw [hfc0] at hpc0; exact absurd hpc0 (by decide)
    rw [fsum_two n fc c0 _ hfc hc0 hne]
    · dsimp only
      rw [hfcv, hpivent c0 i hc0 hi hc0e, h.unit c0 i hc0 hi hc0e i hi, ite_eq_left rfl,
        gjNeg_toF _ (h.canA _), toF_one]
      unfold mat; grind
    · intro j hj hjfc hjc0
      dsimp only
      rcases ninv_col A0 A rowUsed isPiv onehot n m h j hj with ⟨e, p', hp', hpe', _⟩ | ⟨e, _⟩
      · have hpi : i ≠ p' := by
          intro hip; subst hip; exact hjc0 (h.excl j c0 i hi hpe' hc0e)
        rw [h.unit j p' hj hp' hpe' i hi, ite_eq_right hpi]; grind
      · rw [hent j hj, ite_eq_right (by rw [e]; decide), ite_eq_right hjfc, toF_zero]; grind

-- ============================================================================
-- Proof layer 6: extraction loop and the nullspace kernel theorem
-- ============================================================================
private theorem gjExtract_spec (A0 A rowUsed isPiv onehot : Array UInt8) (n m t fc : Nat)
    (h : NInv A0 n m n A rowUsed isPiv onehot)
    (cur : Array UInt8) (out : Array (Array UInt8)) (filled : Array UInt8)
    (hcur : cur.size = n) (hfm : ∀ s, IsM (filled.getD s 0))
    (hout : out.size = t) (hfs : filled.size = t)
    (hgood : ∀ s, s < t → GoodVec A0 m n (out.getD s #[]))
    (hone : ∀ s, s < t → filled.getD s 0 = 255 → ∃ j, j < n ∧ (out.getD s #[]).getD j 0 = 1) :
    (gjExtract A onehot isPiv n m t fc cur out filled).1.size = t ∧
    (gjExtract A onehot isPiv n m t fc cur out filled).2.size = t ∧
    (∀ s, IsM ((gjExtract A onehot isPiv n m t fc cur out filled).2.getD s 0)) ∧
    (∀ s, s < t → GoodVec A0 m n ((gjExtract A onehot isPiv n m t fc cur out filled).1.getD s #[])) ∧
    (∀ s, s < t → (gjExtract A onehot isPiv n m t fc cur out filled).2.getD s 0 = 255 →
      ∃ j, j < n ∧ ((gjExtract A onehot isPiv n m t fc cur out filled).1.getD s #[]).getD j 0 = 1) := by
  unfold gjExtract
  split
  · rename_i hfc
    dsimp only
    obtain ⟨hc2s, hfreeM, hc2⟩ := cand_good A0 A rowUsed isPiv onehot n m fc cur h hfc hcur
    have hp := gjPlace_spec _ n _ t 0 0 out filled A0 m hc2s hc2 hfreeM (Or.inl rfl) hfm hout hfs
      hgood hone
    exact gjExtract_spec A0 A rowUsed isPiv onehot n m t (fc + 1) h _ _ _ hc2s hp.2.2.1 hp.1
      hp.2.1 hp.2.2.2.1 hp.2.2.2.2
  · exact ⟨hout, hfs, hfm, hgood, hone⟩
termination_by n - fc

/-- `Σ_{j<n} a[i*n+j] * w[j]` in `GF(2^8)` on byte values: XOR of the specification products
`gfMulSpec`. -/
def gjDot (a w : Array UInt8) (n i : Nat) : Nat → Nat
  | 0 => 0
  | j + 1 => gjDot a w n i j ^^^ gfMulSpec (a.getD (i * n + j) 0).toNat (w.getD j 0).toNat

private theorem gjDot_val (a w : Array UInt8) (n i k : Nat) :
    (fsum k (fun j => mat a n i j * toF (w.getD j 0))).val = gjDot a w n i k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [fsum, gjDot, GF.val_add, GF.val_mul, ← ih]; rfl

/-- **Kernel soundness of the `GF(2^8)` `ct_right_nullspace_fixed`** (the proof of the `F_251`
theorem, unchanged; the byte bound `< 256` is the former canonicity condition and always holds).
For a row-major `rows × cols` input, every one of the `t` returned vectors has `cols` entries and
lies in the right kernel (`Y * w = 0` in `GF(2^8)`) -- whatever the flag is. The flag is a
`0x00`/`0xFF` mask, and when it is `0xFF` the first returned vector is nonzero (it has an entry
equal to 1, at its free column). -/
theorem gfCtRightNullspaceFixed_kernel (a : Array UInt8) (rows cols t : UInt64)
    (hsz : a.size = rows.toNat * cols.toNat) (hcan : ∀ k, (a.getD k 0).toNat < 256) :
    (gfCtRightNullspaceFixed a rows cols t).1.size = t.toNat ∧
    ((gfCtRightNullspaceFixed a rows cols t).2 = 0 ∨ (gfCtRightNullspaceFixed a rows cols t).2 = 255) ∧
    (∀ s, s < t.toNat →
      ((gfCtRightNullspaceFixed a rows cols t).1.getD s #[]).size = cols.toNat ∧
      (∀ j, (((gfCtRightNullspaceFixed a rows cols t).1.getD s #[]).getD j 0).toNat < 256) ∧
      ∀ i, i < rows.toNat →
        gjDot a ((gfCtRightNullspaceFixed a rows cols t).1.getD s #[]) cols.toNat i cols.toNat
          = 0) ∧
    ((gfCtRightNullspaceFixed a rows cols t).2 = 255 →
      ∃ j, j < cols.toNat ∧ ((gfCtRightNullspaceFixed a rows cols t).1.getD 0 #[]).getD j 0 = 1) := by
  have hz : ∀ (N k : Nat), (Array.replicate N (0 : UInt8)).getD k 0 = 0 := by
    intro N k; rw [getD_replicate]; split <;> rfl
  have hinit := ninv_init a cols.toNat rows.toNat hsz hcan
  obtain ⟨ru, hN⟩ := gjRrefCols_inv cols.toNat rows.toNat 0 a a _ _ _
    (Array.replicate cols.toNat 0) (by simp) (Nat.zero_le _) hinit
  have hE := gjExtract_spec a _ ru _ _ cols.toNat rows.toNat t.toNat 0 hN
    (Array.replicate cols.toNat 0) (Array.replicate t.toNat (Array.replicate cols.toNat 0))
    (Array.replicate t.toNat 0) (by simp) (fun s => by rw [hz]; exact Or.inl rfl) (by simp)
    (by simp)
    (fun s hs => by
      rw [getD_replicate, ite_eq_left hs]
      refine ⟨by simp, fun j => by rw [hz]; decide, fun i _ => fsum_zero _ _ (fun j _ => ?_)⟩
      dsimp only; rw [hz, toF_zero]; grind)
    (fun s _ h0 => by rw [hz] at h0; exact absurd h0 (by decide))
  obtain ⟨e1, e2, e3, e4, e5⟩ := hE
  unfold gfCtRightNullspaceFixed
  dsimp only
  refine ⟨e1, ?_, fun s hs => ?_, ?_⟩
  · split
    · exact e3 0
    · exact Or.inl rfl
  · obtain ⟨g1, g2, g3⟩ := e4 s hs
    refine ⟨g1, g2, fun i hi => ?_⟩
    rw [← gjDot_val, g3 i hi]; rfl
  · split
    · rename_i ht; exact e5 0 ht
    · intro h0; exact absurd h0 (by decide)

-- ============================================================================

-- ============================================================================
-- Proof layer 7: `ct_solve_colmajor` -- loop specifications
-- ============================================================================
private theorem u8_and_0 : ∀ x : UInt8, x &&& 0 = 0 := by decide
private theorem u8_and_255 : ∀ x : UInt8, x &&& 255 = x := by decide
private theorem u8_255_and : ∀ x : UInt8, 255 &&& x = x := by decide
private theorem u8_0_and : ∀ x : UInt8, 0 &&& x = 0 := by decide
private theorem u8_0_or : ∀ x : UInt8, 0 ||| x = x := by decide

private theorem cm_xor_eq_zero (x y : UInt8) : x ^^^ y = 0 ↔ x = y := by
  constructor
  · intro h
    have h2 : x ^^^ y ^^^ y = 0 ^^^ y := by rw [h]
    rwa [UInt8.xor_assoc, UInt8.xor_self, UInt8.xor_zero, UInt8.zero_xor] at h2
  · intro h; subst h; exact UInt8.xor_self

private theorem cm_zm_xor (x y : UInt8) : gjZeroMask (x ^^^ y) = gjM (x == y) := by
  rw [gjZeroMask_eq]
  by_cases h : x = y
  · subst h; rw [UInt8.xor_self, beq_self_eq_true, beq_self_eq_true]
  · have h' : x ^^^ y ≠ 0 := fun h' => h ((cm_xor_eq_zero x y).mp h')
    rw [beq_false_of_ne h', beq_false_of_ne h]

private theorem cm_blend (l cb : UInt8) (b : Bool) :
    ((l &&& ~~~(gjM b)) ||| (cb &&& gjM b)) = if b then cb else l := by
  cases b
  · show ((l &&& ~~~(0 : UInt8)) ||| (cb &&& 0)) = l
    rw [show ~~~(0 : UInt8) = 255 from rfl, u8_and_255, u8_and_0, u8_or_0]
  · show ((l &&& ~~~(255 : UInt8)) ||| (cb &&& 255)) = cb
    rw [show ~~~(255 : UInt8) = 0 from rfl, u8_and_255, u8_and_0, u8_0_or]

private theorem cm_fsel (v f : UInt8) (b : Bool) :
    (v ^^^ (gjM b &&& (v ^^^ f))) = if b then f else v := by
  cases b
  · show (v ^^^ ((0 : UInt8) &&& (v ^^^ f))) = v
    rw [u8_0_and, UInt8.xor_zero]
  · show (v ^^^ ((255 : UInt8) &&& (v ^^^ f))) = f
    rw [u8_255_and, ← UInt8.xor_assoc, UInt8.xor_self, UInt8.zero_xor]

private theorem cm_ofNat_toNat (c : Nat) (hc : c < 256) : (UInt8.ofNat c).toNat = c := by
  rw [UInt8.toNat_ofNat']; exact Nat.mod_eq_of_lt hc

-- `cmOrSel` ------------------------------------------------------------------------
private theorem cmOrSel_none (a : Array UInt8) (base mp : Nat) (msk : Nat → UInt8) (i0 : Nat)
    (acc : UInt8) (h : ∀ i, i0 ≤ i → i < mp → msk i = 0) : cmOrSel a base mp msk i0 acc = acc := by
  unfold cmOrSel
  split
  · rename_i hi
    rw [h i0 (Nat.le_refl _) hi, u8_and_0, u8_or_0]
    exact cmOrSel_none a base mp msk (i0 + 1) acc (fun i h1 h2 => h i (by omega) h2)
  · rfl
termination_by mp - i0

private theorem cmOrSel_some (a : Array UInt8) (base mp : Nat) (msk : Nat → UInt8) (i0 r : Nat)
    (acc : UInt8) (hr0 : i0 ≤ r) (hr : r < mp) (hmr : msk r = 255)
    (h : ∀ i, i0 ≤ i → i < mp → i ≠ r → msk i = 0) :
    cmOrSel a base mp msk i0 acc = acc ||| a.getD (base + r) 0 := by
  unfold cmOrSel
  rw [dite_eq_left (by omega)]
  by_cases hir : i0 = r
  · subst hir
    rw [hmr, u8_and_255]
    exact cmOrSel_none a base mp msk (i0 + 1) _ (fun i h1 h2 => h i (by omega) h2 (by omega))
  · rw [h i0 (Nat.le_refl _) (by omega) hir, u8_and_0, u8_or_0]
    exact cmOrSel_some a base mp msk (i0 + 1) r acc (by omega) hr hmr
      (fun i h1 h2 h3 => h i (by omega) h2 h3)
termination_by mp - i0

private theorem cmOrSel_congr (a a' : Array UInt8) (base mp : Nat) (msk : Nat → UInt8) (i0 : Nat)
    (acc : UInt8) (h : ∀ i, i < mp → a.getD (base + i) 0 = a'.getD (base + i) 0) :
    cmOrSel a base mp msk i0 acc = cmOrSel a' base mp msk i0 acc := by
  unfold cmOrSel
  split
  · rename_i hi
    rw [h i0 hi]
    exact cmOrSel_congr a a' base mp msk (i0 + 1) _ h
  · rfl
termination_by mp - i0

-- `cmPick` -------------------------------------------------------------------------
private theorem cmPick_spec (A : Array UInt8) (mp c i0 : Nat) (f0 : Bool) (L pick : Array UInt8)
    (hL : L.size = mp) (hpk : pick.size = mp) :
    let P : Nat → Bool := fun i => (A.getD (c * mp + i) 0 != 0) && (L.getD i 0 == 255)
    let r := cmPick A mp c i0 (gjM f0) L pick
    r.1 = gjM (f0 || (firstIdx P i0 mp).isSome) ∧
    r.2.1.size = mp ∧ r.2.2.size = mp ∧
    (∀ i, r.2.1.getD i 0 =
      if i0 ≤ i ∧ (!f0 && decide (firstIdx P i0 mp = some i)) = true then UInt8.ofNat c
      else L.getD i 0) ∧
    (∀ i, i0 ≤ i → i < mp → r.2.2.getD i 0 = gjM (!f0 && decide (firstIdx P i0 mp = some i))) ∧
    (∀ i, i < i0 → r.2.2.getD i 0 = pick.getD i 0) := by
  intro P
  unfold cmPick
  split
  · rename_i hi
    dsimp only
    have hlt : i0 < L.size := by omega
    have hlt2 : i0 < pick.size := by omega
    have hcand : (gjNonzeroMask (A.getD (c * mp + i0) 0) &&& gjZeroMask (L.getD i0 0 ^^^ 255)) =
        gjM (P i0) := by
      rw [gjNonzeroMask_eq, cm_zm_xor, gjM_and]
    rw [hcand, gjM_not, gjM_and, gjM_or, cm_blend]
    generalize hp : P i0 = pb
    have ih := cmPick_spec A mp c (i0 + 1) (f0 || pb)
      (L.setIfInBounds i0 (if (pb && !f0) = true then UInt8.ofNat c else L.getD i0 0))
      (pick.setIfInBounds i0 (gjM (pb && !f0))) (by simp [hL]) (by simp [hpk])
    dsimp only at ih
    have hcongr : firstIdx (fun i => (A.getD (c * mp + i) 0 != 0) &&
        ((L.setIfInBounds i0 (if (pb && !f0) = true then UInt8.ofNat c else L.getD i0 0)).getD i 0
          == 255)) (i0 + 1) mp = firstIdx P (i0 + 1) mp := by
      apply firstIdx_congr
      intro q h1 h2
      simp only [P]
      rw [getD_set _ _ _ _ _ hlt, ite_eq_right (by omega)]
    rw [hcongr] at ih
    have hfi : firstIdx P i0 mp = if pb then some i0 else firstIdx P (i0 + 1) mp := by
      rw [firstIdx_step P i0 mp hi, hp]
    have hfge : firstIdx P (i0 + 1) mp ≠ some i0 := by
      intro h; have := firstIdx_ge P _ _ _ h; omega
    obtain ⟨ih1, ih2, ih3, ih4, ih5, ih6⟩ := ih
    refine ⟨?_, ih2, ih3, ?_, ?_, ?_⟩
    · rw [ih1, hfi]; cases pb <;> cases f0 <;> simp_all
    · intro i
      rw [ih4]
      by_cases hii : i = i0
      · subst hii
        rw [getD_set _ _ _ _ _ hlt, ite_eq_left rfl, hfi]
        cases pb <;> cases f0 <;> simp_all
      · rw [getD_set _ _ _ _ _ hlt, ite_eq_right hii, hfi]
        have e : (i0 + 1 ≤ i) ↔ (i0 ≤ i) := by omega
        have hii' : ¬ i0 = i := fun h => hii h.symm
        cases pb <;> cases f0 <;> simp_all
    · intro i h1 h2
      by_cases hii : i = i0
      · subst hii
        rw [ih6 i (by omega), getD_set _ _ _ _ _ hlt2, ite_eq_left rfl, hfi]
        cases pb <;> cases f0 <;> simp_all
      · rw [ih5 i (by omega) h2, hfi]
        have hii' : ¬ i0 = i := fun h => hii h.symm
        cases pb <;> cases f0 <;> simp_all
    · intro i h1
      rw [ih6 i (by omega), getD_set _ _ _ _ _ hlt2, ite_eq_right (by omega)]
  · rename_i hi
    have hnone : firstIdx P i0 mp = none := by rw [firstIdx]; simp [hi]
    refine ⟨by simp [hnone], hL, hpk, ?_, ?_, fun _ _ => rfl⟩
    · intro i; simp [hnone]
    · intro i h1 h2; omega
termination_by mp - i0

-- column updates --------------------------------------------------------------------
private theorem cmUpdCols_spec (pick fcol : Array UInt8) (mp k : Nat) (inv : UInt8) (j0 : Nat)
    (A : Array UInt8) (hsz : (k + 1) * mp ≤ A.size) :
    (cmUpdCols pick fcol mp k inv j0 A).size = A.size ∧
    ∀ i j, i < mp → j < k + 1 →
      (cmUpdCols pick fcol mp k inv j0 A).getD (j * mp + i) 0 =
        if j0 ≤ j then A.getD (j * mp + i) 0 ^^^
          gjMul (gjMul (cmOrSel A (j * mp) mp (fun i => pick.getD i 0) 0 0) inv) (fcol.getD i 0)
        else A.getD (j * mp + i) 0 := by
  unfold cmUpdCols
  split
  · rename_i hj
    dsimp only
    have hhi : j0 * mp + mp ≤ A.size := by
      have := row_end_le j0 (k + 1) mp hj; omega
    generalize hcoef : gjMul (cmOrSel A (j0 * mp) mp (fun i => pick.getD i 0) 0 0) inv = coef
    have hA'sz := gjMapRange_size (fun idx x => x ^^^ gjMul coef (fcol.getD (idx - j0 * mp) 0)) A
      (j0 * mp) (j0 * mp + mp)
    have hA' := gjMapRange_getD (fun idx x => x ^^^ gjMul coef (fcol.getD (idx - j0 * mp) 0)) A
      (j0 * mp) (j0 * mp + mp)
    obtain ⟨ih1, ih2⟩ := cmUpdCols_spec pick fcol mp k inv (j0 + 1) _ (by rw [hA'sz]; exact hsz)
    refine ⟨by rw [ih1, hA'sz], fun i j hi hjk => ?_⟩
    rw [ih2 i j hi hjk]
    by_cases hjj : j = j0
    · subst hjj
      rw [ite_eq_right (by omega), hA' _ hhi, ite_eq_left ((row_range j j i mp hi).mpr rfl),
        ite_eq_left (Nat.le_refl _), ← hcoef, Nat.add_sub_cancel_left]
    · have hcol : ∀ i', i' < mp →
          (gjMapRange (fun idx x => x ^^^ gjMul coef (fcol.getD (idx - j0 * mp) 0)) A (j0 * mp)
            (j0 * mp + mp)).getD (j * mp + i') 0 = A.getD (j * mp + i') 0 := by
        intro i' hi'
        rw [hA' _ hhi, ite_eq_right (fun h => hjj ((row_range j j0 i' mp hi').mp h))]
      rw [hcol i hi, cmOrSel_congr _ A _ _ _ _ _ hcol]
      by_cases hle : j0 + 1 ≤ j
      · rw [ite_eq_left hle, ite_eq_left (by omega)]
      · rw [ite_eq_right hle, ite_eq_right (by omega)]
  · rename_i hj
    refine ⟨rfl, fun i j hi hjk => ?_⟩
    rw [ite_eq_right (by omega)]
termination_by k + 1 - j0

-- consistency check and read-out ----------------------------------------------------
private theorem cmFreeZero_spec (A L : Array UInt8) (mp k i0 : Nat) (b : Bool) :
    ∃ b', cmFreeZero A L mp k i0 (gjM b) = gjM b' ∧
      (b' = true ↔ b = true ∧
        ∀ i, i0 ≤ i → i < mp → L.getD i 0 = 255 → A.getD (k * mp + i) 0 = 0) := by
  unfold cmFreeZero
  split
  · rename_i hi
    rw [cm_zm_xor, gjNonzeroMask_eq, gjM_and, gjM_not, gjM_and]
    obtain ⟨b', h1, h2⟩ := cmFreeZero_spec A L mp k (i0 + 1)
      (b && !((L.getD i0 0 == 255) && (A.getD (k * mp + i0) 0 != 0)))
    refine ⟨b', h1, ?_⟩
    rw [h2]
    constructor
    · rintro ⟨hb, hrest⟩
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at hb
      refine ⟨hb.1, fun i h1 h2 h3 => ?_⟩
      by_cases hii : i = i0
      · subst hii
        have := hb.2
        simp only [Bool.and_eq_false_iff, beq_eq_false_iff_ne, bne_eq_false_iff_eq] at this
        rcases this with h | h
        · exact absurd h3 h
        · exact h
      · exact hrest i (by omega) h2 h3
    · rintro ⟨hb, hrest⟩
      refine ⟨?_, fun i h1 h2 h3 => hrest i (by omega) h2 h3⟩
      simp only [Bool.and_eq_true, Bool.not_eq_true', hb, true_and]
      simp only [Bool.and_eq_false_iff, beq_eq_false_iff_ne, bne_eq_false_iff_eq]
      by_cases hl : L.getD i0 0 = 255
      · exact Or.inr (hrest i0 (Nat.le_refl _) hi hl)
      · exact Or.inl hl
  · rename_i hi
    refine ⟨b, rfl, ?_⟩
    constructor
    · intro h; exact ⟨h, fun i h1 h2 _ => absurd h2 (by omega)⟩
    · intro h; exact h.1

private theorem cm_getD_push (x : Array UInt8) (v : UInt8) (j : Nat) :
    (x.push v).getD j 0 = if j < x.size then x.getD j 0 else if j = x.size then v else 0 := by
  unfold Array.getD
  simp only [Array.size_push]
  by_cases h1 : j < x.size
  · simp [h1, Array.getElem_push, Nat.lt_succ_of_lt h1]
  · by_cases h2 : j = x.size
    · subst h2; simp
    · have : ¬ j < x.size + 1 := by omega
      simp [h1, h2, this]

private theorem cmReadX_spec (A L : Array UInt8) (mp k c0 : Nat) (x : Array UInt8)
    (hx : x.size = c0) (hc0 : c0 ≤ k) :
    (cmReadX A L mp k c0 x).size = k ∧
    ∀ c, c < k → (cmReadX A L mp k c0 x).getD c 0 =
      if c < c0 then x.getD c 0
      else cmOrSel A (k * mp) mp (fun i => gjZeroMask (L.getD i 0 ^^^ UInt8.ofNat c)) 0 0 := by
  unfold cmReadX
  split
  · rename_i hc
    obtain ⟨ih1, ih2⟩ := cmReadX_spec A L mp k (c0 + 1)
      (x.push (cmOrSel A (k * mp) mp (fun i => gjZeroMask (L.getD i 0 ^^^ UInt8.ofNat c0)) 0 0))
      (by rw [Array.size_push, hx]) (by omega)
    refine ⟨ih1, fun c hck => ?_⟩
    rw [ih2 c hck, cm_getD_push, hx]
    by_cases h1 : c < c0
    · rw [ite_eq_left (by omega), ite_eq_left h1, ite_eq_left h1]
    · by_cases h2 : c = c0
      · subst h2
        rw [ite_eq_left (by omega), ite_eq_right h1, ite_eq_left rfl, ite_eq_right h1]
      · rw [ite_eq_right (by omega), ite_eq_right h1]
  · rename_i hc
    refine ⟨by omega, fun c hck => ?_⟩
    rw [ite_eq_left (by omega)]
termination_by k - c0

-- ============================================================================
-- Proof layer 8: `ct_solve_colmajor` -- the column invariant
-- ============================================================================
/-- Entry `(i, j)` of a column-major array with column stride `mp`. -/
private def cmE (A : Array UInt8) (mp i j : Nat) : GF := toF (A.getD (j * mp + i) 0)

/-- Row `i` of the system reduced over the first `c` columns, applied to `y` (`y k` multiplies the
    right-hand side column): a row labelled `j < c` contributes `y j`, columns `c ..= k` their
    entries. -/
private def cmRes (A L : Array UInt8) (mp k c : Nat) (y : Nat → GF) (i : Nat) : GF :=
  fsum c (fun j => if (L.getD i 0).toNat = j then y j else 0) +
  fsum (k + 1) (fun j => if c ≤ j then cmE A mp i j * y j else 0)

private def cmZ (A L : Array UInt8) (mp k c : Nat) (y : Nat → GF) : Prop :=
  ∀ i, i < mp → cmRes A L mp k c y i = 0

/-- `y` is in the right kernel of the `mp × (k + 1)` matrix `[A | b]`. -/
private def cmZ0 (A : Array UInt8) (mp k : Nat) (y : Nat → GF) : Prop :=
  ∀ i, i < mp → fsum (k + 1) (fun j => cmE A mp i j * y j) = 0

/-- Full column rank of the `mp × k` coefficient matrix. -/
private def GFull (A0 : Array UInt8) (mp k : Nat) : Prop :=
  ∀ y : Nat → GF, (∀ i, i < mp → fsum k (fun j => cmE A0 mp i j * y j) = 0) → ∀ j, j < k → y j = 0

/-- `A x = b` (`b` = column `k`) has a solution. -/
private def GCons (A0 : Array UInt8) (mp k : Nat) : Prop :=
  ∃ x : Nat → GF, ∀ i, i < mp → fsum k (fun j => cmE A0 mp i j * x j) = cmE A0 mp i k

private structure CmInv (A0 : Array UInt8) (mp k c : Nat) (full : UInt8) (A L : Array UInt8) :
    Prop where
  size : A.size = A0.size
  lsize : L.size = mp
  lab : ∀ i, i < mp → (L.getD i 0).toNat = 255 ∨ (L.getD i 0).toNat < c
  inj : ∀ i i', i < mp → i' < mp → L.getD i 0 = L.getD i' 0 → (L.getD i 0).toNat ≠ 255 → i = i'
  mfull : IsM full
  good : full = 255 → (∀ j, j < c → ∃ i, i < mp ∧ (L.getD i 0).toNat = j) ∧
    ∀ y, cmZ A L mp k c y ↔ cmZ0 A0 mp k y
  bad : full = 0 → ¬ GFull A0 mp k

private theorem cm_toF_xor (x y : UInt8) : toF (x ^^^ y) = toF x + toF y := rfl

private theorem cm_u8_of_toNat {x y : UInt8} (h : x.toNat = y.toNat) : x = y := UInt8.toNat_inj.mp h

private theorem cm_one_ne_zero : (1 : GF) ≠ 0 := fun h => absurd (congrArg GF.v h) (by decide)

private theorem cm_split_ge (k c : Nat) (f : Nat → GF) (hc : c < k + 1) :
    fsum (k + 1) (fun j => if c ≤ j then f j else 0) =
      f c + fsum (k + 1) (fun j => if c + 1 ≤ j then f j else 0) := by
  rw [fsum_congr (k + 1) _ (fun j => (if j = c then f j else 0) + (if c + 1 ≤ j then f j else 0))
    (fun j _ => by
      by_cases h1 : j = c
      · subst h1
        rw [ite_eq_left (Nat.le_refl _), ite_eq_left rfl, ite_eq_right (show ¬ (j + 1 ≤ j) by omega)]
        grind
      · by_cases h2 : c + 1 ≤ j
        · rw [ite_eq_left (by omega), ite_eq_right h1, ite_eq_left h2]; grind
        · rw [ite_eq_right (by omega), ite_eq_right h1, ite_eq_right h2]; grind),
    fsum_add, fsum_single (k + 1) c _ hc (fun j _ hj => by rw [ite_eq_right hj]), ite_eq_left rfl]

private theorem cm_lab_sum (c lv : Nat) (y : Nat → GF) :
    fsum c (fun j => if lv = j then y j else 0) = if lv < c then y lv else 0 := by
  by_cases h : lv < c
  · rw [ite_eq_left h, fsum_single c lv _ h (fun j _ hj => by rw [ite_eq_right (Ne.symm hj)]),
      ite_eq_left rfl]
  · rw [ite_eq_right h]
    exact fsum_zero c _ (fun j hj => by rw [ite_eq_right (by omega)])

private theorem cmRes_zero (A L : Array UInt8) (mp k : Nat) (y : Nat → GF) (i : Nat) :
    cmRes A L mp k 0 y i = fsum (k + 1) (fun j => cmE A mp i j * y j) := by
  unfold cmRes
  rw [fsum_congr (k + 1) _ (fun j => cmE A mp i j * y j) (fun j _ => by rw [ite_eq_left (Nat.zero_le _)])]
  show (0 : GF) + _ = _
  grind

/-- No pivot in column `c` (every free row is zero there) while all earlier columns had one:
    the coefficient matrix is rank deficient (witness: `y_c = 1`, `y_j` = the entry of the row
    labelled `j` in column `c`, `y_j = 0` after `c`). -/
private theorem cm_nopivot (A0 A L : Array UInt8) (mp k c : Nat) (hck : c < k) (hk : k ≤ 254)
    (hI : CmInv A0 mp k c 255 A L)
    (hfree : ∀ i, i < mp → L.getD i 0 = 255 → A.getD (c * mp + i) 0 = 0) : ¬ GFull A0 mp k := by
  obtain ⟨_, heqv⟩ := hI.good rfl
  let y : Nat → GF := fun j =>
    if j < c then fsum mp (fun i => if (L.getD i 0).toNat = j then cmE A mp i c else 0)
    else if j = c then 1 else 0
  have hz : cmZ A L mp k c y := by
    intro i hi
    unfold cmRes
    have h2 : fsum (k + 1) (fun j => if c ≤ j then cmE A mp i j * y j else 0) = cmE A mp i c := by
      rw [fsum_single (k + 1) c _ (by omega) (fun j _ hjc => by
        by_cases h : c ≤ j
        · rw [ite_eq_left h]
          have hy : y j = 0 := by simp only [y]; rw [ite_eq_right (by omega), ite_eq_right hjc]
          rw [hy]; grind
        · rw [ite_eq_right h])]
      rw [ite_eq_left (Nat.le_refl _)]
      have hy : y c = 1 := by simp only [y]; rw [ite_eq_right (Nat.lt_irrefl _)]; rfl
      rw [hy]; grind
    rw [h2, cm_lab_sum]
    rcases hI.lab i hi with hl | hl
    · rw [ite_eq_right (by omega)]
      have : cmE A mp i c = 0 := by
        unfold cmE; rw [hfree i hi (cm_u8_of_toNat (by rw [hl]; rfl))]; rfl
      rw [this]; grind
    · rw [ite_eq_left hl]
      have hy : y (L.getD i 0).toNat = cmE A mp i c := by
        simp only [y]
        rw [ite_eq_left hl]
        rw [fsum_single mp i _ hi (fun i' hi' hne => by
          rw [ite_eq_right]
          intro heq
          exact hne (hI.inj i' i hi' hi (cm_u8_of_toNat heq) (by rw [heq]; omega))),
          ite_eq_left rfl]
      rw [hy]; grind
  have h0 := (heqv y).mp hz
  intro hF
  have hyc := hF y (fun i hi => by
    have := h0 i hi
    simp only [fsum] at this
    have hyk : y k = 0 := by simp only [y]; rw [ite_eq_right (by omega), ite_eq_right (by omega)]
    rw [hyk] at this
    grind) c hck
  have hy1 : y c = 1 := by simp only [y]; rw [ite_eq_right (Nat.lt_irrefl _)]; rfl
  exact cm_one_ne_zero (hy1.symm.trans hyc)

private theorem fsum_succ (n : Nat) (f : Nat → GF) : fsum (n + 1) f = fsum n f + f n := rfl

/-- One pivot step on the reduced rows: with pivot row `r` (free label, `E(r, c) * inv = 1`) and
    the updated columns `c+1 ..= k`, row `r` is scaled by `inv` and every other row `i` gets
    `E(i, c) * inv` times row `r` added (invertible row operations). -/
private theorem cm_res_step (A A' L L' : Array UInt8) (mp k c r : Nat) (inv : GF) (y : Nat → GF)
    (hck : c < k) (hk : k ≤ 254) (hr : r < mp)
    (hinv : cmE A mp r c * inv = 1)
    (hLr : (L.getD r 0).toNat = 255)
    (hL'r : (L'.getD r 0).toNat = c)
    (hL' : ∀ i, i ≠ r → L'.getD i 0 = L.getD i 0)
    (hlab : ∀ i, i < mp → (L.getD i 0).toNat = 255 ∨ (L.getD i 0).toNat < c)
    (hA' : ∀ i j, i < mp → j < k + 1 → cmE A' mp i j =
      if c + 1 ≤ j then cmE A mp i j + (cmE A mp r j * inv) *
        (if i = r then cmE A mp r c + 1 else cmE A mp i c)
      else cmE A mp i j) :
    ∀ i, i < mp → cmRes A' L' mp k (c + 1) y i =
      if i = r then inv * cmRes A L mp k c y r
      else cmRes A L mp k c y i + cmE A mp i c * inv * cmRes A L mp k c y r := by
  have htail : ∀ i, i < mp →
      fsum (k + 1) (fun j => if c + 1 ≤ j then cmE A' mp i j * y j else 0) =
        fsum (k + 1) (fun j => if c + 1 ≤ j then cmE A mp i j * y j else 0) +
        ((if i = r then cmE A mp r c + 1 else cmE A mp i c) * inv) *
          fsum (k + 1) (fun j => if c + 1 ≤ j then cmE A mp r j * y j else 0) := by
    intro i hi
    rw [fsum_congr (k + 1) _ (fun j => (if c + 1 ≤ j then cmE A mp i j * y j else 0) +
        ((if i = r then cmE A mp r c + 1 else cmE A mp i c) * inv) *
          (if c + 1 ≤ j then cmE A mp r j * y j else 0))
      (fun j hj => by
        rw [hA' i j hi hj]
        by_cases h : c + 1 ≤ j
        · simp only [h, ↓reduceIte]; grind
        · simp only [h, ↓reduceIte]; grind),
      fsum_add, fsum_mul_left]
  intro i hi
  unfold cmRes
  rw [htail i hi, cm_split_ge k c _ (by omega), cm_split_ge k c _ (by omega), fsum_succ,
    cm_lab_sum, cm_lab_sum, cm_lab_sum]
  by_cases hir : i = r
  · subst hir
    rw [hL'r, hLr, ite_eq_right (Nat.lt_irrefl _), ite_eq_left rfl, ite_eq_left rfl,
      ite_eq_right (show ¬ (255 < c) by omega), ite_eq_left rfl]
    generalize fsum (k + 1) (fun j => if c + 1 ≤ j then cmE A mp i j * y j else 0) = Sr
    generalize cmE A mp i c = p at hinv ⊢
    grind
  · generalize fsum (k + 1) (fun j => if c + 1 ≤ j then cmE A mp r j * y j else 0) = Sr
    generalize fsum (k + 1) (fun j => if c + 1 ≤ j then cmE A mp i j * y j else 0) = Si
    rw [hL' i hir, ite_eq_right hir, ite_eq_right hir,
      ite_eq_right (show ¬ ((L.getD r 0).toNat < c) by omega)]
    have hnc : (L.getD i 0).toNat ≠ c := by rcases hlab i hi with h | h <;> omega
    rw [ite_eq_right hnc]
    generalize (if (L.getD i 0).toNat < c then y (L.getD i 0).toNat else 0) = Λ
    generalize cmE A mp r c = p at hinv ⊢
    grind

private theorem cmstep (A0 A L pick fcol : Array UInt8) (mp k c : Nat) (full : UInt8)
    (s : UInt8 × Array UInt8 × Array UInt8) (p : UInt8) (fcol' : Array UInt8)
    (hck : c < k) (hk : k ≤ 254) (hsz : (k + 1) * mp ≤ A0.size)
    (hpk : pick.size = mp) (hfc : fcol.size = mp) (hI : CmInv A0 mp k c full A L)
    (hs : s = cmPick A mp c 0 0 L pick)
    (hp : p = cmOrSel A (c * mp) mp (fun i => s.2.2.getD i 0) 0 0)
    (hf : fcol' = gjMapRange (fun i _ =>
      A.getD (c * mp + i) 0 ^^^ (s.2.2.getD i 0 &&& (A.getD (c * mp + i) 0 ^^^ (p ^^^ 1))))
      fcol 0 mp) :
    CmInv A0 mp k (c + 1) (full &&& s.1) (cmUpdCols s.2.2 fcol' mp k (gjInv p) (c + 1) A) s.2.1 ∧
      s.2.2.size = mp ∧ fcol'.size = mp := by
  have hP := cmPick_spec A mp c 0 false L pick hI.lsize hpk
  dsimp only at hP
  rw [show (gjM false) = 0 from rfl, ← hs] at hP
  obtain ⟨hs1, hs2, hs3, hs4, hs5, -⟩ := hP
  generalize hfi : firstIdx (fun i => (A.getD (c * mp + i) 0 != 0) && (L.getD i 0 == 255)) 0 mp = fi
    at hs1 hs4 hs5
  have hAsz : (k + 1) * mp ≤ A.size := by rw [hI.size]; exact hsz
  obtain ⟨hU1, hU2⟩ := cmUpdCols_spec s.2.2 fcol' mp k (gjInv p) (c + 1) A hAsz
  have hfc'sz : fcol'.size = mp := by rw [hf, gjMapRange_size, hfc]
  have hfc' : ∀ i, i < mp → fcol'.getD i 0 =
      A.getD (c * mp + i) 0 ^^^ (s.2.2.getD i 0 &&& (A.getD (c * mp + i) 0 ^^^ (p ^^^ 1))) := by
    intro i hi
    rw [hf, gjMapRange_getD _ _ _ _ _ (by rw [hfc]; exact Nat.le_refl _), ite_eq_left ⟨Nat.zero_le _, hi⟩]
  refine ⟨?_, hs3, hfc'sz⟩
  cases fi with
  | none =>
    have hs1' : s.1 = 0 := by rw [hs1]; rfl
    have hpick0 : ∀ i, i < mp → s.2.2.getD i 0 = 0 := by
      intro i hi; rw [hs5 i (Nat.zero_le _) hi]; simp; rfl
    have hL' : ∀ i, s.2.1.getD i 0 = L.getD i 0 := by intro i; rw [hs4 i]; simp
    have hp0 : p = 0 := by rw [hp, cmOrSel_none _ _ _ _ _ _ (fun i _ hi => hpick0 i hi)]
    have hfree : ∀ i, i < mp → L.getD i 0 = 255 → A.getD (c * mp + i) 0 = 0 := by
      intro i hi hl
      have h := firstIdx_none _ 0 mp hfi i (Nat.zero_le _) hi
      simp only [hl, beq_self_eq_true, Bool.and_true, bne_eq_false_iff_eq] at h
      exact h
    refine ⟨by rw [hU1, hI.size], hs2, fun i hi => ?_, fun i i' hi hi' he hne => ?_, ?_, ?_, ?_⟩
    · rw [hL']; rcases hI.lab i hi with h | h
      · exact Or.inl h
      · exact Or.inr (by omega)
    · rw [hL', hL'] at he; rw [hL'] at hne; exact hI.inj i i' hi hi' he hne
    · rw [hs1', u8_and_0]; exact Or.inl rfl
    · intro h; rw [hs1', u8_and_0] at h; exact absurd h (by decide)
    · intro _
      rcases hI.mfull with hf0 | hf255
      · exact hI.bad hf0
      · rw [hf255] at hI; exact cm_nopivot A0 A L mp k c hck hk hI hfree
  | some r =>
    obtain ⟨-, hr, hPr, -⟩ := firstIdx_some _ 0 mp r hfi
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at hPr
    obtain ⟨hAr, hLr⟩ := hPr
    have hs1' : s.1 = 255 := by rw [hs1]; rfl
    have hpick : ∀ i, i < mp → s.2.2.getD i 0 = gjM (decide (r = i)) := by
      intro i hi; rw [hs5 i (Nat.zero_le _) hi]; simp
    have hL'eq : ∀ i, s.2.1.getD i 0 = if i = r then UInt8.ofNat c else L.getD i 0 := by
      intro i; rw [hs4 i]
      by_cases h : i = r
      · subst h; simp
      · have h' : ¬ r = i := fun e => h e.symm
        simp [h, h']
    have hsel : ∀ j, cmOrSel A (j * mp) mp (fun i => s.2.2.getD i 0) 0 0 = A.getD (j * mp + r) 0 := by
      intro j
      rw [cmOrSel_some _ _ _ _ 0 r _ (Nat.zero_le _) hr (by rw [hpick r hr, decide_eq_true rfl]; rfl)
        (fun i _ hi hne => by rw [hpick i hi, decide_eq_false (fun e => hne e.symm)]; rfl), u8_0_or]
    have hpv : p = A.getD (c * mp + r) 0 := by rw [hp, hsel]
    have hinvF : cmE A mp r c * toF (gjInv p) = 1 := by
      unfold cmE; rw [← hpv]; exact gjInv_toF p p.toNat_lt (by rw [hpv]; exact hAr)
    have hfcolv : ∀ i, i < mp →
        toF (fcol'.getD i 0) = if i = r then cmE A mp r c + 1 else cmE A mp i c := by
      intro i hi
      rw [hfc' i hi, hpick i hi, cm_fsel]
      by_cases h : i = r
      · subst h; rw [decide_eq_true rfl, ite_eq_left rfl, ite_eq_left rfl, hpv]; rfl
      · rw [decide_eq_false (fun e => h e.symm), ite_eq_right (by simp), ite_eq_right h]; rfl
    have hA'F : ∀ i j, i < mp → j < k + 1 →
        cmE (cmUpdCols s.2.2 fcol' mp k (gjInv p) (c + 1) A) mp i j =
          if c + 1 ≤ j then cmE A mp i j + (cmE A mp r j * toF (gjInv p)) *
            (if i = r then cmE A mp r c + 1 else cmE A mp i c)
          else cmE A mp i j := by
      intro i j hi hj
      show toF ((cmUpdCols s.2.2 fcol' mp k (gjInv p) (c + 1) A).getD (j * mp + i) 0) = _
      rw [hU2 i j hi hj]
      split
      · rw [cm_toF_xor, gjMul_toF, gjMul_toF, hsel j, hfcolv i hi]; rfl
      · rfl
    have hLrN : (L.getD r 0).toNat = 255 := by rw [hLr]; rfl
    have hcN : (UInt8.ofNat c).toNat = c := cm_ofNat_toNat c (by omega)
    have hL'r : (s.2.1.getD r 0).toNat = c := by rw [hL'eq r, ite_eq_left rfl, hcN]
    have hL'ne : ∀ i, i ≠ r → s.2.1.getD i 0 = L.getD i 0 := by
      intro i h; rw [hL'eq i, ite_eq_right h]
    refine ⟨by rw [hU1, hI.size], hs2, fun i hi => ?_, fun i i' hi hi' he hne => ?_, ?_, ?_, ?_⟩
    · by_cases h : i = r
      · subst h; rw [hL'r]; exact Or.inr (by omega)
      · rw [hL'ne i h]; rcases hI.lab i hi with h' | h'
        · exact Or.inl h'
        · exact Or.inr (by omega)
    · by_cases h1 : i = r <;> by_cases h2 : i' = r
      · rw [h1, h2]
      · exfalso
        subst h1
        rw [hL'ne i' h2] at he
        have := congrArg UInt8.toNat he
        rw [hL'r] at this
        rcases hI.lab i' hi' with h | h <;> omega
      · exfalso
        subst h2
        rw [hL'ne i h1] at he
        have := congrArg UInt8.toNat he
        rw [hL'r] at this
        rcases hI.lab i hi with h | h <;> omega
      · rw [hL'ne i h1, hL'ne i' h2] at he
        rw [hL'ne i h1] at hne
        exact hI.inj i i' hi hi' he hne
    · rw [hs1', u8_and_255]; exact hI.mfull
    · intro h
      rw [hs1', u8_and_255] at h
      obtain ⟨hlabs, heqv⟩ := hI.good h
      refine ⟨fun j hj => ?_, fun y => ?_⟩
      · by_cases hjc : j = c
        · exact ⟨r, hr, by rw [hL'r, hjc]⟩
        · obtain ⟨i, hi, hLi⟩ := hlabs j (by omega)
          have hir : i ≠ r := by intro e; subst e; rw [hLrN] at hLi; omega
          exact ⟨i, hi, by rw [hL'ne i hir, hLi]⟩
      · rw [← heqv y]
        have hstep := cm_res_step A (cmUpdCols s.2.2 fcol' mp k (gjInv p) (c + 1) A) L s.2.1 mp k c r
          (toF (gjInv p)) y hck hk hr hinvF hLrN hL'r hL'ne hI.lab hA'F
        constructor
        · intro hz i hi
          have hr0 : cmRes A L mp k c y r = 0 := by
            have h0 := hz r hr
            rw [hstep r hr, ite_eq_left rfl] at h0
            calc cmRes A L mp k c y r
                = (cmE A mp r c * toF (gjInv p)) * cmRes A L mp k c y r := by rw [hinvF]; grind
              _ = cmE A mp r c * (toF (gjInv p) * cmRes A L mp k c y r) := by grind
              _ = 0 := by rw [h0]; grind
          by_cases hir : i = r
          · subst hir; exact hr0
          · have h0 := hz i hi
            rw [hstep i hi, ite_eq_right hir, hr0] at h0
            grind
        · intro hz i hi
          rw [hstep i hi]
          split
          · rw [hz r hr]; grind
          · rw [hz i hi, hz r hr]; grind
    · intro h; rw [hs1', u8_and_255] at h; exact hI.bad h

private theorem cmCols_inv (A0 : Array UInt8) (mp k : Nat) (hk : k ≤ 254)
    (hsz : (k + 1) * mp ≤ A0.size) (c : Nat) (full : UInt8) (A L pick fcol : Array UInt8)
    (hc : c ≤ k) (hpk : pick.size = mp) (hfc : fcol.size = mp) (hI : CmInv A0 mp k c full A L) :
    CmInv A0 mp k k (cmCols mp k c full A L pick fcol).1 (cmCols mp k c full A L pick fcol).2.1
      (cmCols mp k c full A L pick fcol).2.2 := by
  unfold cmCols
  split
  · rename_i hck
    dsimp only
    obtain ⟨hI', hpk', hfc'⟩ := cmstep A0 A L pick fcol mp k c full _ _ _ hck hk hsz hpk hfc hI
      rfl rfl rfl
    exact cmCols_inv A0 mp k hk hsz (c + 1) _ _ _ _ _ (by omega) hpk' hfc' hI'
  · rename_i hck
    have : c = k := by omega
    subst this
    exact hI
termination_by k - c

private theorem cm_init (A0 : Array UInt8) (mp k : Nat) :
    CmInv A0 mp k 0 255 A0 (Array.replicate mp 255) := by
  refine ⟨rfl, by simp, fun i hi => Or.inl ?_, fun i i' hi _ _ hne => ?_, Or.inr rfl,
    fun _ => ⟨fun j hj => absurd hj (by omega), fun y => ?_⟩, fun h => absurd h (by decide)⟩
  · rw [getD_replicate, ite_eq_left hi]; rfl
  · rw [getD_replicate, ite_eq_left hi] at hne; exact absurd rfl hne
  · exact ⟨fun h i hi => by rw [← cmRes_zero A0 (Array.replicate mp 255)]; exact h i hi,
      fun h i hi => by rw [cmRes_zero]; exact h i hi⟩

private theorem cm_sum_top (k : Nat) (f : Nat → GF) :
    fsum (k + 1) (fun j => if k ≤ j then f j else 0) = f k := by
  rw [fsum_single (k + 1) k _ (by omega) (fun j hj hne => by rw [ite_eq_right (by omega)]),
    ite_eq_left (Nat.le_refl _)]

private theorem cm_flag (full : UInt8) (b : Bool) (hf : IsM full) :
    IsM (full &&& gjM b) ∧ ((full &&& gjM b) = 255 ↔ full = 255 ∧ b = true) := by
  unfold IsM
  rcases hf with rfl | rfl <;> cases b <;> decide

/-- **Main theorem of `ct_solve_colmajor`, field form.** For `k ≤ 254` and an array holding the
    `k + 1` columns: `x` has `k` entries, the flag is a mask, flag `0xFF` implies `A x = b` on all
    `mp` rows, and flag `0xFF` holds exactly when `A` has full column rank and `A x = b` is
    solvable. -/
private theorem cmSolve_main (A0 : Array UInt8) (mp k : Nat) (hk : k ≤ 254)
    (hsz : (k + 1) * mp ≤ A0.size) :
    (cmSolve A0 mp k).1.size = k ∧ IsM (cmSolve A0 mp k).2 ∧
    ((cmSolve A0 mp k).2 = 255 → ∀ i, i < mp →
      fsum k (fun j => cmE A0 mp i j * toF ((cmSolve A0 mp k).1.getD j 0)) = cmE A0 mp i k) ∧
    ((cmSolve A0 mp k).2 = 255 ↔ GFull A0 mp k ∧ GCons A0 mp k) := by
  unfold cmSolve
  dsimp only
  have hI := cmCols_inv A0 mp k hk hsz 0 255 A0 (Array.replicate mp 255) (Array.replicate mp 0)
    (Array.replicate mp 0) (Nat.zero_le _) (by simp) (by simp) (cm_init A0 mp k)
  generalize cmCols mp k 0 255 A0 (Array.replicate mp 255) (Array.replicate mp 0)
    (Array.replicate mp 0) = R at hI
  obtain ⟨full, A, L⟩ := R
  dsimp only at hI ⊢
  obtain ⟨cb, hcb1, hcb2⟩ := cmFreeZero_spec A L mp k 0 true
  have hcb1' : cmFreeZero A L mp k 0 255 = gjM cb := hcb1
  rw [hcb1']
  obtain ⟨hx1, hx2⟩ := cmReadX_spec A L mp k 0 #[] rfl (Nat.zero_le _)
  generalize cmReadX A L mp k 0 #[] = x at hx1 hx2
  obtain ⟨hfm, hfiff⟩ := cm_flag full cb hI.mfull
  -- with all pivots found, `x_j` is the right-hand side of the row labelled `j`
  have hxval : full = 255 → ∀ j, j < k → ∃ r, r < mp ∧ (L.getD r 0).toNat = j ∧
      x.getD j 0 = A.getD (k * mp + r) 0 := by
    intro hf j hj
    obtain ⟨r, hr, hLr⟩ := (hI.good hf).1 j hj
    have hLr' : L.getD r 0 = UInt8.ofNat j := cm_u8_of_toNat (by rw [hLr, cm_ofNat_toNat j (by omega)])
    refine ⟨r, hr, hLr, ?_⟩
    rw [hx2 j hj, ite_eq_right (Nat.not_lt_zero _), cmOrSel_some _ _ _ _ 0 r _ (Nat.zero_le _) hr
      (by rw [cm_zm_xor, hLr', beq_self_eq_true]; rfl) (fun i _ hi hne => ?_), u8_0_or]
    rw [cm_zm_xor]
    have : (L.getD i 0 == UInt8.ofNat j) = false := by
      apply beq_false_of_ne
      intro heq
      apply hne
      apply hI.inj i r hi hr (by rw [heq, hLr'])
      rw [heq, cm_ofNat_toNat j (by omega)]; omega
    rw [this]; rfl
  -- the right-hand side of a row labelled `j0 < k` is `x_{j0}`
  have hrow : full = 255 → ∀ i, i < mp → (L.getD i 0).toNat < k →
      toF (x.getD (L.getD i 0).toNat 0) = cmE A mp i k := by
    intro hf i hi hl
    obtain ⟨r, hr, hLr, hxr⟩ := hxval hf _ hl
    have hri : r = i := hI.inj r i hr hi (cm_u8_of_toNat hLr) (by rw [hLr]; omega)
    subst hri
    rw [hxr]; rfl
  -- soundness
  have hsound : full = 255 → cb = true → ∀ i, i < mp →
      fsum k (fun j => cmE A0 mp i j * toF (x.getD j 0)) = cmE A0 mp i k := by
    intro hf hc
    have hcons := ((hcb2.mp hc).2)
    let y : Nat → GF := fun j => if j < k then toF (x.getD j 0) else 1
    have hz : cmZ A L mp k k y := by
      intro i hi
      unfold cmRes
      rw [cm_sum_top, cm_lab_sum]
      have hyk : y k = 1 := by simp only [y]; rw [ite_eq_right (Nat.lt_irrefl _)]
      rw [hyk]
      rcases hI.lab i hi with hl | hl
      · rw [ite_eq_right (by omega)]
        have : cmE A mp i k = 0 := by
          unfold cmE; rw [hcons i (Nat.zero_le _) hi (cm_u8_of_toNat (by rw [hl]; rfl))]; rfl
        rw [this]; grind
      · rw [ite_eq_left hl]
        have : y (L.getD i 0).toNat = cmE A mp i k := by
          simp only [y]; rw [ite_eq_left hl]; exact hrow hf i hi hl
        rw [this]; grind
    have h0 := ((hI.good hf).2 y).mp hz
    intro i hi
    have h1 := h0 i hi
    rw [fsum_succ, fsum_congr k _ (fun j => cmE A0 mp i j * toF (x.getD j 0))
      (fun j hj => by simp only [y]; rw [ite_eq_left hj])] at h1
    have hyk : y k = 1 := by simp only [y]; rw [ite_eq_right (Nat.lt_irrefl _)]
    rw [hyk] at h1
    grind
  refine ⟨hx1, hfm, fun hflag => ?_, ?_⟩
  · obtain ⟨hf, hc⟩ := hfiff.mp hflag
    exact hsound hf hc
  constructor
  · intro hflag
    obtain ⟨hf, hc⟩ := hfiff.mp hflag
    refine ⟨fun y hy j hj => ?_, ⟨fun j => toF (x.getD j 0), hsound hf hc⟩⟩
    let y' : Nat → GF := fun j => if j < k then y j else 0
    have hz0 : cmZ0 A0 mp k y' := by
      intro i hi
      rw [fsum_succ, fsum_congr k _ (fun j => cmE A0 mp i j * y j)
        (fun j hj => by simp only [y']; rw [ite_eq_left hj]), hy i hi]
      have : y' k = 0 := by simp only [y']; rw [ite_eq_right (Nat.lt_irrefl _)]
      rw [this]; grind
    have hz := ((hI.good hf).2 y').mpr hz0
    obtain ⟨r, hr, hLr⟩ := (hI.good hf).1 j hj
    have h1 := hz r hr
    unfold cmRes at h1
    rw [cm_sum_top, cm_lab_sum, hLr, ite_eq_left hj] at h1
    have h2 : y' j = y j := by simp only [y']; rw [ite_eq_left hj]
    have h3 : y' k = 0 := by simp only [y']; rw [ite_eq_right (Nat.lt_irrefl _)]
    rw [h2, h3] at h1
    grind
  · rintro ⟨hF, ⟨xs, hxs⟩⟩
    have hf : full = 255 := by
      rcases hI.mfull with h | h
      · exact absurd hF (hI.bad h)
      · exact h
    apply hfiff.mpr ⟨hf, hcb2.mpr ⟨rfl, fun i _ hi hl => ?_⟩⟩
    let y : Nat → GF := fun j => if j < k then xs j else 1
    have hz0 : cmZ0 A0 mp k y := by
      intro i' hi'
      rw [fsum_succ, fsum_congr k _ (fun j => cmE A0 mp i' j * xs j)
        (fun j hj => by simp only [y]; rw [ite_eq_left hj]), hxs i' hi']
      have : y k = 1 := by simp only [y]; rw [ite_eq_right (Nat.lt_irrefl _)]
      rw [this]; grind
    have hz := ((hI.good hf).2 y).mpr hz0
    have h1 := hz i hi
    unfold cmRes at h1
    have hlN : (L.getD i 0).toNat = 255 := by rw [hl]; rfl
    rw [cm_sum_top, cm_lab_sum, hlN, ite_eq_right (by omega)] at h1
    have h3 : y k = 1 := by simp only [y]; rw [ite_eq_right (Nat.lt_irrefl _)]
    rw [h3] at h1
    have h4 : cmE A mp i k = 0 := by grind
    exact congrArg GF.v h4

-- ============================================================================
-- Proof layer 9: `ct_solve_colmajor` / `ct_solve_unique` in byte form
-- ============================================================================
/-- Row `i` of a column-major system (column stride `mp`) times `x`:
    `Σ_{j<n} a[j*mp + i] * x[j]` in `GF(2^8)` (XOR of `gfMulSpec` products). -/
def cmDot (a x : Array UInt8) (mp i : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => cmDot a x mp i n ^^^ gfMulSpec (a.getD (n * mp + i) 0).toNat (x.getD n 0).toNat

/-- The `mp × k` coefficient part of the column-major system `a` has full column rank: only
    `y = 0` solves `A y = 0`. -/
def CmFullRank (a : Array UInt8) (mp k : Nat) : Prop :=
  ∀ y : Array UInt8, y.size = k → (∀ i, i < mp → cmDot a y mp i k = 0) →
    ∀ j, j < k → y.getD j 0 = 0

/-- The column-major system `A x = b` (`b` = column `k`) is solvable. -/
def CmConsistent (a : Array UInt8) (mp k : Nat) : Prop :=
  ∃ x : Array UInt8, x.size = k ∧ ∀ i, i < mp → cmDot a x mp i k = (a.getD (k * mp + i) 0).toNat

private theorem cmDot_val (a x : Array UInt8) (mp i n : Nat) :
    (fsum n (fun j => cmE a mp i j * toF (x.getD j 0))).val = cmDot a x mp i n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [fsum, cmDot, GF.val_add, GF.val_mul, ih]; rfl

private theorem cm_val_inj {x y : GF} (h : x.val = y.val) : x = y := GF.ext' (UInt8.toNat_inj.mp h)

private theorem cm_getD_ofFn {n : Nat} (f : Fin n → UInt8) (p : Nat) (hp : p < n) :
    (Array.ofFn f).getD p 0 = f ⟨p, hp⟩ := by
  unfold Array.getD; simp [hp]

private theorem cm_toF_v (g : GF) : toF g.v = g := by cases g; rfl

private theorem cm_full_iff (a : Array UInt8) (mp k : Nat) : GFull a mp k ↔ CmFullRank a mp k := by
  constructor
  · intro hF y _ hz j hj
    have h := hF (fun j => toF (y.getD j 0))
      (fun i hi => cm_val_inj (by rw [cmDot_val, hz i hi]; rfl)) j hj
    exact congrArg GF.v h
  · intro hF g hz j hj
    have hyj : ∀ j, j < k → toF ((Array.ofFn (n := k) (fun j => (g j.1).v)).getD j 0) = g j := by
      intro j hj; rw [cm_getD_ofFn _ _ hj, cm_toF_v]
    have h := hF (Array.ofFn (n := k) (fun j => (g j.1).v)) (by simp) (fun i hi => by
      rw [← cmDot_val, fsum_congr k _ (fun j => cmE a mp i j * g j)
        (fun j hj => by rw [hyj j hj]), hz i hi]; rfl) j hj
    rw [← hyj j hj, h]; rfl

private theorem cm_cons_iff (a : Array UInt8) (mp k : Nat) : GCons a mp k ↔ CmConsistent a mp k := by
  constructor
  · rintro ⟨g, hg⟩
    have hyj : ∀ j, j < k → toF ((Array.ofFn (n := k) (fun j => (g j.1).v)).getD j 0) = g j := by
      intro j hj; rw [cm_getD_ofFn _ _ hj, cm_toF_v]
    refine ⟨Array.ofFn (n := k) (fun j => (g j.1).v), by simp, fun i hi => ?_⟩
    rw [← cmDot_val, fsum_congr k _ (fun j => cmE a mp i j * g j)
      (fun j hj => by rw [hyj j hj]), hg i hi]; rfl
  · rintro ⟨x, _, hx⟩
    exact ⟨fun j => toF (x.getD j 0), fun i hi => cm_val_inj (by rw [cmDot_val, hx i hi]; rfl)⟩

/-- **`ct_solve_colmajor` is correct** (`k ≤ 254`, the bound of `Params::validate`, and the
    `k + 1` columns present, as the Rust function asserts). The returned `x` has `k` entries; the
    flag is a `0x00`/`0xFF` mask; flag `0xFF` implies `Σ_{j<k} a[j*mp+i] * x[j] = a[k*mp+i]` on
    every row `i < mp` (soundness); and the flag is `0xFF` exactly when the coefficient matrix has
    full column rank and the system is solvable (completeness). -/
theorem gfCtSolveColmajor_correct (a : Array UInt8) (mp m k : UInt64) (hk : k.toNat ≤ 254)
    (hsz : (k.toNat + 1) * mp.toNat ≤ a.size) :
    (gfCtSolveColmajor a mp m k).1.size = k.toNat ∧
    ((gfCtSolveColmajor a mp m k).2 = 0 ∨ (gfCtSolveColmajor a mp m k).2 = 255) ∧
    ((gfCtSolveColmajor a mp m k).2 = 255 → ∀ i, i < mp.toNat →
      cmDot a (gfCtSolveColmajor a mp m k).1 mp.toNat i k.toNat =
        (a.getD (k.toNat * mp.toNat + i) 0).toNat) ∧
    ((gfCtSolveColmajor a mp m k).2 = 255 ↔
      CmFullRank a mp.toNat k.toNat ∧ CmConsistent a mp.toNat k.toNat) := by
  unfold gfCtSolveColmajor
  obtain ⟨h1, h2, h3, h4⟩ := cmSolve_main a mp.toNat k.toNat hk hsz
  refine ⟨h1, h2, fun hf i hi => ?_, by rw [h4, cm_full_iff, cm_cons_iff]⟩
  rw [← cmDot_val, h3 hf i hi]; rfl

-- `ct_solve_unique`: the column-major copy --------------------------------------------
private theorem cmPad32_ge (m : Nat) : m ≤ cmPad32 m := by unfold cmPad32; omega

private theorem cmBuild_size (a b : Array UInt8) (m k : Nat) :
    (cmBuild a b m k).size = (k + 1) * cmPad32 m := by simp [cmBuild]

private theorem cmBuild_getD (a b : Array UInt8) (m k i j : Nat) (hi : i < cmPad32 m)
    (hj : j < k + 1) :
    (cmBuild a b m k).getD (j * cmPad32 m + i) 0 =
      if i < m then (if j < k then a.getD (i * k + j) 0 else b.getD i 0) else 0 := by
  have hmp : 0 < cmPad32 m := by omega
  have hidx : j * cmPad32 m + i < (k + 1) * cmPad32 m := idx_lt j i (k + 1) (cmPad32 m) hj hi
  unfold cmBuild
  rw [cm_getD_ofFn _ _ hidx]
  have hdiv : (j * cmPad32 m + i) / cmPad32 m = j := by
    rw [Nat.mul_comm, Nat.mul_add_div hmp, Nat.div_eq_of_lt hi, Nat.add_zero]
  have hmod : (j * cmPad32 m + i) % cmPad32 m = i := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
  simp only [hdiv, hmod]

private theorem cm_mulSpec_zero (y : Nat) : gfMulSpec 0 y = 0 := (gf_add_mul_left y).map_zero

private theorem cmBuild_dot (a b x : Array UInt8) (m k i : Nat) (hi : i < cmPad32 m) :
    ∀ n, n ≤ k → cmDot (cmBuild a b m k) x (cmPad32 m) i n = if i < m then gjDot a x k i n else 0
  | 0, _ => by simp only [cmDot, gjDot]; split <;> rfl
  | n + 1, hn => by
      simp only [cmDot, gjDot]
      rw [cmBuild_dot a b x m k i hi n (by omega), cmBuild_getD a b m k i n hi (by omega)]
      by_cases him : i < m
      · rw [ite_eq_left him, ite_eq_left him, ite_eq_left (by omega : n < k), ite_eq_left him]
      · rw [ite_eq_right him, ite_eq_right him, ite_eq_right him]
        show 0 ^^^ gfMulSpec 0 _ = 0
        rw [cm_mulSpec_zero]; rfl

private theorem cmBuild_rhs (a b : Array UInt8) (m k i : Nat) (hi : i < cmPad32 m) :
    (cmBuild a b m k).getD (k * cmPad32 m + i) 0 = if i < m then b.getD i 0 else 0 := by
  rw [cmBuild_getD a b m k i k hi (by omega), ite_eq_right (Nat.lt_irrefl k)]

/-- The row-major `m × k` matrix `a` has full column rank. -/
def RowFullRank (a : Array UInt8) (m k : Nat) : Prop :=
  ∀ y : Array UInt8, y.size = k → (∀ i, i < m → gjDot a y k i k = 0) → ∀ j, j < k → y.getD j 0 = 0

/-- The row-major system `a x = b` (`a` is `m × k`) is solvable. -/
def RowConsistent (a b : Array UInt8) (m k : Nat) : Prop :=
  ∃ x : Array UInt8, x.size = k ∧ ∀ i, i < m → gjDot a x k i k = (b.getD i 0).toNat

/-- **`ct_solve_unique` is correct** (`cols ≤ 254`). For `a` row-major `rows × cols` and `b` of
    length `rows`: `x` has `cols` entries, the flag is a mask, flag `0xFF` implies
    `Σ_j a[i*cols+j] * x[j] = b[i]` for every row `i < rows`, and the flag is `0xFF` exactly when
    `a` has full column rank and the system is solvable. -/
theorem gfCtSolveUnique_correct (a b : Array UInt8) (rows cols : UInt64) (hk : cols.toNat ≤ 254) :
    (gfCtSolveUnique a b rows cols).1.size = cols.toNat ∧
    ((gfCtSolveUnique a b rows cols).2 = 0 ∨ (gfCtSolveUnique a b rows cols).2 = 255) ∧
    ((gfCtSolveUnique a b rows cols).2 = 255 → ∀ i, i < rows.toNat →
      gjDot a (gfCtSolveUnique a b rows cols).1 cols.toNat i cols.toNat = (b.getD i 0).toNat) ∧
    ((gfCtSolveUnique a b rows cols).2 = 255 ↔
      RowFullRank a rows.toNat cols.toNat ∧ RowConsistent a b rows.toNat cols.toNat) := by
  unfold gfCtSolveUnique
  generalize rows.toNat = m
  generalize cols.toNat = k at hk ⊢
  have hsz : (k + 1) * cmPad32 m ≤ (cmBuild a b m k).size := by
    rw [cmBuild_size]; exact Nat.le_refl _
  obtain ⟨h1, h2, h3, h4⟩ := cmSolve_main (cmBuild a b m k) (cmPad32 m) k hk hsz
  have hpm := cmPad32_ge m
  refine ⟨h1, h2, fun hf i hi => ?_, ?_⟩
  · have h := h3 hf i (by omega)
    have hd := cmBuild_dot a b (cmSolve (cmBuild a b m k) (cmPad32 m) k).1 m k i (by omega) k
      (Nat.le_refl _)
    rw [ite_eq_left hi] at hd
    rw [← hd, ← cmDot_val, h]
    show ((cmBuild a b m k).getD (k * cmPad32 m + i) 0).toNat = _
    rw [cmBuild_rhs a b m k i (by omega), ite_eq_left hi]
  · rw [h4, cm_full_iff, cm_cons_iff]
    have hfull : CmFullRank (cmBuild a b m k) (cmPad32 m) k ↔ RowFullRank a m k := by
      constructor
      · intro hF y hy hz j hj
        exact hF y hy (fun i hi => by
          rw [cmBuild_dot a b y m k i hi k (Nat.le_refl _)]
          split
          · exact hz i (by assumption)
          · rfl) j hj
      · intro hF y hy hz j hj
        exact hF y hy (fun i hi => by
          have := hz i (by omega)
          rw [cmBuild_dot a b y m k i (by omega) k (Nat.le_refl _), ite_eq_left hi] at this
          exact this) j hj
    have hcons : CmConsistent (cmBuild a b m k) (cmPad32 m) k ↔ RowConsistent a b m k := by
      constructor
      · rintro ⟨x, hx, hs⟩
        refine ⟨x, hx, fun i hi => ?_⟩
        have := hs i (by omega)
        rw [cmBuild_dot a b x m k i (by omega) k (Nat.le_refl _), ite_eq_left hi,
          cmBuild_rhs a b m k i (by omega), ite_eq_left hi] at this
        exact this
      · rintro ⟨x, hx, hs⟩
        refine ⟨x, hx, fun i hi => ?_⟩
        rw [cmBuild_dot a b x m k i hi k (Nat.le_refl _), cmBuild_rhs a b m k i hi]
        split
        · exact hs i (by assumption)
        · rfl
    rw [hfull, hcons]

-- ############################################################################
-- Step 1 of `decaps_core`: `T = S_L^T C_top + C_bot`, `Y = T [S_R; I_o]`
-- ############################################################################
/-- `T[i, j]`, accumulated as in `decaps_core` (`t_row = C[v+i, :]`, then
    `axpy(t_row, S_L^T[i, kk], C[kk, :])` for `kk = 0..v`): `acc ^= S_L^T[i, p] * C[p, j]`. -/
private def projTEntry (slT c : Array UInt8) (v n i j : Nat) (p : Nat) (acc : UInt8) : UInt8 :=
  if _ : p < v then
    projTEntry slT c v n i j (p + 1) (acc ^^^ gjMul (slT.getD (i * v + p) 0) (c.getD (p * n + j) 0))
  else
    acc
termination_by v - p

/-- `Y[i, col]` (`y_row = T[i, v..]`, then `axpy(y_row, T[i, kk], S_R[kk, :])`):
    `acc ^= T[i, p] * S_R[p, col]`. -/
private def projYEntry (t sR : Array UInt8) (o v n i col : Nat) (p : Nat) (acc : UInt8) : UInt8 :=
  if _ : p < v then
    projYEntry t sR o v n i col (p + 1) (acc ^^^ gjMul (t.getD (i * n + p) 0) (sR.getD (p * o + col) 0))
  else
    acc
termination_by v - p

/-- Step 1 of `decaps_core` over `GF(2^8)`: `slT = S_L^T` (`o × v`), `c` the `n × n` ciphertext
    (`n = v + o`), `sR = S_R` (`v × o`), all row-major. Returns `Y = (S_L^T C_top + C_bot) [S_R; I_o]`
    (`o × o`, row-major). -/
@[export ct_project_y_verified]
def ctProjectY (slT c sR : Array UInt8) (o v : UInt64) : Array UInt8 :=
  let oN := o.toNat
  let vN := v.toNat
  let n := vN + oN
  let t := Array.ofFn (n := oN * n) fun idx =>
    projTEntry slT c vN n (idx.1 / n) (idx.1 % n) 0 (c.getD ((vN + idx.1 / n) * n + idx.1 % n) 0)
  Array.ofFn (n := oN * oN) fun idx =>
    projYEntry t sR oN vN n (idx.1 / oN) (idx.1 % oN) 0 (t.getD (idx.1 / oN * n + vN + idx.1 % oN) 0)

/-- `T[i, j] = C[v+i, j] + Σ_{p<v} S_L^T[i, p] * C[p, j]` (byte values, `GF(2^8)` operations). -/
def projTSpec (slT c : Array UInt8) (v n i j : Nat) : Nat :=
  (c.getD ((v + i) * n + j) 0).toNat ^^^
    gfXorSum (fun p => gfMulSpec (slT.getD (i * v + p) 0).toNat (c.getD (p * n + j) 0).toNat) v

/-- `Y[i, col] = T[i, v+col] + Σ_{p<v} T[i, p] * S_R[p, col]`. -/
def projYSpec (slT c sR : Array UInt8) (o v i col : Nat) : Nat :=
  projTSpec slT c v (v + o) i (v + col) ^^^
    gfXorSum (fun p => gfMulSpec (projTSpec slT c v (v + o) i p) (sR.getD (p * o + col) 0).toNat) v

private theorem proj_fsum_val (f : Nat → GF) : ∀ n, (fsum n f).val = gfXorSum (fun p => (f p).val) n
  | 0 => rfl
  | n + 1 => by simp only [fsum, gfXorSum, GF.val_add, proj_fsum_val f n]

private theorem projTEntry_spec (slT c : Array UInt8) (v n i j : Nat) (p : Nat) (acc : UInt8)
    (hp : p ≤ v) :
    toF (projTEntry slT c v n i j p acc) +
      fsum p (fun q => toF (slT.getD (i * v + q) 0) * toF (c.getD (q * n + j) 0)) =
    toF acc + fsum v (fun q => toF (slT.getD (i * v + q) 0) * toF (c.getD (q * n + j) 0)) := by
  unfold projTEntry
  split
  · rename_i h
    have ih := projTEntry_spec slT c v n i j (p + 1)
      (acc ^^^ gjMul (slT.getD (i * v + p) 0) (c.getD (p * n + j) 0)) (by omega)
    rw [fsum_succ, cm_toF_xor, gjMul_toF] at ih
    grind
  · have : p = v := by omega
    subst this; rfl
termination_by v - p

private theorem projYEntry_spec (t sR : Array UInt8) (o v n i col : Nat) (p : Nat) (acc : UInt8)
    (hp : p ≤ v) :
    toF (projYEntry t sR o v n i col p acc) +
      fsum p (fun q => toF (t.getD (i * n + q) 0) * toF (sR.getD (q * o + col) 0)) =
    toF acc + fsum v (fun q => toF (t.getD (i * n + q) 0) * toF (sR.getD (q * o + col) 0)) := by
  unfold projYEntry
  split
  · rename_i h
    have ih := projYEntry_spec t sR o v n i col (p + 1)
      (acc ^^^ gjMul (t.getD (i * n + p) 0) (sR.getD (p * o + col) 0)) (by omega)
    rw [fsum_succ, cm_toF_xor, gjMul_toF] at ih
    grind
  · have : p = v := by omega
    subst this; rfl
termination_by v - p

private theorem proj_idx (n i j : Nat) (hj : j < n) : (i * n + j) / n = i ∧ (i * n + j) % n = j := by
  have hn : 0 < n := by omega
  constructor
  · rw [Nat.mul_comm, Nat.mul_add_div hn, Nat.div_eq_of_lt hj, Nat.add_zero]
  · rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]

/-- **Exactness of the Step-1 projection:** `Y` has `o * o` entries and
    `Y[i, col] = (S_L^T C_top + C_bot)[i, :] · [S_R; I_o][:, col]` in `GF(2^8)`. -/
theorem ctProjectY_exact (slT c sR : Array UInt8) (o v : UInt64) :
    (ctProjectY slT c sR o v).size = o.toNat * o.toNat ∧
    ∀ i col, i < o.toNat → col < o.toNat →
      ((ctProjectY slT c sR o v).getD (i * o.toNat + col) 0).toNat =
        projYSpec slT c sR o.toNat v.toNat i col := by
  unfold ctProjectY
  dsimp only
  generalize o.toNat = oN
  generalize v.toNat = vN
  refine ⟨by simp, fun i col hi hcol => ?_⟩
  have hn : ∀ i j, i < oN → j < vN + oN →
      (((Array.ofFn (n := oN * (vN + oN)) fun idx =>
        projTEntry slT c vN (vN + oN) (idx.1 / (vN + oN)) (idx.1 % (vN + oN)) 0
          (c.getD ((vN + idx.1 / (vN + oN)) * (vN + oN) + idx.1 % (vN + oN)) 0)).getD
          (i * (vN + oN) + j) 0).toNat = projTSpec slT c vN (vN + oN) i j) := by
    intro i j hi hj
    rw [cm_getD_ofFn _ _ (idx_lt i j oN (vN + oN) hi hj)]
    obtain ⟨h1, h2⟩ := proj_idx (vN + oN) i j hj
    simp only [h1, h2]
    have hs := projTEntry_spec slT c vN (vN + oN) i j 0 (c.getD ((vN + i) * (vN + oN) + j) 0)
      (Nat.zero_le _)
    have hs' : toF (projTEntry slT c vN (vN + oN) i j 0 (c.getD ((vN + i) * (vN + oN) + j) 0)) =
        toF (c.getD ((vN + i) * (vN + oN) + j) 0) +
          fsum vN (fun q => toF (slT.getD (i * vN + q) 0) * toF (c.getD (q * (vN + oN) + j) 0)) := by
      have h0 : fsum 0 (fun q => toF (slT.getD (i * vN + q) 0) * toF (c.getD (q * (vN + oN) + j) 0)) = 0 := rfl
      rw [h0] at hs; grind
    have hv := congrArg GF.val hs'
    rw [GF.val_add, proj_fsum_val] at hv
    simp only [GF.val_mul] at hv
    exact hv
  generalize hT : (Array.ofFn (n := oN * (vN + oN)) fun idx =>
        projTEntry slT c vN (vN + oN) (idx.1 / (vN + oN)) (idx.1 % (vN + oN)) 0
          (c.getD ((vN + idx.1 / (vN + oN)) * (vN + oN) + idx.1 % (vN + oN)) 0)) = T at hn
  rw [cm_getD_ofFn _ _ (idx_lt i col oN oN hi hcol)]
  obtain ⟨h1, h2⟩ := proj_idx oN i col hcol
  simp only [h1, h2]
  have hs := projYEntry_spec T sR oN vN (vN + oN) i col 0 (T.getD (i * (vN + oN) + vN + col) 0)
    (Nat.zero_le _)
  have hs' : toF (projYEntry T sR oN vN (vN + oN) i col 0 (T.getD (i * (vN + oN) + vN + col) 0)) =
      toF (T.getD (i * (vN + oN) + vN + col) 0) +
        fsum vN (fun q => toF (T.getD (i * (vN + oN) + q) 0) * toF (sR.getD (q * oN + col) 0)) := by
    have h0 : fsum 0 (fun q => toF (T.getD (i * (vN + oN) + q) 0) * toF (sR.getD (q * oN + col) 0)) = 0 := rfl
    rw [h0] at hs; grind
  have hv := congrArg GF.val hs'
  rw [GF.val_add, proj_fsum_val] at hv
  simp only [GF.val_mul] at hv
  unfold projYSpec
  rw [show i * (vN + oN) + vN + col = i * (vN + oN) + (vN + col) by omega] at hv
  rw [← hn i (vN + col) hi (by omega)]
  rw [gfXorSum_congr vN (fun q hq => by rw [← hn i q hi (by omega)])]
  rw [show i * (vN + oN) + vN + col = i * (vN + oN) + (vN + col) by omega]
  exact hv

-- ############################################################################
-- FO accept/reject decision of `decaps_core` (`fo_decide`, `fo_output`)
-- ############################################################################
-- ============================================================================
-- Exported mirrors of the Rust functions
-- ============================================================================
/-- Rust `bivine_kem::decaps_core::fo_decide`: the redundant FO accept/reject decision.
Inputs: accept-path precondition copies `pre1a, pre2a`, reject-path copies `pre1b, pre2b`,
check-A results `fo1, fo2`, check-B results `fo1b, fo2b`, the four check-loop counters, the
expected count `n`, `tok_bad`, and the `CoreFaults` hooks `fo_b_post_flip`, `pre_b_flip`,
`any_flip`. Returns `(ok1, any_ok, nany, fault_mask, fault_mask2)`. `gjZeroMask` is
`ct_u8_is_zero_mask`. -/
@[export fo_decide_verified]
def foDecide (pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b : UInt8) (c1a c1b c2a c2b n : USize)
    (tokBad : UInt8) (foBPostFlip preBFlip anyFlip : Bool) :
    UInt8 × UInt8 × UInt8 × UInt8 × UInt8 :=
  let fo1b := if foBPostFlip then fo1b ^^^ 255 else fo1b
  let pre1b := if preBFlip then pre1b ^^^ 255 else pre1b
  let ok1 := pre1a &&& fo1
  let ok2 := pre2a &&& fo2
  let anyOk := if anyFlip then (ok1 ||| ok2) ^^^ 255 else ok1 ||| ok2
  let nok1 := ~~~(pre1b &&& fo1b)
  let nok2 := ~~~(pre2b &&& fo2b)
  let nany := nok1 &&& nok2
  let cntBad := ((c1a != n) || (c1b != n) || (c2a != n) || (c2b != n)).toUInt8
  let dupDiff := (fo1 ^^^ fo1b) ||| (fo2 ^^^ fo2b) ||| (pre1a ^^^ pre1b) ||| (pre2a ^^^ pre2b)
  let fault := ~~~(anyOk ^^^ nany) ||| dupDiff ||| (0 - cntBad) ||| tokBad
  let fm := ~~~(gjZeroMask fault)
  let fm2 := ~~~(gjZeroMask (~~~(anyOk ^^^ nany))) ||| ~~~(gjZeroMask dupDiff) |||
    (0 - cntBad) ||| ~~~(gjZeroMask tokBad)
  (ok1, anyOk, nany, fm, fm2)

/-- `for i in 0..32 { out[i] = f(a[i], b[i]) }` over `[u8; 32]`. -/
@[specialize] private def foMap32 (f : UInt8 → UInt8 → UInt8) (a b : Array UInt8) (i : Nat)
    (out : Array UInt8) : Array UInt8 :=
  if _ : i < 32 then foMap32 f a b (i + 1) (out.push (f (a.getD i 0) (b.getD i 0))) else out
termination_by 32 - i

/-- The difference accumulator of `ct_eq_32`: `d |= a[i] ^ b[i]` for `i in 0..32`. -/
private def foDiff32 (a b : Array UInt8) (i : Nat) (d : UInt8) : UInt8 :=
  if _ : i < 32 then foDiff32 a b (i + 1) (d ||| (a.getD i 0 ^^^ b.getD i 0)) else d
termination_by 32 - i

/-- Rust `bivine_kem::decaps_core::fo_output`: the redundant dual mux (`out` driven by the
accept selector, `out_b` by the independent reject selector), the mux comparison, both fault
masks and the infective fallback to `ss_rej`, with the `sel_flip` hook. Returns
`(ss, fault)`. -/
@[export fo_output_verified]
def foOutput (ssOk ssRej : Array UInt8) (anyOk nany fm fm2 : UInt8) (selFlip : Bool) :
    Array UInt8 × Bool :=
  let sel := if selFlip then anyOk ^^^ 255 else anyOk
  let nsel := nany
  let out := foMap32 (fun o r => (o &&& sel) ||| (r &&& ~~~sel)) ssOk ssRej 0 #[]
  let outB := foMap32 (fun r o => (r &&& nsel) ||| (o &&& ~~~nsel)) ssRej ssOk 0 #[]
  let muxBad := !(foDiff32 out outB 0 0 == 0)
  let fmP := fm ||| (0 - muxBad.toUInt8)
  let fm2P := fm2 ||| (0 - muxBad.toUInt8)
  let res := foMap32 (fun o r =>
    (((o &&& ~~~fmP) ||| (r &&& fmP)) &&& ~~~fm2P) ||| (r &&& fm2P)) out ssRej 0 #[]
  (res, (fmP ||| fm2P) != 0)

/-- `fo_decide` followed by `fo_output`, as `decaps_core` runs them (there `ss_ok` is hashed
in between from the `r_hat` that `ok1` selects; here it is an argument). Hooks:
`fo_b_post_flip`, `pre_b_flip`, `any_flip`, `sel_flip`. -/
def foCombine (pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b : UInt8) (c1a c1b c2a c2b n : USize)
    (tokBad : UInt8) (ssOk ssRej : Array UInt8) (foBPostFlip preBFlip anyFlip selFlip : Bool) :
    Array UInt8 × Bool :=
  let d := foDecide pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b c1a c1b c2a c2b n tokBad
    foBPostFlip preBFlip anyFlip
  foOutput ssOk ssRej d.2.1 d.2.2.1 d.2.2.2.1 d.2.2.2.2 selFlip

-- ============================================================================
-- Fault model: an arbitrary function applied to any wire of the combinator
-- ============================================================================
/-- The `u8` wires of the combinator (inputs, intermediates, selectors and fault masks).
`syn` is `!(any_ok ^ nany)`; `fmPost`/`fm2Post` are the masks after the mux check. -/
inductive FoWire where
  | pre1a | pre2a | pre1b | pre2b | fo1 | fo1b | fo2 | fo2b
  | ok1 | ok2 | anyOk | nok1 | nok2 | nany | cntBad | dupDiff | syn | fault | fm | fm2
  | sel | nsel | fmPost | fm2Post
  deriving DecidableEq

/-- The `usize` wires: the four check-loop counters and the expected count `n_exp`. -/
inductive FoCtr where
  | c1a | c1b | c2a | c2b | nExp
  deriving DecidableEq

/-- A fault injection: a function applied to every wire (`id` = no fault), to every counter,
and to the mux-comparison bit. A function can force a wire to a constant, flip bits, or
compute anything from the honest value. -/
structure FoInj where
  w : FoWire → UInt8 → UInt8
  c : FoCtr → USize → USize
  mux : Bool → Bool

/-- `fo_decide` with fault injection `j`. -/
private def foDecideF (j : FoInj) (pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b : UInt8)
    (c1a c1b c2a c2b n : USize) (tokBad : UInt8) : UInt8 × UInt8 × UInt8 × UInt8 × UInt8 :=
  let pre1a := j.w .pre1a pre1a
  let pre2a := j.w .pre2a pre2a
  let pre1b := j.w .pre1b pre1b
  let pre2b := j.w .pre2b pre2b
  let fo1 := j.w .fo1 fo1
  let fo1b := j.w .fo1b fo1b
  let fo2 := j.w .fo2 fo2
  let fo2b := j.w .fo2b fo2b
  let ok1 := j.w .ok1 (pre1a &&& fo1)
  let ok2 := j.w .ok2 (pre2a &&& fo2)
  let anyOk := j.w .anyOk (ok1 ||| ok2)
  let nok1 := j.w .nok1 (~~~(pre1b &&& fo1b))
  let nok2 := j.w .nok2 (~~~(pre2b &&& fo2b))
  let nany := j.w .nany (nok1 &&& nok2)
  let nE := j.c .nExp n
  let cntBad := j.w .cntBad ((j.c .c1a c1a != nE) || (j.c .c1b c1b != nE) ||
    (j.c .c2a c2a != nE) || (j.c .c2b c2b != nE)).toUInt8
  let dupDiff := j.w .dupDiff
    ((fo1 ^^^ fo1b) ||| (fo2 ^^^ fo2b) ||| (pre1a ^^^ pre1b) ||| (pre2a ^^^ pre2b))
  let syn := j.w .syn (~~~(anyOk ^^^ nany))
  let fault := j.w .fault (syn ||| dupDiff ||| (0 - cntBad) ||| tokBad)
  let fm := j.w .fm (~~~(gjZeroMask fault))
  let fm2 := j.w .fm2 (~~~(gjZeroMask syn) ||| ~~~(gjZeroMask dupDiff) |||
    (0 - cntBad) ||| ~~~(gjZeroMask tokBad))
  (ok1, anyOk, nany, fm, fm2)

/-- `fo_output` with fault injection `j`. -/
private def foOutputF (j : FoInj) (ssOk ssRej : Array UInt8) (anyOk nany fm fm2 : UInt8) :
    Array UInt8 × Bool :=
  let sel := j.w .sel anyOk
  let nsel := j.w .nsel nany
  let out := foMap32 (fun o r => (o &&& sel) ||| (r &&& ~~~sel)) ssOk ssRej 0 #[]
  let outB := foMap32 (fun r o => (r &&& nsel) ||| (o &&& ~~~nsel)) ssRej ssOk 0 #[]
  let muxBad := j.mux (!(foDiff32 out outB 0 0 == 0))
  let fmP := j.w .fmPost (fm ||| (0 - muxBad.toUInt8))
  let fm2P := j.w .fm2Post (fm2 ||| (0 - muxBad.toUInt8))
  let res := foMap32 (fun o r =>
    (((o &&& ~~~fmP) ||| (r &&& fmP)) &&& ~~~fm2P) ||| (r &&& fm2P)) out ssRej 0 #[]
  (res, (fmP ||| fm2P) != 0)

/-- The combinator under fault injection `j`. -/
def foCombineF (j : FoInj) (pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b : UInt8)
    (c1a c1b c2a c2b n : USize) (tokBad : UInt8) (ssOk ssRej : Array UInt8) :
    Array UInt8 × Bool :=
  let d := foDecideF j pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b c1a c1b c2a c2b n tokBad
  foOutputF j ssOk ssRej d.2.1 d.2.2.1 d.2.2.2.1 d.2.2.2.2

/-- No fault. -/
def FoInj.none : FoInj := ⟨fun _ => id, fun _ => id, id⟩

/-- The four `CoreFaults` hooks that act inside the combinator, as an injection. -/
def FoInj.hooks (foBPostFlip preBFlip anyFlip selFlip : Bool) : FoInj :=
  ⟨fun l => match l with
    | .fo1b => if foBPostFlip then (· ^^^ 255) else id
    | .pre1b => if preBFlip then (· ^^^ 255) else id
    | .anyOk => if anyFlip then (· ^^^ 255) else id
    | .sel => if selFlip then (· ^^^ 255) else id
    | _ => id,
   fun _ => id, id⟩

/-- A single fault: one wire, one counter, or the mux-comparison bit, under an arbitrary
function. -/
inductive FoFault where
  | wire (l : FoWire) (g : UInt8 → UInt8)
  | ctr (l : FoCtr) (g : USize → USize)
  | mux (g : Bool → Bool)

def FoFault.inj : FoFault → FoInj
  | .wire l g => ⟨fun l' => if l' = l then g else id, fun _ => id, id⟩
  | .ctr l g => ⟨fun _ => id, fun l' => if l' = l then g else id, id⟩
  | .mux g => ⟨fun _ => id, fun _ => id, g⟩

/-- The selector cone: the wires that `sel` (and so `out`) depends on. -/
def FoWire.inSelCone : FoWire → Bool
  | .pre1a | .pre2a | .fo1 | .fo2 | .ok1 | .ok2 | .anyOk | .sel => true
  | _ => false

/-- The fault masks, before and after the mux check. -/
def FoWire.isMask : FoWire → Bool
  | .fm | .fm2 | .fmPost | .fm2Post => true
  | _ => false

-- ============================================================================
-- Byte and array lemmas
-- ============================================================================
private theorem fo_not_0 : ~~~(0 : UInt8) = 255 := by decide
private theorem fo_not_255 : ~~~(255 : UInt8) = 0 := by decide
private theorem fo_or_255 : ∀ x : UInt8, x ||| 255 = 255 := by decide
private theorem fo_255_or : ∀ x : UInt8, 255 ||| x = 255 := by decide
private theorem fo_255_and : ∀ x : UInt8, 255 &&& x = x := by decide
private theorem fo_0_and : ∀ x : UInt8, 0 &&& x = 0 := by decide
private theorem fo_not_xor_255 : ∀ x : UInt8, ~~~(x ^^^ 255) = x := by decide
private theorem fo_zm_ne (x : UInt8) (h : x ≠ 0) : ~~~(gjZeroMask x) = 255 := by
  rw [gjZeroMask_eq, show (x == 0) = false from beq_false_of_ne h]; decide
private theorem fo_zm_0 : ~~~(gjZeroMask 0) = 0 := by decide
private theorem fo_flag_l (x : UInt8) : ((255 : UInt8) ||| x != 0) = true := by
  rw [fo_255_or]; decide
private theorem fo_flag_r (x : UInt8) : (x ||| (255 : UInt8) != 0) = true := by
  rw [fo_or_255]; decide
private theorem fo_sub_true : (0 : UInt8) - true.toUInt8 = 255 := by decide
private theorem fo_sub_false : (0 : UInt8) - false.toUInt8 = 0 := by decide

private theorem fo_zero_bit (k : Nat) (hk : k < 8) : (0 : UInt8).toBitVec[k] = false := by
  revert k; decide

private theorem fo_bit_or_eq_zero (x y : UInt8) : (x ||| y) = 0 ↔ x = 0 ∧ y = 0 := by
  constructor
  · intro hxy
    constructor
    · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
      have h := congrArg (fun z : UInt8 => z.toBitVec[k]) hxy
      simp only [UInt8.toBitVec_or, BitVec.getElem_or] at h
      rw [fo_zero_bit k hk] at h ⊢
      revert h; cases x.toBitVec[k] <;> cases y.toBitVec[k] <;> decide
    · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
      have h := congrArg (fun z : UInt8 => z.toBitVec[k]) hxy
      simp only [UInt8.toBitVec_or, BitVec.getElem_or] at h
      rw [fo_zero_bit k hk] at h ⊢
      revert h; cases x.toBitVec[k] <;> cases y.toBitVec[k] <;> decide
  · rintro ⟨rfl, rfl⟩; decide

private theorem fo_or_ne_l (x y : UInt8) (h : x ≠ 0) : (x ||| y) ≠ 0 :=
  fun h0 => h ((fo_bit_or_eq_zero x y).mp h0).1
private theorem fo_or_ne_r (x y : UInt8) (h : y ≠ 0) : (x ||| y) ≠ 0 :=
  fun h0 => h ((fo_bit_or_eq_zero x y).mp h0).2

private theorem fo_xor_eq_zero (x y : UInt8) : (x ^^^ y) = 0 ↔ x = y := by
  constructor
  · intro h
    have := congrArg (· ^^^ y) h
    simp only [UInt8.xor_assoc, UInt8.xor_self, UInt8.xor_zero, UInt8.zero_xor] at this
    exact this
  · rintro rfl; exact UInt8.xor_self

/-- The final infective mux leaves `r` unchanged whenever its input already is `r`. -/
private theorem fo_final_rej (r a b : UInt8) :
    (((r &&& ~~~a) ||| (r &&& a)) &&& ~~~b) ||| (r &&& b) = r := by
  apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
  simp only [UInt8.toBitVec_or, UInt8.toBitVec_and, UInt8.toBitVec_not,
    BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_not]
  cases r.toBitVec[k] <;> cases a.toBitVec[k] <;> cases b.toBitVec[k] <;> rfl

private theorem fo_split (r b : UInt8) : (r &&& ~~~b) ||| (r &&& b) = r := by
  apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
  simp only [UInt8.toBitVec_or, UInt8.toBitVec_and, UInt8.toBitVec_not,
    BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_not]
  cases r.toBitVec[k] <;> cases b.toBitVec[k] <;> rfl

/-- With the first mask `0xFF` the final infective mux outputs `r`. -/
private theorem fo_final_fm (o r b : UInt8) :
    (((o &&& ~~~(255 : UInt8)) ||| (r &&& 255)) &&& ~~~b) ||| (r &&& b) = r := by
  rw [fo_not_255, u8_and_0, u8_and_255, UInt8.zero_or, fo_split]

/-- With the second mask `0xFF` the final infective mux outputs `r`. -/
private theorem fo_final_fm2 (o r a : UInt8) :
    (((o &&& ~~~a) ||| (r &&& a)) &&& ~~~(255 : UInt8)) ||| (r &&& 255) = r := by
  rw [fo_not_255, u8_and_0, u8_and_255, UInt8.zero_or]

/-- With both masks `0x00` the final infective mux is the identity. -/
private theorem fo_final_00 (o r : UInt8) :
    (((o &&& ~~~(0 : UInt8)) ||| (r &&& 0)) &&& ~~~(0 : UInt8)) ||| (r &&& 0) = o := by
  rw [fo_not_0, u8_and_0, u8_and_255, u8_or_0, u8_and_255, u8_or_0]

private theorem fo_mux_0 (o r : UInt8) : (o &&& 0) ||| (r &&& ~~~(0 : UInt8)) = r := by
  rw [fo_not_0, u8_and_0, u8_and_255, UInt8.zero_or]
private theorem fo_mux_255 (o r : UInt8) : (o &&& 255) ||| (r &&& ~~~(255 : UInt8)) = o := by
  rw [fo_not_255, u8_and_0, u8_and_255, u8_or_0]

private theorem foMap32_spec (f : UInt8 → UInt8 → UInt8) (a b : Array UInt8) (i : Nat)
    (out : Array UInt8) (hi : out.size = i) (hle : i ≤ 32) :
    (foMap32 f a b i out).size = 32 ∧ ∀ j, (foMap32 f a b i out).getD j 0 =
      if j < i then out.getD j 0 else if j < 32 then f (a.getD j 0) (b.getD j 0) else 0 := by
  unfold foMap32
  split
  · rename_i h
    have ih := foMap32_spec f a b (i + 1) (out.push (f (a.getD i 0) (b.getD i 0)))
      (by simp [hi]) (by omega)
    refine ⟨ih.1, fun j => ?_⟩
    rw [ih.2 j, cm_getD_push, hi]
    by_cases h1 : j < i
    · have : j < i + 1 := by omega
      simp [h1, this]
    · by_cases h2 : j = i
      · subst h2; simp [h]
      · have : ¬ j < i + 1 := by omega
        simp [h1, this]
  · rename_i h
    have hi32 : i = 32 := by omega
    refine ⟨by omega, fun j => ?_⟩
    by_cases h1 : j < i
    · simp [h1]
    · have h2 : ¬ j < 32 := by omega
      simp only [h1, h2, ite_false]
      unfold Array.getD; rw [dite_eq_right (by intro h3; omega)]
termination_by 32 - i

private theorem foMap32_size (f : UInt8 → UInt8 → UInt8) (a b : Array UInt8) :
    (foMap32 f a b 0 #[]).size = 32 :=
  (foMap32_spec f a b 0 #[] rfl (by omega)).1

private theorem foMap32_getD (f : UInt8 → UInt8 → UInt8) (a b : Array UInt8) (j : Nat) :
    (foMap32 f a b 0 #[]).getD j 0 = if j < 32 then f (a.getD j 0) (b.getD j 0) else 0 := by
  rw [(foMap32_spec f a b 0 #[] rfl (by omega)).2 j]; simp

private theorem foMap32_at (f : UInt8 → UInt8 → UInt8) (a b : Array UInt8) (j : Nat)
    (hj : j < 32) : (foMap32 f a b 0 #[]).getD j 0 = f (a.getD j 0) (b.getD j 0) := by
  rw [foMap32_getD]; simp [hj]

private theorem foDiff32_zero_iff (a b : Array UInt8) (i : Nat) (d : UInt8) :
    foDiff32 a b i d = 0 ↔ d = 0 ∧ ∀ j, i ≤ j → j < 32 → a.getD j 0 = b.getD j 0 := by
  unfold foDiff32
  split
  · rename_i h
    rw [foDiff32_zero_iff a b (i + 1), fo_bit_or_eq_zero, fo_xor_eq_zero]
    constructor
    · rintro ⟨⟨hd, hi⟩, hrest⟩
      refine ⟨hd, fun j hj1 hj2 => ?_⟩
      by_cases heq : j = i
      · subst heq; exact hi
      · exact hrest j (by omega) hj2
    · rintro ⟨hd, hall⟩
      exact ⟨⟨hd, hall i (Nat.le_refl _) h⟩, fun j hj1 hj2 => hall j (by omega) hj2⟩
  · rename_i h
    constructor
    · intro hd; exact ⟨hd, fun j hj1 hj2 => by omega⟩
    · rintro ⟨hd, _⟩; exact hd
termination_by 32 - i

private theorem fo_arr_ext (x y : Array UInt8) (hs : x.size = y.size)
    (h : ∀ j, x.getD j 0 = y.getD j 0) : x = y := by
  apply Array.ext hs
  intro i h1 h2
  have := h i
  simp only [Array.getD, h1, h2, ↓reduceDIte] at this
  exact this

private theorem fo_getD_ge (x : Array UInt8) (j : Nat) (h : x.size ≤ j) : x.getD j 0 = 0 := by
  unfold Array.getD; rw [dite_eq_right (by intro h3; omega)]

/-- The final infective mux applied to `out` and `ssRej` gives `ssRej` when every byte of
`out` that is not already the `ssRej` byte is covered by a byte function `F` that returns
`r`. Stated per byte: `F (out j) (rej j) = rej j`. -/
private theorem fo_res_eq_rej (F : UInt8 → UInt8 → UInt8) (out ssRej : Array UInt8)
    (hrej : ssRej.size = 32) (h : ∀ j, j < 32 → F (out.getD j 0) (ssRej.getD j 0) = ssRej.getD j 0) :
    foMap32 F out ssRej 0 #[] = ssRej := by
  apply fo_arr_ext _ _ (by rw [foMap32_size, hrej])
  intro j
  rw [foMap32_getD]
  split
  · rename_i hj; exact h j hj
  · rename_i hj; rw [fo_getD_ge _ _ (by omega)]

-- ============================================================================
-- `fo_output` lemmas (under any fault injection)
-- ============================================================================
/-- Accept-mux selector `0`: `fo_output` returns `ss_rej`, whatever else is faulted (the reject
mux, the mux check and both masks may be arbitrary). -/
private theorem foOutputF_sel0 (j : FoInj) (ssOk ssRej : Array UInt8) (anyOk nany fm fm2 : UInt8)
    (hrej : ssRej.size = 32) (hsel : j.w .sel anyOk = 0) :
    (foOutputF j ssOk ssRej anyOk nany fm fm2).1 = ssRej := by
  unfold foOutputF
  dsimp only
  simp only [hsel]
  apply fo_res_eq_rej _ _ _ hrej
  intro i hi
  rw [foMap32_at _ _ _ _ hi, fo_mux_0]
  exact fo_final_rej _ _ _

/-- First fault mask `0xFF` (and its post-mux copy not faulted): `(ss_rej, true)`. -/
private theorem foOutputF_fm (j : FoInj) (ssOk ssRej : Array UInt8) (anyOk nany fm2 : UInt8)
    (hrej : ssRej.size = 32) (hP : ∀ x, j.w .fmPost x = x) :
    foOutputF j ssOk ssRej anyOk nany 255 fm2 = (ssRej, true) := by
  unfold foOutputF
  dsimp only
  simp only [hP, fo_255_or]
  refine Prod.ext (fo_res_eq_rej _ _ _ hrej (fun i _ => fo_final_fm _ _ _)) ?_
  rfl

/-- Second fault mask `0xFF` (and its post-mux copy not faulted): `(ss_rej, true)`. -/
private theorem foOutputF_fm2 (j : FoInj) (ssOk ssRej : Array UInt8) (anyOk nany fm : UInt8)
    (hrej : ssRej.size = 32) (hP : ∀ x, j.w .fm2Post x = x) :
    foOutputF j ssOk ssRej anyOk nany fm 255 = (ssRej, true) := by
  unfold foOutputF
  dsimp only
  simp only [hP, fo_255_or]
  refine Prod.ext (fo_res_eq_rej _ _ _ hrej (fun i _ => fo_final_fm2 _ _ _)) ?_
  exact fo_flag_r _

/-- Reject selector `0xFF` with the reject mux, the mux check and at least one post-mux mask
unfaulted: `ss_rej` for every accept selector and every pair of incoming masks. -/
private theorem foOutputF_nsel255 (j : FoInj) (ssOk ssRej : Array UInt8) (anyOk fm fm2 : UInt8)
    (hrej : ssRej.size = 32) (hn : j.w .nsel 255 = 255) (hmux : ∀ b, j.mux b = b)
    (hP : (∀ x, j.w .fmPost x = x) ∨ (∀ x, j.w .fm2Post x = x)) :
    (foOutputF j ssOk ssRej anyOk 255 fm fm2).1 = ssRej := by
  unfold foOutputF
  dsimp only
  simp only [hn, hmux]
  generalize j.w .sel anyOk = s
  have houtB : ∀ i, i < 32 →
      (foMap32 (fun r o => (r &&& 255) ||| (o &&& ~~~(255 : UInt8))) ssRej ssOk 0 #[]).getD i 0 =
        ssRej.getD i 0 := by
    intro i hi; rw [foMap32_at _ _ _ _ hi, fo_mux_255]
  by_cases hd : foDiff32 (foMap32 (fun o r => (o &&& s) ||| (r &&& ~~~s)) ssOk ssRej 0 #[])
      (foMap32 (fun r o => (r &&& 255) ||| (o &&& ~~~(255 : UInt8))) ssRej ssOk 0 #[]) 0 0 = 0
  · have heq := ((foDiff32_zero_iff _ _ 0 0).mp hd).2
    apply fo_res_eq_rej _ _ _ hrej
    intro i hi
    rw [heq i (Nat.zero_le _) hi, houtB i hi]
    exact fo_final_rej _ _ _
  · rw [beq_false_of_ne hd, Bool.not_false, fo_sub_true, fo_or_255, fo_or_255]
    apply fo_res_eq_rej _ _ _ hrej
    intro i _
    rcases hP with hP | hP
    · rw [hP]; exact fo_final_fm _ _ _
    · rw [hP]; exact fo_final_fm2 _ _ _

/-- The two muxes disagree (mux check, both post-mux masks unfaulted): `(ss_rej, true)`. -/
private theorem foOutputF_mux_bad (j : FoInj) (ssOk ssRej : Array UInt8) (anyOk nany fm fm2 : UInt8)
    (hrej : ssRej.size = 32) (hmux : ∀ b, j.mux b = b) (hP : ∀ x, j.w .fmPost x = x)
    (hd : foDiff32
      (foMap32 (fun o r => (o &&& j.w .sel anyOk) ||| (r &&& ~~~(j.w .sel anyOk))) ssOk ssRej 0 #[])
      (foMap32 (fun r o => (r &&& j.w .nsel nany) ||| (o &&& ~~~(j.w .nsel nany))) ssRej ssOk 0 #[])
      0 0 ≠ 0) :
    foOutputF j ssOk ssRej anyOk nany fm fm2 = (ssRej, true) := by
  unfold foOutputF
  dsimp only
  simp only [hmux, hP]
  rw [beq_false_of_ne hd, Bool.not_false, fo_sub_true, fo_or_255]
  refine Prod.ext (fo_res_eq_rej _ _ _ hrej (fun i _ => fo_final_fm _ _ _)) ?_
  exact fo_flag_l _

-- ============================================================================
-- `fo_decide` lemmas for an honest reject (`pre_i & fo_i = 0` for both branches)
-- ============================================================================
/-- The accept selector stays `0` when no wire of its cone is faulted. -/
private theorem foDecideF_any0 (j : FoInj) (p1 p2 q1 q2 f1 g1 f2 g2 : UInt8)
    (c1 c2 c3 c4 n : USize) (tok : UInt8)
    (h1 : ∀ x, j.w .pre1a x = x) (h2 : ∀ x, j.w .pre2a x = x) (h3 : ∀ x, j.w .fo1 x = x)
    (h4 : ∀ x, j.w .fo2 x = x) (h5 : ∀ x, j.w .ok1 x = x) (h6 : ∀ x, j.w .ok2 x = x)
    (h7 : ∀ x, j.w .anyOk x = x) (hrej : (p1 &&& f1) ||| (p2 &&& f2) = 0) :
    (foDecideF j p1 p2 q1 q2 f1 g1 f2 g2 c1 c2 c3 c4 n tok).2.1 = 0 := by
  unfold foDecideF
  dsimp only
  simp only [h1, h2, h3, h4, h5, h6, h7]
  exact hrej

/-- The reject selector stays `0xFF` when no wire of its cone is faulted. -/
private theorem foDecideF_nany255 (j : FoInj) (a1 a2 p1 p2 b1 f1 b2 f2 : UInt8)
    (c1 c2 c3 c4 n : USize) (tok : UInt8)
    (h1 : ∀ x, j.w .pre1b x = x) (h2 : ∀ x, j.w .pre2b x = x) (h3 : ∀ x, j.w .fo1b x = x)
    (h4 : ∀ x, j.w .fo2b x = x) (h5 : ∀ x, j.w .nok1 x = x) (h6 : ∀ x, j.w .nok2 x = x)
    (h7 : ∀ x, j.w .nany x = x) (hrej : (p1 &&& f1) ||| (p2 &&& f2) = 0) :
    (foDecideF j a1 a2 p1 p2 b1 f1 b2 f2 c1 c2 c3 c4 n tok).2.2.1 = 255 := by
  have hz := (fo_bit_or_eq_zero _ _).mp hrej
  unfold foDecideF
  dsimp only
  simp only [h1, h2, h3, h4, h5, h6, h7, hz.1, hz.2, fo_not_0]
  decide

/-- Honest reject selector and unfaulted syndrome, fault word and first mask: a nonzero
accept selector forces the first fault mask to `0xFF` (the selectors are no longer
complementary). Holds for any faults on the accept cone, the counters, `dup_diff`,
`cnt_bad` and `fault_mask2`. -/
private theorem foDecideF_any_fm (j : FoInj) (a1 a2 p1 p2 b1 f1 b2 f2 : UInt8)
    (c1 c2 c3 c4 n : USize) (tok : UInt8)
    (h1 : ∀ x, j.w .pre1b x = x) (h2 : ∀ x, j.w .pre2b x = x) (h3 : ∀ x, j.w .fo1b x = x)
    (h4 : ∀ x, j.w .fo2b x = x) (h5 : ∀ x, j.w .nok1 x = x) (h6 : ∀ x, j.w .nok2 x = x)
    (h7 : ∀ x, j.w .nany x = x) (hs : ∀ x, j.w .syn x = x) (hf : ∀ x, j.w .fault x = x)
    (hm : ∀ x, j.w .fm x = x) (hrej : (p1 &&& f1) ||| (p2 &&& f2) = 0) :
    (foDecideF j a1 a2 p1 p2 b1 f1 b2 f2 c1 c2 c3 c4 n tok).2.1 = 0 ∨
    (foDecideF j a1 a2 p1 p2 b1 f1 b2 f2 c1 c2 c3 c4 n tok).2.2.2.1 = 255 := by
  have hz := (fo_bit_or_eq_zero _ _).mp hrej
  unfold foDecideF
  dsimp only
  simp only [h1, h2, h3, h4, h5, h6, h7, hs, hf, hm, hz.1, hz.2, fo_not_0]
  rw [show ((255 : UInt8) &&& 255) = 255 from rfl, fo_not_xor_255]
  generalize j.w .anyOk (j.w .ok1 (j.w .pre1a a1 &&& j.w .fo1 b1) |||
    j.w .ok2 (j.w .pre2a a2 &&& j.w .fo2 b2)) = A
  by_cases hA : A = 0
  · exact Or.inl hA
  · exact Or.inr (fo_zm_ne _ (fo_or_ne_l _ _ (fo_or_ne_l _ _ (fo_or_ne_l _ _ hA))))

/-- Same with the second fault mask: a nonzero accept selector forces `fault_mask2 = 0xFF`
when the reject cone, the syndrome and `fault_mask2` are unfaulted. -/
private theorem foDecideF_any_fm2 (j : FoInj) (a1 a2 p1 p2 b1 f1 b2 f2 : UInt8)
    (c1 c2 c3 c4 n : USize) (tok : UInt8)
    (h1 : ∀ x, j.w .pre1b x = x) (h2 : ∀ x, j.w .pre2b x = x) (h3 : ∀ x, j.w .fo1b x = x)
    (h4 : ∀ x, j.w .fo2b x = x) (h5 : ∀ x, j.w .nok1 x = x) (h6 : ∀ x, j.w .nok2 x = x)
    (h7 : ∀ x, j.w .nany x = x) (hs : ∀ x, j.w .syn x = x) (hm : ∀ x, j.w .fm2 x = x)
    (hrej : (p1 &&& f1) ||| (p2 &&& f2) = 0) :
    (foDecideF j a1 a2 p1 p2 b1 f1 b2 f2 c1 c2 c3 c4 n tok).2.1 = 0 ∨
    (foDecideF j a1 a2 p1 p2 b1 f1 b2 f2 c1 c2 c3 c4 n tok).2.2.2.2 = 255 := by
  have hz := (fo_bit_or_eq_zero _ _).mp hrej
  unfold foDecideF
  dsimp only
  simp only [h1, h2, h3, h4, h5, h6, h7, hs, hm, hz.1, hz.2, fo_not_0]
  rw [show ((255 : UInt8) &&& 255) = 255 from rfl, fo_not_xor_255]
  generalize j.w .anyOk (j.w .ok1 (j.w .pre1a a1 &&& j.w .fo1 b1) |||
    j.w .ok2 (j.w .pre2a a2 &&& j.w .fo2 b2)) = A
  by_cases hA : A = 0
  · exact Or.inl hA
  · right; rw [fo_zm_ne _ hA, fo_255_or, fo_255_or, fo_255_or]

-- ============================================================================
-- Single-fault bookkeeping
-- ============================================================================
/-- The accept-selector cone: every wire that `any_ok` depends on. -/
def FoWire.inAnyCone : FoWire → Bool
  | .pre1a | .pre2a | .fo1 | .fo2 | .ok1 | .ok2 | .anyOk => true
  | _ => false

/-- The reject-selector cone: every wire that `nany` depends on. -/
def FoWire.inNanyCone : FoWire → Bool
  | .pre1b | .pre2b | .fo1b | .fo2b | .nok1 | .nok2 | .nany => true
  | _ => false

private theorem fo_ne_of_pred (P : FoWire → Bool) (L l : FoWire) (hL : P L = true)
    (hl : P l = false) : l ≠ L := by
  intro h; subst h; rw [hl] at hL; exact absurd hL (by decide)

private theorem fo_wire_ne (L l : FoWire) (g : UInt8 → UInt8) (h : l ≠ L) (x : UInt8) :
    (FoFault.wire L g).inj.w l x = x := by
  simp [FoFault.inj, h]

private theorem fo_wire_clean (L : FoWire) (g : UInt8 → UInt8) (P : FoWire → Bool)
    (hL : P L = false) : ∀ l, P l = true → ∀ x, (FoFault.wire L g).inj.w l x = x := by
  intro l hl x
  exact fo_wire_ne L l g (Ne.symm (fo_ne_of_pred P l L hl hL)) x

private theorem foDecideF_any0' (j : FoInj) (p1 p2 q1 q2 f1 g1 f2 g2 : UInt8)
    (c1 c2 c3 c4 n : USize) (tok : UInt8)
    (hc : ∀ l, l.inAnyCone = true → ∀ x, j.w l x = x) (hrej : (p1 &&& f1) ||| (p2 &&& f2) = 0) :
    (foDecideF j p1 p2 q1 q2 f1 g1 f2 g2 c1 c2 c3 c4 n tok).2.1 = 0 :=
  foDecideF_any0 j p1 p2 q1 q2 f1 g1 f2 g2 c1 c2 c3 c4 n tok (hc .pre1a rfl) (hc .pre2a rfl)
    (hc .fo1 rfl) (hc .fo2 rfl) (hc .ok1 rfl) (hc .ok2 rfl) (hc .anyOk rfl) hrej

private theorem foDecideF_nany255' (j : FoInj) (a1 a2 p1 p2 b1 f1 b2 f2 : UInt8)
    (c1 c2 c3 c4 n : USize) (tok : UInt8)
    (hc : ∀ l, l.inNanyCone = true → ∀ x, j.w l x = x) (hrej : (p1 &&& f1) ||| (p2 &&& f2) = 0) :
    (foDecideF j a1 a2 p1 p2 b1 f1 b2 f2 c1 c2 c3 c4 n tok).2.2.1 = 255 :=
  foDecideF_nany255 j a1 a2 p1 p2 b1 f1 b2 f2 c1 c2 c3 c4 n tok (hc .pre1b rfl) (hc .pre2b rfl)
    (hc .fo1b rfl) (hc .fo2b rfl) (hc .nok1 rfl) (hc .nok2 rfl) (hc .nany rfl) hrej

-- ============================================================================
-- Main results of the FO decision combinator
-- ============================================================================
/-- **The exported functions are the fault model under the `CoreFaults` hooks.** -/
theorem foCombine_eq_model (pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b : UInt8)
    (c1a c1b c2a c2b n : USize) (tokBad : UInt8) (ssOk ssRej : Array UInt8)
    (fB pB aF sF : Bool) :
    foCombine pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b c1a c1b c2a c2b n tokBad ssOk ssRej
      fB pB aF sF =
    foCombineF (FoInj.hooks fB pB aF sF) pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b
      c1a c1b c2a c2b n tokBad ssOk ssRej := by
  cases fB <;> cases pB <;> cases aF <;> cases sF <;> rfl

/-- **Single-fault safety of the reject decision.** If the honest decision is reject
(`(pre1 & fo1) | (pre2 & fo2) = 0`, the two copies of every duplicated input agree), then
ANY single fault -- an arbitrary function applied to one of the 24 wires (inputs, both
copies of every duplicated signal, `ok1`, `ok2`, `any_ok`, `nok1`, `nok2`, `nany`, `cnt_bad`,
`dup_diff`, the syndrome, the fault word, both fault masks before and after the mux check,
`sel`, `nsel`), to one of the five counters, or to the mux-check bit -- leaves the output at
`ss_rej`. The counters, `n` and `tok_bad` are arbitrary. -/
theorem foCombineF_single_fault_rejects (f : FoFault) (p1 p2 f1 f2 : UInt8)
    (c1a c1b c2a c2b n : USize) (tok : UInt8) (ssOk ssRej : Array UInt8)
    (hreject : (p1 &&& f1) ||| (p2 &&& f2) = 0) (hrej : ssRej.size = 32) :
    (foCombineF f.inj p1 p2 p1 p2 f1 f1 f2 f2 c1a c1b c2a c2b n tok ssOk ssRej).1 = ssRej := by
  unfold foCombineF
  dsimp only
  cases f with
  | wire L g =>
    by_cases hA : L.inAnyCone = true
    · rcases foDecideF_any_fm (FoFault.wire L g).inj p1 p2 p1 p2 f1 f1 f2 f2 c1a c1b c2a c2b n tok
        (fo_wire_ne L .pre1b g (fo_ne_of_pred _ _ _ hA rfl))
        (fo_wire_ne L .pre2b g (fo_ne_of_pred _ _ _ hA rfl))
        (fo_wire_ne L .fo1b g (fo_ne_of_pred _ _ _ hA rfl))
        (fo_wire_ne L .fo2b g (fo_ne_of_pred _ _ _ hA rfl))
        (fo_wire_ne L .nok1 g (fo_ne_of_pred _ _ _ hA rfl))
        (fo_wire_ne L .nok2 g (fo_ne_of_pred _ _ _ hA rfl))
        (fo_wire_ne L .nany g (fo_ne_of_pred _ _ _ hA rfl))
        (fo_wire_ne L .syn g (fo_ne_of_pred _ _ _ hA rfl))
        (fo_wire_ne L .fault g (fo_ne_of_pred _ _ _ hA rfl))
        (fo_wire_ne L .fm g (fo_ne_of_pred _ _ _ hA rfl)) hreject with h | h
      · rw [h]
        exact foOutputF_sel0 _ _ _ _ _ _ _ hrej
          (fo_wire_ne L .sel g (fo_ne_of_pred _ _ _ hA rfl) 0)
      · rw [h, foOutputF_fm _ _ _ _ _ _ hrej (fo_wire_ne L .fmPost g (fo_ne_of_pred _ _ _ hA rfl))]
    · have hA' : L.inAnyCone = false := by simpa using hA
      rw [foDecideF_any0' _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (fo_wire_clean L g _ hA') hreject]
      by_cases hS : L = .sel
      · subst hS
        rw [foDecideF_nany255' _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (fo_wire_clean _ g _ rfl) hreject]
        exact foOutputF_nsel255 _ _ _ _ _ _ hrej (fo_wire_ne _ _ g (by decide) 255)
          (fun _ => rfl) (Or.inl (fo_wire_ne _ _ g (by decide)))
      · exact foOutputF_sel0 _ _ _ _ _ _ _ hrej (fo_wire_ne L .sel g (Ne.symm hS) 0)
  | ctr L g =>
    rw [foDecideF_any0' _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (fun _ _ _ => rfl) hreject]
    exact foOutputF_sel0 _ _ _ _ _ _ _ hrej rfl
  | mux g =>
    rw [foDecideF_any0' _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (fun _ _ _ => rfl) hreject]
    exact foOutputF_sel0 _ _ _ _ _ _ _ hrej rfl

/-- `fo_output` as the fault model with only the `sel_flip` hook. -/
private theorem foOutput_eq_F (ssOk ssRej : Array UInt8) (a b c d : UInt8) (s : Bool) :
    foOutput ssOk ssRej a b c d s = foOutputF (FoInj.hooks false false false s) ssOk ssRej a b c d := by
  cases s <;> rfl

/-- Honest `fo_decide`: masks in, no fault, counters equal to `n`, `tok_bad = 0`. -/
private theorem foDecide_honest (p1 p2 f1 f2 : UInt8) (n : USize)
    (hp1 : p1 = 0 ∨ p1 = 255) (hp2 : p2 = 0 ∨ p2 = 255)
    (hf1 : f1 = 0 ∨ f1 = 255) (hf2 : f2 = 0 ∨ f2 = 255) :
    foDecide p1 p2 p1 p2 f1 f1 f2 f2 n n n n n 0 false false false =
      (p1 &&& f1, (p1 &&& f1) ||| (p2 &&& f2), ~~~((p1 &&& f1) ||| (p2 &&& f2)), 0, 0) := by
  unfold foDecide
  simp only [bne_self_eq_false, Bool.or_false, Bool.false_eq_true, ite_false]
  rcases hp1 with rfl | rfl <;> rcases hp2 with rfl | rfl <;>
    rcases hf1 with rfl | rfl <;> rcases hf2 with rfl | rfl <;> decide

/-- Honest `fo_output`: accept selector `a` (a mask), reject selector `~a`, masks `0`. -/
private theorem foOutput_honest (a : UInt8) (ssOk ssRej : Array UInt8) (ha : a = 0 ∨ a = 255)
    (hok : ssOk.size = 32) (hrej : ssRej.size = 32) :
    foOutput ssOk ssRej a (~~~a) 0 0 false = (if a = 255 then ssOk else ssRej, false) := by
  unfold foOutput
  dsimp only
  simp only [Bool.false_eq_true, ite_false]
  -- both muxes agree, so the masks stay 0 and the final mux is the identity
  have key : ∀ (o r : UInt8), (a = 255 → (o &&& a) ||| (r &&& ~~~a) = o) ∧
      (a = 0 → (o &&& a) ||| (r &&& ~~~a) = r) ∧
      ((r &&& ~~~a) ||| (o &&& ~~~~~~a)) = (o &&& a) ||| (r &&& ~~~a) := by
    intro o r
    rcases ha with rfl | rfl
    · refine ⟨fun h => absurd h (by decide), fun _ => fo_mux_0 o r, ?_⟩
      simp only [fo_not_0, fo_not_255, u8_and_255, u8_and_0, u8_or_0, UInt8.zero_or]
    · refine ⟨fun _ => fo_mux_255 o r, fun h => absurd h (by decide), ?_⟩
      simp only [fo_not_0, fo_not_255, u8_and_255, u8_and_0, u8_or_0, UInt8.zero_or]
  have hd : foDiff32 (foMap32 (fun o r => (o &&& a) ||| (r &&& ~~~a)) ssOk ssRej 0 #[])
      (foMap32 (fun r o => (r &&& ~~~a) ||| (o &&& ~~~~~~a)) ssRej ssOk 0 #[]) 0 0 = 0 := by
    refine (foDiff32_zero_iff _ _ 0 0).mpr ⟨rfl, fun i _ hi => ?_⟩
    rw [foMap32_at _ _ _ _ hi, foMap32_at _ _ _ _ hi, (key _ _).2.2]
  rw [show (foDiff32 (foMap32 (fun o r => (o &&& a) ||| (r &&& ~~~a)) ssOk ssRej 0 #[])
      (foMap32 (fun r o => (r &&& ~~~a) ||| (o &&& ~~~~~~a)) ssRej ssOk 0 #[]) 0 0 == 0) = true
      from beq_iff_eq.mpr hd]
  simp only [Bool.not_true, fo_sub_false, u8_or_0]
  refine Prod.ext ?_ rfl
  dsimp only
  apply fo_arr_ext _ _ (by rw [foMap32_size]; split <;> omega)
  intro i
  rw [foMap32_getD]
  split
  · rename_i hi
    rw [fo_final_00, foMap32_at _ _ _ _ hi]
    split
    · rename_i h; exact (key _ _).1 h
    · rename_i h
      have h0 : a = 0 := by rcases ha with h' | h'; exact h'; exact absurd h' h
      exact (key _ _).2.1 h0
  · rename_i hi
    split <;> (rw [fo_getD_ge _ _ (by omega)])

/-- **Correctness of the FO decision.** Masks in (`0x00`/`0xFF`), duplicated copies equal,
every check loop ran `n` times, `tok_bad = 0`, no fault: the output is `ss_ok` iff
`(pre1 ∧ fo1) ∨ (pre2 ∧ fo2)`, otherwise `ss_rej`, and no fault is reported. -/
theorem foCombine_correct (p1 p2 f1 f2 : UInt8) (n : USize) (ssOk ssRej : Array UInt8)
    (hp1 : p1 = 0 ∨ p1 = 255) (hp2 : p2 = 0 ∨ p2 = 255)
    (hf1 : f1 = 0 ∨ f1 = 255) (hf2 : f2 = 0 ∨ f2 = 255)
    (hok : ssOk.size = 32) (hrej : ssRej.size = 32) :
    foCombine p1 p2 p1 p2 f1 f1 f2 f2 n n n n n 0 ssOk ssRej false false false false =
      (if (p1 = 255 ∧ f1 = 255) ∨ (p2 = 255 ∧ f2 = 255) then ssOk else ssRej, false) := by
  unfold foCombine
  rw [foDecide_honest p1 p2 f1 f2 n hp1 hp2 hf1 hf2]
  dsimp only
  have hmask : ((p1 &&& f1) ||| (p2 &&& f2)) = 0 ∨ ((p1 &&& f1) ||| (p2 &&& f2)) = 255 := by
    rcases hp1 with rfl | rfl <;> rcases hp2 with rfl | rfl <;>
      rcases hf1 with rfl | rfl <;> rcases hf2 with rfl | rfl <;> decide
  rw [foOutput_honest _ ssOk ssRej hmask hok hrej]
  have hiff : ((p1 &&& f1) ||| (p2 &&& f2)) = 255 ↔ ((p1 = 255 ∧ f1 = 255) ∨ (p2 = 255 ∧ f2 = 255)) := by
    rcases hp1 with rfl | rfl <;> rcases hp2 with rfl | rfl <;>
      rcases hf1 with rfl | rfl <;> rcases hf2 with rfl | rfl <;> decide
  by_cases h : (p1 = 255 ∧ f1 = 255) ∨ (p2 = 255 ∧ f2 = 255)
  · simp only [h, hiff.mpr h, ite_true]
  · have h2 : ¬ ((p1 &&& f1) ||| (p2 &&& f2)) = 255 := fun h' => h (hiff.mp h')
    simp only [h, h2, ite_false]

private theorem foDecideF_tok_fm (j : FoInj) (a1 a2 q1 q2 b1 g1 b2 g2 : UInt8)
    (c1 c2 c3 c4 n : USize) (tok : UInt8) (htok : tok ≠ 0)
    (hf : ∀ x, j.w .fault x = x) (hm : ∀ x, j.w .fm x = x) :
    (foDecideF j a1 a2 q1 q2 b1 g1 b2 g2 c1 c2 c3 c4 n tok).2.2.2.1 = 255 := by
  unfold foDecideF
  dsimp only
  rw [hm, hf]
  exact fo_zm_ne _ (fo_or_ne_r _ _ htok)

private theorem foDecideF_tok_fm2 (j : FoInj) (a1 a2 q1 q2 b1 g1 b2 g2 : UInt8)
    (c1 c2 c3 c4 n : USize) (tok : UInt8) (htok : tok ≠ 0) (hm : ∀ x, j.w .fm2 x = x) :
    (foDecideF j a1 a2 q1 q2 b1 g1 b2 g2 c1 c2 c3 c4 n tok).2.2.2.2 = 255 := by
  unfold foDecideF
  dsimp only
  rw [hm, fo_zm_ne _ htok, fo_or_255]

/-- **`tok_bad ≠ 0` always rejects.** For ANY inputs (no honesty assumed) and any faults that
leave one of the two mask paths intact -- `fault`, `fault_mask`, its post-mux copy, or
`fault_mask2` and its post-mux copy -- the output is `ss_rej` and a fault is reported. -/
theorem foCombineF_tokBad_rejects (j : FoInj) (pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b : UInt8)
    (c1a c1b c2a c2b n : USize) (tok : UInt8) (ssOk ssRej : Array UInt8)
    (hpath : ((∀ x, j.w .fault x = x) ∧ (∀ x, j.w .fm x = x) ∧ (∀ x, j.w .fmPost x = x)) ∨
      ((∀ x, j.w .fm2 x = x) ∧ (∀ x, j.w .fm2Post x = x)))
    (htok : tok ≠ 0) (hrej : ssRej.size = 32) :
    foCombineF j pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b c1a c1b c2a c2b n tok ssOk ssRej =
      (ssRej, true) := by
  unfold foCombineF
  dsimp only
  rcases hpath with ⟨hf, hm, hP⟩ | ⟨hm, hP⟩
  · rw [foDecideF_tok_fm j _ _ _ _ _ _ _ _ _ _ _ _ _ tok htok hf hm]
    exact foOutputF_fm _ _ _ _ _ _ hrej hP
  · rw [foDecideF_tok_fm2 j _ _ _ _ _ _ _ _ _ _ _ _ _ tok htok hm]
    exact foOutputF_fm2 _ _ _ _ _ _ hrej hP

/-- **`tok_bad ≠ 0` always rejects (exported functions).** Any inputs, any `CoreFaults`
hooks: `(ss_rej, true)`. -/
theorem foCombine_tokBad_rejects (pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b : UInt8)
    (c1a c1b c2a c2b n : USize) (tok : UInt8) (ssOk ssRej : Array UInt8) (fB pB aF sF : Bool)
    (htok : tok ≠ 0) (hrej : ssRej.size = 32) :
    foCombine pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b c1a c1b c2a c2b n tok ssOk ssRej
      fB pB aF sF = (ssRej, true) := by
  rw [foCombine_eq_model]
  exact foCombineF_tokBad_rejects _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    (Or.inl ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩) htok hrej

/-- **`tok_bad ≠ 0` rejects under any single fault.** -/
theorem foCombineF_tokBad_single_fault_rejects (f : FoFault)
    (pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b : UInt8) (c1a c1b c2a c2b n : USize) (tok : UInt8)
    (ssOk ssRej : Array UInt8) (htok : tok ≠ 0) (hrej : ssRej.size = 32) :
    foCombineF f.inj pre1a pre2a pre1b pre2b fo1 fo1b fo2 fo2b c1a c1b c2a c2b n tok ssOk ssRej =
      (ssRej, true) := by
  apply foCombineF_tokBad_rejects _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ htok hrej
  cases f with
  | wire L g =>
    by_cases h : L = .fault ∨ L = .fm ∨ L = .fmPost
    · right
      refine ⟨fo_wire_ne L .fm2 g ?_, fo_wire_ne L .fm2Post g ?_⟩ <;>
        (rcases h with rfl | rfl | rfl <;> decide)
    · left
      refine ⟨fo_wire_ne L .fault g ?_, fo_wire_ne L .fm g ?_, fo_wire_ne L .fmPost g ?_⟩ <;>
        (intro h'; exact h (by simp [← h']))
  | ctr L g => exact Or.inl ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩
  | mux g => exact Or.inl ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩

private theorem fo_anyCone_selCone (l : FoWire) (h : l.inAnyCone = true) : l.inSelCone = true := by
  revert h; cases l <;> decide

/-- **Faults outside the selector cone never release `ss_ok`.** Honest reject on the
accept-path inputs (`(pre1a & fo1) | (pre2a & fo2) = 0`): any number of simultaneous faults,
each an arbitrary function, on every wire outside the selector cone (`pre1a`, `pre2a`, `fo1`,
`fo2`, `ok1`, `ok2`, `any_ok`, `sel`), on every counter and on the mux-check bit, with arbitrary
reject-path copies, counters, `n` and `tok_bad`, still give `ss_rej`. -/
theorem foCombineF_offcone_faults_reject (j : FoInj) (p1 p2 q1 q2 f1 g1 f2 g2 : UInt8)
    (c1a c1b c2a c2b n : USize) (tok : UInt8) (ssOk ssRej : Array UInt8)
    (hcone : ∀ l, l.inSelCone = true → ∀ x, j.w l x = x)
    (hreject : (p1 &&& f1) ||| (p2 &&& f2) = 0) (hrej : ssRej.size = 32) :
    (foCombineF j p1 p2 q1 q2 f1 g1 f2 g2 c1a c1b c2a c2b n tok ssOk ssRej).1 = ssRej := by
  unfold foCombineF
  dsimp only
  rw [foDecideF_any0' j _ _ _ _ _ _ _ _ _ _ _ _ _ _
    (fun l hl => hcone l (fo_anyCone_selCone l hl)) hreject]
  exact foOutputF_sel0 _ _ _ _ _ _ _ hrej (hcone .sel rfl 0)

/-- Two simultaneous faults: an arbitrary function on wire `l1` and another on wire `l2`. -/
def FoInj.two (l1 : FoWire) (g1 : UInt8 → UInt8) (l2 : FoWire) (g2 : UInt8 → UInt8) : FoInj :=
  ⟨fun l => if l = l1 then g1 else if l = l2 then g2 else id, fun _ => id, id⟩

private theorem fo_two_ne (l1 l2 l : FoWire) (g1 g2 : UInt8 → UInt8) (h1 : l ≠ l1) (h2 : l ≠ l2)
    (x : UInt8) : (FoInj.two l1 g1 l2 g2).w l x = x := by
  simp [FoInj.two, h1, h2]

/-- **A selector fault together with a fault on one fault mask never releases `ss_ok`.**
Honest reject; one arbitrary fault on a wire of the selector cone (`pre1a`, `pre2a`, `fo1`,
`fo2`, `ok1`, `ok2`, `any_ok`, `sel`) and a second arbitrary fault (for example forcing it to
`0`) on any one of the four fault masks (`fault_mask`, `fault_mask2`, before or after the
mux check): the output is `ss_rej`. This is what the second mask is for. -/
theorem foCombineF_cone_and_mask_faults_reject (l1 l2 : FoWire) (g1 g2 : UInt8 → UInt8)
    (h1 : l1.inSelCone = true) (h2 : l2.isMask = true) (p1 p2 f1 f2 : UInt8)
    (c1a c1b c2a c2b n : USize) (tok : UInt8) (ssOk ssRej : Array UInt8)
    (hreject : (p1 &&& f1) ||| (p2 &&& f2) = 0) (hrej : ssRej.size = 32) :
    (foCombineF (FoInj.two l1 g1 l2 g2) p1 p2 p1 p2 f1 f1 f2 f2 c1a c1b c2a c2b n tok ssOk
      ssRej).1 = ssRej := by
  unfold foCombineF
  dsimp only
  have hm2 : ∀ l, l.isMask = false → l ≠ l2 := fun l hl => fo_ne_of_pred _ _ _ h2 hl
  by_cases hs : l1 = .sel
  · subst hs
    have hcA : ∀ l, l.inAnyCone = true → ∀ x, (FoInj.two .sel g1 l2 g2).w l x = x :=
      fun l hl => fo_two_ne _ _ _ _ _ (by intro h; subst h; exact absurd hl (by decide))
        (hm2 l (by revert hl; cases l <;> decide))
    have hcN : ∀ l, l.inNanyCone = true → ∀ x, (FoInj.two .sel g1 l2 g2).w l x = x :=
      fun l hl => fo_two_ne _ _ _ _ _ (by intro h; subst h; exact absurd hl (by decide))
        (hm2 l (by revert hl; cases l <;> decide))
    rw [foDecideF_any0' _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hcA hreject,
      foDecideF_nany255' _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hcN hreject]
    refine foOutputF_nsel255 _ _ _ _ _ _ hrej
      (fo_two_ne _ _ _ _ _ (by decide) (hm2 _ rfl) 255) (fun _ => rfl) ?_
    by_cases hP : l2 = .fmPost
    · subst hP; exact Or.inr (fo_two_ne _ _ _ _ _ (by decide) (by decide))
    · exact Or.inl (fo_two_ne _ _ _ _ _ (by decide) (Ne.symm hP))
  · have hA : l1.inAnyCone = true := by revert h1 hs; cases l1 <;> decide
    have ne1 : ∀ l, l.inAnyCone = false → l ≠ l1 := fun l hl => fo_ne_of_pred _ _ _ hA hl
    by_cases hF : l2 = .fm2 ∨ l2 = .fm2Post
    · have ne2 : ∀ l, l = .pre1b ∨ l = .pre2b ∨ l = .fo1b ∨ l = .fo2b ∨ l = .nok1 ∨ l = .nok2 ∨
          l = .nany ∨ l = .syn ∨ l = .fault ∨ l = .fm ∨ l = .sel ∨ l = .fmPost → l ≠ l2 := by
        intro l hl h; subst h
        rcases hF with hF | hF <;> rw [hF] at hl <;> simp at hl
      rcases foDecideF_any_fm (FoInj.two l1 g1 l2 g2) p1 p2 p1 p2 f1 f1 f2 f2 c1a c1b c2a c2b n tok
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp))) hreject with h | h
      · rw [h]
        exact foOutputF_sel0 _ _ _ _ _ _ _ hrej
          (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)) 0)
      · rw [h, foOutputF_fm _ _ _ _ _ _ hrej (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))]
    · have hF' : l2 = .fm ∨ l2 = .fmPost := by revert h2 hF; cases l2 <;> decide
      have ne2 : ∀ l, l = .pre1b ∨ l = .pre2b ∨ l = .fo1b ∨ l = .fo2b ∨ l = .nok1 ∨ l = .nok2 ∨
          l = .nany ∨ l = .syn ∨ l = .fm2 ∨ l = .sel ∨ l = .fm2Post → l ≠ l2 := by
        intro l hl h; subst h
        rcases hF' with hF' | hF' <;> rw [hF'] at hl <;> simp at hl
      rcases foDecideF_any_fm2 (FoInj.two l1 g1 l2 g2) p1 p2 p1 p2 f1 f1 f2 f2 c1a c1b c2a c2b n tok
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))
        (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp))) hreject with h | h
      · rw [h]
        exact foOutputF_sel0 _ _ _ _ _ _ _ hrej
          (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)) 0)
      · rw [h, foOutputF_fm2 _ _ _ _ _ _ hrej (fo_two_ne _ _ _ _ _ (ne1 _ rfl) (ne2 _ (by simp)))]

/-- **Every `CoreFaults` hook of `decaps_core` is detected.** Masks in, duplicated copies equal,
counters `n`, `tok_bad = 0`, accept or reject: each hook alone gives `(ss_rej, true)`.
`fo_a_loop_abort` makes check A of branch 1 run zero rows, so it returns `fo_ok1 = 0xFF` and
counter `0` (`n ≠ 0`); `sel_flip` is detected when `ss_ok` and `ss_rej` differ in some byte
(otherwise the output is `ss_rej` = `ss_ok` anyway). -/
theorem foCombine_hooks_detected (p1 p2 f1 f2 : UInt8) (n : USize) (ssOk ssRej : Array UInt8)
    (hp1 : p1 = 0 ∨ p1 = 255) (hp2 : p2 = 0 ∨ p2 = 255)
    (hf1 : f1 = 0 ∨ f1 = 255) (hf2 : f2 = 0 ∨ f2 = 255) (hrej : ssRej.size = 32) :
    (n ≠ 0 → foCombine p1 p2 p1 p2 255 f1 f2 f2 0 n n n n 0 ssOk ssRej
      false false false false = (ssRej, true)) ∧
    foCombine p1 p2 p1 p2 f1 f1 f2 f2 n n n n n 0 ssOk ssRej true false false false =
      (ssRej, true) ∧
    foCombine p1 p2 p1 p2 f1 f1 f2 f2 n n n n n 0 ssOk ssRej false true false false =
      (ssRej, true) ∧
    foCombine p1 p2 p1 p2 f1 f1 f2 f2 n n n n n 0 ssOk ssRej false false true false =
      (ssRej, true) ∧
    ((∃ i, i < 32 ∧ ssOk.getD i 0 ≠ ssRej.getD i 0) →
      foCombine p1 p2 p1 p2 f1 f1 f2 f2 n n n n n 0 ssOk ssRej false false false true =
        (ssRej, true)) := by
  have hfm : ∀ (a b c d e : UInt8) (s : Bool), foOutput ssOk ssRej a b 255 e s = (ssRej, true) :=
    fun a b c d e s => by rw [foOutput_eq_F]; exact foOutputF_fm _ _ _ _ _ _ hrej (fun _ => rfl)
  refine ⟨fun hn => ?_, ?_, ?_, ?_, fun ⟨i, hi, hne⟩ => ?_⟩
  · unfold foCombine
    have hc : ((0 : USize) != n) = true := bne_iff_ne.mpr (Ne.symm hn)
    have h : (foDecide p1 p2 p1 p2 255 f1 f2 f2 0 n n n n 0 false false false).2.2.2.1 = 255 := by
      unfold foDecide
      simp only [hc, Bool.true_or, Bool.false_eq_true, ite_false, fo_sub_true]
      exact fo_zm_ne _ (fo_or_ne_l _ _ (fo_or_ne_r _ _ (by decide)))
    dsimp only; rw [h]; exact hfm _ _ 0 0 _ _
  · unfold foCombine
    have h : (foDecide p1 p2 p1 p2 f1 f1 f2 f2 n n n n n 0 true false false).2.2.2.1 = 255 := by
      unfold foDecide
      simp only [bne_self_eq_false, Bool.or_false, Bool.false_eq_true, ite_false, ite_true]
      rcases hp1 with rfl | rfl <;> rcases hp2 with rfl | rfl <;>
        rcases hf1 with rfl | rfl <;> rcases hf2 with rfl | rfl <;> decide
    dsimp only; rw [h]; exact hfm _ _ 0 0 _ _
  · unfold foCombine
    have h : (foDecide p1 p2 p1 p2 f1 f1 f2 f2 n n n n n 0 false true false).2.2.2.1 = 255 := by
      unfold foDecide
      simp only [bne_self_eq_false, Bool.or_false, Bool.false_eq_true, ite_false, ite_true]
      rcases hp1 with rfl | rfl <;> rcases hp2 with rfl | rfl <;>
        rcases hf1 with rfl | rfl <;> rcases hf2 with rfl | rfl <;> decide
    dsimp only; rw [h]; exact hfm _ _ 0 0 _ _
  · unfold foCombine
    have h : (foDecide p1 p2 p1 p2 f1 f1 f2 f2 n n n n n 0 false false true).2.2.2.1 = 255 := by
      unfold foDecide
      simp only [bne_self_eq_false, Bool.or_false, Bool.false_eq_true, ite_false, ite_true]
      rcases hp1 with rfl | rfl <;> rcases hp2 with rfl | rfl <;>
        rcases hf1 with rfl | rfl <;> rcases hf2 with rfl | rfl <;> decide
    dsimp only; rw [h]; exact hfm _ _ 0 0 _ _
  · unfold foCombine
    rw [foDecide_honest p1 p2 f1 f2 n hp1 hp2 hf1 hf2]
    dsimp only
    rw [foOutput_eq_F]
    have hmask : ((p1 &&& f1) ||| (p2 &&& f2)) = 0 ∨ ((p1 &&& f1) ||| (p2 &&& f2)) = 255 := by
      rcases hp1 with rfl | rfl <;> rcases hp2 with rfl | rfl <;>
        rcases hf1 with rfl | rfl <;> rcases hf2 with rfl | rfl <;> decide
    generalize ((p1 &&& f1) ||| (p2 &&& f2)) = a at hmask ⊢
    apply foOutputF_mux_bad _ _ _ _ _ _ _ hrej (fun _ => rfl) (fun _ => rfl)
    intro hd
    have heq := ((foDiff32_zero_iff _ _ 0 0).mp hd).2 i (Nat.zero_le _) hi
    rw [foMap32_at _ _ _ _ hi, foMap32_at _ _ _ _ hi] at heq
    show False
    rcases hmask with rfl | rfl
    · change (ssOk.getD i 0 &&& ((0 : UInt8) ^^^ 255)) ||| (ssRej.getD i 0 &&& ~~~((0 : UInt8) ^^^ 255)) =
        (ssRej.getD i 0 &&& ~~~(0 : UInt8)) ||| (ssOk.getD i 0 &&& ~~~~~~(0 : UInt8)) at heq
      rw [show ((0 : UInt8) ^^^ 255) = 255 from rfl, fo_mux_255, fo_not_0, fo_not_255,
        u8_and_255, u8_and_0, u8_or_0] at heq
      exact hne heq
    · change (ssOk.getD i 0 &&& ((255 : UInt8) ^^^ 255)) ||| (ssRej.getD i 0 &&& ~~~((255 : UInt8) ^^^ 255)) =
        (ssRej.getD i 0 &&& ~~~(255 : UInt8)) ||| (ssOk.getD i 0 &&& ~~~~~~(255 : UInt8)) at heq
      rw [show ((255 : UInt8) ^^^ 255) = 0 from rfl, fo_mux_0, fo_not_255, fo_not_0,
        u8_and_0, u8_and_255, UInt8.zero_or] at heq
      exact hne heq.symm


-- ############################################################################
-- Decapsulation composition: kernel flags -> solve -> FO re-encryption check ->
-- FO decision -> output (hashes abstract)
-- ############################################################################
/-- Entry `p` of `Σ_{i<k} x_i M_i` in `GF(2^8)` (XOR of `gfMulSpec` products); `Ms[i]` is `M_i`
as a flat array. -/
def decLin (Ms : Array (Array UInt8)) (x : Array UInt8) : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, p => decLin Ms x k p ^^^ gfMulSpec (x.getD k 0).toNat ((Ms.getD k #[]).getD p 0).toNat

/-- `e_hat = C - Σ_i x_i M_i = C ^ Σ_i x_i M_i` over the `nn` ciphertext entries (Step 5 and the
`e_hat` side of the FO check). -/
def decEhat (C : Array UInt8) (Ms : Array (Array UInt8)) (x : Array UInt8) (K nn : Nat) :
    Array UInt8 :=
  Array.ofFn (n := nn) fun p => ((C.getD p.1 0).toNat ^^^ decLin Ms x K p.1).toUInt8

/-- Check A, inner loop: row `i`, `diff |= e'_{ij} ^ e_hat_{ij}`. -/
private def decRowA (eh ep : Array UInt8) (n i j : Nat) (d : UInt8) : UInt8 :=
  if _ : j < n then
    decRowA eh ep n i (j + 1) (d ||| (ep.getD (i * n + j) 0 ^^^ eh.getD (i * n + j) 0))
  else d
termination_by n - j

/-- Check A, outer loop over rows, counting rows. -/
private def decRowsA (eh ep : Array UInt8) (n i : Nat) (d : UInt8) (cnt : Nat) : UInt8 × Nat :=
  if _ : i < n then decRowsA eh ep n (i + 1) (decRowA eh ep n i 0 d) (cnt + 1) else (d, cnt)
termination_by n - i

/-- Check B, inner loop: column `j`, `diff_b |= e'_{ij} ^ e_hat_{ij}`. -/
private def decColB (eh ep : Array UInt8) (n j i : Nat) (d : UInt8) : UInt8 :=
  if _ : i < n then
    decColB eh ep n j (i + 1) (d ||| (ep.getD (i * n + j) 0 ^^^ eh.getD (i * n + j) 0))
  else d
termination_by n - i

/-- Check B, outer loop over columns, counting columns. -/
private def decColsB (eh ep : Array UInt8) (n j : Nat) (d : UInt8) (cnt : Nat) : UInt8 × Nat :=
  if _ : j < n then decColsB eh ep n (j + 1) (decColB eh ep n j 0 d) (cnt + 1) else (d, cnt)
termination_by n - j

/-- FO check A of `verify_branch` (row-major): `(ct_u8_is_zero_mask(diff), cnt_a)`. -/
def decCheckA (eh ep : Array UInt8) (n : Nat) : UInt8 × USize :=
  let r := decRowsA eh ep n 0 0 0
  (gjZeroMask r.1, r.2.toUSize)

/-- FO check B of `verify_branch` (column-major): `(ct_u8_is_zero_mask(diff_b), cnt_b)`. -/
def decCheckB (eh ep : Array UInt8) (n : Nat) : UInt8 × USize :=
  let r := decColsB eh ep n 0 0 0
  (gjZeroMask r.1, r.2.toUSize)

/-- `r_hat1[i] = Fp::ct_select(r_hat1[i], r_hat2[i], ok1_sel)` for `i < K`. -/
def decSelR (r1 r2 : Array UInt8) (m : UInt8) (K : Nat) : Array UInt8 :=
  Array.ofFn (n := K) fun i => (r1.getD i.1 0 &&& m) ||| (r2.getD i.1 0 &&& ~~~m)

/-- Steps 2 and 4-8 of `decaps_core` with the hashes abstract. `Y`, `Yt` are `Y` and `Y^T`
(`o × o`, from Step 1, see `ctProjectY`); `A1`, `A2` are the two column-major systems
`[A | b]` (column stride `mp = pad32(3n)`, `m = 3n` rows used, `K + 1` columns) that Steps 2-3
build from the returned kernel vectors (their construction is not modeled), solved by
`ct_solve_colmajor` as in Step 4. `errOf x` stands for the `n × n` error `E' = U' V'^T` that
SHAKE256(E, pk_hash, x) expands to, `ssOf x` for SHAKE256(SS, pk_hash, x, ct). The decision and
output are the verified `foDecide` / `foOutput`, without faults. -/
def gfDecapsTail (n : Nat) (K mp m o t : UInt64) (C : Array UInt8) (Ms : Array (Array UInt8))
    (errOf ssOf : Array UInt8 → Array UInt8) (ssRej : Array UInt8)
    (Y Yt A1 A2 : Array UInt8) (tok : UInt8) : Array UInt8 × Bool :=
  let hk1 := (gfCtRightNullspaceFixed Y o o t).2
  let hk2 := (gfCtRightNullspaceFixed Yt o o t).2
  let s1 := gfCtSolveColmajor A1 mp m K
  let s2 := gfCtSolveColmajor A2 mp m K
  let e1 := decEhat C Ms s1.1 K.toNat (n * n)
  let e2 := decEhat C Ms s2.1 K.toNat (n * n)
  let ca1 := decCheckA e1 (errOf s1.1) n
  let cb1 := decCheckB e1 (errOf s1.1) n
  let ca2 := decCheckA e2 (errOf s2.1) n
  let cb2 := decCheckB e2 (errOf s2.1) n
  let pre1 := hk1 &&& s1.2
  let pre2 := hk2 &&& s2.2
  let d := foDecide pre1 pre2 pre1 pre2 ca1.1 cb1.1 ca2.1 cb2.1 ca1.2 cb1.2 ca2.2 cb2.2
    n.toUSize tok false false false
  let rSel := decSelR s1.1 s2.1 d.1 K.toNat
  foOutput (ssOf rSel) ssRej d.2.1 d.2.2.1 d.2.2.2.1 d.2.2.2.2 false

/-- `C` is an honest encapsulation of `x`: `C = Σ_i x_i M_i + E(x)` in `GF(2^8)` on the `n × n`
entries. -/
def DecEnc (n K : Nat) (C : Array UInt8) (Ms : Array (Array UInt8))
    (errOf : Array UInt8 → Array UInt8) (x : Array UInt8) : Prop :=
  ∀ i j, i < n → j < n → (C.getD (i * n + j) 0).toNat =
    decLin Ms x K (i * n + j) ^^^ ((errOf x).getD (i * n + j) 0).toNat

/-- A kernel branch that determines `r`: the nullspace flag is set, the column-major system
`A` (stride `mp`, `K + 1` columns) has full column rank, and `r` solves it. (The solver flag is
then set by the completeness half of `gfCtSolveColmajor_correct`; it is not an assumption.) -/
def DecBranch (Y : Array UInt8) (o t : UInt64) (A : Array UInt8) (mp K : UInt64)
    (r : Array UInt8) : Prop :=
  (gfCtRightNullspaceFixed Y o o t).2 = 255 ∧ CmFullRank A mp.toNat K.toNat ∧
  ∀ i, i < mp.toNat → cmDot A r mp.toNat i K.toNat = (A.getD (K.toNat * mp.toNat + i) 0).toNat

-- ============================================================================
-- Composition lemmas
-- ============================================================================
private theorem decRowA_zero (eh ep : Array UInt8) (n i j : Nat) (d : UInt8) :
    decRowA eh ep n i j d = 0 ↔
      d = 0 ∧ ∀ j', j ≤ j' → j' < n → ep.getD (i * n + j') 0 = eh.getD (i * n + j') 0 := by
  unfold decRowA
  split
  · rename_i h
    rw [decRowA_zero eh ep n i (j + 1), fo_bit_or_eq_zero, fo_xor_eq_zero]
    constructor
    · rintro ⟨⟨hd, hj⟩, hr⟩
      refine ⟨hd, fun j' h1 h2 => ?_⟩
      by_cases he : j' = j
      · subst he; exact hj
      · exact hr j' (by omega) h2
    · rintro ⟨hd, hall⟩
      exact ⟨⟨hd, hall j (Nat.le_refl _) h⟩, fun j' h1 h2 => hall j' (by omega) h2⟩
  · exact ⟨fun hd => ⟨hd, fun j' h1 h2 => by omega⟩, fun ⟨hd, _⟩ => hd⟩
termination_by n - j

private theorem decRowsA_spec (eh ep : Array UInt8) (n i : Nat) (d : UInt8) (cnt : Nat) :
    (decRowsA eh ep n i d cnt).2 = cnt + (n - i) ∧
    ((decRowsA eh ep n i d cnt).1 = 0 ↔ d = 0 ∧ ∀ i' j, i ≤ i' → i' < n → j < n →
      ep.getD (i' * n + j) 0 = eh.getD (i' * n + j) 0) := by
  unfold decRowsA
  split
  · rename_i h
    have ih := decRowsA_spec eh ep n (i + 1) (decRowA eh ep n i 0 d) (cnt + 1)
    refine ⟨by rw [ih.1]; omega, ?_⟩
    rw [ih.2, decRowA_zero]
    constructor
    · rintro ⟨⟨hd, hrow⟩, hr⟩
      refine ⟨hd, fun i' j h1 h2 h3 => ?_⟩
      by_cases he : i' = i
      · subst he; exact hrow j (Nat.zero_le _) h3
      · exact hr i' j (by omega) h2 h3
    · rintro ⟨hd, hall⟩
      exact ⟨⟨hd, fun j _ h3 => hall i j (Nat.le_refl _) h h3⟩,
        fun i' j h1 h2 h3 => hall i' j (by omega) h2 h3⟩
  · rename_i h
    exact ⟨by omega, fun hd => ⟨hd, fun i' j h1 h2 _ => by omega⟩, fun ⟨hd, _⟩ => hd⟩
termination_by n - i

private theorem decColB_zero (eh ep : Array UInt8) (n j i : Nat) (d : UInt8) :
    decColB eh ep n j i d = 0 ↔
      d = 0 ∧ ∀ i', i ≤ i' → i' < n → ep.getD (i' * n + j) 0 = eh.getD (i' * n + j) 0 := by
  unfold decColB
  split
  · rename_i h
    rw [decColB_zero eh ep n j (i + 1), fo_bit_or_eq_zero, fo_xor_eq_zero]
    constructor
    · rintro ⟨⟨hd, hi⟩, hr⟩
      refine ⟨hd, fun i' h1 h2 => ?_⟩
      by_cases he : i' = i
      · subst he; exact hi
      · exact hr i' (by omega) h2
    · rintro ⟨hd, hall⟩
      exact ⟨⟨hd, hall i (Nat.le_refl _) h⟩, fun i' h1 h2 => hall i' (by omega) h2⟩
  · exact ⟨fun hd => ⟨hd, fun i' h1 h2 => by omega⟩, fun ⟨hd, _⟩ => hd⟩
termination_by n - i

private theorem decColsB_spec (eh ep : Array UInt8) (n j : Nat) (d : UInt8) (cnt : Nat) :
    (decColsB eh ep n j d cnt).2 = cnt + (n - j) ∧
    ((decColsB eh ep n j d cnt).1 = 0 ↔ d = 0 ∧ ∀ i j', j ≤ j' → j' < n → i < n →
      ep.getD (i * n + j') 0 = eh.getD (i * n + j') 0) := by
  unfold decColsB
  split
  · rename_i h
    have ih := decColsB_spec eh ep n (j + 1) (decColB eh ep n j 0 d) (cnt + 1)
    refine ⟨by rw [ih.1]; omega, ?_⟩
    rw [ih.2, decColB_zero]
    constructor
    · rintro ⟨⟨hd, hcol⟩, hr⟩
      refine ⟨hd, fun i j' h1 h2 h3 => ?_⟩
      by_cases he : j' = j
      · subst he; exact hcol i (Nat.zero_le _) h3
      · exact hr i j' (by omega) h2 h3
    · rintro ⟨hd, hall⟩
      exact ⟨⟨hd, fun i _ h3 => hall i j (Nat.le_refl _) h h3⟩,
        fun i j' h1 h2 h3 => hall i j' (by omega) h2 h3⟩
  · rename_i h
    exact ⟨by omega, fun hd => ⟨hd, fun i j' h1 h2 _ => by omega⟩, fun ⟨hd, _⟩ => hd⟩
termination_by n - j

/-- Both FO checks run `n` iterations, return a mask, and agree: `0xFF` iff
`e'_{ij} = e_hat_{ij}` for all `i, j < n`. -/
theorem decChecks_spec (eh ep : Array UInt8) (n : Nat) :
    (decCheckA eh ep n).2 = n.toUSize ∧ (decCheckB eh ep n).2 = n.toUSize ∧
    (decCheckB eh ep n).1 = (decCheckA eh ep n).1 ∧
    ((decCheckA eh ep n).1 = 0 ∨ (decCheckA eh ep n).1 = 255) ∧
    ((decCheckA eh ep n).1 = 255 ↔
      ∀ i j, i < n → j < n → ep.getD (i * n + j) 0 = eh.getD (i * n + j) 0) := by
  have hA := decRowsA_spec eh ep n 0 0 0
  have hB := decColsB_spec eh ep n 0 0 0
  have hAB : (decRowsA eh ep n 0 0 0).1 = 0 ↔ (decColsB eh ep n 0 0 0).1 = 0 := by
    rw [hA.2, hB.2]
    exact ⟨fun ⟨h0, h⟩ => ⟨h0, fun i j' _ h2 h3 => h i j' (Nat.zero_le _) h3 h2⟩,
      fun ⟨h0, h⟩ => ⟨h0, fun i' j _ h2 h3 => h i' j (Nat.zero_le _) h3 h2⟩⟩
  unfold decCheckA decCheckB
  dsimp only
  refine ⟨by rw [hA.1]; simp, by rw [hB.1]; simp, ?_, ?_, ?_⟩
  · rw [gjZeroMask_eq, gjZeroMask_eq]
    congr 1
    by_cases h : (decRowsA eh ep n 0 0 0).1 = 0
    · rw [beq_iff_eq.mpr h, beq_iff_eq.mpr (hAB.mp h)]
    · rw [beq_false_of_ne h, beq_false_of_ne (fun h' => h (hAB.mpr h'))]
  · rw [gjZeroMask_eq]; exact IsM_gjM _
  · rw [gjZeroMask_eq, gjM_eq_255, beq_iff_eq, hA.2]
    exact ⟨fun ⟨_, h⟩ i j h1 h2 => h i j (Nat.zero_le _) h1 h2,
      fun h => ⟨rfl, fun i j _ h2 h3 => h i j h2 h3⟩⟩

private theorem fo_getD_ofFn {nn : Nat} (f : Fin nn → UInt8) (p : Nat) (hp : p < nn) :
    (Array.ofFn f).getD p 0 = f ⟨p, hp⟩ := by
  unfold Array.getD; simp [hp]

private theorem fo_toUInt8_toNat (v : Nat) (hv : v < 256) : (v.toUInt8).toNat = v := by
  simp; omega

private theorem decLin_lt (Ms : Array (Array UInt8)) (x : Array UInt8) (p : Nat) :
    ∀ k, decLin Ms x k p < 2 ^ 8
  | 0 => Nat.two_pow_pos 8
  | k + 1 => Nat.xor_lt_two_pow (decLin_lt Ms x p k)
      (gfMulSpec_lt (x.getD k 0).toNat_lt ((Ms.getD k #[]).getD p 0).toNat_lt)

private theorem decEhat_getD (C : Array UInt8) (Ms : Array (Array UInt8)) (x : Array UInt8)
    (K nn p : Nat) (hp : p < nn) :
    ((decEhat C Ms x K nn).getD p 0).toNat = (C.getD p 0).toNat ^^^ decLin Ms x K p := by
  unfold decEhat
  rw [fo_getD_ofFn _ _ hp]
  exact fo_toUInt8_toNat _ (Nat.xor_lt_two_pow (C.getD p 0).toNat_lt (decLin_lt Ms x p K))

/-- **The FO check accepts an honest ciphertext.** If `C` is an honest encapsulation of `x`,
both FO checks on `e_hat = C - Σ x_i M_i` return `0xFF` and count `n`. -/
theorem decCheck_accepts_honest (n K : Nat) (C : Array UInt8) (Ms : Array (Array UInt8))
    (errOf : Array UInt8 → Array UInt8) (x : Array UInt8) (henc : DecEnc n K C Ms errOf x) :
    decCheckA (decEhat C Ms x K (n * n)) (errOf x) n = (255, n.toUSize) ∧
    decCheckB (decEhat C Ms x K (n * n)) (errOf x) n = (255, n.toUSize) := by
  obtain ⟨cA, cB, hBA, _, hiff⟩ := decChecks_spec (decEhat C Ms x K (n * n)) (errOf x) n
  have h255 : (decCheckA (decEhat C Ms x K (n * n)) (errOf x) n).1 = 255 := by
    rw [hiff]
    intro i j hi hj
    apply UInt8.toNat_inj.mp
    rw [decEhat_getD _ _ _ _ _ _ (idx_lt i j n n hi hj), henc i j hi hj,
      Nat.xor_comm (decLin Ms x K (i * n + j)), Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  exact ⟨Prod.ext h255 cA, Prod.ext (by rw [hBA, h255]) cB⟩

/-- **A passing FO check means `C` encapsulates the solver output.** If check A on
`e_hat = C - Σ x_i M_i` returns `0xFF`, then `C = Σ x_i M_i + E(x)` in `GF(2^8)`. -/
theorem decCheck_sound (n K : Nat) (C : Array UInt8) (Ms : Array (Array UInt8))
    (errOf : Array UInt8 → Array UInt8) (x : Array UInt8)
    (h : (decCheckA (decEhat C Ms x K (n * n)) (errOf x) n).1 = 255) :
    DecEnc n K C Ms errOf x := by
  have hiff := (decChecks_spec (decEhat C Ms x K (n * n)) (errOf x) n).2.2.2.2
  intro i j hi hj
  have he := congrArg UInt8.toNat ((hiff.mp h) i j hi hj)
  rw [decEhat_getD _ _ _ _ _ _ (idx_lt i j n n hi hj)] at he
  rw [he, Nat.xor_comm (C.getD (i * n + j) 0).toNat, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]

/-- A full-column-rank system has at most one solution of length `k`. -/
private theorem cm_unique (a x r : Array UInt8) (mp k : Nat) (hF : CmFullRank a mp k)
    (hx : x.size = k) (hr : r.size = k)
    (hxs : ∀ i, i < mp → cmDot a x mp i k = (a.getD (k * mp + i) 0).toNat)
    (hrs : ∀ i, i < mp → cmDot a r mp i k = (a.getD (k * mp + i) 0).toNat) : x = r := by
  have hG := (cm_full_iff a mp k).mpr hF
  have hval : ∀ (w : Array UInt8),
      (∀ i, i < mp → cmDot a w mp i k = (a.getD (k * mp + i) 0).toNat) →
      ∀ i, i < mp → fsum k (fun j => cmE a mp i j * toF (w.getD j 0)) = cmE a mp i k := by
    intro w hw i hi
    exact cm_val_inj (by rw [cmDot_val, hw i hi]; rfl)
  have h0 := hG (fun j => toF (x.getD j 0) - toF (r.getD j 0)) (fun i hi => by
    rw [fsum_congr k _
      (fun j => cmE a mp i j * toF (x.getD j 0) - cmE a mp i j * toF (r.getD j 0))
      (fun j _ => by grind), fsum_sub, hval x hxs i hi, hval r hrs i hi]
    grind)
  apply fo_arr_ext _ _ (by rw [hx, hr])
  intro j
  by_cases hj : j < k
  · have h1 := h0 j hj
    have h2 : toF (x.getD j 0) = toF (r.getD j 0) := by grind
    exact congrArg GF.v h2
  · rw [fo_getD_ge _ _ (by omega), fo_getD_ge _ _ (by omega)]

/-- **The solve returns the encapsulated `r`.** If the column-major system has full column
rank and `r` (of length `K`) solves it, `ct_solve_colmajor` returns `(r, 0xFF)` (from both
halves of `gfCtSolveColmajor_correct`). -/
theorem decSolve_returns_r (A : Array UInt8) (mp m K : UInt64) (r : Array UInt8)
    (hK : K.toNat ≤ 254) (hsz : (K.toNat + 1) * mp.toNat ≤ A.size) (hr : r.size = K.toNat)
    (hF : CmFullRank A mp.toNat K.toNat)
    (hrs : ∀ i, i < mp.toNat →
      cmDot A r mp.toNat i K.toNat = (A.getD (K.toNat * mp.toNat + i) 0).toNat) :
    gfCtSolveColmajor A mp m K = (r, 255) := by
  obtain ⟨h1, _, h3, h4⟩ := gfCtSolveColmajor_correct A mp m K hK hsz
  have hf : (gfCtSolveColmajor A mp m K).2 = 255 := h4.mpr ⟨hF, ⟨r, hr, hrs⟩⟩
  exact Prod.ext (cm_unique A _ r mp.toNat K.toNat hF h1 hr (h3 hf) hrs) hf

private theorem decSelR_255 (r1 r2 : Array UInt8) (K : Nat) (h : r1.size = K) :
    decSelR r1 r2 255 K = r1 := by
  apply fo_arr_ext _ _ (by simp [decSelR, h])
  intro p
  unfold decSelR
  by_cases hp : p < K
  · rw [fo_getD_ofFn _ _ hp]; exact fo_mux_255 _ _
  · rw [fo_getD_ge _ _ (by simp; omega), fo_getD_ge _ _ (by omega)]

private theorem decSelR_0 (r1 r2 : Array UInt8) (K : Nat) (h : r2.size = K) :
    decSelR r1 r2 0 K = r2 := by
  apply fo_arr_ext _ _ (by simp [decSelR, h])
  intro p
  unfold decSelR
  by_cases hp : p < K
  · rw [fo_getD_ofFn _ _ hp]; exact fo_mux_0 _ _
  · rw [fo_getD_ge _ _ (by simp; omega), fo_getD_ge _ _ (by omega)]

/-- **`GF(2^8)` nullspace soundness.** For a row-major `rows × cols` input of size
`rows * cols`, the `t` returned vectors have `cols` entries and lie in the right kernel; the flag
is a mask, and `0xFF` implies that vector 0 has an entry equal to 1. -/
theorem gfCtRightNullspaceFixed_sound (a : Array UInt8) (rows cols t : UInt64)
    (hsz : a.size = rows.toNat * cols.toNat) :
    (gfCtRightNullspaceFixed a rows cols t).1.size = t.toNat ∧
    ((gfCtRightNullspaceFixed a rows cols t).2 = 0 ∨ (gfCtRightNullspaceFixed a rows cols t).2 = 255) ∧
    (∀ s, s < t.toNat →
      ((gfCtRightNullspaceFixed a rows cols t).1.getD s #[]).size = cols.toNat ∧
      ∀ i, i < rows.toNat →
        gjDot a ((gfCtRightNullspaceFixed a rows cols t).1.getD s #[]) cols.toNat i cols.toNat = 0) ∧
    ((gfCtRightNullspaceFixed a rows cols t).2 = 255 →
      ∃ j, j < cols.toNat ∧ ((gfCtRightNullspaceFixed a rows cols t).1.getD 0 #[]).getD j 0 = 1) := by
  obtain ⟨h1, h2, h3, h4⟩ :=
    gfCtRightNullspaceFixed_kernel a rows cols t hsz (fun k => (a.getD k 0).toNat_lt)
  exact ⟨h1, h2, fun s hs => ⟨(h3 s hs).1, (h3 s hs).2.2⟩, h4⟩

/-- **Decapsulation returns the encapsulated key.** Let `C` be an honest encapsulation of `r`
(`C = Σ r_i M_i + E(r)` in `GF(2^8)`, `r` of length `K ≤ 254`), with the two systems holding
their `K + 1` columns. If the right-kernel branch determines `r` (`DecBranch` for `Y, A1`), or
the left-kernel branch does (`DecBranch` for `Y^T, A2`) and `r` is the only randomness that
encapsulates to `C`, then the solve returns `r` with its flag set, its FO check accepts, the FO
decision accepts without a fault, and decapsulation returns `ssOf r`, the key that encapsulation
output. Built from `gfCtRightNullspaceFixed_sound`, `gfCtSolveColmajor_correct` (soundness and
completeness), `decCheck_accepts_honest`, `decCheck_sound` and `foDecide` / `foOutput`
correctness. The nullspace flag of the branch is an assumption (`DecBranch`); the solver flag is
not. -/
theorem gfDecapsTail_returns_key (n : Nat) (K mp m o t : UInt64) (C : Array UInt8)
    (Ms : Array (Array UInt8)) (errOf ssOf : Array UInt8 → Array UInt8) (ssRej : Array UInt8)
    (Y Yt A1 A2 r : Array UInt8) (hK : K.toNat ≤ 254)
    (hA1 : (K.toNat + 1) * mp.toNat ≤ A1.size) (hA2 : (K.toNat + 1) * mp.toNat ≤ A2.size)
    (hr : r.size = K.toNat)
    (hY : Y.size = o.toNat * o.toNat) (hYt : Yt.size = o.toNat * o.toNat)
    (henc : DecEnc n K.toNat C Ms errOf r)
    (hss : (ssOf r).size = 32) (hrej : ssRej.size = 32)
    (hbranch : DecBranch Y o t A1 mp K r ∨
      (DecBranch Yt o t A2 mp K r ∧
        ∀ x : Array UInt8, x.size = K.toNat → DecEnc n K.toNat C Ms errOf x → x = r)) :
    gfDecapsTail n K mp m o t C Ms errOf ssOf ssRej Y Yt A1 A2 0 = (ssOf r, false) := by
  obtain ⟨s1sz, s1m, _, _⟩ := gfCtSolveColmajor_correct A1 mp m K hK hA1
  obtain ⟨s2sz, s2m, _, _⟩ := gfCtSolveColmajor_correct A2 mp m K hK hA2
  have hk1m := (gfCtRightNullspaceFixed_sound Y o o t hY).2.1
  have hk2m := (gfCtRightNullspaceFixed_sound Yt o o t hYt).2.1
  unfold gfDecapsTail
  dsimp only
  obtain ⟨cA1, cB1, hBA1, mA1, iff1⟩ :=
    decChecks_spec (decEhat C Ms (gfCtSolveColmajor A1 mp m K).1 K.toNat (n * n))
      (errOf (gfCtSolveColmajor A1 mp m K).1) n
  obtain ⟨cA2, cB2, hBA2, mA2, iff2⟩ :=
    decChecks_spec (decEhat C Ms (gfCtSolveColmajor A2 mp m K).1 K.toNat (n * n))
      (errOf (gfCtSolveColmajor A2 mp m K).1) n
  rw [cA1, cB1, cA2, cB2, hBA1, hBA2]
  -- the two solves, their checks and the kernel flags, as opaque values
  generalize hS1 : gfCtSolveColmajor A1 mp m K = S1 at *
  generalize hS2 : gfCtSolveColmajor A2 mp m K = S2 at *
  generalize hF1 : (decCheckA (decEhat C Ms S1.1 K.toNat (n * n)) (errOf S1.1) n).1 = F1 at *
  generalize hF2 : (decCheckA (decEhat C Ms S2.1 K.toNat (n * n)) (errOf S2.1) n).1 = F2 at *
  generalize hH1 : (gfCtRightNullspaceFixed Y o o t).2 = H1 at *
  generalize hH2 : (gfCtRightNullspaceFixed Yt o o t).2 = H2 at *
  have hp1 : (H1 &&& S1.2) = 0 ∨ (H1 &&& S1.2) = 255 := by
    rcases hk1m with rfl | rfl <;> rcases s1m with h | h <;> rw [h] <;> decide
  have hp2 : (H2 &&& S2.2) = 0 ∨ (H2 &&& S2.2) = 255 := by
    rcases hk2m with rfl | rfl <;> rcases s2m with h | h <;> rw [h] <;> decide
  rw [foDecide_honest _ _ _ _ _ hp1 hp2 mA1 mA2]
  dsimp only
  -- a branch accepts with the solution `r`
  have hacc1 : ∀ (hb : DecBranch Y o t A1 mp K r), S1.1 = r ∧ (H1 &&& S1.2) = 255 ∧ F1 = 255 := by
    intro ⟨hh, hF, hrs⟩
    have hS := decSolve_returns_r A1 mp m K r hK hA1 hr hF hrs
    rw [hS1] at hS
    have hr1 : S1.1 = r := by rw [hS]
    have hf : S1.2 = 255 := by rw [hS]
    refine ⟨hr1, by rw [← hH1, hh, hf]; decide, ?_⟩
    rw [← hF1, hr1, (decCheck_accepts_honest n K.toNat C Ms errOf r henc).1]
  have hacc2 : ∀ (hb : DecBranch Yt o t A2 mp K r), S2.1 = r ∧ (H2 &&& S2.2) = 255 ∧ F2 = 255 := by
    intro ⟨hh, hF, hrs⟩
    have hS := decSolve_returns_r A2 mp m K r hK hA2 hr hF hrs
    rw [hS2] at hS
    have hr2 : S2.1 = r := by rw [hS]
    have hf : S2.2 = 255 := by rw [hS]
    refine ⟨hr2, by rw [← hH2, hh, hf]; decide, ?_⟩
    rw [← hF2, hr2, (decCheck_accepts_honest n K.toNat C Ms errOf r henc).1]
  -- the accept selector is 0xFF and the selected `r_hat` is `r`
  have hsel : ((H1 &&& S1.2) &&& F1 ||| (H2 &&& S2.2) &&& F2) = 255 ∧
      decSelR S1.1 S2.1 ((H1 &&& S1.2) &&& F1) K.toNat = r := by
    rcases hbranch with hb | ⟨hb, huenc⟩
    · obtain ⟨hr1, hpre, hfo⟩ := hacc1 hb
      rw [hpre, hfo, show ((255 : UInt8) &&& 255) = 255 from rfl, fo_255_or]
      exact ⟨rfl, by rw [decSelR_255 _ _ _ s1sz, hr1]⟩
    · obtain ⟨hr2, hpre, hfo⟩ := hacc2 hb
      rw [hpre, hfo, show ((255 : UInt8) &&& 255) = 255 from rfl, fo_or_255]
      refine ⟨rfl, ?_⟩
      have hok1 : ((H1 &&& S1.2) &&& F1) = 0 ∨ ((H1 &&& S1.2) &&& F1) = 255 := by
        rcases hp1 with h | h <;> rcases mA1 with h' | h' <;> rw [h, h'] <;> decide
      rcases hok1 with h | h
      · rw [h, decSelR_0 _ _ _ s2sz, hr2]
      · rw [h, decSelR_255 _ _ _ s1sz]
        have hF : F1 = 255 := by
          rcases hp1 with h1 | h1 <;> rcases mA1 with h2 | h2 <;> rw [h1, h2] at h <;>
            first | exact h2 | exact absurd h (by decide)
        apply huenc _ s1sz
        apply decCheck_sound n K.toNat C Ms errOf S1.1
        rw [hF1, hF]
  rw [hsel.1, hsel.2, foOutput_honest 255 (ssOf r) ssRej (Or.inr rfl) hss hrej]
  rfl
"#);
