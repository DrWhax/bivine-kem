//! Whole-function Rust <-> Lean 4.36.0 refinement of the constant-time Gauss–Jordan kernels
//! of `bivine_kem::linalg::Matrix` and of the FO accept/reject decision of
//! `bivine_kem::decaps_core` (`inlean::lean!`), plus a decapsulation composition theorem.
//!
//! Four exported functions (43 verified functions in this crate in total):
//!
//! * [`ct_right_nullspace_fixed_verified`] mirrors `Matrix::ct_right_nullspace_fixed`: the
//!   fixed-schedule RREF with one-hot pivot rows (`ct_select_into` gather, `ct_elim_or_write`
//!   per row) followed by slot placement of up to `t` free-column kernel vectors; the flag is
//!   `slot_filled[0]` (`0` when `t = 0`).
//! * [`ct_solve_unique_verified`] mirrors `Matrix::ct_solve_unique`: augmented `[A | b]`,
//!   masked row-swap pivot search (`ct_cswap_rows`), row normalization, `ct_row_elim` over the
//!   active columns, the consistency check on rows `cols..rows`, flag `full_rank & consistent`.
//! * [`fo_decide_verified`] mirrors `decaps_core::fo_decide` (Step 7): accept selector
//!   `any_ok`, independent reject selector `nany` from the check-B copies, the duplicate and
//!   loop-counter syndrome, `tok_bad`, and the two independently evaluated fault masks; the
//!   `fo_b_post_flip`, `pre_b_flip` and `any_flip` test hooks are Boolean inputs.
//! * [`fo_output_verified`] mirrors `decaps_core::fo_output` (Step 8): the dual output mux
//!   (`out` driven by `any_ok`, `out_b` by `nany`), the mux comparison, the two-stage
//!   infective fallback to `ss_rej`, and the fault flag; `sel_flip` is a Boolean input.
//!
//! The row-elimination lanes model the SIMD kernels exactly: lanes in the 16-wide chunks
//! compute `barrett_u16(d + (-f) * p)` (NEON/AVX2), the tail computes `d - f * p`; the theorem
//! `gjSimdElim_eq_scalar` proves both agree on canonical inputs. `tests/equivalence.rs` checks
//! all four functions bit-for-bit against `bivine_kem` (random, rank-deficient, zero and real
//! decaps systems; every mask/counter/`tok_bad`/hook combination and random bytes for the FO
//! decision).
//!
//! Proved in Lean (checked whenever the block is compiled; no `sorry`, only the standard axioms
//! `propext`, `Classical.choice`, `Quot.sound`; no `native_decide` or `bv_decide`):
//!
//! * `ctRightNullspaceFixed_kernel`: for a canonical (`< 251`) row-major `rows × cols` input
//!   of size `rows * cols`, the result holds exactly `t` vectors, each with `cols` canonical
//!   entries and in the right kernel (`Σ_j a[i*cols+j] * w[j] ≡ 0 mod 251` for every row `i`),
//!   whatever the flag; the flag is `0x00`/`0xFF`, and `0xFF` implies vector 0 is nonzero (it
//!   has an entry equal to 1).
//! * `ctSolveUnique_sound`: for canonical `a`, `b`, the returned `x` has `cols` canonical
//!   entries, the flag is `0x00`/`0xFF`, and flag `0xFF` implies
//!   `Σ_j a[i*cols+j] * x[j] ≡ b[i] mod 251` for every row `i < rows`.
//!
//! FO decision (`foCombine` = `foDecide` followed by `foOutput`; `foCombineF` is the same
//! dataflow with an arbitrary function applied to each of its 24 internal wires, to each of the
//! 5 loop counters, and to the mux comparison result; the identity everywhere is `foCombine`):
//!
//! * `foCombine_eq_model`: `foCombineF` with the four test hooks as wire faults is `foCombine`.
//! * `foCombine_correct`: no fault, mask-valued inputs (`0x00`/`0xFF`), duplicated copies equal,
//!   counters `n`, `tok_bad = 0`: the output is `ss_ok` iff
//!   `(pre1 ∧ fo1) ∨ (pre2 ∧ fo2)`, otherwise `ss_rej`, and the fault flag is clear.
//! * `foCombineF_single_fault_rejects`: if the honest decision is reject
//!   (`(pre1 & fo1) | (pre2 & fo2) = 0`, any byte values), then any single fault — any function
//!   on any one wire (including either fault mask forced to 0), counter or the mux comparison —
//!   outputs `ss_rej`; `ss_ok` is never released.
//! * `foCombineF_offcone_faults_reject`: the same for any number of simultaneous faults outside
//!   the selector cone (`pre1a pre2a fo1 fo2 ok1 ok2 any_ok sel`), with the reject-path copies,
//!   counters and `tok_bad` arbitrary.
//! * `foCombineF_cone_and_mask_faults_reject`: one selector-cone fault plus one arbitrary fault
//!   on any of the four fault masks still outputs `ss_rej`.
//! * `foCombine_tokBad_rejects`, `foCombineF_tokBad_rejects`,
//!   `foCombineF_tokBad_single_fault_rejects`: `tok_bad ≠ 0` yields `(ss_rej, true)` for all
//!   inputs and hook settings, and stays `ss_rej` under any single fault.
//! * `foCombine_hooks_detected`: on mask-valued honest inputs each `CoreFaults` hook alone
//!   (`fo_a_loop_abort` as `fo1 := 0xFF, c1a := 0` with `n ≠ 0`, `fo_b_post_flip`,
//!   `pre_b_flip`, `any_flip`, and `sel_flip` when `ss_ok ≠ ss_rej`) yields `(ss_rej, true)`.
//!
//! Decapsulation composition (`decapsTail`: the two kernel flags from `ctRightNullspaceFixed`,
//! both `ctSolveUnique` solves, `e_hat = C - Σ x_i M_i`, the row-major and column-major FO
//! checks against an abstract `E'(x)`, `foDecide`, the `r_hat` selection and `foOutput` with an
//! abstract `ss(x)`):
//!
//! * `decChecks_spec`, `decCheck_accepts_honest`, `decCheck_sound`: both FO checks run `n`
//!   iterations and agree; they return `0xFF` iff `E'(x) = e_hat` entrywise, i.e. for canonical
//!   `C` iff `C = Σ x_i M_i + E'(x) (mod 251)`.
//! * `decSolve_returns_r`: flag `0xFF` and uniqueness of the canonical solution imply the
//!   solve returns `r` (from `ctSolveUnique_sound`).
//! * `decapsTail_returns_key`: if `C` is an honest encapsulation of `r` and the right-kernel
//!   branch yields the unique solution `r` (or the left-kernel branch does and `r` is the only
//!   randomness encapsulating to `C`), decapsulation returns `(ss(r), false)`.
//!
//! Not proved: completeness of the Gauss–Jordan routines (that the flag is `0xFF` whenever a
//! kernel vector, or a unique solution, exists; `decapsTail_returns_key` takes the flags and
//! uniqueness as hypotheses), the kernel basis property of the `t` vectors, that the systems
//! built in Steps 2-3 from the kernel vectors are satisfied by `r` (proved for the matrix model
//! in `lean/`, not linked here), the SHAKE256 expansions (`E'`, `ss` are abstract functions),
//! protection against two simultaneous faults inside the selector cone (for example `sel` and
//! the mux comparison, or `any_ok` and `nany`), and the Rust side of the refinement, which is
//! covered by the differential tests, not by a proof.

inlean::lean!(r#"
-- ============================================================================
-- Local F_251 primitives (same arithmetic as `lib.rs`: u16 Barrett, Fermat chain)
-- ============================================================================
private def gjAdd (a b : UInt8) : UInt8 :=
  let s : UInt16 := a.toUInt16 + b.toUInt16
  (if s >= 251 then s - 251 else s).toUInt8

private def gjSub (a b : UInt8) : UInt8 :=
  let s : UInt16 := a.toUInt16 + 251 - b.toUInt16
  (if s >= 251 then s - 251 else s).toUInt8

private def gjBarrett16 (x : UInt16) : UInt8 :=
  let q : UInt32 := (x.toUInt32 * 261) >>> 16
  let r : UInt32 := x.toUInt32 - q * 251
  (if r >= 251 then r - 251 else r).toUInt8

private def gjMul (a b : UInt8) : UInt8 :=
  gjBarrett16 (a.toUInt16 * b.toUInt16)

private def gjInv (a : UInt8) : UInt8 :=
  let a2   := gjMul a a
  let a3   := gjMul a2 a
  let a6   := gjMul a3 a3
  let a7   := gjMul a6 a
  let a14  := gjMul a7 a7
  let a15  := gjMul a14 a
  let a30  := gjMul a15 a15
  let a31  := gjMul a30 a
  let a62  := gjMul a31 a31
  let a124 := gjMul a62 a62
  let a248 := gjMul a124 a124
  gjMul a248 a

private def gjZeroMask (x : UInt8) : UInt8 :=
  ((x.toUInt16 - 1) >>> 8).toUInt8

private def gjNonzeroMask (x : UInt8) : UInt8 :=
  ~~~(gjZeroMask x)

private def gjSel (a b mask : UInt8) : UInt8 :=
  (a &&& mask) ||| (b &&& (~~~mask))

private def gjNeg (a : UInt8) : UInt8 :=
  (251 - a) &&& gjNonzeroMask a

private def gjSimdElim (d f p : UInt8) : UInt8 :=
  gjBarrett16 (d.toUInt16 + (gjNeg f).toUInt16 * p.toUInt16)

private def gjRowElimLane (j len : Nat) (d f p : UInt8) : UInt8 :=
  if j < len / 16 * 16 then gjSimdElim d f p else gjSub d (gjMul f p)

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

/-- Whole-function `Matrix::ct_right_nullspace_fixed`. -/
@[export ct_right_nullspace_fixed_verified]
def ctRightNullspaceFixed (a : Array UInt8) (rows cols t : UInt64) : Array (Array UInt8) × UInt8 :=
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
-- `Matrix::ct_solve_unique`
-- ============================================================================
private def gjCswapLoop (a : Array UInt8) (lo hi : Nat) (mask : UInt8) (j len : Nat) :
    Array UInt8 :=
  if _ : j < len then
    let va := a.getD (lo + j) 0
    let vb := a.getD (hi + j) 0
    let a1 := a.setIfInBounds (lo + j) (gjSel vb va mask)
    let a2 := a1.setIfInBounds (hi + j) (gjSel va vb mask)
    gjCswapLoop a2 lo hi mask (j + 1) len
  else
    a
termination_by len - j

private def gjCswapRows (a : Array UInt8) (w r1 r2 : Nat) (mask : UInt8) : Array UInt8 :=
  if r1 = r2 then a
  else
    let lo := if r1 < r2 then r1 else r2
    let hi := if r1 < r2 then r2 else r1
    gjCswapLoop a (lo * w) (hi * w) mask 0 w

private def gjSolveSwapSearch (w m c : Nat) (i : Nat) (found : UInt8) (aug : Array UInt8) :
    UInt8 × Array UInt8 :=
  if _ : i < m then
    let nz := gjNonzeroMask (aug.getD (i * w + c) 0)
    let swapM := (~~~found) &&& nz
    gjSolveSwapSearch w m c (i + 1) (found ||| nz) (gjCswapRows aug w c i swapM)
  else
    (found, aug)
termination_by m - i

private def gjSolveElimRows (w m c : Nat) (pivBuf : Array UInt8) (i : Nat) (aug : Array UInt8) :
    Array UInt8 :=
  if _ : i < m then
    if i = c then
      gjSolveElimRows w m c pivBuf (i + 1) aug
    else
      let factor := aug.getD (i * w + c) 0
      let aug' := gjMapRange
        (fun idx x => gjRowElimLane (idx - (i * w + c)) (w - c) x factor
          (pivBuf.getD (c + (idx - (i * w + c))) 0))
        aug (i * w + c) (i * w + w)
      gjSolveElimRows w m c pivBuf (i + 1) aug'
  else
    aug
termination_by m - i

private def gjSolveCols (w m k : Nat) (c : Nat) (fullRank : UInt8) (pivBuf aug : Array UInt8) :
    UInt8 × Array UInt8 :=
  if _ : c < k then
    let s := gjSolveSwapSearch w m c c 0 aug
    let fullRank' := fullRank &&& s.1
    let inv := gjInv (s.2.getD (c * w + c) 0)
    let aug1 := gjMapRange (fun _ x => gjMul x inv) s.2 (c * w + c) (c * w + w)
    let pivBuf' := gjMapRange (fun j _ => aug1.getD (c * w + j) 0) pivBuf c w
    let aug2 := gjSolveElimRows w m c pivBuf' 0 aug1
    gjSolveCols w m k (c + 1) fullRank' pivBuf' aug2
  else
    (fullRank, aug)
termination_by k - c

private def gjBuildAug (a b : Array UInt8) (m k : Nat) (i : Nat) (aug : Array UInt8) :
    Array UInt8 :=
  if _ : i < m then
    let w := k + 1
    let aug1 := gjMapRange (fun idx _ => a.getD (i * k + (idx - i * w)) 0) aug (i * w) (i * w + k)
    let aug2 := aug1.setIfInBounds (i * w + k) (b.getD i 0)
    gjBuildAug a b m k (i + 1) aug2
  else
    aug
termination_by m - i

private def gjConsistent (aug : Array UInt8) (w m k : Nat) (i : Nat) (acc : UInt8) : UInt8 :=
  if _ : i < m then
    gjConsistent aug w m k (i + 1) (acc &&& gjZeroMask (aug.getD (i * w + k) 0))
  else
    acc
termination_by m - i

private def gjReadX (aug : Array UInt8) (w k : Nat) (i : Nat) (x : Array UInt8) : Array UInt8 :=
  if _ : i < k then
    gjReadX aug w k (i + 1) (x.push (aug.getD (i * w + k) 0))
  else
    x
termination_by k - i

/-- Whole-function `Matrix::ct_solve_unique`. -/
@[export ct_solve_unique_verified]
def ctSolveUnique (a b : Array UInt8) (rows cols : UInt64) : Array UInt8 × UInt8 :=
  let m := rows.toNat
  let k := cols.toNat
  let w := k + 1
  let aug0 := gjBuildAug a b m k 0 (Array.replicate (m * w) 0)
  let s := gjSolveCols w m k 0 255 (Array.replicate w 0) aug0
  let consistent := gjConsistent s.2 w m k k 255
  let x := gjReadX s.2 w k 0 #[]
  (x, s.1 &&& consistent)

-- ############################################################################
-- Proofs. Main results: `gjSimdElim_eq_scalar`, `ctRightNullspaceFixed_kernel`,
-- `ctSolveUnique_sound` (no `sorry`, no axioms beyond propext / Classical.choice /
-- Quot.sound).
-- ############################################################################
-- ============================================================================
-- Proof layer 1: F_251 as `Fin 251`, masks, arrays, sums, index arithmetic
-- ============================================================================
private def toFN (x : Nat) : Fin 251 := ⟨x % 251, Nat.mod_lt _ (by decide)⟩

private def toF (x : UInt8) : Fin 251 := toFN x.toNat

private theorem toFN_add (a b : Nat) : toFN (a + b) = toFN a + toFN b := by
  apply Fin.ext; simp [toFN, Fin.val_add, Nat.add_mod]

private theorem toFN_mul (a b : Nat) : toFN (a * b) = toFN a * toFN b := by
  apply Fin.ext; simp [toFN, Fin.val_mul, Nat.mul_mod]

private theorem toF_val (x : UInt8) (h : x.toNat < 251) : (toF x).val = x.toNat := by
  simp [toF, toFN, Nat.mod_eq_of_lt h]

private theorem toF_inj (x y : UInt8) (hx : x.toNat < 251) (hy : y.toNat < 251)
    (h : toF x = toF y) : x = y := by
  have h1 := congrArg Fin.val h
  rw [toF_val x hx, toF_val y hy] at h1
  exact UInt8.toNat_inj.mp h1

private theorem toF_zero : toF 0 = 0 := rfl
private theorem toF_one : toF 1 = 1 := rfl

private theorem toF_eq_zero (x : UInt8) (hx : x.toNat < 251) : toF x = 0 ↔ x = 0 := by
  constructor
  · intro h; exact toF_inj x 0 hx (by decide) (h.trans toF_zero.symm)
  · rintro rfl; rfl

private theorem gjAdd_exact (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    (gjAdd a b).toNat = (a.toNat + b.toNat) % 251 := by
  grind [gjAdd]

private theorem gjSub_exact (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    (gjSub a b).toNat = (a.toNat + 251 - b.toNat) % 251 := by
  have hs : (a.toUInt16 + 251 - b.toUInt16).toNat = a.toNat + 251 - b.toNat := by
    simp only [UInt16.toNat_sub, UInt16.toNat_add, UInt8.toNat_toUInt16]
    simp only [UInt16.toNat_ofNat]
    omega
  have h251 : (251 : UInt16).toNat = 251 := rfl
  unfold gjSub
  dsimp only
  split
  · rename_i h
    rw [ge_iff_le, UInt16.le_iff_toNat_le, hs] at h
    rw [UInt16.toNat_toUInt8,
      UInt16.toNat_sub_of_le _ _ (by rw [UInt16.le_iff_toNat_le, hs]; exact h), hs, h251]
    rw [h251] at h
    omega
  · rename_i h
    rw [ge_iff_le, UInt16.le_iff_toNat_le, hs] at h
    rw [UInt16.toNat_toUInt8, hs]
    rw [h251] at h
    omega

private theorem gjBarrett16_exact (x : UInt16) :
    (gjBarrett16 x).toNat = x.toNat % 251 := by
  have hx : x.toNat < 65536 := x.toBitVec.isLt
  have hq : ((x.toUInt32 * 261) >>> 16).toNat = (x.toNat * 261) / 65536 := by
    have hmul : (x.toUInt32 * 261).toNat = x.toNat * 261 := by
      simp [UInt32.toNat_mul, UInt16.toNat_toUInt32]; omega
    simp [UInt32.toNat_shiftRight, hmul, Nat.shiftRight_eq_div_pow]
  have hq251 : ((x.toUInt32 * 261) >>> 16 * 251).toNat = ((x.toNat * 261) / 65536) * 251 := by
    simp [UInt32.toNat_mul, hq]; omega
  have hle : ((x.toNat * 261) / 65536) * 251 ≤ x.toNat := by omega
  have hr : (x.toUInt32 - ((x.toUInt32 * 261) >>> 16) * 251).toNat =
      x.toNat - ((x.toNat * 261) / 65536) * 251 := by
    rw [UInt32.toNat_sub_of_le]
    · simp [UInt16.toNat_toUInt32, hq251]
    · simp [UInt32.le_iff_toNat_le, UInt16.toNat_toUInt32, hq251, hle]
  have hr_lt : x.toNat - ((x.toNat * 261) / 65536) * 251 < 502 := by omega
  unfold gjBarrett16
  dsimp only
  generalize hR : x.toUInt32 - ((x.toUInt32 * 261) >>> 16) * 251 = r
  rw [hR] at hr
  split
  · rename_i hge
    have hge_le : (251 : UInt32) ≤ r := hge
    have hge_nat : 251 ≤ r.toNat := UInt32.le_iff_toNat_le.mp hge_le
    rw [UInt32.toNat_toUInt8, UInt32.toNat_sub_of_le _ _ hge_le]
    have h251 : (251 : UInt32).toNat = 251 := rfl
    rw [h251, hr, Nat.mod_eq_of_lt (by omega)]
    omega
  · rename_i hlt
    have hlt_nat : r.toNat < 251 := by
      have hnot : ¬ ((251 : UInt32) ≤ r) := hlt
      rw [UInt32.le_iff_toNat_le] at hnot
      exact Nat.lt_of_not_ge hnot
    rw [UInt32.toNat_toUInt8, hr, Nat.mod_eq_of_lt (by omega)]
    omega

private theorem gjMul_exact (a b : UInt8) :
    (gjMul a b).toNat = (a.toNat * b.toNat) % 251 := by
  unfold gjMul
  rw [gjBarrett16_exact]
  have ha : a.toNat < 256 := a.toBitVec.isLt
  have hb : b.toNat < 256 := b.toBitVec.isLt
  have h1 : a.toNat * b.toNat ≤ 255 * 255 := Nat.mul_le_mul (by omega) (by omega)
  have hmul : (a.toUInt16 * b.toUInt16).toNat = a.toNat * b.toNat := by
    simp [UInt16.toNat_mul, UInt8.toNat_toUInt16]; omega
  rw [hmul]

private theorem gjAdd_can (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    (gjAdd a b).toNat < 251 := by rw [gjAdd_exact a b ha hb]; exact Nat.mod_lt _ (by decide)

private theorem gjSub_can (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    (gjSub a b).toNat < 251 := by rw [gjSub_exact a b ha hb]; exact Nat.mod_lt _ (by decide)

private theorem gjMul_can (a b : UInt8) : (gjMul a b).toNat < 251 := by
  rw [gjMul_exact]; exact Nat.mod_lt _ (by decide)

private theorem gjAdd_toF (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    toF (gjAdd a b) = toF a + toF b := by
  apply Fin.ext
  rw [toF_val _ (gjAdd_can a b ha hb), gjAdd_exact a b ha hb, Fin.val_add, toF_val a ha,
    toF_val b hb]

private theorem gjSub_toF (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    toF (gjSub a b) = toF a - toF b := by
  apply Fin.ext
  rw [toF_val _ (gjSub_can a b ha hb), gjSub_exact a b ha hb, Fin.sub_def]
  simp only [toF_val a ha, toF_val b hb]
  omega

private theorem gjMul_toF (a b : UInt8) : toF (gjMul a b) = toF a * toF b := by
  unfold toF
  rw [← toFN_mul]
  apply Fin.ext
  simp only [toFN, gjMul_exact, Nat.mod_mod]

private theorem gjInv_can (a : UInt8) : (gjInv a).toNat < 251 := by
  unfold gjInv; exact gjMul_can _ _

set_option maxRecDepth 4000 in
private theorem gjInv_mul_one : ∀ a : UInt8, a.toNat < 251 → a ≠ 0 → gjMul a (gjInv a) = 1 := by
  decide

private theorem gjInv_toF (a : UInt8) (ha : a.toNat < 251) (hne : a ≠ 0) :
    toF a * toF (gjInv a) = 1 := by
  rw [← gjMul_toF, gjInv_mul_one a ha hne]; rfl

private theorem gjInv_zero : gjInv 0 = 0 := by
  apply UInt8.toNat_inj.mp; unfold gjInv; simp only [gjMul_exact]; rfl

private theorem gjNeg_exact : ∀ a : UInt8, a.toNat < 251 →
    (gjNeg a).toNat = (251 - a.toNat) % 251 := by
  decide

private theorem gjNeg_can (a : UInt8) (ha : a.toNat < 251) : (gjNeg a).toNat < 251 := by
  rw [gjNeg_exact a ha]; exact Nat.mod_lt _ (by decide)

private theorem gjNeg_toF (a : UInt8) (ha : a.toNat < 251) : toF (gjNeg a) = - toF a := by
  apply Fin.ext
  rw [toF_val _ (gjNeg_can a ha), gjNeg_exact a ha, Fin.neg_def, toF_val a ha]

/-- The NEON / AVX2 lane formula `barrett_u16(d + (-f) * p)` of `ct_row_elim` and
    `ct_elim_or_write` equals the scalar reference `d - f * p` on canonical inputs. -/
theorem gjSimdElim_eq_scalar (d f p : UInt8) (hd : d.toNat < 251) (hf : f.toNat < 251)
    (hp : p.toNat < 251) : gjSimdElim d f p = gjSub d (gjMul f p) := by
  have hn := gjNeg_can f hf
  have hsum : (d.toUInt16 + (gjNeg f).toUInt16 * p.toUInt16).toNat =
      d.toNat + (gjNeg f).toNat * p.toNat := by
    have h1 : (gjNeg f).toNat * p.toNat ≤ 250 * 250 := Nat.mul_le_mul (by omega) (by omega)
    simp [UInt16.toNat_add, UInt16.toNat_mul, UInt8.toNat_toUInt16]; omega
  have hl_can : (gjSimdElim d f p).toNat < 251 := by
    unfold gjSimdElim; rw [gjBarrett16_exact]; exact Nat.mod_lt _ (by decide)
  apply toF_inj _ _ hl_can (gjSub_can _ _ hd (gjMul_can f p))
  have hl : toF (gjSimdElim d f p) = toF d + toF (gjNeg f) * toF p := by
    unfold toF
    rw [← toFN_mul, ← toFN_add]
    apply Fin.ext
    simp only [toFN, gjSimdElim, gjBarrett16_exact, hsum, Nat.mod_mod]
  rw [hl, gjSub_toF _ _ hd (gjMul_can f p), gjMul_toF, gjNeg_toF f hf]
  grind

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

-- Sums over `Fin 251` ---------------------------------------------------------
private def fsum : Nat → (Nat → Fin 251) → Fin 251
  | 0, _ => 0
  | n + 1, f => fsum n f + f n

private theorem fsum_congr (n : Nat) (f g : Nat → Fin 251) (h : ∀ j, j < n → f j = g j) :
    fsum n f = fsum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [fsum]
    rw [ih (fun j hj => h j (by omega)), h n (by omega)]

private theorem fsum_zero (n : Nat) (f : Nat → Fin 251) (h : ∀ j, j < n → f j = 0) :
    fsum n f = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [fsum]
    rw [ih (fun j hj => h j (by omega)), h n (by omega)]; rfl

private theorem fsum_sub (n : Nat) (f g : Nat → Fin 251) :
    fsum n (fun j => f j - g j) = fsum n f - fsum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [fsum]; rw [ih]; grind

private theorem fsum_add (n : Nat) (f g : Nat → Fin 251) :
    fsum n (fun j => f j + g j) = fsum n f + fsum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [fsum]; rw [ih]; grind

private theorem fsum_mul_left (n : Nat) (c : Fin 251) (f : Nat → Fin 251) :
    fsum n (fun j => c * f j) = c * fsum n f := by
  induction n with
  | zero => show (0 : Fin 251) = c * 0; grind
  | succ n ih => simp only [fsum]; rw [ih]; grind

private theorem fsum_single (n j0 : Nat) (f : Nat → Fin 251) (hj0 : j0 < n)
    (h : ∀ j, j < n → j ≠ j0 → f j = 0) : fsum n f = f j0 := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [fsum]
    by_cases hn : j0 = n
    · subst hn
      rw [fsum_zero j0 f (fun j hj => h j (by omega) (by omega))]; grind
    · rw [ih (by omega) (fun j hj hne => h j (by omega) hne), h n (by omega) (Ne.symm hn)]; grind

private theorem fsum_two (n j0 j1 : Nat) (f : Nat → Fin 251) (hj0 : j0 < n) (hj1 : j1 < n)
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

private theorem gjRowElimLane_eq (j len : Nat) (d f p : UInt8) (hd : d.toNat < 251)
    (hf : f.toNat < 251) (hp : p.toNat < 251) : gjRowElimLane j len d f p = gjSub d (gjMul f p) := by
  unfold gjRowElimLane
  split
  · exact gjSimdElim_eq_scalar d f p hd hf hp
  · rfl

private theorem u8_or_0 : ∀ x : UInt8, x ||| 0 = x := by decide

private theorem can_of_rows (B : Array UInt8) (m n : Nat) (hsz : B.size = m * n)
    (h : ∀ i j, i < m → j < n → (B.getD (i * n + j) 0).toNat < 251) :
    ∀ k, (B.getD k 0).toNat < 251 := by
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
private def mat (A : Array UInt8) (n i j : Nat) : Fin 251 := toF (A.getD (i * n + j) 0)

private def KerOf (A : Array UInt8) (m n : Nat) (w : Nat → Fin 251) : Prop :=
  ∀ i, i < m → fsum n (fun j => mat A n i j * w j) = 0

private theorem ker_step (M M' : Nat → Nat → Fin 251) (m n p c : Nat) (inv : Fin 251)
    (w : Nat → Fin 251) (hp : p < m) (hinv : M p c * inv = 1)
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
  canA : ∀ k, (A.getD k 0).toNat < 251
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
        ((gjElimRows s.2.2 buf1 n m c 0 0 A).getD (i * n + j) 0).toNat < 251 := by
      intro i j hi hj
      have hb1v : (buf1.getD j 0).toNat < 251 := by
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
        ((gjElimRows s.2.2 buf1 n m c 255 0 A).getD (i * n + j) 0).toNat < 251 := by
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
    (hcan : ∀ k, (A0.getD k 0).toNat < 251) :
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

/-- A returned vector: `n` canonical entries forming a kernel vector of `A0`. -/
private def GoodVec (A0 : Array UInt8) (m n : Nat) (v : Array UInt8) : Prop :=
  v.size = n ∧ (∀ j, (v.getD j 0).toNat < 251) ∧ KerOf A0 m n (fun j => toF (v.getD j 0))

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
  have hcan2 : ∀ j, (cur2.getD j 0).toNat < 251 := by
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

/-- `Σ_{j<n} a[i*n+j] * w[j]` over the naturals (no reduction); `gjDot … % 251 = 0` says that
row `i` of the row-major `rows × n` matrix `a` annihilates `w` over `F_251`. -/
def gjDot (a w : Array UInt8) (n i : Nat) : Nat → Nat
  | 0 => 0
  | j + 1 => gjDot a w n i j + (a.getD (i * n + j) 0).toNat * (w.getD j 0).toNat

private theorem gjDot_fsum (a w : Array UInt8) (n i k : Nat) :
    toFN (gjDot a w n i k) = fsum k (fun j => mat a n i j * toF (w.getD j 0)) := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [gjDot, fsum, toFN_add, toFN_mul, ih]; rfl

private theorem toFN_eq_zero (x : Nat) : toFN x = 0 ↔ x % 251 = 0 := by
  constructor
  · intro h; have := congrArg Fin.val h; simpa [toFN] using this
  · intro h; apply Fin.ext; simp [toFN, h]

/-- **Kernel soundness of `ct_right_nullspace_fixed`.** For a canonical row-major
`rows × cols` input over `F_251`, every one of the `t` returned vectors has `cols` canonical
entries and lies in the right kernel (`Y * w = 0 mod 251`) -- whatever the flag is. The flag is a
`0x00`/`0xFF` mask, and when it is `0xFF` the first returned vector is nonzero (it has an entry
equal to 1, at its free column). -/
theorem ctRightNullspaceFixed_kernel (a : Array UInt8) (rows cols t : UInt64)
    (hsz : a.size = rows.toNat * cols.toNat) (hcan : ∀ k, (a.getD k 0).toNat < 251) :
    (ctRightNullspaceFixed a rows cols t).1.size = t.toNat ∧
    ((ctRightNullspaceFixed a rows cols t).2 = 0 ∨ (ctRightNullspaceFixed a rows cols t).2 = 255) ∧
    (∀ s, s < t.toNat →
      ((ctRightNullspaceFixed a rows cols t).1.getD s #[]).size = cols.toNat ∧
      (∀ j, (((ctRightNullspaceFixed a rows cols t).1.getD s #[]).getD j 0).toNat < 251) ∧
      ∀ i, i < rows.toNat →
        gjDot a ((ctRightNullspaceFixed a rows cols t).1.getD s #[]) cols.toNat i cols.toNat
          % 251 = 0) ∧
    ((ctRightNullspaceFixed a rows cols t).2 = 255 →
      ∃ j, j < cols.toNat ∧ ((ctRightNullspaceFixed a rows cols t).1.getD 0 #[]).getD j 0 = 1) := by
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
  unfold ctRightNullspaceFixed
  dsimp only
  refine ⟨e1, ?_, fun s hs => ?_, ?_⟩
  · split
    · exact e3 0
    · exact Or.inl rfl
  · obtain ⟨g1, g2, g3⟩ := e4 s hs
    refine ⟨g1, g2, fun i hi => ?_⟩
    rw [← toFN_eq_zero, gjDot_fsum]
    exact g3 i hi
  · split
    · rename_i ht; exact e5 0 ht
    · intro h0; exact absurd h0 (by decide)

-- ============================================================================
-- Proof layer 7: `ct_solve_unique` -- swap search, elimination, column invariant
-- ============================================================================
private theorem u8_and_0 : ∀ x : UInt8, x &&& 0 = 0 := by decide
private theorem u8_and_255 : ∀ x : UInt8, x &&& 255 = x := by decide

private theorem gjCswapLoop_zero (a : Array UInt8) (lo hi j len : Nat) :
    gjCswapLoop a lo hi 0 j len = a := by
  unfold gjCswapLoop
  split
  · dsimp only
    rw [gjSel_0, gjSel_0, set_getD_self, set_getD_self]
    exact gjCswapLoop_zero a lo hi (j + 1) len
  · rfl
termination_by len - j

private theorem gjCswapRows_zero (a : Array UInt8) (w r1 r2 : Nat) :
    gjCswapRows a w r1 r2 0 = a := by
  unfold gjCswapRows
  split
  · rfl
  · exact gjCswapLoop_zero _ _ _ _ _

private theorem gjCswapLoop_spec (a : Array UInt8) (lo hi j len : Nat)
    (hlh : lo + len ≤ hi) (hsz : hi + len ≤ a.size) :
    (gjCswapLoop a lo hi 255 j len).size = a.size ∧
    ∀ idx, (gjCswapLoop a lo hi 255 j len).getD idx 0 =
      if lo + j ≤ idx ∧ idx < lo + len then a.getD (idx + (hi - lo)) 0
      else if hi + j ≤ idx ∧ idx < hi + len then a.getD (idx - (hi - lo)) 0
      else a.getD idx 0 := by
  unfold gjCswapLoop
  split
  · rename_i hj
    dsimp only
    rw [gjSel_255, gjSel_255]
    have hs1 : lo + j < a.size := by omega
    have hs2 : hi + j < (a.setIfInBounds (lo + j) (a.getD (hi + j) 0)).size := by simp; omega
    have ih := gjCswapLoop_spec ((a.setIfInBounds (lo + j) (a.getD (hi + j) 0)).setIfInBounds
      (hi + j) (a.getD (lo + j) 0)) lo hi (j + 1) len hlh (by simp; omega)
    refine ⟨by rw [ih.1]; simp, fun idx => ?_⟩
    rw [ih.2 idx]
    have e : ∀ x, ((a.setIfInBounds (lo + j) (a.getD (hi + j) 0)).setIfInBounds (hi + j)
        (a.getD (lo + j) 0)).getD x 0 = if x = hi + j then a.getD (lo + j) 0 else
          if x = lo + j then a.getD (hi + j) 0 else a.getD x 0 := by
      intro x; rw [getD_set _ _ _ _ _ hs2, getD_set _ _ _ _ _ hs1]
    rw [e, e, e]
    have hreg : idx < lo + j ∨ idx = lo + j ∨ (lo + j < idx ∧ idx < lo + len) ∨
        (lo + len ≤ idx ∧ idx < hi + j) ∨ idx = hi + j ∨ (hi + j < idx ∧ idx < hi + len) ∨
        hi + len ≤ idx := by omega
    rcases hreg with h | h | h | h | h | h | h <;> simp (disch := omega) only [ite_eq_left, ite_eq_right] <;>
      exact congrArg (fun z => a.getD z 0) (by omega)
  · rename_i hj
    refine ⟨rfl, fun idx => ?_⟩
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
termination_by len - j

private def swp (c p i : Nat) : Nat := if i = c then p else if i = p then c else i

private theorem gjCswapRows_spec (a : Array UInt8) (w m c p : Nat) (hcp : c ≤ p) (hp : p < m)
    (hsz : a.size = m * w) :
    (gjCswapRows a w c p 255).size = a.size ∧
    ∀ i j, i < m → j < w →
      (gjCswapRows a w c p 255).getD (i * w + j) 0 = a.getD (swp c p i * w + j) 0 := by
  unfold gjCswapRows
  split
  · rename_i hcp'
    subst hcp'
    refine ⟨rfl, fun i j _ _ => ?_⟩
    unfold swp
    by_cases h : i = c
    · subst h; rw [ite_eq_left rfl]
    · rw [ite_eq_right h, ite_eq_right h]
  · rename_i hne
    have hlt : c < p := by omega
    dsimp only
    rw [ite_eq_left hlt, ite_eq_left hlt]
    have hcw : c * w + w ≤ p * w := row_end_le c p w hlt
    have hpw : p * w + w ≤ a.size := by rw [hsz]; exact row_end_le p m w hp
    obtain ⟨h1, h2⟩ := gjCswapLoop_spec a (c * w) (p * w) 0 w hcw hpw
    refine ⟨h1, fun i j hi hj => ?_⟩
    rw [h2]
    by_cases hic : i = c
    · subst hic
      rw [ite_eq_left ⟨by omega, by omega⟩]
      unfold swp; rw [ite_eq_left rfl]
      exact congrArg (fun z => a.getD z 0) (by omega)
    · have hr1 : ¬ (c * w + 0 ≤ i * w + j ∧ i * w + j < c * w + w) := by
        rw [Nat.add_zero]; exact fun h => hic ((row_range i c j w hj).mp h)
      rw [ite_eq_right hr1]
      by_cases hip : i = p
      · subst hip
        rw [ite_eq_left ⟨by omega, by omega⟩]
        unfold swp; rw [ite_eq_right hic, ite_eq_left rfl]
        exact congrArg (fun z => a.getD z 0) (by omega)
      · have hr2 : ¬ (p * w + 0 ≤ i * w + j ∧ i * w + j < p * w + w) := by
          rw [Nat.add_zero]; exact fun h => hip ((row_range i p j w hj).mp h)
        rw [ite_eq_right hr2]
        unfold swp; rw [ite_eq_right hic, ite_eq_right hip]

private theorem gjSolveSwapSearch_found (w m c i : Nat) (aug : Array UInt8) :
    gjSolveSwapSearch w m c i 255 aug = (255, aug) := by
  unfold gjSolveSwapSearch
  split
  · dsimp only
    have e1 : ~~~(255 : UInt8) &&& gjNonzeroMask (aug.getD (i * w + c) 0) = 0 := by
      rw [gjNonzeroMask_eq]; generalize (aug.getD (i * w + c) 0 != 0) = b; cases b <;> decide
    have e2 : (255 : UInt8) ||| gjNonzeroMask (aug.getD (i * w + c) 0) = 255 := by
      rw [gjNonzeroMask_eq]; generalize (aug.getD (i * w + c) 0 != 0) = b; cases b <;> decide
    rw [e1, e2, gjCswapRows_zero]
    exact gjSolveSwapSearch_found w m c (i + 1) aug
  · rfl
termination_by m - i

private theorem gjSolveSwapSearch_spec (w m c i : Nat) (aug : Array UInt8) (Q : Nat → Bool)
    (hQ : ∀ q, Q q = (aug.getD (q * w + c) 0 != 0)) :
    gjSolveSwapSearch w m c i 0 aug =
      match firstIdx Q i m with
      | some p => (255, gjCswapRows aug w c p 255)
      | none => (0, aug) := by
  unfold gjSolveSwapSearch
  split
  · rename_i hi
    dsimp only
    rw [firstIdx_step Q i m hi, gjNonzeroMask_eq, ← hQ i]
    cases hq : Q i
    · rw [gjM_false, show ~~~(0 : UInt8) &&& 0 = 0 by decide, show (0 : UInt8) ||| 0 = 0 by decide,
        gjCswapRows_zero]
      exact gjSolveSwapSearch_spec w m c (i + 1) aug Q hQ
    · rw [gjM_true, show ~~~(0 : UInt8) &&& 255 = 255 by decide,
        show (0 : UInt8) ||| 255 = 255 by decide, gjSolveSwapSearch_found]
      rfl
  · rename_i hi
    unfold firstIdx; rw [dite_eq_right hi]
termination_by m - i

private theorem gjMapRange_can (g : Nat → UInt8 → UInt8) (a : Array UInt8) (j hi : Nat)
    (hg : ∀ k x, x.toNat < 251 → (g k x).toNat < 251) (ha : ∀ k, (a.getD k 0).toNat < 251) :
    ∀ k, ((gjMapRange g a j hi).getD k 0).toNat < 251 := by
  unfold gjMapRange
  split
  · apply gjMapRange_can g _ (j + 1) hi hg
    intro k
    by_cases hj : j < a.size
    · rw [getD_set _ _ _ _ _ hj]
      by_cases hkj : k = j
      · rw [ite_eq_left hkj]; exact hg _ _ (ha j)
      · rw [ite_eq_right hkj]; exact ha k
    · have : a.setIfInBounds j (g j (a.getD j 0)) = a := by
        unfold Array.setIfInBounds; rw [dite_eq_right hj]
      rw [this]; exact ha k
  · exact ha
termination_by hi - j

private theorem gjRowElimLane_can (j len : Nat) (d f p : UInt8) (hd : d.toNat < 251)
    (hf : f.toNat < 251) (hp : p.toNat < 251) : (gjRowElimLane j len d f p).toNat < 251 := by
  rw [gjRowElimLane_eq _ _ _ _ _ hd hf hp]; exact gjSub_can _ _ hd (gjMul_can _ _)

private theorem gjSolveElimRows_can (w m c : Nat) (pivBuf : Array UInt8) (i : Nat)
    (aug : Array UInt8) (hpb : ∀ k, (pivBuf.getD k 0).toNat < 251)
    (ha : ∀ k, (aug.getD k 0).toNat < 251) :
    (gjSolveElimRows w m c pivBuf i aug).size = aug.size ∧
    ∀ k, ((gjSolveElimRows w m c pivBuf i aug).getD k 0).toNat < 251 := by
  unfold gjSolveElimRows
  split
  · split
    · exact gjSolveElimRows_can w m c pivBuf (i + 1) aug hpb ha
    · dsimp only
      have hc := gjMapRange_can (fun idx x => gjRowElimLane (idx - (i * w + c)) (w - c) x
        (aug.getD (i * w + c) 0) (pivBuf.getD (c + (idx - (i * w + c))) 0)) aug (i * w + c)
        (i * w + w) (fun _ _ hx => gjRowElimLane_can _ _ _ _ _ hx (ha _) (hpb _)) ha
      have ih := gjSolveElimRows_can w m c pivBuf (i + 1) _ hpb hc
      exact ⟨by rw [ih.1, gjMapRange_size], ih.2⟩
  · exact ⟨rfl, ha⟩
termination_by m - i

private theorem gjSolveElimRows_spec (w m c : Nat) (pivBuf : Array UInt8) (i0 : Nat)
    (aug : Array UInt8) (hsz : aug.size = m * w) (hc : c < w) :
    ∀ i j, i < m → j < w → (gjSolveElimRows w m c pivBuf i0 aug).getD (i * w + j) 0 =
      if i0 ≤ i ∧ i ≠ c ∧ c ≤ j then
        gjRowElimLane (j - c) (w - c) (aug.getD (i * w + j) 0) (aug.getD (i * w + c) 0)
          (pivBuf.getD j 0)
      else aug.getD (i * w + j) 0 := by
  unfold gjSolveElimRows
  split
  · rename_i hi0
    split
    · rename_i hic
      intro i j hi hj
      rw [gjSolveElimRows_spec w m c pivBuf (i0 + 1) aug hsz hc i j hi hj]
      have : (i0 + 1 ≤ i ∧ i ≠ c ∧ c ≤ j) ↔ (i0 ≤ i ∧ i ≠ c ∧ c ≤ j) := by omega
      simp only [this]
    · rename_i hic
      dsimp only
      intro i j hi hj
      have hhi : i0 * w + w ≤ aug.size := by rw [hsz]; exact row_end_le i0 m w hi0
      rw [gjSolveElimRows_spec w m c pivBuf (i0 + 1) _ (by rw [gjMapRange_size, hsz]) hc i j hi hj,
        gjMapRange_getD _ _ _ _ _ hhi, gjMapRange_getD _ _ _ _ _ hhi]
      by_cases h : i = i0
      · subst h
        rw [ite_eq_right (show ¬ (i + 1 ≤ i ∧ i ≠ c ∧ c ≤ j) by omega)]
        by_cases hcj : c ≤ j
        · rw [ite_eq_left (show i * w + c ≤ i * w + j ∧ i * w + j < i * w + w by omega),
            ite_eq_left ⟨Nat.le_refl _, hic, hcj⟩]
          have e1 : i * w + j - (i * w + c) = j - c := by omega
          have e2 : c + (j - c) = j := by omega
          rw [e1, e2]
        · rw [ite_eq_right (show ¬ (i * w + c ≤ i * w + j ∧ i * w + j < i * w + w) by omega),
            ite_eq_right (show ¬ (i ≤ i ∧ i ≠ c ∧ c ≤ j) by omega)]
      · have hr : ∀ jj, jj < w → ¬ (i0 * w + c ≤ i * w + jj ∧ i * w + jj < i0 * w + w) := by
          intro jj hjj h'
          exact h ((row_range i i0 jj w hjj).mp ⟨by omega, h'.2⟩)
        rw [ite_eq_right (hr j hj), ite_eq_right (hr c hc)]
        have : (i0 + 1 ≤ i ∧ i ≠ c ∧ c ≤ j) ↔ (i0 ≤ i ∧ i ≠ c ∧ c ≤ j) := by omega
        simp only [this]
  · intro i j _ _
    rw [ite_eq_right (by omega)]
termination_by m - i0

private theorem row_range' (i c j n : Nat) (hj : j < n) :
    (c * n + c ≤ i * n + j ∧ i * n + j < c * n + n) ↔ (i = c ∧ c ≤ j) := by
  constructor
  · intro ⟨h1, h2⟩
    have hi : i = c := (row_range i c j n hj).mp ⟨by omega, h2⟩
    subst hi; exact ⟨rfl, by omega⟩
  · rintro ⟨rfl, h⟩; omega

private theorem ker_swap (S aug : Array UInt8) (m w c p : Nat) (hcp : c ≤ p) (hpm : p < m)
    (hS : ∀ i j, i < m → j < w → S.getD (i * w + j) 0 = aug.getD (swp c p i * w + j) 0)
    (v : Nat → Fin 251) (hv : KerOf S m w v) : KerOf aug m w v := by
  intro i hi
  have hsi : swp c p i < m := by
    unfold swp
    by_cases h1 : i = c
    · rw [ite_eq_left h1]; exact hpm
    · rw [ite_eq_right h1]; by_cases h2 : i = p
      · rw [ite_eq_left h2]; omega
      · rw [ite_eq_right h2]; exact hi
  have hss : swp c p (swp c p i) = i := by
    unfold swp
    by_cases h1 : i = c
    · subst h1; rw [ite_eq_left rfl]
      by_cases h3 : p = i
      · rw [ite_eq_left h3, h3]
      · rw [ite_eq_right h3, ite_eq_left rfl]
    · rw [ite_eq_right h1]
      by_cases h2 : i = p
      · subst h2; rw [ite_eq_left rfl, ite_eq_left rfl]
      · rw [ite_eq_right h2, ite_eq_right h1, ite_eq_right h2]
  rw [← hv (swp c p i) hsi]
  apply fsum_congr; intro j hj
  unfold mat; rw [hS _ j hsi hj, hss]

private theorem F_zm (x : Fin 251) : 0 * x = 0 := by grind
private theorem F1 (a b x : Fin 251) : a - b * (0 * x) = a := by grind
private theorem F2 (a : Fin 251) : a - a * 1 = 0 := by grind

private structure SInv (aug0 : Array UInt8) (w m c : Nat) (fr : UInt8) (aug : Array UInt8) :
    Prop where
  sz : aug.size = m * w
  can : ∀ idx, (aug.getD idx 0).toNat < 251
  mfr : IsM fr
  full : fr = 255 → c ≤ m ∧ (∀ v, KerOf aug m w v → KerOf aug0 m w v) ∧
    ∀ i j, i < m → j < c → mat aug w i j = if i = j then 1 else 0

private theorem sstep (aug0 aug pivBuf : Array UInt8) (w m c : Nat) (fr : UInt8) (hcw : c < w)
    (hpb : pivBuf.size = w) (hpbc : ∀ k, (pivBuf.getD k 0).toNat < 251)
    (h : SInv aug0 w m c fr aug) :
    let s := gjSolveSwapSearch w m c c 0 aug
    let inv := gjInv (s.2.getD (c * w + c) 0)
    let aug1 := gjMapRange (fun _ x => gjMul x inv) s.2 (c * w + c) (c * w + w)
    let pivBuf' := gjMapRange (fun j _ => aug1.getD (c * w + j) 0) pivBuf c w
    SInv aug0 w m (c + 1) (fr &&& s.1) (gjSolveElimRows w m c pivBuf' 0 aug1) ∧
      pivBuf'.size = w ∧ ∀ k, (pivBuf'.getD k 0).toNat < 251 := by
  intro s inv aug1 pivBuf'
  obtain ⟨sz, can, mfr, full⟩ := h
  let Q : Nat → Bool := fun q => aug.getD (q * w + c) 0 != 0
  have hs := gjSolveSwapSearch_spec w m c c aug Q (fun _ => rfl)
  have hpbs : pivBuf'.size = w := by simp only [pivBuf', gjMapRange_size]; exact hpb
  have hs2 : s.2.size = m * w ∧ (∀ k, (s.2.getD k 0).toNat < 251) ∧ IsM s.1 := by
    cases hfi : firstIdx Q c m with
    | none =>
      have e : s = (0, aug) := by simp only [s, hs, hfi]
      rw [e]; exact ⟨sz, can, Or.inl rfl⟩
    | some p =>
      obtain ⟨hcp, hpm, -, -⟩ := firstIdx_some Q c m p hfi
      have e : s = (255, gjCswapRows aug w c p 255) := by simp only [s, hs, hfi]
      rw [e]
      obtain ⟨h1, h2⟩ := gjCswapRows_spec aug w m c p hcp hpm sz
      exact ⟨by rw [h1, sz], can_of_rows _ m w (by rw [h1, sz])
        (fun i j hi hj => by rw [h2 i j hi hj]; exact can _), Or.inr rfl⟩
  have ha1c : ∀ k, (aug1.getD k 0).toNat < 251 :=
    gjMapRange_can _ _ _ _ (fun _ _ _ => gjMul_can _ _) hs2.2.1
  have ha1s : aug1.size = m * w := by simp only [aug1, gjMapRange_size]; exact hs2.1
  have hpbc' : ∀ k, (pivBuf'.getD k 0).toNat < 251 :=
    gjMapRange_can _ _ _ _ (fun _ _ _ => ha1c _) hpbc
  have hel := gjSolveElimRows_can w m c pivBuf' 0 aug1 hpbc' ha1c
  have hfrM : IsM (fr &&& s.1) := by
    rw [IsM_eq _ mfr, IsM_eq _ hs2.2.2, gjM_and]; exact IsM_gjM _
  refine ⟨⟨by rw [hel.1, ha1s], hel.2, hfrM, fun hfr => ?_⟩, hpbs, hpbc'⟩
  cases hfi : firstIdx Q c m with
  | none =>
    exfalso
    have e : s.1 = 0 := by simp only [s, hs, hfi]
    rw [e, u8_and_0] at hfr; exact absurd hfr (by decide)
  | some p =>
    obtain ⟨hcp, hpm, hQp, -⟩ := firstIdx_some Q c m p hfi
    have e : s = (255, gjCswapRows aug w c p 255) := by simp only [s, hs, hfi]
    have hfr1 : fr = 255 := by
      rw [e] at hfr; dsimp only at hfr; rw [u8_and_255] at hfr; exact hfr
    obtain ⟨-, hker, hid⟩ := full hfr1
    have hcm : c < m := by omega
    let S := gjCswapRows aug w c p 255
    have es2 : s.2 = S := by rw [e]
    obtain ⟨hS1, hS2⟩ := gjCswapRows_spec aug w m c p hcp hpm sz
    have hScan : ∀ k, (S.getD k 0).toNat < 251 := by rw [← es2]; exact hs2.2.1
    have hpiv : S.getD (c * w + c) 0 = aug.getD (p * w + c) 0 := by
      rw [hS2 c c hcm hcw]; unfold swp; rw [ite_eq_left rfl]
    have hpivnz : aug.getD (p * w + c) 0 ≠ 0 := by
      simp only [Q, bne_iff_ne, ne_eq] at hQp; exact hQp
    have hinvE : inv = gjInv (S.getD (c * w + c) 0) := by simp only [inv, es2]
    have hinvF : mat S w c c * toF inv = 1 := by
      unfold mat; rw [hinvE]
      exact gjInv_toF _ (hScan _) (by rw [hpiv]; exact hpivnz)
    have hhi : c * w + w ≤ s.2.size := by rw [hs2.1]; exact row_end_le c m w hcm
    have ha1 : ∀ i j, i < m → j < w → aug1.getD (i * w + j) 0 =
        if i = c ∧ c ≤ j then gjMul (S.getD (i * w + j) 0) inv else S.getD (i * w + j) 0 := by
      intro i j _ hj
      simp only [aug1]
      rw [gjMapRange_getD _ _ _ _ _ hhi]
      by_cases hh : i = c ∧ c ≤ j
      · rw [ite_eq_left ((row_range' i c j w hj).mpr hh), ite_eq_left hh, es2]
      · rw [ite_eq_right (fun h' => hh ((row_range' i c j w hj).mp h')), ite_eq_right hh, es2]
    have hpb' : ∀ j, c ≤ j → j < w → pivBuf'.getD j 0 = aug1.getD (c * w + j) 0 := by
      intro j hcj hj
      simp only [pivBuf']
      rw [gjMapRange_getD _ _ _ _ _ (by omega), ite_eq_left ⟨hcj, hj⟩]
    have ha2 := gjSolveElimRows_spec w m c pivBuf' 0 aug1 ha1s hcw
    have hMc0 : ∀ j, j < c → mat S w c j = 0 := by
      intro j hj
      unfold mat; rw [hS2 c j hcm (by omega)]; unfold swp; rw [ite_eq_left rfl]
      have := hid p j hpm hj
      unfold mat at this; rw [this, ite_eq_right (by omega)]
    have hM' : ∀ i j, i < m → j < w →
        mat (gjSolveElimRows w m c pivBuf' 0 aug1) w i j =
          if i = c then mat S w c j * toF inv
          else mat S w i j - mat S w i c * (mat S w c j * toF inv) := by
      intro i j hi hj
      have e2 := ha2 i j hi hj
      by_cases hic : i = c
      · subst hic
        rw [ite_eq_right (show ¬ (0 ≤ i ∧ i ≠ i ∧ i ≤ j) by omega), ha1 i j hi hj] at e2
        rw [ite_eq_left rfl]
        unfold mat; rw [e2]
        by_cases hcj : i ≤ j
        · rw [ite_eq_left ⟨rfl, hcj⟩, gjMul_toF]
        · rw [ite_eq_right (by omega)]
          have h0 := hMc0 j (by omega)
          unfold mat at h0; rw [h0, F_zm]
      · rw [ite_eq_right hic]
        by_cases hcj : c ≤ j
        · rw [ite_eq_left ⟨Nat.zero_le _, hic, hcj⟩, ha1 i j hi hj, ha1 i c hi hcw,
            ite_eq_right (by omega), ite_eq_right (by omega), hpb' j hcj hj, ha1 c j hcm hj,
            ite_eq_left ⟨rfl, hcj⟩,
            gjRowElimLane_eq _ _ _ _ _ (hScan _) (hScan _) (gjMul_can _ _)] at e2
          unfold mat; rw [e2, gjSub_toF _ _ (hScan _) (gjMul_can _ _), gjMul_toF, gjMul_toF]
        · rw [ite_eq_right (by omega), ha1 i j hi hj, ite_eq_right (by omega)] at e2
          rw [hMc0 j (by omega)]
          unfold mat; rw [e2, F1]
    have hker' : ∀ v, KerOf (gjSolveElimRows w m c pivBuf' 0 aug1) m w v → KerOf aug0 m w v := by
      intro v hv
      apply hker
      apply ker_swap S aug m w c p hcp hpm hS2 v
      exact ker_step (mat S w) (mat (gjSolveElimRows w m c pivBuf' 0 aug1) w) m w c c (toF inv)
        v hcm hinvF hM' hv
    refine ⟨by omega, hker', fun i j hi hj => ?_⟩
    rw [hM' i j hi (by omega)]
    by_cases hjc : j = c
    · subst hjc
      by_cases hic : i = j
      · subst hic; rw [ite_eq_left rfl, ite_eq_left rfl, hinvF]
      · rw [ite_eq_right hic, ite_eq_right hic, hinvF, F2]
    · have hjc' : j < c := by omega
      rw [hMc0 j hjc']
      by_cases hic : i = c
      · subst hic; rw [ite_eq_left rfl, ite_eq_right (by omega), F_zm]
      · rw [ite_eq_right hic]
        have hsame : mat S w i j = mat aug w (swp c p i) j := by
          unfold mat; rw [hS2 i j hi (by omega)]
        have hsw : swp c p i < m := by
          unfold swp; rw [ite_eq_right hic]; split
          · exact hcm
          · exact hi
        rw [hsame, hid (swp c p i) j hsw hjc']
        unfold swp; rw [ite_eq_right hic]
        by_cases hip : i = p
        · rw [ite_eq_left hip, ite_eq_right (show ¬ c = j by omega), ite_eq_right (show ¬ i = j by omega), F1]
        · rw [ite_eq_right hip, F1]

private theorem gjSolveCols_inv (w m k c : Nat) (fr : UInt8) (pivBuf aug aug0 : Array UInt8)
    (hkw : k < w) (hck : c ≤ k) (hpb : pivBuf.size = w)
    (hpbc : ∀ k, (pivBuf.getD k 0).toNat < 251) (h : SInv aug0 w m c fr aug) :
    SInv aug0 w m k (gjSolveCols w m k c fr pivBuf aug).1 (gjSolveCols w m k c fr pivBuf aug).2 := by
  unfold gjSolveCols
  split
  · rename_i hc
    dsimp only
    have hst := sstep aug0 aug pivBuf w m c fr (by omega) hpb hpbc h
    dsimp only at hst
    exact gjSolveCols_inv w m k (c + 1) _ _ _ aug0 hkw (by omega) hst.2.1 hst.2.2 hst.1
  · have : c = k := by omega
    subst this; exact h
termination_by k - c

-- ============================================================================
-- Proof layer 8: augmented build, consistency, read-out, solver soundness
-- ============================================================================
private theorem gjBuildAug_spec (a b : Array UInt8) (m k i0 : Nat) (aug : Array UInt8)
    (hsz : aug.size = m * (k + 1)) :
    (gjBuildAug a b m k i0 aug).size = m * (k + 1) ∧
    ∀ i j, i < m → j < k + 1 → (gjBuildAug a b m k i0 aug).getD (i * (k + 1) + j) 0 =
      if i0 ≤ i then (if j < k then a.getD (i * k + j) 0 else b.getD i 0)
      else aug.getD (i * (k + 1) + j) 0 := by
  unfold gjBuildAug
  split
  · rename_i hi0
    dsimp only
    have hhi : i0 * (k + 1) + k ≤ aug.size := by
      have := row_end_le i0 m (k + 1) hi0; rw [hsz]; omega
    have hs1 : (gjMapRange (fun idx _ => a.getD (i0 * k + (idx - i0 * (k + 1))) 0) aug
        (i0 * (k + 1)) (i0 * (k + 1) + k)).size = m * (k + 1) := by rw [gjMapRange_size, hsz]
    have hlt : i0 * (k + 1) + k < (gjMapRange (fun idx _ => a.getD (i0 * k + (idx - i0 * (k + 1))) 0)
        aug (i0 * (k + 1)) (i0 * (k + 1) + k)).size := by
      rw [hs1]; have := row_end_le i0 m (k + 1) hi0; omega
    have ih := gjBuildAug_spec a b m k (i0 + 1)
      ((gjMapRange (fun idx _ => a.getD (i0 * k + (idx - i0 * (k + 1))) 0) aug
        (i0 * (k + 1)) (i0 * (k + 1) + k)).setIfInBounds (i0 * (k + 1) + k) (b.getD i0 0))
      (by rw [Array.size_setIfInBounds, hs1])
    refine ⟨ih.1, fun i j hi hj => ?_⟩
    rw [ih.2 i j hi hj, getD_set _ _ _ _ _ hlt, gjMapRange_getD _ _ _ _ _ hhi]
    by_cases h : i = i0
    · subst h
      rw [ite_eq_right (show ¬ (i + 1 ≤ i) by omega), ite_eq_left (Nat.le_refl _)]
      by_cases hjk : j < k
      · rw [ite_eq_right (show ¬ (i * (k + 1) + j = i * (k + 1) + k) by omega),
          ite_eq_left (show i * (k + 1) ≤ i * (k + 1) + j ∧ i * (k + 1) + j < i * (k + 1) + k by omega),
          ite_eq_left hjk]
        exact congrArg (fun z => a.getD z 0) (by omega)
      · rw [ite_eq_left (show i * (k + 1) + j = i * (k + 1) + k by omega), ite_eq_right hjk]
    · have hr : ¬ (i * (k + 1) + j = i0 * (k + 1) + k) := by
        intro e; exact h (idx_inj i i0 j k (k + 1) hj (by omega) e).1
      have hr2 : ¬ (i0 * (k + 1) ≤ i * (k + 1) + j ∧ i * (k + 1) + j < i0 * (k + 1) + k) := by
        intro h'; exact h ((row_range i i0 j (k + 1) hj).mp ⟨h'.1, by omega⟩)
      rw [ite_eq_right hr, ite_eq_right hr2]
      by_cases h2 : i0 + 1 ≤ i
      · rw [ite_eq_left h2, ite_eq_left (show i0 ≤ i by omega)]
      · rw [ite_eq_right h2, ite_eq_right (show ¬ i0 ≤ i by omega)]
  · rename_i hi0
    refine ⟨hsz, fun i j hi _ => ?_⟩
    rw [ite_eq_right (by omega)]
termination_by m - i0

private theorem gjConsistent_spec (aug : Array UInt8) (w m k i : Nat) (acc : UInt8)
    (hacc : IsM acc) :
    IsM (gjConsistent aug w m k i acc) ∧
    (gjConsistent aug w m k i acc = 255 →
      acc = 255 ∧ ∀ q, i ≤ q → q < m → aug.getD (q * w + k) 0 = 0) := by
  unfold gjConsistent
  split
  · rename_i hi
    have hacc' : IsM (acc &&& gjZeroMask (aug.getD (i * w + k) 0)) := by
      rw [IsM_eq _ hacc, gjZeroMask_eq, gjM_and]; exact IsM_gjM _
    have ih := gjConsistent_spec aug w m k (i + 1) _ hacc'
    refine ⟨ih.1, fun h255 => ?_⟩
    obtain ⟨h1, h2⟩ := ih.2 h255
    rw [IsM_eq _ hacc, gjZeroMask_eq, gjM_and, gjM_eq_255, Bool.and_eq_true] at h1
    refine ⟨by rw [IsM_eq _ hacc, h1.1]; rfl, fun q hq1 hq2 => ?_⟩
    by_cases hq : q = i
    · subst hq; simpa using h1.2
    · exact h2 q (by omega) hq2
  · exact ⟨hacc, fun h => ⟨h, fun q h1 h2 => absurd h2 (by omega)⟩⟩
termination_by m - i

private theorem getD_push (x : Array UInt8) (v : UInt8) (j : Nat) :
    (x.push v).getD j 0 = if j < x.size then x.getD j 0 else if j = x.size then v else 0 := by
  unfold Array.getD
  simp only [Array.size_push]
  by_cases h1 : j < x.size
  · simp [h1, Array.getElem_push, Nat.lt_succ_of_lt h1]
  · by_cases h2 : j = x.size
    · subst h2; simp
    · have : ¬ j < x.size + 1 := by omega
      simp [h1, h2, this]

private theorem gjReadX_spec (aug : Array UInt8) (w k i : Nat) (x : Array UInt8)
    (hx : x.size = i) (hik : i ≤ k) :
    (gjReadX aug w k i x).size = k ∧ ∀ j, j < k →
      (gjReadX aug w k i x).getD j 0 = if j < i then x.getD j 0 else aug.getD (j * w + k) 0 := by
  unfold gjReadX
  split
  · rename_i hi
    have ih := gjReadX_spec aug w k (i + 1) (x.push (aug.getD (i * w + k) 0))
      (by simp [hx]) (by omega)
    refine ⟨ih.1, fun j hj => ?_⟩
    rw [ih.2 j hj, getD_push, hx]
    by_cases h1 : j < i
    · rw [ite_eq_left (by omega), ite_eq_left h1, ite_eq_left h1]
    · by_cases h2 : j = i
      · subst h2; rw [ite_eq_left (by omega), ite_eq_right h1, ite_eq_left rfl, ite_eq_right h1]
      · rw [ite_eq_right (by omega), ite_eq_right h1]
  · rename_i hi
    have : i = k := by omega
    subst this
    refine ⟨hx, fun j hj => ?_⟩
    rw [ite_eq_left (by omega)]
termination_by k - i

private theorem F3 (X B : Fin 251) (h : X + B * 250 = 0) : X = B := by grind
private theorem F4 (X : Fin 251) : X + X * 250 = 0 := by grind
private theorem F5 : (0 : Fin 251) + 0 * 250 = 0 := by decide

/-- **Soundness of `ct_solve_unique`.** For canonical inputs (`a` read as a row-major
`rows × cols` matrix, `b` of length `rows`), the returned `x` always has `cols` canonical entries
and the flag is a `0x00`/`0xFF` mask; when the flag is `0xFF`, `x` solves the system:
`Σ_j a[i*cols+j] * x[j] ≡ b[i] (mod 251)` for every row `i`. -/
theorem ctSolveUnique_sound (a b : Array UInt8) (rows cols : UInt64)
    (hac : ∀ k, (a.getD k 0).toNat < 251) (hbc : ∀ k, (b.getD k 0).toNat < 251) :
    (ctSolveUnique a b rows cols).1.size = cols.toNat ∧
    (∀ j, ((ctSolveUnique a b rows cols).1.getD j 0).toNat < 251) ∧
    ((ctSolveUnique a b rows cols).2 = 0 ∨ (ctSolveUnique a b rows cols).2 = 255) ∧
    ((ctSolveUnique a b rows cols).2 = 255 → ∀ i, i < rows.toNat →
      gjDot a (ctSolveUnique a b rows cols).1 cols.toNat i cols.toNat % 251 =
        (b.getD i 0).toNat) := by
  unfold ctSolveUnique
  dsimp only
  generalize rows.toNat = m
  generalize cols.toNat = k
  have hz : ∀ (N q : Nat), (Array.replicate N (0 : UInt8)).getD q 0 = 0 := by
    intro N q; rw [getD_replicate]; split <;> rfl
  obtain ⟨hb1, hb2⟩ := gjBuildAug_spec a b m k 0 (Array.replicate (m * (k + 1)) 0) (by simp)
  simp only [Nat.zero_le, ite_true] at hb2
  have hcan0 := can_of_rows _ m (k + 1) hb1 (fun i j hi hj => by
    rw [hb2 i j hi hj]; split
    · exact hac _
    · exact hbc _)
  have hinit : SInv (gjBuildAug a b m k 0 (Array.replicate (m * (k + 1)) 0)) (k + 1) m 0 255
      (gjBuildAug a b m k 0 (Array.replicate (m * (k + 1)) 0)) :=
    ⟨hb1, hcan0, Or.inr rfl, fun _ => ⟨Nat.zero_le _, fun _ h => h, fun _ _ _ h => absurd h (by omega)⟩⟩
  have hS := gjSolveCols_inv (k + 1) m k 0 255 (Array.replicate (k + 1) 0) _ _ (by omega)
    (Nat.zero_le _) (by simp) (fun q => by rw [hz]; decide) hinit
  generalize gjSolveCols (k + 1) m k 0 255 (Array.replicate (k + 1) 0)
    (gjBuildAug a b m k 0 (Array.replicate (m * (k + 1)) 0)) = r at hS
  obtain ⟨_, scan, smfr, sfull⟩ := hS
  obtain ⟨hc1, hc2⟩ := gjConsistent_spec r.2 (k + 1) m k k 255 (Or.inr rfl)
  obtain ⟨hx1, hx2⟩ := gjReadX_spec r.2 (k + 1) k 0 #[] rfl (Nat.zero_le _)
  simp only [Nat.not_lt_zero, ite_false] at hx2
  have hxc : ∀ j, ((gjReadX r.2 (k + 1) k 0 #[]).getD j 0).toNat < 251 := by
    intro j
    by_cases hj : j < k
    · rw [hx2 j hj]; exact scan _
    · unfold Array.getD; rw [dite_eq_right (by omega)]; decide
  refine ⟨hx1, hxc, ?_, fun hflag i hi => ?_⟩
  · rw [IsM_eq _ smfr, IsM_eq _ hc1, gjM_and]; exact IsM_gjM _
  · have hfr : r.1 = 255 ∧ gjConsistent r.2 (k + 1) m k k 255 = 255 := by
      rw [IsM_eq _ smfr, IsM_eq _ hc1, gjM_and, gjM_eq_255, Bool.and_eq_true] at hflag
      exact ⟨by rw [IsM_eq _ smfr, hflag.1]; rfl, by rw [IsM_eq _ hc1, hflag.2]; rfl⟩
    obtain ⟨hkm, hker, hid⟩ := sfull hfr.1
    have hcons := (hc2 hfr.2).2
    let x := gjReadX r.2 (k + 1) k 0 #[]
    let v : Nat → Fin 251 := fun j => if j < k then toF (x.getD j 0) else 250
    have hkv : KerOf r.2 m (k + 1) v := by
      intro i' hi'
      show fsum k (fun j => mat r.2 (k + 1) i' j * v j) + mat r.2 (k + 1) i' k * v k = 0
      have hvk : v k = 250 := by simp only [v]; rw [ite_eq_right (Nat.lt_irrefl _)]
      rw [hvk]
      by_cases hik : i' < k
      · rw [fsum_single k i' _ hik (fun j hj hji => by
            rw [hid i' j hi' hj, ite_eq_right (Ne.symm hji)]; grind)]
        rw [hid i' i' hi' hik, ite_eq_left rfl]
        have : v i' = mat r.2 (k + 1) i' k := by
          simp only [v, x]; rw [ite_eq_left hik, hx2 i' hik]; rfl
        rw [this]
        exact (by grind : ∀ X : Fin 251, 1 * X + X * 250 = 0) _
      · rw [fsum_zero k _ (fun j hj => by rw [hid i' j hi' hj, ite_eq_right (by omega)]; grind)]
        have : mat r.2 (k + 1) i' k = 0 := by
          unfold mat; rw [hcons i' (by omega) hi']; rfl
        rw [this]; exact F5
    have h0 := hker v hkv i hi
    change fsum k (fun j => mat (gjBuildAug a b m k 0 (Array.replicate (m * (k + 1)) 0)) (k + 1) i j * v j) +
      mat (gjBuildAug a b m k 0 (Array.replicate (m * (k + 1)) 0)) (k + 1) i k * v k = 0 at h0
    have hvk : v k = 250 := by simp only [v]; rw [ite_eq_right (Nat.lt_irrefl _)]
    have hmk : mat (gjBuildAug a b m k 0 (Array.replicate (m * (k + 1)) 0)) (k + 1) i k =
        toF (b.getD i 0) := by
      unfold mat; rw [hb2 i k hi (by omega), ite_eq_right (Nat.lt_irrefl _)]
    have hsum : fsum k (fun j => mat (gjBuildAug a b m k 0 (Array.replicate (m * (k + 1)) 0))
        (k + 1) i j * v j) = fsum k (fun j => mat a k i j * toF (x.getD j 0)) := by
      apply fsum_congr; intro j hj
      unfold mat; rw [hb2 i j hi (by omega), ite_eq_left hj]
      simp only [v]; rw [ite_eq_left hj]
    rw [hvk, hmk, hsum] at h0
    have h1 := F3 _ _ h0
    rw [← gjDot_fsum] at h1
    have h2 := congrArg Fin.val h1
    rw [toF_val _ (hbc i)] at h2
    simpa [toFN] using h2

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
    rw [ih.2 j, getD_push, hi]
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
/-- Entry `p` of `Σ_{i<k} x_i M_i` over `ℕ` (unreduced); `Ms[i]` is `M_i` as a flat array. -/
def decLin (Ms : Array (Array UInt8)) (x : Array UInt8) : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, p => decLin Ms x k p + (x.getD k 0).toNat * ((Ms.getD k #[]).getD p 0).toNat

/-- `e_hat = C - Σ_i x_i M_i (mod 251)` over the `nn` ciphertext entries (Step 5 and the
`e_hat` side of the FO check). -/
def decEhat (C : Array UInt8) (Ms : Array (Array UInt8)) (x : Array UInt8) (K nn : Nat) :
    Array UInt8 :=
  Array.ofFn (n := nn) fun p =>
    (((C.getD p.1 0).toNat + 251 - decLin Ms x K p.1 % 251) % 251).toUInt8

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
(`o × o`); `(A1, b1)`, `(A2, b2)` are the two `rows × K` linear systems that Steps 2-3 build
from the returned kernel vectors (their construction is not modeled). `errOf x` stands for the
`n × n` error `E' = U' V'^T` that SHAKE256(E, pk_hash, x) expands to, `ssOf x` for
SHAKE256(SS, pk_hash, x, ct). The decision and output are the verified `foDecide` /
`foOutput`, without faults. -/
def decapsTail (n : Nat) (K rows o t : UInt64) (C : Array UInt8) (Ms : Array (Array UInt8))
    (errOf ssOf : Array UInt8 → Array UInt8) (ssRej : Array UInt8)
    (Y Yt A1 b1 A2 b2 : Array UInt8) (tok : UInt8) : Array UInt8 × Bool :=
  let hk1 := (ctRightNullspaceFixed Y o o t).2
  let hk2 := (ctRightNullspaceFixed Yt o o t).2
  let s1 := ctSolveUnique A1 b1 rows K
  let s2 := ctSolveUnique A2 b2 rows K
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

/-- `C` is an honest encapsulation of `x`: `C = Σ_i x_i M_i + E(x) (mod 251)` on the `n × n`
entries. -/
def DecEnc (n K : Nat) (C : Array UInt8) (Ms : Array (Array UInt8))
    (errOf : Array UInt8 → Array UInt8) (x : Array UInt8) : Prop :=
  ∀ i j, i < n → j < n → (C.getD (i * n + j) 0).toNat =
    (decLin Ms x K (i * n + j) + ((errOf x).getD (i * n + j) 0).toNat) % 251

/-- A kernel branch that yields the unique solution `r`: the nullspace flag and the solver flag
are set, `r` solves the system, and every canonical solution of length `K` is `r`. -/
def DecBranch (Y : Array UInt8) (o t : UInt64) (A b : Array UInt8) (rows K : UInt64)
    (r : Array UInt8) : Prop :=
  (ctRightNullspaceFixed Y o o t).2 = 255 ∧ (ctSolveUnique A b rows K).2 = 255 ∧
  (∀ i, i < rows.toNat → gjDot A r K.toNat i K.toNat % 251 = (b.getD i 0).toNat) ∧
  (∀ x : Array UInt8, x.size = K.toNat → (∀ j, (x.getD j 0).toNat < 251) →
    (∀ i, i < rows.toNat → gjDot A x K.toNat i K.toNat % 251 = (b.getD i 0).toNat) → x = r)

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

private theorem decEhat_getD (C : Array UInt8) (Ms : Array (Array UInt8)) (x : Array UInt8)
    (K nn p : Nat) (hp : p < nn) :
    ((decEhat C Ms x K nn).getD p 0).toNat =
      ((C.getD p 0).toNat + 251 - decLin Ms x K p % 251) % 251 := by
  unfold decEhat
  rw [fo_getD_ofFn _ _ hp]
  exact fo_toUInt8_toNat _ (Nat.lt_of_lt_of_le (Nat.mod_lt _ (by decide)) (by decide))

/-- **The FO check accepts an honest ciphertext.** If `C` is an honest encapsulation of `x`
(with `E(x)` canonical), both FO checks on `e_hat = C - Σ x_i M_i` return `0xFF` and
count `n`. -/
theorem decCheck_accepts_honest (n K : Nat) (C : Array UInt8) (Ms : Array (Array UInt8))
    (errOf : Array UInt8 → Array UInt8) (x : Array UInt8) (henc : DecEnc n K C Ms errOf x)
    (hE : ∀ i j, i < n → j < n → ((errOf x).getD (i * n + j) 0).toNat < 251) :
    decCheckA (decEhat C Ms x K (n * n)) (errOf x) n = (255, n.toUSize) ∧
    decCheckB (decEhat C Ms x K (n * n)) (errOf x) n = (255, n.toUSize) := by
  obtain ⟨cA, cB, hBA, _, hiff⟩ := decChecks_spec (decEhat C Ms x K (n * n)) (errOf x) n
  have h255 : (decCheckA (decEhat C Ms x K (n * n)) (errOf x) n).1 = 255 := by
    rw [hiff]
    intro i j hi hj
    apply UInt8.toNat_inj.mp
    rw [decEhat_getD _ _ _ _ _ _ (idx_lt i j n n hi hj), henc i j hi hj]
    have := hE i j hi hj
    omega
  exact ⟨Prod.ext h255 cA, Prod.ext (by rw [hBA, h255]) cB⟩

/-- **A passing FO check means `C` encapsulates the solver output.** If check A on
`e_hat = C - Σ x_i M_i` returns `0xFF` and `C` is canonical, then
`C = Σ x_i M_i + E(x) (mod 251)`. -/
theorem decCheck_sound (n K : Nat) (C : Array UInt8) (Ms : Array (Array UInt8))
    (errOf : Array UInt8 → Array UInt8) (x : Array UInt8)
    (hC : ∀ i j, i < n → j < n → (C.getD (i * n + j) 0).toNat < 251)
    (h : (decCheckA (decEhat C Ms x K (n * n)) (errOf x) n).1 = 255) :
    DecEnc n K C Ms errOf x := by
  have hiff := (decChecks_spec (decEhat C Ms x K (n * n)) (errOf x) n).2.2.2.2
  intro i j hi hj
  have he := congrArg UInt8.toNat ((hiff.mp h) i j hi hj)
  rw [decEhat_getD _ _ _ _ _ _ (idx_lt i j n n hi hj)] at he
  rw [he]
  have := hC i j hi hj
  omega

/-- **The solve returns the encapsulated `r`.** If the solver flag is set and every canonical
solution is `r`, `ct_solve_unique` returns `r` (from `ctSolveUnique_sound`). -/
theorem decSolve_returns_r (A b : Array UInt8) (rows K : UInt64) (r : Array UInt8)
    (hac : ∀ k, (A.getD k 0).toNat < 251) (hbc : ∀ k, (b.getD k 0).toNat < 251)
    (hflag : (ctSolveUnique A b rows K).2 = 255)
    (huniq : ∀ x : Array UInt8, x.size = K.toNat → (∀ j, (x.getD j 0).toNat < 251) →
      (∀ i, i < rows.toNat → gjDot A x K.toNat i K.toNat % 251 = (b.getD i 0).toNat) → x = r) :
    (ctSolveUnique A b rows K).1 = r := by
  obtain ⟨h1, h2, _, h4⟩ := ctSolveUnique_sound A b rows K hac hbc
  exact huniq _ h1 h2 (h4 hflag)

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

/-- **Decapsulation returns the encapsulated key.** Let `C` be an honest encapsulation of `r`
(`C = Σ r_i M_i + E(r)`, `E(r)` canonical), with canonical well-formed inputs from Steps 1-3.
If the right-kernel branch yields the unique solution `r` (`DecBranch` for `Y, A1, b1`), or the
left-kernel branch does (`DecBranch` for `Y^T, A2, b2`) and `r` is the only randomness that
encapsulates to `C`, then the solve returns `r`, its FO check accepts, the FO decision accepts
without a fault, and decapsulation returns `ssOf r`, the key that encapsulation output. Built
from `ctRightNullspaceFixed_kernel`, `ctSolveUnique_sound`, `decCheck_accepts_honest`,
`decCheck_sound` and `foDecide` / `foOutput` correctness. Completeness of the two
Gauss–Jordan routines (that the flags are set) is an assumption here (`DecBranch`). -/
theorem decapsTail_returns_key (n : Nat) (K rows o t : UInt64) (C : Array UInt8)
    (Ms : Array (Array UInt8)) (errOf ssOf : Array UInt8 → Array UInt8) (ssRej : Array UInt8)
    (Y Yt A1 b1 A2 b2 r : Array UInt8)
    (hY : Y.size = o.toNat * o.toNat) (hYc : ∀ k, (Y.getD k 0).toNat < 251)
    (hYt : Yt.size = o.toNat * o.toNat) (hYtc : ∀ k, (Yt.getD k 0).toNat < 251)
    (hA1 : ∀ k, (A1.getD k 0).toNat < 251) (hb1 : ∀ k, (b1.getD k 0).toNat < 251)
    (hA2 : ∀ k, (A2.getD k 0).toNat < 251) (hb2 : ∀ k, (b2.getD k 0).toNat < 251)
    (henc : DecEnc n K.toNat C Ms errOf r)
    (hE : ∀ i j, i < n → j < n → ((errOf r).getD (i * n + j) 0).toNat < 251)
    (hss : (ssOf r).size = 32) (hrej : ssRej.size = 32)
    (hbranch : DecBranch Y o t A1 b1 rows K r ∨
      (DecBranch Yt o t A2 b2 rows K r ∧
        ∀ x : Array UInt8, x.size = K.toNat → (∀ j, (x.getD j 0).toNat < 251) →
          DecEnc n K.toNat C Ms errOf x → x = r)) :
    decapsTail n K rows o t C Ms errOf ssOf ssRej Y Yt A1 b1 A2 b2 0 = (ssOf r, false) := by
  have hCc : ∀ i j, i < n → j < n → (C.getD (i * n + j) 0).toNat < 251 := by
    intro i j hi hj; rw [henc i j hi hj]; exact Nat.mod_lt _ (by decide)
  obtain ⟨s1sz, s1c, s1m, _⟩ := ctSolveUnique_sound A1 b1 rows K hA1 hb1
  obtain ⟨s2sz, s2c, s2m, _⟩ := ctSolveUnique_sound A2 b2 rows K hA2 hb2
  have hk1m := (ctRightNullspaceFixed_kernel Y o o t hY hYc).2.1
  have hk2m := (ctRightNullspaceFixed_kernel Yt o o t hYt hYtc).2.1
  unfold decapsTail
  dsimp only
  obtain ⟨cA1, cB1, hBA1, mA1, iff1⟩ :=
    decChecks_spec (decEhat C Ms (ctSolveUnique A1 b1 rows K).1 K.toNat (n * n))
      (errOf (ctSolveUnique A1 b1 rows K).1) n
  obtain ⟨cA2, cB2, hBA2, mA2, iff2⟩ :=
    decChecks_spec (decEhat C Ms (ctSolveUnique A2 b2 rows K).1 K.toNat (n * n))
      (errOf (ctSolveUnique A2 b2 rows K).1) n
  rw [cA1, cB1, cA2, cB2, hBA1, hBA2]
  -- the two solves, their checks and the kernel flags, as opaque values
  generalize hS1 : ctSolveUnique A1 b1 rows K = S1 at *
  generalize hS2 : ctSolveUnique A2 b2 rows K = S2 at *
  generalize hF1 : (decCheckA (decEhat C Ms S1.1 K.toNat (n * n)) (errOf S1.1) n).1 = F1 at *
  generalize hF2 : (decCheckA (decEhat C Ms S2.1 K.toNat (n * n)) (errOf S2.1) n).1 = F2 at *
  generalize hH1 : (ctRightNullspaceFixed Y o o t).2 = H1 at *
  generalize hH2 : (ctRightNullspaceFixed Yt o o t).2 = H2 at *
  have hp1 : (H1 &&& S1.2) = 0 ∨ (H1 &&& S1.2) = 255 := by
    rcases hk1m with rfl | rfl <;> rcases s1m with h | h <;> rw [h] <;> decide
  have hp2 : (H2 &&& S2.2) = 0 ∨ (H2 &&& S2.2) = 255 := by
    rcases hk2m with rfl | rfl <;> rcases s2m with h | h <;> rw [h] <;> decide
  rw [foDecide_honest _ _ _ _ _ hp1 hp2 mA1 mA2]
  dsimp only
  -- a branch accepts with the solution `r`
  have hacc1 : ∀ (hb : DecBranch Y o t A1 b1 rows K r), S1.1 = r ∧ (H1 &&& S1.2) = 255 ∧ F1 = 255 := by
    intro ⟨hh, hf, _, hu⟩
    rw [hS1] at hf
    have hr1 : S1.1 = r := by
      have := decSolve_returns_r A1 b1 rows K r hA1 hb1 (by rw [hS1]; exact hf) hu
      rwa [hS1] at this
    refine ⟨hr1, by rw [← hH1, hh, hf]; decide, ?_⟩
    rw [← hF1, hr1, (decCheck_accepts_honest n K.toNat C Ms errOf r henc hE).1]
  have hacc2 : ∀ (hb : DecBranch Yt o t A2 b2 rows K r), S2.1 = r ∧ (H2 &&& S2.2) = 255 ∧ F2 = 255 := by
    intro ⟨hh, hf, _, hu⟩
    rw [hS2] at hf
    have hr2 : S2.1 = r := by
      have := decSolve_returns_r A2 b2 rows K r hA2 hb2 (by rw [hS2]; exact hf) hu
      rwa [hS2] at this
    refine ⟨hr2, by rw [← hH2, hh, hf]; decide, ?_⟩
    rw [← hF2, hr2, (decCheck_accepts_honest n K.toNat C Ms errOf r henc hE).1]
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
        apply huenc _ s1sz s1c
        apply decCheck_sound n K.toNat C Ms errOf S1.1 hCc
        rw [hF1, hF]
  rw [hsel.1, hsel.2, foOutput_honest 255 (ssOf r) ssRej (Or.inr rfl) hss hrej]
  rfl
"#);
