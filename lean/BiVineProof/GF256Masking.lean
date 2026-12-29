import BiVineProof.MaskedProbingSecurity
import BiVineProof.MaskedDecaps
import BiVineProof.GF256

/-!
# BiVineProof.GF256Masking

Masking over `GF(2^8)`. In characteristic 2 the additive shares of a field element are XOR
shares of its byte, so the arithmetic/Boolean conversion gadgets of the `F_251` design
(`a2b_mod251_add5_exact`, `one_bit_b2a_mod_q_first_order_probing_secure`,
`one_bit_b2a_3share_mod_q_exact`, `a2b_3share_mod251_two_step_exact`) have no counterpart: the
conversion is the identity (`gf256_arith_shares_are_boolean_shares`). This module proves the
`GF(2^8)` analogs of the remaining masking theorems that a masked decapsulation over `GF(2^8)`
needs (single probes as exact counts `hitCount = 1` over the fresh mask, as in
`MaskedProbingSecurity`; pairs of probes as unique existence of the mask pair, as in
Theorem 77):

  1. `gf256_xor_share_uniform_marginal`: each share of a 2-share XOR sharing is uniform.
  2. `gf256_xor_3share_2probe_uniform`: any two shares of a 3-share XOR sharing are jointly
     uniform (for every target pair exactly one mask pair).
  3. `gf256_refresh_exact_uniform`: 2-share refresh keeps the secret, each output share uniform.
  4. `gf256_refresh3_exact_2probe`: 3-share refresh keeps the secret, any two output shares are
     jointly uniform over `(r01, r02)` for every `r12`.
  5. `gf256_isw_mul_exact_1probe`: 2-share ISW multiplication is exact; the two masked wires and
     both output shares are uniform over the fresh mask (`IsOutput1SNI`-style).
  6. `gf256_isw_mul3_exact_2probe`: 3-share ISW multiplication is exact; any two output shares
     are jointly uniform over `(r01, r02)` for every `r12`.
  7. `gf256_masked_square_sharewise`: squaring is additive (Frobenius), so a masked square is
     computed share by share (each output share depends on one input share).
  8. `gf256_arith_shares_are_boolean_shares`: bit `i` of the field sum of the shares is the XOR
     of bits `i` of the shares (2 and 3 shares): Boolean-masked SHAKE consumes them directly.
  9. `gf256_masked_isw_projection_exact`, `gf256_masked_rref_row_update_exact`: the matrix-level
     masked decapsulation identities of `MaskedDecaps` (Theorems 37, 43) over `GF(2^8)`.
-/

namespace BiVineProof

namespace GF256

/-! ## XOR normal forms -/

theorem val_add (a b : GF256) : (CommRing.add a b).val = a.val ^^^ b.val := rfl

theorem xor_left_comm (a b c : Nat) : a ^^^ (b ^^^ c) = b ^^^ (a ^^^ c) := by
  rw [← Nat.xor_assoc, Nat.xor_comm a b, Nat.xor_assoc]

theorem xor_cancel_left (a b : Nat) : a ^^^ (a ^^^ b) = b := by
  rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]

/-- Normalize an equation between XOR expressions of field elements: go to byte values, sort the
    atoms (AC rewriting) and cancel equal pairs. -/
macro "gf_xor_norm" : tactic =>
  `(tactic| (apply Fin.ext; simp only [val_add, Nat.xor_assoc, Nat.xor_comm, xor_left_comm,
      Nat.xor_self, xor_cancel_left, Nat.xor_zero, Nat.zero_xor]))

/-- Solving `k + r = v` for `r` (characteristic 2). -/
theorem add_eq_iff (k r v : GF256) : CommRing.add k r = v ↔ r = CommRing.add k v := by
  constructor
  · intro h; subst h; gf_xor_norm
  · intro h; subst h; gf_xor_norm

/-- Translation `r ↦ c + r` is a bijection, so it hits every value exactly once. -/
theorem hitCount_add (c v : GF256) : hitCount (fun r : GF256 => CommRing.add c r) v = 1 := by
  unfold hitCount
  have hfun : (fun r : GF256 => decide (CommRing.add c r = v)) =
      (fun r : GF256 => decide ((fun r => r) r = CommRing.add c v)) := by
    funext r
    exact decide_eq_decide.mpr (add_eq_iff c r v)
  rw [hfun]
  exact (additive_share_uniform_marginal (q := 256) (by decide) (CommRing.add c v)
    (CommRing.add c v)).1

/-- `hitCount` only depends on the function pointwise. -/
theorem hitCount_congr {f g : GF256 → GF256} (h : ∀ r, f r = g r) (v : GF256) :
    hitCount f v = hitCount g v := by
  have : f = g := funext h
  rw [this]

end GF256

open GF256

set_option linter.unusedSimpArgs false

/-! ## 1. XOR sharings -/

/--
**Theorem (`gf256_xor_share_uniform_marginal`):** in a 2-share XOR sharing `(r, x + r)` of a
secret `x : GF256` with a uniform mask `r`, each share hits every value `v` for exactly one mask:
both shares are uniform on `GF(2^8)`, independent of `x`.
-/
theorem gf256_xor_share_uniform_marginal (x v : GF256) :
    hitCount (fun r : GF256 => r) v = 1 ∧
    hitCount (fun r : GF256 => CommRing.add x r) v = 1 :=
  ⟨(additive_share_uniform_marginal (q := 256) (by decide) x v).1, hitCount_add x v⟩

/--
**Theorem (`gf256_xor_3share_2probe_uniform`):** in a 3-share XOR sharing
`(r1, r2, x + r1 + r2)` with uniform masks `(r1, r2)`, every pair of shares takes every value
pair `(v0, v1)` for exactly one mask pair: any two shares are jointly uniform, independent of
`x` (2nd-order probing security of the encoding).
-/
theorem gf256_xor_3share_2probe_uniform (x v0 v1 : GF256) :
    let s2 := fun r1 r2 : GF256 => CommRing.add (CommRing.add x r1) r2
    (∃ p : GF256 × GF256, (p.1 = v0 ∧ p.2 = v1) ∧
      ∀ p' : GF256 × GF256, (p'.1 = v0 ∧ p'.2 = v1) → p' = p) ∧
    (∃ p : GF256 × GF256, (p.1 = v0 ∧ s2 p.1 p.2 = v1) ∧
      ∀ p' : GF256 × GF256, (p'.1 = v0 ∧ s2 p'.1 p'.2 = v1) → p' = p) ∧
    (∃ p : GF256 × GF256, (p.2 = v0 ∧ s2 p.1 p.2 = v1) ∧
      ∀ p' : GF256 × GF256, (p'.2 = v0 ∧ s2 p'.1 p'.2 = v1) → p' = p) := by
  intro s2
  refine ⟨⟨(v0, v1), ⟨rfl, rfl⟩, ?_⟩, ⟨(v0, CommRing.add (CommRing.add x v0) v1), ⟨rfl, ?_⟩, ?_⟩,
    ⟨(CommRing.add (CommRing.add x v0) v1, v0), ⟨rfl, ?_⟩, ?_⟩⟩
  · rintro ⟨a, b⟩ ⟨ha, hb⟩; simp only at ha hb; subst ha hb; rfl
  · show CommRing.add (CommRing.add x v0) (CommRing.add (CommRing.add x v0) v1) = v1
    gf_xor_norm
  · rintro ⟨a, b⟩ ⟨ha, hb⟩
    simp only [s2] at ha hb
    subst ha
    rw [add_eq_iff] at hb
    rw [hb]
  · show CommRing.add (CommRing.add x (CommRing.add (CommRing.add x v0) v1)) v0 = v1
    gf_xor_norm
  · rintro ⟨a, b⟩ ⟨hb, ha⟩
    simp only [s2] at ha hb
    subst hb
    have h : a = CommRing.add (CommRing.add x b) v1 := by
      have h1 : CommRing.add (CommRing.add x b) a = v1 := by
        rw [← ha]; gf_xor_norm
      rw [add_eq_iff] at h1; exact h1
    rw [h]

/-! ## 2. Refresh -/

/--
**Theorem (`gf256_refresh_exact_uniform`):** the 2-share refresh `(s0 + ρ, s1 + ρ)` keeps the
shared value (`(s0 + ρ) + (s1 + ρ) = s0 + s1`) and each refreshed share is uniform over the fresh
mask `ρ`, whatever the input shares.
-/
theorem gf256_refresh_exact_uniform (s0 s1 v : GF256) :
    (∀ rho : GF256, CommRing.add (CommRing.add s0 rho) (CommRing.add s1 rho) = CommRing.add s0 s1) ∧
    hitCount (fun rho : GF256 => CommRing.add s0 rho) v = 1 ∧
    hitCount (fun rho : GF256 => CommRing.add s1 rho) v = 1 :=
  ⟨fun rho => by gf_xor_norm, hitCount_add s0 v, hitCount_add s1 v⟩

/--
**Theorem (`gf256_refresh3_exact_2probe`):** the 3-share refresh
`y0 = a0 + r01 + r02`, `y1 = a1 + r01 + r12`, `y2 = a2 + r02 + r12` (the `GF(2^8)` form of
`isw_refresh3_fp`) keeps the shared value, and for every `r12` any two refreshed shares take
every value pair for exactly one `(r01, r02)`.
-/
theorem gf256_refresh3_exact_2probe (a0 a1 a2 r12 v0 v1 : GF256) :
    let y0 := fun r01 r02 : GF256 => CommRing.add (CommRing.add a0 r01) r02
    let y1 := fun r01 _r02 : GF256 => CommRing.add (CommRing.add a1 r01) r12
    let y2 := fun _r01 r02 : GF256 => CommRing.add (CommRing.add a2 r02) r12
    (∀ r01 r02 : GF256, CommRing.add (CommRing.add (y0 r01 r02) (y1 r01 r02)) (y2 r01 r02) =
      CommRing.add (CommRing.add a0 a1) a2) ∧
    (∃ p : GF256 × GF256, (y0 p.1 p.2 = v0 ∧ y1 p.1 p.2 = v1) ∧
      ∀ p' : GF256 × GF256, (y0 p'.1 p'.2 = v0 ∧ y1 p'.1 p'.2 = v1) → p' = p) ∧
    (∃ p : GF256 × GF256, (y0 p.1 p.2 = v0 ∧ y2 p.1 p.2 = v1) ∧
      ∀ p' : GF256 × GF256, (y0 p'.1 p'.2 = v0 ∧ y2 p'.1 p'.2 = v1) → p' = p) ∧
    (∃ p : GF256 × GF256, (y1 p.1 p.2 = v0 ∧ y2 p.1 p.2 = v1) ∧
      ∀ p' : GF256 × GF256, (y1 p'.1 p'.2 = v0 ∧ y2 p'.1 p'.2 = v1) → p' = p) := by
  intro y0 y1 y2
  -- r01 from y1, r02 from y2; with y0 the other mask follows.
  let r01_1 := CommRing.add (CommRing.add a1 r12) v1     -- solves y1 = v1
  let r02_2 := CommRing.add (CommRing.add a2 r12) v1     -- solves y2 = v1
  let r01_y1 := CommRing.add (CommRing.add a1 r12) v0    -- solves y1 = v0
  refine ⟨fun r01 r02 => by simp only [y0, y1, y2]; gf_xor_norm, ?_, ?_, ?_⟩
  · refine ⟨(r01_1, CommRing.add (CommRing.add a0 r01_1) v0), ⟨?_, ?_⟩, ?_⟩
    · simp only [y0, r01_1]; gf_xor_norm
    · simp only [y1, r01_1]; gf_xor_norm
    · rintro ⟨a, b⟩ ⟨h0, h1⟩
      simp only [y0, y1] at h0 h1
      have ha : a = r01_1 := by
        have : CommRing.add (CommRing.add a1 r12) a = v1 := by rw [← h1]; gf_xor_norm
        exact (add_eq_iff _ _ _).mp this
      have hb : b = CommRing.add (CommRing.add a0 a) v0 := (add_eq_iff _ _ _).mp h0
      rw [hb, ha]
  · refine ⟨(CommRing.add (CommRing.add a0 r02_2) v0, r02_2), ⟨?_, ?_⟩, ?_⟩
    · simp only [y0, r02_2]; gf_xor_norm
    · simp only [y2, r02_2]; gf_xor_norm
    · rintro ⟨a, b⟩ ⟨h0, h2⟩
      simp only [y0, y2] at h0 h2
      have hb : b = r02_2 := by
        have : CommRing.add (CommRing.add a2 r12) b = v1 := by rw [← h2]; gf_xor_norm
        exact (add_eq_iff _ _ _).mp this
      have ha : a = CommRing.add (CommRing.add a0 b) v0 := by
        have : CommRing.add (CommRing.add a0 b) a = v0 := by rw [← h0]; gf_xor_norm
        exact (add_eq_iff _ _ _).mp this
      rw [ha, hb]
  · refine ⟨(r01_y1, r02_2), ⟨?_, ?_⟩, ?_⟩
    · simp only [y1, r01_y1]; gf_xor_norm
    · simp only [y2, r02_2]; gf_xor_norm
    · rintro ⟨a, b⟩ ⟨h1, h2⟩
      simp only [y1, y2] at h1 h2
      have ha : a = r01_y1 := by
        have : CommRing.add (CommRing.add a1 r12) a = v0 := by rw [← h1]; gf_xor_norm
        exact (add_eq_iff _ _ _).mp this
      have hb : b = r02_2 := by
        have : CommRing.add (CommRing.add a2 r12) b = v1 := by rw [← h2]; gf_xor_norm
        exact (add_eq_iff _ _ _).mp this
      rw [ha, hb]

/-! ## 3. ISW multiplication -/

/--
**Theorem (`gf256_isw_mul_exact_1probe`):** the 2-share ISW multiplication over `GF(2^8)`
(every subtraction of the `F_251` gadget is an XOR):
  `w0 = a0 b0 + z`, `w1 = a1 b1 + z`, `c0 = w0 + a0 b1`, `c1 = w1 + a1 b0`
satisfies `c0 + c1 = (a0 + a1)(b0 + b1)` for every fresh mask `z`, and each of `w0`, `w1`,
`c0`, `c1` hits every value for exactly one `z` (uniform, independent of the secrets).
-/
theorem gf256_isw_mul_exact_1probe (a0 a1 b0 b1 v : GF256) :
    let w0 := fun z : GF256 => CommRing.add (CommRing.mul a0 b0) z
    let w1 := fun z : GF256 => CommRing.add (CommRing.mul a1 b1) z
    let c0 := fun z : GF256 => CommRing.add (w0 z) (CommRing.mul a0 b1)
    let c1 := fun z : GF256 => CommRing.add (w1 z) (CommRing.mul a1 b0)
    (∀ z : GF256, CommRing.add (c0 z) (c1 z) =
      CommRing.mul (CommRing.add a0 a1) (CommRing.add b0 b1)) ∧
    hitCount w0 v = 1 ∧ hitCount w1 v = 1 ∧ hitCount c0 v = 1 ∧ hitCount c1 v = 1 := by
  intro w0 w1 c0 c1
  refine ⟨fun z => ?_, hitCount_add _ v, hitCount_add _ v, ?_, ?_⟩
  · simp only [c0, c1, w0, w1, CommRing.left_distrib, CommRing.right_distrib]
    gf_xor_norm
  · rw [hitCount_congr (g := fun z => CommRing.add (CommRing.add (CommRing.mul a0 b0)
      (CommRing.mul a0 b1)) z) (fun z => by simp only [c0, w0]; gf_xor_norm)]
    exact hitCount_add _ v
  · rw [hitCount_congr (g := fun z => CommRing.add (CommRing.add (CommRing.mul a1 b1)
      (CommRing.mul a1 b0)) z) (fun z => by simp only [c1, w1]; gf_xor_norm)]
    exact hitCount_add _ v

/--
**Theorem (`gf256_isw_mul3_exact_2probe`):** the 3-share ISW multiplication over `GF(2^8)`
(the form of `isw_mul3_ref` with XOR for every addition and subtraction):
  `z01 = (r01 + a0 b1) + a1 b0`, `z02 = (r02 + a0 b2) + a2 b0`, `z12 = (r12 + a1 b2) + a2 b1`,
  `c0 = (a0 b0 + r01) + r02`, `c1 = (a1 b1 + z01) + r12`, `c2 = (a2 b2 + z02) + z12`
satisfies `c0 + c1 + c2 = (a0 + a1 + a2)(b0 + b1 + b2)` for all masks, and for every `r12` any
two output shares take every value pair for exactly one `(r01, r02)`.
-/
theorem gf256_isw_mul3_exact_2probe (a0 a1 a2 b0 b1 b2 r12 v0 v1 : GF256) :
    let z01 := fun r01 : GF256 => CommRing.add (CommRing.add r01 (CommRing.mul a0 b1)) (CommRing.mul a1 b0)
    let z02 := fun r02 : GF256 => CommRing.add (CommRing.add r02 (CommRing.mul a0 b2)) (CommRing.mul a2 b0)
    let z12 := CommRing.add (CommRing.add r12 (CommRing.mul a1 b2)) (CommRing.mul a2 b1)
    let c0 := fun r01 r02 : GF256 => CommRing.add (CommRing.add (CommRing.mul a0 b0) r01) r02
    let c1 := fun r01 _r02 : GF256 => CommRing.add (CommRing.add (CommRing.mul a1 b1) (z01 r01)) r12
    let c2 := fun _r01 r02 : GF256 => CommRing.add (CommRing.add (CommRing.mul a2 b2) (z02 r02)) z12
    (∀ r01 r02 : GF256, CommRing.add (CommRing.add (c0 r01 r02) (c1 r01 r02)) (c2 r01 r02) =
      CommRing.mul (CommRing.add (CommRing.add a0 a1) a2) (CommRing.add (CommRing.add b0 b1) b2)) ∧
    (∃ p : GF256 × GF256, (c0 p.1 p.2 = v0 ∧ c1 p.1 p.2 = v1) ∧
      ∀ p' : GF256 × GF256, (c0 p'.1 p'.2 = v0 ∧ c1 p'.1 p'.2 = v1) → p' = p) ∧
    (∃ p : GF256 × GF256, (c0 p.1 p.2 = v0 ∧ c2 p.1 p.2 = v1) ∧
      ∀ p' : GF256 × GF256, (c0 p'.1 p'.2 = v0 ∧ c2 p'.1 p'.2 = v1) → p' = p) ∧
    (∃ p : GF256 × GF256, (c1 p.1 p.2 = v0 ∧ c2 p.1 p.2 = v1) ∧
      ∀ p' : GF256 × GF256, (c1 p'.1 p'.2 = v0 ∧ c2 p'.1 p'.2 = v1) → p' = p) := by
  intro z01 z02 z12 c0 c1 c2
  -- Each output share is a translate of one mask: c1 of r01, c2 of r02, c0 of r01 + r02.
  let K1 := CommRing.add (CommRing.add (CommRing.add (CommRing.mul a1 b1) (CommRing.mul a0 b1))
    (CommRing.mul a1 b0)) r12
  let K2 := CommRing.add (CommRing.add (CommRing.add (CommRing.mul a2 b2) (CommRing.mul a0 b2))
    (CommRing.mul a2 b0)) z12
  have hc1 : ∀ r01 r02, c1 r01 r02 = CommRing.add K1 r01 := fun r01 r02 => by
    simp only [c1, z01, K1]; gf_xor_norm
  have hc2 : ∀ r01 r02, c2 r01 r02 = CommRing.add K2 r02 := fun r01 r02 => by
    simp only [c2, z02, K2]; gf_xor_norm
  have hc0 : ∀ r01 r02, c0 r01 r02 = CommRing.add (CommRing.add (CommRing.mul a0 b0) r01) r02 :=
    fun _ _ => rfl
  refine ⟨fun r01 r02 => ?_, ?_, ?_, ?_⟩
  · simp only [c0, c1, c2, z01, z02, z12, CommRing.left_distrib, CommRing.right_distrib]
    gf_xor_norm
  · -- (c0, c1): r01 from c1, then r02 from c0
    let ra := CommRing.add K1 v1
    refine ⟨(ra, CommRing.add (CommRing.add (CommRing.mul a0 b0) ra) v0), ⟨?_, ?_⟩, ?_⟩
    · simp only [hc0]; gf_xor_norm
    · simp only [hc1, ra]; gf_xor_norm
    · rintro ⟨a, b⟩ ⟨h0, h1⟩
      simp only [hc0, hc1] at h0 h1
      have ha : a = ra := (add_eq_iff _ _ _).mp h1
      have hb : b = CommRing.add (CommRing.add (CommRing.mul a0 b0) a) v0 := (add_eq_iff _ _ _).mp h0
      rw [hb, ha]
  · -- (c0, c2): r02 from c2, then r01 from c0
    let rb := CommRing.add K2 v1
    refine ⟨(CommRing.add (CommRing.add (CommRing.mul a0 b0) rb) v0, rb), ⟨?_, ?_⟩, ?_⟩
    · simp only [hc0]; gf_xor_norm
    · simp only [hc2, rb]; gf_xor_norm
    · rintro ⟨a, b⟩ ⟨h0, h2⟩
      simp only [hc0, hc2] at h0 h2
      have hb : b = rb := (add_eq_iff _ _ _).mp h2
      have ha : a = CommRing.add (CommRing.add (CommRing.mul a0 b0) b) v0 := by
        have : CommRing.add (CommRing.add (CommRing.mul a0 b0) b) a = v0 := by rw [← h0]; gf_xor_norm
        exact (add_eq_iff _ _ _).mp this
      rw [ha, hb]
  · -- (c1, c2): r01 from c1, r02 from c2
    refine ⟨(CommRing.add K1 v0, CommRing.add K2 v1), ⟨?_, ?_⟩, ?_⟩
    · simp only [hc1]; gf_xor_norm
    · simp only [hc2]; gf_xor_norm
    · rintro ⟨a, b⟩ ⟨h1, h2⟩
      simp only [hc1, hc2] at h1 h2
      rw [(add_eq_iff _ _ _).mp h1, (add_eq_iff _ _ _).mp h2]

/-! ## 4. Squaring, and arithmetic shares as Boolean shares -/

/--
**Theorem (`gf256_masked_square_sharewise`):** squaring is additive in characteristic 2, so a
masked square needs no multiplication gadget: squaring each share of a 2- or 3-share sharing
gives a sharing of the square, and each output share depends on a single input share.
-/
theorem gf256_masked_square_sharewise (s0 s1 s2 : GF256) :
    CommRing.add (CommRing.mul s0 s0) (CommRing.mul s1 s1) =
      CommRing.mul (CommRing.add s0 s1) (CommRing.add s0 s1) ∧
    CommRing.add (CommRing.add (CommRing.mul s0 s0) (CommRing.mul s1 s1)) (CommRing.mul s2 s2) =
      CommRing.mul (CommRing.add (CommRing.add s0 s1) s2) (CommRing.add (CommRing.add s0 s1) s2) := by
  refine ⟨(sq_add s0 s1).symm, ?_⟩
  rw [sq_add (CommRing.add s0 s1) s2, sq_add s0 s1]

/--
**Theorem (`gf256_arith_shares_are_boolean_shares`):** for every bit position `i`, bit `i` of
the field sum of the shares is the XOR of bits `i` of the shares (2 and 3 shares). An additive
sharing over `GF(2^8)` is therefore already a bitwise Boolean sharing: the A2B/B2A gadgets of
the `F_251` design are the identity here.
-/
theorem gf256_arith_shares_are_boolean_shares (s0 s1 s2 : GF256) (i : Nat) :
    (CommRing.add s0 s1).val.testBit i = (s0.val.testBit i ^^ s1.val.testBit i) ∧
    (CommRing.add (CommRing.add s0 s1) s2).val.testBit i =
      ((s0.val.testBit i ^^ s1.val.testBit i) ^^ s2.val.testBit i) := by
  constructor
  · show (s0.val ^^^ s1.val).testBit i = _
    rw [Nat.testBit_xor]
  · show ((s0.val ^^^ s1.val) ^^^ s2.val).testBit i = _
    rw [Nat.testBit_xor, Nat.testBit_xor]

/-! ## 5. Matrix-level masked decapsulation identities over `GF(2^8)` -/

open Mat in
/-- Theorem 37 (`masked_isw_projection_exact`) over `GF(2^8)`: the 2-share ISW-masked projection
    reconstructs the unmasked projection `(S_L^T C_TL + C_BL) S_R + (S_L^T C_TR + C_BR)`. -/
theorem gf256_masked_isw_projection_exact {v o : Nat}
    (S_L0 S_L1 S_R0 S_R1 : Mat GF256 v o)
    (C_TL : Mat GF256 v v) (C_TR : Mat GF256 v o)
    (C_BL : Mat GF256 o v) (C_BR : Mat GF256 o o)
    (G_L : Mat GF256 o v) (G_R R1 : Mat GF256 o o) :
    let S_L := add S_L0 S_L1
    let S_R := add S_R0 S_R1
    let T_L0 := add (mul (Mat.trans S_L0) C_TL) G_L
    let T_L1 := sub (add (mul (Mat.trans S_L1) C_TL) C_BL) G_L
    let T_R0 := add (mul (Mat.trans S_L0) C_TR) G_R
    let T_R1 := sub (add (mul (Mat.trans S_L1) C_TR) C_BR) G_R
    let Y0 := add (add (add (mul T_L0 S_R0) R1) (mul T_L0 S_R1)) T_R0
    let Y1 := add (add (sub (mul T_L1 S_R1) R1) (mul T_L1 S_R0)) T_R1
    add Y0 Y1 = add (mul (add (mul (Mat.trans S_L) C_TL) C_BL) S_R)
                    (add (mul (Mat.trans S_L) C_TR) C_BR) :=
  masked_isw_projection_exact S_L0 S_L1 S_R0 S_R1 C_TL C_TR C_BL C_BR G_L G_R R1

/-- Theorem 43 (`masked_rref_row_update_exact`) over `GF(2^8)`: the 2-share masked RREF row
    update reconstructs `(α0 + α1)(a0 + a1) + (β0 + β1)(p0 + p1)` (pivot write-back or
    elimination `a + ef · p`, since `-ef = ef`). -/
theorem gf256_masked_rref_row_update_exact
    (alpha0 alpha1 beta0 beta1 r a0 a1 p0 p1 : GF256) :
    let new0 := CommRing.add (CommRing.add (CommRing.add (CommRing.add r (CommRing.mul alpha0 a0))
                  (CommRing.mul alpha0 a1)) (CommRing.mul beta0 p0)) (CommRing.mul beta0 p1)
    let new1 := CommRing.add (CommRing.add (CommRing.add (CommRing.add (CommRing.neg r) (CommRing.mul alpha1 a1))
                  (CommRing.mul alpha1 a0)) (CommRing.mul beta1 p1)) (CommRing.mul beta1 p0)
    CommRing.add new0 new1 =
      CommRing.add (CommRing.mul (CommRing.add alpha0 alpha1) (CommRing.add a0 a1))
                   (CommRing.mul (CommRing.add beta0 beta1) (CommRing.add p0 p1)) :=
  masked_rref_row_update_exact alpha0 alpha1 beta0 beta1 r a0 a1 p0 p1

end BiVineProof
