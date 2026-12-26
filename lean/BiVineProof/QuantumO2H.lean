import BiVineProof.ConcreteGameHopping

/-!
# BiVineProof.QuantumO2H

**First-Principles Formalization of the Quantum Random Oracle Model (QROM)
One-Way-to-Hiding (O2H) Theorem (Ambainis–Hamburg–Unruh, CRYPTO 2019)** over concrete
finite-dimensional quantum superposition states (`QState N = Fin N → Int × Int`, exact
Gaussian-integer scaled amplitudes in `ℤ[i]^N`), concrete unitary quantum query oracles
`O_H` vs `O_G`, and constructive finite Cauchy–Schwarz — ZERO external dependencies,
ZERO `sorry`, ZERO custom axioms!

Proves:
  1. `quantum_oracle_is_unitary` (Theorem 58):
     Every bijective/involutive quantum oracle permutation `(O_H ψ)(i) = ψ(perm i)` is
     linear and preserves quantum squared norm identically: `qNormSq (O_H ψ) = qNormSq ψ`.
  2. `quantum_oracle_diff_bound` (Theorem 59):
     If two quantum oracles `O_H, O_G` agree outside a query-invariant bad set `S`
     (`∀ i, S i = false → permH i = permG i`), then for EVERY superposition state `ψ`:
       `qNormSq (O_H ψ - O_G ψ) ≤ 4 * projNormSq S ψ`.
  3. `quantum_sum_normSq_le` (Theorem 60):
     Constructive finite Hilbert-space Cauchy–Schwarz inequality over `ℤ[i]^N`:
       `qNormSq (∑_{j < k} δ_j) ≤ k * ∑_{j < k} qNormSq (δ_j)`.
  4. `quantum_o2h_first_principles` (Theorem 61 — Exact Ambainis–Hamburg–Unruh O2H Bound):
     For ANY `q`-query quantum algorithm alternating arbitrary norm-preserving linear
     unitaries `U_0, ..., U_{q-1}` with quantum oracle queries `O_H` vs `O_G` agreeing
     outside `S`, starting from ANY superposition state `ψ₀`:
       `qNormSq (ψ_H^(q) - ψ_G^(q)) ≤ 4 * q * ∑_{j < q} projNormSq S (ψ_H^(j))`.
     Taking square roots (for unit-norm states `D = ‖ψ₀‖`) yields the exact QROM O2H bound
       `‖|ψ_H^(q)⟩ - |ψ_G^(q)⟩‖ ≤ 2 * √(q * ∑_{j < q} ‖P_S |ψ_H^(j)⟩‖²) = 2 * q * √Pr[Find_S]`.
-/

namespace BiVineProof

/-! ## 1. Exact Finite-Dimensional Complex Hilbert Space `ℤ[i]^N` -/

/-- Exact Gaussian integer amplitude `re + i * im` (representing `(re + i*im) / D`). -/
abbrev CInt := Int × Int

def cZero : CInt := (0, 0)
def cAdd (a b : CInt) : CInt := (a.1 + b.1, a.2 + b.2)
def cSub (a b : CInt) : CInt := (a.1 - b.1, a.2 - b.2)

/-- Exact squared modulus `|a|^2 = re^2 + im^2 : Nat`. -/
def cNormSq (a : CInt) : Nat :=
  a.1.natAbs * a.1.natAbs + a.2.natAbs * a.2.natAbs

/-- Concrete `N`-dimensional quantum superposition state vector `|ψ⟩ ∈ ℤ[i]^N`. -/
abbrev QState (N : Nat) := Fin N → CInt

def qZero {N : Nat} : QState N := fun _ => cZero
def qAdd {N : Nat} (ψ φ : QState N) : QState N := fun i => cAdd (ψ i) (φ i)
def qSub {N : Nat} (ψ φ : QState N) : QState N := fun i => cSub (ψ i) (φ i)

/-- Exact squared Euclidean norm `‖ψ‖² = ∑_{i < N} |ψ_i|² : Nat`. -/
def qNormSq {N : Nat} (ψ : QState N) : Nat :=
  finSumNat (fun i : Fin N => cNormSq (ψ i))

/-- Orthogonal projector `P_S |ψ⟩` onto a classical query subset `S : Fin N → Bool`. -/
def qProj {N : Nat} (S : Fin N → Bool) (ψ : QState N) : QState N :=
  fun i => if S i then ψ i else cZero

/-- Measurement probability weight `‖P_S |ψ⟩‖²` of measuring a query in `S`. -/
def projNormSq {N : Nat} (S : Fin N → Bool) (ψ : QState N) : Nat :=
  qNormSq (qProj S ψ)

/-- Concrete linear unitary operator on `QState N` (abstracts arbitrary quantum gates). -/
structure QUnitary (N : Nat) where
  apply : QState N → QState N
  map_add : ∀ ψ φ, apply (qAdd ψ φ) = qAdd (apply ψ) (apply φ)
  map_sub : ∀ ψ φ, apply (qSub ψ φ) = qSub (apply ψ) (apply φ)
  norm_preserving : ∀ ψ, qNormSq (apply ψ) = qNormSq ψ

/-- Concrete quantum oracle action induced by a basis permutation `perm : Fin N → Fin N`
    (e.g., `(x, y, w) ↦ (x, y ⊕ H(x), w)`). -/
def applyPerm {N : Nat} (perm : Fin N → Fin N) (ψ : QState N) : QState N :=
  fun i => ψ (perm i)

/-! ## 2. Exact Integer & Finite-Sum Algebraic Lemmas -/

private theorem int_sq_natAbs (x : Int) : (x.natAbs * x.natAbs : Int) = x * x := by
  cases x with
  | ofNat n => simp
  | negSucc n =>
      simp only [Int.negSucc_eq]
      have h1 : (-(↑n + 1 : Int)) * (-(↑n + 1 : Int)) = (↑n + 1 : Int) * (↑n + 1 : Int) :=
        Int.neg_mul_neg _ _
      rw [h1]
      push_cast
      rfl

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  rw [← int_sq_natAbs]
  exact Int.natCast_nonneg _

/-- Exact scalar parallelogram inequality: `|a - b|² ≤ 2|a|² + 2|b|²`. -/
private theorem cNormSq_sub_le (a b : CInt) :
    cNormSq (cSub a b) ≤ 2 * cNormSq a + 2 * cNormSq b := by
  have h1 : ∀ x y : Int,
      ((x - y).natAbs * (x - y).natAbs : Int) ≤
      2 * (x.natAbs * x.natAbs : Int) + 2 * (y.natAbs * y.natAbs : Int) := by
    intro x y
    rw [int_sq_natAbs, int_sq_natAbs, int_sq_natAbs]
    have hnn := int_sq_nonneg (x + y)
    have hid :
        2 * (x * x) + 2 * (y * y) - (x - y) * (x - y) = (x + y) * (x + y) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.add_mul, Int.mul_add, Int.mul_add]
      have hcomm : y * x = x * y := Int.mul_comm y x
      omega
    omega
  have ha := h1 a.1 b.1
  have hb := h1 a.2 b.2
  dsimp [cNormSq, cSub]
  omega

/-- Exact scalar weighted Cauchy–Schwarz identity for `k ≥ 1`:
    `k * |a + b|² ≤ (k + 1) * (|a|² + k * |b|²)` (since diff is `|a - k*b|² ≥ 0`!). -/
private theorem cNormSq_add_weighted (k : Nat) (a b : CInt) :
    k * cNormSq (cAdd a b) ≤ (k + 1) * (cNormSq a + k * cNormSq b) := by
  have h1 : ∀ x y : Int,
      (k : Int) * ((x + y).natAbs * (x + y).natAbs : Int) ≤
      ((k : Int) + 1) * ((x.natAbs * x.natAbs : Int) + (k : Int) * (y.natAbs * y.natAbs : Int)) := by
    intro x y
    rw [int_sq_natAbs, int_sq_natAbs, int_sq_natAbs]
    have hnn := int_sq_nonneg (x - (k : Int) * y)
    have hcomm1 : y * x = x * y := Int.mul_comm y x
    have hcomm2 : ((k : Int) * y) * x = (k : Int) * (x * y) := by
      rw [Int.mul_assoc, Int.mul_comm y x]
    have hcomm3 : x * ((k : Int) * y) = (k : Int) * (x * y) := by
      rw [← Int.mul_assoc, Int.mul_comm x (k : Int), Int.mul_assoc]
    have hcomm4 : ((k : Int) * y) * ((k : Int) * y) = ((k : Int) * (k : Int)) * (y * y) := by
      rw [Int.mul_assoc, ← Int.mul_assoc y (k : Int) y, Int.mul_comm y (k : Int),
          Int.mul_assoc (k : Int) y y, ← Int.mul_assoc]
    have hexpL : (x - (k : Int) * y) * (x - (k : Int) * y) =
        x * x - 2 * ((k : Int) * (x * y)) + ((k : Int) * (k : Int)) * (y * y) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, hcomm2, hcomm3, hcomm4]
      omega
    have hexpAdd : (k : Int) * ((x + y) * (x + y)) =
        (k : Int) * (x * x) + 2 * ((k : Int) * (x * y)) + (k : Int) * (y * y) := by
      have hxy : (x + y) * (x + y) = x * x + 2 * (x * y) + y * y := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, hcomm1]
        omega
      rw [hxy, Int.mul_add, Int.mul_add]
      have h2 : (k : Int) * (2 * (x * y)) = 2 * ((k : Int) * (x * y)) := by
        rw [← Int.mul_assoc, Int.mul_comm (k : Int) 2, Int.mul_assoc]
      rw [h2]
    have hexpR : ((k : Int) + 1) * (x * x + (k : Int) * (y * y)) =
        (k : Int) * (x * x) + x * x + ((k : Int) * (k : Int)) * (y * y) + (k : Int) * (y * y) := by
      rw [Int.add_mul, Int.one_mul, Int.mul_add, ← Int.mul_assoc (k : Int) (k : Int) (y * y)]
      omega
    omega
  have ha := h1 a.1 b.1
  have hb := h1 a.2 b.2
  have hcast :
      (((k * cNormSq (cAdd a b) : Nat)) : Int) ≤
      ((((k + 1) * (cNormSq a + k * cNormSq b) : Nat)) : Int) := by
    dsimp [cNormSq, cAdd]
    push_cast
    rw [Int.mul_add] at ha hb
    rw [Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
    omega
  exact Int.ofNat_le.mp hcast

private theorem finSumNat_add_q :
    ∀ {N : Nat} (f g : Fin N → Nat),
      finSumNat (fun i => f i + g i) = finSumNat f + finSumNat g
  | 0, _, _ => rfl
  | n + 1, f, g => by
      simp only [finSumNat]
      rw [finSumNat_add_q (fun i : Fin n => f i.castSucc) (fun i : Fin n => g i.castSucc)]
      omega

private theorem finSumNat_mul_left_q :
    ∀ {N : Nat} (c : Nat) (f : Fin N → Nat),
      finSumNat (fun i => c * f i) = c * finSumNat f
  | 0, c, _ => by simp [finSumNat]
  | n + 1, c, f => by
      simp only [finSumNat]
      rw [finSumNat_mul_left_q c (fun i : Fin n => f i.castSucc), Nat.mul_add]

private theorem finSumNat_le_q :
    ∀ {N : Nat} (f g : Fin N → Nat),
      (∀ i, f i ≤ g i) → finSumNat f ≤ finSumNat g
  | 0, _, _, _ => Nat.le_refl 0
  | n + 1, f, g, h => by
      simp only [finSumNat]
      have h1 := finSumNat_le_q (fun i : Fin n => f i.castSucc) (fun i : Fin n => g i.castSucc)
        (fun i => h i.castSucc)
      have h2 := h (Fin.last n)
      omega

private theorem finSumNat_zero_q : ∀ (N : Nat), finSumNat (fun _ : Fin N => 0) = 0
  | 0 => rfl
  | n + 1 => by simp [finSumNat, finSumNat_zero_q n]

private theorem finSumNat_swap_q :
    ∀ {N M : Nat} (f : Fin N → Fin M → Nat),
      finSumNat (fun x : Fin N => finSumNat (fun y : Fin M => f x y)) =
      finSumNat (fun y : Fin M => finSumNat (fun x : Fin N => f x y))
  | 0, M, _ => by simp only [finSumNat]; exact (finSumNat_zero_q M).symm
  | n + 1, M, f => by
      simp only [finSumNat]
      rw [finSumNat_swap_q (fun (x : Fin n) y => f x.castSucc y), ← finSumNat_add_q]

private theorem finSumNat_single_q :
    ∀ {N : Nat} (g : Fin N → Nat) (y : Fin N),
      finSumNat (fun u : Fin N => if y = u then g u else 0) = g y
  | 0, _, y => Fin.elim0 y
  | n + 1, g, y => by
      simp only [finSumNat]
      by_cases hlast : y = Fin.last n
      · subst hlast
        have h0 : (fun u : Fin n => if Fin.last n = u.castSucc then g u.castSucc else 0) = (fun _ => 0) := by
          funext u
          have hne : Fin.last n ≠ u.castSucc := by
            intro h; have := congrArg Fin.val h; simp [Fin.last] at this; omega
          simp [hne]
        rw [h0, finSumNat_zero_q n]; simp
      · have hlt : y.val < n := by
          have := y.isLt; have hne : y.val ≠ n := fun h => hlast (Fin.ext h); omega
        let y' : Fin n := ⟨y.val, hlt⟩
        have hcast : y = y'.castSucc := Fin.ext rfl
        rw [hcast]
        have hsub :
            (fun u : Fin n => if y'.castSucc = u.castSucc then g u.castSucc else 0) =
            (fun u : Fin n => if y' = u then g u.castSucc else 0) := by
          funext u
          have hiff : (y'.castSucc = u.castSucc) ↔ (y' = u) := by simp [Fin.ext_iff]
          simp [hiff]
        rw [hsub, finSumNat_single_q (fun u : Fin n => g u.castSucc) y']
        have hne2 : y'.castSucc ≠ Fin.last n := fun h => hlast (hcast.trans h)
        simp [hne2]

/-- Exact sum invariance under ANY bijection `perm` with explicit inverse `inv` on `Fin N`. -/
private theorem finSumNat_bijection_q {N : Nat} (perm inv : Fin N → Fin N)
    (hL : ∀ i, inv (perm i) = i) (hR : ∀ j, perm (inv j) = j) (g : Fin N → Nat) :
    finSumNat (fun i : Fin N => g (perm i)) = finSumNat g := by
  have h1 :
      finSumNat (fun i : Fin N => g (perm i)) =
      finSumNat (fun i : Fin N => finSumNat (fun u : Fin N => if perm i = u then g u else 0)) := by
    congr 1; funext i
    exact (finSumNat_single_q g (perm i)).symm
  rw [h1, finSumNat_swap_q]
  congr 1; funext u
  have h2 :
      (fun i : Fin N => if perm i = u then g u else 0) =
      (fun i : Fin N => if inv u = i then g u else 0) := by
    funext i
    have hiff : (perm i = u) ↔ (inv u = i) := by
      constructor
      · intro h; rw [← h, hL i]
      · intro h; rw [← h, hR u]
    simp [hiff]
  rw [h2]
  exact finSumNat_single_q (fun _ => g u) (inv u)

/-! ## 3. Core First-Principles Quantum O2H Theorems -/

/--
**Theorem 58 (`quantum_oracle_is_unitary`):**
Every classical oracle permutation `perm : Fin N → Fin N` with inverse `inv` (such as the
standard QROM XOR oracle `(x, y, w) ↦ (x, y ⊕ H(x), w)`) defines a concrete linear,
norm-preserving unitary operator `QUnitary N` on `ℤ[i]^N`.
-/
theorem quantum_oracle_is_unitary {N : Nat} (perm inv : Fin N → Fin N)
    (hL : ∀ i, inv (perm i) = i) (hR : ∀ j, perm (inv j) = j) :
    (∀ ψ φ, applyPerm perm (qAdd ψ φ) = qAdd (applyPerm perm ψ) (applyPerm perm φ)) ∧
    (∀ ψ φ, applyPerm perm (qSub ψ φ) = qSub (applyPerm perm ψ) (applyPerm perm φ)) ∧
    (∀ ψ, qNormSq (applyPerm perm ψ) = qNormSq ψ) := by
  refine ⟨fun _ _ => rfl, fun _ _ => rfl, ?_⟩
  intro ψ
  unfold qNormSq applyPerm
  exact finSumNat_bijection_q perm inv hL hR (fun i => cNormSq (ψ i))

/-- Construct a `QUnitary N` directly from any bijective quantum oracle permutation. -/
def oracleUnitary {N : Nat} (perm inv : Fin N → Fin N)
    (hL : ∀ i, inv (perm i) = i) (hR : ∀ j, perm (inv j) = j) : QUnitary N where
  apply := applyPerm perm
  map_add := (quantum_oracle_is_unitary perm inv hL hR).1
  map_sub := (quantum_oracle_is_unitary perm inv hL hR).2.1
  norm_preserving := (quantum_oracle_is_unitary perm inv hL hR).2.2

/--
**Theorem 59 (`quantum_oracle_diff_bound`):**
For ANY two bijective quantum oracles `(permH, invH)` and `(permG, invG)` that agree
outside a query-invariant bad set `S : Fin N → Bool` (`∀ i, S i = false → permH i = permG i`,
`∀ i, S (permH i) = S i`, `∀ i, S (permG i) = S i`), and ANY quantum superposition state `ψ`:
  `qNormSq (qSub (applyPerm permH ψ) (applyPerm permG ψ)) ≤ 4 * projNormSq S ψ`.
-/
theorem quantum_oracle_diff_bound {N : Nat}
    (permH invH permG invG : Fin N → Fin N)
    (hLH : ∀ i, invH (permH i) = i) (hRH : ∀ j, permH (invH j) = j)
    (hLG : ∀ i, invG (permG i) = i) (hRG : ∀ j, permG (invG j) = j)
    (S : Fin N → Bool)
    (hAgree : ∀ i, S i = false → permH i = permG i)
    (hInvH : ∀ i, S (permH i) = S i)
    (hInvG : ∀ i, S (permG i) = S i)
    (ψ : QState N) :
    qNormSq (qSub (applyPerm permH ψ) (applyPerm permG ψ)) ≤ 4 * projNormSq S ψ := by
  have hProjEq : ∀ (p iv : Fin N → Fin N),
      (∀ i, iv (p i) = i) → (∀ j, p (iv j) = j) → (∀ i, S (p i) = S i) →
      qNormSq (qProj S (applyPerm p ψ)) = projNormSq S ψ := by
    intro p iv hL hR hInv
    unfold projNormSq qNormSq qProj applyPerm
    have hfun :
        (fun i : Fin N => cNormSq (if S i then ψ (p i) else cZero)) =
        (fun i : Fin N => cNormSq (if S (p i) then ψ (p i) else cZero)) := by
      funext i; rw [hInv i]
    rw [hfun]
    exact finSumNat_bijection_q p iv hL hR (fun i => cNormSq (if S i then ψ i else cZero))
  have hH := hProjEq permH invH hLH hRH hInvH
  have hG := hProjEq permG invG hLG hRG hInvG
  have hpoint : ∀ i : Fin N,
      cNormSq (qSub (applyPerm permH ψ) (applyPerm permG ψ) i) ≤
      2 * cNormSq (qProj S (applyPerm permH ψ) i) + 2 * cNormSq (qProj S (applyPerm permG ψ) i) := by
    intro i
    cases hSi : S i with
    | false =>
        have heq := hAgree i hSi
        unfold qSub applyPerm cSub cNormSq
        rw [heq]
        simp
    | true =>
        unfold qProj
        simp only [hSi, ↓reduceIte]
        exact cNormSq_sub_le (applyPerm permH ψ i) (applyPerm permG ψ i)
  have hsum :
      qNormSq (qSub (applyPerm permH ψ) (applyPerm permG ψ)) ≤
      2 * qNormSq (qProj S (applyPerm permH ψ)) + 2 * qNormSq (qProj S (applyPerm permG ψ)) := by
    unfold qNormSq
    rw [← finSumNat_mul_left_q, ← finSumNat_mul_left_q, ← finSumNat_add_q]
    exact finSumNat_le_q _ _ hpoint
  rw [hH, hG] at hsum
  omega

/-- Finite sum of `k` quantum state vectors in `ℤ[i]^N`. -/
def qSum {N : Nat} : (k : Nat) → (Fin k → QState N) → QState N
  | 0, _ => qZero
  | k + 1, δ => qAdd (qSum k (fun j : Fin k => δ j.castSucc)) (δ (Fin.last k))

/--
**Theorem 60 (`quantum_sum_normSq_le` — Constructive Finite Hilbert Cauchy–Schwarz):**
For ANY `k` quantum state vectors `δ : Fin k → QState N`:
  `qNormSq (qSum k δ) ≤ k * finSumNat (fun j : Fin k => qNormSq (δ j))`.
-/
theorem quantum_sum_normSq_le {N : Nat} :
    ∀ (k : Nat) (δ : Fin k → QState N),
      qNormSq (qSum k δ) ≤ k * finSumNat (fun j : Fin k => qNormSq (δ j))
  | 0, _ => by
      unfold qSum qNormSq qZero cNormSq cZero
      simp [finSumNat, finSumNat_zero_q]
  | 1, δ => by
      simp only [qSum, finSumNat, Nat.one_mul, Nat.zero_add]
      have h0 : qAdd qZero (δ (Fin.last 0)) = δ (Fin.last 0) := by
        funext i; unfold qAdd qZero cAdd cZero; simp
      rw [h0]
      exact Nat.le_refl _
  | k + 2, δ => by
      let m := k + 1
      have hm : 0 < m := Nat.succ_pos k
      let pref := qSum m (fun j : Fin m => δ j.castSucc)
      let last := δ (Fin.last m)
      have ih : qNormSq pref ≤ m * finSumNat (fun j : Fin m => qNormSq (δ j.castSucc)) :=
        quantum_sum_normSq_le m (fun j : Fin m => δ j.castSucc)
      -- Pointwise weighted Cauchy–Schwarz: m * ‖pref + last‖² ≤ (m + 1) * (‖pref‖² + m * ‖last‖²)
      have hstep : m * qNormSq (qAdd pref last) ≤ (m + 1) * (qNormSq pref + m * qNormSq last) := by
        unfold qNormSq
        rw [← finSumNat_mul_left_q, ← finSumNat_mul_left_q, ← finSumNat_add_q, ← finSumNat_mul_left_q]
        refine finSumNat_le_q _ _ ?_
        intro i
        exact cNormSq_add_weighted m (pref i) (last i)
      have hcomb :
          m * qNormSq (qAdd pref last) ≤
          m * ((m + 1) * (finSumNat (fun j : Fin m => qNormSq (δ j.castSucc)) + qNormSq last)) := by
        have h1 :
            (m + 1) * (qNormSq pref + m * qNormSq last) ≤
            (m + 1) * (m * finSumNat (fun j : Fin m => qNormSq (δ j.castSucc)) + m * qNormSq last) :=
          Nat.mul_le_mul_left (m + 1) (Nat.add_le_add_right ih _)
        have h2 :
            (m + 1) * (m * finSumNat (fun j : Fin m => qNormSq (δ j.castSucc)) + m * qNormSq last) =
            m * ((m + 1) * (finSumNat (fun j : Fin m => qNormSq (δ j.castSucc)) + qNormSq last)) := by
          rw [← Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm (m + 1) m, Nat.mul_assoc]
        exact Nat.le_trans hstep (h2 ▸ h1)
      have hdiv := Nat.le_of_mul_le_mul_left hcomb hm
      simpa [qSum, finSumNat, m, pref, last] using hdiv

/-! ## 4. Exact `q`-Query Quantum Execution & First-Principles O2H Bound -/

/-- Execute `q` quantum oracle queries alternating `U j ∘ O` starting from `ψ₀`. -/
def qRun {N : Nat} (U : Nat → QUnitary N) (O : QUnitary N) (ψ₀ : QState N) : Nat → QState N
  | 0 => ψ₀
  | j + 1 => (U j).apply (O.apply (qRun U O ψ₀ j))

/-- Tail unitary `V_{j → q} = U_{q-1} ∘ O_G ∘ ... ∘ U_{j+1} ∘ O_G ∘ U_j` applied to a state. -/
def qTail {N : Nat} (U : Nat → QUnitary N) (O_G : QUnitary N) : (j q : Nat) → QState N → QState N
  | _, 0, v => v
  | j, q + 1, v =>
      if j < q then
        (U q).apply (O_G.apply (qTail U O_G j q v))
      else
        (U q).apply v

private theorem qTail_norm_preserving {N : Nat} (U : Nat → QUnitary N) (O_G : QUnitary N) :
    ∀ (j q : Nat) (v : QState N), qNormSq (qTail U O_G j q v) = qNormSq v
  | _, 0, _ => rfl
  | j, q + 1, v => by
      unfold qTail
      split
      · rw [(U q).norm_preserving, O_G.norm_preserving, qTail_norm_preserving U O_G j q v]
      · rw [(U q).norm_preserving]

/-- Exact linear telescoping identity for `q`-query quantum executions:
    `ψ_H^(q) - ψ_G^(q) = ∑_{j < q} qTail(j, q, (O_H - O_G) ψ_H^(j))`. -/
private theorem qRun_diff_telescope {N : Nat} (U : Nat → QUnitary N) (O_H O_G : QUnitary N) (ψ₀ : QState N) :
    ∀ (q : Nat),
      qSub (qRun U O_H ψ₀ q) (qRun U O_G ψ₀ q) =
      qSum q (fun j : Fin q =>
        qTail U O_G j.val q (qSub (O_H.apply (qRun U O_H ψ₀ j.val)) (O_G.apply (qRun U O_H ψ₀ j.val))))
  | 0 => by
      funext i; unfold qRun qSub qSum qZero cSub cZero; simp
  | q + 1 => by
      have ih := qRun_diff_telescope U O_H O_G ψ₀ q
      have hsub_add : ∀ a b c : QState N, qSub a c = qAdd (qSub a b) (qSub b c) := by
        intro a b c; funext i; dsimp [qSub, qAdd, cSub, cAdd]; ext <;> dsimp <;> omega
      have hcomm_add : ∀ a b : QState N, qAdd a b = qAdd b a := by
        intro a b; funext i; dsimp [qAdd, cAdd]; ext <;> dsimp <;> omega
      have hmap_sum : ∀ (V : QUnitary N) (k : Nat) (δ : Fin k → QState N),
          V.apply (qSum k δ) = qSum k (fun j => V.apply (δ j)) := by
        intro V k
        induction k with
        | zero =>
            intro δ
            have h0 : V.apply qZero = qZero := by
              have hz : qSub (@qZero N) (@qZero N) = (@qZero N) := by funext i; unfold qSub qZero cSub cZero; simp
              have h1 := V.map_sub (@qZero N) (@qZero N)
              rw [hz] at h1
              funext i
              have hi := congrFun h1 i
              dsimp [qSub, qZero, cSub, cZero] at hi ⊢
              have hf := congrArg Prod.fst hi
              have hs := congrArg Prod.snd hi
              dsimp at hf hs
              ext <;> omega
            exact h0
        | succ m ihm =>
            intro δ
            simp only [qSum]
            rw [V.map_add, ihm]
      -- Step decomposition:
      --   U_q O_H ψ_H^q - U_q O_G ψ_G^q
      -- = U_q O_G (ψ_H^q - ψ_G^q) + U_q (O_H ψ_H^q - O_G ψ_H^q)
      have hstep :
          qSub (qRun U O_H ψ₀ (q + 1)) (qRun U O_G ψ₀ (q + 1)) =
          qAdd
            ((U q).apply (O_G.apply (qSub (qRun U O_H ψ₀ q) (qRun U O_G ψ₀ q))))
            ((U q).apply (qSub (O_H.apply (qRun U O_H ψ₀ q)) (O_G.apply (qRun U O_H ψ₀ q)))) := by
        change qSub ((U q).apply (O_H.apply (qRun U O_H ψ₀ q))) ((U q).apply (O_G.apply (qRun U O_G ψ₀ q))) = _
        rw [hcomm_add]
        rw [O_G.map_sub, (U q).map_sub, (U q).map_sub]
        exact hsub_add _ ((U q).apply (O_G.apply (qRun U O_H ψ₀ q))) _
      rw [hstep, ih]
      let VG : QUnitary N := {
        apply := fun v => (U q).apply (O_G.apply v)
        map_add := fun a b => by rw [O_G.map_add, (U q).map_add]
        map_sub := fun a b => by rw [O_G.map_sub, (U q).map_sub]
        norm_preserving := fun a => by rw [(U q).norm_preserving, O_G.norm_preserving]
      }
      have hpref :
          (U q).apply (O_G.apply (qSum q (fun j : Fin q =>
            qTail U O_G j.val q (qSub (O_H.apply (qRun U O_H ψ₀ j.val)) (O_G.apply (qRun U O_H ψ₀ j.val)))))) =
          qSum q (fun j : Fin q =>
            qTail U O_G j.castSucc.val (q + 1)
              (qSub (O_H.apply (qRun U O_H ψ₀ j.castSucc.val)) (O_G.apply (qRun U O_H ψ₀ j.castSucc.val)))) := by
        change VG.apply _ = _
        rw [hmap_sum VG]
        congr 1; funext j
        have hlt : j.val < q := j.isLt
        simp [VG, qTail, hlt]
      have hlast :
          (U q).apply (qSub (O_H.apply (qRun U O_H ψ₀ q)) (O_G.apply (qRun U O_H ψ₀ q))) =
          qTail U O_G (Fin.last q).val (q + 1)
            (qSub (O_H.apply (qRun U O_H ψ₀ (Fin.last q).val)) (O_G.apply (qRun U O_H ψ₀ (Fin.last q).val))) := by
        have hnot : ¬ (q < q) := Nat.lt_irrefl q
        simp [qTail, Fin.last, hnot]
      rw [hpref, hlast]
      rfl

/--
**Theorem 61 (`quantum_o2h_first_principles` — Ambainis–Hamburg–Unruh QROM O2H Bound):**
For ANY `q`-query quantum algorithm alternating arbitrary norm-preserving linear unitaries
`U_0, ..., U_{q-1}` with concrete quantum oracle operators `O_H` vs `O_G` agreeing outside
a query-invariant bad query set `S`, starting from ANY superposition state `ψ₀ ∈ ℤ[i]^N`:
  `qNormSq (qSub (qRun U O_H ψ₀ q) (qRun U O_G ψ₀ q)) ≤ 4 * q * ∑_{j < q} projNormSq S (qRun U O_H ψ₀ j)`.

Proved completely from first principles (unitary norm preservation, exact oracle-difference
bound, telescoping hybrid sum, and finite Hilbert Cauchy–Schwarz) with ZERO `sorry` and
ZERO custom axioms!
-/
theorem quantum_o2h_first_principles {N : Nat}
    (U : Nat → QUnitary N)
    (permH invH permG invG : Fin N → Fin N)
    (hLH : ∀ i, invH (permH i) = i) (hRH : ∀ j, permH (invH j) = j)
    (hLG : ∀ i, invG (permG i) = i) (hRG : ∀ j, permG (invG j) = j)
    (S : Fin N → Bool)
    (hAgree : ∀ i, S i = false → permH i = permG i)
    (hInvH : ∀ i, S (permH i) = S i)
    (hInvG : ∀ i, S (permG i) = S i)
    (ψ₀ : QState N) (q : Nat) :
    let O_H := oracleUnitary permH invH hLH hRH
    let O_G := oracleUnitary permG invG hLG hRG
    qNormSq (qSub (qRun U O_H ψ₀ q) (qRun U O_G ψ₀ q)) ≤
    4 * q * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val)) := by
  intro O_H O_G
  rw [qRun_diff_telescope U O_H O_G ψ₀ q]
  have hcs := quantum_sum_normSq_le q (fun j : Fin q =>
    qTail U O_G j.val q (qSub (O_H.apply (qRun U O_H ψ₀ j.val)) (O_G.apply (qRun U O_H ψ₀ j.val))))
  have hterm : ∀ j : Fin q,
      qNormSq (qTail U O_G j.val q (qSub (O_H.apply (qRun U O_H ψ₀ j.val)) (O_G.apply (qRun U O_H ψ₀ j.val)))) ≤
      4 * projNormSq S (qRun U O_H ψ₀ j.val) := by
    intro j
    rw [qTail_norm_preserving]
    exact quantum_oracle_diff_bound permH invH permG invG hLH hRH hLG hRG S hAgree hInvH hInvG _
  have hsum_le :
      finSumNat (fun j : Fin q =>
        qNormSq (qTail U O_G j.val q (qSub (O_H.apply (qRun U O_H ψ₀ j.val)) (O_G.apply (qRun U O_H ψ₀ j.val))))) ≤
      4 * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val)) := by
    rw [← finSumNat_mul_left_q]
    exact finSumNat_le_q _ _ hterm
  have hmul := Nat.mul_le_mul_left q hsum_le
  have hcomm : q * (4 * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val))) =
      4 * q * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val)) := by
    rw [← Nat.mul_assoc, Nat.mul_comm q 4]
  exact Nat.le_trans hcs (hcomm ▸ hmul)

/-! ## 5. Exact Integer Cauchy–Schwarz & First-Principles Measurement-Probability O2H Bridge -/

/-- Exact unsigned distance `|a - b| : Nat`. -/
def qNatDist (a b : Nat) : Nat := (a - b) + (b - a)

/-- Exact signed sum over `Fin N` in `Int`. -/
private def qSumInt : {N : Nat} → (Fin N → Int) → Int
  | 0, _ => 0
  | k + 1, f => qSumInt (fun i : Fin k => f i.castSucc) + f (Fin.last k)

private theorem qSumInt_add {N : Nat} (f g : Fin N → Int) :
    qSumInt (fun i => f i + g i) = qSumInt f + qSumInt g := by
  induction N with
  | zero => rfl
  | succ k ih =>
      simp only [qSumInt]
      rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
      omega

private theorem qSumInt_sub {N : Nat} (f g : Fin N → Int) :
    qSumInt (fun i => f i - g i) = qSumInt f - qSumInt g := by
  induction N with
  | zero => rfl
  | succ k ih =>
      simp only [qSumInt]
      rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
      omega

private theorem qSumInt_mul_left {N : Nat} (c : Int) (f : Fin N → Int) :
    qSumInt (fun i => c * f i) = c * qSumInt f := by
  induction N with
  | zero => simp [qSumInt]
  | succ k ih =>
      simp only [qSumInt]
      rw [ih (fun i => f i.castSucc), Int.mul_add]

private theorem qSumInt_mul_right {N : Nat} (f : Fin N → Int) (c : Int) :
    qSumInt (fun i => f i * c) = qSumInt f * c := by
  induction N with
  | zero => simp [qSumInt]
  | succ k ih =>
      simp only [qSumInt]
      rw [ih (fun i => f i.castSucc), Int.add_mul]

private theorem qSumInt_nonneg {N : Nat} (f : Fin N → Int) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ qSumInt f := by
  induction N with
  | zero => exact Int.le_refl 0
  | succ k ih =>
      simp only [qSumInt]
      have h1 := ih (fun i => f i.castSucc) (fun i => hf i.castSucc)
      have h2 := hf (Fin.last k)
      omega

private theorem qSumInt_ofNat {N : Nat} (f : Fin N → Nat) :
    (finSumNat f : Int) = qSumInt (fun i => (f i : Int)) := by
  induction N with
  | zero => rfl
  | succ k ih =>
      simp only [finSumNat, qSumInt, Int.natCast_add]
      rw [ih (fun i => f i.castSucc)]

/-- Exact 1D Lagrange Identity & Cauchy–Schwarz over `Fin N → Int`:
    `(∑ a_i b_i)^2 ≤ (∑ a_i^2) * (∑ b_i^2)`. -/
private theorem int_cauchy_schwarz {N : Nat} (a b : Fin N → Int) :
    qSumInt (fun i => a i * b i) * qSumInt (fun i => a i * b i) ≤
    qSumInt (fun i => a i * a i) * qSumInt (fun i => b i * b i) := by
  have hlag :
      qSumInt (fun i => qSumInt (fun j =>
        (a i * b j - a j * b i) * (a i * b j - a j * b i))) =
      2 * (qSumInt (fun i => a i * a i) * qSumInt (fun j => b j * b j) -
           qSumInt (fun i => a i * b i) * qSumInt (fun j => a j * b j)) := by
    have hterm : ∀ i j : Fin N,
        (a i * b j - a j * b i) * (a i * b j - a j * b i) =
        (a i * a i) * (b j * b j) + (a j * a j) * (b i * b i) - 2 * ((a i * b i) * (a j * b j)) := by
      intro i j
      have h1 : (a i * b j) * (a i * b j) = (a i * a i) * (b j * b j) := by
        rw [Int.mul_assoc, ← Int.mul_assoc (b j) (a i) (b j), Int.mul_comm (b j) (a i),
            Int.mul_assoc (a i) (b j) (b j), ← Int.mul_assoc]
      have h2 : (a j * b i) * (a j * b i) = (a j * a j) * (b i * b i) := by
        rw [Int.mul_assoc, ← Int.mul_assoc (b i) (a j) (b i), Int.mul_comm (b i) (a j),
            Int.mul_assoc (a j) (b i) (b i), ← Int.mul_assoc]
      have h3 : (a i * b j) * (a j * b i) = (a i * b i) * (a j * b j) := by
        rw [Int.mul_assoc (a i) (b j), Int.mul_comm (b j) (a j * b i),
            Int.mul_assoc (a j) (b i) (b j), Int.mul_comm (a j) (b i * b j),
            Int.mul_assoc (b i) (b j) (a j), Int.mul_comm (b j) (a j),
            ← Int.mul_assoc (a i) (b i)]
      have h4 : (a j * b i) * (a i * b j) = (a i * b i) * (a j * b j) := by
        rw [Int.mul_comm, h3]
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, h1, h2, h3, h4]
      omega
    have hinner : ∀ i : Fin N,
        qSumInt (fun j => (a i * b j - a j * b i) * (a i * b j - a j * b i)) =
        (a i * a i) * qSumInt (fun j => b j * b j) +
        qSumInt (fun j => a j * a j) * (b i * b i) -
        2 * ((a i * b i) * qSumInt (fun j => a j * b j)) := by
      intro i
      have heq :
          (fun j => (a i * b j - a j * b i) * (a i * b j - a j * b i)) =
          (fun j => ((a i * a i) * (b j * b j) + (a j * a j) * (b i * b i)) -
                    2 * ((a i * b i) * (a j * b j))) := by
        funext j; exact hterm i j
      rw [heq, qSumInt_sub, qSumInt_add, qSumInt_mul_left, qSumInt_mul_right,
          qSumInt_mul_left, qSumInt_mul_left]
    have houter :
        (fun i => qSumInt (fun j => (a i * b j - a j * b i) * (a i * b j - a j * b i))) =
        (fun i => ((a i * a i) * qSumInt (fun j => b j * b j) +
                   qSumInt (fun j => a j * a j) * (b i * b i)) -
                  2 * ((a i * b i) * qSumInt (fun j => a j * b j))) := by
      funext i; exact hinner i
    rw [houter, qSumInt_sub, qSumInt_add, qSumInt_mul_right, qSumInt_mul_left,
        qSumInt_mul_left, qSumInt_mul_right]
    omega
  have hnn : 0 ≤ qSumInt (fun i => qSumInt (fun j =>
      (a i * b j - a j * b i) * (a i * b j - a j * b i))) := by
    apply qSumInt_nonneg; intro i
    apply qSumInt_nonneg; intro j
    exact int_sq_nonneg _
  rw [hlag] at hnn
  omega

/-- Exact Cauchy–Schwarz for `QState N` real inner product:
    `(∑ (u_i.1 v_i.1 + u_i.2 v_i.2))^2 ≤ qNormSq u * qNormSq v`. -/
private theorem qstate_cauchy_schwarz {N : Nat} (u v : QState N) :
    let dot := qSumInt (fun i : Fin N => (u i).1 * (v i).1 + (u i).2 * (v i).2)
    dot * dot ≤ (qNormSq u : Int) * (qNormSq v : Int) := by
  intro dot
  let a : Fin (N + N) → Int := fun k =>
    if h : k.val < N then (u ⟨k.val, h⟩).1 else (u ⟨k.val - N, by omega⟩).2
  let b : Fin (N + N) → Int := fun k =>
    if h : k.val < N then (v ⟨k.val, h⟩).1 else (v ⟨k.val - N, by omega⟩).2
  have hsplit : ∀ (f : Fin (N + N) → Int),
      qSumInt f =
      qSumInt (fun i : Fin N => f ⟨i.val, by omega⟩) +
      qSumInt (fun i : Fin N => f ⟨N + i.val, by omega⟩) := by
    intro f
    have gen : ∀ (m : Nat) (g : Fin (N + m) → Int),
        qSumInt g =
        qSumInt (fun i : Fin N => g ⟨i.val, by omega⟩) +
        qSumInt (fun i : Fin m => g ⟨N + i.val, by omega⟩) := by
      intro m
      induction m with
      | zero =>
          intro g
          simp only [qSumInt, Int.add_zero]
          rfl
      | succ k ih =>
          intro g
          have ih' := ih (fun j : Fin (N + k) => g j.castSucc)
          change qSumInt (fun j : Fin (N + k) => g j.castSucc) + g (Fin.last (N + k)) =
            qSumInt (fun i : Fin N => g ⟨i.val, by omega⟩) +
            (qSumInt (fun i : Fin k => g ⟨N + i.val, by omega⟩) + g ⟨N + k, by omega⟩)
          rw [ih']
          have h1 :
              (fun i : Fin N => g (Fin.castSucc ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right N k)⟩)) =
              (fun i : Fin N => g ⟨i.val, by omega⟩) := rfl
          have h2 :
              (fun i : Fin k => g (Fin.castSucc ⟨N + i.val, Nat.add_lt_add_left i.isLt N⟩)) =
              (fun i : Fin k => g ⟨N + i.val, by omega⟩) := rfl
          have h3 : g (Fin.last (N + k)) = g ⟨N + k, by omega⟩ := rfl
          rw [h1, h2, h3]
          omega
    exact gen N f
  have hdot : qSumInt (fun k => a k * b k) = dot := by
    rw [hsplit (fun k => a k * b k)]
    have h1 :
        (fun i : Fin N => a ⟨i.val, by omega⟩ * b ⟨i.val, by omega⟩) =
        (fun i : Fin N => (u i).1 * (v i).1) := by
      funext i; dsimp [a, b]; simp [i.isLt]
    have h2 :
        (fun i : Fin N => a ⟨N + i.val, by omega⟩ * b ⟨N + i.val, by omega⟩) =
        (fun i : Fin N => (u i).2 * (v i).2) := by
      funext i; dsimp [a, b]
      have hnot : ¬ (N + i.val < N) := by omega
      have hsub : N + i.val - N = i.val := by omega
      simp [hnot, hsub]
    rw [h1, h2, ← qSumInt_add]
  have hnorm_u : qSumInt (fun k => a k * a k) = (qNormSq u : Int) := by
    rw [hsplit (fun k => a k * a k)]
    have h1 :
        (fun i : Fin N => a ⟨i.val, by omega⟩ * a ⟨i.val, by omega⟩) =
        (fun i : Fin N => (u i).1 * (u i).1) := by
      funext i; dsimp [a]; simp [i.isLt]
    have h2 :
        (fun i : Fin N => a ⟨N + i.val, by omega⟩ * a ⟨N + i.val, by omega⟩) =
        (fun i : Fin N => (u i).2 * (u i).2) := by
      funext i; dsimp [a]
      have hnot : ¬ (N + i.val < N) := by omega
      have hsub : N + i.val - N = i.val := by omega
      simp [hnot, hsub]
    rw [h1, h2, ← qSumInt_add, qNormSq, qSumInt_ofNat]
    congr 1; funext i
    dsimp [cNormSq]
    push_cast
    rw [int_sq_natAbs, int_sq_natAbs]
  have hnorm_v : qSumInt (fun k => b k * b k) = (qNormSq v : Int) := by
    rw [hsplit (fun k => b k * b k)]
    have h1 :
        (fun i : Fin N => b ⟨i.val, by omega⟩ * b ⟨i.val, by omega⟩) =
        (fun i : Fin N => (v i).1 * (v i).1) := by
      funext i; dsimp [b]; simp [i.isLt]
    have h2 :
        (fun i : Fin N => b ⟨N + i.val, by omega⟩ * b ⟨N + i.val, by omega⟩) =
        (fun i : Fin N => (v i).2 * (v i).2) := by
      funext i; dsimp [b]
      have hnot : ¬ (N + i.val < N) := by omega
      have hsub : N + i.val - N = i.val := by omega
      simp [hnot, hsub]
    rw [h1, h2, ← qSumInt_add, qNormSq, qSumInt_ofNat]
    congr 1; funext i
    dsimp [cNormSq]
    push_cast
    rw [int_sq_natAbs, int_sq_natAbs]
  have hcs := int_cauchy_schwarz a b
  rw [hdot, hnorm_u, hnorm_v] at hcs
  exact hcs

private theorem cNormSq_add_le (a b : CInt) :
    cNormSq (cAdd a b) ≤ 2 * cNormSq a + 2 * cNormSq b := by
  have h1 : ∀ x y : Int,
      ((x + y).natAbs * (x + y).natAbs : Int) ≤
      2 * (x.natAbs * x.natAbs : Int) + 2 * (y.natAbs * y.natAbs : Int) := by
    intro x y
    rw [int_sq_natAbs, int_sq_natAbs, int_sq_natAbs]
    have hnn := int_sq_nonneg (x - y)
    have hid :
        2 * (x * x) + 2 * (y * y) - (x + y) * (x + y) = (x - y) * (x - y) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.add_mul, Int.mul_add, Int.mul_add]
      have hcomm : y * x = x * y := Int.mul_comm y x
      omega
    omega
  have ha := h1 a.1 b.1
  have hb := h1 a.2 b.2
  dsimp [cNormSq, cAdd]
  omega

private theorem projNormSq_le_qNormSq {N : Nat} (M : Fin N → Bool) (ψ : QState N) :
    projNormSq M ψ ≤ qNormSq ψ := by
  unfold projNormSq qNormSq qProj
  apply finSumNat_le_q
  intro i
  cases M i <;> simp [cZero, cNormSq]

private theorem qNormSq_add_le {N : Nat} (ψ φ : QState N) :
    qNormSq (qAdd ψ φ) ≤ 2 * qNormSq ψ + 2 * qNormSq φ := by
  unfold qNormSq qAdd
  have h1 : finSumNat (fun i : Fin N => cNormSq (cAdd (ψ i) (φ i))) ≤
      finSumNat (fun i : Fin N => 2 * cNormSq (ψ i) + 2 * cNormSq (φ i)) :=
    finSumNat_le_q _ _ (fun i => cNormSq_add_le (ψ i) (φ i))
  rw [finSumNat_add_q, finSumNat_mul_left_q, finSumNat_mul_left_q] at h1
  exact h1

/-- Exact norm preservation of `qRun`: every step applies two norm-preserving unitaries. -/
theorem qRun_norm_preserving {N : Nat} (U : Nat → QUnitary N) (O : QUnitary N)
    (ψ₀ : QState N) : ∀ q : Nat, qNormSq (qRun U O ψ₀ q) = qNormSq ψ₀
  | 0 => rfl
  | q + 1 => by
      simp only [qRun]
      rw [(U q).norm_preserving, O.norm_preserving, qRun_norm_preserving U O ψ₀ q]

/--
**Theorem 62 (`quantum_measurement_diff_bound`):**
First-principles quantum measurement-probability continuity bound over `ℤ[i]^N`:
For ANY two quantum states `ψ, φ : QState N` and ANY computational-basis measurement
acceptance event `M : Fin N → Bool`:
  `natDist (projNormSq M ψ) (projNormSq M φ)^2 ≤ qNormSq (qSub ψ φ) * (2 * qNormSq ψ + 2 * qNormSq φ)`.
-/
theorem quantum_measurement_diff_bound {N : Nat} (M : Fin N → Bool) (ψ φ : QState N) :
    qNatDist (projNormSq M ψ) (projNormSq M φ) * qNatDist (projNormSq M ψ) (projNormSq M φ) ≤
    qNormSq (qSub ψ φ) * (2 * qNormSq ψ + 2 * qNormSq φ) := by
  let u : QState N := qProj M (qSub ψ φ)
  let v : QState N := qProj M (qAdd ψ φ)
  have hdiff :
      ((projNormSq M ψ : Int) - (projNormSq M φ : Int)) =
      qSumInt (fun i : Fin N => (u i).1 * (v i).1 + (u i).2 * (v i).2) := by
    unfold projNormSq qNormSq
    rw [qSumInt_ofNat, qSumInt_ofNat, ← qSumInt_sub]
    congr 1; funext i
    dsimp [u, v, qProj, qSub, qAdd, cSub, cAdd, cNormSq, cZero]
    cases M i with
    | false => simp
    | true =>
        simp only [↓reduceIte]
        push_cast
        rw [int_sq_natAbs, int_sq_natAbs, int_sq_natAbs, int_sq_natAbs]
        have h1 : (ψ i).1 * (ψ i).1 - (φ i).1 * (φ i).1 =
            ((ψ i).1 - (φ i).1) * ((ψ i).1 + (φ i).1) := by
          rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (φ i).1 (ψ i).1]; omega
        have h2 : (ψ i).2 * (ψ i).2 - (φ i).2 * (φ i).2 =
            ((ψ i).2 - (φ i).2) * ((ψ i).2 + (φ i).2) := by
          rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (φ i).2 (ψ i).2]; omega
        omega
  have hcs := qstate_cauchy_schwarz u v
  rw [← hdiff] at hcs
  have hdist_sq :
      ((qNatDist (projNormSq M ψ) (projNormSq M φ) * qNatDist (projNormSq M ψ) (projNormSq M φ) : Nat) : Int) =
      ((projNormSq M ψ : Int) - (projNormSq M φ : Int)) *
      ((projNormSq M ψ : Int) - (projNormSq M φ : Int)) := by
    unfold qNatDist
    by_cases hle : projNormSq M φ ≤ projNormSq M ψ
    · have hsub : ((projNormSq M ψ - projNormSq M φ : Nat) : Int) =
          (projNormSq M ψ : Int) - (projNormSq M φ : Int) := Int.ofNat_sub hle
      have h0 : projNormSq M φ - projNormSq M ψ = 0 := Nat.sub_eq_zero_of_le hle
      rw [h0, Nat.add_zero]
      push_cast; rw [hsub]
    · have hlt : projNormSq M ψ ≤ projNormSq M φ := by omega
      have hsub : ((projNormSq M φ - projNormSq M ψ : Nat) : Int) =
          (projNormSq M φ : Int) - (projNormSq M ψ : Int) := Int.ofNat_sub hlt
      have h0 : projNormSq M ψ - projNormSq M φ = 0 := Nat.sub_eq_zero_of_le hlt
      rw [h0, Nat.zero_add]
      push_cast; rw [hsub]
      have hneg : ((projNormSq M φ : Int) - (projNormSq M ψ : Int)) =
          -((projNormSq M ψ : Int) - (projNormSq M φ : Int)) := by omega
      rw [hneg, Int.neg_mul_neg]
  have hnat_cs :
      qNatDist (projNormSq M ψ) (projNormSq M φ) * qNatDist (projNormSq M ψ) (projNormSq M φ) ≤
      projNormSq M (qSub ψ φ) * projNormSq M (qAdd ψ φ) := by
    have : (((qNatDist (projNormSq M ψ) (projNormSq M φ) * qNatDist (projNormSq M ψ) (projNormSq M φ) : Nat)) : Int) ≤
        (((projNormSq M (qSub ψ φ) * projNormSq M (qAdd ψ φ) : Nat)) : Int) := by
      rw [hdist_sq]
      push_cast
      exact hcs
    omega
  have hu_le : projNormSq M (qSub ψ φ) ≤ qNormSq (qSub ψ φ) := projNormSq_le_qNormSq M _
  have hv_le : projNormSq M (qAdd ψ φ) ≤ 2 * qNormSq ψ + 2 * qNormSq φ :=
    Nat.le_trans (projNormSq_le_qNormSq M _) (qNormSq_add_le ψ φ)
  exact Nat.le_trans hnat_cs (Nat.mul_le_mul hu_le hv_le)

/--
**Theorem 63 (`quantum_o2h_measurement_advantage`):**
End-to-end **First-Principles QROM O2H Measurement-Advantage Bound** over `ℤ[i]^N`:
For ANY `q`-query quantum algorithm alternating arbitrary linear unitaries `U_0..U_{q-1}`
with concrete quantum oracles `O_H` vs `O_G` agreeing outside `S`, and ANY measurement
acceptance predicate `M : Fin N → Bool`:
  `(qNatDist (projNormSq M ψ_H^(q)) (projNormSq M ψ_G^(q)))^2
    ≤ 16 * q * qNormSq ψ₀ * ∑_{j < q} projNormSq S (ψ_H^(j))`.
Dividing by `(qNormSq ψ₀)^2` yields `|Pr[A^H = 1] - Pr[A^G = 1]| ≤ 4 * √(q * ∑_{j<q} Pr[Find_j])`.
-/
theorem quantum_o2h_measurement_advantage {N : Nat}
    (U : Nat → QUnitary N)
    (permH invH permG invG : Fin N → Fin N)
    (hLH : ∀ i, invH (permH i) = i) (hRH : ∀ j, permH (invH j) = j)
    (hLG : ∀ i, invG (permG i) = i) (hRG : ∀ j, permG (invG j) = j)
    (S M : Fin N → Bool)
    (hAgree : ∀ i, S i = false → permH i = permG i)
    (hInvH : ∀ i, S (permH i) = S i)
    (hInvG : ∀ i, S (permG i) = S i)
    (ψ₀ : QState N) (q : Nat) :
    let O_H := oracleUnitary permH invH hLH hRH
    let O_G := oracleUnitary permG invG hLG hRG
    let Δ := qNatDist (projNormSq M (qRun U O_H ψ₀ q)) (projNormSq M (qRun U O_G ψ₀ q))
    Δ * Δ ≤ 16 * q * qNormSq ψ₀ * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val)) := by
  intro O_H O_G Δ
  have hmeas := quantum_measurement_diff_bound M (qRun U O_H ψ₀ q) (qRun U O_G ψ₀ q)
  rw [qRun_norm_preserving U O_H ψ₀ q, qRun_norm_preserving U O_G ψ₀ q] at hmeas
  have h4 : 2 * qNormSq ψ₀ + 2 * qNormSq ψ₀ = 4 * qNormSq ψ₀ := by omega
  rw [h4] at hmeas
  have ho2h := quantum_o2h_first_principles U permH invH permG invG hLH hRH hLG hRG S hAgree hInvH hInvG ψ₀ q
  have hmul := Nat.mul_le_mul_right (4 * qNormSq ψ₀) ho2h
  have hstep := Nat.le_trans hmeas hmul
  have hrew :
      4 * q * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val)) * (4 * qNormSq ψ₀) =
      16 * q * qNormSq ψ₀ * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val)) := by
    have h1 : 4 * q * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val)) * (4 * qNormSq ψ₀) =
        (4 * q * (4 * qNormSq ψ₀)) * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val)) := by
      rw [Nat.mul_assoc, Nat.mul_comm (finSumNat _) (4 * qNormSq ψ₀), ← Nat.mul_assoc]
    have h2 : 4 * q * (4 * qNormSq ψ₀) = 16 * q * qNormSq ψ₀ := by
      rw [Nat.mul_assoc 4 q, ← Nat.mul_assoc q 4, Nat.mul_comm q 4, Nat.mul_assoc 4 q,
          ← Nat.mul_assoc 4 4, ← Nat.mul_assoc]
    rw [h1, h2]
  exact hrew ▸ hstep

/-! ## 6. Sharp Factor-2 Ambainis–Hamburg–Unruh Measurement O2H Bound (Weighted AM–GM on `M, ¬M`) -/

private theorem projNormSq_add_compl {N : Nat} (M : Fin N → Bool) (ψ : QState N) :
    projNormSq M ψ + projNormSq (fun i => !M i) ψ = qNormSq ψ := by
  unfold projNormSq qNormSq qProj
  rw [← finSumNat_add_q]
  congr 1; funext i
  cases h : M i <;> simp [h, cZero, cNormSq]

private theorem quantum_measurement_diff_proj_bound {N : Nat} (M : Fin N → Bool) (ψ φ : QState N) :
    qNatDist (projNormSq M ψ) (projNormSq M φ) * qNatDist (projNormSq M ψ) (projNormSq M φ) ≤
    projNormSq M (qSub ψ φ) * (2 * projNormSq M ψ + 2 * projNormSq M φ) := by
  let u : QState N := qProj M (qSub ψ φ)
  let v : QState N := qProj M (qAdd ψ φ)
  have hdiff :
      ((projNormSq M ψ : Int) - (projNormSq M φ : Int)) =
      qSumInt (fun i : Fin N => (u i).1 * (v i).1 + (u i).2 * (v i).2) := by
    unfold projNormSq qNormSq
    rw [qSumInt_ofNat, qSumInt_ofNat, ← qSumInt_sub]
    congr 1; funext i
    dsimp [u, v, qProj, qSub, qAdd, cSub, cAdd, cNormSq, cZero]
    cases M i with
    | false => simp
    | true =>
        simp only [↓reduceIte]
        push_cast
        rw [int_sq_natAbs, int_sq_natAbs, int_sq_natAbs, int_sq_natAbs]
        have h1 : (ψ i).1 * (ψ i).1 - (φ i).1 * (φ i).1 =
            ((ψ i).1 - (φ i).1) * ((ψ i).1 + (φ i).1) := by
          rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (φ i).1 (ψ i).1]; omega
        have h2 : (ψ i).2 * (ψ i).2 - (φ i).2 * (φ i).2 =
            ((ψ i).2 - (φ i).2) * ((ψ i).2 + (φ i).2) := by
          rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (φ i).2 (ψ i).2]; omega
        omega
  have hcs := qstate_cauchy_schwarz u v
  rw [← hdiff] at hcs
  have hdist_sq :
      ((qNatDist (projNormSq M ψ) (projNormSq M φ) * qNatDist (projNormSq M ψ) (projNormSq M φ) : Nat) : Int) =
      ((projNormSq M ψ : Int) - (projNormSq M φ : Int)) *
      ((projNormSq M ψ : Int) - (projNormSq M φ : Int)) := by
    unfold qNatDist
    by_cases hle : projNormSq M φ ≤ projNormSq M ψ
    · have hsub : ((projNormSq M ψ - projNormSq M φ : Nat) : Int) =
          (projNormSq M ψ : Int) - (projNormSq M φ : Int) := Int.ofNat_sub hle
      have h0 : projNormSq M φ - projNormSq M ψ = 0 := Nat.sub_eq_zero_of_le hle
      rw [h0, Nat.add_zero]
      push_cast; rw [hsub]
    · have hlt : projNormSq M ψ ≤ projNormSq M φ := by omega
      have hsub : ((projNormSq M φ - projNormSq M ψ : Nat) : Int) =
          (projNormSq M φ : Int) - (projNormSq M ψ : Int) := Int.ofNat_sub hlt
      have h0 : projNormSq M ψ - projNormSq M φ = 0 := Nat.sub_eq_zero_of_le hlt
      rw [h0, Nat.zero_add]
      push_cast; rw [hsub]
      have hneg : ((projNormSq M φ : Int) - (projNormSq M ψ : Int)) =
          -((projNormSq M ψ : Int) - (projNormSq M φ : Int)) := by omega
      rw [hneg, Int.neg_mul_neg]
  have hnat_cs :
      qNatDist (projNormSq M ψ) (projNormSq M φ) * qNatDist (projNormSq M ψ) (projNormSq M φ) ≤
      projNormSq M (qSub ψ φ) * projNormSq M (qAdd ψ φ) := by
    have : (((qNatDist (projNormSq M ψ) (projNormSq M φ) * qNatDist (projNormSq M ψ) (projNormSq M φ) : Nat)) : Int) ≤
        (((projNormSq M (qSub ψ φ) * projNormSq M (qAdd ψ φ) : Nat)) : Int) := by
      rw [hdist_sq]; push_cast; exact hcs
    omega
  have hv_le : projNormSq M (qAdd ψ φ) ≤ 2 * projNormSq M ψ + 2 * projNormSq M φ := by
    have h1 : projNormSq M (qAdd ψ φ) = qNormSq (qAdd (qProj M ψ) (qProj M φ)) := by
      unfold projNormSq qNormSq qProj qAdd
      congr 1; funext i
      cases h : M i <;> simp [h, cAdd, cZero]
    rw [h1]
    exact qNormSq_add_le (qProj M ψ) (qProj M φ)
  exact Nat.le_trans hnat_cs (Nat.mul_le_mul_left _ hv_le)

/--
**Theorem 68 (`quantum_measurement_diff_sharp` — Sharp Trace-Distance Continuity):**
For ANY two equal-norm quantum states `ψ, φ : QState N` (`qNormSq ψ = S`, `qNormSq φ = S`)
and ANY computational-basis measurement predicate `M : Fin N → Bool`, weighted Cauchy–Schwarz
on `M` and `¬M` plus AM–GM proves the **sharp factor-1** inequality:
  `qNatDist (projNormSq M ψ) (projNormSq M φ)^2 ≤ S * qNormSq (qSub ψ φ)`.
(Dividing by `S^2` gives `|Pr[M(ψ)] - Pr[M(φ)]| ≤ ‖|ψ⟩ - |φ⟩‖`, 4× tighter than the naive bound!)
-/
theorem quantum_measurement_diff_sharp {N : Nat} (M : Fin N → Bool) (ψ φ : QState N) (S : Nat)
    (hψ : qNormSq ψ = S) (hφ : qNormSq φ = S) :
    qNatDist (projNormSq M ψ) (projNormSq M φ) * qNatDist (projNormSq M ψ) (projNormSq M φ) ≤
    S * qNormSq (qSub ψ φ) := by
  let a := projNormSq M ψ
  let b := projNormSq M φ
  let c := projNormSq (fun i => !M i) ψ
  let d := projNormSq (fun i => !M i) φ
  let X := projNormSq M (qSub ψ φ)
  let Y := projNormSq (fun i => !M i) (qSub ψ φ)
  have hac : a + c = S := (projNormSq_add_compl M ψ).trans hψ
  have hbd : b + d = S := (projNormSq_add_compl M φ).trans hφ
  have hXY : X + Y = qNormSq (qSub ψ φ) := projNormSq_add_compl M (qSub ψ φ)
  have hdist_eq : qNatDist c d = qNatDist a b := by
    unfold qNatDist; omega
  have hM := quantum_measurement_diff_proj_bound M ψ φ
  have hcM := quantum_measurement_diff_proj_bound (fun i => !M i) ψ φ
  rw [hdist_eq] at hcM
  change qNatDist a b * qNatDist a b ≤ X * (2 * a + 2 * b) at hM
  change qNatDist a b * qNatDist a b ≤ Y * (2 * c + 2 * d) at hcM
  by_cases hS0 : S = 0
  · have ha0 : a = 0 := by omega
    have hb0 : b = 0 := by omega
    change qNatDist a b * qNatDist a b ≤ S * qNormSq (qSub ψ φ)
    rw [ha0, hb0]; simp [qNatDist]
  · have hSpos : 0 < 2 * S := by omega
    have h1 : (c + d) * (qNatDist a b * qNatDist a b) ≤ (c + d) * (X * (2 * a + 2 * b)) :=
      Nat.mul_le_mul_left (c + d) hM
    have h2 : (a + b) * (qNatDist a b * qNatDist a b) ≤ (a + b) * (Y * (2 * c + 2 * d)) :=
      Nat.mul_le_mul_left (a + b) hcM
    have hsum :
        ((a + b) + (c + d)) * (qNatDist a b * qNatDist a b) ≤
        2 * ((a + b) * (c + d)) * (X + Y) := by
      have hL : ((a + b) + (c + d)) * (qNatDist a b * qNatDist a b) =
          (c + d) * (qNatDist a b * qNatDist a b) + (a + b) * (qNatDist a b * qNatDist a b) := by
        rw [Nat.add_mul, Nat.add_comm]
      have hR1 : (c + d) * (X * (2 * a + 2 * b)) = 2 * ((a + b) * (c + d)) * X := by
        have h2ab : 2 * a + 2 * b = 2 * (a + b) := by omega
        rw [h2ab, Nat.mul_comm X (2 * (a + b)), ← Nat.mul_assoc (c + d) (2 * (a + b)) X,
            ← Nat.mul_assoc (c + d) 2 (a + b), Nat.mul_comm (c + d) 2,
            Nat.mul_assoc 2 (c + d) (a + b), Nat.mul_comm (c + d) (a + b)]
      have hR2 : (a + b) * (Y * (2 * c + 2 * d)) = 2 * ((a + b) * (c + d)) * Y := by
        have h2cd : 2 * c + 2 * d = 2 * (c + d) := by omega
        rw [h2cd, Nat.mul_comm Y (2 * (c + d)), ← Nat.mul_assoc (a + b) (2 * (c + d)) Y,
            ← Nat.mul_assoc (a + b) 2 (c + d), Nat.mul_comm (a + b) 2, Nat.mul_assoc 2 (a + b) (c + d)]
      have hR : (c + d) * (X * (2 * a + 2 * b)) + (a + b) * (Y * (2 * c + 2 * d)) =
          2 * ((a + b) * (c + d)) * (X + Y) := by
        rw [hR1, hR2, ← Nat.mul_add]
      rw [hL, ← hR]
      exact Nat.add_le_add h1 h2
    have h2S : (a + b) + (c + d) = 2 * S := by omega
    -- Exact AM-GM: (a + b) * (c + d) ≤ S * S because ((a + b) - S)^2 ≥ 0
    have hamgm : (a + b) * (c + d) ≤ S * S := by
      have hInt : (((a + b) * (c + d) : Nat) : Int) ≤ ((S * S : Nat) : Int) := by
        have hnn := int_sq_nonneg (((a + b : Nat) : Int) - (S : Int))
        have hcd : ((c + d : Nat) : Int) = 2 * (S : Int) - ((a + b : Nat) : Int) := by omega
        rw [Int.natCast_mul, Int.natCast_mul, hcd]
        rw [Int.mul_sub]
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub] at hnn
        have hc1 : ((a + b : Nat) : Int) * (2 * (S : Int)) = 2 * (((a + b : Nat) : Int) * (S : Int)) := by
          rw [← Int.mul_assoc, Int.mul_comm ((a + b : Nat) : Int) 2, Int.mul_assoc]
        have hc2 : (S : Int) * ((a + b : Nat) : Int) = ((a + b : Nat) : Int) * (S : Int) :=
          Int.mul_comm _ _
        omega
      omega
    have hbound :
        2 * S * (qNatDist a b * qNatDist a b) ≤ 2 * S * (S * qNormSq (qSub ψ φ)) := by
      rw [← h2S, ← hXY]
      have hstep := Nat.mul_le_mul_right (X + Y) (Nat.mul_le_mul_left 2 hamgm)
      have hrew : 2 * (S * S) * (X + Y) = ((a + b) + (c + d)) * (S * (X + Y)) := by
        rw [h2S, ← Nat.mul_assoc 2 S S, Nat.mul_assoc (2 * S) S (X + Y)]
      exact Nat.le_trans hsum (hrew ▸ hstep)
    exact Nat.le_of_mul_le_mul_left hbound hSpos

/--
**Theorem 69 (`quantum_o2h_measurement_advantage_sharp` — Exact Factor-2 AHU QROM O2H):**
Tightens Theorem 63 by **4×** to the **exact Ambainis–Hamburg–Unruh (CRYPTO 2019) constant `2`**:
  `(qNatDist (projNormSq M ψ_H^(q)) (projNormSq M ψ_G^(q)))^2
    ≤ 4 * q * qNormSq ψ₀ * ∑_{j < q} projNormSq S (ψ_H^(j))`.
Dividing by `(qNormSq ψ₀)^2` and taking square roots yields the exact sharp bound:
  `|Pr[A^H = 1] - Pr[A^G = 1]| ≤ 2 * √(q * ∑_{j < q} Pr[Find_j])`!
-/
theorem quantum_o2h_measurement_advantage_sharp {N : Nat}
    (U : Nat → QUnitary N)
    (permH invH permG invG : Fin N → Fin N)
    (hLH : ∀ i, invH (permH i) = i) (hRH : ∀ j, permH (invH j) = j)
    (hLG : ∀ i, invG (permG i) = i) (hRG : ∀ j, permG (invG j) = j)
    (S M : Fin N → Bool)
    (hAgree : ∀ i, S i = false → permH i = permG i)
    (hInvH : ∀ i, S (permH i) = S i)
    (hInvG : ∀ i, S (permG i) = S i)
    (ψ₀ : QState N) (q : Nat) :
    let O_H := oracleUnitary permH invH hLH hRH
    let O_G := oracleUnitary permG invG hLG hRG
    let Δ := qNatDist (projNormSq M (qRun U O_H ψ₀ q)) (projNormSq M (qRun U O_G ψ₀ q))
    Δ * Δ ≤ 4 * q * qNormSq ψ₀ * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val)) := by
  intro O_H O_G Δ
  have hmeas := quantum_measurement_diff_sharp M (qRun U O_H ψ₀ q) (qRun U O_G ψ₀ q) (qNormSq ψ₀)
    (qRun_norm_preserving U O_H ψ₀ q) (qRun_norm_preserving U O_G ψ₀ q)
  have ho2h := quantum_o2h_first_principles U permH invH permG invG hLH hRH hLG hRG S hAgree hInvH hInvG ψ₀ q
  have hmul := Nat.mul_le_mul_left (qNormSq ψ₀) ho2h
  have hstep := Nat.le_trans hmeas hmul
  have hrew :
      qNormSq ψ₀ * (4 * q * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val))) =
      4 * q * qNormSq ψ₀ * finSumNat (fun j : Fin q => projNormSq S (qRun U O_H ψ₀ j.val)) := by
    rw [← Nat.mul_assoc, Nat.mul_comm (qNormSq ψ₀) (4 * q)]
  exact hrew ▸ hstep

end BiVineProof
