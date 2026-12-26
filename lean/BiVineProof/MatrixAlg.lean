/-!
# BiVineProof.MatrixAlg

Self-contained algebraic theory of matrices over an arbitrary commutative ring `R`,
proving the core orthogonality and signal-cancellation identities of Bipartite
Oil-and-Vinegar (`BiVine-KEM`) with zero external dependencies and zero `sorry`.
-/

namespace BiVineProof

/-- Minimal commutative ring typeclass (self-contained, zero external dependencies). -/
class CommRing (R : Type) where
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  add_comm : ∀ a b : R, add a b = add b a
  zero_add : ∀ a : R, add zero a = a
  add_neg : ∀ a : R, add a (neg a) = zero
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b : R, mul a b = mul b a
  one_mul : ∀ a : R, mul one a = a
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)

namespace CommRing

variable {R : Type} [CommRing R]

def sub (a b : R) : R := add a (neg b)

theorem add_zero (a : R) : add a zero = a := by
  rw [add_comm, zero_add]

theorem neg_add (a : R) : add (neg a) a = zero := by
  rw [add_comm, add_neg]

theorem mul_one (a : R) : mul a one = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : R) : mul (add a b) c = add (mul a c) (mul b c) := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_cancel {a b c : R} (h : add a b = add a c) : b = c := by
  have h1 : add (neg a) (add a b) = add (neg a) (add a c) := congrArg (add (neg a)) h
  rw [← add_assoc, ← add_assoc, neg_add, zero_add, zero_add] at h1
  exact h1

theorem mul_zero (a : R) : mul a zero = zero := by
  have h : add (mul a zero) (mul a zero) = add (mul a zero) zero := by
    rw [← left_distrib, zero_add, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : R) : mul zero a = zero := by
  rw [mul_comm, mul_zero]

theorem neg_unique {a b : R} (h : add a b = zero) : b = neg a := by
  apply add_left_cancel (a := a)
  rw [h, add_neg]

theorem neg_add_distrib (a b : R) : neg (add a b) = add (neg a) (neg b) := by
  symm
  apply neg_unique
  calc add (add a b) (add (neg a) (neg b))
      = add a (add b (add (neg a) (neg b))) := add_assoc _ _ _
    _ = add a (add (add b (neg a)) (neg b)) := by rw [← add_assoc b (neg a) (neg b)]
    _ = add a (add (add (neg a) b) (neg b)) := by rw [add_comm b (neg a)]
    _ = add a (add (neg a) (add b (neg b))) := by rw [add_assoc (neg a) b (neg b)]
    _ = add a (add (neg a) zero) := by rw [add_neg]
    _ = add a (neg a) := by rw [add_zero]
    _ = zero := add_neg a

theorem neg_mul (a b : R) : mul (neg a) b = neg (mul a b) := by
  apply neg_unique
  rw [← right_distrib, add_neg, zero_mul]

theorem mul_neg (a b : R) : mul a (neg b) = neg (mul a b) := by
  rw [mul_comm, neg_mul, mul_comm]

theorem sub_self (a : R) : sub a a = zero := add_neg a

theorem add_sub_cancel (a b : R) : sub (add a b) a = b := by
  unfold sub
  rw [add_comm a b, add_assoc, add_neg, add_zero]

theorem sub_add_cancel (a b : R) : add (sub a b) b = a := by
  unfold sub
  rw [add_assoc, neg_add, add_zero]

end CommRing

/-- Finite sum over `Fin n` in a `CommRing`. -/
def finSum {R : Type} [CommRing R] : {n : Nat} → (Fin n → R) → R
  | 0, _ => CommRing.zero
  | n + 1, f => CommRing.add (finSum (fun i : Fin n => f i.castSucc)) (f (Fin.last n))

namespace FinSum

variable {R : Type} [CommRing R]

theorem ext {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) : finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last k)]

theorem zero_fn (n : Nat) : finSum (fun _ : Fin n => (CommRing.zero : R)) = CommRing.zero := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih, CommRing.zero_add]

theorem add_fn {n : Nat} (f g : Fin n → R) :
    finSum (fun i => CommRing.add (f i) (g i)) = CommRing.add (finSum f) (finSum g) := by
  induction n with
  | zero =>
    simp only [finSum, CommRing.zero_add]
  | succ k ih =>
    simp only [finSum]
    rw [ih]
    -- (A + B) + (c + d) = (A + c) + (B + d)
    let A := finSum (fun i : Fin k => f i.castSucc)
    let B := finSum (fun i : Fin k => g i.castSucc)
    let c := f (Fin.last k)
    let d := g (Fin.last k)
    change CommRing.add (CommRing.add A B) (CommRing.add c d) =
           CommRing.add (CommRing.add A c) (CommRing.add B d)
    calc CommRing.add (CommRing.add A B) (CommRing.add c d)
        = CommRing.add A (CommRing.add B (CommRing.add c d)) := CommRing.add_assoc A B _
      _ = CommRing.add A (CommRing.add (CommRing.add B c) d) := by rw [CommRing.add_assoc B c d]
      _ = CommRing.add A (CommRing.add (CommRing.add c B) d) := by rw [CommRing.add_comm B c]
      _ = CommRing.add A (CommRing.add c (CommRing.add B d)) := by rw [CommRing.add_assoc c B d]
      _ = CommRing.add (CommRing.add A c) (CommRing.add B d) := (CommRing.add_assoc A c _).symm

theorem mul_left {n : Nat} (c : R) (f : Fin n → R) :
    CommRing.mul c (finSum f) = finSum (fun i => CommRing.mul c (f i)) := by
  induction n with
  | zero =>
    simp only [finSum, CommRing.mul_zero]
  | succ k ih =>
    simp only [finSum, CommRing.left_distrib, ih]

theorem mul_right {n : Nat} (f : Fin n → R) (c : R) :
    CommRing.mul (finSum f) c = finSum (fun i => CommRing.mul (f i) c) := by
  rw [CommRing.mul_comm, mul_left]
  apply ext
  intro i
  exact CommRing.mul_comm _ _

theorem swap {m n : Nat} (f : Fin m → Fin n → R) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    symm
    exact zero_fn n
  | succ k ih =>
    simp only [finSum]
    rw [ih, ← add_fn]

theorem single {n : Nat} (j : Fin n) (f : Fin n → R)
    (h : ∀ i : Fin n, i ≠ j → f i = CommRing.zero) :
    finSum f = f j := by
  induction n with
  | zero => exact j.elim0
  | succ k ih =>
    simp only [finSum]
    by_cases hlast : j = Fin.last k
    · subst hlast
      have hz : finSum (fun i : Fin k => f i.castSucc) = CommRing.zero := by
        rw [← zero_fn k]
        apply ext
        intro i
        apply h i.castSucc
        intro heq
        have : i.val = k := congrArg Fin.val heq
        exact Nat.ne_of_lt i.isLt this
      rw [hz, CommRing.zero_add]
    · have hlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt) (fun hv => hlast (Fin.ext hv))
      let j' : Fin k := ⟨j.val, hlt⟩
      have hj : j'.castSucc = j := Fin.ext rfl
      have hlast0 : f (Fin.last k) = CommRing.zero := h (Fin.last k) (Ne.symm hlast)
      rw [hlast0, CommRing.add_zero]
      have hsub := ih j' (fun i => f i.castSucc) (fun i hi => by
        apply h i.castSucc
        intro heq
        apply hi
        apply Fin.ext
        have hv : i.val = j.val := congrArg Fin.val heq
        exact hv)
      rw [hsub, hj]

/-- Split a sum over `Fin (a + b)` into the first `a` terms plus the last `b` terms. -/
theorem split {a b : Nat} (f : Fin (a + b) → R) :
    finSum f = CommRing.add
      (finSum (fun i : Fin a => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right a b)⟩))
      (finSum (fun j : Fin b => f ⟨a + j.val, Nat.add_lt_add_left j.isLt a⟩)) := by
  induction b with
  | zero =>
    simp only [finSum, CommRing.add_zero]
    apply ext
    intro i
    rfl
  | succ k ih =>
    simp only [finSum]
    have hstep : finSum (fun i : Fin (a + k) => f i.castSucc) =
        CommRing.add
          (finSum (fun i : Fin a => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right a (k + 1))⟩))
          (finSum (fun j : Fin k => f ⟨a + j.val, Nat.add_lt_add_left (Nat.lt_succ_of_lt j.isLt) a⟩)) :=
      ih (fun i : Fin (a + k) => f i.castSucc)
    calc CommRing.add (finSum (fun i : Fin (a + k) => f i.castSucc)) (f (Fin.last (a + k)))
        = CommRing.add
            (CommRing.add
              (finSum (fun i : Fin a => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right a (k + 1))⟩))
              (finSum (fun j : Fin k => f ⟨a + j.val, Nat.add_lt_add_left (Nat.lt_succ_of_lt j.isLt) a⟩)))
            (f (Fin.last (a + k))) := by rw [hstep]
      _ = CommRing.add
            (finSum (fun i : Fin a => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right a (k + 1))⟩))
            (CommRing.add
              (finSum (fun j : Fin k => f ⟨a + j.val, Nat.add_lt_add_left (Nat.lt_succ_of_lt j.isLt) a⟩))
              (f (Fin.last (a + k)))) := CommRing.add_assoc _ _ _
      _ = CommRing.add
            (finSum (fun i : Fin a => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right a (k + 1))⟩))
            (CommRing.add
              (finSum (fun j : Fin k => f ⟨a + j.castSucc.val, Nat.add_lt_add_left j.castSucc.isLt a⟩))
              (f ⟨a + (Fin.last k).val, Nat.add_lt_add_left (Fin.last k).isLt a⟩)) := rfl

end FinSum

/-- Dense `m x n` matrix over `R`. -/
abbrev Mat (R : Type) (m n : Nat) := Fin m → Fin n → R

namespace Mat

variable {R : Type} [CommRing R]

def zero (m n : Nat) : Mat R m n := fun _ _ => CommRing.zero

def id (n : Nat) : Mat R n n := fun i j => if i = j then CommRing.one else CommRing.zero

def add {m n : Nat} (A B : Mat R m n) : Mat R m n :=
  fun i j => CommRing.add (A i j) (B i j)

def neg {m n : Nat} (A : Mat R m n) : Mat R m n :=
  fun i j => CommRing.neg (A i j)

def sub {m n : Nat} (A B : Mat R m n) : Mat R m n :=
  fun i j => CommRing.sub (A i j) (B i j)

def smul {m n : Nat} (c : R) (A : Mat R m n) : Mat R m n :=
  fun i j => CommRing.mul c (A i j)

def trans {m n : Nat} (A : Mat R m n) : Mat R n m :=
  fun i j => A j i

def mul {m k n : Nat} (A : Mat R m k) (B : Mat R k n) : Mat R m n :=
  fun i j => finSum (fun t : Fin k => CommRing.mul (A i t) (B t j))

def sumMat {K m n : Nat} (f : Fin K → Mat R m n) : Mat R m n :=
  fun i j => finSum (fun idx : Fin K => f idx i j)

def linComb {K m n : Nat} (r : Fin K → R) (Ms : Fin K → Mat R m n) : Mat R m n :=
  sumMat (fun idx => smul (r idx) (Ms idx))

/-- Vertical block stacking `[A ; B]` of `a x n` and `b x n` into `(a + b) x n`. -/
def vstack {a b n : Nat} (A : Mat R a n) (B : Mat R b n) : Mat R (a + b) n :=
  fun i j =>
    if h : i.val < a then
      A ⟨i.val, h⟩ j
    else
      B ⟨i.val - a, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt h) i.isLt⟩ j

/-- `2 x 2` block matrix `[[L, P], [Q, Rm]]` of size `(v + o) x (v + o)`. -/
def block2x2 {v o : Nat} (L : Mat R v v) (P : Mat R v o) (Q : Mat R o v) (Rm : Mat R o o) :
    Mat R (v + o) (v + o) :=
  fun i j =>
    if hi : i.val < v then
      if hj : j.val < v then
        L ⟨i.val, hi⟩ ⟨j.val, hj⟩
      else
        P ⟨i.val, hi⟩ ⟨j.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hj) j.isLt⟩
    else
      if hj : j.val < v then
        Q ⟨i.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hi) i.isLt⟩ ⟨j.val, hj⟩
      else
        Rm ⟨i.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hi) i.isLt⟩
           ⟨j.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hj) j.isLt⟩

omit [CommRing R] in
theorem ext {m n : Nat} {A B : Mat R m n} (h : ∀ i j, A i j = B i j) : A = B := by
  funext i j
  exact h i j

theorem add_zero {m n : Nat} (A : Mat R m n) : add A (zero m n) = A := by
  apply ext; intro i j; exact CommRing.add_zero _

theorem zero_add {m n : Nat} (A : Mat R m n) : add (zero m n) A = A := by
  apply ext; intro i j; exact CommRing.zero_add _

theorem add_comm {m n : Nat} (A B : Mat R m n) : add A B = add B A := by
  apply ext; intro i j; exact CommRing.add_comm _ _

theorem add_assoc {m n : Nat} (A B C : Mat R m n) : add (add A B) C = add A (add B C) := by
  apply ext; intro i j; exact CommRing.add_assoc _ _ _

theorem add_neg {m n : Nat} (A : Mat R m n) : add A (neg A) = zero m n := by
  apply ext; intro i j; exact CommRing.add_neg _

theorem add_sub_cancel {m n : Nat} (A B : Mat R m n) : sub (add A B) A = B := by
  apply ext; intro i j; exact CommRing.add_sub_cancel _ _

theorem sub_add_cancel {m n : Nat} (A B : Mat R m n) : add (sub A B) B = A := by
  apply ext; intro i j; exact CommRing.sub_add_cancel _ _

theorem mul_zero {m k n : Nat} (A : Mat R m k) : mul A (zero k n) = zero m n := by
  apply ext; intro i j
  simp only [mul, zero]
  calc finSum (fun t : Fin k => CommRing.mul (A i t) CommRing.zero)
      = finSum (fun _ : Fin k => (CommRing.zero : R)) := FinSum.ext (fun t => CommRing.mul_zero (A i t))
    _ = CommRing.zero := FinSum.zero_fn k

theorem zero_mul {m k n : Nat} (B : Mat R k n) : mul (zero m k) B = zero m n := by
  apply ext; intro i j
  simp only [mul, zero]
  calc finSum (fun t : Fin k => CommRing.mul CommRing.zero (B t j))
      = finSum (fun _ : Fin k => (CommRing.zero : R)) := FinSum.ext (fun t => CommRing.zero_mul (B t j))
    _ = CommRing.zero := FinSum.zero_fn k

theorem mul_id {m n : Nat} (A : Mat R m n) : mul A (id n) = A := by
  apply ext; intro i j
  simp only [mul, id]
  have h := FinSum.single j (fun t => CommRing.mul (A i t) (if t = j then CommRing.one else CommRing.zero))
    (fun t ht => by simp [ht, CommRing.mul_zero])
  rw [h]
  simp [CommRing.mul_one]

theorem id_mul {m n : Nat} (A : Mat R m n) : mul (id m) A = A := by
  apply ext; intro i j
  simp only [mul, id]
  have h := FinSum.single i (fun t => CommRing.mul (if i = t then CommRing.one else CommRing.zero) (A t j))
    (fun t ht => by
      have hne : i ≠ t := Ne.symm ht
      simp [hne, CommRing.zero_mul])
  rw [h]
  simp [CommRing.one_mul]

theorem mul_assoc {m p q n : Nat} (A : Mat R m p) (B : Mat R p q) (C : Mat R q n) :
    mul (mul A B) C = mul A (mul B C) := by
  apply ext; intro i j
  simp only [mul]
  calc finSum (fun u => CommRing.mul (finSum (fun t => CommRing.mul (A i t) (B t u))) (C u j))
      = finSum (fun u => finSum (fun t => CommRing.mul (CommRing.mul (A i t) (B t u)) (C u j))) := by
        apply FinSum.ext; intro u; exact FinSum.mul_right _ _
    _ = finSum (fun t => finSum (fun u => CommRing.mul (CommRing.mul (A i t) (B t u)) (C u j))) :=
        FinSum.swap _
    _ = finSum (fun t => finSum (fun u => CommRing.mul (A i t) (CommRing.mul (B t u) (C u j)))) := by
        apply FinSum.ext; intro t; apply FinSum.ext; intro u; exact CommRing.mul_assoc _ _ _
    _ = finSum (fun t => CommRing.mul (A i t) (finSum (fun u => CommRing.mul (B t u) (C u j)))) := by
        apply FinSum.ext; intro t; exact (FinSum.mul_left _ _).symm

theorem mul_add {m k n : Nat} (A : Mat R m k) (B C : Mat R k n) :
    mul A (add B C) = add (mul A B) (mul A C) := by
  apply ext; intro i j
  simp only [mul, add]
  rw [← FinSum.add_fn]
  apply FinSum.ext; intro t; exact CommRing.left_distrib _ _ _

theorem add_mul {m k n : Nat} (A B : Mat R m k) (C : Mat R k n) :
    mul (add A B) C = add (mul A C) (mul B C) := by
  apply ext; intro i j
  simp only [mul, add]
  rw [← FinSum.add_fn]
  apply FinSum.ext; intro t; exact CommRing.right_distrib _ _ _

theorem mul_smul {m k n : Nat} (A : Mat R m k) (c : R) (B : Mat R k n) :
    mul A (smul c B) = smul c (mul A B) := by
  apply ext; intro i j
  simp only [mul, smul]
  rw [FinSum.mul_left]
  apply FinSum.ext; intro t
  rw [← CommRing.mul_assoc, CommRing.mul_comm (A i t) c, CommRing.mul_assoc]

theorem smul_mul {m k n : Nat} (c : R) (A : Mat R m k) (B : Mat R k n) :
    mul (smul c A) B = smul c (mul A B) := by
  apply ext; intro i j
  simp only [mul, smul]
  rw [FinSum.mul_left]
  apply FinSum.ext; intro t
  exact CommRing.mul_assoc _ _ _

theorem trans_mul {m k n : Nat} (A : Mat R m k) (B : Mat R k n) :
    trans (mul A B) = mul (trans B) (trans A) := by
  apply ext; intro i j
  simp only [trans, mul]
  apply FinSum.ext; intro t; exact CommRing.mul_comm _ _

omit [CommRing R] in
theorem trans_trans {m n : Nat} (A : Mat R m n) : trans (trans A) = A := rfl

theorem mul_sumMat {K m k n : Nat} (A : Mat R m k) (f : Fin K → Mat R k n) :
    mul A (sumMat f) = sumMat (fun idx => mul A (f idx)) := by
  apply ext; intro i j
  simp only [mul, sumMat]
  calc finSum (fun t => CommRing.mul (A i t) (finSum (fun idx => f idx t j)))
      = finSum (fun t => finSum (fun idx => CommRing.mul (A i t) (f idx t j))) := by
        apply FinSum.ext; intro t; exact FinSum.mul_left _ _
    _ = finSum (fun idx => finSum (fun t => CommRing.mul (A i t) (f idx t j))) :=
        FinSum.swap _

theorem sumMat_mul {K m k n : Nat} (f : Fin K → Mat R m k) (B : Mat R k n) :
    mul (sumMat f) B = sumMat (fun idx => mul (f idx) B) := by
  apply ext; intro i j
  simp only [mul, sumMat]
  calc finSum (fun t => CommRing.mul (finSum (fun idx => f idx i t)) (B t j))
      = finSum (fun t => finSum (fun idx => CommRing.mul (f idx i t) (B t j))) := by
        apply FinSum.ext; intro t; exact FinSum.mul_right _ _
    _ = finSum (fun idx => finSum (fun t => CommRing.mul (f idx i t) (B t j))) :=
        FinSum.swap _

theorem sumMat_zero {K m n : Nat} : sumMat (fun _ : Fin K => zero (R := R) m n) = zero m n := by
  apply ext; intro i j; exact FinSum.zero_fn K

theorem smul_zero {m n : Nat} (c : R) : smul c (zero m n) = zero m n := by
  apply ext; intro i j; exact CommRing.mul_zero c

/--
**Theorem 1 (`bivine_block_orthogonality`):**
For `O_L = [S_L ; I_o]`, `O_R = [S_R ; I_o]`, and `M = [[L, P], [Q, Rm]]`,
we have the exact block formula
  `O_L^T * M * O_R = ((S_L^T * L + Q) * S_R + S_L^T * P) + Rm`.
In particular, choosing `Rm = -((S_L^T * L + Q) * S_R + S_L^T * P)` as in `BiVine-KEM`
KeyGen yields `O_L^T * M * O_R = 0`.
-/
theorem bivine_block_eval {v o : Nat}
    (S_L S_R : Mat R v o)
    (L : Mat R v v) (P : Mat R v o) (Q : Mat R o v) (Rm : Mat R o o) :
    mul (mul (trans (vstack S_L (id o))) (block2x2 L P Q Rm)) (vstack S_R (id o)) =
      add (add (mul (add (mul (trans S_L) L) Q) S_R) (mul (trans S_L) P)) Rm := by
  -- First compute T = O_L^T * M as a (v + o)-column matrix
  apply ext; intro i j
  -- Expand outer product over Fin (v + o) using FinSum.split
  simp only [mul]
  rw [FinSum.split]
  -- Simplify left half (t < v) and right half (t = v + s)
  have hL : ∀ t : Fin v,
      finSum (fun k : Fin (v + o) =>
        CommRing.mul (trans (vstack S_L (id o)) i k)
                     (block2x2 L P Q Rm k ⟨t.val, Nat.lt_of_lt_of_le t.isLt (Nat.le_add_right v o)⟩)) =
      add (mul (trans S_L) L) Q i t := by
    intro t
    rw [FinSum.split]
    simp only [add, mul, trans, vstack, block2x2, id]
    congr 1
    · apply FinSum.ext; intro u
      simp [u.isLt, t.isLt]
    · have hsingle := FinSum.single i
        (fun u : Fin o =>
          CommRing.mul
            (if h : v + u.val < v then S_L ⟨v + u.val, h⟩ i
             else if ⟨v + u.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt h) (Nat.add_lt_add_left u.isLt v)⟩ = i
                  then CommRing.one else CommRing.zero)
            (if hi : v + u.val < v then
              if hj : t.val < v then L ⟨v + u.val, hi⟩ ⟨t.val, hj⟩
              else P ⟨v + u.val, hi⟩ ⟨t.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hj) (Nat.lt_of_lt_of_le t.isLt (Nat.le_add_right v o))⟩
             else
              if hj : t.val < v then Q ⟨v + u.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hi) (Nat.add_lt_add_left u.isLt v)⟩ ⟨t.val, hj⟩
              else Rm ⟨v + u.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hi) (Nat.add_lt_add_left u.isLt v)⟩
                      ⟨t.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hj) (Nat.lt_of_lt_of_le t.isLt (Nat.le_add_right v o))⟩))
        (fun u hu => by
          have hnot : ¬ (v + u.val < v) := Nat.not_lt.mpr (Nat.le_add_right v u.val)
          simp [hnot, hu, CommRing.zero_mul])
      rw [hsingle]
      have hnot : ¬ (v + i.val < v) := Nat.not_lt.mpr (Nat.le_add_right v i.val)
      simp [hnot, t.isLt, CommRing.one_mul]
  have hR : ∀ s : Fin o,
      finSum (fun k : Fin (v + o) =>
        CommRing.mul (trans (vstack S_L (id o)) i k)
                     (block2x2 L P Q Rm k ⟨v + s.val, Nat.add_lt_add_left s.isLt v⟩)) =
      add (mul (trans S_L) P) Rm i s := by
    intro s
    rw [FinSum.split]
    simp only [add, mul, trans, vstack, block2x2, id]
    have hnot_s : ¬ (v + s.val < v) := Nat.not_lt.mpr (Nat.le_add_right v s.val)
    congr 1
    · apply FinSum.ext; intro u
      simp [u.isLt, hnot_s]
    · have hsingle := FinSum.single i
        (fun u : Fin o =>
          CommRing.mul
            (if h : v + u.val < v then S_L ⟨v + u.val, h⟩ i
             else if ⟨v + u.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt h) (Nat.add_lt_add_left u.isLt v)⟩ = i
                  then CommRing.one else CommRing.zero)
            (if hi : v + u.val < v then
              if hj : v + s.val < v then L ⟨v + u.val, hi⟩ ⟨v + s.val, hj⟩
              else P ⟨v + u.val, hi⟩ ⟨v + s.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hj) (Nat.add_lt_add_left s.isLt v)⟩
             else
              if hj : v + s.val < v then Q ⟨v + u.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hi) (Nat.add_lt_add_left u.isLt v)⟩ ⟨v + s.val, hj⟩
              else Rm ⟨v + u.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hi) (Nat.add_lt_add_left u.isLt v)⟩
                      ⟨v + s.val - v, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt hj) (Nat.add_lt_add_left s.isLt v)⟩))
        (fun u hu => by
          have hnot : ¬ (v + u.val < v) := Nat.not_lt.mpr (Nat.le_add_right v u.val)
          simp [hnot, hu, CommRing.zero_mul])
      rw [hsingle]
      have hnot : ¬ (v + i.val < v) := Nat.not_lt.mpr (Nat.le_add_right v i.val)
      simp [hnot, hnot_s, CommRing.one_mul]
  -- Now simplify both halves of the outer sum
  have h1 : finSum (fun t : Fin v =>
      CommRing.mul
        (finSum (fun k : Fin (v + o) =>
          CommRing.mul (trans (vstack S_L (id o)) i k)
                       (block2x2 L P Q Rm k ⟨t.val, Nat.lt_of_lt_of_le t.isLt (Nat.le_add_right v o)⟩)))
        (vstack S_R (id o) ⟨t.val, Nat.lt_of_lt_of_le t.isLt (Nat.le_add_right v o)⟩ j)) =
      mul (add (mul (trans S_L) L) Q) S_R i j := by
    simp only [mul]
    apply FinSum.ext; intro t
    rw [hL t]
    simp [vstack, t.isLt]
  have h2 : finSum (fun s : Fin o =>
      CommRing.mul
        (finSum (fun k : Fin (v + o) =>
          CommRing.mul (trans (vstack S_L (id o)) i k)
                       (block2x2 L P Q Rm k ⟨v + s.val, Nat.add_lt_add_left s.isLt v⟩)))
        (vstack S_R (id o) ⟨v + s.val, Nat.add_lt_add_left s.isLt v⟩ j)) =
      add (mul (trans S_L) P) Rm i j := by
    have hsingle := FinSum.single j
      (fun s : Fin o =>
        CommRing.mul
          (finSum (fun k : Fin (v + o) =>
            CommRing.mul (trans (vstack S_L (id o)) i k)
                         (block2x2 L P Q Rm k ⟨v + s.val, Nat.add_lt_add_left s.isLt v⟩)))
          (vstack S_R (id o) ⟨v + s.val, Nat.add_lt_add_left s.isLt v⟩ j))
      (fun s hs => by
        have hnot : ¬ (v + s.val < v) := Nat.not_lt.mpr (Nat.le_add_right v s.val)
        simp [vstack, id, hnot, hs, CommRing.mul_zero])
    rw [hsingle, hR j]
    have hnot : ¬ (v + j.val < v) := Nat.not_lt.mpr (Nat.le_add_right v j.val)
    simp [vstack, id, hnot, CommRing.mul_one]
  rw [h1, h2]
  simp only [add]
  exact (CommRing.add_assoc _ _ _).symm

/-- Corollary: `BiVine-KEM` KeyGen choice `Rm = -((S_L^T * L + Q) * S_R + S_L^T * P)` satisfies
    `O_L^T * M * O_R = 0`. -/
theorem bivine_keygen_orthogonality {v o : Nat}
    (S_L S_R : Mat R v o)
    (L : Mat R v v) (P : Mat R v o) (Q : Mat R o v) :
    let Rm := neg (add (mul (add (mul (trans S_L) L) Q) S_R) (mul (trans S_L) P))
    mul (mul (trans (vstack S_L (id o))) (block2x2 L P Q Rm)) (vstack S_R (id o)) = zero o o := by
  intro Rm
  rw [bivine_block_eval]
  exact add_neg _

/--
**Theorem 2 (`bivine_projection_cancels_signal`):**
For ANY `K` public matrices `M_0, ..., M_{K-1}` vanishing on `(O_L, O_R)`,
any coefficients `r : Fin K -> R`, and any noise matrix `E`,
the ciphertext `C = sum_i r_i M_i + E` satisfies:
  `O_L^T * C * O_R = O_L^T * E * O_R`.
-/
theorem bivine_projection_cancels_signal {n o K : Nat}
    (O_L O_R : Mat R n o)
    (Ms : Fin K → Mat R n n)
    (hOrtho : ∀ idx : Fin K, mul (mul (trans O_L) (Ms idx)) O_R = zero o o)
    (r : Fin K → R)
    (E : Mat R n n) :
    mul (mul (trans O_L) (add (linComb r Ms) E)) O_R =
      mul (mul (trans O_L) E) O_R := by
  rw [mul_add, add_mul]
  have hSig : mul (mul (trans O_L) (linComb r Ms)) O_R = zero o o := by
    unfold linComb
    rw [mul_sumMat, sumMat_mul]
    calc sumMat (fun idx => mul (mul (trans O_L) (smul (r idx) (Ms idx))) O_R)
        = sumMat (fun idx => smul (r idx) (mul (mul (trans O_L) (Ms idx)) O_R)) := by
          apply ext; intro i j; apply FinSum.ext; intro idx
          dsimp only; rw [mul_smul, smul_mul]
      _ = sumMat (fun _ => zero o o) := by
          apply ext; intro i j; apply FinSum.ext; intro idx
          dsimp only; rw [hOrtho idx, smul_zero]
      _ = zero o o := sumMat_zero
  rw [hSig, zero_add]

end Mat
end BiVineProof
