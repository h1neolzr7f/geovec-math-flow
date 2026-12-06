import Std

/-!
# Family 4: Branchless Exact-Unimodular `[2/2]` Padé Rotator & Optimal-Step Noisy Morozov-IBP Contraction

Composes:
1. Diagonal `[2/2]` Padé unitary approximation (`PaperLib` / `PadeUnitary.lean`),
2. Landweber / Iterative Back-Projection (IBP) spectral regularization under Morozov discrepancy
   (`SpectralFilterRegularization.lean` / `geovec-math-flow` v11).

Discovers and proves the smooth, parameter-free, noise-adaptive Morozov-IBP step size:
  `ω*(‖r‖, δ) = max(0, 1 - δ / ‖r‖)`
achieving unique global maximum guaranteed ground-truth error contraction `(‖r‖ - δ)² > 0`
all the way down to the Morozov noise floor `‖r‖ = δ`, strictly dominating fixed `ω = 1`
by exact `δ²` and doubling the guaranteed contraction basin from `‖r‖ > 2δ` to `‖r‖ > δ`.
-/

namespace PadeMorozovGeoVec

open Lean.Grind

section OrderedFieldHelpers

variable {α : Type u} [Field α] [LE α] [LT α] [Std.IsLinearOrder α]
  [Std.LawfulOrderLT α] [OrderedRing α]

theorem sq_nonneg (a : α) : (0 : α) ≤ a * a := by
  by_cases ha : a = 0
  · subst ha; grind
  · rcases Std.IsLinearOrder.le_total (0 : α) a with h | h
    · have hpos : (0 : α) < a := by grind
      have hmul := OrderedRing.mul_lt_mul_of_pos_left hpos hpos
      grind
    · have hna : (0 : α) < -a := by grind
      have hmul := OrderedRing.mul_lt_mul_of_pos_left hna hna
      have heq : (-a) * (-a) = a * a := by grind
      grind

theorem sq_pos_of_ne_zero {a : α} (ha : a ≠ 0) : (0 : α) < a * a := by
  rcases Std.IsLinearOrder.le_total (0 : α) a with h | h
  · have hpos : (0 : α) < a := by grind
    have := OrderedRing.mul_lt_mul_of_pos_left hpos hpos
    grind
  · have hnpos : (0 : α) < -a := by grind
    have hmul := OrderedRing.mul_lt_mul_of_pos_left hnpos hnpos
    have heq : (-a) * (-a) = a * a := by grind
    grind

omit [Std.LawfulOrderLT α] in
theorem mul_pos_of_pos {a b : α} (ha : (0 : α) < a) (hb : (0 : α) < b) : (0 : α) < a * b := by
  have := OrderedRing.mul_lt_mul_of_pos_left hb ha
  grind

theorem mul_nonneg_of_nonneg {a b : α} (ha : (0 : α) ≤ a) (hb : (0 : α) ≤ b) : (0 : α) ≤ a * b := by
  by_cases ha0 : a = 0
  · subst ha0; grind
  · by_cases hb0 : b = 0
    · subst hb0; grind
    · have hpos := mul_pos_of_pos (a := a) (b := b) (by grind) (by grind)
      grind

theorem inv_pos_of_pos {a : α} (ha : (0 : α) < a) : (0 : α) < a⁻¹ := by
  have hne : a ≠ 0 := by grind
  have h1 : a * a⁻¹ = 1 := Field.mul_inv_cancel hne
  have h01 : (0 : α) < 1 := OrderedRing.zero_lt_one
  by_cases hinv0 : a⁻¹ = 0
  · grind
  · rcases Std.IsLinearOrder.le_total a⁻¹ (0 : α) with h | h
    · have hlt : a⁻¹ < (0 : α) := by grind
      have := OrderedRing.mul_lt_mul_of_pos_left hlt ha
      grind
    · grind

theorem div_pos_of_pos {a b : α} (ha : (0 : α) < a) (hb : (0 : α) < b) : (0 : α) < a / b := by
  rw [Field.div_eq_mul_inv]
  exact mul_pos_of_pos ha (inv_pos_of_pos hb)

theorem div_nonneg_of_nonneg_of_pos {a b : α} (ha : (0 : α) ≤ a) (hb : (0 : α) < b) :
    (0 : α) ≤ a / b := by
  rw [Field.div_eq_mul_inv]
  exact mul_nonneg_of_nonneg ha (by have := inv_pos_of_pos hb; grind)

end OrderedFieldHelpers

/-! ## Part 1: Branchless Exact-Unimodular `[2/2]` Padé Rotator -/

section Pade22Rotator

variable {α : Type u} [Field α] [LE α] [LT α] [Std.IsLinearOrder α]
  [Std.LawfulOrderLT α] [OrderedRing α]

/-- Denominator polynomial `D(φ) = φ⁴ + 12 φ² + 144`. -/
def padeD (φ : α) : α :=
  let φ2 := φ * φ
  φ2 * φ2 + 12 * φ2 + 144

/-- Cosine numerator polynomial `N_c(φ) = φ⁴ - 60 φ² + 144`. -/
def padeNc (φ : α) : α :=
  let φ2 := φ * φ
  φ2 * φ2 - 60 * φ2 + 144

/-- Sine numerator polynomial `N_s(φ) = 12 φ (12 - φ²)`. -/
def padeNs (φ : α) : α :=
  12 * φ * (12 - φ * φ)

/-- Branchless `[2/2]` Padé cosine approximant `N_c(φ) / D(φ)`. -/
def padeCos (φ : α) : α := padeNc φ / padeD φ

/-- Branchless `[2/2]` Padé sine approximant `N_s(φ) / D(φ)`. -/
def padeSin (φ : α) : α := padeNs φ / padeD φ

/-- 2D `[2/2]` Padé plane rotation `(x, y) ↦ (c x - s y, s x + c y)`. -/
def padeRotate (φ x y : α) : α × α :=
  (padeCos φ * x - padeSin φ * y, padeSin φ * x + padeCos φ * y)

/-- **Theorem 4A (Zero-Pole Guarantee)**:
`D(φ) ≥ 144 > 0` for EVERY `φ` in any ordered field `α`. -/
theorem pade22_zero_pole (φ : α) :
    (144 : α) ≤ padeD φ ∧ (0 : α) < padeD φ ∧ padeD φ ≠ 0 := by
  have h01 : (0 : α) < 1 := OrderedRing.zero_lt_one
  have hφ2 : (0 : α) ≤ φ * φ := sq_nonneg φ
  have hφ4 : (0 : α) ≤ (φ * φ) * (φ * φ) := sq_nonneg (φ * φ)
  have h12 : (0 : α) ≤ 12 * (φ * φ) := mul_nonneg_of_nonneg (by grind) hφ2
  have hge : (144 : α) ≤ padeD φ := by
    unfold padeD; grind
  exact ⟨hge, by grind, by grind⟩

omit [LE α] [LT α] [Std.IsLinearOrder α] [Std.LawfulOrderLT α] [OrderedRing α] in
/-- Exact Gaussian complex factorization explaining unimodularity via `z / z̄` with
`z = (12 - φ²) + 6 i φ`: `|z|² = D(φ)`, `Re(z²) = N_c(φ)`, `Im(z²) = N_s(φ)`. -/
theorem pade22_gaussian_factorization (φ : α) :
    (12 - φ * φ) * (12 - φ * φ) + (6 * φ) * (6 * φ) = padeD φ ∧
    (12 - φ * φ) * (12 - φ * φ) - (6 * φ) * (6 * φ) = padeNc φ ∧
    2 * (12 - φ * φ) * (6 * φ) = padeNs φ := by
  unfold padeD padeNc padeNs
  refine ⟨by grind, by grind, by grind⟩

omit [LE α] [LT α] [Std.IsLinearOrder α] [Std.LawfulOrderLT α] [OrderedRing α] in
/-- Polynomial unit-circle identity `N_c(φ)² + N_s(φ)² = D(φ)²`. -/
theorem pade22_unit_circle_poly (φ : α) :
    padeNc φ * padeNc φ + padeNs φ * padeNs φ = padeD φ * padeD φ := by
  unfold padeNc padeNs padeD
  grind

/-- **Theorem 4B (Exact Unimodular Unit-Circle & Norm-Preserving Rotation Theorem)**:
For EVERY `φ`, `padeCos(φ)² + padeSin(φ)² = 1` identically, and `padeRotate φ`
is an exact orthogonal isometry preserving `x² + y²`. -/
theorem pade22_unit_circle_and_isometry (φ x y : α) :
    padeCos φ * padeCos φ + padeSin φ * padeSin φ = 1 ∧
    (padeRotate φ x y).1 * (padeRotate φ x y).1 + (padeRotate φ x y).2 * (padeRotate φ x y).2 =
      x * x + y * y := by
  have hDne : padeD φ ≠ 0 := (pade22_zero_pole φ).2.2
  have hDinv : padeD φ * (padeD φ)⁻¹ = 1 := Field.mul_inv_cancel hDne
  have hpoly := pade22_unit_circle_poly φ
  have hunit : padeCos φ * padeCos φ + padeSin φ * padeSin φ = 1 := by
    unfold padeCos padeSin
    rw [Field.div_eq_mul_inv, Field.div_eq_mul_inv]
    grind
  have hiso :
      (padeRotate φ x y).1 * (padeRotate φ x y).1 + (padeRotate φ x y).2 * (padeRotate φ x y).2 =
      x * x + y * y := by
    unfold padeRotate
    dsimp only
    grind
  exact ⟨hunit, hiso⟩

/-- **Theorem 4C (Exact Even/Odd Symmetry and Origin Identity)**:
`padeCos(-φ) = padeCos(φ)`, `padeSin(-φ) = -padeSin(φ)`, `padeCos(0) = 1`, `padeSin(0) = 0`. -/
theorem pade22_symmetry (φ : α) :
    padeCos (-φ) = padeCos φ ∧
    padeSin (-φ) = -padeSin φ ∧
    padeCos (0 : α) = 1 ∧
    padeSin (0 : α) = 0 := by
  have h01 : (0 : α) < 1 := OrderedRing.zero_lt_one
  have h144_ne : (144 : α) ≠ 0 := by grind
  have h144_inv : (144 : α) * (144 : α)⁻¹ = 1 := Field.mul_inv_cancel h144_ne
  unfold padeCos padeSin padeNc padeNs padeD
  repeat rw [Field.div_eq_mul_inv]
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- **Theorem 4D (Exact 5th/6th/8th-Order Rational Taylor Remainder Identities)**:
1. `padeSin φ - (φ - φ³/6 + φ⁵/120) = -(φ⁵ (24 - 8 φ² + φ⁴)) / (120 D(φ))` (exact `O(φ⁵)`, leading error `-φ⁵/720`);
2. `padeCos φ - (1 - φ²/2 + φ⁴/24) = -φ⁸ / (24 D(φ))` (matches 4th-order cosine Taylor up to `O(φ⁸)`!);
3. `padeCos φ - (1 - φ²/2 + φ⁴/24 - φ⁶/720) = (φ⁶ (φ⁴ - 18 φ² + 144)) / (720 D(φ))` (exact `O(φ⁶)`, leading error `+φ⁶/720`). -/
theorem pade22_fifth_order_residual (φ : α) :
    let φ2 := φ * φ
    let φ3 := φ2 * φ
    let φ4 := φ2 * φ2
    let φ5 := φ4 * φ
    let φ6 := φ4 * φ2
    let φ8 := φ4 * φ4
    padeSin φ - (φ - φ3 / 6 + φ5 / 120) =
      -(φ5 * (24 - 8 * φ2 + φ4)) / (120 * padeD φ) ∧
    padeCos φ - (1 - φ2 / 2 + φ4 / 24) =
      -φ8 / (24 * padeD φ) ∧
    padeCos φ - (1 - φ2 / 2 + φ4 / 24 - φ6 / 720) =
      (φ6 * (φ4 - 18 * φ2 + 144)) / (720 * padeD φ) := by
  have h01 : (0 : α) < 1 := OrderedRing.zero_lt_one
  have hDne : padeD φ ≠ 0 := (pade22_zero_pole φ).2.2
  have hDinv : padeD φ * (padeD φ)⁻¹ = 1 := Field.mul_inv_cancel hDne
  have h2inv : (2 : α) * (2 : α)⁻¹ = 1 := Field.mul_inv_cancel (by grind)
  have h6inv : (6 : α) * (6 : α)⁻¹ = 1 := Field.mul_inv_cancel (by grind)
  have h24inv : (24 : α) * (24 : α)⁻¹ = 1 := Field.mul_inv_cancel (by grind)
  have h120inv : (120 : α) * (120 : α)⁻¹ = 1 := Field.mul_inv_cancel (by grind)
  have h720inv : (720 : α) * (720 : α)⁻¹ = 1 := Field.mul_inv_cancel (by grind)
  have h24D_inv : (24 * padeD φ) * (24 * padeD φ)⁻¹ = 1 := by
    apply Field.mul_inv_cancel
    intro h; have := congrArg (fun t => (24 : α)⁻¹ * t) h; grind
  have h120D_inv : (120 * padeD φ) * (120 * padeD φ)⁻¹ = 1 := by
    apply Field.mul_inv_cancel
    intro h; have := congrArg (fun t => (120 : α)⁻¹ * t) h; grind
  have h720D_inv : (720 * padeD φ) * (720 * padeD φ)⁻¹ = 1 := by
    apply Field.mul_inv_cancel
    intro h; have := congrArg (fun t => (720 : α)⁻¹ * t) h; grind
  dsimp only
  unfold padeSin padeCos padeNs padeNc padeD at *
  repeat rw [Field.div_eq_mul_inv]
  refine ⟨by grind, by grind, by grind⟩

end Pade22Rotator

/-! ## Part 2: Finite-Dimensional Adjoint Geometry & Noisy Morozov-IBP Contraction -/

section LinearAdjoint

variable {α : Type u} [Field α]

def finSum : {n : Nat} → (Fin n → α) → α
  | 0, _ => 0
  | _ + 1, f => finSum (fun i => f i.castSucc) + f (Fin.last _)

theorem finSum_zero : ∀ {n : Nat}, finSum (fun _ : Fin n => (0 : α)) = 0
  | 0 => rfl
  | n + 1 => by simp only [finSum]; rw [finSum_zero (n := n)]; grind

theorem finSum_congr :
    ∀ {n : Nat} {f g : Fin n → α}, (∀ i, f i = g i) → finSum f = finSum g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
      simp only [finSum]
      rw [finSum_congr (n := n) (fun i => h i.castSucc), h (Fin.last n)]

theorem finSum_add :
    ∀ {n : Nat} (f g : Fin n → α),
      finSum (fun i => f i + g i) = finSum f + finSum g
  | 0, _, _ => by simp only [finSum]; grind
  | n + 1, f, g => by
      simp only [finSum]; rw [finSum_add (n := n)]; grind

theorem finSum_sub :
    ∀ {n : Nat} (f g : Fin n → α),
      finSum (fun i => f i - g i) = finSum f - finSum g
  | 0, _, _ => by simp only [finSum]; grind
  | n + 1, f, g => by
      simp only [finSum]; rw [finSum_sub (n := n)]; grind

theorem finSum_mul_left :
    ∀ {n : Nat} (c : α) (f : Fin n → α),
      finSum (fun i => c * f i) = c * finSum f
  | 0, _, _ => by simp only [finSum]; grind
  | n + 1, c, f => by
      simp only [finSum]; rw [finSum_mul_left (n := n)]; grind

theorem finSum_mul_right :
    ∀ {n : Nat} (f : Fin n → α) (c : α),
      finSum (fun i => f i * c) = finSum f * c
  | 0, _, _ => by simp only [finSum]; grind
  | n + 1, f, c => by
      simp only [finSum]; rw [finSum_mul_right (n := n)]; grind

theorem finSum_swap :
    ∀ {m n : Nat} (f : Fin m → Fin n → α),
      finSum (fun i => finSum (fun j => f i j)) =
      finSum (fun j => finSum (fun i => f i j))
  | 0, n, _ => by simp only [finSum]; exact (finSum_zero (n := n)).symm
  | m + 1, n, f => by
      simp only [finSum]
      rw [finSum_swap (m := m) (n := n) (fun i j => f i.castSucc j)]
      rw [← finSum_add]

abbrev Vec (n : Nat) (α : Type u) := Fin n → α
abbrev Mat (m n : Nat) (α : Type u) := Fin m → Fin n → α

def vecAdd {n : Nat} (u v : Vec n α) : Vec n α := fun i => u i + v i
def vecSub {n : Nat} (u v : Vec n α) : Vec n α := fun i => u i - v i
def vecScale {n : Nat} (c : α) (u : Vec n α) : Vec n α := fun i => c * u i
def dot {n : Nat} (u v : Vec n α) : α := finSum (fun i => u i * v i)
def normSq {n : Nat} (u : Vec n α) : α := dot u u
def transpose {m n : Nat} (A : Mat m n α) : Mat n m α := fun i j => A j i
def matVecMul {m n : Nat} (A : Mat m n α) (v : Vec n α) : Vec m α :=
  fun i => finSum (fun j => A i j * v j)

theorem dot_comm {n : Nat} (u v : Vec n α) : dot u v = dot v u :=
  finSum_congr (fun i => by grind)

theorem dot_add_left {n : Nat} (u v w : Vec n α) :
    dot (vecAdd u v) w = dot u w + dot v w := by
  unfold dot vecAdd
  rw [← finSum_add]
  exact finSum_congr (fun i => by grind)

theorem matVecMul_sub {m n : Nat} (A : Mat m n α) (u v : Vec n α) :
    matVecMul A (vecSub u v) = vecSub (matVecMul A u) (matVecMul A v) := by
  funext i
  unfold matVecMul vecSub
  rw [← finSum_sub]
  exact finSum_congr (fun j => by grind)

/-- Exact finite-dimensional adjoint identity `⟨A x, y⟩ = ⟨x, Aᵀ y⟩`. -/
theorem dot_matVecMul_adjoint {m n : Nat} (A : Mat m n α) (x : Vec n α) (y : Vec m α) :
    dot (matVecMul A x) y = dot x (matVecMul (transpose A) y) := by
  unfold dot matVecMul transpose
  have h1 :
      finSum (fun i => finSum (fun j => A i j * x j) * y i) =
      finSum (fun i => finSum (fun j => x j * (A i j * y i))) := by
    refine finSum_congr (fun i => ?_)
    rw [← finSum_mul_right]
    exact finSum_congr (fun j => by grind)
  rw [h1, finSum_swap]
  refine finSum_congr (fun j => ?_)
  rw [finSum_mul_left]

/-- Exact norm-squared expansion `‖e - ω g‖² = ‖e‖² - 2 ω ⟨e, g⟩ + ω² ‖g‖²`. -/
theorem normSq_sub_scale {n : Nat} (e g : Vec n α) (ω : α) :
    normSq (vecSub e (vecScale ω g)) =
      normSq e - 2 * ω * dot e g + (ω * ω) * normSq g := by
  unfold normSq dot vecSub vecScale
  rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_sub, ← finSum_add]
  exact finSum_congr (fun i => by grind)

end LinearAdjoint

/-! ## Part 3: Optimal-Step Noisy Morozov-IBP Contraction Theorem -/

section MorozovIbp

variable {α : Type u} [Field α] [LE α] [LT α] [Std.IsLinearOrder α]
  [Std.LawfulOrderLT α] [OrderedRing α]

/-- Guaranteed 1-step IBP error-contraction gain `G(nr, δ, ω) = ω ((2 - ω) nr² - 2 nr δ)`. -/
def ibpGain (nr δ ω : α) : α :=
  ω * ((2 - ω) * (nr * nr) - 2 * nr * δ)

/-- **NEW DISCOVERY — Smooth, Parameter-Free, Noise-Adaptive Morozov-IBP Step Size**:
`ω*(nr, δ) = max(0, 1 - δ / nr)`. -/
noncomputable def omegaStar (nr δ : α) : α :=
  letI := Classical.propDecidable (δ < nr)
  if δ < nr then 1 - δ / nr else 0

omit [LE α] [LT α] [Std.IsLinearOrder α] [Std.LawfulOrderLT α] [OrderedRing α] in
/-- **Theorem 4E (Exact 1-Step Noisy IBP Ground-Truth Error Identity)**:
For linear forward operator `A`, clean truth `x*`, noisy observation `y^δ = A x* + η`,
residual `r = A x - y^δ`, error `e = x - x*`, and 1-step IBP update `x' = x - ω Aᵀ r`:
`‖x' - x*‖² = ‖e‖² - 2 ω ‖r‖² - 2 ω ⟨r, η⟩ + ω² ‖Aᵀ r‖²`. -/
theorem noisy_ibp_one_step_identity {m n : Nat}
    (A : Mat m n α) (x xStar : Vec n α) (η : Vec m α) (ω : α) :
    let yDelta := vecAdd (matVecMul A xStar) η
    let r := vecSub (matVecMul A x) yDelta
    let e := vecSub x xStar
    let xNext := vecSub x (vecScale ω (matVecMul (transpose A) r))
    let eNext := vecSub xNext xStar
    normSq eNext =
      normSq e - 2 * ω * normSq r - 2 * ω * dot r η +
        (ω * ω) * normSq (matVecMul (transpose A) r) := by
  dsimp only
  let yDelta := vecAdd (matVecMul A xStar) η
  let r := vecSub (matVecMul A x) yDelta
  let e := vecSub x xStar
  have heNext : vecSub (vecSub x (vecScale ω (matVecMul (transpose A) r))) xStar =
      vecSub e (vecScale ω (matVecMul (transpose A) r)) := by
    funext i; simp only [e, vecSub, vecScale]; grind
  change normSq (vecSub (vecSub x (vecScale ω (matVecMul (transpose A) r))) xStar) =
    normSq e - 2 * ω * normSq r - 2 * ω * dot r η +
      (ω * ω) * normSq (matVecMul (transpose A) r)
  rw [heNext, normSq_sub_scale]
  have hAe : matVecMul A e = vecAdd r η := by
    have h1 : matVecMul A e = vecSub (matVecMul A x) (matVecMul A xStar) :=
      matVecMul_sub A x xStar
    rw [h1]
    funext i
    simp only [r, yDelta, vecSub, vecAdd]
    grind
  have hdot : dot e (matVecMul (transpose A) r) = normSq r + dot r η := by
    rw [← dot_matVecMul_adjoint, hAe, dot_add_left]
    unfold normSq
    rw [dot_comm η r]
  rw [hdot]
  grind

/-- **Theorem 4F (Noisy IBP Contraction Bound & Exact Morozov Discrepancy Threshold)**:
Under non-expansive adjoint `‖Aᵀ r‖² ≤ ‖r‖²` and Cauchy-Schwarz noise bound `-⟨r, η⟩ ≤ nr · δ`
(where `nr² = ‖r‖²`, `nr ≥ 0`, `δ ≥ 0`):
1. For ALL `ω ≥ 0`: `‖e'‖² ≤ ‖e‖² - ibpGain nr δ ω`;
2. Whenever `0 < ω < 2`, `0 < nr`, and `2 δ < (2 - ω) nr` (the exact Morozov threshold
   `nr > 2 / (2 - ω) · δ`), ground-truth squared error **strictly decreases**: `‖e'‖² < ‖e‖²`. -/
theorem noisy_ibp_contraction_and_morozov {m n : Nat}
    (A : Mat m n α) (x xStar : Vec n α) (η : Vec m α) (ω nr δ : α)
    (hω : (0 : α) ≤ ω)
    (hop :
      normSq (matVecMul (transpose A) (vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η))) ≤
      normSq (vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η)))
    (hnr_sq : nr * nr = normSq (vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η)))
    (hnoise : -(dot (vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η)) η) ≤ nr * δ) :
    let r := vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η)
    let e := vecSub x xStar
    let eNext := vecSub (vecSub x (vecScale ω (matVecMul (transpose A) r))) xStar
    normSq eNext ≤ normSq e - ibpGain nr δ ω ∧
    ((0 : α) < ω → (0 : α) < nr → 2 * δ < (2 - ω) * nr → normSq eNext < normSq e) := by
  have hid := noisy_ibp_one_step_identity A x xStar η ω
  dsimp only at hid ⊢
  let r := vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η)
  have hω2 : (0 : α) ≤ ω * ω := sq_nonneg ω
  have hterm1 : (ω * ω) * normSq (matVecMul (transpose A) r) ≤ (ω * ω) * normSq r := by
    have hdiff : (0 : α) ≤ normSq r - normSq (matVecMul (transpose A) r) := by
      dsimp only [r]; grind
    have hmul := mul_nonneg_of_nonneg hω2 hdiff
    grind
  have hterm2 : -(2 * ω * dot r η) ≤ 2 * ω * (nr * δ) := by
    have h01 : (0 : α) < 1 := OrderedRing.zero_lt_one
    have h2ω : (0 : α) ≤ 2 * ω := mul_nonneg_of_nonneg (by grind) hω
    have hdiff : (0 : α) ≤ nr * δ + dot r η := by
      dsimp only [r]; grind
    have hmul := mul_nonneg_of_nonneg h2ω hdiff
    grind
  have hbound : normSq (vecSub (vecSub x (vecScale ω (matVecMul (transpose A) r))) xStar) ≤
      normSq (vecSub x xStar) - ibpGain nr δ ω := by
    unfold ibpGain
    have hnr_r : nr * nr = normSq r := hnr_sq
    rw [hnr_r]
    change normSq (vecSub (vecSub x (vecScale ω (matVecMul (transpose A) r))) xStar) ≤
      normSq (vecSub x xStar) - ω * ((2 - ω) * normSq r - 2 * nr * δ)
    grind
  refine ⟨hbound, ?_⟩
  intro hω_pos hnr_pos hmor
  have hgain_pos : (0 : α) < ibpGain nr δ ω := by
    unfold ibpGain
    have hfac : (2 - ω) * (nr * nr) - 2 * nr * δ = nr * ((2 - ω) * nr - 2 * δ) := by grind
    rw [hfac]
    exact mul_pos_of_pos hω_pos (mul_pos_of_pos hnr_pos (by grind))
  grind

omit [LE α] [LT α] [Std.IsLinearOrder α] [Std.LawfulOrderLT α] [OrderedRing α] in
/-- Exact completing-the-square identity for the IBP guaranteed contraction gain:
`G(nr, δ, ω) = (nr - δ)² - (nr · ω - (nr - δ))²`. -/
theorem ibpGain_completing_square (nr δ ω : α) :
    ibpGain nr δ ω =
      (nr - δ) * (nr - δ) - (nr * ω - (nr - δ)) * (nr * ω - (nr - δ)) := by
  unfold ibpGain
  grind

/-- **Theorem 4G (Unique Optimality of Smooth Noise-Adaptive Step `ω* = max(0, 1 - δ / nr)`)**:
1. Above the Morozov noise floor (`0 ≤ δ < nr`):
   - `ω* = 1 - δ / nr ∈ (0, 1]`;
   - `G(nr, δ, ω*) = (nr - δ)² > 0` (exact quadratic contraction all the way down to `nr = δ`!);
   - `ω*` is the **unique global maximizer** of `G(nr, δ, ω)` over ALL `ω ∈ α`;
   - Strictly dominates fixed `ω = 1` by exact `G(nr, δ, ω*) - G(nr, δ, 1) = δ²`!
2. At or below the Morozov noise floor (`0 ≤ nr ≤ δ`):
   - `ω* = 0`, and for all `ω ≥ 0`, `G(nr, δ, ω) ≤ 0 = G(nr, δ, 0)` (safe smooth zeroing!). -/
theorem optimal_adaptive_morozov_step (nr δ : α) (hnr : (0 : α) ≤ nr) (hδ : (0 : α) ≤ δ) :
    (δ < nr →
      (0 : α) < omegaStar nr δ ∧
      omegaStar nr δ ≤ 1 ∧
      ibpGain nr δ (omegaStar nr δ) = (nr - δ) * (nr - δ) ∧
      (0 : α) < ibpGain nr δ (omegaStar nr δ) ∧
      (∀ ω : α, ibpGain nr δ ω ≤ ibpGain nr δ (omegaStar nr δ) ∧
        (ibpGain nr δ ω = ibpGain nr δ (omegaStar nr δ) ↔ ω = omegaStar nr δ)) ∧
      ibpGain nr δ (omegaStar nr δ) - ibpGain nr δ 1 = δ * δ) ∧
    (nr ≤ δ →
      omegaStar nr δ = 0 ∧
      ibpGain nr δ (omegaStar nr δ) = 0 ∧
      ∀ ω : α, (0 : α) ≤ ω → ibpGain nr δ ω ≤ 0) := by
  constructor
  · intro hlt
    have hnr_pos : (0 : α) < nr := by grind
    have hnr_ne : nr ≠ 0 := by grind
    have hnr_inv : nr * nr⁻¹ = 1 := Field.mul_inv_cancel hnr_ne
    have hωstar_eq : omegaStar nr δ = 1 - δ / nr := by
      unfold omegaStar; simp [hlt]
    have hωstar_pos : (0 : α) < omegaStar nr δ := by
      rw [hωstar_eq]
      have hdiv_lt : (0 : α) < (nr - δ) / nr := div_pos_of_pos (by grind) hnr_pos
      have hrew : 1 - δ / nr = (nr - δ) / nr := by
        rw [Field.div_eq_mul_inv, Field.div_eq_mul_inv]; grind
      rw [hrew]; exact hdiv_lt
    have hωstar_le1 : omegaStar nr δ ≤ 1 := by
      rw [hωstar_eq]
      have hdiv_nn : (0 : α) ≤ δ / nr := div_nonneg_of_nonneg_of_pos hδ hnr_pos
      grind
    have hprod : nr * omegaStar nr δ = nr - δ := by
      rw [hωstar_eq, Field.div_eq_mul_inv]; grind
    have hgain_val : ibpGain nr δ (omegaStar nr δ) = (nr - δ) * (nr - δ) := by
      rw [ibpGain_completing_square, hprod]; grind
    have hgain_pos : (0 : α) < ibpGain nr δ (omegaStar nr δ) := by
      rw [hgain_val]; exact sq_pos_of_ne_zero (by grind)
    have hmax : ∀ ω : α, ibpGain nr δ ω ≤ ibpGain nr δ (omegaStar nr δ) ∧
        (ibpGain nr δ ω = ibpGain nr δ (omegaStar nr δ) ↔ ω = omegaStar nr δ) := by
      intro ω
      have hsq := sq_nonneg (nr * ω - (nr - δ))
      have hg := ibpGain_completing_square nr δ ω
      refine ⟨by grind, ?_⟩
      constructor
      · intro heq
        have hzero : (nr * ω - (nr - δ)) * (nr * ω - (nr - δ)) = 0 := by grind
        have hlin : nr * ω = nr - δ := by
          by_cases hd : nr * ω - (nr - δ) = 0
          · grind
          · have hpos := sq_pos_of_ne_zero hd; grind
        have hmul := congrArg (fun t => nr⁻¹ * t) (hlin.trans hprod.symm)
        grind
      · intro hωeq; rw [hωeq]
    have hdom : ibpGain nr δ (omegaStar nr δ) - ibpGain nr δ 1 = δ * δ := by
      rw [hgain_val]
      unfold ibpGain
      grind
    exact ⟨hωstar_pos, hωstar_le1, hgain_val, hgain_pos, hmax, hdom⟩
  · intro hle
    have hnot : ¬ (δ < nr) := by grind
    have hω0 : omegaStar nr δ = 0 := by
      unfold omegaStar; simp [hnot]
    have hg0 : ibpGain nr δ (omegaStar nr δ) = 0 := by
      rw [hω0]; unfold ibpGain; grind
    refine ⟨hω0, hg0, ?_⟩
    intro ω hω
    unfold ibpGain
    have hterm1 : (0 : α) ≤ ω * ω * (nr * nr) :=
      mul_nonneg_of_nonneg (sq_nonneg ω) (sq_nonneg nr)
    have hterm2 : (0 : α) ≤ 2 * ω * nr * (δ - nr) := by
      have h01 : (0 : α) < 1 := OrderedRing.zero_lt_one
      exact mul_nonneg_of_nonneg
        (mul_nonneg_of_nonneg (mul_nonneg_of_nonneg (by grind) hω) hnr) (by grind)
    grind

/-- **Theorem 4H (End-to-End Adaptive Morozov-IBP Guaranteed Contraction)**:
Whenever `0 ≤ δ < nr` (strictly above the Morozov noise floor, including the entire
danger zone `δ < nr ≤ 2δ` where fixed `ω = 1` can diverge!), the smooth adaptive step
`ω* = 1 - δ / nr` guarantees strict ground-truth error reduction by at least `(nr - δ)² > 0`. -/
theorem adaptive_morozov_ibp_strict_contraction {m n : Nat}
    (A : Mat m n α) (x xStar : Vec n α) (η : Vec m α) (nr δ : α)
    (hδ : (0 : α) ≤ δ) (habove : δ < nr)
    (hop :
      normSq (matVecMul (transpose A) (vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η))) ≤
      normSq (vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η)))
    (hnr_sq : nr * nr = normSq (vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η)))
    (hnoise : -(dot (vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η)) η) ≤ nr * δ) :
    let r := vecSub (matVecMul A x) (vecAdd (matVecMul A xStar) η)
    let e := vecSub x xStar
    let eNext := vecSub (vecSub x (vecScale (omegaStar nr δ) (matVecMul (transpose A) r))) xStar
    normSq eNext ≤ normSq e - (nr - δ) * (nr - δ) ∧ normSq eNext < normSq e := by
  have hopt := (optimal_adaptive_morozov_step nr δ (by grind) hδ).1 habove
  have hbound :=
    (noisy_ibp_contraction_and_morozov A x xStar η (omegaStar nr δ) nr δ
      (by have := hopt.1; grind) hop hnr_sq hnoise).1
  have hgain_eq := hopt.2.2.1
  have hgain_pos := hopt.2.2.2.1
  dsimp only at hbound ⊢
  rw [hgain_eq] at hbound hgain_pos
  exact ⟨hbound, by grind⟩

end MorozovIbp

/-! ## Part 4: Non-Vacuity Concrete Witnesses over `Rat` -/

section NonVacuityWitnesses

/-- Concrete witness for `[2/2]` Padé unimodularity and norm-preserving rotation at `φ = 1/2`:
`D(1/2) = 2353/16 ≥ 144`, `padeCos(1/2)² + padeSin(1/2)² = 1`,
and rotating `(3, 4)` preserves exact squared norm `25`. -/
theorem witness_pade22_nonvacuous :
    (144 : Rat) ≤ padeD (1 / 2 : Rat) ∧
    padeCos (1 / 2 : Rat) * padeCos (1 / 2 : Rat) +
      padeSin (1 / 2 : Rat) * padeSin (1 / 2 : Rat) = 1 ∧
    (padeRotate (1 / 2 : Rat) (3 : Rat) 4).1 * (padeRotate (1 / 2 : Rat) (3 : Rat) 4).1 +
      (padeRotate (1 / 2 : Rat) (3 : Rat) 4).2 * (padeRotate (1 / 2 : Rat) (3 : Rat) 4).2 = 25 := by
  have hzp := pade22_zero_pole (1 / 2 : Rat)
  have hiso := pade22_unit_circle_and_isometry (1 / 2 : Rat) 3 4
  refine ⟨hzp.1, hiso.1, ?_⟩
  rw [hiso.2]
  grind

private def eye2 : Mat 2 2 Rat := fun i j => if i = j then 1 else 0
private def wX : Vec 2 Rat := fun i => if i.1 = 0 then 1 else 0
private def wXStar : Vec 2 Rat := fun _ => 0
private def wEta : Vec 2 Rat := fun i => if i.1 = 0 then -3 else 0

/-- Killer concrete witness for `adaptive_morozov_ibp_strict_contraction` in the `δ < nr < 2δ`
danger zone (`A = I₂, e = (1, 0), η = (-3, 0), r = (4, 0), nr = 4, δ = 3`):
- Initial squared error `‖e‖² = 1`;
- Fixed `ω = 1` IBP **explodes** squared error 9× to `‖e'_fixed‖² = 9`;
- Our smooth adaptive `ω* = 1 - 3/4 = 1/4` drops squared error from `1` to **exact `0`** in 1 step! -/
theorem witness_adaptive_morozov_beats_fixed_nonvacuous :
    let r := vecSub (matVecMul eye2 wX) (vecAdd (matVecMul eye2 wXStar) wEta)
    let eNextFixed := vecSub (vecSub wX (vecScale (1 : Rat) (matVecMul (transpose eye2) r))) wXStar
    let eNextAdapt :=
      vecSub (vecSub wX (vecScale (omegaStar (4 : Rat) 3) (matVecMul (transpose eye2) r))) wXStar
    omegaStar (4 : Rat) 3 = 1 / 4 ∧
    normSq (vecSub wX wXStar) = 1 ∧
    normSq eNextFixed = 9 ∧
    normSq eNextAdapt = 0 := by
  have hω : omegaStar (4 : Rat) 3 = 1 / 4 := by
    unfold omegaStar
    have hlt : (3 : Rat) < 4 := by grind
    simp [hlt]; grind
  have he0 : normSq (vecSub wX wXStar) = 1 := by
    simp [normSq, dot, vecSub, wX, wXStar, finSum, Fin.castSucc, Fin.last]; grind
  have heFixed :
      normSq (vecSub (vecSub wX (vecScale (1 : Rat)
        (matVecMul (transpose eye2)
          (vecSub (matVecMul eye2 wX) (vecAdd (matVecMul eye2 wXStar) wEta))))) wXStar) = 9 := by
    simp [normSq, dot, vecSub, vecAdd, vecScale, matVecMul, transpose, eye2, wX, wXStar, wEta,
          finSum, Fin.castSucc, Fin.last]
    grind
  have heAdapt :
      normSq (vecSub (vecSub wX (vecScale (omegaStar (4 : Rat) 3)
        (matVecMul (transpose eye2)
          (vecSub (matVecMul eye2 wX) (vecAdd (matVecMul eye2 wXStar) wEta))))) wXStar) = 0 := by
    rw [hω]
    simp [normSq, dot, vecSub, vecAdd, vecScale, matVecMul, transpose, eye2, wX, wXStar, wEta,
          finSum, Fin.castSucc, Fin.last]
    grind
  exact ⟨hω, he0, heFixed, heAdapt⟩

end NonVacuityWitnesses

end PadeMorozovGeoVec
