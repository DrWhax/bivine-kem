import BipOVProof.MatrixAlg
import BipOVProof.DualKernelRecovery
import BipOVProof.SecurityComposition
import BipOVProof.Attacks
import BipOVProof.EndToEndComposition
import BipOVProof.Field251Barrett
import BipOVProof.ProbDFR
import BipOVProof.CTGJCorrectness
import BipOVProof.QROMFO
import BipOVProof.Rank1S2D
import BipOVProof.MaskedDecaps
import BipOVProof.S2DAndCompression

/-!
# BipOVProof — Root Module

Exports all 48 machine-checked theorems for standalone `BipOV-KEM` / `BipOV-PKE`
and post-quantum Note 000067 (zero `sorry`, zero custom axioms):
  1. `MatrixAlg`: Bipartite KeyGen orthogonality & signal cancellation.
  2. `DualKernelRecovery`: Right/left-kernel exact recovery, uniqueness, FO equivalence.
  3. `SecurityComposition`: PQ game-hopping bounds for BipOV-KEM, BipOV-PKE, Note 000067, QPT/qpoly.
  4. `Attacks`: Bilinear Dual Attack, Sylvester/Schur kernel identity, & Multi-CT Compound-Matrix annihilation.
  5. `EndToEndComposition`: Verified `CommRing F251`, end-to-end correctness & security, tensor commutativity.
  6. `Field251Barrett`: Verified `Field F251` (`a^249`), exact Rust `u32`/`u64` & ARM NEON `u16` Barrett refinement, branchless FO soundness.
  7. `ProbDFR`: Product-space independence, exact finite-field full-rank matrix counting, and squared dual-branch DFR bound.
  8. `CTGJCorrectness`: Row-operation invariance, one-hot RREF nullspace soundness, and unique linear solve correctness.
  9. `QROMFO`: 4-hop QROM `FO^{⊥/}` IND-CCA2 composition and O2H-to-base-assumption bound.
 10. `Rank1S2D`: Exact `v = 0` Rank-1 Hybrid Transition Theorem (`H_d -> H_d` vs `H_d -> H_{d-1}`) and adjacent-hybrid gap.
 11. `MaskedDecaps`: First-order ISW 2-share masked projection, `GL_o x GL_o` blinding, homomorphic share-MAC invariance, masked Freivalds DFA, SIMD 2-share RREF, & dummy-blended solve.
 12. `S2DAndCompression`: Shared rank-`s` perturbation, `r = 3` subspace-shrinking S2D, `GL_n x GL_n x GL_K` orbit invariance, & unconditional PK compression counting lower bound.
-/

-- Complete axiom audit across all 48 theorems:
#print axioms BipOVProof.Mat.bipov_keygen_orthogonality
#print axioms BipOVProof.Mat.bipov_projection_cancels_signal
#print axioms BipOVProof.right_kernel_exact_recovery
#print axioms BipOVProof.left_kernel_exact_recovery
#print axioms BipOVProof.dual_branch_unique_recovery
#print axioms BipOVProof.fo_reencryption_equivalence
#print axioms BipOVProof.bipov_kem_cpa_composition
#print axioms BipOVProof.bipov_kem_multi_challenge_composition
#print axioms BipOVProof.kem_dem_pke_composition
#print axioms BipOVProof.pq_000067_scheme_composition
#print axioms BipOVProof.qpoly_advice_closure
#print axioms BipOVProof.bilinear_dual_annihilation
#print axioms BipOVProof.single_product_sylvester_kernel
#print axioms BipOVProof.bipov_end_to_end_correctness
#print axioms BipOVProof.bipov_pke_end_to_end_security
#print axioms BipOVProof.tensor_bilinear_commutativity
#print axioms BipOVProof.f251_inv_chain_correct
#print axioms BipOVProof.barrett_u32_exact
#print axioms BipOVProof.barrett_u64_fold_exact
#print axioms BipOVProof.fo_branchless_check_soundness
#print axioms BipOVProof.dual_branch_product_independence
#print axioms BipOVProof.badMatCount_geom_bound
#print axioms BipOVProof.single_branch_failure_bound
#print axioms BipOVProof.dual_branch_dfr_squared_bound
#print axioms BipOVProof.row_elim_preserves_kernel
#print axioms BipOVProof.row_swap_preserves_kernel
#print axioms BipOVProof.row_elim_preserves_linear_sys
#print axioms BipOVProof.onehot_rref_kernel_sound
#print axioms BipOVProof.reduced_sys_unique_solution
#print axioms BipOVProof.qrom_fo_ind_cca2_composition
#print axioms BipOVProof.qrom_o2h_ow_bound_composition
#print axioms BipOVProof.barrett_u16_exact
#print axioms BipOVProof.rank1_perturbation_preserves_subspace
#print axioms BipOVProof.rank1_perturbation_drops_dim_exact
#print axioms BipOVProof.rank1_hybrid_adjacent_gap
#print axioms BipOVProof.multi_ct_compound_rank1_annihilation
#print axioms BipOVProof.masked_isw_projection_exact
#print axioms BipOVProof.blinded_kernel_exact_correspondence
#print axioms BipOVProof.homomorphic_share_mac_invariance
#print axioms BipOVProof.masked_freivalds_identity
#print axioms BipOVProof.masked_isw_freivalds_2share_exact
#print axioms BipOVProof.masked_proj_linear_solve_exact
#print axioms BipOVProof.masked_rref_row_update_exact
#print axioms BipOVProof.masked_dummy_blended_solve_exact
#print axioms BipOVProof.shared_rank_s_perturbation_preserves_subspace
#print axioms BipOVProof.shared_rank1_shrink_subspace_exact
#print axioms BipOVProof.group_action_preserves_bipartite_orthogonality
#print axioms BipOVProof.unstructured_pk_compression_counting_bound
