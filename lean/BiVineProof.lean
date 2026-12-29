import BiVineProof.MatrixAlg
import BiVineProof.DualKernelRecovery
import BiVineProof.SecurityComposition
import BiVineProof.Attacks
import BiVineProof.EndToEndComposition
import BiVineProof.Field251Barrett
import BiVineProof.ProbDFR
import BiVineProof.CTGJCorrectness
import BiVineProof.QROMFO
import BiVineProof.Rank1S2D
import BiVineProof.MaskedDecaps
import BiVineProof.S2DAndCompression
import BiVineProof.MaskedProbingSecurity
import BiVineProof.ConcreteGameHopping
import BiVineProof.QuantumO2H
import BiVineProof.GF256
import BiVineProof.GF256Composition
import BiVineProof.GF256Masking

/-!
# BiVineProof — Root Module

Exports the 109 headline machine-checked theorems (231 `theorem` declarations including helper lemmas)
across 18 modules for standalone `BiVine-KEM` / `BiVine-PKE` (over `F_251` and over `GF(2^8)`)
and post-quantum Note 000067 (zero `sorry`, zero custom axioms):
  1. `MatrixAlg`: Bipartite KeyGen orthogonality & signal cancellation.
  2. `DualKernelRecovery`: Right/left-kernel exact recovery, uniqueness, FO equivalence.
  3. `SecurityComposition`: PQ game-hopping bounds for BiVine-KEM, BiVine-PKE, Note 000067, QPT/qpoly.
  4. `Attacks`: Bilinear Dual Attack, Sylvester/Schur kernel identity, & Multi-CT Compound-Matrix annihilation.
  5. `EndToEndComposition`: Verified `CommRing F251`, end-to-end correctness & security, tensor commutativity.
  6. `Field251Barrett`: Verified `Field F251` (`a^249`), exact Rust `u32`/`u64` & ARM NEON `u16` Barrett refinement, branchless FO soundness.
  7. `ProbDFR`: Product-space independence, exact finite-field full-rank matrix counting, and squared dual-branch DFR bound.
  8. `CTGJCorrectness`: Row-operation invariance, one-hot RREF nullspace soundness, and unique linear solve correctness.
  9. `QROMFO`: 4-hop QROM `FO^{⊥/}` IND-CCA2 composition and O2H-to-base-assumption bound.
 10. `Rank1S2D`: Exact `v = 0` Rank-1 Hybrid Transition Theorem (`H_d -> H_d` vs `H_d -> H_{d-1}`) and adjacent-hybrid gap.
 11. `MaskedDecaps`: First-order ISW 2-share masked projection, `GL_o x GL_o` blinding, homomorphic share-MAC invariance, masked Freivalds DFA, SIMD 2-share RREF, & dummy-blended solve.
 12. `S2DAndCompression`: Shared rank-`s` perturbation, `r = 3` subspace-shrinking S2D, `GL_n x GL_n x GL_K` orbit invariance, & unconditional PK compression counting lower bound.
 13. `MaskedProbingSecurity`: Formal full-wire 1-probing security (`t = 1` ISW exact uniform-marginal + all 4 cross-wire secret-independence) for additive shares, share refresh, & ISW multiply, plus `BiVine-KEM` pure single-matrix FO soundness.
 14. `ConcreteGameHopping`: Concrete finite-space probabilistic game-hopping (`FinDist N`): TV bound, pushforward data-processing equality, hybrid telescoping, & sharp Shoup bad-event difference lemma.
 15. `QuantumO2H`: First-principles QROM One-Way-to-Hiding (Ambainis–Hamburg–Unruh) over concrete quantum superposition states `ℤ[i]^N`: unitary oracle norm preservation, oracle difference bound, finite Hilbert Cauchy–Schwarz, & exact `q`-query O2H squared-norm bound.
 16. `GF256`: Verified `CommRing GF256` for `GF(2^8) = F_2[x]/(x^8+x^4+x^3+x+1)` (AES `0x11B`, byte encoding bit `i` = coefficient of `x^i`), associativity/commutativity by additivity and basis checks, the inverse chain `a^254`, the `xtime` shift-and-add kernel, & Frobenius additivity.
 17. `GF256Composition`: Minimal `Field` class with `F251` and `GF256` instances, the field Gauss–Jordan pivot step (normalize + eliminate, solution set & kernel preserved), & the headline correctness theorems instantiated over `GF(2^8)`.
 18. `GF256Masking`: XOR masking over `GF(2^8)`: 2- and 3-share sharings and refresh (1- and 2-probe uniformity), exact 2- and 3-share ISW multiplication, share-wise masked squaring, arithmetic shares = Boolean shares (no A2B/B2A), & the masked decapsulation identities over `GF(2^8)`.
-/

-- Complete axiom audit across all 109 headline theorems:
#print axioms BiVineProof.Mat.bivine_keygen_orthogonality
#print axioms BiVineProof.Mat.bivine_projection_cancels_signal
#print axioms BiVineProof.right_kernel_exact_recovery
#print axioms BiVineProof.left_kernel_exact_recovery
#print axioms BiVineProof.dual_branch_unique_recovery
#print axioms BiVineProof.fo_reencryption_equivalence
#print axioms BiVineProof.bivine_kem_cpa_composition
#print axioms BiVineProof.bivine_kem_multi_challenge_composition
#print axioms BiVineProof.kem_dem_pke_composition
#print axioms BiVineProof.pq_000067_scheme_composition
#print axioms BiVineProof.qpoly_advice_closure
#print axioms BiVineProof.bilinear_dual_annihilation
#print axioms BiVineProof.single_product_sylvester_kernel
#print axioms BiVineProof.bivine_end_to_end_correctness
#print axioms BiVineProof.bivine_pke_end_to_end_security
#print axioms BiVineProof.tensor_bilinear_commutativity
#print axioms BiVineProof.f251_inv_chain_correct
#print axioms BiVineProof.barrett_u32_exact
#print axioms BiVineProof.barrett_u64_fold_exact
#print axioms BiVineProof.fo_branchless_check_soundness
#print axioms BiVineProof.dual_branch_product_independence
#print axioms BiVineProof.badMatCount_geom_bound
#print axioms BiVineProof.single_branch_failure_bound
#print axioms BiVineProof.dual_branch_dfr_squared_bound
#print axioms BiVineProof.row_elim_preserves_kernel
#print axioms BiVineProof.row_swap_preserves_kernel
#print axioms BiVineProof.row_elim_preserves_linear_sys
#print axioms BiVineProof.onehot_rref_kernel_sound
#print axioms BiVineProof.reduced_sys_unique_solution
#print axioms BiVineProof.qrom_fo_ind_cca2_composition
#print axioms BiVineProof.qrom_o2h_ow_bound_composition
#print axioms BiVineProof.barrett_u16_exact
#print axioms BiVineProof.rank1_perturbation_preserves_subspace
#print axioms BiVineProof.rank1_perturbation_drops_dim_exact
#print axioms BiVineProof.rank1_hybrid_adjacent_gap
#print axioms BiVineProof.multi_ct_compound_rank1_annihilation
#print axioms BiVineProof.masked_isw_projection_exact
#print axioms BiVineProof.blinded_kernel_exact_correspondence
#print axioms BiVineProof.homomorphic_share_mac_invariance
#print axioms BiVineProof.masked_freivalds_identity
#print axioms BiVineProof.masked_isw_freivalds_2share_exact
#print axioms BiVineProof.masked_proj_linear_solve_exact
#print axioms BiVineProof.masked_rref_row_update_exact
#print axioms BiVineProof.masked_dummy_blended_solve_exact
#print axioms BiVineProof.shared_rank_s_perturbation_preserves_subspace
#print axioms BiVineProof.shared_rank1_shrink_subspace_exact
#print axioms BiVineProof.group_action_preserves_bipartite_orthogonality
#print axioms BiVineProof.unstructured_pk_compression_counting_bound
#print axioms BiVineProof.additive_share_uniform_marginal
#print axioms BiVineProof.refresh_shares_uniform_marginal
#print axioms BiVineProof.isw_mul_first_order_probing_secure
#print axioms BiVineProof.bivine_pure_matrix_fo_correctness
#print axioms BiVineProof.concrete_pmf_distinguishing_le_tv
#print axioms BiVineProof.concrete_pmf_data_processing
#print axioms BiVineProof.concrete_pmf_hybrid_telescope
#print axioms BiVineProof.concrete_pmf_bad_event_difference_lemma
#print axioms BiVineProof.isw_cross_wires_secret_independent
#print axioms BiVineProof.quantum_oracle_is_unitary
#print axioms BiVineProof.quantum_oracle_diff_bound
#print axioms BiVineProof.quantum_sum_normSq_le
#print axioms BiVineProof.quantum_o2h_first_principles
#print axioms BiVineProof.quantum_measurement_diff_bound
#print axioms BiVineProof.quantum_o2h_measurement_advantage
#print axioms BiVineProof.qrom_fo_ind_cca2_from_first_principles_o2h
#print axioms BiVineProof.refresh_and_isw_mul_1sni
#print axioms BiVineProof.fermat_squaring_refresh_1sni_probing_secure
#print axioms BiVineProof.sni_sequential_compose_1sni
#print axioms BiVineProof.quantum_measurement_diff_sharp
#print axioms BiVineProof.quantum_o2h_measurement_advantage_sharp
#print axioms BiVineProof.qrom_fo_ind_cca2_dual_o2h_sharp
#print axioms BiVineProof.fermat_chain_1sni_inductive
#print axioms BiVineProof.masked_dummy_blend_output_1sni
#print axioms BiVineProof.isw_bool_and_1sni_probing_secure
#print axioms BiVineProof.one_bit_b2a_mod_q_first_order_probing_secure
#print axioms BiVineProof.a2b_mod251_add5_exact
#print axioms BiVineProof.isw_bool_and_3share_2sni_probing_secure
#print axioms BiVineProof.one_bit_b2a_3share_mod_q_exact
#print axioms BiVineProof.a2b_3share_mod251_two_step_exact
#print axioms BiVineProof.triple_encoded_fo_dual_fault_and_cfi_sound
#print axioms BiVineProof.independent_selector_single_fault_sound
#print axioms BiVineProof.complement_selector_single_fault_bypass
#print axioms BiVineProof.keyed_poison_uniform_and_noncancelling
#print axioms BiVineProof.late_check_post_flip_detection_secret_independent
#print axioms BiVineProof.fold16_mod251_exact
#print axioms BiVineProof.fold16_mod250_exact
#print axioms BiVineProof.affine_perturbation_preserves_full_rank_iff
#print axioms BiVineProof.sharp_oracle_blackbox_query_lower_bound
-- GF(2^8) = F_2[x]/(0x11B): field, composition, masking
#print axioms BiVineProof.gf256_ring_laws
#print axioms BiVineProof.gf256_inv_chain_correct
#print axioms BiVineProof.gf256_xtime_mul_exact
#print axioms BiVineProof.gf256_frobenius_additive
#print axioms BiVineProof.field_pivot_step
#print axioms BiVineProof.f251_pivot_step
#print axioms BiVineProof.gf256_pivot_step
#print axioms BiVineProof.gf256_end_to_end_correctness
#print axioms BiVineProof.gf256_pure_matrix_fo_correctness
#print axioms BiVineProof.gf256_fo_branchless_check_soundness
#print axioms BiVineProof.gf256_onehot_rref_kernel_sound
#print axioms BiVineProof.gf256_reduced_sys_unique_solution
#print axioms BiVineProof.gf256_xor_share_uniform_marginal
#print axioms BiVineProof.gf256_xor_3share_2probe_uniform
#print axioms BiVineProof.gf256_refresh_exact_uniform
#print axioms BiVineProof.gf256_refresh3_exact_2probe
#print axioms BiVineProof.gf256_isw_mul_exact_1probe
#print axioms BiVineProof.gf256_isw_mul3_exact_2probe
#print axioms BiVineProof.gf256_masked_square_sharewise
#print axioms BiVineProof.gf256_arith_shares_are_boolean_shares
#print axioms BiVineProof.gf256_masked_isw_projection_exact
#print axioms BiVineProof.gf256_masked_rref_row_update_exact
