// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::ops::set_daz_ftz;
use super::traits::SimdMath;
use crate::math::common::Avx2Math;
#[cfg(nam_avx512)]
use crate::math::common::Avx512Math;
#[cfg(nam_avx512)]
use crate::math::common::has_full_avx512;
use crate::math::dsp::stereo::{compute_energy_avx2, compute_max_diff_avx2};
use crate::math::gemm::dot_basic::dot_product_avx2;
#[cfg(nam_avx512)]
use crate::math::gemm::dot_basic::dot_product_avx512;

#[test]
fn test_dot_product_avx2_fma() {
    // Tests the 'Dot Product' operation (multiply and sum everything).
    // This is the most frequent mathematical calculation inside neural networks.
    let vec_a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let vec_b = vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let result = unsafe { dot_product_avx2(&vec_a, &vec_b) };

    // Expected = (1*2 + 2*2 ... + 8*2) + 9*2
    // 72 * 2 + 18 = 144 + 18 = 90
    let expected: f32 = vec_a.iter().zip(vec_b.iter()).map(|(a, b)| a * b).sum();

    // FMA math is accurate but compare with epsilon
    assert!(
        (result - expected).abs() < 1e-4,
        "Divergent result: expected {}, got {}",
        expected,
        result
    );
}

#[cfg(nam_avx512)]
#[test]
fn test_dot_product_avx512() {
    // Dot product test version for ultra-modern processors (AVX-512).
    if crate::math::common::SimdMathConfig::get().instruction_set
        >= crate::math::common::InstructionSet::Avx512
    {
        let vec_a = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
            17.0,
        ];
        let vec_b = vec![
            2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
        ];

        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let result = unsafe { dot_product_avx512(&vec_a, &vec_b) };
        let expected: f32 = vec_a.iter().zip(vec_b.iter()).map(|(a, b)| a * b).sum();

        assert!(
            (result - expected).abs() < 1e-4,
            "Divergent result: expected {}, got {}",
            expected,
            result
        );
    }
}

/// Verifies that `set_daz_ftz` sets FPCR.FZ (bit 24) on aarch64.
#[cfg(target_arch = "aarch64")]
#[test]
fn test_set_daz_ftz() {
    // SAFETY: FPCR access is unprivileged and thread-local; the original value
    // is restored before returning.
    unsafe {
        let before: u64;
        core::arch::asm!("mrs {0}, fpcr", out(reg) before);
        core::arch::asm!("msr fpcr, {0}", in(reg) before & !(1u64 << 24));

        set_daz_ftz();

        let after: u64;
        core::arch::asm!("mrs {0}, fpcr", out(reg) after);
        core::arch::asm!("msr fpcr, {0}", in(reg) before);
        assert!(
            after & (1 << 24) != 0,
            "set_daz_ftz() did not set FPCR.FZ: 0x{after:08X}"
        );
    }
    // Denormal results flush to zero only while FZ is set; restore happened above,
    // so exercise the flag explicitly in a scoped block.
    let tiny = std::hint::black_box(1.0e-38f32);
    // SAFETY: as above; FPCR is restored before the block ends.
    let flushed = unsafe {
        let before: u64;
        core::arch::asm!("mrs {0}, fpcr", out(reg) before);
        set_daz_ftz();
        let r = std::hint::black_box(tiny * std::hint::black_box(0.01f32));
        core::arch::asm!("msr fpcr, {0}", in(reg) before);
        r
    };
    assert_eq!(flushed, 0.0, "denormal product was not flushed with FZ set");
}

/// Verifies that `set_daz_ftz` correctly sets the DAZ (6) and FTZ (15) bits in MXCSR.
#[cfg(target_arch = "x86_64")]
#[test]
fn test_set_daz_ftz() {
    // Checks if the processor is configured to ignore 'ghostly'
    // tiny numbers (denormals). This avoids extreme slowdown in audio processing.
    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    unsafe {
        // Read current MXCSR and clear DAZ+FTZ to verify the function sets them
        let mut before: u32 = 0;
        core::arch::asm!("stmxcsr [{0}]", in(reg) &mut before);
        let cleared = before & !0x8040;
        core::arch::asm!("ldmxcsr [{0}]", in(reg) &cleared);

        set_daz_ftz();

        let mut after: u32 = 0;
        core::arch::asm!("stmxcsr [{0}]", in(reg) &mut after);
        assert!(
            (after & 0x8040) == 0x8040,
            "set_daz_ftz() did not set DAZ+FTZ: MXCSR=0x{:08X}",
            after
        );

        // Restore original MXCSR
        core::arch::asm!("ldmxcsr [{0}]", in(reg) &before);
    }
}

#[test]
fn test_compute_energy_avx2() {
    // Tests energy calculation (average volume) using AVX2 acceleration.
    let data = vec![1.0, 2.0, 3.0, 4.0];
    // SAFETY: the kernel requires the AVX2/FMA target features, which are not
    // carried by this plain test function's codegen (only by its own
    // `#[target_feature]` attribute or via inlining).
    let (energy, non_finite) = unsafe { compute_energy_avx2(&data) };
    assert!(!non_finite);
    // (1^2 + 2^2 + 3^2 + 4^2) / 4 = (1 + 4 + 9 + 16) / 4 = 30 / 4 = 7.5
    assert!((energy - 7.5).abs() < 1e-6);

    let data2 = vec![0.0; 16];
    // SAFETY: same target-feature requirement as above.
    let (energy2, non_finite2) = unsafe { compute_energy_avx2(&data2) };
    assert!(!non_finite2);
    assert_eq!(energy2, 0.0);

    // Non-finite containment: NaN or Inf must set non_finite flag and zero the energy.
    let data_nan = vec![1.0, f32::NAN, 3.0, 4.0];
    // SAFETY: AVX2 baseline guaranteed on x86-64-v3; slice is valid.
    let (energy_nan, non_finite_nan) = unsafe { compute_energy_avx2(&data_nan) };
    assert!(non_finite_nan);
    assert_eq!(energy_nan, 0.0);

    let data_inf = vec![1.0, 2.0, f32::INFINITY, 4.0];
    // SAFETY: AVX2 baseline guaranteed on x86-64-v3; slice is valid.
    let (energy_inf, non_finite_inf) = unsafe { compute_energy_avx2(&data_inf) };
    assert!(non_finite_inf);
    assert_eq!(energy_inf, 0.0);
}

#[test]
fn test_compute_max_diff_avx2() {
    // Tests the calculation of the largest difference between two sounds using AVX2.
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let b = vec![1.1, 1.9, 3.5, 3.8];
    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let (max_diff, non_finite) = unsafe { compute_max_diff_avx2(&a, &b) };
    assert!(!non_finite);
    // diffs: [0.1, 0.1, 0.5, 0.2] -> max = 0.5
    assert!((max_diff - 0.5).abs() < 1e-6);

    let a2 = vec![1.0; 8];
    let b2 = vec![1.0; 8];
    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let (max_diff2, non_finite2) = unsafe { compute_max_diff_avx2(&a2, &b2) };
    assert!(!non_finite2);
    assert_eq!(max_diff2, 0.0);

    // Non-finite containment: NaN or Inf must set non_finite flag and zero the max diff.
    let a_nan = vec![1.0, f32::NAN, 3.0, 4.0];
    let b_nan = vec![1.1, 1.9, 3.5, 3.8];
    // SAFETY: AVX2 baseline guaranteed on x86-64-v3; slices are valid and equal length.
    let (max_diff_nan, non_finite_nan) = unsafe { compute_max_diff_avx2(&a_nan, &b_nan) };
    assert!(non_finite_nan);
    assert_eq!(max_diff_nan, 0.0);
}

#[test]
fn test_horizontal_sum() {
    // Tests the sum of all numbers inside a SIMD 'pack' (8 or 16 numbers).
    fn test_n<const N: usize>(data_ptr: *const f32, expected: f32) {
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let res_avx2 = unsafe { Avx2Math::horizontal_sum::<N>(data_ptr) };
        assert!(
            (res_avx2 - expected).abs() < 1e-5,
            "AVX2 N={} failed: got {}, expected {}",
            N,
            res_avx2,
            expected
        );

        #[cfg(nam_avx512)]
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512vl") {
            // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
            let res_avx512 = unsafe { Avx512Math::horizontal_sum::<N>(data_ptr) };
            assert!(
                (res_avx512 - expected).abs() < 1e-5,
                "AVX512 N={} failed: got {}, expected {}",
                N,
                res_avx512,
                expected
            );
        }
    }

    let data: Vec<f32> = (0..64).map(|i| i as f32 + 1.0).collect();

    test_n::<1>(data.as_ptr(), data[..1].iter().sum());
    test_n::<4>(data.as_ptr(), data[..4].iter().sum());
    test_n::<6>(data.as_ptr(), data[..6].iter().sum());
    test_n::<8>(data.as_ptr(), data[..8].iter().sum());
    test_n::<12>(data.as_ptr(), data[..12].iter().sum());
    test_n::<16>(data.as_ptr(), data[..16].iter().sum());
    test_n::<32>(data.as_ptr(), data[..32].iter().sum());
}

#[test]
fn test_accumulate_head() {
    // Tests the accumulated sum of two sound blocks (used to combine layer results).
    fn test_backend<M: SimdMath>() {
        let mut dest = vec![1.0; 32];
        let src = vec![2.0; 32];
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        unsafe { M::accumulate_head(&mut dest, &src) };
        for val in dest {
            assert!((val - 3.0).abs() < 1e-6);
        }

        // Test with odd length
        let mut dest2 = vec![1.0; 7];
        let src2 = vec![3.0; 7];
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        unsafe { M::accumulate_head(&mut dest2, &src2) };
        for val in dest2 {
            assert!((val - 4.0).abs() < 1e-6);
        }
    }

    // test_backend::<ScalarMath>(); // ScalarMath removed (Project targets x86-64-v3+)
    test_backend::<Avx2Math>();
    #[cfg(nam_avx512)]
    // Full F+VL+BW+DQ matrix required: Avx512Math reaches F+VL kernels
    // (accumulate_head_avx512vl) that fault on partial subsets.
    if has_full_avx512() {
        test_backend::<Avx512Math>();
    }
}

#[test]
fn test_tanh_and_accumulate_with_seed() {
    fn test_backend<M: SimdMath>() {
        for len in [1, 4, 8, 15, 16, 17, 31, 32, 33, 64] {
            let seed: Vec<f32> = (0..len).map(|i| (i as f32) * 0.1).collect();
            let mut head_input = vec![0.0f32; len];
            let mut block = vec![0.5f32; len];
            // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
            unsafe { M::tanh_and_accumulate_with_seed(&mut head_input, &mut block, &seed) };
            let expected_tanh = 0.5f32.tanh();
            for i in 0..len {
                assert!(
                    (block[i] - expected_tanh).abs() < 1e-6,
                    "Length {} block[{}] failed: got {}, expected {}",
                    len,
                    i,
                    block[i],
                    expected_tanh
                );
                let expected_head = seed[i] + expected_tanh;
                assert!(
                    (head_input[i] - expected_head).abs() < 1e-6,
                    "Length {} head_input[{}] failed: got {}, expected {}",
                    len,
                    i,
                    head_input[i],
                    expected_head
                );
            }
        }
    }

    test_backend::<Avx2Math>();
    #[cfg(nam_avx512)]
    // Full F+VL+BW+DQ matrix required: Avx512Math reaches F+VL kernels
    // (tanh_and_accumulate_with_seed_avx512vl) that fault on partial subsets.
    if has_full_avx512() {
        test_backend::<Avx512Math>();
    }
}

#[test]
fn test_store_bf16_avx2() {
    let vals = [
        1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32, 7.0f32, 8.0f32,
    ];
    let mut dest = [0u16; 8];
    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    unsafe {
        let v = crate::arch::simd::_mm256_loadu_ps(vals.as_ptr());
        Avx2Math::store_bf16(dest.as_mut_ptr(), v);
    }
    for i in 0..8 {
        assert_eq!(dest[i], (vals[i].to_bits() >> 16) as u16);
    }
}

/// Ensures that saving compact data (bfloat16) using the full AVX-512
/// width (512 bits) is done without data loss or corruption.
#[cfg(nam_avx512)]
#[test]
fn test_store_bf16_avx512() {
    // F+VL required: Avx512Math::store_bf16 lowers via 512-bit shift/pack
    // (F+VL per dispatch docs); solo-F would risk SIGILL on partial subsets.
    if !is_x86_feature_detected!("avx512f") || !is_x86_feature_detected!("avx512vl") {
        return;
    }
    let vals: Vec<f32> = (0..16).map(|i| i as f32 + 1.0).collect();
    let mut dest = [0u16; 16];
    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    unsafe {
        let v = core::arch::x86_64::_mm512_loadu_ps(vals.as_ptr());
        Avx512Math::store_bf16(dest.as_mut_ptr(), v);
    }
    for i in 0..16 {
        assert_eq!(dest[i], (vals[i].to_bits() >> 16) as u16);
    }
}

#[test]
fn test_compute_energy_parity() {
    let data: Vec<f32> = (0..100).map(|i| i as f32 * 0.01).collect();
    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let (expected, exp_non_finite) = unsafe { crate::math::common::compute_energy_fallback(&data) };
    assert!(!exp_non_finite);

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let (res_avx2, avx2_non_finite) = unsafe { Avx2Math::compute_energy(&data) };
    assert_eq!(avx2_non_finite, exp_non_finite);
    assert!((res_avx2 - expected).abs() < 1e-6);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let (res_avx512, avx512_non_finite) = unsafe { Avx512Math::compute_energy(&data) };
        assert_eq!(avx512_non_finite, exp_non_finite);
        assert!((res_avx512 - expected).abs() < 1e-6);
    }

    // Non-finite parity test
    let mut data_nan = data.clone();
    data_nan[50] = f32::NAN;
    // SAFETY: Fallback kernel called with valid slice.
    let (expected_nan, exp_non_finite_nan) =
        unsafe { crate::math::common::compute_energy_fallback(&data_nan) };
    assert!(exp_non_finite_nan);
    assert_eq!(expected_nan, 0.0);

    // SAFETY: AVX2 baseline guaranteed on x86-64-v3; slice is valid.
    let (res_avx2_nan, avx2_non_finite_nan) = unsafe { Avx2Math::compute_energy(&data_nan) };
    assert!(avx2_non_finite_nan);
    assert_eq!(res_avx2_nan, 0.0);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: AVX-512 target feature detected; slice is valid.
        let (res_avx512_nan, avx512_non_finite_nan) =
            unsafe { Avx512Math::compute_energy(&data_nan) };
        assert!(avx512_non_finite_nan);
        assert_eq!(res_avx512_nan, 0.0);
    }
}

#[test]
fn test_compute_energy_stereo_parity() {
    let l: Vec<f32> = (0..100).map(|i| i as f32 * 0.01).collect();
    let r: Vec<f32> = (0..100).map(|i| (100 - i) as f32 * 0.01).collect();
    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let (expected, exp_non_finite) =
        unsafe { crate::math::common::compute_energy_stereo_fallback(&l, &r) };
    assert!(!exp_non_finite);

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let (res_avx2, avx2_non_finite) = unsafe { Avx2Math::compute_energy_stereo(&l, &r) };
    assert_eq!(avx2_non_finite, exp_non_finite);
    assert!((res_avx2 - expected).abs() < 1e-6);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let (res_avx512, avx512_non_finite) = unsafe { Avx512Math::compute_energy_stereo(&l, &r) };
        assert_eq!(avx512_non_finite, exp_non_finite);
        assert!((res_avx512 - expected).abs() < 1e-6);
    }

    // Non-finite parity test
    let mut l_nan = l.clone();
    l_nan[25] = f32::INFINITY;
    // SAFETY: Fallback kernel called with valid slices.
    let (expected_nan, exp_non_finite_nan) =
        unsafe { crate::math::common::compute_energy_stereo_fallback(&l_nan, &r) };
    assert!(exp_non_finite_nan);
    assert_eq!(expected_nan, 0.0);

    // SAFETY: AVX2 baseline guaranteed on x86-64-v3; slices are valid.
    let (res_avx2_nan, avx2_non_finite_nan) =
        unsafe { Avx2Math::compute_energy_stereo(&l_nan, &r) };
    assert!(avx2_non_finite_nan);
    assert_eq!(res_avx2_nan, 0.0);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: AVX-512 target feature detected; slices are valid.
        let (res_avx512_nan, avx512_non_finite_nan) =
            unsafe { Avx512Math::compute_energy_stereo(&l_nan, &r) };
        assert!(avx512_non_finite_nan);
        assert_eq!(res_avx512_nan, 0.0);
    }
}

#[test]
fn test_compute_max_diff_parity() {
    let a: Vec<f32> = (0..100).map(|i| i as f32 * 0.01).collect();
    let b: Vec<f32> = (0..100).map(|i| (i as f32 * 1.1) * 0.01).collect();
    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let (expected, exp_non_finite) =
        unsafe { crate::math::common::compute_max_diff_fallback(&a, &b) };
    assert!(!exp_non_finite);

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let (res_avx2, avx2_non_finite) = unsafe { Avx2Math::compute_max_diff(&a, &b) };
    assert_eq!(avx2_non_finite, exp_non_finite);
    assert!((res_avx2 - expected).abs() < 1e-6);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let (res_avx512, avx512_non_finite) = unsafe { Avx512Math::compute_max_diff(&a, &b) };
        assert_eq!(avx512_non_finite, exp_non_finite);
        assert!((res_avx512 - expected).abs() < 1e-6);
    }

    // Non-finite parity test
    let mut a_nan = a.clone();
    a_nan[75] = f32::NAN;
    // SAFETY: Fallback kernel called with valid slices.
    let (expected_nan, exp_non_finite_nan) =
        unsafe { crate::math::common::compute_max_diff_fallback(&a_nan, &b) };
    assert!(exp_non_finite_nan);
    assert_eq!(expected_nan, 0.0);

    // SAFETY: AVX2 baseline guaranteed on x86-64-v3; slices are valid.
    let (res_avx2_nan, avx2_non_finite_nan) = unsafe { Avx2Math::compute_max_diff(&a_nan, &b) };
    assert!(avx2_non_finite_nan);
    assert_eq!(res_avx2_nan, 0.0);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: AVX-512 target feature detected; slices are valid.
        let (res_avx512_nan, avx512_non_finite_nan) =
            unsafe { Avx512Math::compute_max_diff(&a_nan, &b) };
        assert!(avx512_non_finite_nan);
        assert_eq!(res_avx512_nan, 0.0);
    }
}

#[test]
fn test_compute_peak_abs_stereo_parity() {
    let l: Vec<f32> = (0..100).map(|i| (i as f32 * 0.01).sin() * 2.0).collect();
    let r: Vec<f32> = (0..100)
        .map(|i| ((100 - i) as f32 * 0.01).cos() * -1.5)
        .collect();
    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let expected = unsafe { crate::math::common::compute_peak_abs_stereo_fallback(&l, &r) };

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let res_avx2 = unsafe { Avx2Math::compute_peak_abs_stereo(&l, &r) };
    assert!((res_avx2.0 - expected.0).abs() < 1e-6);
    assert!((res_avx2.1 - expected.1).abs() < 1e-6);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let res_avx512 = unsafe { Avx512Math::compute_peak_abs_stereo(&l, &r) };
        assert!((res_avx512.0 - expected.0).abs() < 1e-6);
        assert!((res_avx512.1 - expected.1).abs() < 1e-6);
    }
}

#[test]
fn test_convolve_stereo_parity() {
    let coeffs =
        crate::math::common::AlignedVec::from_vec((0..32).map(|i| i as f32 * 0.01).collect())
            .expect("allocation should succeed for test-sized buffers");
    let input_l = crate::math::common::AlignedVec::from_vec(
        (0..32).map(|i| (32 - i) as f32 * 0.05).collect(),
    )
    .expect("allocation should succeed for test-sized buffers");
    let input_r =
        crate::math::common::AlignedVec::from_vec((0..32).map(|i| i as f32 * 0.03).collect())
            .expect("allocation should succeed for test-sized buffers");

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let expected = unsafe {
        crate::math::common::convolve_stereo_fallback(
            coeffs.as_ptr(),
            input_l.as_ptr(),
            input_r.as_ptr(),
            32,
        )
    };

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let res_avx2 = unsafe {
        Avx2Math::convolve_stereo(coeffs.as_ptr(), input_l.as_ptr(), input_r.as_ptr(), 32)
    };
    assert!((res_avx2.0 - expected.0).abs() < 1e-6);
    assert!((res_avx2.1 - expected.1).abs() < 1e-6);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let res_avx512 = unsafe {
            Avx512Math::convolve_stereo(coeffs.as_ptr(), input_l.as_ptr(), input_r.as_ptr(), 32)
        };
        assert!((res_avx512.0 - expected.0).abs() < 1e-6);
        assert!((res_avx512.1 - expected.1).abs() < 1e-6);
    }
}

#[test]
fn test_convolve_mono_parity() {
    let coeffs =
        crate::math::common::AlignedVec::from_vec((0..32).map(|i| i as f32 * 0.01).collect())
            .expect("allocation should succeed for test-sized buffers");
    let input = crate::math::common::AlignedVec::from_vec(
        (0..32).map(|i| (32 - i) as f32 * 0.05).collect(),
    )
    .expect("allocation should succeed for test-sized buffers");

    let expected =
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        unsafe { crate::math::common::convolve_mono_fallback(coeffs.as_ptr(), input.as_ptr(), 32) };

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let res_avx2 = unsafe { Avx2Math::convolve_mono(coeffs.as_ptr(), input.as_ptr(), 32) };
    assert!((res_avx2 - expected).abs() < 1e-6);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let res_avx512 = unsafe { Avx512Math::convolve_mono(coeffs.as_ptr(), input.as_ptr(), 32) };
        assert!((res_avx512 - expected).abs() < 1e-6);
    }
}

#[test]
fn test_convolve_stereo_dual_parity() {
    let coeffs0 =
        crate::math::common::AlignedVec::from_vec((0..32).map(|i| i as f32 * 0.01).collect())
            .expect("allocation should succeed for test-sized buffers");
    let coeffs1 = crate::math::common::AlignedVec::from_vec(
        (0..32).map(|i| (32 - i) as f32 * 0.007).collect(),
    )
    .expect("allocation should succeed for test-sized buffers");
    let input_l =
        crate::math::common::AlignedVec::from_vec((0..32).map(|i| i as f32 * 0.03).collect())
            .expect("allocation should succeed for test-sized buffers");
    let input_r = crate::math::common::AlignedVec::from_vec(
        (0..32).map(|i| (32 - i) as f32 * 0.04).collect(),
    )
    .expect("allocation should succeed for test-sized buffers");

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let expected = unsafe {
        crate::math::common::convolve_stereo_dual_fallback(
            coeffs0.as_ptr(),
            coeffs1.as_ptr(),
            input_l.as_ptr(),
            input_r.as_ptr(),
            32,
        )
    };

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let res_avx2 = unsafe {
        Avx2Math::convolve_stereo_dual(
            coeffs0.as_ptr(),
            coeffs1.as_ptr(),
            input_l.as_ptr(),
            input_r.as_ptr(),
            32,
        )
    };
    assert!((res_avx2.0.0 - expected.0.0).abs() < 1e-5);
    assert!((res_avx2.0.1 - expected.0.1).abs() < 1e-5);
    assert!((res_avx2.1.0 - expected.1.0).abs() < 1e-5);
    assert!((res_avx2.1.1 - expected.1.1).abs() < 1e-5);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let res_avx512 = unsafe {
            Avx512Math::convolve_stereo_dual(
                coeffs0.as_ptr(),
                coeffs1.as_ptr(),
                input_l.as_ptr(),
                input_r.as_ptr(),
                32,
            )
        };
        assert!((res_avx512.0.0 - expected.0.0).abs() < 1e-5);
        assert!((res_avx512.0.1 - expected.0.1).abs() < 1e-5);
        assert!((res_avx512.1.0 - expected.1.0).abs() < 1e-5);
        assert!((res_avx512.1.1 - expected.1.1).abs() < 1e-5);
    }
}

#[test]
fn test_convolve_mono_dual_parity() {
    let coeffs0 =
        crate::math::common::AlignedVec::from_vec((0..32).map(|i| i as f32 * 0.01).collect())
            .expect("allocation should succeed for test-sized buffers");
    let coeffs1 = crate::math::common::AlignedVec::from_vec(
        (0..32).map(|i| (32 - i) as f32 * 0.007).collect(),
    )
    .expect("allocation should succeed for test-sized buffers");
    let input =
        crate::math::common::AlignedVec::from_vec((0..32).map(|i| i as f32 * 0.03).collect())
            .expect("allocation should succeed for test-sized buffers");

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let expected = unsafe {
        crate::math::common::convolve_mono_dual_fallback(
            coeffs0.as_ptr(),
            coeffs1.as_ptr(),
            input.as_ptr(),
            32,
        )
    };

    // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
    let res_avx2 = unsafe {
        Avx2Math::convolve_mono_dual(coeffs0.as_ptr(), coeffs1.as_ptr(), input.as_ptr(), 32)
    };
    assert!((res_avx2.0 - expected.0).abs() < 1e-5);
    assert!((res_avx2.1 - expected.1).abs() < 1e-5);

    #[cfg(nam_avx512)]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let res_avx512 = unsafe {
            Avx512Math::convolve_mono_dual(coeffs0.as_ptr(), coeffs1.as_ptr(), input.as_ptr(), 32)
        };
        assert!((res_avx512.0 - expected.0).abs() < 1e-5);
        assert!((res_avx512.1 - expected.1).abs() < 1e-5);
    }
}

// ── Regression Tests ────────────────────────────────────────────────────────

/// Converts an f32 slice to BF16 using the correct method (shift right by 16).
#[cfg(nam_avx512)]
fn f32_to_bf16_ref(src: &[f32]) -> Vec<u16> {
    src.iter().map(|s| (s.to_bits() >> 16) as u16).collect()
}

/// Generates pseudo-random BF16 data from deterministic seeds.
#[cfg(nam_avx512)]
fn gen_bf16_data(len: usize, seed: f32) -> Vec<u16> {
    (0..len)
        .map(|i| {
            let v = (i as f32 * 1.7 + seed).sin() * 0.8 + (i as f32 * 0.3).cos();
            (v.to_bits() >> 16) as u16
        })
        .collect()
}

/// Verifies that the F32→BF16 conversion via AVX-512 produces the same bits
/// as the scalar reference, including in the remainder (< 16 elements).
#[cfg(nam_avx512)]
#[test]
fn test_f32_to_bf16_avx512_regression() {
    // f32_to_bf16_avx512 is #[target_feature(enable = "avx512f,avx512vl")];
    // solo-F would risk SIGILL on partial subsets.
    if !is_x86_feature_detected!("avx512f") || !is_x86_feature_detected!("avx512vl") {
        return;
    }

    for len in [
        0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 64, 100, 127, 128,
    ] {
        let src: Vec<f32> = (0..len).map(|i| (i as f32 * 0.77).sin() * 2.5).collect();
        let mut dest = vec![0u16; len];
        let expected = f32_to_bf16_ref(&src);

        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        unsafe {
            super::ops::f32_to_bf16_avx512(&src, &mut dest);
        }

        assert_eq!(
            dest,
            expected,
            "F32→BF16 diverged at len={}: simd={:?}, ref={:?}",
            len,
            &dest[..],
            &expected[..]
        );
    }
}

/// Validates that dot_product_bf16_avx512 matches the scalar fallback (already correct).
#[cfg(nam_avx512)]
#[test]
fn test_dot_product_bf16_avx512_regression() {
    if !is_x86_feature_detected!("avx512bf16") {
        return;
    }

    let sizes = [
        0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 255, 256, 511, 512,
    ];
    for &len in &sizes {
        let a = gen_bf16_data(len, 0.5);
        let b = gen_bf16_data(len, -1.3);
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let expected = unsafe { crate::math::common::dot_product_bf16_fallback(&a, &b) };
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        let result = unsafe { crate::math::gemm::dot_basic::dot_product_bf16_avx512(&a, &b) };

        // Measured: len=255 ref=109.59302 err=2.29e-5 (~1.75 ULP at magnitude 109.6).
        let error = (result - expected).abs();
        let tol = 1e-4_f32.max(expected.abs() * 1e-5);
        assert!(
            error < tol,
            "BF16 dot product diverged at len={}: simd={}, ref={}, err={}, tol={}",
            len,
            result,
            expected,
            error,
            tol
        );
    }
}

/// Validates that gemv_overwrite_bf16_avx512 matches the scalar fallback.
#[cfg(nam_avx512)]
#[test]
fn test_gemv_overwrite_bf16_avx512_regression() {
    if !is_x86_feature_detected!("avx512bf16") {
        return;
    }

    let configs = [
        (1, 1),
        (2, 1),
        (4, 4),
        (8, 8),
        (16, 16),
        (17, 16),
        (32, 32),
        (33, 16),
        (47, 32),
        (64, 64),
        (128, 128),
    ];

    for &(in_len, out_len) in &configs {
        let in_frame = gen_bf16_data(in_len, 0.3);
        let weights: Vec<u16> = (0..(in_len * out_len))
            .map(|j| {
                let v = (j as f32 * 0.23).sin() * 0.6;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let bias: Vec<f32> = (0..out_len).map(|j| (j as f32 * 0.1).cos()).collect();

        let mut out_simd = vec![0.0f32; out_len];
        let mut out_ref = vec![0.0f32; out_len];

        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        unsafe {
            crate::math::gemm::gemv_bf16::gemv_overwrite_bf16_avx512(
                &in_frame,
                &weights,
                &bias,
                &mut out_simd,
                true,
            );
            crate::math::common::gemv_overwrite_bf16_fallback(
                &in_frame,
                &weights,
                &bias,
                &mut out_ref,
                true,
            );
        }

        for j in 0..out_len {
            let error = (out_simd[j] - out_ref[j]).abs();
            let tol = 1e-4_f32.max(out_ref[j].abs() * 1e-5);
            assert!(
                error < tol,
                "BF16 GEMV diverged: in={} out={} ch={}: simd={}, ref={}, err={}, tol={}",
                in_len,
                out_len,
                j,
                out_simd[j],
                out_ref[j],
                error,
                tol
            );
        }
    }
}

#[test]
fn test_tanh_and_overwrite_block() {
    fn test_backend<M: SimdMath>() {
        let mut head_input = vec![-999.0; 64];
        let mut block = vec![0.5f32; 64];
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        unsafe { M::tanh_and_overwrite_block(&mut head_input, &mut block) };
        for i in 0..64 {
            let expected = 0.5f32.tanh();
            assert!((head_input[i] - expected).abs() < 1e-6);
            assert!((block[i] - expected).abs() < 1e-6);
        }
    }

    test_backend::<Avx2Math>();
    #[cfg(nam_avx512)]
    // Full F+VL+BW+DQ matrix required: tanh_and_overwrite_block_avx512vl
    // faults on partial subsets.
    if has_full_avx512() {
        test_backend::<Avx512Math>();
    }
}

#[test]
fn test_tanh_and_accumulate_block() {
    fn test_backend<M: SimdMath>() {
        for len in [1, 4, 8, 15, 16, 17, 31, 32, 33, 64] {
            let mut head_input = vec![1.0f32; len];
            let mut block = vec![0.5f32; len];
            // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
            unsafe { M::tanh_and_accumulate_block(&mut head_input, &mut block) };
            let expected_tanh = 0.5f32.tanh();
            for i in 0..len {
                assert!(
                    (block[i] - expected_tanh).abs() < 1e-6,
                    "Length {} block[{}] failed: got {}, expected {}",
                    len,
                    i,
                    block[i],
                    expected_tanh
                );
                assert!(
                    (head_input[i] - (1.0 + expected_tanh)).abs() < 1e-6,
                    "Length {} head_input[{}] failed: got {}, expected {}",
                    len,
                    i,
                    head_input[i],
                    1.0 + expected_tanh
                );
            }
        }
    }

    test_backend::<Avx2Math>();
    #[cfg(nam_avx512)]
    // Full F+VL+BW+DQ matrix required: tanh_and_accumulate_block_avx512vl
    // faults on partial subsets.
    if has_full_avx512() {
        test_backend::<Avx512Math>();
    }
}

#[test]
fn test_gated_activation_and_overwrite_block() {
    fn test_backend<M: SimdMath>() {
        let ch = 8;
        let num_frames = 4;
        let mut head_input = vec![-999.0; num_frames * ch];
        let mut block = vec![0.5f32; num_frames * 2 * ch];
        // SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
        unsafe { M::gated_activation_and_overwrite_block(&mut head_input, &mut block, ch) };
        for f in 0..num_frames {
            for c in 0..ch {
                let z1 = 0.5f32;
                let z2 = 0.5f32;
                let expected = z1.tanh() * (1.0 / (1.0 + (-z2).exp()));
                let head_idx = f * ch + c;
                assert!((head_input[head_idx] - expected).abs() < 1e-3);
            }
        }
    }

    test_backend::<Avx2Math>();
    #[cfg(nam_avx512)]
    // Full F+VL+BW+DQ matrix required: gated_activation_and_overwrite_block_avx512vl
    // faults on partial subsets.
    if has_full_avx512() {
        test_backend::<Avx512Math>();
    }
}

#[test]
fn test_complex_mac_overwrite_parity() {
    let sizes = [0, 1, 3, 8, 15, 16, 17, 31, 32, 33, 64, 128, 255, 256];
    for &len in &sizes {
        let h_re: Vec<f32> = (0..len).map(|i| (i as f32 * 0.07).sin()).collect();
        let h_im: Vec<f32> = (0..len).map(|i| (i as f32 * 0.11).cos()).collect();
        let x_re: Vec<f32> = (0..len).map(|i| (i as f32 * 1.3).sin()).collect();
        let x_im: Vec<f32> = (0..len).map(|i| (i as f32 * 0.9).cos()).collect();
        let mut scalar_re = vec![0.0f32; len];
        let mut scalar_im = vec![0.0f32; len];
        // SAFETY: slices are valid, no aliasing.
        crate::math::common::complex_mac_overwrite_scalar(
            &h_re,
            &h_im,
            &x_re,
            &x_im,
            &mut scalar_re,
            &mut scalar_im,
        );

        #[expect(
            clippy::too_many_arguments,
            reason = "Math unit test helper with many configuration parameters for comprehensive SIMD kernel testing"
        )]
        fn test_simd<M: SimdMath>(
            h_re: &[f32],
            h_im: &[f32],
            x_re: &[f32],
            x_im: &[f32],
            expected_re: &[f32],
            expected_im: &[f32],
            len: usize,
            label: &str,
        ) {
            let mut simd_re = vec![9.9f32; len];
            let mut simd_im = vec![9.9f32; len];
            // SAFETY: slices are valid, and SimdMath preconditions hold.
            unsafe { M::complex_mac_overwrite(h_re, h_im, x_re, x_im, &mut simd_re, &mut simd_im) };
            for i in 0..len {
                assert!(
                    (simd_re[i] - expected_re[i]).abs() < 1e-6,
                    "{} overwrite re[{}] len={}: simd={}, ref={}",
                    label,
                    i,
                    len,
                    simd_re[i],
                    expected_re[i]
                );
                assert!(
                    (simd_im[i] - expected_im[i]).abs() < 1e-6,
                    "{} overwrite im[{}] len={}: simd={}, ref={}",
                    label,
                    i,
                    len,
                    simd_im[i],
                    expected_im[i]
                );
            }
        }

        test_simd::<Avx2Math>(
            &h_re, &h_im, &x_re, &x_im, &scalar_re, &scalar_im, len, "AVX2",
        );
        #[cfg(nam_avx512)]
        // complex_mac_overwrite delegates to the AVX2 routine (no AVX-512
        // encoding); still gate on the full matrix for consistency with the
        // rest of the Avx512Math suite — a partial subset must skip, not run.
        if has_full_avx512() {
            test_simd::<Avx512Math>(
                &h_re, &h_im, &x_re, &x_im, &scalar_re, &scalar_im, len, "AVX-512",
            );
        }
    }
}

#[test]
fn test_complex_mac_accumulate_parity() {
    let sizes = [0, 1, 3, 8, 15, 16, 17, 31, 32, 33, 64, 128, 255, 256];
    for &len in &sizes {
        let h_re: Vec<f32> = (0..len).map(|i| (i as f32 * 0.07).sin()).collect();
        let h_im: Vec<f32> = (0..len).map(|i| (i as f32 * 0.11).cos()).collect();
        let x_re: Vec<f32> = (0..len).map(|i| (i as f32 * 1.3).sin()).collect();
        let x_im: Vec<f32> = (0..len).map(|i| (i as f32 * 0.9).cos()).collect();
        let init_re: Vec<f32> = (0..len).map(|i| (i as f32 * 0.03).sin()).collect();
        let init_im: Vec<f32> = (0..len).map(|i| (i as f32 * 0.05).cos()).collect();
        let mut scalar_re = init_re.clone();
        let mut scalar_im = init_im.clone();
        // SAFETY: slices are valid — pure scalar fallback computation.
        crate::math::common::complex_mac_accumulate_scalar(
            &h_re,
            &h_im,
            &x_re,
            &x_im,
            &mut scalar_re,
            &mut scalar_im,
        );

        #[expect(
            clippy::too_many_arguments,
            reason = "Math unit test helper with many configuration parameters for comprehensive SIMD kernel testing"
        )]
        fn test_simd<M: SimdMath>(
            h_re: &[f32],
            h_im: &[f32],
            x_re: &[f32],
            x_im: &[f32],
            init_re: &[f32],
            init_im: &[f32],
            expected_re: &[f32],
            expected_im: &[f32],
            len: usize,
            label: &str,
        ) {
            let mut simd_re = init_re.to_vec();
            let mut simd_im = init_im.to_vec();
            // SAFETY: slices are valid; SimdMath preconditions hold.
            unsafe {
                M::complex_mac_accumulate(h_re, h_im, x_re, x_im, &mut simd_re, &mut simd_im)
            };
            for i in 0..len {
                assert!(
                    (simd_re[i] - expected_re[i]).abs() < 1e-6,
                    "{} accumulate re[{}] len={}: simd={}, ref={}",
                    label,
                    i,
                    len,
                    simd_re[i],
                    expected_re[i]
                );
                assert!(
                    (simd_im[i] - expected_im[i]).abs() < 1e-6,
                    "{} accumulate im[{}] len={}: simd={}, ref={}",
                    label,
                    i,
                    len,
                    simd_im[i],
                    expected_im[i]
                );
            }
        }

        test_simd::<Avx2Math>(
            &h_re, &h_im, &x_re, &x_im, &init_re, &init_im, &scalar_re, &scalar_im, len, "AVX2",
        );
        #[cfg(nam_avx512)]
        // complex_mac_accumulate delegates to the AVX2 routine (no AVX-512
        // encoding); still gate on the full matrix for consistency with the
        // rest of the Avx512Math suite — a partial subset must skip, not run.
        if has_full_avx512() {
            test_simd::<Avx512Math>(
                &h_re, &h_im, &x_re, &x_im, &init_re, &init_im, &scalar_re, &scalar_im, len,
                "AVX-512",
            );
        }
    }
}

#[test]
fn test_wavenet_tanh_fast_kernels_parity() {
    use crate::math::activations::scalar_pade_tanh;

    fn check_backend<M: SimdMath>(sizes: &[usize]) {
        for &len in sizes {
            let init_block: Vec<f32> = (0..len).map(|i| ((i as f32 * 0.17).sin()) * 3.5).collect();
            let init_head: Vec<f32> = (0..len).map(|i| (i as f32 * 0.23).cos()).collect();
            let seed: Vec<f32> = (0..len).map(|i| (i as f32 * 0.41).sin()).collect();

            // 1. tanh_and_accumulate_block_fast
            let mut head_acc = init_head.clone();
            let mut block_acc = init_block.clone();
            // SAFETY: slices have equal length `len` and `M` matches dispatched ISA.
            unsafe { M::tanh_and_accumulate_block_fast(&mut head_acc, &mut block_acc) };
            for i in 0..len {
                let t = scalar_pade_tanh(init_block[i]);
                assert!((block_acc[i] - t).abs() < 1e-5, "acc block mismatch at {i}");
                assert!(
                    (head_acc[i] - (init_head[i] + t)).abs() < 1e-5,
                    "acc head mismatch at {i}"
                );
            }

            // 2. tanh_and_overwrite_block_fast
            let mut head_ow = vec![-999.0; len];
            let mut block_ow = init_block.clone();
            // SAFETY: slices have equal length `len` and `M` matches dispatched ISA.
            unsafe { M::tanh_and_overwrite_block_fast(&mut head_ow, &mut block_ow) };
            for i in 0..len {
                let t = scalar_pade_tanh(init_block[i]);
                assert!((block_ow[i] - t).abs() < 1e-5, "ow block mismatch at {i}");
                assert!((head_ow[i] - t).abs() < 1e-5, "ow head mismatch at {i}");
            }

            // 3. tanh_and_accumulate_with_seed_fast
            let mut head_seed = vec![-999.0; len];
            let mut block_seed = init_block.clone();
            // SAFETY: slices have equal length `len` and `M` matches dispatched ISA.
            unsafe {
                M::tanh_and_accumulate_with_seed_fast(&mut head_seed, &mut block_seed, &seed)
            };
            for i in 0..len {
                let t = scalar_pade_tanh(init_block[i]);
                assert!(
                    (block_seed[i] - t).abs() < 1e-5,
                    "seed block mismatch at {i}"
                );
                assert!(
                    (head_seed[i] - (seed[i] + t)).abs() < 1e-5,
                    "seed head mismatch at {i}"
                );
            }
        }
    }

    let sizes = [0, 1, 3, 7, 8, 9, 15, 16, 17, 24, 31, 64];
    check_backend::<Avx2Math>(&sizes);
    #[cfg(nam_avx512)]
    if has_full_avx512() {
        check_backend::<Avx512Math>(&sizes);
    }
}

mod huge_alloc_tests {
    use crate::math::common::huge_alloc::{
        HugePageStatus, HugePageVec, allocate_huge_pages, deallocate_huge,
    };

    #[test]
    fn test_allocate_small_uses_heap() {
        let result = allocate_huge_pages(1024);
        assert!(result.is_ok());
        let (ptr, info, status) = result.unwrap();
        assert_eq!(status, HugePageStatus::Heap);
        assert!(!ptr.is_null());
        // SAFETY: ptr is validly allocated via allocate_huge_pages above, and layout matches.
        unsafe { deallocate_huge(ptr, info, 1024) };
    }

    #[test]
    fn test_allocate_large_falls_back_gracefully() {
        let size = 2 * 1024 * 1024;
        let result = allocate_huge_pages(size);
        assert!(result.is_ok());
        let (ptr, info, _status) = result.unwrap();
        assert!(!ptr.is_null());
        // SAFETY: ptr is validly allocated via allocate_huge_pages above, and layout matches size.
        unsafe {
            std::ptr::write(ptr, 0x42u8);
            assert_eq!(std::ptr::read(ptr), 0x42u8);
            deallocate_huge(ptr, info, size);
        }
    }

    #[test]
    fn test_huge_page_vec_fallback() {
        let len = 3 * 1024 * 1024 / 4;
        let result = HugePageVec::<f32>::new(len, 0.0);
        assert!(result.is_ok());
        let (vec, status) = result.unwrap();
        assert_eq!(vec.len(), len);
        for &val in vec.iter() {
            assert_eq!(val, 0.0);
        }
        let _ = status;
        drop(vec);
    }

    #[test]
    fn test_huge_page_vec_with_capacity() {
        let result = HugePageVec::<f32>::with_capacity(128);
        assert!(result.is_ok());
        let (vec, _status) = result.unwrap();
        assert_eq!(vec.len(), 0);
        assert_eq!(vec.capacity(), 128);
        assert!(vec.is_empty());
    }

    #[test]
    fn test_huge_page_vec_with_capacity_zero_len_no_leak_r15() {
        // Finding R-15: with_capacity must allocate with recorded cap,
        // and Drop must release the mapped memory even when len == 0.
        let result = HugePageVec::<f32>::with_capacity(1024);
        assert!(result.is_ok());
        let (vec, _status) = result.unwrap();
        assert_eq!(vec.len(), 0);
        assert_eq!(vec.capacity(), 1024);
        assert!(vec.is_empty());
        // Dropping with len == 0 must deallocate cleanly without leaking memory or file mappings
        drop(vec);

        // Also test with capacity == 0
        let (v_zero, _status) = HugePageVec::<f32>::with_capacity(0).unwrap();
        assert_eq!(v_zero.len(), 0);
        assert_eq!(v_zero.capacity(), 0);
        assert!(v_zero.is_empty());
        drop(v_zero);

        // Also test with new() confirming cap == len
        let (v_new, _status) = HugePageVec::<f32>::new(1024, 0.5).unwrap();
        assert_eq!(v_new.len(), 1024);
        assert_eq!(v_new.capacity(), 1024);
        assert!(!v_new.is_empty());
        assert_eq!(v_new[0], 0.5);
        assert_eq!(v_new[1023], 0.5);
        drop(v_new);

        // Large allocation (≥ 1 MiB) hitting mmap/THP path, dropped with len == 0
        let large_cap = 2 * 1024 * 1024 / std::mem::size_of::<f32>();
        let (v_large, _status) = HugePageVec::<f32>::with_capacity(large_cap).unwrap();
        assert_eq!(v_large.len(), 0);
        assert_eq!(v_large.capacity(), large_cap);
        drop(v_large);
    }

    #[test]
    fn test_huge_page_vec_overflow_protection_r1() {
        use crate::common::diagnostics::NamErrorCode;
        use crate::math::common::huge_alloc::align_up;

        // align_up boundary and overflow checks
        assert_eq!(align_up(0, 4096), Some(0));
        assert_eq!(align_up(1, 4096), Some(4096));
        assert_eq!(align_up(4096, 4096), Some(4096));
        assert_eq!(align_up(4097, 4096), Some(8192));
        assert_eq!(align_up(usize::MAX, 4096), None);
        assert_eq!(align_up(usize::MAX - 10, 4096), None);
        assert_eq!(align_up(100, 0), None);

        // HugePageVec::with_capacity(usize::MAX) returns Err(OutOfMemory) without allocating
        let cap_max = HugePageVec::<f32>::with_capacity(usize::MAX);
        assert_eq!(cap_max.err(), Some(NamErrorCode::OutOfMemory));

        // Multiplication overflow with size_of::<f32>() == 4
        let cap_half_max = HugePageVec::<f32>::with_capacity(usize::MAX / 2);
        assert_eq!(cap_half_max.err(), Some(NamErrorCode::OutOfMemory));

        // Even with size_of::<u8>() == 1, alignment overflow in allocate_huge_pages triggers OutOfMemory
        let cap_u8_max = HugePageVec::<u8>::with_capacity(usize::MAX);
        assert_eq!(cap_u8_max.err(), Some(NamErrorCode::OutOfMemory));

        // HugePageVec::new(usize::MAX, 0.0) returns Err(OutOfMemory) without allocating
        let new_max = HugePageVec::<f32>::new(usize::MAX, 0.0);
        assert_eq!(new_max.err(), Some(NamErrorCode::OutOfMemory));

        let new_half_max = HugePageVec::<f32>::new(usize::MAX / 2, 0.0);
        assert_eq!(new_half_max.err(), Some(NamErrorCode::OutOfMemory));

        // allocate_huge_pages direct call with usize::MAX returns Err(OutOfMemory)
        let alloc_max = allocate_huge_pages(usize::MAX);
        assert_eq!(alloc_max.err(), Some(NamErrorCode::OutOfMemory));
    }

    #[test]
    fn test_huge_page_vec_alignment_invariants_r8() {
        #[repr(align(64))]
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Align64([u8; 64]);

        // Types with align <= 64 compile and instantiate cleanly
        let (v_u8, _status) = HugePageVec::<u8>::with_capacity(16).unwrap();
        assert_eq!(v_u8.len(), 0);

        let (v_f64, _status) = HugePageVec::<f64>::with_capacity(8).unwrap();
        assert_eq!(v_f64.len(), 0);

        let (v_a64, _status) = HugePageVec::<Align64>::new(2, Align64([0u8; 64])).unwrap();
        assert_eq!(v_a64.len(), 2);
        assert_eq!(v_a64.as_ptr() as usize % 64, 0);
    }

    #[test]
    fn test_huge_page_vec_status_matches_constructor_and_alloc_info_signature() {
        use crate::math::common::huge_alloc::AllocInfo;

        let info = AllocInfo::MmapAnon { size_bytes: 4096 };
        match info {
            AllocInfo::MmapAnon { size_bytes } => assert_eq!(size_bytes, 4096),
            _ => unreachable!(),
        }

        let large_cap = 2 * 1024 * 1024 / std::mem::size_of::<f32>();
        let (vec, status) = HugePageVec::<f32>::with_capacity(large_cap).unwrap();
        assert_eq!(vec.huge_page_status(), status);
    }
}
