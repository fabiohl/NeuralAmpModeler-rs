// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::AlignedVec;
use crate::common::diagnostics::NamErrorCode;

#[test]
fn aligned_from_vec_empty_is_safe() {
    let v: Vec<f32> = Vec::new();
    let aligned = AlignedVec::from_vec(v).unwrap();
    assert!(aligned.is_empty());
    assert_eq!(aligned.len(), 0);
    assert_eq!(aligned.cap(), 0);
}

#[test]
fn aligned_empty_and_default_are_safe() {
    let empty: AlignedVec<f32> = AlignedVec::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.cap(), 0);

    let default_vec: AlignedVec<f32> = AlignedVec::default();
    assert!(default_vec.is_empty());
    assert_eq!(default_vec.len(), 0);
    assert_eq!(default_vec.cap(), 0);
}

#[test]
fn aligned_from_vec_preserves_data() {
    let v = vec![1.0f32, 2.0, 3.0];
    let aligned = AlignedVec::from_vec(v).unwrap();
    assert_eq!(aligned.len(), 3);
    assert_eq!(aligned.cap(), 3);
    assert_eq!(aligned[0], 1.0);
    assert_eq!(aligned[1], 2.0);
    assert_eq!(aligned[2], 3.0);
}

#[test]
fn aligned_from_vec_empty_capacity_zero() {
    let v: Vec<f64> = Vec::new();
    let aligned = AlignedVec::from_vec(v).unwrap();
    assert!(aligned.is_empty());
    assert_eq!(aligned.len(), 0);
    assert_eq!(aligned.cap(), 0);
}

#[test]
fn with_capacity_sets_cap() {
    let v = AlignedVec::<f32>::with_capacity(100).unwrap();
    assert_eq!(v.len(), 0);
    assert_eq!(v.cap(), 100);
    assert!(v.is_empty());
}

#[test]
fn with_capacity_zero() {
    let v = AlignedVec::<f32>::with_capacity(0).unwrap();
    assert_eq!(v.len(), 0);
    assert_eq!(v.cap(), 0);
    assert!(v.is_empty());
}

#[test]
fn drop_excess_capacity_leak_free() {
    {
        let _v = AlignedVec::<f32>::with_capacity(1024).unwrap();
    }
}

#[test]
fn new_sets_len_eq_cap() {
    let v = AlignedVec::new(64, 0.0f32).unwrap();
    assert_eq!(v.len(), 64);
    assert_eq!(v.cap(), 64);
    assert_eq!(v[0], 0.0);
    assert_eq!(v[63], 0.0);
}

#[test]
fn clone_preserves_len_cap() {
    let original = AlignedVec::new(42, 1.0f64).unwrap();
    let cloned = original.clone();
    assert_eq!(cloned.len(), 42);
    assert_eq!(cloned.cap(), 42);
    assert_eq!(cloned[0], 1.0);
    assert_eq!(cloned[41], 1.0);
}

#[test]
fn resize_grows_cap_and_len() {
    let mut v = AlignedVec::new(2, 0.0f32).unwrap();
    assert_eq!(v.len(), 2);
    assert_eq!(v.cap(), 2);
    v.resize(8, 1.0f32).unwrap();
    assert_eq!(v.len(), 8);
    assert_eq!(v.cap(), 8);
    assert_eq!(v[0], 0.0);
    assert_eq!(v[7], 1.0);
}

#[test]
fn resize_noop_preserves_dimensions() {
    let mut v = AlignedVec::new(8, 0.0f32).unwrap();
    v.resize(4, 1.0f32).unwrap();
    assert_eq!(v.len(), 8);
    assert_eq!(v.cap(), 8);
}

#[test]
fn alignment_is_64_bytes() {
    let v = AlignedVec::<f32>::new(1, 0.0f32).unwrap();
    assert_eq!(
        v.as_ptr() as usize % AlignedVec::<f32>::ALIGN,
        0,
        "pointer must be 64-byte aligned"
    );
}

#[test]
fn new_alloc_oom_on_layout_overflow() {
    let result = AlignedVec::<f32>::new(isize::MAX as usize, 0.0f32);
    assert!(result.is_err());
    assert_eq!(result.unwrap_err(), NamErrorCode::OutOfMemory);
}

#[test]
fn with_capacity_oom_on_layout_overflow() {
    let result = AlignedVec::<f32>::with_capacity(isize::MAX as usize);
    assert!(result.is_err());
    assert_eq!(result.unwrap_err(), NamErrorCode::OutOfMemory);
}

#[test]
fn test_aligned_vec_alignment_invariants_r8() {
    #[repr(align(64))]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Align64([u8; 64]);

    // SAFETY: Align64 is a byte array where all-zero bit pattern represents a valid zero state.
    unsafe impl super::Zeroable for Align64 {
        fn is_zero(&self) -> bool {
            self.0.iter().all(|&b| b == 0)
        }
    }

    // Types with align <= 64 compile and instantiate cleanly
    let v_u8 = AlignedVec::<u8>::with_capacity(16).unwrap();
    assert_eq!(v_u8.cap(), 16);

    let v_f64 = AlignedVec::<f64>::with_capacity(8).unwrap();
    assert_eq!(v_f64.cap(), 8);

    let v_a64 = AlignedVec::<Align64>::new(2, Align64([0u8; 64])).unwrap();
    assert_eq!(v_a64.len(), 2);
    assert_eq!(v_a64.as_ptr() as usize % 64, 0);

    let empty = AlignedVec::<Align64>::empty();
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.as_ptr() as usize % 64, 0);
}

#[test]
fn non_zst_overflow_and_resize_error_preserve_state() {
    assert_eq!(
        AlignedVec::<u8>::with_capacity(isize::MAX as usize).unwrap_err(),
        NamErrorCode::OutOfMemory
    );
    assert_eq!(
        AlignedVec::<f32>::with_capacity((isize::MAX as usize / 4) + 1).unwrap_err(),
        NamErrorCode::OutOfMemory
    );

    let mut v = AlignedVec::from_vec(vec![1.5f32, 2.5, 3.5]).unwrap();
    assert_eq!(
        v.resize((isize::MAX as usize / 4) + 1, 0.0f32).unwrap_err(),
        NamErrorCode::OutOfMemory
    );
    assert_eq!(v.len(), 3);
    assert_eq!(v.cap(), 3);
    assert_eq!(&*v, &[1.5, 2.5, 3.5]);
}

#[test]
fn non_zst_resize_from_zero_len_with_nonzero_default() {
    let mut v = AlignedVec::<f32>::with_capacity(2).unwrap();
    assert_eq!(v.len(), 0);
    assert_eq!(v.cap(), 2);
    v.resize(4, 7.0f32).unwrap();
    assert_eq!(v.len(), 4);
    assert_eq!(v.cap(), 4);
    assert_eq!(&*v, &[7.0, 7.0, 7.0, 7.0]);
    assert_eq!(v.as_ptr() as usize % AlignedVec::<f32>::ALIGN, 0);
}

#[test]
fn zst_empty_and_default_are_aligned_and_drop_safely() {
    let empty: AlignedVec<()> = AlignedVec::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.cap(), 0);
    assert_eq!(empty.memory_bytes(), 0);
    assert_eq!(empty.as_ptr() as usize % AlignedVec::<()>::ALIGN, 0);
    assert_eq!(&*empty, &[]);

    let default_vec: AlignedVec<()> = AlignedVec::default();
    assert!(default_vec.is_empty());
    assert_eq!(default_vec.cap(), 0);
    assert_eq!(default_vec.memory_bytes(), 0);
    assert_eq!(default_vec.as_ptr() as usize % AlignedVec::<()>::ALIGN, 0);

    let from_empty: AlignedVec<()> = AlignedVec::from_vec(Vec::new()).unwrap();
    assert!(from_empty.is_empty());
    assert_eq!(from_empty.cap(), 0);
    assert_eq!(from_empty.memory_bytes(), 0);
}

#[test]
fn zst_with_capacity_positive_and_drop_are_safe() {
    let v = AlignedVec::<()>::with_capacity(1).unwrap();
    assert_eq!(v.len(), 0);
    assert_eq!(v.cap(), 1);
    assert!(v.is_empty());
    assert_eq!(v.memory_bytes(), 0);
    assert_eq!(v.as_ptr() as usize % AlignedVec::<()>::ALIGN, 0);
    assert_eq!(&*v, &[]);
    drop(v);

    let v_large = AlignedVec::<()>::with_capacity(1024).unwrap();
    assert_eq!(v_large.len(), 0);
    assert_eq!(v_large.cap(), 1024);
    assert_eq!(v_large.memory_bytes(), 0);
    assert_eq!(v_large.as_ptr() as usize % AlignedVec::<()>::ALIGN, 0);
    drop(v_large);

    let v_max = AlignedVec::<()>::with_capacity(usize::MAX).unwrap();
    assert_eq!(v_max.len(), 0);
    assert_eq!(v_max.cap(), usize::MAX);
    assert_eq!(v_max.memory_bytes(), 0);
    assert_eq!(v_max.as_ptr() as usize % AlignedVec::<()>::ALIGN, 0);
}

#[test]
fn zst_from_vec_views_clone_and_drop_are_safe() {
    let mut v = AlignedVec::from_vec(vec![(), (), ()]).unwrap();
    assert_eq!(v.len(), 3);
    assert_eq!(v.cap(), 3);
    assert!(!v.is_empty());
    assert_eq!(v.memory_bytes(), 0);
    assert_eq!(v.as_ptr() as usize % AlignedVec::<()>::ALIGN, 0);
    assert_eq!(&*v, &[(), (), ()]);
    {
        let s: &mut [()] = &mut v;
        assert_eq!(s.len(), 3);
        s[1] = ();
    }
    let cloned = v.clone();
    assert_eq!(cloned.len(), 3);
    assert_eq!(cloned.cap(), 3);
    assert_eq!(cloned.memory_bytes(), 0);
    assert_eq!(cloned.as_ptr() as usize % AlignedVec::<()>::ALIGN, 0);
    assert_eq!(&*cloned, &[(), (), ()]);
    drop(cloned);
    drop(v);
}

#[test]
fn zst_new_resize_and_max_len_with_nonzero_zeroable_are_safe() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct NonZeroZst;

    // SAFETY: NonZeroZst is a zero-sized unit struct with a single valid value.
    // Returning false exercises the non-zero default path without looping over len.
    unsafe impl super::Zeroable for NonZeroZst {
        fn is_zero(&self) -> bool {
            false
        }
    }

    let mut v = AlignedVec::new(2, NonZeroZst).unwrap();
    assert_eq!(v.len(), 2);
    assert_eq!(v.cap(), 2);
    assert_eq!(v.memory_bytes(), 0);
    assert_eq!(v.as_ptr() as usize % AlignedVec::<NonZeroZst>::ALIGN, 0);
    assert_eq!(&*v, &[NonZeroZst, NonZeroZst]);

    // No-op resize
    v.resize(1, NonZeroZst).unwrap();
    assert_eq!(v.len(), 2);
    assert_eq!(v.cap(), 2);

    // Grow beyond capacity
    v.resize(5, NonZeroZst).unwrap();
    assert_eq!(v.len(), 5);
    assert_eq!(v.cap(), 5);
    assert_eq!(&*v, &[NonZeroZst; 5]);

    // Grow within pre-reserved capacity keeps existing cap
    let mut pre = AlignedVec::<NonZeroZst>::with_capacity(10).unwrap();
    pre.resize(4, NonZeroZst).unwrap();
    assert_eq!(pre.len(), 4);
    assert_eq!(pre.cap(), 10);
    assert_eq!(&*pre, &[NonZeroZst; 4]);

    // Full usize::MAX length must complete in O(1) without overflow or UB
    let mut max_v = AlignedVec::new(usize::MAX, NonZeroZst).unwrap();
    assert_eq!(max_v.len(), usize::MAX);
    assert_eq!(max_v.cap(), usize::MAX);
    assert_eq!(max_v.memory_bytes(), 0);
    assert_eq!(max_v.as_ptr() as usize % AlignedVec::<NonZeroZst>::ALIGN, 0);
    let s: &[NonZeroZst] = &max_v;
    assert_eq!(s.len(), usize::MAX);
    let sm: &mut [NonZeroZst] = &mut max_v;
    assert_eq!(sm.len(), usize::MAX);
    assert_eq!(max_v[0], NonZeroZst);
    assert_eq!(max_v.get(usize::MAX), None);
    let max_clone = max_v.clone();
    assert_eq!(max_clone.len(), usize::MAX);
    assert_eq!(max_clone.cap(), usize::MAX);
}

#[test]
fn zst_aligned_64_preserves_alignment() {
    #[repr(align(64))]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Align64Zst;

    // SAFETY: Align64Zst is a zero-sized unit struct with a single valid value.
    unsafe impl super::Zeroable for Align64Zst {
        fn is_zero(&self) -> bool {
            true
        }
    }

    assert_eq!(std::mem::size_of::<Align64Zst>(), 0);
    assert_eq!(std::mem::align_of::<Align64Zst>(), 64);

    let mut v = AlignedVec::new(3, Align64Zst).unwrap();
    assert_eq!(v.len(), 3);
    assert_eq!(v.cap(), 3);
    assert_eq!(v.memory_bytes(), 0);
    assert_eq!(v.as_ptr() as usize % 64, 0);
    let sm: &mut [Align64Zst] = &mut v;
    assert_eq!(sm.as_mut_ptr() as usize % 64, 0);
    v.resize(6, Align64Zst).unwrap();
    assert_eq!(v.len(), 6);
    assert_eq!(v.cap(), 6);
    assert_eq!(v.as_ptr() as usize % 64, 0);
    let from_v = AlignedVec::from_vec(vec![Align64Zst; 4]).unwrap();
    assert_eq!(from_v.len(), 4);
    assert_eq!(from_v.as_ptr() as usize % 64, 0);
}
