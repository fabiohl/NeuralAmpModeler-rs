// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
// SAFETY: Low-level mmap/munmap/madvise syscalls with size/alignment validation.

//! Huge Page-aware memory allocation for large, RT-critical buffers.
//!
//! TLB (Translation Lookaside Buffer) misses in the DSP hot-path cost ~100 cycles.
//! Standard 4 KB pages cause ~20 TLB entries for an 80 KB weight buffer;
//! a single 2 MB huge page covers the entire buffer with 1 TLB entry.
//!
//! # Strategy (best-effort, zero regression risk)
//! 1. `mmap(MAP_HUGETLB | MAP_HUGE_2MB)` — explicit huge pages (requires admin setup).
//! 2. `mmap(MAP_ANONYMOUS | MAP_PRIVATE)` + `madvise(MADV_HUGEPAGE)` + `madvise(MADV_COLLAPSE)` — synchronous THP.
//! 3. `std::alloc::alloc` — fallback (existing behaviour).
//!
//! Callers must use the returned `AllocInfo` to choose the correct deallocation path.

use std::alloc::{Layout, alloc, dealloc};
use std::ptr::NonNull;

use crate::common::diagnostics::NamErrorCode;

/// Tracks which allocation strategy was used, to pick the right deallocation path.
///
/// Internal allocation metadata kept public until the next major release for
/// SemVer compatibility; callers should treat variants as opaque and pass the
/// value back to [`deallocate_huge`] unchanged.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocInfo {
    /// Standard global-allocator allocation (`std::alloc::dealloc`).
    Heap,
    /// Anonymous `mmap`: deallocate via `munmap(ptr, size_bytes)`.
    MmapAnon {
        /// The exact byte size passed to mmap (page-aligned).
        size_bytes: usize,
    },
    /// Explicit 2 MB huge-page `mmap`: deallocate via `munmap(ptr, size_bytes)`.
    HugeTlb2M {
        /// The exact byte size passed to mmap (2 MB-aligned).
        size_bytes: usize,
    },
}

/// Result of a huge-page allocation attempt.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HugePageStatus {
    /// Explicit 2 MB huge pages via MAP_HUGETLB succeeded.
    Explicit2MB,
    /// Transparent huge pages via madvise(MADV_HUGEPAGE) + MADV_COLLAPSE on anonymous mmap.
    Transparent,
    /// Fallback to standard heap allocation (global allocator).
    Heap,
}

/// Minimum allocation size (in bytes) that triggers a huge-page attempt.
/// Below this threshold, standard `alloc` is used directly (no syscall overhead).
pub const HUGE_PAGE_THRESHOLD: usize = 1 << 20; // 1 MiB

/// Base page size of the running kernel: 4 KiB on x86_64, 4/16/64 KiB on
/// aarch64 Linux depending on the kernel build.
#[cfg(target_os = "linux")]
fn system_page_size() -> usize {
    // SAFETY: `sysconf` is a side-effect-free POSIX configuration query.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page > 0 { page as usize } else { 4096 }
}

/// Explicit huge page size requested (2 MiB: the PMD size with 4 KiB pages, a
/// contiguous-PTE hugetlb size on 64 KiB-page arm64). Must divide evenly into
/// the allocation size.
pub const HUGE_PAGE_2M: usize = 2 * 1024 * 1024;

/// Rounds `size` up to the next multiple of `alignment`.
///
/// Returns `None` if `alignment` is zero or if rounding up causes arithmetic overflow.
#[cfg(any(target_os = "linux", test))]
pub(crate) const fn align_up(size: usize, alignment: usize) -> Option<usize> {
    let mask = match alignment.checked_sub(1) {
        Some(m) => m,
        None => return None,
    };
    let sum = match size.checked_add(mask) {
        Some(s) => s,
        None => return None,
    };
    Some(sum & !mask)
}

/// Attempts to allocate `size_bytes` with huge-page preference.
///
/// # Returns
/// `Ok((ptr, AllocInfo, HugePageStatus))` — the caller must use `AllocInfo` to
/// select the correct deallocation path.
///
/// # Errors
/// Returns `NamErrorCode::OutOfMemory` if the layout could not be constructed
/// (size overflows `isize::MAX`) or if the global allocator is exhausted.
///
/// # Safety
/// The caller must eventually deallocate using `deallocate_huge()` with the matching `AllocInfo`.
/// The returned pointer is guaranteed to be at least 64-byte aligned for AVX-512.
pub(crate) fn allocate_huge_pages(
    size_bytes: usize,
) -> Result<(*mut u8, AllocInfo, HugePageStatus), NamErrorCode> {
    if size_bytes == 0 {
        return Ok((
            NonNull::dangling().as_ptr(),
            AllocInfo::Heap,
            HugePageStatus::Heap,
        ));
    }
    if size_bytes < HUGE_PAGE_THRESHOLD {
        let layout =
            Layout::from_size_align(size_bytes, 64).map_err(|_| NamErrorCode::OutOfMemory)?;
        // SAFETY: standard alloc with valid non-zero layout.
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            return Err(NamErrorCode::OutOfMemory);
        }
        return Ok((ptr, AllocInfo::Heap, HugePageStatus::Heap));
    }

    #[cfg(target_os = "linux")]
    {
        let huge_2m_size = align_up(size_bytes, HUGE_PAGE_2M).ok_or(NamErrorCode::OutOfMemory)?;

        // Strategy 1: explicit 2 MB huge pages via MAP_HUGETLB.
        // SAFETY: try_mmap_huge with validated size, no aliasing violations.
        let ptr = unsafe { try_mmap_huge(huge_2m_size, true) };

        if ptr != libc::MAP_FAILED {
            return Ok((
                ptr as *mut u8,
                AllocInfo::HugeTlb2M {
                    size_bytes: huge_2m_size,
                },
                HugePageStatus::Explicit2MB,
            ));
        }

        // Strategy 2: anonymous mmap + madvise(MADV_HUGEPAGE) + MADV_COLLAPSE for synchronous THP.
        let thp_size = align_up(size_bytes, system_page_size()).ok_or(NamErrorCode::OutOfMemory)?;
        // SAFETY: try_mmap_huge with validated size.
        let ptr = unsafe { try_mmap_huge(thp_size, false) };

        if ptr != libc::MAP_FAILED {
            // Hint the kernel to promote these pages to huge pages.
            // SAFETY: ptr and thp_size are valid from the successful mmap above.
            let _madvise_rc = unsafe { libc::madvise(ptr, thp_size, libc::MADV_HUGEPAGE) };
            // Synchronous collapse (Linux 6.1+). Mandatory: no kernel-version fallback checks.
            // SAFETY: ptr and thp_size are valid from the successful mmap above.
            let collapse_rc = unsafe { libc::madvise(ptr, thp_size, libc::MADV_COLLAPSE) };
            let status = if collapse_rc == 0 {
                HugePageStatus::Transparent
            } else {
                HugePageStatus::Heap
            };

            return Ok((
                ptr as *mut u8,
                AllocInfo::MmapAnon {
                    size_bytes: thp_size,
                },
                status,
            ));
        }
    }

    // Strategy 3: fallback to standard allocator (and direct path on macOS/Windows,
    // preserving CountingAllocator visibility on macOS and avoiding SeLockMemoryPrivilege
    // requirements for MEM_LARGE_PAGES on Windows).
    let layout = Layout::from_size_align(size_bytes, 64).map_err(|_| NamErrorCode::OutOfMemory)?;
    // SAFETY: standard alloc with valid layout.
    let ptr = unsafe { alloc(layout) };
    if ptr.is_null() {
        return Err(NamErrorCode::OutOfMemory);
    }
    Ok((ptr, AllocInfo::Heap, HugePageStatus::Heap))
}

/// Deallocates memory previously obtained from `allocate_huge_pages()`.
///
/// Internal helper kept public until the next major release for SemVer
/// compatibility.
///
/// # Safety
/// - `ptr` must have been returned by `allocate_huge_pages()`.
/// - `info` must be the exact `AllocInfo` returned by that call.
/// - `size_bytes` must be the original request size (un-rounded) for Heap deallocs;
///   for mmap-based deallocs, the alloc info already stores the correct size.
#[doc(hidden)]
pub unsafe fn deallocate_huge(ptr: *mut u8, info: AllocInfo, size_bytes: usize) {
    match info {
        AllocInfo::Heap => {
            if size_bytes == 0 {
                return;
            }
            // Layout construction cannot fail here: size_bytes was validated
            // during allocation when the same size+align produced a valid layout.
            if let Ok(layout) = Layout::from_size_align(size_bytes, 64) {
                // SAFETY: ptr and layout match the original allocation.
                unsafe { dealloc(ptr, layout) };
            }
        }
        AllocInfo::MmapAnon {
            size_bytes: mmap_size,
        }
        | AllocInfo::HugeTlb2M {
            size_bytes: mmap_size,
        } => {
            #[cfg(unix)]
            // SAFETY: ptr and mmap_size match the original mmap.
            unsafe {
                libc::munmap(ptr as *mut libc::c_void, mmap_size)
            };
            #[cfg(not(unix))]
            let _ = (ptr, mmap_size);
        }
    }
}

/// Anonymous `mmap` with optional Linux huge-page flags (`MAP_HUGETLB | MAP_HUGE_2MB`).
///
/// Uses `PROT_READ | PROT_WRITE` and `MAP_PRIVATE | MAP_ANONYMOUS`.
/// Returns `MAP_FAILED` on failure (caller checks against `libc::MAP_FAILED`).
#[cfg(target_os = "linux")]
unsafe fn try_mmap_huge(len: usize, use_huge: bool) -> *mut libc::c_void {
    let mut flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    if use_huge {
        flags |= libc::MAP_HUGETLB | libc::MAP_HUGE_2MB;
    }

    // SAFETY: caller guarantees `len` is valid and non-zero for an anonymous mapping.
    unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            flags,
            -1,
            0,
        )
    }
}

// ── HugePageVec: AlignedVec-like wrapper with huge-page deallocation ──────

use std::ops::{Deref, DerefMut};

/// A 64-byte aligned buffer backed by huge-page allocation (best-effort).
///
/// Unlike `AlignedVec`, this type carries the deallocation metadata (mmap size)
/// and is intended for allocations ≥ 1 MiB where TLB pressure matters.
///
/// `T: Copy` is a design invariant: like `AlignedVec`, this container
/// deallocates its raw block in `Drop` **without** running per-element
/// destructors, so non-`Copy` element types (which may carry `Drop` glue) are
/// rejected at compile time.
///
/// Layout: pointer + length + capacity + alloc_info. Only used for
/// large allocations where the metadata overhead is negligible.
#[derive(Debug)]
pub struct HugePageVec<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    alloc_info: AllocInfo,
    huge_page_status: HugePageStatus,
}

/// Returns a non-null, 64-byte-aligned dangling pointer with no provenance for
/// empty and ZST `HugePageVec` allocations.
///
/// Using `without_provenance_mut(64)` avoids forming `&mut [T]` over an
/// immutable `static` (strict provenance / Miri sound for zero-byte accesses)
/// while keeping `as_ptr() % HugePageVec::ALIGN == 0`.
#[inline(always)]
fn aligned_dangling<T: Copy>() -> NonNull<T> {
    let raw = core::ptr::without_provenance_mut::<T>(HugePageVec::<T>::ALIGN);
    // SAFETY: `HugePageVec::ALIGN` (64) is non-zero.
    unsafe { NonNull::new_unchecked(raw) }
}

impl<T: Copy> HugePageVec<T> {
    /// The default guaranteed alignment (64 bytes).
    pub const ALIGN: usize = 64;

    /// Creates a new huge-page-backed buffer filled with `default`.
    ///
    /// For zero-sized `T`, no allocation is performed, `capacity()` is
    /// `usize::MAX`, `len()` is `len`, and `as_ptr()` remains 64-byte aligned.
    ///
    /// # Errors
    /// Returns `NamErrorCode::OutOfMemory` if allocation fails or if capacity
    /// calculation overflows.
    pub fn new(len: usize, default: T) -> Result<(Self, HugePageStatus), NamErrorCode> {
        const {
            assert!(
                std::mem::align_of::<T>() <= Self::ALIGN,
                "HugePageVec element alignment must not exceed 64 bytes"
            );
        };
        if std::mem::size_of::<T>() == 0 {
            return Ok((
                Self {
                    ptr: aligned_dangling::<T>(),
                    len,
                    cap: usize::MAX,
                    alloc_info: AllocInfo::Heap,
                    huge_page_status: HugePageStatus::Heap,
                },
                HugePageStatus::Heap,
            ));
        }
        let (mut vec, status) = Self::with_capacity(len)?;
        #[cfg(debug_assertions)]
        {
            let capacity = len;
            let size_bytes = match vec.alloc_info {
                AllocInfo::Heap => capacity * std::mem::size_of::<T>(),
                AllocInfo::MmapAnon { size_bytes } | AllocInfo::HugeTlb2M { size_bytes } => {
                    size_bytes
                }
            };
            debug_assert!(size_bytes >= capacity * std::mem::size_of::<T>());
        }
        // SAFETY: vec.ptr is non-null with capacity ≥ len (from with_capacity).
        // `T: Copy` (struct bound) makes each `ptr.write(default)` a bitwise copy
        // of a valid value; no drop glue is involved.
        unsafe {
            for i in 0..len {
                vec.ptr.as_ptr().add(i).write(default);
            }
        }
        vec.len = len;
        Ok((vec, status))
    }

    /// Reserves capacity with huge-page preference.
    ///
    /// # Errors
    /// Returns `NamErrorCode::OutOfMemory` if allocation fails or if capacity
    /// calculation overflows.
    pub fn with_capacity(capacity: usize) -> Result<(Self, HugePageStatus), NamErrorCode> {
        const {
            assert!(
                std::mem::align_of::<T>() <= Self::ALIGN,
                "HugePageVec element alignment must not exceed 64 bytes"
            );
        };
        if std::mem::size_of::<T>() == 0 {
            return Ok((
                Self {
                    ptr: aligned_dangling::<T>(),
                    len: 0,
                    cap: usize::MAX,
                    alloc_info: AllocInfo::Heap,
                    huge_page_status: HugePageStatus::Heap,
                },
                HugePageStatus::Heap,
            ));
        }
        if capacity == 0 {
            return Ok((
                Self {
                    ptr: aligned_dangling::<T>(),
                    len: 0,
                    cap: 0,
                    alloc_info: AllocInfo::Heap,
                    huge_page_status: HugePageStatus::Heap,
                },
                HugePageStatus::Heap,
            ));
        }
        let size_bytes = capacity
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(NamErrorCode::OutOfMemory)?;
        let (ptr, alloc_info, status) = allocate_huge_pages(size_bytes)?;
        debug_assert!(
            !ptr.is_null(),
            "allocate_huge_pages returned Ok with null pointer"
        );
        #[cfg(debug_assertions)]
        {
            let slice_ptr = std::ptr::slice_from_raw_parts(ptr as *const T, capacity);
            // SAFETY: `slice_ptr` is constructed from a valid allocated memory region of `capacity` elements.
            let (align, size) = unsafe {
                (
                    std::mem::align_of_val_raw(slice_ptr),
                    std::mem::size_of_val_raw(slice_ptr),
                )
            };
            debug_assert!(
                (ptr as usize).is_multiple_of(Self::ALIGN),
                "HugePageVec pointer {ptr:p} must be {}-byte aligned",
                Self::ALIGN
            );
            debug_assert!(
                align <= Self::ALIGN,
                "HugePageVec slice alignment {align} must not exceed Self::ALIGN ({})",
                Self::ALIGN
            );
            debug_assert_eq!(
                size, size_bytes,
                "HugePageVec raw slice size ({size}) does not match expected size_bytes ({size_bytes})"
            );
        }
        // SAFETY: `allocate_huge_pages()` returns `Err(OutOfMemory)` on null /
        // MAP_FAILED across all three allocation tiers (HugeTLB → THP →
        // std::alloc::alloc). Reaching this point guarantees `ptr` is non-null.
        let ptr_nn = unsafe { NonNull::new_unchecked(ptr as *mut T) };
        Ok((
            Self {
                ptr: ptr_nn,
                len: 0,
                cap: capacity,
                alloc_info,
                huge_page_status: status,
            },
            status,
        ))
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns the total capacity of the buffer in elements.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns true if empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the huge-page allocation status.
    pub fn huge_page_status(&self) -> HugePageStatus {
        self.huge_page_status
    }
}

impl<T: Copy> Deref for HugePageVec<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        // SAFETY: self.ptr is always non-null and 64-byte aligned (either from
        // `allocate_huge_pages` or `without_provenance_mut(Self::ALIGN)`).
        // Returning from `self.ptr` even when `len == 0` preserves the 64-byte
        // alignment invariant on `as_ptr()` for empty and ZST buffers.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> DerefMut for HugePageVec<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: Same invariants as Deref; for ZSTs or `len == 0`, the
        // dangling aligned pointer represents a valid zero-byte slice under
        // strict provenance and Miri.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> Drop for HugePageVec<T> {
    fn drop(&mut self) {
        if self.cap > 0 && std::mem::size_of::<T>() > 0 {
            // SAFETY: self.ptr was allocated via allocate_huge_pages (or the fallback heap
            // path) for self.cap elements, tracked by self.alloc_info. Deallocation uses
            // the full allocated capacity, preventing leaks when len == 0. Drop consumes self;
            // this is the final use of the pointer. No per-element destructors need to run:
            // `T: Copy` (struct bound, F-10) guarantees the elements carry no `Drop` glue.
            unsafe {
                deallocate_huge(
                    self.ptr.as_ptr() as *mut u8,
                    self.alloc_info,
                    self.cap.saturating_mul(std::mem::size_of::<T>()),
                );
            }
        }
    }
}

// SAFETY: HugePageVec owns its allocation exclusively (mmap/MAP_PRIVATE or heap with no
// external aliasing). Sending across threads is sound because the underlying memory is not
// shared with other HugePageVec instances, and T: Send ensures elements are thread-transferable.
unsafe impl<T: Copy + Send> Send for HugePageVec<T> {}
// SAFETY: T: Sync guarantees shared references to elements are sound across threads. The
// allocation is exclusively owned and accessed through Deref/DerefMut which enforce Rust's
// aliasing rules.
unsafe impl<T: Copy + Sync> Sync for HugePageVec<T> {}
