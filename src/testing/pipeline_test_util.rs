// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Pipeline test infrastructure: allocation counting and tracking guards shared by pipeline tests.

/// Shared test infrastructure (allocators, guards) for pipeline tests.
pub mod infra {
    #[cfg(test)]
    pub use crate::common::alloc_audit::CountingAllocator;

    #[cfg(any(test, feature = "heap-audit"))]
    #[cfg_attr(docsrs, doc(cfg(feature = "heap-audit")))]
    pub use crate::common::alloc_audit::{TrackingGuard, get_alloc_count};

    #[cfg(not(any(test, feature = "heap-audit")))]
    /// No-op tracking guard fallback when `heap-audit` is disabled.
    pub struct TrackingGuard;

    #[cfg(not(any(test, feature = "heap-audit")))]
    impl TrackingGuard {
        /// Creates a no-op guard.
        pub fn new() -> Self {
            Self
        }
    }

    #[cfg(not(any(test, feature = "heap-audit")))]
    impl Default for TrackingGuard {
        fn default() -> Self {
            Self::new()
        }
    }

    #[cfg(not(any(test, feature = "heap-audit")))]
    /// Returns 0 when `heap-audit` is disabled.
    pub fn get_alloc_count() -> usize {
        0
    }
}
