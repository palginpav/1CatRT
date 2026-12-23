// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::super::host_kv_slab::should_clear_gdn_buf_on_evict;
use super::resolve_spec_capture_widths;

#[test]
fn gdn_host_buf_cleared_only_when_l2_slot_reassigned_to_different_hash() {
    assert!(!should_clear_gdn_buf_on_evict(None, 0xAAAA));
    assert!(!should_clear_gdn_buf_on_evict(Some(0xAAAA), 0xAAAA));
    assert!(should_clear_gdn_buf_on_evict(Some(0xAAAA), 0xBBBB));
}

#[test]
fn resolve_spec_capture_widths_respects_track_a_and_sanitizes_track_b() {
    let f = resolve_spec_capture_widths;
    assert!(f(0, true, vec![7, 3, 1]).is_empty());
    assert_eq!(f(7, false, vec![7, 3, 1]), [7]);
    assert_eq!(f(7, true, vec![1, 7, 3, 3, 0, 9]), [7, 3, 1]);
    assert_eq!(f(4, true, vec![]), [4]);
}
