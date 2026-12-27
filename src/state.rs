use crate::math::{HmdMatrix34_t, SimdMath, Vec3};

pub const INVALID_DEVICE_INDEX: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hand {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandInput {
    pub pressed: bool,
    pub device_index: u32,
    pub pose_valid: bool,
    pub position_raw: Vec3,
}

impl HandInput {
    pub const UNPRESSED: Self = Self {
        pressed: false,
        device_index: INVALID_DEVICE_INDEX,
        pose_valid: false,
        position_raw: Vec3::ZERO,
    };

    #[inline]
    pub fn has_valid_pose(&self) -> bool {
        self.pose_valid && self.device_index != INVALID_DEVICE_INDEX && self.position_raw.is_finite()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputAction {
    DragLeft,
    DragRight,
    ResetY,
    ResetXz,
    ResetAll,
}

impl InputAction {
    pub const ALL: [Self; 5] = [
        Self::DragLeft,
        Self::DragRight,
        Self::ResetY,
        Self::ResetXz,
        Self::ResetAll,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetKind {
    Y,
    Xz,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputFrame {
    pub left: HandInput,
    pub right: HandInput,
    pub reset_y: bool,
    pub reset_xz: bool,
    pub reset_all: bool,
}

impl InputFrame {
    pub const IDLE: Self = Self {
        left: HandInput::UNPRESSED,
        right: HandInput::UNPRESSED,
        reset_y: false,
        reset_xz: false,
        reset_all: false,
    };

    #[inline]
    pub const fn hand(&self, hand: Hand) -> HandInput {
        match hand {
            Hand::Left => self.left,
            Hand::Right => self.right,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DragPhase {
    Idle,
    Dragging {
        hand: Hand,
        device_index: u32,
        c0: Vec3,
        last_raw: Vec3,
        m0: HmdMatrix34_t,
        last_m: HmdMatrix34_t,
        moved: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepAction {
    Idle,
    UpdatePlayspace(HmdMatrix34_t),
    CommitPlayspace(HmdMatrix34_t),
    ResetPlayspace(ResetKind),
    AbortDrag,
}

/// Deterministic zero-allocation 1:1 playspace drag state machine.
pub struct DragStateMachine {
    phase: DragPhase,
    left_latched_ignore: bool,
    right_latched_ignore: bool,
    reset_y_latched: bool,
    reset_xz_latched: bool,
    reset_all_latched: bool,
    suspended_hand: Option<Hand>,
    simd: SimdMath,
}

impl DragStateMachine {
    pub fn new() -> Self {
        Self::with_simd(SimdMath::new_detected())
    }

    pub const fn with_simd(simd: SimdMath) -> Self {
        Self {
            phase: DragPhase::Idle,
            left_latched_ignore: false,
            right_latched_ignore: false,
            reset_y_latched: false,
            reset_xz_latched: false,
            reset_all_latched: false,
            suspended_hand: None,
            simd,
        }
    }

    #[inline]
    pub const fn is_dragging(&self) -> bool {
        matches!(self.phase, DragPhase::Dragging { .. })
    }

    #[inline]
    pub const fn active_device_hint(&self) -> Option<(Hand, u32)> {
        match self.phase {
            DragPhase::Dragging {
                hand, device_index, ..
            } => Some((hand, device_index)),
            DragPhase::Idle => None,
        }
    }

    #[inline]
    pub const fn phase(&self) -> DragPhase {
        self.phase
    }

    #[inline]
    fn is_latched_ignore(&self, hand: Hand) -> bool {
        match hand {
            Hand::Left => self.left_latched_ignore,
            Hand::Right => self.right_latched_ignore,
        }
    }

    #[inline]
    fn set_latched_ignore(&mut self, hand: Hand, ignore: bool) {
        match hand {
            Hand::Left => self.left_latched_ignore = ignore,
            Hand::Right => self.right_latched_ignore = ignore,
        }
    }

    #[inline]
    fn other_hand(hand: Hand) -> Hand {
        match hand {
            Hand::Left => Hand::Right,
            Hand::Right => Hand::Left,
        }
    }

    pub fn step(&mut self, frame: InputFrame, current_working_m0: Option<HmdMatrix34_t>) -> StepAction {
        self.step_with(frame, || current_working_m0)
    }

    pub fn step_with<F>(&mut self, frame: InputFrame, get_m0: F) -> StepAction
    where
        F: FnOnce() -> Option<HmdMatrix34_t>,
    {
        if !frame.left.pressed {
            self.left_latched_ignore = false;
        }
        if !frame.right.pressed {
            self.right_latched_ignore = false;
        }
        if !frame.reset_y {
            self.reset_y_latched = false;
        }
        if !frame.reset_xz {
            self.reset_xz_latched = false;
        }
        if !frame.reset_all {
            self.reset_all_latched = false;
        }
        if let Some(sh) = self.suspended_hand {
            if !frame.hand(sh).pressed {
                self.suspended_hand = None;
            }
        }

        let trigger_reset = if frame.reset_all && !self.reset_all_latched {
            self.reset_all_latched = true;
            if frame.reset_xz {
                self.reset_xz_latched = true;
            }
            if frame.reset_y {
                self.reset_y_latched = true;
            }
            Some(ResetKind::All)
        } else if frame.reset_xz && !self.reset_xz_latched {
            self.reset_xz_latched = true;
            if frame.reset_y {
                self.reset_y_latched = true;
            }
            Some(ResetKind::Xz)
        } else if frame.reset_y && !self.reset_y_latched {
            self.reset_y_latched = true;
            Some(ResetKind::Y)
        } else {
            None
        };

        if let Some(kind) = trigger_reset {
            self.phase = DragPhase::Idle;
            self.suspended_hand = None;
            if frame.left.pressed {
                self.left_latched_ignore = true;
            }
            if frame.right.pressed {
                self.right_latched_ignore = true;
            }
            return StepAction::ResetPlayspace(kind);
        }

        match self.phase {
            DragPhase::Dragging {
                hand,
                device_index,
                c0,
                last_raw,
                m0,
                last_m,
                moved,
            } => {
                let other = Self::other_hand(hand);
                let other_input = frame.hand(other);
                if other_input.pressed && !self.is_latched_ignore(other) {
                    if other_input.has_valid_pose() {
                        // Cancel current hand's drag and seamlessly hand off to `other`
                        // anchored at `last_m` with zero position jump.
                        self.set_latched_ignore(hand, true);
                        self.suspended_hand = None;
                        self.phase = DragPhase::Dragging {
                            hand: other,
                            device_index: other_input.device_index,
                            c0: other_input.position_raw,
                            last_raw: other_input.position_raw,
                            m0: last_m,
                            last_m,
                            moved,
                        };
                        return StepAction::Idle;
                    }
                    // If `other` lacks valid tracking, latch it and keep the active drag stable.
                    self.set_latched_ignore(other, true);
                }

                let active = frame.hand(hand);
                if !active.pressed {
                    self.phase = DragPhase::Idle;
                    return if moved {
                        StepAction::CommitPlayspace(last_m)
                    } else {
                        StepAction::Idle
                    };
                }

                if !active.has_valid_pose() || active.device_index != device_index {
                    self.phase = DragPhase::Idle;
                    self.suspended_hand = Some(hand);
                    return StepAction::AbortDrag;
                }

                if active.position_raw == last_raw {
                    return StepAction::Idle;
                }

                let delta = self.simd.sub_vec3(active.position_raw, c0);
                // Ignore sub-2mm tremor before the drag actually starts so a quick tap
                // never attaches a live working-set preview to SteamVR.
                if !moved {
                    let delta_sq = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
                    if delta_sq < (0.002 * 0.002) {
                        return StepAction::Idle;
                    }
                }
                let m_new = self.simd.apply_raw_translation(&m0, delta);
                self.phase = DragPhase::Dragging {
                    hand,
                    device_index,
                    c0,
                    last_raw: active.position_raw,
                    m0,
                    last_m: m_new,
                    moved: true,
                };
                StepAction::UpdatePlayspace(m_new)
            }
            DragPhase::Idle => {
                let selected = if let Some(sh) = self.suspended_hand {
                    let other = Self::other_hand(sh);
                    if frame.hand(other).pressed {
                        self.set_latched_ignore(other, true);
                    }
                    Some(sh)
                } else {
                    let left_eligible = frame.left.pressed && !self.left_latched_ignore;
                    let right_eligible = frame.right.pressed && !self.right_latched_ignore;
                    if left_eligible && right_eligible {
                        // Deterministic simultaneous priority: Left wins; Right stays ignored until released.
                        self.right_latched_ignore = true;
                        Some(Hand::Left)
                    } else if left_eligible {
                        Some(Hand::Left)
                    } else if right_eligible {
                        Some(Hand::Right)
                    } else {
                        None
                    }
                };

                let Some(hand) = selected else {
                    return StepAction::Idle;
                };

                let input = frame.hand(hand);
                if !input.has_valid_pose() {
                    self.suspended_hand = Some(hand);
                    return StepAction::Idle;
                }

                let Some(m0) = get_m0() else {
                    self.suspended_hand = Some(hand);
                    return StepAction::Idle;
                };
                if !m0.is_finite() {
                    self.suspended_hand = Some(hand);
                    return StepAction::Idle;
                }

                self.suspended_hand = None;
                self.phase = DragPhase::Dragging {
                    hand,
                    device_index: input.device_index,
                    c0: input.position_raw,
                    last_raw: input.position_raw,
                    m0,
                    last_m: m0,
                    moved: false,
                };
                StepAction::Idle
            }
        }
    }
}

impl Default for DragStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

/// Persistence action returned by [`PlayspacePersistenceController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PersistOp {
    None,
    CommitNow(HmdMatrix34_t),
}

#[inline]
fn poses_close(a: &HmdMatrix34_t, b: &HmdMatrix34_t, eps: f32) -> bool {
    let mut r = 0;
    while r < 3 {
        let mut c = 0;
        while c < 4 {
            if (a.m[r][c] - b.m[r][c]).abs() > eps {
                return false;
            }
            c += 1;
        }
        r += 1;
    }
    true
}

/// Tracks playspace preview and commit lifecycle so SteamVR's chaperone preview watchdog never
/// snaps the user's position back on app close, without resetting the Dashboard mid-session or
/// overwriting external calibrations (e.g. Standable floor offsets or HMD recenters) on reset.
pub struct PlayspacePersistenceController {
    baseline_pose: Option<HmdMatrix34_t>,
    last_our_pose: Option<HmdMatrix34_t>,
    last_preview_pose: Option<HmdMatrix34_t>,
    pending_commit: Option<HmdMatrix34_t>,
    ever_moved: bool,
}

impl PlayspacePersistenceController {
    #[inline]
    pub const fn new(startup_pose: Option<HmdMatrix34_t>) -> Self {
        Self {
            baseline_pose: startup_pose,
            last_our_pose: None,
            last_preview_pose: None,
            pending_commit: None,
            ever_moved: false,
        }
    }

    #[inline]
    pub fn ensure_startup_pose(&mut self, pose: HmdMatrix34_t) {
        if self.baseline_pose.is_none() && pose.is_finite() {
            self.baseline_pose = Some(pose);
        }
    }

    /// Reconciles our baseline with a freshly read live standing pose from SteamVR.
    ///
    /// Our own commits echo `VR_EVENT_CHAPERONE_DATA_HAS_CHANGED` with tiny float32 round-trip
    /// noise (`~1e-7` m); those match `last_our_pose` within `1e-3` and keep `baseline_pose`.
    /// Any larger difference came from an external source (e.g. Standable applying a SteamVR
    /// floor offset, headset recenter, or Room Setup), so we adopt the new pose as our baseline
    /// and discard stale offsets/pending commits instead of clobbering it later on reset or quit.
    pub fn sync_external_pose(&mut self, live: HmdMatrix34_t) {
        if !live.is_finite() {
            return;
        }
        let expected = self.last_our_pose.or(self.baseline_pose);
        match expected {
            None => {
                self.baseline_pose = Some(live);
            }
            Some(exp) if !poses_close(&live, &exp, 1e-3) => {
                self.baseline_pose = Some(live);
                self.last_our_pose = None;
                self.last_preview_pose = None;
                self.pending_commit = None;
                self.ever_moved = false;
            }
            Some(_) => {}
        }
    }

    /// Clears cached baseline/pending state after an explicit external standing-zero-pose reset
    /// so the next read re-anchors cleanly against SteamVR's new origin.
    #[inline]
    pub fn on_external_reset(&mut self) {
        self.baseline_pose = None;
        self.last_our_pose = None;
        self.last_preview_pose = None;
        self.pending_commit = None;
        self.ever_moved = false;
    }

    /// Computes a partial or full reset relative to `baseline_pose` while keeping `current`'s
    /// rotation matrix untouched. Returns `None` if already at the baseline position on the
    /// requested axes (within `1e-5` m).
    pub fn reset_pose(
        &mut self,
        current: HmdMatrix34_t,
        kind: ResetKind,
        dashboard_visible: bool,
    ) -> Option<(HmdMatrix34_t, PersistOp)> {
        let baseline = self.baseline_pose?;
        let mut target = current;
        let eps = 1e-5f32;
        let changed = match kind {
            ResetKind::Y => {
                let diff = (target.m[1][3] - baseline.m[1][3]).abs() > eps;
                target.m[1][3] = baseline.m[1][3];
                diff
            }
            ResetKind::Xz => {
                let diff = (target.m[0][3] - baseline.m[0][3]).abs() > eps
                    || (target.m[2][3] - baseline.m[2][3]).abs() > eps;
                target.m[0][3] = baseline.m[0][3];
                target.m[2][3] = baseline.m[2][3];
                diff
            }
            ResetKind::All => {
                let diff = (target.m[0][3] - baseline.m[0][3]).abs() > eps
                    || (target.m[1][3] - baseline.m[1][3]).abs() > eps
                    || (target.m[2][3] - baseline.m[2][3]).abs() > eps;
                target.m[0][3] = baseline.m[0][3];
                target.m[1][3] = baseline.m[1][3];
                target.m[2][3] = baseline.m[2][3];
                diff
            }
        };
        if !changed {
            return None;
        }
        let op = self.on_drag_finished(target, dashboard_visible);
        if matches!(op, PersistOp::None) {
            self.last_preview_pose = Some(target);
        }
        self.ever_moved = (target.m[0][3] - baseline.m[0][3]).abs() > eps
            || (target.m[1][3] - baseline.m[1][3]).abs() > eps
            || (target.m[2][3] - baseline.m[2][3]).abs() > eps;
        Some((target, op))
    }

    #[inline]
    pub fn on_preview_update(&mut self, mat: HmdMatrix34_t) {
        self.last_our_pose = Some(mat);
        self.last_preview_pose = Some(mat);
        self.ever_moved = true;
    }

    pub fn on_drag_finished(&mut self, mat: HmdMatrix34_t, dashboard_visible: bool) -> PersistOp {
        self.last_our_pose = Some(mat);
        self.last_preview_pose = None;
        self.ever_moved = true;
        if dashboard_visible {
            self.pending_commit = Some(mat);
            PersistOp::None
        } else {
            self.pending_commit = None;
            PersistOp::CommitNow(mat)
        }
    }

    pub fn on_drag_aborted(&mut self, dashboard_visible: bool) -> PersistOp {
        if let Some(mat) = self.last_preview_pose.take() {
            self.on_drag_finished(mat, dashboard_visible)
        } else {
            PersistOp::None
        }
    }

    #[inline]
    pub fn has_pending_commit(&self) -> bool {
        self.pending_commit.is_some()
    }

    #[inline]
    pub fn poll_deferred_commit(&mut self, dashboard_visible: bool) -> PersistOp {
        if !dashboard_visible
            && let Some(mat) = self.pending_commit.take()
        {
            self.last_our_pose = Some(mat);
            return PersistOp::CommitNow(mat);
        }
        PersistOp::None
    }

    /// Commits the latest dragged/pending pose before a mid-session exit so SteamVR does not
    /// reload the pre-drag file pose when the process disconnects.
    pub fn on_app_exit(&mut self) -> PersistOp {
        if let Some(mat) = self
            .pending_commit
            .take()
            .or_else(|| self.last_preview_pose.take())
        {
            self.last_our_pose = Some(mat);
            PersistOp::CommitNow(mat)
        } else {
            PersistOp::None
        }
    }

    /// Restores the current calibrated baseline center only when SteamVR itself is shutting down
    /// and we still have an active offset relative to it.
    pub fn on_steamvr_quit(&mut self) -> PersistOp {
        self.pending_commit = None;
        self.last_preview_pose = None;
        if self.ever_moved
            && let Some(baseline) = self.baseline_pose
        {
            self.last_our_pose = Some(baseline);
            self.ever_moved = false;
            PersistOp::CommitNow(baseline)
        } else {
            PersistOp::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::apply_raw_translation;

    fn hand(pressed: bool, id: u32, pos: (f32, f32, f32)) -> HandInput {
        HandInput {
            pressed,
            device_index: id,
            pose_valid: true,
            position_raw: Vec3::new(pos.0, pos.1, pos.2),
        }
    }

    fn frame(left: HandInput, right: HandInput) -> InputFrame {
        InputFrame {
            left,
            right,
            reset_y: false,
            reset_xz: false,
            reset_all: false,
        }
    }

    #[test]
    fn left_hand_drag_and_release_preserves_offset() {
        let mut sm = DragStateMachine::new();
        let m0 = HmdMatrix34_t::IDENTITY;

        let f1 = frame(hand(true, 1, (0.0, 1.0, 0.0)), hand(false, 2, (0.5, 1.0, 0.0)));
        assert_eq!(sm.step(f1, Some(m0)), StepAction::Idle);
        assert!(sm.is_dragging());

        // Move left by (0.3, -0.2, 0.5), move right wildly (ignored).
        let f2 = frame(hand(true, 1, (0.3, 0.8, 0.5)), hand(false, 2, (9.0, 9.0, 9.0)));
        let delta1 = Vec3::new(0.3f32 - 0.0f32, 0.8f32 - 1.0f32, 0.5f32 - 0.0f32);
        let expected_m1 = apply_raw_translation(&m0, delta1);
        assert_eq!(sm.step(f2, None), StepAction::UpdatePlayspace(expected_m1));

        // Release left -> Idle and commit final pose.
        let f3 = frame(hand(false, 1, (0.3, 0.8, 0.5)), hand(false, 2, (9.0, 9.0, 9.0)));
        assert_eq!(sm.step(f3, None), StepAction::CommitPlayspace(expected_m1));
        assert!(!sm.is_dragging());

        // Re-drag with right hand starting from preserved expected_m1.
        let f4 = frame(hand(false, 1, (0.3, 0.8, 0.5)), hand(true, 2, (1.0, 1.0, 1.0)));
        assert_eq!(sm.step(f4, Some(expected_m1)), StepAction::Idle);
        let f5 = frame(hand(false, 1, (0.3, 0.8, 0.5)), hand(true, 2, (1.2, 1.1, 0.75)));
        let delta2 = Vec3::new(1.2f32 - 1.0f32, 1.1f32 - 1.0f32, 0.75f32 - 1.0f32);
        let expected_m2 = apply_raw_translation(&expected_m1, delta2);
        assert_eq!(sm.step(f5, None), StepAction::UpdatePlayspace(expected_m2));
        let t = expected_m2.translation();
        assert!((t.x - 0.5).abs() < 1e-6);
        assert!((t.y - (-0.1)).abs() < 1e-6);
        assert!((t.z - 0.25).abs() < 1e-6);
    }

    #[test]
    fn simultaneous_activation_gives_deterministic_priority_and_latches_other_until_repressed() {
        let mut sm = DragStateMachine::new();
        let m0 = HmdMatrix34_t::IDENTITY;

        // Both pressed at once -> Left wins deterministically; Right is latched until released.
        let both = frame(hand(true, 1, (0.0, 1.0, 0.0)), hand(true, 2, (0.5, 1.0, 0.0)));
        assert_eq!(sm.step(both, Some(m0)), StepAction::Idle);
        assert_eq!(sm.active_device_hint(), Some((Hand::Left, 1)));

        // Right controller moves while still held from simultaneous press: must not steal or affect output.
        let right_moves = frame(hand(true, 1, (0.2, 1.0, 0.0)), hand(true, 2, (5.0, 5.0, 5.0)));
        let expected_m = apply_raw_translation(&m0, Vec3::new(0.2, 0.0, 0.0));
        assert_eq!(
            sm.step(right_moves, None),
            StepAction::UpdatePlayspace(expected_m)
        );

        // Left releases while Right is STILL held -> ends drag cleanly without switching to latched Right.
        let left_released = frame(hand(false, 1, (0.2, 1.0, 0.0)), hand(true, 2, (5.0, 5.0, 5.0)));
        assert_eq!(
            sm.step(left_released, None),
            StepAction::CommitPlayspace(expected_m)
        );
        assert!(!sm.is_dragging());
        assert_eq!(sm.step(left_released, Some(m0)), StepAction::Idle);

        // Right releases and presses again -> now Right activates normally.
        let right_up = frame(hand(false, 1, (0.2, 1.0, 0.0)), hand(false, 2, (5.0, 5.0, 5.0)));
        assert_eq!(sm.step(right_up, None), StepAction::Idle);
        let right_down = frame(hand(false, 1, (0.2, 1.0, 0.0)), hand(true, 2, (1.0, 1.0, 1.0)));
        assert_eq!(sm.step(right_down, Some(m0)), StepAction::Idle);
        assert_eq!(sm.active_device_hint(), Some((Hand::Right, 2)));
    }

    #[test]
    fn opposite_hand_press_during_drag_cancels_and_hands_off_without_jump() {
        let mut sm = DragStateMachine::new();
        let m0 = HmdMatrix34_t::IDENTITY;

        // Start dragging with Left and move +0.4 in Y.
        let l_down = frame(hand(true, 1, (0.0, 1.0, 0.0)), hand(false, 2, (0.5, 1.0, 0.0)));
        assert_eq!(sm.step(l_down, Some(m0)), StepAction::Idle);
        let l_move = frame(hand(true, 1, (0.0, 1.4, 0.0)), hand(false, 2, (0.5, 1.0, 0.0)));
        let m1 = apply_raw_translation(&m0, Vec3::new(0.0, 1.4f32 - 1.0f32, 0.0));
        assert_eq!(sm.step(l_move, None), StepAction::UpdatePlayspace(m1));

        // Right presses while Left is held -> cancels Left and hands off to Right anchored at m1.
        let handoff = frame(hand(true, 1, (0.0, 1.4, 0.0)), hand(true, 2, (1.0, 2.0, -1.0)));
        assert_eq!(sm.step(handoff, None), StepAction::Idle);
        assert_eq!(sm.active_device_hint(), Some((Hand::Right, 2)));

        // Left moving violently while still held must NOT affect Right's drag.
        // Right moving +0.25 in X adds +0.25 on top of m1 with zero jump.
        let r_move = frame(hand(true, 1, (9.0, 9.0, 9.0)), hand(true, 2, (1.25, 2.0, -1.0)));
        let m2 = apply_raw_translation(&m1, Vec3::new(0.25, 0.0, 0.0));
        assert_eq!(sm.step(r_move, None), StepAction::UpdatePlayspace(m2));

        // Releasing Left keeps Right dragging.
        let l_up = frame(hand(false, 1, (9.0, 9.0, 9.0)), hand(true, 2, (1.25, 2.0, -1.0)));
        assert_eq!(sm.step(l_up, None), StepAction::Idle);
        assert_eq!(sm.active_device_hint(), Some((Hand::Right, 2)));

        // Pressing Left again hands back off from Right to Left cleanly.
        let back_to_left = frame(hand(true, 1, (0.1, 0.2, 0.3)), hand(true, 2, (1.25, 2.0, -1.0)));
        assert_eq!(sm.step(back_to_left, None), StepAction::Idle);
        assert_eq!(sm.active_device_hint(), Some((Hand::Left, 1)));

        // Releasing Left immediately without moving still commits m2 (since moved was preserved).
        let l_rel = frame(hand(false, 1, (0.1, 0.2, 0.3)), hand(true, 2, (1.25, 2.0, -1.0)));
        assert_eq!(sm.step(l_rel, None), StepAction::CommitPlayspace(m2));
        assert!(!sm.is_dragging());
    }

    #[test]
    fn handoff_with_invalid_pose_keeps_current_drag_stable() {
        let mut sm = DragStateMachine::new();
        let m0 = HmdMatrix34_t::IDENTITY;

        let l_down = frame(hand(true, 1, (0.0, 1.0, 0.0)), HandInput::UNPRESSED);
        assert_eq!(sm.step(l_down, Some(m0)), StepAction::Idle);

        let invalid_r = frame(
            hand(true, 1, (0.2, 1.0, 0.0)),
            HandInput {
                pressed: true,
                device_index: 2,
                pose_valid: false,
                position_raw: Vec3::ZERO,
            },
        );
        let expected_m = apply_raw_translation(&m0, Vec3::new(0.2, 0.0, 0.0));
        assert_eq!(
            sm.step(invalid_r, None),
            StepAction::UpdatePlayspace(expected_m)
        );
        assert_eq!(sm.active_device_hint(), Some((Hand::Left, 1)));
    }

    #[test]
    fn tracking_loss_aborts_and_requires_fresh_capture_without_jump() {
        let mut sm = DragStateMachine::new();
        let m0 = HmdMatrix34_t::IDENTITY;

        // Capture at (0, 1, 0).
        let f1 = frame(hand(true, 1, (0.0, 1.0, 0.0)), HandInput::UNPRESSED);
        assert_eq!(sm.step(f1, Some(m0)), StepAction::Idle);

        // Drag to (0.5, 1, 0).
        let f2 = frame(hand(true, 1, (0.5, 1.0, 0.0)), HandInput::UNPRESSED);
        let preserved_m = apply_raw_translation(&m0, Vec3::new(0.5, 0.0, 0.0));
        assert_eq!(sm.step(f2, None), StepAction::UpdatePlayspace(preserved_m));

        // Tracking lost (pose_valid = false) while held (and Right is unpressed) -> AbortDrag, back to Idle.
        let f_lost = frame(
            HandInput {
                pressed: true,
                device_index: 1,
                pose_valid: false,
                position_raw: Vec3::new(99.0, 99.0, 99.0),
            },
            HandInput::UNPRESSED,
        );
        assert_eq!(sm.step(f_lost, None), StepAction::AbortDrag);
        assert!(!sm.is_dragging());

        // Right hand pressing while suspended Left is held & invalid still cannot hijack.
        let f_lost_with_right = frame(
            HandInput {
                pressed: true,
                device_index: 1,
                pose_valid: false,
                position_raw: Vec3::new(99.0, 99.0, 99.0),
            },
            hand(true, 2, (0.0, 0.0, 0.0)),
        );
        assert_eq!(sm.step(f_lost_with_right, Some(preserved_m)), StepAction::Idle);

        // Tracking recovers at completely different raw position (2.0, 1.0, 0.0):
        // Must perform a fresh capture with preserved_m and c0=(2,1,0), producing ZERO jump!
        let f_recover = frame(hand(true, 1, (2.0, 1.0, 0.0)), hand(true, 2, (0.0, 0.0, 0.0)));
        assert_eq!(sm.step(f_recover, Some(preserved_m)), StepAction::Idle);

        // Moving +0.1 in Z from new capture adds +0.1 to preserved_m.
        let f_after = frame(hand(true, 1, (2.0, 1.0, 0.1)), hand(true, 2, (0.0, 0.0, 0.0)));
        let expected_final = apply_raw_translation(&preserved_m, Vec3::new(0.0, 0.0, 0.1));
        assert_eq!(sm.step(f_after, None), StepAction::UpdatePlayspace(expected_final));
        assert_eq!(expected_final.translation(), Vec3::new(0.5, 0.0, 0.1));
    }

    #[test]
    fn no_incremental_accumulation_drift_across_many_frames() {
        let mut sm = DragStateMachine::new();
        let m0 = HmdMatrix34_t::IDENTITY;
        let c0 = (0.1234, 1.2345, -0.5678);

        assert_eq!(
            sm.step(frame(hand(true, 1, c0), HandInput::UNPRESSED), Some(m0)),
            StepAction::Idle
        );

        // Oscillate 10,000 times and return to c0 -> transform must return to exact m0.
        for i in 1..10_000 {
            let offset = (i as f32) * 0.00013;
            let pos = (c0.0 + offset, c0.1 - offset * 0.5, c0.2 + offset * 0.25);
            let _ = sm.step(frame(hand(true, 1, pos), HandInput::UNPRESSED), None);
        }

        let final_step = sm.step(frame(hand(true, 1, c0), HandInput::UNPRESSED), None);
        assert_eq!(final_step, StepAction::UpdatePlayspace(m0));
    }

    #[test]
    fn stationary_held_controller_skips_redundant_updates() {
        let mut sm = DragStateMachine::new();
        let m0 = HmdMatrix34_t::IDENTITY;
        let f = frame(hand(true, 1, (0.2, 1.0, -0.3)), HandInput::UNPRESSED);
        assert_eq!(sm.step(f, Some(m0)), StepAction::Idle);
        assert!(sm.is_dragging());
        assert_eq!(sm.step(f, None), StepAction::Idle);
        assert!(sm.is_dragging());
        let released = frame(hand(false, 1, (0.2, 1.0, -0.3)), HandInput::UNPRESSED);
        assert_eq!(sm.step(released, None), StepAction::Idle);
        assert!(!sm.is_dragging());
    }

    #[test]
    fn sub_2mm_button_tap_skips_preview_until_threshold_crossed() {
        let mut sm = DragStateMachine::new();
        let m0 = HmdMatrix34_t::IDENTITY;
        let down = frame(hand(true, 1, (0.0, 1.0, 0.0)), HandInput::UNPRESSED);
        assert_eq!(sm.step(down, Some(m0)), StepAction::Idle);

        // 1mm tremor stays Idle without emitting UpdatePlayspace.
        let tiny = frame(hand(true, 1, (0.001, 1.0005, 0.0)), HandInput::UNPRESSED);
        assert_eq!(sm.step(tiny, None), StepAction::Idle);

        // Releasing after tiny tremor also stays Idle without emitting CommitPlayspace.
        let up = frame(hand(false, 1, (0.001, 1.0005, 0.0)), HandInput::UNPRESSED);
        assert_eq!(sm.step(up, None), StepAction::Idle);
    }

    #[test]
    fn reset_actions_are_rising_edge_triggered_and_cancel_active_drag() {
        let mut sm = DragStateMachine::new();
        let m0 = HmdMatrix34_t::IDENTITY;

        // Start dragging Left.
        let l_down = frame(hand(true, 1, (0.0, 1.0, 0.0)), HandInput::UNPRESSED);
        assert_eq!(sm.step(l_down, Some(m0)), StepAction::Idle);
        assert!(sm.is_dragging());

        // Press reset_y while holding Left -> ends drag, latches Left, emits ResetPlayspace(Y).
        let reset_y_held = InputFrame {
            left: hand(true, 1, (0.2, 1.5, -0.3)),
            right: HandInput::UNPRESSED,
            reset_y: true,
            reset_xz: false,
            reset_all: false,
        };
        assert_eq!(
            sm.step(reset_y_held, Some(m0)),
            StepAction::ResetPlayspace(ResetKind::Y)
        );
        assert!(!sm.is_dragging());

        // Holding reset_y + Left on next tick does NOT re-trigger reset or restart drag.
        assert_eq!(sm.step(reset_y_held, Some(m0)), StepAction::Idle);
        assert!(!sm.is_dragging());

        // Simultaneous resets prioritize All > Xz > Y.
        let all_and_xz = InputFrame {
            left: HandInput::UNPRESSED,
            right: HandInput::UNPRESSED,
            reset_y: false,
            reset_xz: true,
            reset_all: true,
        };
        assert_eq!(
            sm.step(all_and_xz, Some(m0)),
            StepAction::ResetPlayspace(ResetKind::All)
        );
        assert_eq!(sm.step(all_and_xz, Some(m0)), StepAction::Idle);

        // Xz works cleanly after release.
        assert_eq!(sm.step(InputFrame::IDLE, None), StepAction::Idle);
        let xz = InputFrame {
            left: HandInput::UNPRESSED,
            right: HandInput::UNPRESSED,
            reset_y: false,
            reset_xz: true,
            reset_all: false,
        };
        assert_eq!(
            sm.step(xz, Some(m0)),
            StepAction::ResetPlayspace(ResetKind::Xz)
        );
    }

    #[test]
    fn reset_pose_restores_only_requested_axes_and_preserves_rotation() {
        let startup = HmdMatrix34_t {
            m: [
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 2.0],
                [-1.0, 0.0, 0.0, 3.0],
            ],
        };
        let rotated_current = HmdMatrix34_t {
            m: [
                [1.0, 0.0, 0.0, 1.5],
                [0.0, 1.0, 0.0, 2.75],
                [0.0, 0.0, 1.0, 3.25],
            ],
        };
        let mut ctrl = PlayspacePersistenceController::new(Some(startup));

        // Reset Y only -> Y=2.0, X/Z unchanged, rotation unchanged.
        let (ry, op_y) = ctrl
            .reset_pose(rotated_current, ResetKind::Y, false)
            .expect("Y differs");
        assert_eq!(ry.translation(), Vec3::new(1.5, 2.0, 3.25));
        assert_eq!(ry.m[0][0], 1.0);
        assert_eq!(op_y, PersistOp::CommitNow(ry));
        // Repeating Y reset on ry is a no-op.
        assert!(ctrl.reset_pose(ry, ResetKind::Y, false).is_none());

        // Reset XZ only -> X=1.0, Z=3.0, Y unchanged.
        let (rxz, op_xz) = ctrl
            .reset_pose(rotated_current, ResetKind::Xz, true)
            .expect("XZ differs");
        assert_eq!(rxz.translation(), Vec3::new(1.0, 2.75, 3.0));
        assert_eq!(op_xz, PersistOp::None);
        assert!(ctrl.has_pending_commit());
        assert_eq!(ctrl.poll_deferred_commit(false), PersistOp::CommitNow(rxz));

        // Reset All -> X=1.0, Y=2.0, Z=3.0, rotation preserved.
        let (rall, op_all) = ctrl
            .reset_pose(rotated_current, ResetKind::All, false)
            .expect("All differs");
        assert_eq!(rall.translation(), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(rall.m[0][0], 1.0);
        assert_eq!(op_all, PersistOp::CommitNow(rall));
        assert!(ctrl.reset_pose(rall, ResetKind::All, false).is_none());
    }

    /// Models SteamVR `vrserver` + `vrcompositor` chaperone preview/commit ownership rules.
    struct FakeVrServer {
        app_pid: u32,
        live_pose: HmdMatrix34_t,
        disk_vrchap: HmdMatrix34_t,
        working_pose: HmdMatrix34_t,
        showing_working_pid: Option<u32>,
        dashboard_open: bool,
        dashboard_reset_count: u32,
        reloaded_from_disk_count: u32,
    }

    impl FakeVrServer {
        fn new(initial: HmdMatrix34_t, app_pid: u32) -> Self {
            Self {
                app_pid,
                live_pose: initial,
                disk_vrchap: initial,
                working_pose: initial,
                showing_working_pid: None,
                dashboard_open: false,
                dashboard_reset_count: 0,
                reloaded_from_disk_count: 0,
            }
        }

        fn apply_preview(&mut self, mat: HmdMatrix34_t) {
            self.working_pose = mat;
            self.live_pose = mat;
            self.showing_working_pid = Some(self.app_pid);
        }

        fn commit_and_hide(&mut self, mat: HmdMatrix34_t) {
            self.working_pose = mat;
            self.disk_vrchap = mat;
            self.live_pose = mat;
            if self.dashboard_open {
                self.dashboard_reset_count += 1;
            }
            self.showing_working_pid = None;
        }

        fn dispatch_op(&mut self, op: PersistOp) {
            if let PersistOp::CommitNow(m) = op {
                self.commit_and_hide(m);
            }
        }

        fn on_app_process_exited(&mut self) {
            // Reproduces CVRChaperoneServer::RunFrame: if the previewing PID vanished without
            // committing + hiding, vrserver reloads chaperone_info.vrchap and snaps position back.
            if self.showing_working_pid == Some(self.app_pid) {
                self.showing_working_pid = None;
                self.live_pose = self.disk_vrchap;
                self.working_pose = self.disk_vrchap;
                self.reloaded_from_disk_count += 1;
            }
        }
    }

    fn run_step_on_fake(
        sm: &mut DragStateMachine,
        ctrl: &mut PlayspacePersistenceController,
        server: &mut FakeVrServer,
        frame: InputFrame,
    ) {
        let action = sm.step(frame, Some(server.working_pose));
        match action {
            StepAction::Idle => {}
            StepAction::UpdatePlayspace(m) => {
                ctrl.on_preview_update(m);
                server.apply_preview(m);
            }
            StepAction::CommitPlayspace(m) => {
                let op = ctrl.on_drag_finished(m, server.dashboard_open);
                server.dispatch_op(op);
            }
            StepAction::ResetPlayspace(kind) => {
                if let Some((target, op)) =
                    ctrl.reset_pose(server.working_pose, kind, server.dashboard_open)
                {
                    match op {
                        PersistOp::CommitNow(m) => server.commit_and_hide(m),
                        PersistOp::None => server.apply_preview(target),
                    }
                }
            }
            StepAction::AbortDrag => {
                let op = ctrl.on_drag_aborted(server.dashboard_open);
                server.dispatch_op(op);
            }
        }
    }

    #[test]
    fn closing_app_cleanly_after_drag_does_not_shift_position() {
        let m0 = HmdMatrix34_t::IDENTITY;
        let mut server = FakeVrServer::new(m0, 4242);
        let mut sm = DragStateMachine::new();
        let mut ctrl = PlayspacePersistenceController::new(Some(m0));

        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.0, 1.0, 0.0)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.25, 1.4, -0.3)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        let dragged_pose = server.live_pose;
        assert_ne!(dragged_pose, m0);

        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(false, 1, (0.25, 1.4, -0.3)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );

        let exit_op = ctrl.on_app_exit();
        server.dispatch_op(exit_op);
        server.on_app_process_exited();

        assert_eq!(server.live_pose, dragged_pose);
        assert_eq!(server.reloaded_from_disk_count, 0);
        assert_eq!(server.dashboard_reset_count, 0);
    }

    #[test]
    fn killing_app_with_taskkill_after_drag_does_not_shift_position() {
        let m0 = HmdMatrix34_t::IDENTITY;
        let mut server = FakeVrServer::new(m0, 4242);
        let mut sm = DragStateMachine::new();
        let mut ctrl = PlayspacePersistenceController::new(Some(m0));

        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.0, 1.0, 0.0)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.0, 1.5, 0.0)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        let dragged_pose = server.live_pose;

        // Release drag trigger outside Dashboard -> already committed to vrserver & preview hidden.
        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(false, 1, (0.0, 1.5, 0.0)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );

        // Simulate abrupt taskkill without calling on_app_exit().
        server.on_app_process_exited();

        assert_eq!(server.live_pose, dragged_pose);
        assert_eq!(server.reloaded_from_disk_count, 0);
        assert_eq!(server.dashboard_reset_count, 0);
    }

    #[test]
    fn dragging_inside_dashboard_defers_commit_and_closing_after_dashboard_preserves_position() {
        let m0 = HmdMatrix34_t::IDENTITY;
        let mut server = FakeVrServer::new(m0, 4242);
        server.dashboard_open = true;
        let mut sm = DragStateMachine::new();
        let mut ctrl = PlayspacePersistenceController::new(Some(m0));

        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.0, 1.0, 0.0)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.15, 0.85, 0.2)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        let dragged_pose = server.live_pose;

        // Release while Dashboard is open -> deferred so Dashboard never resets.
        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(false, 1, (0.15, 0.85, 0.2)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        assert!(ctrl.has_pending_commit());
        assert_eq!(server.dashboard_reset_count, 0);
        assert_eq!(server.live_pose, dragged_pose);

        // Polling while Dashboard remains open stays deferred.
        assert_eq!(
            ctrl.poll_deferred_commit(server.dashboard_open),
            PersistOp::None
        );
        assert_eq!(server.dashboard_reset_count, 0);

        // Once Dashboard closes, deferred commit persists immediately with zero Dashboard resets.
        server.dashboard_open = false;
        let op = ctrl.poll_deferred_commit(server.dashboard_open);
        assert_eq!(op, PersistOp::CommitNow(dragged_pose));
        server.dispatch_op(op);
        assert!(!ctrl.has_pending_commit());
        assert_eq!(server.dashboard_reset_count, 0);

        // Hard kill or normal close after Dashboard closed keeps the exact pose.
        server.on_app_process_exited();
        assert_eq!(server.live_pose, dragged_pose);
        assert_eq!(server.reloaded_from_disk_count, 0);
    }

    #[test]
    fn clean_close_while_dashboard_is_still_open_commits_and_preserves_position() {
        let m0 = HmdMatrix34_t::IDENTITY;
        let mut server = FakeVrServer::new(m0, 4242);
        server.dashboard_open = true;
        let mut sm = DragStateMachine::new();
        let mut ctrl = PlayspacePersistenceController::new(Some(m0));

        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.0, 1.0, 0.0)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (-0.2, 1.3, 0.4)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        let dragged_pose = server.live_pose;

        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(false, 1, (-0.2, 1.3, 0.4)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        assert!(ctrl.has_pending_commit());

        // App closes cleanly while Dashboard is still open -> on_app_exit flushes commit first.
        let exit_op = ctrl.on_app_exit();
        assert_eq!(exit_op, PersistOp::CommitNow(dragged_pose));
        server.dispatch_op(exit_op);
        server.on_app_process_exited();

        assert_eq!(server.live_pose, dragged_pose);
        assert_eq!(server.reloaded_from_disk_count, 0);
    }

    #[test]
    fn steamvr_quit_restores_startup_center_pose_only_if_moved() {
        let m0 = HmdMatrix34_t::IDENTITY;
        let mut untouched = PlayspacePersistenceController::new(Some(m0));
        assert_eq!(untouched.on_steamvr_quit(), PersistOp::None);

        let mut server = FakeVrServer::new(m0, 4242);
        let mut sm = DragStateMachine::new();
        let mut ctrl = PlayspacePersistenceController::new(Some(m0));

        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.0, 1.0, 0.0)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.1, 1.25, -0.1)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(false, 1, (0.1, 1.25, -0.1)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );

        let quit_op = ctrl.on_steamvr_quit();
        assert_eq!(quit_op, PersistOp::CommitNow(m0));
        server.dispatch_op(quit_op);
        assert_eq!(server.disk_vrchap, m0);
        assert_eq!(server.live_pose, m0);
    }

    #[test]
    fn mid_drag_clean_exit_commits_preview_and_preserves_position() {
        let m0 = HmdMatrix34_t::IDENTITY;
        let mut server = FakeVrServer::new(m0, 4242);
        let mut sm = DragStateMachine::new();
        let mut ctrl = PlayspacePersistenceController::new(Some(m0));

        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.0, 1.0, 0.0)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        run_step_on_fake(
            &mut sm,
            &mut ctrl,
            &mut server,
            InputFrame {
                left: hand(true, 1, (0.0, 0.7, 0.0)),
                right: HandInput::UNPRESSED,
                reset_y: false,
                reset_xz: false,
                reset_all: false,
            },
        );
        let dragged_pose = server.live_pose;
        assert_ne!(dragged_pose, m0);

        // User closes app cleanly without releasing drag button first.
        let exit_op = ctrl.on_app_exit();
        assert_eq!(exit_op, PersistOp::CommitNow(dragged_pose));
        server.dispatch_op(exit_op);
        server.on_app_process_exited();

        assert_eq!(server.live_pose, dragged_pose);
        assert_eq!(server.reloaded_from_disk_count, 0);
    }

    #[test]
    fn external_floor_offset_is_preserved_across_drag_reset_y_and_quit() {
        let startup = HmdMatrix34_t::IDENTITY;
        let mut standable_floor = HmdMatrix34_t::IDENTITY;
        standable_floor.m[0][3] = 0.596;
        standable_floor.m[1][3] = -0.7708;
        standable_floor.m[2][3] = 0.242;

        let mut server = FakeVrServer::new(startup, 4242);
        let mut ctrl = PlayspacePersistenceController::new(Some(startup));

        // External tool (Standable) applies SteamVR floor offset after startup.
        server.commit_and_hide(standable_floor);
        ctrl.sync_external_pose(server.working_pose);

        // User drags up +0.50m from Standable's floor offset.
        let mut dragged = standable_floor;
        dragged.m[1][3] += 0.50;
        ctrl.on_preview_update(dragged);
        let op = ctrl.on_drag_finished(dragged, false);
        server.dispatch_op(op);

        // Our own commit echoes back with tiny float32 round-trip noise (~1e-6m).
        let mut echoed = dragged;
        echoed.m[2][3] += 1.5e-6;
        ctrl.sync_external_pose(echoed);

        // Reset Y must restore Standable's -0.7708 floor offset, NOT startup Y=0.0.
        let (target, reset_op) = ctrl
            .reset_pose(echoed, ResetKind::Y, false)
            .expect("Y differs from Standable baseline");
        assert!((target.m[1][3] - standable_floor.m[1][3]).abs() < 1e-6);
        assert_eq!(reset_op, PersistOp::CommitNow(target));

        // Repeating Reset Y is a no-op, and SteamVR quit does not overwrite Standable's floor.
        assert!(ctrl.reset_pose(target, ResetKind::Y, false).is_none());
        assert_eq!(ctrl.on_steamvr_quit(), PersistOp::None);
    }

    #[test]
    fn external_recenter_and_reset_event_clear_stale_baseline_and_pending_commit() {
        let mut ctrl = PlayspacePersistenceController::new(Some(HmdMatrix34_t::IDENTITY));
        let mut dragged = HmdMatrix34_t::IDENTITY;
        dragged.m[1][3] = 0.85;
        ctrl.on_preview_update(dragged);
        assert_eq!(ctrl.on_drag_finished(dragged, true), PersistOp::None);
        assert!(ctrl.has_pending_commit());

        // External chaperone update (e.g. Pico recenter / Standable) arrives while Dashboard open.
        let mut recentered = HmdMatrix34_t::IDENTITY;
        recentered.m[0][3] = 2.22;
        recentered.m[1][3] = -0.566;
        recentered.m[2][3] = 0.305;
        ctrl.sync_external_pose(recentered);
        assert!(!ctrl.has_pending_commit());
        assert!(ctrl.reset_pose(recentered, ResetKind::Y, false).is_none());
        assert_eq!(ctrl.on_steamvr_quit(), PersistOp::None);

        // Explicit external StandingZeroPoseReset clears cached baseline for re-anchor.
        ctrl.on_preview_update(dragged);
        let _ = ctrl.on_drag_finished(dragged, true);
        ctrl.on_external_reset();
        assert!(!ctrl.has_pending_commit());
        assert!(ctrl.reset_pose(recentered, ResetKind::All, false).is_none());
        ctrl.ensure_startup_pose(recentered);
        assert!(ctrl.reset_pose(recentered, ResetKind::Y, false).is_none());
        assert_eq!(ctrl.on_steamvr_quit(), PersistOp::None);
    }
}
