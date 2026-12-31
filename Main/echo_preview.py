"""Report-only ECHO screens. Never authorize edits or requests here."""

VERSION = "1.1-dev"
TITLE = f"GEAR-CAD ECHO v{VERSION}"


def review_preview(route, *, pose_checked, numeric_checked, ambiguous):
    """Summarize frozen fitting losses before any proposal or audit decision."""
    def screen(loss, available, threshold, exceeded):
        return dict(fit_loss=loss if available else None, threshold=threshold,
                    flagged=bool(exceeded) if available else None)

    pose_loss = route['after_pose']
    numeric_loss = route['fit_loss']
    return dict(
        report_only=True,
        pose_ambiguous=bool(ambiguous),
        A_after_pose=screen(pose_loss, pose_checked, .25, pose_loss > .25),
        B_after_geometry=screen(numeric_loss, numeric_checked, .07, numeric_loss >= .07),
        geometry_state=route['continuous_convergence'],
        unresolved_fields=route['unidentifiable_local_parameters'],
    )
