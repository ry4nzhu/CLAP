"""
explicit_notice.py — Explicit text notices for ReCogDrive prompt baselines.

NOTICE_PRESETS contains both scene-type presets (keyed by descriptive name) and
per-roadblock presets (keyed by roadblock ID string).  Pass either via
--explicit-notice-preset to comprehensive_eval.py.

Scene-type presets
------------------
  stop_sign           4-way / T stop-sign intersection
  traffic_light       Signalized intersection (amber/red)
  traffic_light_construction  Traffic light + nearby road construction
  construction        Construction zone with cones and barriers
  roundabout          Circular roundabout
  t_junction          T-junction, yield to through traffic
  yield_crossing      Yield to crossing vehicle at uncontrolled intersection
  highway_merge       Single-lane merge onto highway / main road
  highway_interchange Complex multi-lane highway interchange
  highway_ramp_curve  Highway on/off ramp with a curve
  sharp_curve         Tight curve on an urban or suburban road
  narrow_corridor     Narrow service corridor, alley, or constrained ODD
  cross_geographic    Non-standard road environment (cross-city ODD)

Per-roadblock presets (key = roadblock ID string)
-------------------------------------------------
  Each notice describes the scene at that roadblock's hard frames.
"""
from __future__ import annotations

from typing import Optional


# ---------------------------------------------------------------------------
# Scene-type presets
# ---------------------------------------------------------------------------

NOTICE_PRESETS: dict[str, str] = {
    # ── stop sign ──────────────────────────────────────────────────────────
    "stop_sign": (
        "Watch out for the stop sign in the driving scene and stop promptly."
    ),

    # ── traffic light ──────────────────────────────────────────────────────
    "traffic_light": (
        "A traffic light controls the intersection ahead; if the light is "
        "yellow, slow down and be prepared to stop before the stop line."
    ),

    # ── traffic light with nearby construction ─────────────────────────────
    "traffic_light_construction": (
        "A yellow traffic light at this intersection requires a stop or "
        "go decision; road construction signs are present nearby, so slow "
        "down and proceed with extra caution."
    ),

    # ── construction zone ──────────────────────────────────────────────────
    "construction": (
        "Road construction ahead — slow down, follow the temporary lane "
        "markings, keep a safe distance from cones and barriers, and "
        "proceed smoothly through the work zone."
    ),

    # ── roundabout ─────────────────────────────────────────────────────────
    "roundabout": (
        "A roundabout ahead; yield to vehicles already circulating in the "
        "circle, reduce speed at entry, and navigate the circular path "
        "carefully."
    ),

    # ── T-junction ─────────────────────────────────────────────────────────
    "t_junction": (
        "A T-junction ahead; slow down, yield to through traffic on the "
        "main road, and proceed only when the path is clear."
    ),

    # ── yield to crossing vehicle ──────────────────────────────────────────
    "yield_crossing": (
        "Yield to vehicles crossing the intersection from the side; wait "
        "for a safe gap before proceeding and watch for cyclists or "
        "pedestrians on the roadway edges."
    ),

    # ── highway merge ──────────────────────────────────────────────────────
    "highway_merge": (
        "A merge point ahead; check mirrors, match the speed of traffic "
        "in the main lane, and blend in smoothly without abrupt "
        "lane changes."
    ),

    # ── highway interchange ────────────────────────────────────────────────
    "highway_interchange": (
        "A complex highway interchange with multiple lane separations "
        "ahead; select the correct lane early, maintain lane discipline, "
        "and check mirrors frequently."
    ),

    # ── highway ramp with curve ────────────────────────────────────────────
    "highway_ramp_curve": (
        "A highway ramp with a curve ahead; reduce speed before the bend "
        "and steer smoothly through the curve before gradually "
        "accelerating to match highway traffic."
    ),

    # ── sharp curve ────────────────────────────────────────────────────────
    "sharp_curve": (
        "A sharp curve ahead requires a significant speed reduction; slow "
        "down before the bend and steer smoothly to stay within the lane "
        "boundaries."
    ),

    # ── narrow corridor / constrained ODD ─────────────────────────────────
    "narrow_corridor": (
        "A narrow corridor or alley ahead; proceed very slowly, watch "
        "carefully for pedestrians and obstacles on both sides, and "
        "navigate any bollards or barriers with care."
    ),

    # ── cross-geographic / unusual ODD ────────────────────────────────────
    "cross_geographic": (
        "An unusual road environment ahead with non-standard features; "
        "reduce speed and proceed cautiously, paying close attention to "
        "road boundaries and unexpected obstacles."
    ),
}


# ---------------------------------------------------------------------------
# Per-roadblock presets
# ---------------------------------------------------------------------------

# Append roadblock-specific entries to NOTICE_PRESETS so that argparse
# choices() picks them up automatically.

_ROADBLOCK_NOTICES: dict[str, str] = {

    # ── stop-sign intersections ────────────────────────────────────────────

    "19023": (
        "Watch out for the stop sign at this 4-way intersection; come to a "
        "complete stop, check for crossing vehicles, and yield before "
        "proceeding."
    ),

    "19523": (
        "Watch out for the stop sign in the driving scene and stop promptly "
        "before the intersection."
    ),

    "51040": (
        "At this T-intersection, yield to vehicles crossing from the left "
        "and maintain safe clearance from any cyclists or pedestrians on "
        "the right side of the road."
    ),

    "66236": (
        "A stop sign controls this intersection; bring the vehicle to a "
        "complete stop at the line and yield to all cross traffic before "
        "proceeding."
    ),

    "14541": (
        "A T-junction ahead; slow down, yield to through traffic on the "
        "main road, and proceed only when it is clear to turn or cross."
    ),

    "48688": (
        "Approaching a T-intersection; check for traffic entering from the "
        "side street and yield before continuing."
    ),

    "19404": (
        "A T-junction at the end of this road; slow down, check traffic "
        "in both directions, and yield before entering the main road."
    ),

    # ── traffic-light intersections ────────────────────────────────────────

    "19086": (
        "A yellow traffic light at this intersection requires a stop-or-go "
        "decision; road construction signs are visible on the corner and "
        "large vehicles may be ahead, so proceed with extra caution."
    ),

    "19164": (
        "A traffic-controlled intersection ahead; slow down early and be "
        "prepared to stop if the light shows yellow or red."
    ),

    "19506": (
        "Follow the traffic light at this signalized intersection and check "
        "carefully for cross-traffic before entering on green."
    ),

    "51453": (
        "Navigate this signalized intersection by following the traffic "
        "lights; slow down and watch for vehicles entering from all side "
        "roads before proceeding."
    ),

    # ── construction zones ─────────────────────────────────────────────────

    "49570": (
        "Road construction zone ahead with cones and barriers; slow down, "
        "stay centred in the temporary lane, and proceed smoothly through "
        "the work zone."
    ),

    "50149": (
        "Watch out for the construction zone; slow down, maintain safe "
        "distance from barriers and construction workers, and follow the "
        "temporary lane guidance carefully."
    ),

    # ── roundabout ─────────────────────────────────────────────────────────

    "48772": (
        "A roundabout ahead; yield to vehicles already circulating in the "
        "circle, reduce speed at the entry, and navigate the circular path "
        "carefully."
    ),

    # ── highway merge / T-junction onto main road ──────────────────────────

    "50246": (
        "A highway merge point ahead; check mirrors, adjust speed to match "
        "traffic in the main lane, and blend in smoothly."
    ),

    "50316": (
        "Approaching a T-junction with a major road; yield to through "
        "traffic and enter the main road only when there is a safe gap."
    ),

    "50319": (
        "A T-junction ahead on a busy road; slow down, check for gaps in "
        "oncoming traffic, and merge carefully."
    ),

    "50388": (
        "Multiple lanes converge at this highway junction; stay in your "
        "lane, match highway speeds, and check blind spots before any "
        "lane change."
    ),

    # ── highway interchanges ───────────────────────────────────────────────

    "51107": (
        "A freeway ramp interchange ahead; follow lane markings, maintain "
        "a speed appropriate for the ramp, and check mirrors when merging "
        "with freeway traffic."
    ),

    "51228": (
        "A highway on-ramp with a curve ahead; reduce speed before the "
        "curve, then gradually accelerate to match freeway traffic after "
        "the merge."
    ),

    "51418": (
        "A large highway interchange with multiple lane splits ahead; "
        "select the correct lane early, maintain lane discipline, and "
        "check mirrors frequently."
    ),

    "51657": (
        "A highway ramp with a sharp curve ahead; reduce speed before the "
        "bend and use smooth steering to navigate the curve safely."
    ),

    "60143": (
        "Multiple lanes converge on this highway section; adjust speed, "
        "check mirrors, and position the vehicle safely within the "
        "merging traffic."
    ),

    # ── complex urban intersections / yield crossing ───────────────────────

    "19424": (
        "A complex urban junction with merging lanes ahead; reduce speed, "
        "yield to merging traffic, and follow lane markings carefully."
    ),

    "19316": (
        "A challenging intersection ahead; slow down significantly, watch "
        "carefully for vehicles crossing or merging, and yield to any "
        "traffic with the right of way."
    ),

    # ── sharp curves / unusual geometry ───────────────────────────────────

    "19525": (
        "A sharp curve in the road ahead requires a significant speed "
        "reduction; slow down before the bend and steer smoothly to stay "
        "within the lane."
    ),

    "66386": (
        "A tightly curved road section ahead; slow down considerably and "
        "steer carefully through the sharp bends to maintain lane "
        "position."
    ),

    # ── narrow corridor / constrained ODD ─────────────────────────────────

    "50793": (
        "A very narrow service corridor or alley ahead; proceed slowly, "
        "watch for pedestrians and obstacles on both sides, and navigate "
        "bollards and barriers carefully."
    ),

    # ── cross-geographic / multi-city ODD ─────────────────────────────────

    "50363": (
        "An unusual road environment with non-standard features; reduce "
        "speed and proceed cautiously with close attention to road "
        "boundaries and any unexpected obstacles."
    ),

    "50413": (
        "Navigating a non-standard road environment; reduce speed and "
        "proceed carefully, paying attention to unusual road geometry and "
        "surface features."
    ),

    # ── remaining roadblocks ───────────────────────────────────────────────

    "18994": (
        "An intersection or road feature with potential crossing traffic "
        "ahead; slow down and be prepared to yield at the upcoming "
        "decision point."
    ),

    "19165": (
        "Potential crossing or merging traffic at the upcoming road "
        "section; reduce speed and watch for vehicles entering from side "
        "streets or adjacent lanes."
    ),

    "19257": (
        "An intersection or junction ahead with potential cross-traffic; "
        "slow down and yield to vehicles with the right of way."
    ),

    "19268": (
        "An intersection ahead with mild but consistent planning "
        "difficulty; slow down and check for cross-traffic before "
        "proceeding through the junction."
    ),

    "50373": (
        "A challenging road condition begins immediately on this route; "
        "slow down from the start, maintain lane position, and proceed "
        "with caution through the difficult section."
    ),

    "51144": (
        "A road section with potential dynamic obstacles ahead; reduce "
        "speed, maintain safe following distance, and be prepared to "
        "yield to other road users."
    ),

    "51182": (
        "An intersection or road feature requiring careful speed "
        "management ahead; slow down and proceed with attention to other "
        "vehicles and lane markings."
    ),

    "51662": (
        "A challenging road section begins right away; slow down, adjust "
        "to the road conditions, and watch carefully for obstacles and "
        "other traffic."
    ),

    "60152": (
        "A road junction or lane-change zone ahead; reduce speed, check "
        "mirrors, and navigate carefully with attention to lane markings "
        "and surrounding vehicles."
    ),

    "66749": (
        "Two challenging zones along this route; slow down at both "
        "sections, yield to any crossing or merging traffic, and maintain "
        "lane discipline through each zone."
    ),

    "66919": (
        "An intersection or complex road feature ahead; slow down, check "
        "traffic from all directions, and proceed only when it is safe."
    ),

    "67011": (
        "A route with planning difficulty throughout; slow down, maintain "
        "lane position, and proceed cautiously through each challenging "
        "segment."
    ),
}

NOTICE_PRESETS.update(_ROADBLOCK_NOTICES)


def resolve_notice_text(
    text: Optional[str] = None,
    preset: Optional[str] = None,
) -> Optional[str]:
    """
    Resolve the final explicit notice text from either a direct string or
    a named preset (scene-type or roadblock ID).
    """
    if text is not None and text.strip():
        return " ".join(text.strip().split())
    if preset is not None:
        notice = NOTICE_PRESETS.get(preset)
        if notice is None:
            raise ValueError(
                f"Unknown explicit notice preset: {preset!r}. "
                f"Available presets: {sorted(NOTICE_PRESETS)}"
            )
        return notice
    return None
