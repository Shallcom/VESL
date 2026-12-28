"""Question-guided point tracking; measurements are observations, never truth labels."""

import json
import math

import cv2
import numpy as np

MIN_POINTS = 8
FB_PIXELS = 1.5
MAX_SIDE = 640


def planner_prompt(row, reference_frame_id):
    choices = "\n".join(f"{chr(65 + i)}: {text}" for i, text in enumerate(row["choices"]))
    return (
        "Plan a visual MEASUREMENT that could distinguish these alternatives. Do NOT answer the question. "
        "You are shown ONE actual reference IMAGE, not a video or contact sheet. "
        f"Its original video frame ID is {reference_frame_id}; it is fixed by the program. "
        "Only localize one visible object/body part for an image-plane trajectory, or two visible "
        "entities for relative trajectories. Give tight boxes on THIS IMAGE, in integer normalized "
        "0..1000 [left,top,right,bottom] coordinates. Do not choose or invent another frame. "
        "Prefer the moving part rather than the entire person/scene. "
        "Motion alone does not establish object identity, actual contact/insertion, action completion, "
        "or event absence. If the alternatives require facts that cannot be distinguished by a 2D "
        "trajectory, return not_measurable. Do not invent an occurrence to justify a measurement. "
        "Return ONLY JSON with exactly measure and entities keys. Example: "
        '{"measure":"screen_trajectory","entities":[{"name":"visible entity","bbox":[100,100,300,300]}]}. '
        "The measure is screen_trajectory, relative_trajectory or not_measurable. "
        "Use exactly one entity for screen_trajectory, two for relative_trajectory, and zero for "
        "not_measurable. No candidate label, answer, explanation, or additional fields.\n"
        f"Question: {row['question']}\nOriginal choices:\n{choices}"
    )


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def parse_plan(text, reference_slot, reference_frame_id):
    try:
        text = text.strip()
        if text.startswith("```json\n") and text.endswith("```"):
            text = text[8:-3].strip()
        value = json.loads(text, object_pairs_hook=_object)
        if set(value) != {"measure", "entities"}:
            raise ValueError("Unexpected planner fields")
        counts = {"screen_trajectory": 1, "relative_trajectory": 2, "not_measurable": 0}
        count = counts[value["measure"]]
        if (
            type(reference_slot) is not int
            or reference_slot < 0
            or type(reference_frame_id) is not int
            or reference_frame_id < 0
        ):
            raise ValueError("Invalid program-owned reference identity")
        if not isinstance(value["entities"], list) or len(value["entities"]) != count:
            raise ValueError("Wrong number of measurement entities")
        for entity in value["entities"]:
            if (
                set(entity) != {"name", "bbox"}
                or not isinstance(entity["name"], str)
                or not 1 <= len(entity["name"]) <= 80
            ):
                raise ValueError("Invalid entity")
            box = entity["bbox"]
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(type(v) is not int or not 0 <= v <= 1000 for v in box)
            ):
                raise ValueError("Invalid normalized box")
            x0, y0, x1, y1 = box
            if x1 - x0 < 15 or y1 - y0 < 15 or (x1 - x0) * (y1 - y0) > 600000:
                raise ValueError("Empty, too small, or whole-scene region")
        return {
            "usable": count > 0,
            "reason": "VALID_IMAGE_BOUND_PLAN" if count else "NOT_MEASURABLE",
            "reference_slot": reference_slot,
            "reference_frame_id": reference_frame_id,
            **value,
        }
    except (ValueError, TypeError, KeyError):
        return {"usable": False, "reason": "INVALID_MEASUREMENT_PLAN"}


def gray_frames(frames):
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("Expected original RGB frames")
    height, width = frames.shape[1:3]
    scale = min(1.0, MAX_SIDE / max(height, width))
    size = (max(2, round(width * scale)), max(2, round(height * scale)))
    return [
        cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        for f in frames
    ]


def pixel_box(box, shape):
    height, width = shape
    return [
        math.floor(box[0] * width / 1000),
        math.floor(box[1] * height / 1000),
        min(width, math.ceil(box[2] * width / 1000)),
        min(height, math.ceil(box[3] * height / 1000)),
    ]


def flow(previous, following, points):
    """Keep only finite, in-frame, photometrically supported cycle-consistent points."""
    shape = points.shape
    if len(points) == 0:
        return points.copy(), np.zeros(0, dtype=bool)
    settings = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    }
    nxt, status, error = cv2.calcOpticalFlowPyrLK(previous, following, points, None, **settings)
    if nxt is None:
        return np.zeros(shape, dtype=np.float32), np.zeros(len(points), dtype=bool)
    q = nxt.reshape(-1, 2)
    height, width = following.shape
    valid = (status.ravel() == 1) & np.isfinite(error.ravel()) & (error.ravel() <= 25.0)
    valid &= np.isfinite(q).all(1)
    valid &= (q[:, 0] >= 0) & (q[:, 0] < width) & (q[:, 1] >= 0) & (q[:, 1] < height)
    ids = np.flatnonzero(valid)
    if len(ids):
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(following, previous, nxt[ids], None, **settings)
        if back is None:
            valid[:] = False
        else:
            cycle = np.linalg.norm((points[ids] - back).reshape(-1, 2), axis=1)
            valid[ids] &= (reverse.ravel() == 1) & np.isfinite(cycle) & (cycle <= FB_PIXELS)
    return nxt, valid


def track(grays, anchor, box):
    mask = np.zeros_like(grays[anchor])
    x0, y0, x1, y1 = pixel_box(box, mask.shape)
    mask[y0:y1, x0:x1] = 255
    seeds = cv2.goodFeaturesToTrack(
        grays[anchor], maxCorners=96, qualityLevel=0.01, minDistance=4, mask=mask
    )
    if seeds is None or len(seeds) < MIN_POINTS:
        return None
    points = np.full((len(grays), len(seeds), 2), np.nan, dtype=np.float32)
    points[anchor] = seeds[:, 0]
    for direction in (-1, 1):
        current, alive = seeds.copy(), np.ones(len(seeds), dtype=bool)
        previous = anchor
        for index in range(anchor + direction, len(grays) if direction == 1 else -1, direction):
            ids = np.flatnonzero(alive)
            if len(ids) < MIN_POINTS:
                break
            nxt, valid = flow(grays[previous], grays[index], current[ids])
            alive[ids[~valid]] = False
            live = ids[valid]
            current[live] = nxt[valid]
            points[index, live] = current[live, 0]
            previous = index
    return points


def camera_affine(previous, following, object_points):
    mask = np.full_like(previous, 255)
    for points in object_points:
        valid = points[np.isfinite(points).all(1)]
        if len(valid):
            low = np.floor(valid.min(0) - 15).astype(int)
            high = np.ceil(valid.max(0) + 15).astype(int)
            mask[max(0, low[1]) : max(0, high[1]), max(0, low[0]) : max(0, high[0])] = 0
    seeds = cv2.goodFeaturesToTrack(
        previous, maxCorners=256, qualityLevel=0.01, minDistance=8, mask=mask
    )
    if seeds is None or len(seeds) < 20:
        return None
    following_points, valid = flow(previous, following, seeds)
    if valid.sum() < 20:
        return None
    affine, inliers = cv2.estimateAffinePartial2D(
        seeds[valid, 0],
        following_points[valid, 0],
        method=cv2.RANSAC,
        ransacReprojThreshold=2.0,
        maxIters=1000,
        confidence=0.99,
        refineIters=10,
    )
    if (
        affine is None
        or not np.isfinite(affine).all()
        or inliers.sum() < 20
        or inliers.mean() < 0.6
    ):
        return None
    return affine


def anchored_center(points, anchor, slot, box, shape):
    good = np.isfinite(points[slot]).all(1) & np.isfinite(points[anchor]).all(1)
    if good.sum() < MIN_POINTS:
        return None
    x0, y0, x1, y1 = pixel_box(box, shape)
    reference = np.asarray([(x0 + x1) / 2, (y0 + y1) / 2])
    displacement = np.median(points[slot, good] - points[anchor, good], axis=0)
    return (reference + displacement) / np.asarray([shape[1], shape[0]])


def measure(frames, metadata, plan, pretracked=None):
    if not plan["usable"]:
        return {"usable": False, "reason": plan["reason"]}, {}
    cv2.setNumThreads(2)
    cv2.setRNGSeed(20261031)
    ids = metadata["frames_indices"]
    if len(ids) != len(frames) or any(b < a for a, b in zip(ids, ids[1:])):
        raise ValueError("Tracking frame IDs must match ordered original frames")
    anchor_id = ids[plan["reference_slot"]]
    if "reference_frame_id" in plan and plan["reference_frame_id"] != anchor_id:
        raise ValueError("Grounding/tracking reference identity mismatch")
    # Normalize duplicate padding before tracking, not just before counting edges.
    unique = [i for i, fid in enumerate(ids) if i == 0 or fid != ids[i - 1]]
    ids = [ids[i] for i in unique]
    grays = gray_frames(frames[unique])
    anchor = ids.index(anchor_id)
    tracks = (
        [track(grays, anchor, entity["bbox"]) for entity in plan["entities"]]
        if pretracked is None
        else pretracked
    )
    if len(tracks) != len(plan["entities"]) or any(
        t is not None and (t.ndim != 3 or t.shape[0] != len(grays) or t.shape[2] != 2)
        for t in tracks
    ):
        raise ValueError("Cached point-track shape differs")
    if any(value is None for value in tracks):
        return {"usable": False, "reason": "INSUFFICIENT_VISIBLE_TRACKABLE_POINTS"}, {}
    height, width = grays[0].shape
    scale = np.asarray([width, height], dtype=np.float64)
    fps = metadata["fps"]
    pts = metadata.get("frame_start_seconds")
    times = [float(pts[i]) for i in unique] if pts is not None else [fid / fps for fid in ids]
    if not np.isfinite(times).all() or any(b <= a for a, b in zip(times, times[1:])):
        return {"usable": False, "reason": "INVALID_TRACKING_TIMESTAMPS"}, {}
    valid_intervals = sum(b > a for a, b in zip(ids, ids[1:]))
    entities, arrays = [], {}
    affines = [
        camera_affine(grays[i], grays[i + 1], [t[i] for t in tracks])
        if ids[i + 1] > ids[i]
        else None
        for i in range(len(grays) - 1)
    ]
    for j, (entity, points) in enumerate(zip(plan["entities"], tracks)):
        arrays[f"points_{j}"] = points
        edges = []
        for i, affine in enumerate(affines):
            good = np.isfinite(points[i]).all(1) & np.isfinite(points[i + 1]).all(1)
            if good.sum() < MIN_POINTS or ids[i + 1] <= ids[i]:
                continue
            p, q = points[i, good].astype(np.float64), points[i + 1, good].astype(np.float64)
            raw = np.median(q - p, axis=0) / scale
            residual = (
                None
                if affine is None
                else np.median(q - (p @ affine[:, :2].T + affine[:, 2]), axis=0) / scale
            )
            edges.append(
                {
                    "slots": [i, i + 1],
                    "frame_ids": [ids[i], ids[i + 1]],
                    "time_seconds": [round(times[i], 5), round(times[i + 1], 5)],
                    "tracked_points": int(good.sum()),
                    "image_dx_dy": raw.round(5).tolist(),
                    "background_compensated_dx_dy": None
                    if residual is None
                    else residual.round(5).tolist(),
                }
            )
        reliable = [e for e in edges if e["background_compensated_dx_dy"] is not None]
        minimum = max(3, math.ceil(valid_intervals * 0.25))
        if len(reliable) < minimum:
            return {
                "usable": False,
                "reason": "INSUFFICIENT_CAMERA_SUPPORTED_TRACK_COVERAGE",
                "entity": entity["name"],
                "reliable_edges": len(reliable),
                "required_edges": minimum,
            }, arrays
        displacement = np.asarray([e["background_compensated_dx_dy"] for e in reliable])
        # These are displacements of tracked image points, not 3D object/action labels.
        entities.append(
            {
                "name_proposed_by_planner": entity["name"],
                "reference_box": entity["bbox"],
                "seed_points": int(points.shape[1]),
                "valid_edges": len(edges),
                "camera_supported_edges": len(reliable),
                "sum_supported_image_displacements": displacement.sum(0).round(5).tolist(),
                "trajectory_profile": trajectory_profile(reliable),
                "supported_edges_are_not_assumed_contiguous": True,
                "segments": [
                    reliable[i]
                    for i in np.unique(
                        np.linspace(0, len(reliable) - 1, min(8, len(reliable))).round().astype(int)
                    )
                ],
            }
        )
    relations = []
    if len(tracks) == 2:
        for i in range(len(grays)):
            centers = [
                anchored_center(t, anchor, i, e["bbox"], grays[0].shape)
                for t, e in zip(tracks, plan["entities"])
            ]
            if any(v is None for v in centers):
                continue
            vector = centers[1] - centers[0]
            relations.append(
                {
                    "slot": i,
                    "frame_id": ids[i],
                    "estimated_region_center_b_minus_a_xy": vector.round(5).tolist(),
                    "image_region_center_distance": round(float(np.linalg.norm(vector)), 5),
                }
            )
        if len(relations) < 4:
            return {"usable": False, "reason": "INSUFFICIENT_JOINT_ENTITY_COVERAGE"}, arrays
        relations = [
            relations[i]
            for i in np.unique(
                np.linspace(0, len(relations) - 1, min(8, len(relations))).round().astype(int)
            )
        ]
    return {
        "usable": True,
        "reason": "TRACKED_MEASUREMENTS_NOT_SEMANTIC_CERTIFICATE",
        "measure": plan["measure"],
        "reference_slot": anchor,
        "reference_frame_id": anchor_id,
        "valid_time_intervals": valid_intervals,
        "tracking_frame_ids": ids,
        "coordinate_convention": "x_right_y_down_normalized_by_image_width_height",
        "time_convention": "decoded_frame_start_pts_seconds"
        if pts is not None
        else "frame_index_divided_by_average_fps",
        "entities": entities,
        "relative_measurements": relations,
        "not_certified": [
            "object_identity",
            "3d_motion",
            "contact_or_insertion",
            "action_completion",
            "event_absence",
        ],
    }, arrays


def trajectory_profile(edges):
    """Integrate only a contiguous supported run; never bridge a tracking gap."""
    runs = []
    for edge in edges:
        if not runs or runs[-1][-1]["slots"][1] != edge["slots"][0]:
            runs.append([])
        runs[-1].append(edge)
    run = max(runs, key=lambda v: v[-1]["time_seconds"][1] - v[0]["time_seconds"][0])
    delta = np.asarray([e["background_compensated_dx_dy"] for e in run], dtype=np.float64)
    intervals = np.asarray([e["time_seconds"][1] - e["time_seconds"][0] for e in run])
    if not np.isfinite(delta).all() or np.any(intervals <= 0):
        raise ValueError("Invalid supported trajectory intervals")
    positions = np.vstack((np.zeros((1, 2)), np.cumsum(delta, axis=0)))
    times = [run[0]["time_seconds"][0]] + [e["time_seconds"][1] for e in run]
    selected = np.unique(np.linspace(0, len(run), min(8, len(run) + 1)).round().astype(int))
    energy = np.sum(delta**2 / intervals[:, None], axis=0) / intervals.sum()
    return {
        "contiguous_supported_edges": len(run),
        "all_supported_edges": len(edges),
        "run_time_seconds": [times[0], times[-1]],
        "all_supported_runs": len(runs),
        "net_dx_dy": positions[-1].round(6).tolist(),
        "absolute_travel_xy": np.abs(delta).sum(0).round(6).tolist(),
        "excursion_xy": np.ptp(positions, axis=0).round(6).tolist(),
        "rms_velocity_xy": np.sqrt(energy).round(6).tolist(),
        "camera_compensated_path_length": round(float(np.linalg.norm(delta, axis=1).sum()), 6),
        "time_and_cumulative_xy": [
            [round(times[i], 5), *positions[i].round(6).tolist()] for i in selected
        ],
        "semantic_repetition_count_or_event_identity": "NOT_MEASURED",
    }


def neutralize(measurement, observations, scope):
    import copy

    if not measurement["usable"] or len(observations) != len(measurement["entities"]):
        raise ValueError("Usable tracks require one independent observation each")
    value = copy.deepcopy(measurement)
    value["temporal_scope"] = scope
    for i, (entity, observation) in enumerate(zip(value["entities"], observations)):
        entity.pop("name_proposed_by_planner")
        entity["track_id"] = i
        entity["independent_region_observation"] = observation
    return value


def reader_prompt(original, measurement):
    if not measurement["usable"]:
        raise ValueError(
            "Unreliable measurements must preserve parent, not become absence evidence"
        )
    compact = {
        k: measurement[k]
        for k in ("measure", "coordinate_convention", "temporal_scope", "not_certified")
    }
    compact["tracks"] = [
        {
            "id": e["track_id"],
            "box": e["reference_box"],
            "question_blind_observation": e["independent_region_observation"],
            "supported_edges": [e["camera_supported_edges"], measurement["valid_time_intervals"]],
            "profile": e["trajectory_profile"],
            "sampled_interval_measurements": [
                [*s["time_seconds"], *s["background_compensated_dx_dy"]] for s in e["segments"]
            ],
        }
        for e in measurement["entities"]
    ]
    compact["relative_2d_region_positions"] = measurement["relative_measurements"]
    return (
        "Supplementary observations of tracked PIXELS in the SAME video follow. "
        "A region observer described the actual cropped pixels WITHOUT the question, answer choices, "
        "or proposed entity name. Its descriptions are fallible visual observations, not certified "
        "object identities. Check against the ORIGINAL VIDEO. A tracked patch does not establish "
        "that a queried animal, object, attribute or relation exists. Never copy the question's "
        "premise into a visual fact.\n"
        "Boxes are [left,top,right,bottom] in integer0..1000 image coordinates at the stated "
        "reference time. Cumulative trajectory xy is DISPLACEMENT from a zero origin, not an "
        "absolute object position.\n"
        "Motion statistics apply ONLY to their stated time window. Trajectories use camera-compensated "
        "2D image motion with x right and y down. Absolute travel/excursion retain back-and-forth "
        "movement even when net displacement cancels. These are NOT semantic action repetitions. "
        "A partial window cannot establish full-video counts, global order or event absence. "
        "Use the start/end coverage flags: a window that misses a boundary cannot establish "
        "that boundary's state. For these, use the original video's appropriate time, not the local "
        "trajectory. 2D region distances cannot certify 3D near/far, physical contact, completion "
        "or event identity. Unobserved intervals remain UNKNOWN.\n"
        + json.dumps(compact, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\nResolve the following original evidence query using the video and only relevant observations.\n"
        + original
    )
