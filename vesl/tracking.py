"""Consecutive original-frame tracking window; never change the MLLM frame plan."""

import hashlib
import math
from pathlib import Path

import numpy as np


def image_sha(frame):
    digest = hashlib.sha256()
    digest.update(str((frame.shape, str(frame.dtype))).encode())
    digest.update(np.ascontiguousarray(frame).tobytes())
    return digest.hexdigest()


def window_ids(total, anchor, fps, half_seconds=2.0, max_frames=129):
    if type(total) is not int or total < 1 or type(anchor) is not int or not 0 <= anchor < total:
        raise ValueError("Invalid original video/reference identity")
    if not math.isfinite(fps) or fps <= 0 or max_frames < 3 or max_frames % 2 != 1:
        raise ValueError("Invalid consecutive-window configuration")
    radius = min(max(1, round(fps * half_seconds)), (max_frames - 1) // 2)
    return list(range(max(0, anchor - radius), min(total - 1, anchor + radius) + 1))


def decode(path, native, config):
    from decord import VideoReader, cpu

    reader = VideoReader(str(Path(path)), ctx=cpu(0), num_threads=1, fault_tol=0)
    slots = native["metadata"]["frames_indices"]
    native_slot = len(slots) // 2
    anchor = slots[native_slot]
    fps = float(reader.get_avg_fps())
    if abs(fps - native["metadata"]["fps"]) > 1e-6:
        raise ValueError("Tracking and native decode frame rates differ")
    ids = window_ids(
        len(reader), anchor, fps, config["tracking_half_seconds"], config["tracking_max_frames"]
    )
    frames = reader.get_batch(ids).asnumpy()
    local_slot = ids.index(anchor)
    np.testing.assert_array_equal(frames[local_slot], native["frames"][native_slot])
    times = np.asarray(reader.get_frame_timestamp(ids), dtype=np.float64)
    if times.shape != (len(ids), 2) or not np.isfinite(times).all():
        raise ValueError("Invalid actual tracking timestamps")
    metadata = {"frames_indices": ids, "fps": fps, "frame_start_seconds": times[:, 0].tolist()}
    video_times = np.asarray(reader.get_frame_timestamp([0, len(reader) - 1]), dtype=np.float64)
    if (
        video_times.shape != (2, 2)
        or not np.isfinite(video_times).all()
        or video_times[-1, 1] <= video_times[0, 0]
    ):
        raise ValueError("Invalid full-video timestamps")
    return {
        "frames": frames,
        "metadata": metadata,
        "reference_slot": local_slot,
        "reference_frame_id": anchor,
        "reference_image": frames[local_slot],
        "reference_image_sha256": image_sha(frames[local_slot]),
        "native_reference_slot": native_slot,
        "all_tracking_frames_consecutive": True,
        "scope": {
            "source_video_frames": len(reader),
            "reference_frame_id": anchor,
            "reference_time_seconds": float(times[local_slot, 0]),
            "video_time_seconds": [float(video_times[0, 0]), float(video_times[-1, 1])],
            "measured_window_seconds": [float(times[0, 0]), float(times[-1, 1])],
            "includes_video_start": ids[0] == 0,
            "includes_video_end": ids[-1] == len(reader) - 1,
        },
    }
