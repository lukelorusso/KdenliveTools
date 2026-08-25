"""
Native Kdenlive speed changes.

Applies the SAME mechanism Kdenlive's own "Change Speed" clip feature
uses under the hood (MLT's "timewarp" producer service), so a speed
change made by this script shows up identically if you later right-click
the clip in Kdenlive and open "Change Speed": same percentage, same
"Compensate pitch" checkbox state. Nothing is re-encoded - this is a
pure, non-destructive XML change (used whenever the final output is NOT
--contiguous; see render.py for the baked/--contiguous case).

MLT timewarp basics (reverse-engineered from real Kdenlive project
files): a producer with mlt_service="timewarp" and resource
"<speed>:<original_resource>" plays the original file at `speed`x.
Frame N of the warped producer corresponds to frame N*speed of the
original - so a frame range [in, out] on the ORIGINAL timeline becomes
[round(in/speed), round(out/speed)] on the warped one.
"""

import xml.etree.ElementTree as ET

from .kdenlive_project import register_new_bin_clip
from .timecode import make_time_converters


def warp_frame(frame, speed):
    """Map an original-timeline frame number to its warped equivalent."""
    return round(frame / speed)


def warp_range(in_frames, out_frames, speed):
    """Map an inclusive [in, out] original frame range to its warped one."""
    new_in = warp_frame(in_frames, speed)
    new_out = warp_frame(out_frames + 1, speed) - 1
    return new_in, max(new_in, new_out)


def build_timewarp_producer(producer_id, resource, speed, compensate_pitch, out_frames, fps):
    """Build a <producer> using MLT's 'timewarp' service - equivalent to
    what Kdenlive's "Change Speed" dialog creates for a clip."""
    _, frames_to_tc = make_time_converters(fps)
    producer = ET.Element(
        "producer",
        {"id": producer_id, "in": frames_to_tc(0), "out": frames_to_tc(out_frames)},
    )
    properties = [
        ("resource", f"{speed:.6f}:{resource}"),
        ("mlt_service", "timewarp"),
        ("warp_speed", repr(speed)),
        ("warp_resource", resource),
        ("warp_pitch", "1" if compensate_pitch else "0"),
        ("length", str(out_frames + 1)),
        ("eof", "pause"),
    ]
    for name, value in properties:
        prop = ET.SubElement(producer, "property", {"name": name})
        prop.text = value
    return producer


def _unique_id(root, prefix):
    existing = {el.get("id") for el in root.iter() if el.get("id") is not None}
    i = 0
    while f"{prefix}{i}" in existing:
        i += 1
    return f"{prefix}{i}"


def apply_speed_to_refs(root, refs, speed, compensate_pitch, fps):
    """Redirect a list of ClipRef-like objects (with .resource, .in_frames,
    .out_frames) through shared timewarp producers, one per distinct
    resource. Mutates each ref's chain_id/in_frames/out_frames in place to
    point at the new warped producer and warped frame range. Inserts the
    new <producer> elements into the tree (right before the first
    <playlist>, matching where Kdenlive places clip producers).
    """
    insert_at = next((i for i, el in enumerate(root) if el.tag == "playlist"), len(list(root)))

    by_resource = {}
    for ref in refs:
        by_resource.setdefault(ref.resource, []).append(ref)

    for resource, group in by_resource.items():
        warped = [warp_range(ref.in_frames, ref.out_frames, speed) for ref in group]
        max_out = max(out for _, out in warped)
        producer_id = _unique_id(root, "warpclip")
        producer_el = build_timewarp_producer(producer_id, resource, speed, compensate_pitch, max_out, fps)
        root.insert(insert_at, producer_el)
        insert_at += 1
        register_new_bin_clip(root, producer_el)
        for ref, (new_in, new_out) in zip(group, warped):
            ref.chain_id = producer_id
            ref.in_frames = new_in
            ref.out_frames = new_out
