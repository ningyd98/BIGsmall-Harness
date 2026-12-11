"""Public atomic task vocabulary for the everyday benchmark."""

from __future__ import annotations

LAPTOP_STEPS = ("APPROACH_LIP", "HINGE_OPEN_ARC")
POUR_STEPS = ("GRASP_HANDLE", "ALIGN_SPOUT", "POUR_LIQUID", "RETURN_VESSEL")
SOCKET_STEPS = ("PICK_PLUG", "PRE_ALIGN_SOCKET", "INSERT_PLUG_COMPLIANT")

_BASE_ROUTES = {"S-F1": LAPTOP_STEPS, "S-F2": POUR_STEPS, "S-F3": SOCKET_STEPS}

EVERYDAY_SKILL_SPECS: dict[str, str] = {
    "STABILIZE_BASE": "{}. Left arm supports the marked patch.",
    "RELEASE_STABILIZE": "{}. Left arm releases the support.",
    "APPROACH_LIP": "{}. Approach and grip the cyan lid lip.",
    "HINGE_OPEN_ARC": '{"target_angle_deg": number}. Use the requested opening angle.',
    "HINGE_CLOSE_ARC": "{}. Close the lid after opening.",
    "GRASP_HANDLE": "{}. Grip the green kettle handle.",
    "ALIGN_SPOUT": "{}. Align the spout over the color named in the task.",
    "POUR_LIQUID": "{}. Tilt about the spout while monitoring the receiving cup.",
    "RETURN_VESSEL": "{}. Return the kettle upright to the table.",
    "PICK_PLUG": "{}. Grip the loose plug.",
    "PRE_ALIGN_SOCKET": '{"slot": "slot_a" or "slot_b"}. Choose the visible free slot.',
    "INSERT_PLUG_COMPLIANT": "{}. Insert into the previously selected free slot.",
}


def everyday_route(scene_id: str, variant: str) -> tuple[str, ...]:
    route = _BASE_ROUTES.get(scene_id.removesuffix("b"), ())
    if not route:
        return ()
    if variant == "laptop_open_close":
        route = (*route, "HINGE_CLOSE_ARC")
    if scene_id.endswith("b"):
        route = ("STABILIZE_BASE", *route, "RELEASE_STABILIZE")
    return route
