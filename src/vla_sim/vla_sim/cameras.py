"""Camera inputs: which scene camera feeds each image slot of the model.

A model declares its image slots in configs/models.yaml (`image_slots`); every declared slot is required and
must be fed by a real scene camera (no blank images). The scene config's `cameras:` entries only provide
defaults (prim, resolution, topic, frame id) for slots with the same name.

Topic per slot: the scene's `cameras.<slot>.topic` if given, else /vla/<slot>/image_raw. The bridge node
uses the same rule (vla_node.py), so a new slot needs no extra ROS configuration.
"""
from __future__ import annotations

import omni.usd
from pxr import Usd, UsdGeom

DEFAULT_RESOLUTION = (1280, 720)
VIEWPORT_PREFIX = "/OmniverseKit_"       # Kit's own viewport cameras (Perspective, Top, ...)


def slot_topic(scene_cfg: dict, slot: str) -> str:
    return (scene_cfg.get("cameras") or {}).get(slot, {}).get("topic", f"/vla/{slot}/image_raw")


def scan_cameras(stage) -> list[str]:
    """Paths of all camera prims in the stage, except Kit's viewport cameras."""
    out = []
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        path = str(p.GetPath())
        if path.startswith(VIEWPORT_PREFIX) or path.startswith("/Render"):
            continue
        if p.IsA(UsdGeom.Camera):
            out.append(path)
    return out


class CameraInputs:
    def __init__(self, scene_cfg: dict):
        self.scene = scene_cfg
        self.robot_root = (scene_cfg.get("robot") or {}).get("articulation", "")
        self.cameras: list[str] = []
        self.choice: dict[str, str] = {}     # slot -> camera prim path (kept across model switches)
        self.message = ""

    # -- detection -----------------------------------------------------------------------------------
    def scan(self, stage=None) -> list[str]:
        stage = stage or omni.usd.get_context().get_stage()
        self.cameras = scan_cameras(stage) if stage is not None else []
        self.choice = {s: c for s, c in self.choice.items() if c in self.cameras}
        self.message = f"{len(self.cameras)} camera(s) in the scene" if self.cameras else "no cameras in the scene"
        return self.cameras

    def on_robot(self, prim: str) -> bool:
        return bool(self.robot_root) and (prim == self.robot_root or prim.startswith(self.robot_root + "/"))

    # -- assignment ------------------------------------------------------------------------------------
    def default_for(self, slot: str, kind: str | None) -> str | None:
        preset = (self.scene.get("cameras") or {}).get(slot, {}).get("prim")
        if preset in self.cameras:
            return preset
        if kind == "wrist":
            pool = [c for c in self.cameras if self.on_robot(c)]
        else:
            pool = [c for c in self.cameras if not self.on_robot(c)]
        return (pool or self.cameras or [None])[0]

    def get(self, slot: str, kind: str | None = None) -> str | None:
        """Camera for a slot; a slot always has one while the scene has cameras (there is no 'none')."""
        if self.choice.get(slot) not in self.cameras:
            prim = self.default_for(slot, kind)
            if prim is None:
                self.choice.pop(slot, None)
                return None
            self.choice[slot] = prim
        return self.choice[slot]

    def set(self, slot: str, prim: str) -> None:
        if prim not in self.cameras:
            raise ValueError(f"{prim} is not a camera in this scene")
        self.choice[slot] = prim

    def resolve(self, slots: dict[str, dict]) -> dict[str, dict]:
        """Capture config for the model's slots: {slot: {prim, resolution, topic, frame_id}}.

        Raises if a required slot cannot be fed (the scene has no camera, or a chosen camera was removed).
        """
        stage = omni.usd.get_context().get_stage()
        scene_cams = self.scene.get("cameras") or {}
        out = {}
        for slot, spec in slots.items():
            prim = self.get(slot, spec.get("kind"))
            label = spec.get("label", slot)
            if prim is None:
                raise RuntimeError(f"the model needs a '{label}' image but the scene has no cameras")
            if stage is None or not stage.GetPrimAtPath(prim).IsValid():
                raise RuntimeError(f"camera {prim} for the '{label}' input no longer exists (press Rescan cameras)")
            own = scene_cams.get(slot, {})
            if own.get("prim") == prim and own.get("resolution"):
                res = own["resolution"]
            else:   # another scene camera entry with the same prim, else the default
                res = next((c["resolution"] for c in scene_cams.values()
                            if c.get("prim") == prim and c.get("resolution")), DEFAULT_RESOLUTION)
            out[slot] = {"prim": prim, "resolution": [int(res[0]), int(res[1])],
                         "topic": slot_topic(self.scene, slot), "frame_id": own.get("frame_id", f"{slot}_camera")}
        return out

    def warnings(self, slots: dict[str, dict]) -> list[str]:
        """Not errors: the user may run unusual setups on purpose, but should know the model may not cope."""
        out = []
        chosen = {}
        for slot, spec in slots.items():
            prim = self.get(slot, spec.get("kind"))
            if prim is None:
                continue
            label = spec.get("label", slot)
            if spec.get("kind") == "wrist" and not self.on_robot(prim):
                out.append(f"'{label}' expects a gripper-mounted camera; {prim.rsplit('/', 1)[-1]} is not on the robot")
            if spec.get("kind") == "exterior" and self.on_robot(prim):
                out.append(f"'{label}' expects a fixed camera; {prim.rsplit('/', 1)[-1]} moves with the robot")
            chosen.setdefault(prim, []).append(label)
        for prim, labels in chosen.items():
            if len(labels) > 1:
                out.append(f"{prim.rsplit('/', 1)[-1]} feeds several inputs ({', '.join(labels)})")
        return out
