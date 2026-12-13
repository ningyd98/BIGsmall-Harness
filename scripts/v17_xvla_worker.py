"""Isolated XPolicyLab X-VLA process. Only stdin/stdout carry length-bounded RGB and EE."""

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
KEYS = ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state")
PIXELS = 3 * 480 * 640 * 3


def process_mib():
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    return sum(
        int(data[1])
        for row in rows.splitlines()
        if (data := row.split(","))[0].strip() == str(os.getpid())
    )


class Worker:
    def __init__(self, checkpoint):
        from XPolicyLab.policy.X_VLA.model import Model

        torch.manual_seed(0)
        # Bound the allocator before loading parameters. Keep room for CUDA and driver memory.
        torch.cuda.set_per_process_memory_fraction(
            5350 * 2**20 / torch.cuda.get_device_properties(0).total_memory
        )
        self.model = Model(
            dict(
                model_path=str(checkpoint),
                processor_path=str(checkpoint),
                action_type="ee",
                device="cuda",
                domain_id=0,
                steps=10,
            )
        )
        self.model.reset()
        self.after_load = process_mib()

    def infer(self, text, images, state, *, joints=None):
        if images.shape != (3, 480, 640, 3) or state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("invalid online input")
        robot = dict(zip(KEYS, np.split(state, [7, 8, 15]), strict=True))
        if joints is not None:
            if joints.shape != (14,) or not np.array_equal(joints[[6, 13]], state[[7, 15]]):
                raise ValueError("inconsistent dummy proprioception")
            robot.update(left_arm_joint_state=joints[:6], right_arm_joint_state=joints[7:13])
        self.model.update_obs(
            {
                "vision": {key: {"color": im} for key, im in zip(CAMERAS, images, strict=True)},
                "instruction": text,
                "state": robot,
            }
        )
        # The reference adapter consumes the head view. Exercise all three slots for the
        # coexistence gate, preserving the adapter's native encoding for paired episodes.
        if joints is not None:
            self.model.observation_window[0]["images"] = list(images)
        with torch.inference_mode():
            actions = self.model.get_action()
        frames = np.stack([np.concatenate([a[key] for key in KEYS]) for a in actions])
        if (
            frames.ndim != 2
            or not 0 < len(frames) <= 256
            or frames.shape[1] != 16
            or not np.isfinite(frames).all()
        ):
            raise ValueError("invalid trajectory")
        return frames.astype("<f4")


def dummy(worker):
    start = time.monotonic()
    joints = np.zeros(14, np.float32)
    joints[6::7] = 1
    # This checkpoint consumes EE poses and apertures, in addition to the native joint packet.
    state = np.array(
        [
            -0.3,
            -0.35,
            0.92,
            2**-0.5,
            0,
            0,
            2**-0.5,
            joints[6],
            0.3,
            -0.35,
            0.92,
            2**-0.5,
            0,
            0,
            2**-0.5,
            joints[13],
        ],
        dtype=np.float32,
    )
    y = worker.infer("Move the object.", np.zeros((3, 480, 640, 3), np.uint8), state, joints=joints)
    torch.cuda.synchronize()
    return dict(
        pid=os.getpid(),
        input_rgb=[3, 480, 640, 3],
        input_joint_dim=len(joints),
        input_ee_dim=len(state),
        output_shape=list(y.shape),
        dtype=str(y.dtype),
        after_load_mib=worker.after_load,
        after_inference_mib=process_mib(),
        allocated_peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_peak_bytes=torch.cuda.max_memory_reserved(),
        inference_s=round(time.monotonic() - start, 4),
        torch_version=torch.__version__,
    )


def serve(worker, output):
    stream = sys.stdin.buffer
    while header := stream.read(4):
        length = struct.unpack("<I", header)[0]
        if not 0 < length <= 16384:
            raise ValueError("invalid prompt length")
        text = stream.read(length).decode("utf8")
        state = np.frombuffer(stream.read(64), dtype="<f4").copy()
        images = np.frombuffer(stream.read(PIXELS), dtype=np.uint8).reshape(3, 480, 640, 3)
        y = worker.infer(text, images, state)
        if torch.cuda.mem_get_info()[0] < 1300 * 2**20:
            raise RuntimeError("GPU reserve reached")
        output.write(struct.pack("<I", len(y)) + y.tobytes())
        output.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--probe", type=Path)
    args = p.parse_args()
    # Keep even native stdout diagnostics out of the binary channel.
    channel = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with channel, redirect_stdout(sys.stderr):
        worker = Worker(args.checkpoint)
        if args.probe:
            args.probe.write_text(json.dumps(dummy(worker), indent=2))
        else:
            serve(worker, channel)


if __name__ == "__main__":
    main()
