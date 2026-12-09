"""Small MuJoCo contact-rich scenarios for S-E1/E2/E3.

These scenes are intentionally benchmark-quality protocol scenes (no robot arm
or camera) so the contact/force layer can be tested independently of the
visual manipulation stack. They never expose simulator state to a policy.
"""
# ruff: noqa: E501

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

Scenario = Literal["S-E1", "S-E2", "S-E3"]

_E1_XML = """
<mujoco model="se1_peg_hole">
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="0.4 0.4 0.01" rgba=".55 .55 .55 1"/>
    <body name="wall_l" pos="-0.014 0 0.012"><geom type="box" size="0.003 0.03 0.012" rgba=".2 .25 .6 1"/></body>
    <body name="wall_r" pos="0.014 0 0.012"><geom type="box" size="0.003 0.03 0.012" rgba=".2 .25 .6 1"/></body>
    <body name="wall_b" pos="0 -0.014 0.012"><geom type="box" size="0.017 0.003 0.012" rgba=".2 .25 .6 1"/></body>
    <body name="peg" pos="0 0 0.12">
      <joint name="px" type="slide" axis="1 0 0" damping="5" range="-0.08 0.08"/>
      <joint name="pz" type="slide" axis="0 0 1" damping="5" range="0.02 0.14"/>
      <geom name="peg" type="cylinder" size="0.006 0.025" rgba=".8 .2 .2 1" mass="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="px" kp="120" ctrlrange="-0.08 0.08"/>
    <position name="az" joint="pz" kp="120" ctrlrange="0.02 0.14"/>
  </actuator>
</mujoco>
"""

_E2_XML = """
<mujoco model="se2_drawer">
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="0.4 0.4 0.01" rgba=".55 .55 .55 1"/>
    <body name="cabinet" pos="0 0 0.08"><geom type="box" size="0.05 0.04 0.04" rgba=".3 .3 .3 1"/></body>
    <body name="drawer" pos="0 0 0.02">
      <joint name="dx" type="slide" axis="1 0 0" damping="2" range="0 0.10"/>
      <geom type="box" size="0.03 0.035 0.012" rgba=".7 .5 .2 1" mass="0.3"/>
    </body>
  </worldbody>
  <actuator><position name="pull" joint="dx" kp="180" ctrlrange="0 0.10"/></actuator>
</mujoco>
"""

# Eight capsule links with slide joints along x; the end link is pulled into a
# routing trough. This is a MuJoCo chain, not a rigid free body.
_E3_XML = """
<mujoco model="se3_cable">
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="0.4 0.4 0.01" rgba=".55 .55 .55 1"/>
    <body name="c0" pos="0 0 0.03">
      <joint name="j0" type="slide" axis="1 0 0" damping="0.3"/>
      <geom type="capsule" fromto="0 0 0 0.035 0 0" size="0.006" rgba=".2 .6 .2 1" mass="0.01"/>
      <body name="c1" pos="0.035 0 0">
        <joint name="j1" type="slide" axis="1 0 0" damping="0.3"/>
        <geom type="capsule" fromto="0 0 0 0.035 0 0" size="0.006" rgba=".2 .6 .2 1" mass="0.01"/>
        <body name="c2" pos="0.035 0 0">
          <joint name="j2" type="slide" axis="1 0 0" damping="0.3"/>
          <geom type="capsule" fromto="0 0 0 0.035 0 0" size="0.006" rgba=".2 .6 .2 1" mass="0.01"/>
          <body name="c3" pos="0.035 0 0">
            <joint name="j3" type="slide" axis="1 0 0" damping="0.3"/>
            <geom type="capsule" fromto="0 0 0 0.035 0 0" size="0.006" rgba=".2 .6 .2 1" mass="0.01"/>
            <body name="c4" pos="0.035 0 0">
              <joint name="j4" type="slide" axis="1 0 0" damping="0.3"/>
              <geom type="capsule" fromto="0 0 0 0.035 0 0" size="0.006" rgba=".2 .6 .2 1" mass="0.01"/>
              <body name="c5" pos="0.035 0 0">
                <joint name="j5" type="slide" axis="1 0 0" damping="0.3"/>
                <geom type="capsule" fromto="0 0 0 0.035 0 0" size="0.006" rgba=".2 .6 .2 1" mass="0.01"/>
                <body name="c6" pos="0.035 0 0">
                  <joint name="j6" type="slide" axis="1 0 0" damping="0.3"/>
                  <geom type="capsule" fromto="0 0 0 0.035 0 0" size="0.006" rgba=".2 .6 .2 1" mass="0.01"/>
                  <body name="c7" pos="0.035 0 0">
                    <joint name="j7" type="slide" axis="1 0 0" damping="0.3"/>
                    <geom type="capsule" fromto="0 0 0 0.035 0 0" size="0.006" rgba=".2 .6 .2 1" mass="0.01"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator><position name="tension" joint="j7" kp="80" ctrlrange="0 0.16"/></actuator>
</mujoco>
"""


@dataclass(frozen=True)
class ContactMujocoResult:
    scene_id: Scenario
    seed: int
    success: bool
    peak_force_n: float
    residual_m: float
    steps: int
    simulator: str = "mujoco-3.3.7"


class ContactMujocoSuite:
    def __init__(self, *, force_limit_n: float = 35.0) -> None:
        self.force_limit_n = force_limit_n

    def run(self, scene_id: Scenario, seed: int) -> ContactMujocoResult:
        rng = random.Random(seed)
        if scene_id == "S-E1":
            xml = _E1_XML
            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            offset = rng.uniform(-0.002, 0.002)
            data.qpos[0] = offset
            data.qpos[1] = 0.12
            steps = 900
            for _index in range(steps):
                # low-gain bring the peg to the hole center while descending
                data.ctrl[0] = 0.0
                data.ctrl[1] = 0.03
                mujoco.mj_step(model, data)
            residual = abs(float(data.qpos[0]))
            force = float(np.max(np.abs(data.actuator_force))) if data.actuator_force.size else 0.0
            success = (
                residual < 0.004 and float(data.qpos[1]) < 0.045 and force < self.force_limit_n
            )
            return ContactMujocoResult(
                scene_id, seed, success, round(force, 4), round(residual, 6), steps
            )
        if scene_id == "S-E2":
            model = mujoco.MjModel.from_xml_string(_E2_XML)
            data = mujoco.MjData(model)
            model.dof_damping[0] = 1.0 + 2.0 * rng.random()
            steps = 800
            for _ in range(steps):
                data.ctrl[0] = 0.09
                mujoco.mj_step(model, data)
            displacement = float(data.qpos[0])
            force = float(np.max(np.abs(data.actuator_force))) if data.actuator_force.size else 0.0
            success = displacement > 0.07 and force < self.force_limit_n
            return ContactMujocoResult(
                scene_id, seed, success, round(force, 4), round(abs(0.09 - displacement), 6), steps
            )
        if scene_id == "S-E3":
            model = mujoco.MjModel.from_xml_string(_E3_XML)
            data = mujoco.MjData(model)
            for _index in range(model.njnt):
                model.dof_damping[_index] = 0.2 + 0.8 * rng.random()
            steps = 700
            for _ in range(steps):
                data.ctrl[0] = 0.12
                mujoco.mj_step(model, data)
            displacement = float(data.qpos[-1])
            force = float(np.max(np.abs(data.actuator_force))) if data.actuator_force.size else 0.0
            success = displacement > 0.06 and force < self.force_limit_n
            return ContactMujocoResult(
                scene_id, seed, success, round(force, 4), round(abs(0.12 - displacement), 6), steps
            )
        raise ValueError(f"unknown contact-rich scene {scene_id!r}")
