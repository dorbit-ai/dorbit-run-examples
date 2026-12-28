"""Render and check one synthetic MuJoCo frame on a headless machine."""

import os

import mujoco
import numpy as np


def main():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><light pos="0 0 2"/>'
        '<geom type="sphere" size=".3" rgba="1 .1 .1 1"/>'
        '</worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=96, width=128) as renderer:
        renderer.update_scene(data)
        frame = renderer.render()
        if frame.shape != (96, 128, 3) or np.std(frame) <= 3 or frame.max() <= 30:
            raise RuntimeError("Expected a nonblank 128 by 96 RGB frame")
        print(os.environ.get("MUJOCO_GL", "default"), mujoco.__version__, frame.shape)


if __name__ == "__main__":
    main()
