"""Empirically check AirSim moveByRollPitchYawThrottleAsync sign conventions and the hover throttle."""
import math
import time
import airsim
from airsim.types import Pose, Vector3r, Quaternionr

c = airsim.MultirotorClient()
c.confirmConnection()
c.reset()
time.sleep(0.5)
c.enableApiControl(True)
c.armDisarm(True)
c.simSetVehiclePose(Pose(Vector3r(100, 0, -3), Quaternionr(0, 0, 0, 1)), ignore_collision=True)
c.moveByVelocityAsync(0, 0, 0, 2).join()


def st():
    k = c.getMultirotorState().kinematics_estimated
    r, p, y = airsim.to_eularian_angles(k.orientation)  # returns (pitch, roll, yaw)
    return k, r, p, y


def settle():
    c.moveToPositionAsync(100, 0, -3, 3).join()
    c.moveByVelocityAsync(0, 0, 0, 1.5).join()


for thr in (0.55, 0.59, 0.62, 0.66):
    settle()
    k0 = c.getMultirotorState().kinematics_estimated
    c.moveByRollPitchYawThrottleAsync(0, 0, 0, thr, 1.0).join()
    k1 = c.getMultirotorState().kinematics_estimated
    print(f"throttle {thr}: dvz_ned/s = {k1.linear_velocity.z_val - k0.linear_velocity.z_val:+.2f}")

for name, args in (("roll +0.2", (0.2, 0, 0)), ("pitch +0.2", (0, 0.2, 0)), ("yaw +0.6", (0, 0, 0.6))):
    settle()
    c.moveByRollPitchYawThrottleAsync(*args, 0.62, 1.0).join()
    k, a0, a1, a2 = st()
    print(f"{name}: v_ned = ({k.linear_velocity.x_val:+.2f}, {k.linear_velocity.y_val:+.2f}, {k.linear_velocity.z_val:+.2f}), "
          f"to_eularian(pitch,roll,yaw) = ({a0:+.2f}, {a1:+.2f}, {a2:+.2f})")
c.moveByVelocityAsync(0, 0, 0, 1).join()
