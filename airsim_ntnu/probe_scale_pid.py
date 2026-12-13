"""Quick probe: test scaling AirSim's Quadrotor1 to match NTNU's 0.45 m quad + tuning velocity PID."""
import math
import time
import airsim
import numpy as np
from airsim.types import DrivetrainType, PIDGains, Pose, Quaternionr, Vector3r, VelocityControllerGains, YawMode


def main():
    c = airsim.MultirotorClient()
    c.confirmConnection()
    c.reset()
    time.sleep(0.3)
    c.enableApiControl(True, "drone")
    c.armDisarm(True, "drone")

    objs = [o for o in c.simListSceneObjects() if any(k in o.lower() for k in ("drone", "quad", "pawn", "simple", "flying"))]
    print("Vehicle objects:", objs)
    print("drone scale before:", c.simGetObjectScale("drone"))
    ok = c.simSetObjectScale("drone", Vector3r(0.5, 0.5, 0.5))
    print("set scale 0.5:", ok, "after:", c.simGetObjectScale("drone"))

    start = Pose(Vector3r(100, 0, -3), Quaternionr(0, 0, 0, 1))
    c.simSetVehiclePose(start, True, "drone")
    c.moveByVelocityAsync(0, 0, 0, 0.5, vehicle_name="drone").join()
    c.simSetVehiclePose(start, True, "drone")
    c.simPause(True)

    for m in ((0.18, 0, -0.03), (0.24, 0, 0.0), (0.30, 0, 0.0), (0.35, 0, 0.0)):
        worst = 999.0
        for pf in (-math.pi / 3, 0.0, math.pi / 3):
            for yf in (-math.pi / 4, 0.0, math.pi / 4):
                c.simSetCameraPose("active_cam", Pose(Vector3r(*m), airsim.to_quaternion(-pf, 0, -yf)), "drone")
                c.simContinueForTime(0.02)
                while not c.simIsPause():
                    time.sleep(0.002)
                d = np.asarray(airsim.get_pfm_array(c.simGetImages([airsim.ImageRequest("active_cam", 1, True, False)], "drone")[0]), np.float32)
                worst = min(worst, float(np.min(d)))
        print(f"scale=0.5 mount={m} -> worst_min_d={worst:.3f} m")

    for kp in (0.2, 0.5, 0.8):
        c.simPause(False)
        c.setVelocityControllerGains(VelocityControllerGains(x_gains=PIDGains(kp, 0, 0), y_gains=PIDGains(kp, 0, 0), z_gains=PIDGains(2.0, 0, 0)), "drone")
        c.simSetVehiclePose(start, True, "drone")
        c.moveByVelocityAsync(0, 0, 0, 0.5, vehicle_name="drone").join()
        c.simSetVehiclePose(start, True, "drone")
        c.simPause(True)
        for _ in range(10):
            c.moveByVelocityAsync(1, 0, 0, 0.2, DrivetrainType.MaxDegreeOfFreedom, YawMode(True, 0), "drone")
            c.simContinueForTime(0.1)
            while not c.simIsPause():
                time.sleep(0.002)
        k = c.getMultirotorState("drone").kinematics_estimated
        print(f"kp={kp}: 1.0s step -> dx={k.position.x_val - 100:.2f} m, vx={k.linear_velocity.x_val:.2f} m/s")
    c.simPause(False)


if __name__ == "__main__":
    main()
