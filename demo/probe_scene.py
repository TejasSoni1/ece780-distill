"""One-off probe of the AirSim Blocks scene: where is the static geometry (to place the obstacle course in open ground)."""
import airsim

c = airsim.MultirotorClient()
c.confirmConnection()
xs, ys = [], []
kinds = {}
for o in c.simListSceneObjects():
    if o.startswith(("Ground", "drone", "BP_PIP", "PostProcess", "Lightmass", "Sphere", "Atmos", "Camera", "External",
                     "PlayerCamera", "Weather", "Exponential", "SkyLight", "Light", "BP_Sky", "Directional")):
        continue
    p = c.simGetObjectPose(o).position
    s = c.simGetObjectScale(o)
    if p.x_val != p.x_val or (p.x_val == 0 and p.y_val == 0):
        continue
    k = o.rsplit("_", 1)[0]
    kinds[k] = kinds.get(k, 0) + 1
    xs.append((p.x_val - 5 * s.x_val / 10 * 10 / 10, p.x_val + s.x_val / 2))
    ys.append((p.y_val - s.y_val / 2, p.y_val + s.y_val / 2))
print(kinds)
print("x range", min(a for a, _ in xs), max(b for _, b in xs))
print("y range", min(a for a, _ in ys), max(b for _, b in ys))
