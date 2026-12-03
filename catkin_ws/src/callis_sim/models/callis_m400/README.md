# CALLIS airframe assets

`meshes/yunque-M.dae` is derived from the public SUPER display mesh at
[`hku-mars/SUPER`](https://github.com/hku-mars/SUPER), commit
`2ad3419c127a617c6d7df6925e81a14175a9c096`, original path
`mars_uav_sim/perfect_drone_sim/meshes/yunque-M.dae`. It declares `meter` and
`Z_UP`, and its Collada node rotates the source axes into the simulation frame.
The node's 0.0012 scale renders the diagonal rotor spacing at about 0.337 m.
The SDF applies a further `5/6` visual scale, bringing the propeller centres to
about 0.099 m from the body axes, consistent with a 280 mm diagonal spacing.
This is a display-mesh normalization checked against the published SUPER
dimension, not a claim that the SolidWorks assembly has been measured in this
workspace.

The body mesh retains the original SUPER MID-360 and all geometry in both
upstream LiDAR material groups. The housing uses a satin dark grey finish and
the optical dome uses light blue. These materials are assigned to the
sensor components separately from the surrounding hardware. The motor
housings use satin graphite, and the propellers use low-gloss white. The
MID-360 sideplate (`mars_logo`) shares the housing material.
The separately rendered
third-party housing has been retired. The fixed LiDAR link carries the 265 g
payload, body and dome collisions, and the optional ray and IMU plugins.
The scan origin is an estimate inside the dome, at (0.0002, -0.0017, 0.085) m
in body FLU coordinates. The collision box begins at z=0.041 m, near the
housing base. The scan origin is not a measured physical calibration.

The split landing gear retains the normalized upstream coordinates and its
dark finish. Two contact rails follow the visible rails, with collision
bottoms at z=-0.1009 m. Body, arms, motor housings, landing gear, and LiDAR
use separate geometric primitives. Rotors use swept cylinders sized to
the visible blades. These shapes approximate the exterior without requiring
triangle-mesh contacts for a dynamic rigid body.

The normalized 280 mm diagonal layout remains symmetric in XY. The extracted
three-blade propellers mount under their motors as in the SUPER mesh. Their
rotation, swept envelope and Gazebo thrust positions share z=-0.025 m.
The carbon-fibre material uses the local `meshes/carbon_fiber.png` texture.

The 1.5 kg reference is the
SUPER takeoff mass. The first-pass inertia tensor uses a uniform rigid-box
estimate over the original display-mesh envelope (0.415 m × 0.453 m × 0.243 m);
the renderer offsets the central-body inertial center to balance the modeled
IMU, rotor, GPS, LiDAR, and depth-camera mass moments around `base_link`. These
are conservative simulation estimates, not CAD-derived mass properties. Link
mass split and payload inertias are also engineering estimates.

The optional MID-360 scan pattern and Gazebo Classic plugin are pinned in
`catkin_ws/src/livox_laser_simulation/README.md`. The sensor mesh, scan CSV,
mass, pose, and camera extrinsics are documented with their source under the
`lidar/` directory and `config/sensor_frames.json`.

The Gazebo MID-360 ray sensor and the Livox plugin both cap returns at **50 m**,
matching `det_range: 50.0` in `third_party/FAST_LIO/config/marsim.yaml`. The RGB
camera keeps its `<far>30.0</far>` clip; the 50 m cap applies only to LiDAR.
Bags recorded on 2026-11-26 (including the 7 m gap-rescan baseline) predate this
change and were captured under the legacy 30 m cap, so they must not be treated
as 50 m-range data. No generated `.sdf` is checked in under this directory;
`shfiles/start.sh` renders `callis.sdf.jinja` through
`scripts/render_callis_sdf.py` into a fresh per-run temporary directory, so the
next SITL launch automatically uses the updated 50 m cap (no manual rebuild).

The CALLIS PX4 airframe uses `MPC_XY_P=1.5` and
`MPC_XY_VEL_D_ACC=0.35`. A LiDAR validation run reached maximum horizontal
error 0.233 m, height error 0.093 m, and tilt 0.65 degrees during a 10 s hover;
settling took 34.9 simulated seconds and its climb transient reached 0.677 m
from the start position. The checked-in bag's recorded flight settled for
42.0 simulated seconds and measured 0.150 m horizontal error, 0.218 m height
error, and 0.34 degrees tilt during the hover. That flight's height error is
0.018 m above the plan's first-pass limit, and repeated LiDAR flights show
variable horizontal/vertical settling. The same gains with GPS and no LiDAR
produced 0.254 m horizontal error, 0.096 m height error, and 1.31 degrees tilt
after 8.1 simulated seconds of settling; both the recorded LiDAR run and the
no-LiDAR run landed and disarmed. These results describe the current
low-density LiDAR simulation profile, not a high-speed vehicle dynamics model.

## Parameter provenance audit

| Parameter | Current value or method | Provenance and status |
| --- | --- | --- |
| Total takeoff mass | 1.5 kg target | SUPER paper reference. The SDF's central-body mass is a residual after assigning estimated IMU/rotor, the always-installed MID-360 and optional payload masses; the split is not a measured bill of materials. |
| Rotor geometry | `|x| = |y| = 0.099 m`, rotor link `z = -0.025 m` | X-layout estimate from 280 mm diagonal spacing. XY uses the 280 mm reference, and Z comes from the normalized display mesh. Gazebo applies thrust at the rotor links. |
| Body inertia | Uniform-box estimate from 0.415 × 0.453 × 0.243 m | Engineering estimate based on the original display-mesh envelope, not SolidWorks mass properties. It has deliberately not been scaled with the appearance-only mesh correction and needs replacement after CAD mass distribution is available. |
| Motor and rotor coefficients | `maxRotVelocity=1100`, `motorConstant=5.84e-6`, `momentConstant=0.06`, time constants 0.0125/0.025 s, drag coefficients in `callis.sdf.jinja` | PX4 Gazebo Classic Iris baseline. These have no F90 KV1300 plus HQ 7×4×3 bench curve in this project, so treat them as uncalibrated estimates. |
| MID-360 housing | 0.265 kg, 65 × 65 × 60 mm | Manufacturer specification. The simulation's 4,000 points/scan at 10 Hz and 50 m Gazebo range cap are a low-cost rendering profile, not the sensor's full output specification. The cap matches FAST-LIO `marsim.yaml` `det_range: 50.0`; bags recorded on 2026-11-26 used the earlier 30 m cap. |
| World stepping and contact | 4 ms, 250 Hz, ODE 100 iterations; ground `mu=100`, `mu2=50` | Step and rate follow the PX4 Classic baseline; the 100 ODE iterations and high ground friction are local CALLIS/Husky stability choices, not SUPER hardware measurements. |

References: [SUPER paper](https://doi.org/10.1126/scirobotics.ado6187),
[PX4 Gazebo Classic Iris model](https://github.com/PX4/PX4-SITL_gazebo-classic/blob/main/models/iris/iris.sdf.jinja),
and [Livox MID-360 specifications](https://www.livoxtech.com/mid-360/specs).
