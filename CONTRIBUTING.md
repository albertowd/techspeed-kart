# Contributing to techspeed-kart

How the karts are made and built: the repository's layout, the tools, the sources and what each converter expects.
For what the mod is and how to install it, see the [README](README.md).

## Folders

| Folder | What is in it |
|---|---|
| `source/` | The karts' sources: `rental/` (v2) and `rental_v1/`, each a multi-piece `.blend` (with an `.fbx` copy) and its textures (with kart 1's livery), and `logos/` (the Velopark logo the liveries carry, and Techspeed's badge and T, `logo.png` and `icon.png`). Both games are built from these. See [Sources](#sources). |
| `tools/` | Python scripts that make the sources, convert them to each game, paint the liveries and render the pictures. `tools/dev/` holds the checks and the photo-matching tools, `tools/fonts/` the Techspeed lettering's fonts (OFL). |
| `references/` | Photos and videos of the real karts the model is made from, and the GoKart 0.5c mod archive (`GoKart_0.5c.7z`, whose sound banks the Assetto Corsa karts use; downloaded from [overtake.gg](https://www.overtake.gg/threads/gokart.138738/); replace it here when GoKart is updated there). |
| `docs/` | The pictures in the README, which the overtake.gg page uses too, and `social_preview.jpg`, the repository's picture on GitHub (Settings, Social preview). |
| `overtake/` | The overtake.gg description; its `Version:` line is the mod's version. `CHANGELOG.md`, in the root folder, lists what changed in each version. |
| `.github/workflows/` | The release build, from a version tag on `main`. |

The `.blend`, `.fbx`, `.kn5`, `.dds` and `.7z` files and the source textures are stored with Git LFS. Install
[Git LFS](https://git-lfs.com) before cloning.

## Setting up

The tools need Python 3.13 and the packages in `requirements.txt` (`bpy` is Blender as a Python module):

```
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

They also read files that are kept out of the repository:

| Path | What it is | How to get it back |
|---|---|---|
| `reference/GoKart_0.5c/` | The files the Assetto Corsa build takes from the GoKart 0.5c mod: its sound banks. | `7z x references/GoKart_0.5c.7z -oreference/GoKart_0.5c gokart125/sfx gokart390/sfx -r` |
| `build/` | The built karts, the painted liveries and the archives. | `python tools/build_all.py` |

## Building

```
.venv\Scripts\python tools\build_all.py                 # pictures, both games and the archives in build/dist
.venv\Scripts\python tools\build_all.py --no-previews   # skip the livery preview renders
.venv\Scripts\python tools\build_all.py --regen-source  # throw the .blend sources away and make them again
.venv\Scripts\python tools\build_all.py --release       # every livery (36 per version), as a release ships
.venv\Scripts\python tools\render_docs.py               # the pictures in docs/ (screens, liveries, social preview)
```

It makes, with the same names in every version (BeamNG's rule for mod zips: letters, digits, `-` and `_` only,
no version, so an update replaces the old zip in the mods folder):

- `build/dist/techspeed_kart_ac.7z`: the six Assetto Corsa rentals as `content/cars/<kart>`.
- `build/dist/techspeed_kart_beamng.zip`: one BeamNG.drive vehicle (`vehicles/techspeed_kart`) with the
  six rentals as configurations.

Nothing is copied into the games; the unpacked builds are in `build/ac` and `build/beamng`. Install the archives by
hand to try them (see the README).

A local build carries one livery per kart (number 1 of each fleet), to keep it quick. `.github/workflows/build.yml`
runs only for a release, which carries the full fleets (see [Making a release](#making-a-release)).

| Kart | AC folder | BeamNG config |
|---|---|---|
| Techspeed Rental v2 9hp | `techspeed_rental_9hp` | `rental_9hp` |
| Techspeed Rental v2 11hp | `techspeed_rental_11hp` | `rental_11hp` |
| Techspeed Rental v2 13hp | `techspeed_rental_13hp` | `rental_13hp` |
| Techspeed Rental v1 9hp | `techspeed_rental_v1_9hp` | `rental_v1_9hp` |
| Techspeed Rental v1 11hp | `techspeed_rental_v1_11hp` | `rental_v1_11hp` |
| Techspeed Rental v1 13hp | `techspeed_rental_v1_13hp` | `rental_v1_13hp` |

Engine curves, weights, gearing, brakes, fuel and tyre grip are in `tools/cars.py`. The racing kart's definitions stay
there too but it isn't built for now (`cars.BUILD_VARIANTS`).

## Making a release

Every release follows these rules; don't tag until all three hold:

1. **The changelog is consolidated.** Everything under `[Unreleased]` in `CHANGELOG.md` moves into the release's own
   section, `## [<version>] - <date>` (the version being released, dated the day it is tagged), with a new empty
   `[Unreleased]` above it and the compare links at the bottom pointing to the new tag. Only finished work goes in:
   what is half done or doesn't work yet goes back to `TODO.md`, not into the release notes. One line per change,
   written for the players, each said once (a fix to something new in the same release is not a line of its own).
2. **Every picture is up to date.** Render them again from the release's sources and look at each one: they must
   show the karts as they ship. `python tools/render_docs.py` makes the screens, the livery grid and the social
   preview in `docs/`; `python tools/techspeed_brand.py` the logos in `source/logos/`. Upload the new social preview
   to GitHub (Settings, Social preview) and the screens to overtake.gg.
3. **Every document is revised.** Read `README.md`, `CONTRIBUTING.md`, `TODO.md` and `overtake/OVERTAKE.md` through
   against the release and fix what is stale: features, figures, file names, install steps, known issues and what is
   tested in game. A finished `TODO.md` item goes into the changelog.

Then set the new version in `overtake/OVERTAKE.md`, commit on `main`, and push it with a tag `v<version>`:

```
git tag v<version>
git push origin main v<version>
```

The workflow then builds with `--release` and publishes the GitHub release, titled with the version, with the
version's `CHANGELOG.md` section as its notes and both archives attached (or adds them to the release if it already
exists). It stops if the tag isn't on `main`, if it doesn't match the version in `overtake/OVERTAKE.md` or the
changelog has no section for it, and it takes the AC sound banks from `references/GoKart_0.5c.7z` (`--release` stops without them rather than ship
silent karts). If a build fails, the end of its output is shown as an annotation on the run's summary page.

## Sources

`tools/kart_model.py` describes the karts from the photos and standard CIK sizes, and `tools/generate_source.py` turns
that into `source/<variant>/<variant>.blend`. From there the `.blend` is the source: the build reads it and never
writes it again unless `--regen-source` is given, so changes made in Blender reach both games. What the converters
expect:

- Every object hangs from an empty named after a game node: `BODY`, `STEER_HR` (the steering wheel, turning about its
  Z axis), `WHEEL_LF`, `WHEEL_RF`, `WHEEL_LR`, `WHEEL_RR` (everything under them spins with the wheel) and `SUSP_LF`,
  `SUSP_RF` (the front spindles, which steer).
- The pieces a crash damages hang from empties of their own under `BODY`, with no offset (`kart_model.DAMAGE_GROUPS`):
  `PART_NOSE`, `PART_FRONT_PANEL`, `PART_POD_L`, `PART_POD_R`, `PART_REAR_COVER`, `PART_SEAT` (the shell; its frame
  stays on `BODY`), `PART_ENGINE`, and the protector cut where its sections are bolted together:
  `PART_PROTECTOR_FRONT`, `_LEFT`, `_RIGHT` and `_REAR`. Each is its own set of meshes in every game. In BeamNG.drive
  each is its own flexbody: the plastics (nose, front panel, pods, rear cover) on nodes of their own taken from the
  part's mesh, hung on breakable mounts (one break group per part); the protector's sections the same way, on stiff
  mounts (the frame keeps its own ring of protector nodes for the crash structure); the seat and engine on the
  frame's nodes. A new part joins a group by the
  start of its name.
- Material names are the keys of `tools/materials.py`; add a new material there.
- Wheel positions and tyre sizes for the physics are measured from the `WHEEL_` empties and the `tyre` meshes.
- Modifiers are applied when building. Axes: x right, y forward, z up, origin on the ground halfway between the axles.
- Objects hidden from render are not exported. Some parts come with an alternative kept in the `.blend`, hidden: the
  Honda air cleaner (the box is exported; the green cone filter, `air_filter*`, is hidden) and, on the v2, the ballast
  box beside the left pod with its strap swung open and the weights in it (`pod_ballast_strap_open` and the weights
  `pod_ballast_steel`, `_tank_plastic`, `_oil_cap` and `_engine_red`; the closed strap, `pod_ballast_lid`, is
  exported). Unhide one and hide the other in Blender to switch, or set `air_cleaner` in `kart_model.VARIANTS`.

### Liveries

The liveries are painted by `tools/textures.py` from its `SKINS` list, one 2048 px atlas per skin. They are not kept in
the source: every build paints the ones it carries into `build/skins/<variant>/<skin>/` (`tools/paint_skins.py`), one
per kart locally, all 36 in a release. Only kart 1's livery is in the source, as `source/<variant>/textures/body_livery.png`
(the one the `.blend` shows). To change a livery, change `SKINS` or the painting code in `tools/textures.py`.

The rentals come in their fleets' liveries, numbered 1 to 36 (`FLEET_SIZE`): the v2 in gloss black with red and orange
flames, the v1 in black, red and gold; the Velopark logo is `source/logos/velopark.png`. Techspeed's own lettering
(TECHSPEED, RACING EQUIPMENT, the pedals' TECH, the steering wheel's T) is drawn by `tools/techspeed_brand.py` in the
wordmark's face (Orbitron, `tools/fonts/`, OFL), and `python tools/techspeed_brand.py` writes the badge and the T as
`source/logos/logo.png` and `icon.png`. Every third kart
(`WORN_EVERY`) runs worn tyres: its skin folder also holds a `tyre.png` without the new-tyre red line.

## The converters

`tools/export_ac.py` writes the kn5 models (`tools/kn5.py` reads and writes them), the collider and the data files.
`tools/ac_driver.py` seats AC's own driver (`driver_80`) in the kart: it writes the posture and the steering animation
from the driver's bones, kept in `tools/driver_80_skeleton.json` (refresh it from the game with
`python tools/dev/driver_skeleton.py`). Things that only work with Custom Shaders Patch:

- `car.ini` uses CSP's extended physics (`[HEADER] VERSION=extended-2`): only then does CSP run the car physics script
  `data/script.lua`, which holds first gear (no N or R) and replaces AC's clutch with the centrifugal clutch and its
  heat. `export_ac.CLUTCH_THERMALS` holds the clutch's thermal numbers for both games.
- The cockpit plays the exterior sound events (`sfx/GUIDs.txt`), with the engine louder through
  `[AUDIO_VOLUME] ENGINE_INT` in `extension/ext_config.ini`.
- The tyres use AC's `ksTyres` shader (`MATERIALS['tyre']['ac_tyre']`): CSP finds a wheel's tyre by it, for the rain
  tyres, dirt and wear. With any other shader its log says `No tyre meshes found: WHEEL_xx`.
- AC's AI plans its fuel and pit stops from `data/fuel_cons.ini` (`KM_PER_LITER`), not from `car.ini`'s
  `CONSUMPTION`; `export_ac` works it out from the consumption. Without it the AI reckoned a tank lasted one lap,
  pitted on lap 1 and was marked retired. AC's `log.txt` shows the plan (`Max laps with max fuel`).
- A new tyre's red line wears off: AC keeps a tyre's texture all session, so the car script `extension/tyres.lua`
  swaps the tyres' textures for the next stage of wear (`export_ac.TYRE_WEAR_KM`, the last one the used tyre) as the
  kart covers the distance, and starts again on new tyres. The worn-tyre liveries are left alone.

Each AC kart has four levels of detail (`export_ac.AC_LODS`, listed in `data/lods.ini`): the full model up to 12 m,
then `_LOD_B` (to 40 m), `_LOD_C` (to 150 m) and `_LOD_D`. `blender_bridge.collect` bakes them from the same source:
Subdivision levels lowered, Bevels left out in the far ones, small parts and loose pieces (bolts, nuts) dropped, and
the rest decimated before its Solidify, never under a floor of triangles per part (flat, low-poly mouldings like the
nose break apart below it). Their meshes are merged per node and material, and the steering wheel's node is
`STEER_LR`, as in Kunos' LODs. BeamNG.drive vehicles have no mesh LODs (the stock ones carry none either), so the
same LOD B bake is a second DAE (`tskart_<variant>_light.dae`) and a "Model detail" slot with two parts (full and
light, `techspeed_detail_<variant>_full` / `_light`) carrying every flexbody and prop; each car has a `_light`
configuration for AI grids.

`tools/export_beamng.py` writes the Collada meshes and the jbeam: a rigid steel frame with the driver's weight on the
seat, spindles that steer about the kingpins, a centrifugal clutch (with BeamNG's own clutch heat), a solid rear axle
and no gearbox device, and the plastic bodywork as its own light, softly mounted part, so only it shakes. The driver
camera isn't treated as inside a cabin, so the onboard sound isn't muffled.

BeamNG's tyres roll far harder than `cars.py`'s `rolling_crr` (the kart's small, stiff tyres lose energy on every
tread node that lands: ~230 N for the four at 72 km/h against 47 N). So the BeamNG build keeps each kart's top speed
from the `cars.py` model (the one AC runs) rather than its losses: the four tyres' drag against speed is
`export_beamng.BNG_TYRE_DRAG` (measured with `tools/dev/bng_wheel_roll.py --drag`; measure again after changing the
tyres), the air drag is one CdA for every rental (`bng_drag_scale`: as much as the 9hp can carry with no chain loss
left, 0.33 m2 now) and each engine's chain loss (`torqueLossCoef`) makes up the rest at its top speed. The export
prints each engine's top speed and chain loss.

`tools/export_evo.py` (run on its own, not by `build_all.py` yet) is the first stage of an Assetto Corsa EVO version:
it writes `build/evo/<car>/` for the AC EVO SDK's car editor, one EVO car per kart version with the three engines as
its mechanical presets. The FBX files follow Kunos' AC EVO Car Modding Pipeline (v1; a copy is at
[docs.assetto.cn/en/evo](https://docs.assetto.cn/en/evo/car/)): the exterior in five LOD stages on `CAR_BODY` >
`HUB_xx` > `SUSP_xx`/`DISC_xx`/`WHEEL_xx`/`TYRE_xx`, the interior (`COCKPIT_HR` > `STEER_BASE`, `PEDAL_ACCEL`,
`PEDAL_BRAKE`), the rims, blurred rims and tyres at the origin, the textures as `EXT_*_C/_R/_M.png`, and the physics
figures and the torque curves as the editor imports them. The editor does the rest by hand (materials' shaders,
physics assets, presets, the `.kspkg`); the `README.md` written with the files lists the steps. Nothing of it has been
through the editor yet.

`tools/export_lfs.py` (also on its own) is the first stage of a Live for Speed version: it writes
`build/lfs/<variant>/` for the LFS Editor and copies the OBJ files to the LFS Editor's `data\obj` folder (`D:\LFS_EDITOR`; `--no-install` skips
that). The modeller imports an OBJ's points and triangles only (Z up, +Y forward, metres), up to 32768 vertices a
file, so the kart goes over in parts: LOD1 the body (reduced to AC's LOD B when the full one is over the limit),
LOD2 a light copy for shadows and distance (under 8192 triangles), LOD3 a closed collision box (28 triangles; LFS
allows 42), and the steering wheel subobject flat in its own frame. LFS makes the wheels and the driver itself.
`spec.json` has every figure the vehicle editor asks for, per engine, from `cars.py`: the class (kart, rigid
suspension, no open differential), the wheels as the editor sets them, the engine page (peak torque and power with
their rpm; LFS draws its curve from those), the gearing, brakes, drag and fuel. Nothing of it has been through the
editor yet.

`tools/export_rf2.py` (on its own; `--install` copies it to rF2's `ModDev/Vehicles`) is the first stage of an
rFactor 2 version: a vehicle folder for Mod Mode with the kart's meshes as GMT files, written by `tools/gmt.py`. The
GMT format isn't documented and no open-source writer existed: `gmt.py`'s docstring has the layout, worked out from
Studio 397's SkipBarber sample (`ModDev/Vehicles/SkipBarber/maps`) and checked by reading a sample, writing it again
and comparing every field. rF2 is Y-up, +X left, +Z back, triangles clockwise. `tools/rf2_physics.py` makes
the physics from the SkipBarber's, with stand-in tyres (see TODO.md).

## Checks and photo tools

- `tools/dev/bng_step_check.py`: the BeamNG chassis' stability (every build should report `OK` for both).
- `tools/dev/bng_stability.py`: jbeam nodes too light for their beams.
- `tools/dev/bng_wheel_roll.py`: a BeamNG wheel rolled on a flat floor and over a kerb (it must roll true and stay on
  the rim); `--drag` prints the four tyres' rolling drag against speed for `export_beamng.BNG_TYRE_DRAG`.
- `tools/dev/check_clearance.py`: the seat stays at least 2 cm from the engine and radiator parts.
- `tools/dev/check_tube_ends.py <variant>`: tube ends that touch nothing (a tube stopping short in the air).
- `tools/dev/check_faces.py <variant>`: parts the games would draw inside out (AC and BeamNG draw only the front of
  each face, so an inside-out part shows as a hole; Blender's renders never show it).
- `tools/dev/photo_match.py`: renders the source from the cameras of the studio and track photos (fitted to the wheels
  and hubs) and puts each photo over its render in `build/renders/match/<tag>/`; `--set outline=<parts>|<parts>` draws
  each group's silhouette over the photo, the most reliable way to compare shapes.
- `tools/dev/render_wheels.py [variant]` and `tools/dev/render_supports.py [variant]`: close-ups of the wheels (the
  tyre's texture, the tyre on the rim) and of the protector's supports and the valves, in `build/renders/`.
- `tools/dev/lod_check.py <variant>`: the four AC LODs side by side with their triangle counts
  (`build/renders/<variant>_lods.jpg`); look at it after changing `AC_LODS` or a part's modifiers.
- `tools/dev/photo_reflections.py`: a photo with the paint filtered out, leaving only the reflections, which trace the
  bodywork's bends and creases (the livery's shapes mislead).
- `tools/dev/photo_paint.py [variant]`: traces the v2's nose and front panel paint off the studio front photo onto the
  model (each point of the part projected through the photo's fitted camera, its colour sorted into the livery's) and
  writes `source/paint/<variant>_<part>.png`, which `textures.py` lays under the logos, the text and the number plate.
  Run it again after changing the nose's or the panel's shape.
- `tools/dev/photo_triangulate.py`: a point's position from its pixels in two or more of those photos;
  `tools/dev/photo_unproject.py`: where a pixel lands on a known plane.

## Tested in game

- Assetto Corsa: the rentals drive at Techspeed Velopark: cockpit cameras, steering, the pedals and the driver's feet
  (with Custom Shaders Patch). CSP loads the car physics script, the tyres change with the rain, and a new tyre's red
  line wears off.
- BeamNG.drive 0.40: the rentals drive, with the pedals moving and the previews in the vehicle selector.
- Not yet seen in game: the driver's new posture in Assetto Corsa, the 36 fleet liveries, the onboard sound in both
  games, the clutch heat, the AI's fuel plan with `fuel_cons.ini`, and the latest bodywork (nose, left pod,
  ballast box).

## Known gaps

- The Assetto Corsa sounds come from GoKart 0.5c; ask its authors before releasing them. BeamNG.drive uses the game's
  three-cylinder engine samples.
- The physics are matched to videos of the real karts, not yet tuned by driving.
- BeamNG.drive's karts carry less air drag than AC's to make up for its tyres' rolling losses (see the converters),
  so they gain little from a draft and coast down quicker.
- In BeamNG.drive the fuel burn comes from the engine's power and efficiency, so a tank lasts ~3 hours instead of the
  real ~45-55 minutes.
- In BeamNG.drive, the steering wheel's direction and the driver camera still need a look.
- BeamNG.drive's damage (parts denting and tearing off) and light models are not yet seen in game; the break
  forces (`PART_MOUNT_BREAK`, `PROTECTOR_BREAK`) are first guesses. The AC LODs are not yet seen in game.
