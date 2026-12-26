# Contributing to techspeed-kart

How the karts are made and built: the repository's layout, the tools, the sources and what each converter expects.
For what the mod is and how to install it, see the [README](README.md).

## Folders

| Folder | What is in it |
|---|---|
| `source/` | The karts' sources: `rental/` (v2) and `rental_v1/`, each a multi-piece `.blend` (with an `.fbx` copy) and its textures (with kart 1's livery), and `logos/` (the Velopark logo, which no livery carries now, and Techspeed's badge and T, `logo.png` and `icon.png`). Both games are built from these. See [Sources](#sources). |
| `tools/` | Python scripts that make the sources, convert them to each game, paint the liveries and render the pictures. `tools/dev/` holds the checks and the photo-matching tools, `tools/fonts/` the Techspeed lettering's fonts (OFL). |
| `references/` | Photos and videos of the real karts the model is made from, and the GoKart 0.5c mod archive (`GoKart_0.5c.7z`, whose sound banks the Assetto Corsa karts use; downloaded from [overtake.gg](https://www.overtake.gg/threads/gokart.138738/); replace it here when GoKart is updated there). |
| `docs/` | The pictures in the README (and the Christmas kart's GIF, `christmas.gif`), which the overtake.gg page uses too, and `social_preview.jpg`, the repository's picture on GitHub (Settings, Social preview). |
| `overtake/` | The overtake.gg description; its `Version:` line is the mod's version. `CHANGELOG.md`, in the root folder, lists what changed in each version. |
| `video/` | The comparison videos: each track's storyboard (`<name>.toml`), and the camera players the recorder puts in each game (an Assetto Corsa app and a BeamNG.drive mod). See [The comparison video](#the-comparison-video). |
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

- `build/dist/techspeed_kart_ac.7z`: the seven Assetto Corsa karts (the six rentals and the Christmas one) as
  `content/cars/<kart>`.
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
| Techspeed Rental v2 13hp Christmas | `techspeed_rental_13hp_christmas` | (Assetto Corsa only) |
| Techspeed Rental v1 9hp | `techspeed_rental_v1_9hp` | `rental_v1_9hp` |
| Techspeed Rental v1 11hp | `techspeed_rental_v1_11hp` | `rental_v1_11hp` |
| Techspeed Rental v1 13hp | `techspeed_rental_v1_13hp` | `rental_v1_13hp` |

Engine curves, weights, gearing, brakes, fuel and tyre grip are in `tools/cars.py`. The setup each game offers is
in the converters: AC's setup screen in `export_ac.setup_adjustments` (brake power, front camber and toe, and the
anti-roll bars that stand in for the chassis' and the rear axle's flex, in the formats of Kunos' sample car
`sdk/dev/content/cars/formula_k`), BeamNG's tuning menu in the jbeam `variables` of `export_beamng`'s chassis and
engine parts. Every setting starts at the kart's own value. The racing kart's definitions stay
there too but it isn't built for now (`cars.BUILD_VARIANTS`).

## The comparison video

A video of about a minute for each track (Velopark, Tarumã, Farroupilha and Guaporé) compares the karts in Assetto
Corsa and BeamNG.drive: the start, corners and the lap's end, by day and by night, then an orbit round the track as
day turns to night (the spins wait for laps driven by hand). It is made in four steps:

- `video/<name>.toml`, one for each track (`velopark`, `taruma`, `farroupilha`, `guapore`): the video's `title`, its
  file name, with the kart's and the track's versions in it; the scenes in order (place on the lap, time of day,
  camera, side by side or slider, which game is heard) and the cameras (the kart's onboard ones, orbits round the kart
  or the track, flythroughs along the lap). `python tools/video_storyboard.py <name>` checks it against the layout's
  AI line, numbers the lap's corners, and writes `build/video/<name>/storyboard.png` (the map and the timeline, to
  look at after every change) and `build/video/<name>/storyboard.json` (what the games' camera players will read).
- `python tools/video_assets.py`: the pictures laid over the footage, into `build/video/assets/`: the games' logos,
  taken from the games installed on this computer (Kunos' and BeamNG's trademarks: never committed), and the sound
  on and off icons, drawn by the script.
- `python tools/video_record.py <name> ac|beamng day|night`: one run of the scenes in one game, recorded with OBS
  (its WebSocket server on; the recorder reads its password from OBS's settings), into `build/video/<name>/takes/`.
  Record AC's runs first: BeamNG's kart follows AC's lap, on AC's pedals. The game is kept in front while OBS records
  the screen; leave the computer alone for the two minutes or so of each run. BeamNG's own HDR wants a paper white of
  80 nits (at its default 250, its daylight records far too bright); the recorder checks it. Steam's popups (a friend
  starting a game) are recorded too: set Steam's friends to Do Not Disturb first.
  The sky is the same in both: AC gets the track's place from its geotags (as Content Manager hands them to Custom
  Shaders Patch), its north from each layout's `data/lighting.ini` (the track editor writes it; without it CSP's
  sun is half way round), and its hours from UTC (`utc_offset` in `[video]`, or the longitude's nearest hour); BeamNG's level
  has the place from the editor, and the recorder gives it the day AC's run was on, so the moon is the same too.
  Between takes, wait a couple of minutes before launching the next game. AC is closed by its window at the end of a
  run, and killed only if it doesn't close. Windows froze three times (only the mouse still moving) when an AC killed at
  the end of a take was followed straight away by another launch. The recorder starts `tools/video_watch.py`, which
  logs the games, OBS, the audio engine and the graphics card every second to `build/video/watch/<date>.log`. It
  refuses to launch a game while one is stuck closing (exited but still listed): restart Windows then. To also keep
  Windows' own trace of the minutes before a hang, run `tools/dev/hang_trace.ps1` in an administrator's PowerShell
  before recording.
- `python tools/video_compose.py <name>`: the video from the four takes, `build/video/<name>/<title>.mp4` (HEVC 10
  bit, HDR HLG, as OBS records), named by the storyboard's `title` (set the kart's and the track's versions in it
  first), and `<name>_frames.jpg`, the middle of every scene, to look at. `--preview` makes a third of the size,
  quicker. It needs ffmpeg (on the PATH, in FFMPEG, or `pip install imageio-ffmpeg`).

## Linting and SonarQube

The tools' Python is linted with [Ruff](https://docs.astral.sh/ruff/), set up in `pyproject.toml`: pyflakes,
pycodestyle and bugbear (unused and shadowed names, repeated dict keys, mutable defaults), with a few of pylint's
checks as Ruff runs them: pylint's errors, `open()` in text mode always given `encoding=` (Windows otherwise writes
its ANSI code page), `subprocess.run` always given `check=`, and names unpacked but unused marked with a leading `_`.
Lines are 120 columns and may run to 140.

Ruff runs before every commit, and a commit with findings stops; set it up once per clone:

```
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\pre-commit install    # the hook (.pre-commit-config.yaml), beside Git LFS's own
.venv\Scripts\ruff check            # by hand, any time; --fix for what it can mend itself
```

On GitHub it runs only for a release, as the first job of `.github/workflows/build.yml`: with findings, the release
stops there, before anything is built or published. Ruff's version is pinned in three places that must agree:
`requirements-dev.txt`, `.pre-commit-config.yaml` and `docker-compose.yml`.

`docker-compose.yml` runs a [SonarQube](https://www.sonarsource.com/products/sonarqube/) Community Build on this
machine (http://localhost:9000, with a Postgres for its data), for a deeper scan of `tools/` with Ruff's findings
alongside SonarQube's own (`sonar-project.properties`):

```
docker compose up -d --wait           # the server (the first start takes a minute or two)
docker compose run --rm scanner       # Ruff's report into build/sonar, then the scan (about a minute)
docker compose down                   # stop it; the results stay in the volumes (down -v deletes them)
```

The scanner needs a token: log in as admin (admin the first time; it asks for a new password), create one under
My Account, Security (Global Analysis Token), and put it in a `.env` file beside `docker-compose.yml` as
`SONAR_TOKEN=<token>` (`.env` is ignored by Git). The scanner sees `tools/` only, not `.git`, so SonarQube shows no
blame (`sonar.scm.disabled`).

## Making a release

Every release follows these rules; don't tag until all three hold:

1. **The changelog is consolidated.** Everything under `[Unreleased]` in `CHANGELOG.md` moves into the release's own
   section, `## [<version>] - <date>` (the version being released, dated the day it is tagged), with a new empty
   `[Unreleased]` above it and the compare links at the bottom pointing to the new tag. Only finished work goes in:
   what is half done or doesn't work yet goes back to `TODO.md`, not into the release notes. One line per change,
   written for the players, each said once (a fix to something new in the same release is not a line of its own).
   Each line short and plain, within the linter's 140 columns: what the players see or feel, not how it was made.
2. **Every picture is up to date.** Render them again from the release's sources and look at each one: they must
   show the karts as they ship. `python tools/render_docs.py` makes the screens, the livery grid and the social
   preview in `docs/`; `python tools/techspeed_brand.py` the logos in `source/logos/`. `docs/christmas.gif` is filmed
   in Assetto Corsa (`python tools/dev/ac_gif.py`): again only if the Christmas kart changed. Upload the new social preview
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
  mounts (the frame keeps its own ring of protector nodes for the crash structure) and welded to each other where
  they meet (`SEAM_*`: breakable beams, so a section still comes off alone); the seat and engine on the
  frame's nodes. A new part joins a group by the
  start of its name.
- Material names are the keys of `tools/materials.py`; add a new material there.
- Wheel positions and tyre sizes for the physics are measured from the `WHEEL_` empties and the `tyre` meshes.
- Modifiers are applied when building. Axes: x right, y forward, z up, origin on the ground halfway between the axles.
- Objects hidden from render are not exported. Some parts come with an alternative kept in the `.blend`, hidden: the
  Honda air cleaner (the box is exported; the green cone filter, `air_filter*`, is hidden) and, on the v2, the ballast
  box's strap swung open (`pod_ballast_strap_open`; the closed one, `pod_ballast_lid`, is exported). Unhide one and
  hide the other in Blender to switch, or set `air_cleaner` in `kart_model.VARIANTS`.
- The setup's ballast blocks are optional parts: hidden from render and in Blender's viewport, but exported hidden for
  the games to show (custom property `optional`; `kart_model.Part.optional`). Each weight from 1 to 20 kg has its own
  meshes, `ballast_kgNN_<colour>` (`kart_model.BALLAST_BLOCKS`). In Assetto Corsa the setup item
  `CUSTOM_SCRIPT_ITEM_BALLAST` is read by the physics script (`data/script.lua`), which adds the weight and passes the kg
  to `extension/ballast.lua`, which shows that weight's meshes. In BeamNG.drive each weight is a part in the chassis'
  `techspeed_ballast_<variant>` slot: its mesh and a node of that weight held to the frame.

### Liveries

The liveries are painted by `tools/textures.py` from its `SKINS` list, one 2048 px atlas per skin. They are not kept in
the source: every build paints the ones it carries into `build/skins/<variant>/<skin>/` (`tools/paint_skins.py`), one
per kart locally, all 36 in a release. Only kart 1's livery is in the source, as `source/<variant>/textures/body_livery.png`
(the one the `.blend` shows). To change a livery, change `SKINS` or the painting code in `tools/textures.py`.

The rentals come in their fleets' liveries, numbered 1 to 36 (`FLEET_SIZE`): the v2 in Techspeed's new livery, gloss
black with red and yellow stripes and one number card, on the front panel, its numbers with two digits; the v1 in
black, red and gold. The atlas also holds the timing sensor's tape, with the kart's number in pen. Techspeed's own lettering
(TECHSPEED, RACING EQUIPMENT, the pedals' TECH, the steering wheel's T) is drawn by `tools/techspeed_brand.py` in the
wordmark's face (Orbitron, `tools/fonts/`, OFL), and `python tools/techspeed_brand.py` writes the badge and the T as
`source/logos/logo.png` and `icon.png`. Every third kart
(`WORN_EVERY`) runs worn tyres: its skin folder also holds a `tyre.png` without the new-tyre red line.

## The converters

`tools/export_ac.py` writes the kn5 models (`tools/kn5.py` reads and writes them), the collider and the data files.
`tools/ac_driver.py` seats AC's own driver (`driver_80`) in the kart: it writes the posture and the steering animation
from the driver's bones (`driver3d.ini` hides the helmet and face from the cockpit camera, `export_ac.DRIVER_HIDDEN`), kept in `tools/driver_80_skeleton.json` (refresh it from the game with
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
- AC's AI below full strength has less throttle (90% of it at strength 85, 80% from 80 down) and brakes later, already
  turning in. The physics script has it brake earlier the lower its strength (`BRAKE_HINT_LESS`), and turns its wheel
  at 8 locks a second at the most (`AI_HANDS`): slower, the AI overcorrects and swerves; with no limit too.
  `python tools/dev/ac_ai_levels.py <track> <layout>` races one kart for each strength, in a window, and prints their
  laps, stops, time off the track and steering flicks. Run it after any change to the AI, the brakes, the steering or
  the tyres. AC multiplies each kart's strength by the race's own.
- Off the grid, where the road narrows, AC's AI drove the outside column straight on to the grass. For the first 20 s
  the physics script keeps the karts `EDGE` m from the edge on the straights (`keepOffEdge`).
- AC's AI keeps about 4 m between karts side by side and pulls out to pass some 13 m behind, too shy for a kart track.
  Limiting its steering away from the other kart was tried and taken out: at the start it closed the gap to 2.5 m but
  the last karts came through Tarumã's first corner 5 s later, and in the race it made no clear difference. AI
  aggression 100 (the race's settings) clears the hairpin queues but not the 4 m. What does bring them together is CSP's
  `physics.setAISplineAbsoluteOffset` and `setAICaution`, which apps, tracks and race modes have and a car's scripts
  don't: `tools/dev/ac_racecraft.lua` races them wheel to wheel and has them bump draft (a trial, run with
  `ac_ai_levels.py --tweak`).
- The Christmas kart (`cars.CHRISTMAS_CAR`, in `AC_CARS`: AC only) is the v2 13hp with `christmas_hat`. The hat is in
  both source models, hidden (`kart_model._christmas_hat`, nodes `HAT` to `HAT_3`), and only `bb.collect(hat=True)` reads
  it. `extension/christmas_hat.lua` (`export_ac.csp_christmas_hat`) swings its joints as damped springs, pushed by the
  kart's acceleration and the wind. It carries only livery 25 (`cars.CHRISTMAS_SKIN`), in every build, whose picture is
  `preview_hat.jpg` (`render_previews.py`).
- The liveries' pictures (`render_previews.PREVIEWS`): AC's are `preview_ac.jpg` and `preview_hat.jpg`, in a dark showroom
  as the game's own cars have (`blender_bridge.render(stage="showroom")`); `preview.jpg`, on white, is for the others.
- A fleet's karts differ only in the number, and every third has worn tyres, so the livery is painted once and each number
  put on a copy (`textures._fleet_liveries`). The kart is rendered once per look with no number and once all in the
  number's ink, with a map of which spot of the livery each pixel shows; every kart's number is then pasted in from its
  own livery, with no render of its own (`render_previews._fleet_previews`). Render one at a time: Blender already uses
  every core, and `blender_bridge` opts out of Windows' efficiency mode, which slowed background renders some six times.
- The plastics (nose, side pods, front panel, rear cover) shake on their mounts: `extension/plastics.lua`
  (`export_ac.csp_plastics`, the figures in `PLASTICS`) turns and lifts each whole part as damped springs, as the hat's; it
  can't bend them, as BeamNG does. The nose and the rear cover hang on nodes of their own for it (`SHAKEN`), since CSP
  crumples `PART_NOSE` and `PART_REAR_COVER` themselves in crashes. The front panel's foot rests on the nose, never in it.
- The timing sensor (`kart_model._timing_sensor`, node `SENSOR`, hung on `PART_FRONT_PANEL`) shakes with the panel and a
  little more, and the same script blinks its light. In BeamNG the sensor is part of the front panel's mesh and shakes with its nodes; `lua/controller/techspeed_sensor.lua`
  blinks the light through the jbeam's `glowMap`.
- A new tyre's red line wears off: AC keeps a tyre's texture all session, so the model carries a hidden copy of each
  tyre per stage of wear (material `tyre_wear_N`, in LODs A and B; `export_ac.TYRE_WEAR_KM`, the last one the used
  tyre), and the car script `extension/tyres.lua` shows the next one as the kart covers the distance, and the new tyre
  again on new tyres. The worn-tyre liveries are left alone. The far LODs keep the new tyre (material `tyre_far`).
  Swapping the tyres' textures from the script instead (`setMaterialTexture`) lost CSP's wet look on the worn tyre.

Each AC kart has four levels of detail (`export_ac.AC_LODS`, listed in `data/lods.ini`): the full model up to 20 m,
then `_LOD_B` (to 60 m), `_LOD_C` (to 150 m) and `_LOD_D`. `blender_bridge.collect` bakes them from the same source:
Subdivision levels lowered, Bevels left out in the far ones, small parts and loose pieces (bolts, nuts) dropped, and
the rest decimated before its Solidify, never over a cap of triangles per part (the v2's side pods are far denser
than the rest) nor under a floor (flat, low-poly mouldings like the nose break apart below it), with higher floors by
name for the v1's band and the tyres. The air box, the hat and the rims stay in every LOD (`export_ac.LOD_KEEP`): they
make the kart's outline and its shadow. `pedals.lua` keeps the driver drawn up to 80 m from the camera, as CSP hides the
drivers of distant cars and leaves their visors. CSP also draws only the nearest few karts whole (`[VISIBLE_CARS]` in its
`graphics_adjustments.ini`): the others lose their small meshes in the picture and in the shadows, so the hat's ball and the
parts that make the kart's shape have a triangle with no area that makes them count as large (`export_ac.WIDE_PARTS`). The LODs' meshes are merged per node and material, and the steering wheel's node is
`STEER_LR`, as in Kunos' LODs. The LODs carry no textures: AC takes them from the main model. The main model has the
cockpit nodes Kunos' cars have: `COCKPIT_HR` holds the seat (CSP treats it as the car's interior) and `COCKPIT_LR`
LOD B's copy of it, drawn instead beyond `[COCKPIT_HR] DISTANCE_SWITCH` (7 m). Content Manager's car analysis
(a car's page, More details) grades all of this; the budgets in `AC_LODS` keep LODs B, C and D under the
45k / 11k / 5k triangles it rates right. BeamNG.drive vehicles have no mesh LODs (the stock ones carry none either), and
the BeamNG karts have none.

`tools/export_beamng.py` writes the Collada meshes and the jbeam: a rigid steel frame, spindles that steer about the kingpins, a centrifugal clutch (with BeamNG's own clutch heat), a solid rear axle
and no gearbox device, and the plastic bodywork as its own light, softly mounted part, so only it shakes. The driver is the
game's own seat occupant (BeamNG 0.40's `occupant_generic`, in the chassis's `seat_occupant_FL` slot): the player
sits in when driving, 89 kg by default (set in the pause menu's vehicle configuration, Occupants), and AI karts run
empty unless a dummy occupant is put in. So the jbeam's mass is the kart's without its driver (`cars.py`'s mass less
`DRIVER_MASS`), and every frame node keeps `FRAME_NODE_MIN` (the truss nodes `TRUSS_NODE_MIN`, the truss over
the rear axle `AXLE_TRUSS_MIN`, the heavy nodes their extras on top): a beam is only as stiff as its nodes' mass allows at
the 2 kHz step. The seat nodes the occupant hangs on keep `OCCUPANT_NODE_MIN`: the occupant's tie beams are damped
hard and stiffen once it is pressed into the seat, and on lighter nodes the kart blew up in game after a hop.
It has no rigifier (the optional frame node behind the seat): a high reset's drop let the occupant pull that
node out of the frame. What the kart's mass can't cover would come off the engine's
share on its rails (`ENGINE_MOUNT`, beside the rear axle; the export prints how much stays). The mass to spare
is sloped rearwards so that, with the game's 89 kg occupant, the front wheels carry `cars.py`'s `front_weight`
as near as it allows (the export prints it: ~45% on the v2, ~46% on the v1 against 42%; the knuckles' and
steering's minimum masses keep it from going lower). The wheels are
light (`WHEEL_SCALE`, their springs and dampers scaled alike), the rim's nodes twice that (`RIM_MASS`: on lighter
ones the rims blew up hitting a tyre wall); at the stock tyre's node masses the four took 30 kg. `occupant_slot` lays the occupant back so its camera is
the kart's eye; its camera counts as inside, and `cabinFilterCoef` 0 keeps the onboard sound unmuffled.
The cameras fixed on the kart are one list for both games, `kart_model.ONBOARD_CAMERAS` (AC's F6 views and
BeamNG's onboard ones). BeamNG aims each through three light nodes of its own, the eye, one behind it and
one above (its onboard cameras' `rotation` option spins them), on beams scaled to the driver camera's.

BeamNG's tyres roll far harder than `cars.py`'s `rolling_crr` (the kart's small, stiff tyres lose energy on every
tread node that lands: ~190 N for the four at 72 km/h against 47 N). So the BeamNG build keeps each kart's top speed
from the `cars.py` model (the one AC runs) rather than its losses: the four tyres' drag against speed is
`export_beamng.BNG_TYRE_DRAG` (measured with `tools/dev/bng_wheel_roll.py --drag`; measure again after changing the
tyres), the air drag is one CdA for every rental (`bng_drag_scale`: as much as the 9hp can carry with no chain loss
left, 0.46 m2 now) and each engine's chain loss (`torqueLossCoef`) makes up the rest at its top speed. The export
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

- `tools/dev/bng_step_check.py`: the BeamNG chassis' stability (every build should report `OK` for both). Also run it
  with `--lowpass --occupant` and `--lowpass --occupant --limit`: the game's occupant seated, and pressed hard into the
  seat (its bounded beams at their limits).
- `tools/dev/bng_stability.py`: jbeam nodes too light for their beams.
- `tools/dev/bng_probe.lua`: built into the BeamNG kart with `KART_PROBE=1`; when the kart goes unstable in game it
  writes the fastest nodes and most stretched beams of the frames before to `beamng.log` (`techspeed_probe`).
- `tools/dev/bng_wheel_roll.py`: a BeamNG wheel rolled on a flat floor and over a kerb (it must roll true and stay on
  the rim); `--drag` prints the four tyres' rolling drag against speed for `export_beamng.BNG_TYRE_DRAG`; `--shake`
  runs the rear tyre over a rumble strip and spinning, and prints how far its tread ring goes out of round.
- `tools/dev/bng_tyre_load.py`: a BeamNG tyre's squash under load; `--lateral` drags its contact sideways and along the
  road (its stiffness, and how far the tread moves on the rim).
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
  (`build/renders/<variant>_lods.jpg`); look at it after changing `AC_LODS` or a part's modifiers. `--hat` puts the
  Christmas hat on, `--rear` looks from the engine's side.
- `tools/dev/ac_gif.py`: films AI karts in Assetto Corsa at its highest settings, with the camera in a Lua file
  (`ac_gif_christmas.lua`, the Christmas kart's), and makes a GIF of the best moments.
- `tools/dev/photo_reflections.py`: a photo with the paint filtered out, leaving only the reflections, which trace the
  bodywork's bends and creases (the livery's shapes mislead).
- `tools/dev/photo_paint.py [variant]`: traces the v2's nose and front panel paint off the studio front photo onto the
  model (each point of the part projected through the photo's fitted camera, its colour sorted into the livery's) and
  writes `source/paint/<variant>_<part>.png`, the guide the curves in `textures.py` are drawn after.
  Run it again after changing the nose's or the panel's shape.
- `tools/dev/photo_triangulate.py`: a point's position from its pixels in two or more of those photos;
  `tools/dev/photo_unproject.py`: where a pixel lands on a known plane.

## Tested in game

- Assetto Corsa: the rentals drive at Techspeed Velopark, Tarumã and Farroupilha, raced by the AI for the comparison
  videos: cockpit and F6 cameras, steering, the driver's posture, the pedals and the driver's feet (with Custom
  Shaders Patch). CSP loads the car physics script, the tyres change with the rain, a new tyre's red line wears off,
  and the setup's ballast shows its blocks and adds their weight. The AI at strengths 60 to 98 and its starts were
  checked with the v2 13hp at Tarumã, and the Christmas hat swings there. The plastics shake on their mounts, and the
  timing sensor's light blinks.
- BeamNG.drive 0.40: the rentals drive at all three tracks, with the game's driver in the seat, the pedals moving, the
  onboard cameras, the previews in the vehicle selector and the ballast part.
- Not yet seen in game: the 36 fleet liveries, the timing sensor in BeamNG.drive, the onboard sound in both games, the
  clutch heat, the AI's fuel plan with `fuel_cons.ini`.

## Known gaps

- The Assetto Corsa sounds come from GoKart 0.5c; ask its authors before releasing them. BeamNG.drive uses the game's
  three-cylinder engine samples.
- The physics are matched to videos of the real karts, not yet tuned by driving.
- BeamNG.drive's karts carry less air drag than AC's (0.46 m2 against 1.0) to make up for its tyres' rolling losses
  (see the converters), so they gain less from a draft and coast down quicker.
- In BeamNG.drive the fuel burn comes from the engine's power and efficiency, so a tank lasts ~3 hours instead of the
  real ~45-55 minutes.
- In BeamNG.drive, the steering wheel's direction and the driver camera still need a look.
- BeamNG.drive's seat occupant is a torso and head with no arms or legs. Its damage (parts denting and tearing off)
  is not yet seen in game; the break forces (`PART_MOUNT_BREAK`, `PROTECTOR_BREAK`) are first guesses. The AC LODs
  are not yet seen in game.
