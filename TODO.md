# To do

What's planned or still missing.

## Next

- Finish the Assetto Corsa EVO version.

## Assetto Corsa

- Ask the GoKart 0.5c authors before releasing their engine sounds.
- The front knuckle's stub axle rides up and down through its yoke as the wheel steers: AC draws `SUSP_LF/RF` (the
  knuckle's node) turned about the wheel's centre, not the kingpin with its caster. Without caster it stays in, but
  the kart handled differently, so the caster stays. Two CSP car scripts that set a `KNUCKLE_xx` node turned about
  the kingpin failed in game: from the kn5's places the knuckles and tie rods flew a metre ahead; from `SUSP_xx`'s
  resting transform or the wheel's heading nothing visibly changed. Both were taken out.

## BeamNG.drive

- Check in game: the seat occupant (where it sits, the camera, how the kart takes the driver's weight and AI karts
  without one), and the damage: parts denting and coming off at
  sensible knocks (`PART_MOUNT_BREAK`, `PART_DEFORM`, `PROTECTOR_BREAK` in `tools/export_beamng.py` are first guesses).
- The driver: the game's own seat occupant is a torso and head with no arms or legs, so the pedals show bare from
  the onboard cameras.

## Both games

- Damage: the pieces are separate now (the `PART_` groups, see CONTRIBUTING.md). Assetto Corsa: the nose and the rear
  cover deform with front and rear damage (CSP's deforming bonnets, `extension/ext_config.ini`); check in game that
  they bend the right way and by a sensible amount. BeamNG.drive: done, to check in game (above).

## Assetto Corsa AI

- AI races: the karts now get off the grid (the script gives them throttle and limits their steering for the first
  15 s, but never below what the bend just ahead needs), stay off the grass at the start and drive back on
  after going off. Check a full race: how many finish, and the pit exit.
- AC's AI goes for the pits when it starts a race with ~1 l of fuel, which is what AC loads for very short races
  (2 laps of Velopark); from ~10 laps it loads enough. Check a full 15-lap race: if the AI pits in the last laps
  (fuel near 1 l), give the AI's fuel plan a fixed reserve.
- AC's AI karts race about 4 m apart side by side. `tools/dev/ac_racecraft.lua` fixes it but a car can't run it: decide
  how to ship it (an app beside the karts, or in the Techspeed tracks).
- Fast AI karts behind slow ones bunch up in a hairpin and stand a few seconds (Tarumã Short, strengths 60 to 98), and
  at Farroupilha 13 karts jam in the first corner, right after the line, for 10 to 30 s.
- Take the diagnostic log lines out of the CSP script (`techspeed car N ...` in custom_shaders_patch.log) once the
  AI is sorted.

## Live for Speed

- First stage done: `tools/export_lfs.py` writes the kart as OBJ meshes for the LFS Editor's modeller (LOD1 body,
  LOD2 shadow/distance, LOD3 collision, the steering wheel) and a spec sheet from cars.py, and copies the OBJ files to
  the LFS Editor's `data\obj` folder (`D:\LFS_EDITOR`). Next: import them in the editor, map the skin and set the
  pages from `build/lfs/<variant>/spec.json` (kart class, rigid suspension, centrifugal clutch, LFS's own wheels and
  driver), then "test mod in LFS". Mods need an S3 licence.
- To check: whether LFS can hold the governor (it has only a redline) and lock the rear axle (only "open
  differential" on/off is documented).

## rFactor 2

- First stage done: `tools/gmt.py` writes GMT meshes (no open-source writer existed; built from Studio 397's
  SkipBarber sample, round-trip checked against it) and `tools/export_rf2.py --install` writes the kart for Mod Mode
  (`ModDev/Vehicles/TechspeedKart`: the body at three details, the steering wheel, tyres, front knuckles, a collision
  box, textures, a `.gen` and a `.veh` per engine). rF2 skips a `.veh` named over 23 characters and finds a
  vehicle's references only in its own folder, so the `.veh` files are `ts_<variant>_<engine>.veh` and the
  SkipBarber's sounds, cameras and head physics are copied in from the game's ModDev. In game (2026-11-25): listed,
  loading and driving.
- Physics: each version has its own cockpit info with the kart's steering wheel axis (`SteeringWheelAxis`, from
  `STEER_HR`) and its own physics (`tools/rf2_physics.py`: the SkipBarber's chassis and `.pm` stretched to the
  kart, an `.hdv` and engine per car with the mass, weight split, drag, chain ratios, centrifugal clutch, solid axle,
  rear brakes and 25 degrees of lock). Check in game: the pace (~72 / 78 / 82 km/h; the 13hp reached 80, then only
  76 on 2026-11-25) and the ride height (the drawn body is 4.5 cm down, `GraphicalOffset`, to meet the wheels).
- Tyres: stand-ins, the SkipBarber's `.tgm` scaled to 10"/11" kart tyres, its `[LookupData]` (tTool's analysis of
  the tyre's build) still the car tyre's. Next: load `ts_kart_f.tgm` / `ts_kart_r.tgm` in tTool (rF2 Dev Mode with
  `+tTool` on the launcher's command line) to recompute it, then fit the grip to the AC/BeamNG karts.
- Tie rods: rF2 moves only the tyres, the knuckles (`xxSPINDLE`) and the steering wheel, each as one rigid piece,
  so a rod between the plate and the knuckle can't follow both. They are on the knuckles now: right at the steering
  arm, but the inner end swings off the steering plate as the kart steers (up to ~17 cm at full lock). On the frame
  they met the plate and missed the arm by ~4 cm at full lock. Find a better way.
- Sounds: the karts had no engine or tyre sound until the SkipBarber's own physics files (engine, chassis, `.pm`,
  tyres, upgrades) were in the folder too, though the karts don't use them; which one rF2 needs is not known. The
  engine and tyres play at 2x the sample's volume (`SOUND_GAIN`); check the level in game. Later: the kart's own
  sounds.
- Release: the livery as a skin, the driver and the cockpit, LODs for the tyres, and packing into `.mas` / `.rfcmp`.
