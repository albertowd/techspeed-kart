# To do

What's planned or still missing.

## Next

- Finish the Assetto Corsa EVO version.

## Assetto Corsa

- Ask the GoKart 0.5c authors before releasing their engine sounds.

## BeamNG.drive

- Make a full tank last 45-55 minutes, like the real karts (now about 3 hours).
- Simpler models for karts far away.
- A draft: BeamNG has no slipstream of its own. A vehicle Lua controller could cut the kart's drag while it runs
  close behind another vehicle.
- Check in game: the tyres' rolling resistance (it comes from BeamNG's tyre model, not from a setting); a coast-down
  from 60 km/h should take the 9hp to about 30 km/h in ~200 m.

## Both games

- Damage: the pieces are separate now (the `PART_` groups, see CONTRIBUTING.md). Assetto Corsa: the nose and the rear
  cover deform with front and rear damage (CSP's deforming bonnets, `extension/ext_config.ini`); check in game that
  they bend the right way and by a sensible amount. BeamNG.drive: next, their own nodes and break groups.
- Assetto Corsa: check in game that crashes into the tyre walls no longer throw the kart up or through the track (the
  new ground collider in `colliders.ini`, the crash collider raised to 9-40 cm).
- Check in game: the top speeds (9hp ~72, 11hp ~78, 13hp ~81 km/h alone) and the draft (up to ~3 km/h more), on a
  flat straight. Assetto Corsa reached ~71 at the end of Velopark's straight.

## Assetto Corsa AI

- AI races: the karts now get off the grid (the script gives them throttle and limits their steering for the first
  15 s) and back out when stuck. Check a full race: how many finish, and the pit exit.
- AC's AI goes for the pits when it starts a race with ~1 l of fuel, which is what AC loads for very short races
  (2 laps of Velopark); from ~10 laps it loads enough. Check a full 15-lap race: if the AI pits in the last laps
  (fuel near 1 l), give the AI's fuel plan a fixed reserve.
- Take the diagnostic log lines out of the CSP script (`techspeed car N ...` in custom_shaders_patch.log) once the
  AI is sorted.

## Other games

- Live for Speed, first stage done: `tools/export_lfs.py` writes the kart as OBJ meshes for the LFS Editor's modeller
  (LOD1 body, LOD2 shadow/distance, LOD3 collision, the steering wheel) and a spec sheet from cars.py, and copies the
  OBJ files to the LFS Editor's `data\obj` folder (`D:\LFS_EDITOR`). Next: import them in the editor, map the skin and set the
  pages from `build/lfs/<variant>/spec.json` (kart class, rigid suspension, centrifugal clutch, LFS's own wheels and
  driver), then "test mod in LFS". Mods need an S3 licence. To check: whether LFS can hold the governor (it has only
  a redline) and lock the rear axle (only "open differential" on/off is documented).
- rFactor 2, first stage: `tools/gmt.py` writes GMT meshes (no open-source writer existed; built from Studio 397's
  SkipBarber sample, round-trip checked against it) and `tools/export_rf2.py --install` writes the kart for Mod Mode
  (`ModDev/Vehicles/TechspeedKart`: the body at three details, the steering wheel, tyres, front knuckles, a collision
  box, textures, a `.gen` and a `.veh` per engine). Check in game: that the meshes load and look right. Next: the
  kart's own physics (`.hdv`, engine, gears, suspension, the `.tbc`/`.tgm` tyres; for now the `.veh` files use the
  SkipBarber's), the livery as a skin, the driver and the cockpit, LODs for the tyres, and packing into `.mas` /
  `.rfcmp` for release.
