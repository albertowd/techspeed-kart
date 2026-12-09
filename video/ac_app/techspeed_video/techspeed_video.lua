-- The comparison video's camera player in Assetto Corsa (a Custom Shaders Patch app; tools/video_record.py installs
-- it and drives it). Does nothing until the recorder writes a command.
--
-- program.json (beside this file, written by the recorder): build/video/<name>/storyboard.json, the scenes and the kart's
-- camera points. Two shared memory files carry the rest:
--   TechspeedVideoState  written here every frame: where the player's kart is on the lap, the time to the start,
--                        the time of day, the kart's middle of its wheel centres and its axes, and its pedals (the
--                        recorder keeps them as the lap's path)
--   TechspeedVideoCmd    written by the recorder: the scene to play (a new seq starts it, -1: the game's own camera),
--                        the autopilot (the AI drives the player's kart), the time of day, the apps hidden, and
--                        go: press Start in the pits menu (the race waits for it)
--
-- Axes: AC's world is the track's (x west, y up, z north), as the storyboard's eye_ac; the kart's points are in its
-- own axes (x right, y forward, z up), placed from the middle of its four wheel centres.

local STATE = [[
  double simTime;
  int alive;
  int seen;
  float spline;
  int laps;
  float toStart;
  float speedKmh;
  int started;
  float hours;
  float px; float py; float pz;
  float fx; float fy; float fz;
  float ux; float uy; float uz;
  float gas;
  float brake;
]]
local CMD = [[
  int seq;
  int scene;
  int autopilot;
  int hideApps;
  float hours;
  int go;
]]

local state = ac.writeMemoryMappedFile('TechspeedVideoState', STATE)
local cmd = ac.readMemoryMappedFile('TechspeedVideoCmd', CMD)

local program = nil
local lastSeq = 0
local active = nil          -- the scene being played: {scene, t}
local autopilot = -1
local appsHidden = -1
local quitting = false       -- asked to close AC (cmd.go 2)
local clockTarget = nil     -- the hours asked for, while it is being set
local zone = nil            -- seconds the track's clock is ahead of UTC (checked against the game, below)
local zoneCheck = nil
local started = false       -- Start pressed
local HUD_ELEMENTS = {'sessionTime', 'fuel', 'proximity', 'virtualMirror', 'quickPitsMenu', 'leaderboard',
                      'startingLights', 'wrongWay', 'ping', 'damage'}
local messagesBlocked = nil -- the block on the race's messages, while the apps are hidden
local hudBlocked = nil      -- the same for AC's race HUD

local function loadProgram()
  local text = io.load(__dirname .. '/program.json')
  if text then program = JSON.parse(text) end
end

local function v3(t) return vec3(t[1], t[2], t[3]) end

-- the time of day: hours (0 to 24+) on the session's day, by an exact UTC timestamp; the zone is AC's figure at first,
-- then corrected by what the game shows a few frames later
local function hoursNow()
  local sim = ac.getSim()
  return sim.timeHours + sim.timeMinutes / 60 + sim.timeSeconds / 3600
end

local function setClock(hours)
  local sim = ac.getSim()
  local now = sim.timestamp
  local target = now - (now % 86400) + hours * 3600
  if zone == nil then
    zone = ac.getTimeZoneOffset() or 0
    if math.abs(zone) <= 14 then zone = zone * 3600 end       -- hours, not seconds
  end
  ac.setWeatherExactUTC0Timestamp(target - zone, true)
  zoneCheck = {target = target % 86400, frames = 4}
end

local function checkZone()
  if not zoneCheck then return end
  zoneCheck.frames = zoneCheck.frames - 1
  if zoneCheck.frames > 0 then return end
  local err = (ac.getSim().timestamp % 86400) - zoneCheck.target
  if err > 43200 then err = err - 86400 elseif err < -43200 then err = err + 86400 end
  zoneCheck = nil
  if math.abs(err) > 60 and clockTarget then
    zone = zone + err
    setClock(clockTarget)
  end
end

-- where Custom Shaders Patch takes north and the sun to be, once, into AC's logs (techspeed_video_compass.txt): the
-- track's +z should be 0 (north) and -x 90 (east), as in BeamNG
local compassLogged = false
local function writeCompass()
  local o = vec3(0, 0, 0)
  local function deg(v) return string.format('%.4f, %.4f', v.x, v.y) end
  local text = string.format('+z %.1f, -x %.1f; sun heading %.1f, pitch %.1f; origin %s, 100 m +z %s, 100 m -x %s\n',
    ac.getCompassAngle(vec3(0, 0, 1)), ac.getCompassAngle(vec3(-1, 0, 0)), ac.getSunHeadingAngle(), ac.getSunPitchAngle(),
    deg(ac.getTrackCoordinatesDeg(o)), deg(ac.getTrackCoordinatesDeg(vec3(0, 0, 100))),
    deg(ac.getTrackCoordinatesDeg(vec3(-100, 0, 0))))
  io.save(ac.getFolder(ac.FolderID.Logs) .. '/techspeed_video_compass.txt', text)
end
local function logCompass()
  if compassLogged then return end
  compassLogged = true
  pcall(writeCompass)
end

-- the kart's frame: the middle of its wheel centres, and its axes
local function kartFrame(car)
  local mid = (car.wheels[0].position + car.wheels[1].position + car.wheels[2].position + car.wheels[3].position) * 0.25
  local fwd, up = car.look, car.up
  local right = vec3(fwd.y * up.z - fwd.z * up.y, fwd.z * up.x - fwd.x * up.z, fwd.x * up.y - fwd.y * up.x)
  return mid, right, fwd, up
end

-- a point in the kart's axes -> the world
local function kartPoint(p, frame)
  local mid, right, fwd, up = frame[1], frame[2], frame[3], frame[4]
  local m = program.kart.wheel_mid
  return mid + right * (p[1] - m[1]) + fwd * (p[2] - m[2]) + up * (p[3] - m[3])
end

local function kartDir(d, frame)
  return frame[2] * d[1] + frame[3] * d[2] + frame[4] * d[3]
end

-- a path of samples eased along by u (0 to 1)
local function along(samples, u)
  local n = #samples
  local x = math.max(0, math.min(1, u)) * (n - 1)
  local i = math.min(n - 1, math.floor(x))
  local f = x - i
  local a, b = samples[i + 1], samples[i + 2] or samples[i + 1]
  return vec3(a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f, a[3] + (b[3] - a[3]) * f)
end

local function aim(eye, look, up)
  local d = look - eye
  d = d * (1 / d:length())
  ac.setCameraPosition(eye)
  ac.setCameraDirection(d, up or vec3(0, 1, 0))
end

local function startScene(index)
  active = nil
  if index < 0 or not program then
    ac.setCurrentCamera(ac.CameraMode.Cockpit)
    return
  end
  local scene = program.scenes[index + 1]
  if not scene then return end
  active = {scene = scene, t = 0}
  local cam = scene.camera
  if cam.type == 'onboard' and cam.view == 'driver' then
    ac.setCurrentCamera(ac.CameraMode.Cockpit)
  elseif cam.type == 'chase' then
    ac.setCurrentCamera(ac.CameraMode.Drivable)
    ac.setCurrentDrivableCamera(ac.DrivableCamera.Chase)
  else
    ac.setCurrentCamera(ac.CameraMode.Free)
  end
end

local function playScene(dt, car)
  local scene = active.scene
  active.t = active.t + dt
  local u = active.t / scene.seconds
  local h0, h1 = scene.hours[1], scene.hours[2]
  if h0 ~= h1 then setClock(h0 + (h1 - h0) * math.min(1, u)) end
  local cam = scene.camera
  if cam.type == 'chase' or (cam.type == 'onboard' and cam.view == 'driver') then return end
  local frame = {kartFrame(car)}
  if cam.type == 'onboard' then
    local ob = program.kart.onboard[cam.view]
    local eye = kartPoint(ob.eye, frame)
    ac.setCameraPosition(eye)
    ac.setCameraDirection(kartDir(ob.fwd, frame), kartDir(ob.up, frame))
    ac.setCameraFOV(ob.fov)
  elseif cam.frame == 'kart' then
    local e = along(cam.eye, u)
    aim(kartPoint({e.x, e.y, e.z}, frame), kartPoint(cam.look, frame), frame[4])
    ac.setCameraFOV(cam.fov)
  else
    local look = cam.look == 'kart' and kartPoint(program.kart.look, frame) or along(cam.look_ac, u)
    aim(along(cam.eye_ac, u), look)
    ac.setCameraFOV(cam.fov)
  end
end

function script.update(dt)
  local car = ac.getCar(0)
  local sim = ac.getSim()
  if not car then return end

  if cmd.seq ~= lastSeq then
    lastSeq = cmd.seq
    if not program then loadProgram() end
    if cmd.autopilot ~= autopilot then
      autopilot = cmd.autopilot
      physics.setCarAutopilot(autopilot == 1)
    end
    if cmd.hideApps ~= appsHidden then
      appsHidden = cmd.hideApps
      ac.setAppsHidden(appsHidden == 1)
      -- the HUD the apps' switch leaves on screen (the lap counter "1 / 2", the 2D starting lights, the
      -- leaderboard...) and the race's banners ("LEADER IS ON FINAL LAP")
      pcall(ac.disableExtraHUDElements, HUD_ELEMENTS, appsHidden == 1)
      if appsHidden == 1 and not messagesBlocked then
        local ok, blocker = pcall(ac.blockSystemMessages, '.')
        if ok then messagesBlocked = blocker end
      elseif appsHidden ~= 1 and messagesBlocked then
        if type(messagesBlocked) == 'function' then messagesBlocked() end
        messagesBlocked = nil
      end
      -- and AC's own race HUD, which none of that reaches (the lap counter, "LEADER IS ON FINAL LAP"): this
      -- callback comes before any UI, and true stops the rest for the frame, AC's included
      if appsHidden == 1 and not hudBlocked then
        local ok, blocker = pcall(ui.onExclusiveHUD, function(mode) return mode == 'game' end)
        if ok then hudBlocked = blocker end
      elseif appsHidden ~= 1 and hudBlocked then
        if type(hudBlocked) == 'function' then hudBlocked() end
        hudBlocked = nil
      end
    end
    if cmd.hours >= 0 and cmd.hours ~= clockTarget then
      clockTarget = cmd.hours
      setClock(clockTarget)
    end
    startScene(cmd.scene)
  end
  if cmd.go == 1 and not started then started = ac.tryToStart(true) end
  -- the run done: AC closes itself (go 2), as from its menu. Killed, it twice left its process stuck in the graphics
  -- driver and the next game launched froze Windows.
  if cmd.go == 2 and not quitting then
    quitting = true
    ac.shutdownAssettoCorsa()
  end
  checkZone()
  logCompass()
  if active then playScene(dt, car) end

  local p, _, f, u = kartFrame(car)          -- the path is the middle of the wheel centres
  state.simTime = sim.time
  state.alive = state.alive + 1
  state.seen = lastSeq
  state.spline = car.splinePosition
  state.laps = car.lapCount
  state.toStart = sim.timeToSessionStart
  state.speedKmh = car.speedKmh
  state.started = sim.isSessionStarted and 1 or 0
  state.hours = hoursNow()
  state.px, state.py, state.pz = p.x, p.y, p.z
  state.fx, state.fy, state.fz = f.x, f.y, f.z
  state.ux, state.uy, state.uz = u.x, u.y, u.z
  state.gas = car.gas
  state.brake = car.brake
end
