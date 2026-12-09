-- The comparison video's camera player in BeamNG.drive (the mod video/beamng_mod; tools/video_record.py installs it
-- and drives it). Does nothing until the recorder sends a command.
--
-- The recorder talks to it over UDP on this computer (JSON, one message a packet; it listens on PORT): hello, setup
-- (the day and the time of day, the interface hidden), run (the kart drives Assetto Corsa's lap and the scenes play where they
-- started on it in AC: by the clock before the lights go out, then by the kart's place on the lap) and stop. It answers the one who asked, and while a run goes it sends that one the moments as they
-- happen: lights out (the kart's lap starts: AC's) and each scene's start.
--
-- The data files are beside it in the mod (/techspeed_video/): program.json (build/video/<name>/storyboard.json, the scenes
-- and the kart's camera points) and lap.json (AC's lap in BeamNG's axes, for lua/vehicle/extensions/techspeedVideoFollow).
--
-- Axes: BeamNG's world (x east, y north, z up), as the storyboard's eye_beamng; the kart's points are in its own axes
-- (x right, y forward, z up), placed from the middle of its four wheel centres, as in AC.
local M = {}

local socket = require('socket')

local PORT = 47321
local DATA = '/techspeed_video/'
local CAMERA = 'techspeedVideo'
local WHEEL_NODES = {'wfl_o', 'wfl_i', 'wfr_o', 'wfr_i', 'wrl_o', 'wrl_i', 'wrr_o', 'wrr_i'}
local STATE_EVERY = 0.5      -- s between the states sent while a run goes

local udp, peer = nil, nil
local program = nil
local run = nil              -- {clock (s from lights out), cues {{index, clock, metres}}, next, lights, the lap's
                             -- points and how far along each is, the kart's point on it (at) and how far off it}
local active = nil           -- the scene playing: {scene, t}
local nodes = nil            -- the kart's nodes: {vid, ref, left, back, wheels}
local stateIn = 0
local kartState = nil        -- the kart's last report

local function send(msg)
  if udp and peer then udp:sendto(jsonEncode(msg), peer[1], peer[2]) end
end

local function hoursToTime(hours)
  return ((hours - 12) / 24) % 1                -- BeamNG's day: 0 is noon
end

local function setClock(hours)
  core_environment.setTimeOfDay({time = hoursToTime(hours), play = false})
end

-- the kart's nodes, by name: the wheel centres' and the reference ones (where BeamNG has the vehicle, and its axes)
local function kartNodes(veh)
  local vid = veh:getId()
  if nodes and nodes.vid == vid then return nodes end
  local vd = core_vehicle_manager.getVehicleData(vid)
  vd = vd and vd.vdata
  if not vd or not vd.refNodes then return nil end
  local byName = {}
  for _, n in pairs(vd.nodes) do
    if n.name then byName[n.name] = n.cid end
  end
  local wheels = {}
  for _, name in ipairs(WHEEL_NODES) do
    if not byName[name] then
      log('E', 'techspeedVideo', 'the vehicle has no node ' .. name .. ': not the Techspeed kart?')
      return nil
    end
    wheels[#wheels + 1] = byName[name]
  end
  local rn = vd.refNodes[0]
  nodes = {vid = vid, ref = rn.ref, left = rn.left, back = rn.back, wheels = wheels}
  return nodes
end

-- the frame of the reference nodes (right, forward, up), from where they are: in the world or in the kart's axes
local function nodeFrame(ref, back, left)
  local up = (left - ref):cross(back - ref):normalized()
  local fwd = ref - back
  fwd = (fwd - up * fwd:dot(up)):normalized()
  return fwd:cross(up), fwd, up
end

local kartNodeFrame = nil     -- the reference nodes' frame in the kart's axes (they aren't level on it)

-- the kart's frame: the middle of its wheel centres, and its axes (right, forward, up)
local function kartFrame(veh, pos)
  local n = kartNodes(veh)
  if not n then return nil end
  local mid = vec3()
  for _, cid in ipairs(n.wheels) do mid = mid + vec3(veh:getNodePosition(cid)) end
  mid = vec3(pos) + mid * (1 / #n.wheels)
  local r, f, u = nodeFrame(vec3(veh:getNodePosition(n.ref)), vec3(veh:getNodePosition(n.back)),
      vec3(veh:getNodePosition(n.left)))
  if not kartNodeFrame then
    local k = program.kart.ref_nodes
    kartNodeFrame = {nodeFrame(vec3(k.ref[1], k.ref[2], k.ref[3]), vec3(k.back[1], k.back[2], k.back[3]),
        vec3(k.left[1], k.left[2], k.left[3]))}
  end
  local kr, kf, ku = kartNodeFrame[1], kartNodeFrame[2], kartNodeFrame[3]
  -- the kart's axes in the world: each is (its parts along the nodes' axes) in the nodes' axes in the world
  return {mid, r * kr.x + f * kf.x + u * ku.x, r * kr.y + f * kf.y + u * ku.y, r * kr.z + f * kf.z + u * ku.z}
end

-- a point in the kart's axes -> the world
local function kartPoint(p, frame)
  local m = program.kart.wheel_mid
  return frame[1] + frame[2] * (p[1] - m[1]) + frame[3] * (p[2] - m[2]) + frame[4] * (p[3] - m[3])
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

-- the camera the scenes are made with: a global camera of BeamNG's, put among them here
local Cam = {}
Cam.__index = Cam

function Cam:update(data)
  if not active or not program or not data.veh then return false end
  local scene = active.scene
  local cam = scene.camera
  local u = active.t / scene.seconds
  local frame = kartFrame(data.veh, data.pos)
  if not frame then return false end
  local eye, dir, up, fov
  if cam.type == 'onboard' then
    local ob = program.kart.onboard[cam.view]
    eye, dir, up, fov = kartPoint(ob.eye, frame), kartDir(ob.fwd, frame), kartDir(ob.up, frame), ob.fov
  elseif cam.frame == 'kart' then
    local e = along(cam.eye, u)
    eye = kartPoint({e.x, e.y, e.z}, frame)
    dir, up, fov = kartPoint(cam.look, frame) - eye, frame[4], cam.fov
  else
    eye = along(cam.eye_beamng, u)
    local look = cam.look == 'kart' and kartPoint(program.kart.look, frame) or along(cam.look_beamng, u)
    dir, up, fov = look - eye, vec3(0, 0, 1), cam.fov
  end
  data.res.pos:set(eye)
  data.res.rot = quatFromDir(dir:normalized(), up)
  data.res.fov = fov
  return true
end

local function ownCameras()
  local cams = core_camera.getGlobalCameras()
  if not cams[CAMERA] then cams[CAMERA] = setmetatable({isGlobal = true, hidden = true}, Cam) end
end

local function startScene(index)
  local scene = program and program.scenes[index + 1]
  if not scene then return end
  active = {scene = scene, t = 0}
  local cam = scene.camera
  local own = (cam.type == 'onboard' and cam.view == 'driver') and 'driver' or (cam.type == 'chase' and 'chase')
  if own then
    core_camera.setGlobalCameraByName(nil)
    core_camera.setByName(0, own)
  else
    ownCameras()
    core_camera.setGlobalCameraByName(CAMERA)
  end
  local h = scene.hours
  setClock(h[1])
end

local function stop()
  run, active = nil, nil
  if core_camera.getActiveGlobalCameraName() == CAMERA then core_camera.setGlobalCameraByName(nil) end
end

local function handle(msg)
  local veh = getPlayerVehicle(0)
  if msg.cmd == 'hello' then
    send({ev = 'hello', level = getCurrentLevelIdentifier(), vehicle = veh and veh:getJBeamFilename() or nil,
          ready = veh ~= nil and kartNodes(veh) ~= nil})
  elseif msg.cmd == 'setup' then
    program = jsonReadFile(DATA .. 'program.json')
    kartNodeFrame = nil
    -- the level's TimeOfDay (its sky's place and date, which core/celestial.lua reads): AC's day
    local names = scenetree.findClassObjects('TimeOfDay')
    local tod = names and names[1] and scenetree.findObject(names[1])
    if tod and msg.date then tod.year, tod.month, tod.day = msg.date[1], msg.date[2], msg.date[3] end
    -- and AC's hours from UTC, without summer time: BeamNG keeps no level's utcOffset, and guesses the zone from the
    -- place (south of 30 degrees, Australia's summer time: an hour off at Taruma in December)
    if msg.utc and core_celestial then core_celestial.setTimezone(msg.utc, 'none') end
    if msg.hours then setClock(msg.hours) end
    if msg.ui ~= nil then
      ui_visibility.set(msg.ui)
      -- and the level's mission markers over the track (its AI races' and time trials' starts, on the grid): not UI
      if gameplay_markerInteraction then pcall(gameplay_markerInteraction.setMarkersVisibleTemporary, msg.ui) end
    end
    send({ev = 'setup', program = program ~= nil, scenes = program and #program.scenes or 0,
          sky = tod and {lat = tod.latitude, lon = tod.longitude, utc = msg.utc and core_celestial and msg.utc or tod.utcOffset,
                         date = {tod.year, tod.month, tod.day}} or nil})
  elseif msg.cmd == 'run' then
    if not veh or not program then
      send({ev = 'error', what = 'no kart or no program'})
      return
    end
    local lap = jsonReadFile(DATA .. 'lap.json')
    if not lap then
      send({ev = 'error', what = 'no lap'})
      return
    end
    if msg.mode == 'follow' then
      veh:queueLuaCommand(string.format(
          "extensions.load('techspeedVideoFollow'); techspeedVideoFollow.follow(%q, %f, %f)", DATA .. 'lap.json',
          msg.delay, msg.force or 0))
    else
      veh:queueLuaCommand(string.format(
          "extensions.load('techspeedVideoFollow'); techspeedVideoFollow.race(%q, %f, %f, %f, %f)", DATA .. 'lap.json',
          msg.aggression or 1, msg.width or 1, msg.steerGain or 1, msg.grip or 0.95))
    end
    -- the lap's points and how far along it each is, for the kart's progress (the scenes go by it)
    local pts, along = {}, {0}
    for i, q in ipairs(lap.points) do
      pts[i] = vec3(q[2], q[3], q[4])
      if i > 1 then along[i] = along[i - 1] + pts[i]:distance(pts[i - 1]) end
    end
    run = {clock = -msg.delay, cues = msg.cues, next = 1, lights = false, mode = msg.mode, pts = pts, along = along,
           at = 1, veh = veh:getId()}
    active = nil
    send({ev = 'run', cues = #msg.cues})
  elseif msg.cmd == 'stop' then
    stop()
    send({ev = 'stopped'})
  end
end

local function onUpdate(dtReal, dtSim)
  if udp then
    while true do
      local text, ip, port = udp:receivefrom(65536)
      if not text then break end
      peer = {ip, port}
      local ok, msg = pcall(jsonDecode, text)
      if ok and type(msg) == 'table' then handle(msg) end
    end
  end
  if not run then return end
  run.clock = run.clock + dtSim
  if active then
    active.t = active.t + dtSim
    local h = active.scene.hours
    if h[1] ~= h[2] then setClock(h[1] + (h[2] - h[1]) * math.min(1, active.t / active.scene.seconds)) end
  end
  local veh = getPlayerVehicle(0)
  if not run.lights and run.clock >= 0 then
    run.lights = true
    if veh and run.mode == 'race' then veh:queueLuaCommand('techspeedVideoFollow.go()') end
    send({ev = 'lights', clock = run.clock})
  end
  -- the kart's progress: the nearest of the lap's next points to the middle of its wheel centres
  local frame = veh and program and kartFrame(veh, veh:getPosition())
  if frame then
    local best, bestD = run.at, math.huge
    for i = run.at, math.min(#run.pts, run.at + 60) do
      local d = run.pts[i]:squaredDistance(frame[1])
      if d < bestD then best, bestD = i, d end
    end
    run.at, run.off = best, math.sqrt(bestD)
  end
  local function due(c)       -- {index, clock, metres}: by the clock (the race AI: by the place after the lights)
    if c[3] and run.clock >= 0 and run.mode == 'race' then return run.along[run.at] >= c[3] end
    return run.clock >= c[2]
  end
  local cue = run.cues[run.next]
  while cue and due(cue) do
    startScene(cue[1])
    send({ev = 'scene', index = cue[1], clock = run.clock, metres = run.along[run.at]})
    run.next = run.next + 1
    cue = run.cues[run.next]
  end
  stateIn = stateIn - dtReal
  if stateIn <= 0 then
    stateIn = STATE_EVERY
    local v = veh and vec3(veh:getVelocity()) or vec3()
    send({ev = 'state', clock = run.clock, speedKmh = v:length() * 3.6, metres = run.along[run.at], off = run.off,
          kart = kartState})
  end
end

local function onExtensionLoaded()
  udp = socket.udp()
  if udp:setsockname('127.0.0.1', PORT) == nil then
    log('E', 'techspeedVideo', 'no UDP port ' .. PORT)
    udp = nil
    return
  end
  udp:settimeout(0)
  log('I', 'techspeedVideo', 'listening on ' .. PORT)
end

local function onExtensionUnloaded()
  stop()
  if udp then udp:close() end
  udp = nil
end

-- from the kart (lua/vehicle/extensions/techspeedVideoFollow.lua): its pedals, engine and lag on the lap
local function vehicleState(throttle, brake, rpm, steer)
  kartState = {throttle = throttle, brake = brake, rpm = rpm, steer = steer}
end

M.vehicleState = vehicleState
M.onUpdate = onUpdate
M.onExtensionLoaded = onExtensionLoaded
M.onExtensionUnloaded = onExtensionUnloaded
return M
