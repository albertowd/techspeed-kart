-- The kart drives Assetto Corsa's lap (tools/video_record.py). The lap file (written by the recorder, in BeamNG's axes)
-- has, for each moment, the middle of the kart's wheel centres and its forward and up axes; BeamNG's AIs want where
-- the vehicle's front is, which only the vehicle knows (its original front position from its reference node), so the
-- points are made here.
--
-- race    BeamNG's race AI (ai.driveUsingPath) drives AC's line, kept to a corridor round it, at the speeds it finds
--         the kart's grip allows: its own steering, throttle and brake, the tyres on the limit as its AI racers'. It
--         stands on the grid, braked, until go() (the lights going out)
-- follow  BeamNG's script AI chases AC's points at their times, with an optional push (its external force): the
--         video's. Alone it turned into Velopark's first corner too little, too late, and hit the wall; pushed, the
--         push did the driving (its throttle 0.12 on average, never full, against AC's 0.81: the engine near idle,
--         quiet, the tyres hardly slipping), so the pedals are AC's own (the lap's, from AC's take) and the push
--         only keeps the kart on AC's line
local M = {}

-- BeamNG's script AI steers as a gamepad would (input filter 1), so the game's gamepad assists (understeer
-- reduction, slower turn-in at speed, stabilisation: on by default) cut its steering as they would a player's; its
-- steering goes through the filter BeamNG's own race AI uses instead (smoothing, no assists). While the race AI
-- waits on the grid, its pedals are held (no throttle, full brake) and the kart's transbrake flag is up: the race AI
-- takes a kart that won't move for 5 s while it asks for throttle as crashed, and backs out at full lock (the first
-- try sat on the grid like that, a kart having no reverse); on a transbrake it knows it's held.
-- The race AI steers by the angle to the point it aims at (its steering input is that angle, in radians), made for
-- cars: on the kart (25 degrees of lock at the wheels: 100 of steering wheel at 4:1) it turned into Velopark's first
-- corner at 63 km/h with a fifth of its lock, ran wide and hit the wall. Its steering is turned up by steerGain.
local rawEvent = nil
local holding = false
local steerGain = 1
local padToAi = false        -- the script AI's steering through the race AI's filter (left off: see follow)
local friction = nil         -- the race AI's grip, set at the start (see go)
local pedals = nil           -- follow: AC's throttle and brake along the lap, {t, throttle, brake}, while they're used
local pedalAt = 1
local throttleNow, brakeNow = nil, nil

local function aiEvent(itype, ivalue, filter, ...)
  if itype == 'steering' and filter == (FILTER_PAD or 1) and padToAi then
    filter = FILTER_AI or 'FILTER_AI'
  elseif itype == 'steering' and filter == (FILTER_AI or 'FILTER_AI') then
    ivalue = math.max(-1, math.min(1, ivalue * steerGain))
  elseif holding and itype == 'throttle' then
    ivalue = 0
  elseif holding and itype == 'brake' then
    ivalue = 1
  elseif throttleNow and itype == 'throttle' then
    ivalue = throttleNow
  elseif brakeNow and itype == 'brake' then
    ivalue = brakeNow
  end
  return rawEvent(itype, ivalue, filter, ...)
end

local function hookInput()
  if not rawEvent then
    rawEvent = input.event
    input.event = aiEvent
  end
end

-- the lap's points where the kart's front goes, {x, y, z, t}, the first with the kart's axes
local function frontPoints(path)
  local lap = jsonReadFile(path)
  if not lap then
    log('E', 'techspeedVideo', 'no lap file ' .. tostring(path))
    return nil
  end
  local fp = obj:getOriginalFrontPositionRelative()          -- from the reference node: left, back, up
  local ref, mid = lap.ref, lap.mid                            -- the kart's axes: x right, y forward, z up
  -- the front from the middle of the wheel centres, in the kart's axes
  local off = {ref[1] - mid[1] - fp.x, ref[2] - mid[2] - fp.y, ref[3] - mid[3] + fp.z}
  local script = {}
  for i, p in ipairs(lap.points) do
    local f, u = vec3(p[5], p[6], p[7]), vec3(p[8], p[9], p[10])
    local r = f:cross(u)
    local at = vec3(p[2], p[3], p[4]) + r * off[1] + f * off[2] + u * off[3]
    script[i] = {x = at.x, y = at.y, z = at.z, t = p[1]}
    if i == 1 then
      script[i].dir = {x = f.x, y = f.y, z = f.z}
      script[i].up = {x = u.x, y = u.y, z = u.z}
    end
  end
  return script
end

-- race: width is the corridor's half width round AC's line (m), aggression the race AI's (0 to 1)
local function race(path, aggression, width, gain, grip)
  hookInput()
  steerGain = gain or 1
  friction = grip
  local script = frontPoints(path)
  if not script then return end
  local pts, last = {}, nil
  for _, p in ipairs(script) do                                -- one point a metre at most: no repeats on the grid
    if not last or (p.x - last.x) ^ 2 + (p.y - last.y) ^ 2 > 1 then
      pts[#pts + 1] = {x = p.x, y = p.y, z = p.z, r = width, dir = p.dir, up = p.up}
      last = p
    end
  end
  holding = true
  ai.setAggression(aggression)
  -- its brake is cut by its anti-lock control as the tyres slip, sideways too, and under understeer: a kart's solid
  -- rear axle scrubs a rear tyre through every corner, and it went into Velopark's corners only lifting, never
  -- braking (brake 0 all lap), then ran wide; both are off
  ai.driveUsingPath({script = pts, abBrakeControl = 'off', underSteerBrakeControl = 'off'})
  log('I', 'techspeedVideo', string.format('racing %d points, aggression %.2f, corridor %.1f m, steering x %.2f', #pts,
      aggression, width, steerGain))
end

-- the race AI plans its corner speeds on the tyres' friction (BeamNG's figure for them, times staticFrictionCoefMult):
-- by it the kart could take Velopark's first corner at 64 km/h, as AC's does (1.2 g), but BeamNG's kart pushes its
-- front tyres wide well before that, and at full lock it ran off from 53 km/h, never braking. A scripted path sets
-- the multiplier to at least 0.95 when the AI takes it up, so it's lowered here, at the start, to `friction`.

local function go()
  holding = false
  if friction then ai.setParameters({staticFrictionCoefMult = friction}) end
end

-- follow, pushed at 1: the video's way, the one that took every corner on AC's line and time. Its steering keeps the
-- gamepad filter it always had: through the race AI's filter, and turned up, it swung from lock to lock.
-- the lap's end: where AC's lap ends, the script AI stops steering and the kart ran straight on into the wall; there it
-- is stopped and the kart braked to a stop
local followLeft = nil       -- seconds of the lap left to follow
local stopped = false

local function follow(path, delay, force)
  hookInput()
  padToAi = false
  local script = frontPoints(path)
  if not script then return end
  ai.startFollowing({path = script, startDelay = delay or 0, externalForce = force or 0})
  followLeft = (delay or 0) + script[#script].t - script[1].t
  stopped = false
  pedals, pedalAt, throttleNow, brakeNow = nil, 1, nil, nil
  local lap = jsonReadFile(path)
  if lap and lap.points[1][11] then
    pedals = {}
    for i, q in ipairs(lap.points) do pedals[i] = {q[1] - script[1].t, q[11], q[12]} end   -- from the lap's start
  end
  log('I', 'techspeedVideo', string.format('following %d points over %.1f s, after %.1f s, %s', #script,
      script[#script].t, delay or 0, pedals and "on AC's pedals" or "on its own pedals"))
end

-- what the kart does, for the recorder's log: its pedals, steering and engine
local REPORT_EVERY = 0.5
local reportIn = 0

local function updateGFX(dt)
  if not rawEvent then return end
  if followLeft then
    followLeft = followLeft - dt
    if pedals and not stopped then                       -- AC's pedals at this moment of the lap (from its start)
      local now = pedals[#pedals][1] - followLeft         -- followLeft = the delay + the lap's length - elapsed
      while pedals[pedalAt + 1] and pedals[pedalAt + 1][1] <= now do pedalAt = pedalAt + 1 end
      if now >= 0 then
        throttleNow, brakeNow = pedals[pedalAt][2], pedals[pedalAt][3]
        rawEvent('throttle', throttleNow, FILTER_AI or 'FILTER_AI')
        rawEvent('brake', brakeNow, FILTER_AI or 'FILTER_AI')
      end
    end
    if followLeft <= 0 and not stopped then
      stopped = true
      throttleNow, brakeNow = nil, nil
      ai.setMode('disabled')
      log('I', 'techspeedVideo', 'the end of the lap: braking to a stop')
    end
    if stopped then
      rawEvent('throttle', 0, FILTER_AI or 'FILTER_AI')
      rawEvent('brake', 1, FILTER_AI or 'FILTER_AI')
      rawEvent('steering', 0, FILTER_AI or 'FILTER_AI')
    end
  end
  if holding then
    electrics.values.transbrake = 1
  elseif electrics.values.transbrake then
    electrics.values.transbrake = nil
  end
  reportIn = reportIn - dt
  if reportIn > 0 then return end
  reportIn = REPORT_EVERY
  local e = electrics.values
  obj:queueGameEngineLua(string.format('techspeedVideo.vehicleState(%.3f, %.3f, %.0f, %.3f)', e.throttle or 0,
      e.brake or 0, e.rpm or 0, e.steering_input or 0))
end

M.race = race
M.go = go
M.follow = follow
M.updateGFX = updateGFX
return M
