-- The kart's video's cameras (tools/kart_video.py): plays program.json's shots one after another during one race, keeps every
-- kart racing, and says when each cut and each shot comes (status.txt). It is the tracks' race video's app
-- (video/ac_app/race_video in their repositories) with three changes: a shot names the kart it follows (kart), it can start
-- as that kart comes to a place on the lap (from), and the karts race with all they have (push) instead of the leaders
-- being held back.
local program, step, phase, t, waited = nil, 0, nil, 0, 0
local lines, opened, hudBlocked, frames, started, ended = {}, false, nil, 0, false, false
local zone, zoneCheck, clockTarget
local target, dir = 0, nil
local hudMode
local function say(s)
  lines[#lines + 1] = s
  io.save(__dirname .. '/status.txt', table.concat(lines, '\n') .. '\n')
end
local function setClock(hours)
  local now = ac.getSim().timestamp
  local goal = now - (now % 86400) + hours * 3600
  if zone == nil then
    zone = ac.getTimeZoneOffset() or 0
    if math.abs(zone) <= 14 then zone = zone * 3600 end
  end
  ac.setWeatherExactUTC0Timestamp(goal - zone, true)
  zoneCheck = {target = goal % 86400, frames = 4}
end
local function checkZone()
  if not zoneCheck then return end
  zoneCheck.frames = zoneCheck.frames - 1
  if zoneCheck.frames > 0 then return end
  local err = (ac.getSim().timestamp % 86400) - zoneCheck.target
  if err > 43200 then err = err - 86400 elseif err < -43200 then err = err + 86400 end
  zoneCheck = nil
  if math.abs(err) > 60 then zone = zone + err; setClock(clockTarget) end
end
local function v3(a) return vec3(a[1], a[2], a[3]) end
-- a smooth curve through the points, u 0 to 1 (Catmull-Rom)
local function curve(pts, u)
  local n = #pts
  if n == 1 then return v3(pts[1]) end
  local x = math.max(0, math.min(1, u)) * (n - 1)
  local i = math.min(n - 2, math.floor(x))
  local f = x - i
  local p1, p2 = v3(pts[i + 1]), v3(pts[i + 2])
  local p0 = pts[i] and v3(pts[i]) or p1 * 2 - p2
  local p3 = pts[i + 3] and v3(pts[i + 3]) or p2 * 2 - p1
  return (p1 * 2 + (p2 - p0) * f + (p0 * 2 - p1 * 5 + p2 * 4 - p3) * (f * f)
    + (p1 * 3 - p0 - p2 * 3 + p3) * (f * f * f)) * 0.5
end
-- how far along its move the camera is, 0 to 1, t s into a shot: still, off gently, on at an even pace and gently to a stop,
-- all in the part of the shot that is used (program.pad s are cut off at each end)
local EASE = 2                           -- s it takes to get going, and to stop
local function eased(t, seconds)
  local x = math.max(0, math.min(1, (t - program.pad) / (seconds - 2 * program.pad)))
  local a = math.min(0.5, EASE / (seconds - 2 * program.pad))
  local function gone(y) y = y / a; return a * y * y * y * (1 - y / 2) end      -- its speed rises as 3y^2 - 2y^3
  if x < a then return gone(x) / (1 - a) end
  if x > 1 - a then return 1 - gone(1 - x) / (1 - a) end
  return (x - a / 2) / (1 - a)
end
local function cars() return ac.getSim().carsCount end
local function ahead(a, b) return ((a - b) % 1) * program.lap end   -- m from b on to a, along the lap
local function place(s, u, dt)
  local c = ac.getCar(target)
  local eye, look
  -- (at the start AC goes back to the cockpit's camera: left there, the karts far from kart 0 are drawn without drivers)
  if ac.getSim().cameraMode ~= ac.CameraMode.Free then ac.setCurrentCamera(ac.CameraMode.Free) end
  if s.kart_eye then
    -- the kart's axes, its nose's way smoothed so the picture doesn't shake with the steering
    local k = dir and 1 - math.exp(-dt / 0.12) or 1
    dir = dir and (dir + (c.look - dir) * k):normalize() or c.look:clone()
    local up = vec3(0, 1, 0)
    local right = dir:clone():cross(up):normalize()
    local function p(a) return c.position + right * a.x + dir * a.y + up * a.z end
    eye, look = p(curve(s.kart_eye, u)), p(curve(s.kart_look, u))
  else
    eye = curve(s.eye, u)
    look = curve(s.look, u)
  end
  ac.setCameraPosition(eye)
  ac.setCameraDirection((look - eye):normalize(), vec3(0, 1, 0))
  local f = s.fov
  ac.setCameraFOV(f[1] + (f[2] - f[1]) * u)
end
local function begin()
  step = step + 1
  local s = program.shots[step]
  if not s then return end
  t, waited, dir, phase = 0, 0, nil, 'wait'
  s.settle = s.settle or 0
  if s.hours[1] ~= clockTarget then clockTarget = s.hours[1]; setClock(clockTarget) end
  if s.kart then target = s.kart end                       -- (kart 0 starts last, kart 1 first)
  ac.setCurrentCamera(ac.CameraMode.Free)
  say('cut ' .. step .. ' ' .. s.name)
end
-- the field kept racing: nobody is retired to the pits; a kart that stands goes through the others until it's off again, and
-- one that stays there is put back on the line further on, out of the picture
local still, ghost, mended = {}, {}, 0
local function marshal(dt)
  local sim = ac.getSim()
  if not sim.isSessionStarted or sim.timeToSessionStart > -4000 then return end
  local function free(p, me)
    for j = 0, cars() - 1 do if j ~= me and ac.getCar(j).position:distance(p) < 5 then return false end end
    return true
  end
  local function seen(p) local d = p - sim.cameraPosition; return d:length() < 12 or d:normalize():dot(sim.cameraLook) > 0.6 and p:distance(sim.cameraPosition) < 220 end
  mended = mended + dt
  local mend = mended > 1
  if mend then mended = 0 end
  if mend and ac.getCar(0).fuel < 1 then physics.setCarFuel(0, 3) end
  for i = 1, cars() - 1 do
    local c = ac.getCar(i)
    physics.preventAIFromRetiring(i)
    physics.setAIPitStopRequest(i, false)
    if mend then                                   -- (the AI goes to the pits with damage)
      physics.setCarBodyDamage(i, vec4(0, 0, 0, 0)); physics.setSuspensionDamage(i, ac.Wheel.All, 0); physics.setCarEngineLife(i, 1000)
      if c.fuel < 1 then physics.setCarFuel(i, 3) end
    end
    still[i] = c.speedKmh < 6 and (still[i] or 0) + dt or 0
    if still[i] > 2.5 and not ghost[i] then ghost[i] = 0; physics.disableCarCollisions(i, true) end
    if ghost[i] then
      ghost[i] = c.speedKmh > 18 and ghost[i] + dt or 0
      if ghost[i] > 1.5 and free(c.position, i) then ghost[i] = nil; physics.disableCarCollisions(i, false) end
    end
    if still[i] > 7 then
      for m = 6, 60, 6 do
        local p = ac.trackProgressToWorldCoordinate((c.splinePosition + m / program.lap) % 1)
        if free(p, i) and not seen(p) and not seen(c.position) then
          physics.setAICarPosition(i, p, nil); still[i] = 0; say(string.format('  kart %d put back at %.0f', i, c.splinePosition * program.lap)); break
        end
      end
    end
  end
end
-- all of the AI's aggression and strength, for every kart (kart 0 too, whose aggression race.ini doesn't have): with none
-- of the first they queue up in the hairpins. CSP takes 0.95 for the launcher's 100%
local function push()
  for i = 0, cars() - 1 do
    physics.setAIAggression(i, 0.95 * program.aggression / 100)
    physics.setAILevel(i, program.level / 100)
  end
end
local logAt = 0
local late = {}                                    -- the shot's frames that came late: the graphics card is full
local function field()
  local slow, out = 0, {}
  for i = 0, cars() - 1 do
    local c = ac.getCar(i)
    if c.speedKmh < 8 then slow = slow + 1 end
    out[#out + 1] = string.format('%d:%d+%.2f@%.0f%s%s%s', i, c.lapCount, c.splinePosition, c.speedKmh, c.isInPitlane and 'P' or '',
      c.isRetired and 'R' or '', c.fuel < 1 and 'F' or '')
  end
  return string.format('field standing %d fps %.0f cpu %s | ', slow, ac.getSim().fps, tostring(ac.getSim().cpuOccupancy)) .. table.concat(out, ' ')
end
function script.update(dt)
  local sim = ac.getSim()
  if not ac.getCar(0) then return end
  frames = frames + 1
  if frames < 60 then return end
  if not program then
    program = JSON.parse(io.load(__dirname .. '/program.json'))
    physics.setCarAutopilot(true)
    ac.setAppsHidden(true)
    if ac.overrideLODMultiplier then ac.overrideLODMultiplier(nil, math.huge) end      -- every kart in full, however far
    pcall(ac.disableExtraHUDElements, {'sessionTime', 'fuel', 'proximity', 'virtualMirror', 'quickPitsMenu', 'leaderboard',
      'startingLights', 'wrongWay', 'ping', 'damage'}, true)
    pcall(ac.blockSystemMessages, '.')
    local ok, b = pcall(ui.onExclusiveHUD, function(mode)
      if mode ~= hudMode then hudMode = mode; say('  hud ' .. tostring(mode)) end
      return true
    end)
    if ok then hudBlocked = b end
    say('loaded ' .. ac.getTrackID() .. '/' .. ac.getTrackLayout() .. ', karts ' .. sim.carsCount)
    push()
    clockTarget = program.shots[1].hours[1]; setClock(clockTarget)
  end
  checkZone()
  if not opened then
    place(program.shots[1], 0, dt)
    ac.setCurrentCamera(ac.CameraMode.Free)
    if not io.fileExists(__dirname .. '/begin.txt') then return end
    opened = true; say(string.format('begun, kart 0 at aggression %.2f, level %.2f', ac.getCar(0).aiAggression, ac.getCar(0).aiLevel)); begin()
  end
  local s = program.shots[step]
  if not s then
    if not ended then ended = true; say('done') end
    return
  end
  logAt = logAt + dt
  if logAt > (program.log or 10) then logAt = 0; say(field()) end
  marshal(dt)
  if not s.standing and not started then started = ac.tryToStart(true) end
  if phase == 'wait' then
    waited = waited + dt
    place(s, 0, dt)
    local go = waited >= s.settle
    if go and s.lights then go = sim.isSessionStarted and sim.timeToSessionStart <= s.lights * 1000 end
    if go and s.from then                          -- (it doesn't come by in two laps: from wherever it is)
      local close = ahead(s.from / program.lap, ac.getCar(target).splinePosition) < 5
      go = sim.isSessionStarted and sim.timeToSessionStart < -5000 and (close or waited > 130)
      if go and not close then say('  it never came by') end
    end
    if go then phase = 'run'; t = 0; say('shot ' .. step .. ' ' .. s.name .. string.format(' kart %d', target)) end
    return
  end
  t = t + dt
  local u = t / s.seconds
  if dt > 0.025 then late[#late + 1] = string.format('%.2f', t) end
  if s.hours[2] ~= s.hours[1] then
    clockTarget = s.hours[1] + (s.hours[2] - s.hours[1]) * math.min(1, u); setClock(clockTarget)
  end
  place(s, eased(t, s.seconds), dt)
  if u >= 1 then
    say('  late frames ' .. #late .. ': ' .. table.concat(late, ' ')); late = {}
    begin()
  end
end
