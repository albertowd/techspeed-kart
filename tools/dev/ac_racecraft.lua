-- Racing wheel to wheel, for AC's AI: a trial, run with ac_ai_levels.py --tweak tools/dev/ac_racecraft.lua. CSP lets an app (or a
-- track or a race mode, but not a car's own scripts) move an AI's line sideways and set how close it follows:
-- * side by side about a kart's width apart, instead of AC's 4 m;
-- * bump draft: behind a kart that chases another from outside its draft it stays in line and pushes;
-- * one of two level karts gives way before a tight corner, and karts ease back to the line before its apex.
local GAP, WIDE, EDGE = 1.35, 1.75, 1.25        -- m between two side by side, centre to centre; from a kart's centre to the edge
local TOW, FAR = 7, 45             -- m to the kart ahead: in its draft up to TOW, worth chasing up to FAR
local NEAR, EASE = 12, 1.4         -- m along the track to mind the others; m/s sideways
local K, clock, set = {}, 0, false
local function clamp(v, a, b) return math.max(a, math.min(b, v)) end
return function(t, sim, dt)
  if not set then
    set = true
    for i = 0, sim.carsCount - 1 do physics.setAIAggression(i, 0.95) end
    ac.log('LANES on, allowed ' .. tostring(physics.allowed()))
  end
  clock = clock + dt
  if clock < 0.05 then return end
  local step = clock
  clock = 0
  local n, len = sim.carsCount, sim.trackLengthM
  for i = 0, n - 1 do
    local c, k = ac.getCar(i), K[i] or {off = 0, on = false, stuck = 0}
    K[i] = k
    local s = c.splinePosition
    local a = ac.trackProgressToWorldCoordinate((s - 2 / len) % 1, true)
    local b = ac.trackProgressToWorldCoordinate((s + 2 / len) % 1, true)
    local ux, uz = b.x - a.x, b.z - a.z
    local l = math.max(0.1, math.sqrt(ux * ux + uz * uz))
    k.x = -((c.position.x - (a.x + b.x) / 2) * uz - (c.position.z - (a.z + b.z) / 2) * ux) / l      -- right of the line
    k.s, k.v = s, c.speedKmh / 3.6
    -- the room beside the line, here and in the next 60 m: a kart 3 m to the inside of it, with the line going to the inside
    -- edge at the apex, was steered back hard while braking, and ran wide on to the grass
    k.lo, k.hi = -99, 99
    for m = 0, 60, 10 do
      local w = ac.getTrackAISplineSides((s + m / len) % 1)
      k.lo, k.hi = math.max(k.lo, math.min(0, -(w.x - EDGE))), math.min(k.hi, math.max(0, w.y - EDGE))
    end
    k.want, k.near, k.lift, k.pair = 0, false, 1, false
    -- a tight corner (radius under 20 m) here or in the next 25 m
    k.tight, k.soon = false, false
    local p, q = ac.trackProgressToWorldCoordinate((s - 6 / len) % 1, true), ac.trackProgressToWorldCoordinate(s, true)
    for m = 6, 84, 6 do
      local e = ac.trackProgressToWorldCoordinate((s + m / len) % 1, true)
      local ax, az, bx, bz = q.x - p.x, q.z - p.z, e.x - q.x, e.z - q.z
      local turn = math.atan2(ax * bz - az * bx, ax * bx + az * bz)
      if math.abs(turn) > 6 / 24 then
        k.soon = true
        if m <= 42 and not k.tight then k.tight, k.right = true, turn > 0 end
      end
      p, q = q, e
    end
    -- from the first straight after a fifth of the lap: off the grid, through the first corners, not braking for one
    if t > 5 and s > 0.2 and s < 0.8 and not k.soon then k.go = true end
    k.ok = not c.isInPitlane and k.v > 5 and k.go
  end
  local function ahead(i, j) local d = (K[j].s - K[i].s) % 1 if d > 0.5 then d = d - 1 end return d * len end
  for i = 0, n - 1 do
    local k = K[i]
    if k.ok then
      local j, best = nil, NEAR
      for o = 0, n - 1 do
        if o ~= i and K[o].ok then
          local d = ahead(i, o)
          if math.abs(d) < NEAR then k.near = true end
          if d > 1.8 and d < best then j, best = o, d end
        end
      end
      if k.pass and (not K[k.pass].ok or ahead(i, k.pass) > NEAR or ahead(i, k.pass) < -2.5) then k.pass = nil end
      k.stuck = j and best < 4.5 and k.stuck + step or 0
      -- bump draft: the one ahead chases another from outside its draft. Passing it would leave both in open air: stay
      -- in line and push it, till it's in the draft of the next one
      local gap = FAR + 1
      if j then for o = 0, n - 1 do
        if o ~= i and o ~= j and K[o].ok then
          local d = ahead(j, o)
          if d > 1.8 and d < gap then gap = d end
        end
      end end
      local bump = j and not k.tight and not K[j].tight and k.pass == nil and best < 14 and gap < FAR and gap > (k.bump and TOW - 2 or TOW)
      if bump then k.want, k.stuck = K[j].x, 0 end
      k.bump = bump
      if k.pass == nil and not bump and j and not k.tight and ((k.v - K[j].v > 0.5 and best < 8) or k.stuck > 2) then
        local cost, side = 99, nil
        for sd = -1, 1, 2 do
          local x = K[j].x + sd * GAP
          local free = x > K[j].lo - 0.1 and x < K[j].hi + 0.1
          for o = 0, n - 1 do
            if o ~= i and o ~= j and K[o].ok and math.abs(ahead(i, o) - best / 2) < best / 2 + 2 and math.abs(K[o].x - x) < 1.3 then free = false end
          end
          if free and math.abs(x - k.x) < cost then cost, side = math.abs(x - k.x), sd end
        end
        if side then k.pass, k.side = j, side end
      end
      if k.pass then k.want = K[k.pass].x + k.side * GAP end
    else
      k.pass, k.stuck, k.bump = nil, 0, false
    end
  end
  -- side by side: GAP apart, the two drifting back to the AI's line together, both on the track
  for i = 0, n - 1 do for j = i + 1, n - 1 do
    if K[i].ok and K[j].ok and math.abs(ahead(i, j)) < 2.3 and (math.abs(ahead(i, j)) < 1.5 or math.abs(K[i].x - K[j].x) > 0.7) then
      local a, b = K[i], K[j]
      if a.x > b.x then a, b = b, a end
      local m = clamp((a.x + b.x) / 2 * 0.7, math.max(a.lo, b.lo) + GAP / 2, math.max(math.max(a.lo, b.lo) + GAP / 2, math.min(a.hi, b.hi) - GAP / 2))
      local g = (a.tight or b.tight) and WIDE or GAP
      a.want, b.want = m - g / 2, m + g / 2
      a.pair, b.pair = true, true
      local d = ahead(i, j)
      -- two level into a tight corner hit each other in it: before they brake one gives way, the one behind, or the
      -- one on the outside if they're level, and goes in after the other
      if (a.tight or b.tight) and not (K[i].yield == j or K[j].yield == i) then
        local right = a.tight and a.right or not a.tight and b.right
        local l = math.abs(d) > 0.6 and K[d > 0 and i or j] or right and a or b
        l.yield, l.pass = l == K[i] and j or i, nil
      end
    end
  end end
  for i = 0, n - 1 do
    local k = K[i]
    if k.yield then
      local d = ahead(i, k.yield)
      if not k.ok or not K[k.yield].ok or d > 2.6 or d < -3 or not (k.tight or K[k.yield].tight) then k.yield = nil else k.lift = 0 end
    end
    -- how far it keeps behind the one ahead: close on the straights, touching to push, a little more into a tight corner
    local care = not k.ok and 1 or k.tight and ((k.pass or k.pair or k.yield) and 1 or 0.35) or k.bump and 0 or 0.1
    if care ~= k.care then k.care = care physics.setAICaution(i, care) end
    if k.lift ~= (k.lifted or 1) then k.lifted = k.lift physics.setAIThrottleLimit(i, k.lift) end
    if k.near then
      if not k.on then k.on, k.off = true, clamp(k.x, -4, 4) end
      k.off = k.off + clamp(clamp(k.want, k.lo, k.hi) - k.off, -EASE * step, EASE * step)
      physics.setAISplineAbsoluteOffset(i, k.off, true)
    elseif k.on then
      k.off = k.off - clamp(k.off, -EASE * step, EASE * step)
      physics.setAISplineAbsoluteOffset(i, k.off, true)
      if math.abs(k.off) < 0.02 then k.on = false physics.setAISplineAbsoluteOffset(i, 0, false) end
    end
  end
end
