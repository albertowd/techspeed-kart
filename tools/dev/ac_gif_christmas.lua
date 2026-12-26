-- The Christmas kart's film for tools/dev/ac_gif.py: a late afternoon at the track, the hat close up in turn with the
-- karts together, a view every 4 s. Look through the pictures and give ac_gif.py make the best moments.
--   python tools/dev/ac_gif.py film tools/dev/ac_gif_christmas.lua <folder> --seconds 55 --levels 100,100,100,100,100,100,100,100
--   python tools/dev/ac_gif.py make <folder> docs/christmas.gif --cuts 51.3-53.1,31.0-32.8,11.0-12.7 --colors 128   (0.4.1's)
local HOUR, FIRST, EACH, RATE = 17.0, 6, 4, 25     -- the time of day; s of the first view and of each; pictures a second

local function setClock()
  local now, zone = ac.getSim().timestamp, ac.getTimeZoneOffset() or 0
  if math.abs(zone) <= 14 then zone = zone * 3600 end       -- hours, not seconds
  ac.setWeatherExactUTC0Timestamp(now - now % 86400 + HOUR * 3600 - zone, true)
end

local function spot(c, r, u, f)      -- a point r m to the kart's right, u up and f ahead of its middle
  return c.position - c.up:clone():cross(c.look) * r + c.up * u + c.look * f
end

local function view(p, at, fov, focus)
  ac.setCurrentCamera(ac.CameraMode.Free)
  ac.setCameraPosition(p)
  ac.setCameraDirection((at - p):normalize(), vec3(0, 1, 0))
  ac.setCameraFOV(fov)
  ac.setCameraDOF(focus)
end

-- each view: its camera, and which side of the kart others should be on (1 ahead, -1 behind). The hat is seen from
-- behind and from ahead: in the corners it swings sideways, which from the side doesn't show
local VIEWS = {
  {'hat_from_behind', 1, function(c) view(spot(c, .72, .92, -1.4), spot(c, .4, .53, -.3), 40, 1.1) end},
  {'rear', 1, function(c) view(spot(c, 1.3, .95, -1.9), spot(c, .2, .35, .4), 46, 1.9) end},
  {'hat_from_ahead', -1, function(c) view(spot(c, .95, .85, .75), spot(c, .42, .52, -.4), 44, 1.2) end},
  {'front', -1, function(c) view(spot(c, 1.0, .65, 3.2), spot(c, .2, .4, -1), 40, 3.5) end},
}

local function company(side)         -- the kart with the others closest to it on that side
  local n, best, most = ac.getSim().carsCount, 0, -1
  for i = 0, n - 1 do
    local c, score = ac.getCar(i), 0
    for j = 0, n - 1 do
      local ahead = (ac.getCar(j).position - c.position):dot(c.look) * side
      if j ~= i and ahead > 1.5 and ahead < 15 then score = score + 1 / ahead end
    end
    if score > most then best, most = i, score end
  end
  return best
end

local clock, last, who, nextAt = false, -1, 0, 0
return function(t, sim, dt, shoot)
  if not clock and t > 1 then clock = true setClock() end
  if t < FIRST then return end
  local k = math.floor((t - FIRST) / EACH)
  local name, side, place = unpack(VIEWS[k % #VIEWS + 1])
  if k ~= last then last = k who = company(side) end
  local c = ac.getCar(who)
  place(c)
  if t >= nextAt then
    shoot(string.format('%s_kart%d_%02.0fkmh', name, who, c.speedKmh))
    nextAt = math.max(nextAt + 1 / RATE, t)
  end
end
