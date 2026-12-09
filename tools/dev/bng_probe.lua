-- techspeed_probe: a debug vehicle controller that finds what blows up first when the kart goes unstable in game.
-- The game's log only says "Instability detected for vehicle ID ..."; this one watches every node's speed against
-- the kart and every beam's stretch each frame, keeps the last frames, and when a node runs away (or turns NaN)
-- writes them to beamng.log under "techspeed_probe". Built in only with KART_PROBE=1 (tools/export_beamng.py).
local M = {}
M.type = "auxiliary"
M.relevantDevice = nil

local KEEP = 30           -- frames kept before the event
local RUNAWAY = 150       -- m/s against the kart: a node this fast is coming apart (a spinning tyre's tread
                          -- moves ~2x the kart's speed against it)
local names, cids, beams = {}, {}, {}
local ring, head, fired, frames = {}, 0, false, 0

local function nodeName(cid)
  return names[cid] or ("#" .. tostring(cid))
end

local function snapshot()
  local vecVel = obj:getVelocity()
  local top = {}
  local bad = false
  for _, cid in ipairs(cids) do
    local s = (obj:getNodeVelocityVector(cid) - vecVel):length()
    if s ~= s then bad = true; s = math.huge end
    if #top < 5 or s > top[#top][2] then
      top[#top + 1] = {cid, s}
      table.sort(top, function(a, b) return a[2] > b[2] end)
      if #top > 5 then top[6] = nil end
    end
  end
  local tb = {}
  for cid, b in pairs(beams) do
    local r = obj:getBeamLengthRefRatio(cid)
    local d = math.abs((r or 1) - 1)
    if d ~= d then d = math.huge end
    if #tb < 4 or d > tb[#tb][2] then
      tb[#tb + 1] = {cid, d}
      table.sort(tb, function(a, b) return a[2] > b[2] end)
      if #tb > 4 then tb[5] = nil end
    end
  end
  local parts = {}
  for _, e in ipairs(top) do parts[#parts + 1] = string.format("%s %.1f", nodeName(e[1]), e[2]) end
  local bparts = {}
  for _, e in ipairs(tb) do
    local b = beams[e[1]]
    bparts[#bparts + 1] = string.format("%s-%s %+.0f%%", nodeName(b[1]), nodeName(b[2]), (obj:getBeamLengthRefRatio(e[1]) - 1) * 100)
  end
  return string.format("speed %.1f m/s | nodes (m/s vs kart): %s | beams: %s", vecVel:length(),
    table.concat(parts, ", "), table.concat(bparts, ", ")), bad or (top[1] and top[1][2] > RUNAWAY)
end

local function init()
  names, cids, beams = {}, {}, {}
  for _, n in pairs(v.data.nodes) do
    names[n.cid] = n.name
    cids[#cids + 1] = n.cid
  end
  for _, b in pairs(v.data.beams) do
    if b.cid and b.id1 and b.id2 then beams[b.cid] = {b.id1, b.id2} end
  end
  ring, head, fired, frames = {}, 0, false, 0
  log("I", "techspeed_probe", "watching " .. tostring(#cids) .. " nodes")
end

local function reset()
  ring, head, fired, frames = {}, 0, false, 0
end

local function updateGFX(dt)
  if fired then return end
  frames = frames + 1
  local line, runaway = snapshot()
  head = head % KEEP + 1
  ring[head] = line
  if runaway and frames > 20 then           -- the first frames settle the spawn
    fired = true
    log("E", "techspeed_probe", "a node ran away; the last frames, oldest first:")
    for i = 1, KEEP do
      local j = (head + i - 1) % KEEP + 1
      if ring[j] then log("E", "techspeed_probe", string.format("[%d] %s", i - KEEP, ring[j])) end
    end
  end
end

M.init = init
M.reset = reset
M.updateGFX = updateGFX

return M
