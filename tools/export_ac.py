"""Assetto Corsa converter: source .blend/.fbx -> content/cars/<car_id>/.

    python tools/export_ac.py [car_id ...]

Axes: kart (x right, y fwd, z up) -> AC (X left, Y up, Z fwd): (-x, z, y).
The kn5 origin is on the ground under the CoG; GRAPHICS_OFFSET drops it by
the CoG height.
"""
import copy
import io
import json
import math
import os
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_bridge as bb  # noqa: E402
import kn5  # noqa: E402
from cars import AC_CARS, built_skins, governed_torque  # noqa: E402
from textures import skins_dir  # noqa: E402
import ac_driver  # noqa: E402
import techspeed_brand  # noqa: E402
from kart_model import (ATLAS, DRIVER_EYE_BACK, DRIVER_EYE_X, DRIVER_EYE_Z, KINGPIN_AXIS,  # noqa: E402
                        BALLAST_MAX, ONBOARD_CAMERAS, PEDAL_TRAVEL, PEDAL_X, PEDAL_Y, PEDAL_Z, SEAT_OFFSET_X, family,
                        onboard_camera, warp_y)
from materials import MATERIALS  # noqa: E402

ROOT = os.path.dirname(HERE)
REF = os.path.join(ROOT, "reference", "GoKart_0.5c")     # the old GoKart mod: its sound banks (sfx())
ONBOARD_ENGINE_VOLUME = 1.4     # CSP multiplier on the cockpit engine (the exterior event played up close)
# The centrifugal clutch's heat, the same numbers as the BeamNG build (export_beamng.engine_part, which BeamNG's
# centrifugalClutch.lua turns into the same model): a ~1.2 kg drum and shoes, cooling to the air (~40 s time constant),
# a warning at 150 C, from 200 C losing grip down to half at 300 C, ruined (a quarter grip) at 320 C.
CLUTCH_THERMALS = dict(mass=1.2, cp=490.0, cool=20.0 * 0.75, warn=150.0, safe=200.0, span=100.0, ruin=320.0)
# tyres.ini ROLLING_RESISTANCE_0 per unit of rolling resistance coefficient, from the script's steady log lines
# (2026-11-19, 9hp at Velopark, flat out on 24/65): at 35 the kart levelled off at 65-67 km/h with ~85 N rolling; at
# 13, ~19 N. Between them ~3.1 N per unit; the ~50 N for 0.025 (and ~71.5 km/h) is at ~23. 23 / 0.025 = 920.
AC_RR0_PER_CRR = 920
CLUTCH_SCRIPT = """\
-- Techspeed rental kart (Custom Shaders Patch car physics script): direct chain drive, one gear, no neutral, no
-- reverse, and a centrifugal clutch on the engine that heats up when it slips.
--
-- The clutch's grip rises with engine rpm from %(rpm0)d to %(rpm1)d (the shoes fly out), up to %(lock).1f Nm: the
-- throttle revs the engine into it and it lets go as the engine drops back to idle. Until the kart is fast enough
-- for the engine to reach %(rpm1)d rpm in gear, it slips, and slipping turns torque x slip speed into heat in the drum.
-- A slow corner or a standing start keeps it slipping longer and heats it more; it cools to the air. From %(safe).0f C
-- it loses grip (and slips more), down to half at %(safe).0f + %(span).0f C; at %(ruin).0f C it's ruined until a reset.
-- The same model as the BeamNG build. The temperature is in carPh.controllerInputs[0] (CPHYS_SCRIPT_0) and on the
-- Lua debug app.
local carPh = ac.accessCarPhysics()

local LOCK, RPM0, RPM1 = %(lock).3f, %(rpm0)d, %(rpm1)d
local HEAT_CAP = %(mass).3f * %(cp).1f                      -- J/K
local COOL, SAFE, SPAN, RUIN, WARN = %(cool).2f, %(safe).1f, %(span).1f, %(ruin).1f, %(warn).1f
local tAmb = 25
local temp = tAmb
local ruined = false
-- On a race grid AC holds the karts still until the start, and its AI revs the engines there. With the clutch
-- engaging against the held kart it slipped at full engine torque (~5 kW into the drum, ~8 C a second), was ruined
-- before the lights went out and the AI crawled away and retired. Until the start the clutch stays open and cool,
-- like a driver on the grid holding the kart with the clutch disengaged.
local held = false
-- The rental's brake pedal also frees the clutch (it only couples with the brake off): from BRAKE0 of pedal the
-- clutch lets go, by BRAKE1 it's free, so braking neither drags the engine down nor loads the clutch. Only for a
-- human driver: AC's AI rides the brake and the throttle together (pulling out of its pit box, trail braking), and
-- with the interlock it lost drive and looped pit stops or crawled.
local BRAKE0, BRAKE1 = %(brake0).2f, %(brake1).2f
local brakeFree = 1
-- trouble reports in the CSP log (custom_shaders_patch.log), lines starting "techspeed": a hot or ruined clutch,
-- or a kart on the throttle that hasn't moved for a few seconds
local hotLogged, ruinLogged, stuckTime = false, false, 0
local cbCalls, cbTorque, cbSlip = 0, 0, 0                   -- what the clutch below last did, for the stuck report
-- coast-down for a human driver: off both pedals with the clutch open (below RPM0), the kart slows on drag and
-- rolling resistance alone; the log gets the deceleration and the rolling resistance it implies
local MASS, CDA, R_TYRE = %(mass_kg).1f, %(cda).3f, %(r_tyre).4f
local coastTime, coastV0, coastSumV = 0, 0, 0
-- steady flat-out speed for a human driver: drive force from the engine's torque against air drag; what's left is
-- rolling resistance (on a flat straight)
local steadyTime, steadyV0, steadyLogged = 0, 0, -1
-- every kart's start: where it stood at the green and where it is 10 s later (to find what blocks a grid)
local startPos, startClock, startLogged = nil, 0, false
local STEER_LOCK, aiSteerIn = %(steer_lock).1f, 0
-- the front wheels' lock (deg) and the wheelbase (m), for the most steering the front tyres can use at a speed
local WHEEL_LOCK, WHEELBASE = %(wheel_lock).2f, %(wheelbase).3f
local aiStuck, aiReverse, aiForward, aiStraight = 0, 0, 0, false
-- s it has stood on its brake, nothing in its way; driving back onto the track from there; put in its box by AC
local aiBraked, aiRejoin, parked = 0, false, false
local lastX, lastZ = nil, nil
local aiSteerOut, steerDeg = 0, false
local AI_HANDS = 8                       -- locks a second the AI's steering turns at the most (below)
-- the braking the AI counts on (ai.ini BRAKE_HINT): less of it, so it brakes earlier, the lower its strength (below)
local BRAKE_HINT, BRAKE_HINT_LESS, BRAKE_HINT_MIN = %(brake_hint).2f, 0.6, 0.42
local aiHint = BRAKE_HINT
-- the AI's right foot (below): down or up, held at least FOOT_HOLD s, all the way down in FOOT_DOWN s, up in FOOT_UP s
local FOOT_ON, FOOT_OFF, FOOT_HOLD, FOOT_DOWN, FOOT_UP, FOOT_FULL = 0.5, 0.2, 0.3, 0.5, 0.15, 0.97
local FOOT_EASE = 0.4                    -- up, with no brake: a lift mid-corner, eased (below)
local footGas, footOn, footHold = 0, false, 0
-- the other karts looked at 10 times a second, not every physics step: after a race all 36 stopped at their pit
-- boxes, each looking at the other 35 333 times a second, and AC ran at 99%% CPU
local nearClock, queued, beside, blocked = 0, false, 0, false
local queuedFor, goAround, alongside, squeezeLogged = 0, false, 0, 0
-- (isInPit: whether this CSP has it; a missing field on a car's state is an error)
local hasInPit = pcall(function() return ac.getCar(0).isInPit end)
local wasPitBound = false
-- the setup's ballast (setup.ini CUSTOM_SCRIPT_ITEM_BALLAST, kg): AC's own mass stays the kart's, and the blocks' weight
-- is added where they sit, beside the seat on the left. The kg go to carPh.controllerInputs[2], for the car script that
-- shows the blocks (extension/ballast.lua). Once made, the weight stays: no ballast is a gram of it.
local ballastItem = ac.getScriptSetupValue('BALLAST')
local BALLAST_AT, BALLAST_BOX = %(ballast_at)s, vec3(0.06, 0.14, 0.34)
local ballastKg, ballastMade = 0, false
local function updateBallast()
  local kg = ballastItem and math.max(0, math.floor(ballastItem.value + 0.5)) or 0
  if BALLAST_AT ~= nil and (kg > 0 or ballastMade) then
    ac.setExtraMass(BALLAST_AT, math.max(kg, 0.001), BALLAST_BOX)
    ballastMade = true
  end
  if kg ~= ballastKg then
    ac.log(string.format('techspeed car %%d ballast: %%d kg', car and car.index or 0, kg))
    ballastKg = kg
  end
  carPh.controllerInputs[2] = kg
end

-- another kart within 3.5 m ahead (way 1) or behind (way -1) of this one, and within 1.6 m either side of its way
local function kartNear(way)
  local sim = ac.getSim()
  local me = ac.getCar(car and car.index or 0)
  if sim == nil or me == nil then return false end
  for i = 0, sim.carsCount - 1 do
    local c = ac.getCar(i)
    if c ~= nil and c.index ~= me.index then
      local dx, dz = c.position.x - me.position.x, c.position.z - me.position.z
      local along = (dx * me.look.x + dz * me.look.z) * way
      local side = math.abs(dx * me.look.z - dz * me.look.x)
      if along > 0.3 and along < 3.5 and side < 1.6 then return true end
    end
  end
  return false
end
-- another kart alongside this one (within 2.2 m ahead or behind) 0.8 to 1.6 m to its side, about to touch, centre to centre: 1 on
-- its left, -1 on its right, 0 none. (Without the 0.8 m a kart queued right behind counted as alongside: at Taruma
-- the back of the outside column, 5 m off the AI line, was steered away from it, and the 4 karts never started.)
local function kartBeside()
  local sim = ac.getSim()
  local me = ac.getCar(car and car.index or 0)
  if sim == nil or me == nil then return 0 end
  for i = 0, sim.carsCount - 1 do
    local c = ac.getCar(i)
    if c ~= nil and c.index ~= me.index then
      local dx, dz = c.position.x - me.position.x, c.position.z - me.position.z
      local along = dx * me.look.x + dz * me.look.z
      local left = dx * me.look.z - dz * me.look.x
      if math.abs(along) < 2.2 and math.abs(left) > 0.8 and math.abs(left) < 1.6 then return left > 0 and 1 or -1 end
    end
  end
  return 0
end
-- the steering the road's own bend takes just ahead of a kart (a share of the lock, positive to the right): the bend of
-- AC's AI line over the next few metres. 0 where the track has no line.
local function bendAhead(me, sim)
  if me == nil or sim == nil or sim.trackLengthM < 50 or not ac.hasTrackSpline() then return 0 end
  local function at(m) return ac.trackProgressToWorldCoordinate((me.splinePosition + m / sim.trackLengthM) %% 1, true) end
  local a, b, c = at(-3), at(3), at(9)
  local ux, uz, vx, vz = b.x - a.x, b.z - a.z, c.x - b.x, c.z - b.z
  local right = math.atan2(ux * vz - uz * vx, ux * vx + uz * vz)         -- how far the way turns over 6 m (rad)
  return math.max(-1, math.min(1, math.deg(math.atan(WHEELBASE * right / 6)) / WHEEL_LOCK))
end
-- off the grid, off the grass: at Taruma the road's edge comes in a metre over the first 100 m. The outside column went
-- straight on, or a little away from the karts level with it, and ended with its wheels at the grass, one after another.
-- On a straight with less than EDGE m to the edge (from the kart's side), here or where the road narrows in the next
-- 24 m, edgeSide is the way back (1 left, -1 right, else 0) and edgeSteer the most it may steer the other way (a share
-- of the lock): with the road, and back at 0.8 m/s at the most.
local EDGE = 0.7
local edgeSide, edgeSteer = 0, 0
local function keepOffEdge(bendNow)
  edgeSide = 0
  local sim = ac.getSim()
  local me = ac.getCar(car and car.index or 0)
  if sim == nil or me == nil or sim.trackLengthM < 50 or not ac.hasTrackSpline() then return end
  if me.speedKmh < 5 or math.abs(bendNow) * WHEEL_LOCK > 1 then return end
  local function at(m) return (me.splinePosition + m / sim.trackLengthM) %% 1 end
  local a, b = ac.trackProgressToWorldCoordinate(at(-3), true), ac.trackProgressToWorldCoordinate(at(3), true)
  local ux, uz = b.x - a.x, b.z - a.z
  local len = math.sqrt(ux * ux + uz * uz)
  if len < 1 then return end
  ux, uz = ux / len, uz / len
  local off = (me.position.x - (a.x + b.x) / 2) * uz - (me.position.z - (a.z + b.z) / 2) * ux      -- left of the line (m)
  local drift = me.velocity.x * uz - me.velocity.z * ux                                            -- going left (m/s)
  local here = ac.getTrackAISplineSides(at(0))
  local left, right = here.x, here.y
  for m = 4, 24, 4 do
    -- (only what the road narrows: where the line crosses it, the line's own distance to an edge shrinks too, and the
    -- inside column, held off an edge that wasn't near, lifted)
    local sides = ac.getTrackAISplineSides(at(m))
    local less = math.max(0, here.x + here.y - sides.x - sides.y)
    left = math.min(left, here.x - math.min(less, math.max(0, here.x - sides.x)))
    right = math.min(right, here.y - math.min(less, math.max(0, here.y - sides.y)))
  end
  local lackLeft, lackRight = EDGE - (left - off - 0.7), EDGE - (right + off - 0.7)      -- how much too near each edge
  local lack = math.max(lackLeft, lackRight)
  if lack <= 0 then return end
  edgeSide = lackRight > lackLeft and 1 or -1
  local v = math.max(4, me.speedKmh / 3.6)
  local perLock = math.rad(WHEEL_LOCK) / WHEELBASE * v * v
  edgeSteer = bendNow * edgeSide - math.max(-0.1, math.min(0.1, 1.5 * (math.min(0.8, lack) - drift * edgeSide) / perLock))
end
local bend = 0
local sinceGreen = 0
local crashClock, crashCooldown = 0, 0
local trace, steerHist, speedHist, traceAt = {}, {}, {}, 1
local aiClutch = -1
local aiBrake = 0                                           -- the AI's brake pedal as the script gives it (below)
-- bunching (AI karts piling up in tight corners): the karts round this one and the nearest ahead in its way, looked at
-- 10 times a second (kartsAround); what the AI asked against what the script gave it (its throttle as a foot, the
-- brake held to 70%%, the steering limited); a "bunch" report when 2 or more karts are within 4 m of it, and a lap
-- report of how often each of the script's changes was at work
local around, aheadGap, aheadClosing = {}, -1, 0
local gasAsked, brakeAsked, steerLim, steerClip = 0, 0, 0, false
local bunchCooldown = 0
local lapNo, lapT, lapMin, lapMinAt, clipT, capT, footT, bunchT = -1, 0, 999, 0, 0, 0, 0, 0

-- the karts within 4 m of this one, centre to centre (each with how far ahead and to the left of it), and the nearest
-- one ahead in its way (within 1.6 m either side, up to 15 m ahead): its gap (m, centre to centre) and how fast this
-- kart closes on it (km/h). Karts in the pit lane aren't counted.
local function kartsAround()
  local sim = ac.getSim()
  local me = ac.getCar(car and car.index or 0)
  local list, gap, closing = {}, -1, 0
  if sim == nil or me == nil then return list, gap, closing end
  for i = 0, sim.carsCount - 1 do
    local c = ac.getCar(i)
    if c ~= nil and c.index ~= me.index and not c.isInPitlane then
      local dx, dz = c.position.x - me.position.x, c.position.z - me.position.z
      local along = dx * me.look.x + dz * me.look.z
      local left = dx * me.look.z - dz * me.look.x
      if dx * dx + dz * dz < 16 then list[#list + 1] = {c = c, along = along, left = left} end
      if along > 0.3 and along < 15 and math.abs(left) < 1.6 and (gap < 0 or along < gap) then
        gap = along
        closing = 3.6 * ((me.velocity.x - c.velocity.x) * me.look.x + (me.velocity.z - c.velocity.z) * me.look.z)
      end
    end
  end
  return list, gap, closing
end

local function grip()
  if ruined then return 0.25 end
  return math.min(1, math.max(0.5, 1 - 0.5 * (temp - SAFE) / SPAN))
end

-- engine and gearbox speeds in rad/s; returns the torque back on the engine and the torque into the gearbox
ac.replaceClutch(function (engineVelocity, rootVelocity, engineInertia, rootInertia, clutchAmount, dt)
  if held then
    temp = temp - COOL * (temp - tAmb) * dt / HEAT_CAP
    return 0, 0
  end
  local rpm = engineVelocity * (30 / math.pi)
  local x = math.min(1, math.max(0, (rpm - RPM0) / (RPM1 - RPM0)))
  local capacity = LOCK * x * x * (3 - 2 * x) * grip() * brakeFree
  local slip = engineVelocity - rootVelocity
  local torque = capacity * slip / (math.abs(slip) + 4)
  temp = temp + (math.abs(torque * slip) - COOL * (temp - tAmb)) * dt / HEAT_CAP
  if temp >= RUIN then temp, ruined = RUIN, true end
  cbCalls, cbTorque, cbSlip = cbCalls + 1, torque, slip
  return -torque, torque
end)

function script.update(dt)
  updateBallast()
  local isAI = carPh.inputMethod == ac.InputMethod.AI
  local steerAsked = carPh.steer or 0                -- the driver's (or AI's) steering, before the script touches it
  gasAsked, brakeAsked, steerClip = carPh.gas or 0, carPh.brake or 0, false   -- the AI's pedals, likewise
  if math.abs(steerAsked) > 1.01 then steerDeg = true end                -- steering read as degrees, not -1..1
  tAmb = carPh.ambientTemperature or tAmb
  local sim = ac.getSim()
  held = sim ~= nil and sim.raceSessionType == ac.SessionType.Race and not sim.isSessionStarted
  if sim ~= nil and sim.isSessionStarted then sinceGreen = sinceGreen + dt end
  local csAI = isAI and ac.getCar(car and car.index or 0) or nil
  -- the start aids below (steering limit, throttle floor) only off the grid: left on, they put AI karts leaving the
  -- pits (tight, slow, full lock) into the pit-exit wall
  local inPits = csAI ~= nil and csAI.isInPitlane
  -- heading for the pits, in the lane or at its box (after the flag every kart drives to its box and stops there:
  -- not stuck)
  local pitBound = csAI ~= nil and (csAI.isInPitlane or csAI.isAIGoingToPits or (hasInPit and csAI.isInPit))
  if csAI ~= nil and csAI.isAIGoingToPits ~= wasPitBound then
    wasPitBound = csAI.isAIGoingToPits
    -- why the AI pits (in a 4-lap race, with damage off, all 35 headed in on the 3rd lap)
    pcall(function()
      local w = {}
      for i = 0, 3 do
        local wh = csAI.wheels[i]
        w[#w + 1] = string.format('%%.3f/%%.1f km/%%.0f C', wh.tyreWear, wh.tyreVirtualKM, wh.tyreCoreTemperature)
      end
      ac.log(string.format('techspeed car %%d pits: going %%s, lap %%d, fuel %%.2f l, engine life %%.0f, damage '
        .. '%%.0f/%%.0f/%%.0f/%%.0f/%%.0f, spline %%.3f, tyres (wear/virtual/core) %%s', car and car.index or -1,
        tostring(wasPitBound), csAI.lapCount, csAI.fuel, csAI.engineLifeLeft, csAI.damage[0], csAI.damage[1],
        csAI.damage[2], csAI.damage[3], csAI.damage[4], csAI.splinePosition, table.concat(w, ', ')))
    end)
  end
  nearClock = nearClock - dt
  if isAI and nearClock <= 0 then
    nearClock = 0.1
    -- (up to 5 km/h: looked at only below 2, a kart creeping at 2-4 km/h into the one ahead read as not queued)
    queued = carPh.speedKmh < 5 and kartNear(1)
    -- queued 5 s behind a kart that doesn't move either (at Taruma's 420 m kink one hit the barrier and stuck there,
    -- and the one behind stood 26 s, its AI asking full lock to go round it): it goes round, with its own steering
    -- and throttle, till it's rolling (8 km/h)
    queuedFor = queued and queuedFor + 0.1 or 0
    if queuedFor > 5 and not pitBound then goAround = true end
    if goAround and carPh.speedKmh > 8 then goAround = false end
    if goAround then queued = false end
    blocked = carPh.speedKmh < 20 and not goAround and (queued or kartNear(1))
    alongside = kartBeside()
    beside = sinceGreen < 15 and carPh.speedKmh < 30 and alongside or 0
    local bendNow = bendAhead(csAI, sim)
    bend = sinceGreen < 15 and bendNow or 0
    if sinceGreen < 20 and not (held or inPits or pitBound or parked) then keepOffEdge(bendNow) else edgeSide = 0 end
    if not held then around, aheadGap, aheadClosing = kartsAround() end
    -- retired, AC puts it in its pit box, on the brake: it stays there
    local x, z = carPh.position.x, carPh.position.z
    if lastX ~= nil and not held and (x - lastX) ^ 2 + (z - lastZ) ^ 2 > 100 then parked = true end
    lastX, lastZ = x, z
  end
  local startAid = sinceGreen < 15 and not inPits
  if csAI ~= nil and csAI.aiLevel >= 0 then
    -- below 90%% strength the AI has less throttle (80%% of it from strength 80 down), comes slower to a corner and
    -- brakes later, already turning: the rear brakes swung the kart round, and in Guapore's hairpins the 70 to 80%%
    -- karts fought it with the steering, went off and were retired. They brake earlier, before they turn.
    local hint = math.max(BRAKE_HINT_MIN, BRAKE_HINT - BRAKE_HINT_LESS * math.max(0, 1 - csAI.aiLevel))
    if math.abs(hint - aiHint) > 0.005 then
      aiHint = hint
      ac.setAIBrakeHint(hint)
    end
  end
  if isAI and not held and not inPits then
    -- the AI steers hard for its line from a grid slot or after an off, and at a standstill the turned front tyres
    -- held the kart against the throttle (a driver turns less and rolls; the AI went to full lock on the grass and
    -- stayed there). Below 1 km/h its steering is limited to 35%% of lock, the limit fading out by 3 km/h, all race
    -- (not in the pit lane, where it needs the lock). (steer read as degrees when over 1) (Fading out from 10 to 20
    -- km/h, a kart slowed behind another in Taruma's hairpin couldn't turn enough to make it, stopped and backed out
    -- into the karts behind: 8 of them were retired on the 1st lap. From 2 to 8 km/h, the back of the pack crawled
    -- round it at 3 km/h with 46%% of lock, the AI asking 90%%, till the leaders lapped them there and AC retired 10.
    -- Stopped, the kart gets its throttle below instead.)
    local s = carPh.steer or 0
    aiSteerIn = s
    local unit = steerDeg and STEER_LOCK or 1
    if edgeSide ~= 0 and s / unit * edgeSide > edgeSteer then s = edgeSteer * edgeSide * unit end
    local k = goAround and 1 or math.min(1, math.max(0, (carPh.speedKmh - 1) / 2))
    local lim = unit * (0.35 + 0.65 * k)
    -- at speed, no more lock than the front tyres can use: the turn the kart's grip allows (1.4 g) plus the tyres'
    -- slip (their peak at 7.5 deg, and a little). Through Velopark's north turn at ~50 km/h the AI asked 90%% of lock
    -- (~45%% is all the tyres use there), the kart ploughed on, and it flicked to full lock the other way
    local v = carPh.speedKmh / 3.6
    if v > 3 then
      local useful = (math.deg(math.atan(WHEELBASE * 1.4 * 9.81 / (v * v))) + 9) / WHEEL_LOCK
      lim = math.min(lim, unit * math.max(0.3, useful))
    end
    if startAid then
      -- off the grid, the karts go straight in their columns until they are rolling: with 36 karts, the 4th row's
      -- pair asked ~90%% lock towards each other for the line between them, met side by side and stopped the rows
      -- behind. 12%% of lock below 20 km/h, all of it by 35 km/h. On top of it, what the road's own bend takes, its way
      -- only, and half as much again: Farroupilha's first corner starts at the line, and held to 12%% the kart ran wide,
      -- lifted at 18 km/h, so never got its lock back, and stopped by the tyres.
      local g = math.min(1, math.max(0, (carPh.speedKmh - 20) / 15))
      local own = s * bend > 0 and 1.5 * math.abs(bend) or 0
      lim = math.min(lim, unit * (0.12 + own + 0.88 * g))
    end
    steerLim, steerClip = lim, math.abs(s) > lim
    if math.abs(s) > lim then s = s > 0 and lim or -lim end
    if startAid and carPh.speedKmh < 30 then
      -- and none towards a kart alongside: even at 12%% the 4th row's pair closed 5 m in 8 m and met. A little away
      -- from it instead.
      if beside ~= 0 and s * beside < 0 then s = beside * 0.06 * unit end
    end
    carPh.steer = s
  end
  if isAI and not held and startAid then
    -- and with that much steering asked it kept to ~11%% throttle at the clutch's bite point, standing still, until
    -- AC retired it (on Velopark and on Monza). Off the brake below 5 km/h it gets at least 70%% throttle, so it
    -- rolls and finds its line.
    if carPh.speedKmh < 5 and (carPh.brake or 0) < 0.05 and not carPh.areControlsLocked then
      carPh.gas = math.max(carPh.gas or 0, 0.7)
    end
    -- and below 20 km/h with no kart in its way (3.5 m ahead), off its brake and on 70%% throttle, straight on with
    -- the steering above: at Taruma the back of the outside column, 5 m off the AI line, wanted full lock across the
    -- inside column, so its AI stood on the brake (0.7, no throttle) for 10 s and more, and AC retired the 4 of them
    if carPh.speedKmh < 20 and not blocked and not carPh.areControlsLocked then
      carPh.brake, carPh.gas = 0, math.max(carPh.gas or 0, 0.7)
    end
  end
  if isAI and not held and not inPits and not pitBound and aiReverse <= 0 and aiForward <= 0 and not startAid
      and carPh.speedKmh < 5 and (carPh.brake or 0) < 0.05 and not blocked and not carPh.areControlsLocked then
    -- and the same all race: slowed to a stop in a corner (Taruma's 290 m one, behind a lap-1 pile), the AI asked
    -- full lock and 7%% throttle and stood at the apex for 25 s, the karts behind queued till AC retired 7 of them.
    -- Below 5 km/h, off the brake, nothing in its way: at least 70%% throttle, and by 8 km/h its lock is back.
    carPh.gas = math.max(carPh.gas or 0, 0.7)
  end
  if held then
    -- a (re)start: the start aids, the unsticking and the start report begin again (after a restart the timer ran
    -- on, the aids were off and the unsticking backed the AI karts off the grid)
    sinceGreen, aiStuck, aiReverse, aiForward, startLogged, startPos = 0, 0, 0, 0, false, nil
    aiBraked, aiRejoin, parked = 0, false, false
  end
  if isAI then
    -- the AI's brakes: the rental brakes the rear axle only. Braking into Velopark's north hairpin while turning in,
    -- the kart's yaw swung side to side every 0.1 s and the AI's steering chased it off the track (a driver feels
    -- it; the AI can't). AI karts get 45%% of their braking on the front axle, and their pedal held to 70%%.
    -- And the pedal as a foot, not a switch: into Taruma's hairpin the AI pumped it, 0.99 and 0 every 0.1-0.2 s, and
    -- the kart's yaw jumped between 0.2 and 1.7 rad/s. The pedal goes down quickly (0.08 s) and comes up a little
    -- slower (0.1 s): pumping becomes a steadier press. (Coming up in 0.3 s it dragged on for 1.5 s after the AI let
    -- go, and with it the throttle stayed shut through the hairpin: the karts behind closed up and piled in.)
    ac.overrideSpecificValue(ac.CarPhysicsValueID.BrakeFrontBias, 0.45)
    if not held and aiReverse <= 0 then
      local want = math.min(carPh.brake or 0, 0.7)
      aiBrake = aiBrake + (want - aiBrake) * math.min(1, dt / (want > aiBrake and 0.08 or 0.1))
      if want == 0 and aiBrake < 0.02 then aiBrake = 0 end
      carPh.brake = aiBrake
    else
      aiBrake = 0
    end
  end
  if isAI and not held then
    -- unsticking: tangled in a first-corner pile (wheels still on the throttle) or sat in neutral wanting reverse,
    -- the AI karts stayed put until AC retired them. The rentals have no reverse (marshals push them); the AI gets a
    -- short one: 2 s back at 60%% throttle, wheels straight, then first gear again. Only with no kart close behind
    -- (in a 36-kart start the stopped ones backed into the rows behind, over and over, till AC retired them): with
    -- a kart behind it drives off with its wheels straight instead (one queued behind a kart isn't stuck).
    -- (the gear goes in directly: AC ignored requestedGearIndex from here, the kart stayed in first)
    if aiForward > 0 and aiStraight then carPh.steer = 0 end
    if aiReverse > 0 then
      aiReverse = aiReverse - dt
      ac.overrideSpecificValue(ac.CarPhysicsValueID.DrivetrainEngagedGear, 0)         -- 0 R, 1 N, 2 first
      -- (no faster than 5 km/h back: at 60%% throttle all the way it reversed at 19 km/h into the karts behind)
      carPh.gas, carPh.brake, carPh.steer = carPh.speedKmh < 5 and 0.6 or 0, 0, 0
      if aiReverse <= 0 then
        aiForward = aiRejoin and 8 or 1.5
        ac.log(string.format('techspeed car %%d recover: reversed, gear %%d, %%.1f km/h, %%.0f rpm', car and car.index or -1,
          carPh.gear, carPh.speedKmh, carPh.rpm))
      end
    elseif aiForward > 0 then
      aiForward = aiForward - dt
      ac.overrideSpecificValue(ac.CarPhysicsValueID.DrivetrainEngagedGear, 2)
      if aiStraight then carPh.gas, carPh.brake = math.max(carPh.gas or 0, 0.7), 0 end
      if aiRejoin then
        -- back onto the track, the AI steering: off its brake (it holds it), at 20 km/h at the most, not into a kart
        carPh.gas, carPh.brake = (carPh.speedKmh < 20 and not blocked) and 0.7 or 0, 0
        if carPh.speedKmh > 10 and csAI ~= nil and csAI.wheelsOutside == 0 then aiForward = 0 end
      end
      if aiForward <= 0 then aiRejoin = false end
    else
      -- stopped and off the brake (any throttle: stuck at full lock on the grass it gave little) or in neutral, and
      -- not queued behind a kart (in a 36-kart jam the back rows backed out every 6 s, waiting for the front)
      if not carPh.areControlsLocked and not pitBound and carPh.speedKmh < 2
          and ((carPh.brake or 0) < 0.1 or carPh.gear == 1) and not queued then
        aiStuck = aiStuck + dt
      else
        aiStuck = 0
      end
      -- or stood on its brake with nothing in its way: off the track, the AI held it flat out till AC retired the kart
      if not carPh.areControlsLocked and not pitBound and not parked and carPh.speedKmh < 2 and brakeAsked >= 0.1
          and not queued then
        aiBraked = aiBraked + dt
      else
        aiBraked = 0
      end
      if aiStuck > 3 or aiBraked > 4 then
        aiRejoin = aiBraked > 4
        aiStuck, aiBraked = 0, 0
        -- and never straight on into a kart ahead: in Taruma's 290 m corner a kart 0.7 m behind another drove into it,
        -- wheels straight and flat out, and held the jam. Boxed in both ways, it waits.
        local behind, ahead = kartNear(-1), kartNear(1)
        local how = 'backing out'
        if not behind then
          aiReverse, aiStraight = 2, false
        elseif not ahead then
          aiForward, aiStraight, how = 2, true, 'straight on'
          carPh.gas = math.max(carPh.gas or 0, 0.7)
        else
          how, aiRejoin = 'waiting, boxed in', false
        end
        local me = ac.getCar(car and car.index or 0)
        ac.log(string.format('techspeed car %%d recover: %%s at x %%.1f z %%.1f (gear %%d, %%.0f rpm, gas %%.2f, brake %%.2f)',
          car and car.index or -1, how, me and me.position.x or 0,
          me and me.position.z or 0, carPh.gear, carPh.rpm, carPh.gas or 0, carPh.brake or 0))
      end
    end
    -- and its steering turns no faster than AI_HANDS (a quick driver's hands): with no limit it swung 0.07 to 0.63 and
    -- back every 0.1 s mid-corner, the kart hopping on the asphalt. Not too slow either: the AI steers by what the kart
    -- does, and at 2.5 locks a second the wheel lagged behind it, so it asked for more, then for the other way, 0.1 s
    -- apart, up to full lock: into Guapore's hairpins karts of 70 to 95%% strength went off. (Flicks a minute, 3 karts
    -- each: 5.5 at 2.5 locks a second, 0.3 at 8, 10.3 with no limit. Evening it out over 0.1 s, more lag, was worse.)
    local unit = steerDeg and STEER_LOCK or 1
    local step = AI_HANDS * dt
    aiSteerOut = math.max(aiSteerOut - step, math.min(aiSteerOut + step, (carPh.steer or 0) / unit))
    carPh.steer = aiSteerOut * unit
    -- and its throttle as a kart racer's right foot: moved at a foot's pace, and off while it brakes. AC's AI held it
    -- part way through corners (a tenth of Taruma's lap between 5%% and 95%%) and pressed it with the brake. Its
    -- throttle over FOOT_ON puts the foot down, under FOOT_OFF lifts it, either kept at least FOOT_HOLD s (no
    -- flicking); rolling (over 15 km/h) and on the track only: off the grid, in the pits and getting unstuck it has
    -- the AI's own. Down, the foot goes flat out only when the AI asks FOOT_FULL or more, and otherwise follows it:
    -- flat out for any throttle over FOOT_ON, the karts alone into Taruma's first and last corners (the AI asking
    -- 0.5-0.8) came in faster than its line and ran wide onto the grass. And all the way down in 0.5 s, not 0.25: out
    -- of Taruma's turn 1 the throttle went from shut to flat out in 10 m, still turning, and 31 karts a lap put their
    -- outside wheels on the grass there.
    if aiReverse <= 0 and aiForward <= 0 and not pitBound and not inPits and not carPh.areControlsLocked
        and carPh.speedKmh > 15 then
      local want = carPh.gas or 0
      footHold = footHold - dt
      if brakeAsked > 0.05 then                                          -- the AI's own brake, not the pedal above
        footOn, footHold = false, 0
      elseif footHold <= 0 then
        if not footOn and want > FOOT_ON then footOn, footHold = true, FOOT_HOLD
        elseif footOn and want < FOOT_OFF then footOn, footHold = false, FOOT_HOLD end
      end
      local target = footOn and (want >= FOOT_FULL and 1 or want) or 0
      -- (a lift with no brake comes up in FOOT_EASE s, not FOOT_UP: through Taruma's last curve, lifting from flat
      -- out to nothing in 0.15 s tucked the karts in, their inside wheels on the grass, nearly spinning)
      local pace = dt / (target > footGas and FOOT_DOWN or (brakeAsked > 0.05 and FOOT_UP or FOOT_EASE))
      footGas = footGas + math.max(-pace, math.min(pace, target - footGas))
      carPh.gas = footGas
    else
      footGas, footOn, footHold = carPh.gas or 0, (carPh.gas or 0) > FOOT_ON, 0
    end
  elseif isAI then
    aiSteerOut = (carPh.steer or 0) / (steerDeg and STEER_LOCK or 1)
  end
  if isAI and not held and not inPits and not pitBound and carPh.speedKmh > 15 and alongside ~= 0 then
    -- squeezed: its wheels on one side off the track with a kart alongside on the other, it lifts (30%% throttle at
    -- most) and drops in behind it. Two abreast into Taruma's turn 1 on the 1st lap, the inside kart ran 80 m with
    -- its inside wheels on the grass.
    local w = carPh.wheels
    local offL = not w[0].surfaceValidTrack or not w[2].surfaceValidTrack
    local offR = not w[1].surfaceValidTrack or not w[3].surfaceValidTrack
    if (offL and alongside == -1) or (offR and alongside == 1) then
      carPh.gas = math.min(carPh.gas or 0, 0.3)
      if sinceGreen - squeezeLogged > 5 then
        squeezeLogged = sinceGreen
        ac.log(string.format('techspeed car %%d squeezed: %%s wheels off the track, a kart alongside, %%.0f km/h, at '
          .. 'spline %%.3f', car and car.index or -1, offL and 'left' or 'right', carPh.speedKmh, csAI and csAI.splinePosition or -1))
      end
    end
  end
  if isAI and not held and csAI ~= nil then
    -- the lap report (AI): written as a lap is done, of the time on the track (not the pit lane): its slowest speed
    -- and where, and the share of it with the steering held back, the brake capped, the throttle more than 0.3 from
    -- what the AI asked, and in a bunch
    if csAI.lapCount ~= lapNo then
      if lapNo >= 0 and lapT > 5 then
        ac.log(string.format('techspeed car %%d lap %%d: %%.1f s on track, slowest %%.0f km/h at spline %%.3f, steering '
          .. 'held back %%.0f%%%%, brake capped %%.0f%%%%, throttle changed %%.0f%%%%, in a bunch %%.0f%%%%', car and car.index or -1,
          lapNo + 1, lapT, lapMin, lapMinAt, 100 * clipT / lapT, 100 * capT / lapT, 100 * footT / lapT, 100 * bunchT / lapT))
      end
      lapNo, lapT, lapMin, lapMinAt, clipT, capT, footT, bunchT = csAI.lapCount, 0, 999, 0, 0, 0, 0, 0
    end
    if not inPits and not pitBound then
      lapT = lapT + dt
      if carPh.speedKmh < lapMin then lapMin, lapMinAt = carPh.speedKmh, csAI.splinePosition end
      if steerClip then clipT = clipT + dt end
      if brakeAsked > 0.7 then capT = capT + dt end
      if math.abs((carPh.gas or 0) - gasAsked) > 0.3 then footT = footT + dt end
      if #around >= 2 then bunchT = bunchT + dt end
    end
  end
  if not isAI then
    carPh.gearUp, carPh.gearDown, carPh.requestedGearIndex = false, false, -1       -- no gear to select
    ac.overrideSpecificValue(ac.CarPhysicsValueID.DrivetrainEngagedGear, 2)         -- 0 R, 1 N, 2 first
    ac.overrideSpecificValue(ac.CarPhysicsValueID.DrivetrainOpenThreshold, 0)       -- the clutch above always runs
  end
  -- AI-driven cars get none of it: CSP doesn't run the replaced clutch above for them (its call count stayed 0),
  -- and with their gear forced or their clutch overridden they sat at ~2700 rpm with the wheels still. They drive
  -- AC's own one-gear drivetrain and autoclutch, selecting first themselves (ai.ini GEARS UP below the governor).
  local b = math.min(1, math.max(0, ((carPh.brake or 0) - BRAKE0) / (BRAKE1 - BRAKE0)))
  brakeFree = isAI and 1 or 1 - b * b * (3 - 2 * b)
  local id = car and car.index or -1
  if temp >= WARN and not hotLogged then
    hotLogged = true
    ac.log(string.format('techspeed car %%d: clutch over %%.0f C at %%.0f km/h (ai %%s)', id, WARN, carPh.speedKmh, tostring(isAI)))
  end
  if ruined and not ruinLogged then
    ruinLogged = true
    ac.log(string.format('techspeed car %%d: clutch ruined at %%.0f km/h (ai %%s)', id, carPh.speedKmh, tostring(isAI)))
  end
  if not held and not carPh.areControlsLocked and carPh.speedKmh < 5 and (carPh.gas or 0) > 0.3 then
    stuckTime = stuckTime + dt
  else
    stuckTime = 0
  end
  if stuckTime > 3 then
    stuckTime = -7                                                                    -- again every 10 s
    local rl, rr = carPh.wheels[2], carPh.wheels[3]
    ac.log(string.format('techspeed car %%d stuck: %%.1f km/h, %%.0f rpm, gas %%.2f, brake %%.2f, clutch %%.0f C, grip %%.2f, '
      .. 'brake-free %%.2f, gear %%d, ai %%s, held %%s, started %%s, clutch input %%.2f, locked %%s | clutch fn calls %%d, '
      .. 'torque %%.1f Nm, slip %%.0f rad/s | rear wheels %%.0f/%%.0f rad/s, fx %%.0f/%%.0f N, load %%.0f/%%.0f N, '
      .. 'surface grip %%.2f, pitlane %%s, ai clutch %%.2f', id, carPh.speedKmh, carPh.rpm, carPh.gas or 0, carPh.brake or 0,
      temp, grip(), brakeFree, carPh.gear, tostring(isAI), tostring(held), tostring(sim and sim.isSessionStarted),
      carPh.clutch or -1, tostring(carPh.areControlsLocked), cbCalls, cbTorque, cbSlip,
      rl.angularSpeed, rr.angularSpeed, rl.fx, rr.fx, rl.load, rr.load, rl.surfaceGrip, tostring(rl.surfacePitlane), aiClutch))
    local p = carPh.position
    local w = carPh.wheels
    ac.log(string.format('techspeed car %%d where: x %%.2f y %%.2f z %%.2f | wheels LF/RF/LR/RR surface %%s/%%s/%%s/%%s, grip '
      .. '%%.2f/%%.2f/%%.2f/%%.2f, depth %%.3f/%%.3f/%%.3f/%%.3f, load %%.0f/%%.0f/%%.0f/%%.0f, valid track %%s/%%s/%%s/%%s', id,
      p.x, p.y, p.z, tostring(w[0].surfaceExtendedType), tostring(w[1].surfaceExtendedType),
      tostring(w[2].surfaceExtendedType), tostring(w[3].surfaceExtendedType), w[0].surfaceGrip, w[1].surfaceGrip,
      w[2].surfaceGrip, w[3].surfaceGrip, w[0].depth, w[1].depth, w[2].depth, w[3].depth, w[0].load, w[1].load,
      w[2].load, w[3].load, tostring(w[0].surfaceValidTrack), tostring(w[1].surfaceValidTrack),
      tostring(w[2].surfaceValidTrack), tostring(w[3].surfaceValidTrack)))
  end
  if not startLogged and sim ~= nil and sim.raceSessionType == ac.SessionType.Race and sim.isSessionStarted then
    if startPos == nil then startPos, startClock = carPh.position:clone(), 0 end
    startClock = startClock + dt
    if startClock > 10 then
      startLogged = true
      local p = carPh.position
      ac.log(string.format('techspeed car %%d start: from x %%.2f z %%.2f to x %%.2f z %%.2f, %%.1f m in 10 s, now %%.1f km/h, '
        .. '%%.0f rpm, gas %%.2f, brake %%.2f, gear %%d, ai %%s, steer %%.2f (asked %%.2f), front fy %%.0f/%%.0f N, fx %%.0f/%%.0f N',
        id, startPos.x, startPos.z, p.x, p.z,
        math.sqrt((p.x - startPos.x) ^ 2 + (p.z - startPos.z) ^ 2), carPh.speedKmh, carPh.rpm, carPh.gas or 0,
        carPh.brake or 0, carPh.gear, tostring(isAI), carPh.steer or 0, aiSteerIn, carPh.wheels[0].fy, carPh.wheels[1].fy,
        carPh.wheels[0].fx, carPh.wheels[1].fx))
      local cs = ac.getCar(id)
      if cs ~= nil then
        ac.log(string.format('techspeed car %%d race: going to pits %%s, in pit lane %%s, fuel %%.2f l, spline %%.3f, damage '
          .. '%%.0f/%%.0f/%%.0f/%%.0f, engine life %%.0f, ai level %%.2f aggression %%.2f, wheels outside %%d', id,
          tostring(cs.isAIGoingToPits), tostring(cs.isInPitlane), cs.fuel, cs.splinePosition, cs.damage[0], cs.damage[1],
          cs.damage[2], cs.damage[3], cs.engineLifeLeft, cs.aiLevel, cs.aiAggression, cs.wheelsOutside))
      end
    end
  end
  -- crash, spin and swerve reports (AI): a hit (speed down over 12 km/h in 0.3 s), a spin (yaw over 1.6 rad/s and
  -- sliding over 20 deg: a 40 km/h hairpin turns the kart near 1.6 rad/s with no slide at all) or a
  -- swerve (the AI's steering swinging by over 0.8 in 0.3 s) writes the last 3 s, sampled every 0.1 s
  if isAI and not held then
    crashClock = crashClock + dt
    if crashClock > 0.1 then
      crashClock = 0
      local p = carPh.position
      local me = ac.getCar(0)
      local gap = me and math.sqrt((me.position.x - p.x) ^ 2 + (me.position.z - p.z) ^ 2) or -1
      local cs = ac.getCar(car and car.index or 0)
      trace[traceAt] = string.format('%%.0f km/h, steer %%.2f of %%.2f asked (limit %%.2f), gas %%.2f of %%.2f, brake %%.2f of '
        .. '%%.2f, yaw %%.2f rad/s, track %%.4f, x %%.1f z %%.1f, ahead %%.1f m closing %%.1f km/h, %%d within 4 m, player '
        .. '%%.1f m away, pits %%s', carPh.speedKmh, carPh.steer or 0, steerAsked, steerLim, carPh.gas or 0, gasAsked,
        carPh.brake or 0, brakeAsked, carPh.localAngularVelocity.y, cs and cs.splinePosition or -1, p.x, p.z, aheadGap,
        aheadClosing, #around, gap, tostring(cs and cs.isAIGoingToPits))
      steerHist[traceAt] = steerAsked
      speedHist[traceAt] = carPh.speedKmh
      local back = (traceAt - 4) %% 30 + 1                                  -- 0.3 s ago
      local drop = (speedHist[back] or carPh.speedKmh) - carPh.speedKmh
      local swing = math.abs(steerAsked - (steerHist[back] or steerAsked))
      local yaw = math.abs(carPh.localAngularVelocity.y)
      local slide = 0                                                    -- between its heading and its way (deg)
      if cs ~= nil and carPh.speedKmh > 5 then
        local vx, vz = cs.velocity.x, cs.velocity.z
        local cosA = (vx * cs.look.x + vz * cs.look.z) / math.max(0.01, math.sqrt(vx * vx + vz * vz))
        slide = math.deg(math.acos(math.max(-1, math.min(1, cosA))))
      end
      local spun = yaw > 1.6 and slide > 20
      -- the bunch report (AI, 20 s after the green, on the track): 2 or more karts within 4 m of this one. The bunch's
      -- lowest-numbered kart writes who is in it (each one's place from it, speed, pedals and steering wheel); every
      -- kart in it writes its own last 2 s, a line every 0.2 s (with what it asked against what it got). At most
      -- every 6 s for each kart, all its lines starting with the seconds since the green.
      bunchCooldown = bunchCooldown - 0.1
      if bunchCooldown <= 0 and #around >= 2 and sinceGreen > 20 and not pitBound and not (cs and cs.isInPitlane) then
        bunchCooldown = 6
        local id = car and car.index or -1
        local first = true
        for _, e in ipairs(around) do if e.c.index < id then first = false end end
        ac.log(string.format('techspeed car %%d bunch at %%.1f s: %%d karts within 4 m, track %%.4f, x %%.1f z %%.1f, %%.0f km/h, '
          .. 'ahead %%.1f m closing %%.1f km/h', id, sinceGreen, #around, cs and cs.splinePosition or -1, p.x, p.z,
          carPh.speedKmh, aheadGap, aheadClosing))
        if first then
          for _, e in ipairs(around) do
            local c = e.c
            ac.log(string.format('techspeed car %%d bunch at %%.1f s:   car %%d %%+.1f m ahead %%+.1f m left, %%.0f km/h, '
              .. 'gas %%.2f, brake %%.2f, wheel %%.0f, track %%.4f, wheels outside %%d', id, sinceGreen, c.index, e.along,
              e.left, c.speedKmh, c.gas or 0, c.brake or 0, c.steer or 0, c.splinePosition, c.wheelsOutside or 0))
          end
        end
        for k = 12, 30, 2 do
          local line = trace[(traceAt + k - 1) %% 30 + 1]
          if line then
            ac.log(string.format('techspeed car %%d bunch at %%.1f s: %%+.1f s: %%s', id, sinceGreen, (k - 30) * 0.1, line))
          end
        end
      end
      crashCooldown = crashCooldown - 0.1
      if crashCooldown <= 0 and (drop > 12 or spun or swing > 0.8) then
        crashCooldown = 8
        ac.log(string.format('techspeed car %%d %%s at x %%.1f z %%.1f, the last 3 s (oldest first):', car and car.index or -1,
          drop > 12 and 'hit' or (spun and 'spin' or 'swerve'), p.x, p.z))
        for k = 1, 30 do
          local line = trace[(traceAt + k - 1) %% 30 + 1]
          if line then ac.log(string.format('techspeed car %%d   %%+.1f s: %%s', car and car.index or -1, (k - 30) * 0.1, line)) end
        end
      end
      traceAt = traceAt %% 30 + 1
    end
  end
  local v = carPh.speedKmh / 3.6
  if not isAI and (carPh.gas or 0) > 0.9 and v > 11 then
    if steadyTime == 0 then steadyV0 = v end
    steadyTime = steadyTime + dt
    if math.abs(v - steadyV0) > 0.4 then steadyTime = 0
    elseif steadyTime > 3 and (steadyLogged < 0 or math.abs(v - steadyLogged) > 0.3) then
      steadyLogged = v
      local drive = (carPh.engineTorque or 0) * (carPh.gearsFinalRatio or 0) / R_TYRE
      local drag = 0.5 * (carPh.airDensity or 1.2) * CDA * v * v
      ac.log(string.format('techspeed car %%d steady: %%.1f km/h for %%.0f s at %%.0f rpm, engine %%.1f Nm x %%.3f -> drive '
        .. '%%.0f N, air drag %%.0f N, so rolling %%.0f N = %%.4f x weight (if flat)', id, v * 3.6, steadyTime, carPh.rpm,
        carPh.engineTorque or 0, carPh.gearsFinalRatio or 0, drive, drag, drive - drag, (drive - drag) / ((MASS + ballastKg) * 9.81)))
    end
  else
    steadyTime = 0
  end
  if not isAI and (carPh.gas or 0) < 0.05 and (carPh.brake or 0) < 0.05 and carPh.rpm < RPM0 and v > 6 and v < 15 then
    if coastTime == 0 then coastV0, coastSumV = v, 0 end
    coastTime, coastSumV = coastTime + dt, coastSumV + v * dt
  else
    if coastTime > 1.5 then
      local vm, decel = coastSumV / coastTime, (coastV0 - v) / coastTime
      local drag = 0.5 * (carPh.airDensity or 1.2) * CDA * vm * vm
      local roll = (MASS + ballastKg) * decel - drag
      ac.log(string.format('techspeed car %%d coast: %%.1f s from %%.1f to %%.1f km/h, %%.3f m/s2: %%.0f N in all, air drag '
        .. '%%.0f N (CdA %%.2f), so rolling %%.0f N = %%.4f x weight', id, coastTime, coastV0 * 3.6, v * 3.6, decel,
        (MASS + ballastKg) * decel, drag, CDA, roll, roll / ((MASS + ballastKg) * 9.81)))
    end
    coastTime = 0
  end
  carPh.controllerInputs[0] = temp
  carPh.controllerInputs[1] = grip()
  if isAI then    -- what the AI asked, for tools/dev/ac_ai_levels.py
    carPh.controllerInputs[3], carPh.controllerInputs[4], carPh.controllerInputs[5] = gasAsked, brakeAsked, steerAsked
  end
  if __monitored then
    ac.debug('clutch temperature (C)', temp)
    ac.debug('clutch grip', grip())
    ac.debug('clutch hot', temp >= WARN)
  end
end

function script.reset()
  temp, ruined, hotLogged, ruinLogged, stuckTime = tAmb, false, false, false, 0
end
"""
C = np.array([[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]])


# ----------------------------------------------------------------- geometry info
def hardpoints(nodes, baked):
    """Measure the things physics needs from the (possibly edited) source."""
    hp = {"wheels": {}}
    for key in ("LF", "RF", "LR", "RR"):
        w = bb.node_world(nodes, "WHEEL_" + key)
        c = w[:3, 3]
        tyre = [b for b in baked if b.node == "WHEEL_" + key and b.material == "tyre"]
        p = np.vstack([t.pos for t in tyre])
        radius = float(np.sqrt(p[:, 1] ** 2 + p[:, 2] ** 2).max())
        width = float(p[:, 0].max() - p[:, 0].min())
        rim = [b for b in baked if b.node == "WHEEL_" + key and b.material.startswith("rim")]
        rp = np.vstack([r.pos for r in rim]) if rim else p
        rim_r = float(np.sqrt(rp[:, 1] ** 2 + rp[:, 2] ** 2).max())
        hp["wheels"][key] = dict(center=c, radius=radius, width=width, rim_radius=min(rim_r, radius - 0.03))
    W = hp["wheels"]
    hp["y_front"] = (W["LF"]["center"][1] + W["RF"]["center"][1]) / 2
    hp["y_rear"] = (W["LR"]["center"][1] + W["RR"]["center"][1]) / 2
    hp["wheelbase"] = hp["y_front"] - hp["y_rear"]
    hp["track_f"] = W["RF"]["center"][0] - W["LF"]["center"][0]
    hp["track_r"] = W["RR"]["center"][0] - W["LR"]["center"][0]
    hp["steer"] = bb.node_world(nodes, "STEER_HR")
    kp = bb.node_world(nodes, "SUSP_RF")[:3, 3]
    hp["kingpin_inboard"] = W["RF"]["center"][0] - kp[0]
    allp = np.vstack([b.pos @ bb.node_world(nodes, b.node)[:3, :3].T + bb.node_world(nodes, b.node)[:3, 3] for b in baked])
    hp["bbox"] = (allp.min(0), allp.max(0))
    hp["lift"] = float(bb.node_world(nodes, "BODY")[2, 3])      # frame ride height over the stock layout
    return hp


def ballast_points(nodes, baked):
    """The setup's ballast: {kg: the middle of its blocks' vertices (kart coordinates)}, from the optional meshes
    ballast_kgNN_<colour> (their locks left out)."""
    pts = {}
    for b in baked:
        if b.optional and b.name.startswith("ballast_kg") and not b.name.endswith("locks"):
            w = bb.node_world(nodes, b.node)
            pts.setdefault(int(b.name[10:12]), []).append(b.pos @ w[:3, :3].T + w[:3, 3])
    return {kg: np.vstack(p).mean(0) for kg, p in sorted(pts.items())}


def tangents(pos, nrm, uv, tris):
    t = np.zeros_like(pos)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    w0, w1, w2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = w1 - w0, w2 - w0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    ft = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    for k in range(3):
        np.add.at(t, tris[:, k], ft)
    t -= nrm * (t * nrm).sum(1)[:, None]
    ln = np.linalg.norm(t, axis=1)
    fallback = np.cross(nrm, [0, 1, 0])
    bad = ln < 1e-8
    t[bad] = fallback[bad]
    ln = np.linalg.norm(t, axis=1)
    return t / np.maximum(ln, 1e-9)[:, None]


def split_mesh(pos, nrm, uv, tris, limit=65000):
    """Yield sub-meshes under the kn5 16-bit index limit."""
    if len(pos) <= limit:
        yield pos, nrm, uv, tris
        return
    start = 0
    while start < len(tris):
        used, chunk = {}, []
        i = start
        while i < len(tris):
            new = [v for v in tris[i] if v not in used]
            if len(used) + len(new) > limit:
                break
            for v in new:
                used[v] = len(used)
            chunk.append([used[v] for v in tris[i]])
            i += 1
        order = np.array(sorted(used, key=used.get))
        yield pos[order], nrm[order], uv[order], np.array(chunk)
        start = i


# ----------------------------------------------------------------- setup
# What the setup screen adjusts beside the sprocket, the fuel and the tyre pressures; the formats are those of Kunos'
# formula_k (sdk/dev/content/cars/formula_k/data/setup.ini). The real rentals have none of these adjustable: each
# starts at the kart's own value, so an untouched setup drives as before.
BRAKE_POWER = (50, 100)            # %, of brakes.ini MAX_TORQUE (BRAKE_POWER_MULT); 100 = the kart's brake
CAMBER_RANGE = (-2.0, 1.0)         # degrees, each front wheel (AC steps camber by 0.1 degree); the kart runs -0.3
TOE_RANGE = (-150, 150, 10)        # clicks of 0.01 mm on the steering arm (formula_k: +-120 about its -0.0005 m),
                                   # ~85 mm long, so +-150 is about +-1 degree of toe each side
STIFFNESS_SPAN = (0.5, 1.5, 8)     # the anti-roll bars that stand for the chassis' and the rear axle's flex:
                                   # from half to 1.5 times the kart's, in 8 steps each side of it


def chassis_arb(car):
    """suspensions.ini's anti-roll bars (N/m), which stand in for the chassis' and the rear axle's flex."""
    return {"FRONT": 40000, "REAR": 60000 if car["variant"] == "racing" else 70000}


def setup_adjustments(car):
    """setup.ini's brake power, front camber and toe, and front and rear stiffness (the ARBs) for car."""
    arb = chassis_arb(car)
    lo, hi, steps = STIFFNESS_SPAN
    items = [("BRAKE_POWER_MULT", [("SHOW_CLICKS", 0), ("TAB", "GENERIC"), ("NAME", "Brake Power"),
                                   ("MIN", BRAKE_POWER[0]), ("MAX", BRAKE_POWER[1]), ("STEP", 1), ("POS_X", 0.5),
                                   ("POS_Y", 3), ("HELP", "HELP_BRAKE_POWER_MULT")])]
    for i, w in enumerate(("LF", "RF")):
        items.append(("CAMBER_" + w, [("SHOW_CLICKS", 0), ("TAB", "ALIGNMENT"), ("NAME", "Camber " + w),
                                      ("MIN", CAMBER_RANGE[0]), ("MAX", CAMBER_RANGE[1]), ("STEP", 1), ("POS_X", i),
                                      ("POS_Y", 0), ("HELP", "HELP_%s_CAMBER" % w)]))
        items.append(("TOE_OUT_" + w, [("SHOW_CLICKS", 2), ("TAB", "ALIGNMENT"), ("NAME", "Toe " + w),
                                       ("MIN", TOE_RANGE[0]), ("MAX", TOE_RANGE[1]), ("STEP", TOE_RANGE[2]),
                                       ("POS_X", i), ("POS_Y", 1), ("HELP", "HELP_%s_TOE" % w)]))
    for y, (axle, name) in enumerate((("FRONT", "Front stiffness"), ("REAR", "Rear axle stiffness"))):
        v = arb[axle]
        items.append(("ARB_" + axle, [("SHOW_CLICKS", 0), ("TAB", "SUSPENSION"), ("NAME", name),
                                      ("MIN", int(v * lo)), ("MAX", int(v * hi)), ("STEP", int(v * (hi - 1) / steps)),
                                      ("POS_X", 0.5), ("POS_Y", y), ("HELP", "HELP_%s_ARB" % axle)]))
    return items


# driver_80's parts hidden from the cockpit camera, as Kunos' cars hide them (the helmet, its visor and the face,
# which the onboard camera would otherwise look out through), with the names Content Manager checks for per driver
# model. driver_80.kn5 spells the visor Glass_1985, but it hangs under the helmet, so it goes with it either way.
DRIVER_HIDDEN = ("DRIVER:HELMET1985", "DRIVER:GLASS_1985", "DRIVER:GEO_Driver_FACE")


# ----------------------------------------------------------------- levels of detail
# (kn5 suffix, IN, OUT metres from the camera, the reduction blender_bridge.collect bakes it with). The steps follow
# Kunos' tatuusfa1 (71k, 11.5k, 3.2k, 1.2k triangles): parts smaller than `drop` are left out, the rest decimated,
# no part over `max_tris` (the v2's side pods are far denser than the rest) nor under `min_tris`, or its `floors`
# by name (the v1's band breaks apart and the tyres turn square below them; `drop` stays under the tyres' size).
# Content Manager rates LODs B, C and D as right up to 45k, 11k and 5k triangles (its car analysis); the v2 bakes
# ~41k / 11k / 5k with the hat, the v1 ~27k / 8k / 4k. The driver is AC's own driver_80 with its own LODs.
# What makes the kart's outline stays in every LOD however small: the air box and the hat on it (one without the other
# floats), and the rims (without them the wheels are open rings). The far LODs are seen up close too: with a big grid in
# the picture Custom Shaders Patch draws the farthest LOD for the karts over its limit (LIMIT_VISIBLE_CARS).
# The farthest one leaves out (`skip`) the axles and tie rods, hidden low between the wheels: their tubes don't get lighter.
LOD_KEEP = ("air_cleaner", "hat_brim", "hat_cone_", "hat_bobble", "rim_", "exhaust_soot_")
# Custom Shaders Patch leaves small meshes out of any kart but the nearest few, in the picture and in the shadows and in
# every LOD: first those of about 5 cm or less (the hat's white ball came and went as the camera moved), then all under
# about 60 cm from their middle, which left only the bumpers' tubes in the shadow. It goes by the mesh's own points, not
# the sphere kept in the file, so these parts, the kart's shape, get a triangle with no area, that long (m), never drawn.
WIDE_PARTS = {("hat_", "HAT_", "exhaust_soot_"): 0.15,
              ("sidepod_", "nose_0", "nose_1", "rear_cover_0", "rear_cover_1", "seat", "front_panel", "air_cleaner", "muffler",
               "engine_head", "engine_cylinder", "engine_recoil"): 1.5}
WIDE_NODES = ("PART_POD_", "PART_NOSE_body", "PART_REAR_COVER_body", "PART_SEAT_seat", "PART_FRONT_PANEL_body", "PART_ENGINE_",
              "BODY_air")         # the same parts' meshes in the lower LODs, merged by node and material
AC_LODS = [
    ("", 0, 20, None),
    ("_LOD_B", 20, 60, dict(subsurf=1, bevel=True, ratio=0.12, min_tris=48, max_tris=3500, drop=0.025, loose=0.025,
                            keep=LOD_KEEP, floors={"hat_": 240})),
    ("_LOD_C", 60, 150, dict(subsurf=0, bevel=False, ratio=0.035, min_tris=48, max_tris=700, drop=0.12, loose=0.10,
                             keep=LOD_KEEP,
                             floors={"protector_band": 160, "tyre_": 160, "hat_": 120, "air_cleaner": 64})),
    ("_LOD_D", 150, 1500, dict(subsurf=0, bevel=False, ratio=0.02, min_tris=24, max_tris=225, drop=0.22, loose=0.15,
                               keep=LOD_KEEP, skip=("axle_L", "axle_R", "tie_rod_tube_", "air_cleaner_stud",
                                                    "exhaust_soot_"),
                               floors={"protector_band": 120, "tyre_": 72, "hat_cone_": 96, "hat_": 48, "air_cleaner": 64})),
]


# The cockpit, as Kunos' cars have it: COCKPIT_HR in the main model holds the parts seen up close from the seat (CSP
# treats what is under it as the car's interior; Content Manager asks for it, with at least 5k triangles), and
# COCKPIT_LR a low-detail copy of them (LOD B's), which AC draws instead from beyond lods.ini's [COCKPIT_HR]
# DISTANCE_SWITCH. The kart is all open, so only the seat: no script or config looks for it by name.
COCKPIT_PARTS = ("PART_SEAT",)
COCKPIT_SWITCH = 7
FOOT_TIME = 0.25        # s for the pedals and feet to go from off to full at the most (pedals.lua)
FOOT_EASE = 0.06        # s: the pedals and feet ease after the inputs, no corner in their travel (pedals.lua)
DRIVER_SEEN = 80        # m from the camera: up to here the driver is always drawn (pedals.lua); CSP hides distant ones
AI_BRAKE_HINT = 0.65    # ai.ini PEDALS BRAKE_HINT, at full strength (the physics script lowers it with the strength)
AI_GAS_GAIN = 1.0       # ai.ini PEDALS GASGAIN: the AI's throttle against its gap to the speed it wants


def cockpit_nodes(k, lod_b):
    """Move COCKPIT_PARTS under COCKPIT_HR in the main model k, and add LOD B's copy of them (its nodes and meshes
    named with _LR, its materials matched to k's by name) under COCKPIT_LR."""
    eye = np.eye(4, dtype=np.float32)
    hr = kn5.Node("COCKPIT_HR", 1, matrix=eye.copy(), children=[n for n in k.root.children if n.name in COCKPIT_PARTS])
    lr = kn5.Node("COCKPIT_LR", 1, matrix=eye.copy())
    k.root.children = [n for n in k.root.children if n.name not in COCKPIT_PARTS] + [hr, lr]
    ids = {m.name: i for i, m in enumerate(k.materials)}
    have, lod_tex = {name for name, _ in k.textures}, dict(lod_b.textures)
    for part in [copy.deepcopy(n) for n in lod_b.root.children if n.name in COCKPIT_PARTS]:
        for n, _, _ in kn5.walk(part):
            n.name += "_LR"
            if n.cls == 1:
                continue
            mat = lod_b.materials[n.material_id]
            if mat.name not in ids:
                ids[mat.name] = len(k.materials)
                k.materials.append(mat)
                for _, _, tex in mat.maps:
                    if tex not in have:
                        k.textures.append((tex, lod_tex[tex]))
                        have.add(tex)
            n.material_id = ids[mat.name]
        lr.children.append(part)


def wide(name):
    """How long a mesh has to be, for Custom Shaders Patch to keep it (WIDE_PARTS), or 0."""
    if name.startswith(WIDE_NODES):
        return 1.5
    return next((size for names, size in WIDE_PARTS.items() if name.startswith(names)), 0)


def widen(verts, tris, size):
    """The mesh with a triangle of no area across its middle, size long, if it is shorter than that."""
    lo, hi = verts[:, :3].min(0), verts[:, :3].max(0)
    if (hi - lo).max() >= size:
        return verts, tris
    ends = np.repeat(verts[:1], 3, 0)
    ends[:, :3] = (lo + hi) / 2 + np.array([[-1, 0, 0], [-1, 0, 0], [1, 0, 0]]) * size / 2
    n = len(verts)
    return np.vstack([verts, ends]), np.vstack([tris, [[n, n + 1, n + 2]]])


def merge_baked(baked):
    """One mesh per node and material: the lower LODs are drawn in a few dozen calls instead of ~170."""
    groups = {}
    for b in baked:
        groups.setdefault((b.node, b.material), []).append(b)
    out = []
    for (node, mat), parts in groups.items():
        tris, off = [], 0
        for b in parts:
            tris.append(b.tris + off)
            off += len(b.pos)
        out.append(bb.Baked("%s_%s" % (node, mat), node, mat, np.vstack([b.pos for b in parts]),
                            np.vstack([b.nrm for b in parts]), np.vstack([b.uv for b in parts]), np.vstack(tris)))
    return out


# ----------------------------------------------------------------- materials / textures
# flat colours: AC shades textures as they are, with no gamma, under a strong ambient light: encoded like
# sRGB (2.2) the black frame (3 %) became a 20 % grey texture and the frame, yokes and column read light grey
# in game. 1.5 keeps light colours nearly as they were and dark ones dark.
AC_TEXTURE_GAMMA = 1.5


def color_png(rgb, alpha=1.0):
    col = tuple(int(max(0, min(1, c)) ** (1 / AC_TEXTURE_GAMMA) * 255) for c in rgb)
    img = Image.new("RGBA", (8, 8), col + (int(alpha * 255),)) if alpha < 1.0 else Image.new("RGB", (8, 8), col)
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def png_bytes(arr):
    b = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(b, "PNG")
    return b.getvalue()


def tyre_colour(path, rough_path):
    """The tyre's colour textures for AC's tyre shader, still and spinning (smeared round the tyre), as PNG bytes.
    Their alpha is the shine (1 - roughness), as in the game's own tyres."""
    im = path if isinstance(path, Image.Image) else Image.open(path).convert("RGB")
    rough = rough_path if isinstance(rough_path, Image.Image) else Image.open(rough_path).convert("L")
    a = np.dstack([np.asarray(im, float), 255.0 - np.asarray(rough.resize(im.size, Image.BOX), float)])
    spun = np.repeat(a.mean(1, keepdims=True), 256, 1)            # u runs once round the tyre: one mean per row
    return png_bytes(a), png_bytes(spun)


def tyre_spun_normal(path):
    n = np.asarray(Image.open(path).convert("RGB"), float).mean(1, keepdims=True) / 127.5 - 1
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return png_bytes(np.repeat((n + 1) * 127.5, 256, 1))


TYRE_WEAR_KM = (0.5, 1.0, 1.5, 2.0)    # driven km at which each wear stage comes in (the last: fully used)
TYRE_WEAR_LODS = ("_LOD_B",)           # the LODs beside the main model with the stages' tyres (beyond, a pixel or two)


def tyre_wear_stages(new_path, used_path, rough_path):
    """The new tyre wearing in, as (still, spinning) PNG bytes per stage of TYRE_WEAR_KM: the red line and the mould's
    skin scrub off in patches stretched round the tyre, the scuffed grey tread of the used tyre coming through, the
    last stage the used tyre itself, its shine its own (<used>_rough.png). Stage 0 first (the new tyre, to go back to
    after a tyre change)."""
    new = np.asarray(Image.open(new_path).convert("RGB"), float)
    used = np.asarray(Image.open(used_path).convert("RGB").resize(new.shape[1::-1], Image.LANCZOS), float)
    used_rough_path = used_rough(used_path, rough_path)
    rough_new, rough_used = (np.asarray(Image.open(p).convert("L").resize(new.shape[1::-1], Image.BOX), float)
                             for p in (rough_path, used_rough_path))
    h, w = new.shape[:2]
    rng = np.random.default_rng(11)
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    k = np.hypot(fx * 6.0, fy)                  # long streaks along the tyre (u, round it), short across it
    k[0, 0] = 1
    noise = np.fft.ifft2(np.fft.fft2(rng.normal(0, 1, (h, w))) / k ** 1.1).real
    rank = np.empty(noise.size)
    rank[np.argsort(noise, axis=None)] = np.arange(noise.size) / noise.size   # evenly spread 0-1: covers w of it
    rank = rank.reshape(h, w)
    soft = 0.08
    out = []
    for wear in [0.0] + [(i + 1) / len(TYRE_WEAR_KM) for i in range(len(TYRE_WEAR_KM))]:
        mask = np.clip((wear * (1 + soft) - rank) / soft, 0, 1)[..., None]
        rough = rough_new * (1 - mask[..., 0]) + rough_used * mask[..., 0]
        rough = Image.fromarray(np.clip(rough, 0, 255).astype(np.uint8))
        out.append(tyre_colour(Image.fromarray(np.clip(new * (1 - mask) + used * mask, 0, 255).astype(np.uint8)),
                               rough))
    return out


def used_rough(used_path, rough_path):
    """A used tyre's roughness, beside its colour (textures.tyre writes it), else the new tyre's."""
    own = used_path[:-4] + "_rough.png"
    return own if os.path.exists(own) else rough_path


def tyre_dirt():
    """Dust over the rubber (alpha its cover; AC and CSP fade it in off the track): blotchy, tiling both ways."""
    rng, n = np.random.default_rng(5), 512
    f = np.fft.fftfreq(n)
    k = np.hypot(*np.meshgrid(f, f))
    k[0, 0] = 1
    noise = np.fft.ifft2(np.fft.fft2(rng.normal(0, 1, (n, n))) / k ** 0.8).real
    noise /= noise.std()
    rgb = np.array([80.0, 74.0, 62.0]) + noise[..., None] * 8
    return png_bytes(np.dstack([rgb, np.clip(105 + noise * 40, 0, 235)]))


def ac_material(name, tex_name, maps=None):
    """maps: (normal, txMaps, detail) texture names for a material with surface maps (textures._surface_maps); for the
    tyres (ac_tyre) (normal, dirt, spinning colour, spinning normal)."""
    spec = MATERIALS.get(name, dict(color=(0.5, 0.5, 0.5), metal=0.0, rough=0.5))
    metal, rough = spec["metal"], spec["rough"]
    zero2, zero3, zero4 = (0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
    shiny = 1 - rough
    # bare metal: little ambient/diffuse, the look comes from the reflection (at 0.35/0.45 on a 75-80 % grey
    # texture the steel and aluminium parts came out flat white in game; at 0.18/0.22 with a third of the sky
    # reflected the polished rims still read as white paint)
    props = [("ksAmbient", 0.45 if metal < 0.5 else 0.12), ("ksDiffuse", 0.55 if metal < 0.5 else 0.14),
             ("ksSpecular", 0.1 + 0.6 * shiny), ("ksSpecularEXP", 5 + 180 * shiny ** 2),
             ("ksEmissive", 0.0), ("ksAlphaRef", 0.0)]
    shader = "ksPerPixel"
    if metal > 0.4 or shiny > 0.65:
        shader = "ksPerPixelReflection"
        # reflections: strong only for bare polished metal (the rims ~0.6 of the sky at grazing angles), a mild
        # clear-coat for paint/plastic
        # (ac_fresnel: a material's own fresnelC and fresnelMaxLevel instead)
        fresnel = spec.get("ac_fresnel", (0.02 + 0.25 * metal * shiny ** 2 + 0.35 * metal * shiny ** 4,
                                          0.06 + 0.45 * metal * shiny ** 2 + 0.45 * metal * shiny ** 4))
        props += [("fresnelC", fresnel[0]), ("fresnelEXP", 4.0), ("fresnelMaxLevel", fresnel[1]), ("isAdditive", 0.0)]
    if spec.get("ac_tyre"):
        # AC's tyre shader. Custom Shaders Patch finds a wheel's tyre by it: as ksPerPixelMultiMap it logged "No tyre
        # meshes found: WHEEL_xx" and its rain tyres, dirt and wear never showed (the user: dry rubber in the wet)
        spec_lvl, spec_exp, fresnel_max = spec["ac_shine"]
        ambient, diffuse = spec.get("ac_light", (0.45, 0.55))
        props = [("ksAmbient", ambient), ("ksDiffuse", diffuse), ("ksSpecular", spec_lvl), ("ksSpecularEXP", spec_exp),
                 ("ksEmissive", 0.0), ("ksAlphaRef", 0.0), ("blurLevel", 0.0), ("dirtyLevel", 0.0), ("fresnelC", 0.0),
                 ("fresnelEXP", 3.0), ("isAdditive", 0.0), ("fresnelMaxLevel", fresnel_max)]
        return kn5.Material(name, "ksTyres", 0, False, 0, [(n, float(v), zero2, zero3, zero4) for n, v in props],
                            [("txDiffuse", 0, tex_name), ("txNormal", 1, maps[0]), ("txDirty", 2, maps[1]),
                             ("txBlur", 3, maps[2]), ("txNormalBlur", 4, maps[3])])
    if maps:
        # per-pixel shine (the steering wheel's grips: each tow of the carbon its own, the rubber's dimples matte; the
        # user): AC's multi-map shader, txMaps' red the specular, green the gloss, blue the reflection, over a normal map
        shader = "ksPerPixelMultiMap"
        spec_lvl, spec_exp, fresnel_max = spec.get("ac_shine", (0.55, 70.0, 0.18))
        props = [("ksAmbient", 0.45), ("ksDiffuse", 0.55), ("ksSpecular", spec_lvl), ("ksSpecularEXP", spec_exp),
                 ("ksEmissive", 0.0), ("ksAlphaRef", 0.0), ("fresnelC", 0.03), ("fresnelEXP", 4.0),
                 ("fresnelMaxLevel", fresnel_max), ("isAdditive", 0.0), ("useDetail", 0.0), ("detailUVMultiplier", 1.0),
                 ("shadowBiasMult", 0.0)]
        return kn5.Material(name, shader, 0, False, 0, [(n, float(v), zero2, zero3, zero4) for n, v in props],
                            [("txDiffuse", 0, tex_name), ("txNormal", 1, maps[0]), ("txMaps", 2, maps[1]),
                             ("txDetail", 3, maps[2])])
    # see-through parts (clear plastic): alpha blended, the texture's alpha the opacity
    return kn5.Material(name, shader, 1 if spec.get("alpha", 1.0) < 1.0 else 0, False, 0,
                        [(n, float(v), zero2, zero3, zero4) for n, v in props],
                        [("txDiffuse", 0, tex_name)])


# ----------------------------------------------------------------- kn5 writers
# the plastics CSP crumples in crashes (DEFORMING): each hangs on a node of its own, and the script that shakes the
# plastics (csp_plastics) turns that one, so that neither undoes the other
SHAKEN = {"PART_NOSE": "SHAKE_NOSE", "PART_REAR_COVER": "SHAKE_REAR_COVER"}


def build_kn5(nodes, baked, y_cog, tex_dir, root_name, tyre_wear=None, far_tyres=False):
    """tyre_wear: the (still, spinning) PNG bytes of the wear stages past the new tyre (tyre_wear_stages()[1:]): each
    tyre gets a hidden copy per stage, its material tyre_wear_N, for extension/tyres.lua to show in turn. far_tyres:
    the far LODs, which keep the new tyre: their tyre material is called tyre_far, so the script's 'material:tyre'
    finds only the tyres it swaps for the copies."""
    k = kn5.Kn5()
    textures, mats = {}, {}

    def tex_for(mat):
        spec = MATERIALS.get(mat, {})
        if spec.get("texture"):
            fn = spec["texture"]
            if fn not in textures:
                textures[fn] = open(os.path.join(tex_dir, fn), "rb").read()
            return fn
        fn = "c_%s.png" % mat
        if fn not in textures:
            textures[fn] = color_png(spec.get("color", (0.5, 0.5, 0.5)), spec.get("alpha", 1.0))
        return fn

    root = kn5.Node(root_name, 1, matrix=np.eye(4, dtype=np.float32))
    shift = np.array([0, 0, -y_cog])
    # game nodes, for AC's live suspension (car.ini USE_ANIMATED_SUSPENSIONS=0), as the SDK's pipeline
    # document and bmw_m3_e30 have it: AC moves and steers SUSP_xx, which must sit exactly on WHEEL_xx (axes
    # square), and spins WHEEL_xx; both hang on the root. HUB_xx nodes only exist for suspension animated
    # from a baked ksanim, and AC never moved them here: the spindles and the tie rods' aim points hung on
    # them and stood still while the wheels steered. So the source's front knuckle node SUSP_xx (on the
    # kingpin) is moved to the wheel centre and its meshes re-expressed there. AC turns a node so its +X
    # points at DIR_<node> (as bmw_m3_e30's steerL / DIR_steerL; with -X, as the SDK document reads, the
    # rods swung round to point forwards in game). Each tie rod is two halves (kart_model._steering_linkage):
    # the inner one stays on the chassis with the column plate, the outer one hangs on SUSP_xx by the
    # steering arm and is aimed at the plate's rod end (DIR_ on the root, the bmw layout), its tube sliding
    # over the inner half's threaded rod. (One rigid rod overshot or fell short of the plate as the wheels
    # turned; with the plate and the inner halves hung on STEER_HR, the game threw the plate forward past the
    # nose and the rods followed it.)
    # The rest stays flattened under the root at its world transform.
    world = {}
    for name in nodes:
        if name.startswith("preview_"):
            continue
        w = bb.node_world(nodes, name)
        m = np.eye(4)
        m[:3, :3] = (C @ w[:3, :3] @ C.T).T          # row-vector convention: rows are the local axes
        m[3, :3] = C @ w[:3, 3] + shift
        world[name] = m
    remap = {}                                       # node -> (old world, new world) for its meshes
    for key in ("LF", "RF", "LR", "RR"):
        susp = np.eye(4)
        susp[3] = world["WHEEL_" + key][3]
        if "SUSP_" + key in world:
            remap["SUSP_" + key] = (world["SUSP_" + key], susp)
        world["SUSP_" + key] = susp
    parents = {}
    for name in SHAKEN:                              # hung on a node of its own that extension/plastics.lua turns
        if name in world:
            parents[name] = SHAKEN[name]
            world[SHAKEN[name]] = world[name].copy()
    for name, (parent, _local) in nodes.items():
        # (the Christmas hat's joints, each on the one before; the timing sensor, on the front panel)
        if name.startswith(("DIR_", "HAT_")) or name == "SENSOR":
            parents[name] = parent
    for key in ("LF", "RF"):
        tie_in, tie = "TIEROD_" + key, "TIEROD_%s_OUT" % key
        if tie_in not in world or tie not in world:
            continue
        target = world[tie_in][3, :3].copy()
        if world[tie][0, :3] @ (target - world[tie][3, :3]) < 0:     # turn it half round about its z
            turned = world[tie].copy()
            turned[:3, :3] = np.diag([-1.0, -1.0, 1.0]) @ world[tie][:3, :3]
            remap[tie] = (world[tie], turned)
            world[tie] = turned
        aim = "DIR_" + tie
        world[aim] = np.eye(4)
        world[aim][3, :3] = target
        parents[tie] = "SUSP_" + key
    ac_nodes = {}
    for name in world:
        p = parents.get(name)
        local = world[name] @ np.linalg.inv(world[p]) if p else world[name]
        ac_nodes[name] = kn5.Node(name, 1, matrix=local.astype(np.float32))
    for name, n in ac_nodes.items():
        (ac_nodes[parents[name]].children if name in parents else root.children).append(n)
    def maps_for(mat):
        spec = MATERIALS.get(mat, {})
        if spec.get("ac_tyre"):
            path = lambda key: os.path.join(tex_dir, spec[key])                    # noqa: E731
            nrm = spec["normal_map"]
            textures[spec["texture"]], textures["tyre_blur.png"] = tyre_colour(path("texture"), path("rough_map"))
            textures[nrm] = open(path("normal_map"), "rb").read()
            textures["tyre_nrm_blur.png"] = tyre_spun_normal(path("normal_map"))
            textures["tyre_dirt.png"] = tyre_dirt()
            return [nrm, "tyre_dirt.png", "tyre_blur.png", "tyre_nrm_blur.png"]
        if not spec.get("ac_maps"):
            return None
        out = []
        for fn in (spec["normal_map"], spec["ac_maps"]):
            if fn not in textures:
                textures[fn] = open(os.path.join(tex_dir, fn), "rb").read()
            out.append(fn)
        if "c_detail_white.png" not in textures:
            textures["c_detail_white.png"] = color_png((1.0, 1.0, 1.0), 1.0)
        return out + ["c_detail_white.png"]

    # the wear stages' tyre materials: the tyre's own, with the stage's still and spinning colour
    wear_mats = []
    for s, (still, spun) in enumerate(tyre_wear or [], 1):
        still_fn, spun_fn = "tyre_wear_%d.png" % s, "tyre_wear_%d_blur.png" % s
        textures[still_fn], textures[spun_fn] = still, spun
        m = ac_material("tyre", still_fn, maps_for("tyre"))
        m.name = "tyre_wear_%d" % s
        m.maps = [(slot, i, spun_fn if slot == "txBlur" else fn) for slot, i, fn in m.maps]
        wear_mats.append(len(k.materials))
        k.materials.append(m)

    for b in baked:
        if b.material not in mats:
            mats[b.material] = len(k.materials)
            k.materials.append(ac_material(b.material, tex_for(b.material), maps_for(b.material)))
        pos = b.pos @ C.T
        nrm = b.nrm @ C.T
        uv = np.c_[b.uv[:, 0], -b.uv[:, 1]]
        if b.node in remap:
            w_old, w_new = remap[b.node]
            m = w_old @ np.linalg.inv(w_new)
            pos = pos @ m[:3, :3] + m[3, :3]
            nrm = nrm @ m[:3, :3]
        for i, (p, n_, u, t) in enumerate(split_mesh(pos, nrm, uv, b.tris)):
            tg = tangents(p, n_, u, t)
            mesh = kn5.Node(b.name if i == 0 else "%s_%d" % (b.name, i), 2)
            verts, t = widen(np.c_[p, n_, u, tg], t, wide(b.name))
            mesh.verts = verts.astype(np.float32)
            mesh.indices = t.reshape(-1).astype(np.uint16)
            mesh.material_id = mats[b.material]
            mesh.cast_shadows = MATERIALS.get(b.material, {}).get("alpha", 1.0) >= 1.0
            mesh.transparent = not mesh.cast_shadows
            mesh.visible = not b.optional               # the setup's ballast: shown by extension/ballast.lua
            parent = ac_nodes.get(b.node, ac_nodes["BODY"])
            parent.children.append(mesh)
            if b.material == "tyre":
                # hidden in the model, so AC without Custom Shaders Patch never draws them over the new tyre
                for s, mat_id in enumerate(wear_mats, 1):
                    parent.children.append(kn5.Node("%s_WEAR_%d" % (mesh.name, s), 2, verts=mesh.verts,
                                                    indices=mesh.indices, material_id=mat_id, visible=False))
    if far_tyres:
        for m in k.materials:
            if m.name == "tyre":
                m.name = "tyre_far"
    k.root = root
    k.textures = list(textures.items())
    return k


def build_collider(hp, y_cog, protector):
    lo, hi = hp["bbox"]
    if protector:
        x0, x1, y0, y1 = lo[0], hi[0], lo[1], hi[1]
    else:
        x0, x1 = lo[0] + 0.02, hi[0] - 0.02
        y0, y1 = lo[1] + 0.01, hi[1] - 0.01
    # the crash collider (against walls and other cars), from 9 cm off the ground to 40 cm, as GoKart 0.5c's: down at
    # the floor plate it caught the track itself and the base of the tyre walls in a crash and threw the kart up or
    # through the track (the user). The floor's own contact with the ground is colliders.ini's box.
    z0, z1 = 0.09, 0.40
    # octagonal prism in plan view (cut corners) - AC needs a closed mesh
    c = 0.18
    plan = [(x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c), (x1 - c, y1), (x0 + c, y1), (x0, y1 - c), (x0, y0 + c)]
    v = [(x, y, z0) for x, y in plan] + [(x, y, z1) for x, y in plan]
    f = []
    n = len(plan)
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i)]
    for i in range(1, n - 1):
        f += [(0, i + 1, i), (n, n + i, n + i + 1)]
    pos = np.array(v) @ C.T + [0, 0, -y_cog]
    tris = np.array(f)
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    cen = pos.mean(0)
    if ((pos[tris].mean(1) - cen) * fn).sum(1).mean() < 0:
        tris = tris[:, ::-1]
    nrm = pos - cen
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    k = kn5.Kn5()
    k.materials = [kn5.Material("GL", "GL")]
    # same layout as Kunos colliders: root -> transform "Collider" -> mesh "Collider"
    root = kn5.Node("FBX: collider.FBX", 1, matrix=np.eye(4, dtype=np.float32))
    holder = kn5.Node("Collider", 1, matrix=np.eye(4, dtype=np.float32))
    m = kn5.Node("Collider", 2)
    m.verts = np.c_[pos, nrm, np.zeros((len(pos), 2)), np.zeros((len(pos), 3))].astype(np.float32)
    m.indices = tris.reshape(-1).astype(np.uint16)
    m.cast_shadows = False
    holder.children.append(m)
    root.children.append(holder)
    k.root = root
    return k


# ----------------------------------------------------------------- data files
def ini(sections):
    out = []
    for sec, items in sections:
        out.append("[%s]" % sec)
        for k, v in items:
            out.append("%s=%s" % (k, v))
        out.append("")
    return "\n".join(out)


def fmt(v):
    if isinstance(v, (tuple, list, np.ndarray)):
        return ",".join(fmt(x) for x in v)
    if isinstance(v, float):
        return ("%.5f" % v).rstrip("0").rstrip(".") if v != 0 else "0"
    return str(v)


FRONT_ARM_IN = 0.20          # AC front wishbones' and steering rod's car ends, from the centre line (m)


def data_files(car_id, car, hp):
    W = hp["wheels"]
    rf, rr = W["LF"]["radius"], W["LR"]["radius"]
    lift = hp["lift"]
    cg_h, fw = car["cg_height"] + lift, car["front_weight"]      # driver, engine and frame ride up with it
    wb = hp["wheelbase"]
    y_cog = hp["y_front"] - (1 - fw) * wb
    ratio = car["chain"][1] / car["chain"][0]
    files = {}
    eyes_kart = np.array([DRIVER_EYE_X, hp["steer"][1, 3] - DRIVER_EYE_BACK, DRIVER_EYE_Z])     # world: lift included

    def ac(p):          # kart point -> AC coordinates relative to the CoG
        q = C @ np.asarray(p, float)
        return q + [0, -cg_h, -y_cog]

    def ac_model(p):    # kart point -> the kn5's coordinates (origin on the ground under the CoG): what AC places
        q = C @ np.asarray(p, float)    # the cameras in (from the CoG they sat cg_h too low, under the wheel's top)
        return q + [0, 0, -y_cog]

    eyes = ac_model(eyes_kart)
    # the ground collider: a thin box just under the floor plate and the frame rails (5 cm off the ground; the box's
    # bottom 0.5 cm under them), so the chassis scrapes the track instead of sinking through it when a crash loads it
    # past the tyres (there was none: in some crashes into the tyre walls the kart dropped through the track)
    # and one over the top (the steering wheel's height, the kart's highest point): upside down the kart sank through the
    # track, nothing on top touching the ground (the user)
    top = float(hp["bbox"][1][2])
    files["colliders.ini"] = ini([("COLLIDER_0", [("CENTRE", fmt(ac((0.0, 0.115, 0.065)))),
                                                 ("SIZE", fmt((0.84, 0.04, 1.51))), ("GROUND_ENABLE", 1)]),
                                  ("COLLIDER_1", [("CENTRE", fmt(ac((0.0, -0.05, top - 0.02)))),
                                                 ("SIZE", fmt((0.80, 0.04, 1.10))), ("GROUND_ENABLE", 1)])])
    files["car.ini"] = ini([
        # CSP extended physics: only then does CSP run the car physics script (data/script.lua: one gear, the
        # centrifugal clutch and its heat). With VERSION=1 the script was never loaded (custom_shaders_patch.log).
        ("HEADER", [("VERSION", "extended-2")]),
        ("INFO", [("SCREEN_NAME", car["name"])]),
        ("BASIC", [("GRAPHICS_OFFSET", fmt((0.0, -cg_h, 0.0))), ("GRAPHICS_PITCH_ROTATION", 0),
                   ("TOTALMASS", car["mass"]),
                   ("INERTIA", fmt((hp["track_r"] + 0.1, 0.55, wb + 0.75)))]),
        ("GRAPHICS", [("DRIVEREYES", fmt(eyes)), ("ONBOARD_EXPOSURE", 33), ("OUTBOARD_EXPOSURE", 31),
                      ("ON_BOARD_PITCH_ANGLE", -15), ("BUMPER_CAMERA_POS", fmt(ac_model((0, hp["y_front"] + 0.45, 0.30)))),
                      ("BONNET_CAMERA_POS", fmt(ac_model((0, hp["y_front"] - 0.1, 0.62)))), ("MIRROR_POSITION", fmt(eyes)),
                      ("SHAKE_MUL", 2.0), ("USE_ANIMATED_SUSPENSIONS", 0),
                      # the low-fuel light, which AC's AI also pits at: its race planner fuels a short race to
                      # ~1 l, and at 1 every AI kart headed for the pits from the grid (most never left it)
                      ("FUEL_LIGHT_MIN_LITERS", 0.3),
                      ("BUMPER_CAMERA_PITCH", 0), ("BONNET_CAMERA_PITCH", 0), ("CHASE_CAMERA_PITCH", 0)]),
        ("CONTROLS", [("FFMULT", car["ffb"]), ("STEER_ASSIST", 0), ("STEER_LOCK", car["steer_lock"]),
                      ("STEER_RATIO", car["steer_ratio"]), ("LINEAR_STEER_ROD_RATIO", 0.0019)]),
        ("FUEL", [("CONSUMPTION", car["fuel_consumption"]), ("FUEL", car["fuel_l"]), ("MAX_FUEL", car["fuel_max"])]),
        ("FUELTANK", [("POSITION", fmt(ac((0, 0.37, 0.22 + lift))))]),
        ("RIDE", [("PICKUP_FRONT_HEIGHT", fmt(-cg_h + 0.03 + lift)), ("PICKUP_REAR_HEIGHT", fmt(-cg_h + 0.03 + lift))]),
        ("PIT_STOP", [("TYRE_CHANGE_TIME_SEC", 10), ("FUEL_LITER_TIME_SEC", 0.5), ("BODY_REPAIR_TIME_SEC", 1),
                      ("ENGINE_REPAIR_TIME_SEC", 1), ("SUSP_REPAIR_TIME_SEC", 1)]),
    ])
    # AC's race engineer plans the AI's fuel and pit stops from this file, not from CONSUMPTION: without it every kart
    # reckoned a tank lasted one lap ("Max laps with max fuel:1" in log.txt), pitted and dropped out. The figure is the
    # burn AC applies (rpm * throttle * CONSUMPTION / 1000 l/s) over a lap averaged on the thirsty side: 90% of the
    # governor, 85% throttle, at 65% of the top speed (~0.0195 km/h per rpm on the 24/65 chain), so the AI never
    # starts short: ~6.6 km/l for the 9hp, ~5.4 for the 13hp (~20 laps of vp_1500 on the 6 l tank).
    rpm, gas = 0.90 * car["limiter"], 0.85
    l_per_h = rpm * gas * car["fuel_consumption"] / 1000 * 3600
    files["fuel_cons.ini"] = ini([("FUEL_EVAL", [("KM_PER_LITER", "%.1f" % (0.65 * car["limiter"] * 0.0195 / l_per_h))])])

    # engine: power.lut holds the full-throttle torque after the chain's losses, with the governor closing the
    # throttle (cars.governed_torque); LIMITER only backs the governor up
    files["power.lut"] = "\n".join("%d|%.2f" % (r, t * car["chain_eff"]) for r, t in governed_torque(car)) + "\n"
    files["engine.ini"] = ini([
        ("HEADER", [("VERSION", 1), ("POWER_CURVE", "power.lut"), ("COAST_CURVE", "FROM_COAST_REF")]),
        ("ENGINE_DATA", [("ALTITUDE_SENSITIVITY", 0.1), ("INERTIA", car["engine_inertia"]),
                         ("LIMITER", car["limiter"]), ("LIMITER_HZ", 25), ("MINIMUM", car["idle"])]),
        ("COAST_REF", [("RPM", car["limiter"]), ("TORQUE", 3 if family(car["variant"]) == "rental" else 4), ("NON_LINEARITY", 0)]),
        ("DAMAGE", [("TURBO_BOOST_THRESHOLD", 10), ("TURBO_DAMAGE_K", 0),
                    ("RPM_THRESHOLD", car["limiter"] + 300), ("RPM_DAMAGE_K", 1)]),
    ])
    # AC's setup starts on the first entry (last.ini FINAL_RATIO VALUE=0), not on drivetrain.ini's FINAL: with 22/65
    # first the 9hp ran 2.954 and the governor held it at ~67 km/h. The car's own chain goes first.
    opts = [tuple(car["chain"])] + [o for o in car["chain_options"] if tuple(o) != tuple(car["chain"])]
    files["final.rto"] = "\n".join("%d//%d|%.4f" % (a, b, b / a) for a, b in opts) + "\n"
    # Direct drive, as the real kart: one gear, no neutral, no reverse, and a centrifugal clutch with a temperature.
    # AC itself always has N and R (GEAR_R stays defined for it) and no clutch heat, so a Custom Shaders Patch car
    # physics script (data/script.lua) holds the drivetrain in first, swallows the shift inputs and replaces AC's
    # clutch with the same centrifugal clutch and thermal model as the BeamNG build (CLUTCH_SCRIPT). Without CSP the
    # script doesn't run: the forced autoclutch below engages between clutch_engage's rpm, no heat, N and R as before.
    lock = max(t for _, t in car["torque"]) * car["clutch_lock"]
    # the setup's ballast: its weight at the middle of the most of it (two bars filling the v2's box, the v1's full stack)
    ballast_at = "vec3(%.4f, %.4f, %.4f)" % tuple(ac(hp["ballast"][BALLAST_MAX])) if hp.get("ballast") else "nil"
    brake0, brake1 = car.get("brake_clutch") or (2.0, 3.0)        # no interlock: a pedal never gets there
    files["script.lua"] = CLUTCH_SCRIPT % dict(brake_hint=AI_BRAKE_HINT, lock=lock,
                                               rpm0=car["clutch_engage"][0], rpm1=car["clutch_engage"][1],
                                               brake0=brake0, brake1=brake1, mass_kg=car["mass"] + 3,   # + wheel spin
                                               cda=car["drag_area"], r_tyre=rr, steer_lock=car["steer_lock"],
                                               wheel_lock=car["steer_lock"] / car["steer_ratio"], wheelbase=wb,
                                               ballast_at=ballast_at, **CLUTCH_THERMALS)
    files["drivetrain.ini"] = ini([
        ("HEADER", [("VERSION", 3)]),
        ("TRACTION", [("TYPE", "RWD")]),
        ("GEARS", [("COUNT", 1), ("GEAR_R", fmt(-1.0)), ("GEAR_1", 1.0), ("FINAL", fmt(ratio))]),
        # the solid axle: locked, but with a preload (the torque it holds before letting the wheels' speeds part) a
        # real kart's inside rear coming off the ground at full lock lets go of. At 2000 Nm it was welded, and with
        # the wheel turned a lot the kart couldn't pull away (on grass not at all); the GoKart mod's karts have ~100
        ("DIFFERENTIAL", [("POWER", 1.0), ("COAST", 1.0), ("PRELOAD", 100)]),
        ("GEARBOX", [("CHANGE_UP_TIME", 100), ("CHANGE_DN_TIME", 100), ("AUTO_CUTOFF_TIME", 0),
                     ("SUPPORTS_SHIFTER", 0), ("VALID_SHIFT_RPM_WINDOW", 20000), ("CONTROLS_WINDOW_GAIN", 0.4),
                     ("INERTIA", 0.002)]),
        # AC's own clutch: only AI-driven cars and drivers without CSP use it (the script replaces it otherwise).
        # The AI launches holding the engine ~100 rpm over AUTOCLUTCH MIN_RPM; with this at 21 Nm and the autoclutch
        # closing over 2200-2800 that put ~3 Nm through, under 25 N at the tyres, and the front of the grid never
        # moved (gas 0.14 at ~2300 rpm, the karts behind braking). 3x the engine's peak, closing by 2500 rpm.
        ("CLUTCH", [("MAX_TORQUE", int(max(t for _, t in car["torque"]) * 3))]),
        ("AUTOCLUTCH", [("UPSHIFT_PROFILE", "NONE"), ("DOWNSHIFT_PROFILE", "NONE"), ("USE_ON_CHANGES", 0),
                        # the centrifugal clutch's bite, closed 300 rpm on. The AI used to wait at the bite on ~11-14%
                        # throttle and never move; the script now gives it 70% at a standstill (CLUTCH_SCRIPT). With
                        # the bite moved down to idle + 100 it started, but slipped at ~1700 rpm, half the power
                        ("MIN_RPM", car["clutch_engage"][0]), ("MAX_RPM", car["clutch_engage"][0] + 300), ("FORCED_ON", 1)]),
        ("AUTOBLIP", [("ELECTRONIC", 0), ("POINT_0", 10), ("POINT_1", 150), ("POINT_2", 180), ("LEVEL", 0.0)]),
        ("DOWNSHIFT_PROTECTION", [("ACTIVE", 0)]),
    ])

    # suspension: rigid kart chassis emulated with stiff DWB + anti-roll bars (flex)
    kpi = hp["kingpin_inboard"]
    susp = [("HEADER", [("VERSION", 1)]),
            ("BASIC", [("WHEELBASE", fmt(wb)), ("CG_LOCATION", fmt(fw))]),
            ("ARB", list(chassis_arb(car).items()))]
    # hub masses: on the ~1.2 MN/m "rigid" springs a 4 kg front hub rang at ~87 Hz, near what AC's 333 Hz step
    # holds, and the front wheels shook in game with the engine idling (the stock karts: 9 / 16 kg)
    for axle, r, track, hub in (("FRONT", rf, hp["track_f"], 9.0), ("REAR", rr, hp["track_r"], 9.0)):
        if axle == "FRONT":
            # the steering axis through the hub points on the modelled kingpin (kart_model.KINGPIN_AXIS: upright
            # across the kart, top leaning back). It had 11 deg of inclination the model hasn't, and in game the
            # spindle rose and dropped out of its yoke as the wheel steered
            ka = np.asarray(KINGPIN_AXIS, float)
            back = 0.100 * -ka[1] / ka[2]
            top, bot = (kpi, 0.100, -back), (kpi, -0.100, back)
            # AC's rack pushes the same way whatever the layout, so a tie rod behind the axle (as the real
            # kart's) steers the car the wrong way round; like the stock karts (gokart270: z +0.08) the
            # physics rod sits ahead of the axle, its hub end outboard of the kingpin for Ackermann
            # WBTYRE x is measured inboard from the hub (the SDK's formula_k: 0.12 inside a 0.76 m half
            # track, its wishbones' car ends at 0.50). The wishbones and the rod: ~22 cm long and level, car
            # ends at ARM_IN from the centre line, so the hub can only turn about the kingpin. With the car
            # ends at 0.45 (just outboard of the 0.425 kingpin) the "wishbones" were 2.5 cm long and pointed
            # the wrong way and the steering rod was 5 mm long: in game the spindle rode up and down its
            # yoke as it steered, one way on each lock.
            car_top, car_bot = (FRONT_ARM_IN, top[1]), (FRONT_ARM_IN, bot[1])
            steer_car, steer_tyre = (FRONT_ARM_IN, 0.0, 0.08), (kpi - 0.02, 0.0, 0.085)
            toe = 0.0
        else:
            top, bot = (0.10, 0.10, 0.0), (0.10, -0.06, 0.0)
            steer_car, steer_tyre = (0.60, -0.05, -0.06), (0.14, -0.05, -0.07)
            car_top, car_bot = (0.45, 0.08), (0.45, -0.10)
            toe = 0.0
        susp.append((axle, [
            ("TYPE", "DWB"), ("BASEY", fmt(r - cg_h)), ("TRACK", fmt(track)), ("ROD_LENGTH", 0.0),
            ("HUB_MASS", hub),
            ("WBCAR_TOP_FRONT", fmt((*car_top, 0.25))), ("WBCAR_TOP_REAR", fmt((*car_top, -0.25))),
            ("WBCAR_BOTTOM_FRONT", fmt((*car_bot, 0.25))), ("WBCAR_BOTTOM_REAR", fmt((*car_bot, -0.25))),
            ("WBTYRE_TOP", fmt(top)), ("WBTYRE_BOTTOM", fmt(bot)),
            ("WBCAR_STEER", fmt(steer_car)), ("WBTYRE_STEER", fmt(steer_tyre)),
            ("TOE_OUT", toe), ("STATIC_CAMBER", -0.3 if axle == "FRONT" else 0.0),
            ("SPRING_RATE", 1200000 if axle == "FRONT" else 1250000), ("PROGRESSIVE_SPRING_RATE", 0),
            ("BUMP_STOP_RATE", 60000), ("BUMPSTOP_UP", 0.01), ("BUMPSTOP_DN", 0.01), ("PACKER_RANGE", 0.12),
            ("DAMP_BUMP", 450), ("DAMP_FAST_BUMP", 450), ("DAMP_FAST_BUMPTHRESHOLD", 0.5),
            ("DAMP_REBOUND", 500), ("DAMP_FAST_REBOUND", 500), ("DAMP_FAST_REBOUNDTHRESHOLD", 0.5)]))
    susp.append(("GRAPHICS_OFFSETS", [(k, 0) for k in ("WHEEL_LF", "SUSP_LF", "WHEEL_RF", "SUSP_RF",
                                                        "WHEEL_LR", "SUSP_LR", "WHEEL_RR", "SUSP_RR")]))
    susp.append(("DAMAGE", [("MIN_VELOCITY", 25), ("GAIN", 0.0001), ("MAX_DAMAGE", 0.03), ("DEBUG_LOG", 0)]))
    files["suspensions.ini"] = ini(susp)

    # tyres
    g = car["tyre_grip"]
    load_f = car["mass"] * 9.81 * fw / 2
    load_r = car["mass"] * 9.81 * (1 - fw) / 2
    compound = "Rental Hard" if family(car["variant"]) == "rental" else "Kart Medium"
    short = "H" if family(car["variant"]) == "rental" else "M"

    def tyre(key, axle, load):
        w = W[key]
        return [("NAME", compound), ("SHORT_NAME", short), ("WIDTH", fmt(w["width"] * 0.85)),
                ("RADIUS", fmt(w["radius"])), ("RIM_RADIUS", fmt(w["rim_radius"])),
                ("ANGULAR_INERTIA", 0.10 if axle == "f" else 0.16), ("DAMP", 600), ("RATE", 70000 if axle == "f" else 85000),
                ("DY0", fmt(1.62 * g)), ("DY1", -0.045), ("DX0", fmt(1.60 * g)), ("DX1", -0.025),
                ("WEAR_CURVE", "wear.lut"), ("SPEED_SENSITIVITY", 0.0045), ("RELAXATION_LENGTH", 0.035),
                # rolling resistance: AC_RR0_PER_CRR turns the coefficient into AC's figure
                ("ROLLING_RESISTANCE_0", round(car["rolling_crr"] * AC_RR0_PER_CRR, 1)), ("ROLLING_RESISTANCE_1", 0.0009),
                ("ROLLING_RESISTANCE_SLIP", 500),
                ("FLEX", 0.0006), ("CAMBER_GAIN", 0.04), ("DCAMBER_0", 1.2), ("DCAMBER_1", -12),
                ("FRICTION_LIMIT_ANGLE", 7.5), ("XMU", 0.28), ("PRESSURE_STATIC", 12), ("PRESSURE_SPRING_GAIN", 1500),
                ("PRESSURE_FLEX_GAIN", 1.3), ("PRESSURE_RR_GAIN", 1.1), ("PRESSURE_D_GAIN", 0.006),
                ("PRESSURE_IDEAL", 14 if car["variant"] == "racing" else 15), ("FZ0", int(load)),
                ("LS_EXPX", 0.88), ("LS_EXPY", 0.88), ("DX_REF", 1.62), ("DY_REF", 1.62), ("FLEX_GAIN", 0.19),
                ("FALLOFF_LEVEL", 0.90), ("FALLOFF_SPEED", 3), ("CX_MULT", 1.0), ("RADIUS_ANGULAR_K", 0.01),
                ("BRAKE_DX_MOD", 0.03)]

    def thermal():
        return [("SURFACE_TRANSFER", 0.02), ("PATCH_TRANSFER", 0.002), ("CORE_TRANSFER", 0.003),
                ("INTERNAL_CORE_TRANSFER", 0.007), ("FRICTION_K", 0.6), ("ROLLING_K", 1.2),
                ("PERFORMANCE_CURVE", "tcurve.lut"), ("GRAIN_GAMMA", 2), ("GRAIN_GAIN", 0), ("BLISTER_GAMMA", 1.5),
                ("BLISTER_GAIN", 0), ("COOL_FACTOR", 1.6), ("SURFACE_ROLLING_K", 8)]

    files["tyres.ini"] = ini([("HEADER", [("VERSION", 10)]), ("COMPOUND_DEFAULT", [("INDEX", 0)]),
                              ("FRONT", tyre("LF", "f", load_f)), ("REAR", tyre("LR", "r", load_r)),
                              ("THERMAL_FRONT", thermal()), ("THERMAL_REAR", thermal())])
    files["wear.lut"] = "0|100\n100|100\n300|99\n600|98\n1000|96\n"
    files["tcurve.lut"] = "0|0.88\n20|0.95\n40|0.99\n55|1.0\n75|1.0\n95|0.95\n120|0.85\n"

    files["brakes.ini"] = ini([("HEADER", [("VERSION", 1)]),
                               ("DATA", [("MAX_TORQUE", car["brake_torque"]), ("FRONT_SHARE", car["brake_front_share"]),
                                         ("HANDBRAKE_TORQUE", 0), ("COCKPIT_ADJUSTABLE", 0), ("ADJUST_STEP", 0)])])
    # air drag: one wing of the kart's frontal area (1 m chord) at the Cd that gives its drag area. AC's slipstream
    # works off the car's drag, so the kart behind gains more of it
    cd = car["drag_area"] / car["frontal_area"]
    files["aero.ini"] = ini([("HEADER", [("VERSION", 2)]),
                             ("WING_0", [("NAME", "BODY"), ("CHORD", 1.0), ("SPAN", fmt(car["frontal_area"])), ("POSITION", "0,0.2,0"),
                                         ("LUT_AOA_CL", "aero_cl.lut"), ("LUT_GH_CL", ""), ("CL_GAIN", 0),
                                         ("LUT_AOA_CD", "aero_cd.lut"), ("LUT_GH_CD", ""), ("CD_GAIN", 1), ("ANGLE", 0),
                                         ("ZONE_FRONT_CL", 0), ("ZONE_FRONT_CD", 0), ("ZONE_REAR_CL", 0),
                                         ("ZONE_REAR_CD", 0), ("ZONE_LEFT_CL", 0), ("ZONE_LEFT_CD", 0),
                                         ("ZONE_RIGHT_CL", 0), ("ZONE_RIGHT_CD", 0)])])
    files["aero_cl.lut"] = "-180|0\n0|0\n180|0\n"
    files["aero_cd.lut"] = "-180|%.3f\n0|%.3f\n180|%.3f\n" % (cd, cd, cd)

    files["setup.ini"] = ini([
        ("DISPLAY_METHOD", [("SHOW_CLICKS", 0)]),
        ("FINAL_GEAR_RATIO", [("RATIOS", "final.rto"), ("NAME", "Sprockets"), ("POS_X", 0.5), ("POS_Y", 0), ("HELP", "HELP_REAR_GEAR")]),
        ("FUEL", [("SHOW_CLICKS", 0), ("TAB", "GENERIC"), ("NAME", "Fuel"), ("MIN", 1), ("MAX", car["fuel_max"]), ("STEP", 1),
                  ("POS_X", 0.5), ("POS_Y", 1), ("HELP", "HELP_FUEL")]),
    ] + [("PRESSURE_" + w, [("SHOW_CLICKS", 0), ("TAB", "TYRES"), ("NAME", "Pressure " + w), ("MIN", 8), ("MAX", 22),
                            ("STEP", 1), ("POS_X", i % 2), ("POS_Y", 2 + 2 * (i // 2)), ("HELP", "HELP_%s_PRESSURE" % w)])
         for i, w in enumerate(("LF", "RF", "LR", "RR"))]
      + ([("FRONT_BIAS", [("SHOW_CLICKS", 0), ("TAB", "GENERIC"), ("NAME", "Brake Bias"), ("MIN", 20), ("MAX", 45),
                          ("STEP", 1), ("POS_X", 0.5), ("POS_Y", 2), ("HELP", "HELP_BRAKE_BIAS")])]
         if car["brake_front_share"] > 0 else [])
      + setup_adjustments(car)
      # the ballast (Custom Shaders Patch: the physics script adds the weight, extension/ballast.lua shows the blocks)
      + ([("CUSTOM_SCRIPT_ITEM_BALLAST", [("ID", "BALLAST"), ("DEFAULT", 0), ("SHOW_CLICKS", 0), ("TAB", "GENERIC"),
                                          ("NAME", "Ballast (kg)"), ("MIN", 0), ("MAX", BALLAST_MAX), ("STEP", 1),
                                          ("POS_X", 0.5), ("POS_Y", 4)])] if hp.get("ballast") else []))

    files["electronics.ini"] = ini([("ABS", [("SLIP_RATIO_LIMIT", 0.1), ("CURVE", ""), ("PRESENT", 0), ("ACTIVE", 0), ("RATE_HZ", 100)]),
                                    ("TRACTION_CONTROL", [("SLIP_RATIO_LIMIT", 0.1), ("CURVE", ""), ("PRESENT", 0), ("ACTIVE", 0),
                                                          ("RATE_HZ", 100), ("MIN_SPEED_KMH", 20)])])
    # GEARS UP: the AI also goes from neutral into first at this rpm. Above the governor (limiter + 1000) it never
    # got there and sat in neutral at 4000 rpm; just past the clutch's lock it does, and there's no second gear.
    files["ai.ini"] = ini([("HEADER", [("VERSION", 3)]), ("GEARS", [("UP", car["clutch_engage"][1] + 200), ("DOWN", 0)]),
                           # how far ahead the AI aims (m, plus m per m/s): 12 + 0.9 at first; 25 + 1.2 (the GoKart
                           # mod's) cut Velopark's north hairpin onto its inside kerb; 18 + 1.0 between
                           ("LOOKAHEAD", [("BASE", 18), ("SPEED_GAIN", 1.0), ("GAS_BRAKE_LOOKAHEAD", 3)]),
                           # STEER_GAIN: at 1.2 (the GoKart mod's, a 232 kg kart) the AI's steering hunted side to side through
                           # Velopark's S at 63 km/h (+0.6 / -0.6 every 0.1 s) and left the track; this kart is lighter
                           ("STEER", [("STEER_GAIN", 0.8)]),
                           # BRAKE_HINT: how much of its braking the AI counts on. The rental has one weak rear
                           # brake, and at 0.95, then 0.8, a grid of AI karts piled into Monza's first corner
                           # GASGAIN: how hard the AI answers a gap to its target speed with the throttle; at 2.0 it
                           # flicked between none and full from frame to frame (the feet and the engine with it)
                           ("PEDALS", [("GASGAIN", AI_GAS_GAIN), ("BRAKE_HINT", AI_BRAKE_HINT), ("TRAIL_HINT", 0.6)])])
    files["lods.ini"] = ini([("LOD_%d" % i, [("FILE", car_id + suffix + ".kn5"), ("IN", lo), ("OUT", hi)])
                             for i, (suffix, lo, hi, _) in enumerate(AC_LODS)]
                            + [("COCKPIT_HR", [("DISTANCE_SWITCH", COCKPIT_SWITCH)])])
    files["ambient_shadows.ini"] = ini([("SETTINGS", [("WIDTH", fmt(float(hp["bbox"][1][0] - hp["bbox"][0][0]) / 2 + 0.05)),
                                                      ("LENGTH", fmt(float(hp["bbox"][1][1] - hp["bbox"][0][1]) / 2 + 0.1))])])
    files["blurred_objects.ini"] = ""
    files["lights.ini"] = ""
    files["mirrors.ini"] = ""
    files["dash_cam.ini"] = ini([("DASH_CAM", [("POS", fmt(eyes + [0, 0.05, 0.05])), ("EXP", 27)])])
    files["escmode.ini"] = ini([("SETTINGS", [("POSITION", "0,1.2,3.0"), ("FOV", 45)])])
    files["sounds.ini"] = ini([("SKIDS", [("ENTRY_POINT", 0.35), ("MIX_VOLUME", 0.6), ("PITCH_BASE", 0.6), ("PITCH_GAIN", 0.15)]),
                               ("WIND", [("SPEED_GAIN_0", 0), ("SPEED_GAIN_1", 0.0002), ("VOLUME_GAIN", 0.7),
                                         ("PITCH_REFERENCE", 50), ("PITCH_GAIN", 0.3)]),
                               ("TYRE_ROLLING", [("SPEED_GAIN_0", 0.0015), ("SPEED_GAIN_1", 0.0001), ("VOLUME_GAIN", 0.8),
                                                 ("PITCH_REFERENCE", 45), ("PITCH_GAIN", 0.2)]),
                               ("BODY_WORK", [("MIN", 0.2), ("GAIN", 1)]), ("GEAR_EXT", [("DISTANCE_SCALE", 5)]),
                               ("ENGINE", [("POSITION", "rear")])])
    # the driver's whole placement is on the posture's root bone (driver_posture); POSITION stays 0: in game AC
    # put the driver at minus POSITION (12 cm up and back off the seat with the body's move in it, behind the
    # seat with the wheel alignment in it)
    files["driver3d.ini"] = ini([("MODEL", [("NAME", "driver_80"), ("POSITION", "0,0,0")]),
                                 ("STEER_ANIMATION", [("NAME", "steer.ksanim"), ("LOCK", car["steer_lock"])]),
                                 ("SHIFT_ANIMATION", [("BLEND_TIME", 200), ("POSITIVE_TIME", 300), ("STATIC_TIME", 10),
                                                      ("NEGATIVE_TIME", 300), ("PRELOAD_RPM", car["limiter"]),
                                                      ("INVERT_SHIFTING_HANDS", 0)])]
                                + [("HIDE_OBJECT_%d" % i, [("NAME", name)]) for i, name in enumerate(DRIVER_HIDDEN)])
    # the F6 cameras (kart_model.ONBOARD_CAMERAS, BeamNG's onboard views too), in the kn5's coordinates
    cams = []
    for i, cam in enumerate(ONBOARD_CAMERAS):
        _, eye, fwd, fov = onboard_camera(cam, {k: w["center"] for k, w in W.items()})
        pos = ac_model(eye)
        f = C @ fwd
        up = np.array([0, 1.0, 0]) - f * f[1]
        up /= np.linalg.norm(up)
        cams.append(("CAMERA_%d" % i, [("POSITION", fmt(pos)), ("FORWARD", fmt(f)), ("UP", fmt(up)), ("FOV", fov),
                                       ("EXPOSURE", 35)]))
    files["cameras.ini"] = ini(cams)
    return files, y_cog


# ----------------------------------------------------------------- misc assets
# the driver in the seat (ac_driver.fit, from AC's own driver_80): the hip joints on the seat's centre line
# over the pan, lying in the low, laid-back seat with the head level: the pelvis tipped back DRIVER_RECLINE[0]
# deg from driver_80's rest pose, the chest less (the back curving forward off the pelvis), the neck and head
# back up towards upright, the shoulders square. driver_80 at full size stood a head
# taller than the driver in protector-v2-side-driving.jpg (helmet top ~0.95 m off the ground, eyes ~0.82):
# at 0.92 the helmet tops out at ~0.94 and the eyes are within 3 cm of the cockpit camera (DRIVER_EYE_*).
# The thighs sit ~6 cm into the pan's raised sides, as before, nothing else in the seat; the knees ~5 cm
# clear of the steering column and the fuel tank, the feet on the pedals, the hands round the rim.
DRIVER_HIP = (SEAT_OFFSET_X, 0.065, 0.120)        # hip joints' centre, kart (drawn) axes over the frame, m
DRIVER_SCALE = 0.92
DRIVER_RECLINE = (24.0, 10.0, 15.0, 5.0)          # pelvis, chest, neck, head: deg back from driver_80's rest
# each hand's place round the rim with the wheel straight, either side of the top (deg): ten to two, on the rim's
# sides just under its top corners, as the rental drivers hold it (a 13hp rental's onboard video, 2026-12-07:
# youtube.com/watch?v=JnpICVUBIQU, 1:50-2:10). At quarter to three (78) the rim ran along the forearms coming up
# to it and the wrists bent ~110 deg to hold it.
DRIVER_HANDS = 58.0
# the hold the fit picks from for each hand (ac_driver.fit): how far the knuckles tip round the rim (tilts) and how
# far the rim slants across the palm (rolls, from the index finger's root towards the heel of the hand, as a hand
# grips a bar)
DRIVER_TILTS = tuple(range(-90, 105, 15))
DRIVER_ROLLS = (-45.0, -30.0, -15.0, 0.0)
STEER_FRAMES = 101                                 # frames in the steering animation, full lock to full lock
DRIVER_KNEES_OUT = 1.3                             # knees spread round the steering column and the fuel tank
# collarbones swung forward (deg). Square: the wheel lies back (38 deg off level) and close, so shoulders rolled
# forward 30 deg put the elbows level with the wheel's face and the forearms flat along it
DRIVER_SHOULDERS_FWD = 0.0
# elbows: down, a little out, relaxed, behind the wheel, as the drivers in protector-v2-side-driving.jpg and the
# video above: ~8 cm under the shoulders and ~8 cm behind the wheel's face, the forearms rising ~25 deg to the
# grips, the wrists bent ~35 deg. (At 4 / 0.5 they were pulled down under the wheel's rim, the forearms along its
# face; with more outward pull the arms go out to the sides.)
DRIVER_ELBOWS_DOWN = 2.0
DRIVER_ELBOWS_OUT = 0.7
# chest turned into the turn about the spine at full lock (deg; negative: towards the hand going over the
# top): with it the hand going over the top stays on the rim for ~2/3 of full lock (1/3 without), the other
# hand all the way (references/hands.mp4: both hands go round with the wheel)
DRIVER_TWIST = -30.0
FOOT_PITCH = 33.0                                  # degrees the ankle-to-ball bone rises: sole flat on the plate
FOOT_BACK, FOOT_DZ = 0.14, 0.0                     # ankle behind / over the pedal plate's centre (m)




def cog_y(car, hp):
    """Fore-aft place of the CoG (kart y): the kn5 origin."""
    return hp["y_front"] - (1 - car["front_weight"]) * hp["wheelbase"]


def driver_posture(hp, sw_pts, out_knh, out_ksanim, y_cog, steer_lock):
    sw = hp["steer"][:3, 3]
    lift = hp["lift"]
    to_ac = lambda p: C @ (np.asarray(p, float) - sw) + ac_driver.REF_SW      # noqa: E731
    # ours: AC spins STEER_HR about its z, which is the model frame's y (down the column; reference-ac-steer-node)
    ours = ac_driver.Wheel(to_ac(sw), C @ hp["steer"][:3, 1], [to_ac(p) for p in sw_pts])
    py = float(warp_y(PEDAL_Y))
    # the soles flat on the tall, nearly upright pedal plates (kart_model._pedals_rental). driver_80's
    # sole doesn't lie along its ankle-to-ball bone: measured as the shoe's biggest flat face (~12 x 26 cm),
    # it lies on the plate (0-20 mm off, nothing through; the rest is an 8 deg sideways tilt) with that bone
    # at FOOT_PITCH and the ankle FOOT_BACK behind the plate's centre, the heel at the plate's bottom and the
    # toes ~10 cm over its top. (With the bone at 63-77 deg only the heel end of the sole touched the plate
    # and the toes stood off it; on the older, lower plates the feet pivoted on the heels on the floor.)
    ank_y, ank_z = py - FOOT_BACK, PEDAL_Z + FOOT_DZ + lift
    rise = (0.0, math.cos(math.radians(FOOT_PITCH)), math.sin(math.radians(FOOT_PITCH)))
    heels = [(sx * PEDAL_X, ank_y, ank_z) for sx in (-1, 1)]
    toes = [np.add(h, rise) for h in heels]
    hip = (DRIVER_HIP[0], float(warp_y(DRIVER_HIP[1])), DRIVER_HIP[2] + lift)
    return ac_driver.fit(out_knh, out_ksanim, to_ac, hip, heels, toes, ours, scale=DRIVER_SCALE, recline=DRIVER_RECLINE,
                         hand_angle=DRIVER_HANDS, tilts=DRIVER_TILTS, rolls=DRIVER_ROLLS, lock=steer_lock, frames=STEER_FRAMES,
                         elbow_down=DRIVER_ELBOWS_DOWN, elbow_out=DRIVER_ELBOWS_OUT,
                         root_move=C @ sw + [0, 0, -y_cog] - ac_driver.REF_SW, twist=DRIVER_TWIST,
                         knees_out=DRIVER_KNEES_OUT, shoulders_fwd=DRIVER_SHOULDERS_FWD)


# Pedal travel at full throttle / brake (deg; the plates' tops go forward). Original AC can't animate pedals
# or the driver's feet (the SDK document: "Animating the pedals is not supported yet"), so a Custom Shaders
# Patch car script does it: it turns the pedal nodes (kart_model._pedals_rental: PEDAL_GAS / PEDAL_BRAKE at the
# pivots) and the driver's ankles by the same angle, so the soles stay on the plates. Without CSP the pedals
# and feet stay still.


# visual damage (CSP's deforming bonnets, applied to the plastics): the nose crumples with the damage AC gives the front,
# the rear cover with the rear's, full at a 35 km/h hit; the bulge and the pushed-in end about half a car bonnet's (the
# pieces are a kart's, ~1.2 m across). Each is a node of its own in the kn5 (kart_model.DAMAGE_GROUPS).
DEFORMING = "".join("""
[%s]
; %s
NAME = %s
MAX_DAMAGE = 35
OFFSET_Y_MIDDLE = 0.025
OFFSET_Y_END = 0.012
OFFSET_Z_END = 0.035
BULGING_EXTRA = 0.0
BULGING_EXPONENT = 2.0
NOISE_Y_AMPLITUDE = -0.10
NOISE_Z_AMPLITUDE = 0.12
NOISE_Y_FREQUENCY = 7.0
NOISE_Z_FREQUENCY = 7.0
Z_FACTOR = 2.5
Z_BIAS = 0.0
""" % (sec, what, node) for sec, what, node in (("DEFORMING_HOOD", "the nose, with front damage", "PART_NOSE"),
                                                ("DEFORMING_REAR", "the rear cover, with rear damage", "PART_REAR_COVER")))


def csp_pedals(out, knh_path):
    """extension/ext_config.ini + pedals.lua: pedals and feet follow the throttle and brake (CSP)."""
    names, local, parent, _ = ac_driver.read_knh(knh_path)
    w = ac_driver._worlds(local, parent)
    axes = {}
    for side in ("L", "R"):
        k = names.index(ac_driver.D + "RIG_Hill_" + side)
        rot = np.asarray(w[k], float)[:3, :3]
        a = np.array([1.0, 0.0, 0.0]) @ np.linalg.inv(rot)        # the car's X (across) in the ankle's own axes
        axes[side] = a / np.linalg.norm(a)
    ext = os.path.join(out, "extension")
    os.makedirs(ext, exist_ok=True)
    open(os.path.join(ext, "ext_config.ini"), "w", encoding="utf-8", newline="\r\n").write(
        "[SCRIPT_0]\n; pedals and the driver's feet follow the throttle and brake\nSCRIPT = pedals.lua\n\n"
        "[AUDIO_VOLUME]\n; open kart: the cockpit plays the exterior events (sfx/GUIDs.txt), the engine a little louder\n"
        "; there, the driver sitting right beside it\nENGINE_INT = %.2f\n" % ONBOARD_ENGINE_VOLUME + DEFORMING
        + "\n[TYRES_FX]\n; open kart: the tyres are in view from the seat\nVISIBLE_IN_INTERIOR_CAM = 1\n")
    v = lambda a:"vec3(%.5f, %.5f, %.5f)" % tuple(a)                     # noqa: E731
    open(os.path.join(ext, "pedals.lua"), "w", encoding="utf-8",
         newline="\n").write("""-- Pedals and the driver's feet follow the throttle and brake.
-- Original AC doesn't animate pedals or feet; this Custom Shaders Patch car script turns the pedal nodes (at
-- their pivots, axes square to the car) and the driver's ankles by the same angle, so the soles stay on the
-- plates: the plates' tops and the toes go forward.
-- Each node's resting matrix is kept from the first frame and every frame the node is set to that matrix
-- turned about the car's X (absolute, never relative: the game doesn't reset the leg bones each frame, so
-- turning them a little more every frame spun the feet round).
local pedalGas, pedalBrake = ac.findNodes('?PEDAL_GAS'), ac.findNodes('?PEDAL_BRAKE')
local ankleRight, ankleLeft = ac.findNodes('?RIG_Hill_R'), ac.findNodes('?RIG_Hill_L')
local across = vec3(1, 0, 0)
local acrossRight, acrossLeft = %s, %s   -- the car's X in each ankle's own axes
local gasTravel, brakeTravel = math.rad(%.1f), math.rad(%.1f)
local rest = {}
-- a foot takes a moment to go from off to full: the pedals follow the inputs no faster than FOOT_TIME a full stroke,
-- easing after them by FOOT_EASE (a lag), so they start and stop gently (AC's AI can flick the throttle between 0
-- and 1 from one frame to the next, and at 0.15 s a stroke with no ease the feet still looked too quick)
local FOOT_TIME, FOOT_EASE = %.2f, %.2f
local DRIVER_SEEN = %d   -- m from the camera
local gasNow, brakeNow = 0, 0
local gasEased, brakeEased = 0, 0

local function toward(now, target, dt)
  local step = dt / FOOT_TIME
  return now + math.max(-step, math.min(step, target - now))
end

local function eased(now, target, dt)
  return now + (target - now) * (1 - math.exp(-dt / FOOT_EASE))
end

local function turn(ref, axis, angle)
  if #ref == 0 then return end
  local m = ref:getTransformationRaw()
  if not rest[ref] then rest[ref] = m:clone() end
  m:set(mat4x4.rotation(angle, axis):mul(rest[ref]))
end

function script.update(dt)
  -- every frame: CSP runs car scripts every few frames by default, and on the frames between the game put the leg
  -- bones back in the driver's own pose, so a pressed foot was drawn pressed and at rest by turns (it flickered,
  -- the throttle held). boostFrameRate makes it run the next frame too, whatever it would skip.
  ac.boostFrameRate()
  gasNow, brakeNow = toward(gasNow, car.gas, dt), toward(brakeNow, car.brake, dt)
  gasEased, brakeEased = eased(gasEased, gasNow, dt), eased(brakeEased, brakeNow, dt)
  local gas, brake = gasEased * gasTravel, brakeEased * brakeTravel
  turn(pedalGas, across, gas)
  turn(pedalBrake, across, brake)
  -- (true: the driver drawn too. CSP hides distant cars' drivers, from the third row of the grid on in the cockpit view,
  -- and left the visor floating over an empty seat)
  ac.updateDriverModel(nil, car.distanceToCamera < DRIVER_SEEN)
  turn(ankleRight, acrossRight, gas)
  turn(ankleLeft, acrossLeft, brake)
  ac.debug('pedal nodes (gas, brake)', #pedalGas .. ', ' .. #pedalBrake)
  ac.debug('ankle nodes (right, left)', #ankleRight .. ', ' .. #ankleLeft)
end
""" % (v(axes["R"]), v(axes["L"]), PEDAL_TRAVEL["gas"], PEDAL_TRAVEL["brake"], FOOT_TIME, FOOT_EASE,
       DRIVER_SEEN))


def csp_tyre_wear(out, worn_skins):
    """extension/tyres.lua: a new tyre's red line and mould skin wear off over the first laps (CSP), the model's hidden
    copies of the tyre (build_kn5's tyre_wear, one per stage) shown in turn. The worn-tyre liveries are left alone."""
    with open(os.path.join(out, "extension", "ext_config.ini"), "a", encoding="utf-8", newline="\r\n") as f:
        f.write("\n[SCRIPT_1]\n; a new tyre's red line wears off over the first laps\nSCRIPT = tyres.lua\n")
    open(os.path.join(out, "extension", "tyres.lua"), "w", encoding="utf-8", newline="\n").write(
        """-- A new tyre's red line and mould skin wear off over the first laps.
-- AC's tyres keep the one texture all session (its wear only changes the grip), so the model carries a hidden copy of
-- each tyre per stage of wear (material tyre_wear_N, the last the used tyre), and this Custom Shaders Patch car script
-- shows the next one as the kart covers the distance. Each stage is an ordinary tyre of the model, which CSP makes
-- wet in the rain: changing the tyres' textures from here instead (setMaterialTexture) lost the wet look. Only LODs A
-- and B have the copies; the far ones keep the new tyre (material tyre_far). A tyre change (the tyres' virtual km
-- drop) starts them new again, as does a new session. The worn-tyre liveries are left alone.
local stageKm = { %s }
local wornSkins = { %s }
local tyres = { [0] = ac.findMeshes('material:tyre') }
for i = 1, #stageKm do tyres[i] = ac.findMeshes('material:tyre_wear_' .. i) end
local worn = wornSkins[ac.getCarSkinID(car.index) or ''] or false
local shown, startKm, lastKm, lastVirtualKm = 0, 0, 0, 0
for i = 1, #stageKm do tyres[i]:setVisible(false) end                   -- as the model has them, after a reload too
tyres[0]:setVisible(true)

-- the stage left is hidden only HIDE_AFTER s after the next one shows: a mesh shown for the first time can miss a frame
-- or two while its material gets ready, and hiding the old one at once left the wheel with no tyre for that frame
-- (seen once a lap, as the kart passed 0.5 km); the two are the same shape, so the overlap doesn't show
local HIDE_AFTER = 0.2
local leaving, leavingFor = nil, 0

local function show(stage)
  if stage == shown then return end
  tyres[stage]:setVisible(true)
  if leaving and leaving ~= stage then tyres[leaving]:setVisible(false) end
  leaving, leavingFor = shown, HIDE_AFTER
  shown = stage
end

function script.update(dt)
  if leaving then
    leavingFor = leavingFor - dt
    if leavingFor <= 0 then
      if leaving ~= shown then tyres[leaving]:setVisible(false) end
      leaving = nil
    end
  end
  if worn then return end
  local km, virtualKm = car.distanceDrivenSessionKm, car.wheels[0].tyreVirtualKM
  if km < lastKm then startKm = 0 end                                    -- a new session
  if virtualKm < lastVirtualKm - 0.01 then startKm = km end              -- new tyres
  lastKm, lastVirtualKm = km, virtualKm
  local stage = 0
  for i = 1, #stageKm do
    if km - startKm >= stageKm[i] then stage = i end
  end
  show(stage)
  ac.debug('tyre meshes (new, per stage)', tyres[0]:size() .. ', ' .. tyres[1]:size())
  ac.debug('tyre km since new', km - startKm)
  ac.debug('tyre wear stage', shown)
end
""" % (", ".join("%.2f" % k for k in TYRE_WEAR_KM),
       ", ".join("['%s'] = true" % s for s in sorted(worn_skins))))


def csp_ballast(out):
    """extension/ballast.lua: the setup's ballast blocks (the model's hidden ballast_kgNN_* meshes), the set for the kg the
    physics script reports (CSP)."""
    ext = os.path.join(out, "extension", "ext_config.ini")
    n = open(ext, encoding="utf-8").read().count("[SCRIPT_")
    with open(ext, "a", encoding="utf-8", newline="\r\n") as f:
        f.write("\n[SCRIPT_%d]\n; the setup's ballast blocks beside the seat\nSCRIPT = ballast.lua\n" % n)
    open(os.path.join(out, "extension", "ballast.lua"), "w", encoding="utf-8", newline="\n").write(
        """-- The setup's ballast blocks beside the seat.
-- The model carries each weight's blocks, hidden (ballast_kgNN_<colour>, NN the kg); the car physics script adds the
-- weight the setup asks for and puts its kg in its controller input 2, and this Custom Shaders Patch car script shows
-- that weight's blocks. Where the physics isn't there to ask (a replay, another driver's kart online) none show.
local sets = {}
for kg = 1, %d do
  sets[kg] = ac.findMeshes(string.format('ballast_kg%%02d_?', kg))
  sets[kg]:setVisible(false)                                            -- as the model has them, after a reload too
end
local shown = 0

function script.update(dt)
  local ph = ac.getCarPhysics(car.index)
  local kg = ph and math.floor(ph.scriptControllerInputs[2] + 0.5) or 0
  if not sets[kg] then kg = 0 end
  if kg == shown then return end
  if shown > 0 then sets[shown]:setVisible(false) end
  if kg > 0 then sets[kg]:setVisible(true) end
  shown = kg
  ac.debug('ballast kg shown', shown)
end
""" % BALLAST_MAX)


# the kart's own acceleration in a car script's update(dt): ax, ay, az (g; to its left, up, forward), from its velocity so
# it works in replays too. The script holds them and lastV (nil: start again)
LUA_ACCELERATION = """\
  local v, l, u = car.velocity, car.look, car.up
  if lastV then
    local dx, dy, dz = v.x - lastV.x, v.y - lastV.y, v.z - lastV.z
    if dx * dx + dy * dy + dz * dz < 100 then                           -- (not when it's put somewhere else)
      local k = (1 - math.exp(-dt * 40)) / (dt * 9.81)                  -- smoothed over 25 ms, in g
      local keep = math.exp(-dt * 40)
      -- the car's left: up x forward
      local sx, sy, sz = u.y * l.z - u.z * l.y, u.z * l.x - u.x * l.z, u.x * l.y - u.y * l.x
      ax = ax * keep + (dx * sx + dy * sy + dz * sz) * k
      ay = ay * keep + (dx * u.x + dy * u.y + dz * u.z) * k
      az = az * keep + (dx * l.x + dy * l.y + dz * l.z) * k
    end
  end
  lastV = lastV or vec3()
  lastV:set(v)
"""


# How each plastic shakes on its mounts (csp_plastics). hold: the point it turns about, in its box (0 to 1 across x to
# the left, y up, z forward); turn: how far it turns about x, y and z (rad for a push of 1 g on a 10 cm arm); lift: how
# far it goes up and down (m for 1 g); rate (Hz), damping (share of critical); most: its limits (rad, m); buzz: with the
# engine (rad). The nose is held in its middle, its wings free; each pod by its inner side; the rear cover by its front
# edge. The front panel (its figures in csp_plastics) has its foot over the nose's middle, and never goes into it.
PLASTICS = {
    "PART_NOSE": dict(hold=(0.5, 0.2, 0.7), turn=(0.0040, 0.0020, 0.0060), lift=0.0010, rate=11, damping=0.13,
                      most=(0.016, 0.0030), buzz=0.0012),
    "PART_POD_L": dict(hold=(0.0, 0.1, 0.5), turn=(0.0040, 0.0025, 0.0085), lift=0.0010, rate=13, damping=0.14,
                       most=(0.024, 0.0035), buzz=0.0012),
    "PART_POD_R": dict(hold=(1.0, 0.1, 0.5), turn=(0.0040, 0.0025, 0.0085), lift=0.0010, rate=12.4, damping=0.14,
                       most=(0.024, 0.0035), buzz=0.0012),
    "PART_REAR_COVER": dict(hold=(0.5, 0.3, 0.85), turn=(0.0055, 0.0020, 0.0032), lift=0.0010, rate=11.6, damping=0.13,
                            most=(0.014, 0.0030), buzz=0.0012),
}


def csp_plastics(out, nodes, baked, y_cog):
    """extension/plastics.lua: the plastics (PLASTICS and the front panel) shake a little on their mounts, the timing
    sensor on the front panel (kart_model._timing_sensor) a little more, its light blinking (CSP). Each moves whole: in
    BeamNG.drive they bend too. Without CSP all stay still, the light out."""
    ext = os.path.join(out, "extension", "ext_config.ini")
    n = open(ext, encoding="utf-8").read().count("[SCRIPT_")
    with open(ext, "a", encoding="utf-8", newline="\r\n") as f:
        f.write("\n[SCRIPT_%d]\n; the plastics and the timing sensor shake a little, the sensor's light blinks\n"
                "SCRIPT = plastics.lua\n" % n)
    v = lambda a: "vec3(%.5f, %.5f, %.5f)" % tuple(a)                     # noqa: E731
    row = ("  { node = '%s', x = %s, y = %s, z = %s,\n    pivot = %s, centre = %s, arm = %s, spin = %.3f,\n"
           "    turn = { %.4f, %.4f, %.4f }, lift = %.4f, rate = %.1f, damping = %.2f, most = %.3f, mostLift = %.4f, buzz = %.4f },")
    axes = np.eye(3)
    rows = []
    # the panel turns about its lower mount, the strap from the floor behind its neck (the parts' nodes are the kart's
    # frame moved to the centre of gravity, so a point of them is the kart's own)
    pivot = C @ np.array([0.0, float(warp_y(0.70)), 0.30])
    rows.append(row % ("PART_FRONT_PANEL", *map(v, axes), v(pivot), v((0, 0, 0)), v((-0.4, 1, -1)), 0,
                       0.010, 0, 0.010, 0, 9, 0.16, 0.030, 0, 0.0010))
    own = np.linalg.inv((C @ bb.node_world(nodes, "SENSOR")[:3, :3] @ C.T).T)     # the car's axes in the sensor's own
    rows.append(row % ("SENSOR", *map(v, axes @ own), v((0, 0, 0)), v((0, 0, 0)), v((-0.4, 1, -1)), 0,
                       0.022, 0, 0.022, 0, 13, 0.13, 0.075, 0, 0.0050))
    for part, p in PLASTICS.items():
        pts = [b.pos for b in baked if b.node == part and not b.optional]
        if not pts:
            continue
        pts = np.vstack(pts) @ C.T
        lo, hi = pts.min(0), pts.max(0)
        pivot, centre = lo + (hi - lo) * p["hold"], (lo + hi) / 2
        spin = ((hi - lo)[[0, 2]] ** 2).sum() / 12 / 0.1                  # (its own weight's hold-back, over the arm)
        rows.append(row % (SHAKEN.get(part, part), *map(v, axes), v(pivot), v(centre - (0, y_cog, 0)),
                           v((centre - pivot) / 0.1), spin, *p["turn"], p["lift"], p["rate"], p["damping"], *p["most"],
                           p["buzz"]))
    panel = np.vstack([b.pos for b in baked if b.node == "PART_FRONT_PANEL" and not b.optional]) @ C.T
    foot = panel[panel[:, 2] > panel[:, 2].max() - 0.04]
    rests = ", ".join(v((x, foot[:, 1].mean(), foot[:, 2].max())) for x in (foot[:, 0].min(), foot[:, 0].max()))
    open(os.path.join(out, "extension", "plastics.lua"), "w", encoding="utf-8", newline="\n").write(
        """-- The plastics (front panel, nose, side pods, rear cover) shake a little on their mounts as the kart brakes, corners,
-- hits bumps and buzzes with the engine; the timing sensor on the front panel a little more, its green light blinking
-- slowly.
-- Each is a stiff damped spring for every way it turns (about x: the car's left, y: up, z: forward) and for going up and
-- down, pushed the other way to the kart's acceleration where the part is. They are turned from their resting matrices,
-- kept from the first frame, as pedals.lua does.
local parts = {
%s
}
local FOOT = { %s }      -- the front panel's foot, its two front corners,
local OVER = 0.0025                      -- m: as far as it may come down towards the nose
local light = ac.findMeshes('material:sensor_led')
local EVERY, LIT = 1.6, 0.35             -- s: a blink each, and how long it is lit
local GLOW = rgb(%.2f, %.2f, %.2f)
local FAR = 40                           -- m from the camera: not worth moving
local lastV, lastW, clock, glowing = nil, nil, math.random() * 100, -1
local ax, ay, az = 0, 0, 0               -- the kart's acceleration (g): to its left, up, forward
local wx, wy, wz = 0, 0, 0               -- how its turning speeds up about the same axes (g per metre)
local colour = rgb()
local panel, nose
for i, p in ipairs(parts) do
  if p.node == 'PART_FRONT_PANEL' then panel = p elseif p.node == 'SHAKE_NOSE' then nose = p end
  p.at, p.speed, p.push, p.phase, p.nodes, p.rest = { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, i * 1.7, {}, {}
  local found = ac.findNodes('?' .. p.node)
  for k = 1, #found do                   -- one in each level of detail
    p.nodes[k] = found:at(k):getTransformationRaw()
    p.rest[k] = p.nodes[k]:clone()
  end
  p.toPivot, p.fromPivot = mat4x4.translation(vec3(-p.pivot.x, -p.pivot.y, -p.pivot.z)), vec3()
end

-- a push that gives less and less the harder it is
local function soft(f) return f / (1 + math.abs(f) / 2.5) end

local function swing(p, dt)
  local steps = math.ceil(dt / 0.002)
  local h, w = dt / steps, p.rate * 2 * math.pi
  for i = 1, 4 do
    local to, most, at, speed = p.push[i], i < 4 and p.most or p.mostLift, p.at[i], p.speed[i]
    if most > 0 then
      for _ = 1, steps do
        speed = speed + (w * w * (to - at) - 2 * p.damping * w * speed) * h
        at = at + speed * h
        if math.abs(at) > most then at, speed = at > 0 and most or -most, 0 end
      end
      p.at[i], p.speed[i] = at, speed
    end
  end
end

-- the front panel's foot comes to rest on the nose instead of going into it
local function rest_foot()
  for _, c in ipairs(FOOT) do
    local nx, nz = c.x - nose.pivot.x, c.z - nose.pivot.z
    local up = nose.at[3] * nx - nose.at[1] * nz + nose.at[4]                          -- the nose under it
    local most = (panel.at[3] * (c.x - panel.pivot.x) - up + OVER) / (c.z - panel.pivot.z)
    if panel.at[1] > most then
      panel.at[1], panel.speed[1] = most, math.min(panel.speed[1], 0)
    end
  end
end

function script.update(dt)
  if dt <= 0 then return end
  clock = clock + dt
  -- the light: a quick rise, a softer fall, off in between
  local t = clock %% EVERY
  local lit = math.min(1, t / 0.03) * math.max(0, math.min(1, (LIT - t) / 0.08))
  if lit ~= glowing then
    glowing = lit
    light:setMaterialProperty('ksEmissive', colour:setScaled(GLOW, lit * 25))
  end
  if car.distanceToCamera > FAR then lastV, lastW = nil, nil return end
  dt = math.min(dt, 0.05)
%s  local w = car.angularVelocity
  if lastW then
    local dx, dy, dz = w.x - lastW.x, w.y - lastW.y, w.z - lastW.z
    local k, keep = (1 - math.exp(-dt * 40)) / (dt * 9.81), math.exp(-dt * 40)
    local sx, sy, sz = u.y * l.z - u.z * l.y, u.z * l.x - u.x * l.z, u.x * l.y - u.y * l.x
    wx = wx * keep + (dx * sx + dy * sy + dz * sz) * k
    wy = wy * keep + (dx * u.x + dy * u.y + dz * u.z) * k
    wz = wz * keep + (dx * l.x + dy * l.y + dz * l.z) * k
  end
  lastW = lastW or vec3()
  lastW:set(w)
  local buzz = car.rpm > 300 and 0.5 + 0.5 * car.gas or 0
  for _, p in ipairs(parts) do
    -- the push on it: the other way to its own middle's acceleration
    local c, a = p.centre, p.arm
    local fx, fy, fz = -ax - (wy * c.z - wz * c.y), -ay - (wz * c.x - wx * c.z), -az - (wx * c.y - wy * c.x)
    p.push[1] = p.turn[1] * soft(a.y * fz - a.z * fy - p.spin * wx)
    p.push[2] = p.turn[2] * soft(a.z * fx - a.x * fz - p.spin * wy)
    p.push[3] = p.turn[3] * soft(a.x * fy - a.y * fx - p.spin * wz)
    p.push[4] = p.lift * soft(fy)
    swing(p, dt)
  end
  if panel and nose then rest_foot() end
  for _, p in ipairs(parts) do
    local s1, s2 = math.sin(clock * 91 + p.phase) * buzz * p.buzz, math.sin(clock * 73 + p.phase * 2) * buzz * p.buzz
    local turn = mat4x4.rotation(p.at[1] + s1, p.x)
    if p.turn[2] > 0 then turn = turn:mul(mat4x4.rotation(p.at[2], p.y)) end
    turn = turn:mul(mat4x4.rotation(p.at[3] + s2, p.z))
    p.fromPivot:set(p.pivot)
    p.fromPivot.y = p.pivot.y + p.at[4]
    turn = p.toPivot:mul(turn):mul(mat4x4.translation(p.fromPivot))
    for k = 1, #p.nodes do p.nodes[k]:set(turn:mul(p.rest[k])) end
    ac.debug(p.node .. ': turned (deg), up (mm)', string.format('%%.2f, %%.2f, %%.2f, %%.1f', math.deg(p.at[1]),
      math.deg(p.at[2]), math.deg(p.at[3]), p.at[4] * 1000))
  end
end
""" % ("\n".join(rows), rests, *MATERIALS["sensor_led"]["glow"], LUA_ACCELERATION))


def csp_christmas_hat(out, nodes):
    """extension/christmas_hat.lua: the hat on the engine's air box swings (kart_model._christmas_hat: HAT_1.. are its
    joints, each hung on the one before) (CSP). Without CSP it stays drooped, as modelled."""
    ext = os.path.join(out, "extension", "ext_config.ini")
    n = open(ext, encoding="utf-8").read().count("[SCRIPT_")
    with open(ext, "a", encoding="utf-8", newline="\r\n") as f:
        f.write("\n[SCRIPT_%d]\n; the Christmas hat on the engine's air box swings\nSCRIPT = christmas_hat.lua\n" % n)
    joints = sorted(name for name in nodes if name.startswith("HAT_"))
    v = lambda a: "vec3(%.5f, %.5f, %.5f)" % tuple(a)                     # noqa: E731
    rows = []
    for name in joints:
        rot = (C @ bb.node_world(nodes, name)[:3, :3] @ C.T).T            # rows: the joint's own axes, in the car's
        inv = np.linalg.inv(rot)
        rows.append("  { node = ac.findNodes('?%s'), x = %s, z = %s }," % (name, v(np.array([1.0, 0, 0]) @ inv),
                                                                           v(np.array([0, 0, 1.0]) @ inv)))
    open(os.path.join(out, "extension", "christmas_hat.lua"), "w", encoding="utf-8", newline="\n").write(
        """-- The Christmas hat on the engine's air box: it swings as the kart brakes, corners and hits bumps, lies back in the
-- wind and shakes with the engine.
-- Each joint is a damped spring in two directions, forward/back and sideways, pushed by the kart's own acceleration
-- (from its velocity, so it swings in replays too) and by the wind. The further up the hat, the softer; each joint is
-- also dragged by the one below it, so the bobble whips. A joint is turned about the car's axes (x, z: those axes in
-- the joint's own) from its resting matrix, kept from the first frame, as pedals.lua does.
local joints = {
%s
}
local SWING = { 0.26, 0.34, 0.44 }       -- how far each joint gives (rad for a push of 1 g)
local RATE = { 2.3, 2.9, 3.7 }           -- how fast it swings (Hz)
local DAMPING, WHIP, MOST = 0.17, 0.35, 0.95
local FAR = 50                           -- m from the camera: not worth moving
local lastV, up, clock = nil, 0, math.random() * 100
local ax, ay, az = 0, 0, 0               -- the kart's acceleration (g): to its left, up, forward
for i, j in ipairs(joints) do j.a, j.b, j.va, j.vb = 0, 0, 0, 0 end

-- a push that gives less and less the harder it is
local function soft(f) return f / (1 + math.abs(f) / 1.6) end

function script.update(dt)
  if dt <= 0 then return end
  if car.distanceToCamera > FAR then lastV = nil return end
  ac.boostFrameRate()
  dt = math.min(dt, 0.05)
  clock = clock + dt
%s  local speed = car.speedKmh / 3.6
  local wind = math.min(1.1, (speed / 24) ^ 2)
  local flutter = wind * (math.sin(clock * 23) + math.sin(clock * 37.3 + 1) + math.sin(clock * 61.7 + 2)) * 0.16
  local shake = car.rpm > 300 and 0.10 * math.sin(clock * 78) * (0.4 + car.gas) or 0
  -- pushed the other way to the kart's acceleration; a bump throws it down the way it droops (back and to the right)
  local forward = soft(-az - 0.7 * ay) - wind + shake
  local left = soft(-ax - 0.5 * ay) + flutter
  local steps = math.ceil(dt / 0.005)
  local h = dt / steps
  for _ = 1, steps do
    local pa, pb = 0, 0
    for i, j in ipairs(joints) do
      local w = RATE[i] * 2 * math.pi
      -- a: about the car's x, positive forward; b: about its z, positive to the right
      local da = w * w * (SWING[i] * forward - j.a) - 2 * DAMPING * w * j.va - WHIP * pa
      local db = w * w * (-SWING[i] * left - j.b) - 2 * DAMPING * w * j.vb - WHIP * pb
      j.va, j.vb = j.va + da * h, j.vb + db * h
      j.a, j.b = j.a + j.va * h, j.b + j.vb * h
      if math.abs(j.a) > MOST then j.a, j.va = j.a > 0 and MOST or -MOST, 0 end
      if math.abs(j.b) > MOST then j.b, j.vb = j.b > 0 and MOST or -MOST, 0 end
      pa, pb = da, db
    end
  end
  for i, j in ipairs(joints) do
    if #j.node > 0 then
      local m = j.node:getTransformationRaw()
      if not j.rest then j.rest = m:clone() end
      m:set(mat4x4.rotation(j.a, j.x):mul(mat4x4.rotation(j.b, j.z)):mul(j.rest))
    end
  end
  ac.debug('hat: push forward, left (g)', string.format('%%.2f, %%.2f', forward, left))
end
""" % ("\n".join(rows), LUA_ACCELERATION))


def shadow_png(path, w, h, blur):
    img = Image.new("L", (128, 128), 255)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([64 - w, 64 - h, 64 + w, 64 + h], radius=min(w, h) // 2, fill=40)
    img = img.filter(ImageFilter.GaussianBlur(blur))
    Image.merge("RGBA", (img, img, img, Image.new("L", img.size, 255))).convert("RGB").save(path)


def sfx(car_id, car, out):
    """Re-use the old mod's FMOD bank (4-stroke 390 / 2-stroke 125) under our car id."""
    src = "gokart390" if family(car["variant"]) == "rental" else "gokart125"
    sdir = os.path.join(REF, src, "sfx")
    if not os.path.isdir(sdir):
        return False
    os.makedirs(os.path.join(out, "sfx"), exist_ok=True)
    shutil.copy(os.path.join(sdir, src + ".bank"), os.path.join(out, "sfx", car_id + ".bank"))
    guids = open(os.path.join(sdir, "GUIDs.txt"), encoding="latin-1").read()
    guids = guids.replace("event:/cars/%s/" % src, "event:/cars/%s/" % car_id)
    guids = guids.replace("bank:/%s" % src, "bank:/%s" % car_id)       # (CSP: "bank ... is not registered in GUIDs")
    # The kart is open: the onboard camera hears what the outside cameras hear. Each *_int event path (engine, gear,
    # skid) points at its *_ext event's GUID, so AC plays the exterior sound in the cockpit too; CSP's [AUDIO_VOLUME]
    # (ext_config.ini) lifts the engine there, the driver sitting right beside it.
    lines = guids.splitlines()
    ext = {}
    for line in lines:
        p = line.split()
        if len(p) == 2 and p[1].endswith("_ext"):
            ext[p[1][:-4]] = p[0]
    out_lines = []
    for line in lines:
        p = line.split()
        if len(p) == 2 and p[1].endswith("_int") and p[1][:-4] in ext:
            line = "%s %s" % (ext[p[1][:-4]], p[1])
        out_lines.append(line)
    open(os.path.join(out, "sfx", "GUIDs.txt"), "w", encoding="latin-1").write("\n".join(out_lines) + "\n")
    return True


def export(car_id, out_root):
    car = AC_CARS[car_id]
    hat = car.get("christmas_hat", False)
    src = os.path.join(ROOT, "source", car["source"], car["source"] + ".blend")
    bb.open_source(src)
    nodes, baked = bb.collect(optional=True, hat=hat)
    hp = hardpoints(nodes, [b for b in baked if not b.optional])
    hp["ballast"] = ballast_points(nodes, baked)
    out = os.path.join(out_root, car_id)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "data"))
    # driver posture + steering animation: AC's own driver seated in this kart, on its pedals and wheel
    os.makedirs(os.path.join(out, "animations"))
    sw_parts = [b for b in baked if b.node == "STEER_HR"]
    sw_w = bb.node_world(nodes, "STEER_HR")
    sw_pts = np.vstack([b.pos @ sw_w[:3, :3].T + sw_w[:3, 3] for b in sw_parts])
    fit = driver_posture(hp, sw_pts, os.path.join(out, "driver_base_pos.knh"),
                         os.path.join(out, "animations", "steer.ksanim"), cog_y(car, hp), car["steer_lock"])
    print("  driver posture: hands short %.1f mm, heels short %s mm, knees %s deg, wrists %s deg, grip tilt %s deg" % (
        fit["hand_short_mm"], fit["heel_short_mm"], fit["knee_deg"], fit["wrist_bend_deg"], fit["tilt_deg"]))
    csp_pedals(out, os.path.join(out, "driver_base_pos.knh"))
    files, y_cog = data_files(car_id, car, hp)
    for name, text in files.items():
        open(os.path.join(out, "data", name), "w", encoding="utf-8", newline="\r\n").write(text)

    tex_dir = os.path.join(ROOT, "source", car["source"], "textures")
    wear_paths = [os.path.join(tex_dir, fn) for fn in ("tyre.png", "tyre_used.png", "tyre_rough.png")]
    wear = tyre_wear_stages(*wear_paths)[1:] if all(os.path.exists(p) for p in wear_paths) else None
    k = build_kn5(nodes, baked, y_cog, tex_dir, car_id, tyre_wear=wear)
    tris, lods = [sum(len(b.tris) for b in baked)], []
    for suffix, _, _, reduction in AC_LODS[1:]:
        near = suffix in TYRE_WEAR_LODS
        _, lod_baked = bb.collect(reduction, optional=near, hat=hat)        # the ballast too, near (kept apart, by name)
        lod_baked = merge_baked([b for b in lod_baked if not b.optional]) + [b for b in lod_baked if b.optional]
        lod = build_kn5(nodes, lod_baked, y_cog, tex_dir, car_id + suffix,
                        tyre_wear=wear if near else None, far_tyres=bool(wear) and not near)
        for n, _, _ in kn5.walk(lod.root):          # away from the cockpit AC turns the low-detail wheel
            if n.name == "STEER_HR":
                n.name = "STEER_LR"
        lods.append((suffix, lod))
        tris.append(sum(len(b.tris) for b in lod_baked))
    cockpit_nodes(k, lods[0][1])
    kn5.write(k, os.path.join(out, car_id + ".kn5"))
    # the LODs carry no textures of their own, as Kunos' don't: AC takes them from the main model by name
    main_tex = {name for name, _ in k.textures}
    for suffix, lod in lods:
        lod.textures = [t for t in lod.textures if t[0] not in main_tex]
        kn5.write(lod, os.path.join(out, car_id + suffix + ".kn5"))
    print("  LODs: %s triangles" % " / ".join(str(t) for t in tris))
    kn5.write(build_collider(hp, y_cog, family(car["variant"]) == "rental"), os.path.join(out, "collider.kn5"))

    has_sfx = sfx(car_id, car, out)

    # shadows
    _lo, _hi = hp["bbox"]
    shadow_png(os.path.join(out, "body_shadow.png"), 40, 52, 8)
    for i in range(4):
        shadow_png(os.path.join(out, "tyre_%d_shadow.png" % i), 34, 48, 6)

    # skins
    skins_src = skins_dir(car["variant"])            # painted by tools/paint_skins.py (build/skins/<variant>)
    skins = car.get("skins") or built_skins(os.listdir(skins_src))
    if wear:
        csp_tyre_wear(out, [s for s in skins if os.path.exists(os.path.join(skins_src, s, "tyre.png"))])
    if hp["ballast"]:
        csp_ballast(out)
    if "SENSOR" in nodes:
        csp_plastics(out, nodes, baked, y_cog)
    if "HAT_1" in nodes:
        csp_christmas_hat(out, nodes)
    for skin in skins:
        sd = os.path.join(out, "skins", skin)
        os.makedirs(sd)
        shutil.copy(os.path.join(skins_src, skin, "body_livery.png"), sd)
        if os.path.exists(os.path.join(skins_src, skin, "tyre.png")):      # worn-tyre liveries
            worn_tyre = os.path.join(skins_src, skin, "tyre.png")
            still, spun = tyre_colour(worn_tyre, used_rough(worn_tyre, os.path.join(tex_dir, "tyre_rough.png")))
            for fn, data in (("tyre.png", still), ("tyre_blur.png", spun)):
                with open(os.path.join(sd, fn), "wb") as f:
                    f.write(data)
        num = skin.split("_")[0].lstrip("0") or "0"
        json.dump(dict(skinname=skin.replace("_", " ").title(), drivername="", country="Brazil",
                       team="Techspeed", number=int(num), priority=1),
                  open(os.path.join(sd, "ui_skin.json"), "w", encoding="utf-8"), indent=2)
        prev = os.path.join(skins_src, skin, "preview_hat.jpg" if hat else "preview_ac.jpg")
        if os.path.exists(prev):
            shutil.copy(prev, os.path.join(sd, "preview.jpg"))
        # the skin's icon in AC's selector: the front panel's number plate (it was cut from the side pods' print,
        # all black on the v1, which has none)
        livery = Image.open(os.path.join(skins_src, skin, "body_livery.png")).convert("RGB")
        u0, v0, u1, v1 = ATLAS["panel"]
        n = livery.size[0]
        cx, cy, half = (u0 + u1) / 2 * n, (1 - (v0 + 0.77 * (v1 - v0))) * n, 0.13 * n
        livery.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).resize((64, 64), Image.LANCZOS).save(
            os.path.join(sd, "livery.png"))

    # ui
    os.makedirs(os.path.join(out, "ui"))
    tq = [[str(r), "%.1f" % t] for r, t in car["torque"]]
    pw = [[str(r), "%.1f" % (t * r * 2 * math.pi / 60 / 745.7)] for r, t in car["torque"]]
    # in AC it is the Techspeed Rental, never "a kart" (the name, description and tags say only what it is called)
    desc = ("%s (%s, %s), as run at Velopark. Built from photos of the real ones; physics adapted from the GoKart 0.5c "
            "mod and Honda data." % (car["name"], car["engine"], car["bhp"]))
    json.dump(dict(name=car["name"], brand="Techspeed", description=desc, tags=["rwd", "techspeed", car["variant"]],
                   **{"class": "race" if car["variant"] == "racing" else "street"},
                   specs=dict(bhp=car["bhp"], torque="%dNm" % max(t for _, t in car["torque"]), weight="%dkg*" % car["mass"],
                              topspeed=car["top_kmh"] + "km/h", acceleration="-", pwratio="-"),
                   torqueCurve=tq, powerCurve=pw, country="Brazil", author="", version="1.0", year=2026),
              open(os.path.join(out, "ui", "ui_car.json"), "w", encoding="utf-8"), indent=2)
    # the brand's badge in AC's and Content Manager's car lists: Techspeed's red T (the site's favicon), see-through
    badge = techspeed_brand.t_logo(128, margin=0.06)
    badge.save(os.path.join(out, "ui", "badge.png"))
    badge.save(os.path.join(out, "logo.png"))
    print("AC: wrote", out, "(sfx reused)" if has_sfx else "(no sfx)")
    return out


if __name__ == "__main__":
    out_root = os.path.join(ROOT, "build", "ac", "content", "cars")
    if not sys.argv[1:] and os.path.isdir(out_root):
        for old in os.listdir(out_root):          # drop cars no longer built (the parked racing kart)
            if old not in AC_CARS:
                shutil.rmtree(os.path.join(out_root, old))
    for cid in (sys.argv[1:] or list(AC_CARS)):
        export(cid, out_root)
