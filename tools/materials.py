"""Material table shared by the Blender preview, AC and BeamNG exporters.

texture: file name in the generated textures folder (None = flat colour).
skinnable: texture is overridden per skin (AC skins/<skin>/, BeamNG skin materials).
"""

MATERIALS = {
    # bodywork with the livery atlas
    "body_livery":      dict(color=(1, 1, 1), metal=0.0, rough=0.25, texture="body_livery.png", skinnable=True),
    "black_plastic":    dict(color=(0.025, 0.025, 0.028), metal=0.0, rough=0.55),
    "seat":             dict(color=(0.02, 0.02, 0.022), metal=0.0, rough=0.2),
    "fuel_hose":        dict(color=(0.80, 0.82, 0.78), metal=0.0, rough=0.15),   # clear fuel line
    "fuel_hose_yellow": dict(color=(0.80, 0.70, 0.20), metal=0.0, rough=0.2),    # aged fuel lines on the engine
    "clear_plastic":    dict(color=(0.88, 0.91, 0.93), metal=0.0, rough=0.04, alpha=0.18),   # clear polycarbonate
    "tank_plastic":     dict(color=(0.85, 0.86, 0.84), metal=0.0, rough=0.45),
    "carbon":           dict(color=(1, 1, 1), metal=0.0, rough=0.2, texture="carbon.png"),
    # frame
    "chassis_gunmetal": dict(color=(0.16, 0.165, 0.17), metal=0.6, rough=0.45),
    # the protector's pipes (and the seat's and pedals' frames): metallic black powder coat (as plain black paint they
    # read grey in game, the user). In AC sharp sun glints but little of the sky (ac_fresnel: fresnelC, fresnelMaxLevel,
    # as Kunos' black metal): at 0.10 / 0.20 the sky washed them grey beside the frame, the user
    "protector":        dict(color=(0.02, 0.02, 0.022), metal=0.5, rough=0.35, ac_fresnel=(0.02, 0.08)),
    # the rental's frame and the tubes of its tie rods: the same metallic black (steering-pedals-front-axle.jpg). As
    # plain paint (metal 0.2) the sun washed the frame grey in the front wheel camera, the user
    "chassis_black":    dict(color=(0.02, 0.02, 0.022), metal=0.5, rough=0.35, ac_fresnel=(0.02, 0.08)),
    # metal parts
    "steel":            dict(color=(0.75, 0.75, 0.76), metal=1.0, rough=0.18),
    # the bolts, nuts and studs: a darker, duller steel than the polished wheels (the user: they read chromed)
    "bolt_steel":       dict(color=(0.40, 0.40, 0.42), metal=0.9, rough=0.40),
    "aluminium":        dict(color=(0.80, 0.80, 0.82), metal=1.0, rough=0.3),
    "black_anodized":   dict(color=(0.03, 0.03, 0.035), metal=0.8, rough=0.35),
    "brake_disc":       dict(color=(0.12, 0.12, 0.12), metal=0.9, rough=0.4),
    "caliper":          dict(color=(0.02, 0.02, 0.02), metal=0.5, rough=0.3),
    "sprocket":         dict(color=(0.80, 0.58, 0.18), metal=1.0, rough=0.3),
    "chain":            dict(color=(0.30, 0.28, 0.25), metal=1.0, rough=0.5),
    "exhaust":          dict(color=(0.78, 0.78, 0.76), metal=1.0, rough=0.35),
    "chrome":           dict(color=(0.95, 0.95, 0.96), metal=0.8, rough=0.15),   # the twin exhaust tips (some diffuse: full
                                                                                 # metal showed only the dark cover round them)
    # wheels
    # moulded rubber: satin sidewalls, matte tread, raised lettering (textures.tyre and its surface maps); in AC the
    # game's tyre shader (ac_tyre; ac_shine: ksSpecular, ksSpecularEXP, fresnelMaxLevel), the only one CSP knows tyres by;
    # ac_light: ksAmbient, ksDiffuse, as Kunos' tyres have them (at 0.45 / 0.55 the black rubber read grey, the user)
    "tyre":             dict(color=(1, 1, 1), metal=0.0, rough=0.8, texture="tyre.png",
                             rough_map="tyre_rough.png", normal_map="tyre_nrm.png", ac_tyre=True,
                             ac_shine=(0.25, 20.0, 0.025), ac_light=(0.30, 0.35)),
    "rim_black":        dict(color=(0.03, 0.03, 0.035), metal=0.7, rough=0.35),
    "rim_alu":          dict(color=(0.86, 0.86, 0.88), metal=0.7, rough=0.32),   # satin polished aluminium: a mirror
                                                                                 # face only showed the dark protector
    # steering wheel
    "grip_black":       dict(color=(0.03, 0.03, 0.03), metal=0.0, rough=0.9),
    # the rental steering wheel's grip (515417588): pebbled rubber on the sides, matte carbon twill top and bottom,
    # both tiled in metres along the rim (kart_model._sw_grip_uv)
    # (their roughness, normal and AC maps beside them: textures._surface_maps)
    "grip_dimple":      dict(color=(1, 1, 1), metal=0.0, rough=0.7, texture="grip_dimple.png",
                             rough_map="grip_dimple_rough.png", normal_map="grip_dimple_nrm.png",
                             ac_maps="grip_dimple_maps.png"),
    "grip_carbon":      dict(color=(1, 1, 1), metal=0.0, rough=0.45, texture="grip_carbon.png",
                             rough_map="grip_carbon_rough.png", normal_map="grip_carbon_nrm.png",
                             ac_maps="grip_carbon_maps.png"),
    "grip_red":         dict(color=(0.65, 0.03, 0.03), metal=0.0, rough=0.8),
    "pedal_plate":      dict(color=(1, 1, 1), metal=0.3, rough=0.5, texture="pedal_plate.png"),
    "logo_badge":       dict(color=(1, 1, 1), metal=0.0, rough=0.3, texture="logo_badge.png"),
    # engines
    "engine_alu":       dict(color=(0.62, 0.63, 0.64), metal=0.9, rough=0.45),
    "engine_black":     dict(color=(0.05, 0.05, 0.05), metal=0.5, rough=0.5),
    "recoil_cover":     dict(color=(1, 1, 1), metal=0.0, rough=0.3, texture="recoil_cover.png"),
    "engine_red":       dict(color=(0.75, 0.02, 0.03), metal=0.0, rough=0.3),
    "air_filter":       dict(color=(0.03, 0.30, 0.18), metal=0.0, rough=0.9),   # green cone filter
    "oil_cap":          dict(color=(0.95, 0.72, 0.05), metal=0.0, rough=0.4),    # yellow oil filler caps
    # the setup's ballast blocks (kart_model.BALLAST_BLOCKS): painted steel, one colour per weight
    "ballast_white":    dict(color=(0.86, 0.87, 0.85), metal=0.0, rough=0.45),
    "ballast_yellow":   dict(color=(0.93, 0.70, 0.04), metal=0.0, rough=0.45),
    "ballast_red":      dict(color=(0.70, 0.03, 0.03), metal=0.0, rough=0.45),
    "ballast_black":    dict(color=(0.03, 0.03, 0.03), metal=0.0, rough=0.45),
    # the timing sensor on the front panel (kart_model._timing_sensor): its box, and its light, unlit here
    # (glow: its colour when lit; export_ac.csp_plastics and export_beamng.SENSOR_LUA blink it)
    "sensor_case":      dict(color=(0.055, 0.055, 0.058), metal=0.0, rough=0.55),
    "sensor_led":       dict(color=(0.02, 0.16, 0.04), metal=0.0, rough=0.25, glow=(0.05, 1.0, 0.15)),
    # the Christmas hat on the engine's air box (kart_model._christmas_hat): red felt, white fur
    "hat_felt":         dict(color=(0.46, 0.010, 0.015), metal=0.0, rough=0.95),
    "hat_fur":          dict(color=(0.78, 0.78, 0.76), metal=0.0, rough=1.0),
    "floor_alu":       dict(color=(0.74, 0.75, 0.77), metal=1.0, rough=0.38),   # plain bolted floor plate
    "floor_tread":      dict(color=(1, 1, 1), metal=0.4, rough=0.35, texture="tread_plate.png"),
    "radiator":         dict(color=(1, 1, 1), metal=0.6, rough=0.5, texture="radiator.png"),
    "radiator_shroud":  dict(color=(1, 1, 1), metal=0.0, rough=0.3, texture="radiator_shroud.png"),
}
