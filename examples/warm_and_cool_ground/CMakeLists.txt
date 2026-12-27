# A heat flux map (HEAT_MAP): a warm and a cool field side by side under a convective boundary layer
add_fluidx3d_example(NAME warm_and_cool_ground
    EXTENSIONS VOLUME_FORCE TEMPERATURE SUBGRID THERMAL_DIFFUSIVITY_FIX LEVEL_FORCING SCALAR_FV HEAT_MAP
)
