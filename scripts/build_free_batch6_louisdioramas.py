#!/usr/bin/env python3
"""
Build full-scale canonical CFD-ready STLs (meters, +X nose->tail, Y centered, Z=0 ground)
for all 41 verified Batch 6 Louisdioramas community vehicles from /tmp/batch6_ext/.

Each model was pre-inspected visually (preqa_page1..4.png + spot_check.png) for exact
nose orientation, up-axis, wheel-arch positions, multi-part assembly, and integrated wheels.

Outputs:
  - /srv/cfd/library/<vid>/<vid>_base.stl + part_transform.json
  - Registers all 41 base vehicles in /srv/cfd/cfd_studio.db
  - Writes /tmp/batch6_qa/batch6_manifest.json (exact dimensions & axle locations)
  - Renders 4 post-assembly 3-view QA sheets (/tmp/batch6_qa/qa_page1..4.png)
"""
from __future__ import annotations

import glob
import json
import math
import os
import sqlite3
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh

RAW_ROOT = Path("/tmp/batch6_ext")
LIB_ROOT = Path("/srv/cfd/library")
DB_PATH = Path("/srv/cfd/cfd_studio.db")
QA_DIR = Path("/tmp/batch6_qa")
QA_DIR.mkdir(parents=True, exist_ok=True)


# Complete visually-verified Batch 6 vehicle manifest (41 unique Louisdioramas models).
# Fields:
#   vid, name, short_name, make, vehicle_type, folder_prefix,
#   len_axis ('x'|'y'|'z'), up_axis ('z'|'y'), flip (bool: True if raw max is nose),
#   L_m (factory length m), wheel_od_m (tire OD m, or 0 if wheels integrated),
#   axles: list of (x_frac_from_nose, 'pair'|'center'),
#   ground_clear_m: body bottom height above road (ignored if wheels integrated),
#   track_frac: wheel outer-center Y half-track fraction of body half-width (default 0.80),
#   curb_lbs, ref_mpg, subtitle, era
BATCH6_SPECS = [
    # --- COMMERCIAL / FIRE ---
    dict(
        vid="american_lafrance_1941",
        name="1941 American LaFrance Series 600 Fire Truck",
        short_name="1941 American LaFrance Fire Truck",
        make="American LaFrance", vehicle_type="commercial",
        folder_prefix="american-lafrance-series-600",
        len_axis="y", up_axis="z", flip=False,
        L_m=7.60, wheel_od_m=0.92, axles=[(0.155, "pair"), (0.735, "pair")],
        ground_clear_m=0.30, track_frac=0.82,
        curb_lbs=14500, ref_mpg=6.0,
        subtitle="Series 600 V12 Pumper · Classic Open-Cab Fire Engine",
        era="Pre-War Commercial Fire Apparatus",
    ),
    # --- RACE, CONCEPT & LAND SPEED ---
    dict(
        vid="ferrari_512s_modulo_1970",
        name="1970 Ferrari 512 S Modulo (Pininfarina)",
        short_name="1970 Ferrari 512 S Modulo",
        make="Ferrari", vehicle_type="race_concept",
        folder_prefix="ferrari-512s-modulo",
        len_axis="x", up_axis="z", flip=False,
        L_m=4.480, wheel_od_m=0.64, axles=[(0.220, "pair"), (0.760, "pair")],
        ground_clear_m=0.06, track_frac=0.80,
        curb_lbs=1984, ref_mpg=10.0,
        subtitle="Pininfarina Wedge Concept · 5.0L V12 Canopy-Entry Prototype",
        era="1970 Italian Wedge Concept",
    ),
    dict(
        vid="gm_firebird_i_1954",
        name="1954 GM Firebird I (XP-21 Turbine Concept)",
        short_name="1954 GM Firebird I Concept",
        make="GM Concept", vehicle_type="race_concept",
        folder_prefix="gm-firebird-i-concept",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.66, wheel_od_m=0.65, axles=[(0.245, "pair"), (0.725, "pair")],
        ground_clear_m=0.14, track_frac=0.72,
        curb_lbs=2500, ref_mpg=8.0,
        subtitle="XP-21 Whirlfire Gas-Turbine · Jet-Fighter Fuselage Concept",
        era="1950s Jet-Age Turbine Concept",
    ),
    dict(
        vid="packard_predictor_1956",
        name="1956 Packard Predictor Concept",
        short_name="1956 Packard Predictor",
        make="Packard", vehicle_type="race_concept",
        folder_prefix="packard-predictor-concept",
        len_axis="x", up_axis="z", flip=True,
        L_m=5.54, wheel_od_m=0.72, axles=[(0.195, "pair"), (0.755, "pair")],
        ground_clear_m=0.16, track_frac=0.82,
        curb_lbs=4450, ref_mpg=13.0,
        subtitle="Ghia Show Car · Retractable Roof & Cantilevered Jet-Fins",
        era="1950s American Concept Car",
    ),
    # --- VANS, BUSES & CAMPERS ---
    dict(
        vid="executive_flagship_1952",
        name="1952 Executive Flagship Camper Truck (Tractor + Trailer)",
        short_name="1952 Executive Flagship Camper",
        make="Executive", vehicle_type="vans",
        folder_prefix="executive-flagship-camper-truck",
        len_axis="x", up_axis="z", flip=False,
        L_m=16.80, wheel_od_m=0.95, axles=[(0.145, "pair"), (0.440, "pair"), (0.875, "pair")],
        ground_clear_m=0.28, track_frac=0.84,
        curb_lbs=22000, ref_mpg=6.5,
        subtitle="Articulated Streamlined Tractor + Fifth-Wheel Land Yacht Camper",
        era="1950s Articulated Land Yacht",
    ),
    dict(
        vid="holiday_house_camper_1961",
        name="1961 Holiday House Geographic Travel Trailer",
        short_name="1961 Holiday House Camper",
        make="Holiday House", vehicle_type="vans",
        folder_prefix="holiday-house-geographic-camper",
        len_axis="x", up_axis="z", flip=True,
        L_m=6.70, wheel_od_m=0.68, axles=[(0.635, "pair")],
        ground_clear_m=0.18, track_frac=0.84,
        curb_lbs=3800, ref_mpg=12.0,
        subtitle="Chuck Pelly Mid-Century Modern Aluminum Travel Trailer",
        era="1960s Mid-Century Travel Trailer",
    ),
    dict(
        vid="mercedes_o321h_bus_1954",
        name="1954 Mercedes-Benz O 321 H Coach Bus",
        short_name="1954 Mercedes-Benz O 321 H Bus",
        make="Mercedes-Benz", vehicle_type="vans",
        folder_prefix="mercedes-benz-o321h-bus",
        len_axis="y", up_axis="z", flip=False,
        L_m=9.23, wheel_od_m=0.96, axles=[(0.235, "pair"), (0.765, "pair")],
        ground_clear_m=0.26, track_frac=0.84,
        curb_lbs=14200, ref_mpg=10.5,
        subtitle="Rear-Engine Semi-Integral Touring Coach · Iconic Rounded Bus",
        era="1950s European Touring Coach",
    ),
    dict(
        vid="vw_samba_t1_1959",
        name="1959 Volkswagen Type 2 T1 Samba Bus",
        short_name="1959 VW Type 2 T1 Samba Bus",
        make="Volkswagen", vehicle_type="vans",
        folder_prefix="vw-combi-t1-split-samba-bus",
        len_axis="x", up_axis="z", flip=False,
        L_m=4.28, wheel_od_m=0.64, axles=[(0.220, "pair"), (0.785, "pair")],
        ground_clear_m=0.22, track_frac=0.80,
        curb_lbs=2450, ref_mpg=21.0,
        subtitle="Split-Window 23-Window Deluxe Microbus · Air-Cooled Icon",
        era="1950s Split-Window Microbus",
    ),
    # --- SUVs & STATION WAGONS ---
    dict(
        vid="buick_super_wagon_1948",
        name="1948 Buick Super Estate Wagon",
        short_name="1948 Buick Super Estate Wagon",
        make="Buick", vehicle_type="suv_wagon",
        folder_prefix="buick-super-estate-wagon-1948",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.33, wheel_od_m=0.74, axles=[(0.215, "pair"), (0.775, "pair")],
        ground_clear_m=0.20, track_frac=0.82,
        curb_lbs=4170, ref_mpg=13.5,
        subtitle="Series 50 Woodie Estate Wagon · Post-War Straight-Eight",
        era="1940s Woodie Station Wagon",
    ),
    dict(
        vid="buick_caballero_wagon_1958",
        name="1958 Buick Century Caballero Estate Wagon",
        short_name="1958 Buick Caballero Wagon",
        make="Buick", vehicle_type="suv_wagon",
        folder_prefix="buick-century-caballero-wagon-1958",
        len_axis="x", up_axis="z", flip=True,
        L_m=5.38, wheel_od_m=0.72, axles=[(0.175, "pair"), (0.735, "pair")],
        ground_clear_m=0.18, track_frac=0.82,
        curb_lbs=4420, ref_mpg=13.0,
        subtitle="4-Door Hardtop Pillarless Estate Wagon · Chrome-Era Heavyweight",
        era="1950s Hardtop Station Wagon",
    ),
    dict(
        vid="cadillac_hearse_1960",
        name="1960 Cadillac Series 75 Hearse (Hess & Eisenhardt)",
        short_name="1960 Cadillac Series 75 Hearse",
        make="Cadillac", vehicle_type="suv_wagon",
        folder_prefix="cadillac-series-75-hess-eisenhardt-hearse",
        len_axis="y", up_axis="z", flip=False,
        L_m=6.22, wheel_od_m=0.75, axles=[(0.170, "pair"), (0.755, "pair")],
        ground_clear_m=0.18, track_frac=0.82,
        curb_lbs=5650, ref_mpg=11.0,
        subtitle="Commercial Chassis Professional Car · Stretched Finned Coach",
        era="1960s Professional Coachwork",
    ),
    dict(
        vid="chevy_nomad_1955",
        name="1955 Chevrolet Bel Air Nomad Wagon",
        short_name="1955 Chevy Bel Air Nomad",
        make="Chevrolet", vehicle_type="suv_wagon",
        folder_prefix="chevrolet-bel-air-nomad-1955",
        len_axis="x", up_axis="z", flip=False,
        L_m=4.97, wheel_od_m=0.70, axles=[(0.195, "pair"), (0.770, "pair")],
        ground_clear_m=0.19, track_frac=0.82,
        curb_lbs=3350, ref_mpg=16.0,
        subtitle="Tri-Five 2-Door Sport Wagon · Slanted Tailgate & Wraparound Glass",
        era="1950s Tri-Five Sport Wagon",
    ),
    dict(
        vid="dodge_polara_wagon_1961",
        name="1961 Dodge Polara Station Wagon",
        short_name="1961 Dodge Polara Wagon",
        make="Dodge", vehicle_type="suv_wagon",
        folder_prefix="dodge-polara-wagon-1961",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.46, wheel_od_m=0.71, axles=[(0.190, "pair"), (0.765, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=4100, ref_mpg=14.0,
        subtitle="Virgil Exner Reverse-Slant Finned 4-Door Hardtop Wagon",
        era="1960s Finned Station Wagon",
    ),
    dict(
        vid="ford_wagon_1949",
        name="1949 Ford Custom Station Wagon",
        short_name="1949 Ford Custom Wagon",
        make="Ford", vehicle_type="suv_wagon",
        folder_prefix="ford-custom-station-wagon-1949",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.00, wheel_od_m=0.70, axles=[(0.205, "pair"), (0.775, "pair")],
        ground_clear_m=0.20, track_frac=0.82,
        curb_lbs=3560, ref_mpg=16.0,
        subtitle="Shoebox Ford 2-Door Woodie · First Modern Pontoon-Body Wagon",
        era="1940s Shoebox Woodie Wagon",
    ),
    dict(
        vid="mercury_commuter_1957",
        name="1957 Mercury Commuter Station Wagon",
        short_name="1957 Mercury Commuter Wagon",
        make="Mercury", vehicle_type="suv_wagon",
        folder_prefix="mercury-commuter-wagon-1957",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.36, wheel_od_m=0.72, axles=[(0.195, "pair"), (0.755, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=4260, ref_mpg=13.5,
        subtitle="Big-M Pillarless Hardtop Cruiser Wagon · Sculpted Side Coves",
        era="1950s Hardtop Station Wagon",
    ),
    dict(
        vid="oldsmobile_fiesta_wagon_1958",
        name="1958 Oldsmobile 88 Fiesta Holiday Wagon",
        short_name="1958 Olds 88 Fiesta Wagon",
        make="Oldsmobile", vehicle_type="suv_wagon",
        folder_prefix="oldsmobile-88-fiesta-holiday-wagon-1958",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.29, wheel_od_m=0.72, axles=[(0.190, "pair"), (0.755, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=4300, ref_mpg=13.5,
        subtitle="Chromemobile Rocket V8 Hardtop Station Wagon",
        era="1950s Hardtop Station Wagon",
    ),
    dict(
        vid="peugeot_404_break_1965",
        name="1965 Peugeot 404 Break (Familiale Wagon)",
        short_name="1965 Peugeot 404 Break Wagon",
        make="Peugeot", vehicle_type="suv_wagon",
        folder_prefix="peugeot-404-break-1965",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.58, wheel_od_m=0.65, axles=[(0.205, "pair"), (0.790, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=2540, ref_mpg=24.0,
        subtitle="Pininfarina-Styled Long-Wheelbase French Estate Wagon",
        era="1960s European Estate Wagon",
    ),
    dict(
        vid="pontiac_safari_wagon_1957",
        name="1957 Pontiac Star Chief Safari Wagon",
        short_name="1957 Pontiac Safari Wagon",
        make="Pontiac", vehicle_type="suv_wagon",
        folder_prefix="pontiac-safari-station-wagon-1957",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.25, wheel_od_m=0.71, axles=[(0.195, "pair"), (0.775, "pair")],
        ground_clear_m=0.18, track_frac=0.82,
        curb_lbs=3890, ref_mpg=14.5,
        subtitle="Nomad-Body 2-Door Sport Wagon · Rocket-Spear Chrome Trim",
        era="1950s 2-Door Sport Wagon",
    ),
    # --- STREET CARS, MICROCAR & CLASSICS ---
    dict(
        vid="brutsch_mopetta_1957",
        name="1957 Brütsch Mopetta Microcar",
        short_name="1957 Brütsch Mopetta",
        make="Brütsch", vehicle_type="car_street",
        folder_prefix="brutsch-mopetta-1957",
        len_axis="x", up_axis="z", flip=False,
        L_m=1.70, wheel_od_m=0.0, axles=[],  # 3 wheels already integrated!
        ground_clear_m=0.0, track_frac=0.80,
        curb_lbs=172, ref_mpg=78.0,
        subtitle="50cc Open-Egg Fiberglass 3-Wheeler · One of History's Tiniest Cars",
        era="1950s European Bubble Microcar",
    ),
    dict(
        vid="buick_roadmaster_1948",
        name="1948 Buick Roadmaster Sedanette",
        short_name="1948 Buick Roadmaster Sedanette",
        make="Buick", vehicle_type="car_street",
        folder_prefix="buick-roadmaster-2-door-sedanette-1948",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.52, wheel_od_m=0.0, axles=[],  # wheels already integrated in STL!
        ground_clear_m=0.0, track_frac=0.82,
        curb_lbs=4160, ref_mpg=13.5,
        subtitle="Series 70 Fastback Torpedo Coupe · Sweeping Aerodynamic Back",
        era="1940s Post-War Fastback",
    ),
    dict(
        vid="cadillac_type57_1918",
        name="1918 Cadillac Type 57 Touring (WWI Staff Car)",
        short_name="1918 Cadillac Type 57 Touring",
        make="Cadillac", vehicle_type="car_street",
        folder_prefix="cadillac-type-57-touring-ww1",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.95, wheel_od_m=0.86, axles=[(0.185, "pair"), (0.850, "pair")],
        ground_clear_m=0.28, track_frac=0.86,
        curb_lbs=4035, ref_mpg=11.0,
        subtitle="Open-Top Brass-Era V8 Touring Car · Upright Windshield Benchmark",
        era="1910s Pre-Aero Touring Car",
    ),
    dict(
        vid="cadillac_series61_1941",
        name="1941 Cadillac Series 61 Touring Sedan",
        short_name="1941 Cadillac Series 61",
        make="Cadillac", vehicle_type="car_street",
        folder_prefix="cadillac-series-61-touring-sedan-1941",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.46, wheel_od_m=0.74, axles=[(0.220, "pair"), (0.775, "pair")],
        ground_clear_m=0.20, track_frac=0.82,
        curb_lbs=4065, ref_mpg=14.0,
        subtitle="Harley Earl Pre-War Fastback Torpedo Sedan · Integrated Fenders",
        era="1940s Pre-War Streamliner",
    ),
    dict(
        vid="cadillac_series75_1953",
        name="1953 Cadillac Series 75 Fleetwood Limousine",
        short_name="1953 Cadillac Series 75 Limo",
        make="Cadillac", vehicle_type="car_street",
        folder_prefix="cadillac-series-75-limousine-1953",
        len_axis="y", up_axis="z", flip=False,
        L_m=6.02, wheel_od_m=0.76, axles=[(0.185, "pair"), (0.785, "pair")],
        ground_clear_m=0.20, track_frac=0.82,
        curb_lbs=4880, ref_mpg=12.0,
        subtitle="Fleetwood Formal Imperial Limousine · 146.75-in Wheelbase",
        era="1950s Formal Limousine",
    ),
    dict(
        vid="cadillac_eldorado_1959",
        name="1959 Cadillac Eldorado Biarritz Convertible",
        short_name="1959 Cadillac Eldorado Biarritz",
        make="Cadillac", vehicle_type="car_street",
        folder_prefix="cadillac-eldorado-biarritz-1959",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.72, wheel_od_m=0.73, axles=[(0.185, "pair"), (0.745, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=5060, ref_mpg=12.5,
        subtitle="Peak Tailfin Era · Open-Top 38-in Twin-Bullet Tailfins",
        era="1950s Peak Tailfin Icon",
    ),
    dict(
        vid="cadillac_deville_1960",
        name="1960 Cadillac Coupe DeVille",
        short_name="1960 Cadillac Coupe DeVille",
        make="Cadillac", vehicle_type="car_street",
        folder_prefix="cadillac-coupe-deville-1960",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.72, wheel_od_m=0.73, axles=[(0.185, "pair"), (0.750, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=4850, ref_mpg=13.0,
        subtitle="2-Door Hardtop Land Yacht · Refined Lower-Fin 1960 Body",
        era="1960s American Luxury Coupe",
    ),
    dict(
        vid="chevy_impala_1959",
        name="1959 Chevrolet Impala 4-Door Sports Sedan",
        short_name="1959 Chevy Impala Sedan",
        make="Chevrolet", vehicle_type="car_street",
        folder_prefix="chevrolet-impala-sports-sedan-1959",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.36, wheel_od_m=0.71, axles=[(0.190, "pair"), (0.755, "pair")],
        ground_clear_m=0.16, track_frac=0.82,
        curb_lbs=3620, ref_mpg=15.0,
        subtitle="Horizontal Bat-Wing Rear Fins & Flat-Top Panoramic Glass",
        era="1950s Bat-Wing Hardtop",
    ),
    dict(
        vid="chevy_impala_1960",
        name="1960 Chevrolet Impala Bubble-Top Coupe",
        short_name="1960 Chevy Impala Coupe",
        make="Chevrolet", vehicle_type="car_street",
        folder_prefix="chevrolet-impala-coupe-1960",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.35, wheel_od_m=0.71, axles=[(0.190, "pair"), (0.755, "pair")],
        ground_clear_m=0.16, track_frac=0.82,
        curb_lbs=3580, ref_mpg=15.5,
        subtitle="2-Door Sport Coupe · Restrained Jet-Age Wing Deck",
        era="1960s American Sport Coupe",
    ),
    dict(
        vid="citroen_ds23_1973",
        name="1973 Citroën DS 23 IE",
        short_name="1973 Citroën DS 23 IE",
        make="Citroën", vehicle_type="car_street",
        folder_prefix="citroen-ds-23-ie-1973",
        len_axis="x", up_axis="z", flip=False,
        L_m=4.87, wheel_od_m=0.65, axles=[(0.210, "pair"), (0.855, "pair")],
        ground_clear_m=0.16, track_frac=0.78,
        curb_lbs=2950, ref_mpg=24.0,
        subtitle="Flaminio Bertoni Teardrop Icon · Faired Headlights & Skirted Rear",
        era="Classic French Aero Benchmark",
    ),
    dict(
        vid="desoto_firedome_1959",
        name="1959 DeSoto Firedome Hardtop",
        short_name="1959 DeSoto Firedome",
        make="DeSoto", vehicle_type="car_street",
        folder_prefix="desoto-firedome-1959",
        len_axis="z", up_axis="y", flip=True,
        L_m=5.47, wheel_od_m=0.71, axles=[(0.195, "pair"), (0.760, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=3870, ref_mpg=14.0,
        subtitle="Forward Look Tailfin Hardtop · Swept Chrysler C-Body",
        era="1950s Forward Look Fin Car",
    ),
    dict(
        vid="dodge_lancer_1957",
        name="1957 Dodge Custom Royal Lancer",
        short_name="1957 Dodge Custom Royal Lancer",
        make="Dodge", vehicle_type="car_street",
        folder_prefix="dodge-custom-royal-lancer-1957",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.39, wheel_od_m=0.71, axles=[(0.195, "pair"), (0.760, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=3690, ref_mpg=14.5,
        subtitle="Virgil Exner Forward Look Hardtop · High Swept Tailfins",
        era="1950s Forward Look Fin Car",
    ),
    dict(
        vid="ford_staff_car_1942",
        name="1942 Ford V8 Super Deluxe Staff Car",
        short_name="1942 Ford V8 Staff Car",
        make="Ford", vehicle_type="car_street",
        folder_prefix="ford-v8-super-deluxe-fordor",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.94, wheel_od_m=0.71, axles=[(0.205, "pair"), (0.790, "pair")],
        ground_clear_m=0.20, track_frac=0.82,
        curb_lbs=3240, ref_mpg=16.5,
        subtitle="US Army WWII Fordor Sedan · Pre-Pontoon Bulbous Fenders",
        era="1940s WWII Utility Sedan",
    ),
    dict(
        vid="hudson_hornet_1952",
        name="1952 Hudson Hornet Sedan",
        short_name="1952 Hudson Hornet",
        make="Hudson", vehicle_type="car_street",
        folder_prefix="hudson-hornet-sedan-1952",
        len_axis="y", up_axis="z", flip=True,
        L_m=5.29, wheel_od_m=0.72, axles=[(0.205, "pair"), (0.785, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=3600, ref_mpg=16.0,
        subtitle="Step-Down Low-CG NASCAR Champion · Sleek Envelope Fastback",
        era="1950s Early NASCAR Streamliner",
    ),
    dict(
        vid="lincoln_zephyr_1937",
        name="1937 Lincoln-Zephyr V12 Coupe",
        short_name="1937 Lincoln-Zephyr Coupe",
        make="Lincoln", vehicle_type="car_street",
        folder_prefix="lincoln-zephyr-coupe-1937",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.33, wheel_od_m=0.73, axles=[(0.195, "pair"), (0.785, "pair")],
        ground_clear_m=0.12, track_frac=0.82,
        curb_lbs=3470, ref_mpg=15.5,
        subtitle="John Tjaarda & Bob Gregorie Art-Deco Streamliner · First Hit Aero Car",
        era="1930s Art-Deco Streamliner",
    ),
    dict(
        vid="lincoln_presidential_1950",
        name="1950 Lincoln Cosmopolitan Presidential Parade Convertible",
        short_name="1950 Lincoln Presidential Limo",
        make="Lincoln", vehicle_type="car_street",
        folder_prefix="lincoln-cosmopolitan-dietrch-presidential",
        len_axis="y", up_axis="z", flip=False,
        L_m=6.10, wheel_od_m=0.76, axles=[(0.195, "pair"), (0.805, "pair")],
        ground_clear_m=0.19, track_frac=0.82,
        curb_lbs=6450, ref_mpg=10.0,
        subtitle="Dietrich Stretched White House Parade Limo · Open-Top Presidential Coach",
        era="1950s Presidential Parade Limo",
        exclude_substrings=["_hood.stl", "_doorpost.stl"],
    ),
    dict(
        vid="oldsmobile_88_1959",
        name="1959 Oldsmobile Dynamic 88 Hardtop Coupe",
        short_name="1959 Olds 88 Hardtop Coupe",
        make="Oldsmobile", vehicle_type="car_street",
        folder_prefix="oldsmobile-88-hardtop-coupe-1959",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.55, wheel_od_m=0.72, axles=[(0.195, "pair"), (0.755, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=4160, ref_mpg=14.0,
        subtitle="Linear-Look Rocket V8 Bubble-Back Hardtop Coupe",
        era="1950s American Hardtop Coupe",
    ),
    dict(
        vid="oldsmobile_toronado_1966",
        name="1966 Oldsmobile Toronado",
        short_name="1966 Olds Toronado",
        make="Oldsmobile", vehicle_type="car_street",
        folder_prefix="louisdioramas-f7c6",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.36, wheel_od_m=0.72, axles=[(0.200, "pair"), (0.765, "pair")],
        ground_clear_m=0.16, track_frac=0.82,
        curb_lbs=4495, ref_mpg=14.0,
        subtitle="425 V8 Front-Wheel-Drive Fastback · Hidden Headlights & Bulged Arches",
        era="1960s American Personal Luxury",
    ),
    dict(
        vid="peel_p50_1963",
        name="1963 Peel P50 Microcar",
        short_name="1963 Peel P50",
        make="Peel", vehicle_type="car_street",
        folder_prefix="peel-p50-1963",
        len_axis="y", up_axis="z", flip=False,
        L_m=1.37, wheel_od_m=0.36, axles=[(0.220, "pair"), (0.800, "center")],
        ground_clear_m=0.12, track_frac=0.80,
        curb_lbs=130, ref_mpg=85.0,
        subtitle="World's Smallest Production Car · 49cc Single-Seat 3-Wheeler",
        era="1960s Isle of Man Microcar",
    ),
    dict(
        vid="peel_trident_1965",
        name="1965 Peel Trident Bubblecar",
        short_name="1965 Peel Trident",
        make="Peel", vehicle_type="car_street",
        folder_prefix="peel-trident-1965",
        len_axis="x", up_axis="z", flip=False,
        L_m=1.83, wheel_od_m=0.38, axles=[(0.220, "pair"), (0.780, "center")],
        ground_clear_m=0.12, track_frac=0.78,
        curb_lbs=200, ref_mpg=75.0,
        subtitle="Jetsons-Style Clear Acrylic Dome 3-Wheeler · Flying Saucer Microcar",
        era="1960s Bubble-Dome Microcar",
    ),
    dict(
        vid="peugeot_404_berline_1964",
        name="1964 Peugeot 404 Berline Sedan",
        short_name="1964 Peugeot 404 Berline",
        make="Peugeot", vehicle_type="car_street",
        folder_prefix="peugeot-404-berline-1964",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.42, wheel_od_m=0.64, axles=[(0.210, "pair"), (0.780, "pair")],
        ground_clear_m=0.17, track_frac=0.82,
        curb_lbs=2360, ref_mpg=26.0,
        subtitle="Pininfarina Crisp-Shouldered French Three-Box Sedan",
        era="1960s European Three-Box Sedan",
    ),
    dict(
        vid="pontiac_catalina_1960",
        name="1960 Pontiac Catalina 2-Door Hardtop",
        short_name="1960 Pontiac Catalina",
        make="Pontiac", vehicle_type="car_street",
        folder_prefix="pontiac-catalina-2-door-hardtop-1960",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.43, wheel_od_m=0.72, axles=[(0.190, "pair"), (0.760, "pair")],
        ground_clear_m=0.16, track_frac=0.82,
        curb_lbs=3940, ref_mpg=14.5,
        subtitle="Wide-Track Bubble-Top Sport Coupe · Iconic Full-Size Pontiac",
        era="1960s Wide-Track Hardtop",
    ),
    dict(
        vid="tucker_torpedo_1948",
        name="1948 Tucker 48 Torpedo",
        short_name="1948 Tucker 48 Torpedo",
        make="Tucker", vehicle_type="car_street",
        folder_prefix="tucker-torpedo-1948",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.56, wheel_od_m=0.74, axles=[(0.200, "pair"), (0.775, "pair")],
        ground_clear_m=0.18, track_frac=0.82,
        curb_lbs=4200, ref_mpg=17.0,
        subtitle="Alex Tremulis Rear-Engine Streamliner · Cyclops Center Headlight (Claimed Cd 0.30)",
        era="1940s Streamlined Aero Legend",
    ),
]


def pv_decimate(tm: trimesh.Trimesh, target_tris: int) -> trimesh.Trimesh:
    ntri = len(tm.faces)
    if ntri <= target_tris:
        return tm
    faces_pv = np.hstack([np.full((ntri, 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
    pd = pv.PolyData(tm.vertices.astype(np.float32), faces_pv)
    pd = pd.clean(tolerance=1e-5, lines_to_points=False, polys_to_lines=False)
    pd = pv.PolyData(pd.points, pd.faces).triangulate()
    red = max(0.05, min(0.96, 1.0 - (target_tris / max(pd.n_cells, 1))))
    dec = pd.decimate_pro(red, preserve_topology=False, boundary_vertex_deletion=True)
    dec = pv.PolyData(dec.points, dec.faces).triangulate()
    f = dec.faces.reshape(-1, 4)[:, 1:4]
    out = trimesh.Trimesh(vertices=np.asarray(dec.points, dtype=np.float64), faces=f, process=True)
    out.fix_normals()
    return out


def make_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    b = trimesh.creation.box(extents=[max(x1 - x0, 0.05), max(y1 - y0, 0.05), max(z1 - z0, 0.02)])
    b.apply_translation([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5])
    return b


def make_axle(x_m: float, z_m: float, half_track: float, r: float = 0.038) -> trimesh.Trimesh:
    a = trimesh.creation.cylinder(radius=r, height=max(2.0 * half_track, 0.12), sections=12)
    a.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    a.apply_translation([x_m, 0.0, z_m])
    return a


def find_folder(prefix: str) -> Path:
    matches = sorted([p for p in RAW_ROOT.iterdir() if p.is_dir() and p.name.startswith(prefix)])
    if not matches:
        raise FileNotFoundError(f"No folder starting with {prefix} in {RAW_ROOT}")
    return matches[0]


def orient_body(mesh: trimesh.Trimesh, len_axis: str, up_axis: str, flip: bool, L_m: float) -> trimesh.Trimesh:
    """Transform arbitrary raw mesh -> canonical +X nose->tail, Y centered, Z up, scaled to L_m."""
    idx_map = {"x": 0, "y": 1, "z": 2}
    ax_l = idx_map[len_axis]
    ax_z = idx_map[up_axis]
    ax_w = ({0, 1, 2} - {ax_l, ax_z}).pop()

    v = mesh.vertices.copy()
    lmin, lmax = float(v[:, ax_l].min()), float(v[:, ax_l].max())
    wmid = 0.5 * float(v[:, ax_w].min() + v[:, ax_w].max())
    zmin = float(v[:, ax_z].min())
    S = L_m / max(lmax - lmin, 1e-6)

    if flip:
        nx = (lmax - v[:, ax_l]) * S
    else:
        nx = (v[:, ax_l] - lmin) * S
    ny = (v[:, ax_w] - wmid) * S
    nz = (v[:, ax_z] - zmin) * S

    # Check handedness determinant so outward face winding stays preserved
    R = np.zeros((3, 3))
    R[0, ax_l] = -1.0 if flip else 1.0
    R[1, ax_w] = 1.0
    R[2, ax_z] = 1.0
    faces = mesh.faces.copy() if np.linalg.det(R) > 0 else mesh.faces[:, ::-1].copy()

    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=faces, process=True)
    out.fix_normals()
    return out


def prepare_canonical_wheel(wheel_path: Path, od_m: float) -> trimesh.Trimesh:
    """Load wheel STL, isolate largest component (drops stray specks!), align spin axis -> Y, scale to od_m."""
    raw = trimesh.load(str(wheel_path), force="mesh")
    comps = raw.split(only_watertight=False)
    if len(comps) > 1:
        raw = max(comps, key=lambda c: len(c.faces))
    if len(raw.faces) > 3600:
        raw = pv_decimate(raw, 2800)
    w = raw.copy()
    w.apply_translation(-w.centroid)
    # Spin axis is the thinnest bounding dimension
    thin_ax = int(np.argmin(w.extents))
    if thin_ax == 0:
        # X is width -> rotate Z +90 deg so X maps to Y
        w.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 0, 1]))
    elif thin_ax == 2:
        # Z is width -> rotate X +90 deg so Z maps to Y
        w.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    # Now Y is spin axis (width), X and Z are diameter
    cur_od = max(float(w.extents[0]), float(w.extents[2]), 1e-6)
    w.apply_scale(od_m / cur_od)
    # Clamp unreasonably skinny/fat wheel width relative to OD (0.22..0.42 * OD)
    cur_w = float(w.extents[1])
    if cur_w < od_m * 0.20:
        w.apply_scale([1.0, (od_m * 0.28) / max(cur_w, 1e-6), 1.0])
    elif cur_w > od_m * 0.48:
        w.apply_scale([1.0, (od_m * 0.34) / cur_w, 1.0])
    w.fix_normals()
    return w


def write_part(part_id: str, stl_name: str, mesh: trimesh.Trimesh) -> dict:
    out_dir = LIB_ROOT / part_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_stl = out_dir / stl_name
    mesh.export(str(out_stl))
    meta = {
        "unit_label": "m", "unit_scale": 1.0,
        "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0,
        "ground_clip_m": 0.0, "center_y": False, "shift_x_nose_to_zero": False,
        "origin_offset": [0.0, 0.0, 0.0], "auto_computed": True,
    }
    (out_dir / "part_transform.json").write_text(json.dumps(meta, indent=2))
    info = {
        "part_id": part_id,
        "stl_path": str(out_stl),
        "tris": int(len(mesh.faces)),
        "L": round(float(mesh.extents[0]), 4),
        "W": round(float(mesh.extents[1]), 4),
        "H": round(float(mesh.extents[2]), 4),
        "bmin": [round(float(x), 4) for x in mesh.bounds[0]],
        "bmax": [round(float(x), 4) for x in mesh.bounds[1]],
    }
    return info


def build_vehicle(spec: dict, idx: int, total: int) -> tuple[trimesh.Trimesh, dict]:
    vid = spec["vid"]
    folder = find_folder(spec["folder_prefix"])
    stls = sorted(set(
        glob.glob(str(folder / "**" / "*.stl"), recursive=True)
        + glob.glob(str(folder / "**" / "*.STL"), recursive=True)
    ))
    body_files = []
    wheel_files = []
    excl = [e.lower() for e in spec.get("exclude_substrings", [])]
    for s in stls:
        bn = os.path.basename(s).lower()
        if "mirror" in bn or bn.endswith("_front.stl") or bn.endswith("_back.stl"):
            continue
        if any(ex in bn for ex in excl):
            continue
        if "wheel" in bn:
            wheel_files.append(Path(s))
        else:
            body_files.append(Path(s))

    if not body_files:
        raise RuntimeError(f"No body STL found for {vid} in {folder}")

    raw_bodies = [trimesh.load(str(p), force="mesh") for p in body_files]
    body_raw = raw_bodies[0] if len(raw_bodies) == 1 else trimesh.util.concatenate(raw_bodies)

    # Decimate super-dense raw bodies BEFORE assembly (e.g. 1.34M MB bus, 893k Ford Staff Car)
    if len(body_raw.faces) > 135000:
        body_raw = pv_decimate(body_raw, 120000)

    body = orient_body(body_raw, spec["len_axis"], spec["up_axis"], spec["flip"], spec["L_m"])
    L = float(body.extents[0])
    W = float(body.extents[1])
    half_w = 0.5 * W

    parts = []
    axle_x_list = []
    track_m = round(W * 0.80, 4)

    if spec["wheel_od_m"] > 0 and spec["axles"] and wheel_files:
        # Lift body by ground_clear_m so it sits cleanly above the ground & wheels
        gc = float(spec["ground_clear_m"])
        body.apply_translation([0.0, 0.0, gc])
        parts.append(body)

        # Add clean solid underbody belly pan (prevents open-bottom artifacts)
        pan_z0 = gc
        pan_z1 = gc + min(0.08, max(0.03, spec["wheel_od_m"] * 0.12))
        parts.append(make_box(0.10 * L, 0.90 * L, -0.72 * half_w, 0.72 * half_w, pan_z0, pan_z1))

        wh_proto = prepare_canonical_wheel(wheel_files[0], spec["wheel_od_m"])
        r_w = 0.5 * float(wh_proto.extents[2])
        wh_half_thick = 0.5 * float(wh_proto.extents[1])
        z_axle = r_w - 0.008
        # Seat outer tire face comfortably near track_frac * half_w
        y_center = max(half_w * float(spec["track_frac"]) - 0.45 * wh_half_thick, 0.14)
        track_m = round(2.0 * y_center, 4)

        for x_frac, mode in spec["axles"]:
            wx = x_frac * L
            axle_x_list.append(round(wx, 4))
            if mode == "center":
                wm = wh_proto.copy()
                wm.apply_translation([wx, 0.0, z_axle])
                parts.append(wm)
            else:
                for side in (-1.0, 1.0):
                    wm = wh_proto.copy()
                    if side > 0:
                        wm.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
                    wm.apply_translation([wx, side * y_center, z_axle])
                    parts.append(wm)
                parts.append(make_axle(wx, z_axle, max(y_center - 0.06, 0.08), r=max(0.025, min(0.055, r_w * 0.11))))
        full = trimesh.util.concatenate(parts)
    else:
        # Wheels already integrated into raw STL!
        full = body
        axle_x_list = [round(0.21 * L, 4), round(0.78 * L, 4)]

    # Canonical placement: X_min = 0, Y centered, Z_min = -0.008 m (snappyHexMesh crisp tire patch)
    y_mid = 0.5 * float(full.bounds[0, 1] + full.bounds[1, 1])
    full.apply_translation([-float(full.bounds[0, 0]), -y_mid, -float(full.bounds[0, 2]) - 0.008])

    if len(full.faces) > 155000:
        full = pv_decimate(full, 138000)

    info = write_part(vid, f"{vid}_base.stl", full)
    info["x_front_axle_m"] = axle_x_list[0] if axle_x_list else round(0.20 * L, 4)
    info["x_rear_axle_m"] = axle_x_list[-1] if len(axle_x_list) > 1 else round(0.78 * L, 4)
    info["track_m"] = track_m
    info["make"] = spec["make"]
    info["vehicle_type"] = spec["vehicle_type"]
    print(
        f"[{idx:02d}/{total}] {vid:28s} | {info['tris']:7,d} tris | "
        f"L={info['L']:.2f}m W={info['W']:.2f}m H={info['H']:.2f}m | z=[{info['bmin'][2]:.3f},{info['bmax'][2]:.2f}]",
        flush=True,
    )
    return full, info


def register_in_db(records: list[dict]) -> None:
    conn = sqlite3.connect(str(DB_PATH))
    for p in records:
        stl_p = p["stl_path"]
        fname = os.path.basename(stl_p)
        conn.execute(
            """
            INSERT OR REPLACE INTO parts
            (id, name, slug, role, category, original_filename, raw_path, stl_path, notes, stats_json, created_at)
            VALUES (?, ?, ?, 'base', 'base', ?, ?, ?, '', ?, datetime('now'))
            """,
            (p["id"], p["name"], p["id"], fname, stl_p, stl_p, json.dumps(p["stats"])),
        )
    conn.commit()
    conn.close()
    print(f"Registered {len(records)} Batch 6 base vehicles in {DB_PATH}", flush=True)


def render_qa_sheets(built: list[tuple[dict, trimesh.Trimesh, dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_page = 11
    for page in range(math.ceil(len(built) / per_page)):
        chunk = built[page * per_page : (page + 1) * per_page]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(16, 2.55 * len(chunk)), dpi=115)
        fig.patch.set_facecolor("#0f172a")
        if len(chunk) == 1:
            axes = axes[np.newaxis, :]
        for row, (spec, m, info) in enumerate(chunk):
            v = m.vertices[::max(1, len(m.vertices) // 18000)]
            title = f"[{page*per_page+row+1:02d}] {spec['short_name']} ({spec['make']})"
            for col, (a, b, lbl) in enumerate([
                (v[:, 0], v[:, 2], f"{title}\nSide: L={info['L']:.2f}m H={info['H']:.2f}m ({info['tris']:,} tris)"),
                (v[:, 0], v[:, 1], f"Top Plan (W={info['W']:.2f}m, nose at X=0 left)"),
                (v[:, 1], v[:, 2], f"Front View (Y vs Z, type={spec['vehicle_type']})"),
            ]):
                ax = axes[row, col]
                ax.set_facecolor("#1e293b")
                ax.scatter(a, b, s=0.45, c="#38bdf8", alpha=0.68, rasterized=True)
                if col in (0, 2):
                    ax.axhline(0.0, color="#f59e0b", lw=1.0, alpha=0.85)
                if col == 0:
                    ax.axvline(0.0, color="#22c55e", lw=0.8, ls="--", alpha=0.7)
                ax.set_aspect("equal")
                ax.tick_params(colors="#94a3b8", labelsize=6.5)
                ax.set_title(lbl, color="white", fontsize=8, loc="left")
        plt.tight_layout()
        out_p = QA_DIR / f"qa_page{page+1}.png"
        fig.savefig(str(out_p), facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"SAVED QA SHEET: {out_p}", flush=True)


def main() -> None:
    import sys
    only_vids = set(sys.argv[1:])
    manifest_p = QA_DIR / "batch6_manifest.json"
    manifest = json.loads(manifest_p.read_text()) if (only_vids and manifest_p.exists()) else {}
    built = []
    db_records = []
    specs_to_run = [s for s in BATCH6_SPECS if (not only_vids or s["vid"] in only_vids)]
    total = len(specs_to_run)
    for idx, spec in enumerate(specs_to_run, 1):
        mesh, info = build_vehicle(spec, idx, total)
        built.append((spec, mesh, info))
        manifest[spec["vid"]] = {**spec, **info}
        db_records.append({
            "id": spec["vid"],
            "name": spec["name"],
            "stl_path": info["stl_path"],
            "stats": {
                "vehicle_id": spec["vid"],
                "triangles": info["tris"],
                "bounds_min": info["bmin"],
                "bounds_max": info["bmax"],
                "extents": [info["L"], info["W"], info["H"]],
            },
        })
    register_in_db(db_records)
    manifest_p.write_text(json.dumps(manifest, indent=2))
    if only_vids:
        # Render focused QA sheet for just the patched vehicles
        render_qa_sheets(built)
    else:
        render_qa_sheets(built)
    print(f"ALL {total} BATCH 6 VEHICLES BUILT & QA-RENDERED!", flush=True)


if __name__ == "__main__":
    main()
