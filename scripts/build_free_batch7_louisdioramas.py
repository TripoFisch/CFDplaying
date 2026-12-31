#!/usr/bin/env python3
"""
Build full-scale canonical CFD-ready STLs (meters, +X nose->tail, Y centered, Z=0 ground)
for all 39 verified Batch 7 Louisdioramas community vehicles from /tmp/batch7_ext/.

Skipped after visual pre-inspection:
  - panhard-et-levassor-phaeton-tonneau-1894 (5 unaligned exploded print-bed parts)
  - international-k6-flat-bed-1941 (mis-scaled separate cab vs flatbed print-bed files)

Special assemblies handled cleanly:
  - white_labatts_streamliner_1947: couples White_Tractor.stl + White_Trailer.stl at fifth-wheel kingpin!
  - renault_bic_tdf_1953: uses Renault_2500_Kg_Bic_Demo_Dont_print.stl (assembled truck + 4 roof Bic pens!)
  - willys_fc170_1957: uses willys_fc170_demo_dont_print.stl (complete cab + bed + side spare!)
  - auto_union_rekordwagen_1937: uses full Auto_Union_Rekordwagen_1937.stl (skips _Droite/_Gauche halves)
  - mercedes_170s_1950: uses closed-top Mercedes_170_S_Convertible_Closed_1950.stl
  - allard_clipper_1954: uses Allard_Clipper.stl (skips separate inverted Capote_Allard.stl)

Outputs:
  - /srv/cfd/library/<vid>/<vid>_base.stl + part_transform.json
  - Registers all 39 base vehicles in /srv/cfd/cfd_studio.db
  - Writes /tmp/batch7_qa/batch7_manifest.json
  - Renders 4 post-assembly 3-view QA sheets (/tmp/batch7_qa/qa7_page1..4.png)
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

RAW_ROOT = Path("/tmp/batch7_ext")
LIB_ROOT = Path("/srv/cfd/library")
DB_PATH = Path("/srv/cfd/cfd_studio.db")
QA_DIR = Path("/tmp/batch7_qa")
QA_DIR.mkdir(parents=True, exist_ok=True)


BATCH7_SPECS = [
    # --- 3-WHEELERS & MICROCARS ---
    dict(
        vid="allard_clipper_1954",
        name="1954 Allard Clipper 3-Wheeler",
        short_name="1954 Allard Clipper",
        make="Allard", vehicle_type="three_wheeler",
        folder_prefix="allard-clipper-1954",
        include_exact=["Allard_Clipper.stl"],
        len_axis="x", up_axis="z", flip=True,
        L_m=2.74, wheel_od_m=0.42, axles=[(0.185, "center"), (0.780, "pair")],
        ground_clear_m=0.14, track_frac=0.80,
        curb_lbs=670, ref_mpg=62.0,
        subtitle="346cc Fiberglass British 3-Wheeler (1 Front, 2 Rear)",
        era="1950s British 3-Wheeler",
    ),
    dict(
        vid="bond_bug_700e_1971",
        name="1971 Bond Bug 700E Wedge 3-Wheeler",
        short_name="1971 Bond Bug 700E",
        make="Bond", vehicle_type="three_wheeler",
        folder_prefix="bond-bug-700e-1971",
        len_axis="x", up_axis="z", flip=True,
        L_m=2.79, wheel_od_m=0.48, axles=[(0.205, "center"), (0.765, "pair")],
        ground_clear_m=0.14, track_frac=0.82,
        curb_lbs=870, ref_mpg=50.0,
        subtitle="Tom Karen Ogle Wedge Canopy 3-Wheeler · Reliant 700cc",
        era="1970s Wedge 3-Wheeler",
    ),
    dict(
        vid="dymaxion_1933",
        name="1933 Buckminster Fuller Dymaxion Car",
        short_name="1933 Dymaxion Car",
        make="Dymaxion", vehicle_type="three_wheeler",
        folder_prefix="dymaxion-car-1933",
        len_axis="x", up_axis="z", flip=True,
        L_m=6.10, wheel_od_m=0.72, axles=[(0.245, "pair"), (0.800, "center")],
        ground_clear_m=0.18, track_frac=0.78,
        curb_lbs=2300, ref_mpg=30.0,
        subtitle="20-ft Teardrop 3-Wheeler · 2 Front Drive + 1 Rear Rudder Wheel",
        era="1930s Teardrop 3-Wheeler Icon",
    ),
    dict(
        vid="inter_175a_1955",
        name="1955 Inter 175A Berline Bubblecar",
        short_name="1955 Inter 175A Berline",
        make="Inter", vehicle_type="three_wheeler",
        folder_prefix="inter-175a-1955",
        len_axis="x", up_axis="z", flip=True,
        L_m=2.95, wheel_od_m=0.42, axles=[(0.215, "pair"), (0.840, "center")],
        ground_clear_m=0.14, track_frac=0.80,
        curb_lbs=440, ref_mpg=70.0,
        subtitle="French Aircraft-Builder Tandem Cockpit 3-Wheeler (2 Front, 1 Rear)",
        era="1950s French Tandem Microcar",
    ),

    # --- RACE, CONCEPT & LAND SPEED ---
    dict(
        vid="auto_union_rekordwagen_1937",
        name="1937 Auto Union Type C Stromlinien Rekordwagen",
        short_name="1937 Auto Union Rekordwagen",
        make="Auto Union", vehicle_type="race_concept",
        folder_prefix="auto-union-rekordwagen-1937",
        include_exact=["Auto_Union_Rekordwagen_1937.stl"],
        len_axis="x", up_axis="z", flip=False,
        L_m=5.81, wheel_od_m=0.72, axles=[(0.215, "pair"), (0.625, "pair")],
        ground_clear_m=0.11, track_frac=0.68,
        curb_lbs=2250, ref_mpg=6.0,
        subtitle="Bernd Rosemeyer 252-mph Autobahn Land-Speed V16 Streamliner",
        era="1930s Autobahn Land-Speed Streamliner",
    ),
    dict(
        vid="mercedes_540k_streamliner_1938",
        name="1938 Mercedes-Benz 540K Streamliner",
        short_name="1938 Mercedes 540K Streamliner",
        make="Mercedes-Benz", vehicle_type="race_concept",
        folder_prefix="mercedes-benz-540k-streamliner-1938",
        len_axis="x", up_axis="z", flip=True,
        L_m=5.38, wheel_od_m=0.74, axles=[(0.185, "pair"), (0.735, "pair")],
        ground_clear_m=0.15, track_frac=0.78,
        curb_lbs=4700, ref_mpg=11.0,
        subtitle="One-Off Sindelfingen Aluminum Teardrop Wind-Tunnel Autobahn Coupe (Cd ~0.36)",
        era="1930s Wind-Tunnel Streamliner",
    ),
    dict(
        vid="mercedes_w196_monoposto_1954",
        name="1954 Mercedes-Benz W196 Monoposto (Open-Wheel F1)",
        short_name="1954 Mercedes W196 Monoposto F1",
        make="Mercedes-Benz", vehicle_type="race_concept",
        folder_prefix="mercedes-benz-w196-monoposto-1954",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.02, wheel_od_m=0.67, axles=[(0.210, "pair"), (0.785, "pair")],
        ground_clear_m=0.14, track_frac=1.08,
        curb_lbs=1410, ref_mpg=8.0,
        subtitle="Juan Manuel Fangio Championship Open-Wheel Formula 1 Silver Arrow",
        era="1950s Formula 1 Silver Arrow",
    ),
    dict(
        vid="mercedes_w196_monza_1955",
        name="1955 Mercedes-Benz W196 Streamline Monza",
        short_name="1955 Mercedes W196 Streamliner",
        make="Mercedes-Benz", vehicle_type="race_concept",
        folder_prefix="mercedes-benz-w196-streamline-monza-1955",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.33, wheel_od_m=0.67, axles=[(0.210, "pair"), (0.730, "pair")],
        ground_clear_m=0.12, track_frac=0.80,
        curb_lbs=1540, ref_mpg=9.0,
        subtitle="Full-Fendered High-Speed Formula 1 Streamliner (Direct A/B vs Open-Wheel W196!)",
        era="1950s Full-Body F1 Streamliner",
    ),
    dict(
        vid="mercedes_300slr_1955",
        name="1955 Mercedes-Benz 300 SLR Roadster (W196S)",
        short_name="1955 Mercedes 300 SLR",
        make="Mercedes-Benz", vehicle_type="race_concept",
        folder_prefix="mercedes-benz-300-slr-195520200608",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.30, wheel_od_m=0.67, axles=[(0.215, "pair"), (0.760, "pair")],
        ground_clear_m=0.13, track_frac=0.80,
        curb_lbs=1985, ref_mpg=9.5,
        subtitle="Stirling Moss Mille Miglia Winner · Open-Cockpit Endurance Racer",
        era="1950s Sports Prototype Racer",
    ),
    dict(
        vid="mercedes_300slr_uhlenhaut_1955",
        name="1955 Mercedes-Benz 300 SLR Uhlenhaut Coupe",
        short_name="1955 Mercedes 300 SLR Uhlenhaut",
        make="Mercedes-Benz", vehicle_type="race_concept",
        folder_prefix="mercedes-benz-300-slr-uhlenhaut-coupe-1955",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.30, wheel_od_m=0.67, axles=[(0.220, "pair"), (0.765, "pair")],
        ground_clear_m=0.13, track_frac=0.80,
        curb_lbs=2200, ref_mpg=10.5,
        subtitle="Closed Gullwing 180-mph Street-Legal Racer (World's Most Valuable Car)",
        era="1950s Gullwing Endurance Coupe",
    ),

    # --- FIRE TRUCKS, HEARSES & SPECIALTY ---
    dict(
        vid="american_lafrance_ford_1939",
        name="1939 American LaFrance-Ford Fire Truck",
        short_name="1939 American LaFrance Ford Fire Truck",
        make="American LaFrance", vehicle_type="fire_emergency",
        folder_prefix="american-lafrance-ford-fire-truck-1939",
        len_axis="y", up_axis="z", flip=False,
        L_m=6.90, wheel_od_m=0.88, axles=[(0.155, "pair"), (0.735, "pair")],
        ground_clear_m=0.28, track_frac=0.82,
        curb_lbs=12500, ref_mpg=7.0,
        subtitle="Pre-War V8 Open-Cab Municipal Fire Pumper · Ladder & Hose Body",
        era="1930s Fire Apparatus",
    ),
    dict(
        vid="horch_853_firetruck_1941",
        name="1941 Horch 853 AS12 Streamlined Fire Truck (Lepil)",
        short_name="1941 Horch 853 Fire Truck",
        make="Horch", vehicle_type="fire_emergency",
        folder_prefix="horch-853-as12-fire-truck-lepil-1941",
        len_axis="x", up_axis="z", flip=False,
        L_m=5.45, wheel_od_m=0.76, axles=[(0.200, "pair"), (0.735, "pair")],
        ground_clear_m=0.20, track_frac=0.82,
        curb_lbs=6800, ref_mpg=10.0,
        subtitle="One-Off Teardrop Streamlined Fastback German Fire Engine!",
        era="1940s Streamlined Fire Engine",
    ),
    dict(
        vid="packard_1508_hearse_1937",
        name="1937 Packard 1508 Super Eight Hearse",
        short_name="1937 Packard 1508 Hearse",
        make="Packard", vehicle_type="fire_emergency",
        folder_prefix="packard-1508-hearse-1937",
        len_axis="x", up_axis="z", flip=True,
        L_m=5.95, wheel_od_m=0.78, axles=[(0.190, "pair"), (0.775, "pair")],
        ground_clear_m=0.22, track_frac=0.82,
        curb_lbs=5500, ref_mpg=11.0,
        subtitle="Pre-War Carved-Side Coachbuilt Professional Funeral Coach",
        era="1930s Coachbuilt Hearse",
    ),
    dict(
        vid="peugeot_104_kickers_1989",
        name="1989 Peugeot 104 Kickers Boot Car (Tour de France)",
        short_name="1989 Peugeot 104 Kickers Boot",
        make="Peugeot", vehicle_type="fire_emergency",
        folder_prefix="peugeot-104-kickers-tour-de-france-1989",
        len_axis="y", up_axis="z", flip=False,
        L_m=3.60, wheel_od_m=0.56, axles=[(0.220, "pair"), (0.780, "pair")],
        ground_clear_m=0.14, track_frac=0.80,
        curb_lbs=2100, ref_mpg=24.0,
        subtitle="Tour de France Publicity Caravan · Giant Drivable Leather Boot!",
        era="1980s Tour de France Publicity Car",
    ),
    dict(
        vid="renault_bic_tdf_1953",
        name="1953 Renault 2500 kg Bic Caravan Truck (Tour de France)",
        short_name="1953 Renault Bic Caravan Truck",
        make="Renault", vehicle_type="fire_emergency",
        folder_prefix="renault-2500-kg-bic-tour-de-france-1953",
        include_exact=["Renault_2500_Kg_Bic_1953.stl"],
        len_axis="x", up_axis="z", flip=False,
        L_m=5.45, wheel_od_m=0.76, axles=[(0.210, "pair"), (0.770, "pair")],
        ground_clear_m=0.22, track_frac=0.82,
        curb_lbs=7200, ref_mpg=11.0,
        subtitle="Tour de France Publicity Caravan · Streamlined Bullet-Nose Utility Truck",
        era="1950s Tour de France Publicity Truck",
    ),

    # --- COMMERCIAL & SEMI-TRUCKS ---
    dict(
        vid="white_labatts_streamliner_1947",
        name="1947 White COE Labatt's Streamliner Semi-Truck",
        short_name="1947 White Labatt's Streamliner",
        make="White", vehicle_type="commercial",
        folder_prefix="white-coe-labatt-s-streamliner-truck-1947",
        special_builder="white_labatts",
        len_axis="x", up_axis="z", flip=True,
        L_m=11.60, wheel_od_m=0.98, axles=[(0.115, "pair"), (0.310, "pair"), (0.865, "pair")],
        ground_clear_m=0.26, track_frac=0.84,
        curb_lbs=24000, ref_mpg=6.5,
        subtitle="Count Alexis de Sakhnoffsky Art-Deco Streamlined Tractor + Beer Trailer!",
        era="1940s Art-Deco Streamliner Semi",
    ),

    # --- VANS, BUSES & CAMPERS ---
    dict(
        vid="saab_92h_motorhome_1963",
        name="1963 Saab 92H Motorhome Camper",
        short_name="1963 Saab 92H Motorhome",
        make="Saab", vehicle_type="vans",
        folder_prefix="saab-92h-motorhome-1963",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.65, wheel_od_m=0.62, axles=[(0.205, "pair"), (0.780, "pair")],
        ground_clear_m=0.18, track_frac=0.80,
        curb_lbs=2750, ref_mpg=24.0,
        subtitle="Torsten Johannesson Swedish Egg-Shaped Two-Stroke Micro-Motorhome",
        era="1960s Teardrop Motorhome",
    ),

    # --- PICKUP TRUCKS ---
    dict(
        vid="ford_f100_1939",
        name="1939 Ford Half-Ton Pickup Truck",
        short_name="1939 Ford Pickup",
        make="Ford", vehicle_type="pickup",
        folder_prefix="ford-f100-pick-up-1939",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.65, wheel_od_m=0.74, axles=[(0.205, "pair"), (0.790, "pair")],
        ground_clear_m=0.22, track_frac=0.82,
        curb_lbs=2850, ref_mpg=15.0,
        subtitle="Pre-War Barrel-Nose Flathead V8 Pickup · Open Steel Bed Benchmark",
        era="1930s Pre-War Pickup Truck",
    ),
    dict(
        vid="willys_pickup_1950",
        name="1950 Willys-Overland Jeep Pickup Truck",
        short_name="1950 Willys Jeep Pickup",
        make="Willys", vehicle_type="pickup",
        folder_prefix="willys-jeep-pick-up-truck-1950",
        include_exact=["Willys_Jeep_Truck_Pick_Up_1950.stl"],
        len_axis="y", up_axis="z", flip=True,
        L_m=4.67, wheel_od_m=0.78, axles=[(0.185, "pair"), (0.760, "pair")],
        ground_clear_m=0.24, track_frac=0.82,
        curb_lbs=3150, ref_mpg=14.0,
        subtitle="Flat-Fender 4WD Utility Pickup · Vertical Grille & Open Step-Side Bed",
        era="1950s Classic 4x4 Pickup",
    ),
    dict(
        vid="willys_fc170_1957",
        name="1957 Willys Jeep FC-170 Forward Control Pickup",
        short_name="1957 Willys FC-170 Cabover Pickup",
        make="Willys", vehicle_type="pickup",
        folder_prefix="willys-jeep-fc150-forward-control-1957",
        include_exact=["willys_fc170_demo_dont_print.stl"],
        len_axis="x", up_axis="z", flip=False,
        L_m=4.61, wheel_od_m=0.78, axles=[(0.215, "pair"), (0.765, "pair")],
        ground_clear_m=0.24, track_frac=0.82,
        curb_lbs=3490, ref_mpg=13.5,
        subtitle="Brooks Stevens Cab-Over-Engine 4x4 Pickup · Flat Vertical Windshield Wall",
        era="1950s Cabover 4x4 Pickup",
    ),

    # --- SUVs & WAGONS ---
    dict(
        vid="citroen_ami8_break_1974",
        name="1974 Citroën Ami 8 Break Wagon",
        short_name="1974 Citroën Ami 8 Break",
        make="Citroën", vehicle_type="suv_wagon",
        folder_prefix="citroen-ami-8-break-1974",
        len_axis="y", up_axis="z", flip=False,
        L_m=3.99, wheel_od_m=0.56, axles=[(0.205, "pair"), (0.800, "pair")],
        ground_clear_m=0.18, track_frac=0.78,
        curb_lbs=1630, ref_mpg=38.0,
        subtitle="602cc Flat-Twin French Economy Wagon · Quirky High-Roof Silhouette",
        era="1970s French Economy Wagon",
    ),
    dict(
        vid="ford_woodie_1937",
        name="1937 Ford V8 DeLuxe Station Wagon (Woodie)",
        short_name="1937 Ford V8 Woodie Wagon",
        make="Ford", vehicle_type="suv_wagon",
        folder_prefix="ford-v8-deluxe-station-wagon-1937",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.60, wheel_od_m=0.72, axles=[(0.185, "pair"), (0.795, "pair")],
        ground_clear_m=0.22, track_frac=0.82,
        curb_lbs=3120, ref_mpg=15.0,
        subtitle="Pre-War Slantback Nose & Square Maple-Bodied Woodie Wagon",
        era="1930s Pre-War Woodie Wagon",
    ),
    dict(
        vid="kaiser_jeepster_1966",
        name="1966 Kaiser Jeepster Commando (C101)",
        short_name="1966 Kaiser Jeepster Commando",
        make="Jeep", vehicle_type="suv_wagon",
        folder_prefix="kaiser-jeep-jeepster-c101-1966",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.28, wheel_od_m=0.72, axles=[(0.200, "pair"), (0.760, "pair")],
        ground_clear_m=0.22, track_frac=0.82,
        curb_lbs=2750, ref_mpg=16.0,
        subtitle="Open-Top 4x4 Utility Roadster w/ Angled Rear Continental Spare",
        era="1960s Classic 4x4 Utility",
    ),
    dict(
        vid="peugeot_504_dangel_1982",
        name="1982 Peugeot 504 Break Dangel 4x4",
        short_name="1982 Peugeot 504 Dangel 4x4",
        make="Peugeot", vehicle_type="suv_wagon",
        folder_prefix="peugeot-504-break-dangel-4x4-1982",
        len_axis="x", up_axis="z", flip=True,
        L_m=4.80, wheel_od_m=0.72, axles=[(0.205, "pair"), (0.785, "pair")],
        ground_clear_m=0.24, track_frac=0.82,
        curb_lbs=3240, ref_mpg=21.0,
        subtitle="Paris-Dakar Lifted 4x4 Estate Wagon · High-Clearance Expedition Rig",
        era="1980s Lifted 4x4 Estate Wagon",
    ),
    dict(
        vid="willys_wagon_1948",
        name="1948 Willys-Overland Jeep Station Wagon",
        short_name="1948 Willys Jeep Wagon",
        make="Willys", vehicle_type="suv_wagon",
        folder_prefix="willys-jeep-station-wagon-1948",
        len_axis="x", up_axis="z", flip=False,
        L_m=4.48, wheel_od_m=0.76, axles=[(0.185, "pair"), (0.780, "pair")],
        ground_clear_m=0.24, track_frac=0.82,
        curb_lbs=2900, ref_mpg=15.0,
        subtitle="First All-Steel Station Wagon · Flat-Nose Pre-Facelift Brick",
        era="1940s All-Steel Station Wagon",
    ),

    # --- STREET CARS & CLASSICS ---
    dict(
        vid="cadillac_series75_1942",
        name="1942 Cadillac Series 75 Fleetwood Sedan",
        short_name="1942 Cadillac Series 75",
        make="Cadillac", vehicle_type="car_street",
        folder_prefix="cadillac-series-75-1942",
        len_axis="y", up_axis="z", flip=False,
        L_m=5.75, wheel_od_m=0.76, axles=[(0.195, "pair"), (0.785, "pair")],
        ground_clear_m=0.20, track_frac=0.82,
        curb_lbs=4750, ref_mpg=12.5,
        subtitle="Wartime Blackout-Trim Fleetwood Formal Limousine Sedan",
        era="1940s Formal Luxury Sedan",
    ),
    dict(
        vid="chevy_corvette_c3_1969",
        name="1969 Chevrolet Corvette C3 Stingray Convertible",
        short_name="1969 Chevy Corvette C3",
        make="Chevrolet", vehicle_type="car_street",
        folder_prefix="chevrolet-corvette-c3-convertible-1969",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.64, wheel_od_m=0.68, axles=[(0.220, "pair"), (0.775, "pair")],
        ground_clear_m=0.14, track_frac=0.82,
        curb_lbs=3245, ref_mpg=15.0,
        subtitle="Mako Shark C3 Open-Top Sports Car · Long Nose & Chopped Kamm Tail",
        era="1960s American Sports Car",
    ),
    dict(
        vid="citroen_traction_1953",
        name="1953 Citroën Traction Avant 15-Six",
        short_name="1953 Citroën Traction Avant",
        make="Citroën", vehicle_type="car_street",
        folder_prefix="citroen-traction-15-6-1953",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.76, wheel_od_m=0.68, axles=[(0.175, "pair"), (0.835, "pair")],
        ground_clear_m=0.19, track_frac=0.82,
        curb_lbs=2920, ref_mpg=19.0,
        subtitle="Low-Slung Unibody Front-Wheel-Drive Classic · Predecessor to the DS",
        era="1950s French Unibody Classic",
    ),
    dict(
        vid="citroen_cx_1974",
        name="1974 Citroën CX 2000",
        short_name="1974 Citroën CX 2000",
        make="Citroën", vehicle_type="car_street",
        folder_prefix="citroen-cx-2000-1974",
        len_axis="x", up_axis="z", flip=False,
        L_m=4.66, wheel_od_m=0.63, axles=[(0.215, "pair"), (0.805, "pair")],
        ground_clear_m=0.15, track_frac=0.80,
        curb_lbs=2790, ref_mpg=27.0,
        subtitle="Named Literally After Drag Coefficient 'Cx' · Robert Opron Kammback Icon!",
        era="1970s Wind-Tunnel Fastback Legend",
    ),
    dict(
        vid="delahaye_175s_1949",
        name="1949 Delahaye Type 175 S Roadster (Saoutchik)",
        short_name="1949 Delahaye 175 S Saoutchik",
        make="Delahaye", vehicle_type="car_street",
        folder_prefix="delahaye-type-175-s-roadster-saoutchik-1949",
        len_axis="x", up_axis="z", flip=False,
        L_m=5.10, wheel_od_m=0.72, axles=[(0.205, "pair"), (0.760, "pair")],
        ground_clear_m=0.16, track_frac=0.78,
        curb_lbs=3650, ref_mpg=14.0,
        subtitle="Extravagant French Art-Deco Coachbuilt Roadster w/ Full Enclosed Pontoon Skirts",
        era="1940s French Coachbuilt Art-Deco",
    ),
    dict(
        vid="ferrari_250gt_cal_1958",
        name="1958 Ferrari 250 GT LWB California Spyder",
        short_name="1958 Ferrari 250 GT California",
        make="Ferrari", vehicle_type="car_street",
        folder_prefix="ferrari-250-gt-california-top-off-1958",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.41, wheel_od_m=0.67, axles=[(0.215, "pair"), (0.785, "pair")],
        ground_clear_m=0.14, track_frac=0.80,
        curb_lbs=2425, ref_mpg=14.0,
        subtitle="Scaglietti Open-Top Colombo V12 Grand Tourer · Classic Italian Proportions",
        era="1950s Italian Grand Tourer",
    ),
    dict(
        vid="vw_kdf_beetle_1938",
        name="1938 KdF-Wagen / Split-Window VW Beetle",
        short_name="1938 KdF-Wagen / VW Beetle",
        make="Volkswagen", vehicle_type="car_street",
        folder_prefix="kdf-wagen-1938-vw-beetle-split-window",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.07, wheel_od_m=0.64, axles=[(0.210, "pair"), (0.790, "pair")],
        ground_clear_m=0.16, track_frac=0.78,
        curb_lbs=1610, ref_mpg=34.0,
        subtitle="Ferdinand Porsche's Original Teardrop People's Car (Direct Sibling to 1939 Type 64!)",
        era="1930s Original Teardrop Beetle",
    ),
    dict(
        vid="mercedes_170s_1950",
        name="1950 Mercedes-Benz 170 S Cabriolet (Closed)",
        short_name="1950 Mercedes 170 S Cabriolet",
        make="Mercedes-Benz", vehicle_type="car_street",
        folder_prefix="mercedes-benz-170-s-convertible-1938-1952",
        include_exact=["Mercedes_170_S_Convertible_Closed_1950.stl"],
        len_axis="y", up_axis="z", flip=False,
        L_m=4.45, wheel_od_m=0.70, axles=[(0.180, "pair"), (0.795, "pair")],
        ground_clear_m=0.19, track_frac=0.82,
        curb_lbs=2780, ref_mpg=21.0,
        subtitle="Pre-Ponton Flowing-Fender Post-War German Luxury Cabriolet",
        era="1950s Classic Separate-Fender Coupe",
    ),
    dict(
        vid="mercury_cougar_1970",
        name="1970 Mercury Cougar XR-7 Hardtop",
        short_name="1970 Mercury Cougar",
        make="Mercury", vehicle_type="car_street",
        folder_prefix="mercury-cougar-1970",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.98, wheel_od_m=0.67, axles=[(0.210, "pair"), (0.775, "pair")],
        ground_clear_m=0.15, track_frac=0.82,
        curb_lbs=3385, ref_mpg=15.0,
        subtitle="Classic American Pony-Muscle Hardtop · Hidden Headlamps & Electric-Shaver Grille",
        era="1970s American Pony/Muscle Car",
    ),
    dict(
        vid="panhard_dynamic_1937",
        name="1937 Panhard et Levassor Dynamic",
        short_name="1937 Panhard Dynamic",
        make="Panhard", vehicle_type="car_street",
        folder_prefix="panhard-dynamic-1937",
        len_axis="x", up_axis="z", flip=False,
        L_m=4.86, wheel_od_m=0.70, axles=[(0.220, "pair"), (0.790, "pair")],
        ground_clear_m=0.18, track_frac=0.78,
        curb_lbs=3520, ref_mpg=16.0,
        subtitle="Louis Bionier Center-Steer Art-Deco Streamliner · Fully Skirted Fenders",
        era="1930s French Art-Deco Streamliner",
    ),
    dict(
        vid="peugeot_203_cabriolet_1952",
        name="1952 Peugeot 203 Cabriolet",
        short_name="1952 Peugeot 203 Cabriolet",
        make="Peugeot", vehicle_type="car_street",
        folder_prefix="peugeot-203-cabriolet-1952",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.35, wheel_od_m=0.65, axles=[(0.210, "pair"), (0.775, "pair")],
        ground_clear_m=0.18, track_frac=0.80,
        curb_lbs=2140, ref_mpg=27.0,
        subtitle="Open-Top Post-War French Fastback Cabriolet",
        era="1950s French Open-Top Classic",
    ),
    dict(
        vid="peugeot_203_berline_1956",
        name="1956 Peugeot 203 Berline Sedan",
        short_name="1956 Peugeot 203 Berline",
        make="Peugeot", vehicle_type="car_street",
        folder_prefix="peugeot-203-berline-1956",
        len_axis="x", up_axis="z", flip=False,
        L_m=4.35, wheel_od_m=0.65, axles=[(0.210, "pair"), (0.775, "pair")],
        ground_clear_m=0.18, track_frac=0.80,
        curb_lbs=2080, ref_mpg=29.0,
        subtitle="Streamlined Fastback 4-Door French Family Sedan (Direct A/B vs 203 Cabriolet!)",
        era="1950s French Fastback Sedan",
    ),
    dict(
        vid="peugeot_504_coupe_1976",
        name="1976 Peugeot 504 Coupe (Pininfarina)",
        short_name="1976 Peugeot 504 Coupe",
        make="Peugeot", vehicle_type="car_street",
        folder_prefix="peugeot-504-coupe-1976",
        len_axis="y", up_axis="z", flip=False,
        L_m=4.36, wheel_od_m=0.64, axles=[(0.210, "pair"), (0.780, "pair")],
        ground_clear_m=0.15, track_frac=0.82,
        curb_lbs=2650, ref_mpg=24.0,
        subtitle="Pininfarina Sculpted Italian-French GT Coupe",
        era="1970s Pininfarina GT Coupe",
    ),
    dict(
        vid="triumph_tr2_1954",
        name="1954 Triumph TR2 Roadster",
        short_name="1954 Triumph TR2",
        make="Triumph", vehicle_type="car_street",
        folder_prefix="triumph-tr2-1954",
        len_axis="y", up_axis="z", flip=False,
        L_m=3.84, wheel_od_m=0.61, axles=[(0.250, "pair"), (0.800, "pair")],
        ground_clear_m=0.15, track_frac=0.82,
        curb_lbs=1990, ref_mpg=28.0,
        subtitle="Classic 100-mph British Open Sports Roadster (Jabbeke Speed Record Car!)",
        era="1950s British Sports Roadster",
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
    idx_map = {"x": 0, "y": 1, "z": 2}
    ax_l = idx_map[len_axis]
    ax_z = idx_map[up_axis]
    ax_w = ({0, 1, 2} - {ax_l, ax_z}).pop()

    v = mesh.vertices.copy()
    lmin, lmax = float(v[:, ax_l].min()), float(v[:, ax_l].max())
    wmid = 0.5 * float(v[:, ax_w].min() + v[:, ax_w].max())
    zmin = float(v[:, ax_z].min())
    S = L_m / max(lmax - lmin, 1e-6)

    nx = (lmax - v[:, ax_l]) * S if flip else (v[:, ax_l] - lmin) * S
    ny = (v[:, ax_w] - wmid) * S
    nz = (v[:, ax_z] - zmin) * S

    R = np.zeros((3, 3))
    R[0, ax_l] = -1.0 if flip else 1.0
    R[1, ax_w] = 1.0
    R[2, ax_z] = 1.0
    faces = mesh.faces.copy() if np.linalg.det(R) > 0 else mesh.faces[:, ::-1].copy()

    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=faces, process=True)
    out.fix_normals()
    return out


def prepare_canonical_wheel(wheel_path: Path, od_m: float) -> trimesh.Trimesh:
    raw = trimesh.load(str(wheel_path), force="mesh")
    comps = raw.split(only_watertight=False)
    if len(comps) > 1:
        raw = max(comps, key=lambda c: len(c.faces))
    if len(raw.faces) > 3600:
        raw = pv_decimate(raw, 2800)
    w = raw.copy()
    w.apply_translation(-w.centroid)
    thin_ax = int(np.argmin(w.extents))
    if thin_ax == 0:
        w.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 0, 1]))
    elif thin_ax == 2:
        w.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    cur_od = max(float(w.extents[0]), float(w.extents[2]), 1e-6)
    w.apply_scale(od_m / cur_od)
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
    return {
        "part_id": part_id,
        "stl_path": str(out_stl),
        "tris": int(len(mesh.faces)),
        "L": round(float(mesh.extents[0]), 4),
        "W": round(float(mesh.extents[1]), 4),
        "H": round(float(mesh.extents[2]), 4),
        "bmin": [round(float(x), 4) for x in mesh.bounds[0]],
        "bmax": [round(float(x), 4) for x in mesh.bounds[1]],
    }


def build_vehicle(spec: dict, idx: int, total: int) -> tuple[trimesh.Trimesh, dict]:
    vid = spec["vid"]
    folder = find_folder(spec["folder_prefix"])
    stls = sorted(set(
        glob.glob(str(folder / "**" / "*.stl"), recursive=True)
        + glob.glob(str(folder / "**" / "*.STL"), recursive=True)
    ))
    wheel_files = [Path(s) for s in stls if "wheel" in os.path.basename(s).lower()]

    if spec.get("special_builder") == "white_labatts":
        tr_p = [Path(s) for s in stls if os.path.basename(s) == "White_Tractor.stl"][0]
        tl_p = [Path(s) for s in stls if os.path.basename(s) == "White_Trailer.stl"][0]
        tr_m = trimesh.load(str(tr_p), force="mesh")
        if len(tr_m.faces) > 100000:
            tr_m = pv_decimate(tr_m, 95000)
        tl_m = trimesh.load(str(tl_p), force="mesh")
        # Couple trailer kingpin cleanly onto tractor fifth-wheel saddle, aligned flush at roof!
        tl_m.apply_translation([-180.0, 0.0, -5.0])
        body_raw = trimesh.util.concatenate([tr_m, tl_m])
    else:
        inc = spec.get("include_exact")
        if inc:
            inc_low = {x.lower() for x in inc}
            body_files = [Path(s) for s in stls if os.path.basename(s).lower() in inc_low]
        else:
            body_files = []
            for s in stls:
                bn = os.path.basename(s).lower()
                if "wheel" in bn or "mirror" in bn or bn.endswith("_front.stl") or bn.endswith("_back.stl"):
                    continue
                body_files.append(Path(s))
        if not body_files:
            raise RuntimeError(f"No body STL found for {vid} in {folder}")
        raw_bodies = [trimesh.load(str(p), force="mesh") for p in body_files]
        body_raw = raw_bodies[0] if len(raw_bodies) == 1 else trimesh.util.concatenate(raw_bodies)

    if len(body_raw.faces) > 135000:
        body_raw = pv_decimate(body_raw, 120000)

    body = orient_body(body_raw, spec["len_axis"], spec["up_axis"], spec["flip"], spec["L_m"])
    L = float(body.extents[0])
    W = float(body.extents[1])
    half_w = 0.5 * W

    parts = []
    axle_x_list = []
    track_m = round(W * 0.80, 4)

    if spec["wheel_od_m"] > 0 and spec["axles"]:
        # Fallback to Louisdioramas standard wheel if folder didn't bundle one
        if not wheel_files:
            fb = list(RAW_ROOT.glob("**/Nash_Ambassador_1950_Wheel.stl"))
            if fb:
                wheel_files = [fb[0]]
    if spec["wheel_od_m"] > 0 and spec["axles"] and wheel_files:
        gc = float(spec["ground_clear_m"])
        body.apply_translation([0.0, 0.0, gc])
        parts.append(body)

        pan_z0 = gc
        pan_z1 = gc + min(0.08, max(0.03, spec["wheel_od_m"] * 0.12))
        parts.append(make_box(0.10 * L, 0.90 * L, -0.70 * half_w, 0.70 * half_w, pan_z0, pan_z1))

        wh_proto = prepare_canonical_wheel(wheel_files[0], spec["wheel_od_m"])
        r_w = 0.5 * float(wh_proto.extents[2])
        wh_half_thick = 0.5 * float(wh_proto.extents[1])
        z_axle = r_w - 0.008
        if float(spec["track_frac"]) > 1.0:
            # Open-wheel F1 (e.g. W196 Monoposto): tires sit cleanly outside the narrow fuselage
            y_center = half_w * float(spec["track_frac"]) + 0.5 * wh_half_thick
        else:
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
        full = body
        axle_x_list = [round(0.21 * L, 4), round(0.78 * L, 4)]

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
        f"[{idx:02d}/{total}] {vid:30s} | {info['tris']:7,d} tris | "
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
    print(f"Registered {len(records)} Batch 7 base vehicles in {DB_PATH}", flush=True)


def render_qa_sheets(built: list[tuple[dict, trimesh.Trimesh, dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_page = 10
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
        out_p = QA_DIR / f"qa7_page{page+1}.png"
        fig.savefig(str(out_p), facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"SAVED QA SHEET: {out_p}", flush=True)


def main() -> None:
    import sys
    only_vids = set(sys.argv[1:])
    manifest_p = QA_DIR / "batch7_manifest.json"
    manifest = json.loads(manifest_p.read_text()) if (only_vids and manifest_p.exists()) else {}
    built = []
    db_records = []
    specs_to_run = [s for s in BATCH7_SPECS if (not only_vids or s["vid"] in only_vids)]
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
    render_qa_sheets(built)
    print(f"ALL {total} BATCH 7 VEHICLES BUILT & QA-RENDERED!", flush=True)


if __name__ == "__main__":
    main()
