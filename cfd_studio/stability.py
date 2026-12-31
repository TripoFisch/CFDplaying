"""Aircraft-style Weight & Balance, 3D CG, Off-Camber Tip-Over, and Crosswind Rollover Stability engine."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .config import AIR_DENSITY
from .geometry import (
    TIRE_PRESETS,
    apply_canonical_transform,
    apply_stance_to_mod_offset,
    normalize_stance,
    resolve_part_transform,
    stance_body_lift_m,
)

LBS_TO_KG = 0.45359237
G_ACCEL = 9.80665
M_TO_IN = 39.3700787
MPH_TO_MS = 0.44704

# Multi-vehicle published & CAD-measured baseline parameters
VEHICLE_SPECS: dict[str, dict[str, Any]] = {
    "ridgeline_mk2": {
        "id": "ridgeline_mk2",
        "base_part_id": "2dba0a5255",
        "name": "2020 Honda Ridgeline AWD (Mk2)",
        "short_name": "2020 Honda Ridgeline",
        "subtitle": "2020 Mk2 AWD · 5-ft Bed · Unibody Pickup",
        "curb_weight_lbs": 4480.0,
        "gvwr_lbs": 6019.0,
        "front_gawr_lbs": 3197.0,
        "rear_gawr_lbs": 3263.0,
        "roof_dynamic_limit_lbs": 165.0,
        "front_weight_frac": 0.58,
        "stock_cg_height_m": 0.648,
        "x_front_axle_m": 0.9684,
        "x_rear_axle_m": 4.1293,
        "stock_track_m": 1.684,
        "unsprung_wheels_lbs": 240.0,
        "roll_stiffness_nm_rad": 65000.0,
        "roll_center_z_m": 0.30,
        "tire_sidewall_factor": 0.95,
        "max_susp_roll_deg": 16.0,
        "base_side_area_m2": 5.35,
        "base_side_cp_x_m": 2.48,
        "base_side_cp_z_m": 0.96,
        "base_ref_area_m2": 2.98,
        "ref_mpg": 21.0,
        "stock_tire_label": "Stock 29.6\" Tires",
        "source_credit": "",
    },
    "tacoma_2024": {
        "id": "tacoma_2024",
        "base_part_id": "tacoma2024",
        "name": "2024 Toyota Tacoma TRD Sport 4WD",
        "short_name": "2024 Toyota Tacoma",
        "subtitle": "4th Gen (2024–2026) Double Cab · 5-ft Bed · Body-on-Frame",
        "curb_weight_lbs": 4530.0,
        "gvwr_lbs": 6005.0,
        "front_gawr_lbs": 3195.0,
        "rear_gawr_lbs": 3420.0,
        "roof_dynamic_limit_lbs": 165.0,
        "front_weight_frac": 0.57,
        "stock_cg_height_m": 0.705,
        "x_front_axle_m": 0.8658,
        "x_rear_axle_m": 4.2428,
        "stock_track_m": 1.679,
        "unsprung_wheels_lbs": 280.0,
        "roll_stiffness_nm_rad": 62000.0,
        "roll_center_z_m": 0.34,
        "tire_sidewall_factor": 0.94,
        "max_susp_roll_deg": 17.0,
        "base_side_area_m2": 5.55,
        "base_side_cp_x_m": 2.55,
        "base_side_cp_z_m": 1.02,
        "base_ref_area_m2": 3.12,
        "ref_mpg": 20.0,
        "stock_tire_label": "Stock 31.6\" Tires",
        "source_credit": "https://cults3d.com/en/3d-model/game/toyota-tacoma-trd-sport-2024",
    },
    "civic_1991": {
        "id": "civic_1991",
        "base_part_id": "civic1991",
        "name": "1991 Honda Civic Sedan (4th-Gen EF)",
        "short_name": "1991 Honda Civic",
        "subtitle": "4th Gen (1988–1991) EF · 4-Door Compact Sedan",
        "curb_weight_lbs": 2262.0,
        "gvwr_lbs": 3195.0,
        "front_gawr_lbs": 1765.0,
        "rear_gawr_lbs": 1520.0,
        "roof_dynamic_limit_lbs": 110.0,
        "front_weight_frac": 0.61,
        "stock_cg_height_m": 0.505,
        "x_front_axle_m": 0.7849,
        "x_rear_axle_m": 3.2864,
        "stock_track_m": 1.4712,
        "unsprung_wheels_lbs": 140.0,
        "roll_stiffness_nm_rad": 48000.0,
        "roll_center_z_m": 0.18,
        "tire_sidewall_factor": 0.96,
        "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 3.65,
        "base_side_cp_x_m": 2.05,
        "base_side_cp_z_m": 0.72,
        "base_ref_area_m2": 1.92,
        "ref_mpg": 33.0,
        "stock_tire_label": "Stock 21.6\" Tires",
        "source_credit": "https://cults3d.com/en/3d-model/various/honda-civic-sedan-1991",
    },
    "wrangler_2022": {
        "id": "wrangler_2022",
        "base_part_id": "wrangler2022",
        "name": "2022 Jeep Wrangler 2-Door (JL)",
        "short_name": "2022 Jeep Wrangler",
        "subtitle": "JL (2018–2026) 2-Door Hardtop · Solid-Axle 4x4",
        "curb_weight_lbs": 4150.0,
        "gvwr_lbs": 5000.0,
        "front_gawr_lbs": 2775.0,
        "rear_gawr_lbs": 2800.0,
        "roof_dynamic_limit_lbs": 150.0,
        "front_weight_frac": 0.52,
        "stock_cg_height_m": 0.735,
        "x_front_axle_m": 0.8189,
        "x_rear_axle_m": 3.2795,
        "stock_track_m": 1.7888,
        "unsprung_wheels_lbs": 310.0,
        "roll_stiffness_nm_rad": 54000.0,
        "roll_center_z_m": 0.42,
        "tire_sidewall_factor": 0.93,
        "max_susp_roll_deg": 18.0,
        "base_side_area_m2": 5.10,
        "base_side_cp_x_m": 2.18,
        "base_side_cp_z_m": 1.06,
        "base_ref_area_m2": 2.95,
        "ref_mpg": 21.0,
        "stock_tire_label": "Stock 33.5\" Tires",
        "source_credit": "https://cults3d.com/en/3d-model/game/jeep-wrangler-2door-2022",
    },
    "forester_2017": {
        "id": "forester_2017",
        "base_part_id": "forester2017",
        "name": "2017 Subaru Forester (4th-Gen SJ)",
        "short_name": "2017 Subaru Forester",
        "subtitle": "4th Gen (2014–2018) SJ · Symmetrical AWD Crossover SUV",
        "curb_weight_lbs": 3395.0,
        "gvwr_lbs": 4480.0,
        "front_gawr_lbs": 2400.0,
        "rear_gawr_lbs": 2400.0,
        "roof_dynamic_limit_lbs": 150.0,
        "front_weight_frac": 0.56,
        "stock_cg_height_m": 0.615,
        "x_front_axle_m": 0.9582,
        "x_rear_axle_m": 3.5982,
        "stock_track_m": 1.5258,
        "unsprung_wheels_lbs": 185.0,
        "roll_stiffness_nm_rad": 56000.0,
        "roll_center_z_m": 0.25,
        "tire_sidewall_factor": 0.95,
        "max_susp_roll_deg": 15.0,
        "base_side_area_m2": 4.45,
        "base_side_cp_x_m": 2.28,
        "base_side_cp_z_m": 0.90,
        "base_ref_area_m2": 2.68,
        "ref_mpg": 30.0,
        "stock_tire_label": "Stock 27.5\" Tires",
        "source_credit": "https://cults3d.com/en/3d-model/gadget/subaru-forester-2017",
    },
    "raptor_2022": {
        "id": "raptor_2022",
        "base_part_id": "raptor2022",
        "name": "2022 Ford F-150 Raptor (Gen 3)",
        "short_name": "2022 Ford F-150 Raptor",
        "subtitle": "Gen 3 SuperCrew 4WD · Widebody Off-Road Full-Size Pickup",
        "curb_weight_lbs": 5740.0,
        "gvwr_lbs": 7150.0,
        "front_gawr_lbs": 3750.0,
        "rear_gawr_lbs": 3850.0,
        "roof_dynamic_limit_lbs": 165.0,
        "front_weight_frac": 0.56,
        "stock_cg_height_m": 0.785,
        "x_front_axle_m": 0.9577,
        "x_rear_axle_m": 4.6507,
        "stock_track_m": 1.7586,
        "unsprung_wheels_lbs": 380.0,
        "roll_stiffness_nm_rad": 64000.0,
        "roll_center_z_m": 0.39,
        "tire_sidewall_factor": 0.92,
        "max_susp_roll_deg": 18.0,
        "base_side_area_m2": 6.45,
        "base_side_cp_x_m": 2.85,
        "base_side_cp_z_m": 1.08,
        "base_ref_area_m2": 3.68,
        "ref_mpg": 16.0,
        "stock_tire_label": "Stock 36.1\" Tires",
        "source_credit": "https://cults3d.com/en/3d-model/game/raptor-2022",
    },
    "silverado_2022": {
        "id": "silverado_2022",
        "base_part_id": "silverado2022",
        "name": "2022 Chevrolet Silverado 1500",
        "short_name": "2022 Chevy Silverado 1500",
        "subtitle": "T1XX Crew Cab Short Bed 4WD · Full-Size Pickup",
        "curb_weight_lbs": 5250.0,
        "gvwr_lbs": 7100.0,
        "front_gawr_lbs": 3800.0,
        "rear_gawr_lbs": 3800.0,
        "roof_dynamic_limit_lbs": 165.0,
        "front_weight_frac": 0.57,
        "stock_cg_height_m": 0.765,
        "x_front_axle_m": 0.9938,
        "x_rear_axle_m": 4.7378,
        "stock_track_m": 1.6972,
        "unsprung_wheels_lbs": 340.0,
        "roll_stiffness_nm_rad": 68000.0,
        "roll_center_z_m": 0.37,
        "tire_sidewall_factor": 0.93,
        "max_susp_roll_deg": 17.0,
        "base_side_area_m2": 6.50,
        "base_side_cp_x_m": 2.90,
        "base_side_cp_z_m": 1.09,
        "base_ref_area_m2": 3.62,
        "ref_mpg": 19.0,
        "stock_tire_label": "Stock 35.4\" Tires",
        "source_credit": "https://cults3d.com/en/3d-model/various/chevrolet-silverado-1500-2022",
    },
    "gladiator_2020": {
        "id": "gladiator_2020",
        "base_part_id": "gladiator2020",
        "name": "2020 Jeep Gladiator (JT)",
        "short_name": "2020 Jeep Gladiator",
        "subtitle": "JT Crew Cab 5-ft Bed · Solid-Axle Midsize 4x4 Pickup",
        "curb_weight_lbs": 4850.0,
        "gvwr_lbs": 6250.0,
        "front_gawr_lbs": 3100.0,
        "rear_gawr_lbs": 3750.0,
        "roof_dynamic_limit_lbs": 150.0,
        "front_weight_frac": 0.54,
        "stock_cg_height_m": 0.760,
        "x_front_axle_m": 0.7548,
        "x_rear_axle_m": 4.2418,
        "stock_track_m": 1.9202,
        "unsprung_wheels_lbs": 350.0,
        "roll_stiffness_nm_rad": 58000.0,
        "roll_center_z_m": 0.42,
        "tire_sidewall_factor": 0.92,
        "max_susp_roll_deg": 18.0,
        "base_side_area_m2": 5.80,
        "base_side_cp_x_m": 2.65,
        "base_side_cp_z_m": 1.07,
        "base_ref_area_m2": 3.25,
        "ref_mpg": 21.0,
        "stock_tire_label": "Stock 36.6\" Tires",
        "source_credit": "https://cults3d.com/en/users/Andrey_Bezrodny/creations",
    },
    "bronco_1987": {
        "id": "bronco_1987",
        "base_part_id": "bronco1987",
        "name": "1987 Ford Bronco (4th-Gen Full-Size)",
        "short_name": "1987 Ford Bronco",
        "subtitle": "4th Gen Bricknose · Full-Size 2-Door 4x4 Hardtop SUV",
        "curb_weight_lbs": 4520.0,
        "gvwr_lbs": 6050.0,
        "front_gawr_lbs": 3150.0,
        "rear_gawr_lbs": 3450.0,
        "roof_dynamic_limit_lbs": 150.0,
        "front_weight_frac": 0.54,
        "stock_cg_height_m": 0.740,
        "x_front_axle_m": 0.8613,
        "x_rear_axle_m": 3.5203,
        "stock_track_m": 1.6268,
        "unsprung_wheels_lbs": 270.0,
        "roll_stiffness_nm_rad": 56000.0,
        "roll_center_z_m": 0.36,
        "tire_sidewall_factor": 0.93,
        "max_susp_roll_deg": 18.0,
        "base_side_area_m2": 5.45,
        "base_side_cp_x_m": 2.35,
        "base_side_cp_z_m": 1.02,
        "base_ref_area_m2": 3.20,
        "ref_mpg": 14.0,
        "stock_tire_label": "Stock 29.7\" Tires",
        "source_credit": "https://cults3d.com/en/users/Andrey_Bezrodny/creations",
    },
    "f150_1987": {
        "id": "f150_1987",
        "base_part_id": "f150_1987",
        "name": "1987 Ford F-150 SuperCab (8th-Gen)",
        "short_name": "1987 Ford F-150 SuperCab",
        "subtitle": "8th Gen Bricknose · SuperCab Full-Size Pickup",
        "curb_weight_lbs": 4380.0,
        "gvwr_lbs": 6250.0,
        "front_gawr_lbs": 3200.0,
        "rear_gawr_lbs": 3550.0,
        "roof_dynamic_limit_lbs": 150.0,
        "front_weight_frac": 0.57,
        "stock_cg_height_m": 0.720,
        "x_front_axle_m": 0.8607,
        "x_rear_axle_m": 4.3867,
        "stock_track_m": 1.6256,
        "unsprung_wheels_lbs": 270.0,
        "roll_stiffness_nm_rad": 60000.0,
        "roll_center_z_m": 0.35,
        "tire_sidewall_factor": 0.93,
        "max_susp_roll_deg": 17.0,
        "base_side_area_m2": 5.95,
        "base_side_cp_x_m": 2.75,
        "base_side_cp_z_m": 1.00,
        "base_ref_area_m2": 3.18,
        "ref_mpg": 15.0,
        "stock_tire_label": "Stock 29.7\" Tires",
        "source_credit": "https://cults3d.com/en/users/Andrey_Bezrodny/creations",
    },
    "f350_1987": {
        "id": "f350_1987",
        "base_part_id": "f350_1987",
        "name": "1987 Ford F-350 Crew Cab Dually",
        "short_name": "1987 Ford F-350 Dually",
        "subtitle": "8th Gen Bricknose · 1-Ton Crew Cab Long Bed Dual-Rear-Wheel",
        "curb_weight_lbs": 5850.0,
        "gvwr_lbs": 10000.0,
        "front_gawr_lbs": 4400.0,
        "rear_gawr_lbs": 6830.0,
        "roof_dynamic_limit_lbs": 165.0,
        "front_weight_frac": 0.55,
        "stock_cg_height_m": 0.770,
        "x_front_axle_m": 0.8664,
        "x_rear_axle_m": 5.1434,
        "stock_track_m": 1.6566,
        "unsprung_wheels_lbs": 450.0,
        "roll_stiffness_nm_rad": 85000.0,
        "roll_center_z_m": 0.38,
        "tire_sidewall_factor": 0.95,
        "max_susp_roll_deg": 15.0,
        "base_side_area_m2": 7.15,
        "base_side_cp_x_m": 3.15,
        "base_side_cp_z_m": 1.06,
        "base_ref_area_m2": 3.55,
        "ref_mpg": 12.0,
        "stock_tire_label": "Stock 31.6\" Dually Tires",
        "source_credit": "https://cults3d.com/en/3d-model/various/pickup-truck-f-350-crew-cab-1987",
    },
    "cherokee_1984": {
        "id": "cherokee_1984",
        "base_part_id": "cherokee1984",
        "name": "1984 Jeep Cherokee XJ 2-Door",
        "short_name": "1984 Jeep Cherokee XJ",
        "subtitle": "XJ 2-Door Unibody 4x4 · Classic Boxy Trail SUV",
        "curb_weight_lbs": 3150.0,
        "gvwr_lbs": 4600.0,
        "front_gawr_lbs": 2450.0,
        "rear_gawr_lbs": 2550.0,
        "roof_dynamic_limit_lbs": 150.0,
        "front_weight_frac": 0.55,
        "stock_cg_height_m": 0.655,
        "x_front_axle_m": 0.8936,
        "x_rear_axle_m": 3.4696,
        "stock_track_m": 1.5822,
        "unsprung_wheels_lbs": 230.0,
        "roll_stiffness_nm_rad": 52000.0,
        "roll_center_z_m": 0.34,
        "tire_sidewall_factor": 0.93,
        "max_susp_roll_deg": 17.0,
        "base_side_area_m2": 4.75,
        "base_side_cp_x_m": 2.25,
        "base_side_cp_z_m": 0.91,
        "base_ref_area_m2": 2.55,
        "ref_mpg": 18.0,
        "stock_tire_label": "Stock 28.3\" Tires",
        "source_credit": "https://cults3d.com/en/users/Andrey_Bezrodny/creations",
    },
    "elcamino_1974": {
        "id": "elcamino_1974",
        "base_part_id": "elcamino1974",
        "name": "1974 Chevrolet El Camino (4th-Gen)",
        "short_name": "1974 Chevy El Camino",
        "subtitle": "4th Gen Colonnade · Low-Slung Coupe Utility Pickup",
        "curb_weight_lbs": 3920.0,
        "gvwr_lbs": 5200.0,
        "front_gawr_lbs": 2650.0,
        "rear_gawr_lbs": 2850.0,
        "roof_dynamic_limit_lbs": 100.0,
        "front_weight_frac": 0.56,
        "stock_cg_height_m": 0.540,
        "x_front_axle_m": 1.0569,
        "x_rear_axle_m": 4.0029,
        "stock_track_m": 1.5404,
        "unsprung_wheels_lbs": 210.0,
        "roll_stiffness_nm_rad": 50000.0,
        "roll_center_z_m": 0.20,
        "tire_sidewall_factor": 0.94,
        "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.55,
        "base_side_cp_x_m": 2.65,
        "base_side_cp_z_m": 0.72,
        "base_ref_area_m2": 2.38,
        "ref_mpg": 14.0,
        "stock_tire_label": "Stock 26.0\" Tires",
        "source_credit": "https://cults3d.com/en/users/Andrey_Bezrodny/creations",
    },
    "plymouth_1958": {
        "id": "plymouth_1958",
        "base_part_id": "plymouth1958",
        "name": "1958 Plymouth Sport Suburban",
        "short_name": "1958 Plymouth Suburban",
        "subtitle": "Forward Look Tailfin Station Wagon · Full-Size Classic",
        "curb_weight_lbs": 3850.0,
        "gvwr_lbs": 5100.0,
        "front_gawr_lbs": 2550.0,
        "rear_gawr_lbs": 2750.0,
        "roof_dynamic_limit_lbs": 120.0,
        "front_weight_frac": 0.52,
        "stock_cg_height_m": 0.575,
        "x_front_axle_m": 0.8143,
        "x_rear_axle_m": 3.9133,
        "stock_track_m": 1.5306,
        "unsprung_wheels_lbs": 210.0,
        "roll_stiffness_nm_rad": 46000.0,
        "roll_center_z_m": 0.22,
        "tire_sidewall_factor": 0.92,
        "max_susp_roll_deg": 16.0,
        "base_side_area_m2": 5.35,
        "base_side_cp_x_m": 2.75,
        "base_side_cp_z_m": 0.80,
        "base_ref_area_m2": 2.52,
        "ref_mpg": 15.0,
        "stock_tire_label": "Stock 26.5\" Tires",
        "source_credit": "https://cults3d.com/en/users/Andrey_Bezrodny/creations",
    },
    "plymouth_1950": {
        "id": "plymouth_1950",
        "base_part_id": "plymouth1950",
        "name": "1950 Plymouth Suburban Wagon (P19)",
        "short_name": "1950 Plymouth Wagon",
        "subtitle": "Post-War All-Steel 2-Door Station Wagon · Classic Rounded Aero",
        "curb_weight_lbs": 3120.0,
        "gvwr_lbs": 4250.0,
        "front_gawr_lbs": 2150.0,
        "rear_gawr_lbs": 2300.0,
        "roof_dynamic_limit_lbs": 100.0,
        "front_weight_frac": 0.53,
        "stock_cg_height_m": 0.625,
        "x_front_axle_m": 0.7106,
        "x_rear_axle_m": 3.5296,
        "stock_track_m": 1.3700,
        "unsprung_wheels_lbs": 190.0,
        "roll_stiffness_nm_rad": 42000.0,
        "roll_center_z_m": 0.25,
        "tire_sidewall_factor": 0.91,
        "max_susp_roll_deg": 17.0,
        "base_side_area_m2": 4.95,
        "base_side_cp_x_m": 2.30,
        "base_side_cp_z_m": 0.86,
        "base_ref_area_m2": 2.48,
        "ref_mpg": 17.0,
        "stock_tire_label": "Stock 27.3\" Tires",
        "source_credit": "https://cults3d.com/en/3d-model/various/plymouth-suburban-wagon-1950",
    },
    "caterham_r500": {
        "id": "caterham_r500",
        "base_part_id": "caterham2008",
        "name": "2008 Caterham Superlight Seven R500",
        "short_name": "2008 Caterham Seven R500",
        "subtitle": "Open-Wheel Track Roadster · 1,115 lbs · Aeroscreen",
        "curb_weight_lbs": 1115.0,
        "gvwr_lbs": 1650.0,
        "front_gawr_lbs": 850.0,
        "rear_gawr_lbs": 900.0,
        "roof_dynamic_limit_lbs": 0.0,
        "front_weight_frac": 0.48,
        "stock_cg_height_m": 0.360,
        "x_front_axle_m": 0.42,
        "x_rear_axle_m": 2.64,
        "stock_track_m": 1.390,
        "unsprung_wheels_lbs": 110.0,
        "roll_stiffness_nm_rad": 36000.0,
        "roll_center_z_m": 0.12,
        "tire_sidewall_factor": 0.98,
        "max_susp_roll_deg": 7.0,
        "base_side_area_m2": 1.75,
        "base_side_cp_x_m": 1.55,
        "base_side_cp_z_m": 0.48,
        "base_ref_area_m2": 1.05,
        "ref_mpg": 28.0,
        "stock_tire_label": "Stock 22.8\" Track Tires",
        "source_credit": "https://cults3d.com/en/users/Vheelers/3d-models",
    },
    "kenworth_k100": {
        "id": "kenworth_k100",
        "base_part_id": "kwk100_1986",
        "name": "1986 Kenworth K100 Aerodyne COE",
        "short_name": "1986 Kenworth K100 COE",
        "subtitle": "Class 8 Raised-Roof Cabover Tractor · Tandem 6x4 (Bobtail or 53' Van)",
        "curb_weight_lbs": 16800.0,
        "gvwr_lbs": 80000.0,
        "front_gawr_lbs": 12000.0,
        "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 400.0,
        "front_weight_frac": 0.56,
        "stock_cg_height_m": 1.22,
        "x_front_axle_m": 0.85,
        "x_rear_axle_m": 5.75,
        "stock_track_m": 2.08,
        "unsprung_wheels_lbs": 2200.0,
        "roll_stiffness_nm_rad": 240000.0,
        "roll_center_z_m": 0.56,
        "tire_sidewall_factor": 0.93,
        "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 13.5,
        "base_side_cp_x_m": 2.95,
        "base_side_cp_z_m": 1.65,
        "base_ref_area_m2": 8.60,
        "ref_mpg": 6.2,
        "stock_tire_label": "Stock 11R22.5 (41.5\")",
        "source_credit": "https://cults3d.com/en/users/Vheelers/3d-models",
    },
    "freightliner_fla": {
        "id": "freightliner_fla",
        "base_part_id": "fl_fla_1990",
        "name": "1990 Freightliner FLA Cabover",
        "short_name": "1990 Freightliner FLA COE",
        "subtitle": "Class 8 Classic Flat-Front Cabover Tractor · Tandem 6x4 (Bobtail or 53' Van)",
        "curb_weight_lbs": 16500.0,
        "gvwr_lbs": 80000.0,
        "front_gawr_lbs": 12000.0,
        "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 400.0,
        "front_weight_frac": 0.56,
        "stock_cg_height_m": 1.18,
        "x_front_axle_m": 0.85,
        "x_rear_axle_m": 5.95,
        "stock_track_m": 2.08,
        "unsprung_wheels_lbs": 2200.0,
        "roll_stiffness_nm_rad": 235000.0,
        "roll_center_z_m": 0.55,
        "tire_sidewall_factor": 0.93,
        "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 12.8,
        "base_side_cp_x_m": 2.90,
        "base_side_cp_z_m": 1.55,
        "base_ref_area_m2": 8.20,
        "ref_mpg": 6.0,
        "stock_tire_label": "Stock 11R22.5 (41.5\")",
        "source_credit": "https://cults3d.com/en/3d-model/various/freightliner-fla-truck",
    },
    "freightliner_century": {
        "id": "freightliner_century",
        "base_part_id": "fl_century_2004",
        "name": "2004 Freightliner Century Evo",
        "short_name": "2004 Freightliner Century",
        "subtitle": "Class 8 Sloped-Hood Aero Conventional · Tandem 6x4 (Bobtail or 53' Van)",
        "curb_weight_lbs": 17600.0,
        "gvwr_lbs": 80000.0,
        "front_gawr_lbs": 12000.0,
        "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 400.0,
        "front_weight_frac": 0.55,
        "stock_cg_height_m": 1.25,
        "x_front_axle_m": 1.40,
        "x_rear_axle_m": 6.80,
        "stock_track_m": 2.08,
        "unsprung_wheels_lbs": 2200.0,
        "roll_stiffness_nm_rad": 255000.0,
        "roll_center_z_m": 0.56,
        "tire_sidewall_factor": 0.93,
        "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 16.5,
        "base_side_cp_x_m": 3.80,
        "base_side_cp_z_m": 1.80,
        "base_ref_area_m2": 9.30,
        "ref_mpg": 6.8,
        "stock_tire_label": "Stock 11R22.5 (41.5\")",
        "source_credit": "https://cults3d.com/en/users/Vheelers/3d-models",
    },
    "freightliner_coronado": {
        "id": "freightliner_coronado",
        "base_part_id": "fl_coronado_2012",
        "name": "2012 Freightliner Coronado",
        "short_name": "2012 Freightliner Coronado",
        "subtitle": "Class 8 Classic Long-Nose Conventional · Tandem 6x4 (Bobtail or 53' Van)",
        "curb_weight_lbs": 18400.0,
        "gvwr_lbs": 80000.0,
        "front_gawr_lbs": 12000.0,
        "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 400.0,
        "front_weight_frac": 0.55,
        "stock_cg_height_m": 1.26,
        "x_front_axle_m": 1.00,
        "x_rear_axle_m": 6.95,
        "stock_track_m": 2.08,
        "unsprung_wheels_lbs": 2200.0,
        "roll_stiffness_nm_rad": 260000.0,
        "roll_center_z_m": 0.56,
        "tire_sidewall_factor": 0.93,
        "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 16.8,
        "base_side_cp_x_m": 3.90,
        "base_side_cp_z_m": 1.75,
        "base_ref_area_m2": 9.40,
        "ref_mpg": 6.4,
        "stock_tire_label": "Stock 11R22.5 (41.5\")",
        "source_credit": "https://cults3d.com/en/3d-model/various/freightliner-coronado-truck",
    },
    "freightliner_cascadia": {
        "id": "freightliner_cascadia",
        "base_part_id": "fl_cascadia_2016",
        "name": "2016 Freightliner Cascadia Evo",
        "short_name": "2016 Freightliner Cascadia",
        "subtitle": "Class 8 Modern High-Roof Aero Tractor · Tandem 6x4 (Bobtail or 53' Van)",
        "curb_weight_lbs": 17800.0,
        "gvwr_lbs": 80000.0,
        "front_gawr_lbs": 12000.0,
        "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 400.0,
        "front_weight_frac": 0.55,
        "stock_cg_height_m": 1.24,
        "x_front_axle_m": 1.40,
        "x_rear_axle_m": 6.45,
        "stock_track_m": 2.08,
        "unsprung_wheels_lbs": 2200.0,
        "roll_stiffness_nm_rad": 265000.0,
        "roll_center_z_m": 0.56,
        "tire_sidewall_factor": 0.93,
        "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 16.0,
        "base_side_cp_x_m": 3.65,
        "base_side_cp_z_m": 1.78,
        "base_ref_area_m2": 9.10,
        "ref_mpg": 7.4,
        "stock_tire_label": "Stock 11R22.5 (41.5\")",
        "source_credit": "https://cults3d.com/en/users/Vheelers/3d-models",
    },
    "superfastmatt_sf1": {
        "id": "superfastmatt_sf1",
        "base_part_id": "sfm_sf1_2025",
        "name": "2025 SuperFastMatt SF1 Land Speed Streamliner",
        "short_name": "2025 SuperFastMatt SF1",
        "subtitle": "Bonneville SCTA I/FS (270 mph) & K/FS (207 mph) Record Streamliner · Sealed Kamm-Tail",
        "curb_weight_lbs": 1350.0,
        "gvwr_lbs": 1650.0,
        "front_gawr_lbs": 800.0,
        "rear_gawr_lbs": 900.0,
        "roof_dynamic_limit_lbs": 0.0,
        "front_weight_frac": 0.48,
        "stock_cg_height_m": 0.34,
        "x_front_axle_m": 0.97,
        "x_rear_axle_m": 4.91,
        "stock_track_m": 0.36,
        "unsprung_wheels_lbs": 110.0,
        "roll_stiffness_nm_rad": 95000.0,
        "roll_center_z_m": 0.16,
        "tire_sidewall_factor": 0.98,
        "max_susp_roll_deg": 4.0,
        "base_side_area_m2": 3.45,
        "base_side_cp_x_m": 3.55,
        "base_side_cp_z_m": 0.44,
        "base_ref_area_m2": 0.41,
        "ref_mpg": 45.0,
        "stock_tire_label": "Stock 19.7\" Bonneville Tires",
        "source_credit": "https://www.instagram.com/p/DPUe5M3Eivd/",
    },
    "sprinter_2006": {
        "id": "sprinter_2006",
        "vehicle_type": "vans",
        "base_part_id": "sprinter_2006",
        "name": "2006 Mercedes-Benz Sprinter 2500 (158\" High Roof)",
        "short_name": "2006 Mercedes Sprinter",
        "subtitle": "1st-Gen T1N (2006) · 158\" WB High Roof Cargo/Camper Van",
        "curb_weight_lbs": 5050.0,
        "gvwr_lbs": 8550.0,
        "front_gawr_lbs": 3860.0,
        "rear_gawr_lbs": 5360.0,
        "roof_dynamic_limit_lbs": 330.0,
        "front_weight_frac": 0.55,
        "stock_cg_height_m": 0.92,
        "x_front_axle_m": 1.057,
        "x_rear_axle_m": 5.228,
        "stock_track_m": 1.70,
        "unsprung_wheels_lbs": 280.0,
        "roll_stiffness_nm_rad": 82000.0,
        "roll_center_z_m": 0.36,
        "tire_sidewall_factor": 0.94,
        "max_susp_roll_deg": 15.0,
        "base_side_area_m2": 14.2,
        "base_side_cp_x_m": 3.45,
        "base_side_cp_z_m": 1.38,
        "base_ref_area_m2": 4.55,
        "ref_mpg": 22.0,
        "stock_tire_label": "Stock 29.2\" (LT225/75R16)",
        "source_credit": "https://www.printables.com/model/1282933-mercedes-benz-sprinter-van-187-scale",
    },
    "porsche_356a_speedster": {
        "id": "porsche_356a_speedster",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_356a_speedster",
        "name": "1956 Porsche 356A Speedster",
        "short_name": "1956 Porsche 356A Speedster",
        "subtitle": "Classic Open-Top Roadster · Low Speedster Windshield · Rear-Engine Flat-4",
        "curb_weight_lbs": 1675.0,
        "gvwr_lbs": 2200.0,
        "front_gawr_lbs": 980.0,
        "rear_gawr_lbs": 1350.0,
        "roof_dynamic_limit_lbs": 0.0,
        "front_weight_frac": 0.42,
        "stock_cg_height_m": 0.43,
        "x_front_axle_m": 0.94,
        "x_rear_axle_m": 3.04,
        "stock_track_m": 1.30,
        "unsprung_wheels_lbs": 120.0,
        "roll_stiffness_nm_rad": 42000.0,
        "roll_center_z_m": 0.16,
        "tire_sidewall_factor": 0.95,
        "max_susp_roll_deg": 11.0,
        "base_side_area_m2": 3.15,
        "base_side_cp_x_m": 1.98,
        "base_side_cp_z_m": 0.56,
        "base_ref_area_m2": 1.52,
        "ref_mpg": 28.0,
        "stock_tire_label": "Stock 24.5\" (165R15)",
        "source_credit": "https://cults3d.com/en/3d-model/game/porsche-356-a-speedster-1956",
    },
    "porsche_356b": {
        "id": "porsche_356b",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_356b",
        "name": "1961 Porsche 356B T5 Coupe",
        "short_name": "1961 Porsche 356B Coupe",
        "subtitle": "Classic Fastback Teardrop Coupe · Raised B-Series Bumpers · Rear-Engine Flat-4",
        "curb_weight_lbs": 1985.0,
        "gvwr_lbs": 2645.0,
        "front_gawr_lbs": 1120.0,
        "rear_gawr_lbs": 1580.0,
        "roof_dynamic_limit_lbs": 75.0,
        "front_weight_frac": 0.42,
        "stock_cg_height_m": 0.46,
        "x_front_axle_m": 0.96,
        "x_rear_axle_m": 3.06,
        "stock_track_m": 1.306,
        "unsprung_wheels_lbs": 125.0,
        "roll_stiffness_nm_rad": 44000.0,
        "roll_center_z_m": 0.16,
        "tire_sidewall_factor": 0.95,
        "max_susp_roll_deg": 11.0,
        "base_side_area_m2": 3.62,
        "base_side_cp_x_m": 2.02,
        "base_side_cp_z_m": 0.64,
        "base_ref_area_m2": 1.68,
        "ref_mpg": 27.0,
        "stock_tire_label": "Stock 24.5\" (165R15)",
        "source_credit": "https://www.printables.com/model/1778831-tiny-porsche-356-mini-cars-series",
    },
    "porsche_356_racing": {
        "id": "porsche_356_racing",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_356_racing",
        "name": "1956 Porsche 356 Outlaw Racing Speedster",
        "short_name": "1956 Porsche 356 Racing",
        "subtitle": "Widebody Track Outlaw Speedster · Front Race Splitter & Rear GT Wing",
        "curb_weight_lbs": 1720.0,
        "gvwr_lbs": 2250.0,
        "front_gawr_lbs": 1000.0,
        "rear_gawr_lbs": 1350.0,
        "roof_dynamic_limit_lbs": 0.0,
        "front_weight_frac": 0.43,
        "stock_cg_height_m": 0.39,
        "x_front_axle_m": 0.92,
        "x_rear_axle_m": 3.02,
        "stock_track_m": 1.58,
        "unsprung_wheels_lbs": 140.0,
        "roll_stiffness_nm_rad": 78000.0,
        "roll_center_z_m": 0.14,
        "tire_sidewall_factor": 0.98,
        "max_susp_roll_deg": 7.0,
        "base_side_area_m2": 3.30,
        "base_side_cp_x_m": 2.02,
        "base_side_cp_z_m": 0.52,
        "base_ref_area_m2": 1.82,
        "ref_mpg": 22.0,
        "stock_tire_label": "Stock 24.8\" Race Slicks",
        "source_credit": "https://www.printables.com/model/1776754-porsche-356-speedster-1954-1958-racing",
    },
    "porsche_911": {
        "id": "porsche_911",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_911",
        "name": "1973 Porsche 911 Carrera Coupe",
        "short_name": "1973 Porsche 911 Coupe",
        "subtitle": "Classic Air-Cooled F-Model Coupe · Stock vs RS Ducktail vs GT3 Wing",
        "curb_weight_lbs": 2370.0,
        "gvwr_lbs": 3085.0,
        "front_gawr_lbs": 1350.0,
        "rear_gawr_lbs": 1850.0,
        "roof_dynamic_limit_lbs": 75.0,
        "front_weight_frac": 0.41,
        "stock_cg_height_m": 0.45,
        "x_front_axle_m": 0.90,
        "x_rear_axle_m": 3.17,
        "stock_track_m": 1.39,
        "unsprung_wheels_lbs": 150.0,
        "roll_stiffness_nm_rad": 58000.0,
        "roll_center_z_m": 0.16,
        "tire_sidewall_factor": 0.96,
        "max_susp_roll_deg": 9.5,
        "base_side_area_m2": 3.85,
        "base_side_cp_x_m": 2.15,
        "base_side_cp_z_m": 0.63,
        "base_ref_area_m2": 1.74,
        "ref_mpg": 21.0,
        "stock_tire_label": "Stock 24.8\" (205/55R16)",
        "source_credit": "https://www.printables.com/model/1191513-porsche-911-kit-card",
    },
    "delorean_dmc12": {
        "id": "delorean_dmc12",
        "vehicle_type": "car_track",
        "base_part_id": "delorean_dmc12",
        "name": "1981 DeLorean DMC-12",
        "short_name": "1981 DeLorean DMC-12",
        "subtitle": "Giugiaro Brushed Stainless Wedge · Rear-Engine V6 · 88 mph Wind Tunnel Lab",
        "curb_weight_lbs": 2712.0,
        "gvwr_lbs": 3285.0,
        "front_gawr_lbs": 1350.0,
        "rear_gawr_lbs": 2000.0,
        "roof_dynamic_limit_lbs": 0.0,
        "front_weight_frac": 0.38,
        "stock_cg_height_m": 0.44,
        "x_front_axle_m": 0.81,
        "x_rear_axle_m": 3.22,
        "stock_track_m": 1.59,
        "unsprung_wheels_lbs": 165.0,
        "roll_stiffness_nm_rad": 55000.0,
        "roll_center_z_m": 0.16,
        "tire_sidewall_factor": 0.96,
        "max_susp_roll_deg": 9.5,
        "base_side_area_m2": 3.45,
        "base_side_cp_x_m": 2.15,
        "base_side_cp_z_m": 0.56,
        "base_ref_area_m2": 1.76,
        "ref_mpg": 22.0,
        "stock_tire_label": "Stock 23.2\"/26.1\" Staggered",
        "source_credit": "https://www.printables.com/model/894954-delorean-dmc-12-kit-card-known-from-back-to-the-fu",
    },
    "porsche_356a_coupe": {
        "id": "porsche_356a_coupe",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_356a_coupe",
        "name": "1957 Porsche 356A Coupe",
        "short_name": "1957 Porsche 356A Coupe",
        "subtitle": "Classic Low-Bumper Teardrop Coupe · Single Rear Grille · Rear-Engine Flat-4",
        "curb_weight_lbs": 1875.0,
        "gvwr_lbs": 2480.0,
        "front_gawr_lbs": 1060.0,
        "rear_gawr_lbs": 1480.0,
        "roof_dynamic_limit_lbs": 75.0,
        "front_weight_frac": 0.42,
        "stock_cg_height_m": 0.45,
        "x_front_axle_m": 0.94,
        "x_rear_axle_m": 3.04,
        "stock_track_m": 1.306,
        "unsprung_wheels_lbs": 120.0,
        "roll_stiffness_nm_rad": 42000.0,
        "roll_center_z_m": 0.16,
        "tire_sidewall_factor": 0.95,
        "max_susp_roll_deg": 11.5,
        "base_side_area_m2": 3.55,
        "base_side_cp_x_m": 2.00,
        "base_side_cp_z_m": 0.63,
        "base_ref_area_m2": 1.66,
        "ref_mpg": 28.0,
        "stock_tire_label": "Stock 24.5\" (165R15)",
        "source_credit": "Community 356A Full-Scale STL (356.stl)",
    },
    "porsche_356c": {
        "id": "porsche_356c",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_356c",
        "name": "1964 Porsche 356C (T6) Coupe",
        "short_name": "1964 Porsche 356C Coupe",
        "subtitle": "Final-Evolution T6 Coupe · Twin Rear Grilles · Squared Hood · 4-Wheel Discs",
        "curb_weight_lbs": 2060.0,
        "gvwr_lbs": 2710.0,
        "front_gawr_lbs": 1160.0,
        "rear_gawr_lbs": 1620.0,
        "roof_dynamic_limit_lbs": 75.0,
        "front_weight_frac": 0.42,
        "stock_cg_height_m": 0.46,
        "x_front_axle_m": 0.95,
        "x_rear_axle_m": 3.05,
        "stock_track_m": 1.306,
        "unsprung_wheels_lbs": 130.0,
        "roll_stiffness_nm_rad": 46000.0,
        "roll_center_z_m": 0.16,
        "tire_sidewall_factor": 0.95,
        "max_susp_roll_deg": 10.5,
        "base_side_area_m2": 3.65,
        "base_side_cp_x_m": 2.02,
        "base_side_cp_z_m": 0.64,
        "base_ref_area_m2": 1.70,
        "ref_mpg": 27.0,
        "stock_tire_label": "Stock 24.6\" (165R15)",
        "source_credit": "https://cults3d.com/en/3d-model/various/porsche-356-c-printable-car",
    },
    "rav4_2018": {
        "id": "rav4_2018",
        "vehicle_type": "suv_wagon",
        "base_part_id": "rav4_2018",
        "name": "2018 Toyota RAV4 (4th Gen XA40)",
        "short_name": "2018 Toyota RAV4",
        "subtitle": "America's #1 Compact Crossover SUV · Baseline vs Rooftop Cargo Box",
        "curb_weight_lbs": 3590.0,
        "gvwr_lbs": 4640.0,
        "front_gawr_lbs": 2540.0,
        "rear_gawr_lbs": 2400.0,
        "roof_dynamic_limit_lbs": 165.0,
        "front_weight_frac": 0.58,
        "stock_cg_height_m": 0.635,
        "x_front_axle_m": 0.95,
        "x_rear_axle_m": 3.61,
        "stock_track_m": 1.57,
        "unsprung_wheels_lbs": 200.0,
        "roll_stiffness_nm_rad": 58000.0,
        "roll_center_z_m": 0.25,
        "tire_sidewall_factor": 0.95,
        "max_susp_roll_deg": 13.5,
        "base_side_area_m2": 5.30,
        "base_side_cp_x_m": 2.35,
        "base_side_cp_z_m": 0.88,
        "base_ref_area_m2": 2.66,
        "ref_mpg": 30.0,
        "stock_tire_label": "Stock 28.0\" (225/65R17)",
        "source_credit": "https://cults3d.com/en/users/Vheelers/3d-models",
    },
    "veloster_2020": {
        "id": "veloster_2020",
        "vehicle_type": "car_track",
        "base_part_id": "veloster_2020",
        "name": "2020 Hyundai Veloster (2nd Gen JS)",
        "short_name": "2020 Hyundai Veloster",
        "subtitle": "Asymmetric 3-Door Modern Sport Hatchback · Steep Kamm-Back Hatch",
        "curb_weight_lbs": 2910.0,
        "gvwr_lbs": 3880.0,
        "front_gawr_lbs": 2160.0,
        "rear_gawr_lbs": 1880.0,
        "roof_dynamic_limit_lbs": 110.0,
        "front_weight_frac": 0.61,
        "stock_cg_height_m": 0.51,
        "x_front_axle_m": 0.82,
        "x_rear_axle_m": 3.47,
        "stock_track_m": 1.56,
        "unsprung_wheels_lbs": 175.0,
        "roll_stiffness_nm_rad": 60000.0,
        "roll_center_z_m": 0.19,
        "tire_sidewall_factor": 0.97,
        "max_susp_roll_deg": 10.0,
        "base_side_area_m2": 4.10,
        "base_side_cp_x_m": 2.18,
        "base_side_cp_z_m": 0.72,
        "base_ref_area_m2": 2.15,
        "ref_mpg": 33.0,
        "stock_tire_label": "Stock 25.1\" (225/40R18)",
        "source_credit": "https://cults3d.com/en/users/Vheelers/3d-models",
    },
    "porsche_type64_1939": {
        "id": "porsche_type64_1939",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_type64_1939",
        "name": "1939 Porsche Type 64 (Berlin-Rome Streamliner)",
        "short_name": "1939 Porsche Type 64",
        "subtitle": "Grandfather of All Porsches · Hand-Formed Aluminum Berlin-Rome Streamliner · Enclosed Spats",
        "curb_weight_lbs": 1355.0,
        "gvwr_lbs": 1850.0,
        "front_gawr_lbs": 820.0,
        "rear_gawr_lbs": 1100.0,
        "roof_dynamic_limit_lbs": 0.0,
        "front_weight_frac": 0.43,
        "stock_cg_height_m": 0.44,
        "x_front_axle_m": 0.92,
        "x_rear_axle_m": 3.32,
        "stock_track_m": 1.29,
        "unsprung_wheels_lbs": 110.0,
        "roll_stiffness_nm_rad": 38000.0,
        "roll_center_z_m": 0.16,
        "tire_sidewall_factor": 0.94,
        "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 3.70,
        "base_side_cp_x_m": 2.18,
        "base_side_cp_z_m": 0.62,
        "base_ref_area_m2": 1.62,
        "ref_mpg": 32.0,
        "stock_tire_label": "Stock 24.4\" Vintage Spatted",
        "source_credit": "https://cults3d.com/en/3d-model/various/porsche-type-64-1939",
    },
    "porsche_911_1964": {
        "id": "porsche_911_1964",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_911_1964",
        "name": "1964 Porsche 911 (Type 901/F SWB)",
        "short_name": "1964 Porsche 911 (Type 901)",
        "subtitle": "Original Short-Wheelbase 901/F Coupe · Pure Clean Fastback · Air-Cooled Flat-6",
        "curb_weight_lbs": 2380.0,
        "gvwr_lbs": 3085.0,
        "front_gawr_lbs": 1350.0,
        "rear_gawr_lbs": 1850.0,
        "roof_dynamic_limit_lbs": 75.0,
        "front_weight_frac": 0.41,
        "stock_cg_height_m": 0.45,
        "x_front_axle_m": 0.90,
        "x_rear_axle_m": 3.11,
        "stock_track_m": 1.36,
        "unsprung_wheels_lbs": 145.0,
        "roll_stiffness_nm_rad": 52000.0,
        "roll_center_z_m": 0.16,
        "tire_sidewall_factor": 0.95,
        "max_susp_roll_deg": 10.5,
        "base_side_area_m2": 3.80,
        "base_side_cp_x_m": 2.12,
        "base_side_cp_z_m": 0.63,
        "base_ref_area_m2": 1.72,
        "ref_mpg": 22.0,
        "stock_tire_label": "Stock 24.8\" (165HR15)",
        "source_credit": "https://cults3d.com/en/3d-model/game/porsche-911-type-901-type-f-1963-73",
    },
    "porsche_911_gt3rs": {
        "id": "porsche_911_gt3rs",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_911_gt3rs",
        "name": "Porsche 911 GT3 RS (Track Aero)",
        "short_name": "Porsche 911 GT3 RS",
        "subtitle": "Modern Motorsport Downforce Coupe · Full Rear Wing, Diffuser & Front Splitter",
        "curb_weight_lbs": 3268.0,
        "gvwr_lbs": 3920.0,
        "front_gawr_lbs": 1820.0,
        "rear_gawr_lbs": 2250.0,
        "roof_dynamic_limit_lbs": 0.0,
        "front_weight_frac": 0.40,
        "stock_cg_height_m": 0.42,
        "x_front_axle_m": 1.04,
        "x_rear_axle_m": 3.50,
        "stock_track_m": 1.66,
        "unsprung_wheels_lbs": 195.0,
        "roll_stiffness_nm_rad": 140000.0,
        "roll_center_z_m": 0.14,
        "tire_sidewall_factor": 0.99,
        "max_susp_roll_deg": 5.5,
        "base_side_area_m2": 4.25,
        "base_side_cp_x_m": 2.38,
        "base_side_cp_z_m": 0.65,
        "base_ref_area_m2": 2.12,
        "ref_mpg": 16.0,
        "stock_tire_label": "Stock 27.6\"/28.6\" Cup 2R",
        "source_credit": "Community Porsche 911 GT3 RS Full-Scale STL",
    },
    "willys_wagon_1957": {
        "id": "willys_wagon_1957",
        "vehicle_type": "suv_wagon",
        "base_part_id": "willys_wagon_1957",
        "name": "1957 Willys Jeep Station Wagon (IKA Estanciera)",
        "short_name": "1957 Willys Jeep Wagon",
        "subtitle": "Classic Slab-Sided Steel 4x4 Station Wagon · Vertical-Slat Willys Grille",
        "curb_weight_lbs": 3350.0,
        "gvwr_lbs": 4500.0,
        "front_gawr_lbs": 2250.0,
        "rear_gawr_lbs": 2450.0,
        "roof_dynamic_limit_lbs": 120.0,
        "front_weight_frac": 0.53,
        "stock_cg_height_m": 0.74,
        "x_front_axle_m": 0.80,
        "x_rear_axle_m": 3.46,
        "stock_track_m": 1.45,
        "unsprung_wheels_lbs": 220.0,
        "roll_stiffness_nm_rad": 46000.0,
        "roll_center_z_m": 0.36,
        "tire_sidewall_factor": 0.92,
        "max_susp_roll_deg": 17.5,
        "base_side_area_m2": 6.40,
        "base_side_cp_x_m": 2.35,
        "base_side_cp_z_m": 1.05,
        "base_ref_area_m2": 2.88,
        "ref_mpg": 16.0,
        "stock_tire_label": "Stock 30.1\" Vintage Bias",
        "source_credit": "https://cults3d.com/en/3d-model/various/ika-estanciera-1957-66-willys-jeep-station-wagon",
    },
    "porsche_panamera": {
        "id": "porsche_panamera",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_panamera",
        "name": "2021 Porsche Panamera (971 Sport Sedan)",
        "short_name": "2021 Porsche Panamera",
        "subtitle": "2nd-Gen 971 Executive Fastback · 4-Door Teardrop Autobahn Cruiser",
        "curb_weight_lbs": 4380.0, "gvwr_lbs": 5535.0, "front_gawr_lbs": 2750.0, "rear_gawr_lbs": 2950.0,
        "roof_dynamic_limit_lbs": 165.0, "front_weight_frac": 0.54, "stock_cg_height_m": 0.50,
        "x_front_axle_m": 0.96, "x_rear_axle_m": 3.91, "stock_track_m": 1.67, "unsprung_wheels_lbs": 235.0,
        "roll_stiffness_nm_rad": 92000.0, "roll_center_z_m": 0.18, "tire_sidewall_factor": 0.98, "max_susp_roll_deg": 8.0,
        "base_side_area_m2": 5.30, "base_side_cp_x_m": 2.55, "base_side_cp_z_m": 0.72, "base_ref_area_m2": 2.38,
        "ref_mpg": 24.0, "stock_tire_label": "Stock 27.6\" (275/40R20)",
        "source_credit": "Community Porsche Panamera 971 STL",
    },
    "porsche_macan_gts": {
        "id": "porsche_macan_gts",
        "vehicle_type": "suv_wagon",
        "base_part_id": "porsche_macan_gts",
        "name": "2022 Porsche Macan GTS",
        "short_name": "2022 Porsche Macan GTS",
        "subtitle": "High-Performance Compact Luxury Crossover SUV · Fastback Hatch",
        "curb_weight_lbs": 4400.0, "gvwr_lbs": 5688.0, "front_gawr_lbs": 2860.0, "rear_gawr_lbs": 2980.0,
        "roof_dynamic_limit_lbs": 165.0, "front_weight_frac": 0.54, "stock_cg_height_m": 0.61,
        "x_front_axle_m": 0.92, "x_rear_axle_m": 3.73, "stock_track_m": 1.65, "unsprung_wheels_lbs": 240.0,
        "roll_stiffness_nm_rad": 84000.0, "roll_center_z_m": 0.23, "tire_sidewall_factor": 0.97, "max_susp_roll_deg": 10.5,
        "base_side_area_m2": 5.45, "base_side_cp_x_m": 2.40, "base_side_cp_z_m": 0.85, "base_ref_area_m2": 2.62,
        "ref_mpg": 22.0, "stock_tire_label": "Stock 29.0\" (265/40R21)",
        "source_credit": "Community Porsche Macan GTS STL",
    },
    "porsche_911_rwb": {
        "id": "porsche_911_rwb",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_911_rwb",
        "name": "RWB Porsche 911 Widebody (Bi-Plane Wing)",
        "short_name": "RWB Porsche 911 Widebody",
        "subtitle": "RAUH-Welt Begriff Extreme Widebody 911 · Stacked Bi-Plane GT Wing & Front Canards",
        "curb_weight_lbs": 2850.0, "gvwr_lbs": 3400.0, "front_gawr_lbs": 1500.0, "rear_gawr_lbs": 2050.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.40, "stock_cg_height_m": 0.41,
        "x_front_axle_m": 0.98, "x_rear_axle_m": 3.25, "stock_track_m": 1.62, "unsprung_wheels_lbs": 185.0,
        "roll_stiffness_nm_rad": 115000.0, "roll_center_z_m": 0.14, "tire_sidewall_factor": 0.99, "max_susp_roll_deg": 6.0,
        "base_side_area_m2": 4.05, "base_side_cp_x_m": 2.25, "base_side_cp_z_m": 0.62, "base_ref_area_m2": 2.02,
        "ref_mpg": 17.0, "stock_tire_label": "Stock 25.5\" Wide Slicks",
        "source_credit": "https://cults3d.com/en/users/cttdrn2/3d-models",
    },
    "porsche_904_gts": {
        "id": "porsche_904_gts",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_904_gts",
        "name": "1964 Porsche 904 Carrera GTS",
        "short_name": "1964 Porsche 904 Carrera GTS",
        "subtitle": "Mid-Engine Fiberglass Le Mans & Targa Florio Legend · Ultra-Low 1.06 m Kamm-Tail",
        "curb_weight_lbs": 1445.0, "gvwr_lbs": 1950.0, "front_gawr_lbs": 850.0, "rear_gawr_lbs": 1180.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.45, "stock_cg_height_m": 0.37,
        "x_front_axle_m": 0.96, "x_rear_axle_m": 3.26, "stock_track_m": 1.32, "unsprung_wheels_lbs": 120.0,
        "roll_stiffness_nm_rad": 72000.0, "roll_center_z_m": 0.13, "tire_sidewall_factor": 0.97, "max_susp_roll_deg": 7.5,
        "base_side_area_m2": 3.10, "base_side_cp_x_m": 2.10, "base_side_cp_z_m": 0.50, "base_ref_area_m2": 1.38,
        "ref_mpg": 24.0, "stock_tire_label": "Stock 23.6\" Race Dunlop",
        "source_credit": "https://cults3d.com/en/3d-model/game/porsche-904-carrera-gts-1964",
    },
    "porsche_910_1967": {
        "id": "porsche_910_1967",
        "vehicle_type": "car_track",
        "base_part_id": "porsche_910_1967",
        "name": "1967 Porsche 910 Bergspyder",
        "short_name": "1967 Porsche 910 Bergspyder",
        "subtitle": "Ultra-Light 1,000-lb European Hillclimb Open-Cockpit Prototype · 0.91 m Tall",
        "curb_weight_lbs": 1000.0, "gvwr_lbs": 1400.0, "front_gawr_lbs": 620.0, "rear_gawr_lbs": 850.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.44, "stock_cg_height_m": 0.31,
        "x_front_axle_m": 0.95, "x_rear_axle_m": 3.25, "stock_track_m": 1.44, "unsprung_wheels_lbs": 105.0,
        "roll_stiffness_nm_rad": 85000.0, "roll_center_z_m": 0.11, "tire_sidewall_factor": 0.98, "max_susp_roll_deg": 6.0,
        "base_side_area_m2": 2.65, "base_side_cp_x_m": 2.10, "base_side_cp_z_m": 0.42, "base_ref_area_m2": 1.24,
        "ref_mpg": 20.0, "stock_tire_label": "Stock 22.0\" 13-in Magnesium",
        "source_credit": "https://cults3d.com/en/3d-model/game/porsche-910-bergspyder-1967",
    },
    "porsche_911_rs_1973": {
        "id": "porsche_911_rs_1973",
        "vehicle_type": "porsche",
        "base_part_id": "porsche_911_rs_1973",
        "name": "1973 Porsche 911 Carrera 2.7 RS (Ducktail)",
        "short_name": "1973 Porsche 911 2.7 RS",
        "subtitle": "Factory Sculpted Ducktail Homologation Special · Wind-Tunnel Rear-Lift Breakthrough",
        "curb_weight_lbs": 2150.0, "gvwr_lbs": 2850.0, "front_gawr_lbs": 1220.0, "rear_gawr_lbs": 1750.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.41, "stock_cg_height_m": 0.44,
        "x_front_axle_m": 0.88, "x_rear_axle_m": 3.15, "stock_track_m": 1.38, "unsprung_wheels_lbs": 140.0,
        "roll_stiffness_nm_rad": 66000.0, "roll_center_z_m": 0.16, "tire_sidewall_factor": 0.97, "max_susp_roll_deg": 9.0,
        "base_side_area_m2": 3.78, "base_side_cp_x_m": 2.12, "base_side_cp_z_m": 0.62, "base_ref_area_m2": 1.72,
        "ref_mpg": 21.0, "stock_tire_label": "Stock 24.6\" Fuchs",
        "source_credit": "https://cults3d.com/en/3d-model/game/porsche-911-2-7-rs-1973",
    },
    "porsche_917k_1971": {
        "id": "porsche_917k_1971",
        "vehicle_type": "porsche",
        "base_part_id": "porsche_917k_1971",
        "name": "1971 Porsche 917K (Gulf Le Mans)",
        "short_name": "1971 Porsche 917K",
        "subtitle": "Kurzheck Wedge-Tail Le Mans Winner · Dual Vertical Stabilizer Fins (200+ mph)",
        "curb_weight_lbs": 1765.0, "gvwr_lbs": 2250.0, "front_gawr_lbs": 900.0, "rear_gawr_lbs": 1400.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.38, "stock_cg_height_m": 0.34,
        "x_front_axle_m": 0.92, "x_rear_axle_m": 3.22, "stock_track_m": 1.56, "unsprung_wheels_lbs": 145.0,
        "roll_stiffness_nm_rad": 115000.0, "roll_center_z_m": 0.10, "tire_sidewall_factor": 0.98, "max_susp_roll_deg": 5.0,
        "base_side_area_m2": 3.15, "base_side_cp_x_m": 2.18, "base_side_cp_z_m": 0.48, "base_ref_area_m2": 1.44,
        "ref_mpg": 9.0, "stock_tire_label": "15\" Le Mans Slicks",
        "source_credit": "https://cults3d.com/en/users/GrigaWakka/3d-models",
    },
    "porsche_930_turbo_1975": {
        "id": "porsche_930_turbo_1975",
        "vehicle_type": "porsche",
        "base_part_id": "porsche_930_turbo_1975",
        "name": "1975 Porsche 911 (930) Turbo (Whale Tail)",
        "short_name": "1975 Porsche 930 Turbo",
        "subtitle": "Widebody Turbocharged 911 · Iconic Rubber-Lip Whale-Tail Rear Spoiler",
        "curb_weight_lbs": 2515.0, "gvwr_lbs": 3250.0, "front_gawr_lbs": 1350.0, "rear_gawr_lbs": 2000.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.39, "stock_cg_height_m": 0.45,
        "x_front_axle_m": 0.92, "x_rear_axle_m": 3.19, "stock_track_m": 1.46, "unsprung_wheels_lbs": 165.0,
        "roll_stiffness_nm_rad": 72000.0, "roll_center_z_m": 0.16, "tire_sidewall_factor": 0.97, "max_susp_roll_deg": 8.5,
        "base_side_area_m2": 3.92, "base_side_cp_x_m": 2.18, "base_side_cp_z_m": 0.62, "base_ref_area_m2": 1.84,
        "ref_mpg": 18.0, "stock_tire_label": "Stock 24.7\" Fuchs Turbo",
        "source_credit": "https://cults3d.com/en/users/Motor_head/3d-models",
    },
    "porsche_959_1988": {
        "id": "porsche_959_1988",
        "vehicle_type": "porsche",
        "base_part_id": "porsche_959_1988",
        "name": "1988 Porsche 959",
        "short_name": "1988 Porsche 959",
        "subtitle": "Group B Zero-Lift Supercar · Integrated Rear Hoop Wing & Flush Underbody",
        "curb_weight_lbs": 3195.0, "gvwr_lbs": 3850.0, "front_gawr_lbs": 1600.0, "rear_gawr_lbs": 2350.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.42, "stock_cg_height_m": 0.44,
        "x_front_axle_m": 0.92, "x_rear_axle_m": 3.19, "stock_track_m": 1.54, "unsprung_wheels_lbs": 185.0,
        "roll_stiffness_nm_rad": 88000.0, "roll_center_z_m": 0.15, "tire_sidewall_factor": 0.98, "max_susp_roll_deg": 7.0,
        "base_side_area_m2": 4.02, "base_side_cp_x_m": 2.18, "base_side_cp_z_m": 0.63, "base_ref_area_m2": 1.90,
        "ref_mpg": 16.0, "stock_tire_label": "17\" Hollow-Spoke Mg",
        "source_credit": "Community Porsche 959 Full-Scale STL",
    },
    "porsche_918_spyder_2015": {
        "id": "porsche_918_spyder_2015",
        "vehicle_type": "porsche",
        "base_part_id": "porsche_918_spyder_2015",
        "name": "2015 Porsche 918 Spyder",
        "short_name": "2015 Porsche 918 Spyder",
        "subtitle": "887-hp Hybrid Hypercar · Top-Exit Exhausts & Ground-Effect Diffuser",
        "curb_weight_lbs": 3692.0, "gvwr_lbs": 4300.0, "front_gawr_lbs": 1950.0, "rear_gawr_lbs": 2500.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.43, "stock_cg_height_m": 0.38,
        "x_front_axle_m": 1.00, "x_rear_axle_m": 3.73, "stock_track_m": 1.66, "unsprung_wheels_lbs": 195.0,
        "roll_stiffness_nm_rad": 145000.0, "roll_center_z_m": 0.12, "tire_sidewall_factor": 0.99, "max_susp_roll_deg": 5.0,
        "base_side_area_m2": 3.98, "base_side_cp_x_m": 2.35, "base_side_cp_z_m": 0.56, "base_ref_area_m2": 1.92,
        "ref_mpg": 22.0, "stock_tire_label": "20\"/21\" Michelin Cup 2",
        "source_credit": "Community Porsche 918 Spyder Full-Scale STL",
    },
    "american_lafrance_1941": {
        "id": "american_lafrance_1941",
        "vehicle_type": "fire_emergency",
        "make": "American LaFrance",
        "base_part_id": "american_lafrance_1941",
        "name": "1941 American LaFrance Series 600 Fire Truck",
        "short_name": "1941 American LaFrance Fire Truck",
        "subtitle": "Series 600 V12 Pumper · Classic Open-Cab Fire Engine",
        "curb_weight_lbs": 14500.0, "gvwr_lbs": 18560.0, "front_gawr_lbs": 9651.0, "rear_gawr_lbs": 10765.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.83,
        "x_front_axle_m": 1.178, "x_rear_axle_m": 5.586, "stock_track_m": 1.8641, "unsprung_wheels_lbs": 870.0,
        "roll_stiffness_nm_rad": 203000.0, "roll_center_z_m": 0.3, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 11.91, "base_side_cp_x_m": 3.65, "base_side_cp_z_m": 1.13, "base_ref_area_m2": 4.04,
        "ref_mpg": 6.0, "stock_tire_label": "Stock 36.2\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "ferrari_512s_modulo_1970": {
        "id": "ferrari_512s_modulo_1970",
        "vehicle_type": "race_concept",
        "make": "Ferrari",
        "base_part_id": "ferrari_512s_modulo_1970",
        "name": "1970 Ferrari 512 S Modulo (Pininfarina)",
        "short_name": "1970 Ferrari 512 S Modulo",
        "subtitle": "Pininfarina Wedge Concept · 5.0L V12 Canopy-Entry Prototype",
        "curb_weight_lbs": 1984.0, "gvwr_lbs": 2540.0, "front_gawr_lbs": 1321.0, "rear_gawr_lbs": 1473.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.38,
        "x_front_axle_m": 0.9856, "x_rear_axle_m": 3.4048, "stock_track_m": 1.5176, "unsprung_wheels_lbs": 119.0,
        "roll_stiffness_nm_rad": 27776.0, "roll_center_z_m": 0.14, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 3.22, "base_side_cp_x_m": 2.15, "base_side_cp_z_m": 0.52, "base_ref_area_m2": 1.59,
        "ref_mpg": 10.0, "stock_tire_label": "Stock 25.2\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "gm_firebird_i_1954": {
        "id": "gm_firebird_i_1954",
        "vehicle_type": "race_concept",
        "make": "GM Concept",
        "base_part_id": "gm_firebird_i_1954",
        "name": "1954 GM Firebird I (XP-21 Turbine Concept)",
        "short_name": "1954 GM Firebird I Concept",
        "subtitle": "XP-21 Whirlfire Gas-Turbine · Jet-Fighter Fuselage Concept",
        "curb_weight_lbs": 2500.0, "gvwr_lbs": 3200.0, "front_gawr_lbs": 1664.0, "rear_gawr_lbs": 1856.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.49,
        "x_front_axle_m": 1.3867, "x_rear_axle_m": 4.1035, "stock_track_m": 1.2201, "unsprung_wheels_lbs": 150.0,
        "roll_stiffness_nm_rad": 35000.0, "roll_center_z_m": 0.18, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.24, "base_side_cp_x_m": 2.72, "base_side_cp_z_m": 0.67, "base_ref_area_m2": 1.82,
        "ref_mpg": 8.0, "stock_tire_label": "Stock 25.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "packard_predictor_1956": {
        "id": "packard_predictor_1956",
        "vehicle_type": "race_concept",
        "make": "Packard",
        "base_part_id": "packard_predictor_1956",
        "name": "1956 Packard Predictor Concept",
        "short_name": "1956 Packard Predictor",
        "subtitle": "Ghia Show Car · Retractable Roof & Cantilevered Jet-Fins",
        "curb_weight_lbs": 4450.0, "gvwr_lbs": 5696.0, "front_gawr_lbs": 2962.0, "rear_gawr_lbs": 3304.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.52,
        "x_front_axle_m": 1.0803, "x_rear_axle_m": 4.1827, "stock_track_m": 1.487, "unsprung_wheels_lbs": 267.0,
        "roll_stiffness_nm_rad": 62300.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.48, "base_side_cp_x_m": 2.66, "base_side_cp_z_m": 0.71, "base_ref_area_m2": 2.07,
        "ref_mpg": 13.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "executive_flagship_1952": {
        "id": "executive_flagship_1952",
        "vehicle_type": "vans",
        "make": "Executive",
        "base_part_id": "executive_flagship_1952",
        "name": "1952 Executive Flagship Camper Truck (Tractor + Trailer)",
        "short_name": "1952 Executive Flagship Camper",
        "subtitle": "Articulated Streamlined Tractor + Fifth-Wheel Land Yacht Camper",
        "curb_weight_lbs": 22000.0, "gvwr_lbs": 28160.0, "front_gawr_lbs": 14643.0, "rear_gawr_lbs": 16333.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 1.15,
        "x_front_axle_m": 2.436, "x_rear_axle_m": 14.7, "stock_track_m": 1.7559, "unsprung_wheels_lbs": 1320.0,
        "roll_stiffness_nm_rad": 308000.0, "roll_center_z_m": 0.45, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 43.35, "base_side_cp_x_m": 8.06, "base_side_cp_z_m": 1.86, "base_ref_area_m2": 6.26,
        "ref_mpg": 6.5, "stock_tire_label": "Stock 37.4\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "holiday_house_camper_1961": {
        "id": "holiday_house_camper_1961",
        "vehicle_type": "vans",
        "make": "Holiday House",
        "base_part_id": "holiday_house_camper_1961",
        "name": "1961 Holiday House Geographic Travel Trailer",
        "short_name": "1961 Holiday House Camper",
        "subtitle": "Chuck Pelly Mid-Century Modern Aluminum Travel Trailer",
        "curb_weight_lbs": 3800.0, "gvwr_lbs": 4864.0, "front_gawr_lbs": 2529.0, "rear_gawr_lbs": 2821.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.98,
        "x_front_axle_m": 4.2545, "x_rear_axle_m": 5.226, "stock_track_m": 1.8799, "unsprung_wheels_lbs": 228.0,
        "roll_stiffness_nm_rad": 53200.0, "roll_center_z_m": 0.36, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 12.46, "base_side_cp_x_m": 3.22, "base_side_cp_z_m": 1.34, "base_ref_area_m2": 4.72,
        "ref_mpg": 12.0, "stock_tire_label": "Stock 26.8\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "mercedes_o321h_bus_1954": {
        "id": "mercedes_o321h_bus_1954",
        "vehicle_type": "vans",
        "make": "Mercedes-Benz",
        "base_part_id": "mercedes_o321h_bus_1954",
        "name": "1954 Mercedes-Benz O 321 H Coach Bus",
        "short_name": "1954 Mercedes-Benz O 321 H Bus",
        "subtitle": "Rear-Engine Semi-Integral Touring Coach · Iconic Rounded Bus",
        "curb_weight_lbs": 14200.0, "gvwr_lbs": 18176.0, "front_gawr_lbs": 9452.0, "rear_gawr_lbs": 10542.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 1.04,
        "x_front_axle_m": 2.169, "x_rear_axle_m": 7.061, "stock_track_m": 2.1793, "unsprung_wheels_lbs": 852.0,
        "roll_stiffness_nm_rad": 198800.0, "roll_center_z_m": 0.38, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 18.2, "base_side_cp_x_m": 4.43, "base_side_cp_z_m": 1.42, "base_ref_area_m2": 5.86,
        "ref_mpg": 10.5, "stock_tire_label": "Stock 37.8\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "vw_samba_t1_1959": {
        "id": "vw_samba_t1_1959",
        "vehicle_type": "vans",
        "make": "Volkswagen",
        "base_part_id": "vw_samba_t1_1959",
        "name": "1959 Volkswagen Type 2 T1 Samba Bus",
        "short_name": "1959 VW Type 2 T1 Samba Bus",
        "subtitle": "Split-Window 23-Window Deluxe Microbus · Air-Cooled Icon",
        "curb_weight_lbs": 2450.0, "gvwr_lbs": 3136.0, "front_gawr_lbs": 1631.0, "rear_gawr_lbs": 1819.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.7,
        "x_front_axle_m": 0.9416, "x_rear_axle_m": 3.3598, "stock_track_m": 1.316, "unsprung_wheels_lbs": 147.0,
        "roll_stiffness_nm_rad": 34300.0, "roll_center_z_m": 0.26, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.69, "base_side_cp_x_m": 2.05, "base_side_cp_z_m": 0.96, "base_ref_area_m2": 2.54,
        "ref_mpg": 21.0, "stock_tire_label": "Stock 25.2\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "buick_super_wagon_1948": {
        "id": "buick_super_wagon_1948",
        "vehicle_type": "suv_wagon",
        "make": "Buick",
        "base_part_id": "buick_super_wagon_1948",
        "name": "1948 Buick Super Estate Wagon",
        "short_name": "1948 Buick Super Estate Wagon",
        "subtitle": "Series 50 Woodie Estate Wagon · Post-War Straight-Eight",
        "curb_weight_lbs": 4170.0, "gvwr_lbs": 5338.0, "front_gawr_lbs": 2776.0, "rear_gawr_lbs": 3096.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.61,
        "x_front_axle_m": 1.146, "x_rear_axle_m": 4.1307, "stock_track_m": 1.4708, "unsprung_wheels_lbs": 250.2,
        "roll_stiffness_nm_rad": 58380.0, "roll_center_z_m": 0.22, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.15, "base_side_cp_x_m": 2.56, "base_side_cp_z_m": 0.83, "base_ref_area_m2": 2.39,
        "ref_mpg": 13.5, "stock_tire_label": "Stock 29.1\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "buick_caballero_wagon_1958": {
        "id": "buick_caballero_wagon_1958",
        "vehicle_type": "suv_wagon",
        "make": "Buick",
        "base_part_id": "buick_caballero_wagon_1958",
        "name": "1958 Buick Century Caballero Estate Wagon",
        "short_name": "1958 Buick Caballero Wagon",
        "subtitle": "4-Door Hardtop Pillarless Estate Wagon · Chrome-Era Heavyweight",
        "curb_weight_lbs": 4420.0, "gvwr_lbs": 5658.0, "front_gawr_lbs": 2942.0, "rear_gawr_lbs": 3282.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.58,
        "x_front_axle_m": 0.9415, "x_rear_axle_m": 3.9543, "stock_track_m": 1.7032, "unsprung_wheels_lbs": 265.2,
        "roll_stiffness_nm_rad": 61880.0, "roll_center_z_m": 0.21, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.9, "base_side_cp_x_m": 2.58, "base_side_cp_z_m": 0.79, "base_ref_area_m2": 2.6,
        "ref_mpg": 13.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "cadillac_hearse_1960": {
        "id": "cadillac_hearse_1960",
        "vehicle_type": "fire_emergency",
        "make": "Cadillac",
        "base_part_id": "cadillac_hearse_1960",
        "name": "1960 Cadillac Series 75 Hearse (Hess & Eisenhardt)",
        "short_name": "1960 Cadillac Series 75 Hearse",
        "subtitle": "Commercial Chassis Professional Car · Stretched Finned Coach",
        "curb_weight_lbs": 5650.0, "gvwr_lbs": 7232.0, "front_gawr_lbs": 3761.0, "rear_gawr_lbs": 4195.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.58,
        "x_front_axle_m": 1.0574, "x_rear_axle_m": 4.6961, "stock_track_m": 1.5812, "unsprung_wheels_lbs": 339.0,
        "roll_stiffness_nm_rad": 79100.0, "roll_center_z_m": 0.21, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.78, "base_side_cp_x_m": 2.99, "base_side_cp_z_m": 0.79, "base_ref_area_m2": 2.42,
        "ref_mpg": 11.0, "stock_tire_label": "Stock 29.5\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "chevy_nomad_1955": {
        "id": "chevy_nomad_1955",
        "vehicle_type": "suv_wagon",
        "make": "Chevrolet",
        "base_part_id": "chevy_nomad_1955",
        "name": "1955 Chevrolet Bel Air Nomad Wagon",
        "short_name": "1955 Chevy Bel Air Nomad",
        "subtitle": "Tri-Five 2-Door Sport Wagon · Slanted Tailgate & Wraparound Glass",
        "curb_weight_lbs": 3350.0, "gvwr_lbs": 4288.0, "front_gawr_lbs": 2230.0, "rear_gawr_lbs": 2487.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.58,
        "x_front_axle_m": 0.9691, "x_rear_axle_m": 3.8269, "stock_track_m": 1.4581, "unsprung_wheels_lbs": 201.0,
        "roll_stiffness_nm_rad": 46900.0, "roll_center_z_m": 0.21, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.47, "base_side_cp_x_m": 2.39, "base_side_cp_z_m": 0.8, "base_ref_area_m2": 2.25,
        "ref_mpg": 16.0, "stock_tire_label": "Stock 27.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "dodge_polara_wagon_1961": {
        "id": "dodge_polara_wagon_1961",
        "vehicle_type": "suv_wagon",
        "make": "Dodge",
        "base_part_id": "dodge_polara_wagon_1961",
        "name": "1961 Dodge Polara Station Wagon",
        "short_name": "1961 Dodge Polara Wagon",
        "subtitle": "Virgil Exner Reverse-Slant Finned 4-Door Hardtop Wagon",
        "curb_weight_lbs": 4100.0, "gvwr_lbs": 5248.0, "front_gawr_lbs": 2729.0, "rear_gawr_lbs": 3044.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.54,
        "x_front_axle_m": 1.0374, "x_rear_axle_m": 4.1769, "stock_track_m": 1.6494, "unsprung_wheels_lbs": 246.0,
        "roll_stiffness_nm_rad": 57400.0, "roll_center_z_m": 0.2, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.61, "base_side_cp_x_m": 2.62, "base_side_cp_z_m": 0.74, "base_ref_area_m2": 2.36,
        "ref_mpg": 14.0, "stock_tire_label": "Stock 28.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "ford_wagon_1949": {
        "id": "ford_wagon_1949",
        "vehicle_type": "suv_wagon",
        "make": "Ford",
        "base_part_id": "ford_wagon_1949",
        "name": "1949 Ford Custom Station Wagon",
        "short_name": "1949 Ford Custom Wagon",
        "subtitle": "Shoebox Ford 2-Door Woodie · First Modern Pontoon-Body Wagon",
        "curb_weight_lbs": 3560.0, "gvwr_lbs": 4557.0, "front_gawr_lbs": 2370.0, "rear_gawr_lbs": 2643.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.58,
        "x_front_axle_m": 1.025, "x_rear_axle_m": 3.875, "stock_track_m": 1.5222, "unsprung_wheels_lbs": 213.6,
        "roll_stiffness_nm_rad": 49840.0, "roll_center_z_m": 0.21, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.5, "base_side_cp_x_m": 2.4, "base_side_cp_z_m": 0.79, "base_ref_area_m2": 2.35,
        "ref_mpg": 16.0, "stock_tire_label": "Stock 27.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "mercury_commuter_1957": {
        "id": "mercury_commuter_1957",
        "vehicle_type": "suv_wagon",
        "make": "Mercury",
        "base_part_id": "mercury_commuter_1957",
        "name": "1957 Mercury Commuter Station Wagon",
        "short_name": "1957 Mercury Commuter Wagon",
        "subtitle": "Big-M Pillarless Hardtop Cruiser Wagon · Sculpted Side Coves",
        "curb_weight_lbs": 4260.0, "gvwr_lbs": 5453.0, "front_gawr_lbs": 2836.0, "rear_gawr_lbs": 3163.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.5,
        "x_front_axle_m": 1.0452, "x_rear_axle_m": 4.0468, "stock_track_m": 1.5779, "unsprung_wheels_lbs": 255.6,
        "roll_stiffness_nm_rad": 59640.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.11, "base_side_cp_x_m": 2.57, "base_side_cp_z_m": 0.69, "base_ref_area_m2": 2.11,
        "ref_mpg": 13.5, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "oldsmobile_fiesta_wagon_1958": {
        "id": "oldsmobile_fiesta_wagon_1958",
        "vehicle_type": "suv_wagon",
        "make": "Oldsmobile",
        "base_part_id": "oldsmobile_fiesta_wagon_1958",
        "name": "1958 Oldsmobile 88 Fiesta Holiday Wagon",
        "short_name": "1958 Olds 88 Fiesta Wagon",
        "subtitle": "Chromemobile Rocket V8 Hardtop Station Wagon",
        "curb_weight_lbs": 4300.0, "gvwr_lbs": 5504.0, "front_gawr_lbs": 2862.0, "rear_gawr_lbs": 3192.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.56,
        "x_front_axle_m": 1.0051, "x_rear_axle_m": 3.9939, "stock_track_m": 1.5313, "unsprung_wheels_lbs": 258.0,
        "roll_stiffness_nm_rad": 60200.0, "roll_center_z_m": 0.21, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.63, "base_side_cp_x_m": 2.54, "base_side_cp_z_m": 0.77, "base_ref_area_m2": 2.29,
        "ref_mpg": 13.5, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "peugeot_404_break_1965": {
        "id": "peugeot_404_break_1965",
        "vehicle_type": "suv_wagon",
        "make": "Peugeot",
        "base_part_id": "peugeot_404_break_1965",
        "name": "1965 Peugeot 404 Break (Familiale Wagon)",
        "short_name": "1965 Peugeot 404 Break Wagon",
        "subtitle": "Pininfarina-Styled Long-Wheelbase French Estate Wagon",
        "curb_weight_lbs": 2540.0, "gvwr_lbs": 3251.0, "front_gawr_lbs": 1691.0, "rear_gawr_lbs": 1886.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.49,
        "x_front_axle_m": 0.9389, "x_rear_axle_m": 3.6182, "stock_track_m": 1.3528, "unsprung_wheels_lbs": 152.4,
        "roll_stiffness_nm_rad": 35560.0, "roll_center_z_m": 0.18, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.25, "base_side_cp_x_m": 2.2, "base_side_cp_z_m": 0.67, "base_ref_area_m2": 1.76,
        "ref_mpg": 24.0, "stock_tire_label": "Stock 25.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "pontiac_safari_wagon_1957": {
        "id": "pontiac_safari_wagon_1957",
        "vehicle_type": "suv_wagon",
        "make": "Pontiac",
        "base_part_id": "pontiac_safari_wagon_1957",
        "name": "1957 Pontiac Star Chief Safari Wagon",
        "short_name": "1957 Pontiac Safari Wagon",
        "subtitle": "Nomad-Body 2-Door Sport Wagon · Rocket-Spear Chrome Trim",
        "curb_weight_lbs": 3890.0, "gvwr_lbs": 4979.0, "front_gawr_lbs": 2589.0, "rear_gawr_lbs": 2888.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.55,
        "x_front_axle_m": 1.0237, "x_rear_axle_m": 4.0688, "stock_track_m": 1.4993, "unsprung_wheels_lbs": 233.4,
        "roll_stiffness_nm_rad": 54460.0, "roll_center_z_m": 0.2, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.45, "base_side_cp_x_m": 2.52, "base_side_cp_z_m": 0.75, "base_ref_area_m2": 2.19,
        "ref_mpg": 14.5, "stock_tire_label": "Stock 28.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "brutsch_mopetta_1957": {
        "id": "brutsch_mopetta_1957",
        "vehicle_type": "three_wheeler",
        "make": "Brütsch",
        "base_part_id": "brutsch_mopetta_1957",
        "name": "1957 Brütsch Mopetta Microcar",
        "short_name": "1957 Brütsch Mopetta",
        "subtitle": "50cc Open-Egg Fiberglass 3-Wheeler · One of History's Tiniest Cars",
        "curb_weight_lbs": 172.0, "gvwr_lbs": 220.0, "front_gawr_lbs": 114.0, "rear_gawr_lbs": 128.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.42,
        "x_front_axle_m": 0.357, "x_rear_axle_m": 1.326, "stock_track_m": 0.7862, "unsprung_wheels_lbs": 45.0,
        "roll_stiffness_nm_rad": 25000.0, "roll_center_z_m": 0.16, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 1.36, "base_side_cp_x_m": 0.82, "base_side_cp_z_m": 0.58, "base_ref_area_m2": 0.85,
        "ref_mpg": 78.0, "stock_tire_label": "Stock 25.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "buick_roadmaster_1948": {
        "id": "buick_roadmaster_1948",
        "vehicle_type": "car_street",
        "make": "Buick",
        "base_part_id": "buick_roadmaster_1948",
        "name": "1948 Buick Roadmaster Sedanette",
        "short_name": "1948 Buick Roadmaster Sedanette",
        "subtitle": "Series 70 Fastback Torpedo Coupe · Sweeping Aerodynamic Back",
        "curb_weight_lbs": 4160.0, "gvwr_lbs": 5325.0, "front_gawr_lbs": 2769.0, "rear_gawr_lbs": 3088.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.63,
        "x_front_axle_m": 1.1592, "x_rear_axle_m": 4.3056, "stock_track_m": 1.58, "unsprung_wheels_lbs": 249.6,
        "roll_stiffness_nm_rad": 58240.0, "roll_center_z_m": 0.23, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.58, "base_side_cp_x_m": 2.65, "base_side_cp_z_m": 0.86, "base_ref_area_m2": 2.55,
        "ref_mpg": 13.5, "stock_tire_label": "Stock 25.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "cadillac_type57_1918": {
        "id": "cadillac_type57_1918",
        "vehicle_type": "car_street",
        "make": "Cadillac",
        "base_part_id": "cadillac_type57_1918",
        "name": "1918 Cadillac Type 57 Touring (WWI Staff Car)",
        "short_name": "1918 Cadillac Type 57 Touring",
        "subtitle": "Open-Top Brass-Era V8 Touring Car · Upright Windshield Benchmark",
        "curb_weight_lbs": 4035.0, "gvwr_lbs": 5165.0, "front_gawr_lbs": 2686.0, "rear_gawr_lbs": 2996.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.73,
        "x_front_axle_m": 0.9158, "x_rear_axle_m": 4.2075, "stock_track_m": 1.3795, "unsprung_wheels_lbs": 242.1,
        "roll_stiffness_nm_rad": 56490.0, "roll_center_z_m": 0.27, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.85, "base_side_cp_x_m": 2.38, "base_side_cp_z_m": 1.0, "base_ref_area_m2": 2.61,
        "ref_mpg": 11.0, "stock_tire_label": "Stock 33.9\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "cadillac_series61_1941": {
        "id": "cadillac_series61_1941",
        "vehicle_type": "car_street",
        "make": "Cadillac",
        "base_part_id": "cadillac_series61_1941",
        "name": "1941 Cadillac Series 61 Touring Sedan",
        "short_name": "1941 Cadillac Series 61",
        "subtitle": "Harley Earl Pre-War Fastback Torpedo Sedan · Integrated Fenders",
        "curb_weight_lbs": 4065.0, "gvwr_lbs": 5203.0, "front_gawr_lbs": 2706.0, "rear_gawr_lbs": 3018.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.6,
        "x_front_axle_m": 1.2012, "x_rear_axle_m": 4.2315, "stock_track_m": 1.5195, "unsprung_wheels_lbs": 243.9,
        "roll_stiffness_nm_rad": 56910.0, "roll_center_z_m": 0.22, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.24, "base_side_cp_x_m": 2.62, "base_side_cp_z_m": 0.83, "base_ref_area_m2": 2.44,
        "ref_mpg": 14.0, "stock_tire_label": "Stock 29.1\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "cadillac_series75_1953": {
        "id": "cadillac_series75_1953",
        "vehicle_type": "car_street",
        "make": "Cadillac",
        "base_part_id": "cadillac_series75_1953",
        "name": "1953 Cadillac Series 75 Fleetwood Limousine",
        "short_name": "1953 Cadillac Series 75 Limo",
        "subtitle": "Fleetwood Formal Imperial Limousine · 146.75-in Wheelbase",
        "curb_weight_lbs": 4880.0, "gvwr_lbs": 6246.0, "front_gawr_lbs": 3248.0, "rear_gawr_lbs": 3623.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.6,
        "x_front_axle_m": 1.1137, "x_rear_axle_m": 4.7257, "stock_track_m": 1.5117, "unsprung_wheels_lbs": 292.8,
        "roll_stiffness_nm_rad": 68320.0, "roll_center_z_m": 0.22, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.89, "base_side_cp_x_m": 2.89, "base_side_cp_z_m": 0.83, "base_ref_area_m2": 2.44,
        "ref_mpg": 12.0, "stock_tire_label": "Stock 29.9\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "cadillac_eldorado_1959": {
        "id": "cadillac_eldorado_1959",
        "vehicle_type": "car_street",
        "make": "Cadillac",
        "base_part_id": "cadillac_eldorado_1959",
        "name": "1959 Cadillac Eldorado Biarritz Convertible",
        "short_name": "1959 Cadillac Eldorado Biarritz",
        "subtitle": "Peak Tailfin Era · Open-Top 38-in Twin-Bullet Tailfins",
        "curb_weight_lbs": 5060.0, "gvwr_lbs": 6477.0, "front_gawr_lbs": 3368.0, "rear_gawr_lbs": 3757.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.51,
        "x_front_axle_m": 1.0582, "x_rear_axle_m": 4.2614, "stock_track_m": 1.5523, "unsprung_wheels_lbs": 303.6,
        "roll_stiffness_nm_rad": 70840.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.55, "base_side_cp_x_m": 2.75, "base_side_cp_z_m": 0.7, "base_ref_area_m2": 2.14,
        "ref_mpg": 12.5, "stock_tire_label": "Stock 28.7\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "cadillac_deville_1960": {
        "id": "cadillac_deville_1960",
        "vehicle_type": "car_street",
        "make": "Cadillac",
        "base_part_id": "cadillac_deville_1960",
        "name": "1960 Cadillac Coupe DeVille",
        "short_name": "1960 Cadillac Coupe DeVille",
        "subtitle": "2-Door Hardtop Land Yacht · Refined Lower-Fin 1960 Body",
        "curb_weight_lbs": 4850.0, "gvwr_lbs": 6208.0, "front_gawr_lbs": 3228.0, "rear_gawr_lbs": 3601.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.49,
        "x_front_axle_m": 1.0582, "x_rear_axle_m": 4.29, "stock_track_m": 1.5755, "unsprung_wheels_lbs": 291.0,
        "roll_stiffness_nm_rad": 67900.0, "roll_center_z_m": 0.18, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.27, "base_side_cp_x_m": 2.75, "base_side_cp_z_m": 0.67, "base_ref_area_m2": 2.06,
        "ref_mpg": 13.0, "stock_tire_label": "Stock 28.7\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "chevy_impala_1959": {
        "id": "chevy_impala_1959",
        "vehicle_type": "car_street",
        "make": "Chevrolet",
        "base_part_id": "chevy_impala_1959",
        "name": "1959 Chevrolet Impala 4-Door Sports Sedan",
        "short_name": "1959 Chevy Impala Sedan",
        "subtitle": "Horizontal Bat-Wing Rear Fins & Flat-Top Panoramic Glass",
        "curb_weight_lbs": 3620.0, "gvwr_lbs": 4634.0, "front_gawr_lbs": 2410.0, "rear_gawr_lbs": 2688.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.47,
        "x_front_axle_m": 1.0184, "x_rear_axle_m": 4.0468, "stock_track_m": 1.5642, "unsprung_wheels_lbs": 217.2,
        "roll_stiffness_nm_rad": 50680.0, "roll_center_z_m": 0.17, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.82, "base_side_cp_x_m": 2.57, "base_side_cp_z_m": 0.65, "base_ref_area_m2": 1.97,
        "ref_mpg": 15.0, "stock_tire_label": "Stock 28.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "chevy_impala_1960": {
        "id": "chevy_impala_1960",
        "vehicle_type": "car_street",
        "make": "Chevrolet",
        "base_part_id": "chevy_impala_1960",
        "name": "1960 Chevrolet Impala Bubble-Top Coupe",
        "short_name": "1960 Chevy Impala Coupe",
        "subtitle": "2-Door Sport Coupe · Restrained Jet-Age Wing Deck",
        "curb_weight_lbs": 3580.0, "gvwr_lbs": 4582.0, "front_gawr_lbs": 2383.0, "rear_gawr_lbs": 2658.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.5,
        "x_front_axle_m": 1.0165, "x_rear_axle_m": 4.0393, "stock_track_m": 1.6284, "unsprung_wheels_lbs": 214.8,
        "roll_stiffness_nm_rad": 50120.0, "roll_center_z_m": 0.18, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.07, "base_side_cp_x_m": 2.57, "base_side_cp_z_m": 0.68, "base_ref_area_m2": 2.16,
        "ref_mpg": 15.5, "stock_tire_label": "Stock 28.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "citroen_ds23_1973": {
        "id": "citroen_ds23_1973",
        "vehicle_type": "car_street",
        "make": "Citroën",
        "base_part_id": "citroen_ds23_1973",
        "name": "1973 Citroën DS 23 IE",
        "short_name": "1973 Citroën DS 23 IE",
        "subtitle": "Flaminio Bertoni Teardrop Icon · Faired Headlights & Skirted Rear",
        "curb_weight_lbs": 2950.0, "gvwr_lbs": 3776.0, "front_gawr_lbs": 1964.0, "rear_gawr_lbs": 2190.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.57,
        "x_front_axle_m": 1.0227, "x_rear_axle_m": 4.1639, "stock_track_m": 1.3683, "unsprung_wheels_lbs": 177.0,
        "roll_stiffness_nm_rad": 41300.0, "roll_center_z_m": 0.21, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.26, "base_side_cp_x_m": 2.34, "base_side_cp_z_m": 0.78, "base_ref_area_m2": 2.18,
        "ref_mpg": 24.0, "stock_tire_label": "Stock 25.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "desoto_firedome_1959": {
        "id": "desoto_firedome_1959",
        "vehicle_type": "car_street",
        "make": "DeSoto",
        "base_part_id": "desoto_firedome_1959",
        "name": "1959 DeSoto Firedome Hardtop",
        "short_name": "1959 DeSoto Firedome",
        "subtitle": "Forward Look Tailfin Hardtop · Swept Chrysler C-Body",
        "curb_weight_lbs": 3870.0, "gvwr_lbs": 4954.0, "front_gawr_lbs": 2576.0, "rear_gawr_lbs": 2873.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.52,
        "x_front_axle_m": 1.0667, "x_rear_axle_m": 4.1572, "stock_track_m": 1.5059, "unsprung_wheels_lbs": 232.2,
        "roll_stiffness_nm_rad": 54180.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.43, "base_side_cp_x_m": 2.63, "base_side_cp_z_m": 0.72, "base_ref_area_m2": 2.1,
        "ref_mpg": 14.0, "stock_tire_label": "Stock 28.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "dodge_lancer_1957": {
        "id": "dodge_lancer_1957",
        "vehicle_type": "car_street",
        "make": "Dodge",
        "base_part_id": "dodge_lancer_1957",
        "name": "1957 Dodge Custom Royal Lancer",
        "short_name": "1957 Dodge Custom Royal Lancer",
        "subtitle": "Virgil Exner Forward Look Hardtop · High Swept Tailfins",
        "curb_weight_lbs": 3690.0, "gvwr_lbs": 4723.0, "front_gawr_lbs": 2456.0, "rear_gawr_lbs": 2739.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.53,
        "x_front_axle_m": 1.0511, "x_rear_axle_m": 4.0964, "stock_track_m": 1.5455, "unsprung_wheels_lbs": 221.4,
        "roll_stiffness_nm_rad": 51660.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.39, "base_side_cp_x_m": 2.59, "base_side_cp_z_m": 0.72, "base_ref_area_m2": 2.17,
        "ref_mpg": 14.5, "stock_tire_label": "Stock 28.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "ford_staff_car_1942": {
        "id": "ford_staff_car_1942",
        "vehicle_type": "car_street",
        "make": "Ford",
        "base_part_id": "ford_staff_car_1942",
        "name": "1942 Ford V8 Super Deluxe Staff Car",
        "short_name": "1942 Ford V8 Staff Car",
        "subtitle": "US Army WWII Fordor Sedan · Pre-Pontoon Bulbous Fenders",
        "curb_weight_lbs": 3240.0, "gvwr_lbs": 4147.0, "front_gawr_lbs": 2156.0, "rear_gawr_lbs": 2405.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.59,
        "x_front_axle_m": 1.0127, "x_rear_axle_m": 3.9026, "stock_track_m": 1.4363, "unsprung_wheels_lbs": 194.4,
        "roll_stiffness_nm_rad": 45360.0, "roll_center_z_m": 0.22, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.48, "base_side_cp_x_m": 2.37, "base_side_cp_z_m": 0.8, "base_ref_area_m2": 2.24,
        "ref_mpg": 16.5, "stock_tire_label": "Stock 28.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "hudson_hornet_1952": {
        "id": "hudson_hornet_1952",
        "vehicle_type": "car_street",
        "make": "Hudson",
        "base_part_id": "hudson_hornet_1952",
        "name": "1952 Hudson Hornet Sedan",
        "short_name": "1952 Hudson Hornet",
        "subtitle": "Step-Down Low-CG NASCAR Champion · Sleek Envelope Fastback",
        "curb_weight_lbs": 3600.0, "gvwr_lbs": 4608.0, "front_gawr_lbs": 2396.0, "rear_gawr_lbs": 2673.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.58,
        "x_front_axle_m": 1.0844, "x_rear_axle_m": 4.1527, "stock_track_m": 1.5549, "unsprung_wheels_lbs": 216.0,
        "roll_stiffness_nm_rad": 50400.0, "roll_center_z_m": 0.21, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.79, "base_side_cp_x_m": 2.54, "base_side_cp_z_m": 0.79, "base_ref_area_m2": 2.39,
        "ref_mpg": 16.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "lincoln_zephyr_1937": {
        "id": "lincoln_zephyr_1937",
        "vehicle_type": "car_street",
        "make": "Lincoln",
        "base_part_id": "lincoln_zephyr_1937",
        "name": "1937 Lincoln-Zephyr V12 Coupe",
        "short_name": "1937 Lincoln-Zephyr Coupe",
        "subtitle": "John Tjaarda & Bob Gregorie Art-Deco Streamliner · First Hit Aero Car",
        "curb_weight_lbs": 3470.0, "gvwr_lbs": 4442.0, "front_gawr_lbs": 2310.0, "rear_gawr_lbs": 2576.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.66,
        "x_front_axle_m": 1.0393, "x_rear_axle_m": 4.1841, "stock_track_m": 1.5447, "unsprung_wheels_lbs": 208.2,
        "roll_stiffness_nm_rad": 48580.0, "roll_center_z_m": 0.24, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.71, "base_side_cp_x_m": 2.56, "base_side_cp_z_m": 0.91, "base_ref_area_m2": 2.73,
        "ref_mpg": 15.5, "stock_tire_label": "Stock 28.7\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "lincoln_presidential_1950": {
        "id": "lincoln_presidential_1950",
        "vehicle_type": "car_street",
        "make": "Lincoln",
        "base_part_id": "lincoln_presidential_1950",
        "name": "1950 Lincoln Cosmopolitan Presidential Parade Convertible",
        "short_name": "1950 Lincoln Presidential Limo",
        "subtitle": "Dietrich Stretched White House Parade Limo · Open-Top Presidential Coach",
        "curb_weight_lbs": 6450.0, "gvwr_lbs": 8256.0, "front_gawr_lbs": 4293.0, "rear_gawr_lbs": 4788.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.54,
        "x_front_axle_m": 1.1895, "x_rear_axle_m": 4.9105, "stock_track_m": 1.473, "unsprung_wheels_lbs": 387.0,
        "roll_stiffness_nm_rad": 90300.0, "roll_center_z_m": 0.2, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.24, "base_side_cp_x_m": 2.93, "base_side_cp_z_m": 0.74, "base_ref_area_m2": 2.12,
        "ref_mpg": 10.0, "stock_tire_label": "Stock 29.9\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "oldsmobile_88_1959": {
        "id": "oldsmobile_88_1959",
        "vehicle_type": "car_street",
        "make": "Oldsmobile",
        "base_part_id": "oldsmobile_88_1959",
        "name": "1959 Oldsmobile Dynamic 88 Hardtop Coupe",
        "short_name": "1959 Olds 88 Hardtop Coupe",
        "subtitle": "Linear-Look Rocket V8 Bubble-Back Hardtop Coupe",
        "curb_weight_lbs": 4160.0, "gvwr_lbs": 5325.0, "front_gawr_lbs": 2769.0, "rear_gawr_lbs": 3088.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.54,
        "x_front_axle_m": 1.0822, "x_rear_axle_m": 4.1902, "stock_track_m": 1.6448, "unsprung_wheels_lbs": 249.6,
        "roll_stiffness_nm_rad": 58240.0, "roll_center_z_m": 0.2, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.7, "base_side_cp_x_m": 2.66, "base_side_cp_z_m": 0.74, "base_ref_area_m2": 2.36,
        "ref_mpg": 14.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "oldsmobile_toronado_1966": {
        "id": "oldsmobile_toronado_1966",
        "vehicle_type": "car_street",
        "make": "Oldsmobile",
        "base_part_id": "oldsmobile_toronado_1966",
        "name": "1966 Oldsmobile Toronado",
        "short_name": "1966 Olds Toronado",
        "subtitle": "425 V8 Front-Wheel-Drive Fastback · Hidden Headlights & Bulged Arches",
        "curb_weight_lbs": 4495.0, "gvwr_lbs": 5754.0, "front_gawr_lbs": 2992.0, "rear_gawr_lbs": 3337.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.52,
        "x_front_axle_m": 1.072, "x_rear_axle_m": 4.1004, "stock_track_m": 1.5145, "unsprung_wheels_lbs": 269.7,
        "roll_stiffness_nm_rad": 62930.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.3, "base_side_cp_x_m": 2.57, "base_side_cp_z_m": 0.71, "base_ref_area_m2": 2.15,
        "ref_mpg": 14.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "peel_p50_1963": {
        "id": "peel_p50_1963",
        "vehicle_type": "three_wheeler",
        "make": "Peel",
        "base_part_id": "peel_p50_1963",
        "name": "1963 Peel P50 Microcar",
        "short_name": "1963 Peel P50",
        "subtitle": "World's Smallest Production Car · 49cc Single-Seat 3-Wheeler",
        "curb_weight_lbs": 130.0, "gvwr_lbs": 166.0, "front_gawr_lbs": 86.0, "rear_gawr_lbs": 96.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.46,
        "x_front_axle_m": 0.3014, "x_rear_axle_m": 1.096, "stock_track_m": 0.7343, "unsprung_wheels_lbs": 45.0,
        "roll_stiffness_nm_rad": 25000.0, "roll_center_z_m": 0.17, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 1.2, "base_side_cp_x_m": 0.66, "base_side_cp_z_m": 0.63, "base_ref_area_m2": 0.94,
        "ref_mpg": 85.0, "stock_tire_label": "Stock 14.2\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "peel_trident_1965": {
        "id": "peel_trident_1965",
        "vehicle_type": "three_wheeler",
        "make": "Peel",
        "base_part_id": "peel_trident_1965",
        "name": "1965 Peel Trident Bubblecar",
        "short_name": "1965 Peel Trident",
        "subtitle": "Jetsons-Style Clear Acrylic Dome 3-Wheeler · Flying Saucer Microcar",
        "curb_weight_lbs": 200.0, "gvwr_lbs": 256.0, "front_gawr_lbs": 133.0, "rear_gawr_lbs": 148.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.45,
        "x_front_axle_m": 0.4026, "x_rear_axle_m": 1.4274, "stock_track_m": 0.7777, "unsprung_wheels_lbs": 45.0,
        "roll_stiffness_nm_rad": 25000.0, "roll_center_z_m": 0.16, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 1.55, "base_side_cp_x_m": 0.88, "base_side_cp_z_m": 0.61, "base_ref_area_m2": 0.99,
        "ref_mpg": 75.0, "stock_tire_label": "Stock 15.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "peugeot_404_berline_1964": {
        "id": "peugeot_404_berline_1964",
        "vehicle_type": "car_street",
        "make": "Peugeot",
        "base_part_id": "peugeot_404_berline_1964",
        "name": "1964 Peugeot 404 Berline Sedan",
        "short_name": "1964 Peugeot 404 Berline",
        "subtitle": "Pininfarina Crisp-Shouldered French Three-Box Sedan",
        "curb_weight_lbs": 2360.0, "gvwr_lbs": 3021.0, "front_gawr_lbs": 1571.0, "rear_gawr_lbs": 1752.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.51,
        "x_front_axle_m": 0.9282, "x_rear_axle_m": 3.4476, "stock_track_m": 1.2996, "unsprung_wheels_lbs": 141.6,
        "roll_stiffness_nm_rad": 33040.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.31, "base_side_cp_x_m": 2.12, "base_side_cp_z_m": 0.7, "base_ref_area_m2": 1.78,
        "ref_mpg": 26.0, "stock_tire_label": "Stock 25.2\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "pontiac_catalina_1960": {
        "id": "pontiac_catalina_1960",
        "vehicle_type": "car_street",
        "make": "Pontiac",
        "base_part_id": "pontiac_catalina_1960",
        "name": "1960 Pontiac Catalina 2-Door Hardtop",
        "short_name": "1960 Pontiac Catalina",
        "subtitle": "Wide-Track Bubble-Top Sport Coupe · Iconic Full-Size Pontiac",
        "curb_weight_lbs": 3940.0, "gvwr_lbs": 5043.0, "front_gawr_lbs": 2622.0, "rear_gawr_lbs": 2925.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.5,
        "x_front_axle_m": 1.0317, "x_rear_axle_m": 4.1268, "stock_track_m": 1.6074, "unsprung_wheels_lbs": 236.4,
        "roll_stiffness_nm_rad": 55160.0, "roll_center_z_m": 0.18, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.16, "base_side_cp_x_m": 2.61, "base_side_cp_z_m": 0.69, "base_ref_area_m2": 2.14,
        "ref_mpg": 14.5, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "tucker_torpedo_1948": {
        "id": "tucker_torpedo_1948",
        "vehicle_type": "car_street",
        "make": "Tucker",
        "base_part_id": "tucker_torpedo_1948",
        "name": "1948 Tucker 48 Torpedo",
        "short_name": "1948 Tucker 48 Torpedo",
        "subtitle": "Alex Tremulis Rear-Engine Streamliner · Cyclops Center Headlight (Claimed Cd 0.30)",
        "curb_weight_lbs": 4200.0, "gvwr_lbs": 5376.0, "front_gawr_lbs": 2796.0, "rear_gawr_lbs": 3118.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.6,
        "x_front_axle_m": 1.112, "x_rear_axle_m": 4.309, "stock_track_m": 1.619, "unsprung_wheels_lbs": 252.0,
        "roll_stiffness_nm_rad": 58800.0, "roll_center_z_m": 0.22, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.36, "base_side_cp_x_m": 2.67, "base_side_cp_z_m": 0.83, "base_ref_area_m2": 2.6,
        "ref_mpg": 17.0, "stock_tire_label": "Stock 29.1\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "allard_clipper_1954": {
        "id": "allard_clipper_1954",
        "vehicle_type": "three_wheeler",
        "make": "Allard",
        "base_part_id": "allard_clipper_1954",
        "name": "1954 Allard Clipper 3-Wheeler",
        "short_name": "1954 Allard Clipper",
        "subtitle": "346cc Fiberglass British 3-Wheeler (1 Front, 2 Rear)",
        "curb_weight_lbs": 670.0, "gvwr_lbs": 858.0, "front_gawr_lbs": 446.0, "rear_gawr_lbs": 498.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.32,
        "x_front_axle_m": 0.5069, "x_rear_axle_m": 2.1372, "stock_track_m": 0.7252, "unsprung_wheels_lbs": 45.0,
        "roll_stiffness_nm_rad": 25000.0, "roll_center_z_m": 0.12, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 1.68, "base_side_cp_x_m": 1.32, "base_side_cp_z_m": 0.44, "base_ref_area_m2": 0.66,
        "ref_mpg": 62.0, "stock_tire_label": "Stock 16.5\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "bond_bug_700e_1971": {
        "id": "bond_bug_700e_1971",
        "vehicle_type": "three_wheeler",
        "make": "Bond",
        "base_part_id": "bond_bug_700e_1971",
        "name": "1971 Bond Bug 700E Wedge 3-Wheeler",
        "short_name": "1971 Bond Bug 700E",
        "subtitle": "Tom Karen Ogle Wedge Canopy 3-Wheeler · Reliant 700cc",
        "curb_weight_lbs": 870.0, "gvwr_lbs": 1114.0, "front_gawr_lbs": 579.0, "rear_gawr_lbs": 646.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.5,
        "x_front_axle_m": 0.5719, "x_rear_axle_m": 2.1343, "stock_track_m": 1.2694, "unsprung_wheels_lbs": 52.2,
        "roll_stiffness_nm_rad": 25000.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 2.66, "base_side_cp_x_m": 1.34, "base_side_cp_z_m": 0.69, "base_ref_area_m2": 1.7,
        "ref_mpg": 50.0, "stock_tire_label": "Stock 18.9\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "dymaxion_1933": {
        "id": "dymaxion_1933",
        "vehicle_type": "three_wheeler",
        "make": "Dymaxion",
        "base_part_id": "dymaxion_1933",
        "name": "1933 Buckminster Fuller Dymaxion Car",
        "short_name": "1933 Dymaxion Car",
        "subtitle": "20-ft Teardrop 3-Wheeler · 2 Front Drive + 1 Rear Rudder Wheel",
        "curb_weight_lbs": 2300.0, "gvwr_lbs": 2944.0, "front_gawr_lbs": 1531.0, "rear_gawr_lbs": 1708.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.7,
        "x_front_axle_m": 1.4945, "x_rear_axle_m": 4.88, "stock_track_m": 1.532, "unsprung_wheels_lbs": 138.0,
        "roll_stiffness_nm_rad": 32200.0, "roll_center_z_m": 0.26, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 8.12, "base_side_cp_x_m": 2.93, "base_side_cp_z_m": 0.96, "base_ref_area_m2": 3.01,
        "ref_mpg": 30.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "inter_175a_1955": {
        "id": "inter_175a_1955",
        "vehicle_type": "three_wheeler",
        "make": "Inter",
        "base_part_id": "inter_175a_1955",
        "name": "1955 Inter 175A Berline Bubblecar",
        "short_name": "1955 Inter 175A Berline",
        "subtitle": "French Aircraft-Builder Tandem Cockpit 3-Wheeler (2 Front, 1 Rear)",
        "curb_weight_lbs": 440.0, "gvwr_lbs": 563.0, "front_gawr_lbs": 293.0, "rear_gawr_lbs": 327.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.49,
        "x_front_axle_m": 0.6342, "x_rear_axle_m": 2.478, "stock_track_m": 0.9454, "unsprung_wheels_lbs": 45.0,
        "roll_stiffness_nm_rad": 25000.0, "roll_center_z_m": 0.18, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 2.71, "base_side_cp_x_m": 1.42, "base_side_cp_z_m": 0.66, "base_ref_area_m2": 1.26,
        "ref_mpg": 70.0, "stock_tire_label": "Stock 16.5\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "auto_union_rekordwagen_1937": {
        "id": "auto_union_rekordwagen_1937",
        "vehicle_type": "race_concept",
        "make": "Auto Union",
        "base_part_id": "auto_union_rekordwagen_1937",
        "name": "1937 Auto Union Type C Stromlinien Rekordwagen",
        "short_name": "1937 Auto Union Rekordwagen",
        "subtitle": "Bernd Rosemeyer 252-mph Autobahn Land-Speed V16 Streamliner",
        "curb_weight_lbs": 2250.0, "gvwr_lbs": 2880.0, "front_gawr_lbs": 1498.0, "rear_gawr_lbs": 1670.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.59,
        "x_front_axle_m": 1.2491, "x_rear_axle_m": 3.6312, "stock_track_m": 1.3472, "unsprung_wheels_lbs": 135.0,
        "roll_stiffness_nm_rad": 31500.0, "roll_center_z_m": 0.22, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.48, "base_side_cp_x_m": 2.79, "base_side_cp_z_m": 0.81, "base_ref_area_m2": 2.54,
        "ref_mpg": 6.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "mercedes_540k_streamliner_1938": {
        "id": "mercedes_540k_streamliner_1938",
        "vehicle_type": "race_concept",
        "make": "Mercedes-Benz",
        "base_part_id": "mercedes_540k_streamliner_1938",
        "name": "1938 Mercedes-Benz 540K Streamliner",
        "short_name": "1938 Mercedes 540K Streamliner",
        "subtitle": "One-Off Sindelfingen Aluminum Teardrop Wind-Tunnel Autobahn Coupe (Cd ~0.36)",
        "curb_weight_lbs": 4700.0, "gvwr_lbs": 6016.0, "front_gawr_lbs": 3128.0, "rear_gawr_lbs": 3489.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.5,
        "x_front_axle_m": 0.9953, "x_rear_axle_m": 3.9543, "stock_track_m": 1.4417, "unsprung_wheels_lbs": 282.0,
        "roll_stiffness_nm_rad": 65800.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.13, "base_side_cp_x_m": 2.58, "base_side_cp_z_m": 0.69, "base_ref_area_m2": 2.04,
        "ref_mpg": 11.0, "stock_tire_label": "Stock 29.1\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "mercedes_w196_monoposto_1954": {
        "id": "mercedes_w196_monoposto_1954",
        "vehicle_type": "race_concept",
        "make": "Mercedes-Benz",
        "base_part_id": "mercedes_w196_monoposto_1954",
        "name": "1954 Mercedes-Benz W196 Monoposto (Open-Wheel F1)",
        "short_name": "1954 Mercedes W196 Monoposto F1",
        "subtitle": "Juan Manuel Fangio Championship Open-Wheel Formula 1 Silver Arrow",
        "curb_weight_lbs": 1410.0, "gvwr_lbs": 1805.0, "front_gawr_lbs": 939.0, "rear_gawr_lbs": 1047.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.39,
        "x_front_axle_m": 0.8442, "x_rear_axle_m": 3.1557, "stock_track_m": 1.5489, "unsprung_wheels_lbs": 84.6,
        "roll_stiffness_nm_rad": 25000.0, "roll_center_z_m": 0.14, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 2.96, "base_side_cp_x_m": 1.93, "base_side_cp_z_m": 0.53, "base_ref_area_m2": 1.39,
        "ref_mpg": 8.0, "stock_tire_label": "Stock 26.4\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "mercedes_w196_monza_1955": {
        "id": "mercedes_w196_monza_1955",
        "vehicle_type": "race_concept",
        "make": "Mercedes-Benz",
        "base_part_id": "mercedes_w196_monza_1955",
        "name": "1955 Mercedes-Benz W196 Streamline Monza",
        "short_name": "1955 Mercedes W196 Streamliner",
        "subtitle": "Full-Fendered High-Speed Formula 1 Streamliner (Direct A/B vs Open-Wheel W196!)",
        "curb_weight_lbs": 1540.0, "gvwr_lbs": 1971.0, "front_gawr_lbs": 1025.0, "rear_gawr_lbs": 1143.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.39,
        "x_front_axle_m": 0.9093, "x_rear_axle_m": 3.1609, "stock_track_m": 1.2138, "unsprung_wheels_lbs": 92.4,
        "roll_stiffness_nm_rad": 25000.0, "roll_center_z_m": 0.15, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 3.24, "base_side_cp_x_m": 2.08, "base_side_cp_z_m": 0.54, "base_ref_area_m2": 1.32,
        "ref_mpg": 9.0, "stock_tire_label": "Stock 26.4\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "mercedes_300slr_1955": {
        "id": "mercedes_300slr_1955",
        "vehicle_type": "race_concept",
        "make": "Mercedes-Benz",
        "base_part_id": "mercedes_300slr_1955",
        "name": "1955 Mercedes-Benz 300 SLR Roadster (W196S)",
        "short_name": "1955 Mercedes 300 SLR",
        "subtitle": "Stirling Moss Mille Miglia Winner · Open-Cockpit Endurance Racer",
        "curb_weight_lbs": 1985.0, "gvwr_lbs": 2541.0, "front_gawr_lbs": 1321.0, "rear_gawr_lbs": 1474.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.41,
        "x_front_axle_m": 0.9245, "x_rear_axle_m": 3.268, "stock_track_m": 1.356, "unsprung_wheels_lbs": 119.1,
        "roll_stiffness_nm_rad": 27790.0, "roll_center_z_m": 0.15, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 3.33, "base_side_cp_x_m": 2.06, "base_side_cp_z_m": 0.56, "base_ref_area_m2": 1.52,
        "ref_mpg": 9.5, "stock_tire_label": "Stock 26.4\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "mercedes_300slr_uhlenhaut_1955": {
        "id": "mercedes_300slr_uhlenhaut_1955",
        "vehicle_type": "race_concept",
        "make": "Mercedes-Benz",
        "base_part_id": "mercedes_300slr_uhlenhaut_1955",
        "name": "1955 Mercedes-Benz 300 SLR Uhlenhaut Coupe",
        "short_name": "1955 Mercedes 300 SLR Uhlenhaut",
        "subtitle": "Closed Gullwing 180-mph Street-Legal Racer (World's Most Valuable Car)",
        "curb_weight_lbs": 2200.0, "gvwr_lbs": 2816.0, "front_gawr_lbs": 1464.0, "rear_gawr_lbs": 1633.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.46,
        "x_front_axle_m": 0.946, "x_rear_axle_m": 3.2895, "stock_track_m": 1.3329, "unsprung_wheels_lbs": 132.0,
        "roll_stiffness_nm_rad": 30800.0, "roll_center_z_m": 0.17, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 3.79, "base_side_cp_x_m": 2.06, "base_side_cp_z_m": 0.64, "base_ref_area_m2": 1.7,
        "ref_mpg": 10.5, "stock_tire_label": "Stock 26.4\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "american_lafrance_ford_1939": {
        "id": "american_lafrance_ford_1939",
        "vehicle_type": "fire_emergency",
        "make": "American LaFrance",
        "base_part_id": "american_lafrance_ford_1939",
        "name": "1939 American LaFrance-Ford Fire Truck",
        "short_name": "1939 American LaFrance Ford Fire Truck",
        "subtitle": "Pre-War V8 Open-Cab Municipal Fire Pumper · Ladder & Hose Body",
        "curb_weight_lbs": 12500.0, "gvwr_lbs": 16000.0, "front_gawr_lbs": 8320.0, "rear_gawr_lbs": 9280.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.81,
        "x_front_axle_m": 1.0695, "x_rear_axle_m": 5.0715, "stock_track_m": 1.7581, "unsprung_wheels_lbs": 750.0,
        "roll_stiffness_nm_rad": 175000.0, "roll_center_z_m": 0.3, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 10.54, "base_side_cp_x_m": 3.31, "base_side_cp_z_m": 1.1, "base_ref_area_m2": 3.72,
        "ref_mpg": 7.0, "stock_tire_label": "Stock 34.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "horch_853_firetruck_1941": {
        "id": "horch_853_firetruck_1941",
        "vehicle_type": "fire_emergency",
        "make": "Horch",
        "base_part_id": "horch_853_firetruck_1941",
        "name": "1941 Horch 853 AS12 Streamlined Fire Truck (Lepil)",
        "short_name": "1941 Horch 853 Fire Truck",
        "subtitle": "One-Off Teardrop Streamlined Fastback German Fire Engine!",
        "curb_weight_lbs": 6800.0, "gvwr_lbs": 8704.0, "front_gawr_lbs": 4526.0, "rear_gawr_lbs": 5048.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.67,
        "x_front_axle_m": 1.09, "x_rear_axle_m": 4.0057, "stock_track_m": 1.5063, "unsprung_wheels_lbs": 408.0,
        "roll_stiffness_nm_rad": 95200.0, "roll_center_z_m": 0.25, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.95, "base_side_cp_x_m": 2.62, "base_side_cp_z_m": 0.92, "base_ref_area_m2": 2.71,
        "ref_mpg": 10.0, "stock_tire_label": "Stock 29.9\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "packard_1508_hearse_1937": {
        "id": "packard_1508_hearse_1937",
        "vehicle_type": "fire_emergency",
        "make": "Packard",
        "base_part_id": "packard_1508_hearse_1937",
        "name": "1937 Packard 1508 Super Eight Hearse",
        "short_name": "1937 Packard 1508 Hearse",
        "subtitle": "Pre-War Carved-Side Coachbuilt Professional Funeral Coach",
        "curb_weight_lbs": 5500.0, "gvwr_lbs": 7040.0, "front_gawr_lbs": 3661.0, "rear_gawr_lbs": 4083.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.75,
        "x_front_axle_m": 1.1305, "x_rear_axle_m": 4.6113, "stock_track_m": 1.5747, "unsprung_wheels_lbs": 330.0,
        "roll_stiffness_nm_rad": 77000.0, "roll_center_z_m": 0.28, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 8.47, "base_side_cp_x_m": 2.86, "base_side_cp_z_m": 1.03, "base_ref_area_m2": 3.15,
        "ref_mpg": 11.0, "stock_tire_label": "Stock 30.7\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "peugeot_104_kickers_1989": {
        "id": "peugeot_104_kickers_1989",
        "vehicle_type": "fire_emergency",
        "make": "Peugeot",
        "base_part_id": "peugeot_104_kickers_1989",
        "name": "1989 Peugeot 104 Kickers Boot Car (Tour de France)",
        "short_name": "1989 Peugeot 104 Kickers Boot",
        "subtitle": "Tour de France Publicity Caravan · Giant Drivable Leather Boot!",
        "curb_weight_lbs": 2100.0, "gvwr_lbs": 2688.0, "front_gawr_lbs": 1398.0, "rear_gawr_lbs": 1559.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.77,
        "x_front_axle_m": 0.792, "x_rear_axle_m": 2.808, "stock_track_m": 1.1241, "unsprung_wheels_lbs": 126.0,
        "roll_stiffness_nm_rad": 29400.0, "roll_center_z_m": 0.28, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.23, "base_side_cp_x_m": 1.73, "base_side_cp_z_m": 1.05, "base_ref_area_m2": 2.36,
        "ref_mpg": 24.0, "stock_tire_label": "Stock 22.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "renault_bic_tdf_1953": {
        "id": "renault_bic_tdf_1953",
        "vehicle_type": "fire_emergency",
        "make": "Renault",
        "base_part_id": "renault_bic_tdf_1953",
        "name": "1953 Renault 2500 kg Bic Caravan Truck (Tour de France)",
        "short_name": "1953 Renault Bic Caravan Truck",
        "subtitle": "Tour de France Publicity Caravan · Streamlined Bullet-Nose Utility Truck",
        "curb_weight_lbs": 7200.0, "gvwr_lbs": 9216.0, "front_gawr_lbs": 4792.0, "rear_gawr_lbs": 5345.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.77,
        "x_front_axle_m": 1.1445, "x_rear_axle_m": 4.1965, "stock_track_m": 1.8019, "unsprung_wheels_lbs": 432.0,
        "roll_stiffness_nm_rad": 100800.0, "roll_center_z_m": 0.28, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 7.92, "base_side_cp_x_m": 2.62, "base_side_cp_z_m": 1.05, "base_ref_area_m2": 3.65,
        "ref_mpg": 11.0, "stock_tire_label": "Stock 29.9\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "white_labatts_streamliner_1947": {
        "id": "white_labatts_streamliner_1947",
        "vehicle_type": "commercial",
        "make": "White",
        "base_part_id": "white_labatts_streamliner_1947",
        "name": "1947 White COE Labatt's Streamliner Semi-Truck",
        "short_name": "1947 White Labatt's Streamliner",
        "subtitle": "Count Alexis de Sakhnoffsky Art-Deco Streamlined Tractor + Beer Trailer!",
        "curb_weight_lbs": 24000.0, "gvwr_lbs": 30720.0, "front_gawr_lbs": 15974.0, "rear_gawr_lbs": 17818.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 1.07,
        "x_front_axle_m": 1.334, "x_rear_axle_m": 10.034, "stock_track_m": 2.059, "unsprung_wheels_lbs": 1440.0,
        "roll_stiffness_nm_rad": 336000.0, "roll_center_z_m": 0.39, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 23.46, "base_side_cp_x_m": 5.57, "base_side_cp_z_m": 1.46, "base_ref_area_m2": 5.74,
        "ref_mpg": 6.5, "stock_tire_label": "Stock 38.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "saab_92h_motorhome_1963": {
        "id": "saab_92h_motorhome_1963",
        "vehicle_type": "vans",
        "make": "Saab",
        "base_part_id": "saab_92h_motorhome_1963",
        "name": "1963 Saab 92H Motorhome Camper",
        "short_name": "1963 Saab 92H Motorhome",
        "subtitle": "Torsten Johannesson Swedish Egg-Shaped Two-Stroke Micro-Motorhome",
        "curb_weight_lbs": 2750.0, "gvwr_lbs": 3520.0, "front_gawr_lbs": 1830.0, "rear_gawr_lbs": 2042.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.89,
        "x_front_axle_m": 0.9533, "x_rear_axle_m": 3.627, "stock_track_m": 1.9549, "unsprung_wheels_lbs": 165.0,
        "roll_stiffness_nm_rad": 38500.0, "roll_center_z_m": 0.33, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 7.82, "base_side_cp_x_m": 2.23, "base_side_cp_z_m": 1.21, "base_ref_area_m2": 4.64,
        "ref_mpg": 24.0, "stock_tire_label": "Stock 24.4\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "ford_f100_1939": {
        "id": "ford_f100_1939",
        "vehicle_type": "pickup",
        "make": "Ford",
        "base_part_id": "ford_f100_1939",
        "name": "1939 Ford Half-Ton Pickup Truck",
        "short_name": "1939 Ford Pickup",
        "subtitle": "Pre-War Barrel-Nose Flathead V8 Pickup · Open Steel Bed Benchmark",
        "curb_weight_lbs": 2850.0, "gvwr_lbs": 3648.0, "front_gawr_lbs": 1897.0, "rear_gawr_lbs": 2116.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.67,
        "x_front_axle_m": 0.9533, "x_rear_axle_m": 3.6735, "stock_track_m": 1.2826, "unsprung_wheels_lbs": 171.0,
        "roll_stiffness_nm_rad": 39900.0, "roll_center_z_m": 0.25, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.89, "base_side_cp_x_m": 2.23, "base_side_cp_z_m": 0.91, "base_ref_area_m2": 2.31,
        "ref_mpg": 15.0, "stock_tire_label": "Stock 29.1\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "willys_pickup_1950": {
        "id": "willys_pickup_1950",
        "vehicle_type": "pickup",
        "make": "Willys",
        "base_part_id": "willys_pickup_1950",
        "name": "1950 Willys-Overland Jeep Pickup Truck",
        "short_name": "1950 Willys Jeep Pickup",
        "subtitle": "Flat-Fender 4WD Utility Pickup · Vertical Grille & Open Step-Side Bed",
        "curb_weight_lbs": 3150.0, "gvwr_lbs": 4032.0, "front_gawr_lbs": 2097.0, "rear_gawr_lbs": 2339.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.72,
        "x_front_axle_m": 0.8639, "x_rear_axle_m": 3.5492, "stock_track_m": 1.3169, "unsprung_wheels_lbs": 189.0,
        "roll_stiffness_nm_rad": 44100.0, "roll_center_z_m": 0.27, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.39, "base_side_cp_x_m": 2.24, "base_side_cp_z_m": 0.99, "base_ref_area_m2": 2.56,
        "ref_mpg": 14.0, "stock_tire_label": "Stock 30.7\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "willys_fc170_1957": {
        "id": "willys_fc170_1957",
        "vehicle_type": "pickup",
        "make": "Willys",
        "base_part_id": "willys_fc170_1957",
        "name": "1957 Willys Jeep FC-170 Forward Control Pickup",
        "short_name": "1957 Willys FC-170 Cabover Pickup",
        "subtitle": "Brooks Stevens Cab-Over-Engine 4x4 Pickup · Flat Vertical Windshield Wall",
        "curb_weight_lbs": 3490.0, "gvwr_lbs": 4467.0, "front_gawr_lbs": 2323.0, "rear_gawr_lbs": 2591.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.77,
        "x_front_axle_m": 0.9912, "x_rear_axle_m": 3.5267, "stock_track_m": 1.5718, "unsprung_wheels_lbs": 209.4,
        "roll_stiffness_nm_rad": 48860.0, "roll_center_z_m": 0.28, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.7, "base_side_cp_x_m": 2.21, "base_side_cp_z_m": 1.05, "base_ref_area_m2": 3.21,
        "ref_mpg": 13.5, "stock_tire_label": "Stock 30.7\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "citroen_ami8_break_1974": {
        "id": "citroen_ami8_break_1974",
        "vehicle_type": "suv_wagon",
        "make": "Citroën",
        "base_part_id": "citroen_ami8_break_1974",
        "name": "1974 Citroën Ami 8 Break Wagon",
        "short_name": "1974 Citroën Ami 8 Break",
        "subtitle": "602cc Flat-Twin French Economy Wagon · Quirky High-Roof Silhouette",
        "curb_weight_lbs": 1630.0, "gvwr_lbs": 2086.0, "front_gawr_lbs": 1085.0, "rear_gawr_lbs": 1210.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.64,
        "x_front_axle_m": 0.8179, "x_rear_axle_m": 3.192, "stock_track_m": 1.3483, "unsprung_wheels_lbs": 97.8,
        "roll_stiffness_nm_rad": 25000.0, "roll_center_z_m": 0.24, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.87, "base_side_cp_x_m": 1.92, "base_side_cp_z_m": 0.88, "base_ref_area_m2": 2.38,
        "ref_mpg": 38.0, "stock_tire_label": "Stock 22.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "ford_woodie_1937": {
        "id": "ford_woodie_1937",
        "vehicle_type": "suv_wagon",
        "make": "Ford",
        "base_part_id": "ford_woodie_1937",
        "name": "1937 Ford V8 DeLuxe Station Wagon (Woodie)",
        "short_name": "1937 Ford V8 Woodie Wagon",
        "subtitle": "Pre-War Slantback Nose & Square Maple-Bodied Woodie Wagon",
        "curb_weight_lbs": 3120.0, "gvwr_lbs": 3994.0, "front_gawr_lbs": 2077.0, "rear_gawr_lbs": 2317.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.64,
        "x_front_axle_m": 0.851, "x_rear_axle_m": 3.657, "stock_track_m": 1.3583, "unsprung_wheels_lbs": 187.2,
        "roll_stiffness_nm_rad": 43680.0, "roll_center_z_m": 0.24, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.59, "base_side_cp_x_m": 2.21, "base_side_cp_z_m": 0.88, "base_ref_area_m2": 2.33,
        "ref_mpg": 15.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "kaiser_jeepster_1966": {
        "id": "kaiser_jeepster_1966",
        "vehicle_type": "suv_wagon",
        "make": "Jeep",
        "base_part_id": "kaiser_jeepster_1966",
        "name": "1966 Kaiser Jeepster Commando (C101)",
        "short_name": "1966 Kaiser Jeepster Commando",
        "subtitle": "Open-Top 4x4 Utility Roadster w/ Angled Rear Continental Spare",
        "curb_weight_lbs": 2750.0, "gvwr_lbs": 3520.0, "front_gawr_lbs": 1830.0, "rear_gawr_lbs": 2042.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.52,
        "x_front_axle_m": 0.856, "x_rear_axle_m": 3.2528, "stock_track_m": 1.2913, "unsprung_wheels_lbs": 165.0,
        "roll_stiffness_nm_rad": 38500.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.22, "base_side_cp_x_m": 2.05, "base_side_cp_z_m": 0.71, "base_ref_area_m2": 1.8,
        "ref_mpg": 16.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "peugeot_504_dangel_1982": {
        "id": "peugeot_504_dangel_1982",
        "vehicle_type": "suv_wagon",
        "make": "Peugeot",
        "base_part_id": "peugeot_504_dangel_1982",
        "name": "1982 Peugeot 504 Break Dangel 4x4",
        "short_name": "1982 Peugeot 504 Dangel 4x4",
        "subtitle": "Paris-Dakar Lifted 4x4 Estate Wagon · High-Clearance Expedition Rig",
        "curb_weight_lbs": 3240.0, "gvwr_lbs": 4147.0, "front_gawr_lbs": 2156.0, "rear_gawr_lbs": 2405.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.61,
        "x_front_axle_m": 0.984, "x_rear_axle_m": 3.768, "stock_track_m": 1.4196, "unsprung_wheels_lbs": 194.4,
        "roll_stiffness_nm_rad": 45360.0, "roll_center_z_m": 0.22, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.54, "base_side_cp_x_m": 2.3, "base_side_cp_z_m": 0.83, "base_ref_area_m2": 2.31,
        "ref_mpg": 21.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "willys_wagon_1948": {
        "id": "willys_wagon_1948",
        "vehicle_type": "suv_wagon",
        "make": "Willys",
        "base_part_id": "willys_wagon_1948",
        "name": "1948 Willys-Overland Jeep Station Wagon",
        "short_name": "1948 Willys Jeep Wagon",
        "subtitle": "First All-Steel Station Wagon · Flat-Nose Pre-Facelift Brick",
        "curb_weight_lbs": 2900.0, "gvwr_lbs": 3712.0, "front_gawr_lbs": 1930.0, "rear_gawr_lbs": 2153.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.7,
        "x_front_axle_m": 0.8288, "x_rear_axle_m": 3.4944, "stock_track_m": 1.6895, "unsprung_wheels_lbs": 174.0,
        "roll_stiffness_nm_rad": 40600.0, "roll_center_z_m": 0.26, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.93, "base_side_cp_x_m": 2.15, "base_side_cp_z_m": 0.96, "base_ref_area_m2": 3.13,
        "ref_mpg": 15.0, "stock_tire_label": "Stock 29.9\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "cadillac_series75_1942": {
        "id": "cadillac_series75_1942",
        "vehicle_type": "car_street",
        "make": "Cadillac",
        "base_part_id": "cadillac_series75_1942",
        "name": "1942 Cadillac Series 75 Fleetwood Sedan",
        "short_name": "1942 Cadillac Series 75",
        "subtitle": "Wartime Blackout-Trim Fleetwood Formal Limousine Sedan",
        "curb_weight_lbs": 4750.0, "gvwr_lbs": 6080.0, "front_gawr_lbs": 3162.0, "rear_gawr_lbs": 3526.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.62,
        "x_front_axle_m": 1.1213, "x_rear_axle_m": 4.5137, "stock_track_m": 1.3618, "unsprung_wheels_lbs": 285.0,
        "roll_stiffness_nm_rad": 66500.0, "roll_center_z_m": 0.23, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 6.76, "base_side_cp_x_m": 2.76, "base_side_cp_z_m": 0.85, "base_ref_area_m2": 2.27,
        "ref_mpg": 12.5, "stock_tire_label": "Stock 29.9\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "chevy_corvette_c3_1969": {
        "id": "chevy_corvette_c3_1969",
        "vehicle_type": "car_street",
        "make": "Chevrolet",
        "base_part_id": "chevy_corvette_c3_1969",
        "name": "1969 Chevrolet Corvette C3 Stingray Convertible",
        "short_name": "1969 Chevy Corvette C3",
        "subtitle": "Mako Shark C3 Open-Top Sports Car · Long Nose & Chopped Kamm Tail",
        "curb_weight_lbs": 3245.0, "gvwr_lbs": 4154.0, "front_gawr_lbs": 2160.0, "rear_gawr_lbs": 2409.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.43,
        "x_front_axle_m": 1.0208, "x_rear_axle_m": 3.596, "stock_track_m": 1.3608, "unsprung_wheels_lbs": 194.7,
        "roll_stiffness_nm_rad": 45430.0, "roll_center_z_m": 0.16, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 3.8, "base_side_cp_x_m": 2.23, "base_side_cp_z_m": 0.59, "base_ref_area_m2": 1.59,
        "ref_mpg": 15.0, "stock_tire_label": "Stock 26.8\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "citroen_traction_1953": {
        "id": "citroen_traction_1953",
        "vehicle_type": "car_street",
        "make": "Citroën",
        "base_part_id": "citroen_traction_1953",
        "name": "1953 Citroën Traction Avant 15-Six",
        "short_name": "1953 Citroën Traction Avant",
        "subtitle": "Low-Slung Unibody Front-Wheel-Drive Classic · Predecessor to the DS",
        "curb_weight_lbs": 2920.0, "gvwr_lbs": 3738.0, "front_gawr_lbs": 1944.0, "rear_gawr_lbs": 2168.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.54,
        "x_front_axle_m": 0.833, "x_rear_axle_m": 3.9746, "stock_track_m": 1.5569, "unsprung_wheels_lbs": 175.2,
        "roll_stiffness_nm_rad": 40880.0, "roll_center_z_m": 0.2, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.85, "base_side_cp_x_m": 2.28, "base_side_cp_z_m": 0.74, "base_ref_area_m2": 2.21,
        "ref_mpg": 19.0, "stock_tire_label": "Stock 26.8\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "citroen_cx_1974": {
        "id": "citroen_cx_1974",
        "vehicle_type": "car_street",
        "make": "Citroën",
        "base_part_id": "citroen_cx_1974",
        "name": "1974 Citroën CX 2000",
        "short_name": "1974 Citroën CX 2000",
        "subtitle": "Named Literally After Drag Coefficient 'Cx' · Robert Opron Kammback Icon!",
        "curb_weight_lbs": 2790.0, "gvwr_lbs": 3571.0, "front_gawr_lbs": 1857.0, "rear_gawr_lbs": 2071.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.5,
        "x_front_axle_m": 1.0019, "x_rear_axle_m": 3.7513, "stock_track_m": 1.4247, "unsprung_wheels_lbs": 167.4,
        "roll_stiffness_nm_rad": 39060.0, "roll_center_z_m": 0.19, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.44, "base_side_cp_x_m": 2.24, "base_side_cp_z_m": 0.69, "base_ref_area_m2": 1.96,
        "ref_mpg": 27.0, "stock_tire_label": "Stock 24.8\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "delahaye_175s_1949": {
        "id": "delahaye_175s_1949",
        "vehicle_type": "car_street",
        "make": "Delahaye",
        "base_part_id": "delahaye_175s_1949",
        "name": "1949 Delahaye Type 175 S Roadster (Saoutchik)",
        "short_name": "1949 Delahaye 175 S Saoutchik",
        "subtitle": "Extravagant French Art-Deco Coachbuilt Roadster w/ Full Enclosed Pontoon Skirts",
        "curb_weight_lbs": 3650.0, "gvwr_lbs": 4672.0, "front_gawr_lbs": 2429.0, "rear_gawr_lbs": 2710.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.4,
        "x_front_axle_m": 1.0455, "x_rear_axle_m": 3.876, "stock_track_m": 1.1817, "unsprung_wheels_lbs": 219.0,
        "roll_stiffness_nm_rad": 51100.0, "roll_center_z_m": 0.15, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 3.87, "base_side_cp_x_m": 2.45, "base_side_cp_z_m": 0.55, "base_ref_area_m2": 1.35,
        "ref_mpg": 14.0, "stock_tire_label": "Stock 28.3\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "ferrari_250gt_cal_1958": {
        "id": "ferrari_250gt_cal_1958",
        "vehicle_type": "car_street",
        "make": "Ferrari",
        "base_part_id": "ferrari_250gt_cal_1958",
        "name": "1958 Ferrari 250 GT LWB California Spyder",
        "short_name": "1958 Ferrari 250 GT California",
        "subtitle": "Scaglietti Open-Top Colombo V12 Grand Tourer · Classic Italian Proportions",
        "curb_weight_lbs": 2425.0, "gvwr_lbs": 3104.0, "front_gawr_lbs": 1614.0, "rear_gawr_lbs": 1800.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.47,
        "x_front_axle_m": 0.9482, "x_rear_axle_m": 3.4619, "stock_track_m": 1.3376, "unsprung_wheels_lbs": 145.5,
        "roll_stiffness_nm_rad": 33950.0, "roll_center_z_m": 0.17, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 3.9, "base_side_cp_x_m": 2.12, "base_side_cp_z_m": 0.64, "base_ref_area_m2": 1.7,
        "ref_mpg": 14.0, "stock_tire_label": "Stock 26.4\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "vw_kdf_beetle_1938": {
        "id": "vw_kdf_beetle_1938",
        "vehicle_type": "car_street",
        "make": "Volkswagen",
        "base_part_id": "vw_kdf_beetle_1938",
        "name": "1938 KdF-Wagen / Split-Window VW Beetle",
        "short_name": "1938 KdF-Wagen / VW Beetle",
        "subtitle": "Ferdinand Porsche's Original Teardrop People's Car (Direct Sibling to 1939 Type 64!)",
        "curb_weight_lbs": 1610.0, "gvwr_lbs": 2061.0, "front_gawr_lbs": 1072.0, "rear_gawr_lbs": 1195.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.56,
        "x_front_axle_m": 0.8547, "x_rear_axle_m": 3.2153, "stock_track_m": 1.1281, "unsprung_wheels_lbs": 96.6,
        "roll_stiffness_nm_rad": 25000.0, "roll_center_z_m": 0.2, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.28, "base_side_cp_x_m": 1.95, "base_side_cp_z_m": 0.76, "base_ref_area_m2": 1.79,
        "ref_mpg": 34.0, "stock_tire_label": "Stock 25.2\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "mercedes_170s_1950": {
        "id": "mercedes_170s_1950",
        "vehicle_type": "car_street",
        "make": "Mercedes-Benz",
        "base_part_id": "mercedes_170s_1950",
        "name": "1950 Mercedes-Benz 170 S Cabriolet (Closed)",
        "short_name": "1950 Mercedes 170 S Cabriolet",
        "subtitle": "Pre-Ponton Flowing-Fender Post-War German Luxury Cabriolet",
        "curb_weight_lbs": 2780.0, "gvwr_lbs": 3558.0, "front_gawr_lbs": 1850.0, "rear_gawr_lbs": 2064.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.54,
        "x_front_axle_m": 0.801, "x_rear_axle_m": 3.5378, "stock_track_m": 1.3209, "unsprung_wheels_lbs": 166.8,
        "roll_stiffness_nm_rad": 38920.0, "roll_center_z_m": 0.2, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.57, "base_side_cp_x_m": 2.14, "base_side_cp_z_m": 0.74, "base_ref_area_m2": 1.92,
        "ref_mpg": 21.0, "stock_tire_label": "Stock 27.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "mercury_cougar_1970": {
        "id": "mercury_cougar_1970",
        "vehicle_type": "car_street",
        "make": "Mercury",
        "base_part_id": "mercury_cougar_1970",
        "name": "1970 Mercury Cougar XR-7 Hardtop",
        "short_name": "1970 Mercury Cougar",
        "subtitle": "Classic American Pony-Muscle Hardtop · Hidden Headlamps & Electric-Shaver Grille",
        "curb_weight_lbs": 3385.0, "gvwr_lbs": 4333.0, "front_gawr_lbs": 2253.0, "rear_gawr_lbs": 2513.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.47,
        "x_front_axle_m": 1.0458, "x_rear_axle_m": 3.8595, "stock_track_m": 1.4442, "unsprung_wheels_lbs": 203.1,
        "roll_stiffness_nm_rad": 47390.0, "roll_center_z_m": 0.17, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.4, "base_side_cp_x_m": 2.39, "base_side_cp_z_m": 0.64, "base_ref_area_m2": 1.81,
        "ref_mpg": 15.0, "stock_tire_label": "Stock 26.4\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "panhard_dynamic_1937": {
        "id": "panhard_dynamic_1937",
        "vehicle_type": "car_street",
        "make": "Panhard",
        "base_part_id": "panhard_dynamic_1937",
        "name": "1937 Panhard et Levassor Dynamic",
        "short_name": "1937 Panhard Dynamic",
        "subtitle": "Louis Bionier Center-Steer Art-Deco Streamliner · Fully Skirted Fenders",
        "curb_weight_lbs": 3520.0, "gvwr_lbs": 4506.0, "front_gawr_lbs": 2343.0, "rear_gawr_lbs": 2613.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.57,
        "x_front_axle_m": 1.0692, "x_rear_axle_m": 3.8394, "stock_track_m": 1.291, "unsprung_wheels_lbs": 211.2,
        "roll_stiffness_nm_rad": 49280.0, "roll_center_z_m": 0.21, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 5.29, "base_side_cp_x_m": 2.33, "base_side_cp_z_m": 0.79, "base_ref_area_m2": 2.09,
        "ref_mpg": 16.0, "stock_tire_label": "Stock 27.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "peugeot_203_cabriolet_1952": {
        "id": "peugeot_203_cabriolet_1952",
        "vehicle_type": "car_street",
        "make": "Peugeot",
        "base_part_id": "peugeot_203_cabriolet_1952",
        "name": "1952 Peugeot 203 Cabriolet",
        "short_name": "1952 Peugeot 203 Cabriolet",
        "subtitle": "Open-Top Post-War French Fastback Cabriolet",
        "curb_weight_lbs": 2140.0, "gvwr_lbs": 2739.0, "front_gawr_lbs": 1424.0, "rear_gawr_lbs": 1589.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.49,
        "x_front_axle_m": 0.9135, "x_rear_axle_m": 3.3712, "stock_track_m": 1.2106, "unsprung_wheels_lbs": 128.4,
        "roll_stiffness_nm_rad": 29960.0, "roll_center_z_m": 0.18, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.04, "base_side_cp_x_m": 2.09, "base_side_cp_z_m": 0.67, "base_ref_area_m2": 1.63,
        "ref_mpg": 27.0, "stock_tire_label": "Stock 25.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "peugeot_203_berline_1956": {
        "id": "peugeot_203_berline_1956",
        "vehicle_type": "car_street",
        "make": "Peugeot",
        "base_part_id": "peugeot_203_berline_1956",
        "name": "1956 Peugeot 203 Berline Sedan",
        "short_name": "1956 Peugeot 203 Berline",
        "subtitle": "Streamlined Fastback 4-Door French Family Sedan (Direct A/B vs 203 Cabriolet!)",
        "curb_weight_lbs": 2080.0, "gvwr_lbs": 2662.0, "front_gawr_lbs": 1384.0, "rear_gawr_lbs": 1544.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.55,
        "x_front_axle_m": 0.9135, "x_rear_axle_m": 3.3712, "stock_track_m": 1.224, "unsprung_wheels_lbs": 124.8,
        "roll_stiffness_nm_rad": 29120.0, "roll_center_z_m": 0.2, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 4.5, "base_side_cp_x_m": 2.09, "base_side_cp_z_m": 0.75, "base_ref_area_m2": 1.84,
        "ref_mpg": 29.0, "stock_tire_label": "Stock 25.6\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "peugeot_504_coupe_1976": {
        "id": "peugeot_504_coupe_1976",
        "vehicle_type": "car_street",
        "make": "Peugeot",
        "base_part_id": "peugeot_504_coupe_1976",
        "name": "1976 Peugeot 504 Coupe (Pininfarina)",
        "short_name": "1976 Peugeot 504 Coupe",
        "subtitle": "Pininfarina Sculpted Italian-French GT Coupe",
        "curb_weight_lbs": 2650.0, "gvwr_lbs": 3392.0, "front_gawr_lbs": 1764.0, "rear_gawr_lbs": 1967.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.48,
        "x_front_axle_m": 0.9156, "x_rear_axle_m": 3.4008, "stock_track_m": 1.357, "unsprung_wheels_lbs": 159.0,
        "roll_stiffness_nm_rad": 37100.0, "roll_center_z_m": 0.18, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 3.99, "base_side_cp_x_m": 2.09, "base_side_cp_z_m": 0.66, "base_ref_area_m2": 1.75,
        "ref_mpg": 24.0, "stock_tire_label": "Stock 25.2\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    "triumph_tr2_1954": {
        "id": "triumph_tr2_1954",
        "vehicle_type": "car_street",
        "make": "Triumph",
        "base_part_id": "triumph_tr2_1954",
        "name": "1954 Triumph TR2 Roadster",
        "short_name": "1954 Triumph TR2",
        "subtitle": "Classic 100-mph British Open Sports Roadster (Jabbeke Speed Record Car!)",
        "curb_weight_lbs": 1990.0, "gvwr_lbs": 2547.0, "front_gawr_lbs": 1324.0, "rear_gawr_lbs": 1477.0,
        "roof_dynamic_limit_lbs": 75.0, "front_weight_frac": 0.51, "stock_cg_height_m": 0.49,
        "x_front_axle_m": 0.96, "x_rear_axle_m": 3.072, "stock_track_m": 1.1456, "unsprung_wheels_lbs": 119.4,
        "roll_stiffness_nm_rad": 27860.0, "roll_center_z_m": 0.18, "tire_sidewall_factor": 0.94, "max_susp_roll_deg": 14.0,
        "base_side_area_m2": 3.55, "base_side_cp_x_m": 1.84, "base_side_cp_z_m": 0.67, "base_ref_area_m2": 1.49,
        "ref_mpg": 28.0, "stock_tire_label": "Stock 24.0\" Vintage Tires",
        "source_credit": "https://cults3d.com/en/users/Louisdioramas/3d-models",
    },
    # --- Multi-Vehicle Highway Passing Scenarios (Vehicle Type: Passing) ---
    "passing_rl_fla": {
        "id": "passing_rl_fla", "vehicle_type": "passing",
        "base_part_id": "pass_rl_fla_base",
        "name": "2020 Ridgeline (TrueAsBuilt) Passing 1990 FLA 18-Wheeler",
        "short_name": "Ridgeline Passing 1990 FLA Semi",
        "subtitle": "Passing Study · Loaded 10-Mod Ridgeline in Left Lane vs Worst Flat-Front Cabover Semi",
        "curb_weight_lbs": 31500.0, "gvwr_lbs": 80000.0, "front_gawr_lbs": 12000.0, "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.65,
        "x_front_axle_m": 0.85, "x_rear_axle_m": 18.8, "stock_track_m": 2.08, "unsprung_wheels_lbs": 3200.0,
        "roll_stiffness_nm_rad": 260000.0, "roll_center_z_m": 0.55, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 58.0, "base_side_cp_x_m": 10.5, "base_side_cp_z_m": 2.35, "base_ref_area_m2": 13.8,
        "ref_mpg": 6.0, "stock_tire_label": "Interstate Passing Lanes",
        "source_credit": "Boxfish Multi-Vehicle Passing Aero Lab",
    },
    "passing_rl_cen": {
        "id": "passing_rl_cen", "vehicle_type": "passing",
        "base_part_id": "pass_rl_cen_base",
        "name": "2020 Ridgeline (TrueAsBuilt) Passing 2004 Century 18-Wheeler",
        "short_name": "Ridgeline Passing 2004 Century Semi",
        "subtitle": "Passing Study · Loaded 10-Mod Ridgeline in Left Lane vs Best Aero Semi-Truck",
        "curb_weight_lbs": 32600.0, "gvwr_lbs": 80000.0, "front_gawr_lbs": 12000.0, "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.65,
        "x_front_axle_m": 1.40, "x_rear_axle_m": 19.6, "stock_track_m": 2.08, "unsprung_wheels_lbs": 3200.0,
        "roll_stiffness_nm_rad": 260000.0, "roll_center_z_m": 0.55, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 60.0, "base_side_cp_x_m": 11.0, "base_side_cp_z_m": 2.35, "base_ref_area_m2": 13.4,
        "ref_mpg": 6.8, "stock_tire_label": "Interstate Passing Lanes",
        "source_credit": "Boxfish Multi-Vehicle Passing Aero Lab",
    },
    "passing_civ_fla": {
        "id": "passing_civ_fla", "vehicle_type": "passing",
        "base_part_id": "pass_civ_fla_base",
        "name": "1991 Honda Civic Passing 1990 FLA 18-Wheeler",
        "short_name": "1991 Civic Passing 1990 FLA Semi",
        "subtitle": "Passing Study · Featherweight Economy Sedan vs Worst Flat-Front Cabover Semi",
        "curb_weight_lbs": 31500.0, "gvwr_lbs": 80000.0, "front_gawr_lbs": 12000.0, "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.65,
        "x_front_axle_m": 0.85, "x_rear_axle_m": 18.8, "stock_track_m": 2.08, "unsprung_wheels_lbs": 3200.0,
        "roll_stiffness_nm_rad": 260000.0, "roll_center_z_m": 0.55, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 58.0, "base_side_cp_x_m": 10.5, "base_side_cp_z_m": 2.35, "base_ref_area_m2": 12.6,
        "ref_mpg": 6.0, "stock_tire_label": "Interstate Passing Lanes",
        "source_credit": "Boxfish Multi-Vehicle Passing Aero Lab",
    },
    "passing_cat_fla": {
        "id": "passing_cat_fla", "vehicle_type": "passing",
        "base_part_id": "pass_cat_fla_base",
        "name": "2008 Caterham Seven R500 Passing 1990 FLA 18-Wheeler",
        "short_name": "Caterham R500 Passing 1990 FLA Semi",
        "subtitle": "Passing Study · Open-Cockpit 1,100-lb Roadster vs 13'6\" Flat-Front Semi Bow Wave",
        "curb_weight_lbs": 31500.0, "gvwr_lbs": 80000.0, "front_gawr_lbs": 12000.0, "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.65,
        "x_front_axle_m": 0.85, "x_rear_axle_m": 18.8, "stock_track_m": 2.08, "unsprung_wheels_lbs": 3200.0,
        "roll_stiffness_nm_rad": 260000.0, "roll_center_z_m": 0.55, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 58.0, "base_side_cp_x_m": 10.5, "base_side_cp_z_m": 2.35, "base_ref_area_m2": 11.9,
        "ref_mpg": 6.0, "stock_tire_label": "Interstate Passing Lanes",
        "source_credit": "Boxfish Multi-Vehicle Passing Aero Lab",
    },
    "passing_f350rv_fla": {
        "id": "passing_f350rv_fla", "vehicle_type": "passing",
        "base_part_id": "pass_f350rv_fla_base",
        "name": "1987 F-350 RV Camper Passing 1990 FLA 18-Wheeler",
        "short_name": "F-350 RV Camper Passing 1990 FLA Semi",
        "subtitle": "Passing Study · Tall 10-ft Slide-In RV Camper Squeezing Past Worst Flat-Front Semi",
        "curb_weight_lbs": 31500.0, "gvwr_lbs": 80000.0, "front_gawr_lbs": 12000.0, "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.65,
        "x_front_axle_m": 0.85, "x_rear_axle_m": 18.8, "stock_track_m": 2.08, "unsprung_wheels_lbs": 3200.0,
        "roll_stiffness_nm_rad": 260000.0, "roll_center_z_m": 0.55, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 62.0, "base_side_cp_x_m": 10.5, "base_side_cp_z_m": 2.35, "base_ref_area_m2": 16.5,
        "ref_mpg": 6.0, "stock_tire_label": "Interstate Passing Lanes",
        "source_credit": "Boxfish Multi-Vehicle Passing Aero Lab",
    },
    "passing_fla_cen": {
        "id": "passing_fla_cen", "vehicle_type": "passing",
        "base_part_id": "pass_fla_cen_base",
        "name": "1990 FLA 18-Wheeler Passing 2004 Century 18-Wheeler",
        "short_name": "1990 FLA Passing 2004 Century (2 Semis)",
        "subtitle": "Passing Study · Brutal Two-Semi Interstate Elephant Race (72-ft Wall-to-Wall Venturi Canyon!)",
        "curb_weight_lbs": 64000.0, "gvwr_lbs": 160000.0, "front_gawr_lbs": 24000.0, "rear_gawr_lbs": 68000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.75,
        "x_front_axle_m": 1.40, "x_rear_axle_m": 19.6, "stock_track_m": 2.08, "unsprung_wheels_lbs": 6400.0,
        "roll_stiffness_nm_rad": 500000.0, "roll_center_z_m": 0.56, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 115.0, "base_side_cp_x_m": 11.0, "base_side_cp_z_m": 2.40, "base_ref_area_m2": 20.9,
        "ref_mpg": 6.2, "stock_tire_label": "Dual Class 8 11R22.5",
        "source_credit": "Boxfish Multi-Vehicle Passing Aero Lab",
    },
    "passing_sf1_fla": {
        "id": "passing_sf1_fla", "vehicle_type": "passing",
        "base_part_id": "pass_sf1_fla_base",
        "name": "2025 SuperFastMatt SF1 Passing 1990 FLA 18-Wheeler",
        "short_name": "SuperFastMatt SF1 Passing 1990 FLA Semi",
        "subtitle": "Absurd Passing Study · 22-in-Wide Bonneville Streamliner Screaming Past the Worst 13'6\" Brick Semi!",
        "curb_weight_lbs": 31500.0, "gvwr_lbs": 80000.0, "front_gawr_lbs": 12000.0, "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.65,
        "x_front_axle_m": 0.85, "x_rear_axle_m": 18.8, "stock_track_m": 2.08, "unsprung_wheels_lbs": 3200.0,
        "roll_stiffness_nm_rad": 260000.0, "roll_center_z_m": 0.55, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 60.0, "base_side_cp_x_m": 10.5, "base_side_cp_z_m": 2.30, "base_ref_area_m2": 11.1,
        "ref_mpg": 6.0, "stock_tire_label": "Bonneville + Class 8",
        "source_credit": "Boxfish Multi-Vehicle Passing Aero Lab",
    },
    # --- Highway Drafting & Slipstreaming Scenarios (Vehicle Type: Drafting) ---
    "drafting_civ_cen": {
        "id": "drafting_civ_cen", "vehicle_type": "drafting",
        "base_part_id": "draft_civ_cen_base",
        "name": "1991 Honda Civic Drafting 2004 Century 18-Wheeler",
        "short_name": "1991 Civic Drafting 2004 Century Semi",
        "subtitle": "Highway Drafting Lab · Compact Sedan Slipstreaming 10 / 25 / 50 / 100 ft Behind 53' Semi",
        "curb_weight_lbs": 34800.0, "gvwr_lbs": 80000.0, "front_gawr_lbs": 12000.0, "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.65,
        "x_front_axle_m": 1.40, "x_rear_axle_m": 19.6, "stock_track_m": 2.08, "unsprung_wheels_lbs": 3200.0,
        "roll_stiffness_nm_rad": 260000.0, "roll_center_z_m": 0.56, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 60.0, "base_side_cp_x_m": 11.0, "base_side_cp_z_m": 2.35, "base_ref_area_m2": 10.3,
        "ref_mpg": 35.0, "stock_tire_label": "Highway Slipstream",
        "source_credit": "Boxfish Highway Drafting Aero Lab",
    },
    "drafting_rl_cen": {
        "id": "drafting_rl_cen", "vehicle_type": "drafting",
        "base_part_id": "draft_rl_cen_base",
        "name": "2020 Ridgeline (TrueAsBuilt) Drafting 2004 Century 18-Wheeler",
        "short_name": "Ridgeline Drafting 2004 Century Semi",
        "subtitle": "Highway Drafting Lab · Loaded 10-Mod Ridgeline Slipstreaming 10 / 25 / 50 / 100 ft Behind 53' Semi",
        "curb_weight_lbs": 37000.0, "gvwr_lbs": 80000.0, "front_gawr_lbs": 12000.0, "rear_gawr_lbs": 34000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.65,
        "x_front_axle_m": 1.40, "x_rear_axle_m": 19.6, "stock_track_m": 2.08, "unsprung_wheels_lbs": 3200.0,
        "roll_stiffness_nm_rad": 260000.0, "roll_center_z_m": 0.56, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 62.0, "base_side_cp_x_m": 11.0, "base_side_cp_z_m": 2.35, "base_ref_area_m2": 10.3,
        "ref_mpg": 21.0, "stock_tire_label": "Highway Slipstream",
        "source_credit": "Boxfish Highway Drafting Aero Lab",
    },
    "drafting_cas_cen": {
        "id": "drafting_cas_cen", "vehicle_type": "drafting",
        "base_part_id": "draft_cas_cen_base",
        "name": "2016 Cascadia 18-Wheeler Platooning 2004 Century 18-Wheeler",
        "short_name": "2016 Cascadia Drafting 2004 Century (Platooning)",
        "subtitle": "Truck Platooning Lab · Two 72-ft Class 8 Semis Drafting 10 / 25 / 50 / 100 ft Apart",
        "curb_weight_lbs": 65000.0, "gvwr_lbs": 160000.0, "front_gawr_lbs": 24000.0, "rear_gawr_lbs": 68000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.75,
        "x_front_axle_m": 1.40, "x_rear_axle_m": 19.6, "stock_track_m": 2.08, "unsprung_wheels_lbs": 6400.0,
        "roll_stiffness_nm_rad": 500000.0, "roll_center_z_m": 0.56, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 118.0, "base_side_cp_x_m": 25.0, "base_side_cp_z_m": 2.40, "base_ref_area_m2": 10.3,
        "ref_mpg": 7.4, "stock_tire_label": "Dual Class 8 Platoon",
        "source_credit": "Boxfish Highway Drafting Aero Lab",
    },
    "drafting_platoon3": {
        "id": "drafting_platoon3", "vehicle_type": "drafting",
        "base_part_id": "draft_platoon3_base",
        "name": "3-Truck Class 8 Semi Platoon Convoy (Century + Cascadia + Coronado)",
        "short_name": "3-Truck Class 8 Platoon Convoy",
        "subtitle": "Triple-Rig Truck Platooning Lab · 3 Full 53' 18-Wheelers in Single File (10 / 25 / 50 / 100 ft + Crosswinds)",
        "curb_weight_lbs": 98000.0, "gvwr_lbs": 240000.0, "front_gawr_lbs": 36000.0, "rear_gawr_lbs": 102000.0,
        "roof_dynamic_limit_lbs": 0.0, "front_weight_frac": 0.50, "stock_cg_height_m": 1.75,
        "x_front_axle_m": 1.40, "x_rear_axle_m": 19.6, "stock_track_m": 2.08, "unsprung_wheels_lbs": 9600.0,
        "roll_stiffness_nm_rad": 750000.0, "roll_center_z_m": 0.56, "tire_sidewall_factor": 0.93, "max_susp_roll_deg": 12.0,
        "base_side_area_m2": 175.0, "base_side_cp_x_m": 38.0, "base_side_cp_z_m": 2.40, "base_ref_area_m2": 10.3,
        "ref_mpg": 7.8, "stock_tire_label": "Triple Class 8 Platoon",
        "source_credit": "Boxfish Highway Drafting Aero Lab",
    },
}

BASE_VEHICLE_DEFAULTS: dict[str, Any] = VEHICLE_SPECS["ridgeline_mk2"]


def infer_vehicle_id_for_part(part: dict[str, Any]) -> str:
    stats = part.get("stats") or {}
    if isinstance(stats, dict) and stats.get("vehicle_id"):
        return str(stats["vehicle_id"])
    pid = str(part.get("id") or "").lower()
    name = str(part.get("name") or "").lower()
    if pid.startswith("tac") or "tacoma" in name:
        return "tacoma_2024"
    for vid, vspec in VEHICLE_SPECS.items():
        bpid = str(vspec.get("base_part_id") or "").lower()
        if bpid and pid == bpid:
            return vid
    if pid.startswith("civic") or "civic" in name:
        return "civic_1991"
    if pid.startswith("wrangler") or "wrangler" in name:
        return "wrangler_2022"
    if pid.startswith("forester") or "forester" in name:
        return "forester_2017"
    if pid.startswith("raptor") or "raptor" in name:
        return "raptor_2022"
    if pid.startswith("silverado") or "silverado" in name:
        return "silverado_2022"
    if pid.startswith("gladiator") or "gladiator" in name:
        return "gladiator_2020"
    if pid.startswith("bronco") or "bronco" in name:
        return "bronco_1987"
    if pid.startswith("f150_1987") or "f-150 supercab" in name:
        return "f150_1987"
    if pid.startswith("f350_1987") or "f-350" in name:
        return "f350_1987"
    if pid.startswith("cherokee") or "cherokee" in name:
        return "cherokee_1984"
    if pid.startswith("elcamino") or "el camino" in name:
        return "elcamino_1974"
    if pid.startswith("plymouth1958") or "1958 plymouth" in name:
        return "plymouth_1958"
    if pid.startswith("plymouth1950") or "1950 plymouth" in name:
        return "plymouth_1950"
    if pid.startswith("caterham") or "caterham" in name:
        return "caterham_r500"
    if pid.startswith("kwk100") or "kenworth k100" in name or "k100" in name:
        return "kenworth_k100"
    if pid.startswith("fl_fla") or "freightliner fla" in name or "fla cabover" in name:
        return "freightliner_fla"
    if pid.startswith("fl_cen") or pid.startswith("fl_century") or "century" in name:
        return "freightliner_century"
    if pid.startswith("fl_cor") or pid.startswith("fl_coronado") or "coronado" in name:
        return "freightliner_coronado"
    if pid.startswith("fl_cas") or pid.startswith("fl_cascadia") or "cascadia" in name:
        return "freightliner_cascadia"
    if pid.startswith("sfm_") or "superfastmatt" in name or "sf1" in name:
        return "superfastmatt_sf1"
    if pid.startswith("sprinter") or "sprinter" in name:
        return "sprinter_2006"
    if pid.startswith("porsche_356a_coupe") or "356a coupe" in name:
        return "porsche_356a_coupe"
    if pid.startswith("porsche_356a") or "356a speedster" in name:
        return "porsche_356a_speedster"
    if pid.startswith("porsche_356c") or "356c" in name:
        return "porsche_356c"
    if pid.startswith("rav4") or "rav4" in name:
        return "rav4_2018"
    if pid.startswith("veloster") or "veloster" in name:
        return "veloster_2020"
    if pid.startswith("porsche_356_racing") or "356 outlaw" in name or "356 racing" in name:
        return "porsche_356_racing"
    if pid.startswith("porsche_356b") or pid.startswith("p356b") or "356b" in name:
        return "porsche_356b"
    if pid.startswith("porsche_type64") or "type 64" in name:
        return "porsche_type64_1939"
    if pid.startswith("porsche_panamera") or "panamera" in name:
        return "porsche_panamera"
    if pid.startswith("porsche_macan") or "macan" in name:
        return "porsche_macan_gts"
    if pid.startswith("porsche_911_rwb") or "rwb" in name:
        return "porsche_911_rwb"
    if pid.startswith("porsche_904") or "904" in name:
        return "porsche_904_gts"
    if pid.startswith("porsche_910") or "910" in name or "bergspyder" in name:
        return "porsche_910_1967"
    if pid.startswith("porsche_911_rs_1973") or "2.7 rs" in name:
        return "porsche_911_rs_1973"
    if pid.startswith("porsche_917k") or "917k" in name or "porsche 917" in name:
        return "porsche_917k_1971"
    if pid.startswith("porsche_930") or "930" in name:
        return "porsche_930_turbo_1975"
    if pid.startswith("porsche_959") or "959" in name:
        return "porsche_959_1988"
    if pid.startswith("porsche_918") or "918 spyder" in name:
        return "porsche_918_spyder_2015"
    if pid.startswith("porsche_911_gt3rs") or "gt3 rs" in name:
        return "porsche_911_gt3rs"
    if pid.startswith("porsche_911_1964") or "type 901" in name or "1964 porsche 911" in name:
        return "porsche_911_1964"
    if pid.startswith("porsche_911") or pid.startswith("p911") or "911" in name:
        return "porsche_911"
    if pid.startswith("willys_wagon") or "willys" in name or "estanciera" in name:
        return "willys_wagon_1957"
    if pid.startswith("delorean") or pid.startswith("dmc_") or "delorean" in name:
        return "delorean_dmc12"
    if pid.startswith("pass_rl_fla"): return "passing_rl_fla"
    if pid.startswith("pass_rl_cen"): return "passing_rl_cen"
    if pid.startswith("pass_civ_fla"): return "passing_civ_fla"
    if pid.startswith("pass_cat_fla"): return "passing_cat_fla"
    if pid.startswith("pass_f350rv_fla"): return "passing_f350rv_fla"
    if pid.startswith("pass_fla_cen"): return "passing_fla_cen"
    if pid.startswith("pass_sf1_fla"): return "passing_sf1_fla"
    if pid.startswith("draft_civ_cen"): return "drafting_civ_cen"
    if pid.startswith("draft_rl_cen"): return "drafting_rl_cen"
    if pid.startswith("draft_cas_cen"): return "drafting_cas_cen"
    if pid.startswith("draft_platoon3") or pid.startswith("platoon3_"): return "drafting_platoon3"
    return "ridgeline_mk2"


def infer_vehicle_id_for_parts(parts: list[dict[str, Any]]) -> str:
    for p in parts:
        if p.get("role") == "base":
            return infer_vehicle_id_for_part(p)
    for p in parts:
        vid = infer_vehicle_id_for_part(p)
        if vid != "ridgeline_mk2":
            return vid
    return "ridgeline_mk2"

# Real-world published/measured accessory weights [lbs] (user can override any item live!)
DEFAULT_WEIGHT_PATTERNS: list[tuple[str, float, bool]] = [
    # (regex pattern, default_lbs, counts_toward_roof_load)
    (r"gaia", 285.0, False),
    (r"hard\s*fiberglass|are\s*/\s*leer|camper\s*shell\s*topper", 185.0, False),
    (r"vintage\s*fiberglass\s*bed\s*topper", 115.0, False),
    (r"tailgate.*spare\s*tire", 88.0, False),
    (r"overland\s*mid-height\s*bed\s*rack\s*\+\s*wedge\s*rtt", 215.0, False),
    (r"chase\s*rack", 95.0, False),
    (r"prinsu|pioneer\s*platform|expedition\s*roof\s*basket", 62.0, True),
    (r"loadwarrior|roundbar\s*roof\s*rack", 32.0, True),
    (r"overhead.*light\s*bar", 18.0, True),
    (r"lp\s*aventure|bumper\s*guard", 48.0, False),
    (r"rock\s*sliders", 75.0, False),
    (r"trunk\s*spoiler\s*wing", 9.0, False),
    (r"front\s*chin\s*lip", 6.0, False),
    (r"wildtop.*safari", 105.0, False),
    (r"wildtop", 115.0, False),
    (r"flated|mr53", 58.0, False),
    (r"milesrunner", 44.0, False),
    (r"bakflip|mx4", 62.0, False),
    (r"tonneau", 68.0, False),
    (r"softopper", 46.0, False),
    (r"motion\s*3|skybox", 51.0, True),
    (r"jsport\s*plateau", 58.0, True),
    (r"wingbar|thule.*crossbar", 14.0, True),
    (r"locknload", 48.0, True),
    (r"front\s*runner|slimline", 68.0, False),
    (r"running\s*board.*oem|die.?cast", 40.0, False),
    (r"go\s*rhino|rb20", 62.0, False),
    (r"n.?fab|podium", 52.0, False),
    (r"tyger|oval\s*nerf", 36.0, False),
    (r"skid\s*plate\s*kit|underbody\s*skid", 42.0, False),
    (r"wedge\s*rtt", 135.0, True),
    (r"soft.?shell.*rtt", 125.0, True),
    (r"roof\s*rails.*crossbars", 24.0, True),
    (r"cleaver", 48.0, True),
    (r"vantech", 45.0, False),
    (r"trukd.*double", 72.0, False),
    (r"trukd.*24\.5", 54.0, False),
    (r"trukd.*18\.5", 48.0, False),
    (r"trukd.*12\.5", 42.0, False),
    (r"trukd", 48.0, False),
    (r"grandtour", 48.0, True),
    (r"roof\s*basket", 32.0, True),
    (r"awning|openroad", 44.0, True),
    (r"water\s*tank", 54.0, True),      # 5 gal water (~42 lbs) + tank (~12 lbs)
    (r"gazelle|tent", 30.0, True),
    (r"toolbox", 65.0, False),
    (r"hitch\s*cargo.*loaded", 145.0, False),
    (r"hitch\s*cargo", 42.0, False),
    (r"4-bike.*rack|4-bike.*hitch", 175.0, False),
    (r"2-bike.*rack|2-bike.*hitch", 105.0, False),
    (r"bike.*rack", 115.0, False),
    (r"slide-in\s*cabover\s*rv|truck\s*camper", 2650.0, False),
    (r"touring\s*kayak|kayaks", 115.0, True),
    (r"ladder\s*rack", 145.0, True),
    (r"50-in.*led\s*light\s*bar|windshield.*light\s*bar", 22.0, True),
    (r"snorkel", 12.0, False),
    (r"moonvisor|fulton.*sun\s*visor", 18.0, True),
    (r"kamm-back|boat-tail.*coroplast", 28.0, False),
    (r"moon-disc", 10.0, False),
    (r"supercharger|blower\s*scoop", 65.0, False),
    (r"fender\s*skirts", 14.0, False),
    (r"luggage\s*basket.*suitcases", 85.0, True),
    (r"canvas\s*weather-gear|soft-top\s*roof", 32.0, False),
    (r"thermoking|reefer\s*cooling", 1550.0, False),
    (r"extended.*tail\s*fin", 18.0, False),
    (r"bull\s*bar", 45.0, False),
    (r"ditch\s*light", 6.0, False),
    (r"rain\s*guard|vent\s*visor", 4.0, False),
    (r"nerf\s*bar|step\s*bar", 42.0, False),
    (r"hitch\s*step", 18.0, False),
    (r"bed\s*extender", 16.0, False),
    (r"mud\s*flap|splash\s*guard", 6.0, False),
    (r"hood.*deflector|bug\s*shield", 5.0, False),
    (r"sunroof.*visor|wind\s*deflector", 4.0, False),
    (r"air\s*dam|chin\s*spoiler", 4.0, False),
    (r"predator.*step", 44.0, False),
    (r"cast\s*aluminum.*board", 52.0, False),
    (r"5in\s*oval.*step", 46.0, False),
    (r"rock\s*rail|slider", 76.0, False),
    (r"trailhunter.*roof|oem.*roof\s*rack", 62.0, True),
    (r"mud\s*guard", 6.0, False),
    (r"swing.*spare|tailgate.*spare", 82.0, False),
    (r"brush\s*guard|bumper\s*guard", 58.0, False),
    (r"safari\s*roof|expedition\s*roof", 68.0, True),
    (r"headache.*rack", 110.0, False),
    (r"ladder\s*rack", 115.0, True),
    (r"luggage\s*rack.*suitcase", 95.0, True),
    (r"chrome\s*roof\s*luggage|roof\s*luggage", 28.0, True),
    (r"sun\s*visor", 14.0, False),
    (r"snorkel", 12.0, False),
    (r"light\s*bar", 18.0, True),
    (r"chase\s*rack", 75.0, False),
    (r"rear\s*trunk\s*spoiler|rear\s*wing", 12.0, False),
    (r"front\s*chin\s*lip", 6.0, False),
    (r"thule.*box|cargo\s*box", 52.0, True),
    (r"prinsu|pioneer\s*platform|yakima.*rack", 48.0, True),
    (r"loadwarrior|roof\s*basket", 36.0, True),
    (r"camper\s*shell|bed\s*topper", 195.0, False),
    (r"toolbox", 62.0, False),
    (r"53-ft.*dry\s*van|semi-trailer", 15000.0, False),
    (r"trailer\s*side\s*skirt", 180.0, False),
    (r"boat-tail|trailertail", 140.0, False),
    (r"nose\s*cone", 85.0, False),
    (r"cab\s*roof.*deflector|whale-tail", 165.0, True),
    (r"gap\s*fairing|side\s*extender", 95.0, False),
    (r"chassis\s*side\s*fairing|tank\s*skirt", 145.0, False),
    (r"deer\s*guard|moose\s*bumper", 220.0, False),
    (r"wheel\s*cover|aero\s*disc", 36.0, False),
    (r"classic\s*windshield|upright\s*windshield", 18.0, False),
]

# Extra weight per set of 4 tires vs stock [lbs]
TIRE_EXTRA_WEIGHT_LBS: dict[str, float] = {
    "stock": 0.0,
    "at_30_5": 24.0,    # +6 lbs/tire
    "at_31_6": 48.0,    # +12 lbs/tire
    "mt_32_5": 72.0,    # +18 lbs/tire
    "at_33_0": 60.0,    # +15 lbs/tire
    "mt_35_0": 112.0,   # +28 lbs/tire
}

# Cache lightweight canonical bounding box + side-projected sail area per part STL
_PART_GEO_CACHE: dict[tuple[str, float, str], dict[str, Any]] = {}


def default_weight_for_part(part: dict[str, Any]) -> tuple[float, bool]:
    """Return (default_weight_lbs, is_roof_load) for a part."""
    if part.get("role") == "base":
        return float(BASE_VEHICLE_DEFAULTS["curb_weight_lbs"]), False
    name = part.get("name", "")
    for pat, lbs, is_roof in DEFAULT_WEIGHT_PATTERNS:
        if re.search(pat, name, re.IGNORECASE):
            return lbs, is_roof
    cat = part.get("category", "")
    is_roof = cat in ("roof_rack", "top_box", "fairing", "sealing")
    return 25.0, is_roof


def _compute_part_geo_props(part: dict[str, Any], tf: dict[str, Any]) -> dict[str, Any]:
    """Compute canonical centroid, bounds, and XZ side-projected area (cached per STL mtime)."""
    stl_path = Path(part["stl_path"])
    mtime = stl_path.stat().st_mtime if stl_path.exists() else 0.0
    tf_key = f"{tf.get('unit_scale')}:{tf.get('yaw_deg')}:{tf.get('origin_offset')}"
    ck = (part["id"], mtime, tf_key)
    cached = _PART_GEO_CACHE.get(ck)
    if cached is not None:
        return cached

    mesh = trimesh.load(str(stl_path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate([g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)])
    tm = apply_canonical_transform(mesh, tf)
    bmin = tm.bounds[0].astype(float)
    bmax = tm.bounds[1].astype(float)

    # Approximate true mass centroid (vertices mean weighted by bounding center — robust for open/thin shells)
    centroid = 0.5 * (bmin + bmax)
    if len(tm.vertices) > 0:
        v_mean = np.mean(tm.vertices, axis=0)
        centroid = 0.5 * centroid + 0.5 * v_mean

    # Fast side-projected sail area (X-Z plane) for mod parts via 2cm rasterization
    side_area = 0.0
    side_cp_x = float(centroid[0])
    side_cp_z = float(centroid[2])
    if part.get("role") == "mod" and len(tm.faces) > 0:
        res = 0.025
        verts = np.asarray(tm.vertices, dtype=np.float64)
        faces = np.asarray(tm.faces, dtype=np.int64)
        nx = max(4, min(260, int(math.ceil((bmax[0] - bmin[0]) / res)) + 1))
        nz = max(4, min(180, int(math.ceil((bmax[2] - bmin[2]) / res)) + 1))
        dx_r = max((bmax[0] - bmin[0]) / max(nx - 1, 1), res)
        dz_r = max((bmax[2] - bmin[2]) / max(nz - 1, 1), res)
        grid = np.zeros((nx, nz), dtype=bool)
        tri_xz = verts[faces][:, :, [0, 2]]
        samples = np.concatenate(
            [
                tri_xz[:, 0],
                tri_xz[:, 1],
                tri_xz[:, 2],
                0.5 * (tri_xz[:, 0] + tri_xz[:, 1]),
                0.5 * (tri_xz[:, 1] + tri_xz[:, 2]),
                0.5 * (tri_xz[:, 2] + tri_xz[:, 0]),
                tri_xz.mean(axis=1),
            ],
            axis=0,
        )
        ix = np.clip(np.floor((samples[:, 0] - bmin[0]) / dx_r).astype(np.int32), 0, nx - 1)
        iz = np.clip(np.floor((samples[:, 1] - bmin[2]) / dz_r).astype(np.int32), 0, nz - 1)
        grid[ix, iz] = True
        # Fill interior of bounding boxes for solid caps/campers/boxes whose long triangles skip grid points
        filled_ratio = float(grid.mean())
        bbox_xz = float(max(0.0, (bmax[0] - bmin[0]) * (bmax[2] - bmin[2])))
        name_l = part.get("name", "").lower()
        if any(k in name_l for k in ("wildtop", "milesrunner", "flated", "gaia", "grandtour", "toolbox", "water tank")):
            if "safari" in name_l:
                side_area = max(float(grid.sum()) * dx_r * dz_r, 0.35 * bbox_xz)
            else:
                side_area = max(float(grid.sum()) * dx_r * dz_r, 0.82 * bbox_xz)
        else:
            side_area = min(bbox_xz, max(float(grid.sum()) * dx_r * dz_r, filled_ratio * bbox_xz))
        if grid.any():
            xs_idx, zs_idx = np.nonzero(grid)
            side_cp_x = float(bmin[0] + (xs_idx.mean() + 0.5) * dx_r)
            side_cp_z = float(bmin[2] + (zs_idx.mean() + 0.5) * dz_r)

    props = {
        "centroid": [round(float(v), 4) for v in centroid],
        "bounds_min": [round(float(v), 4) for v in bmin],
        "bounds_max": [round(float(v), 4) for v in bmax],
        "side_area_m2": round(float(side_area), 4),
        "side_cp_x": round(float(side_cp_x), 4),
        "side_cp_z": round(float(side_cp_z), 4),
    }
    _PART_GEO_CACHE[ck] = props
    return props


def _crosswind_cy(yaw_rad: float) -> float:
    """Bluff-body pickup/SUV aerodynamic side-force coefficient Cy(beta) referenced to side projected area.
    Matches SAE/Bosch wind-tunnel pickup curves (Cy ~ 0.0 at 0 deg, ~0.75 at 25 deg, ~1.25 at 90 deg).
    """
    s = abs(math.sin(yaw_rad))
    c = max(0.0, abs(math.cos(yaw_rad)))
    return min(1.32, 1.95 * s * (c ** 0.45) + 1.18 * (s ** 2))


def analyze_weight_balance_stability(
    parts: list[dict[str, Any]],
    base_transform: dict[str, Any],
    part_offsets: dict[str, dict[str, float]] | None = None,
    stance: dict[str, Any] | None = None,
    weight_overrides: dict[str, float] | None = None,
    payload_cfg: dict[str, Any] | None = None,
    cfd_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute aircraft-style Weight & Balance, 3D CG, Off-Camber Tip-Over, and Crosswind Rollover Envelope."""
    st = normalize_stance(stance)
    part_offsets = part_offsets or {}
    weight_overrides = weight_overrides or {}
    payload_cfg = payload_cfg or {}

    base_part = next((p for p in parts if p.get("role") == "base"), None)
    base_dir = Path(base_part["stl_path"]).parent if base_part else None
    dz_body_m = stance_body_lift_m(st, base_dir)
    tire_info = TIRE_PRESETS[st["tire_size"]]
    tire_od_gain_m = 0.5 * (float(tire_info["od_in"]) - 29.6) * 0.0254
    tire_width_gain_m = (float(tire_info["width_mm"]) - 245.0) * 0.001

    # Vehicle chassis geometry (multi-vehicle aware, adjusted for lift & wider tires)
    veh_id = infer_vehicle_id_for_parts(parts)
    veh = VEHICLE_SPECS.get(veh_id, BASE_VEHICLE_DEFAULTS)
    x_front = veh["x_front_axle_m"]
    x_rear = veh["x_rear_axle_m"]
    wheelbase_m = x_rear - x_front
    # Wider tires push outer contact edge slightly outward (~80% outward poke)
    eff_track_m = veh["stock_track_m"] + 0.8 * max(0.0, tire_width_gain_m)

    curb_lbs = float(payload_cfg.get("curb_weight_lbs", veh["curb_weight_lbs"]) or veh["curb_weight_lbs"])
    unsprung_lbs = veh["unsprung_wheels_lbs"]
    sprung_lbs = max(1000.0, curb_lbs - unsprung_lbs)
    x_base_cg = x_front + (1.0 - veh["front_weight_frac"]) * wheelbase_m
    z_stock_cg = veh["stock_cg_height_m"]
    # Estimate sprung body CG height so combined (sprung + unsprung at z=0.37m) equals z_stock_cg
    z_wheel_stock = 0.369
    z_sprung_stock = (curb_lbs * z_stock_cg - unsprung_lbs * z_wheel_stock) / sprung_lbs
    z_sprung_now = z_sprung_stock + dz_body_m
    z_wheel_now = z_wheel_stock + tire_od_gain_m
    extra_tire_lbs = TIRE_EXTRA_WEIGHT_LBS.get(st["tire_size"], 0.0)

    # Stock empty reference metrics (with true coil-spring suspension body roll!)
    k_phi = float(veh["roll_stiffness_nm_rad"])
    z_rc_stock = float(veh["roll_center_z_m"])
    z_rc_now = z_rc_stock + tire_od_gain_m
    tsf = float(veh["tire_sidewall_factor"])
    max_roll_rad = math.radians(float(veh["max_susp_roll_deg"]))

    def _spring_roll_gradient_rad_per_g(m_sprung_kg: float, z_cg_s: float, z_rc: float) -> tuple[float, float]:
        """Return (roll_gradient_rad_per_g, h_roll_m) from K_phi - m_s*g*h_roll."""
        h_roll = max(0.05, z_cg_s - z_rc)
        m_grav_pend = m_sprung_kg * G_ACCEL * h_roll
        k_eff = max(8000.0, k_phi - m_grav_pend)
        return m_grav_pend / k_eff, h_roll

    def _dynamic_tip_angle_deg(half_track_m: float, total_m_kg: float, z_cg_tot: float, m_sprung_kg: float, z_cg_s: float, z_rc: float) -> float:
        """Solve exact off-camber trail tip-over angle including coil-spring body roll CG shift."""
        rg, h_roll = _spring_roll_gradient_rad_per_g(m_sprung_kg, z_cg_s, z_rc)
        # Binary search bank angle theta where M_tip(theta) == M_stab(theta)
        lo, hi = 0.0, math.radians(65.0)
        for _ in range(22):
            th = 0.5 * (lo + hi)
            # Suspension leans downhill under lateral component g*sin(theta)
            phi = min(max_roll_rad, rg * math.sin(th))
            dy_roll = (m_sprung_kg / max(total_m_kg, 1.0)) * h_roll * math.sin(phi)
            eff_arm = max(0.05, half_track_m * tsf - dy_roll)
            m_tip = total_m_kg * G_ACCEL * math.sin(th) * z_cg_tot
            m_stab = total_m_kg * G_ACCEL * math.cos(th) * eff_arm
            if m_tip < m_stab:
                lo = th
            else:
                hi = th
        return math.degrees(lo)

    stock_ssf = veh["stock_track_m"] / (2.0 * z_stock_cg)
    stock_tip_rigid_deg = math.degrees(math.atan(stock_ssf))
    stock_m_sprung_kg = sprung_lbs * LBS_TO_KG
    stock_rg_rad, _ = _spring_roll_gradient_rad_per_g(stock_m_sprung_kg, z_sprung_stock, z_rc_stock)
    stock_roll_grad_deg_g = math.degrees(stock_rg_rad)
    stock_tip_dyn_deg = _dynamic_tip_angle_deg(
        0.5 * veh["stock_track_m"], curb_lbs * LBS_TO_KG, z_stock_cg, stock_m_sprung_kg, z_sprung_stock, z_rc_stock
    )

    # Build Aircraft-Style Weight & Balance line items
    items: list[dict[str, Any]] = [
        {
            "id": "base_sprung",
            "name": "Ridgeline Sprung Chassis & Body",
            "category": "vehicle",
            "weight_lbs": round(sprung_lbs, 1),
            "x_m": round(x_base_cg, 4),
            "y_m": 0.0,
            "z_m": round(z_sprung_now, 4),
            "is_roof_load": False,
            "editable": False,
        },
        {
            "id": "base_wheels",
            "name": f"4 Wheels & Tires ({tire_info['short']})",
            "category": "vehicle",
            "weight_lbs": round(unsprung_lbs + extra_tire_lbs, 1),
            "x_m": round(0.5 * (x_front + x_rear), 4),
            "y_m": 0.0,
            "z_m": round(z_wheel_now, 4),
            "is_roof_load": False,
            "editable": False,
        },
    ]

    # Add dynamic payload items (Driver/Passengers, Bed Cargo, Roof Box Cargo)
    driver_lbs = max(0.0, float(payload_cfg.get("driver_lbs", 185.0) or 0.0))
    front_pass_lbs = max(0.0, float(payload_cfg.get("front_pass_lbs", 0.0) or 0.0))
    rear_pass_lbs = max(0.0, float(payload_cfg.get("rear_pass_lbs", 0.0) or 0.0))
    bed_cargo_lbs = max(0.0, float(payload_cfg.get("bed_cargo_lbs", 0.0) or 0.0))
    roof_cargo_lbs = max(0.0, float(payload_cfg.get("roof_cargo_lbs", 0.0) or 0.0))

    if driver_lbs > 0:
        items.append({
            "id": "load_driver", "name": "Driver (Front Left Seat)", "category": "occupants",
            "weight_lbs": round(driver_lbs, 1),
            "x_m": 2.24, "y_m": -0.40, "z_m": round(0.92 + dz_body_m, 4),
            "is_roof_load": False, "editable": False,
        })
    if front_pass_lbs > 0:
        items.append({
            "id": "load_front_pass", "name": "Front Passenger (Front Right)", "category": "occupants",
            "weight_lbs": round(front_pass_lbs, 1),
            "x_m": 2.24, "y_m": 0.40, "z_m": round(0.92 + dz_body_m, 4),
            "is_roof_load": False, "editable": False,
        })
    if rear_pass_lbs > 0:
        items.append({
            "id": "load_rear_pass", "name": "Rear Passengers", "category": "occupants",
            "weight_lbs": round(rear_pass_lbs, 1),
            "x_m": 3.05, "y_m": 0.0, "z_m": round(0.95 + dz_body_m, 4),
            "is_roof_load": False, "editable": False,
        })
    if bed_cargo_lbs > 0:
        items.append({
            "id": "load_bed_cargo", "name": "Bed Cargo / Cooler / Recovery Gear", "category": "cargo",
            "weight_lbs": round(bed_cargo_lbs, 1),
            "x_m": 4.35, "y_m": 0.0, "z_m": round(1.10 + dz_body_m, 4),
            "is_roof_load": False, "editable": False,
        })
    if roof_cargo_lbs > 0:
        items.append({
            "id": "load_roof_cargo", "name": "Roof Box / Overhead Rack Cargo", "category": "cargo",
            "weight_lbs": round(roof_cargo_lbs, 1),
            "x_m": 2.65, "y_m": 0.0, "z_m": round(2.05 + dz_body_m, 4),
            "is_roof_load": True, "editable": False,
        })

    # Add every mounted accessory with its exact 3D STL centroid (shifted by part_offset & lift)
    # Also accumulate total side-projected sail area & side aerodynamic center of pressure!
    side_area_total = veh["base_side_area_m2"] + 0.14 * max(0.0, dz_body_m / 0.0254)
    side_mx = veh["base_side_area_m2"] * veh["base_side_cp_x_m"]
    side_mz = veh["base_side_area_m2"] * (veh["base_side_cp_z_m"] + 0.75 * dz_body_m)
    if dz_body_m > 0:
        side_mx += (0.14 * (dz_body_m / 0.0254)) * 2.55
        side_mz += (0.14 * (dz_body_m / 0.0254)) * 0.45

    mod_parts = [p for p in parts if p.get("role") == "mod"]
    roof_load_lbs = roof_cargo_lbs
    accessories_lbs = 0.0

    for p in mod_parts:
        pid = p["id"]
        def_w, is_roof = default_weight_for_part(p)
        w_lbs = max(0.0, float(weight_overrides.get(pid, def_w)))
        eff_tf = resolve_part_transform(Path(p["stl_path"]), base_transform, p)
        geo = _compute_part_geo_props(p, eff_tf)
        eff_off = apply_stance_to_mod_offset(part_offsets.get(pid), st, base_dir) or {}
        dx_m = float(eff_off.get("dx_in", 0.0) or 0.0) * 0.0254
        dy_m = float(eff_off.get("dy_in", 0.0) or 0.0) * 0.0254
        dz_m = float(eff_off.get("dz_in", 0.0) or 0.0) * 0.0254

        cx = geo["centroid"][0] + dx_m
        cy = geo["centroid"][1] + dy_m
        cz = geo["centroid"][2] + dz_m
        items.append({
            "id": pid,
            "name": p["name"],
            "category": "accessory",
            "weight_lbs": round(w_lbs, 1),
            "default_weight_lbs": round(def_w, 1),
            "x_m": round(cx, 4),
            "y_m": round(cy, 4),
            "z_m": round(cz, 4),
            "is_roof_load": is_roof,
            "editable": True,
        })
        accessories_lbs += w_lbs
        if is_roof:
            roof_load_lbs += w_lbs

        # Add accessory side sail area above bed/roof line
        sa = float(geo["side_area_m2"])
        if sa > 0.005:
            side_area_total += sa
            side_mx += sa * (geo["side_cp_x"] + dx_m)
            side_mz += sa * (geo["side_cp_z"] + dz_m)

    side_cp_x = side_mx / max(side_area_total, 1e-6)
    side_cp_z = side_mz / max(side_area_total, 1e-6)

    # Sum exact 3D CG (total AND sprung-only for true coil-spring roll dynamics!)
    total_lbs = sum(it["weight_lbs"] for it in items)
    total_kg = total_lbs * LBS_TO_KG
    x_cg = sum(it["weight_lbs"] * it["x_m"] for it in items) / max(total_lbs, 1e-6)
    y_cg = sum(it["weight_lbs"] * it["y_m"] for it in items) / max(total_lbs, 1e-6)
    z_cg = sum(it["weight_lbs"] * it["z_m"] for it in items) / max(total_lbs, 1e-6)

    sprung_items = [it for it in items if it["id"] != "base_wheels"]
    sprung_total_lbs = sum(it["weight_lbs"] for it in sprung_items)
    sprung_total_kg = sprung_total_lbs * LBS_TO_KG
    z_cg_sprung = sum(it["weight_lbs"] * it["z_m"] for it in sprung_items) / max(sprung_total_lbs, 1e-6)
    roll_grad_rad_g, h_roll_m = _spring_roll_gradient_rad_per_g(sprung_total_kg, z_cg_sprung, z_rc_now)
    roll_grad_deg_g = math.degrees(roll_grad_rad_g)
    k_eff_roll = max(8000.0, k_phi - sprung_total_kg * G_ACCEL * h_roll_m)

    # Axle & Left/Right weight distribution
    rear_frac = max(0.05, min(0.95, (x_cg - x_front) / wheelbase_m))
    front_frac = 1.0 - rear_frac
    front_axle_lbs = total_lbs * front_frac
    rear_axle_lbs = total_lbs * rear_frac

    # Y < 0 is Driver (left), Y > 0 is Passenger (right)
    pass_frac = max(0.1, min(0.9, 0.5 + y_cg / eff_track_m))
    drv_frac = 1.0 - pass_frac
    drv_side_lbs = total_lbs * drv_frac
    pass_side_lbs = total_lbs * pass_frac

    # Static Stability Factor (SSF) & True Coil-Spring Roll-Adjusted Off-Camber Tip-Over Angles
    half_t = 0.5 * eff_track_m
    ssf_sym = eff_track_m / (2.0 * z_cg)
    half_t_pass_down = max(0.1, half_t - y_cg)   # tilting toward Passenger (+Y)
    half_t_drv_down = max(0.1, half_t + y_cg)    # tilting toward Driver (-Y)
    tip_pass_rigid_deg = math.degrees(math.atan(half_t_pass_down / z_cg))
    tip_drv_rigid_deg = math.degrees(math.atan(half_t_drv_down / z_cg))
    tip_pass_dyn_deg = _dynamic_tip_angle_deg(half_t_pass_down, total_kg, z_cg, sprung_total_kg, z_cg_sprung, z_rc_now)
    tip_drv_dyn_deg = _dynamic_tip_angle_deg(half_t_drv_down, total_kg, z_cg, sprung_total_kg, z_cg_sprung, z_rc_now)
    min_tip_dyn_deg = min(tip_pass_dyn_deg, tip_drv_dyn_deg)

    # Solve exact max cornering lateral G before inside wheel lifts (including coil-spring body roll!)
    min_half_t = min(half_t_pass_down, half_t_drv_down)
    lo_g, hi_g = 0.0, 1.8
    for _ in range(20):
        ag = 0.5 * (lo_g + hi_g)
        phi_c = min(max_roll_rad, roll_grad_rad_g * ag)
        dy_c = (sprung_total_kg / max(total_kg, 1.0)) * h_roll_m * math.sin(phi_c)
        eff_arm_c = max(0.05, min_half_t * tsf - dy_c)
        if ag * z_cg < eff_arm_c:
            lo_g = ag
        else:
            hi_g = ag
    max_lat_g = lo_g

    # Selected curve lateral G (0.25g sweep, 0.35g ramp, 0.55g emergency swerve)
    corner_g = max(0.10, min(0.85, float(payload_cfg.get("corner_g", 0.35) or 0.35)))
    roll_angle_curve_deg = round(math.degrees(min(max_roll_rad, roll_grad_rad_g * corner_g)), 1)

    # Aerodynamic crosswind gust & cornering rollover envelope
    cl_ref = float((cfd_metrics or {}).get("cl", 0.14) or 0.14)
    a_front = float((cfd_metrics or {}).get("ref_area_m2", veh["base_ref_area_m2"]) or veh["base_ref_area_m2"])
    cfd_cy_scale = 1.0
    if cfd_metrics and abs(float(cfd_metrics.get("yaw_deg", 0.0))) >= 4.0 and abs(float(cfd_metrics.get("cs", 0.0))) > 0.05:
        beta_run = math.radians(abs(float(cfd_metrics["yaw_deg"])))
        fy_cfd = abs(float(cfd_metrics["cs"])) * a_front
        fy_model = _crosswind_cy(beta_run) * side_area_total
        if fy_model > 0.1:
            cfd_cy_scale = max(0.65, min(1.5, fy_cfd / fy_model))

    speeds_mph = [45, 55, 65, 70, 75, 85]
    gusts_mph = [0, 15, 25, 35, 45, 55, 65, 75]

    def calc_unloading_pct(v_truck_mph: float, v_gust_mph: float, lat_g: float) -> tuple[float, float, float]:
        """Return (windward_tire_unloading_pct, side_force_lbf, roll_moment_ftlb) including real coil-spring body roll!"""
        vt = v_truck_mph * MPH_TO_MS
        vg = v_gust_mph * MPH_TO_MS
        v_rel_sq = vt * vt + vg * vg
        beta = math.atan2(vg, max(vt, 0.1))
        q = 0.5 * AIR_DENSITY * v_rel_sq
        fy_n = q * side_area_total * _crosswind_cy(beta) * cfd_cy_scale
        fz_lift_n = 0.5 * AIR_DENSITY * (vt * vt) * a_front * max(-0.2, cl_ref)
        w_eff_n = max(1000.0, total_kg * G_ACCEL - fz_lift_n)

        # Roll torque felt by the suspension springs (about roll center Z_rc)
        m_roll_sprung = fy_n * max(0.1, side_cp_z - z_rc_now) + (sprung_total_kg * lat_g * G_ACCEL) * h_roll_m
        phi_roll = min(max_roll_rad, m_roll_sprung / k_eff_roll)
        # Lateral CG shift as the tall sprung body leans on soft coil springs!
        dy_roll = (sprung_total_kg / max(total_kg, 1.0)) * h_roll_m * math.sin(phi_roll)
        eff_arm = max(0.05, min_half_t * tsf - dy_roll)

        m_stab = w_eff_n * eff_arm
        m_aero = fy_n * side_cp_z
        m_corner = (total_kg * lat_g * G_ACCEL) * z_cg
        unload_pct = 100.0 * (m_aero + m_corner) / max(m_stab, 1.0)
        return round(unload_pct, 1), round(fy_n * 0.224809, 1), round((m_aero + m_corner) * 0.737562, 1)

    grid_straight = []
    grid_curve = []
    for g_mph in gusts_mph:
        row_s, row_c = [], []
        for s_mph in speeds_mph:
            u_s, _, _ = calc_unloading_pct(s_mph, g_mph, 0.0)
            u_c, _, _ = calc_unloading_pct(s_mph, g_mph, corner_g)
            row_s.append(u_s)
            row_c.append(u_c)
        grid_straight.append(row_s)
        grid_curve.append(row_c)

    def find_gust_limit(v_mph: float, lat_g: float, target_pct: float) -> float:
        lo, hi = 0.0, 140.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            u, _, _ = calc_unloading_pct(v_mph, mid, lat_g)
            if u < target_pct:
                lo = mid
            else:
                hi = mid
        return round(lo, 1)

    gust_warn_70_straight = find_gust_limit(70.0, 0.0, 50.0)
    gust_tip_70_straight = find_gust_limit(70.0, 0.0, 100.0)
    gust_warn_70_curve = find_gust_limit(70.0, corner_g, 75.0)
    gust_tip_70_curve = find_gust_limit(70.0, corner_g, 100.0)

    u70_50_s, fy70_50_lbf, m70_50_ftlb = calc_unloading_pct(70.0, 50.0, 0.0)
    u70_50_c, _, _ = calc_unloading_pct(70.0, 50.0, corner_g)

    # Warnings (like aircraft W&B POH caution flags)
    warnings: list[dict[str, str]] = []
    if total_lbs > veh["gvwr_lbs"]:
        warnings.append({"level": "danger", "msg": f"OVER GVWR: {total_lbs:.0f} lbs exceeds Honda {veh['gvwr_lbs']:.0f} lb limit by {total_lbs - veh['gvwr_lbs']:.0f} lbs."})
    elif total_lbs > veh["gvwr_lbs"] * 0.92:
        warnings.append({"level": "warn", "msg": f"Near GVWR: {veh['gvwr_lbs'] - total_lbs:.0f} lbs payload margin remaining."})
    if front_axle_lbs > veh["front_gawr_lbs"]:
        warnings.append({"level": "danger", "msg": f"FRONT AXLE OVER GAWR: {front_axle_lbs:.0f} lbs > {veh['front_gawr_lbs']:.0f} lbs."})
    if rear_axle_lbs > veh["rear_gawr_lbs"]:
        warnings.append({"level": "danger", "msg": f"REAR AXLE OVER GAWR: {rear_axle_lbs:.0f} lbs > {veh['rear_gawr_lbs']:.0f} lbs."})
    if roof_load_lbs > veh["roof_dynamic_limit_lbs"]:
        warnings.append({"level": "warn", "msg": f"Roof-zone weight ({roof_load_lbs:.0f} lbs) exceeds Honda OEM 165 lb dynamic crossbar rating (verify aftermarket rack rating)."})
    if abs(y_cg * M_TO_IN) > 1.2:
        side_str = "Driver" if y_cg < 0 else "Passenger"
        warnings.append({"level": "warn", "msg": f"Lateral CG bias: {abs(y_cg * M_TO_IN):.1f}\" toward {side_str} side ({max(drv_frac, pass_frac)*100:.1f}%/{min(drv_frac, pass_frac)*100:.1f}% L/R split)."})
    if min_tip_dyn_deg < 38.0:
        warnings.append({"level": "warn", "msg": f"Elevated CG: dynamic tip-over angle dropped to {min_tip_dyn_deg:.1f}° (down {stock_tip_dyn_deg - min_tip_dyn_deg:.1f}° from stock)."})

    # Aircraft-style W&B envelope polygon: Weight [lbs] vs CG Station [in aft of front axle]
    wb_in = wheelbase_m * M_TO_IN
    stock_station_in = (x_base_cg - x_front) * M_TO_IN
    loaded_station_in = (x_cg - x_front) * M_TO_IN
    # Legal CG envelope bounded by Front GAWR, Rear GAWR, and GVWR across weights from 4200 -> 6019 lbs
    env_weights = [4200, 4600, 5000, 5400, 5800, 6019]
    env_min_sta = []
    env_max_sta = []
    for w in env_weights:
        # Front load = w * (1 - sta/wb) <= front_gawr => sta >= wb * (1 - front_gawr / w)
        min_s = max(0.32 * wb_in, wb_in * (1.0 - veh["front_gawr_lbs"] / w))
        # Rear load = w * (sta/wb) <= rear_gawr => sta <= wb * (rear_gawr / w)
        max_s = min(0.68 * wb_in, wb_in * (veh["rear_gawr_lbs"] / w))
        env_min_sta.append(round(min_s, 2))
        env_max_sta.append(round(max_s, 2))

    return {
        "vehicle": veh,
        "stance": st,
        "summary": {
            "total_weight_lbs": round(total_lbs, 1),
            "accessories_weight_lbs": round(accessories_lbs, 1),
            "payload_used_lbs": round(total_lbs - curb_lbs, 1),
            "payload_remaining_lbs": round(veh["gvwr_lbs"] - total_lbs, 1),
            "gvwr_pct": round(100.0 * total_lbs / veh["gvwr_lbs"], 1),
            "roof_load_lbs": round(roof_load_lbs, 1),
            "front_axle_lbs": round(front_axle_lbs, 1),
            "rear_axle_lbs": round(rear_axle_lbs, 1),
            "front_pct": round(front_frac * 100.0, 1),
            "rear_pct": round(rear_frac * 100.0, 1),
            "drv_side_lbs": round(drv_side_lbs, 1),
            "pass_side_lbs": round(pass_side_lbs, 1),
            "drv_pct": round(drv_frac * 100.0, 1),
            "pass_pct": round(pass_frac * 100.0, 1),
            "cg_x_m": round(x_cg, 4),
            "cg_y_m": round(y_cg, 4),
            "cg_z_m": round(z_cg, 4),
            "cg_station_in": round(loaded_station_in, 2),
            "stock_cg_station_in": round(stock_station_in, 2),
            "cg_height_in": round(z_cg * M_TO_IN, 2),
            "stock_cg_height_in": round(z_stock_cg * M_TO_IN, 2),
            "delta_cg_height_in": round((z_cg - z_stock_cg) * M_TO_IN, 2),
            "cg_lat_in": round(y_cg * M_TO_IN, 2),
            "wheelbase_in": round(wb_in, 2),
            "track_in": round(eff_track_m * M_TO_IN, 2),
            "ssf": round(ssf_sym, 3),
            "stock_ssf": round(stock_ssf, 3),
            "delta_ssf": round(ssf_sym - stock_ssf, 3),
            "tip_drv_dyn_deg": round(tip_drv_dyn_deg, 1),
            "tip_pass_dyn_deg": round(tip_pass_dyn_deg, 1),
            "tip_drv_rigid_deg": round(tip_drv_rigid_deg, 1),
            "tip_pass_rigid_deg": round(tip_pass_rigid_deg, 1),
            "min_tip_dyn_deg": round(min_tip_dyn_deg, 1),
            "stock_tip_dyn_deg": round(stock_tip_dyn_deg, 1),
            "delta_tip_dyn_deg": round(min_tip_dyn_deg - stock_tip_dyn_deg, 1),
            "max_corner_g": round(max_lat_g, 2),
            "corner_g": round(corner_g, 2),
            "roll_gradient_deg_per_g": round(roll_grad_deg_g, 1),
            "stock_roll_gradient_deg_per_g": round(stock_roll_grad_deg_g, 1),
            "roll_angle_curve_deg": roll_angle_curve_deg,
            "side_area_m2": round(side_area_total, 2),
            "side_area_ft2": round(side_area_total * 10.7639, 1),
            "side_cp_height_in": round(side_cp_z * M_TO_IN, 1),
            "gust_warn_70_straight_mph": gust_warn_70_straight,
            "gust_tip_70_straight_mph": gust_tip_70_straight,
            "gust_warn_70_curve_mph": gust_warn_70_curve,
            "gust_tip_70_curve_mph": gust_tip_70_curve,
            "unload_70mph_50gust_straight_pct": u70_50_s,
            "unload_70mph_50gust_curve_pct": u70_50_c,
            "side_force_70mph_50gust_lbf": fy70_50_lbf,
            "roll_moment_70mph_50gust_ftlb": m70_50_ftlb,
        },
        "wb_envelope": {
            "weights_lbs": env_weights,
            "min_station_in": env_min_sta,
            "max_station_in": env_max_sta,
            "stock_point": {"station_in": round(stock_station_in, 2), "weight_lbs": round(curb_lbs, 1)},
            "loaded_point": {"station_in": round(loaded_station_in, 2), "weight_lbs": round(total_lbs, 1)},
        },
        "crosswind_envelope": {
            "speeds_mph": speeds_mph,
            "gusts_mph": gusts_mph,
            "corner_g": round(corner_g, 2),
            "unloading_straight_pct": grid_straight,
            "unloading_curve_035g_pct": grid_curve,
        },
        "items": items,
        "warnings": warnings,
    }
