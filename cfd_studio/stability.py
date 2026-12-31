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
