// Shared Faceted Build Configurator & Canonical Naming Engine
// Used by both live TruckCFD Studio (web/app.js) and the Tripofisch.com Static Explorer.

export const VEHICLE_TYPE_GROUPS = [
  { id: 'pickup', label: 'Pickup Trucks', icon: '🛻', groupByMake: true },
  { id: 'suv_wagon', label: 'SUVs & Wagons', icon: '🚙', groupByMake: true },
  { id: 'vans', label: 'Vans, Buses & Campers', icon: '🚐', groupByMake: true },
  { id: 'car_street', label: 'Street Cars & Classics', icon: '🚗', groupByMake: true },
  { id: 'race_concept', label: 'Race, Concept & Land Speed', icon: '🏎', groupByMake: true },
  { id: 'three_wheeler', label: '3-Wheelers & Microcars', icon: '🛺', groupByMake: true },
  { id: 'fire_emergency', label: 'Fire Trucks, Hearses & Specialty', icon: '🚒', groupByMake: true },
  { id: 'commercial', label: 'Commercial & Semi-Trucks', icon: '🚛', groupByMake: true },
  { id: 'passing', label: 'Passing & Multi-Vehicle Scenarios', icon: '⚡', groupByMake: false },
  { id: 'drafting', label: 'Highway Drafting & Slipstream', icon: '💨', groupByMake: false },
];

const THREE_WHEELER_IDS = new Set([
  'brutsch_mopetta_1957',
  'peel_p50_1963',
  'peel_trident_1965',
  'allard_clipper_1954',
  'bond_bug_700e_1971',
  'dymaxion_1933',
  'inter_175a_1955',
]);

const FIRE_EMERGENCY_IDS = new Set([
  'american_lafrance_1941',
  'american_lafrance_ford_1939',
  'horch_853_firetruck_1941',
  'cadillac_hearse_1960',
  'packard_1508_hearse_1937',
  'peugeot_104_kickers_1989',
  'renault_bic_tdf_1953',
]);

const RACE_CONCEPT_IDS = new Set([
  'caterham_r500',
  'superfastmatt_sf1',
  'ferrari_512s_modulo_1970',
  'gm_firebird_i_1954',
  'packard_predictor_1956',
  'auto_union_rekordwagen_1937',
  'mercedes_540k_streamliner_1938',
  'mercedes_w196_monoposto_1954',
  'mercedes_w196_monza_1955',
  'mercedes_300slr_1955',
  'mercedes_300slr_uhlenhaut_1955',
  'porsche_356_racing',
  'porsche_904_gts',
  'porsche_910_1967',
  'porsche_917k_1971',
  'porsche_911_rwb',
  'porsche_911_gt3rs',
]);

const SUV_WAGON_IDS = new Set([
  'porsche_macan_gts',
  'buick_super_wagon_1948',
  'buick_caballero_wagon_1958',
  'chevy_nomad_1955',
  'dodge_polara_wagon_1961',
  'ford_wagon_1949',
  'ford_woodie_1937',
  'mercury_commuter_1957',
  'oldsmobile_fiesta_wagon_1958',
  'peugeot_404_break_1965',
  'peugeot_504_dangel_1982',
  'pontiac_safari_wagon_1957',
  'citroen_ami8_break_1974',
  'kaiser_jeepster_1966',
  'willys_wagon_1948',
]);

const VANS_IDS = new Set([
  'sprinter_2006',
  'executive_flagship_1952',
  'holiday_house_camper_1961',
  'mercedes_o321h_bus_1954',
  'saab_92h_motorhome_1963',
  'vw_samba_t1_1959',
]);

const COMMERCIAL_IDS = new Set([
  'kenworth_k100',
  'freightliner_fla',
  'freightliner_century',
  'freightliner_coronado',
  'freightliner_cascadia',
  'white_labatts_streamliner_1947',
]);

const PICKUP_IDS = new Set([
  'ridgeline_mk2',
  'tacoma_2024',
  'raptor_2022',
  'silverado_2022',
  'gladiator_2020',
  'f150_1987',
  'f350_1987',
  'elcamino_1974',
  'ford_f100_1939',
  'willys_pickup_1950',
  'willys_fc170_1957',
]);

export function classifyVehicleType(vid = '', vspec = null) {
  const s = String(vid || '').toLowerCase();
  if (s.startsWith('drafting_') || s.startsWith('draft_')) return 'drafting';
  if (s.startsWith('passing_') || s.startsWith('pass_')) return 'passing';
  if (THREE_WHEELER_IDS.has(s) || /^(peel_|brutsch_|bond_bug|allard_clipper|dymaxion|inter_175)/.test(s)) return 'three_wheeler';
  if (FIRE_EMERGENCY_IDS.has(s) || /firetruck|fire_truck|_hearse|american_lafrance|kickers|bic_tdf/.test(s)) return 'fire_emergency';
  if (RACE_CONCEPT_IDS.has(s) || /(_racing|_rwb|_gt3rs|_904_|_910_|_917k|firebird|modulo|predictor|caterham|superfastmatt|sfm_|rekordwagen|w196|300slr|540k_streamliner)/.test(s)) return 'race_concept';
  if (COMMERCIAL_IDS.has(s) || /^(kenworth_|freightliner_|fl_|kwk|white_labatts)/.test(s)) return 'commercial';
  if (VANS_IDS.has(s) || /^(sprinter_|transit_|vw_samba|mercedes_o321|executive_flagship|holiday_house|saab_92h)/.test(s)) return 'vans';
  if (PICKUP_IDS.has(s)) return 'pickup';
  if (SUV_WAGON_IDS.has(s) || /^(wrangler_|forester_|bronco_|cherokee_|plymouth_|rav4_|willys_wagon|kaiser_jeepster|citroen_ami8)/.test(s) || /_wagon|_break_|_woodie|_dangel/.test(s)) return 'suv_wagon';
  if (s.startsWith('porsche_') || s.includes('porsche')) return 'car_street';
  const vt = vspec?.vehicle_type;
  if (vt === 'semi') return 'commercial';
  if (vt === 'car_track' || vt === 'porsche') return 'car_street';
  if (vt && VEHICLE_TYPE_GROUPS.some(g => g.id === vt)) return vt;
  if (/^(civic_|delorean_|veloster_|buick_|cadillac_|chevy_|citroen_|delahaye_|desoto_|dodge_|ferrari_|ford_staff|hudson_|lincoln_|mercedes_170|mercury_|oldsmobile_|panhard_|peugeot_|pontiac_|triumph_|tucker_|vw_kdf)/.test(s)) return 'car_street';
  return 'pickup';
}

export function classifyVehicleMake(vid = '', vspec = null) {
  if (vspec?.make) return String(vspec.make);
  const s = String(vid || '').toLowerCase();
  const nm = String(vspec?.name || vspec?.short_name || '').toLowerCase();
  if (s.startsWith('passing_') || s.startsWith('pass_')) return 'Passing Scenarios';
  if (s.startsWith('drafting_') || s.startsWith('draft_')) return 'Highway Drafting';
  if (/^(allard_)/.test(s) || nm.includes('allard')) return 'Allard';
  if (/^(american_lafrance)/.test(s) || nm.includes('lafrance')) return 'American LaFrance';
  if (/^(auto_union)/.test(s) || nm.includes('auto union')) return 'Auto Union';
  if (/^(bond_)/.test(s) || nm.includes('bond bug')) return 'Bond';
  if (/^(brutsch_)/.test(s) || nm.includes('brütsch') || nm.includes('brutsch')) return 'Brütsch';
  if (/^(buick_)/.test(s) || nm.includes('buick')) return 'Buick';
  if (/^(cadillac_)/.test(s) || nm.includes('cadillac')) return 'Cadillac';
  if (/^(caterham_)/.test(s) || nm.includes('caterham')) return 'Caterham';
  if (/^(silverado_|elcamino_|chevy_|chevrolet_)/.test(s) || nm.includes('chevrolet') || nm.includes('chevy')) return 'Chevrolet';
  if (/^(citroen_)/.test(s) || nm.includes('citroën') || nm.includes('citroen')) return 'Citroën';
  if (/^(delahaye_)/.test(s) || nm.includes('delahaye')) return 'Delahaye';
  if (/^(delorean_)/.test(s) || nm.includes('delorean')) return 'DeLorean';
  if (/^(desoto_)/.test(s) || nm.includes('desoto')) return 'DeSoto';
  if (/^(dodge_)/.test(s) || nm.includes('dodge')) return 'Dodge';
  if (/^(dymaxion_)/.test(s) || nm.includes('dymaxion')) return 'Dymaxion';
  if (/^(executive_)/.test(s) || nm.includes('executive flagship')) return 'Executive';
  if (/^(ferrari_)/.test(s) || nm.includes('ferrari')) return 'Ferrari';
  if (/^(raptor_|bronco_|f150_|f350_|ford_)/.test(s) || nm.includes('ford')) return 'Ford';
  if (/^(freightliner_|fl_)/.test(s) || nm.includes('freightliner')) return 'Freightliner';
  if (/^(gm_)/.test(s) || nm.includes('gm firebird')) return 'GM Concept';
  if (/^(holiday_house)/.test(s) || nm.includes('holiday house')) return 'Holiday House';
  if (/^(ridgeline_|civic_|honda_)/.test(s) || nm.includes('honda')) return 'Honda';
  if (/^(horch_)/.test(s) || nm.includes('horch')) return 'Horch';
  if (/^(hudson_)/.test(s) || nm.includes('hudson')) return 'Hudson';
  if (/^(veloster_|hyundai_)/.test(s) || nm.includes('hyundai')) return 'Hyundai';
  if (/^(inter_)/.test(s) || nm.includes('inter 175')) return 'Inter';
  if (/^(wrangler_|gladiator_|cherokee_|jeep_|kaiser_jeepster)/.test(s) || nm.includes('jeep')) return 'Jeep';
  if (/^(kenworth_|kwk)/.test(s) || nm.includes('kenworth')) return 'Kenworth';
  if (/^(lincoln_)/.test(s) || nm.includes('lincoln')) return 'Lincoln';
  if (/^(sprinter_|mercedes_)/.test(s) || nm.includes('mercedes') || nm.includes('sprinter')) return 'Mercedes-Benz';
  if (/^(mercury_)/.test(s) || nm.includes('mercury')) return 'Mercury';
  if (/^(oldsmobile_)/.test(s) || nm.includes('oldsmobile') || nm.includes('olds ')) return 'Oldsmobile';
  if (/^(packard_)/.test(s) || nm.includes('packard')) return 'Packard';
  if (/^(panhard_)/.test(s) || nm.includes('panhard')) return 'Panhard';
  if (/^(peel_)/.test(s) || nm.includes('peel ')) return 'Peel';
  if (/^(peugeot_)/.test(s) || nm.includes('peugeot')) return 'Peugeot';
  if (/^(plymouth_)/.test(s) || nm.includes('plymouth')) return 'Plymouth';
  if (/^(pontiac_)/.test(s) || nm.includes('pontiac')) return 'Pontiac';
  if (/^(porsche_)/.test(s) || nm.includes('porsche')) return 'Porsche';
  if (/^(renault_)/.test(s) || nm.includes('renault')) return 'Renault';
  if (/^(saab_)/.test(s) || nm.includes('saab')) return 'Saab';
  if (/^(forester_|subaru_)/.test(s) || nm.includes('subaru')) return 'Subaru';
  if (/^(superfastmatt_|sfm_)/.test(s) || nm.includes('superfastmatt')) return 'SuperFastMatt';
  if (/^(tacoma_|rav4_|toyota_)/.test(s) || nm.includes('toyota')) return 'Toyota';
  if (/^(triumph_)/.test(s) || nm.includes('triumph')) return 'Triumph';
  if (/^(tucker_)/.test(s) || nm.includes('tucker')) return 'Tucker';
  if (/^(vw_)/.test(s) || nm.includes('volkswagen') || nm.includes('vw ') || nm.includes('kdf-wagen')) return 'Volkswagen';
  if (/^(white_)/.test(s) || nm.includes('white coe') || nm.includes('labatt')) return 'White';
  if (/^(willys_)/.test(s) || nm.includes('willys')) return 'Willys';
  return 'Other';
}

export const FACET_GROUPS = [
  { id: 'vehicle', label: 'Vehicle', icon: '🚗', exclusive: true },
  { id: 'make', label: 'Maker / Brand', icon: '🏭', exclusive: true },
  { id: 'passing_pos', label: 'Passing / Drafting Position', icon: '🏁', exclusive: true },
  { id: 'stance', label: 'Stance (Lift & Tires)', icon: '🛞', exclusive: true },
  { id: 'covers', label: 'Bed Covers, Campers & Trailers', icon: '🏕', exclusive: false },
  { id: 'bed_racks', label: 'Bed Racks', icon: '🧱', exclusive: false },
  { id: 'roof_racks', label: 'Roof Racks & Crossbars', icon: '📏', exclusive: false },
  { id: 'cargo_tents', label: 'Tents, Boxes & Roof Cargo', icon: '⛺', exclusive: false },
  { id: 'exterior_hitch', label: 'Exterior, Armor & Hitch', icon: '🛡', exclusive: false },
];

export const PRESET_META = {
  quick_aero: { short: 'Quick Aero', tier: 1, cls: 'tier-quick' },
  eng_aero: { short: 'Detailed 2x', tier: 2, cls: 'tier-eng' },
  fine_aero: { short: 'Ultra-Fine', tier: 3, cls: 'tier-fine' },
  whistle_hunter: { short: 'Whistle IDDES', tier: 3, cls: 'tier-whistle' },
  roof_zoom_whistle: { short: 'Roof Zoom IDDES', tier: 2, cls: 'tier-whistle' },
  ultimate: { short: 'ULTIMATE', tier: 4, cls: 'tier-ultimate' },
};

export const TIRE_SHORT_MAP = {
  stock: 'Stock Tires',
  at_30_5: '30.5" A/T Tires',
  at_31_6: '31.6" A/T Tires',
  mt_32_5: '32.5" M/T Tires',
  at_33_0: '33.0" A/T Tires',
  mt_35_0: '35.0" M/T Tires',
};

export function presetInfo(preset) {
  return PRESET_META[preset] || { short: preset || 'Aero', tier: 1, cls: 'tier-quick' };
}

export function normalizeStanceObj(st) {
  const lift = Math.max(0, Math.min(6, Math.round((parseFloat(st?.lift_in || 0) || 0) * 4) / 4));
  const rawTire = String(st?.tire_size || st?.tire_preset || 'stock');
  const tire = TIRE_SHORT_MAP[rawTire] ? rawTire : 'stock';
  return { lift_in: lift, tire_size: tire };
}

export function stanceKeyFromConfig(cfg) {
  const st = normalizeStanceObj(cfg?.stance);
  if (st.lift_in <= 0.001 && st.tire_size === 'stock') return 'stock';
  return `lift_${st.lift_in.toFixed(2)}__${st.tire_size}`;
}

const STOCK_TIRE_BY_VEHICLE = {
  ridgeline_mk2: '29.6"',
  tacoma_2024: '31.6"',
  civic_1991: '21.6"',
  wrangler_2022: '33.5"',
  forester_2017: '27.5"',
  raptor_2022: '36.1"',
  silverado_2022: '35.4"',
  gladiator_2020: '36.6"',
  bronco_1987: '29.7"',
  f150_1987: '29.7"',
  f350_1987: '31.6"',
  cherokee_1984: '28.3"',
  elcamino_1974: '26.0"',
  plymouth_1958: '26.5"',
  plymouth_1950: '27.3"',
  caterham_r500: '22.8"',
  kenworth_k100: '41.5" (11R22.5)',
  freightliner_fla: '41.5" (11R22.5)',
  freightliner_century: '41.5" (11R22.5)',
  freightliner_coronado: '41.5" (11R22.5)',
  freightliner_cascadia: '41.5" (11R22.5)',
  superfastmatt_sf1: '19.7" Bonneville',
  sprinter_2006: '29.2" (LT225/75R16)',
  porsche_356a_speedster: '24.5" (165R15)',
  porsche_356a_coupe: '24.5" (165R15)',
  porsche_356b: '24.5" (165R15)',
  porsche_356c: '24.6" (165R15)',
  porsche_356_racing: '24.8" Race Slicks',
  porsche_911: '24.8" (205/55R16)',
  porsche_type64_1939: '24.4" Vintage Spatted',
  porsche_911_1964: '24.8" (165HR15)',
  porsche_911_gt3rs: '27.6"/28.6" Cup 2R',
  porsche_panamera: '27.6" (275/40R20)',
  porsche_macan_gts: '29.0" (265/40R21)',
  porsche_911_rwb: '25.5" Wide Slicks',
  porsche_904_gts: '23.6" Race Dunlop',
  porsche_910_1967: '22.0" 13-in Magnesium',
  porsche_911_rs_1973: '24.6" Fuchs',
  willys_wagon_1957: '30.1" Vintage Bias',
  delorean_dmc12: '23.2"/26.1" Staggered',
  rav4_2018: '28.0" (225/65R17)',
  veloster_2020: '25.1" (225/40R18)',
  allard_clipper_1954: '16.5"',
  bond_bug_700e_1971: '18.9"',
  dymaxion_1933: '28.3"',
  inter_175a_1955: '16.5"',
  auto_union_rekordwagen_1937: '28.3"',
  mercedes_540k_streamliner_1938: '29.1"',
  mercedes_w196_monoposto_1954: '26.4"',
  mercedes_w196_monza_1955: '26.4"',
  mercedes_300slr_1955: '26.4"',
  mercedes_300slr_uhlenhaut_1955: '26.4"',
  american_lafrance_ford_1939: '34.6"',
  horch_853_firetruck_1941: '29.9"',
  packard_1508_hearse_1937: '30.7"',
  peugeot_104_kickers_1989: '22.0"',
  renault_bic_tdf_1953: '29.9"',
  white_labatts_streamliner_1947: '38.6"',
  saab_92h_motorhome_1963: '24.4"',
  ford_f100_1939: '29.1"',
  willys_pickup_1950: '30.7"',
  willys_fc170_1957: '30.7"',
  citroen_ami8_break_1974: '22.0"',
  ford_woodie_1937: '28.3"',
  kaiser_jeepster_1966: '28.3"',
  peugeot_504_dangel_1982: '28.3"',
  willys_wagon_1948: '29.9"',
  cadillac_series75_1942: '29.9"',
  chevy_corvette_c3_1969: '26.8"',
  citroen_traction_1953: '26.8"',
  citroen_cx_1974: '24.8"',
  delahaye_175s_1949: '28.3"',
  ferrari_250gt_cal_1958: '26.4"',
  vw_kdf_beetle_1938: '25.2"',
  mercedes_170s_1950: '27.6"',
  mercury_cougar_1970: '26.4"',
  panhard_dynamic_1937: '27.6"',
  peugeot_203_cabriolet_1952: '25.6"',
  peugeot_203_berline_1956: '25.6"',
  peugeot_504_coupe_1976: '25.2"',
  triumph_tr2_1954: '24.0"',
  american_lafrance_1941: '36.2"',
  ferrari_512s_modulo_1970: '25.2"',
  gm_firebird_i_1954: '25.6"',
  packard_predictor_1956: '28.3"',
  executive_flagship_1952: '37.4"',
  holiday_house_camper_1961: '26.8"',
  mercedes_o321h_bus_1954: '37.8"',
  vw_samba_t1_1959: '25.2"',
  buick_super_wagon_1948: '29.1"',
  buick_caballero_wagon_1958: '28.3"',
  cadillac_hearse_1960: '29.5"',
  chevy_nomad_1955: '27.6"',
  dodge_polara_wagon_1961: '28.0"',
  ford_wagon_1949: '27.6"',
  mercury_commuter_1957: '28.3"',
  oldsmobile_fiesta_wagon_1958: '28.3"',
  peugeot_404_break_1965: '25.6"',
  pontiac_safari_wagon_1957: '28.0"',
  brutsch_mopetta_1957: '25.6"',
  buick_roadmaster_1948: '25.6"',
  cadillac_type57_1918: '33.9"',
  cadillac_series61_1941: '29.1"',
  cadillac_series75_1953: '29.9"',
  cadillac_eldorado_1959: '28.7"',
  cadillac_deville_1960: '28.7"',
  chevy_impala_1959: '28.0"',
  chevy_impala_1960: '28.0"',
  citroen_ds23_1973: '25.6"',
  desoto_firedome_1959: '28.0"',
  dodge_lancer_1957: '28.0"',
  ford_staff_car_1942: '28.0"',
  hudson_hornet_1952: '28.3"',
  lincoln_zephyr_1937: '28.7"',
  lincoln_presidential_1950: '29.9"',
  oldsmobile_88_1959: '28.3"',
  oldsmobile_toronado_1966: '28.3"',
  peel_p50_1963: '14.2"',
  peel_trident_1965: '15.0"',
  peugeot_404_berline_1964: '25.2"',
  pontiac_catalina_1960: '28.3"',
  tucker_torpedo_1948: '29.1"',
};

export function stockTireLabel(vehicleId = null) {
  if (!vehicleId) return null;
  return STOCK_TIRE_BY_VEHICLE[vehicleId] || '29.6"';
}

export function stanceLabelFromKey(key, vehicleId = null) {
  const stockOd = stockTireLabel(vehicleId);
  const stockStr = stockOd ? `${stockOd} Tires` : 'Stock Tires';
  if (!key || key === 'stock') return `Stock Height · ${stockStr}`;
  const m = key.match(/^lift_([\d.]+)__(.+)$/);
  if (!m) return key;
  const lift = parseFloat(m[1]);
  const tire = m[2];
  const parts = [];
  if (lift > 0.001) parts.push(`${lift % 1 === 0 ? lift.toFixed(1) : lift}" Lift`);
  if (tire !== 'stock') parts.push(TIRE_SHORT_MAP[tire] || tire);
  else if (lift > 0.001) parts.push(stockOd ? `Stock ${stockOd} Tires` : 'Stock Tires');
  return parts.join(' + ') || `Stock Height · ${stockStr}`;
}

export function speedKeyFromConfig(cfg) {
  return String(Math.round(parseFloat(cfg?.speed_mph ?? 70) || 70));
}

export function speedLabelFromKey(key) {
  if (!key || key === 'all') return 'All Speeds';
  return `${key} mph`;
}

export function yawKeyFromConfig(cfg) {
  const rawYaw = Math.round((parseFloat(cfg?.yaw_deg ?? 0) || 0) * 10) / 10;
  const yaw = Object.is(rawYaw, -0) || Math.abs(rawYaw) < 0.05 ? 0 : rawYaw;
  return String(yaw);
}

export function yawLabelFromKey(key) {
  if (!key || key === 'all') return 'All Yaw';
  const yawDeg = parseFloat(key) || 0;
  const yAbs = Math.abs(yawDeg);
  if (yAbs < 0.05) return '0° Calm';
  if (Math.abs(yAbs - 180) < 0.5) return '180° Tailwind';
  const yTxt = `${yawDeg > 0 ? '+' : ''}${Number.isInteger(yawDeg) ? yawDeg.toFixed(0) : yawDeg.toFixed(1)}°`;
  if (Math.abs(yAbs - 90) < 0.5) return `${yTxt} Broadside`;
  if (yAbs > 105) return `${yTxt} Rear Qtr`;
  return yAbs >= 35 ? `${yTxt} Gust` : `${yTxt} Crosswind`;
}

export function windKeyFromConfig(cfg) {
  return `${speedKeyFromConfig(cfg)}_${yawKeyFromConfig(cfg)}`;
}

export function parseWindKey(key) {
  const [sStr, yStr] = String(key || '70_0').split('_');
  const speedMph = parseFloat(sStr) || 70;
  const yawDeg = parseFloat(yStr) || 0;
  return { speedMph, yawDeg };
}

export function windLabelFromKey(key) {
  if (!key || key === 'all') return 'All Wind / Yaw';
  const { speedMph, yawDeg } = parseWindKey(key);
  const yAbs = Math.abs(yawDeg);
  const yTxt = `${yawDeg > 0 ? '+' : ''}${Number.isInteger(yawDeg) ? yawDeg.toFixed(0) : yawDeg.toFixed(1)}°`;
  if (yAbs < 0.05) {
    return speedMph === 70 ? '0° Calm (70 mph)' : `0° Calm (${speedMph} mph)`;
  }
  const kind = yAbs >= 35 ? 'Gust' : 'Crosswind';
  return speedMph === 70 ? `${yTxt} ${kind}` : `${yTxt} ${kind} (${speedMph} mph)`;
}

export function shortPartName(name = '') {
  let s = String(name).trim();
  const replacements = [
    [/^Honda OEM Hard Tri-Fold Tonneau Cover$/i, 'OEM Hard Tri-Fold Tonneau'],
    [/^BAKFlip MX4 Flush Low-Profile Folding Tonneau Cover$/i, 'BAKFlip MX4 Flush Tonneau'],
    [/^Softopper Folding Canvas Truck Cap \(Cab-Height\)$/i, 'Softopper Canvas Cap'],
    [/^Thule Motion 3 XL Roof Cargo Box \(84\.7x35x17in\)$/i, 'Thule Motion 3 XL Box'],
    [/^JSport Plateau 2\.0 Roof Rack \(60x50\.5in Cab Platform\)$/i, 'JSport Plateau 2.0 Roof Rack'],
    [/^Thule WingBar Evo Crossbars \(Aero Teardrop\)$/i, 'Thule WingBar Evo Crossbars'],
    [/^Yakima LockNLoad Platform Rack \(55x49in Flat Tray\)$/i, 'Yakima LockNLoad Platform'],
    [/^Front Runner Slimline II Over-Bed Rack \(62x53in\)$/i, 'Front Runner Slimline II Bed Rack'],
    [/^Honda OEM Die-Cast Running Boards \(5\.25in Flush\)$/i, 'OEM Die-Cast Running Boards'],
    [/^Go Rhino RB20 Running Boards \(7\.5in Wide Raptor-Style\)$/i, 'Go Rhino RB20 Boards (7.5")'],
    [/^N-FAB Podium Hoop Drop Steps \(4 Drop Hoops\)$/i, 'N-FAB Podium Drop Steps'],
    [/^Tyger Rider 3\.5in Oval Nerf Bars \(Pair\)$/i, 'Tyger Rider 3.5" Oval Bars'],
    [/^No-Lo Designs Full Underbody Skid Plate Kit \(Front\+Mid\+Tank\)$/i, 'No-Lo Underbody Skid Plates'],
    [/^Hard Fiberglass Camper Shell \(ARE \/ Leer Cab-Height\)$/i, 'Hard Fiberglass Cap (ARE/Leer)'],
    [/^WildTop Soft Truck Cap \(Closed w\/ Top Rack\)$/i, 'WildTop Soft Cap (Closed)'],
    [/^WildTop Soft Truck Cap \(Safari Mode — Sides Rolled Up\)$/i, 'WildTop Soft Cap (Safari)'],
    [/^MilesRunner V2 Inflatable Camper Shell$/i, 'MilesRunner V2 Inflatable Cap'],
    [/^FLATED Air-Topper Mid-Short HR MR53 \(Mid-Rise\)$/i, 'FLATED Air-Topper MR53'],
    [/^GAIA Campers Ridgeline Pop-Up Camper \(Closed\)$/i, 'GAIA Pop-Up Camper'],
    [/^Honda OEM Bed Extender \(Stowed Inside Bed\)$/i, 'OEM Bed Extender (Stowed)'],
    [/^Honda OEM Bed Extender \(Flipped Out \+16in\)$/i, 'OEM Bed Extender (Flipped Out)'],
    [/^TRUKD V2 Bed Rack \(12\.5in Low\)$/i, 'TRUKD V2 Rack (12.5" Low)'],
    [/^TRUKD V2 Bed Rack \(18\.5in Mid\)$/i, 'TRUKD V2 Rack (18.5" Mid)'],
    [/^TRUKD V2 Bed Rack \(24\.5in High\)$/i, 'TRUKD V2 Rack (24.5" High)'],
    [/^TRUKD V2 Bed Rack \(Double-Decker 12\.5\+24\.5in\)$/i, 'TRUKD V2 Double-Decker Rack'],
    [/^Vantech 19in Bed Rack \(Open Holes & Ends\)$/i, 'Vantech 19" Bed Rack (Open)'],
    [/^Vantech 19in Bed Rack \(Sealed Holes & Ends\)$/i, 'Vantech 19" Bed Rack (Sealed)'],
    [/^Honda OEM Roof Rails & Crossbars \(Pair\)$/i, 'OEM Roof Rails & Crossbars'],
    [/^No-Lo Cleaver Roof Rack \(Open T-Slots\)$/i, 'No-Lo Cleaver Roof Rack'],
    [/^No-Lo Cleaver Roof Rack \(Sealed Slots & Fairing\)$/i, 'No-Lo Cleaver (Sealed)'],
    [/^No-Lo Cleaver Roof Rack \(Top Rungs T-Slots Sealed Only\)$/i, 'No-Lo Cleaver (Top Sealed)'],
    [/^Aluminum Wedge RTT \(82x50x7in — 12\.5in Low Rack\)$/i, 'Aluminum Wedge RTT (Low)'],
    [/^Aluminum Wedge RTT \(82x50x7in — 18\.5in Mid Rack\)$/i, 'Aluminum Wedge RTT (Mid)'],
    [/^Aluminum Wedge RTT \(82x50x7in — 24\.5in High Cab-Over\)$/i, 'Aluminum Wedge RTT (High)'],
    [/^Soft-Shell Fold-Out RTT \(56x48x13in Boxy Cover\)$/i, 'Soft-Shell Fold-Out RTT'],
    [/^Yakima GrandTour Lo Cargo Box \(91x37x10\)$/i, 'Yakima GrandTour Lo Box'],
    [/^Honda OEM Roof Basket \(38\.5x31x9 in\)$/i, 'OEM Roof Basket'],
    [/^OpenRoad 78in 270-Deg Awning \(Stowed\)$/i, 'OpenRoad 270° Awning'],
    [/^Gazelle T4 4-Person Hub Tent \(Stowed 67\.5x8x8\)$/i, 'Gazelle T4 Tent (Stowed)'],
    [/^5-Gal Octagonal Hot Water Tank \(44\.5in, 5\.7deg offset\)$/i, '5-Gal Roof Water Tank'],
    [/^Honda OEM Sunroof Wind Deflector Visor$/i, 'OEM Sunroof Wind Visor'],
    [/^Honda OEM Hood Air Deflector \/ Bug Shield \(Optional\)$/i, 'OEM Hood Bug Shield'],
    [/^Door Window Rain Guards \/ Vent Visors \(Set of 4\)$/i, 'Window Rain Guards (4pc)'],
    [/^Honda OEM Splash Guards \/ Mud Flaps \(Set of 4\)$/i, 'OEM Mud Flaps (4pc)'],
    [/^A-Pillar Ditch Lights \(Pair of 3in LED Pods\)$/i, 'A-Pillar 3" Ditch Lights'],
    [/^Front 3in Bull Bar & Skid Plate$/i, 'Front 3" Bull Bar & Skid'],
    [/^Ionic 3in Black Nerf Bars \(Pair\)$/i, 'Ionic 3" Nerf Bars'],
    [/^Rear 35in Chrome Hitch Step Bar$/i, 'Rear 35" Hitch Step Bar'],
    [/^Rear Hitch Cargo Carrier \(60x20in — Empty Basket\)$/i, 'Hitch Cargo Carrier (Empty)'],
    [/^Rear Hitch Cargo Carrier \(60x20in — Loaded Totes & Cooler\)$/i, 'Hitch Cargo Carrier (Loaded)'],
    [/^Rear Hitch 2-Bike Tray Rack \(w\/ 2 Mountain Bikes\)$/i, 'Hitch 2-Bike Rack (2 MTBs)'],
    [/^Bed Diamond-Plate Toolbox$/i, 'Bed Diamond Toolbox'],
    [/^Toyota OEM Front Chin Air Dam/i, 'OEM Front Chin Air Dam'],
    [/^Toyota OEM Hard Tri-Fold Tonneau/i, 'OEM Hard Tri-Fold Tonneau (PT954)'],
    [/^Toyota OEM Predator Tube Steps/i, 'OEM Predator Tube Steps (Drop Hoops)'],
    [/^Toyota OEM Cast Aluminum Running Boards/i, 'OEM Cast Aluminum Boards (5.5")'],
    [/^Toyota OEM 5in Oval Tube Steps/i, 'OEM 5" Oval Tube Steps'],
    [/^Toyota OEM Mud Guards/i, 'OEM Mud Guards (4pc)'],
    [/^Toyota OEM \/ ARB Trailhunter Roof Rack/i, 'OEM Trailhunter Roof Rack'],
    [/^Toyota OEM Hood Air Deflector/i, 'OEM Hood Bug Shield'],
    [/^Toyota OEM Rock Rails/i, 'OEM Rock Rails / Sliders'],
    [/^Toyota OEM Bed Extender \(Stowed/i, 'OEM Bed Extender (Stowed)'],
    [/^Toyota OEM Bed Extender \(Flipped/i, 'OEM Bed Extender (Flipped Out)'],
  ];
  for (const [rx, rep] of replacements) {
    if (rx.test(s)) return rep;
  }
  return s.replace(/\s*\(Optional\)/i, '').replace(/\s*\(Set of 4\)/i, '');
}

export function classifyPartFacet(part) {
  const n = (part?.name || '').toLowerCase();
  if (/^pos\s*\d|^gap\s*\d|draft.*\d+\s*ft|passing\s*pos|rear trailer wake|mid-trailer.*suction|cab.*bow[- ]?wave|trailer-to-trailer|cab-to-cab/.test(n)) {
    return 'passing_pos';
  }
  if (/53-ft|semi-trailer|dry van|flatbed trailer|tanker trailer|tonneau|camper|fiberglass|wildtop|milesrunner|flated|gaia|softopper|toolbox|bed extender|soft-top/.test(n)) {
    return 'covers';
  }
  if (/trukd|vantech|slimline|over-bed|ladder rack/.test(n)) {
    return 'bed_racks';
  }
  if (/cleaver|roof rails|crossbar|plateau|wingbar|locknload|trailhunter.*roof|roof rack|led light bar|moonvisor|fulton.*sun visor|roof.*deflector/.test(n)) {
    return 'roof_racks';
  }
  if (/rtt|grandtour|motion 3|cargo box|roof basket|awning|gazelle|water tank|tent|kayak|luggage basket/.test(n)) {
    return 'cargo_tents';
  }
  return 'exterior_hitch';
}

const KNOWN_BASE_PART_IDS = new Set([
  '2dba0a5255', 'tacoma2024', 'civic1991', 'wrangler2022', 'forester2017',
  'raptor2022', 'silverado2022', 'gladiator2020', 'bronco1987', 'f150_1987',
  'f350_1987', 'cherokee1984', 'elcamino1974', 'plymouth1958', 'plymouth1950',
  'caterham2008', 'kwk100_1986', 'fl_fla_1990', 'fl_century_2004', 'fl_coronado_2012', 'fl_cascadia_2016',
  'sfm_sf1_2025',
  'pass_rl_fla_base', 'pass_rl_cen_base', 'pass_civ_fla_base',
  'pass_cat_fla_base', 'pass_f350rv_fla_base', 'pass_fla_cen_base', 'pass_sf1_fla_base',
  'draft_civ_cen_base', 'draft_rl_cen_base', 'draft_cas_cen_base',
  'cadillac_series75_1942', 'chevy_corvette_c3_1969', 'citroen_traction_1953', 'citroen_cx_1974', 'delahaye_175s_1949', 'ferrari_250gt_cal_1958', 'vw_kdf_beetle_1938', 'mercedes_170s_1950', 'mercury_cougar_1970', 'panhard_dynamic_1937', 'peugeot_203_cabriolet_1952', 'peugeot_203_berline_1956', 'peugeot_504_coupe_1976', 'triumph_tr2_1954',
  'brutsch_mopetta_1957', 'buick_roadmaster_1948', 'cadillac_type57_1918', 'cadillac_series61_1941', 'cadillac_series75_1953', 'cadillac_eldorado_1959', 'cadillac_deville_1960', 'chevy_impala_1959', 'chevy_impala_1960', 'citroen_ds23_1973', 'desoto_firedome_1959', 'dodge_lancer_1957', 'ford_staff_car_1942', 'hudson_hornet_1952', 'lincoln_zephyr_1937', 'lincoln_presidential_1950', 'oldsmobile_88_1959', 'oldsmobile_toronado_1966', 'peel_p50_1963', 'peel_trident_1965', 'peugeot_404_berline_1964', 'pontiac_catalina_1960', 'tucker_torpedo_1948',
]);

export function getRunModPartIds(run, partsById) {
  const raw = run?.part_ids || [];
  const mods = [];
  for (const pid of raw) {
    const p = partsById.get(pid);
    if (p) {
      if (p.role !== 'base') mods.push(pid);
    } else if (!KNOWN_BASE_PART_IDS.has(pid)) {
      mods.push(pid);
    }
  }
  return mods.sort();
}

export function getRunPartNames(run, partsById) {
  return getRunModPartIds(run, partsById).map(id => shortPartName(partsById.get(id)?.name || id));
}

export function canonicalBuildTitle(run, partsById) {
  const modIds = getRunModPartIds(run, partsById);
  const stKey = stanceKeyFromConfig(run?.config);
  const vehId = run?.vehicle_id || run?.config?.vehicle_id || null;
  const stShort = stKey === 'stock' ? '' : stanceLabelFromKey(stKey, vehId);

  if (modIds.length === 0) {
    return stShort ? `Base Truck + ${stShort}` : 'Base Truck (Stock)';
  }
  const names = modIds.map(id => shortPartName(partsById.get(id)?.name || id));
  if (names.length > 4) {
    // Clean, transparent summary of actual mounted parts (no insider nicknames)
    const head = names.slice(0, 3).join(' + ');
    const rest = names.length - 3;
    return `${stShort ? `${stShort} + ` : ''}${head} + ${rest} more (${names.length} mods)`;
  }
  if (stShort) names.unshift(stShort);
  return names.join(' + ');
}

export function canonicalRunLabel(run, partsById, { includePreset = true, includeSpeed = false } = {}) {
  const title = canonicalBuildTitle(run, partsById);
  const parts = [title];
  const spd = Math.round(parseFloat(run?.config?.speed_mph || 70) || 70);
  const yaw = parseFloat(run?.config?.yaw_deg || 0) || 0;
  if (spd !== 70) parts.push(`(${spd} mph)`);
  if (Math.abs(yaw) >= 0.5) parts.push(`(Yaw ${yaw > 0 ? '+' : ''}${yaw.toFixed(0)}°)`);
  if (includePreset) parts.push(`[${presetInfo(run?.preset).short}]`);
  if (includeSpeed && spd === 70) {
    parts.push(`${spd} mph`);
  }
  return parts.join(' ');
}

/**
 * Build a faceted index across all completed runs & parts (single- or multi-vehicle).
 */
export function buildFacetIndex(completedRuns, parts, vehicles = null) {
  const partsById = new Map((parts || []).map(p => [p.id, p]));
  const modParts = (parts || []).filter(p => p.role !== 'base');
  const vehiclesList = Array.isArray(vehicles) ? vehicles : [];
  const vehMap = new Map(vehiclesList.map(v => [v.id, v]));
  const multiVehicle = vehiclesList.length > 1;

  // Normalize each run into a compact record
  const records = (completedRuns || [])
    .filter(r => r.status === 'completed' || r.metrics?.cd !== undefined)
    .map(r => {
      const modIds = getRunModPartIds(r, partsById);
      const stKey = stanceKeyFromConfig(r.config);
      const pInfo = presetInfo(r.preset);
      const vehicleId = r.vehicle_id || r.config?.vehicle_id || 'ridgeline_mk2';
      const vspec = vehMap.get(vehicleId);
      const vehicleMake = classifyVehicleMake(vehicleId, vspec);
      const yawDeg = Math.round((parseFloat(r.config?.yaw_deg || 0) || 0) * 10) / 10;
      const speedMph = Math.round(parseFloat(r.config?.speed_mph || 70) || 70);
      const speedKey = speedKeyFromConfig(r.config);
      const yawKey = yawKeyFromConfig(r.config);
      const windKey = windKeyFromConfig(r.config);
      return {
        run: r,
        id: r.id,
        vehicleId,
        vehicleMake,
        vehicleLabel: vspec?.short_name || vspec?.name || vehicleId,
        modIds,
        modSet: new Set(modIds),
        stanceKey: stKey,
        yawDeg,
        speedMph,
        speedKey,
        yawKey,
        windKey,
        preset: r.preset || 'quick_aero',
        presetTier: pInfo.tier,
        presetShort: pInfo.short,
        title: canonicalBuildTitle(r, partsById),
        fullLabel: canonicalRunLabel(r, partsById, { includePreset: true }),
        buildKey: `${vehicleId}|${stKey}|${modIds.join(',')}`,
      };
    });

  // Collect all speeds present in completed runs (highest speed first, e.g. 70, 50, 20 mph)
  const speedKeys = new Set();
  const yawKeys = new Set();
  for (const rec of records) {
    speedKeys.add(rec.speedKey);
    yawKeys.add(rec.yawKey);
  }
  const speedOptions = Array.from(speedKeys)
    .sort((a, b) => parseFloat(b) - parseFloat(a))
    .map(key => ({
      id: key,
      speedMph: parseFloat(key),
      label: speedLabelFromKey(key),
    }));

  // Collect all crosswind yaw angles present in completed runs (0° first, then ascending |yaw|, + before -)
  const yawOptions = Array.from(yawKeys)
    .sort((a, b) => {
      const ya = parseFloat(a) || 0;
      const yb = parseFloat(b) || 0;
      if (Math.abs(ya) !== Math.abs(yb)) return Math.abs(ya) - Math.abs(yb);
      return yb - ya; // +10° before -10°, +20° before -20°
    })
    .map(key => {
      const yawDeg = parseFloat(key) || 0;
      return {
        id: key,
        yawDeg,
        isYawed: Math.abs(yawDeg) >= 0.05,
        label: yawLabelFromKey(key),
      };
    });

  // Collect all wind/yaw conditions present in completed runs (legacy combined list)
  const windKeys = new Set();
  for (const rec of records) windKeys.add(rec.windKey);
  const windOptions = Array.from(windKeys)
    .sort((a, b) => {
      const pa = parseWindKey(a);
      const pb = parseWindKey(b);
      const a70 = pa.speedMph === 70 ? 0 : 1;
      const b70 = pb.speedMph === 70 ? 0 : 1;
      if (a70 !== b70) return a70 - b70;
      if (Math.abs(pa.yawDeg) !== Math.abs(pb.yawDeg)) return Math.abs(pa.yawDeg) - Math.abs(pb.yawDeg);
      if (pa.yawDeg !== pb.yawDeg) return pb.yawDeg - pa.yawDeg; // +10° before -10°
      return pa.speedMph - pb.speedMph;
    })
    .map(key => {
      const { speedMph, yawDeg } = parseWindKey(key);
      return {
        id: key,
        speedMph,
        yawDeg,
        isYawed: Math.abs(yawDeg) >= 0.05,
        label: windLabelFromKey(key),
      };
    });

  // Collect vehicles when multi-vehicle list provided
  const vehicleOptions = vehiclesList.map(v => ({
    id: v.id,
    kind: 'vehicle',
    group: 'vehicle',
    make: classifyVehicleMake(v.id, v),
    label: v.short_name || v.name,
    fullName: v.name || v.short_name,
  }));

  // Collect canonical Makers/Brands alphabetically (excluding Passing/Drafting scenario pseudo-makes)
  const makeSet = new Set();
  for (const v of vehiclesList) {
    const mk = classifyVehicleMake(v.id, v);
    if (mk && mk !== 'Passing Scenarios' && mk !== 'Highway Drafting' && mk !== 'Other') makeSet.add(mk);
  }
  const makeOptions = Array.from(makeSet)
    .sort((a, b) => a.localeCompare(b))
    .map(mk => ({
      id: mk,
      kind: 'make',
      group: 'make',
      label: mk,
      fullName: mk,
    }));

  // Collect all stances present in completed runs (stock always first)
  const distinctVehs = new Set(records.map(r => r.vehicleId));
  const indexVehId = distinctVehs.size === 1 ? Array.from(distinctVehs)[0] : null;
  const stanceKeys = new Set(['stock']);
  for (const rec of records) stanceKeys.add(rec.stanceKey);
  const stanceOptions = Array.from(stanceKeys)
    .sort((a, b) => (a === 'stock' ? -1 : b === 'stock' ? 1 : a.localeCompare(b)))
    .map(key => ({
      id: key,
      kind: 'stance',
      group: 'stance',
      label: stanceLabelFromKey(key, indexVehId),
      fullName: stanceLabelFromKey(key, indexVehId),
    }));

  // Collect all mod parts grouped into the 5 accessory column boxes
  const groupBuckets = new Map(FACET_GROUPS.map(g => [g.id, []]));
  groupBuckets.set('vehicle', vehicleOptions);
  groupBuckets.set('make', makeOptions);
  groupBuckets.set('stance', stanceOptions);

function shortVehicleTag(vid, vspec = null) {
  if (vspec?.tag) return vspec.tag;
  const raw = (vspec?.short_name || vspec?.name || vid || '').trim();
  // Strip leading 4-digit year and common make prefixes so "2020 Honda Ridgeline" -> "Ridgeline", "2024 Ford F-150" -> "F-150"
  const stripped = raw
    .replace(/^\d{4}\s+/, '')
    .replace(/^(Honda|Toyota|Ford|Chevrolet|Chevy|GMC|Ram|Nissan|Jeep|Rivian|Subaru|Hyundai|Kia|Tesla)\s+/i, '')
    .replace(/\s+(AWD|4WD|RWD|TRD\s+Sport|Mk\d+|\([^)]*\)).*$/i, '')
    .trim();
  return stripped || raw || vid;
}

  for (const p of modParts) {
    const grp = classifyPartFacet(p);
    const pVid = p.vehicle_id || 'ridgeline_mk2';
    const vspec = vehMap.get(pVid);
    const vShort = vspec?.short_name || vspec?.name || pVid;
    const shortTag = shortVehicleTag(pVid, vspec);
    groupBuckets.get(grp).push({
      id: p.id,
      kind: 'part',
      group: grp,
      vehicleId: pVid,
      vehicleMake: classifyVehicleMake(pVid, vspec),
      vehicleType: classifyVehicleType(pVid, vspec),
      vehicleTag: shortTag,
      baseLabel: shortPartName(p.name),
      label: shortPartName(p.name),
      fullName: `${p.name}${multiVehicle ? ` (${vShort})` : ''}`,
      category: p.category,
    });
  }
  for (const g of FACET_GROUPS) {
    if (g.id === 'stance' || g.id === 'vehicle' || g.id === 'make') continue;
    const list = groupBuckets.get(g.id);
    list.sort((a, b) => a.baseLabel.localeCompare(b.baseLabel) || (a.vehicleTag || '').localeCompare(b.vehicleTag || ''));
  }

  return { partsById, records, groupBuckets, speedOptions, yawOptions, windOptions, multiVehicle };
}

/**
 * Evaluate compatibility for the current selection:
 *   selectedVehicle: null (unconstrained) OR specific vehicleId
 *   selectedStance: null (unconstrained) OR specific stanceKey
 *   selectedPartIds: Set<string>
 *   tierFilter: 'all' | preset string
 *   speedFilter: 'all' | speedKey string (e.g. '70', '50', '20')
 *   yawFilter: 'all' | yawKey string (e.g. '0', '10', '-10', '20', '-20', '45')
 */
export function evaluateFacetState(index, {
  selectedVehicle = null,
  selectedMake = null,
  selectedStance = null,
  selectedPartIds = new Set(),
  tierFilter = 'all',
  speedFilter = 'all',
  yawFilter = 'all',
  windFilter = 'all',
} = {}) {
  const tierPool = tierFilter === 'all'
    ? index.records
    : index.records.filter(rec => rec.preset === tierFilter);

  const matchesSelection = (rec, vehicleId, stanceKey, partSet, makeName = selectedMake) => {
    if (makeName && rec.vehicleMake !== makeName) return false;
    if (vehicleId && rec.vehicleId !== vehicleId) return false;
    if (stanceKey && rec.stanceKey !== stanceKey) return false;
    for (const pid of partSet) {
      if (!rec.modSet.has(pid)) return false;
    }
    return true;
  };

  // Cross-filter Speed against current Yaw + Vehicle + Stance + Parts + Tier
  const yawFilteredTierPool = yawFilter === 'all'
    ? tierPool
    : tierPool.filter(rec => rec.yawKey === yawFilter);
  const allSpeedCompatibleCount = yawFilteredTierPool.filter(rec => matchesSelection(rec, selectedVehicle, selectedStance, selectedPartIds)).length;
  const speedOptions = (index.speedOptions || []).map(s => {
    const isSelected = speedFilter === s.id;
    const matching = yawFilteredTierPool.filter(rec => rec.speedKey === s.id && matchesSelection(rec, selectedVehicle, selectedStance, selectedPartIds));
    return {
      ...s,
      selected: isSelected,
      available: isSelected || matching.length > 0,
      runCount: matching.length,
    };
  });

  // Cross-filter Yaw against current Speed + Vehicle + Stance + Parts + Tier
  const speedFilteredTierPool = speedFilter === 'all'
    ? tierPool
    : tierPool.filter(rec => rec.speedKey === speedFilter);
  const allYawCompatibleCount = speedFilteredTierPool.filter(rec => matchesSelection(rec, selectedVehicle, selectedStance, selectedPartIds)).length;
  const yawOptions = (index.yawOptions || []).map(y => {
    const isSelected = yawFilter === y.id;
    const matching = speedFilteredTierPool.filter(rec => rec.yawKey === y.id && matchesSelection(rec, selectedVehicle, selectedStance, selectedPartIds));
    return {
      ...y,
      selected: isSelected,
      available: isSelected || matching.length > 0,
      runCount: matching.length,
    };
  });

  // Final active pool after Tier + Speed + Yaw (plus optional legacy windFilter)
  let pool = tierPool;
  if (speedFilter !== 'all') pool = pool.filter(rec => rec.speedKey === speedFilter);
  if (yawFilter !== 'all') pool = pool.filter(rec => rec.yawKey === yawFilter);
  if (windFilter !== 'all') pool = pool.filter(rec => rec.windKey === windFilter);

  // All runs compatible with current selection (superset of selected parts + matching vehicle & stance)
  const compatibleRuns = pool.filter(rec => matchesSelection(rec, selectedVehicle, selectedStance, selectedPartIds));

  // Determine effective single vehicle if selected or uniquely implied by selected parts
  let effVehicleId = selectedVehicle;
  if (!effVehicleId && compatibleRuns.length > 0) {
    const vids = new Set(compatibleRuns.map(r => r.vehicleId));
    if (vids.size === 1) effVehicleId = Array.from(vids)[0];
  }

  // Exact match runs (same modIds AND same stance, treating null stance as 'stock')
  // Sort: 70 mph calm 0° yaw first, then highest preset tier, then ascending |yaw|, then alternate speeds
  const effStance = selectedStance || 'stock';
  const exactRuns = compatibleRuns
    .filter(rec => rec.stanceKey === effStance && rec.modIds.length === selectedPartIds.size)
    .sort((a, b) => {
      const a70 = a.speedMph === 70 ? 0 : 1;
      const b70 = b.speedMph === 70 ? 0 : 1;
      if (a70 !== b70) return a70 - b70;
      const aCalm = Math.abs(a.yawDeg) < 0.5 ? 0 : 1;
      const bCalm = Math.abs(b.yawDeg) < 0.5 ? 0 : 1;
      if (aCalm !== bCalm) return aCalm - bCalm;
      if (a.yawDeg !== b.yawDeg) return Math.abs(a.yawDeg) - Math.abs(b.yawDeg) || a.yawDeg - b.yawDeg;
      return b.presetTier - a.presetTier;
    });

  // Build option states for every column box (include Vehicle & Maker boxes only when multi-vehicle options exist)
  const activeGroups = FACET_GROUPS.filter(g => (g.id !== 'vehicle' && g.id !== 'make') || (index.groupBuckets.get(g.id)?.length || 0) > 0);
  const columns = activeGroups.map(g => {
    let rawOpts = index.groupBuckets.get(g.id) || [];

    // When a specific Vehicle is selected, scope the 5 accessory boxes & stances cleanly to that vehicle's catalog!
    if (selectedVehicle && g.id !== 'vehicle' && g.id !== 'make' && g.id !== 'stance') {
      rawOpts = rawOpts.filter(opt => opt.vehicleId === selectedVehicle);
    } else if (selectedMake && g.id === 'vehicle') {
      rawOpts = rawOpts.filter(opt => opt.make === selectedMake);
    } else if (selectedMake && g.id !== 'make' && g.id !== 'stance') {
      rawOpts = rawOpts.filter(opt => opt.vehicleMake === selectedMake);
    } else if (selectedVehicle && g.id === 'stance') {
      const vehStances = new Set(['stock']);
      for (const r of index.records) {
        if (r.vehicleId === selectedVehicle) vehStances.add(r.stanceKey);
      }
      rawOpts = rawOpts.filter(opt => vehStances.has(opt.id));
    }

    const options = rawOpts.map(opt => {
      if (opt.kind === 'make') {
        const isSelected = selectedMake === opt.id;
        if (selectedMake && !isSelected) {
          return { ...opt, selected: false, available: false, runCount: 0 };
        }
        const matching = pool.filter(rec => matchesSelection(rec, selectedVehicle, selectedStance, selectedPartIds, opt.id));
        return {
          ...opt,
          selected: isSelected,
          available: isSelected || matching.length > 0,
          runCount: matching.length,
        };
      }
      if (opt.kind === 'vehicle') {
        const isSelected = selectedVehicle === opt.id;
        if (selectedVehicle && !isSelected) {
          return { ...opt, selected: false, available: false, runCount: 0 };
        }
        const matching = pool.filter(rec => matchesSelection(rec, opt.id, selectedStance, selectedPartIds));
        return {
          ...opt,
          selected: isSelected,
          available: isSelected || matching.length > 0,
          runCount: matching.length,
        };
      }
      if (opt.kind === 'stance') {
        const isSelected = selectedStance === opt.id;
        const label = stanceLabelFromKey(opt.id, effVehicleId);
        // Once a stance is selected, other stances are mutually exclusive — gray them out until unselected!
        if (selectedStance && !isSelected) {
          return {
            ...opt,
            label,
            fullName: label,
            selected: false,
            available: false,
            runCount: 0,
          };
        }
        // Available if at least 1 run in pool has this stance AND all currently selectedVehicle + selectedPartIds
        const matching = pool.filter(rec => matchesSelection(rec, selectedVehicle, opt.id, selectedPartIds));
        return {
          ...opt,
          label,
          fullName: label,
          selected: isSelected,
          available: isSelected || matching.length > 0,
          runCount: matching.length,
        };
      } else {
        const isSelected = selectedPartIds.has(opt.id);
        const showTag = index.multiVehicle && !selectedVehicle;
        const label = opt.baseLabel;
        if (isSelected) {
          return {
            ...opt,
            label,
            showVehicleTag: showTag,
            selected: true,
            available: true,
            runCount: compatibleRuns.length,
          };
        }
        // Check if adding this part keeps >= 1 compatible run!
        const nextSet = new Set(selectedPartIds);
        nextSet.add(opt.id);
        const matching = pool.filter(rec => matchesSelection(rec, selectedVehicle, selectedStance, nextSet));
        return {
          ...opt,
          label,
          showVehicleTag: showTag,
          selected: false,
          available: matching.length > 0,
          runCount: matching.length,
        };
      }
    });

    const availCount = options.filter(o => o.available).length;
    return { ...g, options, availCount };
  });

  // Deduplicate compatibleRuns by buildKey (prefer highest tier per unique build) for subset suggestions
  const byBuild = new Map();
  for (const rec of compatibleRuns) {
    const prev = byBuild.get(rec.buildKey);
    if (!prev || rec.presetTier > prev.presetTier) byBuild.set(rec.buildKey, rec);
  }
  const uniqueCompatibleBuilds = Array.from(byBuild.values())
    .sort((a, b) => a.modIds.length - b.modIds.length || (a.run.metrics?.drag_n || 0) - (b.run.metrics?.drag_n || 0));

  return {
    pool,
    compatibleRuns,
    exactRuns,
    uniqueCompatibleBuilds,
    columns,
    speedOptions,
    allSpeedCompatibleCount,
    yawOptions,
    allYawCompatibleCount,
  };
}
