import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import {
  FACET_GROUPS,
  VEHICLE_TYPE_GROUPS,
  classifyVehicleType,
  classifyVehicleMake,
  buildFacetIndex,
  canonicalBuildTitle,
  canonicalRunLabel,
  classifyPartFacet,
  evaluateFacetState,
  getRunModPartIds,
  getRunPartNames,
  normalizeStanceObj,
  presetInfo,
  shortPartName,
  speedLabelFromKey,
  stanceKeyFromConfig,
  stanceLabelFromKey,
  yawLabelFromKey,
} from './faceted.js?v=22';
import { analyzeWeightBalanceClient } from './stability_client.js?v=2';
import { CROSS_FLEET_HIGHLIGHTS, SECTION_INTROS, VEHICLE_GUIDE_NOTES } from './vehicles_guide.js?v=38';

const el = (id) => document.getElementById(id);

const SLICE_DEFS = {
  y: [
    { key: 'y1_driver_outer', label: 'Y1 · Driver Outer' },
    { key: 'y2_driver_quarter', label: 'Y2 · Driver Quarter' },
    { key: 'y3_centerline', label: 'Y3 · Centerline (Y=0)' },
    { key: 'y4_pass_quarter', label: 'Y4 · Pass Quarter' },
    { key: 'y5_pass_outer', label: 'Y5 · Pass Outer' },
  ],
  z: [
    { key: 'z1_roof', label: 'Z1 · Roof / Rack Plane' },
    { key: 'z2_windows', label: 'Z2 · Cab Windows' },
    { key: 'z3_doors', label: 'Z3 · Doors / Bed Rails' },
    { key: 'z4_wheels', label: 'Z4 · Wheels / Underbody' },
  ],
};

const FIELD_META = {
  u_mag: { label: 'Velocity |U|', unit: 'm/s' },
  cp: { label: 'Pressure Cp', unit: 'Cp' },
  noise_db: { label: 'Wind Noise Lw', unit: 'dB' },
};

const state = {
  manifest: null,
  vehicles: [],
  vehiclesById: new Map(),
  activeVehicleId: 'ridgeline_mk2', // used for Tab 2 (Best Mods & Winners)
  allParts: [],
  allPartsById: new Map(),
  allRuns: [],
  allRunsById: new Map(),
  parts: [],
  partsById: new Map(),
  runs: [],
  runsById: new Map(),
  // Faceted Configurator (multi-vehicle!)
  hasUserConfigured: false,
  facetVehicle: null,
  facetMake: null,
  facetStance: null,
  facetPartIds: new Set(),
  facetTier: 'all',
  facetSpeed: 'all',
  facetYaw: 'all',
  facetShowAllMatches: false,
  facetOpenGroups: new Set(),
  // Mega Chart of Doom (Tab 3)
  mega: {
    vehicle: 'all',
    tier: 'all',
    search: '',
    sortCol: 'drag_n',
    sortDir: 'asc',
    // Collapsible column groups (starts compact so zero left-right scrolling!)
    expanded: {
      analysis: false,     // expands Solver, Cells (M), Road & Wheels, Acoustics under Mesh Tier
      drag_detail: false,  // expands Drag (lbf), Cd, CdA, Area, Aero HP under Drag (N)
      forces_noise: false, // expands Lift (N), Cl, Side (N), Cs, Noise (dB)
    },
    // Individual collapsible mod/stance columns (all false => compact "Build / Mods" summary col!)
    openModCols: {
      stance: false,
      covers: false,
      bed_racks: false,
      roof_racks: false,
      cargo_tents: false,
      exterior_hitch: false,
    },
  },
  // Active Run Inspection (Slices + 3D + W&B)
  activeRunId: null,
  boxSliceSel: {
    y_u_mag: 'y3_centerline',
    z_u_mag: 'z1_roof',
    y_cp: 'y3_centerline',
    z_cp: 'z1_roof',
    y_noise_db: 'y3_centerline',
    z_noise_db: 'z1_roof',
  },
  // Lightbox
  lightboxItems: [],
  lightboxIndex: 0,
  lbSlice: { active: false, runId: null, group: 'y', key: 'y3_centerline', field: 'u_mag' },
  // Lazy per-run detail cache (scales to 3,000+ runs!)
  detailCache: new Map(),
  // W&B
  wbRunId: null,
  wbWeightOverrides: {},
};

function isFactoryAirDamPart(part) {
  return /front chin air dam/i.test(part?.name || '');
}

/**
 * Find the true calm (0° yaw) stock baseline for a vehicle at a given speed (default 70 mph).
 * NEVER falls back to yawed, wrong-speed, or lifted/modded runs (prevents bogus 200 MPG bugs!).
 */
function findStockBaselineForVehicle(vid, preset, allRuns = state.allRuns, partsById = state.allPartsById, targetSpeedMph = 70) {
  const candidates = [];
  for (const r of allRuns || []) {
    if ((r.vehicle_id || 'ridgeline_mk2') !== vid) continue;
    if (r.metrics?.drag_n == null) continue;
    const spd = Math.round(parseFloat(r.config?.speed_mph ?? 70) || 70);
    const yaw = Math.abs(parseFloat(r.config?.yaw_deg ?? 0) || 0);
    if (spd !== targetSpeedMph || yaw >= 0.5) continue;
    if (stanceKeyFromConfig(r.config) !== 'stock') continue;
    const modIds = getRunModPartIds(r, partsById);
    const nonAirDamMods = modIds.filter(id => !isFactoryAirDamPart(partsById.get(id)));
    if (nonAirDamMods.length > 0) continue;
    // On Tacoma, factory stock has the OEM Front Chin Air Dam installed (priority 0); 0-mod air-dam-removed is priority 1
    const isFactoryStock = vid === 'tacoma_2024' ? (modIds.length === 1) : (modIds.length === 0);
    const tierMatch = r.preset === preset ? 0 : (r.preset === 'eng_aero' ? 1 : (r.preset === 'quick_aero' ? 2 : 3));
    candidates.push({ run: r, factoryRank: isFactoryStock ? 0 : 1, tierMatch });
  }
  if (!candidates.length) return null;
  candidates.sort((a, b) => a.factoryRank - b.factoryRank || a.tierMatch - b.tierMatch);
  return candidates[0].run;
}

/**
 * Compute honest Est. Highway MPG (70 mph) & ΔDrag vs the vehicle's true same-speed 0° stock baseline,
 * plus explicit human-readable reasons whenever a metric is not applicable or its baseline hasn't run yet.
 */
function computeAeroMpgDelta(run, partsById = state.allPartsById, customRefMpg = null) {
  const vid = run.vehicle_id || 'ridgeline_mk2';
  const vspec = vehicleSpecFor(vid);
  const m = run.metrics || {};
  const refMpg = customRefMpg != null ? Number(customRefMpg) : Number(vspec.ref_mpg || 21.0);
  const refGal100 = 100.0 / refMpg;
  const speedMph = Math.round(parseFloat(run.config?.speed_mph ?? 70) || 70);
  const yawDeg = parseFloat(run.config?.yaw_deg ?? 0) || 0;
  const yawTxt = `${yawDeg > 0 ? '+' : ''}${Math.round(yawDeg)}°`;

  // Match same-speed 0° stock for ΔDrag (so 20 mph runs compare against 20 mph stock!)
  const sameSpeedBase = findStockBaselineForVehicle(vid, run.preset, state.allRuns, partsById, speedMph);
  let deltaDragN = null;
  let deltaDragPct = null;
  let dragDeltaReason = '';
  if (m.drag_n == null) {
    dragDeltaReason = 'Not run';
  } else if (!sameSpeedBase || sameSpeedBase.metrics?.drag_n == null) {
    dragDeltaReason = `Base ${speedMph}mph not run`;
  } else {
    const isSelf = sameSpeedBase.id === run.id;
    deltaDragN = isSelf ? 0 : (m.drag_n - sameSpeedBase.metrics.drag_n);
    deltaDragPct = sameSpeedBase.metrics.drag_n ? (100.0 * deltaDragN / sameSpeedBase.metrics.drag_n) : 0;
  }

  // Est. Highway MPG applies strictly to 70 mph driving conditions (|yaw| <= 45°) with a completed 70 mph 0° stock baseline
  let estMpg = null;
  let deltaMpg = null;
  let mpgReason = '';
  const base70 = speedMph === 70 ? sameSpeedBase : findStockBaselineForVehicle(vid, run.preset, state.allRuns, partsById, 70);
  if (speedMph !== 70) {
    mpgReason = `N/A (${speedMph} mph)`;
  } else if (Math.abs(yawDeg) > 45.5) {
    mpgReason = `N/A (${yawTxt} yaw)`;
  } else if (!base70 || base70.metrics?.aero_gal_per_100mi == null) {
    mpgReason = 'Base not run';
  } else if (m.aero_gal_per_100mi == null) {
    mpgReason = 'Not run';
  } else if (base70.id === run.id) {
    estMpg = refMpg;
    deltaMpg = 0;
  } else {
    const totalGal100 = refGal100 + (m.aero_gal_per_100mi - base70.metrics.aero_gal_per_100mi);
    if (totalGal100 > 1.5) {
      estMpg = 100.0 / totalGal100;
      deltaMpg = estMpg - refMpg;
    } else {
      mpgReason = 'Out of range';
    }
  }
  return { baseRun: sameSpeedBase, estMpg, deltaMpg, deltaDragN, deltaDragPct, mpgReason, dragDeltaReason };
}

function vehicleSpecFor(vid) {
  return state.vehiclesById.get(vid)
    || state.manifest?.vehicle_defaults
    || { id: 'ridgeline_mk2', name: '2020 Honda Ridgeline AWD (Mk2)', short_name: '2020 Honda Ridgeline', curb_weight_lbs: 4480, ref_mpg: 21.0 };
}

async function ensureRunDetail(runId) {
  const run = state.allRunsById.get(runId);
  if (!run) return null;
  if (run._detailLoaded) return run;
  if (state.detailCache.has(runId)) {
    const d = state.detailCache.get(runId);
    Object.assign(run, { slices: d.slices, audio: d.audio, _detailLoaded: true });
    run.metrics = { ...run.metrics, part_breakdown: d.part_breakdown, acoustics: d.acoustics };
    return run;
  }
  const res = await fetch(`./data/runs/${runId}/detail.json`);
  if (res.ok) {
    const d = await res.json();
    state.detailCache.set(runId, d);
    run.slices = d.slices || {};
    run.audio = d.audio || {};
    run.metrics = {
      ...run.metrics,
      part_breakdown: d.part_breakdown || [],
      acoustics: d.acoustics || run.metrics?.acoustics || {},
    };
    run._detailLoaded = true;
  }
  return run;
}

let _lastTrackedVirtualUrl = '';
function trackBoxfishEvent(eventName, payload = {}) {
  try {
    if (typeof window !== 'undefined' && window.umami && typeof window.umami.track === 'function') {
      window.umami.track(eventName, payload);
    }
  } catch (_) {}
}

function trackBoxfishPageview(virtualPath, virtualTitle) {
  try {
    if (!virtualPath || virtualPath === _lastTrackedVirtualUrl) return;
    _lastTrackedVirtualUrl = virtualPath;
    const send = () => {
      try {
        if (typeof window !== 'undefined' && window.umami && typeof window.umami.track === 'function') {
          window.umami.track(props => ({
            ...props,
            url: virtualPath,
            title: virtualTitle || document.title,
          }));
          return true;
        }
      } catch (_) {}
      return false;
    };
    if (!send()) {
      // If deferred /u/script.js hasn't finished initializing yet, retry once shortly
      setTimeout(send, 1200);
    }
  } catch (_) {}
}

function openRunInSlices(runId) {
  if (!runId || !state.allRunsById.has(runId)) return;
  const r = state.allRunsById.get(runId);
  state.activeRunId = runId;
  state.wbRunId = runId;
  state.wbWeightOverrides = {};
  trackBoxfishEvent('boxfish_select_run', {
    run_id: runId,
    vehicle: r?.vehicle_id || 'ridgeline_mk2',
    tier: r?.preset || 'quick_aero',
  });
  switchTab('results');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ---------- Interactive 3D Viewer State ----------
const v3d = {
  initialized: false,
  active: false,
  runId: null,
  runName: '',
  scene: null,
  camera: null,
  renderer: null,
  controls: null,
  meshGroup: null,
  streamGroup: null,
  wakeGroup: null,
  hotspotGroup: null,
  lastBounds: null,
  renderSeq: 0,
  packCache: new Map(),   // runId -> { hdr, buf }
  streamCache: new Map(), // runId -> streamlines json
};

function switchTab(tabName, updateHash = true) {
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tabName));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === `tab-${tabName}`));
  if (tabName === 'results' && state.activeRunId) selectResultRun(state.activeRunId);
  if (tabName === 'stability') refreshStabilityUI();
  if (tabName === 'winners') renderWinnersTab();
  if (tabName === 'megachart') renderMegaChart();
  if (tabName === 'vehicles') renderVehiclesGuideTab();
  if (updateHash && window.history?.replaceState) {
    let h = '';
    let vUrl = '/boxfish/app/';
    let vTitle = 'Boxfish — Build Configurator · TripoFisch';
    if (tabName === 'megachart') {
      h = '#megachart';
      vUrl = '/boxfish/app/megachart';
      vTitle = 'Boxfish — Mega Chart of Doom · TripoFisch';
    } else if (tabName === 'vehicles') {
      h = '#vehicles';
      vUrl = '/boxfish/app/vehicles';
      vTitle = 'Boxfish — The Vehicles & What We Learned · TripoFisch';
    } else if (tabName === 'winners') {
      h = '#winners';
      vUrl = '/boxfish/app/winners';
      vTitle = 'Boxfish — Best Mods & Winners · TripoFisch';
    } else if (tabName === 'about') {
      h = '#methodology';
      vUrl = '/boxfish/app/methodology';
      vTitle = 'Boxfish — CFD Methodology · TripoFisch';
    } else if (tabName === 'results' && state.activeRunId) {
      h = `#run=${encodeURIComponent(state.activeRunId)}`;
      vUrl = `/boxfish/app/run/${encodeURIComponent(state.activeRunId)}`;
      const rr = state.allRunsById.get(state.activeRunId);
      vTitle = rr?.name ? `Boxfish CFD — ${rr.name}` : `Boxfish Run ${state.activeRunId}`;
    } else if (tabName === 'stability' && state.wbRunId) {
      h = `#wb=${encodeURIComponent(state.wbRunId)}`;
      vUrl = `/boxfish/app/weight-balance/${encodeURIComponent(state.wbRunId)}`;
      vTitle = `Boxfish Weight & Balance — ${state.wbRunId}`;
    }
    const nextUrl = window.location.pathname + window.location.search + h;
    if (window.location.hash !== h) window.history.replaceState(null, '', nextUrl);
    trackBoxfishPageview(vUrl, vTitle);
    trackBoxfishEvent('boxfish_tab', { tab: tabName });
  }
  setTimeout(() => window.dispatchEvent(new Event('resize')), 40);
}

function buildTruckWindCompassSvg(yawOptions, activeYawKey) {
  const cx = 130, cy = 130;
  const ringR = 80;
  const pillR = 108;
  const pt = (deg, r) => {
    const rad = (deg - 90) * Math.PI / 180;
    return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
  };

  // Compute non-overlapping visual label angles around the perimeter (exact arrows remain at true deg!)
  const items = (yawOptions || []).map(y => {
    let deg = Number(y.yawDeg) || 0;
    if (deg <= -180) deg += 360;
    if (deg > 180) deg -= 360;
    return { ...y, trueDeg: deg, dispDeg: deg };
  });
  const minSep = 25;
  for (let iter = 0; iter < 18; iter++) {
    for (let i = 0; i < items.length; i++) {
      for (let j = i + 1; j < items.length; j++) {
        let diff = items[j].dispDeg - items[i].dispDeg;
        while (diff > 180) diff -= 360;
        while (diff < -180) diff += 360;
        if (Math.abs(diff) < minSep) {
          const push = (minSep - Math.abs(diff)) * 0.52;
          const dir = diff === 0 ? (items[j].trueDeg >= items[i].trueDeg ? 1 : -1) : Math.sign(diff);
          // Keep 0° and 180° anchored close to cardinal poles when possible
          const wi = (Math.abs(items[i].trueDeg) < 0.5 || Math.abs(Math.abs(items[i].trueDeg) - 180) < 0.5) ? 0.15 : 1.0;
          const wj = (Math.abs(items[j].trueDeg) < 0.5 || Math.abs(Math.abs(items[j].trueDeg) - 180) < 0.5) ? 0.15 : 1.0;
          const wSum = wi + wj;
          items[i].dispDeg -= dir * push * (wi / wSum);
          items[j].dispDeg += dir * push * (wj / wSum);
        }
      }
    }
  }

  // Compass ticks every 15°, bold ticks every 45°
  const ticks = [];
  for (let a = 0; a < 360; a += 15) {
    const major = a % 45 === 0;
    const [x1, y1] = pt(a, ringR - (major ? 6 : 3));
    const [x2, y2] = pt(a, ringR);
    ticks.push(`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${major ? 'rgba(148,163,184,0.45)' : 'rgba(148,163,184,0.18)'}" stroke-width="${major ? 1.3 : 0.8}" />`);
  }

  // Active airflow streamlines sweeping across the truck along the selected bearing
  let flowLines = '';
  const activeItem = items.find(i => i.selected);
  if (activeItem) {
    const deg = activeItem.trueDeg;
    const rad = (deg - 90) * Math.PI / 180;
    // Wind blows FROM bearing `deg` TOWARD center (direction vector = -cos, -sin)
    const vx = -Math.cos(rad), vy = -Math.sin(rad);
    const px = -vy, py = vx; // perpendicular offset vector
    const col = activeItem.isYawed ? '#f59e0b' : '#38bdf8';
    flowLines = [-24, 0, 24].map(off => {
      const sx = cx - vx * 72 + px * off;
      const sy = cy - vy * 72 + py * off;
      const ex = cx + vx * 62 + px * off;
      const ey = cy + vy * 62 + py * off;
      const ax = cx + vx * 48 + px * off;
      const ay = cy + vy * 48 + py * off;
      return `
        <line x1="${sx.toFixed(1)}" y1="${sy.toFixed(1)}" x2="${ex.toFixed(1)}" y2="${ey.toFixed(1)}"
              stroke="${col}" stroke-opacity="0.34" stroke-width="1.6" stroke-dasharray="4 4" />
        <polygon points="${ex.toFixed(1)},${ey.toFixed(1)} ${(ax + px * 3.5).toFixed(1)},${(ay + py * 3.5).toFixed(1)} ${(ax - px * 3.5).toFixed(1)},${(ay - py * 3.5).toFixed(1)}"
                 fill="${col}" fill-opacity="0.6" />
      `;
    }).join('');
  }

  // Clickable bearing nodes & inward arrows
  const nodesHtml = items.map(it => {
    const [tx, ty] = pt(it.trueDeg, ringR);
    const [ax1, ay1] = pt(it.trueDeg, ringR - 4);
    const [ax2, ay2] = pt(it.trueDeg, 56);
    const rad = (it.trueDeg - 90) * Math.PI / 180;
    const ux = -Math.cos(rad), uy = -Math.sin(rad); // inward unit vector
    const px = -uy, py = ux;
    const tipX = ax2, tipY = ay2;
    const b1x = ax2 - ux * 6.5 + px * 3.4, b1y = ay2 - uy * 6.5 + py * 3.4;
    const b2x = ax2 - ux * 6.5 - px * 3.4, b2y = ay2 - uy * 6.5 - py * 3.4;

    const [bx, by] = pt(it.dispDeg, pillR);
    const shortTxt = Math.abs(it.trueDeg) < 0.05
      ? '0°'
      : (Math.abs(Math.abs(it.trueDeg) - 180) < 0.5 ? '180°' : `${it.trueDeg > 0 ? '+' : ''}${Number.isInteger(it.trueDeg) ? it.trueDeg : it.trueDeg.toFixed(1)}°`);
    const pillW = shortTxt.length >= 4 ? 36 : (shortTxt.length === 3 ? 31 : 24);
    const cls = `wc-node${it.selected ? ' active' : ''}${!it.available ? ' disabled' : ''}${!it.isYawed ? ' is-calm' : ''}`;
    const tipTitle = it.available
      ? `${it.label} — ${it.runCount} compatible run${it.runCount === 1 ? '' : 's'} (click to ${it.selected ? 'clear' : 'filter'})`
      : `${it.label} — not tested for current build/speed`;

    return `
      <g class="${cls}" ${it.available ? `data-yaw="${it.id}"` : ''} role="button" tabindex="${it.available ? 0 : -1}">
        <title>${tipTitle}</title>
        <line x1="${bx.toFixed(1)}" y1="${by.toFixed(1)}" x2="${tx.toFixed(1)}" y2="${ty.toFixed(1)}"
              stroke="${it.selected ? (it.isYawed ? '#f59e0b' : '#38bdf8') : 'rgba(148,163,184,0.32)'}" stroke-width="${it.selected ? 1.5 : 0.9}" />
        <line class="wc-arrow" x1="${ax1.toFixed(1)}" y1="${ay1.toFixed(1)}" x2="${ax2.toFixed(1)}" y2="${ay2.toFixed(1)}"
              stroke="${it.available ? (it.isYawed ? '#fbbf24' : '#38bdf8') : '#475569'}" stroke-width="${it.selected ? 2.4 : 1.7}" stroke-linecap="round" />
        <polygon class="wc-arrow" points="${tipX.toFixed(1)},${tipY.toFixed(1)} ${b1x.toFixed(1)},${b1y.toFixed(1)} ${b2x.toFixed(1)},${b2y.toFixed(1)}"
                 fill="${it.available ? (it.isYawed ? '#fbbf24' : '#38bdf8') : '#475569'}" />
        <rect class="wc-pill-bg" x="${(bx - pillW / 2).toFixed(1)}" y="${(by - 10).toFixed(1)}" width="${pillW}" height="20" rx="10"
              fill="#111a2e" stroke="${it.available ? 'rgba(148,163,184,0.55)' : 'rgba(71,85,105,0.35)'}" stroke-width="1.1" />
        <text class="wc-pill-txt" x="${bx.toFixed(1)}" y="${(by + 3.6).toFixed(1)}" text-anchor="middle"
              font-size="10.2" font-weight="700" fill="${it.available ? '#f1f5f9' : '#64748b'}">${shortTxt}</text>
      </g>
    `;
  }).join('');

  return `
    <svg class="wind-compass-svg" viewBox="0 0 260 260" aria-label="Interactive Truck Wind Bearing Compass">
      <!-- Outer & inner compass rings -->
      <circle cx="${cx}" cy="${cy}" r="${ringR}" fill="rgba(15,23,42,0.72)" stroke="rgba(148,163,184,0.28)" stroke-width="1.2" />
      <circle cx="${cx}" cy="${cy}" r="50" fill="none" stroke="rgba(148,163,184,0.12)" stroke-width="1" stroke-dasharray="3 3" />
      ${ticks.join('')}

      <!-- Cardinal labels (DRV left / PASS right / HEAD top / TAIL bottom) -->
      <text x="${cx}" y="63" text-anchor="middle" font-size="7.5" font-weight="800" fill="#64748b" letter-spacing="0.6">NOSE · 0°</text>
      <text x="${cx}" y="203" text-anchor="middle" font-size="7.5" font-weight="700" fill="#475569" letter-spacing="0.5">TAIL · 180°</text>
      <text x="61" y="${cy + 3}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#475569">DRV</text>
      <text x="199" y="${cy + 3}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#475569">PASS</text>

      <!-- Active wind streamlines -->
      ${flowLines}

      <!-- Top-Down Honda Ridgeline Vector Silhouette (Nose UP = 0°) -->
      <g transform="translate(${cx},${cy})">
        <!-- 4 Tires -->
        <rect x="-20" y="-29" width="4" height="13" rx="1.5" fill="#1e293b" stroke="#475569" stroke-width="0.8" />
        <rect x="16" y="-29" width="4" height="13" rx="1.5" fill="#1e293b" stroke="#475569" stroke-width="0.8" />
        <rect x="-20" y="15" width="4" height="13" rx="1.5" fill="#1e293b" stroke="#475569" stroke-width="0.8" />
        <rect x="16" y="15" width="4" height="13" rx="1.5" fill="#1e293b" stroke="#475569" stroke-width="0.8" />
        <!-- Side Mirrors -->
        <rect x="-22" y="-14" width="5" height="3.2" rx="1.2" fill="#94a3b8" />
        <rect x="17" y="-14" width="5" height="3.2" rx="1.2" fill="#94a3b8" />
        <!-- Main Truck Body -->
        <path d="M -14,-39 Q 0,-43 14,-39 L 17,-33 L 17,36 Q 17,40 13,40 L -13,40 Q -17,40 -17,36 L -17,-33 Z"
              fill="#334155" stroke="#94a3b8" stroke-width="1.2" />
        <!-- Hood Lines -->
        <path d="M -11,-36 L -9,-21 M 11,-36 L 9,-21" stroke="#64748b" stroke-width="0.8" opacity="0.7" />
        <!-- Windshield -->
        <path d="M -13,-20 L 13,-20 L 11,-10 L -11,-10 Z" fill="#0ea5e9" fill-opacity="0.32" stroke="#7dd3fc" stroke-width="0.9" />
        <!-- Cab Roof + Sunroof -->
        <rect x="-11" y="-10" width="22" height="18" rx="2" fill="#475569" stroke="#94a3b8" stroke-width="0.7" />
        <rect x="-7" y="-7" width="14" height="7" rx="1.5" fill="#0f172a" stroke="#64748b" stroke-width="0.6" />
        <!-- Pickup Bed -->
        <rect x="-13" y="10" width="26" height="27" rx="1.5" fill="#1e293b" stroke="#64748b" stroke-width="0.8" />
        <!-- Headlights -->
        <rect x="-13" y="-39.5" width="5" height="2" rx="1" fill="#e0f2fe" opacity="0.85" />
        <rect x="8" y="-39.5" width="5" height="2" rx="1" fill="#e0f2fe" opacity="0.85" />
      </g>

      <!-- Clickable Wind-Bearing Nodes -->
      ${nodesHtml}
    </svg>
  `;
}

function activeVehicleSpec() {
  return vehicleSpecFor(state.activeVehicleId);
}

function renderVehicleSwitcher() {
  const hosts = document.querySelectorAll('.vehicle-switcher');
  if (!hosts.length) return;
  const vehicles = state.vehicles || [];
  const markup = vehicles.map(v => {
    const cnt = (state.allRuns || []).filter(r => (r.vehicle_id || 'ridgeline_mk2') === v.id).length;
    const isAct = v.id === state.activeVehicleId;
    return `
      <button type="button" class="veh-pill${isAct ? ' active' : ''}" data-vid="${v.id}" title="${v.subtitle || v.name}">
        <span>${v.short_name || v.name}</span>
        <span class="veh-pill-cnt">${cnt > 0 ? cnt : 'Queue'}</span>
      </button>
    `;
  }).join('');

  hosts.forEach(host => {
    if (vehicles.length <= 1) {
      host.classList.add('hidden');
      return;
    }
    host.classList.remove('hidden');
    host.innerHTML = markup;
    host.querySelectorAll('.veh-pill').forEach(btn => {
      btn.addEventListener('click', () => {
        if (btn.dataset.vid !== state.activeVehicleId) {
          selectWinnersVehicle(btn.dataset.vid);
        }
      });
    });
  });
}

function selectWinnersVehicle(vid) {
  state.activeVehicleId = vid;
  const spec = activeVehicleSpec();
  state.parts = (state.allParts || []).filter(p => (p.vehicle_id || 'ridgeline_mk2') === vid);
  state.partsById = new Map(state.parts.map(p => [p.id, p]));
  state.runs = (state.allRuns || []).filter(r => (r.vehicle_id || 'ridgeline_mk2') === vid);
  state.runsById = new Map(state.runs.map(r => [r.id, r]));

  const shortVeh = spec.short_name || spec.name;
  if (el('winners-heading')) el('winners-heading').textContent = `1. Best & Worst Single Mods Done to a Stock ${shortVeh} (70 mph)`;
  if (el('winners-ref-mpg') && spec.ref_mpg) el('winners-ref-mpg').value = Number(spec.ref_mpg).toFixed(1);

  renderVehicleSwitcher();
  renderWinnersTab();
}

function updateFacetConfiguredFlag() {
  state.hasUserConfigured = Boolean(
    state.facetVehicle || state.facetMake || state.facetStance || state.facetPartIds.size > 0
    || state.facetTier !== 'all' || state.facetSpeed !== 'all' || state.facetYaw !== 'all'
  );
}

function renderFacetConfigurator() {
  const grid = el('facet-columns-grid');
  const activeStrip = el('facet-active-strip');
  const matchBanner = el('facet-match-banner');
  if (!grid || !activeStrip || !matchBanner) return;

  const index = buildFacetIndex(state.allRuns, state.allParts, state.vehicles);
  const evalState = evaluateFacetState(index, {
    selectedVehicle: state.facetVehicle,
    selectedMake: state.facetMake,
    selectedStance: state.facetStance,
    selectedPartIds: state.facetPartIds,
    tierFilter: state.facetTier,
    speedFilter: state.facetSpeed,
    yawFilter: state.facetYaw,
  });

  document.querySelectorAll('#facet-tier-pills .facet-tier-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.tier === state.facetTier);
  });

  // Dynamic Speed + Crosswind Yaw Faceted Filter Rows
  const windBar = el('facet-wind-bar');
  if (windBar) {
    const allSpeedBtn = `
      <button type="button" class="facet-wind-btn is-all${state.facetSpeed === 'all' ? ' active' : ''}" data-speed="all">
        <span>All Speeds</span>
        <span class="facet-wind-cnt">${evalState.allSpeedCompatibleCount}</span>
      </button>
    `;
    const speedBtns = (evalState.speedOptions || []).map(s => `
      <button type="button"
        class="facet-wind-btn speed-btn${s.selected ? ' active' : ''}${!s.available ? ' disabled' : ''}"
        data-speed="${s.id}"
        title="${s.available ? `${s.runCount} compatible run${s.runCount === 1 ? '' : 's'} at ${s.label}` : `Not tested at ${s.label} for current selection`}"
        ${!s.available ? 'disabled' : ''}>
        <span>${s.label}</span>
        <span class="facet-wind-cnt">${s.available ? s.runCount : '—'}</span>
      </button>
    `).join('');

    const allYawBtn = `
      <button type="button" class="facet-wind-btn is-all${state.facetYaw === 'all' ? ' active' : ''}" data-yaw="all">
        <span>All Yaw</span>
        <span class="facet-wind-cnt">${evalState.allYawCompatibleCount}</span>
      </button>
    `;
    const yawBtns = (evalState.yawOptions || []).map(y => `
      <button type="button"
        class="facet-wind-btn${y.selected ? ' active' : ''}${!y.available ? ' disabled' : ''}"
        data-yaw="${y.id}"
        title="${y.available ? `${y.runCount} compatible run${y.runCount === 1 ? '' : 's'} at ${y.label}` : `Not tested at ${y.label} for current selection`}"
        ${!y.available ? 'disabled' : ''}>
        <span>${y.isYawed ? '🌬 ' : ''}${y.label}</span>
        <span class="facet-wind-cnt">${y.available ? y.runCount : '—'}</span>
      </button>
    `).join('');

    const activeYawOpt = (evalState.yawOptions || []).find(y => y.selected);
    const activeReadout = activeYawOpt
      ? `<span class="wind-active-readout">🌬 ${activeYawOpt.label} (${activeYawOpt.runCount} run${activeYawOpt.runCount === 1 ? '' : 's'})</span>`
      : `<span class="wind-active-readout is-all">Showing All Wind Bearings (${evalState.allYawCompatibleCount})</span>`;

    windBar.innerHTML = `
      <div class="wind-compass-wrap">
        ${buildTruckWindCompassSvg(evalState.yawOptions, state.facetYaw)}
      </div>
      <div class="wind-controls-col">
        <div class="wind-ctrl-block">
          <div class="wind-ctrl-head">
            <span class="facet-wind-label">⚡ Road / Tunnel Speed</span>
          </div>
          <div class="facet-wind-row">${allSpeedBtn}${speedBtns}</div>
        </div>
        <div class="wind-ctrl-block">
          <div class="wind-ctrl-head">
            <span class="facet-wind-label">🌬 Wind Bearing (Yaw)</span>
            ${activeReadout}
          </div>
          <div class="facet-wind-row">${allYawBtn}${yawBtns}</div>
          <div class="hint" style="margin-top:2px;">Click any bearing arrow around the truck (or pill) to filter · +Yaw hits Passenger side, −Yaw hits Driver side · Click again to clear</div>
        </div>
      </div>
    `;
    windBar.querySelectorAll('[data-speed]:not(:disabled)').forEach(btn => {
      btn.addEventListener('click', () => {
        const next = btn.dataset.speed;
        state.facetSpeed = (next !== 'all' && state.facetSpeed === next) ? 'all' : next;
        state.facetShowAllMatches = false;
        updateFacetConfiguredFlag();
        renderFacetConfigurator();
      });
    });
    windBar.querySelectorAll('[data-yaw]:not(:disabled):not(.disabled)').forEach(btn => {
      btn.addEventListener('click', () => {
        const next = btn.dataset.yaw;
        state.facetYaw = (next !== 'all' && state.facetYaw === next) ? 'all' : next;
        state.facetShowAllMatches = false;
        updateFacetConfiguredFlag();
        renderFacetConfigurator();
      });
    });
  }

  // Breadcrumb strip
  const crumbs = [];
  if (state.facetMake) {
    crumbs.push(`<button type="button" class="facet-crumb" data-remove-make="1">🏭 ${state.facetMake} <span>×</span></button>`);
  }
  if (state.facetVehicle) {
    const vspec = vehicleSpecFor(state.facetVehicle);
    crumbs.push(`<button type="button" class="facet-crumb" data-remove-vehicle="1">🚗 ${vspec.short_name || vspec.name} <span>×</span></button>`);
  }
  if (state.facetSpeed !== 'all') {
    crumbs.push(`<button type="button" class="facet-crumb speed-crumb" data-remove-speed="1">⚡ ${speedLabelFromKey(state.facetSpeed)} <span>×</span></button>`);
  }
  if (state.facetYaw !== 'all') {
    crumbs.push(`<button type="button" class="facet-crumb wind-crumb" data-remove-yaw="1">🌬 ${yawLabelFromKey(state.facetYaw)} <span>×</span></button>`);
  }
  if (state.facetStance) {
    crumbs.push(`<button type="button" class="facet-crumb" data-remove-stance="1">${stanceLabelFromKey(state.facetStance, state.facetVehicle)} <span>×</span></button>`);
  }
  for (const pid of state.facetPartIds) {
    const p = state.allPartsById.get(pid);
    crumbs.push(`<button type="button" class="facet-crumb" data-remove-part="${pid}">${shortPartName(p?.name || pid)} <span>×</span></button>`);
  }
  if (!state.hasUserConfigured) {
    crumbs.push(`<span class="hint">Nothing selected yet — click a vehicle, stance, accessory, speed, or wind angle below</span>`);
  } else {
    crumbs.push(`<span class="hint">${evalState.compatibleRuns.length} matching run${evalState.compatibleRuns.length === 1 ? '' : 's'}</span>`);
  }
  activeStrip.innerHTML = crumbs.join('');

  activeStrip.querySelectorAll('[data-remove-make]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetMake = null;
      state.facetShowAllMatches = false;
      updateFacetConfiguredFlag();
      renderFacetConfigurator();
    });
  });
  activeStrip.querySelectorAll('[data-remove-vehicle]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetVehicle = null;
      state.facetShowAllMatches = false;
      updateFacetConfiguredFlag();
      renderFacetConfigurator();
    });
  });
  activeStrip.querySelectorAll('[data-remove-speed]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetSpeed = 'all';
      state.facetShowAllMatches = false;
      updateFacetConfiguredFlag();
      renderFacetConfigurator();
    });
  });
  activeStrip.querySelectorAll('[data-remove-yaw]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetYaw = 'all';
      state.facetShowAllMatches = false;
      updateFacetConfiguredFlag();
      renderFacetConfigurator();
    });
  });
  activeStrip.querySelectorAll('[data-remove-stance]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetStance = null;
      state.facetShowAllMatches = false;
      updateFacetConfiguredFlag();
      renderFacetConfigurator();
    });
  });
  activeStrip.querySelectorAll('[data-remove-part]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetPartIds.delete(btn.dataset.removePart);
      state.facetShowAllMatches = false;
      updateFacetConfiguredFlag();
      renderFacetConfigurator();
    });
  });

  // RIGHT PANEL: Selected & Matching Runs (NO car picture, NO compare — pure "you select - it goes"!)
  if (!state.hasUserConfigured) {
    matchBanner.innerHTML = `
      <div class="selected-panel-card is-empty">
        <div class="selected-panel-head">
          <h3>Selected Runs</h3>
          <span class="badge">Empty</span>
        </div>
        <div class="selected-empty-body">
          <div style="font-size:13.5px;font-weight:700;color:#94a3b8;">Nothing Selected Yet</div>
          <div class="hint" style="max-width:290px;line-height:1.5;">
            Pick a <strong>Vehicle</strong>, <strong>Stance</strong>, <strong>Accessory</strong>, <strong>Speed</strong>, or <strong>Wind Angle</strong> on the left to see matching wind-tunnel runs here.
          </div>
          <button type="button" class="btn-secondary btn-unlit" style="width:100%;margin-top:6px;" disabled>Select This →</button>
        </div>
      </div>
    `;
  } else if (evalState.compatibleRuns.length > 0) {
    const exactIdSet = new Set(evalState.exactRuns.map(r => r.id));
    // Sort matching runs: Exact matches first, then fewest extra mods, then 70 mph 0° calm, then highest tier, then lowest drag
    const sortedMatches = [...evalState.compatibleRuns].sort((a, b) => {
      const aEx = exactIdSet.has(a.id) ? 0 : 1;
      const bEx = exactIdSet.has(b.id) ? 0 : 1;
      if (aEx !== bEx) return aEx - bEx;
      if (a.modIds.length !== b.modIds.length) return a.modIds.length - b.modIds.length;
      const a70 = a.speedMph === 70 ? 0 : 1;
      const b70 = b.speedMph === 70 ? 0 : 1;
      if (a70 !== b70) return a70 - b70;
      const aCalm = Math.abs(a.yawDeg) < 0.5 ? 0 : 1;
      const bCalm = Math.abs(b.yawDeg) < 0.5 ? 0 : 1;
      if (aCalm !== bCalm) return aCalm - bCalm;
      if (Math.abs(a.yawDeg) !== Math.abs(b.yawDeg)) return Math.abs(a.yawDeg) - Math.abs(b.yawDeg);
      if (a.presetTier !== b.presetTier) return b.presetTier - a.presetTier;
      return (a.run.metrics?.drag_n ?? 1e9) - (b.run.metrics?.drag_n ?? 1e9);
    });

    const maxVisible = state.facetShowAllMatches ? sortedMatches.length : 30;
    const shown = sortedMatches.slice(0, maxVisible);
    const hiddenCnt = sortedMatches.length - shown.length;

    const cardsHtml = shown.map(rec => {
      const m = rec.run.metrics || {};
      const pi = presetInfo(rec.preset);
      const isExact = exactIdSet.has(rec.id);
      const { estMpg } = computeAeroMpgDelta(rec.run, state.allPartsById);
      const estMpgTxt = estMpg != null ? `<span>Est. <strong>${estMpg.toFixed(1)} MPG</strong></span>` : '';
      const isYawed = Math.abs(rec.yawDeg) >= 0.5;
      const yawTxt = isYawed ? `${rec.yawDeg > 0 ? '+' : ''}${rec.yawDeg}°` : '0°';
      const windBadge = `<span class="badge${isYawed ? ' badge-warn' : ''}">${rec.speedMph} mph · ${yawTxt}</span>`;

      return `
        <div class="selected-run-item${isExact ? ' is-exact' : ''}">
          <div class="selected-run-badges">
            ${isExact ? '<span class="badge badge-cyan">EXACT</span>' : ''}
            <span class="badge">${rec.vehicleLabel}</span>
            <span class="tier-badge ${pi.cls}">${pi.short}</span>
            ${windBadge}
          </div>
          <div class="selected-run-title">${rec.title}</div>
          <div class="selected-run-stats">
            <span>Drag <strong>${m.drag_n != null ? `${m.drag_n.toFixed(1)} N` : '—'}</strong></span>
            ${estMpgTxt}
            <span>Cd <strong>${m.cd != null ? m.cd.toFixed(3) : '—'}</strong></span>
            ${m.cell_count ? `<span>${(m.cell_count / 1e6).toFixed(1)}M cells</span>` : ''}
          </div>
          <button type="button" class="btn-select-run" data-go-run="${rec.id}">Select This →</button>
        </div>
      `;
    }).join('');

    matchBanner.innerHTML = `
      <div class="selected-panel-card">
        <div class="selected-panel-head">
          <h3>Matching Runs</h3>
          <span class="badge badge-cyan">${sortedMatches.length} Run${sortedMatches.length === 1 ? '' : 's'}</span>
        </div>
        <div class="hint" style="margin-top:-4px;">Click <strong>Select This →</strong> on any run to open its slices, 3D streamers &amp; W&amp;B</div>
        <div class="selected-run-list">
          ${cardsHtml}
          ${hiddenCnt > 0 ? `<button type="button" class="btn-secondary" id="btn-show-all-matches">Show all ${sortedMatches.length} matching runs (+${hiddenCnt} more)</button>` : ''}
        </div>
      </div>
    `;

    matchBanner.querySelectorAll('[data-go-run]').forEach(btn => {
      btn.addEventListener('click', () => openRunInSlices(btn.dataset.goRun));
    });
    el('btn-show-all-matches')?.addEventListener('click', () => {
      state.facetShowAllMatches = true;
      renderFacetConfigurator();
    });
  } else {
    matchBanner.innerHTML = `
      <div class="selected-panel-card is-empty">
        <div class="selected-panel-head">
          <h3>Matching Runs</h3>
          <span class="badge badge-warn">0 Runs</span>
        </div>
        <div class="selected-empty-body">
          <div style="font-weight:700;color:#fbbf24;">No runs match this exact filter combination.</div>
          <div class="hint">Try switching Mesh Tier / Speed / Yaw to All, or click Clear Selection.</div>
        </div>
      </div>
    `;
  }

  // Helper to render one facet option button
  const renderOptBtn = (opt) => `
    <button type="button"
      class="facet-opt${opt.selected ? ' selected' : ''}${!opt.available ? ' disabled' : ''}"
      data-facet-kind="${opt.kind}"
      data-facet-id="${opt.id}"
      title="${opt.fullName}${opt.available ? ` (${opt.runCount} compatible run${opt.runCount === 1 ? '' : 's'})` : ' — not tested with current selection'}"
      ${!opt.available ? 'disabled' : ''}>
      <span>${opt.label}${opt.showVehicleTag ? `<span class="facet-opt-veh-tag">${opt.vehicleTag}</span>` : ''}</span>
      <span class="facet-opt-cnt">${opt.available ? opt.runCount : '—'}</span>
    </button>
  `;

  // Render a column body with collapsible 2-level Category -> Manufacturer -> Vehicle dropdowns!
  const sortVehOptions = (items) => {
    const extractYear = (o) => {
      const m = String(o.fullName || o.label || o.id).match(/\b(19\d\d|20\d\d)\b/);
      return m ? parseInt(m[1], 10) : 2025;
    };
    return [...items].sort((a, b) => extractYear(a) - extractYear(b) || String(a.label).localeCompare(String(b.label)));
  };

  const renderColBody = (col) => {
    if (col.id === 'vehicle') {
      const byType = new Map(VEHICLE_TYPE_GROUPS.map(g => [g.id, []]));
      for (const opt of col.options) {
        const vspec = state.vehiclesById.get(opt.id);
        const vt = classifyVehicleType(opt.id, vspec);
        if (!byType.has(vt)) byType.set(vt, []);
        byType.get(vt).push(opt);
      }
      return VEHICLE_TYPE_GROUPS.map(vtg => {
        const items = byType.get(vtg.id) || [];
        if (!items.length) return '';
        const availItems = items.filter(o => o.available);
        const hasSel = items.some(o => o.selected);
        const gKey = `vehicle:${vtg.id}`;
        const isOpen = hasSel || state.facetOpenGroups.has(gKey);
        let bodyHtml = '';
        if (isOpen) {
          if (vtg.groupByMake !== false) {
            const byMake = new Map();
            for (const opt of items) {
              const mk = classifyVehicleMake(opt.id, state.vehiclesById.get(opt.id));
              if (!byMake.has(mk)) byMake.set(mk, []);
              byMake.get(mk).push(opt);
            }
            const sortedMakes = [...byMake.keys()].sort((a, b) => a.localeCompare(b));
            bodyHtml = sortedMakes.map(mk => {
              const mItems = sortVehOptions(byMake.get(mk));
              const mAvail = mItems.filter(o => o.available);
              const mHasSel = mItems.some(o => o.selected);
              const mKey = `vehicle:${vtg.id}:make:${mk}`;
              const mOpen = mHasSel || state.facetOpenGroups.has(mKey);
              return `
                <div class="facet-make-group${mOpen ? ' is-open' : ''}">
                  <button type="button" class="facet-make-head" data-toggle-group="${mKey}">
                    <span class="facet-subhead-left"><span class="facet-chevron">${mOpen ? '▾' : '▸'}</span> ${mk}</span>
                    <span class="facet-subcnt">${mAvail.length}/${mItems.length}</span>
                  </button>
                  ${mOpen ? `<div class="facet-make-body">${mItems.map(renderOptBtn).join('')}</div>` : ''}
                </div>
              `;
            }).join('');
          } else {
            bodyHtml = items.map(renderOptBtn).join('');
          }
        }
        return `
          <div class="facet-subgroup${isOpen ? ' is-open' : ''}">
            <button type="button" class="facet-subhead" data-toggle-group="${gKey}">
              <span class="facet-subhead-left"><span class="facet-chevron">${isOpen ? '▾' : '▸'}</span> ${vtg.icon} ${vtg.label}</span>
              <span class="facet-subcnt">${availItems.length}/${items.length}</span>
            </button>
            ${isOpen ? `<div class="facet-subbody">${bodyHtml}</div>` : ''}
          </div>
        `;
      }).join('');
    }
    // Maker / Brand box: clean flat alphabetical list (available makers first, untested tucked below if filtered)
    if (col.id === 'make') {
      const avail = col.options.filter(o => o.available);
      const dis = col.options.filter(o => !o.available);
      if (!dis.length) return avail.map(renderOptBtn).join('');
      const gKey = `make:other_disabled`;
      const showDis = state.facetOpenGroups.has(gKey);
      return `
        ${avail.map(renderOptBtn).join('')}
        <div class="facet-subgroup${showDis ? ' is-open' : ''}" style="margin-top:4px;">
          <button type="button" class="facet-subhead is-muted" data-toggle-group="${gKey}">
            <span class="facet-subhead-left"><span class="facet-chevron">${showDis ? '▾' : '▸'}</span> Other / Queued Makers</span>
            <span class="facet-subcnt">${dis.length}</span>
          </button>
          ${showDis ? `<div class="facet-subbody">${dis.map(renderOptBtn).join('')}</div>` : ''}
        </div>
      `;
    }
    // Accessory columns: ALWAYS group & collapse/expand by Vehicle Type when no single vehicle is locked!
    const useSubgroups = col.id !== 'stance' && col.id !== 'passing_pos' && !state.facetVehicle && col.options.length > 0;
    if (useSubgroups) {
      const byType = new Map(VEHICLE_TYPE_GROUPS.map(g => [g.id, []]));
      for (const opt of col.options) {
        const vt = opt.vehicleType || classifyVehicleType(opt.vehicleId, state.vehiclesById.get(opt.vehicleId));
        if (!byType.has(vt)) byType.set(vt, []);
        byType.get(vt).push(opt);
      }
      return VEHICLE_TYPE_GROUPS.map(vtg => {
        const items = byType.get(vtg.id) || [];
        if (!items.length) return '';
        const availItems = items.filter(o => o.available);
        const hasSel = items.some(o => o.selected);
        const gKey = `${col.id}:${vtg.id}`;
        const isOpen = hasSel || state.facetOpenGroups.has(gKey);
        return `
          <div class="facet-subgroup${isOpen ? ' is-open' : ''}">
            <button type="button" class="facet-subhead" data-toggle-group="${gKey}">
              <span class="facet-subhead-left"><span class="facet-chevron">${isOpen ? '▾' : '▸'}</span> ${vtg.icon} ${vtg.label}</span>
              <span class="facet-subcnt">${availItems.length}/${items.length}</span>
            </button>
            ${isOpen ? `<div class="facet-subbody">${items.map(renderOptBtn).join('')}</div>` : ''}
          </div>
        `;
      }).join('');
    }
    // When a specific vehicle is selected, bubble available options cleanly to top and tuck disabled options into a collapsed footer!
    if (state.facetVehicle && col.id !== 'stance') {
      const avail = col.options.filter(o => o.available);
      const dis = col.options.filter(o => !o.available);
      if (!avail.length && !dis.length) return '<div class="hint" style="padding:6px;">No options</div>';
      const gKey = `${col.id}:other_disabled`;
      const showDis = state.facetOpenGroups.has(gKey);
      return `
        ${avail.map(renderOptBtn).join('')}
        ${dis.length ? `
          <div class="facet-subgroup${showDis ? ' is-open' : ''}" style="margin-top:4px;">
            <button type="button" class="facet-subhead is-muted" data-toggle-group="${gKey}">
              <span class="facet-subhead-left"><span class="facet-chevron">${showDis ? '▾' : '▸'}</span> Other / Untested with Selection</span>
              <span class="facet-subcnt">${dis.length}</span>
            </button>
            ${showDis ? `<div class="facet-subbody">${dis.map(renderOptBtn).join('')}</div>` : ''}
          </div>
        ` : ''}
      `;
    }
    return col.options.map(renderOptBtn).join('');
  };

  // Grouped Column Boxes (🚗 Vehicle FIRST with collapsible Vehicle-Type dropdowns, then Passing Position + Stance + 5 Accessory Categories!)
  const visibleCols = evalState.columns.filter(col => col.id !== 'passing_pos' || col.options.length > 0);
  grid.innerHTML = visibleCols.map(col => `
    <div class="facet-col">
      <div class="facet-col-head">
        <span class="facet-col-title">${col.icon} ${col.label}</span>
        <span class="facet-col-count">${col.availCount}/${col.options.length}</span>
      </div>
      <div class="facet-col-list">
        ${renderColBody(col)}
      </div>
    </div>
  `).join('');

  grid.querySelectorAll('[data-toggle-group]').forEach(btn => {
    btn.addEventListener('click', () => {
      const gKey = btn.dataset.toggleGroup;
      if (state.facetOpenGroups.has(gKey)) state.facetOpenGroups.delete(gKey);
      else state.facetOpenGroups.add(gKey);
      renderFacetConfigurator();
    });
  });

  grid.querySelectorAll('.facet-opt:not(:disabled)').forEach(btn => {
    btn.addEventListener('click', () => {
      const kind = btn.dataset.facetKind;
      const id = btn.dataset.facetId;
      state.facetShowAllMatches = false;
      if (kind === 'make') {
        const nextMake = (state.facetMake === id) ? null : id;
        state.facetMake = nextMake;
        if (nextMake) {
          if (state.facetVehicle && classifyVehicleMake(state.facetVehicle, state.vehiclesById.get(state.facetVehicle)) !== nextMake) {
            state.facetVehicle = null;
          }
          // Auto-expand every Category -> Maker folder matching this maker inside the Vehicle selector!
          for (const v of (state.vehicles || [])) {
            if (classifyVehicleMake(v.id, v) === nextMake) {
              const vt = classifyVehicleType(v.id, v);
              state.facetOpenGroups.add(`vehicle:${vt}`);
              state.facetOpenGroups.add(`vehicle:${vt}:make:${nextMake}`);
            }
          }
        }
      } else if (kind === 'vehicle') {
        state.facetVehicle = (state.facetVehicle === id) ? null : id;
      } else if (kind === 'stance') {
        state.facetStance = (state.facetStance === id) ? null : id;
      } else {
        if (state.facetPartIds.has(id)) state.facetPartIds.delete(id);
        else state.facetPartIds.add(id);
      }
      updateFacetConfiguredFlag();
      renderFacetConfigurator();
    });
  });
}

// ---------- Tab 2: Best Mods on Base Model & Category Winners ----------
function renderWinnersTab() {
  const kpiHost = el('winners-hero-kpis');
  const chartHost = el('winners-solo-chart');
  const catGrid = el('winners-categories-grid');
  if (!kpiHost || !chartHost || !catGrid || !state.runs.length) return;

  const idx = buildFacetIndex(state.runs, state.parts);
  const refMpg = parseFloat(el('winners-ref-mpg')?.value || '21.0');
  const refGal100 = 100.0 / refMpg;

  // Map each simulation preset tier to its own matching Stock Base Truck (70 mph, 0° calm) so ΔDrag & ΔMPG are always apples-to-apples!
  const validRecords = idx.records.filter(r => r.run.metrics?.drag_n != null && Math.abs(r.yawDeg) < 0.5 && r.speedMph === 70);
  const vid = state.activeVehicleId;
  const primaryStockRun = findStockBaselineForVehicle(vid, 'eng_aero', state.runs, state.partsById)
    || findStockBaselineForVehicle(vid, 'quick_aero', state.runs, state.partsById);
  const primaryStock = primaryStockRun ? validRecords.find(r => r.id === primaryStockRun.id) : null;
  if (!primaryStock) {
    const vehShort = activeVehicleSpec().short_name || activeVehicleSpec().name;
    kpiHost.innerHTML = `<div class="kpi"><div class="kpi-label">${vehShort} Baseline</div><div class="kpi-val" style="font-size:16px;">Baseline Solving…</div><div class="kpi-sub">70 mph 0° stock baseline run is currently solving in OpenFOAM — single-mod deltas will populate automatically once it finishes!</div></div>`;
    chartHost.innerHTML = `<div class="empty-state">Waiting for 70 mph 0° Stock ${vehShort} baseline run to complete before ranking ΔDrag &amp; ΔMPG. Check the Mega Chart of Doom to view all completed ${vehShort} runs now!</div>`;
    catGrid.innerHTML = '';
    return;
  }

  const calcDelta = (rec) => {
    const m = rec.run.metrics;
    const tierBaseRun = findStockBaselineForVehicle(vid, rec.preset, state.runs, state.partsById) || primaryStock.run;
    const baseDrag = tierBaseRun.metrics.drag_n;
    const baseGal = tierBaseRun.metrics.aero_gal_per_100mi || 0;
    const isSelf = tierBaseRun.id === rec.id;
    const dDrag = isSelf ? 0 : (m.drag_n - baseDrag);
    const dPct = baseDrag ? (100.0 * dDrag / baseDrag) : 0;
    const estMpg = isSelf ? refMpg : (100.0 / Math.max(1.5, refGal100 + ((m.aero_gal_per_100mi || 0) - baseGal)));
    const dMpg = estMpg - refMpg;
    return { rec, m, dDrag, dPct, estMpg, dMpg, tierBase: tierBaseRun };
  };

  // Pick one best screening run per unique buildKey across quick_aero / eng_aero (prefer eng_aero if both exist)
  const screenByBuild = new Map();
  for (const r of validRecords) {
    if (r.preset !== 'quick_aero' && r.preset !== 'eng_aero') continue;
    const prev = screenByBuild.get(r.buildKey);
    if (!prev || r.presetTier > prev.presetTier) screenByBuild.set(r.buildKey, r);
  }
  const screenRecords = Array.from(screenByBuild.values());

  // Helper: non-factory-air-dam mods (on Tacoma, OEM Front Chin Air Dam is stock equipment!)
  const nonDamIds = (r) => r.modIds.filter(id => !isFactoryAirDamPart(state.partsById.get(id)));

  // All 1-mod solo runs (plus stock + lift/tire stance runs), sorted by ΔDrag vs matching tier Stock Base Truck!
  const soloEntries = screenRecords
    .filter(r => (nonDamIds(r).length === 1 && r.stanceKey === 'stock') || nonDamIds(r).length === 0)
    .map(calcDelta)
    .sort((a, b) => a.dDrag - b.dDrag);

  const stockEntry = soloEntries.find(x => x.rec.id === primaryStock.id) || calcDelta(primaryStock);
  const nonStockSolo = soloEntries.filter(x => x.rec.id !== primaryStock.id);
  const bestMod = nonStockSolo[0];
  const worstMod = nonStockSolo[nonStockSolo.length - 1];
  const beatStockCount = nonStockSolo.filter(x => x.dDrag < 0).length;
  const fmtS = (v, d = 1) => `${v > 0 ? '+' : ''}${v.toFixed(d)}`;

  const vehShort = activeVehicleSpec().short_name || activeVehicleSpec().name;
  kpiHost.innerHTML = [
    ['Best Single Mod (Lowest Drag)', bestMod ? bestMod.rec.title : '—', bestMod ? `${fmtS(bestMod.dDrag, 1)} N (${fmtS(bestMod.dPct, 1)}%) · ${bestMod.estMpg.toFixed(2)} MPG` : '', 'kpi-good'],
    [`Stock ${vehShort} (70 mph)`, `${primaryStock.run.metrics.drag_n.toFixed(1)} N`, `Matched to each run's mesh tier · Ref ${refMpg.toFixed(1)} MPG`, ''],
    ['Mods That Beat Stock Drag', `${beatStockCount} of ${nonStockSolo.length}`, 'Single mods that actually cut highway drag', 'kpi-good'],
    ['Biggest Single-Mod Drag Hit', worstMod ? worstMod.rec.title : '—', worstMod ? `${fmtS(worstMod.dDrag, 1)} N (${fmtS(worstMod.dPct, 1)}%) · ${worstMod.estMpg.toFixed(2)} MPG` : '', 'kpi-bad'],
  ].map(([l, v, sub, cls]) => `<div class="kpi"><div class="kpi-label">${l}</div><div class="kpi-val ${cls}" style="font-size:17px;">${v}</div><div class="kpi-sub">${sub}</div></div>`).join('');

  // Full ranked horizontal bar chart of every single mod done to a base model (matched against its own tier's Stock Base Truck)
  const chartHeight = Math.max(460, soloEntries.length * 22 + 90);
  chartHost.style.height = `${chartHeight}px`;
  Plotly.react('winners-solo-chart', [{
    type: 'bar',
    orientation: 'h',
    y: soloEntries.map(x => x.rec.title).reverse(),
    x: soloEntries.map(x => x.dDrag).reverse(),
    text: soloEntries.map(x => (x.rec.id === primaryStock.id) ? `STOCK BASELINE (0.0 N)` : `${fmtS(x.dDrag, 1)} N (${fmtS(x.dPct, 1)}%) · ${x.estMpg.toFixed(1)} MPG`).reverse(),
    textposition: 'outside',
    marker: {
      color: soloEntries.map(x => (x.rec.id === primaryStock.id) ? '#38bdf8' : (x.dDrag <= 0 ? '#22c55e' : (x.dPct < 6 ? '#f59e0b' : '#f43f5e'))).reverse(),
    },
  }], {
    title: { text: `Drag Change vs. Stock ${vehShort} — All Single-Mod & Stance Tests (Left / Green = Better Aero)`, font: { size: 12.5, color: '#e2e8f0' } },
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
    font: { color: '#cbd5e1', size: 11 },
    margin: { l: 255, r: 145, t: 38, b: 42 },
    xaxis: { title: 'Δ Drag Force vs. Tier-Matched Stock [N] (Negative = Less Drag Than Stock)', gridcolor: '#1e293b', zeroline: true, zerolinecolor: '#38bdf8', zerolinewidth: 2 },
  }, { displayModeBar: false, responsive: true });

  // Category Winners (One-Off Comparison by Type)
  const catOrder = ['covers', 'bed_racks', 'cargo_tents', 'roof_racks', 'stance', 'exterior_hitch'];
  const cardsHtml = [];
  for (const catId of catOrder) {
    const grp = FACET_GROUPS.find(g => g.id === catId);
    if (!grp) continue;
    let items = [];
    if (catId === 'stance') {
      items = screenRecords.filter(r => nonDamIds(r).length === 0).map(calcDelta);
    } else if (catId === 'cargo_tents') {
      // Include solo roof cargo + 2-part rack+RTT combos so every tent/box is represented!
      const bucketIds = new Set(idx.groupBuckets.get('cargo_tents').map(o => o.id));
      items = screenRecords
        .filter(r => r.stanceKey === 'stock' && nonDamIds(r).length <= 2 && nonDamIds(r).some(id => bucketIds.has(id)))
        .map(calcDelta);
    } else {
      const bucketIds = new Set(idx.groupBuckets.get(catId).map(o => o.id));
      items = screenRecords
        .filter(r => r.stanceKey === 'stock' && nonDamIds(r).length === 1 && bucketIds.has(nonDamIds(r)[0]))
        .map(calcDelta);
    }
    if (!items.length) continue;
    items.sort((a, b) => a.dDrag - b.dDrag);
    const winner = items[0];
    const catRunIds = [stockEntry.rec.id, ...items.map(x => x.rec.id)].filter((v, i, a) => a.indexOf(v) === i);

    cardsHtml.push(`
      <div class="winner-card">
        <div class="winner-card-head">
          <h4>${grp.icon} ${grp.label}</h4>
          <button type="button" class="btn-xs btn-cat-mega" data-cat-vid="${state.activeVehicleId}">View in Mega Chart →</button>
        </div>
        <div class="winner-callout">
          <div>
            <div class="winner-callout-name">🏆 Lowest Drag: ${winner.rec.title}</div>
            <div class="winner-callout-meta">${winner.m.drag_n.toFixed(1)} N (${fmtS(winner.dDrag, 1)} N / ${fmtS(winner.dPct, 1)}% vs stock) · Est. ${winner.estMpg.toFixed(2)} MPG</div>
          </div>
          <button type="button" class="btn-xs btn-win-3d" data-rid="${winner.rec.id}">Select This →</button>
        </div>
        <table class="winner-table">
          <thead><tr><th>Tested Option</th><th>Drag [N]</th><th>Δ vs Stock</th><th>Est. MPG</th><th></th></tr></thead>
          <tbody>
            ${items.map((x, i) => `
              <tr class="${i === 0 ? 'is-best' : ''}">
                <td>${i === 0 ? '🏆 ' : ''}${x.rec.title}</td>
                <td><strong>${x.m.drag_n.toFixed(1)}</strong></td>
                <td class="${x.dDrag <= 0 ? 'kpi-good' : 'kpi-bad'}">${fmtS(x.dDrag, 1)} N (${fmtS(x.dPct, 1)}%)</td>
                <td class="${x.dMpg >= 0 ? 'kpi-good' : 'kpi-bad'}">${x.estMpg.toFixed(2)}</td>
                <td><button type="button" class="btn-xs btn-win-3d" data-rid="${x.rec.id}">Select →</button></td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    `);
  }
  catGrid.innerHTML = cardsHtml.join('');

  catGrid.querySelectorAll('.btn-win-3d').forEach(btn => {
    btn.addEventListener('click', () => openRunInSlices(btn.dataset.rid));
  });
  catGrid.querySelectorAll('.btn-cat-mega').forEach(btn => {
    btn.addEventListener('click', () => {
      state.mega.vehicle = btn.dataset.catVid || 'all';
      switchTab('megachart');
    });
  });
}

// ---------- Detail View: Slices, 3D Wind Tunnel & Aeroacoustics ----------
async function selectResultRun(runId) {
  const run = await ensureRunDetail(runId);
  if (!run) return;
  state.activeRunId = runId;
  state.wbRunId = runId;

  const m = run.metrics || {};
  const vid = run.vehicle_id || 'ridgeline_mk2';
  const vspec = vehicleSpecFor(vid);
  const title = canonicalBuildTitle(run, state.allPartsById);
  const pi = presetInfo(run.preset);
  const stKey = stanceKeyFromConfig(run.config);

  if (el('res-active-title')) el('res-active-title').textContent = `${vspec.short_name || vspec.name} — ${title}`;

  // Meta badges
  const badges = [
    `<span class="badge badge-cyan">${vspec.short_name || vspec.name}</span>`,
    `<span class="tier-badge ${pi.cls}">${pi.short}</span>`,
    `<span class="badge">${run.config?.speed_mph ?? 70} mph · Yaw ${run.config?.yaw_deg ?? 0}°</span>`,
  ];
  if (stKey !== 'stock') badges.push(`<span class="badge badge-cyan">${stanceLabelFromKey(stKey, vid)}</span>`);
  if (m.cell_count) badges.push(`<span class="badge">${(m.cell_count / 1e6).toFixed(2)}M cells</span>`);
  if (m.rotating_wheels) badges.push(`<span class="badge badge-cyan">Spinning Wheels</span>`);
  el('res-meta-badges').innerHTML = badges.join('');

  // Launch 3D Wind Tunnel & Smoke-Wand Streamers AT THE TOP!
  const hero = el('res-3d-hero');
  if (run.has_3d) {
    const thumb = run.slices?.surface_cp || run.slices?.y3_centerline_u_mag || '';
    hero.innerHTML = `
      <div class="hero3d-top-banner" id="btn-launch-3d-hero">
        <div class="hero3d-top-left">
          ${thumb ? `<img class="hero3d-top-thumb" src="${thumb}" alt="3D Surface Cp Preview" />` : ''}
          <div>
            <div style="font-size:15px;font-weight:800;color:#f8fafc;">Interactive 3D Wind Tunnel &amp; Smoke-Wand Streamers</div>
            <div class="hint" style="margin-top:2px;">Orbit, zoom, toggle Surface Cp / Drag Density / Velocity / Noise, 13 streamer rakes &amp; wake balloon — 100% live WebGL</div>
          </div>
        </div>
        <button type="button" class="btn-primary lg" id="btn-open-3d-main">▶ Launch 3D Streamers</button>
      </div>
    `;
    el('btn-launch-3d-hero')?.addEventListener('click', () => open3DViewer(run.id, `${vspec.short_name || vspec.name} — ${title}`));
  } else {
    hero.innerHTML = '';
  }

  // Hero KPIs
  const ac = m.acoustics || {};
  const noiseVal = ac.available ? `${ac.max_oaspl_dba} dBA` : (ac.broadband_roof_peak_db != null ? `${ac.broadband_roof_peak_db} dB` : 'Not run');
  const noiseSub = ac.available
    ? (ac.top_whistle ? `Whistle ${ac.top_whistle.frequency_hz} Hz` : 'Transient IDDES')
    : (ac.broadband_roof_peak_db != null ? 'Broadband Proudman Est.' : 'IDDES acoustics not run');
  const { estMpg, deltaMpg, mpgReason } = computeAeroMpgDelta(run, state.allPartsById);
  const mpgVal = estMpg != null ? `${estMpg.toFixed(2)} MPG` : (mpgReason || 'Not run');
  const mpgSub = estMpg != null
    ? `${deltaMpg >= 0 ? '+' : ''}${deltaMpg.toFixed(2)} MPG vs stock`
    : (mpgReason === 'Base not run' ? 'Stock 70 mph 0° baseline still solving' : 'Highway MPG calibrated at 70 mph ≤45° yaw');
  el('res-kpis').innerHTML = [
    ['Drag Coefficient Cd', m.cd?.toFixed(4) ?? 'Not run', `Ref Area ${m.ref_area_m2?.toFixed(2) ?? '—'} m²`],
    ['Drag Area CdA', m.cda_m2 != null ? `${m.cda_m2.toFixed(3)} m²` : 'Not run', `${m.cda_ft2?.toFixed(2) ?? '—'} ft²`],
    ['Total Aero Drag', m.drag_n != null ? `${m.drag_n.toFixed(1)} N` : 'Not run', `${m.drag_lbf?.toFixed(1) ?? '—'} lbf @ ${run.config?.speed_mph ?? 70} mph`],
    ['Est. Highway MPG', mpgVal, mpgSub],
    ['Aero Power Required', m.aero_power_hp != null ? `${m.aero_power_hp.toFixed(1)} HP` : 'Not run', `${m.aero_power_kw?.toFixed(1) ?? '—'} kW`],
    ['Lift Coefficient Cl', m.cl?.toFixed(3) ?? 'Not run', `${m.lift_n?.toFixed(0) ?? '—'} N (+up / -down)`],
    ['Wind Noise', noiseVal, noiseSub],
  ].map(([l, v, s]) => `<div class="kpi"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div><div class="kpi-sub">${s}</div></div>`).join('');

  // 6 Paired MRI Slice Boxes
  renderSliceBoxes(run);

  // Per-Component Drag Breakdown + Pressure vs Viscous
  const partsBr = m.part_breakdown || [];
  if (partsBr.length) {
    el('res-part-table').innerHTML = `
      <table class="data-table">
        <thead><tr><th>Component</th><th>Drag [N]</th><th>Share</th><th>Pressure [N]</th><th>Viscous [N]</th></tr></thead>
        <tbody>
          ${partsBr.map(p => `
            <tr>
              <td><strong>${shortPartName(p.name)}</strong></td>
              <td>${Number(p.drag_n ?? 0).toFixed(1)}</td>
              <td>${Number(p.drag_pct ?? p.share_pct ?? 0).toFixed(1)}%</td>
              <td>${Number(p.pressure_drag_n ?? p.pressure_n ?? p.drag_n ?? 0).toFixed(1)}</td>
              <td>${Number(p.viscous_drag_n ?? p.viscous_n ?? 0).toFixed(1)}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    `;
    Plotly.react('res-part-chart', [{
      type: 'bar', orientation: 'h',
      y: partsBr.map(p => shortPartName(p.name)).reverse(),
      x: partsBr.map(p => p.drag_n).reverse(),
      marker: { color: '#38bdf8' },
    }], {
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117', font: { color: '#cbd5e1', size: 11 },
      margin: { l: 170, r: 15, t: 10, b: 36 }, xaxis: { title: 'Drag [N]', gridcolor: '#1e293b' },
    }, { displayModeBar: false, responsive: true });

    Plotly.react('res-pv-chart', [
      { type: 'bar', name: 'Pressure (Wake) Drag', x: partsBr.map(p => shortPartName(p.name)), y: partsBr.map(p => Number(p.pressure_drag_n ?? p.pressure_n ?? p.drag_n ?? 0)), marker: { color: '#f59e0b' } },
      { type: 'bar', name: 'Viscous (Skin Friction)', x: partsBr.map(p => shortPartName(p.name)), y: partsBr.map(p => Number(p.viscous_drag_n ?? p.viscous_n ?? 0)), marker: { color: '#38bdf8' } },
    ], {
      barmode: 'stack', paper_bgcolor: '#131926', plot_bgcolor: '#0d1117', font: { color: '#cbd5e1', size: 11 },
      margin: { l: 55, r: 15, t: 15, b: 85 }, yaxis: { title: 'Force [N]', gridcolor: '#1e293b' }, legend: { orientation: 'h', y: 1.14 },
    }, { displayModeBar: false, responsive: true });
  }

  // Highway Speed Curve (45-85 mph)
  const vRef = run.config?.speed_mph || 70;
  const speeds = [45, 50, 55, 60, 65, 70, 75, 80, 85];
  const dragCurve = speeds.map(v => (m.drag_n || 0) * Math.pow(v / vRef, 2));
  const hpCurve = speeds.map(v => (m.aero_power_hp || 0) * Math.pow(v / vRef, 3));
  Plotly.react('res-speed-chart', [
    { x: speeds, y: dragCurve, name: 'Aero Drag [N]', mode: 'lines+markers', line: { color: '#38bdf8', width: 2.5 } },
    { x: speeds, y: hpCurve, name: 'Aero Power [HP]', mode: 'lines+markers', yaxis: 'y2', line: { color: '#f59e0b', width: 2.5 } },
  ], {
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117', font: { color: '#cbd5e1', size: 11 },
    margin: { l: 55, r: 55, t: 15, b: 40 },
    xaxis: { title: 'Highway Speed [mph]', gridcolor: '#1e293b' },
    yaxis: { title: 'Drag Force [N]', gridcolor: '#1e293b' },
    yaxis2: { title: 'Aero Power [HP]', overlaying: 'y', side: 'right', gridcolor: 'rgba(0,0,0,0)' },
    legend: { orientation: 'h', y: 1.14 },
  }, { displayModeBar: false, responsive: true });

  // Aeroacoustics Lab
  renderAcoustics(run);
}

function renderSliceBoxes(run) {
  const host = el('res-renders-grid');
  if (!host) return;
  const boxes = [
    { id: 'y_u_mag', group: 'y', field: 'u_mag', title: 'Side Slice · Velocity |U|' },
    { id: 'z_u_mag', group: 'z', field: 'u_mag', title: 'Top-Down Slice · Velocity |U|' },
    { id: 'y_cp', group: 'y', field: 'cp', title: 'Side Slice · Pressure Cp' },
    { id: 'z_cp', group: 'z', field: 'cp', title: 'Top-Down Slice · Pressure Cp' },
    { id: 'y_noise_db', group: 'y', field: 'noise_db', title: 'Side Slice · Wind Noise dB' },
    { id: 'z_noise_db', group: 'z', field: 'noise_db', title: 'Top-Down Slice · Wind Noise dB' },
  ];

  host.innerHTML = boxes.map(b => {
    const opts = SLICE_DEFS[b.group];
    const selKey = state.boxSliceSel[b.id] || opts[0].key;
    const stem = `${selKey}_${b.field}`;
    const imgUrl = run.slices?.[stem] || '';
    return `
      <div class="render-card slice-box" data-box-id="${b.id}">
        <div class="slice-box-head">
          <strong>${b.title}</strong>
          <select class="slice-card-sel" data-box-sel="${b.id}">
            ${opts.map(o => `<option value="${o.key}"${o.key === selKey ? ' selected' : ''}>${o.label}</option>`).join('')}
          </select>
        </div>
        <div class="render-img-wrap slice-img-wrap" data-open-lb="${b.id}">
          ${imgUrl ? `<img src="${imgUrl}" loading="lazy" alt="${b.title}" />` : '<div class="empty-state">Slice not available</div>'}
        </div>
      </div>
    `;
  }).join('');

  host.querySelectorAll('[data-box-sel]').forEach(sel => {
    sel.addEventListener('change', () => {
      state.boxSliceSel[sel.dataset.boxSel] = sel.value;
      renderSliceBoxes(run);
    });
  });
  host.querySelectorAll('[data-open-lb]').forEach(wrap => {
    wrap.addEventListener('click', () => {
      const box = boxes.find(x => x.id === wrap.dataset.openLb);
      if (!box) return;
      openSliceLightbox(run.id, box.group, state.boxSliceSel[box.id], box.field);
    });
  });
}

function renderSolutionHunter(run, title) {
  const grid = el('hunter-grid');
  const hotspots = run.solution_hunter?.hotspots || [];
  if (!hotspots.length) {
    grid.innerHTML = '<div class="empty-state">No drag/noise hotspot pins generated for this run.</div>';
    return;
  }
  grid.innerHTML = hotspots.map((h, i) => `
    <div class="hunter-card${h.kind === 'noise' ? ' noise' : ''}">
      <div class="hunter-card-top">
        <strong>#${i + 1} ${h.zone || h.title || 'Hotspot'}</strong>
        <span class="badge ${h.kind === 'noise' ? 'badge-fail' : 'badge-warn'}">${h.value ?? ''} ${h.unit || ''}</span>
      </div>
      <p class="hunter-rec">${h.advice || h.recommendation || ''}</p>
      <div class="hunter-foot">
        <span class="hint">XYZ: (${(h.pos || [0,0,0]).map(v => Number(v).toFixed(2)).join(', ')}) m</span>
        ${run.has_3d ? `<button type="button" class="btn-xs btn-focus-hs" data-hs-idx="${i}">Focus in 3D →</button>` : ''}
      </div>
    </div>
  `).join('');

  grid.querySelectorAll('.btn-focus-hs').forEach(btn => {
    btn.addEventListener('click', () => {
      const h = hotspots[parseInt(btn.dataset.hsIdx, 10)];
      open3DViewer(run.id, title, {
        field: h.kind === 'noise' ? 'noise_db' : 'drag_density',
        showWake: true,
        showHotspots: true,
        focusPos: h.pos,
      });
    });
  });
}

function renderAcoustics(run) {
  const ac = run.metrics?.acoustics || {};
  const badge = el('acoustics-summary-badge');
  const whistles = el('acoustics-whistles');
  const plots = el('res-acoustics-plots');
  const audioGrid = el('acoustics-audio-grid');

  if (!ac.available || !ac.probes?.length) {
    badge.textContent = ac.broadband_roof_peak_db != null ? `Broadband Est: ${ac.broadband_roof_peak_db} dB` : 'Steady RANS';
    whistles.innerHTML = '<div class="hint">Steady RANS screening run — switch to an <strong>ULTIMATE</strong> run to inspect transient IDDES microphone spectra, whistle detection, and playable .wav audio.</div>';
    plots.classList.add('hidden');
    audioGrid.innerHTML = '';
    return;
  }

  badge.textContent = `Peak ${ac.max_oaspl_dba} dBA · ${ac.probes.length} Virtual Mics`;
  const wList = ac.whistles || (ac.top_whistle ? [ac.top_whistle] : []);
  whistles.innerHTML = wList.length
    ? wList.slice(0, 4).map(w => {
        const dbVal = w.peak_dba ?? w.spl_dba ?? w.oaspl_dba;
        const promVal = w.prominence_db != null ? ` (+${Number(w.prominence_db).toFixed(1)} dB prominence)` : '';
        const dbTxt = dbVal != null ? ` · ${Number(dbVal).toFixed(1)} dBA` : '';
        return `<span class="badge badge-warn">Whistle Tone: ${w.frequency_hz} Hz${dbTxt}${promVal} (${w.probe})</span>`;
      }).join('')
    : '<span class="badge badge-ok">No strong tonal whistles detected</span>';

  plots.classList.remove('hidden');
  Plotly.react('res-acoustics-fft', ac.probes.map(pr => ({
    x: pr.freqs_hz, y: pr.spl_dba, name: `${pr.name} (${pr.oaspl_dba} dBA)`, mode: 'lines',
  })), {
    title: { text: 'Virtual Microphone Narrowband SPL Spectra', font: { size: 12, color: '#e2e8f0' } },
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117', font: { color: '#cbd5e1', size: 11 },
    margin: { l: 55, r: 15, t: 32, b: 40 }, xaxis: { title: 'Frequency [Hz]', type: 'log', gridcolor: '#1e293b' }, yaxis: { title: 'SPL [dBA]', gridcolor: '#1e293b' },
  }, { displayModeBar: false, responsive: true });

  const octProbes = ac.probes.filter(pr => pr.octave_freqs?.length);
  if (octProbes.length) {
    Plotly.react('res-acoustics-oct', octProbes.map(pr => ({
      type: 'bar', x: pr.octave_freqs.map(String), y: pr.octave_spl_dba, name: pr.name,
    })), {
      title: { text: '1/3-Octave Wind Noise Bands', font: { size: 12, color: '#e2e8f0' } },
      barmode: 'group', paper_bgcolor: '#131926', plot_bgcolor: '#0d1117', font: { color: '#cbd5e1', size: 11 },
      margin: { l: 55, r: 15, t: 32, b: 40 }, xaxis: { title: 'Band [Hz]' }, yaxis: { title: 'SPL [dBA]', gridcolor: '#1e293b' },
    }, { displayModeBar: false, responsive: true });
  }

  audioGrid.innerHTML = ac.probes.filter(pr => pr.audio_url).map(pr => `
    <div class="audio-card">
      <div class="audio-title"><strong>${pr.name}</strong> <span class="badge">${pr.oaspl_dba} dBA</span></div>
      <audio controls preload="none" src="${pr.audio_url}"></audio>
    </div>
  `).join('');
}

// ---------- Lightbox (Slice Switcher + Gallery) ----------
function openGalleryLightbox(items, idx) {
  state.lbSlice.active = false;
  state.lightboxItems = items;
  state.lightboxIndex = idx;
  el('lb-slice-bar').classList.add('hidden');
  el('img-lightbox').classList.remove('hidden');
  updateGalleryLightbox();
}

function updateGalleryLightbox() {
  const it = state.lightboxItems[state.lightboxIndex];
  if (!it) return;
  el('lb-img').src = it.url;
  el('lb-caption').textContent = it.caption;
}

function openSliceLightbox(runId, group, key, field) {
  state.lbSlice = { active: true, runId, group, key, field };
  el('lb-slice-bar').classList.remove('hidden');
  el('img-lightbox').classList.remove('hidden');
  renderSliceLightbox();
}

function renderSliceLightbox() {
  const s = state.lbSlice;
  const run = state.allRunsById.get(s.runId);
  if (!run) return;
  const defs = SLICE_DEFS[s.group];
  if (!defs.some(d => d.key === s.key)) s.key = defs[0].key;

  document.querySelectorAll('.lb-group-btn').forEach(b => b.classList.toggle('active', b.dataset.group === s.group));
  document.querySelectorAll('.lb-field-btn').forEach(b => b.classList.toggle('active', b.dataset.field === s.field));

  const pills = el('lb-slice-pills');
  pills.innerHTML = defs.map(d => `<button type="button" class="lb-seg-btn${d.key === s.key ? ' active' : ''}" data-sl-key="${d.key}">${d.label}</button>`).join('');
  pills.querySelectorAll('[data-sl-key]').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      s.key = btn.dataset.slKey;
      renderSliceLightbox();
    });
  });

  const url = run.slices?.[`${s.key}_${s.field}`] || '';
  el('lb-img').src = url;
  const def = defs.find(d => d.key === s.key);
  el('lb-caption').textContent = `${canonicalBuildTitle(run, state.allPartsById)} — ${def?.label || s.key} · ${FIELD_META[s.field]?.label || s.field}`;
}

function stepSliceLightbox(dir) {
  const s = state.lbSlice;
  const defs = SLICE_DEFS[s.group];
  const i = defs.findIndex(d => d.key === s.key);
  s.key = defs[(i + dir + defs.length) % defs.length].key;
  renderSliceLightbox();
}

function closeLightbox() {
  el('img-lightbox').classList.add('hidden');
}

// ---------- Interactive 3D Wind Tunnel (Zero-Copy mesh3d.bin + 13 Streamers) ----------
function initV3D() {
  if (v3d.initialized) return;
  const wrap = el('v3d-canvas-wrap');
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b101b);

  const camera = new THREE.PerspectiveCamera(44, wrap.clientWidth / Math.max(wrap.clientHeight, 200), 0.05, 950);
  camera.up.set(0, 0, 1);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  wrap.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  scene.add(new THREE.AmbientLight(0xffffff, 0.95));
  const dl1 = new THREE.DirectionalLight(0xffffff, 0.75);
  dl1.position.set(-8, -10, 12);
  scene.add(dl1);
  const dl2 = new THREE.DirectionalLight(0x93c5fd, 0.45);
  dl2.position.set(10, 8, 6);
  scene.add(dl2);

  const grid = new THREE.GridHelper(16, 32, 0x1e293b, 0x151e2e);
  grid.rotation.x = Math.PI / 2;
  grid.position.set(2.8, 0, 0);
  scene.add(grid);

  v3d.scene = scene;
  v3d.camera = camera;
  v3d.renderer = renderer;
  v3d.controls = controls;
  v3d.meshGroup = new THREE.Group();
  v3d.streamGroup = new THREE.Group();
  v3d.wakeGroup = new THREE.Group();
  v3d.hotspotGroup = new THREE.Group();
  scene.add(v3d.meshGroup, v3d.streamGroup, v3d.wakeGroup, v3d.hotspotGroup);

  window.addEventListener('resize', () => {
    if (!v3d.active || !v3d.renderer) return;
    const w = wrap.clientWidth;
    const h = wrap.clientHeight;
    if (w > 20 && h > 20) {
      v3d.camera.aspect = w / h;
      v3d.camera.updateProjectionMatrix();
      v3d.renderer.setSize(w, h);
    }
  });

  function animate() {
    requestAnimationFrame(animate);
    if (!v3d.active) return;
    v3d.controls.update();
    v3d.renderer.render(v3d.scene, v3d.camera);
  }
  animate();
  v3d.initialized = true;
}

function setV3DCamera(mode, focusPos = null) {
  const b = v3d.lastBounds || [0, 5.3, -1.1, 1.1, 0, 2.2];
  const cx = 0.5 * (b[0] + b[1]);
  const cy = 0.5 * (b[2] + b[3]);
  const cz = 0.5 * (b[4] + b[5]);
  const L = Math.max(b[1] - b[0], 3.0);

  if (focusPos) {
    v3d.controls.target.set(focusPos[0], focusPos[1], focusPos[2]);
    v3d.camera.position.set(focusPos[0] - 1.6, focusPos[1] - 1.6, focusPos[2] + 0.9);
    v3d.controls.update();
    return;
  }

  v3d.controls.target.set(cx, cy, cz);
  if (mode === 'iso_rear') v3d.camera.position.set(cx + L * 1.1, cy - L * 0.95, cz + L * 0.55);
  else if (mode === 'side') v3d.camera.position.set(cx, cy - L * 1.45, cz + 0.15);
  else if (mode === 'top') v3d.camera.position.set(cx, cy - 0.01, cz + L * 1.5);
  else if (mode === 'front') v3d.camera.position.set(cx - L * 1.35, cy, cz + 0.25);
  else if (mode === 'roof') {
    v3d.controls.target.set(cx, cy, b[5] - 0.15);
    v3d.camera.position.set(cx - L * 0.55, cy - L * 0.55, b[5] + 0.85);
  } else if (mode === 'rack_gap') {
    v3d.controls.target.set(2.35, -0.35, 1.88);
    v3d.camera.position.set(1.35, -1.65, 2.25);
  } else {
    v3d.camera.position.set(cx - L * 1.05, cy - L * 0.95, cz + L * 0.52);
  }
  v3d.controls.update();
}

function boostCFDContrast(colBytes, gain = 2.2, isSlice = false) {
  if (gain <= 1.01) return colBytes;
  const out = new Uint8Array(colBytes.length);
  const satBoost = 1.0 + (gain - 1.0) * (isSlice ? 1.35 : 0.95);
  const lumContrast = 1.0 + (gain - 1.0) * (isSlice ? 0.42 : 0.28);
  for (let i = 0; i < colBytes.length; i += 3) {
    let r = colBytes[i] / 255.0;
    let g = colBytes[i + 1] / 255.0;
    let b = colBytes[i + 2] / 255.0;
    const luma0 = 0.299 * r + 0.587 * g + 0.114 * b;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    if (isSlice && luma0 > 0.72 && chroma < 0.25) {
      const dim = 1.0 - Math.min(0.28, (gain - 1.0) * 0.12);
      r *= dim; g *= dim; b *= dim;
    }
    r = Math.min(1, Math.max(0, (r - 0.5) * lumContrast + 0.5));
    g = Math.min(1, Math.max(0, (g - 0.5) * lumContrast + 0.5));
    b = Math.min(1, Math.max(0, (b - 0.5) * lumContrast + 0.5));
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    r = Math.min(1, Math.max(0, luma + (r - luma) * satBoost));
    g = Math.min(1, Math.max(0, luma + (g - luma) * satBoost));
    b = Math.min(1, Math.max(0, luma + (b - luma) * satBoost));
    out[i] = Math.round(r * 255);
    out[i + 1] = Math.round(g * 255);
    out[i + 2] = Math.round(b * 255);
  }
  return out;
}

async function fetchMeshPack(runId) {
  if (v3d.packCache.has(runId)) return v3d.packCache.get(runId);
  const hdrRes = await fetch(`./data/runs/${runId}/mesh3d.json`);
  if (!hdrRes.ok) throw new Error('3D mesh header not found');
  const hdr = await hdrRes.json();
  const binRes = await fetch(`./${hdr.bin_file}`);
  if (!binRes.ok) throw new Error('3D mesh binary not found');
  const buf = await binRes.arrayBuffer();
  const pack = { hdr, buf };
  v3d.packCache.set(runId, pack);
  if (v3d.packCache.size > 6) v3d.packCache.delete(v3d.packCache.keys().next().value);
  return pack;
}

function buildPackedSurfaceMesh(pack, surfKey, field, { flatLit = false, opacity = 1.0, wireframe = false, contrast = 2.2, uniformColor = null } = {}) {
  const s = pack.hdr.surfaces?.[surfKey];
  if (!s) return null;
  const positions = new Float32Array(pack.buf, s.pos_offset, s.pos_length / 4);
  const indices = new Uint32Array(pack.buf, s.idx_offset, s.idx_length / 4);

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));

  let fieldMeta = null;
  if (uniformColor != null) {
    geom.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({
      color: uniformColor, roughness: 0.78, metalness: 0.05,
      side: THREE.DoubleSide, transparent: opacity < 0.99, opacity, wireframe,
    });
    return { mesh: new THREE.Mesh(geom, mat), nTris: s.n_triangles, bounds: s.bounds, fieldMeta: null };
  }

  let fKey = field;
  if (!s.fields?.[fKey]) fKey = Object.keys(s.fields || {})[0];
  fieldMeta = s.fields?.[fKey] || null;
  if (fieldMeta) {
    const rawCol = new Uint8Array(pack.buf, fieldMeta.offset, fieldMeta.length);
    const effContrast = (fKey === 'u_mag' || fKey === 'noise_db') ? Math.max(1.0, 1.0 + (contrast - 2.2) * 0.6) : contrast;
    const colBytes = boostCFDContrast(rawCol, effContrast, flatLit);
    geom.setAttribute('color', new THREE.BufferAttribute(colBytes, 3, true));
  }
  geom.computeVertexNormals();

  const mat = flatLit
    ? new THREE.MeshBasicMaterial({ vertexColors: Boolean(fieldMeta), side: THREE.DoubleSide, transparent: opacity < 0.99, opacity, wireframe })
    : new THREE.MeshStandardMaterial({ vertexColors: Boolean(fieldMeta), roughness: 0.84, metalness: 0.0, side: THREE.DoubleSide, transparent: opacity < 0.99, opacity, wireframe });

  return { mesh: new THREE.Mesh(geom, mat), nTris: s.n_triangles, bounds: s.bounds, fieldMeta };
}

async function refreshV3DScene() {
  if (!v3d.runId || !v3d.initialized) return;
  const seq = ++v3d.renderSeq;
  const statusEl = el('v3d-status');
  statusEl.textContent = 'Loading 3D binary pack...';

  for (const grp of [v3d.meshGroup, v3d.streamGroup, v3d.wakeGroup, v3d.hotspotGroup]) {
    while (grp.children.length) {
      const o = grp.children.pop();
      o.geometry?.dispose();
      o.material?.dispose();
    }
  }

  try {
    const pack = await fetchMeshPack(v3d.runId);
    if (seq !== v3d.renderSeq) return;

    const field = el('v3d-field').value;
    const showTruck = el('v3d-chk-truck').checked;
    const solidTruck = el('v3d-chk-truck-solid').checked;
    const ySlice = el('v3d-y-slice').value;
    const zSlice = el('v3d-z-slice').value;
    const showWake = el('v3d-chk-wake').checked;
    const wireframe = el('v3d-chk-wire').checked;
    const sliceAlpha = parseFloat(el('v3d-opacity').value || '0.90');
    const contrast = parseFloat(el('v3d-contrast').value || '2.2');
    const activeRakes = Array.from(document.querySelectorAll('.v3d-rake-chk:checked')).map(c => c.value);

    let totalTris = 0;
    let legendMeta = null;

    if (showTruck) {
      const truckField = field === 'noise_db' ? 'cp' : field;
      const res = buildPackedSurfaceMesh(pack, 'truck_surface', truckField, {
        flatLit: false, opacity: 1.0, wireframe, contrast,
        uniformColor: solidTruck ? 0x78869a : null,
      });
      if (res) {
        v3d.meshGroup.add(res.mesh);
        totalTris += res.nTris;
        v3d.lastBounds = res.bounds;
        if (res.fieldMeta) legendMeta = res.fieldMeta;
      }
    }

    const sliceField = field === 'drag_density' ? 'u_mag' : field;
    if (ySlice) {
      const res = buildPackedSurfaceMesh(pack, ySlice, sliceField, { flatLit: true, opacity: sliceAlpha, wireframe, contrast });
      if (res) {
        v3d.meshGroup.add(res.mesh);
        totalTris += res.nTris;
        if (res.fieldMeta) legendMeta = res.fieldMeta;
      }
    }
    if (zSlice) {
      const res = buildPackedSurfaceMesh(pack, zSlice, sliceField, { flatLit: true, opacity: sliceAlpha, wireframe, contrast });
      if (res) {
        v3d.meshGroup.add(res.mesh);
        totalTris += res.nTris;
        if (res.fieldMeta) legendMeta = res.fieldMeta;
      }
    }

    if (showWake && pack.hdr.surfaces?.wake_balloon) {
      const res = buildPackedSurfaceMesh(pack, 'wake_balloon', '', { flatLit: false, opacity: 0.32, wireframe: false, uniformColor: 0xa855f7 });
      if (res) {
        res.mesh.material.depthWrite = false;
        v3d.wakeGroup.add(res.mesh);
        totalTris += res.nTris;
      }
    }

    // 3D Smoke-Wand Streamers
    let streamCount = 0;
    if (activeRakes.length) {
      let sdata = v3d.streamCache.get(v3d.runId);
      if (!sdata) {
        try {
          const sRes = await fetch(`./data/runs/${v3d.runId}/streamlines.json`);
          if (sRes.ok) {
            sdata = await sRes.json();
            v3d.streamCache.set(v3d.runId, sdata);
          }
        } catch (_) { sdata = null; }
      }
      if (seq !== v3d.renderSeq) return;
      if (sdata?.rakes) {
        const knownChks = new Set(Array.from(document.querySelectorAll('.v3d-rake-chk')).map(c => c.value));
        const anyVert = activeRakes.some(k => k.startsWith('rake_v'));
        const anyHoriz = activeRakes.some(k => k.startsWith('rake_h'));
        const keysToRender = new Set(activeRakes);
        for (const rk of Object.keys(sdata.rakes)) {
          if (knownChks.has(rk)) continue;
          const isVertCustom = rk.startsWith('rake_v') || rk.endsWith('_gap_v');
          if ((isVertCustom && anyVert) || (!isVertCustom && anyHoriz)) {
            keysToRender.add(rk);
          }
        }
        for (const rkey of keysToRender) {
          const rake = sdata.rakes[rkey];
          if (!rake?.lines) continue;
          for (const ln of rake.lines) {
            const g = new THREE.BufferGeometry();
            g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(ln.pts), 3));
            g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(ln.rgb), 3, true));
            v3d.streamGroup.add(new THREE.Line(g, new THREE.LineBasicMaterial({ vertexColors: true })));
            streamCount++;
          }
        }
        if (!legendMeta && sdata.cmap_stops?.length) {
          legendMeta = { label: '3D Streamer Speed |U|', unit: sdata.unit, vmin: sdata.vmin, vmax: sdata.vmax, cmap_stops: sdata.cmap_stops };
        }
      }
    }

    if (legendMeta) {
      el('v3d-colorbar').classList.remove('hidden');
      el('v3d-cb-title').textContent = `${legendMeta.label} [${legendMeta.unit}]`;
      el('v3d-cb-bar').style.background = `linear-gradient(90deg, ${legendMeta.cmap_stops.join(', ')})`;
      el('v3d-cb-min').textContent = Number(legendMeta.vmin).toFixed(1);
      el('v3d-cb-mid').textContent = (0.5 * (Number(legendMeta.vmin) + Number(legendMeta.vmax))).toFixed(1);
      el('v3d-cb-max').textContent = Number(legendMeta.vmax).toFixed(1);
    } else {
      el('v3d-colorbar').classList.add('hidden');
    }

    statusEl.textContent = `${(totalTris / 1000).toFixed(1)}k tris${streamCount ? ` · ${streamCount} streamers` : ''}`;
  } catch (err) {
    statusEl.textContent = `3D Load Error: ${err.message}`;
  }
}

async function open3DViewer(runId, title, opts = {}) {
  v3d.runId = runId;
  v3d.runName = title;
  v3d.active = true;
  trackBoxfishEvent('boxfish_open_3d', { run_id: runId });
  trackBoxfishPageview(`/boxfish/app/3d/${encodeURIComponent(runId)}`, `Boxfish 3D Streamers — ${title}`);
  el('v3d-title').textContent = `3D Wind Tunnel — ${title}`;
  el('viewer3d-modal').classList.remove('hidden');

  if (opts.field) el('v3d-field').value = opts.field;
  if (opts.showWake !== undefined) el('v3d-chk-wake').checked = opts.showWake;

  initV3D();
  const wrap = el('v3d-canvas-wrap');
  v3d.camera.aspect = wrap.clientWidth / Math.max(wrap.clientHeight, 200);
  v3d.camera.updateProjectionMatrix();
  v3d.renderer.setSize(wrap.clientWidth, wrap.clientHeight);

  await refreshV3DScene();
  setV3DCamera(opts.cam || 'iso', opts.focusPos || null);
}

function close3DViewer() {
  v3d.active = false;
  el('viewer3d-modal').classList.add('hidden');
}

// ---------- Detail View: Client-Side Weight & Balance / Tip-Over ----------
function refreshStabilityUI() {
  const run = state.allRunsById.get(state.wbRunId || state.activeRunId) || state.allRuns[0];
  if (!run) return;
  const vid = run.vehicle_id || 'ridgeline_mk2';
  const vspec = vehicleSpecFor(vid);
  const prevVid = el('wb-curb')?.dataset?.vid;
  if (el('wb-curb') && prevVid !== vid && vspec.curb_weight_lbs) {
    el('wb-curb').value = Math.round(vspec.curb_weight_lbs);
    el('wb-curb').dataset.vid = vid;
  }
  if (el('wb-gawr-hint') && vspec.gvwr_lbs) {
    el('wb-gawr-hint').textContent = `${vspec.name} GVWR ${Math.round(vspec.gvwr_lbs).toLocaleString()} lbs · F-GAWR ${Math.round(vspec.front_gawr_lbs || 0).toLocaleString()} · R-GAWR ${Math.round(vspec.rear_gawr_lbs || 0).toLocaleString()}`;
  }
  state.wbRunId = run.id;
  if (el('wb-active-build-name')) {
    el('wb-active-build-name').textContent = `${vspec.short_name || vspec.name} — ${canonicalBuildTitle(run, state.allPartsById)} [${presetInfo(run.preset).short}]`;
  }

  const modParts = (run.part_ids || [])
    .map(id => state.allPartsById.get(id))
    .filter(p => p && p.role === 'mod');
  const st = normalizeStanceObj(run.config?.stance);
  const stKey = stanceKeyFromConfig(run.config);
  const stBadge = el('wb-stance-badge');
  if (stBadge) stBadge.textContent = stKey === 'stock' ? 'Stock Stance' : stanceLabelFromKey(stKey, vid);

  const payloadCfg = {
    curb_weight_lbs: parseFloat(el('wb-curb')?.value || String(vspec.curb_weight_lbs || 4480)),
    driver_lbs: parseFloat(el('wb-driver')?.value || '185'),
    front_pass_lbs: parseFloat(el('wb-fpass')?.value || '0'),
    rear_pass_lbs: parseFloat(el('wb-rpass')?.value || '0'),
    bed_cargo_lbs: parseFloat(el('wb-bed-cargo')?.value || '0'),
    roof_cargo_lbs: parseFloat(el('wb-roof-cargo')?.value || '0'),
    corner_g: parseFloat(el('wb-corner-g')?.value || '0.35'),
  };

  // If a crosswind run (>= 4° yaw) exists for this exact build, pull its measured CFD Cs to calibrate Rollover Physics!
  const vehRuns = state.allRuns.filter(r => (r.vehicle_id || 'ridgeline_mk2') === vid);
  const vehParts = state.allParts.filter(p => (p.vehicle_id || 'ridgeline_mk2') === vid);
  const idxWb = buildFacetIndex(vehRuns, vehParts);
  const thisRec = idxWb.records.find(r => r.id === run.id);
  const cfdYawRec = thisRec
    ? idxWb.records.find(r => r.buildKey === thisRec.buildKey && Math.abs(r.yawDeg) >= 4.0 && Math.abs(r.run.metrics?.cs || 0) > 0.05)
    : null;
  const wbCfdMetrics = cfdYawRec
    ? { ...(run.metrics || {}), cs: cfdYawRec.run.metrics.cs, yaw_deg: cfdYawRec.yawDeg }
    : run.metrics;

  const res = analyzeWeightBalanceClient({
    modParts,
    partOffsets: run.config?.part_offsets || {},
    stance: st,
    weightOverrides: state.wbWeightOverrides,
    payloadCfg,
    cfdMetrics: wbCfdMetrics,
    vehicleDefaults: vspec,
  });

  // Mounted Accessory Weight Inputs
  const itemsHost = el('wb-items-table');
  const accItems = res.items.filter(it => it.editable);
  if (!accItems.length) {
    itemsHost.innerHTML = '<div class="empty-state">Stock build selected (0 aftermarket accessories).</div>';
  } else {
    itemsHost.innerHTML = accItems.map(it => `
      <div class="wb-item-row">
        <div>
          <div class="wb-item-name">${shortPartName(it.name)} ${it.is_roof_load ? '<span class="badge badge-warn" style="font-size:9px;padding:1px 5px;">ROOF</span>' : ''}</div>
          <div class="wb-item-arm">CG Height: ${(it.z_m * 39.37).toFixed(1)}" · Y: ${Math.abs(it.y_m) < 0.02 ? 'Center' : `${(it.y_m * 39.37).toFixed(1)}"`}</div>
        </div>
        <input type="number" class="wb-acc-wt" data-pid="${it.id}" value="${it.weight_lbs}" min="0" max="1000" step="1" />
      </div>
    `).join('');
    itemsHost.querySelectorAll('.wb-acc-wt').forEach(inp => {
      inp.addEventListener('change', () => {
        state.wbWeightOverrides[inp.dataset.pid] = Math.max(0, parseFloat(inp.value) || 0);
        refreshStabilityUI();
      });
    });
  }

  // Warnings
  const warnEl = el('wb-warnings');
  if (res.warnings.length) {
    warnEl.classList.remove('hidden');
    warnEl.innerHTML = res.warnings.map(w => `<div class="wb-warn-pill ${w.level}">${w.level === 'danger' ? '⚠' : '⚡'} ${w.msg}</div>`).join('');
  } else {
    warnEl.classList.add('hidden');
  }

  // Hero KPIs
  const s = res.summary;
  const latStr = Math.abs(s.cg_lat_in) < 0.05 ? 'Centered' : `${Math.abs(s.cg_lat_in).toFixed(1)}" ${s.cg_lat_in < 0 ? 'Drv' : 'Pass'}`;
  el('wb-kpis').innerHTML = [
    ['Gross Loaded Weight', `${Math.round(s.total_weight_lbs).toLocaleString()} lbs`, `${s.gvwr_pct}% GVWR · ${Math.round(s.payload_remaining_lbs)} lbs margin`, s.payload_remaining_lbs < 0 ? 'kpi-bad' : ''],
    ['3D CG Height (Z)', `${s.cg_height_in.toFixed(1)}"`, `${s.delta_cg_height_in >= 0 ? '+' : ''}${s.delta_cg_height_in.toFixed(2)}" vs stock · L/R: ${latStr}`, ''],
    ['Static Stability (SSF)', s.ssf.toFixed(3), `Stock ${s.stock_ssf.toFixed(3)} · Max corner ${s.max_corner_g.toFixed(2)} g`, s.ssf < 1.12 ? 'kpi-bad' : 'kpi-good'],
    ['Trail Tip-Over Angle', `${s.min_tip_dyn_deg.toFixed(1)}°`, `${s.delta_tip_dyn_deg.toFixed(1)}° vs stock · Roll ${s.roll_gradient_deg_per_g.toFixed(1)}°/g`, s.min_tip_dyn_deg < 38 ? 'kpi-bad' : 'kpi-good'],
    ['70 mph Straight Gust', `${s.gust_tip_70_straight_mph.toFixed(1)} mph`, `50% unload @ ${s.gust_warn_70_straight_mph} mph · 50mph=${s.side_force_70mph_50gust_lbf} lbf`, ''],
    [`70 mph Curve (${s.corner_g.toFixed(2)}g) Gust`, `${s.gust_tip_70_curve_mph.toFixed(1)} mph`, `75% warn @ ${s.gust_warn_70_curve_mph} mph · Lean ${s.roll_angle_curve_deg}°`, ''],
  ].map(([l, v, sub, cls]) => `<div class="kpi"><div class="kpi-label">${l}</div><div class="kpi-val ${cls}">${v}</div><div class="kpi-sub">${sub}</div></div>`).join('');

  const cfdCalBadge = cfdYawRec ? ` · ✓ CFD Crosswind Calibrated (${Math.abs(cfdYawRec.yawDeg)}° yaw)` : '';
  el('wb-sail-meta').textContent = `Side Sail Area: ${s.side_area_ft2} ft² (${s.side_area_m2} m²) · Wind CP Height: ${s.side_cp_height_in}" · Roof Load: ${s.roof_load_lbs} lbs${cfdCalBadge}`;
  el('wb-balance-bars').innerHTML = `
    <div class="wb-bar-card">
      <div class="wb-bar-labels"><span>Front Axle: ${Math.round(s.front_axle_lbs).toLocaleString()} lbs (${s.front_pct}%)</span><span>Rear Axle: ${Math.round(s.rear_axle_lbs).toLocaleString()} lbs (${s.rear_pct}%)</span></div>
      <div class="wb-bar-track"><div class="wb-bar-fill-a" style="width:${s.front_pct}%"></div><div class="wb-bar-fill-b" style="width:${s.rear_pct}%"></div></div>
      <div class="hint" style="margin-top:5px;">GAWR Limits: Front 3,197 lbs · Rear 3,263 lbs · CG Station ${s.cg_station_in.toFixed(1)}" aft of front axle</div>
    </div>
    <div class="wb-bar-card">
      <div class="wb-bar-labels"><span>Driver Side (L): ${Math.round(s.drv_side_lbs).toLocaleString()} lbs (${s.drv_pct}%)</span><span>Pass Side (R): ${Math.round(s.pass_side_lbs).toLocaleString()} lbs (${s.pass_pct}%)</span></div>
      <div class="wb-bar-track"><div class="wb-bar-fill-a" style="width:${s.drv_pct}%"></div><div class="wb-bar-fill-b" style="width:${s.pass_pct}%"></div></div>
      <div class="hint" style="margin-top:5px;">Effective Track: ${s.track_in.toFixed(1)}" · Lateral CG: ${latStr}</div>
    </div>
  `;

  // 1. Aircraft W&B CG Envelope
  const env = res.wb_envelope;
  const polyX = [...env.min_station_in, ...env.max_station_in.slice().reverse(), env.min_station_in[0]];
  const polyY = [...env.weights_lbs, ...env.weights_lbs.slice().reverse(), env.weights_lbs[0]];
  Plotly.react('wb-envelope-chart', [
    { x: polyX, y: polyY, fill: 'toself', fillcolor: 'rgba(34, 197, 94, 0.14)', line: { color: '#22c55e', width: 2 }, name: 'Safe Legal Envelope (GVWR & Axle GAWR)', mode: 'lines' },
    {
      x: [env.stock_point.station_in, env.loaded_point.station_in],
      y: [env.stock_point.weight_lbs, env.loaded_point.weight_lbs],
      mode: 'lines+markers+text',
      text: ['Stock Empty', 'Current Build'],
      textposition: ['bottom center', 'top center'],
      line: { color: '#38bdf8', width: 2.5, dash: 'dot' },
      marker: { size: [9, 13], color: ['#94a3b8', s.payload_remaining_lbs < 0 ? '#f43f5e' : '#38bdf8'], line: { color: '#fff', width: 1.5 } },
      name: 'CG Shift Vector',
    },
  ], {
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117', font: { color: '#cbd5e1', size: 11 },
    margin: { l: 60, r: 20, t: 15, b: 42 },
    xaxis: { title: 'CG Station [inches aft of Front Axle] (Left = Nose Heavy · Right = Tail Heavy)', gridcolor: '#1e293b' },
    yaxis: { title: 'Total Gross Vehicle Weight [lbs]', gridcolor: '#1e293b' },
    legend: { orientation: 'h', y: 1.15 },
  }, { displayModeBar: false, responsive: true });

  // 2 & 3. Crosswind Gust Rollover Contour Maps
  const cw = res.crosswind_envelope;
  const contourScale = [[0, '#14532d'], [0.4, '#22c55e'], [0.65, '#eab308'], [0.85, '#f97316'], [1.0, '#dc2626']];
  const makeContour = (zGrid, titleTxt) => [{
    type: 'contour', x: cw.speeds_mph, y: cw.gusts_mph, z: zGrid, zmin: 0, zmax: 100,
    colorscale: contourScale,
    contours: { start: 25, end: 100, size: 25, showlabels: true, labelfont: { size: 11, color: '#fff' } },
    colorbar: { title: 'Unload %', thickness: 14 },
  }];
  const cwLayout = (titleTxt) => ({
    title: { text: titleTxt, font: { size: 11.5, color: '#e2e8f0' } },
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117', font: { color: '#cbd5e1', size: 11 },
    margin: { l: 55, r: 20, t: 34, b: 40 },
    xaxis: { title: 'Truck Highway Speed [mph]' },
    yaxis: { title: '90° Crosswind Gust [mph]' },
  });
  Plotly.react('wb-gust-straight-chart', makeContour(cw.unloading_straight_pct), cwLayout('Straight Highway (0.0 g) — 100% = Windward Wheel Lift'), { displayModeBar: false, responsive: true });
  Plotly.react('wb-gust-curve-chart', makeContour(cw.unloading_curve_035g_pct), cwLayout(`Highway Curve (${cw.corner_g.toFixed(2)} g) + Crosswind Gust`), { displayModeBar: false, responsive: true });
}

// ---------- Boot & Event Bindings ----------
function pickDefaultStockRun() {
  const ultBase = state.runs.find(r => {
    const mods = (r.part_ids || []).filter(id => state.partsById.get(id)?.role !== 'base' && id !== '2dba0a5255');
    return mods.length === 0 && stanceKeyFromConfig(r.config) === 'stock' && r.preset === 'ultimate';
  });
  const anyBase = state.runs.find(r => {
    const mods = (r.part_ids || []).filter(id => state.partsById.get(id)?.role !== 'base' && id !== '2dba0a5255');
    return mods.length === 0 && stanceKeyFromConfig(r.config) === 'stock';
  });
  return ultBase || anyBase || state.runs[0];
}

function bindEvents() {
  document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // Faceted Configurator controls
  document.querySelectorAll('#facet-tier-pills .facet-tier-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetTier = btn.dataset.tier;
      state.facetShowAllMatches = false;
      updateFacetConfiguredFlag();
      renderFacetConfigurator();
    });
  });
  el('btn-facet-reset')?.addEventListener('click', () => {
    state.hasUserConfigured = false;
    state.facetVehicle = null;
    state.facetMake = null;
    state.facetStance = null;
    state.facetPartIds.clear();
    state.facetTier = 'all';
    state.facetSpeed = 'all';
    state.facetYaw = 'all';
    state.facetShowAllMatches = false;
    renderFacetConfigurator();
  });

  // Tab 3: Mega Chart of Doom controls
  el('mega-search')?.addEventListener('input', (e) => {
    state.mega.search = e.target.value || '';
    renderMegaChart();
  });
  document.querySelectorAll('#mega-tier-pills .facet-tier-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.mega.tier = btn.dataset.mtier;
      document.querySelectorAll('#mega-tier-pills .facet-tier-btn').forEach(b => b.classList.toggle('active', b === btn));
      renderMegaChart();
    });
  });
  el('btn-mega-csv')?.addEventListener('click', exportMegaChartCsv);

  el('winners-ref-mpg')?.addEventListener('change', renderWinnersTab);

  // Results & Stability navigation
  el('btn-res-back-config')?.addEventListener('click', () => switchTab('compare'));
  el('btn-wb-back-config')?.addEventListener('click', () => switchTab('compare'));
  el('btn-wb-back-results')?.addEventListener('click', () => switchTab('results'));
  el('btn-res-open-wb')?.addEventListener('click', () => {
    if (state.activeRunId) state.wbRunId = state.activeRunId;
    switchTab('stability');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });

  // Stability tab
  for (const id of ['wb-curb', 'wb-driver', 'wb-fpass', 'wb-rpass', 'wb-bed-cargo', 'wb-roof-cargo', 'wb-corner-g']) {
    el(id)?.addEventListener('change', refreshStabilityUI);
  }
  el('btn-wb-recalc')?.addEventListener('click', refreshStabilityUI);
  el('btn-wb-reset')?.addEventListener('click', () => {
    state.wbWeightOverrides = {};
    refreshStabilityUI();
  });

  // Lightbox
  el('img-lightbox')?.addEventListener('click', (e) => {
    if (e.target.closest('.lightbox-nav') || e.target.closest('#lb-slice-bar')) return;
    closeLightbox();
  });
  el('lb-close-btn')?.addEventListener('click', (e) => { e.stopPropagation(); closeLightbox(); });
  document.querySelectorAll('.lb-group-btn').forEach(btn => {
    btn.addEventListener('click', (e) => { e.stopPropagation(); state.lbSlice.group = btn.dataset.group; renderSliceLightbox(); });
  });
  document.querySelectorAll('.lb-field-btn').forEach(btn => {
    btn.addEventListener('click', (e) => { e.stopPropagation(); state.lbSlice.field = btn.dataset.field; renderSliceLightbox(); });
  });
  el('lb-prev')?.addEventListener('click', (e) => {
    e.stopPropagation();
    if (state.lbSlice.active) stepSliceLightbox(-1);
    else { state.lightboxIndex = (state.lightboxIndex - 1 + state.lightboxItems.length) % state.lightboxItems.length; updateGalleryLightbox(); }
  });
  el('lb-next')?.addEventListener('click', (e) => {
    e.stopPropagation();
    if (state.lbSlice.active) stepSliceLightbox(1);
    else { state.lightboxIndex = (state.lightboxIndex + 1) % state.lightboxItems.length; updateGalleryLightbox(); }
  });

  // 3D Viewer Modal
  el('v3d-close')?.addEventListener('click', close3DViewer);
  el('viewer3d-modal')?.addEventListener('click', (e) => { if (e.target === el('viewer3d-modal')) close3DViewer(); });
  for (const id of ['v3d-field', 'v3d-y-slice', 'v3d-z-slice', 'v3d-chk-truck', 'v3d-chk-truck-solid', 'v3d-chk-wake', 'v3d-chk-wire', 'v3d-opacity', 'v3d-contrast']) {
    el(id)?.addEventListener('change', refreshV3DScene);
  }
  el('v3d-contrast')?.addEventListener('input', refreshV3DScene);
  document.querySelectorAll('.v3d-rake-chk').forEach(c => c.addEventListener('change', refreshV3DScene));
  el('v3d-rakes-all')?.addEventListener('click', () => { document.querySelectorAll('.v3d-rake-chk').forEach(c => { c.checked = true; }); refreshV3DScene(); });
  el('v3d-rakes-vert')?.addEventListener('click', () => { document.querySelectorAll('.v3d-rake-chk').forEach(c => { c.checked = c.value.startsWith('rake_v'); }); refreshV3DScene(); });
  el('v3d-rakes-horiz')?.addEventListener('click', () => { document.querySelectorAll('.v3d-rake-chk').forEach(c => { c.checked = c.value.startsWith('rake_h'); }); refreshV3DScene(); });
  el('v3d-rakes-none')?.addEventListener('click', () => { document.querySelectorAll('.v3d-rake-chk').forEach(c => { c.checked = false; }); refreshV3DScene(); });
  document.querySelectorAll('[data-v3d-cam]').forEach(btn => btn.addEventListener('click', () => setV3DCamera(btn.dataset.v3dCam)));

  window.addEventListener('keydown', (e) => {
    if (!el('img-lightbox')?.classList.contains('hidden')) {
      if (e.key === 'Escape') closeLightbox();
      else if (e.key === 'ArrowLeft') el('lb-prev').click();
      else if (e.key === 'ArrowRight') el('lb-next').click();
    } else if (!el('viewer3d-modal')?.classList.contains('hidden')) {
      if (e.key === 'Escape') close3DViewer();
    }
  });
}

// ---------- TAB 3: MEGA CHART OF DOOM (COMPLETE SORTABLE RUNS MATRIX + ANALYSIS DETAILS + CSV EXPORT) ----------
const MEGA_COLUMNS = [
  { id: 'vehicle', label: 'Vehicle', type: 'text', defaultDir: 'asc', sticky: 2 },
  { id: 'tier', label: 'Mesh Tier', type: 'tier', defaultDir: 'desc' },
  { id: 'analysis_method', label: 'Analysis / Solver', type: 'text', defaultDir: 'asc' },
  { id: 'cells_m', label: 'Cells (M)', type: 'num', defaultDir: 'desc' },
  { id: 'road_wheels', label: 'Road & Wheels', type: 'text', defaultDir: 'asc' },
  { id: 'acoustics_mode', label: 'Acoustics', type: 'text', defaultDir: 'asc' },
  { id: 'speed_mph', label: 'Speed', type: 'num', defaultDir: 'desc', unit: 'mph' },
  { id: 'yaw_deg', label: 'Yaw', type: 'num', defaultDir: 'asc', unit: '°' },
  { id: 'stance', label: 'Stance (Lift & Tires)', type: 'mod', defaultDir: 'asc' },
  { id: 'covers', label: 'Bed Cover / Camper', type: 'mod', defaultDir: 'asc' },
  { id: 'bed_racks', label: 'Bed Rack', type: 'mod', defaultDir: 'asc' },
  { id: 'roof_racks', label: 'Roof Rack', type: 'mod', defaultDir: 'asc' },
  { id: 'cargo_tents', label: 'Tent / Cargo', type: 'mod', defaultDir: 'asc' },
  { id: 'exterior_hitch', label: 'Exterior / Armor / Hitch', type: 'mod', defaultDir: 'asc' },
  { id: 'est_mpg', label: 'Est. Hwy MPG', type: 'num', defaultDir: 'desc' },
  { id: 'delta_mpg', label: 'MPG Δ', type: 'num', defaultDir: 'desc' },
  { id: 'drag_n', label: 'Drag (N)', type: 'num', defaultDir: 'asc' },
  { id: 'delta_drag_n', label: 'Drag Δ (N)', type: 'num', defaultDir: 'asc' },
  { id: 'drag_lbf', label: 'Drag (lbf)', type: 'num', defaultDir: 'asc' },
  { id: 'cd', label: 'Cd', type: 'num', defaultDir: 'asc' },
  { id: 'cda_m2', label: 'CdA (m²)', type: 'num', defaultDir: 'asc' },
  { id: 'ref_area_m2', label: 'Area (m²)', type: 'num', defaultDir: 'asc' },
  { id: 'aero_power_hp', label: 'Aero HP', type: 'num', defaultDir: 'asc' },
  { id: 'lift_n', label: 'Lift (N)', type: 'num', defaultDir: 'asc' },
  { id: 'cl', label: 'Cl', type: 'num', defaultDir: 'asc' },
  { id: 'side_force_n', label: 'Side (N)', type: 'num', defaultDir: 'desc' },
  { id: 'cs', label: 'Cs', type: 'num', defaultDir: 'desc' },
  { id: 'noise_db', label: 'Noise (dB)', type: 'num', defaultDir: 'asc' },
];

function describeAnalysisMethod(preset, acAvailable) {
  if (preset === 'ultimate' || acAvailable) return 'RANS + Transient IDDES (L4 + 3 Prism)';
  if (preset === 'fine_aero') return 'Steady k-ω SST RANS (Ultra-Fine + Prism)';
  if (preset === 'eng_aero') return 'Steady k-ω SST RANS (2x + 3 Prism)';
  return 'Steady k-ω SST RANS (Quick Screen)';
}

function buildMegaRows() {
  const allPartsMap = state.allPartsById;
  const vehMap = state.vehiclesById;

  return (state.allRuns || []).map(r => {
    const vid = r.vehicle_id || 'ridgeline_mk2';
    const vspec = vehMap.get(vid) || { short_name: vid, ref_mpg: 21.0 };
    const m = r.metrics || {};
    const pi = presetInfo(r.preset);
    const speedMph = Math.round(parseFloat(r.config?.speed_mph ?? 70) || 70);
    const rawYaw = Math.round((parseFloat(r.config?.yaw_deg ?? 0) || 0) * 10) / 10;
    const yawDeg = Object.is(rawYaw, -0) || Math.abs(rawYaw) < 0.05 ? 0 : rawYaw;

    // Group mounted accessories by class
    const buckets = { covers: [], bed_racks: [], roof_racks: [], cargo_tents: [], exterior_hitch: [] };
    const modIds = getRunModPartIds(r, allPartsMap);
    for (const pid of modIds) {
      const p = allPartsMap.get(pid);
      if (!p) continue;
      const grp = classifyPartFacet(p);
      if (buckets[grp]) buckets[grp].push(shortPartName(p.name));
    }
    for (const k of Object.keys(buckets)) buckets[k].sort((a, b) => a.localeCompare(b));

    const stKey = stanceKeyFromConfig(r.config);
    const stanceTxt = stKey === 'stock' ? '' : stanceLabelFromKey(stKey, vid);

    // Honest MPG & ΔDrag vs this vehicle's true same-speed 0° stock baseline (with explicit reasons when N/A or not run!)
    const { estMpg, deltaMpg, deltaDragN, mpgReason, dragDeltaReason } = computeAeroMpgDelta(r, allPartsMap);

    const ac = m.acoustics || {};
    const noiseDb = ac.max_oaspl_dba != null ? Number(ac.max_oaspl_dba) : (ac.broadband_roof_peak_db != null ? Number(ac.broadband_roof_peak_db) : null);
    const analysisMethod = describeAnalysisMethod(r.preset, Boolean(ac.available));
    const roadWheels = m.rotating_wheels ? 'Moving Road + Spinning Wheels' : 'Static Road / Wheels';
    const acousticsMode = ac.available ? 'IDDES Virtual Mics (WAV)' : (ac.broadband_roof_peak_db != null ? 'Proudman Broadband Est.' : 'Not run');

    const row = {
      id: r.id,
      vehicle_id: vid,
      vehicle: vspec.short_name || vspec.name || vid,
      preset: r.preset,
      tier: pi.short,
      tierRank: pi.tier,
      tierCls: pi.cls,
      analysis_method: analysisMethod,
      cells_m: m.cell_count != null ? Number(m.cell_count) / 1e6 : null,
      road_wheels: roadWheels,
      acoustics_mode: acousticsMode,
      has_3d: Boolean(r.has_3d),
      speed_mph: speedMph,
      yaw_deg: yawDeg,
      stance: stanceTxt,
      covers: buckets.covers.join(', '),
      bed_racks: buckets.bed_racks.join(', '),
      roof_racks: buckets.roof_racks.join(', '),
      cargo_tents: buckets.cargo_tents.join(', '),
      exterior_hitch: buckets.exterior_hitch.join(', '),
      est_mpg: estMpg,
      delta_mpg: deltaMpg,
      mpg_reason: mpgReason,
      drag_n: m.drag_n != null ? Number(m.drag_n) : null,
      delta_drag_n: deltaDragN,
      drag_delta_reason: dragDeltaReason,
      drag_lbf: m.drag_lbf != null ? Number(m.drag_lbf) : (m.drag_n != null ? Number(m.drag_n) * 0.224809 : null),
      cd: m.cd != null ? Number(m.cd) : null,
      cda_m2: m.cda_m2 != null ? Number(m.cda_m2) : (m.cd != null && m.ref_area_m2 != null ? Number(m.cd) * Number(m.ref_area_m2) : null),
      ref_area_m2: m.ref_area_m2 != null ? Number(m.ref_area_m2) : null,
      aero_power_hp: m.aero_power_hp != null ? Number(m.aero_power_hp) : null,
      lift_n: m.lift_n != null ? Number(m.lift_n) : null,
      cl: m.cl != null ? Number(m.cl) : null,
      side_force_n: m.side_force_n != null ? Number(m.side_force_n) : null,
      cs: m.cs != null ? Number(m.cs) : null,
      noise_db: noiseDb,
      title: canonicalBuildTitle(r, allPartsMap),
    };
    row._searchBlob = [
      row.id, row.vehicle, row.tier, row.analysis_method, row.road_wheels, row.acoustics_mode,
      `${row.speed_mph}mph`, `${row.yaw_deg}deg`,
      row.stance, row.covers, row.bed_racks, row.roof_racks, row.cargo_tents, row.exterior_hitch,
    ].join(' ').toLowerCase();
    return row;
  });
}

const MEGA_MOD_COL_IDS = ['stance', 'covers', 'bed_racks', 'roof_racks', 'cargo_tents', 'exterior_hitch'];

const MEGA_MOD_SHORT = {
  stance: 'Stance',
  covers: 'Bed Cover',
  bed_racks: 'Bed Rack',
  roof_racks: 'Roof Rack',
  cargo_tents: 'Tent / Cargo',
  exterior_hitch: 'Exterior / Hitch',
};

function getVisibleMegaColumns() {
  const exp = state.mega.expanded;
  const openMods = state.mega.openModCols;
  const anyModOpen = MEGA_MOD_COL_IDS.some(id => openMods[id]);
  const allModsOpen = MEGA_MOD_COL_IDS.every(id => openMods[id]);
  const colById = new Map(MEGA_COLUMNS.map(c => [c.id, c]));
  const cols = [];

  // 1. Vehicle (always sticky)
  cols.push(colById.get('vehicle'));

  // 2. Mesh Tier + collapsible Analysis Details (4 cols)
  cols.push({
    ...colById.get('tier'),
    expandGroup: 'analysis',
    expandCount: 4,
    isExpanded: exp.analysis,
    expandTitle: exp.analysis ? 'Collapse analysis detail columns' : 'Open Solver, Cells (M), Road & Wheels, Acoustics',
  });
  if (exp.analysis) {
    for (const id of ['analysis_method', 'cells_m', 'road_wheels', 'acoustics_mode']) {
      cols.push({ ...colById.get(id), isDetailCol: true });
    }
  }

  // 3. Speed & Yaw (always compact)
  cols.push(colById.get('speed_mph'));
  cols.push(colById.get('yaw_deg'));

  // 4. Stance & Accessories: either compact "Build / Mods" summary (+6) OR whichever individual mod columns are opened!
  if (!anyModOpen) {
    cols.push({
      id: 'title',
      label: 'Build / Mods',
      type: 'text',
      defaultDir: 'asc',
      expandGroup: 'all_mods',
      expandCount: 6,
      isExpanded: false,
      expandTitle: 'Open all 6 Stance & Accessory class columns (or pick single columns above)',
    });
  } else {
    let firstMod = true;
    for (const id of MEGA_MOD_COL_IDS) {
      if (!openMods[id]) continue;
      cols.push({
        ...colById.get(id),
        isDetailCol: true,
        expandGroup: firstMod ? 'all_mods' : null,
        expandCount: allModsOpen ? 6 : MEGA_MOD_COL_IDS.filter(k => !openMods[k]).length,
        isExpanded: allModsOpen,
        expandTitle: allModsOpen ? 'Collapse Stance & Accessories back to Build / Mods summary' : 'Open remaining accessory class columns',
      });
      firstMod = false;
    }
  }

  // 5. Est. Hwy MPG & MPG Δ
  cols.push(colById.get('est_mpg'));
  cols.push(colById.get('delta_mpg'));

  // 6. Drag (N) & Drag Δ (N) + collapsible Drag / Cd / HP details (5 cols)
  cols.push(colById.get('drag_n'));
  cols.push({
    ...colById.get('delta_drag_n'),
    expandGroup: 'drag_detail',
    expandCount: 5,
    isExpanded: exp.drag_detail,
    expandTitle: exp.drag_detail ? 'Collapse Drag (lbf), Cd, CdA, Area, Aero HP' : 'Open Drag (lbf), Cd, CdA (m²), Area (m²), Aero HP',
  });
  if (exp.drag_detail) {
    for (const id of ['drag_lbf', 'cd', 'cda_m2', 'ref_area_m2', 'aero_power_hp']) {
      cols.push({ ...colById.get(id), isDetailCol: true });
    }
  }

  // 7. Lift / Side / Noise (5 cols) — collapsed stub OR expanded!
  if (!exp.forces_noise) {
    cols.push({
      id: '__stub_forces_noise',
      label: 'Lift / Side / Noise',
      type: 'stub',
      expandGroup: 'forces_noise',
      expandCount: 5,
      isExpanded: false,
      expandTitle: 'Open Lift (N), Cl, Side (N), Cs, Noise (dB)',
    });
  } else {
    cols.push({
      ...colById.get('lift_n'),
      isDetailCol: true,
      expandGroup: 'forces_noise',
      expandCount: 5,
      isExpanded: true,
      expandTitle: 'Collapse Lift, Side Force & Noise columns',
    });
    for (const id of ['cl', 'side_force_n', 'cs', 'noise_db']) {
      cols.push({ ...colById.get(id), isDetailCol: true });
    }
  }

  return cols;
}

function toggleMegaGroup(grp) {
  if (grp === 'all_mods') {
    const allOpen = MEGA_MOD_COL_IDS.every(id => state.mega.openModCols[id]);
    for (const id of MEGA_MOD_COL_IDS) state.mega.openModCols[id] = !allOpen;
  } else if (grp in state.mega.expanded) {
    state.mega.expanded[grp] = !state.mega.expanded[grp];
  }
  renderMegaChart();
}

function renderMegaColBar() {
  const bar = el('mega-col-bar');
  if (!bar) return;
  const exp = state.mega.expanded;
  const openMods = state.mega.openModCols;
  const allOpen = exp.analysis && exp.drag_detail && exp.forces_noise && MEGA_MOD_COL_IDS.every(id => openMods[id]);
  const allCompact = !exp.analysis && !exp.drag_detail && !exp.forces_noise && MEGA_MOD_COL_IDS.every(id => !openMods[id]);

  bar.innerHTML = `
    <span class="mega-col-bar-label">Columns:</span>
    <button type="button" class="mega-col-chip${exp.analysis ? ' open' : ''}" data-mgrp="analysis">${exp.analysis ? '−' : '+'} Mesh &amp; Analysis (4)</button>
    <button type="button" class="mega-col-chip${exp.drag_detail ? ' open' : ''}" data-mgrp="drag_detail">${exp.drag_detail ? '−' : '+'} Cd / CdA / HP (5)</button>
    <button type="button" class="mega-col-chip${exp.forces_noise ? ' open' : ''}" data-mgrp="forces_noise">${exp.forces_noise ? '−' : '+'} Lift / Side / Noise (5)</button>
    <span class="mega-col-sep"></span>
    ${MEGA_MOD_COL_IDS.map(id => `
      <button type="button" class="mega-col-chip${openMods[id] ? ' open' : ''}" data-mmod="${id}">${openMods[id] ? '✓ ' : '+ '}${MEGA_MOD_SHORT[id]}</button>
    `).join('')}
    <span style="margin-left:auto;display:inline-flex;gap:6px;">
      <button type="button" class="btn-xs" id="btn-mega-compact" ${allCompact ? 'disabled style="opacity:0.45;"' : ''}>Compact View</button>
      <button type="button" class="btn-xs" id="btn-mega-expand-all" ${allOpen ? 'disabled style="opacity:0.45;"' : ''}>Expand All</button>
    </span>
  `;

  bar.querySelectorAll('[data-mgrp]').forEach(btn => {
    btn.addEventListener('click', () => toggleMegaGroup(btn.dataset.mgrp));
  });
  bar.querySelectorAll('[data-mmod]').forEach(btn => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.mmod;
      state.mega.openModCols[id] = !state.mega.openModCols[id];
      renderMegaChart();
    });
  });
  el('btn-mega-compact')?.addEventListener('click', () => {
    state.mega.expanded.analysis = false;
    state.mega.expanded.drag_detail = false;
    state.mega.expanded.forces_noise = false;
    for (const id of MEGA_MOD_COL_IDS) state.mega.openModCols[id] = false;
    renderMegaChart();
  });
  el('btn-mega-expand-all')?.addEventListener('click', () => {
    state.mega.expanded.analysis = true;
    state.mega.expanded.drag_detail = true;
    state.mega.expanded.forces_noise = true;
    for (const id of MEGA_MOD_COL_IDS) state.mega.openModCols[id] = true;
    renderMegaChart();
  });
}

function getFilteredSortedMegaRows() {
  let rows = buildMegaRows();
  if (state.mega.vehicle !== 'all') {
    rows = rows.filter(r => r.vehicle_id === state.mega.vehicle);
  }
  if (state.mega.tier !== 'all') {
    rows = rows.filter(r => r.preset === state.mega.tier);
  }
  const q = (state.mega.search || '').trim().toLowerCase();
  if (q) {
    const terms = q.split(/\s+/).filter(Boolean);
    rows = rows.filter(r => terms.every(t => r._searchBlob.includes(t)));
  }

  const colDef = MEGA_COLUMNS.find(c => c.id === state.mega.sortCol)
    || (state.mega.sortCol === 'title' ? { id: 'title', label: 'Build / Mods', type: 'text', defaultDir: 'asc' } : MEGA_COLUMNS.find(c => c.id === 'drag_n'));
  const dir = state.mega.sortDir === 'desc' ? -1 : 1;

  rows.sort((a, b) => {
    const va = a[colDef.id];
    const vb = b[colDef.id];
    if (colDef.type === 'mod') {
      // Sort by presence first (present ALWAYS grouped at top), then alphabetical!
      const pa = va && va.length > 0 ? 1 : 0;
      const pb = vb && vb.length > 0 ? 1 : 0;
      if (pa !== pb) return pb - pa; // present before absent
      if (pa === 0 && pb === 0) return (a.drag_n ?? 1e9) - (b.drag_n ?? 1e9);
      const cmp = va.localeCompare(vb, undefined, { numeric: true, sensitivity: 'base' });
      if (cmp !== 0) return cmp * dir;
      return (a.drag_n ?? 1e9) - (b.drag_n ?? 1e9);
    }
    if (colDef.type === 'tier') {
      if (a.tierRank !== b.tierRank) return (a.tierRank - b.tierRank) * dir;
      return (a.drag_n ?? 1e9) - (b.drag_n ?? 1e9);
    }
    if (colDef.type === 'text') {
      const cmp = String(va || '').localeCompare(String(vb || ''));
      if (cmp !== 0) return cmp * dir;
      return (a.drag_n ?? 1e9) - (b.drag_n ?? 1e9);
    }
    // Numeric: nulls always at bottom
    const na = va == null || Number.isNaN(va);
    const nb = vb == null || Number.isNaN(vb);
    if (na && nb) return 0;
    if (na) return 1;
    if (nb) return -1;
    if (va !== vb) return (va - vb) * dir;
    return a.id.localeCompare(b.id);
  });
  return { rows, colDef };
}

function renderMegaChart() {
  const wrap = el('mega-table-wrap');
  const vehHost = el('mega-veh-pills');
  if (!wrap) return;

  if (vehHost) {
    const allCount = (state.allRuns || []).length;
    const vehBtns = [
      `<button type="button" class="facet-tier-btn${state.mega.vehicle === 'all' ? ' active' : ''}" data-mveh="all">All Vehicles (${allCount})</button>`,
      ...(state.vehicles || []).map(v => {
        const c = (state.allRuns || []).filter(r => (r.vehicle_id || 'ridgeline_mk2') === v.id).length;
        return `<button type="button" class="facet-tier-btn${state.mega.vehicle === v.id ? ' active' : ''}" data-mveh="${v.id}">${v.short_name || v.name} (${c})</button>`;
      }),
    ];
    vehHost.innerHTML = vehBtns.join('');
    vehHost.querySelectorAll('[data-mveh]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.mega.vehicle = btn.dataset.mveh;
        renderMegaChart();
      });
    });
  }

  renderMegaColBar();

  const visibleCols = getVisibleMegaColumns();
  const { rows, colDef } = getFilteredSortedMegaRows();
  const totalCount = (state.allRuns || []).length;
  if (el('mega-count-badge')) {
    el('mega-count-badge').textContent = rows.length === totalCount
      ? `${totalCount} Runs`
      : `${rows.length} of ${totalCount} Runs`;
  }
  if (el('mega-sort-readout')) {
    const dirTxt = colDef.type === 'mod'
      ? (state.mega.sortDir === 'asc' ? 'Present first · A→Z' : 'Present first · Z→A')
      : (state.mega.sortDir === 'asc' ? 'Low → High' : 'High → Low');
    el('mega-sort-readout').textContent = `Sorted by ${colDef.label} (${dirTxt})`;
  }

  const fmtNum = (v, d = 1, signed = false, emptyLabel = 'Not run', emptyTip = '') => {
    if (v == null || Number.isNaN(v)) {
      const tip = emptyTip ? ` title="${emptyTip.replace(/"/g, '&quot;')}"` : '';
      return `<span class="mega-na-reason"${tip}>${emptyLabel}</span>`;
    }
    const prefix = signed && v > 0 ? '+' : '';
    return `${prefix}${v.toFixed(d)}`;
  };
  const fmtMod = (txt) => txt
    ? `<td class="mod-cell" title="${txt.replace(/"/g, '&quot;')}">${txt}</td>`
    : `<td class="is-absent">—</td>`;

  const renderCell = (r, c) => {
    const yawTxt = Math.abs(r.yaw_deg) < 0.05 ? '0°' : `${r.yaw_deg > 0 ? '+' : ''}${r.yaw_deg}°`;
    const dDragCls = r.delta_drag_n == null ? '' : (r.delta_drag_n < -1 ? 'kpi-good' : (r.delta_drag_n > 5 ? 'kpi-bad' : ''));
    const dMpgCls = r.delta_mpg == null ? '' : (r.delta_mpg > 0.02 ? 'kpi-good' : (r.delta_mpg < -0.05 ? 'kpi-bad' : ''));
    switch (c.id) {
      case 'vehicle': return `<td class="sticky-col-2" style="font-weight:700;color:#f1f5f9;">${r.vehicle}</td>`;
      case 'tier': return `<td><span class="tier-badge ${r.tierCls}">${r.tier}</span></td>`;
      case 'analysis_method': return `<td style="color:#cbd5e1;">${r.analysis_method}</td>`;
      case 'cells_m': return `<td class="num">${fmtNum(r.cells_m, 2, false, 'Not recorded')}</td>`;
      case 'road_wheels': return `<td style="color:#cbd5e1;">${r.road_wheels}</td>`;
      case 'acoustics_mode': return `<td style="color:#cbd5e1;">${r.acoustics_mode}</td>`;
      case 'speed_mph': return `<td class="num">${r.speed_mph} mph</td>`;
      case 'yaw_deg': return `<td class="num" style="${Math.abs(r.yaw_deg) >= 0.5 ? 'color:#fbbf24;font-weight:700;' : ''}">${yawTxt}</td>`;
      case 'title': return `<td class="mod-cell" style="max-width:240px;" title="${r.title.replace(/"/g, '&quot;')}">${r.title}</td>`;
      case 'stance':
      case 'covers':
      case 'bed_racks':
      case 'roof_racks':
      case 'cargo_tents':
      case 'exterior_hitch': return fmtMod(r[c.id]);
      case 'est_mpg': return `<td class="num ${dMpgCls}" style="font-weight:700;">${fmtNum(r.est_mpg, 2, false, r.mpg_reason || 'Not run', r.mpg_reason === 'Base not run' ? '70 mph / 0° stock baseline for this truck has not completed yet' : 'Highway MPG is calibrated at 70 mph and ≤45° yaw')}</td>`;
      case 'delta_mpg': return `<td class="num ${dMpgCls}">${fmtNum(r.delta_mpg, 2, true, r.mpg_reason || 'Not run')}</td>`;
      case 'drag_n': return `<td class="num" style="font-weight:700;">${fmtNum(r.drag_n, 1)}</td>`;
      case 'delta_drag_n': return `<td class="num ${dDragCls}">${fmtNum(r.delta_drag_n, 1, true, r.drag_delta_reason || 'Not run')}</td>`;
      case 'drag_lbf': return `<td class="num">${fmtNum(r.drag_lbf, 1)}</td>`;
      case 'cd': return `<td class="num">${fmtNum(r.cd, 4)}</td>`;
      case 'cda_m2': return `<td class="num">${fmtNum(r.cda_m2, 3)}</td>`;
      case 'ref_area_m2': return `<td class="num">${fmtNum(r.ref_area_m2, 3)}</td>`;
      case 'aero_power_hp': return `<td class="num">${fmtNum(r.aero_power_hp, 1)}</td>`;
      case 'lift_n': return `<td class="num">${fmtNum(r.lift_n, 1)}</td>`;
      case 'cl': return `<td class="num">${fmtNum(r.cl, 4)}</td>`;
      case 'side_force_n': return `<td class="num">${fmtNum(r.side_force_n, 1)}</td>`;
      case 'cs': return `<td class="num">${fmtNum(r.cs, 4)}</td>`;
      case 'noise_db': return `<td class="num">${fmtNum(r.noise_db, 1, false, 'Not run', 'Acoustic analysis not run on this case')}</td>`;
      case '__stub_forces_noise': {
        const nTxt = r.noise_db != null ? `${r.noise_db.toFixed(0)} dB` : '<span class="mega-na-reason">Not run</span>';
        return `<td class="mega-collapsed-stub-cell" data-mexp="forces_noise" title="Click to expand Lift, Side Force &amp; Noise">${nTxt}</td>`;
      }
      default: return `<td><span class="mega-na-reason">Not run</span></td>`;
    }
  };

  const thHtml = [
    `<th scope="col" class="sticky-col-1" style="width:78px;">View</th>`,
    ...visibleCols.map(c => {
      if (c.type === 'stub') {
        return `<th scope="col" class="mega-collapsed-stub" data-mexp="${c.expandGroup}" title="${c.expandTitle}">${c.label}<span class="mega-th-expand">+${c.expandCount}</span></th>`;
      }
      const isAct = state.mega.sortCol === c.id;
      const ariaSort = isAct ? (state.mega.sortDir === 'asc' ? 'ascending' : 'descending') : 'none';
      const arrow = isAct ? `<span class="mega-sort-arrow" aria-hidden="true">${state.mega.sortDir === 'asc' ? '▲' : '▼'}</span>` : '';
      const cls = [
        'sortable',
        c.type === 'num' ? 'num' : '',
        c.sticky === 2 ? 'sticky-col-2' : '',
        c.isDetailCol ? 'mega-detail-col' : '',
        isAct ? 'sort-active' : '',
      ].filter(Boolean).join(' ');
      const title = c.type === 'mod'
        ? `Sort by ${c.label}: present items first, then A→Z / Z→A`
        : `Sort by ${c.label}`;
      const expBtn = c.expandGroup
        ? `<button type="button" class="mega-th-expand${c.isExpanded ? ' is-open' : ''}" data-mexp="${c.expandGroup}" title="${c.expandTitle}" aria-expanded="${c.isExpanded ? 'true' : 'false'}">${c.isExpanded ? '−' : `+${c.expandCount}`}</button>`
        : '';
      return `<th scope="col" aria-sort="${ariaSort}" class="${cls}" data-msort="${c.id}" title="${title}">${c.label}${arrow}${expBtn}</th>`;
    }),
  ].join('');

  const bodyHtml = rows.length
    ? rows.map(r => `
      <tr data-mrun="${r.id}" data-mvid="${r.vehicle_id}">
        <td class="sticky-col-1">
          <div class="mega-act-btns">
            <button type="button" class="mega-act-btn" data-mopen="${r.id}" title="Open slices, 3D streamers &amp; W&amp;B">Select →</button>
          </div>
        </td>
        ${visibleCols.map(c => renderCell(r, c)).join('')}
      </tr>
    `).join('')
    : `<tr><td colspan="${visibleCols.length + 1}" style="text-align:center;padding:24px;color:var(--muted);">No runs match this filter.</td></tr>`;

  wrap.innerHTML = `
    <table class="mega-table" aria-label="Boxfish OpenFOAM CFD Wind Tunnel Results Matrix">
      <caption class="sr-only">Complete OpenFOAM 3D CFD aerodynamics results across 2020 Honda Ridgeline and 2024 Toyota Tacoma configurations, including solver tier, mesh cell count, speed, yaw angle, mounted accessories, estimated highway MPG, drag force, Cd, CdA, lift, side force, and wind noise.</caption>
      <thead><tr>${thHtml}</tr></thead>
      <tbody>${bodyHtml}</tbody>
    </table>
  `;

  wrap.querySelectorAll('[data-mexp]').forEach(elBtn => {
    elBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleMegaGroup(elBtn.dataset.mexp);
    });
  });

  wrap.querySelectorAll('th[data-msort]').forEach(th => {
    th.addEventListener('click', () => {
      const colId = th.dataset.msort;
      if (state.mega.sortCol === colId) {
        state.mega.sortDir = state.mega.sortDir === 'asc' ? 'desc' : 'asc';
      } else {
        const def = MEGA_COLUMNS.find(c => c.id === colId) || { defaultDir: 'asc' };
        state.mega.sortCol = colId;
        state.mega.sortDir = def.defaultDir || 'asc';
      }
      renderMegaChart();
    });
  });

  wrap.querySelectorAll('[data-mopen]').forEach(btn => {
    btn.addEventListener('click', () => openRunInSlices(btn.dataset.mopen));
  });
}

function exportMegaChartCsv() {
  const { rows } = getFilteredSortedMegaRows();
  trackBoxfishEvent('boxfish_export_csv', { rows: rows.length });
  const headers = ['Run ID', ...MEGA_COLUMNS.map(c => c.label)];
  const esc = (v) => {
    if (v == null || v === '') return '—';
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [
    headers.map(esc).join(','),
    ...rows.map(r => [
      r.id,
      ...MEGA_COLUMNS.map(c => {
        const v = r[c.id];
        if (c.type === 'num') return v == null || Number.isNaN(v) ? '' : Number(v.toFixed(4));
        return v || '—';
      }),
    ].map(esc).join(',')),
  ];
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `boxfish_mega_chart_${rows.length}_runs.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

let _vgRenderedOnce = false;
function renderVehiclesGuideTab() {
  const sidebar = el('vg-sidebar');
  const main = el('vg-main');
  if (!sidebar || !main || _vgRenderedOnce) return;
  _vgRenderedOnce = true;

  const esc = (s) => String(s ?? '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

  // Group all known vehicles (and any in VEHICLE_GUIDE_NOTES) by Vehicle Type
  const runsByVid = new Map();
  for (const r of (state.allRuns || [])) {
    const vid = r.vehicle_id || 'ridgeline_mk2';
    if (!runsByVid.has(vid)) runsByVid.set(vid, []);
    runsByVid.get(vid).push(r);
  }

  const allVehList = [];
  const seenVid = new Set();
  for (const v of (state.vehicles || [])) {
    seenVid.add(v.id);
    allVehList.push(v);
  }
  for (const vid of Object.keys(VEHICLE_GUIDE_NOTES)) {
    if (!seenVid.has(vid)) {
      allVehList.push({ id: vid, name: vid, short_name: vid });
    }
  }

  const byType = new Map();
  for (const g of VEHICLE_TYPE_GROUPS) byType.set(g.id, []);
  for (const v of allVehList) {
    const tid = classifyVehicleType(v.id, v);
    if (!byType.has(tid)) byType.set(tid, []);
    byType.get(tid).push(v);
  }

  // Helper: pick best 70 mph 0 deg stock run + lowest/highest drag 70 mph 0 deg runs
  const summarizeVehicleRuns = (vid, vruns) => {
    const calm70 = vruns.filter(r => {
      const spd = Math.round(parseFloat(r.config?.speed_mph ?? 70) || 70);
      const yaw = Math.abs(parseFloat(r.config?.yaw_deg ?? 0) || 0);
      return spd === 70 && yaw < 0.5 && r.metrics?.drag_n != null;
    });
    calm70.sort((a, b) => a.metrics.drag_n - b.metrics.drag_n);
    const tierOrder = { ultimate: 0, eng_aero: 1, quick_aero: 2 };
    const stockCands = calm70.filter(r => {
      const mods = getRunModPartIds(r, state.allPartsById);
      const st = stanceKeyFromConfig(r.config);
      if (st !== 'stock') return false;
      if (vid === 'tacoma_2024') return mods.length <= 1;
      return mods.length === 0;
    });
    stockCands.sort((a, b) => (tierOrder[a.preset] ?? 9) - (tierOrder[b.preset] ?? 9));
    const stock = stockCands[0] || calm70[0] || vruns[0] || null;
    const best = calm70[0] || null;
    const worst = calm70.length > 1 ? calm70[calm70.length - 1] : null;
    return { stock, best, worst };
  };

  const extractVehYear = (v) => {
    const m = String(v.name || v.id).match(/\b(19\d\d|20\d\d)\b/);
    if (m) return parseInt(m[1], 10);
    if (String(v.id).includes('rwb')) return 2015;
    if (String(v.id).includes('gt3rs')) return 2024;
    return 2025;
  };
  const groupByMakeSorted = (list) => {
    const map = new Map();
    for (const v of list) {
      const mk = classifyVehicleMake(v.id, v);
      if (!map.has(mk)) map.set(mk, []);
      map.get(mk).push(v);
    }
    const out = [];
    for (const mk of [...map.keys()].sort((a, b) => a.localeCompare(b))) {
      const arr = map.get(mk);
      arr.sort((a, b) => extractVehYear(a) - extractVehYear(b) || String(a.name).localeCompare(String(b.name)));
      out.push([mk, arr]);
    }
    return out;
  };

  // 1. Build compact Collapsible Left Sticky Navigation Sidebar (Category -> Manufacturer -> Vehicle)
  let navHtml = `<a class="vg-nav-top" href="#vg-highlights" data-vg-jump="vg-highlights">★ Cross-Fleet Discoveries (${CROSS_FLEET_HIGHLIGHTS.length})</a>`;
  for (const g of VEHICLE_TYPE_GROUPS) {
    const list = byType.get(g.id) || [];
    if (!list.length) continue;
    navHtml += `<details class="vg-nav-group">
      <summary class="vg-nav-group-hdr"><span>${g.icon} ${esc(g.label)}</span><span>${list.length}</span></summary>`;
    if (g.groupByMake !== false) {
      for (const [mk, mList] of groupByMakeSorted(list)) {
        navHtml += `<details class="vg-nav-make">
          <summary class="vg-nav-make-hdr"><span>${esc(mk)}</span><span>${mList.length}</span></summary>`;
        for (const v of mList) {
          const cnt = (runsByVid.get(v.id) || []).length;
          const lbl = v.short_name || v.name || v.id;
          navHtml += `<button type="button" class="vg-nav-link" data-vg-jump="vg-veh-${esc(v.id)}" data-vg-vid="${esc(v.id)}">
            <span>${esc(lbl)}</span>
            <span class="vg-nav-cnt">${cnt}</span>
          </button>`;
        }
        navHtml += `</details>`;
      }
    } else {
      for (const v of list) {
        const cnt = (runsByVid.get(v.id) || []).length;
        const lbl = v.short_name || v.name || v.id;
        navHtml += `<button type="button" class="vg-nav-link" data-vg-jump="vg-veh-${esc(v.id)}" data-vg-vid="${esc(v.id)}">
          <span>${esc(lbl)}</span>
          <span class="vg-nav-cnt">${cnt}</span>
        </button>`;
      }
    }
    navHtml += `</details>`;
  }
  sidebar.innerHTML = navHtml;

  // 2. Build High-Density Main Column (Highlights + Type Sections + Vehicle Cards)
  const totalRuns = (state.allRuns || []).length;
  let mainHtml = `
    <div class="vg-intro-bar" id="vg-highlights">
      <div class="vg-intro-head">
        <h2>The Vehicles &amp; What We Learned (${allVehList.length} Vehicles &amp; Experiments · ${totalRuns} OpenFOAM Runs)</h2>
        <div class="vg-card-actions">
          <a class="btn-xs" href="./data/mega-chart.html" data-umami-event="boxfish_open_static_table">Static Mega Chart ↗</a>
          <a class="btn-xs" href="./data/boxfish_cfd_results.csv" download data-umami-event="boxfish_download_csv">Full CSV ↓</a>
          <a class="btn-xs" href="https://tripofisch.com/boxfish/findings/" data-umami-event="boxfish_open_findings">15-Vehicle Findings Report ↗</a>
        </div>
      </div>
      <div class="hint" style="margin:0;">Dense vehicle-by-vehicle reference covering baseline highway MPG &amp; aero drag, what helped and hurt each vehicle most, rollover/crosswind behavior, and exact 3D model source attribution. Pick any vehicle on the left to jump directly to its engineering dossier.</div>
      <div class="vg-highlights-grid">
        ${CROSS_FLEET_HIGHLIGHTS.map(h => `
          <div class="vg-hl-card">
            <span class="vg-hl-badge">${esc(h.badge)}</span>
            <h4>${esc(h.title)}</h4>
            <p>${esc(h.body)}</p>
          </div>`).join('')}
      </div>
      <div class="vg-movie-card" id="vg-overtake-movie" style="margin-top:14px;background:rgba(15,23,42,0.85);border:1px solid rgba(56,189,248,0.28);border-radius:10px;padding:12px 14px;">
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
          <div>
            <span class="vg-hl-badge" style="margin-right:6px;">26-Frame 3D CFD Movie</span>
            <strong style="color:#f8fafc;font-size:13.5px;">80 mph Honda Ridgeline (TrueAsBuilt) Passing 60 mph 1990 Freightliner FLA 18-Wheeler</strong>
          </div>
          <a class="btn-xs" href="./assets/ridgeline_passing_fla_80vs60.mp4" download data-umami-event="boxfish_download_overtake_mp4">Download HD MP4 ↓</a>
        </div>
        <div class="hint" style="margin:0 0 10px 0;">Synchronized 4-panel OpenFOAM pass (top-down Cp, moving transverse cross-section, vertical lane-gap Venturi slice &amp; live isolated Ridgeline forces): captures a staggering <strong>346 lbf lateral steering-wheel whiplash</strong> from <strong>&minus;111.7 lbf</strong> cab-gap suction to <strong>+234.7 lbf</strong> flat-front bow-wave shove (plus <strong>+284 lbf</strong> sudden lift!) in just 0.56 seconds!</div>
        <video controls loop muted playsinline preload="metadata" poster="./assets/overtake_poster.png" style="width:100%;max-height:560px;border-radius:8px;background:#090d16;display:block;" data-umami-event="boxfish_play_overtake_mp4">
          <source src="./assets/ridgeline_passing_fla_80vs60.mp4" type="video/mp4">
        </video>
      </div>
    </div>`;

  let porscheIntroShown = false;
  const renderVehicleCard = (v) => {
    const vruns = runsByVid.get(v.id) || [];
    const { stock, best, worst } = summarizeVehicleRuns(v.id, vruns);
    const note = VEHICLE_GUIDE_NOTES[v.id] || {};
    const m = stock?.metrics || {};
    const vname = v.name || v.short_name || v.id;
    const refMpg = v.ref_mpg != null ? `${Number(v.ref_mpg).toFixed(1).replace(/\.0$/, '')} mpg` : '—';
    const srcUrl = note.sourceUrl || (v.source_credit && v.source_credit.startsWith('http') ? v.source_credit : '');
    const srcName = note.sourceName || (v.source_credit || 'Boxfish OpenFOAM Aero Lab');
    const srcDetail = note.sourceDetail || 'Full-scale 3D OpenFOAM ESI v2606 mesh scaled to OEM dimensions with Boxfish procedural accessories.';

    const bestTitle = best ? canonicalBuildTitle(best, state.allPartsById) : '';
    const worstTitle = worst ? canonicalBuildTitle(worst, state.allPartsById) : '';

    return `
    <article class="vg-card" id="vg-veh-${esc(v.id)}">
      <div class="vg-card-top">
        <div class="vg-card-title-wrap">
          <h4 class="vg-card-title">${esc(vname)}</h4>
          <span class="vg-card-era">${esc(note.era || v.subtitle || '')}</span>
        </div>
        <div class="vg-card-actions">
          ${stock ? `<button type="button" class="btn-xs primary" data-vg-open-run="${esc(stock.id)}">Open 3D &amp; Slices →</button>` : ''}
          <button type="button" class="btn-xs" data-vg-config="${esc(v.id)}">Configure →</button>
          ${vruns.length ? `<a class="btn-xs" href="./data/vehicles/${esc(v.id)}.html" data-umami-event="boxfish_open_vehicle_dossier" data-umami-event-vehicle="${esc(v.id)}">Static Dossier ↗</a>` : ''}
        </div>
      </div>

      <div class="vg-kpi-strip">
        <span class="vg-kpi-chip">Runs: <strong>${vruns.length}</strong></span>
        <span class="vg-kpi-chip">Ref Hwy MPG: <strong>${esc(refMpg)}</strong></span>
        ${m.cd != null ? `<span class="vg-kpi-chip">70 mph Cd: <strong>${Number(m.cd).toFixed(4)}</strong>${m.cda_m2 != null ? ` (CdA ${Number(m.cda_m2).toFixed(2)} m²)` : ''}</span>` : ''}
        ${m.drag_n != null ? `<span class="vg-kpi-chip">70 mph Drag: <strong>${Number(m.drag_n).toFixed(0)} N</strong>${m.aero_power_hp != null ? ` (${Number(m.aero_power_hp).toFixed(1)} hp)` : ''}</span>` : ''}
        ${best ? `<span class="vg-kpi-chip good">Lowest 70°0: <button type="button" data-vg-open-run="${esc(best.id)}">${Number(best.metrics.drag_n).toFixed(0)} N</button> (${esc(bestTitle.slice(0, 38))})</span>` : ''}
        ${worst && worst.id !== best?.id ? `<span class="vg-kpi-chip warn">Highest 70°0: <button type="button" data-vg-open-run="${esc(worst.id)}">${Number(worst.metrics.drag_n).toFixed(0)} N</button> (${esc(worstTitle.slice(0, 38))})</span>` : ''}
      </div>

      <div class="vg-card-cols">
        <div class="vg-col">
          <div class="vg-col-lbl">MPG, Aero &amp; What We Learned</div>
          <p>${esc(note.mpgNote || 'Full-scale OpenFOAM CFD wind-tunnel profile.')}</p>
          ${note.comments ? `<p style="color:#94a3b8;">${esc(note.comments)}</p>` : ''}
        </div>
        <div class="vg-col">
          <div class="vg-col-lbl">What Helped &amp; Hurt Most</div>
          <p><span class="vg-good"><strong>Helped:</strong></span> ${esc(note.helped || 'See live lowest-drag build above.')}</p>
          <p><span class="vg-hurt"><strong>Hurt:</strong></span> ${esc(note.hurt || 'See live highest-drag build above.')}</p>
        </div>
        <div class="vg-col">
          <div class="vg-col-lbl">3D Model Source &amp; Attribution</div>
          <p><strong>${esc(srcName)}</strong></p>
          <p style="color:#94a3b8;">${esc(srcDetail)}</p>
          ${srcUrl ? `<p><a href="${esc(srcUrl)}" target="_blank" rel="noopener">Source Model Link ↗</a></p>` : ''}
        </div>
      </div>
    </article>`;
  };

  for (const g of VEHICLE_TYPE_GROUPS) {
    const list = byType.get(g.id) || [];
    if (!list.length) continue;
    const groupRuns = list.reduce((acc, v) => acc + (runsByVid.get(v.id) || []).length, 0);
    mainHtml += `<div class="vg-type-hdr" id="vg-type-${esc(g.id)}">
      <h3>${g.icon} ${esc(g.label)}</h3>
      <span>${list.length} ${list.length === 1 ? 'vehicle' : 'vehicles / scenarios'} · ${groupRuns} completed runs</span>
    </div>`;
    if (SECTION_INTROS[g.id]) {
      const secIntro = SECTION_INTROS[g.id];
      mainHtml += `<div class="vg-intro-bar" style="margin:0 0 12px 0;padding:12px 14px;">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <span class="vg-hl-badge">${esc(secIntro.badge)}</span>
          <strong style="color:#f8fafc;font-size:14px;">${esc(secIntro.title)}</strong>
        </div>
        <div class="hint" style="margin:0 0 10px 0;color:#cbd5e1;">${esc(secIntro.lead)}</div>
        <div class="vg-highlights-grid" style="grid-template-columns:repeat(auto-fit,minmax(260px,1fr));">
          ${secIntro.acts.map(a => `
            <div class="vg-hl-card">
              <span class="vg-hl-badge">${esc(a.era)}</span>
              <p style="margin-top:6px;">${esc(a.body)}</p>
            </div>`).join('')}
        </div>
      </div>`;
    }

    if (g.groupByMake !== false) {
      for (const [mk, mList] of groupByMakeSorted(list)) {
        const mkRuns = mList.reduce((acc, v) => acc + (runsByVid.get(v.id) || []).length, 0);
        mainHtml += `<div class="vg-make-hdr">
          <h4>${esc(mk)}</h4>
          <span>${mList.length} ${mList.length === 1 ? 'model' : 'models'} · ${mkRuns} runs</span>
        </div>`;
        if (mk === 'Porsche' && !porscheIntroShown && SECTION_INTROS.porsche) {
          porscheIntroShown = true;
          const secIntro = SECTION_INTROS.porsche;
          mainHtml += `<div class="vg-intro-bar" style="margin:0 0 12px 0;padding:12px 14px;">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
              <span class="vg-hl-badge">${esc(secIntro.badge)}</span>
              <strong style="color:#f8fafc;font-size:14px;">${esc(secIntro.title)}</strong>
            </div>
            <div class="hint" style="margin:0 0 10px 0;color:#cbd5e1;">${esc(secIntro.lead)}</div>
            <div class="vg-highlights-grid" style="grid-template-columns:repeat(auto-fit,minmax(260px,1fr));">
              ${secIntro.acts.map(a => `
                <div class="vg-hl-card">
                  <span class="vg-hl-badge">${esc(a.era)}</span>
                  <p style="margin-top:6px;">${esc(a.body)}</p>
                </div>`).join('')}
            </div>
          </div>`;
        }
        mainHtml += mList.map(renderVehicleCard).join('');
      }
    } else {
      mainHtml += list.map(renderVehicleCard).join('');
    }
  }
  main.innerHTML = mainHtml;

  // Bind Left Sidebar Jump Buttons
  sidebar.querySelectorAll('[data-vg-jump]').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      const targetId = btn.dataset.vgJump;
      const target = document.getElementById(targetId);
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        sidebar.querySelectorAll('.vg-nav-link').forEach(b => b.classList.toggle('active', b === btn));
        if (btn.dataset.vgVid) {
          trackBoxfishEvent('boxfish_guide_jump', { vehicle: btn.dataset.vgVid });
          if (window.history?.replaceState) {
            window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}#vehicle=${encodeURIComponent(btn.dataset.vgVid)}`);
          }
        }
      }
    });
  });

  // Bind "Open 3D & Slices" and "Configure" buttons inside cards
  main.querySelectorAll('[data-vg-open-run]').forEach(btn => {
    btn.addEventListener('click', () => openRunInSlices(btn.dataset.vgOpenRun));
  });
  main.querySelectorAll('[data-vg-config]').forEach(btn => {
    btn.addEventListener('click', () => {
      const vid = btn.dataset.vgConfig;
      state.facetVehicle = vid;
      state.facetPartIds.clear();
      state.facetStanceKey = null;
      state.facetSpeedKey = 'all';
      state.facetYawKey = 'all';
      const vspec = state.vehiclesById.get(vid);
      const t = classifyVehicleType(vid, vspec);
      const mk = classifyVehicleMake(vid, vspec);
      state.facetOpenGroups.add(`vehicle:${t}`);
      state.facetOpenGroups.add(`vehicle:${t}:make:${mk}`);
      renderFacetConfigurator();
      switchTab('compare');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  });
}

function applyInitialHashRoute() {
  const h = (window.location.hash || '').trim();
  if (h === '#megachart' || h === '#mega-chart' || h === '#table') {
    switchTab('megachart', false);
    trackBoxfishPageview('/boxfish/app/megachart', 'Boxfish — Mega Chart of Doom · TripoFisch');
  } else if (h === '#vehicles' || h === '#cars' || h === '#what-we-learned' || h.startsWith('#vehicle=')) {
    switchTab('vehicles', false);
    trackBoxfishPageview('/boxfish/app/vehicles', 'Boxfish — The Vehicles & What We Learned · TripoFisch');
    if (h.startsWith('#vehicle=')) {
      const targetVid = decodeURIComponent(h.slice(9));
      setTimeout(() => {
        const card = document.getElementById(`vg-veh-${targetVid}`);
        if (card) card.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 60);
    }
  } else if (h === '#winners') {
    switchTab('winners', false);
    trackBoxfishPageview('/boxfish/app/winners', 'Boxfish — Best Mods & Winners · TripoFisch');
  } else if (h === '#methodology' || h === '#about') {
    switchTab('about', false);
    trackBoxfishPageview('/boxfish/app/methodology', 'Boxfish — CFD Methodology · TripoFisch');
  } else if (h.startsWith('#run=')) {
    const rid = decodeURIComponent(h.slice(5));
    if (state.allRunsById.has(rid)) openRunInSlices(rid);
    else switchTab('compare', false);
  } else if (h.startsWith('#wb=')) {
    const rid = decodeURIComponent(h.slice(4));
    if (state.allRunsById.has(rid)) {
      state.activeRunId = rid;
      state.wbRunId = rid;
      switchTab('stability', false);
      trackBoxfishPageview(`/boxfish/app/weight-balance/${encodeURIComponent(rid)}`, `Boxfish Weight & Balance — ${rid}`);
    } else {
      switchTab('compare', false);
    }
  } else {
    switchTab('compare', false);
  }
}

async function boot() {
  bindEvents();
  window.addEventListener('hashchange', applyInitialHashRoute);
  try {
    const res = await fetch('./data/index.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const manifest = await res.json();
    state.manifest = manifest;
    state.allParts = manifest.parts || [];
    state.allPartsById = new Map(state.allParts.map(p => [p.id, p]));
    state.allRuns = manifest.runs || [];
    state.allRunsById = new Map(state.allRuns.map(r => [r.id, r]));
    state.vehicles = manifest.vehicles || [manifest.vehicle_defaults].filter(Boolean);
    state.vehiclesById = new Map(state.vehicles.map(v => [v.id, v]));

    const vehCount = state.vehicles.length;
    el('pill-dataset').textContent = `${state.allRuns.length} Runs · ${vehCount} Trucks`;
    if (el('brand-title')) el('brand-title').textContent = 'Boxfish';
    if (el('brand-sub')) el('brand-sub').textContent = 'OpenFOAM 3D Wind Tunnel, Streamers & Stability Lab · TripoFisch';

    selectWinnersVehicle('ridgeline_mk2');
    renderFacetConfigurator();
    applyInitialHashRoute();
  } catch (err) {
    el('pill-dataset').textContent = 'Dataset load error';
    el('facet-match-banner').innerHTML = `<div class="selected-panel-card is-empty"><div class="selected-empty-body">Failed to load CFD dataset: ${err.message}</div></div>`;
  }
}

boot();
