import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import {
  FACET_GROUPS,
  buildFacetIndex,
  canonicalBuildTitle,
  canonicalRunLabel,
  evaluateFacetState,
  getRunPartNames,
  normalizeStanceObj,
  presetInfo,
  shortPartName,
  speedLabelFromKey,
  stanceKeyFromConfig,
  stanceLabelFromKey,
  yawLabelFromKey,
} from './faceted.js?v=15';
import { analyzeWeightBalanceClient } from './stability_client.js?v=2';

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
  activeVehicleId: 'ridgeline_mk2',
  allParts: [],
  allRuns: [],
  parts: [],
  partsById: new Map(),
  runs: [],
  runsById: new Map(),
  // Faceted Configurator
  facetStance: null,
  facetPartIds: new Set(),
  facetTier: 'all',
  facetSpeed: 'all',
  facetYaw: 'all',
  facetSelectedRunId: null,
  pinnedRunIds: [],
  // Active Run Inspection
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
  // Gate Tabs 3 & 4 until user actively configures/selects a build in Tab 1 or Tab 2
  buildChosen: false,
  // W&B
  wbRunId: null,
  wbWeightOverrides: {},
};

function unlockBuildTabs(runId = null) {
  state.buildChosen = true;
  if (runId) {
    state.activeRunId = runId;
    state.wbRunId = runId;
  }
  for (const id of ['nav-tab-results', 'nav-tab-stability']) {
    const b = el(id);
    if (b) {
      b.disabled = false;
      b.classList.remove('tab-locked');
      b.removeAttribute('title');
    }
  }
}

async function ensureRunDetail(runId) {
  const run = state.runsById.get(runId);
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

function switchTab(tabName) {
  if ((tabName === 'results' || tabName === 'stability') && !state.buildChosen) return;
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tabName));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === `tab-${tabName}`));
  if (tabName === 'results' && state.activeRunId) selectResultRun(state.activeRunId);
  if (tabName === 'stability') refreshStabilityUI();
  if (tabName === 'winners') renderWinnersTab();
  setTimeout(() => window.dispatchEvent(new Event('resize')), 40);
}

// ---------- Faceted Column-Box Configurator & Pin-to-Compare ----------
function togglePinRun(runId) {
  if (!runId) return;
  const i = state.pinnedRunIds.indexOf(runId);
  if (i >= 0) state.pinnedRunIds.splice(i, 1);
  else state.pinnedRunIds.push(runId);
  renderFacetConfigurator();
  renderPinTrayAndCompare();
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
  return (state.vehicles || []).find(v => v.id === state.activeVehicleId)
    || state.manifest?.vehicle_defaults
    || { id: 'ridgeline_mk2', name: 'Honda Ridgeline AWD (Mk2)', short_name: 'Honda Ridgeline', curb_weight_lbs: 4480, ref_mpg: 21.0 };
}

function renderVehicleSwitcher() {
  const host = el('vehicle-switcher');
  if (!host) return;
  const vehicles = state.vehicles || [];
  if (vehicles.length <= 1) {
    host.classList.add('hidden');
    return;
  }
  host.classList.remove('hidden');
  host.innerHTML = vehicles.map(v => {
    const cnt = (state.allRuns || []).filter(r => (r.vehicle_id || 'ridgeline_mk2') === v.id).length;
    const isAct = v.id === state.activeVehicleId;
    return `
      <button type="button" class="veh-pill${isAct ? ' active' : ''}" data-vid="${v.id}" title="${v.subtitle || v.name}">
        <span>${v.short_name || v.name}</span>
        <span class="veh-pill-cnt">${cnt > 0 ? cnt : 'Queue'}</span>
      </button>
    `;
  }).join('');
  host.querySelectorAll('.veh-pill').forEach(btn => {
    btn.addEventListener('click', () => {
      if (btn.dataset.vid !== state.activeVehicleId) {
        selectVehicle(btn.dataset.vid);
      }
    });
  });
}

function selectVehicle(vid) {
  state.activeVehicleId = vid;
  const spec = activeVehicleSpec();
  state.parts = (state.allParts || []).filter(p => (p.vehicle_id || 'ridgeline_mk2') === vid);
  state.partsById = new Map(state.parts.map(p => [p.id, p]));
  state.runs = (state.allRuns || []).filter(r => (r.vehicle_id || 'ridgeline_mk2') === vid);
  state.runsById = new Map(state.runs.map(r => [r.id, r]));

  // Reset per-vehicle UI selections cleanly
  state.facetStance = null;
  state.facetPartIds.clear();
  state.facetTier = 'all';
  state.facetSpeed = 'all';
  state.facetYaw = 'all';
  state.facetSelectedRunId = null;
  state.pinnedRunIds = [];
  state.wbWeightOverrides = {};
  state.activeRunId = null;
  state.wbRunId = null;

  if (el('brand-title')) el('brand-title').textContent = 'Boxfish';
  if (el('brand-sub')) el('brand-sub').textContent = `${spec.short_name || spec.name} · OpenFOAM 3D Wind Tunnel & Stability Lab`;
  if (el('config-heading')) el('config-heading').textContent = `Configure Your ${spec.short_name || spec.name}`;
  if (el('wb-curb') && spec.curb_weight_lbs) el('wb-curb').value = Math.round(spec.curb_weight_lbs);
  if (el('multi-ref-mpg') && spec.ref_mpg) el('multi-ref-mpg').value = Number(spec.ref_mpg).toFixed(1);
  if (el('winners-ref-mpg') && spec.ref_mpg) el('winners-ref-mpg').value = Number(spec.ref_mpg).toFixed(1);

  const modCount = state.parts.filter(p => p.role !== 'base').length;
  el('pill-dataset').textContent = `${state.runs.length} Runs · ${modCount} Mod${modCount === 1 ? '' : 's'}`;

  const defRun = pickDefaultStockRun();
  if (defRun) {
    state.activeRunId = defRun.id;
    state.wbRunId = defRun.id;
  }
  renderVehicleSwitcher();
  renderFacetConfigurator();
  renderPinTrayAndCompare();
  renderWinnersTab();
  if (state.activeRunId) selectResultRun(state.activeRunId);
  switchTab('compare');
}

function renderFacetConfigurator() {
  const grid = el('facet-columns-grid');
  const activeStrip = el('facet-active-strip');
  const matchBanner = el('facet-match-banner');
  if (!grid || !activeStrip || !matchBanner) return;

  if (!state.runs.length) {
    const spec = activeVehicleSpec();
    const windBar = el('facet-wind-bar');
    if (windBar) windBar.innerHTML = '';
    activeStrip.innerHTML = `<span class="facet-base-pill">${spec.name}</span><span class="hint">Wind tunnel simulations are queued &amp; running — results auto-publish here as soon as the first run finishes!</span>`;
    grid.innerHTML = '';
    matchBanner.innerHTML = `
      <div class="veh-empty-stage">
        <div>
          ${spec.preview_img ? `<img src="${spec.preview_img}" alt="${spec.name} 3D CAD Model" />` : '<div class="empty-state">3D CAD Ready</div>'}
        </div>
        <div style="display:flex;flex-direction:column;gap:10px;">
          <div>
            <span class="badge badge-cyan">NEW VEHICLE · WIND TUNNEL QUEUED</span>
            <h2 style="margin:6px 0 4px;font-size:20px;color:#f8fafc;">${spec.name}</h2>
            <div class="hint">${spec.subtitle || ''}</div>
          </div>
          <p style="margin:0;color:#cbd5e1;font-size:13px;line-height:1.6;">
            Full-scale 3D CAD exterior, ladder chassis, TRD Sport wheels, and separate toggleable <strong>OEM Front Chin Air Dam</strong> are prepped and queued for OpenFOAM CFD (ULTIMATE Air Dam ON vs. OFF + full 360° Crosswind &amp; Tailwind Polar).
          </p>
          ${spec.source_credit ? `<div class="hint">Base 3D Model Credit: <a href="${spec.source_credit}" target="_blank" rel="noopener" style="color:#38bdf8;">${spec.source_credit} ↗</a></div>` : ''}
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:4px;">
            <button type="button" class="btn-primary" id="btn-back-ridgeline">← Explore Honda Ridgeline Runs</button>
          </div>
        </div>
      </div>
    `;
    el('btn-back-ridgeline')?.addEventListener('click', () => selectVehicle('ridgeline_mk2'));
    return;
  }

  const index = buildFacetIndex(state.runs, state.parts);
  const evalState = evaluateFacetState(index, {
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
          <div class="hint" style="margin-top:2px;">Click any bearing arrow around the truck (or pill) to filter · +Yaw hits Passenger side, −Yaw hits Driver side · Click again to show all</div>
        </div>
      </div>
    `;
    windBar.querySelectorAll('[data-speed]:not(:disabled)').forEach(btn => {
      btn.addEventListener('click', () => {
        const next = btn.dataset.speed;
        state.facetSpeed = (next !== 'all' && state.facetSpeed === next) ? 'all' : next;
        state.facetSelectedRunId = null;
        unlockBuildTabs();
        renderFacetConfigurator();
      });
    });
    windBar.querySelectorAll('[data-yaw]:not(:disabled):not(.disabled)').forEach(btn => {
      btn.addEventListener('click', () => {
        const next = btn.dataset.yaw;
        state.facetYaw = (next !== 'all' && state.facetYaw === next) ? 'all' : next;
        state.facetSelectedRunId = null;
        unlockBuildTabs();
        renderFacetConfigurator();
      });
    });
  }

  // Breadcrumb strip
  const crumbs = ['<span class="facet-base-pill">Base Truck</span>'];
  if (state.facetSpeed !== 'all') {
    crumbs.push(`<button type="button" class="facet-crumb speed-crumb" data-remove-speed="1">⚡ ${speedLabelFromKey(state.facetSpeed)} <span>×</span></button>`);
  }
  if (state.facetYaw !== 'all') {
    crumbs.push(`<button type="button" class="facet-crumb wind-crumb" data-remove-yaw="1">🌬 ${yawLabelFromKey(state.facetYaw)} <span>×</span></button>`);
  }
  if (state.facetStance) {
    crumbs.push(`<button type="button" class="facet-crumb" data-remove-stance="1">${stanceLabelFromKey(state.facetStance, state.activeVehicleId)} <span>×</span></button>`);
  }
  for (const pid of state.facetPartIds) {
    const p = state.partsById.get(pid);
    crumbs.push(`<button type="button" class="facet-crumb" data-remove-part="${pid}">${shortPartName(p?.name || pid)} <span>×</span></button>`);
  }
  if (state.facetPartIds.size === 0 && !state.facetStance && state.facetSpeed === 'all' && state.facetYaw === 'all') {
    crumbs.push(`<span class="hint">Showing all ${evalState.pool.length} wind-tunnel runs — click any speed, crosswind yaw, accessory, or lift/tire box below to filter</span>`);
  } else {
    crumbs.push(`<span class="hint">${evalState.compatibleRuns.length} compatible run${evalState.compatibleRuns.length === 1 ? '' : 's'}</span>`);
  }
  activeStrip.innerHTML = crumbs.join('');

  activeStrip.querySelectorAll('[data-remove-speed]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetSpeed = 'all';
      state.facetSelectedRunId = null;
      renderFacetConfigurator();
    });
  });
  activeStrip.querySelectorAll('[data-remove-yaw]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetYaw = 'all';
      state.facetSelectedRunId = null;
      renderFacetConfigurator();
    });
  });

  activeStrip.querySelectorAll('[data-remove-stance]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetStance = null;
      state.facetSelectedRunId = null;
      renderFacetConfigurator();
    });
  });
  activeStrip.querySelectorAll('[data-remove-part]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetPartIds.delete(btn.dataset.removePart);
      state.facetSelectedRunId = null;
      renderFacetConfigurator();
    });
  });

  // Live Configurator Stage (Visual Truck Preview + KPIs + Direct 3D Launch + Add to Compare)
  const stockByTier = new Map();
  const stockByCond = new Map();
  for (const r of index.records) {
    if (r.modIds.length === 0 && r.stanceKey === 'stock' && r.run.metrics?.drag_n != null) {
      const condKey = `${r.preset}|${Math.round(r.speedMph)}|${Math.round(r.yawDeg)}`;
      if (!stockByCond.has(condKey)) stockByCond.set(condKey, r.run);
      if (Math.abs(r.yawDeg) < 0.5 && Math.abs(r.speedMph - 70) < 1 && !stockByTier.has(r.preset)) {
        stockByTier.set(r.preset, r.run);
      }
    }
  }
  const refMpg = parseFloat(el('multi-ref-mpg')?.value || '21.0');
  const refGal100 = 100.0 / refMpg;

  if (evalState.exactRuns.length > 0) {
    let activeRec = evalState.exactRuns.find(r => r.id === state.facetSelectedRunId) || evalState.exactRuns[0];
    state.facetSelectedRunId = activeRec.id;
    const m = activeRec.run.metrics || {};
    const condKey = `${activeRec.preset}|${Math.round(activeRec.speedMph)}|${Math.round(activeRec.yawDeg)}`;
    const tierBase = stockByCond.get(condKey) || stockByTier.get(activeRec.preset) || stockByTier.get('eng_aero') || stockByTier.get('quick_aero') || state.runs[0];
    const calmBase = stockByTier.get(activeRec.preset) || stockByTier.get('eng_aero') || stockByTier.get('quick_aero') || state.runs[0];
    const baseDrag = tierBase?.metrics?.drag_n || 0;
    const baseGal = calmBase?.metrics?.aero_gal_per_100mi || 0;
    const isStockBuild = activeRec.modIds.length === 0 && activeRec.stanceKey === 'stock';
    const dDrag = isStockBuild ? 0 : (baseDrag ? (m.drag_n - baseDrag) : 0);
    const dPct = isStockBuild ? 0 : (baseDrag ? (100 * dDrag / baseDrag) : 0);
    const estMpg = isStockBuild ? refMpg : (100.0 / Math.max(0.5, refGal100 + ((m.aero_gal_per_100mi || 0) - baseGal)));
    const dMpg = estMpg - refMpg;
    const isAdded = state.pinnedRunIds.includes(activeRec.id);
    const previewImg = activeRec.run.preview_img || activeRec.run.slices?.surface_cp || activeRec.run.slices?.y3_centerline_u_mag || '';
    // Keep Tab 3 & Tab 4 automatically synchronized with the active configured build!
    state.activeRunId = activeRec.id;
    state.wbRunId = activeRec.id;

    const sgn = (v, d = 1) => `${v > 0 ? '+' : ''}${v.toFixed(d)}`;

    const tierBtns = evalState.exactRuns.length > 1
      ? `<div class="facet-tier-pills" style="margin-top:4px;"><span class="hint" style="margin-right:4px;align-self:center;">Run / Wind:</span>` +
        evalState.exactRuns.map(er => {
          const pi = presetInfo(er.preset);
          const spdTag = er.speedMph !== 70 ? ` · ${er.speedMph} mph` : '';
          const yw = Math.abs(er.yawDeg) >= 0.5 ? ` · Yaw ${er.yawDeg > 0 ? '+' : ''}${er.yawDeg}°` : '';
          return `<button type="button" class="facet-tier-btn${er.id === activeRec.id ? ' active' : ''}" data-pick-exact="${er.id}">${pi.short}${spdTag}${yw} (${er.run.metrics?.drag_n?.toFixed(0) ?? '—'} N)</button>`;
        }).join('') + `</div>`
      : '';

    const activeYaw = parseFloat(activeRec.run.config?.yaw_deg || 0) || 0;
    const isYawed = Math.abs(activeYaw) >= 0.5;
    const sideForceLbf = m.side_force_n != null ? Math.abs(m.side_force_n * 0.224809) : null;
    // Compute SAE J1252-style wind-averaged MPG if both 0° calm and ~10° crosswind exist for this build!
    const calmMatch = evalState.exactRuns.find(er => Math.abs(er.yawDeg) < 0.5 && Math.abs(er.speedMph - 70) < 1 && er.preset === activeRec.preset)
      || evalState.exactRuns.find(er => Math.abs(er.yawDeg) < 0.5 && Math.abs(er.speedMph - 70) < 1);
    const yaw10Match = evalState.exactRuns.find(er => Math.abs(Math.abs(er.yawDeg) - 10) <= 2.5 && Math.abs(er.speedMph - 70) < 1);
    let windAvgSub = isStockBuild ? 'Reference baseline' : `${sgn(dMpg, 2)} MPG vs stock`;
    if (calmMatch && yaw10Match && !isYawed && Math.abs(activeRec.speedMph - 70) < 1) {
      const g0 = calmMatch.run.metrics?.aero_gal_per_100mi || 0;
      const g10 = yaw10Match.run.metrics?.aero_gal_per_100mi || 0;
      const gAvg = 0.55 * g0 + 0.45 * g10;
      const waMpg = 100.0 / Math.max(0.5, refGal100 + (gAvg - baseGal));
      windAvgSub = `${isStockBuild ? 'Calm' : sgn(dMpg, 2)} · Wind-Avg ${waMpg.toFixed(2)} MPG`;
    }

    const mountedNames = getRunPartNames(activeRec.run, state.partsById);
    const partsChipsHtml = mountedNames.length >= 2
      ? `<div class="facet-parts-chips">${mountedNames.map(n => `<span class="facet-part-chip">${n}</span>`).join('')}</div>`
      : '';

    const dragCls = isStockBuild ? '' : (dDrag <= 0 ? 'kpi-good' : 'kpi-bad');
    const mpgCls = isStockBuild ? '' : (dMpg >= 0 ? 'kpi-good' : 'kpi-bad');

    matchBanner.innerHTML = `
      <div class="config-stage-card">
        <div class="config-stage-preview" id="btn-stage-preview-3d" title="Click to open Interactive 3D Wind Tunnel">
          ${previewImg ? `<img src="${previewImg}" alt="${activeRec.title} Wind Tunnel Preview" />` : '<div class="empty-state">Preview unavailable</div>'}
          ${activeRec.run.has_3d ? `<button type="button" class="config-stage-3d-btn" id="btn-stage-open-3d">▶ Spin in 3D Wind Tunnel</button>` : ''}
        </div>
        <div class="config-stage-info">
          <div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span class="hint" style="text-transform:uppercase;font-weight:800;letter-spacing:0.5px;">Selected Build</span>
              <span class="tier-badge ${presetInfo(activeRec.preset).cls}">${activeRec.presetShort}</span>
              ${isYawed ? `<span class="badge badge-warn">Crosswind ${activeYaw > 0 ? '+' : ''}${activeYaw.toFixed(0)}°</span>` : ''}
              ${activeRec.run.metrics?.cell_count ? `<span class="hint">${(activeRec.run.metrics.cell_count / 1e6).toFixed(1)}M cells · ${activeRec.speedMph} mph</span>` : ''}
            </div>
            <div class="facet-match-title" style="font-size:18px;margin-top:3px;">${activeRec.title}</div>
            ${partsChipsHtml}
            ${tierBtns}
          </div>

          <div class="config-stage-kpis">
            <div class="config-mini-kpi">
              <div class="lbl">Aero Drag @ ${activeRec.speedMph} mph</div>
              <div class="val ${dragCls}">${m.drag_n?.toFixed(1) ?? '—'} N</div>
              <div class="sub">${isStockBuild ? 'Stock Baseline' : `${sgn(dDrag, 1)} N (${sgn(dPct, 1)}%) vs stock`}</div>
            </div>
            <div class="config-mini-kpi">
              <div class="lbl">Est. Highway MPG</div>
              <div class="val ${mpgCls}">${estMpg.toFixed(2)} MPG</div>
              <div class="sub">${windAvgSub}</div>
            </div>
            <div class="config-mini-kpi">
              <div class="lbl">${isYawed ? 'Crosswind Side Force' : 'Drag Coeff (Cd)'}</div>
              <div class="val">${isYawed && sideForceLbf != null ? `${sideForceLbf.toFixed(0)} lbf` : (m.cd?.toFixed(4) ?? '—')}</div>
              <div class="sub">${isYawed ? `Cs ${Math.abs(m.cs || 0).toFixed(3)} · Cd ${m.cd?.toFixed(3)}` : `CdA ${m.cda_m2?.toFixed(3) ?? '—'} m²`}</div>
            </div>
            <div class="config-mini-kpi">
              <div class="lbl">Aero Power</div>
              <div class="val">${m.aero_power_hp?.toFixed(1) ?? '—'} HP</div>
              <div class="sub">${m.aero_power_kw?.toFixed(1) ?? '—'} kW at ${activeRec.speedMph} mph</div>
            </div>
          </div>

          <div class="config-stage-actions">
            ${activeRec.run.has_3d ? `<button type="button" class="btn-primary" id="btn-facet-3d-direct">▶ Open 3D Wind Tunnel &amp; Streamers</button>` : ''}
            <button type="button" class="btn-secondary" id="btn-facet-inspect-exact">All 6 Slices &amp; Charts →</button>
            <button type="button" class="btn-secondary" id="btn-facet-wb-exact">W&amp;B / Tip-Over →</button>
            <button type="button" class="btn-secondary" id="btn-facet-pin-exact" style="${isAdded ? 'border-color:#22c55e;color:#86efac;' : ''}">${isAdded ? '✓ Added to Compare (Click to Remove)' : '+ Add to Side-by-Side Compare'}</button>
            ${state.pinnedRunIds.length > 0 ? `<button type="button" class="btn-xs" id="btn-jump-compare">View Compare (${state.pinnedRunIds.length}) ↓</button>` : ''}
          </div>
        </div>
      </div>
    `;
    matchBanner.querySelectorAll('[data-pick-exact]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.facetSelectedRunId = btn.dataset.pickExact;
        renderFacetConfigurator();
      });
    });
    const launch3D = () => {
      unlockBuildTabs(activeRec.id);
      open3DViewer(activeRec.id, activeRec.title);
    };
    el('btn-stage-preview-3d')?.addEventListener('click', launch3D);
    el('btn-facet-3d-direct')?.addEventListener('click', launch3D);
    el('btn-facet-pin-exact')?.addEventListener('click', () => {
      unlockBuildTabs(activeRec.id);
      const wasEmpty = state.pinnedRunIds.length === 0;
      togglePinRun(activeRec.id);
      if (wasEmpty && state.pinnedRunIds.length > 0) {
        el('compare-section-card')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });
    el('btn-jump-compare')?.addEventListener('click', () => {
      el('compare-section-card')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
    el('btn-facet-inspect-exact')?.addEventListener('click', () => {
      unlockBuildTabs(activeRec.id);
      selectResultRun(activeRec.id);
      switchTab('results');
    });
    el('btn-facet-wb-exact')?.addEventListener('click', () => {
      unlockBuildTabs(activeRec.id);
      switchTab('stability');
    });
  } else if (evalState.uniqueCompatibleBuilds.length > 0) {
    const totalMatches = evalState.uniqueCompatibleBuilds.length;
    matchBanner.innerHTML = `
      <div class="facet-match-banner subset">
        <div style="width:100%;">
          <div class="facet-match-title">Partial Selection — Matches ${totalMatches} Tested Build${totalMatches === 1 ? '' : 's'}</div>
          <div class="hint" style="margin-top:2px;">${totalMatches > 4 ? 'Keep clicking highlighted options below to narrow down, or pick one of the closest matches:' : 'Click a matching configuration below to load it, or keep clicking highlighted options:'}</div>
          <div class="facet-subset-list">
            ${evalState.uniqueCompatibleBuilds.slice(0, 4).map(rec => `
              <button type="button" class="facet-subset-btn" data-select-build="${rec.id}">
                ${rec.title} · ${rec.run.metrics?.drag_n?.toFixed(0) ?? '—'} N (${rec.presetShort}) →
              </button>
            `).join('')}
          </div>
        </div>
      </div>
    `;
    matchBanner.querySelectorAll('[data-select-build]').forEach(btn => {
      btn.addEventListener('click', () => {
        const rec = index.records.find(r => r.id === btn.dataset.selectBuild);
        if (!rec) return;
        state.facetStance = rec.stanceKey === 'stock' ? null : rec.stanceKey;
        state.facetPartIds = new Set(rec.modIds);
        state.facetSelectedRunId = rec.id;
        renderFacetConfigurator();
      });
    });
  } else {
    matchBanner.innerHTML = `<div class="facet-match-banner subset"><div class="facet-match-title">No runs match this Mesh Tier + Speed + Crosswind filter. Switch to "All Speeds / All Yaw" or click Reset to Stock.</div></div>`;
  }

  // 6 Grouped Column Boxes
  grid.innerHTML = evalState.columns.map(col => `
    <div class="facet-col">
      <div class="facet-col-head">
        <span class="facet-col-title">${col.icon} ${col.label}</span>
        <span class="facet-col-count">${col.availCount}/${col.options.length}</span>
      </div>
      <div class="facet-col-list">
        ${col.options.map(opt => `
          <button type="button"
            class="facet-opt${opt.selected ? ' selected' : ''}${!opt.available ? ' disabled' : ''}"
            data-facet-kind="${opt.kind}"
            data-facet-id="${opt.id}"
            title="${opt.fullName}${opt.available ? ` (${opt.runCount} compatible run${opt.runCount === 1 ? '' : 's'})` : ' — not tested with current selection'}"
            ${!opt.available ? 'disabled' : ''}>
            <span>${opt.label}</span>
            <span class="facet-opt-cnt">${opt.available ? opt.runCount : '—'}</span>
          </button>
        `).join('')}
      </div>
    </div>
  `).join('');

  grid.querySelectorAll('.facet-opt:not(:disabled)').forEach(btn => {
    btn.addEventListener('click', () => {
      const kind = btn.dataset.facetKind;
      const id = btn.dataset.facetId;
      state.facetSelectedRunId = null;
      if (kind === 'stance') {
        state.facetStance = (state.facetStance === id) ? null : id;
      } else {
        if (state.facetPartIds.has(id)) state.facetPartIds.delete(id);
        else state.facetPartIds.add(id);
      }
      unlockBuildTabs();
      renderFacetConfigurator();
    });
  });
}

async function renderPinTrayAndCompare() {
  const secCard = el('compare-section-card');
  const tray = el('pin-tray');
  const cntBadge = el('pin-count-badge');
  state.pinnedRunIds = state.pinnedRunIds.filter(id => state.runsById.has(id));
  if (cntBadge) cntBadge.textContent = `${state.pinnedRunIds.length} Build${state.pinnedRunIds.length === 1 ? '' : 's'}`;

  // Hide the ENTIRE comparison section until the user explicitly adds 1+ builds!
  if (!state.pinnedRunIds.length) {
    if (secCard) secCard.classList.add('hidden');
    return;
  }
  if (secCard) secCard.classList.remove('hidden');

  // Lazy-load detail.json for pinned builds in parallel (for part breakdown, slices & acoustics)
  await Promise.all(state.pinnedRunIds.map(id => ensureRunDetail(id)));

  // Always compute ΔDrag & Est. MPG against each run's tier-matched 70 mph 0° Stock Base Truck (no giant dropdown!)
  const stockByTier = new Map();
  for (const r of state.runs) {
    const mods = (r.part_ids || []).filter(id => state.partsById.get(id)?.role !== 'base' && id !== '2dba0a5255');
    const spd = parseFloat(r.config?.speed_mph ?? 70) || 70;
    const yaw = parseFloat(r.config?.yaw_deg ?? 0) || 0;
    if (mods.length === 0 && stanceKeyFromConfig(r.config) === 'stock' && r.metrics?.drag_n != null && Math.abs(yaw) < 0.5 && Math.abs(spd - 70) < 1) {
      if (!stockByTier.has(r.preset)) stockByTier.set(r.preset, r);
    }
  }
  const primaryStock = stockByTier.get('eng_aero') || stockByTier.get('quick_aero') || state.runs[0];
  const refMpg = parseFloat(el('multi-ref-mpg')?.value || '21.0');
  const refGal100 = 100.0 / refMpg;

  tray.innerHTML = state.pinnedRunIds.map(id => {
    const r = state.runsById.get(id);
    const pi = presetInfo(r.preset);
    const yaw = parseFloat(r.config?.yaw_deg || 0) || 0;
    const spd = Math.round(parseFloat(r.config?.speed_mph || 70) || 70);
    const windBadge = (Math.abs(yaw) >= 0.5 || spd !== 70)
      ? `<span class="badge badge-warn" style="padding:1px 5px;font-size:9.5px;">${spd !== 70 ? `${spd}mph ` : ''}${Math.abs(yaw) >= 0.5 ? `Yaw ${yaw > 0 ? '+' : ''}${yaw.toFixed(0)}°` : '0°'}</span>`
      : '';
    const isStock = (r.part_ids || []).filter(pid => state.partsById.get(pid)?.role !== 'base' && pid !== '2dba0a5255').length === 0 && stanceKeyFromConfig(r.config) === 'stock' && Math.abs(yaw) < 0.5 && spd === 70;
    return `
      <span class="pin-chip${isStock ? ' is-ref' : ''}">
        ${isStock ? '<span class="badge badge-cyan" style="padding:1px 5px;font-size:9.5px;">STOCK</span>' : ''}
        <span>${canonicalBuildTitle(r, state.partsById)}</span>
        ${windBadge}
        <span class="tier-badge ${pi.cls}">${pi.short}</span>
        <button type="button" class="pin-chip-x" data-unpin="${id}" title="Remove from compare">×</button>
      </span>
    `;
  }).join('');
  tray.querySelectorAll('[data-unpin]').forEach(b => b.addEventListener('click', () => togglePinRun(b.dataset.unpin)));

  const runs = state.pinnedRunIds.map(id => state.runsById.get(id)).filter(r => r && r.metrics?.cd != null);
  const tableWrap = el('multi-table-wrap');
  const chartsWrap = el('multi-charts-wrap');
  if (chartsWrap) chartsWrap.classList.remove('hidden');

  const sorted = [...runs].sort((a, b) => (a.metrics.drag_n || 0) - (b.metrics.drag_n || 0));
  const rows = sorted.map(r => {
    const m = r.metrics;
    const tierRef = stockByTier.get(r.preset) || primaryStock;
    const refM = tierRef?.metrics || m;
    const yaw = parseFloat(r.config?.yaw_deg || 0) || 0;
    const spd = Math.round(parseFloat(r.config?.speed_mph || 70) || 70);
    const isCalmStock = (r.part_ids || []).filter(pid => state.partsById.get(pid)?.role !== 'base' && pid !== '2dba0a5255').length === 0 && stanceKeyFromConfig(r.config) === 'stock' && Math.abs(yaw) < 0.5 && spd === 70;
    const dDrag = isCalmStock ? 0 : (m.drag_n - (refM.drag_n || m.drag_n));
    const dPct = isCalmStock ? 0 : (refM.drag_n ? (100.0 * dDrag / refM.drag_n) : 0);
    const dHp = isCalmStock ? 0 : (m.aero_power_hp - (refM.aero_power_hp || m.aero_power_hp));
    const dGal = isCalmStock ? 0 : ((m.aero_gal_per_100mi || 0) - (refM.aero_gal_per_100mi || 0));
    const estMpg = 100.0 / Math.max(0.5, refGal100 + dGal);
    const dMpg = estMpg - refMpg;
    const ac = m.acoustics || {};
    const noiseNum = ac.available ? ac.max_oaspl_dba : ac.broadband_roof_peak_db;
    const noiseLabel = ac.available ? `${ac.max_oaspl_dba} dBA` : (ac.broadband_roof_peak_db != null ? `${ac.broadband_roof_peak_db} dB (BB)` : '—');
    const whistleTxt = ac.top_whistle ? `${ac.top_whistle.frequency_hz} Hz` : '—';
    const windSuffix = (Math.abs(yaw) >= 0.5 || spd !== 70)
      ? ` · ${spd !== 70 ? `${spd} mph ` : ''}${Math.abs(yaw) >= 0.5 ? `Yaw ${yaw > 0 ? '+' : ''}${yaw.toFixed(0)}°` : '0°'}`
      : '';
    return { run: r, isStock: isCalmStock, label: canonicalBuildTitle(r, state.partsById) + windSuffix, pInfo: presetInfo(r.preset), m, dDrag, dPct, dHp, estMpg, dMpg, noiseNum, noiseLabel, whistleTxt };
  });
  const refRun = primaryStock;

  const fmtSign = (v, d = 1) => `${v > 0 ? '+' : ''}${v.toFixed(d)}`;
  tableWrap.innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Rank / Build</th>
          <th>Tier</th>
          <th>Cd</th>
          <th>CdA [m²]</th>
          <th>Drag [N]</th>
          <th>ΔDrag vs Ref</th>
          <th>Power [HP]</th>
          <th>Est. Hwy MPG</th>
          <th>Wind Noise</th>
          <th>Top Whistle</th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        ${rows.map((x, idx) => `
          <tr>
            <td><strong>#${idx + 1} ${x.label}</strong>${x.run.id === refRun.id ? ' <span class="badge badge-cyan">REF</span>' : ''}</td>
            <td><span class="tier-badge ${x.pInfo.cls}">${x.pInfo.short}</span></td>
            <td>${x.m.cd.toFixed(4)}</td>
            <td>${x.m.cda_m2.toFixed(3)}</td>
            <td><strong>${x.m.drag_n.toFixed(1)}</strong></td>
            <td class="${x.dDrag <= 0 ? 'kpi-good' : 'kpi-bad'}">${fmtSign(x.dDrag, 1)} N (${fmtSign(x.dPct, 1)}%)</td>
            <td>${x.m.aero_power_hp.toFixed(1)} (${fmtSign(x.dHp, 1)})</td>
            <td class="${x.dMpg >= 0 ? 'kpi-good' : 'kpi-bad'}"><strong>${x.estMpg.toFixed(2)}</strong> (${fmtSign(x.dMpg, 2)})</td>
            <td>${x.noiseLabel}</td>
            <td>${x.whistleTxt}</td>
            <td><button type="button" class="btn-xs btn-tbl-inspect" data-rid="${x.run.id}">3D →</button></td>
          </tr>
        `).join('')}
      </tbody>
    </table>
  `;
  tableWrap.querySelectorAll('.btn-tbl-inspect').forEach(btn => {
    btn.addEventListener('click', () => {
      unlockBuildTabs(btn.dataset.rid);
      selectResultRun(btn.dataset.rid);
      switchTab('results');
    });
  });

  const chartNames = rows.map(x => `${x.label} [${x.pInfo.short}]`);
  Plotly.react('multi-drag-chart', [{
    type: 'bar',
    orientation: 'h',
    y: chartNames.slice().reverse(),
    x: rows.map(x => x.m.drag_n).reverse(),
    text: rows.map(x => `${x.m.drag_n.toFixed(0)} N · ${x.estMpg.toFixed(1)} MPG`).reverse(),
    textposition: 'auto',
    marker: { color: rows.map(x => x.run.id === refRun.id ? '#38bdf8' : (x.dDrag <= 0 ? '#22c55e' : '#f59e0b')).reverse() },
  }], {
    title: { text: 'Total Aero Drag Across Pinned Builds (Lower = Better)', font: { size: 12, color: '#e2e8f0' } },
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
    font: { color: '#cbd5e1', size: 11 },
    margin: { l: 235, r: 20, t: 36, b: 40 },
    xaxis: { title: 'Total Drag Force [N]', gridcolor: '#1e293b' },
  }, { displayModeBar: false, responsive: true });

  const noiseRows = rows.filter(x => x.noiseNum != null);
  if (noiseRows.length) {
    Plotly.react('multi-pareto-chart', [{
      type: 'scatter',
      mode: 'markers+text',
      x: noiseRows.map(x => x.m.drag_n),
      y: noiseRows.map(x => x.noiseNum),
      text: noiseRows.map((x, i) => `#${i + 1} ${x.label.slice(0, 24)}`),
      textposition: 'top center',
      marker: { size: 13, color: noiseRows.map(x => x.run.id === refRun.id ? '#38bdf8' : '#a78bfa'), line: { color: '#f8fafc', width: 1.5 } },
    }], {
      title: { text: 'Drag vs. Wind Noise Tradeoff (Bottom-Left = Best)', font: { size: 12, color: '#e2e8f0' } },
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 11 },
      margin: { l: 60, r: 20, t: 36, b: 42 },
      xaxis: { title: 'Total Drag Force [N]', gridcolor: '#1e293b' },
      yaxis: { title: 'Wind Noise [dBA or Broadband dB]', gridcolor: '#1e293b' },
    }, { displayModeBar: false, responsive: true });
  } else {
    el('multi-pareto-chart').innerHTML = '<div class="empty-state">Noise tradeoff populates for runs with acoustic data.</div>';
  }

  const partNames = Array.from(new Set(rows.flatMap(x => (x.m.part_breakdown || []).map(p => p.name))));
  if (partNames.length) {
    const stackTraces = partNames.map(pname => ({
      type: 'bar',
      name: shortPartName(pname),
      x: chartNames,
      y: rows.map(x => (x.m.part_breakdown || []).find(p => p.name === pname)?.drag_n || 0),
    }));
    Plotly.react('multi-parts-chart', stackTraces, {
      title: { text: 'Per-Component Drag Breakdown [N]', font: { size: 12, color: '#e2e8f0' } },
      barmode: 'stack',
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 10.5 },
      margin: { l: 55, r: 15, t: 36, b: 85 },
      yaxis: { title: 'Drag [N]', gridcolor: '#1e293b' },
      legend: { orientation: 'h', y: -0.35 },
    }, { displayModeBar: false, responsive: true });
  }

  const acRuns = rows.filter(x => x.m.acoustics?.available && x.m.acoustics.probes?.length);
  if (acRuns.length) {
    const fftTraces = acRuns.map(x => {
      const pr = x.m.acoustics.probes.find(p => p.name === 'roof_mid_rack') || x.m.acoustics.probes[0];
      return { x: pr.freqs_hz, y: pr.spl_dba, name: `${x.label} (${pr.oaspl_dba} dBA)`, mode: 'lines' };
    });
    Plotly.react('multi-acoustics-chart', fftTraces, {
      title: { text: 'Wind Noise FFT Spectrum Overlay (ULTIMATE Runs)', font: { size: 12, color: '#e2e8f0' } },
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 11 },
      margin: { l: 55, r: 15, t: 36, b: 42 },
      xaxis: { title: 'Frequency [Hz]', type: 'log', gridcolor: '#1e293b' },
      yaxis: { title: 'SPL [dBA]', gridcolor: '#1e293b' },
      legend: { orientation: 'h', y: -0.28 },
    }, { displayModeBar: false, responsive: true });
  } else {
    el('multi-acoustics-chart').innerHTML = '<div class="empty-state">Pin 1+ ULTIMATE runs to overlay transient aeroacoustic FFT spectra here.</div>';
  }

  // 5. Side-by-Side Flow & Noise Slices across pinned builds (shown automatically when 2+ builds pinned)
  renderPinnedSlicesCompare(rows);
}

function renderPinnedSlicesCompare(rows) {
  const card = el('multi-slices-card');
  const grid = el('multi-slices-grid');
  if (!card || !grid) return;
  if (!rows || rows.length < 2) {
    card.classList.add('hidden');
    grid.innerHTML = '';
    return;
  }
  card.classList.remove('hidden');
  const sliceKey = el('multi-slice-type')?.value || 'y3_centerline_u_mag';
  const sliceTitle = el('multi-slice-type')?.selectedOptions?.[0]?.textContent || sliceKey;
  const lbItems = [];
  grid.innerHTML = rows.map((x, idx) => {
    const src = x.run.slices?.[sliceKey];
    if (!src) return '';
    const lbIdx = lbItems.push({ url: src, caption: `#${idx + 1} ${x.label} [${x.pInfo.short}] — ${sliceTitle} (${x.m.drag_n.toFixed(1)} N)` }) - 1;
    return `
      <div class="multi-slice-tile" data-lb-idx="${lbIdx}">
        <img src="${src}" loading="lazy" alt="${x.label} ${sliceTitle}" />
        <div class="multi-slice-cap">
          <strong>#${idx + 1} ${x.label}</strong>
          <span>${x.m.drag_n.toFixed(1)} N</span>
        </div>
      </div>
    `;
  }).join('');
  grid.querySelectorAll('.multi-slice-tile').forEach(tile => {
    tile.addEventListener('click', () => openGalleryLightbox(lbItems, parseInt(tile.dataset.lbIdx, 10)));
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
  const stockByPreset = new Map();
  for (const r of validRecords) {
    if (r.modIds.length === 0 && r.stanceKey === 'stock') {
      stockByPreset.set(r.preset, r);
    }
  }
  const primaryStock = stockByPreset.get('quick_aero') || stockByPreset.get('eng_aero') || validRecords[0];
  if (!primaryStock) return;

  const calcDelta = (rec) => {
    const m = rec.run.metrics;
    const tierBase = stockByPreset.get(rec.preset) || primaryStock;
    const baseDrag = tierBase.run.metrics.drag_n;
    const baseGal = tierBase.run.metrics.aero_gal_per_100mi || 0;
    const dDrag = m.drag_n - baseDrag;
    const dPct = baseDrag ? (100.0 * dDrag / baseDrag) : 0;
    const estMpg = 100.0 / Math.max(0.5, refGal100 + ((m.aero_gal_per_100mi || 0) - baseGal));
    const dMpg = estMpg - refMpg;
    return { rec, m, dDrag, dPct, estMpg, dMpg, tierBase };
  };

  // Pick one best screening run per unique buildKey across quick_aero / eng_aero (prefer eng_aero if both exist)
  const screenByBuild = new Map();
  for (const r of validRecords) {
    if (r.preset !== 'quick_aero' && r.preset !== 'eng_aero') continue;
    const prev = screenByBuild.get(r.buildKey);
    if (!prev || r.presetTier > prev.presetTier) screenByBuild.set(r.buildKey, r);
  }
  const screenRecords = Array.from(screenByBuild.values());

  // All 1-mod solo runs (plus stock + lift/tire stance runs), sorted by ΔDrag vs matching tier Stock Base Truck!
  const soloEntries = screenRecords
    .filter(r => (r.modIds.length === 1 && r.stanceKey === 'stock') || r.modIds.length === 0)
    .map(calcDelta)
    .sort((a, b) => a.dDrag - b.dDrag);

  const stockEntry = soloEntries.find(x => x.rec.modIds.length === 0 && x.rec.stanceKey === 'stock') || calcDelta(primaryStock);
  const nonStockSolo = soloEntries.filter(x => !(x.rec.modIds.length === 0 && x.rec.stanceKey === 'stock'));
  const bestMod = nonStockSolo[0];
  const worstMod = nonStockSolo[nonStockSolo.length - 1];
  const beatStockCount = nonStockSolo.filter(x => x.dDrag < 0).length;
  const fmtS = (v, d = 1) => `${v > 0 ? '+' : ''}${v.toFixed(d)}`;

  kpiHost.innerHTML = [
    ['Best Single Mod (Lowest Drag)', bestMod ? bestMod.rec.title : '—', bestMod ? `${fmtS(bestMod.dDrag, 1)} N (${fmtS(bestMod.dPct, 1)}%) · ${bestMod.estMpg.toFixed(2)} MPG` : '', 'kpi-good'],
    ['Stock Base Ridgeline (70 mph)', `${primaryStock.run.metrics.drag_n.toFixed(1)} N`, `Matched to each run's mesh tier · Ref ${refMpg.toFixed(1)} MPG`, ''],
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
    text: soloEntries.map(x => (x.rec.modIds.length === 0 && x.rec.stanceKey === 'stock') ? `STOCK BASELINE (0.0 N)` : `${fmtS(x.dDrag, 1)} N (${fmtS(x.dPct, 1)}%) · ${x.estMpg.toFixed(1)} MPG`).reverse(),
    textposition: 'outside',
    marker: {
      color: soloEntries.map(x => (x.rec.modIds.length === 0 && x.rec.stanceKey === 'stock') ? '#38bdf8' : (x.dDrag <= 0 ? '#22c55e' : (x.dPct < 6 ? '#f59e0b' : '#f43f5e'))).reverse(),
    },
  }], {
    title: { text: 'Drag Change vs. Stock Ridgeline — All Single-Mod & Stance Tests (Left / Green = Better Aero)', font: { size: 12.5, color: '#e2e8f0' } },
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
      items = screenRecords.filter(r => r.modIds.length === 0).map(calcDelta);
    } else if (catId === 'cargo_tents') {
      // Include solo roof cargo + 2-part rack+RTT combos so every tent/box is represented!
      const bucketIds = new Set(idx.groupBuckets.get('cargo_tents').map(o => o.id));
      items = screenRecords
        .filter(r => r.stanceKey === 'stock' && r.modIds.length <= 2 && r.modIds.some(id => bucketIds.has(id)))
        .map(calcDelta);
    } else {
      const bucketIds = new Set(idx.groupBuckets.get(catId).map(o => o.id));
      items = screenRecords
        .filter(r => r.stanceKey === 'stock' && r.modIds.length === 1 && bucketIds.has(r.modIds[0]))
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
          <button type="button" class="btn-xs btn-cat-send" data-cat-runs="${catRunIds.join(',')}">Compare Category in Tab 1 →</button>
        </div>
        <div class="winner-callout">
          <div>
            <div class="winner-callout-name">🏆 Lowest Drag: ${winner.rec.title}</div>
            <div class="winner-callout-meta">${winner.m.drag_n.toFixed(1)} N (${fmtS(winner.dDrag, 1)} N / ${fmtS(winner.dPct, 1)}% vs stock) · Est. ${winner.estMpg.toFixed(2)} MPG</div>
          </div>
          <button type="button" class="btn-xs btn-win-3d" data-rid="${winner.rec.id}">3D →</button>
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
                <td><button type="button" class="btn-xs btn-win-3d" data-rid="${x.rec.id}">3D</button></td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    `);
  }
  catGrid.innerHTML = cardsHtml.join('');

  catGrid.querySelectorAll('.btn-win-3d').forEach(btn => {
    btn.addEventListener('click', () => {
      unlockBuildTabs(btn.dataset.rid);
      selectResultRun(btn.dataset.rid);
      switchTab('results');
    });
  });
  catGrid.querySelectorAll('.btn-cat-send').forEach(btn => {
    btn.addEventListener('click', () => {
      state.pinnedRunIds = btn.dataset.catRuns.split(',').filter(Boolean);
      if (state.pinnedRunIds.length) unlockBuildTabs(state.pinnedRunIds[0]);
      renderFacetConfigurator();
      renderPinTrayAndCompare();
      switchTab('compare');
    });
  });
}

// ---------- Pairwise A vs B Compare ----------
function runPairwiseCompare() {
  const baseRun = state.runsById.get(el('cmp-base')?.value);
  const modRun = state.runsById.get(el('cmp-mod')?.value);
  if (!baseRun || !modRun) return;

  const mb = baseRun.metrics || {};
  const mm = modRun.metrics || {};
  const refMpg = parseFloat(el('cmp-mpg')?.value || '21.0');
  const dDrag = (mm.drag_n || 0) - (mb.drag_n || 0);
  const dPct = mb.drag_n ? (100.0 * dDrag / mb.drag_n) : 0;
  const dCd = (mm.cd || 0) - (mb.cd || 0);
  const dHp = (mm.aero_power_hp || 0) - (mb.aero_power_hp || 0);
  const dGal = (mm.aero_gal_per_100mi || 0) - (mb.aero_gal_per_100mi || 0);
  const estMpg = 100.0 / Math.max(0.5, (100.0 / refMpg) + dGal);
  const dMpg = estMpg - refMpg;

  el('cmp-output').classList.remove('hidden');
  const sgn = (v, d = 1) => `${v > 0 ? '+' : ''}${v.toFixed(d)}`;
  el('cmp-kpis').innerHTML = [
    ['Δ Drag Force', `${sgn(dDrag, 1)} N`, `${sgn(dPct, 1)}% (${mb.drag_n?.toFixed(1)} → ${mm.drag_n?.toFixed(1)} N)`, dDrag <= 0 ? 'kpi-good' : 'kpi-bad'],
    ['Δ Drag Coeff Cd', sgn(dCd, 4), `${mb.cd?.toFixed(4)} → ${mm.cd?.toFixed(4)}`, dCd <= 0 ? 'kpi-good' : 'kpi-bad'],
    ['Δ Aero Power', `${sgn(dHp, 2)} HP`, `${mb.aero_power_hp?.toFixed(1)} → ${mm.aero_power_hp?.toFixed(1)} HP`, dHp <= 0 ? 'kpi-good' : 'kpi-bad'],
    ['Est. Highway MPG', `${estMpg.toFixed(2)} MPG`, `${sgn(dMpg, 2)} MPG vs ${refMpg.toFixed(1)} baseline`, dMpg >= 0 ? 'kpi-good' : 'kpi-bad'],
  ].map(([l, v, sub, cls]) => `
    <div class="kpi"><div class="kpi-label">${l}</div><div class="kpi-val ${cls}">${v}</div><div class="kpi-sub">${sub}</div></div>
  `).join('');

  const pNames = Array.from(new Set([
    ...(mb.part_breakdown || []).map(p => p.name),
    ...(mm.part_breakdown || []).map(p => p.name),
  ]));
  const baseLabel = canonicalBuildTitle(baseRun, state.partsById);
  const modLabel = canonicalBuildTitle(modRun, state.partsById);
  Plotly.react('cmp-parts-chart', [
    { type: 'bar', name: `A: ${baseLabel}`, x: pNames.map(shortPartName), y: pNames.map(n => (mb.part_breakdown || []).find(p => p.name === n)?.drag_n || 0), marker: { color: '#38bdf8' } },
    { type: 'bar', name: `B: ${modLabel}`, x: pNames.map(shortPartName), y: pNames.map(n => (mm.part_breakdown || []).find(p => p.name === n)?.drag_n || 0), marker: { color: '#f59e0b' } },
  ], {
    barmode: 'group', paper_bgcolor: '#131926', plot_bgcolor: '#0d1117', font: { color: '#cbd5e1', size: 11 },
    margin: { l: 55, r: 15, t: 15, b: 85 }, yaxis: { title: 'Drag [N]', gridcolor: '#1e293b' }, legend: { orientation: 'h', y: 1.15 },
  }, { displayModeBar: false, responsive: true });

  const ab = mb.acoustics;
  const am = mm.acoustics;
  if (ab?.available && am?.available && ab.probes?.length && am.probes?.length) {
    const pb = ab.probes.find(p => p.name === 'roof_mid_rack') || ab.probes[0];
    const pm = am.probes.find(p => p.name === 'roof_mid_rack') || am.probes[0];
    Plotly.react('cmp-acoustics-chart', [
      { x: pb.freqs_hz, y: pb.spl_dba, name: `A: ${baseLabel} (${pb.oaspl_dba} dBA)`, mode: 'lines', line: { color: '#38bdf8' } },
      { x: pm.freqs_hz, y: pm.spl_dba, name: `B: ${modLabel} (${pm.oaspl_dba} dBA)`, mode: 'lines', line: { color: '#f59e0b' } },
    ], {
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117', font: { color: '#cbd5e1', size: 11 },
      margin: { l: 55, r: 15, t: 15, b: 42 }, xaxis: { title: 'Frequency [Hz]', type: 'log', gridcolor: '#1e293b' }, yaxis: { title: 'SPL [dBA]', gridcolor: '#1e293b' }, legend: { orientation: 'h', y: 1.15 },
    }, { displayModeBar: false, responsive: true });
  } else {
    el('cmp-acoustics-chart').innerHTML = '<div class="empty-state">Select two ULTIMATE runs to overlay full transient acoustic FFT spectra.</div>';
  }

  const pairs = [
    ['y3_centerline_u_mag', 'Centerline Velocity |U|'],
    ['z1_roof_u_mag', 'Roof Plan Velocity |U|'],
    ['y3_centerline_cp', 'Centerline Pressure Cp'],
    ['y3_centerline_noise_db', 'Centerline Wind Noise dB'],
  ];
  const cmpGrid = el('cmp-renders');
  const lbItems = [];
  cmpGrid.innerHTML = pairs.map(([stem, title]) => {
    const srcA = baseRun.slices?.[stem];
    const srcB = modRun.slices?.[stem];
    if (!srcA && !srcB) return '';
    const idxA = srcA ? (lbItems.push({ url: srcA, caption: `A: ${baseLabel} — ${title}` }) - 1) : -1;
    const idxB = srcB ? (lbItems.push({ url: srcB, caption: `B: ${modLabel} — ${title}` }) - 1) : -1;
    return `
      <div class="cmp-pair-card">
        <div class="render-cap"><strong>${title}</strong></div>
        <div class="cmp-pair-imgs">
          ${srcA ? `<figure class="cmp-fig" data-lb-idx="${idxA}"><img src="${srcA}" loading="lazy" alt="${title} A" /><figcaption>A: ${baseLabel}</figcaption></figure>` : ''}
          ${srcB ? `<figure class="cmp-fig" data-lb-idx="${idxB}"><img src="${srcB}" loading="lazy" alt="${title} B" /><figcaption>B: ${modLabel}</figcaption></figure>` : ''}
        </div>
      </div>
    `;
  }).join('');
  cmpGrid.querySelectorAll('.cmp-fig').forEach(fig => {
    fig.addEventListener('click', () => openGalleryLightbox(lbItems, parseInt(fig.dataset.lbIdx, 10)));
  });
}

// ---------- Tab 3: Results, 6 Slice Boxes, Aeroacoustics (Zero Flat Run Lists!) ----------
function renderQuickSwitchStrip(hostId, activeId, onPick) {
  const host = el(hostId);
  if (!host) return;
  if (state.pinnedRunIds.length < 2) {
    host.classList.add('hidden');
    host.innerHTML = '';
    return;
  }
  host.classList.remove('hidden');
  host.innerHTML = '<span class="hint" style="align-self:center;margin-right:4px;">Your Compare List:</span>' +
    state.pinnedRunIds.map(id => {
      const r = state.runsById.get(id);
      if (!r) return '';
      const active = id === activeId;
      return `<button type="button" class="btn-xs${active ? ' btn-primary' : ''}" data-qs-id="${id}">${canonicalBuildTitle(r, state.partsById)}</button>`;
    }).join('');
  host.querySelectorAll('[data-qs-id]').forEach(btn => {
    btn.addEventListener('click', () => onPick(btn.dataset.qsId));
  });
}

async function selectResultRun(runId) {
  const run = await ensureRunDetail(runId);
  if (!run) return;
  state.activeRunId = runId;

  const m = run.metrics || {};
  const title = canonicalBuildTitle(run, state.partsById);
  const pi = presetInfo(run.preset);
  const stKey = stanceKeyFromConfig(run.config);

  if (el('res-active-title')) el('res-active-title').textContent = title;
  renderQuickSwitchStrip('res-quick-switch', runId, (id) => selectResultRun(id));

  // Meta badges
  const badges = [
    `<span class="tier-badge ${pi.cls}">${pi.short}</span>`,
    `<span class="badge">${run.config?.speed_mph ?? 70} mph · Yaw ${run.config?.yaw_deg ?? 0}°</span>`,
  ];
  if (stKey !== 'stock') badges.push(`<span class="badge badge-cyan">${stanceLabelFromKey(stKey, state.activeVehicleId)}</span>`);
  if (m.cell_count) badges.push(`<span class="badge">${(m.cell_count / 1e6).toFixed(2)}M cells</span>`);
  if (m.rotating_wheels) badges.push(`<span class="badge badge-cyan">Spinning Wheels</span>`);
  el('res-meta-badges').innerHTML = badges.join('');

  // Hero KPIs
  const ac = m.acoustics || {};
  const noiseVal = ac.available ? `${ac.max_oaspl_dba} dBA` : (ac.broadband_roof_peak_db != null ? `${ac.broadband_roof_peak_db} dB` : '—');
  const noiseSub = ac.available
    ? (ac.top_whistle ? `Whistle ${ac.top_whistle.frequency_hz} Hz` : 'Transient IDDES')
    : 'Broadband Proudman Est.';
  el('res-kpis').innerHTML = [
    ['Drag Coefficient Cd', m.cd?.toFixed(4) ?? '—', `Ref Area ${m.ref_area_m2?.toFixed(2) ?? '—'} m²`],
    ['Drag Area CdA', `${m.cda_m2?.toFixed(3) ?? '—'} m²`, `${m.cda_ft2?.toFixed(2) ?? '—'} ft²`],
    ['Total Aero Drag', `${m.drag_n?.toFixed(1) ?? '—'} N`, `${m.drag_lbf?.toFixed(1) ?? '—'} lbf @ ${run.config?.speed_mph ?? 70} mph`],
    ['Aero Power Required', `${m.aero_power_hp?.toFixed(1) ?? '—'} HP`, `${m.aero_power_kw?.toFixed(1) ?? '—'} kW`],
    ['Aero Fuel Burn', `${m.aero_gal_per_100mi?.toFixed(2) ?? '—'} gal/100mi`, 'Aerodynamic load component'],
    ['Lift Coefficient Cl', m.cl?.toFixed(3) ?? '—', `${m.lift_n?.toFixed(0) ?? '—'} N (+up / -down)`],
    ['Wind Noise', noiseVal, noiseSub],
  ].map(([l, v, s]) => `<div class="kpi"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div><div class="kpi-sub">${s}</div></div>`).join('');

  // 6 Paired MRI Slice Boxes
  renderSliceBoxes(run);

  // Full-Width Interactive 3D Hero Card
  const hero = el('res-3d-hero');
  if (run.has_3d) {
    const thumb = run.slices?.surface_cp || run.slices?.y3_centerline_u_mag || '';
    hero.innerHTML = `
      <div class="hero3d-card" id="btn-launch-3d-hero">
        <div class="hero3d-thumb-wrap">
          ${thumb ? `<img src="${thumb}" alt="3D Surface Cp Preview" />` : ''}
          <div class="hero3d-overlay">
            <span class="hero3d-pill">▶ Launch Interactive 3D Wind Tunnel &amp; Smoke-Wand Streamers</span>
          </div>
        </div>
        <div class="hero3d-meta">
          <div>
            <strong>Interactive 3D Truck, Flow Slices, Wake Balloon &amp; 13 Smoke-Wand Streamer Rakes</strong>
            <div class="hint">Orbit, zoom, toggle Surface Cp / Drag Density / Velocity / Noise, 13 streamer sheets &amp; wake loss iso-surface — 100% live in WebGL.</div>
          </div>
          <button type="button" class="btn-primary lg" id="btn-open-3d-main">Open 3D Wind Tunnel ⟳</button>
        </div>
      </div>
    `;
    el('btn-launch-3d-hero')?.addEventListener('click', () => open3DViewer(run.id, title));
  } else {
    hero.innerHTML = '<div class="empty-state">3D surface data not available for this run.</div>';
  }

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
  const run = state.runsById.get(s.runId);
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
  el('lb-caption').textContent = `${canonicalBuildTitle(run, state.partsById)} — ${def?.label || s.key} · ${FIELD_META[s.field]?.label || s.field}`;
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

  const camera = new THREE.PerspectiveCamera(44, wrap.clientWidth / Math.max(wrap.clientHeight, 200), 0.05, 120);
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
        for (const rkey of activeRakes) {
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

// ---------- Tab 4: Client-Side Weight & Balance / Tip-Over (Zero Flat Run Lists!) ----------
function refreshStabilityUI() {
  const run = state.runsById.get(state.wbRunId || state.activeRunId) || state.runs[0];
  if (!run) return;
  state.wbRunId = run.id;
  if (el('wb-active-build-name')) el('wb-active-build-name').textContent = `${canonicalBuildTitle(run, state.partsById)} [${presetInfo(run.preset).short}]`;
  renderQuickSwitchStrip('wb-quick-switch', run.id, (id) => {
    state.wbRunId = id;
    refreshStabilityUI();
  });

  const modParts = (run.part_ids || [])
    .map(id => state.partsById.get(id))
    .filter(p => p && p.role === 'mod');
  const st = normalizeStanceObj(run.config?.stance);
  const stKey = stanceKeyFromConfig(run.config);
  const stBadge = el('wb-stance-badge');
  if (stBadge) stBadge.textContent = stKey === 'stock' ? 'Stock Stance' : stanceLabelFromKey(stKey, state.activeVehicleId);

  const payloadCfg = {
    curb_weight_lbs: parseFloat(el('wb-curb')?.value || '4480'),
    driver_lbs: parseFloat(el('wb-driver')?.value || '185'),
    front_pass_lbs: parseFloat(el('wb-fpass')?.value || '0'),
    rear_pass_lbs: parseFloat(el('wb-rpass')?.value || '0'),
    bed_cargo_lbs: parseFloat(el('wb-bed-cargo')?.value || '0'),
    roof_cargo_lbs: parseFloat(el('wb-roof-cargo')?.value || '0'),
    corner_g: parseFloat(el('wb-corner-g')?.value || '0.35'),
  };

  // If a crosswind run (>= 4° yaw) exists for this exact build, pull its measured CFD Cs to calibrate Tab 4 Rollover Physics!
  const idxWb = buildFacetIndex(state.runs, state.parts);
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
    vehicleDefaults: activeVehicleSpec(),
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
      state.facetSelectedRunId = null;
      renderFacetConfigurator();
    });
  });
  el('btn-facet-reset')?.addEventListener('click', () => {
    state.facetStance = null;
    state.facetPartIds.clear();
    state.facetTier = 'all';
    state.facetSpeed = 'all';
    state.facetYaw = 'all';
    state.facetSelectedRunId = null;
    renderFacetConfigurator();
  });

  el('btn-pin-add-stock')?.addEventListener('click', () => {
    const stockRun = state.runs.find(r => {
      const mods = (r.part_ids || []).filter(id => state.partsById.get(id)?.role !== 'base' && id !== '2dba0a5255');
      return mods.length === 0 && stanceKeyFromConfig(r.config) === 'stock' && r.preset === 'quick_aero';
    }) || state.runs.find(r => {
      const mods = (r.part_ids || []).filter(id => state.partsById.get(id)?.role !== 'base' && id !== '2dba0a5255');
      return mods.length === 0 && stanceKeyFromConfig(r.config) === 'stock';
    });
    if (stockRun && !state.pinnedRunIds.includes(stockRun.id)) {
      state.pinnedRunIds.unshift(stockRun.id);
      renderFacetConfigurator();
      renderPinTrayAndCompare();
    }
  });
  el('btn-pin-clear')?.addEventListener('click', () => {
    state.pinnedRunIds = [];
    renderFacetConfigurator();
    renderPinTrayAndCompare();
  });
  el('winners-ref-mpg')?.addEventListener('change', renderWinnersTab);

  el('multi-ref-run')?.addEventListener('change', () => {
    renderFacetConfigurator();
    renderPinTrayAndCompare();
  });
  el('multi-ref-mpg')?.addEventListener('change', () => {
    renderFacetConfigurator();
    renderPinTrayAndCompare();
  });
  el('multi-slice-type')?.addEventListener('change', renderPinTrayAndCompare);

  // Results & Stability navigation back to universal Configurator
  el('btn-res-back-config')?.addEventListener('click', () => switchTab('compare'));
  el('btn-wb-back-config')?.addEventListener('click', () => switchTab('compare'));
  el('btn-res-open-wb')?.addEventListener('click', () => {
    if (state.activeRunId) state.wbRunId = state.activeRunId;
    switchTab('stability');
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

async function boot() {
  bindEvents();
  try {
    const res = await fetch('./data/index.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const manifest = await res.json();
    state.manifest = manifest;
    state.allParts = manifest.parts || [];
    state.allRuns = manifest.runs || [];
    state.vehicles = manifest.vehicles || [manifest.vehicle_defaults].filter(Boolean);
    selectVehicle('ridgeline_mk2');
  } catch (err) {
    el('pill-dataset').textContent = 'Dataset load error';
    el('facet-match-banner').innerHTML = `<div class="facet-match-banner subset"><div class="facet-match-title">Failed to load CFD dataset: ${err.message}</div></div>`;
  }
}

boot();
