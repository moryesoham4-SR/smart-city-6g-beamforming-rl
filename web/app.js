import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const toThree = (x, y, z) => new THREE.Vector3(x, z, -y);

function beamAnglesToDir(azDeg, elDeg) {
  const az = THREE.MathUtils.degToRad(azDeg);
  const el = THREE.MathUtils.degToRad(elDeg);
  const dx = Math.cos(el) * Math.sin(az);
  const dy = Math.cos(el) * Math.cos(az);
  const dz = Math.sin(el);
  return new THREE.Vector3(dx, dz, -dy).normalize();
}

const state = {
  data: null,
  scenarioIdx: 0,
  policyName: "DQN (PyTorch)",
  stepIdx: 0,
  playing: true,
  speed: 1,
  lastTick: performance.now(),
};

const container = document.getElementById("canvas-container");
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
container.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x060a14);
scene.fog = new THREE.FogExp2(0x060a14, 0.0038);

const camera = new THREE.PerspectiveCamera(
  52,
  container.clientWidth / container.clientHeight,
  0.5,
  600
);
camera.position.set(58, 58, 76);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.target.set(0, 8, 0);

// Lighting
scene.add(new THREE.AmbientLight(0x94a3b8, 0.65));
const dirLight = new THREE.DirectionalLight(0xe2e8f0, 1.35);
dirLight.position.set(50, 95, 40);
dirLight.castShadow = true;
dirLight.shadow.mapSize.set(2048, 2048);
dirLight.shadow.camera.near = 10;
dirLight.shadow.camera.far = 260;
const d = 90;
dirLight.shadow.camera.left = -d;
dirLight.shadow.camera.right = d;
dirLight.shadow.camera.top = d;
dirLight.shadow.camera.bottom = -d;
scene.add(dirLight);

const cityRimLight = new THREE.PointLight(0x38bdf8, 2.2, 160);
cityRimLight.position.set(0, 34, 24);
scene.add(cityRimLight);

// Ground & Mumbai Arterial Roadway
const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(240, 240),
  new THREE.MeshStandardMaterial({ color: 0x0b1220, roughness: 0.95 })
);
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);

const grid = new THREE.GridHelper(200, 40, 0x1e293b, 0x111a2e);
grid.position.y = 0.03;
scene.add(grid);

// East-West Arterial Road + North-South Cross Road
const roadMat = new THREE.MeshStandardMaterial({ color: 0x171f30, roughness: 0.85 });
const ewRoad = new THREE.Mesh(new THREE.PlaneGeometry(152, 22), roadMat);
ewRoad.rotation.x = -Math.PI / 2;
ewRoad.position.y = 0.05;
ewRoad.receiveShadow = true;
scene.add(ewRoad);

const nsRoad = new THREE.Mesh(new THREE.PlaneGeometry(18, 128), roadMat);
nsRoad.rotation.x = -Math.PI / 2;
nsRoad.position.y = 0.055;
nsRoad.receiveShadow = true;
scene.add(nsRoad);

// Dashed lane markings
const laneMat = new THREE.MeshBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.55 });
for (let x = -70; x <= 70; x += 8) {
  const dash = new THREE.Mesh(new THREE.PlaneGeometry(3.8, 0.28), laneMat);
  dash.rotation.x = -Math.PI / 2;
  dash.position.set(x, 0.07, 0);
  scene.add(dash);
}

// Dynamic scene groups
const buildingsGroup = new THREE.Group();
const vehiclesGroup = new THREE.Group();
scene.add(buildingsGroup, vehiclesGroup);

const vehicleMeshes = new Map();

// gNB Tower & 8x8 Array
const gnbMarker = new THREE.Mesh(
  new THREE.BoxGeometry(2.6, 1.8, 0.8),
  new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.9 })
);
const gnbPole = new THREE.Mesh(
  new THREE.CylinderGeometry(0.3, 0.4, 3.2, 12),
  new THREE.MeshStandardMaterial({ color: 0x94a3b8 })
);
scene.add(gnbMarker, gnbPole);

// UE Commuter Marker + Pulse Ring + Trail
const ueMesh = new THREE.Mesh(
  new THREE.SphereGeometry(1.15, 20, 20),
  new THREE.MeshStandardMaterial({ color: 0x22d3ee, emissive: 0x06b6d4, emissiveIntensity: 1.2 })
);
const ueRing = new THREE.Mesh(
  new THREE.RingGeometry(1.6, 2.2, 32),
  new THREE.MeshBasicMaterial({ color: 0x22d3ee, side: THREE.DoubleSide, transparent: true, opacity: 0.7 })
);
ueRing.rotation.x = -Math.PI / 2;
scene.add(ueMesh, ueRing);

const trailGeo = new THREE.BufferGeometry();
const trailLine = new THREE.Line(
  trailGeo,
  new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.55 })
);
scene.add(trailLine);

// Volumetric 3D Beam Cone (apex at origin, opens along +Y so quaternion rotates from +Y to dir)
const beamLength = 78;
const beamGeo = new THREE.ConeGeometry(8.5, beamLength, 36, 1, true);
beamGeo.translate(0, -beamLength / 2, 0);
beamGeo.rotateX(Math.PI); // apex at (0,0,0), opening toward +Y
const beamMat = new THREE.MeshBasicMaterial({
  color: 0x10b981,
  transparent: true,
  opacity: 0.24,
  side: THREE.DoubleSide,
  depthWrite: false,
  blending: THREE.AdditiveBlending,
});
const beamCone = new THREE.Mesh(beamGeo, beamMat);
scene.add(beamCone);

// Direct LoS Ray & 1-Bounce Reflection Rays
const losRayMat = new THREE.LineBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.85 });
const losRayGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
const losRay = new THREE.Line(losRayGeo, losRayMat);
scene.add(losRay);

const reflRayMat = new THREE.LineBasicMaterial({ color: 0xc084fc, transparent: true, opacity: 0.95 });
const reflRayGeo = new THREE.BufferGeometry().setFromPoints([
  new THREE.Vector3(),
  new THREE.Vector3(),
  new THREE.Vector3(),
]);
const reflRay = new THREE.Line(reflRayGeo, reflRayMat);
reflRay.visible = false;
scene.add(reflRay);

const reflNode = new THREE.Mesh(
  new THREE.SphereGeometry(1.1, 16, 16),
  new THREE.MeshBasicMaterial({ color: 0xe879f9 })
);
reflNode.visible = false;
scene.add(reflNode);

let gnbPosThree = new THREE.Vector3(0, 24, 24);

function buildStaticBuildings(sceneData) {
  buildingsGroup.clear();
  const [gx, gy, gz] = sceneData.gnb_position;
  gnbPosThree = toThree(gx, gy, gz);
  gnbMarker.position.copy(gnbPosThree).add(new THREE.Vector3(0, 1.6, 0));
  gnbPole.position.copy(gnbPosThree).add(new THREE.Vector3(0, 0.2, 0));
  beamCone.position.copy(gnbMarker.position);

  for (const b of sceneData.buildings) {
    const sx = b.x_max - b.x_min;
    const sy = b.y_max - b.y_min;
    const sz = b.z_max - b.z_min;
    const cx = 0.5 * (b.x_min + b.x_max);
    const cy = 0.5 * (b.y_min + b.y_max);
    const cz = 0.5 * (b.z_min + b.z_max);

    const isReflective = b.reflectivity >= 0.82;
    const mesh = new THREE.Mesh(
      new THREE.BoxGeometry(sx, sz, sy),
      new THREE.MeshStandardMaterial({
        color: isReflective ? 0x1e3a5f : 0x1e293b,
        metalness: isReflective ? 0.55 : 0.2,
        roughness: isReflective ? 0.25 : 0.75,
        transparent: true,
        opacity: 0.92,
      })
    );
    mesh.position.copy(toThree(cx, cy, cz));
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(mesh.geometry),
      new THREE.LineBasicMaterial({
        color: isReflective ? 0x38bdf8 : 0x475569,
        transparent: true,
        opacity: isReflective ? 0.45 : 0.35,
      })
    );
    mesh.add(edges);
    buildingsGroup.add(mesh);
  }
}

function getOrCreateVehicleMesh(v) {
  if (vehicleMeshes.has(v.id)) return vehicleMeshes.get(v.id);
  const [dx, dy, dz] = v.dimensions;
  const colorMap = {
    bus: 0xef4444,
    truck: 0xf97316,
    car: 0xfacc15,
  };
  const mesh = new THREE.Mesh(
    new THREE.BoxGeometry(dx, dz, dy),
    new THREE.MeshStandardMaterial({
      color: colorMap[v.kind] || 0x94a3b8,
      roughness: 0.45,
      metalness: 0.25,
    })
  );
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  vehiclesGroup.add(mesh);
  vehicleMeshes.set(v.id, mesh);
  return mesh;
}

function drawSinrChart(scenario, policyName, currentStep) {
  const canvas = document.getElementById("sinr-chart");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const selectedSteps = scenario.policies[policyName];
  const naiveSteps = scenario.policies["Naive LoS Greedy"];
  const n = selectedSteps.length;
  const minDb = -15;
  const maxDb = 35;

  const yMap = (db) => H - 18 - ((Math.max(minDb, Math.min(maxDb, db)) - minDb) / (maxDb - minDb)) * (H - 28);
  const xMap = (i) => 28 + (i / Math.max(1, n - 1)) * (W - 38);

  // Outage threshold line at 0 dB
  const yZero = yMap(0);
  ctx.strokeStyle = "rgba(244, 63, 94, 0.45)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(28, yZero);
  ctx.lineTo(W - 10, yZero);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#64748b";
  ctx.font = "10px monospace";
  ctx.fillText("0dB", 2, yZero + 3);
  ctx.fillText("30", 6, yMap(30) + 3);

  const plotLine = (steps, color, width) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    steps.forEach((s, i) => {
      const px = xMap(i);
      const py = yMap(s.sinr_db);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  };

  if (naiveSteps && policyName !== "Naive LoS Greedy") {
    plotLine(naiveSteps, "rgba(245, 158, 11, 0.55)", 1.4);
  }
  plotLine(selectedSteps, "#38bdf8", 2.1);

  // Playhead
  const cx = xMap(currentStep);
  ctx.strokeStyle = "rgba(226, 232, 240, 0.7)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx, 6);
  ctx.lineTo(cx, H - 14);
  ctx.stroke();
}

function renderFrame() {
  if (!state.data) return;
  const scenario = state.data.scenarios[state.scenarioIdx];
  const frame = scenario.timeline[state.stepIdx];
  const polFrame = scenario.policies[state.policyName][state.stepIdx];

  // Update UE & breadcrumb trail
  const ueThree = toThree(...frame.ue_position);
  ueMesh.position.copy(ueThree);
  ueRing.position.set(ueThree.x, 0.14, ueThree.z);

  const trailPts = [];
  for (let i = Math.max(0, state.stepIdx - 28); i <= state.stepIdx; i++) {
    trailPts.push(toThree(...scenario.timeline[i].ue_position));
  }
  trailGeo.setFromPoints(trailPts);

  // Update Moving Vehicles
  for (const v of frame.vehicles) {
    const vm = getOrCreateVehicleMesh(v);
    vm.position.copy(toThree(...v.position));
  }

  // Orient 3D Beam Cone
  const beamDir = beamAnglesToDir(polFrame.beam_az_deg, polFrame.beam_el_deg);
  beamCone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), beamDir);

  if (polFrame.active_mode === "LoS") {
    beamMat.color.setHex(0x10b981);
  } else if (polFrame.active_mode === "NLoS-Reflection") {
    beamMat.color.setHex(0xa855f7);
  } else {
    beamMat.color.setHex(0xf43f5e);
  }

  // Update Direct LoS Ray
  losRayGeo.setFromPoints([gnbMarker.position, ueThree]);
  losRayMat.color.setHex(frame.los_blocked ? 0xf43f5e : 0x34d399);
  losRayMat.opacity = frame.los_blocked ? 0.45 : 0.9;

  // Update 1-Bounce Skyscraper Reflection Ray when active
  if (polFrame.reflection_point && polFrame.active_mode === "NLoS-Reflection") {
    const rThree = toThree(...polFrame.reflection_point);
    reflRayGeo.setFromPoints([gnbMarker.position, rThree, ueThree]);
    reflRay.visible = true;
    reflNode.position.copy(rThree);
    reflNode.visible = true;
  } else {
    reflRay.visible = false;
    reflNode.visible = false;
  }

  // Update HUD Telemetry
  document.getElementById("kpi-sinr").textContent = `${polFrame.sinr_db.toFixed(1)} dB`;
  document.getElementById("kpi-tput").textContent = `${polFrame.throughput_gbps.toFixed(2)} Gbps`;
  document.getElementById("kpi-angles").textContent = `${polFrame.beam_az_deg.toFixed(0)}° / ${polFrame.beam_el_deg.toFixed(0)}°`;
  document.getElementById("kpi-rx").textContent = `${polFrame.rx_power_dbm.toFixed(1)} dBm`;

  const badge = document.getElementById("mode-badge");
  badge.textContent = polFrame.active_mode;
  badge.className =
    "mode-badge " +
    (polFrame.active_mode === "LoS"
      ? "mode-los"
      : polFrame.active_mode === "NLoS-Reflection"
      ? "mode-refl"
      : "mode-outage");

  const blockerBox = document.getElementById("blocker-box");
  if (frame.los_blocked) {
    const reflNote = polFrame.reflection_building
      ? ` · Steering via <strong>${polFrame.reflection_building}</strong>`
      : "";
    blockerBox.innerHTML = `Direct LoS blocked by: <strong>${frame.los_blockers.join(", ")}</strong>${reflNote}`;
  } else {
    blockerBox.innerHTML = `Direct LoS: <strong>Clear Urban Corridor</strong>`;
  }

  const slider = document.getElementById("timeline-slider");
  slider.max = String(scenario.num_steps - 1);
  slider.value = String(state.stepIdx);
  document.getElementById("step-label").textContent = `t = ${(state.stepIdx * scenario.dt).toFixed(2)}s (${state.stepIdx}/${scenario.num_steps - 1})`;

  drawSinrChart(scenario, state.policyName, state.stepIdx);
  highlightBenchmarkRow();
}

function populateBenchmarkTable(summary) {
  const tbody = document.getElementById("bench-tbody");
  tbody.innerHTML = "";
  for (const row of summary) {
    const tr = document.createElement("tr");
    tr.dataset.policy = row.policy;
    tr.innerHTML = `
      <td>${row.policy}</td>
      <td>${row.sinr_db_mean.toFixed(1)} dB</td>
      <td>${row.throughput_gbps_mean.toFixed(2)}</td>
      <td>${row.nlos_slice_throughput_gbps.toFixed(2)}</td>
      <td>${row.outage_rate_pct.toFixed(1)}%</td>
    `;
    tbody.appendChild(tr);
  }
}

function highlightBenchmarkRow() {
  document.querySelectorAll("#bench-tbody tr").forEach((tr) => {
    tr.classList.toggle("active-row", tr.dataset.policy === state.policyName);
  });
}

function setCameraPreset(preset) {
  if (preset === "overview") {
    camera.position.set(58, 58, 76);
    controls.target.set(0, 8, 0);
  } else if (preset === "gnb") {
    camera.position.set(gnbMarker.position.x, gnbMarker.position.y + 4, gnbMarker.position.z + 8);
    controls.target.set(0, 4, -20);
  } else if (preset === "street") {
    camera.position.set(-48, 8, 12);
    controls.target.set(10, 4, -8);
  } else if (preset === "top") {
    camera.position.set(0, 145, 0.1);
    controls.target.set(0, 0, 0);
  }
  controls.update();
}

async function init() {
  try {
    const resp = await fetch("./data/simulation_replay.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status} while loading replay JSON`);
    state.data = await resp.json();

    buildStaticBuildings(state.data.scene);
    populateBenchmarkTable(state.data.benchmark_summary);

    const scenSel = document.getElementById("scenario-select");
    state.data.scenarios.forEach((sc, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = sc.name;
      scenSel.appendChild(opt);
    });
    scenSel.addEventListener("change", (e) => {
      state.scenarioIdx = Number(e.target.value);
      state.stepIdx = 0;
      renderFrame();
    });

    const polSel = document.getElementById("policy-select");
    Object.keys(state.data.scenarios[0].policies).forEach((pName) => {
      const opt = document.createElement("option");
      opt.value = pName;
      opt.textContent = pName;
      polSel.appendChild(opt);
    });
    polSel.value = state.policyName;
    polSel.addEventListener("change", (e) => {
      state.policyName = e.target.value;
      renderFrame();
    });

    document.getElementById("speed-select").addEventListener("change", (e) => {
      state.speed = Number(e.target.value);
    });

    const playBtn = document.getElementById("play-btn");
    playBtn.addEventListener("click", () => {
      state.playing = !state.playing;
      playBtn.textContent = state.playing ? "Pause" : "Play";
    });

    document.getElementById("step-back-btn").addEventListener("click", () => {
      state.playing = false;
      playBtn.textContent = "Play";
      const n = state.data.scenarios[state.scenarioIdx].num_steps;
      state.stepIdx = (state.stepIdx - 1 + n) % n;
      renderFrame();
    });

    document.getElementById("step-fwd-btn").addEventListener("click", () => {
      state.playing = false;
      playBtn.textContent = "Play";
      const n = state.data.scenarios[state.scenarioIdx].num_steps;
      state.stepIdx = (state.stepIdx + 1) % n;
      renderFrame();
    });

    document.getElementById("timeline-slider").addEventListener("input", (e) => {
      state.stepIdx = Number(e.target.value);
      renderFrame();
    });

    document.querySelectorAll("[data-cam]").forEach((btn) => {
      btn.addEventListener("click", () => setCameraPreset(btn.dataset.cam));
    });

    renderFrame();
  } catch (err) {
    const banner = document.getElementById("error-banner");
    const errText = document.getElementById("error-text");
    banner.style.display = "block";
    errText.textContent = `${err.message}. Make sure you serve the web/ directory via HTTP (e.g. python -m http.server 8000 --directory web) after running training.`;
  }
}

function animate(now) {
  requestAnimationFrame(animate);
  if (state.data && state.playing) {
    const intervalMs = 250 / state.speed;
    if (now - state.lastTick >= intervalMs) {
      state.lastTick = now;
      const n = state.data.scenarios[state.scenarioIdx].num_steps;
      state.stepIdx = (state.stepIdx + 1) % n;
      renderFrame();
    }
  }
  controls.update();
  renderer.render(scene, camera);
}

window.addEventListener("resize", () => {
  camera.aspect = container.clientWidth / container.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(container.clientWidth, container.clientHeight);
});

init();
requestAnimationFrame(animate);
