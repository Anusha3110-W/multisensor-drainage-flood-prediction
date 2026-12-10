(() => {
  const POLL_INTERVAL_MS = 3000;
  let pollingActive = true;
  let pollTimer = null;

  let waterLevelChart = null;
  let rainfallFlowChart = null;
  let predictionChart = null;

  const el = (id) => document.getElementById(id);

  function formatTime(isoString) {
    if (!isoString) return "--";
    const dt = new Date(isoString);
    if (Number.isNaN(dt.getTime())) return String(isoString);
    return dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function formatTtc(minutes, status) {
    if (status === "CRITICAL_REACHED") return "0.0 min (NOW)";
    if (minutes !== null && minutes !== undefined) return `${Number(minutes).toFixed(1)} min`;
    if (status === "STABLE_OR_FALLING") return "Stable / Falling";
    if (status === "BEYOND_HORIZON") return "> 4 hrs";
    if (status === "INSUFFICIENT_HISTORY") return "Collecting...";
    return "--";
  }

  function updateModeBanner(health, latest) {
    const banner = el("modeBanner");
    const badge = el("modeBadge");
    const text = el("modeText");

    const systemMode = health?.system_mode || "DEMONSTRATION";
    const isSimulated = latest ? Boolean(latest.is_simulated) : systemMode === "DEMONSTRATION";

    if (systemMode === "HARDWARE" && !isSimulated) {
      banner.className = "mode-banner mode-hardware";
      badge.textContent = "HARDWARE MODE";
      text.textContent = "Receiving live telemetry from physical ESP32 hardware.";
    } else if (systemMode === "HARDWARE" && isSimulated) {
      banner.className = "mode-banner mode-demo";
      badge.textContent = "SIMULATED READING";
      text.textContent = "System is configured for HARDWARE, but the latest displayed reading came from SIMULATION.";
    } else {
      banner.className = "mode-banner mode-demo";
      badge.textContent = "DEMO MODE";
      text.textContent = "Using simulated sensor data for software testing. Not real physical hardware readings.";
    }
  }

  function updateHealthChips(health) {
    const conn = el("connStatus");
    const db = el("dbStatus");
    const model = el("modelStatus");
    const missingBox = el("modelMissingWarning");

    conn.textContent = "Backend: Connected";
    conn.className = "status-chip status-ok";

    db.textContent = `DB: ${health.database_mode}`;
    db.className = `status-chip ${health.database_connected ? "status-ok" : "status-warn"}`;

    if (health.models_loaded) {
      model.textContent = `Models: Ready (${health.provenance_label})`;
      model.className = "status-chip status-ok";
      missingBox.classList.add("hidden");
    } else {
      model.textContent = "Models: Training Required";
      model.className = "status-chip status-err";
      missingBox.classList.remove("hidden");
      el("modelMissingMessage").textContent =
        `Missing: ${(health.missing_models || []).join(", ")}. Run 'python -m training.run_all_training'.`;
    }
  }

  function updateLatestCards(record) {
    const sensor = record.sensor_reading;
    const pred = record.prediction;
    const alert = record.alert;

    el("valRainfall").textContent = Number(sensor.rainfall_intensity).toFixed(1);
    el("valUpstream").textContent = Number(sensor.upstream_water_level).toFixed(1);
    el("valDownstream").textContent = Number(sensor.downstream_water_level).toFixed(1);
    el("valFlow").textContent = Number(sensor.flow_rate).toFixed(1);

    const diff = Number(sensor.upstream_water_level) - Number(sensor.downstream_water_level);
    el("footStream").textContent = `Stream: ${sensor.experiment_id} (${sensor.device_id || "NODE"})`;
    el("footCritical").textContent = `Critical limit: ${Number(pred.critical_water_level_cm).toFixed(1)} cm`;
    el("footHeadDiff").textContent = `Hydraulic diff (ΔH): ${diff.toFixed(1)} cm`;
    const riseRate = pred.upstream_rise_rate_cm_per_min;
    el("footRiseRate").textContent =
      riseRate !== null && riseRate !== undefined
        ? `Rise rate: ${Number(riseRate).toFixed(2)} cm/min`
        : "Rise rate: collecting...";

    // ML diagnosis cards
    el("valCondition").textContent = pred.drainage_condition;
    el("footConditionConf").textContent = `Confidence: ${(Number(pred.condition_confidence) * 100).toFixed(1)}%`;

    const blockagePct = Number(pred.blockage_percentage);
    el("valBlockage").textContent = blockagePct.toFixed(1);
    el("barBlockage").style.width = `${Math.min(100, Math.max(0, blockagePct))}%`;

    const floodPct = Number(pred.flood_probability) * 100;
    el("valFloodProb").textContent = floodPct.toFixed(1);
    el("barFlood").style.width = `${Math.min(100, Math.max(0, floodPct))}%`;
    el("footFloodHorizon").textContent = `Horizon: ${pred.flood_horizon_minutes} min`;

    el("valFloodRisk").textContent = pred.flood_risk_level;
    el("footAnomaly").textContent = `Anomaly Detector: ${pred.anomaly_status}`;

    el("valTtc").textContent = formatTtc(pred.time_to_critical_minutes, pred.time_to_critical_status);
    el("footTtcStatus").textContent = `Status: ${pred.time_to_critical_status}`;

    // Alert Hero
    const hero = el("alertHero");
    const badge = el("alertLevelBadge");
    const lvl = alert.alert_level;
    hero.className = `alert-hero state-${lvl.toLowerCase()}`;
    badge.className = `severity-badge badge-${lvl.toLowerCase()}`;
    badge.textContent = lvl;
    el("alertTitle").textContent = alert.title;
    el("alertAction").textContent = alert.recommended_action;

    const reasonsList = el("alertReasons");
    reasonsList.innerHTML = "";
    (alert.reasons || []).forEach((reason) => {
      const li = document.createElement("li");
      li.textContent = reason;
      reasonsList.appendChild(li);
    });

    el("dataOriginValue").textContent = record.data_origin;
    el("provenanceValue").textContent = pred.provenance_label;
  }

  function initCharts() {
    const commonOptions = {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: {
        legend: { labels: { color: "#e2e8f0" } },
      },
      scales: {
        x: { ticks: { color: "#94a3b8", maxRotation: 0 }, grid: { color: "rgba(148,163,184,0.1)" } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
      },
    };

    waterLevelChart = new Chart(el("waterLevelChart"), {
      type: "line",
      data: {
        labels: [],
        datasets: [
          { label: "Upstream (cm)", data: [], borderColor: "#38bdf8", tension: 0.25, borderWidth: 2 },
          { label: "Downstream (cm)", data: [], borderColor: "#10b981", tension: 0.25, borderWidth: 2 },
          { label: "Critical Level (cm)", data: [], borderColor: "#ef4444", borderDash: [6, 4], pointRadius: 0, borderWidth: 1.5 },
        ],
      },
      options: commonOptions,
    });

    rainfallFlowChart = new Chart(el("rainfallFlowChart"), {
      type: "line",
      data: {
        labels: [],
        datasets: [
          { label: "Rainfall (mm/hr)", data: [], borderColor: "#a78bfa", tension: 0.25, borderWidth: 2 },
          { label: "Flow Rate (L/min)", data: [], borderColor: "#f59e0b", tension: 0.25, borderWidth: 2 },
        ],
      },
      options: commonOptions,
    });

    predictionChart = new Chart(el("predictionChart"), {
      type: "line",
      data: {
        labels: [],
        datasets: [
          { label: "Estimated Blockage (%)", data: [], borderColor: "#f59e0b", tension: 0.25, borderWidth: 2 },
          { label: "Flood Probability (%)", data: [], borderColor: "#ef4444", tension: 0.25, borderWidth: 2 },
        ],
      },
      options: {
        ...commonOptions,
        scales: {
          ...commonOptions.scales,
          y: { min: 0, max: 100, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
        },
      },
    });
  }

  function updateChartsAndTables(historyData) {
    const records = historyData.records || [];
    const alerts = historyData.alerts || [];

    const labels = records.map((r) => formatTime(r.sensor_reading.timestamp));
    const upstream = records.map((r) => r.sensor_reading.upstream_water_level);
    const downstream = records.map((r) => r.sensor_reading.downstream_water_level);
    const critical = records.map((r) => r.prediction.critical_water_level_cm);
    const rainfall = records.map((r) => r.sensor_reading.rainfall_intensity);
    const flow = records.map((r) => r.sensor_reading.flow_rate);
    const blockage = records.map((r) => r.prediction.blockage_percentage);
    const floodPct = records.map((r) => Number((r.prediction.flood_probability * 100).toFixed(1)));

    waterLevelChart.data.labels = labels;
    waterLevelChart.data.datasets[0].data = upstream;
    waterLevelChart.data.datasets[1].data = downstream;
    waterLevelChart.data.datasets[2].data = critical;
    waterLevelChart.update();

    rainfallFlowChart.data.labels = labels;
    rainfallFlowChart.data.datasets[0].data = rainfall;
    rainfallFlowChart.data.datasets[1].data = flow;
    rainfallFlowChart.update();

    predictionChart.data.labels = labels;
    predictionChart.data.datasets[0].data = blockage;
    predictionChart.data.datasets[1].data = floodPct;
    predictionChart.update();

    // Update Alert Feed (newest first)
    const feed = el("alertFeed");
    feed.innerHTML = "";
    if (alerts.length === 0) {
      feed.innerHTML = '<li class="empty-msg">No warnings or critical alerts recorded yet.</li>';
    } else {
      [...alerts].reverse().slice(0, 20).forEach((item) => {
        const li = document.createElement("li");
        li.className = `alert-item ${item.alert_level === "CRITICAL" ? "is-critical" : ""}`;
        li.innerHTML = `
          <div class="alert-item-top">
            <span>${item.alert_level} — ${item.drainage_condition}</span>
            <span>${formatTime(item.timestamp)}</span>
          </div>
          <div>${(item.reasons || []).join(" ")}</div>
        `;
        feed.appendChild(li);
      });
    }

    // Update Prediction History Table (newest first)
    const tbody = el("historyTableBody");
    tbody.innerHTML = "";
    if (records.length === 0) {
      tbody.innerHTML = '<tr><td colspan="10" class="empty-msg">No records yet.</td></tr>';
    } else {
      [...records].reverse().slice(0, 25).forEach((r) => {
        const s = r.sensor_reading;
        const p = r.prediction;
        const a = r.alert;
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${formatTime(s.timestamp)}</td>
          <td>${r.data_origin}</td>
          <td>${Number(s.rainfall_intensity).toFixed(1)}</td>
          <td>${Number(s.upstream_water_level).toFixed(1)} / ${Number(s.downstream_water_level).toFixed(1)}</td>
          <td>${Number(s.flow_rate).toFixed(1)}</td>
          <td>${p.drainage_condition}</td>
          <td>${Number(p.blockage_percentage).toFixed(1)}%</td>
          <td>${(Number(p.flood_probability) * 100).toFixed(1)}%</td>
          <td>${formatTtc(p.time_to_critical_minutes, p.time_to_critical_status)}</td>
          <td><span class="severity-badge badge-${a.alert_level.toLowerCase()}">${a.alert_level}</span></td>
        `;
        tbody.appendChild(tr);
      });
    }
  }

  async function refreshDashboard() {
    try {
      const healthRes = await fetch("/api/health");
      if (!healthRes.ok) throw new Error(`Health HTTP ${healthRes.status}`);
      const health = await healthRes.json();
      updateHealthChips(health);

      const historyRes = await fetch("/api/history?limit=40");
      let latest = null;
      if ((health.total_records_stored || 0) > 0) {
        const latestRes = await fetch("/api/latest");
        if (latestRes.ok) {
          latest = await latestRes.json();
          updateLatestCards(latest);
        }
      }
      updateModeBanner(health, latest);

      if (historyRes.ok) {
        const historyData = await historyRes.json();
        updateChartsAndTables(historyData);
      }

      el("lastUpdatedText").textContent = `Last update: ${new Date().toLocaleTimeString()}`;
    } catch (err) {
      el("connStatus").textContent = "Backend: Disconnected";
      el("connStatus").className = "status-chip status-err";
      console.error("Dashboard refresh failed:", err);
    }
  }

  async function sendSimulation(payload) {
    try {
      const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        alert(`Simulation failed (${res.status}): ${errBody.detail || "Unknown error"}`);
        return;
      }
      await refreshDashboard();
    } catch (err) {
      alert(`Could not reach backend: ${err}`);
    }
  }

  function setupEvents() {
    el("refreshNowBtn").addEventListener("click", refreshDashboard);

    el("togglePollingBtn").addEventListener("click", () => {
      pollingActive = !pollingActive;
      el("togglePollingBtn").textContent = pollingActive ? "Pause Auto-Refresh" : "Resume Auto-Refresh";
    });

    document.querySelectorAll(".sim-preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const scenario = btn.dataset.scenario;
        const blockage = btn.dataset.blockage ? Number(btn.dataset.blockage) : 0;
        sendSimulation({
          scenario,
          blockage_level: blockage,
          experiment_id: "SIM_DASHBOARD",
        });
      });
    });

    el("customSimForm").addEventListener("submit", (event) => {
      event.preventDefault();
      sendSimulation({
        rainfall_intensity: Number(el("simRain").value),
        upstream_water_level: Number(el("simUpstream").value),
        downstream_water_level: Number(el("simDownstream").value),
        flow_rate: Number(el("simFlow").value),
        experiment_id: "SIM_DASHBOARD",
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initCharts();
    setupEvents();
    refreshDashboard();
    pollTimer = setInterval(() => {
      if (pollingActive) refreshDashboard();
    }, POLL_INTERVAL_MS);
  });
})();
