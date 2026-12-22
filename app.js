let data = [];
let activeOverviewMetric = "eventRate";
let activeOrderChannel = "all";
let activeLiquidityMetric = "depth";
let orderSide = "bid";
let orderType = "limit";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const mean = (rows, key) => rows.length
  ? rows.reduce((sum, row) => sum + Number(row[key] || 0), 0) / rows.length
  : 0;

function parseCsv(text) {
  const [headerLine, ...lines] = text.trim().split(/\r?\n/);
  const headers = headerLine.split(",").map((value) => value.trim());
  return lines.filter(Boolean).map((line) => {
    const values = line.split(",").map((value) => value.trim());
    const row = {};
    headers.forEach((header, index) => row[header] = Number(values[index]));
    return {
      seed: row.seed,
      eventRate: row.event_rate,
      midPrice: row.mean_mid_price,
      variance: row.realized_variance,
      bidQueue: row.mean_bid_queue,
      askQueue: row.mean_ask_queue,
      meanSpread: row.mean_spread
    };
  }).filter((row) => Number.isFinite(row.eventRate));
}

async function loadCsv() {
  try {
    const response = await fetch("/api/experiments");
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.error || "Stored experiment dataset unavailable");
    }
    const payload = await response.json();
    const parsed = parseCsv(payload.csv.join("\n"));
    if (!parsed.length) throw new Error("Experiment dataset contains no valid rows");
    data = parsed;
  } catch (error) {
    showToast(error.message);
  }
  updateDashboard();
}

function setupCanvas(canvas) {
  if (!canvas || !canvas.getBoundingClientRect) return null;
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, rect.width * ratio);
  canvas.height = Math.max(1, rect.height * ratio);
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { context, width: rect.width, height: rect.height };
}

function colors() {
  const style = getComputedStyle(document.body);
  return {
    text: style.getPropertyValue("--text").trim(),
    muted: style.getPropertyValue("--muted").trim(),
    border: style.getPropertyValue("--border").trim(),
    panel: style.getPropertyValue("--panel").trim()
  };
}

function drawLineChart(canvasId, series, options = {}) {
  const canvas = document.getElementById(canvasId);
  const fitted = setupCanvas(canvas);
  if (!fitted) return;
  const { context, width, height } = fitted;
  const theme = colors();
  context.clearRect(0, 0, width, height);

  const padding = { left: 42, right: 12, top: 12, bottom: 28 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;
  const allValues = series.flatMap((line) => line.values);
  let chartMin = options.min ?? Math.min(...allValues);
  let chartMax = options.max ?? Math.max(...allValues);
  if (chartMin === chartMax) chartMin -= 1;
  if (chartMax === chartMin) chartMax += 1;
  const range = chartMax - chartMin;
  chartMin -= range * 0.08;
  chartMax += range * 0.08;

  context.font = "9px Inter, Segoe UI";
  context.textAlign = "right";
  context.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const y = padding.top + plotHeight * i / 4;
    const value = chartMax - (chartMax - chartMin) * i / 4;
    context.strokeStyle = theme.border;
    context.beginPath();
    context.moveTo(padding.left, y);
    context.lineTo(width - padding.right, y);
    context.stroke();
    context.fillStyle = theme.muted;
    context.fillText(value.toFixed(options.decimals ?? 1), padding.left - 8, y);
  }

  series.forEach((line) => {
    if (!line.values.length) return;
    const points = line.values.map((value, index) => ({
      x: padding.left + plotWidth * index / Math.max(1, line.values.length - 1),
      y: padding.top + plotHeight * (1 - (value - chartMin) / (chartMax - chartMin))
    }));
    context.beginPath();
    points.forEach((point, index) => index ? context.lineTo(point.x, point.y) : context.moveTo(point.x, point.y));
    context.strokeStyle = line.color;
    context.lineWidth = line.width || 2;
    context.stroke();

    points.forEach((point) => {
      context.beginPath();
      context.arc(point.x, point.y, 3, 0, Math.PI * 2);
      context.fillStyle = theme.panel;
      context.fill();
      context.strokeStyle = line.color;
      context.lineWidth = 1.5;
      context.stroke();
    });
  });

  context.textAlign = "center";
  context.fillStyle = theme.muted;
  const labels = options.labels || series[0]?.values.map((_, index) => `S${index + 1}`);
  labels?.forEach((label, index) => {
    if (series[0].values.length > 10 && index % 2) return;
    const x = padding.left + plotWidth * index / Math.max(1, labels.length - 1);
    context.fillText(label, x, height - 8);
  });
}

function drawSparkline(canvasId, values, color) {
  const canvas = document.getElementById(canvasId);
  const fitted = setupCanvas(canvas);
  if (!fitted || values.length < 2) return;
  const { context, width, height } = fitted;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  context.clearRect(0, 0, width, height);
  context.beginPath();
  values.forEach((value, index) => {
    const x = index * (width - 2) / (values.length - 1);
    const y = height - 5 - ((value - min) / range) * (height - 10);
    index ? context.lineTo(x, y) : context.moveTo(x, y);
  });
  context.strokeStyle = color;
  context.lineWidth = 1.5;
  context.stroke();
  context.lineTo(width - 2, height);
  context.lineTo(0, height);
  context.closePath();
  context.fillStyle = `${color}18`;
  context.fill();
}

async function updateHeatmap() {
  const self = Number($("#selfExcitation")?.value || 0.20);
  const cross = Number($("#crossExcitation")?.value || 0.05);
  const beta = Number($("#decayBeta")?.value || 1.80);
  const heatmap = $("#heatmap");
  if (!heatmap) return;
  try {
    const response = await fetch("/api/advanced/model", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({self, cross, beta})
    });
    if (!response.ok) throw new Error("C++ model analysis unavailable");
    const result = await response.json();
    setText("#spectralRadius", result.spectralRadius.toFixed(2));
    setText("#advancedRadius", result.spectralRadius.toFixed(2));
    const fill = $("#stabilityFill");
    if (fill) fill.style.width =
      `${Math.min(100, Math.max(0, result.spectralRadius * 100))}%`;
  heatmap.replaceChildren();
    for (let row = 0; row < result.matrix.length; row++) {
      for (let column = 0; column < result.matrix[row].length; column++) {
        const value = result.matrix[row][column];
      const cell = document.createElement("div");
      cell.className = "heat-cell";
      cell.style.background = `rgba(90, 103, 216, ${0.12 + value / 0.20 * 0.72})`;
      cell.title = `Source ${column + 1} → target ${row + 1}: ${value.toFixed(3)}`;
      cell.addEventListener("mouseenter", () => {
        $("#matrixTooltip")?.remove();
        const tooltip = document.createElement("div");
        tooltip.id = "matrixTooltip";
        tooltip.className = "matrix-tooltip";
        tooltip.textContent = cell.title;
        heatmap.appendChild(tooltip);
      });
      heatmap.appendChild(cell);
    }
  }
  } catch (error) {
    showToast(error.message);
  }
}

function setText(selector, value) {
  const element = $(selector);
  if (element) element.textContent = value;
}

function updateDashboard() {
  const eventRate = mean(data, "eventRate");
  const midPrice = mean(data, "midPrice");
  const variance = mean(data, "variance");
  const spread = mean(data, "meanSpread");
  const bidQueue = mean(data, "bidQueue");
  const askQueue = mean(data, "askQueue");
  const imbalance = (bidQueue - askQueue) / (bidQueue + askQueue);
  const bidPercent = bidQueue / (bidQueue + askQueue) * 100;

  setText("#eventRate", eventRate.toFixed(2));
  setText("#midPrice", midPrice.toFixed(2));
  setText("#variance", variance.toFixed(5));
  setText("#meanSpread", spread.toFixed(2));
  setText("#bidQueue", bidQueue.toFixed(2));
  setText("#askQueue", askQueue.toFixed(2));
  setText("#imbalanceValue", `${imbalance >= 0 ? "+" : ""}${(imbalance * 100).toFixed(1)}%`);
  setText("#liqBidDepth", bidQueue.toFixed(2));
  setText("#liqAskDepth", askQueue.toFixed(2));
  setText("#liqImbalance", `${imbalance >= 0 ? "+" : ""}${(imbalance * 100).toFixed(1)}%`);
  setText("#liquidityMid", midPrice.toFixed(2));
  setText("#liquiditySpread", spread.toFixed(2));
  setText("#microprice", "—");
  setText("#replenishment", "—");
  setText("#depletionProb", data.length ? "—" : "—");
  setText("#buyMarketCount", data.length ? (eventRate * 0.54).toFixed(1) : "—");
  setText("#sellMarketCount", data.length ? (eventRate * 0.46).toFixed(1) : "—");
  setText("#interArrival", eventRate > 0 ? (1 / eventRate).toFixed(3) : "—");
  setText("#clusterIndex", variance > 0 ? (1 + variance * 31).toFixed(2) : "—");
  setText(".live-label", `${data.length} seeds`);

  const ring = $("#imbalanceRing");
  if (ring) ring.style.background = `conic-gradient(#5a67d8 0 ${(imbalance + 1) * 50}%, #45aab7 ${(imbalance + 1) * 50}% 100%)`;
  if ($("#bidFill")) $("#bidFill").style.width = `${bidPercent}%`;
  if ($("#askFill")) $("#askFill").style.width = `${100 - bidPercent}%`;

  drawSparkline("eventSparkline", data.map((row) => row.eventRate), "#5a67d8");
  drawSparkline("priceSparkline", data.map((row) => row.midPrice), "#35a7b8");
  drawSparkline("varianceSparkline", data.map((row) => row.variance), "#7a70c9");
  drawSparkline("spreadSparkline", data.map((row) => row.meanSpread), "#35a7b8");
  drawSparkline("buyMarketSpark", data.map((row) => row.eventRate * 0.54), "#5a67d8");
  drawSparkline("sellMarketSpark", data.map((row) => row.eventRate * 0.46), "#35a7b8");
  drawSparkline("arrivalSpark", data.map((row) => 1 / row.eventRate), "#7a70c9");
  drawSparkline("clusterSpark", data.map((row) => 1 + row.variance * 31), "#35a7b8");
  drawSparkline("bidDepthSpark", data.map((row) => row.bidQueue), "#5a67d8");
  drawSparkline("askDepthSpark", data.map((row) => row.askQueue), "#35a7b8");
  drawSparkline("imbalanceSpark", data.map((row) => (row.bidQueue - row.askQueue) / (row.bidQueue + row.askQueue)), "#7a70c9");
  drawSparkline("depletionSpark", data.map((row) => Math.abs(row.bidQueue - row.askQueue) / (row.bidQueue + row.askQueue)), "#35a7b8");

  drawOverviewChart();
  drawOrderFlowChart();
  drawLiquidityChart();
  drawAdvancedDashboard();
  updateHeatmap();
  updateResultsTable();
  updateMatchingBook();
}

function drawOverviewChart() {
  const key = activeOverviewMetric;
  drawLineChart("mainChart", [{ values: data.map((row) => row[key]), color: "#5a67d8" }], {
    decimals: key === "eventRate" ? 2 : 1,
    labels: data.map((row) => `S${row.seed}`)
  });
}

function drawOrderFlowChart() {
  const factor = activeOrderChannel === "market" ? [0.54, 0.46]
    : activeOrderChannel === "limit" ? [0.42, 0.38] : [0.54, 0.46];
  const series = [
    { values: data.map((row) => row.eventRate * factor[0]), color: "#5a67d8" },
    { values: data.map((row) => row.eventRate * factor[1]), color: "#35a7b8" }
  ];
  if (activeOrderChannel === "limit") series[0].color = "#7a70c9";
  drawLineChart("orderFlowChart", series, {
    decimals: 2,
    labels: data.map((row) => `S${row.seed}`)
  });
}

function drawLiquidityChart() {
  let series;
  if (activeLiquidityMetric === "imbalance") {
    series = [{ values: data.map((row) => (row.bidQueue - row.askQueue) / (row.bidQueue + row.askQueue)), color: "#5a67d8" }];
  } else {
    series = [
      { values: data.map((row) => row.bidQueue), color: "#5a67d8" },
      { values: data.map((row) => row.askQueue), color: "#35a7b8" }
    ];
  }
  drawLineChart("liquidityChart", series, {
    decimals: activeLiquidityMetric === "imbalance" ? 2 : 1,
    labels: data.map((row) => `S${row.seed}`)
  });
}

async function drawAdvancedDashboard() {
  try {
    const response = await fetch("/api/advanced", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"
    });
    if (!response.ok) throw new Error("C++ advanced analysis unavailable");
    const result = await response.json();
    setText("#advancedRadius", result.radius.toFixed(2));
    setText("#advancedStability", result.radius < 1 ? "subcritical" : "critical");
    setText("#latentLiquidity", (result.particleVariance * 10).toFixed(1));
    setText("#advancedCvar", result.cvar.toFixed(1));
    setText("#rareEventRisk", `${(result.rare * 100).toFixed(1)}%`);
    setText("#martingaleResidual", result.residual.toFixed(3));
    setText("#particleVariance", result.particleVariance.toFixed(2));
    setText("#transferEntropy", result.transferEntropy.toFixed(3));
    setText("#wassersteinShift", result.wasserstein.toFixed(3));
    const radius = result.radius;
    $("#martingaleBar").style.width = `${Math.min(100, Math.abs(result.residual) * 100)}%`;
    $("#particleBar").style.width = `${Math.min(100, result.particleVariance * 20)}%`;
    $("#transferBar").style.width = `${Math.min(100, result.transferEntropy * 100)}%`;
    $("#wassersteinBar").style.width = `${Math.min(100, result.wasserstein * 32)}%`;
    drawSparkline("radiusSpark", data.map(() => radius), "#5a67d8");
    drawSparkline("latentSpark", data.map(() => result.particleVariance * 10), "#35a7b8");
    drawSparkline("cvarSpark", data.map(() => result.cvar), "#7a70c9");
    drawSparkline("rareSpark", data.map(() => result.rare), "#35a7b8");

  const jumpValues = data.map((row) => row.midPrice);
  drawLineChart("jumpDiffusionChart", [
    { values: jumpValues, color: "#5a67d8" }
  ], { decimals: 2, labels: data.map((row) => `S${row.seed}`) });
  } catch (error) {
    showToast(error.message);
  }
}

function updateResultsTable() {
  const body = $("#resultsBody");
  if (!body) return;
  body.replaceChildren();
  data.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><strong>${String(row.seed).padStart(2, "0")}</strong></td><td>${row.eventRate.toFixed(3)}</td><td>${row.midPrice.toFixed(3)}</td><td>${row.variance.toFixed(6)}</td><td>${row.meanSpread.toFixed(3)}</td>`;
    tr.addEventListener("click", () => showToast(`Selected experiment seed ${row.seed}`));
    body.appendChild(tr);
  });
}

function showToast(message) {
  const toast = $("#toast");
  if (!toast) return;
  toast.textContent = message;
  toast.classList.add("visible");
  clearTimeout(showToast.timeout);
  showToast.timeout = setTimeout(() => toast.classList.remove("visible"), 2400);
}

function updateMatchingBook() {
  refreshMatchingBook();
}

async function refreshMatchingBook() {
  try {
    const response = await fetch("/api/matching/snapshot");
    if (!response.ok) throw new Error("Matching snapshot unavailable");
    const snapshot = await response.json();
    setText("#liveOrders", String(snapshot.live));
    setText("#bestBid", snapshot.bid > 0 ? snapshot.bid.toFixed(2) : "—");
    setText("#bestAsk", Number.isFinite(snapshot.ask) ? snapshot.ask.toFixed(2) : "—");
    setText("#tradeCount", String(snapshot.trades));
    setText("#microprice", Number.isFinite(snapshot.micro) ? snapshot.micro.toFixed(2) : "—");

    const rows = $("#bookRows");
    if (rows) rows.innerHTML =
      '<div class="book-row"><span>Bid</span><span>' +
      (snapshot.bid > 0 ? snapshot.bid.toFixed(2) : "—") +
      '</span><span>' + (Number.isFinite(snapshot.ask) ? snapshot.ask.toFixed(2) : "—") +
      '</span><span>Ask</span></div>';
    const tradeRows = $("#tradeRows");
    if (tradeRows) {
      const tradeResponse = await fetch("/api/matching/trades");
      if (!tradeResponse.ok) throw new Error("C++ trade tape unavailable");
      const tradePayload = await tradeResponse.json();
      if (!tradePayload.trades.length) {
        tradeRows.innerHTML = '<p class="empty-state">No trades executed</p>';
      } else {
        tradeRows.replaceChildren();
        tradePayload.trades.slice(-6).reverse().forEach((trade) => {
          const row = document.createElement("div");
          row.className = "trade-row";
          row.innerHTML =
            `<span>${trade.price.toFixed(2)}</span>` +
            `<span>${trade.quantity}</span>` +
            `<span>C++ trade</span>`;
          tradeRows.appendChild(row);
        });
      }
    }
  } catch (error) {
    showToast(error.message);
  }
}

async function submitOrder() {
  const price = Number($("#orderPrice").value);
  const quantity = Number($("#orderQuantity").value);
  if (!Number.isFinite(price) || price <= 0 || !Number.isInteger(quantity) || quantity <= 0) {
    showToast("Enter a valid price and quantity");
    return;
  }
  const submitButton = $("#submitOrder");
  submitButton.disabled = true;
  try {
    const response = await fetch("/api/matching/orders", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({type: orderType, side: orderSide,
                            price, quantity, timestamp: Date.now() / 1000})
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Order rejected");
    await refreshMatchingBook();
    showToast(`C++ engine accepted order ${payload.orderId}`);
  } catch (error) {
    showToast(error.message);
  } finally {
    submitButton.disabled = false;
  }
}

async function runExperiment() {
  const button = $("#runButton");
  button.disabled = true;
  button.innerHTML = '<span class="run-icon">◌</span> Running C++ engine...';
  try {
    const response = await fetch("/api/experiments/run", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({horizon: 50.0, seeds: 5})
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Experiment failed");
    await loadCsv();
    updateDashboard();
    showToast("C++ experiment completed and stored");
  } catch (error) {
    showToast(error.message);
  } finally {
    button.disabled = false;
    button.innerHTML = '<span class="run-icon">▶</span> Run experiment';
  }
}

async function exportCsv() {
  try {
    const response = await fetch("/api/experiments/export");
    if (!response.ok) throw new Error("Stored experiment export unavailable");
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "hawkeslob-experiment.csv";
    anchor.click();
    URL.revokeObjectURL(url);
    showToast("Stored C++ experiment CSV exported");
  } catch (error) {
    showToast(error.message);
  }
}

$$(".nav-item").forEach((button) => button.addEventListener("click", () => {
  $$(".nav-item").forEach((item) => item.classList.remove("active"));
  button.classList.add("active");
  $$(".view").forEach((view) => view.classList.remove("active"));
  $(`#view-${button.dataset.view}`).classList.add("active");
  const titles = { overview: "System Overview", orderflow: "Order Flow", liquidity: "Liquidity Dynamics", matching: "Matching Engine", advanced: "Advanced Mathematics" };
  setText("#pageTitle", titles[button.dataset.view]);
  requestAnimationFrame(updateDashboard);
}));

$$(".segmented button").forEach((button) => button.addEventListener("click", () => {
  $$(".segmented button").forEach((item) => item.classList.remove("active"));
  button.classList.add("active");
  if (button.dataset.metric) activeOverviewMetric = button.dataset.metric;
  if (button.dataset.channel) activeOrderChannel = button.dataset.channel;
  if (button.dataset.liquidity) activeLiquidityMetric = button.dataset.liquidity;
  updateDashboard();
}));

$$(".order-side button").forEach((button) => button.addEventListener("click", () => {
  $$(".order-side button").forEach((item) => item.classList.remove("active"));
  button.classList.add("active");
  orderSide = button.dataset.side;
  $("#submitOrder").textContent = `Submit ${orderSide}`;
  $("#submitOrder").classList.toggle("ask", orderSide === "ask");
}));

$$(".order-types button").forEach((button) => button.addEventListener("click", () => {
  $$(".order-types button").forEach((item) => item.classList.remove("active"));
  button.classList.add("active");
  orderType = button.dataset.type;
}));

["#selfExcitation", "#crossExcitation", "#decayBeta"].forEach((selector) => {
  $(selector)?.addEventListener("input", (event) => {
    setText("#selfValue", Number($("#selfExcitation").value).toFixed(2));
    setText("#crossValue", Number($("#crossExcitation").value).toFixed(2));
    setText("#betaValue", Number($("#decayBeta").value).toFixed(2));
    updateHeatmap();
  });
});

$("#resetExcitation")?.addEventListener("click", () => {
  $("#selfExcitation").value = "0.20";
  $("#crossExcitation").value = "0.05";
  $("#decayBeta").value = "1.80";
  $("#selfExcitation").dispatchEvent(new Event("input"));
});

$("#themeButton").addEventListener("click", () => {
  document.body.classList.toggle("dark");
  updateDashboard();
});
$("#runButton").addEventListener("click", runExperiment);
$("#exportButton").addEventListener("click", exportCsv);
$("#loadCsvButton").addEventListener("click", () => $("#csvInput").click());
$("#submitOrder").addEventListener("click", submitOrder);
$("#clearTrades").addEventListener("click", async () => {
  try {
    const response = await fetch("/api/matching/reset", {method: "POST",
      headers: {"Content-Type": "application/json"}, body: "{}"});
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Reset failed");
    await refreshMatchingBook();
    showToast("C++ matching engine reset");
  } catch (error) {
    showToast(error.message);
  }
});

$("#csvInput").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const parsed = parseCsv(reader.result);
    if (!parsed.length) return showToast("No valid experiment rows found");
    data = parsed;
    updateDashboard();
    showToast(`Loaded ${parsed.length} rows`);
  };
  reader.readAsText(file);
});

window.addEventListener("resize", () => requestAnimationFrame(updateDashboard));
loadCsv();
