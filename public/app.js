const $ = (s) => document.querySelector(s);
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
let META = null;

/* ---------- gauge ---------- */
const CX = 100, CY = 100, R = 78;
const pt = (t, r = R) => [CX + r * Math.cos(Math.PI * (1 - t)), CY - r * Math.sin(Math.PI * (1 - t))];
function arc(t0, t1, color) {
  const [x0, y0] = pt(t0), [x1, y1] = pt(t1);
  return `<path d="M${x0} ${y0} A${R} ${R} 0 0 1 ${x1} ${y1}" stroke="${color}" stroke-width="16" fill="none"/>`;
}
function drawGauge(p) {
  const lo = META ? META.low_cutoff : 0.2, hi = META ? META.threshold : 0.5;
  let svg = arc(0, lo, "#1faa59") + arc(lo, hi, "#e9a420") + arc(hi, 1, "#d9383a");
  if (p !== null) {
    const [x, y] = pt(Math.min(Math.max(p, 0), 1), R - 14);
    svg += `<line x1="${CX}" y1="${CY}" x2="${x}" y2="${y}" stroke="#10213f" stroke-width="4" stroke-linecap="round"/>
            <circle cx="${CX}" cy="${CY}" r="7" fill="#10213f"/>
            <text x="${CX}" y="118" text-anchor="middle" font-size="16" font-weight="700" fill="#10213f">${pct(p)}</text>`;
  }
  $("#gauge").innerHTML = svg;
}

/* ---------- predict ---------- */
const ADVICE = {
  Low: "Your risk looks low. Keep up a healthy lifestyle and regular check-ups.",
  Medium: "Your risk is raised. Consider talking to a doctor about blood pressure, glucose and lifestyle.",
  High: "Your risk looks high. Please see a doctor soon for a proper assessment.",
};
const NUM = ["age", "avg_glucose_level", "bmi"], INT = ["hypertension", "heart_disease"];
const FIELDS = ["age", "gender", "hypertension", "heart_disease", "ever_married", "work_type",
                "Residence_type", "avg_glucose_level", "bmi", "smoking_status"];

$("#predict").addEventListener("click", async () => {
  const body = {};
  FIELDS.forEach((f) => {
    const v = $("#" + f).value;
    body[f] = NUM.includes(f) ? parseFloat(v) : INT.includes(f) ? parseInt(v, 10) : v;
  });
  const btn = $("#predict");
  $("#error").textContent = "";
  btn.disabled = true; btn.textContent = "Predicting…";
  try {
    const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      const msg = Array.isArray(err.detail) ? err.detail.map((d) => d.loc.slice(-1)[0] + ": " + d.msg).join("; ") : err.detail;
      throw new Error(msg || "The server could not make a prediction.");
    }
    const r = await res.json();
    const badge = $("#badge");
    badge.textContent = r.risk + " risk"; badge.className = "badge " + r.risk;
    $("#prob").textContent = pct(r.probability);
    $("#advice").textContent = ADVICE[r.risk];
    drawGauge(r.probability);
  } catch (e) {
    $("#error").textContent = e.message.includes("Failed to fetch") ? "Cannot reach the server. Is it running?" : e.message;
  } finally {
    btn.disabled = false; btn.textContent = "Predict risk";
  }
});

/* ---------- loss chart ---------- */
function renderLoss(h) {
  const W = 520, H = 240, L = 44, B = 34, T = 10, Rr = 12;
  const n = h.loss.length, ymax = Math.ceil(Math.max(...h.loss, ...h.val_loss) * 10) / 10 || 1;
  const x = (i) => L + (n > 1 ? (i / (n - 1)) * (W - L - Rr) : 0);
  const y = (v) => T + (1 - v / ymax) * (H - T - B);
  const line = (a, c) => `<polyline fill="none" stroke="${c}" stroke-width="2.5" points="${a.map((v, i) => x(i) + "," + y(v)).join(" ")}"/>`;
  let g = "";
  for (let k = 0; k <= 4; k++) {
    const v = (ymax * k) / 4;
    g += `<line x1="${L}" x2="${W - Rr}" y1="${y(v)}" y2="${y(v)}" stroke="#e3ebf6"/><text x="${L - 6}" y="${y(v) + 4}" font-size="11" text-anchor="end" fill="#5b6b86">${v.toFixed(2)}</text>`;
  }
  g += `<text x="${(L + W) / 2}" y="${H - 6}" font-size="12" text-anchor="middle" fill="#5b6b86">Epoch (${n} total)</text>`;
  $("#loss").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Training and validation loss per epoch">${g}${line(h.loss, "#1d6fe8")}${line(h.val_loss, "#f08a24")}</svg>`;
}

/* ---------- confusion matrix, insights ---------- */
function renderCM(cm) {
  const [[tn, fp], [fn, tp]] = cm;
  $("#cm").innerHTML = `<div class="cm">
    <span></span><small>Predicted<br>no stroke</small><small>Predicted<br>stroke</small>
    <small>Actual<br>no stroke</small><div class="cell good">${tn}</div><div class="cell bad">${fp}</div>
    <small>Actual<br>stroke</small><div class="cell bad">${fn}</div><div class="cell good">${tp}</div></div>`;
}
function renderInsights(t) {
  const [[tn, fp], [fn, tp]] = t.confusion_matrix;
  $("#insights").innerHTML = [
    `The model found ${tp} of ${tp + fn} stroke cases in the test set (recall ${pct(t.recall, 0)}).`,
    `Precision is ${pct(t.precision)}: ${fp} healthy people were flagged next to ${tp} real cases found.`,
    `Accuracy is ${pct(t.accuracy)}. A model that always says “no stroke” would score about 95% and catch nobody, so recall and F1 matter more here.`,
    `Its job is early screening: a flag means “worth a check-up”, not “you will have a stroke”.`,
  ].map((s) => `<li>${s}</li>`).join("");
}

(async function init() {
  drawGauge(null);
  try {
    META = await (await fetch("/api/metrics")).json();
    drawGauge(null);
    renderLoss(META.history); renderCM(META.test.confusion_matrix); renderInsights(META.test);
  } catch (e) {
    $("#error").textContent = "Could not load model metrics from the server.";
  }
})();