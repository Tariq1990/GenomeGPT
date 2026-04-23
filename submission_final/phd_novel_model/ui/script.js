// On Load
document.addEventListener("DOMContentLoaded", () => {
    initChart();

    // File Upload Listener
    const fileInput = document.getElementById('in-file');
    const dnaInput = document.getElementById('in-dna');

    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (!file) return;

            const reader = new FileReader();
            reader.onload = (event) => {
                dnaInput.value = event.target.result;
            };
            reader.readAsText(file);
        });
    }

    // Patient ID default
    const patientIdInput = document.getElementById('in-patient-id');
    const patientIdDisplay = document.getElementById('patient-id-display');
    const defaultId = generatePatientId();
    if (patientIdInput && !patientIdInput.value) patientIdInput.value = defaultId;
    if (patientIdDisplay) patientIdDisplay.innerText = patientIdInput?.value || defaultId;

    // Mode label
    const demoToggle = document.getElementById('in-demo-mode');
    const modeLabel = document.getElementById('disp-mode');
    if (demoToggle && modeLabel) {
        modeLabel.innerText = demoToggle.checked ? "Demo" : "Research";
        demoToggle.addEventListener('change', () => {
            modeLabel.innerText = demoToggle.checked ? "Demo" : "Research";
        });
    }

    // Do NOT fetch automatically anymore, wait for user input
    // fetchPrediction(); 
});

let radarChart;
let lastRun = null;

function generatePatientId() {
    const suffix = Math.random().toString(36).slice(2, 6).toUpperCase();
    const num = Math.floor(1000 + Math.random() * 9000);
    return `PT-${num}-${suffix}`;
}

function setStatus(message, kind = "info") {
    const banner = document.getElementById('status-banner');
    if (!banner) return;
    if (!message) {
        banner.style.display = "none";
        banner.className = "status-banner";
        banner.innerText = "";
        return;
    }
    banner.style.display = "block";
    banner.className = `status-banner ${kind}`;
    banner.innerText = message;
}

function normalizeDNA(raw) {
    if (!raw) return "";
    const lines = raw.split(/\r?\n/);
    const noHeaders = lines.filter(l => !l.trim().startsWith(">")).join("");
    return noHeaders.replace(/\s+/g, "").toUpperCase();
}

function validateInputs({ dna, age, bmi, hba1c, sed, fam }) {
    const errors = [];

    // DNA (allow empty in demo mode only; caller will handle fallback)
    if (dna) {
        const bad = dna.replace(/[ACGTN]/g, "");
        if (bad.length > 0) errors.push("DNA contains invalid characters. Allowed: A/C/G/T/N.");
        if (dna.length < 20) errors.push("DNA is very short (<20 bases). Provide a longer sequence for meaningful analysis.");
    }

    if (!Number.isFinite(age) || age < 0 || age > 120) errors.push("Age must be between 0 and 120.");
    if (!Number.isFinite(bmi) || bmi < 10 || bmi > 80) errors.push("BMI must be between 10 and 80.");
    if (!Number.isFinite(hba1c) || hba1c < 3 || hba1c > 20) errors.push("HbA1c must be between 3 and 20.");
    if (!Number.isFinite(sed) || sed < 0 || sed > 24) errors.push("Sedentary hours must be between 0 and 24.");
    if (!(fam === 0 || fam === 1)) errors.push("Family history must be 0 or 1.");

    return errors;
}

// 1. Chart Data (Radar)
function initChart() {
    const ctx = document.getElementById('lifestyleChart').getContext('2d');
    radarChart = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ['BMI', 'Sedentary', 'HbA1c', 'Family', 'Age'],
            datasets: [{
                label: 'Risk Factors',
                data: [50, 50, 50, 50, 50], // Initial neutral state
                backgroundColor: 'rgba(98, 74, 242, 0.2)',
                borderColor: '#624AF2',
                borderWidth: 2,
                pointBackgroundColor: '#fff'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    angleLines: { color: 'rgba(255,255,255,0.1)' },
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    pointLabels: { color: '#8B95A5', font: { size: 10 } },
                    ticks: { display: false, min: 0, max: 100 }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
}

// 2. Analyze Input from Form
function analyzePatient() {
    setStatus("", "info");

    const name = document.getElementById('in-name').value || "Patient";
    const rawDna = document.getElementById('in-dna').value;
    const dna = normalizeDNA(rawDna);
    const age = parseFloat(document.getElementById('in-age').value);
    const bmi = parseFloat(document.getElementById('in-bmi').value);
    const hba1c = parseFloat(document.getElementById('in-hba1c').value);
    const sed = parseFloat(document.getElementById('in-sed').value);
    const fam = parseInt(document.getElementById('in-fam').value);
    const patientId = (document.getElementById('in-patient-id').value || "").trim() || generatePatientId();

    // Update ID display
    document.getElementById('patient-id-display').innerText = patientId;
    document.getElementById('in-patient-id').value = patientId;

    // Demo vs research mode behavior
    const demoMode = !!document.getElementById('in-demo-mode')?.checked;

    // Validation
    const errors = validateInputs({ dna, age, bmi, hba1c, sed, fam });
    if (!demoMode && !dna) errors.push("DNA is required in research mode.");
    if (errors.length > 0) {
        setStatus(errors.join("\n"), "error");
        return;
    }

    // Update display pills and header
    document.getElementById('patient-name-display').innerText = name;
    document.getElementById('disp-age').innerText = age;
    document.getElementById('disp-bmi').innerText = bmi;
    document.getElementById('disp-hba1c').innerText = hba1c;

    const payload = {
        "patient_id": patientId,
        "name": name,
        "dna": dna || "ATCG", // Demo fallback only; research mode blocked above
        "bmi": bmi,
        "age": age,
        "hba1c": hba1c,
        "family_history": fam,
        "sedentary_hours": sed
    };

    // Show Loading State
    document.getElementById("risk-badge").innerText = "ANALYZING...";
    document.getElementById("risk-score-display").innerText = "...";
    const ring = document.querySelector(".gauge-progress");
    if (ring) ring.style.setProperty("--progress", "0%");
    document.getElementById("breakdown-card").style.display = "none";
    setStatus("Running multimodal inference…", "info");

    fetchPrediction(payload, { patientId, demoMode });
}

// 3. Fetch Prediction from Backend
async function fetchPrediction(payload, meta) {
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const detail = await response.text();
            throw new Error(detail || "API Error");
        }

        const data = await response.json();
        updateUI(data, payload, meta);
        lastRun = {
            patient_id: meta?.patientId,
            created_at: new Date().toISOString(),
            mode: meta?.demoMode ? "demo" : "research",
            input: payload,
            output: data
        };

    } catch (error) {
        console.error("Error fetching prediction:", error);
        document.getElementById("insight-text").innerText = "Analysis failed. Please check backend connection and inputs.";
        setStatus(`Analysis failed: ${String(error.message || error)}`, "error");
    }
}

// 4. Update UI
function updateUI(data, input, meta) {
    // Risk Score
    const percent = Math.round(data.final_risk_score * 100);
    const scoreDisplay = document.getElementById("risk-score-display");
    scoreDisplay.innerText = `${percent}%`;
    const ring = document.querySelector(".gauge-progress");
    if (ring) ring.style.setProperty("--progress", `${percent}%`);

    // Badge
    const badge = document.getElementById("risk-badge");
    if (percent > 60) {
        badge.innerText = "HIGH RISK";
        badge.style.color = "#FF3B3B";
        badge.style.background = "rgba(255, 59, 59, 0.2)";
    } else if (percent > 30) {
        badge.innerText = "MODERATE RISK";
        badge.style.color = "#FFD02B";
        badge.style.background = "rgba(255, 208, 43, 0.2)";
    } else {
        badge.innerText = "LOW RISK";
        badge.style.color = "#2BFF88";
        badge.style.background = "rgba(43, 255, 136, 0.2)";
    }

    // Insight
    const insightText = document.getElementById("insight-text");
    let cleanInsight = data.clinical_insight.replace(/\*\*/g, "").replace(/---/g, "");
    const sentences = cleanInsight.split('\n').filter(s => s.trim().length > 0);
    // Grab key sections intelligently
    const recommended = sentences.find(s => s.toLowerCase().includes("recommendation")) || sentences[sentences.length - 1];

    insightText.innerHTML = `
        <span style="color:#8B95A5">System Logic:</span><br>
        • HyenaDNA Risk: <strong>${(data.genomic_risk_score * 100).toFixed(0)}%</strong><br>
        • Phenotypic Risk: <strong>${(data.phenotypic_risk_score * 100).toFixed(0)}%</strong><br>
        • Fusion Score: <strong>${(data.final_risk_score * 100).toFixed(1)}%</strong>
        <br><br>
        <span style="color:#624AF2">RAG Insight:</span><br>
        ${recommended}
    `;

    // Breakdown card
    document.getElementById("disp-genomic").innerText = `${(data.genomic_risk_score * 100).toFixed(0)}%`;
    document.getElementById("disp-phenotypic").innerText = `${(data.phenotypic_risk_score * 100).toFixed(0)}%`;
    document.getElementById("disp-fusion").innerText = `${(data.final_risk_score * 100).toFixed(1)}%`;
    document.getElementById("breakdown-card").style.display = "block";

    // Display Genetic Markers (NEW)
    const markersSection = document.getElementById('markers-section');
    const diabetusAlert = document.getElementById('diabetus-alert');
    const snpBadges = document.getElementById('snp-badges');

    if (data.high_impact_snps && data.high_impact_snps.length > 0) {
        markersSection.style.display = 'block';

        // Check for diabetus sequence
        const hasDiabetus = data.high_impact_snps.includes('DIABETUS_SEQ_MATCH');
        diabetusAlert.style.display = hasDiabetus ? 'flex' : 'none';

        // Display all SNPs
        snpBadges.innerHTML = data.high_impact_snps.map(snp => {
            const isDiabetus = snp === 'DIABETUS_SEQ_MATCH';
            const badgeClass = isDiabetus ? 'snp-badge critical' : 'snp-badge';
            return `<span class="${badgeClass}">${snp}</span>`;
        }).join('');
    } else {
        markersSection.style.display = 'none';
    }

    // Update Chart with Input Factors (Naive normalization for visualization 0-100)
    // BMI: 18-35 range mapped
    const normBMI = Math.min(100, Math.max(0, (input.bmi - 18) * 5));
    // Sedentary: 0-12 range
    const normSed = Math.min(100, (input.sedentary_hours / 12) * 100);
    // HbA1c: 4-8 range
    const normGlu = Math.min(100, Math.max(0, (input.hba1c - 4) * 25));
    const normFam = input.family_history * 90;
    const normAge = Math.min(100, (input.age / 80) * 100);

    radarChart.data.datasets[0].data = [normBMI, normSed, normGlu, normFam, normAge];
    radarChart.update();

    setStatus(`Done. Saved result for ${meta?.patientId || "patient"}.`, "success");
}

// 5. Feedback Actions
async function sendFeedback(rating) {
    setStatus("", "info");
    const patientId = document.getElementById("patient-id-display")?.innerText || "Unknown";
    const commentsEl = document.getElementById("in-feedback-comments");
    const freeText = (commentsEl?.value || "").trim();

    const feedback = {
        "patient_id": patientId,
        "insight": document.getElementById("insight-text").innerText,
        "rating": rating,
        "remarks": freeText || (rating === 5 ? "User verified insight." : (rating === 1 ? "User flagged insight." : "User neutral.")),
        "comments": freeText || (rating === 5 ? "User verified insight." : (rating === 1 ? "User flagged insight." : "User neutral."))
    };

    try {
        const res = await fetch('/feedback', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(feedback)
        });
        if (!res.ok) {
            const detail = await res.text();
            throw new Error(detail || "Feedback API error");
        }
        setStatus("Feedback saved. Thank you — this will be used for RLHF logging.", "success");
    } catch (e) {
        setStatus(`Feedback failed: ${String(e.message || e)}`, "error");
    }
}

function generatePlan() {
    // For now, “plan” is the same as exporting the current run report.
    downloadReport();
}

function downloadReport() {
    if (!lastRun) {
        setStatus("No run to export yet. Click START ANALYSIS first.", "error");
        return;
    }
    const blob = new Blob([JSON.stringify(lastRun, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const safeId = (lastRun.patient_id || "patient").replace(/[^a-zA-Z0-9_-]/g, "_");
    a.download = `genomegpt_report_${safeId}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
}
