import json
import os
import sys
import urllib.error
import urllib.request

import pandas as pd
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QPushButton,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class PredictThread(QThread):
    finished = pyqtSignal(dict, str)

    def __init__(self, api_base, payload, patient_id):
        super().__init__()
        self.api_base = api_base.rstrip("/")
        self.payload = payload
        self.patient_id = patient_id

    def run(self):
        url = f"{self.api_base}/predict"
        req = urllib.request.Request(
            url,
            data=json.dumps(self.payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read().decode("utf-8", "ignore")
                data = json.loads(body)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")
            data = {"error": f"HTTP {e.code}: {detail}"}
        except Exception as e:
            data = {"error": str(e)}
        self.finished.emit(data, self.patient_id)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GenomeGPT Desktop — Multimodal Diabetes Prediction")
        self.setGeometry(100, 100, 800, 600)
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        
        self.tabs = QTabWidget()
        self.layout.addWidget(self.tabs)
        
        # Tab 1: Input Data
        self.input_tab = QWidget()
        self.setup_input_tab()
        self.tabs.addTab(self.input_tab, "Input Data")
        
        # Tab 2: Prediction Control
        self.control_tab = QWidget()
        self.setup_control_tab()
        self.tabs.addTab(self.control_tab, "Prediction")
        
        # Tab 3: Results
        self.results_tab = QWidget()
        self.setup_results_tab()
        self.tabs.addTab(self.results_tab, "Results Visualization")
        
        self.data_path = "data/raw/input_data_placeholder.csv"  # Default
        self.api_base = "http://127.0.0.1:8000"

    def setup_input_tab(self):
        layout = QVBoxLayout()
        
        btn_layout = QHBoxLayout()
        self.load_btn = QPushButton("Load Input Data")
        self.load_btn.clicked.connect(self.load_data)
        self.file_label = QLabel("No file selected")
        btn_layout.addWidget(self.load_btn)
        btn_layout.addWidget(self.file_label)
        layout.addLayout(btn_layout)
        
        self.data_preview = QTableWidget()
        layout.addWidget(self.data_preview)
        
        self.input_tab.setLayout(layout)

    def setup_control_tab(self):
        layout = QVBoxLayout()

        form_layout = QFormLayout()
        self.patient_id_input = QLineEdit("PT-0001")
        self.name_input = QLineEdit("Anonymous")
        self.age_input = QLineEdit("54")
        self.bmi_input = QLineEdit("32.4")
        self.hba1c_input = QLineEdit("6.8")
        self.family_input = QLineEdit("1")
        self.sedentary_input = QLineEdit("6.0")
        self.dna_input = QTextEdit()
        self.api_base_input = QLineEdit(self.api_base)

        form_layout.addRow("API Base URL:", self.api_base_input)
        form_layout.addRow("Patient ID:", self.patient_id_input)
        form_layout.addRow("Name:", self.name_input)
        form_layout.addRow("Age:", self.age_input)
        form_layout.addRow("BMI:", self.bmi_input)
        form_layout.addRow("HbA1c:", self.hba1c_input)
        form_layout.addRow("Family history (0/1):", self.family_input)
        form_layout.addRow("Sedentary hrs/day:", self.sedentary_input)
        form_layout.addRow("DNA sequence:", self.dna_input)
        layout.addLayout(form_layout)

        self.run_btn = QPushButton("RUN PREDICTION")
        self.run_btn.clicked.connect(self.run_prediction)
        layout.addWidget(self.run_btn)

        self.control_tab.setLayout(layout)

    def setup_results_tab(self):
        layout = QVBoxLayout()
        
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)
        
        self.metrics_text = QTextEdit()
        self.metrics_text.setReadOnly(True)
        self.metrics_text.setMaximumHeight(140)
        layout.addWidget(self.metrics_text)
        
        self.results_tab.setLayout(layout)

    def load_data(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Open Data File", "data/raw", "CSV Files (*.csv)")
        if fname:
            self.data_path = fname
            self.file_label.setText(fname)
            self.preview_data(fname)

    def preview_data(self, fname):
        try:
            df = pd.read_csv(fname)
            self.data_preview.setRowCount(min(5, len(df)))
            self.data_preview.setColumnCount(len(df.columns))
            self.data_preview.setHorizontalHeaderLabels(df.columns)
            
            for i in range(min(5, len(df))):
                for j in range(len(df.columns)):
                    self.data_preview.setItem(i, j, QTableWidgetItem(str(df.iloc[i, j])))
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not load data: {e}")

    def run_prediction(self):
        try:
            self.run_btn.setEnabled(False)
            self.run_btn.setText("Running...")

            api_base = self.api_base_input.text().strip() or self.api_base
            self.api_base = api_base

            patient_id = self.patient_id_input.text().strip() or "Unknown"
            name = self.name_input.text().strip() or "Anonymous"
            age = float(self.age_input.text())
            bmi = float(self.bmi_input.text())
            hba1c = float(self.hba1c_input.text())
            family = int(self.family_input.text())
            sedentary = float(self.sedentary_input.text())
            dna = "".join([ln for ln in self.dna_input.toPlainText().splitlines() if not ln.startswith(">")]).replace(" ", "").upper() or "ATCG"

            payload = {
                "patient_id": patient_id,
                "name": name,
                "dna": dna,
                "bmi": bmi,
                "age": int(age),
                "hba1c": hba1c,
                "family_history": family,
                "sedentary_hours": sedentary,
            }

            self.thread = PredictThread(api_base, payload, patient_id)
            self.thread.finished.connect(self.on_prediction_finished)
            self.thread.start()
        except Exception as e:
            QMessageBox.critical(self, "Input error", f"Please check inputs: {e}")
            self.run_btn.setEnabled(True)
            self.run_btn.setText("RUN PREDICTION")

    def on_prediction_finished(self, result, patient_id):
        self.run_btn.setEnabled(True)
        self.run_btn.setText("RUN PREDICTION")

        if "error" in result:
            QMessageBox.critical(self, "API Error", result["error"])
            return

        # Update metrics text
        g = result.get("genomic_risk_score", 0)
        p = result.get("phenotypic_risk_score", 0)
        f = result.get("final_risk_score", 0)
        insight = result.get("clinical_insight", "")
        text = (
            f"Patient: {patient_id}\n"
            f"Genomic risk: {g*100:.0f}%\n"
            f"Phenotypic risk: {p*100:.0f}%\n"
            f"Fusion risk: {f*100:.1f}%\n\n"
            f"Insight:\n{insight}\n"
        )
        self.metrics_text.setPlainText(text)

        # Simple bar plot of three scores
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.bar(["Genomic", "Phenotypic", "Fusion"], [g, p, f], color=["#624AF2", "#FFD02B", "#FF3B3B"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Risk (0-1)")
        ax.set_title("Multimodal Risk Breakdown")
        self.canvas.draw()

        # Switch to results tab
        self.tabs.setCurrentIndex(2)
