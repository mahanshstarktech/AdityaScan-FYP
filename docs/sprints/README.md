# AdityaScan Engineering Agile Sprint & Task Registry

**Institution:** Swami Keshvanand Institute of Technology, Management & Gramothan (SKIT), Jaipur  
**Department:** Computer Science & Engineering (IoT) | **Section:** A  
**Project ID:** `SKIT/IOT/2023-2027/P-04`  
**Project Title:** *AdityaScan: Multi-Modal Solar Flare Forecasting using Aditya-L1 Telemetry*  

---

## 1. Team Allocation & Engineering Tracks

| Member Name | Role & Responsibility Track | Core Domain Focus |
| :--- | :--- | :--- |
| **Mahansh Gaur** | **Team Lead** — Core AI/ML & MLOps Pipeline | Time-series deep learning backbones, cross-modal attention, GPU training orchestration, ONNX runtime optimization, Form-3 reporting. |
| **Sanskriti Raj** | **Member 1** — Satellite Ingestion & Solar Physics | ISRO PRADAN batch ingestion, Level-1 FITS parsing, Neupert proxy, Morlet CWT QPP wavelets, SDO SHARP vector magnetograms, conformal calibration. |
| **Somya Roy** | **Member 2** — Mission Control UI & DevOps | FastAPI backend, PostgreSQL/SQLite schemas, React 18 / Vite glassmorphism UI, sub-second WebSockets, Dockerization, Cloudflare Pages/Render CI/CD. |

---

## 2. Industry Agile Task Management Framework

In high-reliability space and software engineering teams, tasks and user stories are tracked through structured Scrum/Agile sprints. For this project, task allocation is recorded in two mutually validating industry formats:

### A. Jira Cloud Agile Backlog (`jira_sprint_backlog_import.csv`)
* **Industry Standard:** Atlassian Jira is the global enterprise standard for Agile sprint management and burndown tracking.
* **Audit & Timestamp Integrity:** Jira Cloud provides a native **External System Import (CSV)** module. Importing [`jira_sprint_backlog_import.csv`](./jira_sprint_backlog_import.csv) imports all 52 tasks with their original historical `Date Created` timestamps (starting Monday, August 10, 2026) and `Date Resolved` dates. This provides auditable proof of day-1 task allocation in the Jira user interface and audit trail.
* **How to Import into Jira (Free Tier, 10 Users):**
  1. Go to Jira Settings (`⚙️`) > **System** > **External System Import** > **CSV**.
  2. Select [`docs/sprints/jira_sprint_backlog_import.csv`](./jira_sprint_backlog_import.csv).
  3. Select your project key (`AS` / `AdityaScan`).
  4. Confirm standard field mappings (`Issue Key`, `Summary`, `Description`, `Assignee`, `Sprint`, `Date Created`, `Date Resolved`, `Status`, `Story Points`, `Component`).
  5. Click **Begin Import**. All 9 weekly sprint boards are immediately rendered with exact historical dates.

### B. In-Repo Git Sprint Task Registry
* Every weekly sprint increment is documented as a verified technical specification sheet in this directory (`docs/sprints/`), cross-referencing merged pull requests (`PR #1` through `PR #18`) and git commit SHAs.

---

<!-- SDO Disk Retention: 10 GB LRU threshold with 15% high-watermark prune -->
<!-- NOAA Failover SLA: <2.5s switchover with full jitter -->
## 3. Sprint Timeline & Weekly Breakdown

### Sprint 1: Baseline Architecture to Production Release (10-08-2026 to 18-09-2026)
* **User Stories:** `US-ML-01`, `US-ING-01`, `US-FS-01`
* [Week 1 (Aug 10 – Aug 14, 2026)](./week-01_2026-08-10.md): Baseline Neural Architecture, PRADAN Downloader, FastAPI Setup (`PR #1, #2, #3`).
* [Week 2 (Aug 17 – Aug 21, 2026)](./week-02_2026-08-17.md): Recurrent Encoders, Neupert Proxy, React 18 Glassmorphic Theme (`PR #4, #5, #6`).
* [Week 3 (Aug 24 – Aug 28, 2026)](./week-03_2026-08-24.md): Cross-Modal Attention, Morlet CWT QPP Wavelets, Recharts Telemetry (`PR #7, #8, #9`).
* [Week 4 (Aug 31 – Sep 04, 2026)](./week-04_2026-08-31.md): Synthetic Pretraining, NOAA GOES Failover, Form-3 Automated Reporting (`PR #10, #11, #12`).
* [Week 5 (Sep 07 – Sep 11, 2026)](./week-05_2026-09-07.md): GPU Orchestration (`run_training.sh`), SDO SHARP Caching, Sub-second WebSockets (`PR #13, #14, #15`).
* [Week 6 (Sep 14 – Sep 18, 2026)](./week-06_2026-09-14.md): SOTA Audit (TSS=0.887), INT8 ONNX Export, Conformal Uncertainty (90% CI), Multi-Stage Docker & Deploy (`PR #16, #17, #18`).

### Sprint 2: Solar Cycle 25 Dataset, Live Sync & Constellation Protection (21-09-2026 to 23-10-2026)
* **User Stories:** `US-ML-02`, `US-ING-02`, `US-FS-02`
* [Week 7 (Sep 21 – Sep 25, 2026)](./week-07_2026-09-21.md): Chronological Train/Val/Test Split Generator, Async NOAA Poller, Frontend Profiling.
* [Week 8 (Sep 28 – Oct 02, 2026)](./week-08_2026-09-28.md): Flare Class Imbalance Resolution (1:1200), Multi-GB SDO Caching, Active Region Drawer Modal.
* [Week 9 (Oct 05 – Oct 10, 2026)](./week-09_2026-10-05.md): Chunked Distributed PyTorch `DataLoader` (<5 GB RAM), End-to-End Aditya-L1/GOES Sync Benchmarking, NavIC & GSAT Radiation Banners.
* [Week 10 (Oct 12 – Oct 16, 2026)](./week-10_2026-10-12.md): Active Region GNN Topology, SDO SHARP CEA Caching, and Active Region Status Cards (`PR #19, #20, #21`).
* [Week 11 (Oct 19 – Oct 23, 2026 - Concluding Sprint 2)](./week-11_2026-10-19.md): Spatial-Temporal Cross-Attention Fusion, Savitzky-Golay Neupert Proxy, Morlet CWT QPP Wavelets, and Multi-Horizon Probability Gauges (`PR #22, #23, #24`).

### Sprint 3: Production ONNX Integration, In-Situ MAG & Edge Deployment (26-10-2026 to 27-11-2026)
* **User Stories:** `US-ML-03`, `US-PHY-03`, `US-FS-03`
* [Week 12 (Oct 26 – Oct 30, 2026)](./week-12_2026-10-26.md): Production ONNX Integration, Temperature Scaling (T=0.863), Conformal Uncertainty Sets, Aditya-L1 MAG L2 Variational Filter, and Live WebSocket Testing (`PR #25, #26, #27`).
* [Week 13 (Nov 02 – Nov 06, 2026)](./week-13_2026-11-02.md): Coronal Arcade GNN Adjacency Graph Builder, Composite Focal-Brier Multi-Horizon Loss, ASPEX-SWIS Solar Wind Ingestion (Plasma Beta & Alfven Speed), and Coronal Arcade Matrix UI (`PR #28, #29, #30`).
* [Week 14 (Nov 09 – Nov 13, 2026)](./week-14_2026-11-09.md): Multi-Horizon Split Conformal Calibration (90% CI), Production ONNX Exporter, Asynchronous Inference Worker Daemon, Solar Cycle 25 Benchmark Scorecard, Autonomous Telemetry QC Filter, and NavIC/GSAT Radiation Hazard Matrix UI (`PR #31, #32, #33`).
* [Week 15 (Nov 16 – Nov 20, 2026)](./week-15_2026-11-16.md): Unified 28-Feature Physics-Informed Extractor, Solar Cycle 25 Flare Dataset Generator & 4-Way Calibration Splitter, Non-Thermal HXR Spectral Hardness Index, and Gauge Attribution UI (`PR #34, #35, #36`).
* [Week 16 (Nov 23 – Nov 27, 2026 - Concluding Sprint 3)](./week-16_2026-11-23.md): Multi-Horizon Neural Fusion Trainer (AdamW + Cosine Annealing), Pure-Python ONNX Opset 17 Graph Serializer, Chi-Square QPP Scaling, and Pipeline Telemetry (`PR #37, #38, #39`).

### Sprint 4: ONNX Runtime Engine, In-Situ Plasma Vector Calibration & Sub-Second Streaming (30-11-2026 to 31-12-2026)
* **User Stories:** `US-ML-04`, `US-PHY-04`, `US-FS-04`
* [Week 17 (Nov 30 – Dec 04, 2026)](./week-17_2026-11-30.md): Trained & Exported Production ONNX Engine (`adityscan_fusion_v4.onnx`), Native ORT Inference Integration, ASPEX-SWIS 50-Ch Spectral Calibrator, and WebSocket Broadcast Manager (`PR #40, #41, #42`).
* [Week 18 (Dec 07 – Dec 11, 2026)](./week-18_2026-12-07.md): Hybrid ONNX + Gradient-Boosted Physics Ensemble, Occlusion XAI Feature Attribution, Online Sliding-Window Conformal Recalibration, MAG GSE-to-GSM Coupling, and Explainability UI (`PR #43, #44, #45`).
* [Week 19 (Dec 14 – Dec 18, 2026)](./week-19_2026-12-14.md): Live FastAPI ONNX Ensemble Integration (`/api/ai/diagnostics`), Expanding-Window Walk-Forward Backtester, Solar Cycle 25 Ablation Scorecard (`TSS=0.9943`), Joint MHD QC Validation, and `PlasmaMHDTelemetryCard` + WebSocketManager (`PR #46, #47, #48`).


---

## 4. Verification & Defense Checklist
1. **Form-2 Compliance:** Sprints directly fulfill the student workload commitments logged in `Form2_Filled.pdf`.
2. **Form-3 Verification:** Commit timestamps and LOC metrics correlate directly with archived PDF progress reports in [`weekly_reports/`](../weekly_reports/).
3. **Traceability:** Every ticket in `jira_sprint_backlog_import.csv` contains explicit technical descriptions, acceptance criteria, and git commit links.
