
import { useEffect, useMemo, useState } from "react";
import {
  convertDataset,
  convertSupport,
  evaluateExperiment,
  generateSupportEmbeddings,
  getPerformance,
  scanApk,
  trainExperiment,
  type ExperimentEvaluation,
  type ExperimentId,
  type PerformanceResponse,
  type ScanResponse,
} from "@/lib/api";

function safeErrorMessage(err: unknown): string {
  if (typeof err === "string") return err;
  if (err instanceof Error) return err.message;
  return "An unexpected error occurred";
}

const FAMILY_OPTIONS = ["Adware", "Banking", "Benign", "Riskware", "SMSware"];
const DEFAULT_TRAIN = ["Adware", "Banking", "Riskware"];

export default function Home() {
  const [experiment, setExperiment] = useState<ExperimentId>("exp1");
  const [file, setFile] = useState<File | null>(null);
  const [threshold, setThreshold] = useState("0.30");
  const [trainFamilies, setTrainFamilies] = useState<string[]>(DEFAULT_TRAIN);
  const [epochs, setEpochs] = useState("8");
  const [batch, setBatch] = useState("32");
  const [lr, setLr] = useState("0.001");

  const [scanLoading, setScanLoading] = useState(false);
  const [scanResult, setScanResult] = useState<ScanResponse | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);

  const [actionLoading, setActionLoading] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const [performance, setPerformance] = useState<PerformanceResponse | null>(null);
  const [perfLoading, setPerfLoading] = useState(false);

  const selectedPerf = performance?.[experiment];
  const selectedEval = selectedPerf?.evaluation ?? null;
  const selectedHistory = selectedPerf?.history ?? null;

  async function refreshPerformance() {
    try {
      setPerfLoading(true);
      const data = await getPerformance();
      setPerformance(data);
    } catch (e) {
      setActionError(safeErrorMessage(e));
    } finally {
      setPerfLoading(false);
    }
  }

  useEffect(() => {
    refreshPerformance();
  }, []);

  async function handleConvertDataset() {
    try {
      setActionLoading("dataset");
      setActionError(null);
      setActionMessage(null);
      const res = await convertDataset();
      setActionMessage(`Dataset converted. Total images written: ${res.total_images_written}`);
    } catch (e) {
      setActionError(safeErrorMessage(e));
    } finally {
      setActionLoading(null);
      refreshPerformance();
    }
  }

  async function handleConvertSupport() {
    try {
      setActionLoading("support");
      setActionError(null);
      setActionMessage(null);
      const res = await convertSupport();
      setActionMessage(`Support set converted. Total images written: ${res.total_images_written}`);
    } catch (e) {
      setActionError(safeErrorMessage(e));
    } finally {
      setActionLoading(null);
      refreshPerformance();
    }
  }

  async function handleTrain() {
    try {
      setActionLoading("train");
      setActionError(null);
      setActionMessage(null);

      const res = await trainExperiment({
        experiment,
        epochs: Number(epochs),
        batch: Number(batch),
        lr: Number(lr),
        trainFamilies,
      });

      setActionMessage(
        `Training completed for ${experiment.toUpperCase()}. Best loss: ${res.history?.best_loss ?? "saved"}`
      );
    } catch (e) {
      setActionError(safeErrorMessage(e));
    } finally {
      setActionLoading(null);
      refreshPerformance();
    }
  }

  async function handleSupportEmbeddings() {
    try {
      setActionLoading("embeddings");
      setActionError(null);
      setActionMessage(null);

      const res = await generateSupportEmbeddings(experiment);
      setActionMessage(
        `Support embeddings generated for ${experiment.toUpperCase()}. Saved: ${res.embeddings_saved}`
      );
    } catch (e) {
      setActionError(safeErrorMessage(e));
    } finally {
      setActionLoading(null);
      refreshPerformance();
    }
  }

  async function handleEvaluate() {
    try {
      setActionLoading("evaluate");
      setActionError(null);
      setActionMessage(null);

      const res: ExperimentEvaluation = await evaluateExperiment({
        experiment,
        threshold: Number(threshold),
        trainFamilies,
      });

      setActionMessage(
        `Evaluation complete for ${res.experiment.toUpperCase()} | Overall Accuracy: ${res.overall_accuracy}%`
      );
    } catch (e) {
      setActionError(safeErrorMessage(e));
    } finally {
      setActionLoading(null);
      refreshPerformance();
    }
  }

  async function handleScan() {
    if (!file) {
      setScanError("Please select an APK file first.");
      return;
    }

    try {
      setScanLoading(true);
      setScanError(null);
      setScanResult(null);

      const res = await scanApk({
        file,
        experiment,
        threshold: Number(threshold),
      });

      setScanResult(res);
    } catch (e) {
      setScanError(safeErrorMessage(e));
    } finally {
      setScanLoading(false);
    }
  }

  function toggleFamily(family: string) {
    setTrainFamilies((prev) =>
      prev.includes(family) ? prev.filter((f) => f !== family) : [...prev, family]
    );
  }

  const epochsLoss = useMemo(() => selectedHistory?.epochs ?? [], [selectedHistory]);

  return (
    <div className="container">
      <div className="heroShell">
        <div>
          <div className="heroTitle">Android Malware Few-Shot Learning Dashboard</div>
          <div className="heroSub">
            End-to-end workflow: APK dataset conversion, training, support generation,
            evaluation, and live malware scanning.
          </div>
        </div>
        <div className="heroBadge">CPU Mode</div>
      </div>

      <div className="topGrid">
        <div className="card">
          <div className="sectionTitle">Experiment Control</div>

          <label className="label">Select Experiment</label>
          <select
            className="select"
            value={experiment}
            onChange={(e) => setExperiment(e.target.value as ExperimentId)}
          >
            <option value="exp1">Exp1 — CNN4</option>
            <option value="exp2">Exp2 — CNN6 + Dropout</option>
            <option value="exp3">Exp3 — ResNet34</option>
          </select>

          <label className="label" style={{ marginTop: 14 }}>Threshold</label>
          <input
            className="input"
            type="number"
            step="0.01"
            value={threshold}
            onChange={(e) => setThreshold(e.target.value)}
          />

          <label className="label" style={{ marginTop: 14 }}>Training Families</label>
          <div className="pillWrap">
            {FAMILY_OPTIONS.map((fam) => (
              <button
                key={fam}
                type="button"
                className={`pill ${trainFamilies.includes(fam) ? "active" : ""}`}
                onClick={() => toggleFamily(fam)}
              >
                {fam}
              </button>
            ))}
          </div>

          <div className="statsGrid" style={{ marginTop: 14 }}>
            <div className="statTile">
              <div className="statLabel">Epochs</div>
              <input className="input compactInput" value={epochs} onChange={(e) => setEpochs(e.target.value)} />
            </div>
            <div className="statTile">
              <div className="statLabel">Batch</div>
              <input className="input compactInput" value={batch} onChange={(e) => setBatch(e.target.value)} />
            </div>
            <div className="statTile">
              <div className="statLabel">Learning Rate</div>
              <input className="input compactInput" value={lr} onChange={(e) => setLr(e.target.value)} />
            </div>
          </div>
        </div>

        <div className="card">
          <div className="sectionTitle">Automation Pipeline</div>

          <div className="buttonGrid">
            <button className="button primaryButton" onClick={handleConvertDataset} disabled={!!actionLoading}>
              {actionLoading === "dataset" ? "Converting dataset..." : "1. Convert Dataset APKs"}
            </button>

            <button className="button secondaryButton" onClick={handleConvertSupport} disabled={!!actionLoading}>
              {actionLoading === "support" ? "Converting support..." : "2. Convert Support APKs"}
            </button>

            <button className="button secondaryButton" onClick={handleTrain} disabled={!!actionLoading}>
              {actionLoading === "train" ? "Training..." : "3. Train Model"}
            </button>

            <button className="button secondaryButton" onClick={handleSupportEmbeddings} disabled={!!actionLoading}>
              {actionLoading === "embeddings" ? "Generating embeddings..." : "4. Generate Support Embeddings"}
            </button>

            <button className="button secondaryButton" onClick={handleEvaluate} disabled={!!actionLoading}>
              {actionLoading === "evaluate" ? "Evaluating..." : "5. Evaluate Experiment"}
            </button>

            <button className="button ghostButton" onClick={refreshPerformance} disabled={perfLoading}>
              {perfLoading ? "Refreshing..." : "Refresh Dashboard"}
            </button>
          </div>

          {actionMessage && (
            <div className="resultAlert success" style={{ marginTop: 16 }}>
              <div className="resultAlertTitle">Success</div>
              <div className="resultAlertText">{actionMessage}</div>
            </div>
          )}

          {actionError && (
            <div className="resultAlert danger" style={{ marginTop: 16 }}>
              <div className="resultAlertTitle">Error</div>
              <div className="resultAlertText">{actionError}</div>
            </div>
          )}
        </div>
      </div>

      <div className="grid" style={{ marginTop: 18 }}>
        <div style={{ display: "grid", gap: 18 }}>
          <div className="card">
            <div className="sectionTitle">Live APK Scan</div>

            <input
              className="input"
              type="file"
              accept=".apk"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />

            <div className="fileBox" style={{ marginTop: 12 }}>
              <div className="small">Selected File</div>
              <div className="fileName">{file ? file.name : "No file selected"}</div>
            </div>

            <button
              className="button primaryButton"
              style={{ marginTop: 14 }}
              onClick={handleScan}
              disabled={scanLoading}
            >
              {scanLoading ? "Scanning..." : "Scan Uploaded APK"}
            </button>

            {scanError && (
              <div className="resultAlert danger" style={{ marginTop: 16 }}>
                <div className="resultAlertTitle">Scan Failed</div>
                <div className="resultAlertText">{scanError}</div>
              </div>
            )}

            {scanResult && (
              <div style={{ marginTop: 16 }}>
                <div className="bigResultCard">
                  <div className="bigResultLabel">Prediction</div>
                  <div className="bigResultValue">{scanResult.decision.family}</div>
                </div>

                <div className="statsGrid" style={{ marginTop: 12 }}>
                  <div className="statTile">
                    <div className="statLabel">Malware Status</div>
                    <div className="statValueSmall">
                      {scanResult.decision.is_malware ? "Malware Detected" : "Unknown / Benign"}
                    </div>
                  </div>
                  <div className="statTile">
                    <div className="statLabel">Best Match</div>
                    <div className="statValueSmall">
                      {scanResult.best_match.family} / {scanResult.best_match.matched_sample}
                    </div>
                  </div>
                  <div className="statTile">
                    <div className="statLabel">Distance</div>
                    <div className="statValueSmall">{scanResult.best_match.score}</div>
                  </div>
                  <div className="statTile">
                    <div className="statLabel">Image Size</div>
                    <div className="statValueSmall">{scanResult.image_size} × {scanResult.image_size}</div>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="card">
            <div className="sectionTitle">Training Progress</div>

            {!selectedHistory && <div className="small">No training history yet for this experiment.</div>}

            {selectedHistory && (
              <>
                <div className="statsGrid">
                  <div className="statTile">
                    <div className="statLabel">Best Loss</div>
                    <div className="statValue">{selectedHistory.best_loss}</div>
                  </div>
                  <div className="statTile">
                    <div className="statLabel">Train Families</div>
                    <div className="statValueSmall">{selectedHistory.train_families.join(", ")}</div>
                  </div>
                </div>

                <div className="epochList">
                  {epochsLoss.map((item) => (
                    <div className="epochRow" key={item.epoch}>
                      <div>Epoch {item.epoch}</div>
                      <div className="epochBarWrap">
                        <div
                          className="epochBar"
                          style={{ width: `${Math.max(8, 100 - item.loss * 100)}%` }}
                        />
                      </div>
                      <div>{item.loss}</div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        </div>

        <div style={{ display: "grid", gap: 18 }}>
          <div className="card heroCard">
            <div className="sectionTitle">Experiment Evaluation</div>

            {!selectedEval && <div className="small">Run evaluation to see advanced performance metrics.</div>}

            {selectedEval && (
              <>
                <div className="statsGrid">
                  <div className="statTile">
                    <div className="statLabel">Overall Accuracy</div>
                    <div className="statValue">{selectedEval.overall_accuracy}%</div>
                  </div>
                  <div className="statTile">
                    <div className="statLabel">Seen Accuracy</div>
                    <div className="statValue">{selectedEval.seen_accuracy}%</div>
                  </div>
                  <div className="statTile">
                    <div className="statLabel">Unseen Accuracy</div>
                    <div className="statValue">{selectedEval.unseen_accuracy}%</div>
                  </div>
                  <div className="statTile">
                    <div className="statLabel">Macro F1</div>
                    <div className="statValue">{selectedEval.macro_f1}%</div>
                  </div>
                  <div className="statTile">
                    <div className="statLabel">Macro Precision</div>
                    <div className="statValue">{selectedEval.macro_precision}%</div>
                  </div>
                  <div className="statTile">
                    <div className="statLabel">Macro Recall</div>
                    <div className="statValue">{selectedEval.macro_recall}%</div>
                  </div>
                </div>

                <div className="familyInfoWrap">
                  <div className="familyInfoCard">
                    <div className="familyInfoTitle">Seen Families</div>
                    <div className="familyInfoText">{selectedEval.seen_families.join(", ")}</div>
                  </div>
                  <div className="familyInfoCard">
                    <div className="familyInfoTitle">Unseen Families</div>
                    <div className="familyInfoText">{selectedEval.unseen_families.join(", ")}</div>
                  </div>
                </div>

                <div className="tableWrap">
                  <table className="perfTable">
                    <thead>
                      <tr>
                        <th>Family</th>
                        <th>Accuracy</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(selectedEval.per_family).map(([family, stats]) => (
                        <tr key={family}>
                          <td>{family}</td>
                          <td>{stats.accuracy}%</td>
                          <td>{stats.precision}%</td>
                          <td>{stats.recall}%</td>
                          <td>{stats.f1}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
