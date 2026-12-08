import React, { useState } from 'react';
import {
  Database,
  Sparkles,
  BrainCircuit,
  BarChart3,
  UploadCloud,
  Link as LinkIcon,
  AlertTriangle,
  CheckCircle2,
  Play,
  Sliders,
} from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  Legend,
  Cell,
} from 'recharts';

const CLUSTER_COLORS = ['#38bdf8', '#a855f7', '#34d399', '#f59e0b'];

export default function App() {
  const [step, setStep] = useState(1);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  // Step 1: Ingestion state
  const [urlInput, setUrlInput] = useState('');
  const [rawCsvInput, setRawCsvInput] = useState('');
  const [sessionId, setSessionId] = useState(null);
  const [audit, setAudit] = useState(null);

  // Step 2: Interactive Preprocessing Q&A state
  const [targetCol, setTargetCol] = useState('');
  const [taskType, setTaskType] = useState('regression');
  const [missingNum, setMissingNum] = useState('median');
  const [missingCat, setMissingCat] = useState('mode');
  const [outlierStrategy, setOutlierStrategy] = useState('clip');
  const [scaleFeatures, setScaleFeatures] = useState(true);
  const [prepResult, setPrepResult] = useState(null);

  // Step 3: AutoML & DL state
  const [epochs, setEpochs] = useState(35);
  const [lr, setLr] = useState(0.01);
  const [trainResult, setTrainResult] = useState(null);

  // Step 4: Live Prediction Playground state
  const [selectedModel, setSelectedModel] = useState('');
  const [predInputs, setPredInputs] = useState({});
  const [predOutput, setPredOutput] = useState(null);

  const handleIngest = async ({ file = null, url = '', rawCsv = '', sampleName = '' }) => {
    setLoading(true);
    setError('');
    try {
      const formData = new FormData();
      if (file) formData.append('file', file);
      if (url) formData.append('url', url);
      if (rawCsv) formData.append('raw_csv', rawCsv);
      if (sampleName) formData.append('sample_name', sampleName);

      const res = await fetch('/api/ingest', { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Ingestion failed');

      setSessionId(data.session_id);
      setAudit(data.audit);
      setTargetCol(data.audit.suggested_target);
      setTaskType(data.audit.suggested_task);
      setStep(2);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePreprocess = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetch('/api/preprocess', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          target_column: taskType === 'clustering' ? null : targetCol,
          task_type: taskType,
          missing_numeric: missingNum,
          missing_categorical: missingCat,
          outlier_strategy: outlierStrategy,
          scale_features: scaleFeatures,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Preprocessing failed');

      setPrepResult(data);
      setStep(3);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleTrain = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          epochs: Number(epochs),
          learning_rate: Number(lr),
          hidden_dims: [64, 32],
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Training failed');

      setTrainResult(data);
      setSelectedModel(data.best_model);

      // Initialize default prediction inputs
      const defaults = { ...data.inference_schema.num_defaults };
      for (const c of data.inference_schema.cat_cols) {
        defaults[c] = data.inference_schema.cat_categories[c]?.[0] || '';
      }
      setPredInputs(defaults);
      setPredOutput(null);
      setStep(4);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePredict = async () => {
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          model_name: selectedModel,
          features: predInputs,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Prediction failed');
      setPredOutput(data);
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Navbar */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-indigo-500/20 border border-indigo-400/30 text-indigo-400">
              <BrainCircuit className="w-6 h-6" />
            </div>
            <div>
              <h1 className="font-bold text-lg tracking-tight">AutoDS Studio</h1>
              <p className="text-xs text-slate-400">Local Python + PyTorch Autonomous Data Scientist</p>
            </div>
          </div>

          {/* Stepper */}
          <nav className="flex items-center gap-2 text-xs font-medium">
            {[
              { id: 1, label: '1. Ingest & Audit', icon: Database },
              { id: 2, label: '2. Interactive Cleaning', icon: Sparkles },
              { id: 3, label: '3. AutoML & Deep Learning', icon: BrainCircuit },
              { id: 4, label: '4. Visuals & Inference', icon: BarChart3 },
            ].map((s) => {
              const Icon = s.icon;
              const active = step === s.id;
              const unlocked = s.id === 1 || (s.id === 2 && audit) || (s.id === 3 && prepResult) || (s.id === 4 && trainResult);
              return (
                <button
                  key={s.id}
                  disabled={!unlocked}
                  onClick={() => setStep(s.id)}
                  className={`flex items-center gap-1.5 px-3 py-2 rounded-lg transition ${
                    active
                      ? 'bg-indigo-600 text-white'
                      : unlocked
                      ? 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                      : 'bg-slate-900 text-slate-600 cursor-not-allowed'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {s.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-8">
        {error && (
          <div className="mb-6 p-4 rounded-xl bg-rose-500/10 border border-rose-500/40 text-rose-300 flex items-center gap-3 text-sm">
            <AlertTriangle className="w-5 h-5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* STEP 1: DATA INGESTION */}
        {step === 1 && (
          <div className="space-y-8">
            <div className="grid md:grid-cols-2 gap-6">
              {/* URL & Sample Loader */}
              <div className="p-6 rounded-2xl bg-slate-900 border border-slate-800 space-y-5">
                <h2 className="text-base font-semibold flex items-center gap-2">
                  <LinkIcon className="w-4 h-4 text-indigo-400" />
                  Download from Direct CSV / JSON Link
                </h2>
                <div className="flex gap-2">
                  <input
                    type="url"
                    value={urlInput}
                    onChange={(e) => setUrlInput(e.target.value)}
                    placeholder="https://raw.githubusercontent.com/.../data.csv"
                    className="flex-1 bg-slate-950 border border-slate-700 rounded-xl px-3.5 py-2.5 text-sm focus:outline-none focus:border-indigo-500"
                  />
                  <button
                    disabled={loading || !urlInput.trim()}
                    onClick={() => handleIngest({ url: urlInput })}
                    className="px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-sm font-medium"
                  >
                    {loading ? 'Fetching...' : 'Fetch'}
                  </button>
                </div>

                <div className="pt-2 border-t border-slate-800">
                  <p className="text-xs text-slate-400 mb-3">
                    Or load a benchmark dataset pre-injected with missing values & absurd outliers:
                  </p>
                  <div className="grid grid-cols-3 gap-2.5">
                    {[
                      { id: 'housing', title: 'Housing Prices', tag: 'Regression' },
                      { id: 'churn', title: 'Telecom Churn', tag: 'Classification' },
                      { id: 'sensors', title: 'Turbine Sensors', tag: 'Clustering' },
                    ].map((b) => (
                      <button
                        key={b.id}
                        disabled={loading}
                        onClick={() => handleIngest({ sampleName: b.id })}
                        className="p-3 rounded-xl bg-slate-950 hover:bg-slate-800 border border-slate-800 text-left transition"
                      >
                        <div className="text-xs font-semibold text-slate-200">{b.title}</div>
                        <div className="text-[11px] text-indigo-400 mt-0.5">{b.tag}</div>
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* File Upload & Raw Paste */}
              <div className="p-6 rounded-2xl bg-slate-900 border border-slate-800 space-y-4">
                <h2 className="text-base font-semibold flex items-center gap-2">
                  <UploadCloud className="w-4 h-4 text-emerald-400" />
                  Upload Local File or Paste Raw CSV
                </h2>
                <label className="flex flex-col items-center justify-center p-5 border-2 border-dashed border-slate-700 hover:border-indigo-500 rounded-xl cursor-pointer bg-slate-950/60 transition">
                  <UploadCloud className="w-7 h-7 text-slate-400 mb-1" />
                  <span className="text-xs text-slate-300 font-medium">Click to select .CSV or .JSON file</span>
                  <input
                    type="file"
                    accept=".csv,.json"
                    className="hidden"
                    onChange={(e) => e.target.files?.[0] && handleIngest({ file: e.target.files[0] })}
                  />
                </label>

                <textarea
                  rows={3}
                  value={rawCsvInput}
                  onChange={(e) => setRawCsvInput(e.target.value)}
                  placeholder="age,salary,purchased&#10;25,52000,No&#10;,9999999,Yes"
                  className="w-full bg-slate-950 border border-slate-700 rounded-xl p-3 text-xs font-mono focus:outline-none focus:border-indigo-500"
                />
                <button
                  disabled={loading || !rawCsvInput.trim()}
                  onClick={() => handleIngest({ rawCsv: rawCsvInput })}
                  className="w-full py-2 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-medium"
                >
                  Parse Pasted CSV
                </button>
              </div>
            </div>
          </div>
        )}

        {/* STEP 2: INTERACTIVE PREPROCESSING Q&A */}
        {step === 2 && audit && (
          <div className="grid lg:grid-cols-3 gap-6">
            {/* Left: AI Data Scientist Questions */}
            <div className="lg:col-span-1 p-6 rounded-2xl bg-slate-900 border border-slate-800 space-y-5">
              <div className="flex items-center gap-2 text-indigo-400 font-semibold text-sm">
                <Sparkles className="w-4 h-4" />
                AI Data Scientist Questionnaire
              </div>

              {audit.questions.map((q, idx) => (
                <div key={idx} className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/30 text-xs text-amber-200">
                  {q}
                </div>
              ))}

              <div className="space-y-4 text-xs">
                <div>
                  <label className="block text-slate-400 mb-1">1. Learning Task Type</label>
                  <select
                    value={taskType}
                    onChange={(e) => setTaskType(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"
                  >
                    <option value="regression">Supervised Regression (Predict Number)</option>
                    <option value="classification">Supervised Classification (Predict Category)</option>
                    <option value="clustering">Unsupervised Clustering (Discover Groups)</option>
                  </select>
                </div>

                {taskType !== 'clustering' && (
                  <div>
                    <label className="block text-slate-400 mb-1">2. Target Column to Predict</label>
                    <select
                      value={targetCol}
                      onChange={(e) => setTargetCol(e.target.value)}
                      className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"
                    >
                      {audit.columns.map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name} ({c.dtype})
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                <div>
                  <label className="block text-slate-400 mb-1">3. Empty Numeric Values Strategy</label>
                  <select
                    value={missingNum}
                    onChange={(e) => setMissingNum(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"
                  >
                    <option value="median">Fill with Column Median (Robust)</option>
                    <option value="mean">Fill with Column Mean</option>
                    <option value="zero">Fill with 0</option>
                    <option value="drop">Drop Rows with Missing Data</option>
                  </select>
                </div>

                <div>
                  <label className="block text-slate-400 mb-1">4. Empty Categorical Values Strategy</label>
                  <select
                    value={missingCat}
                    onChange={(e) => setMissingCat(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"
                  >
                    <option value="mode">Fill with Most Frequent (Mode)</option>
                    <option value="unknown">Label as "Unknown"</option>
                    <option value="drop">Drop Rows</option>
                  </select>
                </div>

                <div>
                  <label className="block text-slate-400 mb-1">5. Absurd Data / Outliers (1.5x IQR)</label>
                  <select
                    value={outlierStrategy}
                    onChange={(e) => setOutlierStrategy(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"
                  >
                    <option value="clip">Winsorize (Cap to IQR Fences)</option>
                    <option value="median">Replace Outliers with Median</option>
                    <option value="drop">Drop Outlier Rows</option>
                    <option value="keep">Keep As-Is</option>
                  </select>
                </div>

                <label className="flex items-center gap-2 pt-1 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={scaleFeatures}
                    onChange={(e) => setScaleFeatures(e.target.checked)}
                    className="rounded"
                  />
                  <span>Standardize numeric features (Z-score scaling)</span>
                </label>

                <button
                  disabled={loading}
                  onClick={handlePreprocess}
                  className="w-full py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 font-semibold text-sm transition"
                >
                  {loading ? 'Cleaning Dataset...' : 'Apply Cleaning & Continue →'}
                </button>
              </div>
            </div>

            {/* Right: Data Health Audit & Raw Preview */}
            <div className="lg:col-span-2 space-y-6">
              <div className="grid grid-cols-4 gap-4">
                <div className="p-4 rounded-2xl bg-slate-900 border border-slate-800">
                  <div className="text-xs text-slate-400">Total Rows</div>
                  <div className="text-2xl font-bold mt-1">{audit.rows}</div>
                </div>
                <div className="p-4 rounded-2xl bg-slate-900 border border-slate-800">
                  <div className="text-xs text-slate-400">Columns</div>
                  <div className="text-2xl font-bold mt-1">{audit.cols}</div>
                </div>
                <div className="p-4 rounded-2xl bg-slate-900 border border-slate-800">
                  <div className="text-xs text-slate-400">Empty Cells</div>
                  <div className="text-2xl font-bold text-amber-400 mt-1">{audit.total_missing}</div>
                </div>
                <div className="p-4 rounded-2xl bg-slate-900 border border-slate-800">
                  <div className="text-xs text-slate-400">Absurd Outliers</div>
                  <div className="text-2xl font-bold text-rose-400 mt-1">{audit.total_outliers}</div>
                </div>
              </div>

              <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800 overflow-x-auto">
                <h3 className="text-sm font-semibold mb-3">Column Diagnostics</h3>
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-2">Column</th>
                      <th className="py-2">Type</th>
                      <th className="py-2">Missing</th>
                      <th className="py-2">Outliers</th>
                      <th className="py-2">Absurd Examples</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {audit.columns.map((col) => (
                      <tr key={col.name}>
                        <td className="py-2.5 font-medium">{col.name}</td>
                        <td className="py-2.5 uppercase text-slate-400">{col.dtype}</td>
                        <td className="py-2.5">{col.missing_count} ({col.missing_pct}%)</td>
                        <td className="py-2.5 text-rose-400">{col.outlier_count}</td>
                        <td className="py-2.5 font-mono text-slate-400">
                          {col.outlier_examples.length ? col.outlier_examples.join(', ') : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* STEP 3: CLEANING IMPACT & AUTOML / DL LAUNCHER */}
        {step === 3 && prepResult && (
          <div className="space-y-6">
            <div className="p-6 rounded-2xl bg-slate-900 border border-slate-800 flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="flex items-center gap-2 text-emerald-400 text-sm font-semibold">
                  <CheckCircle2 className="w-4 h-4" />
                  Preprocessing Complete ({prepResult.rows_before} → {prepResult.rows_after} clean rows)
                </div>
                <p className="text-xs text-slate-400 mt-1">
                  Configure PyTorch Neural Network hyperparameters and launch AutoML + Deep Learning training.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-4">
                <div className="text-xs">
                  <label className="block text-slate-400 mb-1">MLP Epochs</label>
                  <input
                    type="number"
                    min={10}
                    max={150}
                    value={epochs}
                    onChange={(e) => setEpochs(e.target.value)}
                    className="w-24 bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5"
                  />
                </div>
                <div className="text-xs">
                  <label className="block text-slate-400 mb-1">Learning Rate</label>
                  <input
                    type="number"
                    step={0.001}
                    value={lr}
                    onChange={(e) => setLr(e.target.value)}
                    className="w-24 bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5"
                  />
                </div>
                <button
                  disabled={loading}
                  onClick={handleTrain}
                  className="px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 font-semibold text-sm flex items-center gap-2"
                >
                  <Play className="w-4 h-4" />
                  {loading ? 'Training Models...' : 'Train AutoML & PyTorch MLP'}
                </button>
              </div>
            </div>

            {/* Raw vs Cleaned Distribution Charts */}
            <div className="grid md:grid-cols-2 gap-6">
              {Object.entries(prepResult.distributions).map(([colName, dist]) => {
                const chartData = dist.labels.map((lbl, i) => ({
                  bin: lbl,
                  Raw: dist.raw[i],
                  Cleaned: dist.clean[i],
                }));
                return (
                  <div key={colName} className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
                    <h3 className="text-xs font-semibold text-slate-300 mb-3">
                      Distribution Shift: <span className="text-indigo-400">{colName}</span>
                    </h3>
                    <div className="h-52">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={chartData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis dataKey="bin" tick={{ fontSize: 10, fill: '#94a3b8' }} />
                          <YAxis tick={{ fontSize: 10, fill: '#94a3b8' }} />
                          <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="Raw" fill="#64748b" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="Cleaned" fill="#6366f1" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* STEP 4: MODEL LEADERBOARD, VISUALIZATIONS & LIVE PREDICTIONS */}
        {step === 4 && trainResult && (
          <div className="space-y-8">
            {/* Leaderboard */}
            <div className="p-6 rounded-2xl bg-slate-900 border border-slate-800">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-base font-semibold">AutoML & Deep Learning Leaderboard</h2>
                <span className="px-3 py-1 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-xs font-medium">
                  Champion: {trainResult.best_model}
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-2">Model</th>
                      <th className="py-2">Paradigm</th>
                      <th className="py-2">Primary Metric</th>
                      <th className="py-2">Secondary Metric</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {trainResult.leaderboard.map((row, idx) => (
                      <tr key={row.model} className={idx === 0 ? 'bg-indigo-500/10' : ''}>
                        <td className="py-3 font-semibold">{row.model}</td>
                        <td className="py-3 text-slate-400">{row.type}</td>
                        <td className="py-3 font-mono text-indigo-300">
                          {row.primary_metric_name}: {row.primary_metric}
                        </td>
                        <td className="py-3 font-mono text-slate-300">
                          {row.secondary_metric_name}: {row.secondary_metric}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Visualizations Grid */}
            <div className="grid md:grid-cols-2 gap-6">
              {/* PyTorch Loss Curve */}
              {trainResult.dl_history.length > 0 && (
                <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
                  <h3 className="text-sm font-semibold mb-3">PyTorch Neural Network Training Curve</h3>
                  <div className="h-60">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={trainResult.dl_history}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="epoch" tick={{ fontSize: 10, fill: '#94a3b8' }} />
                        <YAxis tick={{ fontSize: 10, fill: '#94a3b8' }} />
                        <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Line type="monotone" dataKey="train_loss" stroke="#38bdf8" dot={false} strokeWidth={2} />
                        <Line type="monotone" dataKey="val_loss" stroke="#f43f5e" dot={false} strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Feature Importance */}
              {trainResult.feature_importance.length > 0 && (
                <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
                  <h3 className="text-sm font-semibold mb-3">Feature Importance (%)</h3>
                  <div className="h-60">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={trainResult.feature_importance} layout="vertical">
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis type="number" tick={{ fontSize: 10, fill: '#94a3b8' }} />
                        <YAxis dataKey="feature" type="category" width={110} tick={{ fontSize: 10, fill: '#94a3b8' }} />
                        <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                        <Bar dataKey="importance" fill="#10b981" radius={[0, 4, 4, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Regression: Actual vs Predicted */}
              {trainResult.extra_viz?.actual_vs_pred && (
                <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
                  <h3 className="text-sm font-semibold mb-3">Actual vs. Predicted Values</h3>
                  <div className="h-60">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis type="number" dataKey="actual" name="Actual" tick={{ fontSize: 10, fill: '#94a3b8' }} />
                        <YAxis type="number" dataKey="predicted" name="Predicted" tick={{ fontSize: 10, fill: '#94a3b8' }} />
                        <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                        <Scatter data={trainResult.extra_viz.actual_vs_pred} fill="#818cf8" />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Classification: Confusion Matrix */}
              {trainResult.extra_viz?.confusion_matrix && (
                <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
                  <h3 className="text-sm font-semibold mb-3">Confusion Matrix</h3>
                  <table className="w-full text-xs text-center border border-slate-800">
                    <thead>
                      <tr className="bg-slate-950 text-slate-400">
                        <th className="p-2">Actual \ Pred</th>
                        {trainResult.extra_viz.confusion_matrix.labels.map((l) => (
                          <th key={l} className="p-2">{l}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {trainResult.extra_viz.confusion_matrix.matrix.map((row, rIdx) => (
                        <tr key={rIdx} className="border-t border-slate-800">
                          <td className="p-2 font-semibold bg-slate-950">
                            {trainResult.extra_viz.confusion_matrix.labels[rIdx]}
                          </td>
                          {row.map((cell, cIdx) => (
                            <td
                              key={cIdx}
                              className={`p-3 font-mono font-bold ${
                                rIdx === cIdx ? 'bg-emerald-500/20 text-emerald-300' : 'text-slate-300'
                              }`}
                            >
                              {cell}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Clustering: 2D PCA Scatter */}
              {trainResult.extra_viz?.cluster_scatter && (
                <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800 md:col-span-2">
                  <h3 className="text-sm font-semibold mb-3">2D PCA Cluster Projection</h3>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis type="number" dataKey="x" name="PC1" tick={{ fontSize: 10, fill: '#94a3b8' }} />
                        <YAxis type="number" dataKey="y" name="PC2" tick={{ fontSize: 10, fill: '#94a3b8' }} />
                        <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                        <Scatter data={trainResult.extra_viz.cluster_scatter}>
                          {trainResult.extra_viz.cluster_scatter.map((pt, index) => (
                            <Cell key={index} fill={CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length]} />
                          ))}
                        </Scatter>
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>

            {/* Live Inference Playground */}
            <div className="p-6 rounded-2xl bg-slate-900 border border-slate-800 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <h3 className="text-base font-semibold flex items-center gap-2">
                  <Sliders className="w-4 h-4 text-indigo-400" />
                  Live Inference Playground
                </h3>
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  className="bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs"
                >
                  {trainResult.leaderboard.map((m) => (
                    <option key={m.model} value={m.model}>
                      {m.model}
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid sm:grid-cols-2 md:grid-cols-4 gap-4 text-xs">
                {trainResult.inference_schema.numeric_cols.map((col) => (
                  <div key={col}>
                    <label className="block text-slate-400 mb-1">{col}</label>
                    <input
                      type="number"
                      step="any"
                      value={predInputs[col] ?? ''}
                      onChange={(e) => setPredInputs({ ...predInputs, [col]: e.target.value })}
                      className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"
                    />
                  </div>
                ))}
                {trainResult.inference_schema.cat_cols.map((col) => (
                  <div key={col}>
                    <label className="block text-slate-400 mb-1">{col}</label>
                    <select
                      value={predInputs[col] ?? ''}
                      onChange={(e) => setPredInputs({ ...predInputs, [col]: e.target.value })}
                      className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"
                    >
                      {(trainResult.inference_schema.cat_categories[col] || []).map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </select>
                  </div>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-4">
                <button
                  onClick={handlePredict}
                  className="px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-sm font-semibold"
                >
                  Run Prediction
                </button>
                {predOutput && (
                  <div className="px-4 py-2 rounded-xl bg-slate-950 border border-emerald-500/40 text-sm">
                    <span className="text-slate-400 mr-2">Result ({predOutput.model}):</span>
                    <span className="font-bold text-emerald-300">{String(predOutput.prediction)}</span>
                    {predOutput.confidence != null && (
                      <span className="ml-2 text-xs text-slate-400">({predOutput.confidence}% confidence)</span>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
