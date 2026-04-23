const { useEffect, useMemo, useState } = React;

function localDate() {
  const d = new Date();
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const text = await res.text();
  let body = {};
  try {
    body = text ? JSON.parse(text) : {};
  } catch {
    body = { detail: text || `HTTP ${res.status}` };
  }
  if (!res.ok) {
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return body;
}

function Radar({ score, averageScore }) {
  const labels = [
    "\u5c08\u6ce8",
    "\u7a69\u5b9a",
    "\u4e92\u52d5",
    "\u6d3b\u52d5",
    "\u9069\u61c9",
  ];
  const values = [
    Number(score?.focus || 0),
    Number(score?.stability || 0),
    Number(score?.interaction || 0),
    Number(score?.activity || 0),
    Number(score?.adaptability || 0),
  ].map((v) => Math.max(0, Math.min(100, v)));
  const averageValues = [
    Number(averageScore?.focus || 0),
    Number(averageScore?.stability || 0),
    Number(averageScore?.interaction || 0),
    Number(averageScore?.activity || 0),
    Number(averageScore?.adaptability || 0),
  ].map((v) => Math.max(0, Math.min(100, v)));

  const size = 340;
  const c = size / 2;
  const r = 120;
  const rings = [20, 40, 60, 80, 100];

  const ringPolys = rings.map((ring) =>
    labels
      .map((_, i) => {
        const a = -Math.PI / 2 + (i * Math.PI * 2) / labels.length;
        const x = c + Math.cos(a) * r * (ring / 100);
        const y = c + Math.sin(a) * r * (ring / 100);
        return `${x},${y}`;
      })
      .join(" "),
  );

  const valuePoly = values
    .map((value, i) => {
      const a = -Math.PI / 2 + (i * Math.PI * 2) / labels.length;
      const x = c + Math.cos(a) * r * (value / 100);
      const y = c + Math.sin(a) * r * (value / 100);
      return `${x},${y}`;
    })
    .join(" ");
  const averagePoly = averageValues
    .map((value, i) => {
      const a = -Math.PI / 2 + (i * Math.PI * 2) / labels.length;
      const x = c + Math.cos(a) * r * (value / 100);
      const y = c + Math.sin(a) * r * (value / 100);
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <div className="radar-panel">
      <div className="radar-legend">
        <span className="legend-item"><span className="legend-dot legend-self"></span>{"\u500b\u4eba"}</span>
        <span className="legend-item"><span className="legend-dot legend-class"></span>{"\u5168\u73ed\u5e73\u5747"}</span>
      </div>
      <svg className="radar-svg" viewBox={`0 0 ${size} ${size}`} aria-label="radar chart">
        {ringPolys.map((points, i) => (
          <polygon key={i} points={points} fill="none" stroke="#dbe4ff" strokeWidth="1" />
        ))}
        {labels.map((label, i) => {
          const a = -Math.PI / 2 + (i * Math.PI * 2) / labels.length;
          const x = c + Math.cos(a) * r;
          const y = c + Math.sin(a) * r;
          const lx = c + Math.cos(a) * (r + 16);
          const ly = c + Math.sin(a) * (r + 16);
          return (
            <g key={label}>
              <line x1={c} y1={c} x2={x} y2={y} stroke="#dbe4ff" strokeWidth="1" />
              <text x={lx} y={ly} fill="#5f6a83" fontSize="12" textAnchor="middle">
                {label}
              </text>
            </g>
          );
        })}
        <polygon points={averagePoly} fill="rgba(255,176,123,0.20)" stroke="#ff8f4d" strokeWidth="2" />
        <polygon points={valuePoly} fill="rgba(95,156,255,0.28)" stroke="#5f9cff" strokeWidth="2" />
      </svg>
    </div>
  );
}

function formatPercent(value) {
  if (value == null || Number.isNaN(Number(value))) return "--";
  return `${Number(value).toFixed(1)}%`;
}

function formatDecimal(value) {
  if (value == null || Number.isNaN(Number(value))) return "--";
  return Number(value).toFixed(3);
}

function buildPreviewItems(result) {
  if (!result) return [];

  const items = [];

  if (result.output_video_url) {
    items.push({
      key: "annotated-main",
      label: "\u6a19\u8a3b\u5f71\u7247",
      url: result.output_video_url,
    });
  }

  for (const item of result.results || []) {
    if (item.output_video_url) {
      items.push({
        key: `annotated-${item.video_id}`,
        label: `\u5f71\u7247 ${item.video_id} \u6a19\u8a3b\u7248`,
        url: item.output_video_url,
      });
    }
  }

  for (const item of result.highlight_results || []) {
    if (item.output_video_url) {
      items.push({
        key: `highlight-${item.child_code}-${item.video_id}`,
        label: `${item.child_code} \u7cbe\u5f69\u7247\u6bb5`,
        url: item.output_video_url,
      });
    }
  }

  return items;
}

function buildIngestSummary(result) {
  if (!result) return [];

  const isBatch = Number(result.video_count || 0) > 1;

  return [
    {
      key: "videos",
      label: isBatch ? "\u6279\u6b21\u5f71\u7247\u6578" : "\u8655\u7406\u5f71\u7247",
      value: isBatch ? Number(result.video_count || 0) : "\u55ae\u6b21\u5206\u6790",
    },
    {
      key: "children",
      label: "\u65b0\u589e\u5b69\u7ae5",
      value: Number(result.children_created || 0),
    },
    {
      key: "track",
      label: "\u5e73\u5747 Track Quality",
      value: formatDecimal(result.avg_track_quality),
    },
    {
      key: "identity",
      label: "\u5e73\u5747 Identity Confidence",
      value: formatDecimal(result.avg_identity_confidence),
    },
    {
      key: "highlights",
      label: "\u81ea\u52d5\u751f\u6210\u7cbe\u5f69\u7247\u6bb5",
      value: Number(result.highlights_generated || 0),
    },
  ];
}

function buildIngestQuickLinks(result) {
  if (!result) return [];

  const links = [];

  if (result.output_video_url) {
    links.push({
      key: "annotated-main-link",
      label: "\u958b\u555f\u6a19\u8a3b\u5f71\u7247",
      url: result.output_video_url,
    });
  }

  for (const item of result.highlight_results || []) {
    if (item.output_video_url) {
      links.push({
        key: `highlight-link-${item.child_code}-${item.video_id}`,
        label: `${item.child_code} \u7cbe\u5f69\u7247\u6bb5`,
        url: item.output_video_url,
      });
    }
  }

  return links;
}

function EvidencePanel({ score }) {
  const evidence = score?.evidence || {};
  const items = [
    ["score_confidence", "\u8a55\u5206\u53ef\u4fe1\u5ea6", formatPercent(evidence.score_confidence)],
    ["mean_detection_confidence", "\u5e73\u5747\u5075\u6e2c\u4fe1\u5fc3\u503c", formatDecimal(evidence.mean_detection_confidence)],
    ["continuity", "\u8ffd\u8e64\u9023\u7e8c\u6027", formatDecimal(evidence.continuity)],
    ["sample_adequacy", "\u6a23\u672c\u5145\u5206\u5ea6", formatDecimal(evidence.sample_adequacy)],
    ["mean_speed_px_s", "\u5e73\u5747\u79fb\u52d5\u901f\u5ea6", formatDecimal(evidence.mean_speed_px_s)],
    ["std_speed_px_s", "\u901f\u5ea6\u6ce2\u52d5", formatDecimal(evidence.std_speed_px_s)],
    ["low_motion_ratio", "\u4f4e\u52d5\u4f5c\u6bd4\u4f8b", formatDecimal(evidence.low_motion_ratio)],
    ["high_motion_ratio", "\u9ad8\u52d5\u4f5c\u6bd4\u4f8b", formatDecimal(evidence.high_motion_ratio)],
    ["direction_change_ratio", "\u65b9\u5411\u8b8a\u5316\u6bd4\u4f8b", formatDecimal(evidence.direction_change_ratio)],
    ["mean_area_change_ratio", "\u59ff\u614b\u8b8a\u5316\u6bd4\u4f8b", formatDecimal(evidence.mean_area_change_ratio)],
    ["adaptability_transition_count", "\u9069\u61c9\u8f49\u63db\u6b21\u6578", formatDecimal(evidence.adaptability_transition_count)],
    ["adaptability_adjustment_speed", "\u9069\u61c9\u8abf\u6574\u901f\u5ea6", formatDecimal(evidence.adaptability_adjustment_speed)],
    ["adaptability_post_transition_stability", "\u8f49\u63db\u5f8c\u7a69\u5b9a\u5ea6", formatDecimal(evidence.adaptability_post_transition_stability)],
    ["adaptability_state_consistency", "\u72c0\u614b\u4e00\u81f4\u6027", formatDecimal(evidence.adaptability_state_consistency)],
  ];

  return (
    <div className="evidence-grid">
      {items.map(([key, label, value]) => (
        <div className="metric-card" key={key}>
          <div className="metric-label">{label}</div>
          <div className="metric-value">{value}</div>
        </div>
      ))}
    </div>
  );
}

function App() {
  const today = localDate();
  const parentUrl = `${window.location.origin}/line`;
  const [ingestForm, setIngestForm] = useState({
    videoPath: "input_videos/2026-03-23.mp4",
    captureDate: today,
    detectorBackend: "yolo",
    frameStride: 8,
    outputVideo: true,
  });
  const [queryForm, setQueryForm] = useState({
    childCode: "",
    queryDate: today,
  });
  const [children, setChildren] = useState([]);
  const [methodSummary, setMethodSummary] = useState(null);
  const [ingestState, setIngestState] = useState({
    status: "idle",
    message: "\u7cfb\u7d71\u5df2\u5c31\u7dd2\uff0c\u9810\u8a2d\u4f7f\u7528 YOLO + ByteTrack\uff0c\u6309\u4e0b\u958b\u59cb\u5206\u6790\u5373\u53ef\u3002",
    startedAt: null,
    result: null,
  });
  const [ingestPreviewUrl, setIngestPreviewUrl] = useState("");
  const [queryState, setQueryState] = useState({
    title: "\u5c1a\u672a\u9078\u64c7\u5b69\u7ae5",
    score: null,
    classAverage: null,
    photos: [],
    highlight: null,
    error: "",
  });

  useEffect(() => {
    refreshChildren();
    refreshMethodSummary();
  }, []);

  useEffect(() => {
    if (ingestState.status !== "running" || !ingestState.startedAt) return;
    const t = setInterval(() => {
      const sec = Math.floor((Date.now() - ingestState.startedAt) / 1000);
      setIngestState((prev) => ({
        ...prev,
        message: `\u5f71\u7247\u5206\u6790\u9032\u884c\u4e2d\uff0c\u5df2\u57f7\u884c ${sec} \u79d2\u3002`,
      }));
    }, 1000);
    return () => clearInterval(t);
  }, [ingestState.status, ingestState.startedAt]);

  const scoreText = useMemo(() => {
    if (!queryState.score) return "\u76ee\u524d\u6c92\u6709\u8a55\u5206\u8cc7\u6599";
    const s = queryState.score;
    return `\u5c08\u6ce8\u5ea6 ${Number(s.focus || 0).toFixed(1)} | \u7a69\u5b9a\u529b ${Number(
      s.stability || 0,
    ).toFixed(1)} | \u4e92\u52d5 ${Number(s.interaction || 0).toFixed(1)} | \u6d3b\u52d5 ${Number(
      s.activity || 0,
    ).toFixed(1)} | \u9069\u61c9 ${Number(s.adaptability || 0).toFixed(1)}`;
  }, [queryState.score]);
  const ingestPreviewItems = useMemo(() => buildPreviewItems(ingestState.result), [ingestState.result]);
  const ingestSummaryItems = useMemo(() => buildIngestSummary(ingestState.result), [ingestState.result]);
  const ingestQuickLinks = useMemo(() => buildIngestQuickLinks(ingestState.result), [ingestState.result]);

  async function refreshChildren() {
    try {
      const rows = await api("/api/children");
      setChildren(rows);
    } catch (err) {
      setChildren([]);
      setIngestState((prev) => ({
        ...prev,
        status: "error",
        message: `\u8f09\u5165\u5b69\u7ae5\u540d\u55ae\u5931\u6557\uff1a${err.message}`,
      }));
    }
  }

  async function reconcileChildren() {
    setIngestState((prev) => ({
      ...prev,
      status: "running",
      message: "\u6b63\u5728\u91cd\u65b0\u6574\u4f75 ID \u4ee3\u78bc...",
    }));
    try {
      const result = await api("/api/children/reconcile", { method: "POST" });
      await refreshChildren();
      setIngestState((prev) => ({
        ...prev,
        status: "done",
        message:
          result.merged_count > 0
            ? `\u5df2\u5b8c\u6210 ID \u6574\u4f75\uff0c\u5171\u5408\u4f75 ${result.merged_count} \u7d44\uff0c\u76ee\u524d\u5269\u9918 ${result.remaining_children} \u4f4d\u5b69\u7ae5\u3002`
            : `\u5df2\u6aa2\u67e5 ID \u4ee3\u78bc\uff0c\u672a\u627e\u5230\u53ef\u5408\u4f75\u7684\u5c0d\u8c61\uff0c\u76ee\u524d\u5171 ${result.remaining_children} \u4f4d\u5b69\u7ae5\u3002`,
      }));
    } catch (err) {
      setIngestState((prev) => ({
        ...prev,
        status: "error",
        message: `\u91cd\u65b0\u6574\u4f75 ID \u5931\u6557\uff1a${err.message}`,
      }));
    }
  }

  async function refreshMethodSummary() {
    try {
      const summary = await api("/api/system/method");
      setMethodSummary(summary);
    } catch {
      setMethodSummary(null);
    }
  }

  async function submitIngest(e) {
    e.preventDefault();
    setIngestPreviewUrl("");
    setIngestState({
      status: "running",
      message: "\u5f71\u7247\u5206\u6790\u5df2\u958b\u59cb...",
      startedAt: Date.now(),
      result: null,
    });
    try {
      const videoPaths = ingestForm.videoPath
        .split(/\r?\n/)
        .map((item) => item.trim())
        .filter(Boolean);
      const payload = {
        video_path: videoPaths.length === 1 ? videoPaths[0] : null,
        video_paths: videoPaths,
        capture_date: ingestForm.captureDate,
        detector_backend: ingestForm.detectorBackend,
        frame_stride: Number(ingestForm.frameStride),
        output_video: Boolean(ingestForm.outputVideo),
      };
      const result = await api("/api/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const previews = buildPreviewItems(result);
      setIngestPreviewUrl(previews[0]?.url || "");
      setIngestState({
        status: "done",
        message:
          result.video_count && result.video_count > 1
            ? `\u6279\u6b21\u5f71\u7247\u5206\u6790\u5b8c\u6210\uff0c\u5171 ${result.video_count} \u652f\u5f71\u7247\u3002`
            : "\u5f71\u7247\u5206\u6790\u5b8c\u6210\u3002",
        startedAt: null,
        result,
      });
      await refreshChildren();
    } catch (err) {
      setIngestPreviewUrl("");
      setIngestState({
        status: "error",
        message: `\u5f71\u7247\u5206\u6790\u5931\u6557\uff1a${err.message}`,
        startedAt: null,
        result: null,
      });
    }
  }

  async function submitQuery(e) {
    e.preventDefault();
    await runChildQuery(queryForm.childCode, queryForm.queryDate);
  }

  async function runChildQuery(childCode, queryDate) {
    setQueryState({
      title: "\u8f09\u5165\u4e2d...",
      score: null,
      classAverage: null,
      photos: [],
      highlight: null,
      error: "",
    });
    try {
      const code = childCode.trim().toUpperCase();
      const child = await api(`/api/children/by-code/${code}`);
      const [scoreResult, classAverageResult, photosResult, highlightResult] = await Promise.allSettled([
        api(`/api/children/${child.id}/scores?score_date=${queryDate}`),
        api(`/api/scores/class-average?score_date=${queryDate}`),
        api(`/api/children/${child.id}/photos?score_date=${queryDate}`),
        api(`/api/children/${child.id}/highlight?score_date=${queryDate}`),
      ]);

      if (scoreResult.status !== "fulfilled") {
        throw scoreResult.reason;
      }
      if (photosResult.status !== "fulfilled") {
        throw photosResult.reason;
      }

      const score = scoreResult.value;
      const photos = photosResult.value;
      const classAverage = classAverageResult.status === "fulfilled" ? classAverageResult.value : null;
      const highlight = highlightResult.status === "fulfilled" ? highlightResult.value : null;
      const warning =
        classAverageResult.status === "rejected"
          ? `\u500b\u4eba\u8cc7\u6599\u5df2\u8f09\u5165\uff0c\u4f46\u5168\u73ed\u5e73\u5747\u53d6\u5f97\u5931\u6557\uff1a${classAverageResult.reason.message}`
          : "";

      setQueryState({
        title: `${child.code} (DB ID ${child.id})`,
        score,
        classAverage,
        photos,
        highlight,
        error: warning,
      });
    } catch (err) {
      setQueryState({
        title: "\u67e5\u8a62\u5931\u6557",
        score: null,
        classAverage: null,
        photos: [],
        highlight: null,
        error: err.message,
      });
    }
  }

  async function selectChildCode(code) {
    setQueryForm((prev) => ({ ...prev, childCode: code }));
    await runChildQuery(code, queryForm.queryDate);
  }

  return (
    <div className="shell">
      <header className="hero">
        <h1>{"\u5b69\u7ae5\u8ffd\u8e64\u8207\u89c0\u5bdf\u5e73\u53f0"}</h1>
        <p>{"\u63d0\u4f9b\u5f71\u7247\u5206\u6790\u3001\u5b69\u7ae5\u4ee3\u78bc\u67e5\u8a62\u3001\u6bcf\u65e5\u96f7\u9054\u8a55\u5206\uff0c\u4ee5\u53ca\u6a19\u8a3b\u5f71\u7247\u56de\u770b\u3002"}</p>
      </header>

      {methodSummary ? (
        <section className="card method-card">
          <div className="head-row">
            <h2>{"\u7cfb\u7d71\u65b9\u6cd5\u6458\u8981"}</h2>
            <span className="chip">{methodSummary.system_name}</span>
          </div>
          <div className="method-grid">
            <div className="metric-card">
              <div className="metric-label">{"\u5075\u6e2c\u6a21\u7d44"}</div>
              <div className="metric-value metric-text">{methodSummary.detector}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">{"\u8ffd\u8e64\u6a21\u7d44"}</div>
              <div className="metric-value metric-text">{methodSummary.tracker}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">{"\u8eab\u4efd\u62fc\u63a5"}</div>
              <div className="metric-value metric-text">{methodSummary.identity_model}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">{"\u8eab\u4efd\u53ef\u4fe1\u5ea6"}</div>
              <div className="metric-value metric-text">{methodSummary.identity_formula}</div>
            </div>
              <div className="metric-card">
                <div className="metric-label">{"\u5c08\u6ce8\u5ea6\u516c\u5f0f"}</div>
                <div className="metric-value metric-text">{methodSummary.focus_formula}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">{"\u7a69\u5b9a\u529b\u516c\u5f0f"}</div>
                <div className="metric-value metric-text">{methodSummary.stability_formula}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">{"\u4e92\u52d5\u7387\u516c\u5f0f"}</div>
                <div className="metric-value metric-text">{methodSummary.interaction_formula}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">{"\u6d3b\u52d5\u91cf\u516c\u5f0f"}</div>
                <div className="metric-value metric-text">{methodSummary.activity_formula}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">{"\u9069\u61c9\u529b\u516c\u5f0f"}</div>
                <div className="metric-value metric-text">{methodSummary.adaptability_formula}</div>
              </div>
              <div className="metric-card method-span">
                <div className="metric-label">{"\u8a55\u5206\u53ef\u4fe1\u5ea6\u516c\u5f0f"}</div>
                <div className="metric-value metric-text">{methodSummary.score_confidence_formula}</div>
              </div>
          </div>
        </section>
      ) : null}

      <section className="card line-bridge">
        <div>
          <h2>{"LINE \u5bb6\u9577\u5165\u53e3"}</h2>
          <p className="sub">{"\u63d0\u4f9b\u5bb6\u9577\u67e5\u8a62\u9801\u5165\u53e3\uff0c\u4e5f\u53ef\u642d\u914d\u4f60\u7684 LINE \u5b98\u65b9\u5e33\u865f ID \u4f7f\u7528\u3002"}</p>
          <div className="line-link">{"LINE \u5b98\u65b9\u5e33\u865f ID\uff1a@929vlblm"}</div>
          <a className="btn btn-ghost" href="/line" target="_blank" rel="noreferrer">
            {"\u958b\u555f\u5bb6\u9577\u67e5\u8a62\u9801"}
          </a>
          <div className="line-link">{`\u67e5\u8a62\u9801\u7db2\u5740\uff1a${parentUrl}`}</div>
        </div>
        <img className="qr-image" src="/api/line/qr" alt="parent lookup qr code" />
      </section>

      <div className="layout">
        <section className="card">
          <div className="head-row">
            <div>
              <h2>{"\u5f71\u7247\u5206\u6790"}</h2>
              <p className="sub">{"\u9810\u8a2d\u4f7f\u7528 YOLO + ByteTrack\u3002\u8acb\u5c07\u6e2c\u8a66\u5f71\u7247\u653e\u5728\u6839\u76ee\u9304 input_videos\uff0c\u8f38\u51fa\u7d50\u679c\u6703\u653e\u5728 output_videos\u3002"}</p>
            </div>
            <span className={ingestState.status === "error" ? "pill pill-error" : ingestState.status === "running" ? "pill pill-running" : "pill"}>
              {ingestState.status === "running"
                ? "\u5206\u6790\u4e2d"
                : ingestState.status === "done"
                  ? "\u5df2\u5b8c\u6210"
                  : ingestState.status === "error"
                    ? "\u767c\u751f\u932f\u8aa4"
                    : "\u5f85\u57f7\u884c"}
            </span>
          </div>
          <form className="form-grid" onSubmit={submitIngest}>
            <label className="field">
              {"\u5f71\u7247\u8def\u5f91\uff08\u53ef\u591a\u884c\uff09"}
              <textarea
                value={ingestForm.videoPath}
                onChange={(e) => setIngestForm((p) => ({ ...p, videoPath: e.target.value }))}
                rows={4}
                placeholder={"input_videos/2026-03-23.mp4\ninput_videos/2026-03-24.mp4"}
                required
              />
            </label>
            <label className="field">
              {"\u65e5\u671f"}
              <input
                type="date"
                value={ingestForm.captureDate}
                onChange={(e) => setIngestForm((p) => ({ ...p, captureDate: e.target.value }))}
                required
              />
            </label>
            <label className="field">
              {"\u5075\u6e2c\u65b9\u5f0f"}
              <select
                value={ingestForm.detectorBackend}
                onChange={(e) => setIngestForm((p) => ({ ...p, detectorBackend: e.target.value }))}
              >
                <option value="yolo">YOLO + ByteTrack</option>
                <option value="hog">OpenCV HOG {"\u5099\u63f4"}</option>
              </select>
            </label>
            <label className="field">
              {"\u62bd\u5e40\u9593\u9694"}
              <input
                type="number"
                min="1"
                max="120"
                value={ingestForm.frameStride}
                onChange={(e) => setIngestForm((p) => ({ ...p, frameStride: e.target.value }))}
                required
              />
            </label>
            <label className="field field-checkbox">
              {"\u8f38\u51fa\u6aa2\u67e5\u5f71\u7247"}
              <span className="checkbox-row">
                <input
                  type="checkbox"
                  checked={ingestForm.outputVideo}
                  onChange={(e) => setIngestForm((p) => ({ ...p, outputVideo: e.target.checked }))}
                />
                <span>{"\u8f38\u51fa\u5e36\u6709\u5b69\u7ae5\u7de8\u865f\u8207\u6846\u7dda\u7684\u6a19\u8a3b\u5f71\u7247\uff0c\u65b9\u4fbf\u4eba\u5de5\u6aa2\u67e5"}</span>
              </span>
            </label>
            <button type="submit" className="btn btn-main" disabled={ingestState.status === "running"}>
              {ingestState.status === "running" ? "\u5206\u6790\u4e2d..." : "\u958b\u59cb\u5206\u6790"}
            </button>
          </form>

          <div
            className={
              ingestState.status === "error"
                ? "status-box status-error"
                : ingestState.status === "running"
                  ? "status-box status-running"
                  : "status-box"
            }
          >
            {ingestState.message}
          </div>
          {ingestSummaryItems.length ? (
            <div className="result-section">
              <div className="section-heading">
                <h3>{"\u6279\u6b21\u6458\u8981"}</h3>
                <span className="section-note">{`\u9810\u89bd\u9805\u76ee ${ingestPreviewItems.length} \u500b`}</span>
              </div>
              <div className="summary-grid">
                {ingestSummaryItems.map((item) => (
                  <div className="metric-card" key={item.key}>
                    <div className="metric-label">{item.label}</div>
                    <div className="metric-value">{item.value}</div>
                  </div>
                ))}
              </div>
            </div>
          ) : null}
          {ingestQuickLinks.length ? (
            <div className="result-section">
              <div className="section-heading">
                <h3>{"\u5feb\u901f\u9023\u7d50"}</h3>
              </div>
              <div className="chip-wrap">
                {ingestQuickLinks.map((item) => (
                  <a key={item.key} className="chip chip-link" href={item.url} target="_blank" rel="noreferrer">
                    {item.label}
                  </a>
                ))}
              </div>
            </div>
          ) : null}
          {ingestPreviewItems.length ? (
            <div className="result-section">
              <div className="section-heading">
                <h3>{"\u9810\u89bd\u5207\u63db"}</h3>
                <span className="section-note">{"\u76f4\u63a5\u5728\u9801\u9762\u5167\u5207\u63db\u6a19\u8a3b\u5f71\u7247\u8207\u7cbe\u5f69\u7247\u6bb5"}</span>
              </div>
              <div className="chip-wrap">
                {ingestPreviewItems.map((item) => (
                  <button
                    key={item.key}
                    type="button"
                    className={ingestPreviewUrl === item.url ? "chip chip-button chip-active" : "chip chip-button"}
                    onClick={() => setIngestPreviewUrl(item.url)}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>
          ) : null}
          {ingestPreviewUrl ? (
            <div className="result-section preview-stack">
              <div className="section-heading">
                <h3>{"\u5206\u6790\u7d50\u679c\u9810\u89bd"}</h3>
              </div>
              <video
                controls
                className="result-preview"
                src={ingestPreviewUrl}
              />
            </div>
          ) : null}
          {ingestState.result ? (
            <details className="status-details">
              <summary>{"\u67e5\u770b\u539f\u59cb\u56de\u50b3\u8cc7\u6599"}</summary>
              <pre>{JSON.stringify(ingestState.result, null, 2)}</pre>
            </details>
          ) : null}
        </section>

        <section className="card">
          <div className="head-row">
            <h2>{"\u5b69\u7ae5\u67e5\u8a62"}</h2>
            <div className="inline-actions">
              <button type="button" className="btn btn-ghost" onClick={refreshChildren}>
                {"\u91cd\u65b0\u8f09\u5165\u4ee3\u78bc"}
              </button>
              <button type="button" className="btn btn-ghost" onClick={reconcileChildren}>
                {"\u91cd\u65b0\u6574\u4f75 ID"}
              </button>
            </div>
          </div>
          <form className="form-grid" onSubmit={submitQuery}>
            <label className="field">
              {"\u5b69\u7ae5\u4ee3\u78bc"}
              <input
                value={queryForm.childCode}
                onChange={(e) => setQueryForm((p) => ({ ...p, childCode: e.target.value }))}
                placeholder="C0001"
                required
              />
            </label>
            <label className="field">
              {"\u65e5\u671f"}
              <input
                type="date"
                value={queryForm.queryDate}
                onChange={(e) => setQueryForm((p) => ({ ...p, queryDate: e.target.value }))}
                required
              />
            </label>
            <button type="submit" className="btn btn-main">
              {"\u67e5\u8a62"}
            </button>
          </form>

          <div className="chip-wrap">
            {children.length === 0 ? (
              <span className="chip">{"\u76ee\u524d\u5c1a\u7121\u5b69\u7ae5\u4ee3\u78bc"}</span>
            ) : (
              children.map((child) => (
                <button
                  key={child.id}
                  type="button"
                  className={queryForm.childCode.trim().toUpperCase() === child.code ? "chip chip-button chip-active" : "chip chip-button"}
                  onClick={() => selectChildCode(child.code)}
                >
                  {child.code} (ID {child.id})
                </button>
              ))
            )}
          </div>

          <h3>{queryState.title}</h3>
          <Radar score={queryState.score || {}} averageScore={queryState.classAverage || {}} />
          <div className="scores">{queryState.error || scoreText}</div>
          {queryState.classAverage ? (
            <div className="compare-note">
              {`\u5168\u73ed\u5e73\u5747\uff08${queryState.classAverage.children_count} \u4eba\uff09 | \u5c08\u6ce8\u5ea6 ${Number(
                queryState.classAverage.focus || 0,
              ).toFixed(1)} | \u7a69\u5b9a\u529b ${Number(queryState.classAverage.stability || 0).toFixed(1)} | \u4e92\u52d5 ${Number(
                queryState.classAverage.interaction || 0,
              ).toFixed(1)} | \u6d3b\u52d5 ${Number(queryState.classAverage.activity || 0).toFixed(1)} | \u9069\u61c9 ${Number(
                queryState.classAverage.adaptability || 0,
              ).toFixed(1)}`}
            </div>
          ) : null}

          {queryState.score ? (
            <>
              <h3>{"\u8a55\u5206\u8b49\u64da"}</h3>
              <EvidencePanel score={queryState.score} />
            </>
          ) : null}

          <h3>{"\u7cbe\u5f69\u7247\u6bb5"}</h3>
          {queryState.highlight?.output_video_url ? (
            <>
              <div className="evidence-grid compact-grid">
                <div className="metric-card">
                  <div className="metric-label">{"\u7cbe\u5f69\u5206\u6578"}</div>
                  <div className="metric-value">{Number(queryState.highlight.highlight_score || 0).toFixed(2)}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">{"\u7247\u6bb5\u8d77\u9ede"}</div>
                  <div className="metric-value">{Number(queryState.highlight.clip_start_sec || 0).toFixed(1)}s</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">{"\u7247\u6bb5\u7d42\u9ede"}</div>
                  <div className="metric-value">{Number(queryState.highlight.clip_end_sec || 0).toFixed(1)}s</div>
                </div>
              </div>
              <video
                controls
                className="radar-panel"
                style={{ width: "100%", maxHeight: "420px", background: "#000", borderRadius: "16px" }}
                src={queryState.highlight.output_video_url}
              />
              <a className="btn btn-ghost result-link" href={queryState.highlight.output_video_url} target="_blank" rel="noreferrer">
                {"\u958b\u555f\u7cbe\u5f69\u7247\u6bb5"}
              </a>
            </>
          ) : (
            <div className="empty">{"\u9019\u4f4d\u5b69\u7ae5\u5728\u8a72\u65e5\u671f\u5c1a\u7121\u7cbe\u5f69\u7247\u6bb5\u8cc7\u6599\u3002"}</div>
          )}

          <h3>{"\u7167\u7247\u7d00\u9304"}</h3>
          {queryState.photos.length === 0 ? (
            <div className="empty">{"\u9019\u4f4d\u5b69\u7ae5\u5728\u8a72\u65e5\u671f\u5c1a\u7121\u7167\u7247\u8cc7\u6599\u3002"}</div>
          ) : (
            <div className="gallery">
              {queryState.photos
                .filter((p) => p.image_url)
                .slice(0, 200)
                .map((photo) => (
                  <div className="photo-item" key={photo.observation_id}>
                    <img src={photo.image_url} alt={`${queryForm.childCode} ${photo.timestamp_sec.toFixed(1)}s`} />
                  </div>
                ))}
            </div>
          )}
        </section>

      </div>
    </div>
  );
}

const root = ReactDOM.createRoot(document.getElementById("root"));
root.render(<App />);
