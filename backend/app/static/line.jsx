const { useMemo, useState } = React;

function todayDate() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

async function apiFetch(path, options = {}) {
  const res = await fetch(path, options);
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text || `HTTP ${res.status}` };
  }
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function MiniRadar({ score, averageScore }) {
  const labels = ["\u5c08\u6ce8", "\u7a69\u5b9a", "\u4e92\u52d5", "\u6d3b\u52d5", "\u9069\u61c9"];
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

  const size = 260;
  const c = size / 2;
  const r = 90;

  const poly = values
    .map((v, i) => {
      const a = -Math.PI / 2 + (i * Math.PI * 2) / values.length;
      const x = c + Math.cos(a) * r * (v / 100);
      const y = c + Math.sin(a) * r * (v / 100);
      return `${x},${y}`;
    })
    .join(" ");
  const averagePoly = averageValues
    .map((v, i) => {
      const a = -Math.PI / 2 + (i * Math.PI * 2) / values.length;
      const x = c + Math.cos(a) * r * (v / 100);
      const y = c + Math.sin(a) * r * (v / 100);
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <div>
      <div className="radar-legend">
        <span className="legend-item"><span className="legend-dot legend-self"></span>{"\u5b69\u5b50\u5206\u6578"}</span>
        <span className="legend-item"><span className="legend-dot legend-class"></span>{"\u5168\u73ed\u5e73\u5747"}</span>
      </div>
      <svg viewBox={`0 0 ${size} ${size}`} className="line-radar">
        {[20, 40, 60, 80, 100].map((ring) => {
          const ringPoints = values
            .map((_, i) => {
              const a = -Math.PI / 2 + (i * Math.PI * 2) / values.length;
              const x = c + Math.cos(a) * r * (ring / 100);
              const y = c + Math.sin(a) * r * (ring / 100);
              return `${x},${y}`;
            })
            .join(" ");
          return <polygon key={ring} points={ringPoints} fill="none" stroke="#dbe4ff" strokeWidth="1" />;
        })}
        {labels.map((label, i) => {
          const a = -Math.PI / 2 + (i * Math.PI * 2) / labels.length;
          const x = c + Math.cos(a) * r;
          const y = c + Math.sin(a) * r;
          const lx = c + Math.cos(a) * (r + 14);
          const ly = c + Math.sin(a) * (r + 14);
          return (
            <g key={label}>
              <line x1={c} y1={c} x2={x} y2={y} stroke="#dbe4ff" strokeWidth="1" />
              <text x={lx} y={ly} fill="#5f6a83" fontSize="11" textAnchor="middle">
                {label}
              </text>
            </g>
          );
        })}
        <polygon points={averagePoly} fill="rgba(255,176,123,0.20)" stroke="#ff8f4d" strokeWidth="2" />
        <polygon points={poly} fill="rgba(95,156,255,0.30)" stroke="#5f9cff" strokeWidth="2" />
      </svg>
    </div>
  );
}

function ParentApp() {
  const [form, setForm] = useState({ code: "", date: todayDate() });
  const [state, setState] = useState({
    title: "\u8acb\u8f38\u5165\u5b69\u7ae5\u4ee3\u78bc",
    error: "",
    score: null,
    classAverage: null,
    photos: [],
  });

  const scoreText = useMemo(() => {
    if (!state.score) return "";
    const s = state.score;
    return `\u5c08\u6ce8\u5ea6 ${Number(s.focus || 0).toFixed(1)} / \u7a69\u5b9a\u529b ${Number(
      s.stability || 0,
    ).toFixed(1)} / \u4e92\u52d5 ${Number(s.interaction || 0).toFixed(1)} / \u6d3b\u52d5 ${Number(
      s.activity || 0,
    ).toFixed(1)} / \u9069\u61c9 ${Number(s.adaptability || 0).toFixed(1)}`;
  }, [state.score]);

  async function onSubmit(e) {
    e.preventDefault();
    setState({ title: "\u8f09\u5165\u4e2d...", error: "", score: null, classAverage: null, photos: [] });
    try {
      const code = form.code.trim().toUpperCase();
      const child = await apiFetch(`/api/children/by-code/${code}`);
      const [scoreResult, classAverageResult, photosResult] = await Promise.allSettled([
        apiFetch(`/api/children/${child.id}/scores?score_date=${form.date}`),
        apiFetch(`/api/scores/class-average?score_date=${form.date}`),
        apiFetch(`/api/children/${child.id}/photos?score_date=${form.date}`),
      ]);

      if (scoreResult.status !== "fulfilled") {
        throw scoreResult.reason;
      }
      if (photosResult.status !== "fulfilled") {
        throw photosResult.reason;
      }

      const classAverage = classAverageResult.status === "fulfilled" ? classAverageResult.value : null;
      const warning =
        classAverageResult.status === "rejected"
          ? `\u5df2\u53d6\u5f97\u5b69\u5b50\u500b\u4eba\u8cc7\u6599\uff0c\u4f46\u5168\u73ed\u5e73\u5747\u53d6\u5f97\u5931\u6557\uff1a${classAverageResult.reason.message}`
          : "";
      setState({
        title: `${child.code}`,
        error: warning,
        score: scoreResult.value,
        classAverage,
        photos: photosResult.value.filter((p) => p.image_url).slice(0, 60),
      });
    } catch (err) {
      setState({ title: "\u67e5\u7121\u8cc7\u6599", error: err.message, score: null, classAverage: null, photos: [] });
    }
  }

  return (
    <div className="line-shell">
      <div className="line-card">
        <h1>{"\u5bb6\u9577\u67e5\u8a62\u9801\u9762"}</h1>
        <p className="line-sub">{"\u8f38\u5165\u5b69\u5b50\u7684\u4ee3\u78bc\u5f8c\uff0c\u53ef\u4ee5\u67e5\u770b\u7576\u65e5\u96f7\u9054\u5716\u3001\u5168\u73ed\u5e73\u5747\u5c0d\u6bd4\u8207\u7167\u7247\u7d00\u9304\u3002"}</p>
        <p className="line-sub">{"LINE \u5b98\u65b9\u5e33\u865f ID\uff1a@929vlblm"}</p>

        <form onSubmit={onSubmit} className="line-form">
          <label className="field">
            {"\u5b69\u7ae5\u4ee3\u78bc"}
            <input
              value={form.code}
              onChange={(e) => setForm((p) => ({ ...p, code: e.target.value }))}
              placeholder="C0001"
              required
            />
          </label>
          <label className="field">
            {"\u65e5\u671f"}
            <input type="date" value={form.date} onChange={(e) => setForm((p) => ({ ...p, date: e.target.value }))} required />
          </label>
          <button className="btn btn-main" type="submit">{"\u67e5\u770b\u5831\u544a"}</button>
        </form>

        <h2>{state.title}</h2>
        {state.error ? <div className="status-box status-error">{state.error}</div> : null}
        <MiniRadar score={state.score || {}} averageScore={state.classAverage || {}} />
        {scoreText ? <div className="scores">{scoreText}</div> : null}
        {state.classAverage ? (
          <div className="compare-note">
            {`\u5168\u73ed\u5e73\u5747\uff08${state.classAverage.children_count} \u4eba\uff09 | \u5c08\u6ce8\u5ea6 ${Number(
              state.classAverage.focus || 0,
            ).toFixed(1)} / \u7a69\u5b9a\u529b ${Number(state.classAverage.stability || 0).toFixed(1)} / \u4e92\u52d5 ${Number(
              state.classAverage.interaction || 0,
            ).toFixed(1)} / \u6d3b\u52d5 ${Number(state.classAverage.activity || 0).toFixed(1)} / \u9069\u61c9 ${Number(
              state.classAverage.adaptability || 0,
            ).toFixed(1)}`}
          </div>
        ) : null}

        {state.photos.length === 0 ? (
          <div className="empty">{"\u76ee\u524d\u9084\u6c92\u6709\u7167\u7247\u8cc7\u6599\u3002"}</div>
        ) : (
          <div className="gallery line-gallery">
            {state.photos.map((p) => (
              <div className="photo-item" key={p.observation_id}>
                <img src={p.image_url} alt={`${state.title}-${p.timestamp_sec}`} />
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

const root = ReactDOM.createRoot(document.getElementById("line-root"));
root.render(<ParentApp />);
