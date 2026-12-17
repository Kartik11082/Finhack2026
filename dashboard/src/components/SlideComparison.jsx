import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, XAxis, YAxis } from "recharts";
import { useData } from "../DataContext";

const metrics = [
  { key: "accuracy", label: "Accuracy" },
  { key: "f1", label: "F1 score" },
  { key: "auc", label: "ROC-AUC" },
];

const scaleTicks = [0, 0.25, 0.5, 0.75, 1];
const initialChartSize = { width: 270, height: 310 };
const number = new Intl.NumberFormat("en-US");

function percentage(value) {
  return (value * 100).toFixed(1) + "%";
}

function scoreRow(label, baseline, enhanced, format) {
  return {
    label,
    baseline: Number.isFinite(baseline) ? baseline : null,
    enhanced: Number.isFinite(enhanced) ? enhanced : null,
    baselineValue: Number.isFinite(baseline) ? format(baseline) : undefined,
    enhancedValue: Number.isFinite(enhanced) ? format(enhanced) : undefined,
  };
}

function sampleDescription(model) {
  if (!Number.isFinite(model?.n_rows) || !Number.isFinite(model?.n_tickers)) return null;
  return number.format(model.n_rows) + " events / " + number.format(model.n_tickers) + " stocks";
}

function GroupedScores({ scores, categoryWidth, formatAxis, unit }) {
  if (!scores.some(({ baseline, enhanced }) => baseline !== null || enhanced !== null)) {
    return <p className="note">No scores are available for this run.</p>;
  }

  return (
    <>
      <div className="results-chart" aria-hidden="true">
        <ResponsiveContainer initialDimension={initialChartSize}>
          <BarChart data={scores} layout="vertical" margin={{ top: 8, right: 48, bottom: 0 }} barGap={5} accessibilityLayer={false}>
            <CartesianGrid horizontal={false} stroke="var(--border)" />
            <XAxis type="number" domain={[0, 1]} ticks={scaleTicks} tickFormatter={formatAxis} tickLine={false} tick={{ fontSize: 11, fill: "var(--muted)" }} />
            <YAxis dataKey="label" type="category" width={categoryWidth} tickLine={false} axisLine={false} interval={0} tick={{ fontSize: 12, fill: "var(--ink)" }} />
            <Bar dataKey="baseline" fill="var(--series-baseline)" maxBarSize={26} radius={[0, 3, 3, 0]} isAnimationActive={false}>
              <LabelList dataKey="baselineValue" position="right" offset={6} fontSize={12} fill="var(--ink)" />
            </Bar>
            <Bar dataKey="enhanced" fill="var(--series-enhanced)" maxBarSize={26} radius={[0, 3, 3, 0]} isAnimationActive={false}>
              <LabelList dataKey="enhancedValue" position="right" offset={6} fontSize={12} fill="var(--ink)" />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <ul className="screen-reader-only">
        {scores.map(({ label, baselineValue, enhancedValue }) => (
          <li key={label}>{unit}{label}. Price only {baselineValue ?? "unavailable"}. Price + sentiment {enhancedValue ?? "unavailable"}.</li>
        ))}
      </ul>
      {scores.some(({ baseline, enhanced }) => baseline === null || enhanced === null) && (
        <p className="note">A missing bar means the score is unavailable.</p>
      )}
    </>
  );
}

function Direction({ value }) {
  if (value === 1) return <span className="prediction-direction rises">Rose</span>;
  if (value === 0) return <span className="prediction-direction">Flat or fell</span>;
  return "Unavailable";
}

export default function SlideComparison() {
  const { comparison, enhancedRows, foldResults } = useData();
  const { baseline, enhanced } = comparison;
  const averageScores = metrics.map(({ key, label }) => scoreRow(
    label, baseline?.[key], enhanced?.[key], key === "accuracy" ? percentage : (value) => value.toFixed(3),
  ));
  const splitScores = foldResults.map(({ fold, baseline_accuracy, enhanced_accuracy }) => (
    scoreRow(String(fold), baseline_accuracy, enhanced_accuracy, percentage)
  ));
  const mixedResults = averageScores.every(({ baseline, enhanced }) => baseline !== null && enhanced !== null)
    && enhanced.accuracy > baseline.accuracy && enhanced.f1 > baseline.f1 && enhanced.auc < baseline.auc;
  const predictionRows = enhancedRows
    .filter(({ predicted }) => predicted === 0 || predicted === 1)
    .slice(-15)
    .reverse();

  return (
    <article className="slide comparison-slide">
      <header>
        <h1 className="slide-title">
          {mixedResults ? "Accuracy and F1 rose. ROC-AUC dipped." : "How did the two models perform?"}
        </h1>
        <p className="slide-summary">The models used different earnings events and stocks, so the comparison can’t isolate the effect of sentiment.</p>
      </header>

      <div className="comparison-charts">
        <ul className="comparison-legend" aria-label="Models and dataset sizes">
          <li><strong>Price only</strong>{sampleDescription(baseline) && <span>{sampleDescription(baseline)}</span>}</li>
          <li><strong>Price + sentiment</strong>{sampleDescription(enhanced) && <span>{sampleDescription(enhanced)}</span>}</li>
        </ul>

        <div className="comparison-grid">
          <section aria-labelledby="average-scores">
            <h2 className="section-title" id="average-scores">Average test scores</h2>
            <GroupedScores scores={averageScores} categoryWidth={69} />
            <p className="note">F1 balances correct rise calls with how many rises the model catches. ROC-AUC measures how well scores rank rises above other moves.</p>
          </section>

          <section aria-labelledby="split-scores">
            <h2 className="section-title" id="split-scores">Accuracy by test split</h2>
            <GroupedScores scores={splitScores} categoryWidth={26} formatAxis={(value) => (value * 100) + "%"} unit="Split " />
            <p className="note">The two models’ splits can cover different dates.</p>
          </section>
        </div>
      </div>

      <section aria-labelledby="prediction-examples">
        <h2 className="section-title" id="prediction-examples">Actual and predicted moves</h2>
        <p className="note">These examples come from the sentiment model’s training data.</p>
        {predictionRows.length > 0 ? (
          <table className="data-table prediction-table" aria-labelledby="prediction-examples">
            <thead>
              <tr><th scope="col">Earnings date</th><th scope="col">Stock</th><th scope="col">Actual</th><th scope="col">Predicted</th></tr>
            </thead>
            <tbody>
              {predictionRows.map(({ ticker, earnings_date, label, predicted }) => (
                <tr key={ticker + "-" + earnings_date}>
                  <td>{earnings_date}</td>
                  <th scope="row">{ticker}</th>
                  <td><Direction value={label} /></td>
                  <td><Direction value={predicted} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="note">There are no saved predictions for this run.</p>
        )}
      </section>
    </article>
  );
}
