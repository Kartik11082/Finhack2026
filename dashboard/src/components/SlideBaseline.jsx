import { useData } from "../DataContext";

const featureLabels = {
  market_return_7d: "7-day SPY return",
  momentum_7d: "7-day stock momentum",
  volume_spike: "3-day trading volume spike",
  volatility_7d: "7-day stock volatility",
};

const formatImportance = new Intl.NumberFormat("en-US", {
  style: "percent",
  maximumFractionDigits: 1,
});

export default function SlideBaseline() {
  const { fiBaseline } = useData();
  const features = fiBaseline
    .filter(({ importance }) => Number.isFinite(importance) && importance >= 0)
    .toSorted((a, b) => b.importance - a.importance);
  const axisMax = Math.max(0.1, Math.ceil((features[0]?.importance ?? 0) * 10) / 10);

  return (
    <article className="slide">
      <h1 className="slide-title">What the price-only model used</h1>

      <section className="evidence-panel signal-chart" aria-labelledby="feature-heading">
        <h2 className="section-title" id="feature-heading">Feature importance</h2>
        {features.length > 0 ? (
          <>
            <ol className="feature-rows">
              {features.map(({ feature, importance }) => (
                <li className="feature-row" key={feature}>
                  <div>
                    <strong>{featureLabels[feature] ?? feature.replaceAll("_", " ")}</strong>
                    <span>{formatImportance.format(importance)}</span>
                  </div>
                  <div className="feature-track" aria-hidden="true">
                    <span style={{ width: (importance / axisMax) * 100 + "%" }} />
                  </div>
                </li>
              ))}
            </ol>
            <div className="feature-axis" aria-hidden="true"><span>0%</span><span>{formatImportance.format(axisMax)}</span></div>
            <p className="note">Longer bars show which inputs the model relied on more. SPY tracks the S&P 500.</p>
          </>
        ) : (
          <p className="note">Feature importance is unavailable for this model run.</p>
        )}
      </section>
    </article>
  );
}
