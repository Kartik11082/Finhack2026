import { useData } from "../DataContext";

export default function SlideSentiment() {
  const { enhancedRows } = useData();
  const totalsByTicker = new Map();

  for (const { ticker, transcript_sentiment: score } of enhancedRows) {
    if (!ticker || !Number.isFinite(score) || Math.abs(score) > 1) continue;

    const totals = totalsByTicker.get(ticker) ?? { sum: 0, count: 0 };
    totals.sum += score;
    totals.count += 1;
    totalsByTicker.set(ticker, totals);
  }

  const tickerScores = Array.from(totalsByTicker, ([ticker, { sum, count }]) => ({
    ticker,
    meanScore: sum / count,
  })).sort((a, b) => b.meanScore - a.meanScore);

  return (
    <article className="slide">
      <header>
        <h1 className="slide-title">What the text added</h1>
        <p className="slide-summary">The sentiment model added FinBERT scores from earnings calls and cached headlines to the market inputs.</p>
      </header>

      <section className="evidence-panel signal-chart" aria-labelledby="transcript-sentiment-title">
        <h2 className="section-title" id="transcript-sentiment-title">Average transcript sentiment by stock</h2>
        {tickerScores.length > 0 ? (
          <>
            <div className="sentiment-axis" aria-hidden="true">
              <span>−1</span>
              <span>0</span>
              <span>+1</span>
            </div>
            <ul className="sentiment-rows" role="list">
              {tickerScores.map(({ ticker, meanScore }) => (
                <li className="sentiment-row" key={ticker}>
                  <strong>{ticker}</strong>
                  <div className="sentiment-track" aria-hidden="true">
                    <div
                      className={`sentiment-bar${meanScore < 0 ? " negative" : ""}`}
                      style={{
                        "--start": `${50 + 50 * Math.min(0, meanScore)}%`,
                        "--extent": `${50 * Math.abs(meanScore)}%`,
                      }}
                    />
                  </div>
                  <span>{meanScore > 0 ? "+" : ""}{meanScore.toFixed(3)}</span>
                </li>
              ))}
            </ul>
            <p className="note">Scores run from −1 (negative tone) to +1 (positive tone). Recorded zeros can also mean a missing transcript.</p>
          </>
        ) : (
          <p className="note">No transcript scores are available for this run.</p>
        )}
      </section>
    </article>
  );
}
