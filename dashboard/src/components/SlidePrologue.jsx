export default function SlidePrologue() {
  return (
    <article className="slide opening-slide">
      <header>
        <h1 className="slide-title">Can earnings language help predict stock moves?</h1>
        <p className="slide-summary">
          We compared market data alone with market data plus earnings-call transcripts and news headlines.
        </p>
      </header>
      <figure className="prediction-window">
        <figcaption>Five-trading-day window</figcaption>
        <div className="prediction-days">
          <div><span>Day 0</span><strong>Earnings</strong></div>
          <div><span>Day 5</span><strong>Did the stock rise?</strong></div>
        </div>
        <div className="prediction-line" aria-hidden="true">
          <span /><span /><span /><span /><span /><span />
        </div>
      </figure>
    </article>
  );
}
