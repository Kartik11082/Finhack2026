import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const sectorImpact = [
  { sector: "Semiconductors", impact: 89 },
  { sector: "Software", impact: 77 },
  { sector: "Internet", impact: 74 },
  { sector: "Banks", impact: 66 },
  { sector: "Industrials", impact: 54 },
  { sector: "Defensives", impact: 46 },
];

const transmission = [
  { session: "Day 0", leaders: -4.9, secondWave: -2.0 },
  { session: "Day 1", leaders: -4.1, secondWave: -2.4 },
  { session: "Day 2", leaders: -3.2, secondWave: -2.1 },
  { session: "Day 3", leaders: -2.4, secondWave: -1.6 },
  { session: "Day 4", leaders: -1.7, secondWave: -0.9 },
];

const initialChartSize = { width: 280, height: 240 };

export default function SlideSpilloverStocks() {
  return (
    <article className="slide">
      <header>
        <h1 className="slide-title">Retest on the same earnings events</h1>
        <p className="slide-summary">
          Use the same training and test dates for both models. Include only inputs available at each prediction cutoff.
        </p>
      </header>

      <section aria-labelledby="spillover-scenario">
        <h2 className="section-title" id="spillover-scenario">Illustrative market spillover</h2>
        <p className="note">Example values show how a shock could spread through the market. The figures are separate from the model results.</p>

        <div className="illustration-grid">
          <section className="evidence-panel">
            <h3 className="section-title">Example moves by session</h3>
            <div className="chart-area">
              <ResponsiveContainer initialDimension={initialChartSize}>
                <LineChart data={transmission} margin={{ top: 8, right: 12, bottom: 4 }}>
                  <CartesianGrid stroke="var(--border, #dce5e2)" vertical={false} />
                  <XAxis dataKey="session" tickLine={false} interval={0} tick={{ fontSize: 12 }} />
                  <YAxis domain={[-5, 0]} width={30} tickLine={false} tick={{ fontSize: 12 }} />
                  <Legend />
                  <Tooltip />
                  <Line dataKey="leaders" name="Leading stocks" stroke="#136c61" strokeWidth={2.5} isAnimationActive={false} />
                  <Line dataKey="secondWave" name="Second wave" stroke="#46546a" strokeWidth={2.5} strokeDasharray="5 4" isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="evidence-panel">
            <h3 className="section-title">Example sector scores out of 100</h3>
            <div className="chart-area">
              <ResponsiveContainer initialDimension={initialChartSize}>
                <BarChart data={sectorImpact} layout="vertical" margin={{ top: 8, right: 20, bottom: 4 }}>
                  <CartesianGrid stroke="var(--border, #dce5e2)" horizontal={false} />
                  <XAxis type="number" domain={[0, 100]} tickLine={false} tick={{ fontSize: 12 }} />
                  <YAxis dataKey="sector" type="category" width={101} tickLine={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="impact" name="Example sector score" fill="#136c61" isAnimationActive={false}>
                    <LabelList dataKey="impact" position="right" fill="#17251f" fontSize={12} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        </div>
      </section>
    </article>
  );
}
