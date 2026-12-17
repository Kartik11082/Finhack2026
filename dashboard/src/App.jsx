import { useEffect, useState } from "react";
import { DataProvider } from "./DataContext";
import SlideResearchAssets from "./components/SlideResearchAssets";
import SlidePrologue from "./components/SlidePrologue";
import SlideBaseline from "./components/SlideBaseline";
import SlideSentiment from "./components/SlideSentiment";
import SlideComparison from "./components/SlideComparison";
import SlideSpilloverStocks from "./components/SlideSpilloverStocks";

const slides = [
  { label: "Question", Component: SlidePrologue },
  { label: "Workflow", Component: SlideResearchAssets },
  { label: "Price-only model", Component: SlideBaseline },
  { label: "Sentiment", Component: SlideSentiment },
  { label: "Results", Component: SlideComparison },
  { label: "Takeaway", Component: SlideSpilloverStocks },
];

function SlideDeck() {
  const [slide, setSlide] = useState(0);
  const { label, Component: ActiveSlide } = slides[slide];

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [slide]);

  useEffect(() => {
    function handleKeyDown(event) {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      if (document.querySelector("dialog[open]")) return;

      const target = event.target;
      if (target !== document.body && !(target instanceof Element && target.matches("#slide, button[data-deck-control]"))) return;

      const direction = event.key === "ArrowRight" ? 1 : -1;
      event.preventDefault();
      setSlide((current) => Math.max(0, Math.min(slides.length - 1, current + direction)));
    }

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  return (
    <>
      <a href="#slide" className="skip-link">Skip to slide</a>
      <header className="deck-header">
        <div className="deck-bar">
          <span className="deck-name">AI Hype Decoded</span>
          <nav className="chapter-nav" aria-label="Chapters">
            {slides.map(({ label: chapter }, index) => (
              <button
                key={chapter}
                type="button"
                data-deck-control
                aria-current={slide === index ? "step" : undefined}
                onClick={() => setSlide(index)}
              >
                {chapter}
              </button>
            ))}
          </nav>
          <label className="chapter-picker">
            <span className="screen-reader-only">Jump to chapter</span>
            <select value={slide} onChange={(event) => setSlide(Number(event.target.value))}>
              {slides.map(({ label: chapter }, index) => (
                <option key={chapter} value={index}>{chapter}</option>
              ))}
            </select>
          </label>
        </div>
      </header>

      <main id="slide" className="deck-container" tabIndex={-1}>
        <ActiveSlide />
      </main>

      <footer className="deck-footer">
        <nav className="deck-bar" aria-label="Slide controls">
          <button type="button" className="deck-button" data-deck-control disabled={slide === 0} onClick={() => setSlide(slide - 1)}>
            Previous
          </button>
          <p className="deck-position" role="status">
            <span className="screen-reader-only">{label} </span>
            <span>{slide + 1} of {slides.length}</span>
          </p>
          <button type="button" className="deck-button deck-button-primary" data-deck-control disabled={slide === slides.length - 1} onClick={() => setSlide(slide + 1)}>
            Next
          </button>
        </nav>
      </footer>
    </>
  );
}

export default function App() {
  return (
    <DataProvider>
      <SlideDeck />
    </DataProvider>
  );
}
