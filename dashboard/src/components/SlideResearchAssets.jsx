import { useEffect, useRef, useState } from "react";
import marketScreenshot from "../assets/actualSentiment.png";
import spilloverDiagram from "../assets/FlowDiag.jpg";

const references = [
  {
    src: spilloverDiagram,
    title: "Market spillover diagram",
    alt: "Diagram tracing how war in Iran could affect energy, shipping, and insurance, then ripple through other industries and the economy.",
  },
  {
    src: marketScreenshot,
    title: "Market data and news screenshot",
    alt: "Market terminal showing an Exxon Mobil price chart alongside energy news headlines.",
  },
];

export default function SlideResearchAssets() {
  const [activeReference, setActiveReference] = useState(null);
  const dialogRef = useRef(null);
  const openButtonRef = useRef(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (activeReference && !dialog.open) {
      dialog.showModal();
    }
  }, [activeReference]);

  function openReference(event, reference) {
    openButtonRef.current = event.currentTarget;
    setActiveReference(reference);
  }

  function closeReference() {
    setActiveReference(null);
    openButtonRef.current?.focus();
  }

  return (
    <article className="slide">
      <h1 className="slide-title">How we tested the signal</h1>

      <ol className="workflow-steps">
        <li>
          <strong>Collect the data</strong>
          <p>Gather price and volume near earnings, call transcripts, and cached headlines for each stock.</p>
        </li>
        <li>
          <strong>Score the language</strong>
          <p>Use FinBERT to score the tone of calls and headlines.</p>
        </li>
        <li>
          <strong>Compare two models</strong>
          <p>Train both random forests on earlier events, then test them on later events.</p>
        </li>
      </ol>

      <section>
        <h2 className="section-title">Project references</h2>
        <div className="research-assets-grid">
          {references.map((reference) => (
            <button
              className="research-asset"
              type="button"
              key={reference.title}
              aria-haspopup="dialog"
              aria-label={`Expand ${reference.title.toLowerCase()}`}
              onClick={(event) => openReference(event, reference)}
            >
              <img src={reference.src} alt="" />
              <span>{reference.title}</span>
            </button>
          ))}
        </div>
      </section>

      {activeReference && (
        <dialog
          className="research-dialog"
          ref={dialogRef}
          aria-labelledby="research-reference-title"
          onClose={closeReference}
          onClick={(event) => {
            if (event.target === event.currentTarget) event.currentTarget.close();
          }}
        >
          <div className="research-dialog-header">
            <h2 className="section-title" id="research-reference-title">{activeReference.title}</h2>
            <form method="dialog">
              <button className="research-dialog-close" type="submit">Close</button>
            </form>
          </div>
          <img className="research-dialog-image" src={activeReference.src} alt={activeReference.alt} />
        </dialog>
      )}
    </article>
  );
}
