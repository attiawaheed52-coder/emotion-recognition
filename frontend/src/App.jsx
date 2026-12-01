import { useState } from 'react';
import './App.css';

const API_URL = `${import.meta.env.VITE_API_URL || 'http://localhost:8000'}/predict`;

// Angle on the wheel follows the order below (60 degrees apart)
const EMOTIONS = [
  { name: 'joy', color: '#F2A900' },
  { name: 'love', color: '#E5588A' },
  { name: 'surprise', color: '#1FA89B' },
  { name: 'fear', color: '#7A57B5' },
  { name: 'sadness', color: '#3D6FB6' },
  { name: 'anger', color: '#D63A3A' },
];

const EXAMPLES = [
  'I finally got the job offer, I cannot stop smiling',
  'I miss home so much tonight',
  'Why would you break my things and not say sorry',
];

const PETAL = 'M150 150 C125 115 128 75 150 50 C172 75 175 115 150 150Z';

export default function App() {
  const [text, setText] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const analyze = async (value = text) => {
    if (!value.trim()) return;
    setLoading(true);
    setError('');
    try {
      const res = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: value }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || 'The server returned an error.');
      }
      setResult(await res.json());
    } catch (err) {
      setError(err instanceof TypeError
        ? 'Cannot reach the model. Start the API with: uvicorn app:app --reload'
        : err.message);
    } finally {
      setLoading(false);
    }
  };

  const useExample = (example) => {
    setText(example);
    analyze(example);
  };

  const main = EMOTIONS.find((e) => e.name === result?.emotion);

  return (
    <div className="page" style={main ? { '--aura': main.color } : undefined}>
      <header className="site-header"><span className="project-name">Emotion Recognition System</span><span className="author-name">By Your Name</span></header>
      <main className="layout">
        <section className="write">
          <h1>How does this sentence feel?</h1>
          <label htmlFor="entry" className="sr-only">Your sentence</label>
          <textarea
            id="entry"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && (e.ctrlKey || e.metaKey) && analyze()}
            placeholder="Write a sentence in English, like you would send it to a friend."
            rows={6}
          />
          <div className="actions">
            <button onClick={() => analyze()} disabled={loading || !text.trim()}>
              {loading ? 'Reading…' : 'Read the emotion'}
            </button>
            <span className="hint">Ctrl + Enter also works</span>
          </div>
          <div className="examples">
            {EXAMPLES.map((ex) => (
              <button key={ex} className="chip" onClick={() => useExample(ex)}>{ex}</button>
            ))}
          </div>
          {error && <p className="error" role="alert">{error}</p>}
        </section>

        <section className="bloom" aria-live="polite">
          <svg viewBox="0 0 300 300" role="img" aria-label="Emotion wheel showing the score for each emotion">
            {EMOTIONS.map((e, i) => {
              const score = result?.scores?.[e.name] ?? 0;
              const angle = i * 60;
              const rad = (angle * Math.PI) / 180;
              return (
                <g key={e.name}>
                  <path
                    d={PETAL}
                    fill={e.color}
                    className="petal"
                    style={{ transform: `rotate(${angle}deg) scale(${0.18 + score * 0.82})`, opacity: result ? 0.35 + score * 0.65 : 0.25 }}
                  />
                  <text
                    x={150 + Math.sin(rad) * 130}
                    y={150 - Math.cos(rad) * 130}
                    textAnchor="middle"
                    dominantBaseline="central"
                    className={e.name === result?.emotion ? 'label on' : 'label'}
                  >
                    {e.name}{result ? ` ${Math.round(score * 100)}%` : ''}
                  </text>
                </g>
              );
            })}
            <circle cx="150" cy="150" r="5" fill="#1F1B3A" />
          </svg>

          <div className="verdict">
            {result ? (
              <>
                <p className="word">{result.emotion}</p>
                <p className="sure">{Math.round(result.confidence * 100)}% sure</p>
              </>
            ) : (
              <p className="sure">Your result will bloom here.</p>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

