import DocumentResult from './DocumentResult';
import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

const modes = {
  character: { key: 'crnn', label: 'Character', sample: 'sample-ka.png' },
  word: { key: 'crnn_word', label: 'Word', sample: 'sample-sundara.png' },
  document: { key: 'crnn_word', label: 'Document' },
};
const formats = ['image/png', 'image/jpeg', 'image/webp'];

function Result({ name, result, configured, loading }) {
  const [copied, setCopied] = useState('');
  useEffect(() => setCopied(''), [result]);
  const ready = result?.status === 'ok';
  async function copy(field) {
    try {
      await navigator.clipboard.writeText(result[field]);
      setCopied(field);
    } catch {
      setCopied('error');
    }
  }

  return <tr>
    <th scope="row">
      <span className="model-name">{name}</span>
      <span className={configured === false ? 'status unavailable' : 'status'}>
        {loading && configured ? 'Recognizing' : configured === false ? 'Checkpoint needed' : ready ? 'Complete' : result?.status === 'error' ? 'Error' : configured ? 'Ready' : 'Checking'}
      </span>
      {result?.status === 'error' && <p className="error" role="status">{result.message}</p>}
    </th>
    <td>
      <span className="iast-value">{ready ? result.iast || 'No text recognized' : '?'}</span>
      {ready && result.iast && <button className="copy" onClick={() => copy('iast')}>Copy IAST</button>}
    </td>
    <td>
      <span className="devanagari" lang="ne">{ready ? result.devanagari || '?' : '?'}</span>
      {ready && result.devanagari && <button className="copy" onClick={() => copy('devanagari')}>Copy Devanagari</button>}
      <span className="sr-only" aria-live="polite">{copied === 'error' ? 'Could not copy' : copied ? 'Copied' : ''}</span>
    </td>
  </tr>;
}

function App() {
  const input = useRef();
  const [mode, setMode] = useState('character');
  const [autoFit, setAutoFit] = useState(true);
  const selected = modes[mode];
  const isDoc = mode === 'document';
  const [page,setPage] = useState(1);
  const accepted = isDoc ? [...formats,'application/pdf'] : formats;
  const [loadingSample, setLoadingSample] = useState(false);
  const [isSample, setIsSample] = useState(false);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [available, setAvailable] = useState({});
  const [results, setResults] = useState({});
  const [error, setError] = useState('');
  const [active, setActive] = useState(false);
  const [hover, setHover] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/models', { signal: controller.signal }).then(r => {
      if (!r.ok) throw new Error();
      return r.json();
    }).then(setAvailable).catch(e => {
      if (e.name !== 'AbortError') setError('The OCR server is unavailable. Start the local backend and reload.');
    });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!file) {
      setPreview('');
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function choose(next, sampleFile = false) {
    if (!next || active) return;
    if (!accepted.includes(next.type)) return setError(isDoc ? 'Choose a PDF or image.' : 'Choose a PNG, JPEG, or WebP image.');
    if (next.size > 10 * 1024 * 1024) return setError('Choose an image under 10 MB.');
    setPage(1);
    setFile(next);
    setIsSample(sampleFile);
    setResults({});
    setError('');
  }

  async function sample() {
    setLoadingSample(true);
    try {
      const r = await fetch('/' + selected.sample);
      if (!r.ok) throw new Error();
      choose(new File([await r.blob()], selected.sample, { type: 'image/png' }), true);
    } catch {
      setError('Could not load the sample image.');
    } finally {
      setLoadingSample(false);
    }
  }

  async function run() {
    if (!file || active) return;
    setActive(true);
    setError('');
    setResults({});
    try {
      const form = new FormData();
      form.append('image', file);
      const query = new URLSearchParams({ mode, auto_fit: String(autoFit) });
      const response = await fetch(isDoc ? '/api/document?page='+page : '/api/recognize?' + query, { method: 'POST', body: form });
      const result = await response.json();
      if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Could not recognize the image.');
      setResults(result);
    } catch (e) {
      setError(e.message === 'Failed to fetch' ? 'Could not reach the OCR server. Try again.' : e.message);
    } finally {
      setActive(false);
    }
  }

  return <main className="studio">
    <aside className="masthead">
      <div className="frame">
        <header className="title-block">
          <img className="brand-glyph" src="/ranjana-mark.png" alt="" />
          <h1>Ranjana<br />OCR</h1>
          <p>Read Ranjana in IAST and Devanagari.</p>
        </header>
        <figure className="specimen">
          <img src="/printed-sheet.jpeg" alt="Photograph of a printed grid of Ranjana characters from the project" />
          <figcaption>Printed character sheet</figcaption>
        </figure>
      </div>
    </aside>
    <div className="workspace">
      <section aria-labelledby="upload-heading" className="input-panel">
        <h2 id="upload-heading">{isDoc ? 'Input document' : 'Input image'}</h2>
        <div className="crop-mode" role="group" aria-label="Recognition mode">
          {Object.entries(modes).map(([id, option]) =>
            <button key={id} aria-pressed={mode === id} disabled={active || loadingSample}
              onClick={() => {
                if (mode === id) return;
                setMode(id);
                if (isSample || file?.type === 'application/pdf') setFile(null);
                setResults({});
                setError('');
              }}>{option.label}</button>
          )}
        </div>
        <p className="section-hint">{isDoc ? 'Choose a single-column page of typed Ranjana. Use a straight, clear scan or select a PDF page.' : mode === 'word'
          ? 'Upload one word at its original size. Keep all strokes and vowel marks visible.'
          : 'Upload a crop of one Ranjana character.'}</p>
        <input ref={input} type="file" accept={accepted.join(',')} className="sr-only" tabIndex={-1}
          aria-label="Upload Ranjana file" disabled={active} onChange={e => { choose(e.target.files[0]); e.target.value = ''; }} />
        <button className={'dropzone' + (hover ? ' hovered' : '')} disabled={active || loadingSample}
          onClick={() => input.current.click()} onDragOver={e => { e.preventDefault(); setHover(true); }}
          onDragLeave={() => setHover(false)}
          onDrop={e => { e.preventDefault(); setHover(false); choose(e.dataTransfer.files[0]); }}>
          {preview && file ? <>{file.type !== 'application/pdf' && <img src={preview} alt="Selected input" />}<span className="filename">{file.name}</span><span className="hint">Click to replace</span></>
            : <><strong>Choose or drop a file</strong><span className="hint">{isDoc && 'PDF, '}PNG, JPEG or WebP · up to 10 MB</span></>}
        </button>
        {isDoc && file?.type === 'application/pdf' && <label className="auto-fit">PDF page
          <input type="number" min="1" step="1" value={page} disabled={active} onChange={e=>{setPage(e.target.value);setResults({});setError('');}} />
        </label>}
        {isDoc && available.crnn_word===false && <p className="error">Word checkpoint required.</p>}
        {error && <p className="error" role="alert">{error}</p>}
        {mode === 'word' && <label className="auto-fit">
          <input type="checkbox" checked={autoFit} disabled={active} onChange={e => {
            setAutoFit(e.target.checked);
            setResults({});
          }} />
          Automatically adjust word size and margins
        </label>}
        <div className="actions">
          <button className="primary" onClick={run} disabled={!file || (isDoc && !(Number.isInteger(+page) && +page>0)) || active || loadingSample || !available[selected.key]}>{active ? 'Recognizing…' : 'Recognize'}</button>
          {!isDoc && <button className="secondary" disabled={active || loadingSample} onClick={sample}>Try a sample {mode}</button>}
        </div>
      </section>
      <section aria-labelledby="results-heading" className="results-panel" aria-busy={active}>
        <h2 id="results-heading">Recognition result</h2>
        {isDoc ? <DocumentResult key={results.tokens ? "done" : "ready"} result={results} active={active} /> : <table className="comparison">
          <thead><tr><th scope="col">Model</th><th scope="col">IAST</th><th scope="col">Devanagari</th></tr></thead>
          <tbody aria-live="polite"><Result key={mode} name={'CRNN · ' + selected.label} result={results[selected.key]} configured={available[selected.key]} loading={active} /></tbody>
        </table>}
        <p className="results-note">Devanagari is converted from the IAST prediction.</p>
      </section>
    </div>
  </main>;
}

createRoot(document.getElementById('root')).render(<App />);
