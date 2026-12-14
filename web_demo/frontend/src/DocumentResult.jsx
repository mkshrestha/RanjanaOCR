import React, { useState } from 'react';

export default function DocumentResult({ result, active }) {
  const [script, setScript] = useState('iast');
  const [selected, select] = useState(0);
  const [message, setMessage] = useState('');
  const [show, setShow] = useState(true);
  const [zoom, setZoom] = useState(false);
  if (!result.tokens) return <p className="section-hint" role="status">{active
    ? 'Finding lines and reading each word with the CRNN. A full page can take a minute or more.'
    : 'After recognition, select a word on the page to inspect its reading.'}</p>;
  const token = result.tokens[selected];
  const review = result.tokens.filter(t => t.review).length;
  const text = result[script];
  async function copy() {
    try { await navigator.clipboard.writeText(text); setMessage('Copied'); }
    catch { setMessage('Select the text to copy it manually.'); }
  }
  function inspect(i) {
    select(i);
    const el = document.getElementById('region-' + i);
    el?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  return <div className="document">
    <p className="section-hint">Page {result.page} of {result.pages} · {result.paragraphs} paragraphs · {result.lines} lines · {result.words} words</p>
    <div className="tools">
      <button className="copy" onClick={() => setShow(!show)}>{show ? 'Hide boxes' : 'Show boxes'}</button>
      <button className="copy" onClick={() => setZoom(!zoom)}>{zoom ? 'Fit page' : 'Zoom in'}</button>
      {review > 0 && <button className="copy" onClick={() => {
        setShow(true);
        const i = result.tokens.findIndex((t,i) => t.review && i > selected);
        inspect(i < 0 ? result.tokens.findIndex(t => t.review) : i);
      }}>Next flagged reading ({review})</button>}
    </div>
    <div className="sheet-scroll">
      <div className={'sheet' + (zoom ? ' zoom' : '')}>
        <img src={'data:image/jpeg;base64,' + result.preview} alt="Deskewed page" />
        {result.tokens.map((t,i) => {
          const [x,y,w,h] = t.box;
          return <button id={'region-'+i} key={i} hidden={!show} title={t.iast + ' · ' + t.devanagari}
            aria-label={'Line '+ t.line + ', '+ t.iast} aria-pressed={selected===i}
            className={'region'+(t.review?' review':'')} onClick={() => select(i)}
            style={{left:100*x/result.width+'%',top:100*y/result.height+'%',width:100*w/result.width+'%',height:100*h/result.height+'%'}} />;
        })}
      </div>
    </div>
    <div className="tools reading" aria-live="polite">
      <button className="secondary" disabled={!selected} onClick={()=>inspect(selected-1)} aria-label="Previous region">‹</button>
      <span>Line {token.line} · {selected+1}/{result.tokens.length}</span>
      <strong>{token.iast}</strong><strong lang="ne">{token.devanagari}</strong>
      {token.review_reason && <span className="review-note">{token.review_reason}</span>}
      <button className="secondary" disabled={selected===result.tokens.length-1} onClick={()=>inspect(selected+1)} aria-label="Next region">›</button>
    </div>
    <p className="results-note">Amber boxes flag uncertain readings or unusual leading marks. Check punctuation and spacing. This model cannot read digits.</p>
    <div className="crop-mode" role="group" aria-label="Transcript script">
      {['iast','devanagari'].map(s=><button key={s} aria-pressed={script===s} onClick={()=>{ setScript(s); setMessage(''); }}>{s==='iast'?'IAST':'Devanagari'}</button>)}
    </div>
    <div className="transcript" lang={script==='iast'?'sa-Latn':'ne'}>{text}</div>
    <div className="tools">
      <button className="secondary" onClick={copy}>Copy text</button>
      <a className="copy" href={'data:text/plain;charset=utf-8,'+encodeURIComponent(text)} download={'ranjana-page-'+result.page+'-'+script+'.txt'}>Download .txt</a>
      <span role="status">{message}</span>
    </div>
  </div>;
}
