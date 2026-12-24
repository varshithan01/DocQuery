import {useState,useEffect} from 'react';
import {createRoot} from 'react-dom/client';
import Dock from './Dock/Dock'; import Folder from './Folder/Folder';
import BlurText from './BlurText/BlurText'; import Aurora from './Aurora/Aurora';
import Card from './SpotlightCard/SpotlightCard';
import './app.css';
import girl from './img/girl.png';import heads from './img/heads.png';import pix from './img/pix.png';import kitty from './img/kitty.png';
const API={upload:'/ingest',ask:'/ask'};
const call=async(url,options)=>{
  const r=await fetch(url,options);
  let data={};
  try{data=await r.json()}catch{}
  if(!r.ok)throw new Error(data.detail||'The server returned an error.');
  return data;
};
const pics=[[girl,'Woman writing in a notebook'],[heads,'Tangled thoughts becoming clear'],[pix,'Pixel girl thinking'],[kitty,'Pixel cat']];
const Art=({i})=><img className={'art'+(i>1?' tile':'')} src={pics[i][0]} alt={pics[i][1]}/>;
const LINE='PDF PANIC? NOPE ✦ ASK YOUR NOTES ✦ RECEIPTS FOR EVERY ANSWER ✦ CRAM SMARTER ✦ '.repeat(6);
const still=matchMedia('(prefers-reduced-motion:reduce)').matches;
const Threads=()=><svg className="threads" viewBox="0 0 1200 800" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
{['M1300 40C900-60 560 130 760 250S1280 300 1100 470S700 520 640 660S900 860 1300 740','M-100 720C150 560 360 840 620 760S900 620 1300 800'].map((d,i)=><g key={i}>
<path d={d} id={'t'+i} className="band"/><text dominantBaseline="middle"><textPath href={'#t'+i}>{LINE}{!still&&<animate attributeName="startOffset" from={i?'-1600':'0'} to={i?'0':'-1600'} dur="30s" repeatCount="indefinite"/>}</textPath></text></g>)}</svg>;
const P=[['00100000100','#'],];
const CAT=['..........d...d','..........dbbbd','d.........bwbwb','d.........bbpbb','.d.bbbbbbbbbbb.','..bbdbbdbbbbb..','..bbbbbbbbbbb..'];
const C={d:'#4a2a17',b:'#a0622d',w:'#fff3d6',p:'#ff9d8a'};
const px=(x,y,f,w=1,h=1)=><rect key={x+'-'+y+f} x={x} y={y} width={w} height={h} fill={f}/>;
const Walker=()=><div className="walker" aria-hidden="true"><svg viewBox="0 0 15 10" shapeRendering="crispEdges">
{CAT.flatMap((r,y)=>[...r].map((c,x)=>C[c]&&px(x,y,C[c])))}
<g className="f1">{[2,5,9,12].map(x=>px(x,7,C.d,1,3))}</g><g className="f2">{[3,4,10,11].map(x=>px(x,7,C.d,1,2))}</g></svg></div>;

function App(){
  const [page,go]=useState('home'),[brown,setBrown]=useState(false),[file,setFile]=useState(),[id,setId]=useState(),
  [status,setStatus]=useState(''),[q,setQ]=useState(''),[res,setRes]=useState(),[busy,setBusy]=useState(false);
  useEffect(()=>{document.documentElement.dataset.theme=brown?'brown':''},[brown]);
  const upload=async()=>{if(!file)return setStatus('Choose a file first.');setBusy(true);setStatus('Reading your file');
    try{const d=new FormData();d.append('file',file);const r=await call(API.upload,{method:'POST',body:d});
      if(!r.document_id)throw Error('No document_id returned.');setId(r.document_id);setStatus('Ready: '+file.name)}
    catch(e){setStatus('Upload failed. '+e.message)}setBusy(false)};
  const ask=async e=>{e.preventDefault();if(!id||!q.trim()||busy)return;setBusy(true);setRes({answer:'Searching your file'});
    try{setRes(await call(API.ask,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,document_id:id})}))}
    catch(err){setRes({answer:'Could not get an answer. '+err.message})}setBusy(false)};
  const item=(key,icon,label)=>({icon,label,active:page===key,onClick:()=>go(key)});
  return <>
    <div className="bg"><Aurora colorStops={brown?['#4a2a1c','#b4532f','#2a1a12']:['#5a0a12','#e5383b','#2a0508']}/></div>
    <Threads/><Walker/>
    <main>
      {page==='home'&&<div className="view on">
        <div className="hero"><div className="copy"><BlurText text="Why worried? Grab your study friend!" className="blur" delay={120}/>
          <p>Hey, I'm DocQuery. Give me your notes and I'll help you find answers, with the passages they came from.</p>
          <Folder color={brown?'#b4532f':'#e5383b'} openOn="hover" size={0.85} items={[{title:'Read',description:'PDF, TXT, Markdown'},{title:'Ask',description:'Questions on your file'},{title:'Check',description:'See the sources'}]}/>
          <button onClick={()=>go('upload')}>Add your document</button></div><Art i={0}/></div></div>}
      {(page==='upload'||page==='ask')&&<div className="view on"><Art i={page==='upload'?2:1}/>
        {page==='upload'&&<>
        <Card className="card"><h2>Add a document</h2><div className="row">
          <input type="file" accept=".pdf,.txt,.md" aria-label="Document" onChange={e=>{setFile(e.target.files[0]);setId();setRes();setStatus('')}}/>
          <button disabled={busy} onClick={upload}>Upload and index</button></div><p role="status">{status||(file&&file.name)}</p>{id&&<button onClick={()=>go('ask')}>Ask about it</button>}</Card></>}
        {page==='ask'&&<>{!id&&<p>Upload a document first.</p>}
        <Card className="card"><h2>Ask me</h2><form className="row" onSubmit={ask}>
          <input value={q} onChange={e=>setQ(e.target.value)} placeholder="What are the main points?" aria-label="Question"/>
          <button disabled={!id||busy}>Ask</button></form>
          <div id="answer" aria-live="polite" className={busy?'busy':''}>{res?.answer}</div>
          {res?.citations?.map((c,i)=><details key={i}><summary>Source {i+1}: {c.filename}</summary>{c.text}</details>)}</Card></>}</div>}
      {page==='hacks'&&<div className="view on"><Art i={2}/><Card className="card"><h2>Study hacks</h2><ul><li>Ask full questions, not single words</li><li>Ask one thing at a time</li><li>Check the sources before you memorise an answer</li></ul></Card></div>}
      {page==='about'&&<div className="view on"><Art i={3}/><Card className="card"><h2>What I can do</h2><ul><li>Read PDF, TXT and Markdown up to 20 MB</li><li>Answer from the file you uploaded</li><li>Show the passages behind each answer</li><li>Tell you when I can't find something</li></ul></Card></div>}
    </main>
    <Dock items={[item('home','🏠','Home'),item('upload','📤','Upload'),item('ask','💬','Ask'),item('hacks','💡','Hacks'),item('about','🐱','About')]}/>
  </>
}
createRoot(document.getElementById('root')).render(<App/>);
