from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from app.config import Config
from app.ingest_service import ingest_to_artifacts
from app.rag import RAGEngine
from app.session_memory import get_history, append_turn, reset_session

cfg = Config()
ART_DIR = Path(cfg.artifacts_dir)

app = FastAPI(title="OpenAI RAG Wizard (Lightweight)")

_engine: Optional[RAGEngine] = None


def reset_engine():
    global _engine
    _engine = None


def get_engine() -> RAGEngine:
    global _engine
    if _engine is None:
        _engine = RAGEngine(str(ART_DIR))
    return _engine


class QueryBody(BaseModel):
    session_id: str
    query: str
    top_k: int | None = None


@app.get("/", response_class=HTMLResponse)
def home():
    # 3 bars: Upload -> Query -> Response
    html = """
<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>RAG Wizard</title>
<style>
  body { font-family: system-ui; margin: 30px; max-width: 980px; }
  .bar { padding:10px; margin-bottom:10px; border-radius:8px; font-weight:700; border:1px solid #ddd; }
  .active { background:#111; color:#fff; border-color:#111; }
  .done { background:#eaffea; border-color:#a6d8a6; }
  .section { margin-top:16px; padding:14px; border:1px solid #ddd; border-radius:10px; }
  textarea { width:100%; height:90px; padding:10px; border-radius:10px; border:1px solid #bbb; }
  input[type=file] { width:100%; padding:10px; border:1px solid #bbb; border-radius:10px; background:#fff; }
  button { margin-top:10px; padding:10px 14px; border-radius:10px; border:1px solid #111; background:#111; color:#fff; cursor:pointer; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  .mono { white-space:pre-wrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .muted { color:#666; margin-top:6px; }
</style>
</head>
<body>

<h2>OpenAI RAG Wizard</h2>
<div class="muted">Upload → Ask questions (with memory) → Get grounded response + sources</div>

<div id="bar1" class="bar active">1) Upload</div>
<div id="bar2" class="bar">2) Query</div>
<div id="bar3" class="bar">3) Response</div>

<div id="step1" class="section">
  <div><b>Upload documents (multiple) or a ZIP</b></div>
  <input id="files" type="file" multiple />
  <div class="muted">Supported: pdf, docx, pptx, xlsx/xlsm, csv, txt, md, zip</div>
  <button id="uploadBtn" onclick="upload()">Upload & Ingest</button>
  <div id="uploadStatus" class="mono muted"></div>
</div>

<div id="step2" class="section" style="display:none;">
  <div><b>Query</b></div>
  <textarea id="query" placeholder="Ask a question about the uploaded documents..."></textarea>
  <button id="askBtn" onclick="ask()">Ask</button>
  <button onclick="resetChat()" style="background:#fff;color:#111;">Reset Chat Memory</button>
</div>

<div id="step3" class="section" style="display:none;">
  <div><b>Response</b></div>
  <div id="response" class="mono"></div>
  <div style="margin-top:12px;"><b>Source</b></div>
  <div id="sources" class="mono muted"></div>
</div>

<script>
function setBar(n){
  for(let i=1;i<=3;i++){
    const el = document.getElementById("bar"+i);
    el.className = "bar";
    if(i<n) el.classList.add("done");
  }
  document.getElementById("bar"+n).classList.add("active");
}

// simple session id stored in browser so follow-ups work
function getSessionId(){
  let sid = localStorage.getItem("rag_session_id");
  if(!sid){
    sid = crypto.randomUUID();
    localStorage.setItem("rag_session_id", sid);
  }
  return sid;
}

async function upload(){
  const input = document.getElementById("files");
  if(!input.files || input.files.length === 0){
    alert("Please select one or more files (or a zip).");
    return;
  }

  const btn = document.getElementById("uploadBtn");
  btn.disabled = true;

  document.getElementById("uploadStatus").textContent = "Uploading & ingesting...";

  const form = new FormData();
  for(const f of input.files){
    form.append("files", f);
  }

  const res = await fetch("/upload", { method:"POST", body: form });
  const out = await res.json();

  if(out.error){
    document.getElementById("uploadStatus").textContent = out.error;
    btn.disabled = false;
    return;
  }

  document.getElementById("uploadStatus").textContent =
    `✅ Ingested\\nFiles: ${out.files_processed}\\nChunks: ${out.chunks_indexed}`;

  // move to query step
  document.getElementById("step2").style.display = "block";
  setBar(2);
  btn.disabled = false;
}

async function ask(){
  const q = document.getElementById("query").value.trim();
  if(!q){ alert("Enter a query."); return; }

  setBar(3);
  document.getElementById("step3").style.display = "block";
  document.getElementById("response").textContent = "...";
  document.getElementById("sources").textContent = "";

  const res = await fetch("/query", {
    method:"POST",
    headers:{ "Content-Type":"application/json" },
    body: JSON.stringify({
      session_id: getSessionId(),
      query: q
    })
  });

  const out = await res.json();

  if(out.error){
    document.getElementById("response").textContent = out.error;
    return;
  }

  document.getElementById("response").textContent = out.response || "";
  document.getElementById("sources").textContent = (out.sources || []).map(s => "• " + s).join("\\n");

  // keep the query box for follow-ups
  document.getElementById("query").value = "";
}

async function resetChat(){
  const sid = getSessionId();
  await fetch("/reset_session", {
    method:"POST",
    headers:{ "Content-Type":"application/json" },
    body: JSON.stringify({ session_id: sid })
  });
  alert("Chat memory cleared for this session.");
}

</script>

</body>
</html>
"""
    return HTMLResponse(html)


@app.post("/upload")
async def upload(files: List[UploadFile] = File(...)):
    """
    Accept multiple files OR a single zip.
    We write them into a temp folder and ingest that folder.
    """
    try:
        if not files:
            return {"error": "No files received."}

        tmp_dir = Path(tempfile.mkdtemp(prefix="rag_multi_upload_"))

        # Save all uploaded files to tmp folder
        for f in files:
            dst = tmp_dir / f.filename
            dst.write_bytes(await f.read())

        # If user uploaded exactly ONE file and it's a zip, ingest the zip directly
        # otherwise ingest the folder containing multiple files.
        if len(files) == 1 and (tmp_dir / files[0].filename).suffix.lower() == ".zip":
            status = ingest_to_artifacts(tmp_dir / files[0].filename, clean=True)
        else:
            status = ingest_to_artifacts(tmp_dir, clean=True)

        reset_engine()
        return JSONResponse(status)

    except Exception as e:
        return JSONResponse({"error": str(e)})


@app.post("/query")
def query(body: QueryBody):
    """
    Query with in-session memory:
    - we load last turns for this session_id
    - we add them into prompt via rag.py
    """
    try:
        if not (ART_DIR / "embeddings.npy").exists():
            return {"error": "Please upload and ingest documents first."}

        engine = get_engine()
        history = get_history(body.session_id)
        ans = engine.answer(query=body.query, top_k=body.top_k or cfg.default_top_k, history=history)

        # store memory (user + assistant)
        append_turn(body.session_id, "user", body.query)
        append_turn(body.session_id, "assistant", ans.response)

        return {"response": ans.response, "sources": ans.sources}

    except Exception as e:
        return {"error": str(e)}


class ResetBody(BaseModel):
    session_id: str


@app.post("/reset_session")
def reset_session_api(body: ResetBody):
    reset_session(body.session_id)
    return {"ok": True}