import React, { useEffect, useMemo, useRef, useState } from "react";

const API_ROOT = "/api/geoai";

export default function GeoAI({ viewerContext = {}, captureVisualContext }) {
  const [open, setOpen] = useState(false);
  const [message, setMessage] = useState("");
  const [messages, setMessages] = useState([]);
  const [history, setHistory] = useState([]);
  const [model, setModel] = useState("qwen3-vl:32b-instruct");
  const [health, setHealth] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [customTools, setCustomTools] = useState([]);
  const [selectedToolId, setSelectedToolId] = useState("");
  const [toolBusy, setToolBusy] = useState(false);
  const [libraryModal, setLibraryModal] = useState(false);
  const [libraries, setLibraries] = useState([]);
  const [requestedLibraries, setRequestedLibraries] = useState([]);
  const [pendingLibraryPrompt, setPendingLibraryPrompt] = useState("");
  const [libraryBusy, setLibraryBusy] = useState(false);
  const [libraryMessage, setLibraryMessage] = useState("");
  const libraryUploadRef = useRef(null);
  const scrollRef = useRef(null);

  const contextText = useMemo(() => {
    const compact = {
      active_raster: viewerContext.activeRaster || null,
      container: viewerContext.container || null,
      raster_metadata: viewerContext.rasterInfo || null,
      selected_roi_statistics: viewerContext.roiAnalysis || null,
      selected_pixel_sample: viewerContext.pixelSample || null,
      selected_band: viewerContext.selectedBand || null,
      view_mode: viewerContext.viewMode || null,
    };
    try { return JSON.stringify(compact, null, 2).slice(0, 20000); }
    catch { return "Current viewer context is unavailable."; }
  }, [viewerContext]);

  // Attach a viewport image only when the user's wording asks for visual interpretation.
  const needsVisualInput = (prompt) => {
    const text = String(prompt || "").toLowerCase();
    const visualIntent = /\b(what (?:is|can you see|does .* show)|describe|identify|detect|recognize|classify|look at|visually|visible|shown|appears|appearance|image|picture|screenshot|scene|object|feature|pattern|land.?cover|water body|river|lake|road|building|cloud|vegetation|forest|crop|urban area|settlement)\b/i;
    const explicitNoImage = /\b(without (?:looking at )?(?:the )?(?:image|picture)|text only|do not use (?:the )?(?:image|picture))\b/i;
    return visualIntent.test(text) && !explicitNoImage.test(text);
  };

  const checkHealth = async () => {
    try {
      const response = await fetch(`${API_ROOT}/health`);
      const data = await response.json();
      setHealth(data);
      if (data.model) setModel(data.model);
    } catch {
      setHealth({ ollama_reachable: false, ollama_error: "GeoAI backend is not responding." });
    }
  };

  const loadCustomTools = async () => {
    try {
      const response = await fetch(`${API_ROOT}/tools`);
      const data = await response.json();
      if (response.ok) { setCustomTools(data.tools || []); setSelectedToolId(current => current || data.tools?.[0]?.id || ""); }
    } catch { /* Custom tools remain unavailable until the API reconnects. */ }
  };

  useEffect(() => {
    loadCustomTools();
    let alive = true;
    Promise.all([fetch(`${API_ROOT}/config`), fetch(`${API_ROOT}/health`)])
      .then(async ([configResponse, healthResponse]) => {
        const [config, nextHealth] = await Promise.all([configResponse.json(), healthResponse.json()]);
        if (!alive) return;
        if (config.model) setModel(config.model);
        setHealth(nextHealth);
      })
      .catch(() => { if (alive) setHealth({ ollama_reachable: false, ollama_error: "GeoAI backend is not responding." }); });
    return () => { alive = false; };
  }, []);

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [messages, busy]);

  const send = async (event) => {
    event?.preventDefault();
    const prompt = message.trim();
    if (!prompt || busy) return;
    const displayPrompt = prompt;
    setMessages(current => [...current, { role: "user", content: displayPrompt }, { role: "assistant", content: "GeoAI is thinking…", pending: true }]);
    setMessage(""); setError(""); setBusy(true);
    try {
      const asksForTool = /\b(create|build|make|add|generate|develop|need|want)\b/i.test(prompt) && /\b(tool|function|calculator|analyser|analyzer|analysis feature)\b/i.test(prompt);
      if (asksForTool) {
        const response = await fetch(`${API_ROOT}/tools/generate`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ request: prompt, context: JSON.parse(contextText) }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || `Tool generation failed (${response.status}).`);
        if (data.needs_libraries?.length) {
          setRequestedLibraries(data.needs_libraries);
          setPendingLibraryPrompt(prompt);
          setLibraryMessage(data.reason || "GeoAI needs an additional approved library.");
          setLibraryModal(true);
          const libsResponse = await fetch(`${API_ROOT}/libraries`);
          const libsData = await libsResponse.json();
          if (libsResponse.ok) setLibraries(libsData.libraries || []);
          setMessages(current => current.map((item, index) => index === current.length - 1
            ? { role: "assistant", content: `This function needs ${data.needs_libraries.join(", ")}. Approve the library in the dependency window, then send the request again.`, meta: "Waiting for explicit library approval" }
            : item));
        } else if (data.existing && data.tool?.id) {
          setSelectedToolId(data.tool.id);
          setMessages(current => current.map((item, index) => index === current.length - 1
            ? { role: "assistant", content: `The existing custom tool **${data.tool.name}** appears to cover this request. I've selected it in the Custom Tools dropdown.`, meta: "Existing tool reused · no duplicate created" }
            : item));
        } else {
          setMessages(current => current.map((item, index) => index === current.length - 1
            ? { role: "assistant", content: `I generated **${data.name}**. Review the Python code below. Save it to make it available in Custom Tools.`, draft: data, meta: "Python generated · validation passed · not saved yet" }
            : item));
        }
      } else {
        const attachVisual = needsVisualInput(prompt);
        let image = null;
        if (attachVisual) {
          if (typeof captureVisualContext !== "function") throw new Error("Visual capture is unavailable. Check that the raster viewer is open.");
          image = await captureVisualContext();
          if (!image) throw new Error("Could not capture the visible raster viewport. Make sure the image is loaded.");
        }
        const response = await fetch(`${API_ROOT}/chat`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: prompt, history, context: contextText, image }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || `GeoAI request failed (${response.status}).`);
        setMessages(current => current.map((item, index) => index === current.length - 1
          ? { role: "assistant", content: data.answer, meta: `${data.provider} · ${data.model}${data.visual_input ? " · viewport image attached" : " · text only"}` }
          : item));
        setHistory(current => [...current, { role: "user", content: displayPrompt }, { role: "assistant", content: data.answer }].slice(-40));
      }
    } catch (sendError) {
      setMessages(current => current.map((item, index) => index === current.length - 1
        ? { role: "assistant", content: sendError.message, isError: true }
        : item));
      setError(sendError.message);
    } finally {
      setBusy(false);
      checkHealth();
    }
  };

  const saveGeneratedTool = async (draft, messageIndex) => {
    setToolBusy(true); setError("");
    try {
      const response = await fetch(`${API_ROOT}/tools`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(draft) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not save custom tool.");
      setCustomTools(data.tools || []); setSelectedToolId(data.tool.id);
      setMessages(current => current.map((item, index) => index === messageIndex ? { ...item, content: `Saved **${data.tool.name}**. It is now available in the Custom Tools dropdown.`, draft: null, meta: "Saved persistently in storage/custom_tools" } : item));
    } catch (saveError) { setError(saveError.message); }
    finally { setToolBusy(false); }
  };

  const runSelectedTool = async () => {
    if (!selectedToolId || toolBusy) return;
    setToolBusy(true); setError("");
    const tool = customTools.find(item => item.id === selectedToolId);
    try {
      const response = await fetch(`${API_ROOT}/tools/${selectedToolId}/run`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ context: JSON.parse(contextText), params: {} }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Custom tool execution failed.");
      setMessages(current => [...current, { role: "assistant", content: `${tool?.name || data.name} result:\n${JSON.stringify(data.result, null, 2)}`, meta: "Custom Python tool executed against current viewer context" }]);
    } catch (runError) { setError(runError.message); }
    finally { setToolBusy(false); }
  };

  const deleteSelectedTool = async () => {
    if (!selectedToolId || toolBusy) return;
    const tool = customTools.find(item => item.id === selectedToolId);
    if (!window.confirm(`Delete custom tool \"${tool?.name || "this tool"}\"?`)) return;
    setToolBusy(true);
    try {
      const response = await fetch(`${API_ROOT}/tools/${selectedToolId}`, { method: "DELETE" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not delete custom tool.");
      const remaining = customTools.filter(item => item.id !== selectedToolId);
      setCustomTools(remaining); setSelectedToolId(remaining[0]?.id || "");
    } catch (deleteError) { setError(deleteError.message); }
    finally { setToolBusy(false); }
  };

  const openLibraryManager = async () => {
    setLibraryMessage(""); setRequestedLibraries([]); setLibraryModal(true);
    try { const response = await fetch(`${API_ROOT}/libraries`); const data = await response.json(); if (!response.ok) throw new Error(data.detail || "Could not load libraries."); setLibraries(data.libraries || []); }
    catch (loadError) { setLibraryMessage(loadError.message); }
  };

  const installLibrary = async (packageName) => {
    setLibraryBusy(true); setLibraryMessage(`Installing ${packageName}…`);
    try {
      const response = await fetch(`${API_ROOT}/libraries/${encodeURIComponent(packageName)}/install`, { method: "POST" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Library installation failed.");
      setLibraryMessage(`${packageName} installed successfully. ${pendingLibraryPrompt ? "Your original request is ready to retry." : ""}`);
      const refreshed = await fetch(`${API_ROOT}/libraries`); const refreshedData = await refreshed.json();
      if (refreshed.ok) setLibraries(refreshedData.libraries || []);
      if (pendingLibraryPrompt) setMessage(pendingLibraryPrompt);
    } catch (installError) { setLibraryMessage(installError.message); }
    finally { setLibraryBusy(false); }
  };

  const uploadLibrary = async (file) => {
    if (!file) return;
    setLibraryBusy(true); setLibraryMessage("Inspecting uploaded wheel…");
    try {
      const form = new FormData(); form.append("file", file);
      const response = await fetch(`${API_ROOT}/libraries/upload`, { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Library upload failed.");
      setLibraryMessage(`${data.name} uploaded and installed. Only approved catalogue packages are accepted.`);
      const refreshed = await fetch(`${API_ROOT}/libraries`); const refreshedData = await refreshed.json();
      if (refreshed.ok) setLibraries(refreshedData.libraries || []);
    } catch (uploadError) { setLibraryMessage(uploadError.message); }
    finally { setLibraryBusy(false); if (libraryUploadRef.current) libraryUploadRef.current.value = ""; }
  };

  const clearChat = () => { setMessages([]); setHistory([]); setError(""); };
  const connected = Boolean(health?.ollama_reachable);
  const providerLabel = health?.provider || "Local model";

  return <>
    <button type="button" onClick={() => setOpen(value => !value)} aria-label="Open GeoAI assistant" style={styles.launcher}>
      <span style={styles.launcherMark}>✦</span><span>GeoAI</span><span style={{ ...styles.statusDot, background: connected ? "#34d399" : "#f59e0b" }} />
    </button>
    {open && <section style={styles.panel} aria-label="GeoAI assistant">
      <header style={styles.header}>
        <div><div style={styles.brand}><span style={styles.brandMark}>✦</span> GeoAI</div><div style={styles.subtitle}>Local assistant · Ollama / vLLM</div></div>
        <div style={styles.headerActions}><button type="button" title="New chat" onClick={clearChat} style={styles.headerButton}>＋</button><button type="button" title="Close" onClick={() => setOpen(false)} style={styles.headerButton}>×</button></div>
      </header>
      <div style={styles.connection}><span style={{ ...styles.statusDot, background: connected ? "#34d399" : "#f59e0b" }} />{connected ? `${providerLabel} connected · ${model}` : "Waiting for local model service"}<button type="button" onClick={checkHealth} style={styles.refresh}>Refresh</button></div>
      <div style={styles.customToolsBar}>
        <span style={styles.modelLabel}>CUSTOM TOOLS</span>
        <button type="button" onClick={openLibraryManager} style={styles.libraryButton} title="Manage approved Python libraries">＋ Libraries</button>
        <select aria-label="Saved custom tools" value={selectedToolId} onChange={event => setSelectedToolId(event.target.value)} style={styles.toolSelect}>
          {customTools.length === 0 && <option value="">No saved tools yet</option>}
          {customTools.map(tool => <option key={tool.id} value={tool.id}>{tool.name}</option>)}
        </select>
        <button type="button" onClick={runSelectedTool} disabled={!selectedToolId || toolBusy} style={styles.toolButton}>Run</button>
        <button type="button" onClick={deleteSelectedTool} disabled={!selectedToolId || toolBusy} title="Delete selected custom tool" style={styles.toolDelete}>×</button>
      </div>
      <div ref={scrollRef} style={styles.messages}>
        {messages.length === 0 && <div style={styles.welcome}><div style={styles.welcomeIcon}>✦</div><h3 style={styles.welcomeTitle}>Ask GeoAI about your raster</h3><p style={styles.welcomeText}>GeoAI uses your configured Ollama model to explain raster metadata and interpret statistics calculated by GeoTIFF Studio. For visual questions, it can attach a compressed screenshot of the current viewport or selected ROI; it never sends the source GeoTIFF.</p><div style={styles.suggestions}>{["Explain the metadata of the active raster.", "Help me interpret the selected ROI statistics.", "What can I infer from the band values?"].map(prompt => <button type="button" key={prompt} onClick={() => setMessage(prompt)} style={styles.suggestion}>{prompt}</button>)}</div></div>}
        {messages.map((item, index) => <article key={index} style={{ ...styles.message, alignSelf: item.role === "user" ? "flex-end" : "stretch", background: item.role === "user" ? "#153a36" : "#151d27", borderColor: item.isError ? "#8f3b43" : "#293746" }}><div style={styles.messageRole}>{item.role === "user" ? "YOU" : "GEOAI"}</div><div style={{ ...styles.messageText, color: item.isError ? "#fca5a5" : "#e4edf5" }}>{item.content}</div>{item.draft && <div style={styles.draftBox}><div style={styles.draftTitle}>{item.draft.name}</div><div style={styles.draftDescription}>{item.draft.description}</div><pre style={styles.codePreview}>{item.draft.code}</pre><button type="button" disabled={toolBusy} onClick={() => saveGeneratedTool(item.draft, index)} style={styles.saveToolButton}>{toolBusy ? "Saving…" : "Save to Custom Tools"}</button></div>}{item.meta && <div style={styles.meta}>{item.meta}</div>}</article>)}
      </div>
      <div style={styles.composer}>
        {error && <div style={styles.error}>{error}</div>}
        <form onSubmit={send}>
          <textarea value={message} onChange={event => setMessage(event.target.value)} onKeyDown={event => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); send(event); } }} placeholder="Ask GeoAI about your imagery…" rows={3} style={styles.input} />
          <div style={styles.controls}><span style={styles.modelLabel}>Auto image selection</span><span style={styles.modelLabel}>{model || "Ollama model"}</span><button type="submit" disabled={busy || !message.trim()} style={{ ...styles.sendButton, opacity: busy || !message.trim() ? 0.5 : 1 }}>{busy ? "Thinking…" : "Send ↑"}</button></div>
        </form>
        <div style={styles.disclaimer}>"For visual questions, only a compressed viewport or selected-ROI screenshot is sent to your configured Ollama service. Source raster files are not uploaded."</div>
      </div>
    </section>}
    {libraryModal && <div style={styles.modalBackdrop} role="presentation" onMouseDown={event => { if (event.target === event.currentTarget && !libraryBusy) setLibraryModal(false); }}>
      <section style={styles.libraryModal} role="dialog" aria-modal="true" aria-label="Python library manager">
        <div style={styles.modalHeader}><div><strong>Python Library Manager</strong><div style={styles.modalSub}>Explicit approval · curated package catalogue</div></div><button type="button" onClick={() => setLibraryModal(false)} disabled={libraryBusy} style={styles.headerButton}>×</button></div>
        <p style={styles.modalNotice}>GeoAI cannot install packages silently. Only the listed packages can be installed. Uploaded wheels must match this catalogue and pass archive checks.</p>
        {requestedLibraries.length > 0 && <div style={styles.requestedBox}>Requested by this function: <strong>{requestedLibraries.join(", ")}</strong></div>}
        <div style={styles.libraryList}>{libraries.map(lib => <div key={lib.name} style={styles.libraryRow}><div style={{ minWidth: 0, flex: 1 }}><strong>{lib.name}</strong><div style={styles.libraryDesc}>{lib.description}</div></div><button type="button" disabled={libraryBusy || lib.status === "installed"} onClick={() => installLibrary(lib.name)} style={lib.status === "installed" ? styles.installedButton : styles.installButton}>{lib.status === "installed" ? "Installed" : libraryBusy ? "Please wait…" : "Approve & install"}</button></div>)}</div>
        <div style={styles.uploadArea}><input ref={libraryUploadRef} type="file" accept=".whl" onChange={event => uploadLibrary(event.target.files?.[0])} style={styles.fileInput}/><button type="button" disabled={libraryBusy} onClick={() => libraryUploadRef.current?.click()} style={styles.uploadButton}>Upload approved .whl library</button><span style={styles.libraryDesc}>Maximum 25 MB · pure-Python wheels only · approved catalogue packages</span></div>
        {libraryMessage && <div style={styles.libraryMessage}>{libraryMessage}</div>}
        {pendingLibraryPrompt && <button type="button" onClick={() => { setLibraryModal(false); setMessage(pendingLibraryPrompt); }} style={styles.retryButton}>Return to request</button>}
      </section>
    </div>}
  </>;
}

const styles = {
  libraryButton: { padding: "5px 7px", border: "1px solid #476477", borderRadius: 6, background: "#1b2b38", color: "#c6d8e6", fontSize: 9, cursor: "pointer", whiteSpace: "nowrap" },
  modalBackdrop: { position: "fixed", inset: 0, zIndex: 5000, display: "grid", placeItems: "center", padding: 14, background: "#000b" },
  libraryModal: { width: "min(560px, 96vw)", maxHeight: "min(760px, 92vh)", overflow: "auto", padding: 16, border: "1px solid #405466", borderRadius: 13, background: "#101923", color: "#e5edf5", boxShadow: "0 20px 70px #000c" },
  modalHeader: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }, modalSub: { marginTop: 4, color: "#8fa4b7", fontSize: 10 }, modalNotice: { color: "#a9bac9", fontSize: 11, lineHeight: 1.5 }, requestedBox: { padding: 9, margin: "9px 0", border: "1px solid #806c3e", borderRadius: 7, background: "#2b2517", color: "#f6d995", fontSize: 11 },
  libraryList: { display: "grid", gap: 7, marginTop: 10 }, libraryRow: { display: "flex", alignItems: "center", gap: 10, padding: 9, border: "1px solid #2b3d4d", borderRadius: 8, background: "#141f2a", fontSize: 11 }, libraryDesc: { marginTop: 3, color: "#8fa4b7", fontSize: 9 }, installButton: { padding: "7px 9px", border: "1px solid #368e81", borderRadius: 6, background: "#17675c", color: "white", fontSize: 9, cursor: "pointer", whiteSpace: "nowrap" }, installedButton: { padding: "7px 9px", border: "1px solid #356b5c", borderRadius: 6, background: "#18372f", color: "#8ee0bd", fontSize: 9 }, uploadArea: { display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8, marginTop: 14, padding: 10, border: "1px dashed #496174", borderRadius: 8 }, fileInput: { display: "none" }, uploadButton: { padding: "7px 10px", border: "1px solid #526a7e", borderRadius: 6, background: "#243746", color: "#e0edf7", fontSize: 10, cursor: "pointer" }, libraryMessage: { marginTop: 10, padding: 9, borderRadius: 7, background: "#172a2b", color: "#a7e5d6", fontSize: 10, lineHeight: 1.5 }, retryButton: { marginTop: 10, padding: "8px 12px", border: "1px solid #368e81", borderRadius: 6, background: "#17675c", color: "white", cursor: "pointer" },
  launcher: { position: "fixed", right: 22, bottom: 22, zIndex: 3000, display: "flex", alignItems: "center", gap: 8, padding: "11px 16px", border: "1px solid #3b9889", borderRadius: 999, background: "#155e55", color: "#f0fdfa", fontWeight: 750, fontSize: 13, cursor: "pointer", boxShadow: "0 8px 28px #0008" },
  launcherMark: { fontSize: 18 }, statusDot: { width: 8, height: 8, borderRadius: 20, display: "inline-block", flex: "0 0 auto" },
  panel: { position: "fixed", right: 22, bottom: 78, zIndex: 3000, width: "min(440px, calc(100vw - 28px))", height: "min(690px, calc(100vh - 110px))", display: "flex", flexDirection: "column", overflow: "hidden", border: "1px solid #344656", borderRadius: 14, background: "#0d141c", color: "#e2e8f0", boxShadow: "0 18px 60px #000b", fontFamily: "Inter, sans-serif" },
  header: { padding: "14px 16px", display: "flex", alignItems: "center", justifyContent: "space-between", borderBottom: "1px solid #293746", background: "#111c26" }, brand: { fontWeight: 800, fontSize: 16, letterSpacing: ".02em" }, brandMark: { color: "#5eead4", marginRight: 7 }, subtitle: { marginTop: 3, color: "#8295a8", fontSize: 10 }, headerActions: { display: "flex", gap: 7 }, headerButton: { width: 29, height: 29, borderRadius: 6, border: "1px solid #354656", background: "#1a2733", color: "#dbe7ef", fontSize: 18, cursor: "pointer" },
  connection: { padding: "8px 14px", display: "flex", alignItems: "center", gap: 7, color: "#a8bac9", fontSize: 10, borderBottom: "1px solid #202d39" }, refresh: { marginLeft: "auto", border: 0, background: "transparent", color: "#69cbbb", cursor: "pointer", fontSize: 10 },
  customToolsBar: { display: "flex", alignItems: "center", gap: 6, padding: "8px 12px", borderBottom: "1px solid #263542", background: "#101a23" }, toolSelect: { flex: 1, minWidth: 0, padding: "6px 7px", border: "1px solid #344657", borderRadius: 6, background: "#0b1219", color: "#dbe7ef", fontSize: 10 }, toolButton: { padding: "6px 10px", border: "1px solid #368e81", borderRadius: 6, background: "#17675c", color: "white", fontSize: 10, cursor: "pointer" }, toolDelete: { width: 25, height: 25, border: "1px solid #75434a", borderRadius: 6, background: "#2a171b", color: "#fca5a5", cursor: "pointer" }, draftBox: { marginTop: 9, padding: 9, border: "1px solid #35665e", borderRadius: 7, background: "#0c1718" }, draftTitle: { color: "#a7f3d0", fontSize: 11, fontWeight: 800 }, draftDescription: { marginTop: 4, color: "#a7b8c5", fontSize: 10 }, codePreview: { maxHeight: 180, overflow: "auto", padding: 8, borderRadius: 5, background: "#080e13", color: "#cbd5e1", fontSize: 9, whiteSpace: "pre-wrap", overflowWrap: "anywhere" }, saveToolButton: { padding: "7px 10px", border: "1px solid #368e81", borderRadius: 6, background: "#17675c", color: "white", fontSize: 10, fontWeight: 700, cursor: "pointer" },
  messages: { flex: 1, minHeight: 0, overflowY: "auto", display: "flex", flexDirection: "column", gap: 10, padding: 13 }, welcome: { margin: "auto 0", textAlign: "center", padding: "18px 8px" }, welcomeIcon: { width: 42, height: 42, margin: "0 auto 10px", display: "grid", placeItems: "center", borderRadius: 12, background: "#153c37", color: "#5eead4", fontSize: 23 }, welcomeTitle: { margin: "0 0 7px", color: "#eff6ff", fontSize: 15 }, welcomeText: { maxWidth: 330, margin: "0 auto 16px", color: "#93a6b8", fontSize: 11, lineHeight: 1.6 }, suggestions: { display: "grid", gap: 7 }, suggestion: { padding: "9px 10px", border: "1px solid #2c414d", borderRadius: 8, background: "#121e28", color: "#b8c9d7", textAlign: "left", fontSize: 10, cursor: "pointer" },
  message: { maxWidth: "94%", padding: "10px 11px", border: "1px solid #293746", borderRadius: 10, whiteSpace: "pre-wrap", overflowWrap: "anywhere" }, messageRole: { marginBottom: 5, color: "#69cbbb", fontSize: 9, fontWeight: 800, letterSpacing: ".08em" }, messageText: { fontSize: 11, lineHeight: 1.6 }, meta: { marginTop: 7, paddingTop: 6, borderTop: "1px solid #34414d", color: "#8197a9", fontSize: 9 },
  composer: { padding: 10, borderTop: "1px solid #293746", background: "#111a23" }, error: { marginBottom: 6, color: "#fca5a5", fontSize: 10 }, input: { width: "100%", resize: "vertical", minHeight: 65, maxHeight: 140, padding: 10, border: "1px solid #344657", borderRadius: 8, outline: "none", background: "#0b1219", color: "#e2e8f0", font: "inherit", fontSize: 11, lineHeight: 1.5 }, controls: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginTop: 7 }, modelLabel: { color: "#8da3b5", fontSize: 9, overflowWrap: "anywhere" }, sendButton: { padding: "7px 12px", border: "1px solid #368e81", borderRadius: 6, background: "#17675c", color: "white", fontSize: 10, fontWeight: 700, cursor: "pointer" }, disclaimer: { marginTop: 7, color: "#738697", fontSize: 8, lineHeight: 1.4, textAlign: "center" }
};
