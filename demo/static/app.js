(() => {
  const statusEl = document.getElementById("status");
  const indicatorEl = document.getElementById("indicator");
  const connectionEl = document.getElementById("connection");
  const progressEl = document.getElementById("progress");
  const runBtn = document.getElementById("run-btn");

  const singleInput = document.getElementById("single-input");
  const singleDropzone = document.getElementById("single-dropzone");
  const singleClear = document.getElementById("single-clear");
  const sampleButtons = Array.from(document.querySelectorAll(".sample-thumb"));
  const singleInputPlaceholder = document.getElementById("single-input-placeholder");
  const singlePreview = document.getElementById("single-preview");
  const singleFileInfo = document.getElementById("single-file-info");
  const singleOutputTitle = document.getElementById("single-output-title");
  const singleOutputPlaceholder = document.getElementById("single-output-placeholder");
  const singleDepthImg = document.getElementById("single-depth-img");
  const singleLegend = document.getElementById("single-legend");
  const singleFar = document.getElementById("single-far");
  const singleNear = document.getElementById("single-near");
  const singleOutputInfo = document.getElementById("single-output-info");
  const singleModeInfo = document.getElementById("single-mode-info");
  const mSingleTime = document.getElementById("m-single-time");
  const mSingleTotal = document.getElementById("m-single-total");
  const mSingleRes = document.getElementById("m-single-res");
  const mSingleMedian = document.getElementById("m-single-median");

  let busy = false;
  let requestSeq = 0;
  let singleFile = null;
  let singlePreviewUrl = null;

  function setStatus(text, isError = false) {
    statusEl.textContent = text;
    statusEl.classList.toggle("error", isError);
  }

  function updateControls() {
    runBtn.disabled = busy || !singleFile;
    singleClear.disabled = busy || !singleFile;
    singleInput.disabled = busy;
    singleDropzone.classList.toggle("disabled", busy);
    sampleButtons.forEach((btn) => {
      btn.disabled = busy;
    });
  }

  function setBusy(state, message) {
    busy = state;
    document.body.classList.toggle("busy", state);
    progressEl.classList.toggle("active", state);
    indicatorEl.className = state ? "dot busy" : "dot ready";
    connectionEl.textContent = state ? "Running" : "Ready";
    if (message) setStatus(message, false);
    updateControls();
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setActiveSample(activeBtn) {
    sampleButtons.forEach((btn) => {
      btn.classList.toggle("active", btn === activeBtn);
    });
  }

  function clearSingleResult() {
    singleOutputTitle.textContent = "Estimated depth";
    singleOutputPlaceholder.hidden = false;
    singleDepthImg.hidden = true;
    singleDepthImg.removeAttribute("src");
    singleLegend.hidden = true;
    singleOutputInfo.textContent = "Ready when you are";
    singleModeInfo.textContent = "—";
    mSingleTime.textContent = "—";
    mSingleTotal.textContent = "—";
    mSingleRes.textContent = "—";
    mSingleMedian.textContent = "—";
  }

  function setSingleFile(file, message, activeBtn = null) {
    requestSeq += 1;
    if (singlePreviewUrl) {
      URL.revokeObjectURL(singlePreviewUrl);
      singlePreviewUrl = null;
    }
    singleFile = file || null;
    setActiveSample(singleFile ? activeBtn : null);
    clearSingleResult();
    if (!singleFile) {
      singleInput.value = "";
      singleInputPlaceholder.hidden = false;
      singlePreview.hidden = true;
      singlePreview.removeAttribute("src");
      singleFileInfo.textContent = "No photo loaded";
      setStatus("Select a photo or pick a sample, then click Estimate depth.");
    } else {
      singlePreviewUrl = URL.createObjectURL(singleFile);
      singlePreview.src = singlePreviewUrl;
      singlePreview.hidden = false;
      singleInputPlaceholder.hidden = true;
      singleFileInfo.textContent = `${singleFile.name} · ${formatBytes(singleFile.size)}`;
      setStatus(message || "Photo loaded. Click Estimate depth to run.");
    }
    updateControls();
  }

  async function runSingle() {
    if (!singleFile) return;
    const seq = ++requestSeq;
    const form = new FormData();
    form.append("photo", singleFile, singleFile.name);
    setBusy(true, "Estimating depth on NPU…");
    try {
      const resp = await fetch("/api/infer", { method: "POST", body: form });
      const data = await resp.json().catch(() => ({ error: "Unexpected response from server." }));
      if (seq !== requestSeq) return;
      if (!resp.ok) {
        setStatus(data.error || "Depth estimation failed.", true);
        return;
      }
      singlePreview.src = data.photo_url;
      singlePreview.hidden = false;
      singleInputPlaceholder.hidden = true;

      singleDepthImg.src = data.depth_url;
      singleDepthImg.hidden = false;
      singleOutputPlaceholder.hidden = true;
      singleLegend.hidden = false;

      if (data.metric) {
        singleOutputTitle.textContent = "Estimated depth (metric)";
        singleFar.textContent = data.far != null ? `Far · ${data.far.toFixed(2)} m` : "Far";
        singleNear.textContent = data.near != null ? `Near · ${data.near.toFixed(2)} m` : "Near";
        singleOutputInfo.textContent = data.focallength_px != null
          ? `EXIF focal length ${data.focallength_px.toFixed(0)} px`
          : "Metric depth";
        singleModeInfo.textContent = "Metric";
        mSingleMedian.textContent = data.median != null ? `${data.median.toFixed(2)} m` : "—";
      } else {
        singleOutputTitle.textContent = "Estimated depth (relative)";
        singleFar.textContent = "Far";
        singleNear.textContent = "Near";
        singleOutputInfo.textContent = "No 35 mm-equivalent EXIF focal length";
        singleModeInfo.textContent = "Relative";
        mSingleMedian.textContent = "Relative";
      }

      mSingleTime.textContent = `${data.inference_ms.toFixed(1)} ms`;
      mSingleTotal.textContent = data.total_ms != null ? `${data.total_ms.toFixed(1)} ms` : "—";
      mSingleRes.textContent = `${data.width} × ${data.height}`;
      setStatus(`Completed: model inference ${data.inference_ms.toFixed(1)} ms (end-to-end ${data.total_ms.toFixed(1)} ms).`);
    } catch (_err) {
      if (seq !== requestSeq) return;
      setStatus("Network error while communicating with the demo server.", true);
    } finally {
      setBusy(false);
    }
  }

  singleInput.addEventListener("change", () => {
    if (busy) {
      singleInput.value = "";
      return;
    }
    const file = singleInput.files && singleInput.files[0];
    if (file) setSingleFile(file, "Photo loaded. Click Estimate depth to run.");
  });

  singleClear.addEventListener("click", () => setSingleFile(null));

  sampleButtons.forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (busy) return;
      try {
        const resp = await fetch(btn.dataset.sampleUrl);
        if (!resp.ok) throw new Error("fetch failed");
        const blob = await resp.blob();
        const name = btn.dataset.sampleName || "sample.jpg";
        const label = btn.dataset.sampleLabel || "Sample";
        const file = new File([blob], name, { type: blob.type || "image/jpeg" });
        setSingleFile(file, `${label} sample loaded. Click Estimate depth to run.`, btn);
      } catch (_err) {
        setStatus("Could not load the sample photo.", true);
      }
    });
  });

  singleDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (!busy) singleDropzone.classList.add("dragover");
  });
  singleDropzone.addEventListener("dragleave", () => singleDropzone.classList.remove("dragover"));
  singleDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    singleDropzone.classList.remove("dragover");
    if (busy) return;
    const files = Array.from(e.dataTransfer.files || []);
    if (files.length) setSingleFile(files[0], "Photo loaded. Click Estimate depth to run.");
  });

  runBtn.addEventListener("click", () => {
    if (!busy) runSingle();
  });
})();
