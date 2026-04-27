let sentences = [];
let currentIndex = 0;
let mediaRecorder = null;
let audioChunks = [];
let recordedBlob = null;

const progressEl = document.getElementById("progress");
const sentenceEl = document.getElementById("sentenceText");
const statusEl = document.getElementById("recordingStatus");
const playbackEl = document.getElementById("playback");

const btnPrev = document.getElementById("btnPrev");
const btnNext = document.getElementById("btnNext");
const btnStartRecord = document.getElementById("btnStartRecord");
const btnStopRecord = document.getElementById("btnStopRecord");
const btnUpload = document.getElementById("btnUpload");
const btnRunCommand = document.getElementById("btnRunCommand");
const commandInput = document.getElementById("commandInput");
const commandResult = document.getElementById("commandResult");

function renderSentence() {
  if (!sentences.length) {
    progressEl.textContent = "0 / 0";
    sentenceEl.textContent = "No sentences loaded.";
    return;
  }
  const item = sentences[currentIndex];
  progressEl.textContent = `${currentIndex + 1} / ${sentences.length} (${item.id})`;
  sentenceEl.textContent = item.text;
  btnPrev.disabled = currentIndex === 0;
  btnNext.disabled = currentIndex === sentences.length - 1;
}

async function loadSentences() {
  const response = await fetch("/api/sentences");
  const payload = await response.json();
  sentences = payload.items || [];
  currentIndex = 0;
  renderSentence();
}

async function startRecording() {
  recordedBlob = null;
  btnUpload.disabled = true;
  audioChunks = [];

  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  mediaRecorder = new MediaRecorder(stream);
  mediaRecorder.ondataavailable = (event) => {
    if (event.data.size > 0) audioChunks.push(event.data);
  };
  mediaRecorder.onstop = () => {
    recordedBlob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
    const url = URL.createObjectURL(recordedBlob);
    playbackEl.src = url;
    btnUpload.disabled = false;
    statusEl.textContent = "Recorded. Review and upload.";

    stream.getTracks().forEach((track) => track.stop());
  };

  mediaRecorder.start();
  statusEl.textContent = "Recording...";
  btnStartRecord.disabled = true;
  btnStopRecord.disabled = false;
}

function stopRecording() {
  if (!mediaRecorder) return;
  mediaRecorder.stop();
  btnStopRecord.disabled = true;
  btnStartRecord.disabled = false;
}

async function uploadRecording() {
  if (!recordedBlob || !sentences.length) return;
  const current = sentences[currentIndex];
  const ext = (recordedBlob.type || "").includes("mp4") ? "m4a" : "webm";
  const file = new File([recordedBlob], `sentence_${current.id}.${ext}`, { type: recordedBlob.type || "audio/webm" });

  const form = new FormData();
  form.append("sentence_id", current.id);
  form.append("transcript", current.text);
  form.append("audio", file);

  statusEl.textContent = "Uploading...";
  const response = await fetch("/api/upload_recording", {
    method: "POST",
    body: form,
  });
  const payload = await response.json();
  if (payload.ok) {
    statusEl.textContent = `Uploaded: ${payload.audio_path}`;
    if (currentIndex < sentences.length - 1) {
      currentIndex += 1;
      renderSentence();
    }
  } else {
    statusEl.textContent = `Upload failed: ${payload.error || "unknown error"}`;
  }
}

async function parseCommand() {
  const text = commandInput.value.trim();
  const response = await fetch("/api/parse_command", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const payload = await response.json();
  commandResult.textContent = JSON.stringify(payload, null, 2);
}

btnPrev.addEventListener("click", () => {
  if (currentIndex > 0) {
    currentIndex -= 1;
    renderSentence();
  }
});
btnNext.addEventListener("click", () => {
  if (currentIndex < sentences.length - 1) {
    currentIndex += 1;
    renderSentence();
  }
});
btnStartRecord.addEventListener("click", startRecording);
btnStopRecord.addEventListener("click", stopRecording);
btnUpload.addEventListener("click", uploadRecording);
btnRunCommand.addEventListener("click", parseCommand);

loadSentences().catch((error) => {
  statusEl.textContent = `Failed to load sentences: ${error.message}`;
});
