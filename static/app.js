const video = document.querySelector("#camera-video");
const stage = document.querySelector("#camera-stage");
const overlay = document.querySelector("#landmark-canvas");
const startButton = document.querySelector("#start-button");
const stopButton = document.querySelector("#stop-button");
const placeholder = document.querySelector("#camera-placeholder");
const predictionNode = document.querySelector("#prediction");
const confidenceValue = document.querySelector("#confidence-value");
const confidenceBar = document.querySelector("#confidence-bar");
const confidenceTrack = document.querySelector(".confidence-track");
const messageNode = document.querySelector("#result-message");
const stateText = document.querySelector("#state-text");
const errorNode = document.querySelector("#camera-error");
const practiceWord = document.querySelector("#practice-word");
const dictionaryLink = document.querySelector("#dictionary-link");
const captureCanvas = document.createElement("canvas");
let cameraStream = null;
let running = false;
let latestHands = [];

function wait(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function setState(text, active = false) {
  stateText.textContent = text;
  stage.classList.toggle("active", active);
  startButton.disabled = active;
  stopButton.disabled = !active;
}

function drawHands() {
  const context = overlay.getContext("2d");
  if (!video.videoWidth || !video.videoHeight) return;
  if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) {
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
  }
  context.clearRect(0, 0, overlay.width, overlay.height);
  context.lineWidth = Math.max(2, overlay.width / 500);
  context.lineCap = "round";
  context.lineJoin = "round";
  const connections = [
    [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],
    [5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],
    [13,17],[17,18],[18,19],[19,20],[0,17]
  ];
  for (const hand of latestHands) {
    context.strokeStyle = "#ffbd72";
    context.fillStyle = "#72efc1";
    for (const [a, b] of connections) {
      context.beginPath();
      context.moveTo(hand[a][0] * overlay.width, hand[a][1] * overlay.height);
      context.lineTo(hand[b][0] * overlay.width, hand[b][1] * overlay.height);
      context.stroke();
    }
    for (const point of hand) {
      context.beginPath();
      context.arc(point[0] * overlay.width, point[1] * overlay.height, Math.max(3, overlay.width / 180), 0, Math.PI * 2);
      context.fill();
    }
  }
}

function showResult(data) {
  const shown = data.prediction === "warming up" ? "Reading…" : data.prediction;
  predictionNode.textContent = shown;
  predictionNode.classList.toggle("unsure", data.prediction === "unsure");
  messageNode.textContent = data.message || "";
  latestHands = data.hands || [];
  drawHands();
  if (Number.isFinite(data.confidence)) {
    const percent = Math.round(data.confidence * 100);
    confidenceValue.textContent = `${percent}%`;
    confidenceBar.style.width = `${percent}%`;
    confidenceTrack.setAttribute("aria-valuenow", String(percent));
  } else {
    confidenceValue.textContent = "—";
    confidenceBar.style.width = "0%";
    confidenceTrack.setAttribute("aria-valuenow", "0");
  }
}

async function getFrameBlob() {
  captureCanvas.width = video.videoWidth;
  captureCanvas.height = video.videoHeight;
  captureCanvas.getContext("2d", { willReadFrequently: true }).drawImage(video, 0, 0);
  return new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", 0.75));
}

async function recognitionLoop() {
  while (running) {
    try {
      const blob = await getFrameBlob();
      if (!blob) throw new Error("Could not read a frame from the camera.");
      const body = new FormData();
      body.append("frame", blob, "camera.jpg");
      const response = await fetch("/api/frame", { method: "POST", body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "The recognizer could not process this frame.");
      showResult(data);
    } catch (error) {
      errorNode.textContent = error.message;
      errorNode.hidden = false;
      stopCamera();
      break;
    }
    await wait(100);
  }
}

async function startCamera() {
  errorNode.hidden = true;
  if (!navigator.mediaDevices?.getUserMedia) {
    errorNode.textContent = "This browser does not allow webcam access here. Open the page at http://127.0.0.1:5000 in a recent browser.";
    errorNode.hidden = false;
    return;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
    });
    video.srcObject = cameraStream;
    await video.play();
    await fetch("/api/reset", { method: "POST" });
    running = true;
    setState("Camera is on", true);
    placeholder.hidden = true;
    predictionNode.textContent = "Reading…";
    messageNode.textContent = "Hold one sign in view while the model reads the movement.";
    void recognitionLoop();
  } catch (error) {
    stopCamera();
    const permissionHelp = error.name === "NotAllowedError"
      ? " This browser blocked camera access. Open this page in regular Chrome, allow Camera for 127.0.0.1, then reload."
      : " Check that your webcam is connected and not being used by another app.";
    errorNode.textContent = `Could not start the webcam.${permissionHelp}`;
    errorNode.hidden = false;
  }
}

function stopCamera() {
  running = false;
  if (cameraStream) {
    for (const track of cameraStream.getTracks()) track.stop();
    cameraStream = null;
  }
  video.srcObject = null;
  latestHands = [];
  const context = overlay.getContext("2d");
  context.clearRect(0, 0, overlay.width, overlay.height);
  setState("Camera is off", false);
  placeholder.hidden = false;
  predictionNode.textContent = "Ready";
  predictionNode.classList.remove("unsure");
  confidenceValue.textContent = "—";
  confidenceBar.style.width = "0%";
  confidenceTrack.setAttribute("aria-valuenow", "0");
  messageNode.textContent = "Start the camera, then hold a sign steady for a moment.";
  void fetch("/api/reset", { method: "POST" }).catch(() => {});
}

function updateDictionaryLink() {
  const word = practiceWord.value;
  dictionaryLink.textContent = `Look up “${word}” in ISLRTC Dictionary ↗`;
}

practiceWord.addEventListener("change", updateDictionaryLink);
updateDictionaryLink();
startButton.addEventListener("click", startCamera);
stopButton.addEventListener("click", stopCamera);
window.addEventListener("pagehide", () => {
  running = false;
  if (cameraStream) for (const track of cameraStream.getTracks()) track.stop();
});
