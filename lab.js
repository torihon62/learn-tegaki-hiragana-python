const CANVAS_SIZE = 280;
const MODEL_IMG_SIZE = 48; // Should match IMG_SIZE in train_model.py

const MODEL_PATH =
  "https://cdn.jsdelivr.net/gh/torihon62/learn-tegaki-hiragana-python/hiragana_model.onnx";
const CLASSES_PATH =
  "https://cdn.jsdelivr.net/gh/torihon62/learn-tegaki-hiragana-python/class_names.json";

const canvas = document.getElementById("main-canvas");
const ctx = canvas.getContext("2d");
const predictButton = document.getElementById("predict-button");
const clearButton = document.getElementById("clear-button");
const resultDiv = document.getElementById("result");

let session;
let classNames;
let isDrawing = false;

// --- Canvas Drawing Logic ---
function getPosition(e) {
  if (e.touches && e.touches.length > 0) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: e.touches[0].clientX - rect.left,
      y: e.touches[0].clientY - rect.top,
    };
  }
  return { x: e.offsetX, y: e.offsetY };
}

function startDrawing(e) {
  isDrawing = true;
  const { x, y } = getPosition(e);
  ctx.beginPath();
  ctx.moveTo(x, y);
  e.preventDefault();
}

function draw(e) {
  if (!isDrawing) return;
  const { x, y } = getPosition(e);
  ctx.lineTo(x, y);
  ctx.stroke();
  e.preventDefault();
}

function stopDrawing(e) {
  isDrawing = false;
  e.preventDefault();
}

function clearCanvas() {
  ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  setupCanvas();
  resultDiv.innerText = "";
}

function setupCanvas() {
  ctx.strokeStyle = "black";
  ctx.lineWidth = 18;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
}

// --- Model Prediction Logic ---
async function preprocessCanvas() {
  // 1. Create a temporary canvas to resize the image
  const tempCanvas = document.createElement("canvas");
  tempCanvas.width = MODEL_IMG_SIZE;
  tempCanvas.height = MODEL_IMG_SIZE;
  const tempCtx = tempCanvas.getContext("2d");
  tempCtx.drawImage(canvas, 0, 0, MODEL_IMG_SIZE, MODEL_IMG_SIZE);
  const url = tempCanvas.toDataURL("image/png");
  console.log(url);

  // 2. Get image data and convert to grayscale float array
  const imageData = tempCtx.getImageData(0, 0, MODEL_IMG_SIZE, MODEL_IMG_SIZE);
  const data = new Float32Array(MODEL_IMG_SIZE * MODEL_IMG_SIZE);
  for (let i = 0; i < imageData.data.length; i += 4) {
    // Get the average of RGB (since it's grayscale, R=G=B)
    const avg = imageData.data[i] / 255.0;
    // Invert colors (black on white -> white on black) and normalize
    data[i / 4] = 1.0 - avg;
  }
  return data;
}

function softmax(arr) {
  const max = Math.max(...arr);
  const exps = arr.map((x) => Math.exp(x - max));
  const sumExps = exps.reduce((a, b) => a + b);
  return exps.map((e) => e / sumExps);
}

async function predict() {
  if (!session || !classNames) {
    resultDiv.innerText = "モデルを読み込み中です...";
    return;
  }

  const preprocessedData = await preprocessCanvas();
  const tensor = new ort.Tensor("float32", preprocessedData, [
    1,
    1,
    MODEL_IMG_SIZE,
    MODEL_IMG_SIZE,
  ]);

  const feeds = { input: tensor };
  const results = await session.run(feeds);
  const outputData = Array.from(results.output.data);

  const probabilities = softmax(outputData);
  const predictions = classNames.map((className, i) => ({
    className: className,
    probability: probabilities[i],
  }));

  predictions.sort((a, b) => b.probability - a.probability);

  let resultHTML = `<h2>予測結果: ${predictions[0].className}</h2>`;
  resultHTML += '<ul class="probabilities">';
  predictions.forEach((p) => {
    resultHTML += `<li>
              <span>${p.className}:</span>
              <span>${(p.probability * 100).toFixed(2)}%</span>
            </li>`;
  });
  resultHTML += "</ul>";

  resultDiv.innerHTML = resultHTML;
}

// --- Initialization ---
async function main() {
  predictButton.disabled = true;
  clearCanvas();

  // Add event listeners
  canvas.addEventListener("mousedown", startDrawing);
  canvas.addEventListener("mousemove", draw);
  canvas.addEventListener("mouseup", stopDrawing);
  canvas.addEventListener("mouseout", stopDrawing);
  canvas.addEventListener("touchstart", startDrawing);
  canvas.addEventListener("touchmove", draw);
  canvas.addEventListener("touchend", stopDrawing);

  clearButton.addEventListener("click", clearCanvas);
  predictButton.addEventListener("click", predict);

  // Load model and classes
  try {
    resultDiv.innerText = "モデルを読み込んでいます...";
    session = await ort.InferenceSession.create(MODEL_PATH, {
      executionProviders: ["wasm"],
    });
    const response = await fetch(CLASSES_PATH);
    classNames = await response.json();
    resultDiv.innerText = "準備完了";
    predictButton.disabled = false;
  } catch (error) {
    console.error("Initialization failed:", error);
    resultDiv.innerText = "モデルの読み込みに失敗しました";
  }
}

main();
