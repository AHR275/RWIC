const form = document.querySelector("#form");
const input = document.querySelector("#file");
const filename = document.querySelector("#filename");
const preview = document.querySelector("#preview");
const result = document.querySelector("#result");
const button = document.querySelector("#submit");

input.addEventListener("change", () => {
  const file = input.files[0];
  filename.textContent = file ? file.name : "Choose an image";
  preview.hidden = !file;
  if (file) preview.src = URL.createObjectURL(file);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!input.files[0]) {
    result.hidden = false;
    result.className = "error";
    result.textContent = "Choose an image first.";
    return;
  }
  button.disabled = true;
  button.textContent = "Classifying…";
  result.hidden = true;
  const body = new FormData();
  body.append("file", input.files[0]);
  try {
    const response = await fetch("/predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Prediction failed.");
    const scores = Object.entries(data.scores).map(([name, score]) => `${name}: ${(score * 100).toFixed(1)}%`).join(" · ");
    result.className = "";
    result.innerHTML = `<strong>Predicted: ${data.predicted_class}</strong><br>${scores}`;
  } catch (error) {
    result.className = "error";
    result.textContent = error.message;
  } finally {
    result.hidden = false;
    button.disabled = false;
    button.textContent = "Classify image";
  }
});
