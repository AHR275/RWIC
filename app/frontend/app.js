const form = document.querySelector("#form");
const input = document.querySelector("#file");
const filename = document.querySelector("#filename");
const preview = document.querySelector("#preview");
const result = document.querySelector("#result");
const button = document.querySelector("#submit");
const themeSelect = document.querySelector("#theme-select");
const languageButtons = document.querySelectorAll("[data-language]");

const translations = {
  en: {
    pageTitle: "RWIC — Recycling Image Classifier",
    languageLabel: "Language",
    themeLabel: "Theme",
    system: "System",
    light: "Light",
    dark: "Dark",
    brand: "RWIC ·Recycle Wasting Image Classification",
    heading: "What is it made of?",
    intro: "Upload a clear photo of one item. The classifier supports plastic, paper, metal, and glass.",
    chooseImage: "Choose an image",
    formatHint: "JPG, PNG, or WebP · up to 8 MB",
    classify: "Classify image",
    classifying: "Classifying…",
    note: "Predictions are estimates and may be wrong. Follow your local recycling guidance.",
    chooseFirst: "Choose an image first.",
    invalidImage: "Please upload a valid image file.",
    tooLarge: "Image exceeds the 8 MB upload limit.",
    modelUnavailable: "The classifier is not ready yet. Please try again later.",
    requestFailed: "Could not classify this image. Please try again.",
    predicted: "Predicted",
    previewAlt: "Selected image preview",
    classes: { plastic: "Plastic", paper: "Paper", metal: "Metal", glass: "Glass" },
  },
  tr: {
    pageTitle: "RWIC — Geri Dönüşüm Görüntü Sınıflandırıcı",
    languageLabel: "Dil",
    themeLabel: "Tema",
    system: "Sistem",
    light: "Açık",
    dark: "Koyu",
    brand: "RWIC · Geri Dönüştürülebilir Atık Sınıflandırma",
    heading: "Neyden yapılmış?",
    intro: "Tek bir nesnenin net fotoğrafını yükleyin. Sınıflandırıcı plastik, kâğıt, metal ve camı tanır.",
    chooseImage: "Bir görsel seçin",
    formatHint: "JPG, PNG veya WebP · en fazla 8 MB",
    classify: "Görseli sınıflandır",
    classifying: "Sınıflandırılıyor…",
    note: "Tahminler kesin değildir ve hatalı olabilir. Yerel geri dönüşüm kurallarına uyun.",
    chooseFirst: "Önce bir görsel seçin.",
    invalidImage: "Lütfen geçerli bir görsel dosyası yükleyin.",
    tooLarge: "Görsel 8 MB yükleme sınırını aşıyor.",
    modelUnavailable: "Sınıflandırıcı henüz hazır değil. Lütfen daha sonra tekrar deneyin.",
    requestFailed: "Görsel sınıflandırılamadı. Lütfen tekrar deneyin.",
    predicted: "Tahmin",
    previewAlt: "Seçilen görselin önizlemesi",
    classes: { plastic: "Plastik", paper: "Kâğıt", metal: "Metal", glass: "Cam" },
  },
};

let language = localStorage.getItem("rwic-language") || "en";
let previewUrl = null;

function applyLanguage(nextLanguage) {
  language = translations[nextLanguage] ? nextLanguage : "en";
  const text = translations[language];
  document.documentElement.lang = language;
  document.title = text.pageTitle;
  document.querySelector(".language-picker").setAttribute("aria-label", text.languageLabel);
  document.querySelector("#theme-label").textContent = text.themeLabel;
  document.querySelector("#theme-select").setAttribute("aria-label", text.themeLabel);
  document.querySelector("#theme-select option[value='system']").textContent = text.system;
  document.querySelector("#theme-select option[value='light']").textContent = text.light;
  document.querySelector("#theme-select option[value='dark']").textContent = text.dark;
  document.querySelector("#brand").textContent = text.brand;
  document.querySelector("#heading").textContent = text.heading;
  document.querySelector("#intro").textContent = text.intro;
  document.querySelector("#format-hint").textContent = text.formatHint;
  document.querySelector("#note").textContent = text.note;
  input.setAttribute("aria-label", text.chooseImage);
  preview.alt = text.previewAlt;
  if (!input.files[0]) filename.textContent = text.chooseImage;
  if (!button.disabled) button.textContent = text.classify;
  languageButtons.forEach((control) => {
    const selected = control.dataset.language === language;
    control.setAttribute("aria-pressed", String(selected));
  });
  localStorage.setItem("rwic-language", language);
}

function applyTheme(choice) {
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const resolvedTheme = choice === "system" ? (systemDark ? "dark" : "light") : choice;
  document.documentElement.dataset.theme = resolvedTheme;
  themeSelect.value = choice;
  localStorage.setItem("rwic-theme", choice);
}

function showError(message) {
  result.replaceChildren();
  result.className = "error";
  result.textContent = message;
  result.hidden = false;
}

languageButtons.forEach((control) => {
  control.addEventListener("click", () => applyLanguage(control.dataset.language));
});

themeSelect.addEventListener("change", () => applyTheme(themeSelect.value));
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  if (themeSelect.value === "system") applyTheme("system");
});

input.addEventListener("change", () => {
  const file = input.files[0];
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  filename.textContent = file ? file.name : translations[language].chooseImage;
  preview.hidden = !file;
  previewUrl = file ? URL.createObjectURL(file) : null;
  if (previewUrl) preview.src = previewUrl;
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = translations[language];
  if (!input.files[0]) {
    showError(text.chooseFirst);
    return;
  }
  button.disabled = true;
  button.textContent = text.classifying;
  result.hidden = true;
  const body = new FormData();
  body.append("file", input.files[0]);
  try {
    const response = await fetch("/predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) {
      const message = response.status === 400
        ? text.invalidImage
        : response.status === 413
          ? text.tooLarge
          : response.status === 503
            ? text.modelUnavailable
            : text.requestFailed;
      const apiError = new Error(message);
      apiError.name = "RWICError";
      throw apiError;
    }
    const title = document.createElement("strong");
    title.textContent = `${text.predicted}: ${text.classes[data.predicted_class] || data.predicted_class}`;
    const scores = document.createElement("p");
    scores.className = "scores";
    scores.textContent = Object.entries(data.scores)
      .map(([name, score]) => `${text.classes[name] || name}: ${(score * 100).toFixed(1)}%`)
      .join(" · ");
    result.replaceChildren(title, scores);
    result.className = "";
  } catch (error) {
    result.className = "error";
    result.textContent = error.name === "RWICError" ? error.message : text.requestFailed;
  } finally {
    result.hidden = false;
    button.disabled = false;
    button.textContent = translations[language].classify;
  }
});

applyLanguage(language);
applyTheme(localStorage.getItem("rwic-theme") || "system");
