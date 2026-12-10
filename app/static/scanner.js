const apiPrefix = document.documentElement.dataset.apiPrefix;

function requireElement(selector) {
  const element = document.querySelector(selector);
  if (!element) {
    throw new Error(`Elemento obrigatório não encontrado na interface: ${selector}`);
  }
  return element;
}

const cameraVideo = requireElement("#cameraVideo");
const capturedImage = requireElement("#capturedImage");
const captureButton = requireElement("#captureButton");
const imagePicker = requireElement("#imagePicker");
const cameraStatus = requireElement("#cameraStatus");
const cameraIndicator = requireElement("#cameraIndicator");
const cameraMessage = requireElement("#cameraMessage");
const scanFrame = requireElement("#scanFrame");
const instruction = requireElement("#instruction");
const liveControls = requireElement("#liveControls");
const reviewControls = requireElement("#reviewControls");
const analyzeButton = requireElement("#analyzeButton");
const retakeButton = requireElement("#retakeButton");
const resultPanel = requireElement("#resultPanel");
const resultSummary = requireElement("#resultSummary");
const resultTitle = requireElement("#resultTitle");
const classificationOverlay = requireElement("#classificationOverlay");
const classificationLegend = requireElement("#classificationLegend");
const segmentationMask = requireElement("#segmentationMask");
const componentVisualization = requireElement("#componentVisualization");
const componentCountValue = requireElement("#componentCountValue");
const componentLegend = requireElement("#componentLegend");
const reviewNotice = requireElement("#reviewNotice");
const backgroundSwatch = requireElement("#backgroundSwatch");
const backgroundLegendText = requireElement("#backgroundLegendText");
const authDialog = requireElement("#authDialog");
const authForm = requireElement("#authForm");
const authError = requireElement("#authError");
const accountButton = requireElement("#accountButton");
const accountLabel = requireElement("#accountLabel");
const tenantNameField = requireElement("#tenantNameField");
const fullNameField = requireElement("#fullNameField");
const tenantNameInput = requireElement("#tenantNameInput");
const fullNameInput = requireElement("#fullNameInput");
const passwordInput = requireElement("#passwordInput");
const authTitle = requireElement("#authTitle");
const authSubmitButton = requireElement("#authSubmitButton");
const authModeButton = requireElement("#authModeButton");
const closeAuthButton = requireElement("#closeAuthButton");
const newSampleButton = requireElement("#newSampleButton");
const analysisValue = requireElement("#analysisValue");
const technicalReport = requireElement("#technicalReport");
const measuredReport = requireElement("#measuredReport");
const calculatedReport = requireElement("#calculatedReport");
const spatialReport = requireElement("#spatialReport");
const qualityReport = requireElement("#qualityReport");
const reliabilityReport = requireElement("#reliabilityReport");
const unavailableReport = requireElement("#unavailableReport");

let cameraStream;
let capturedBlob;
let capturedUrl;
let sessionToken = sessionStorage.getItem("moqpa_access_token");
let analysisCount = 0;
let authMode = "login";

function setCameraStatus(message, state = "") {
  cameraStatus.textContent = message;
  cameraIndicator.className = `status-dot${state ? ` is-${state}` : ""}`;
}

function showCameraMessage(message) {
  cameraMessage.textContent = message;
  cameraMessage.hidden = false;
  cameraVideo.hidden = true;
  captureButton.disabled = true;
  setCameraStatus("Câmera indisponível", "error");
}

async function startCamera() {
  cameraMessage.hidden = true;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showCameraMessage("Este navegador não disponibiliza a câmera. Escolha uma imagem para continuar; em dispositivos móveis, acesse por HTTPS ou localhost.");
    return;
  }

  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
    });
    cameraVideo.srcObject = cameraStream;
    await cameraVideo.play();
    cameraVideo.hidden = false;
    captureButton.disabled = false;
    setCameraStatus("Câmera ativa", "live");
  } catch (error) {
    const name = error instanceof Error ? error.name : "";
    const message = name === "NotAllowedError"
      ? "Permita o acesso à câmera nas configurações do navegador e tente novamente. Você também pode escolher uma imagem."
      : name === "NotFoundError"
        ? "Nenhuma câmera foi encontrada neste dispositivo. Escolha uma imagem para continuar."
        : "Não foi possível iniciar a câmera. Verifique a conexão do dispositivo ou escolha uma imagem.";
    showCameraMessage(message);
  }
}

function clearResult() {
  capturedImage.onload = null;
  capturedImage.onerror = null;
  capturedImage.hidden = true;
  classificationOverlay.hidden = true;
  classificationOverlay.removeAttribute("src");
  segmentationMask.hidden = true;
  segmentationMask.removeAttribute("src");
  componentVisualization.hidden = true;
  componentVisualization.removeAttribute("src");
  classificationLegend.hidden = true;
  componentLegend.hidden = true;
  reviewNotice.hidden = true;
  reviewNotice.textContent = "";
  technicalReport.hidden = true;
  resultPanel.hidden = true;
}

function showLiveView() {
  if (capturedUrl) URL.revokeObjectURL(capturedUrl);
  capturedUrl = undefined;
  capturedBlob = undefined;
  imagePicker.value = "";
  clearResult();
  cameraMessage.hidden = true;
  analyzeButton.disabled = false;
  retakeButton.disabled = false;
  cameraVideo.hidden = !cameraStream;
  scanFrame.hidden = false;
  liveControls.hidden = false;
  reviewControls.hidden = true;
  instruction.textContent = "Capture uma fotografia ou escolha uma imagem para começar";
  if (cameraStream) {
    setCameraStatus("Câmera ativa", "live");
  } else {
    void startCamera();
  }
}

function showReview(blob) {
  capturedBlob = blob;
  if (capturedUrl) URL.revokeObjectURL(capturedUrl);
  capturedUrl = URL.createObjectURL(blob);
  clearResult();
  analyzeButton.disabled = true;
  capturedImage.onload = () => {
    analyzeButton.disabled = false;
    setCameraStatus("Imagem pronta para análise", "live");
  };
  capturedImage.onerror = () => {
    capturedBlob = undefined;
    analyzeButton.disabled = true;
    setCameraStatus("Não foi possível visualizar este arquivo. Escolha uma imagem JPEG, PNG ou WEBP.", "error");
  };
  capturedImage.src = capturedUrl;
  capturedImage.hidden = false;
  cameraVideo.hidden = true;
  scanFrame.hidden = true;
  liveControls.hidden = true;
  reviewControls.hidden = false;
  instruction.textContent = "Revise a fotografia e escolha Analisar imagem";
  setCameraStatus("Carregando pré-visualização…", "live");
}

function captureFromCamera() {
  if (!cameraVideo.videoWidth || !cameraVideo.videoHeight) {
    setCameraStatus("A câmera ainda está carregando. Tente novamente em instantes.", "error");
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = cameraVideo.videoWidth;
  canvas.height = cameraVideo.videoHeight;
  const context = canvas.getContext("2d");
  if (!context) {
    setCameraStatus("Não foi possível preparar a captura da câmera.", "error");
    return;
  }
  context.drawImage(cameraVideo, 0, 0);
  canvas.toBlob((blob) => {
    if (!blob) {
      setCameraStatus("Não foi possível gerar a fotografia capturada. Tente novamente.", "error");
      return;
    }
    showReview(blob);
  }, "image/jpeg", 0.92);
}

function openAuthDialog() {
  authError.hidden = true;
  authDialog.showModal();
}

function setAuthMode(mode) {
  authMode = mode;
  const registering = mode === "register";
  tenantNameField.hidden = !registering;
  fullNameField.hidden = !registering;
  tenantNameInput.required = registering;
  fullNameInput.required = registering;
  passwordInput.minLength = registering ? 12 : 1;
  passwordInput.autocomplete = registering ? "new-password" : "current-password";
  authTitle.textContent = registering ? "Crie sua organização" : "Acesse sua organização";
  authSubmitButton.textContent = registering ? "Criar conta" : "Entrar";
  authModeButton.textContent = registering ? "Já tenho uma conta" : "Criar nova organização";
  authError.hidden = true;
}

async function readError(response) {
  let body;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (body && typeof body.detail === "string") return body.detail;
  if (body && Array.isArray(body.detail)) {
    return body.detail.map((item) => item.msg).join("; ");
  }
  return `A solicitação falhou (HTTP ${response.status}).`;
}

function errorText(error, fallback) {
  return error instanceof Error && error.message ? error.message : fallback;
}

async function analyzeImage() {
  if (!capturedBlob) {
    setCameraStatus("Selecione ou capture uma imagem antes de analisar.", "error");
    return;
  }
  if (!sessionToken) {
    openAuthDialog();
    return;
  }

  analyzeButton.disabled = true;
  retakeButton.disabled = true;
  scanFrame.hidden = false;
  scanFrame.classList.add("is-scanning");
  instruction.textContent = "Analisando a imagem automaticamente…";
  setCameraStatus("Análise em andamento…", "live");

  const formData = new FormData();
  formData.append("image", capturedBlob, "imagem.jpg");
  try {
    const response = await fetch(`${apiPrefix}/analyses/segment`, {
      method: "POST",
      headers: { Authorization: `Bearer ${sessionToken}` },
      body: formData,
    });
    if (response.status === 401) {
      sessionToken = null;
      sessionStorage.removeItem("moqpa_access_token");
      updateAccountLabel();
      openAuthDialog();
      throw new Error("Sua sessão expirou. Entre novamente para analisar a imagem.");
    }
    if (!response.ok) throw new Error(await readError(response));

    const result = await response.json();
    renderDetections(result);
    analysisCount += 1;
    analysisValue.textContent = String(analysisCount);
    scanFrame.hidden = true;
    resultPanel.hidden = false;
    instruction.textContent = "Análise automática concluída";
    setCameraStatus("Análise concluída", "live");
  } catch (error) {
    instruction.textContent = "Revise a imagem e tente novamente";
    setCameraStatus(errorText(error, "Não foi possível concluir a análise."), "error");
  } finally {
    analyzeButton.disabled = false;
    retakeButton.disabled = false;
    scanFrame.classList.remove("is-scanning");
  }
}

function renderDetections(result) {
  if (!result
    || !result.classification_overlay_png_base64
    || !result.segmentation_mask_png_base64
    || !result.component_visualization_png_base64
    || !Number.isInteger(result.components_count)
    || typeof result.review_required !== "boolean"
    || !Array.isArray(result.review_reasons)) {
    throw new Error("A resposta do servidor não contém a segmentação completa.");
  }
  resultSummary.textContent =
    `Segmentação automática · ${result.components_count} componente(s) · ${result.model_name}`;
  resultTitle.textContent = "Resultado da análise";
  classificationOverlay.src =
    `data:image/png;base64,${result.classification_overlay_png_base64}`;
  segmentationMask.src = `data:image/png;base64,${result.segmentation_mask_png_base64}`;
  componentVisualization.src =
    `data:image/png;base64,${result.component_visualization_png_base64}`;
  componentCountValue.textContent = String(result.components_count);
  reviewNotice.textContent = result.review_reasons.join(" ");
  reviewNotice.hidden = !result.review_required;
  const measured = result.measured || {};
  const ratio = typeof measured.predicted_grain_area_ratio === "number"
    ? `${(measured.predicted_grain_area_ratio * 100).toFixed(2)}%`
    : "indisponível";
  measuredReport.textContent =
    `${measured.grain_pixel_count ?? "indisponível"} de ${measured.total_pixel_count ?? "indisponível"} pixels; área prevista: ${ratio}.`;
  calculatedReport.textContent =
    `${result.components_count} componentes conectados; não equivalem necessariamente a grãos individuais.`;
  if (result.spatial_distribution) {
    spatialReport.textContent =
      `Grade ${result.spatial_distribution.grid_rows}x${result.spatial_distribution.grid_columns}; ` +
      `uniformidade: ${result.spatial_distribution.uniformity_status.replaceAll("_", " ")}.`;
  } else {
    spatialReport.textContent = "Distribuição espacial indisponível.";
  }
  if (result.image_quality) {
    qualityReport.textContent = result.image_quality.checks.length
      ? result.image_quality.checks.join(" ")
      : "Nenhum problema básico de resolução, nitidez ou iluminação foi identificado.";
  } else {
    qualityReport.textContent = "Qualidade da imagem não avaliada.";
  }
  if (result.reliability) {
    reliabilityReport.textContent = result.reliability.inconclusive
      ? `Resultado inconclusivo. ${result.reliability.reasons.join(" ")}`
      : "Nenhuma inconclusividade automática foi sinalizada; isso não comprova acerto em campo.";
  } else {
    reliabilityReport.textContent = "Confiabilidade não avaliada.";
  }
  unavailableReport.textContent =
    "Contagem individual, grãos por m², massa, kg/ha, sacas/ha e projeções permanecem indisponíveis sem calibração validada.";
  technicalReport.hidden = false;
  classificationLegend.hidden = false;
  showResultView("processed");
}

function showResultView(view) {
  capturedImage.hidden = view === "mask" || view === "components";
  classificationOverlay.hidden = view !== "processed";
  segmentationMask.hidden = view !== "mask";
  componentVisualization.hidden = view !== "components";
  classificationLegend.hidden = view !== "processed" && view !== "mask";
  componentLegend.hidden = view !== "components";
  backgroundSwatch.classList.toggle("legend-mask-background", view === "mask");
  backgroundLegendText.textContent = view === "mask"
    ? "Fundo e demais elementos"
    : "Fundo sem destaque";
  for (const button of document.querySelectorAll(".view-toggle-button")) {
    const active = button.dataset.resultView === view;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  }
}

function updateAccountLabel() {
  accountLabel.textContent = sessionToken ? "Sair" : "Entrar";
}

captureButton.addEventListener("click", captureFromCamera);
retakeButton.addEventListener("click", showLiveView);
newSampleButton.addEventListener("click", showLiveView);
for (const button of document.querySelectorAll(".view-toggle-button")) {
  button.addEventListener("click", () => showResultView(button.dataset.resultView));
}
analyzeButton.addEventListener("click", analyzeImage);
accountButton.addEventListener("click", () => {
  if (!sessionToken) {
    setAuthMode("login");
    openAuthDialog();
    return;
  }
  sessionToken = null;
  sessionStorage.removeItem("moqpa_access_token");
  updateAccountLabel();
});
closeAuthButton.addEventListener("click", () => authDialog.close());
authModeButton.addEventListener("click", () => {
  setAuthMode(authMode === "login" ? "register" : "login");
});
imagePicker.addEventListener("change", () => {
  const [file] = imagePicker.files;
  if (file) showReview(file);
});
authForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const fields = new FormData(authForm);
  const registering = authMode === "register";
  const payload = {
    tenant_slug: fields.get("tenant_slug"),
    email: fields.get("email"),
    password: fields.get("password"),
  };
  if (registering) {
    payload.tenant_name = fields.get("tenant_name");
    payload.full_name = fields.get("full_name");
  }

  authSubmitButton.disabled = true;
  authError.hidden = true;
  try {
    const response = await fetch(`${apiPrefix}/auth/${registering ? "register" : "login"}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response.ok) throw new Error(await readError(response));
    const session = await response.json();
    sessionToken = session.access_token;
    sessionStorage.setItem("moqpa_access_token", sessionToken);
    accountLabel.textContent = session.user.full_name.split(" ")[0];
    authDialog.close();
    if (capturedBlob) await analyzeImage();
  } catch (error) {
    authError.textContent = errorText(error, "Não foi possível autenticar.");
    authError.hidden = false;
  } finally {
    authSubmitButton.disabled = false;
  }
});

window.addEventListener("pagehide", () => {
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  if (capturedUrl) URL.revokeObjectURL(capturedUrl);
});

updateAccountLabel();
void startCamera();
