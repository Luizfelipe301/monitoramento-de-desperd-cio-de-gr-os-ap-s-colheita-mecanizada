const elements = {
  progressBar: document.querySelector("#progressBar"),
  progressTrack: document.querySelector(".progress-track"),
  progressText: document.querySelector("#progressText"),
  approvedCount: document.querySelector("#approvedCount"),
  rejectedCount: document.querySelector("#rejectedCount"),
  pendingCount: document.querySelector("#pendingCount"),
  errorMessage: document.querySelector("#errorMessage"),
  reviewPanel: document.querySelector("#reviewPanel"),
  itemPosition: document.querySelector("#itemPosition"),
  candidateId: document.querySelector("#candidateId"),
  sourceImageName: document.querySelector("#sourceImageName"),
  sourceMaskName: document.querySelector("#sourceMaskName"),
  originalImage: document.querySelector("#originalImage"),
  sourceMask: document.querySelector("#sourceMask"),
  overlayImage: document.querySelector("#overlayImage"),
  savedStatus: document.querySelector("#savedStatus"),
  previousButton: document.querySelector("#previousButton"),
  nextButton: document.querySelector("#nextButton"),
  approveButton: document.querySelector("#approveButton"),
  rejectButton: document.querySelector("#rejectButton"),
  pendingButton: document.querySelector("#pendingButton"),
  zoomDialog: document.querySelector("#zoomDialog"),
  zoomTitle: document.querySelector("#zoomTitle"),
  zoomImage: document.querySelector("#zoomImage"),
  zoomInButton: document.querySelector("#zoomInButton"),
  zoomOutButton: document.querySelector("#zoomOutButton"),
  zoomResetButton: document.querySelector("#zoomResetButton"),
  closeZoomButton: document.querySelector("#closeZoomButton"),
};

let items = [];
let currentIndex = 0;
let zoomScale = 1;
let isSaving = false;
let activeItem;

function showError(message) {
  elements.errorMessage.textContent = message;
  elements.errorMessage.hidden = false;
}

function setCounts(counts) {
  elements.approvedCount.textContent = String(counts.approved);
  elements.rejectedCount.textContent = String(counts.rejected);
  elements.pendingCount.textContent = String(counts.pending);
  const reviewed = counts.approved + counts.rejected;
  const percent = counts.total ? (reviewed / counts.total) * 100 : 0;
  elements.progressBar.style.width = `${percent}%`;
  elements.progressText.textContent = `${reviewed} de ${counts.total} revisadas`;
  elements.progressTrack.setAttribute("aria-valuemax", String(counts.total));
  elements.progressTrack.setAttribute("aria-valuenow", String(reviewed));
}

async function responseJson(response) {
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error(`Resposta inválida do servidor (HTTP ${response.status}).`);
  }
  if (!response.ok) {
    const detail = typeof payload.detail === "string" ? payload.detail : "";
    throw new Error(detail || `Solicitação falhou (HTTP ${response.status}).`);
  }
  return payload;
}

function renderCurrentItem() {
  const item = items[currentIndex];
  if (!item) {
    elements.reviewPanel.hidden = true;
    return;
  }
  activeItem = item;
  elements.reviewPanel.hidden = false;
  elements.itemPosition.textContent = `${currentIndex + 1} / ${items.length}`;
  elements.candidateId.textContent = item.image_id;
  elements.sourceImageName.textContent = item.source_image_filename;
  elements.sourceMaskName.textContent = item.source_mask_filename;
  elements.originalImage.src = item.image_url;
  elements.sourceMask.src = item.mask_url;
  elements.overlayImage.src = item.overlay_url;
  elements.originalImage.alt = `Imagem original Stover ${item.source_image_filename}`;
  elements.sourceMask.alt = `Máscara original Stover ${item.source_mask_filename}`;
  elements.overlayImage.alt = `Sobreposição para a imagem ${item.image_id}`;
  elements.previousButton.disabled = currentIndex === 0 || isSaving;
  elements.nextButton.disabled = currentIndex === items.length - 1 || isSaving;
  for (const button of [
    elements.approveButton,
    elements.rejectButton,
    elements.pendingButton,
  ]) {
    button.disabled = isSaving;
  }
  elements.savedStatus.classList.remove("is-error");
  if (item.status === "pending") {
    elements.savedStatus.textContent = item.updated_at
      ? `Estado atual: pendente. Alteração salva em ${new Date(item.updated_at).toLocaleString()}.`
      : "Estado atual: pendente; ainda não revisada.";
  } else {
    const label = item.status === "approved" ? "aprovada" : "rejeitada";
    elements.savedStatus.textContent =
      `Estado atual: ${label}. Decisão salva${item.updated_at ? ` em ${new Date(item.updated_at).toLocaleString()}` : ""}.`;
  }
}

async function loadItems() {
  try {
    const payload = await responseJson(await fetch("/api/items"));
    if (!Array.isArray(payload.items) || !payload.counts) {
      throw new Error("O servidor retornou uma lista de revisão inválida.");
    }
    items = payload.items;
    setCounts(payload.counts);
    renderCurrentItem();
  } catch (error) {
    showError(error instanceof Error ? error.message : "Não foi possível carregar as imagens.");
  }
}

async function saveDecision(status) {
  if (!activeItem || isSaving) return;
  isSaving = true;
  renderCurrentItem();
  elements.savedStatus.textContent = "Salvando decisão…";
  try {
    const payload = await responseJson(await fetch(`/api/items/${activeItem.image_id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }),
    }));
    activeItem.status = payload.status;
    activeItem.updated_at = payload.updated_at;
    setCounts(payload.counts);
    elements.savedStatus.textContent =
      `Decisão salva: ${status === "approved" ? "aprovada" : status === "rejected" ? "rejeitada" : "pendente"}.`;
  } catch (error) {
    elements.savedStatus.textContent =
      error instanceof Error ? error.message : "Não foi possível salvar a decisão.";
    elements.savedStatus.classList.add("is-error");
  } finally {
    isSaving = false;
    renderCurrentItem();
  }
}

function navigateTo(index) {
  if (index < 0 || index >= items.length || isSaving) return;
  currentIndex = index;
  renderCurrentItem();
}

function openZoom(assetName) {
  if (!activeItem) return;
  const assets = {
    image: ["Imagem original", elements.originalImage],
    mask: ["Máscara fonte", elements.sourceMask],
    overlay: ["Sobreposição", elements.overlayImage],
  };
  const asset = assets[assetName];
  if (!asset) return;
  elements.zoomTitle.textContent = `${asset[0]} · ${activeItem.image_id}`;
  elements.zoomImage.onload = () => setZoom(1);
  elements.zoomImage.src = asset[1].src;
  elements.zoomDialog.showModal();
}

function setZoom(scale) {
  if (!elements.zoomImage.naturalWidth) return;
  zoomScale = Math.min(3, Math.max(0.5, scale));
  elements.zoomImage.style.width = `${elements.zoomImage.naturalWidth * zoomScale}px`;
  elements.zoomImage.style.height = `${elements.zoomImage.naturalHeight * zoomScale}px`;
  elements.zoomResetButton.textContent = `${Math.round(zoomScale * 100)}%`;
}

elements.previousButton.addEventListener("click", () => navigateTo(currentIndex - 1));
elements.nextButton.addEventListener("click", () => navigateTo(currentIndex + 1));
elements.approveButton.addEventListener("click", () => void saveDecision("approved"));
elements.rejectButton.addEventListener("click", () => void saveDecision("rejected"));
elements.pendingButton.addEventListener("click", () => void saveDecision("pending"));
for (const button of document.querySelectorAll("[data-zoom]")) {
  button.addEventListener("click", () => openZoom(button.dataset.zoom));
}
elements.zoomInButton.addEventListener("click", () => setZoom(zoomScale + 0.25));
elements.zoomOutButton.addEventListener("click", () => setZoom(zoomScale - 0.25));
elements.zoomResetButton.addEventListener("click", () => setZoom(1));
elements.closeZoomButton.addEventListener("click", () => elements.zoomDialog.close());
document.addEventListener("keydown", (event) => {
  if (elements.zoomDialog.open || event.target instanceof HTMLInputElement) return;
  if (event.key === "ArrowLeft") navigateTo(currentIndex - 1);
  if (event.key === "ArrowRight") navigateTo(currentIndex + 1);
  if (event.key.toLowerCase() === "a") void saveDecision("approved");
  if (event.key.toLowerCase() === "r") void saveDecision("rejected");
  if (event.key.toLowerCase() === "p") void saveDecision("pending");
});

void loadItems();
