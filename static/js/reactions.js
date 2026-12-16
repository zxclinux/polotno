async function react(button) {
  const id = button.dataset.artworkId;
  const value = button.getAttribute("aria-pressed") === "true" ? null : button.dataset.value;
  const response = await fetch(`/api/artworks/${id}/reaction`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ value }),
  });
  if (response.status === 401) {
    location.assign("/login");
    return;
  }
  if (!response.ok) return;
  const result = await response.json();
  for (const twin of document.querySelectorAll(`[data-artwork-id="${id}"]`)) {
    twin.setAttribute("aria-pressed", String(twin.dataset.value === result.value));
  }
  for (const counter of document.querySelectorAll(`[data-likes-for="${id}"]`)) {
    counter.hidden = result.likes === 0;
    counter.querySelector(".n").textContent = result.likes;
    if (counter.hasAttribute("aria-label")) counter.setAttribute("aria-label", `Подобається: ${result.likes}`);
  }
}

export function bindReactions(root = document) {
  for (const button of root.querySelectorAll("button[data-artwork-id]")) {
    button.hidden = false;
    button.addEventListener("click", () => react(button));
  }
}
