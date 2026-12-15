import { bindReactions } from "./reactions.js";

bindReactions();

const rail = document.querySelector(".carousel");
if (rail) {
  const step = (direction) => {
    const card = rail.querySelector(".card");
    rail.scrollBy({ left: direction * ((card?.offsetWidth ?? 240) + 20), behavior: "smooth" });
  };
  for (const button of document.querySelectorAll("[data-rail]")) {
    button.addEventListener("click", () => step(Number(button.dataset.rail)));
  }
  rail.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      step(event.key === "ArrowRight" ? 1 : -1);
    }
  });
}
