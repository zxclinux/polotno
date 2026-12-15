import { masonry } from "./masonry.js";
import { bindReactions } from "./reactions.js";

bindReactions();
for (const grid of document.querySelectorAll(".grid")) masonry(grid);

const rail = document.querySelector(".carousel");
if (rail) {
  const step = (direction) => {
    const card = rail.querySelector(".card");
    rail.scrollBy({ left: direction * ((card?.offsetWidth ?? 302) + 24) });
  };
  for (const button of document.querySelectorAll("[data-rail]")) {
    button.hidden = false;
    button.addEventListener("click", () => step(Number(button.dataset.rail)));
  }
  rail.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      step(event.key === "ArrowRight" ? 1 : -1);
    }
  });
}
